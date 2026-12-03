"""Train (or fit) a model, evaluate it on the test set, and log everything to MLflow.

Usage::

    python -m traffic.train --config configs/graph_wavenet.yaml          # full run (GPU)
    python -m traffic.train --config configs/graph_wavenet.yaml --max-steps 20 --device cpu  # smoke test

Outputs:
    models/{model}.pt                 best checkpoint (lowest validation MAE)
    results/metrics/{model}.json      test metrics per horizon (small, committed to git)
    MLflow run                        params, per-epoch losses, test metrics, model artifact

Smoke runs (``--max-steps``) write ``{model}_smoke.*`` so they never overwrite a real result.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from traffic.config import Config, load_config
from traffic.data.dataset import load_split, make_loaders
from traffic.data.graph import transition_matrices
from traffic.metrics import HorizonMetrics, masked_mae
from traffic.models import DISPLAY_NAMES, build_model, save_checkpoint


def seed_everything(seed: int) -> None:
    """Make runs repeatable: same seed -> same weight init and batch order."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(pref: str) -> torch.device:
    """``auto`` picks CUDA (Kaggle/Colab) > Apple MPS > CPU."""
    if pref != "auto":
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def evaluate_loader(
    model: nn.Module, loader: DataLoader, device: torch.device, horizon: int, max_batches: int | None = None
) -> HorizonMetrics:
    """Run the model over a loader and accumulate masked metrics per horizon step."""
    model.eval()
    hm = HorizonMetrics(horizon)
    for i, (x, y) in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        hm.update(model(x.to(device)), y)
    return hm


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    opt: torch.optim.Optimizer,
    device: torch.device,
    grad_clip: float,
    max_batches: int | None,
) -> tuple[float, int]:
    """One pass over the training data. Returns (mean train MAE, number of steps)."""
    model.train()
    total, steps = 0.0, 0
    for x, y in loader:
        if max_batches is not None and steps >= max_batches:
            break
        x, y = x.to(device), y.to(device)
        pred = model(x)
        # Train directly on masked MAE in mph - the same thing we report. MAE is less
        # sensitive than MSE to rare extreme readings (e.g. sensor glitches reading 5 mph).
        loss = masked_mae(pred, y)
        opt.zero_grad()
        loss.backward()
        # Gradient clipping: caps the size of a single update so one weird batch can't
        # blow up the weights (common safeguard for recurrent / deep conv nets).
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        opt.step()
        total += loss.item()
        steps += 1
    return total / max(steps, 1), steps


def flatten(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """``{"train": {"lr": 0.001}}`` -> ``{"train.lr": 0.001}`` for MLflow params."""
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, f"{key}."))
        else:
            out[key] = v
    return out


def run(cfg: Config, max_steps: int | None = None, use_mlflow: bool = True) -> dict[str, Any]:
    """Full train -> test-evaluate -> save -> log pipeline. Returns the metrics record."""
    seed_everything(cfg.train.seed)
    device = resolve_device(cfg.train.device)
    smoke = max_steps is not None
    tag = f"{cfg.model.name}_smoke" if smoke else cfg.model.name
    print(f"model={cfg.model.name} device={device} smoke={smoke}")

    d = cfg.data
    loaders, scaler = make_loaders(d.processed_dir, d.seq_len, d.horizon, cfg.train.batch_size)
    train_data, _ = load_split(d.processed_dir, "train")
    num_nodes, in_features = train_data.shape[1], train_data.shape[2]

    # Everything needed to rebuild the model later goes into `params` (saved in the checkpoint).
    params: dict[str, Any] = {
        **cfg.model.params,
        "horizon": d.horizon,
        "in_features": in_features,
        "scaler_mean": scaler.mean,
        "scaler_std": scaler.std,
    }
    supports = None
    if cfg.model.name == "graph_wavenet":
        adj = np.load(Path(d.processed_dir) / "adj.npy")
        supports = torch.from_numpy(transition_matrices(adj))
    model = build_model(cfg.model.name, num_nodes, supports=supports, **params).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"trainable parameters: {n_params:,}")

    models_dir = Path(cfg.output.models_dir)
    metrics_dir = Path(cfg.output.results_dir) / "metrics"
    models_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = models_dir / f"{tag}.pt"

    history: list[dict[str, float]] = []
    t0 = time.time()
    best_val = float("inf")
    best_epoch = 0

    if cfg.model.name == "baseline":
        model.fit(train_data)  # type: ignore[operator]
        model.to(device)
        best_val = evaluate_loader(model, loaders["val"], device, d.horizon, max_steps).compute()["mae"]
        best_val = float(np.mean(best_val))
    else:
        opt = torch.optim.Adam(model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
        best_state = copy.deepcopy(model.state_dict())
        epochs = 1 if smoke else cfg.train.epochs
        bad_epochs = 0
        for epoch in range(1, epochs + 1):
            te = time.time()
            train_mae, _ = train_epoch(model, loaders["train"], opt, device, cfg.train.grad_clip, max_steps)
            val_mae = float(np.mean(evaluate_loader(model, loaders["val"], device, d.horizon, max_steps).compute()["mae"]))
            history.append({"epoch": epoch, "train_mae": train_mae, "val_mae": val_mae})
            improved = val_mae < best_val
            if improved:
                best_val, best_epoch, bad_epochs = val_mae, epoch, 0
                best_state = copy.deepcopy(model.state_dict())
                # Write to disk right away: if a 3-hour run dies, we keep the best model so far.
                save_checkpoint(model, ckpt_path, cfg.model.name, num_nodes, params)
            else:
                bad_epochs += 1
            print(
                f"epoch {epoch:3d} | train MAE {train_mae:.3f} | val MAE {val_mae:.3f}"
                f"{' *' if improved else ''} | {time.time() - te:.0f}s",
                flush=True,
            )
            # Early stopping: once validation error hasn't improved for `patience` epochs, the
            # model has started memorising training noise (overfitting), so we stop and keep
            # the best weights seen so far.
            if bad_epochs >= cfg.train.patience:
                print(f"early stopping at epoch {epoch} (best epoch {best_epoch})")
                break
        model.load_state_dict(best_state)

    train_time = time.time() - t0
    test = evaluate_loader(model, loaders["test"], device, d.horizon, max_steps)
    record: dict[str, Any] = {
        "model": cfg.model.name,
        "display_name": DISPLAY_NAMES[cfg.model.name],
        "smoke": smoke,
        "device": str(device),
        "trainable_params": n_params,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "best_val_mae": best_val,
        "train_time_s": round(train_time, 1),
        "test": test.at_horizons(cfg.eval.horizons),
        "test_per_step": test.compute(),
    }
    for k, v in record["test"].items():
        print(f"  test {k:12s} {v:.3f}")

    model.to("cpu")
    save_checkpoint(model, ckpt_path, cfg.model.name, num_nodes, params)

    if use_mlflow:
        example = next(iter(loaders["test"]))[0][:1].numpy()
        record["mlflow_run_id"] = log_to_mlflow(cfg, record, history, model, ckpt_path, smoke, example)

    (metrics_dir / f"{tag}.json").write_text(json.dumps(record, indent=2))
    print(f"saved {ckpt_path} and {metrics_dir / f'{tag}.json'}")
    return record


def log_to_mlflow(
    cfg: Config, record: dict[str, Any], history: list[dict[str, float]], model: nn.Module, ckpt_path: Path, smoke: bool,
    example: np.ndarray,
) -> str:
    """Log params, curves, metrics and the model to MLflow. Returns the run ID."""
    import mlflow
    import mlflow.pytorch

    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    mlflow.set_experiment(cfg.mlflow.experiment)
    with mlflow.start_run(run_name=f"{cfg.model.name}{'-smoke' if smoke else ''}") as run:
        mlflow.set_tags({"model": cfg.model.name, "smoke": str(smoke), "device": record["device"]})
        mlflow.log_params(flatten(cfg.to_dict()))
        mlflow.log_param("trainable_params", record["trainable_params"])
        for h in history:
            mlflow.log_metrics({"train_mae": h["train_mae"], "val_mae": h["val_mae"]}, step=int(h["epoch"]))
        mlflow.log_metrics({f"test_{k}": v for k, v in record["test"].items()})
        mlflow.log_metrics({"best_val_mae": record["best_val_mae"], "train_time_s": record["train_time_s"]})
        mlflow.log_artifact(str(ckpt_path), artifact_path="checkpoint")
        # Logged in MLflow's model format so it can be put in the Model Registry later.
        # The input example lets MLflow record the input/output shapes (the "signature").
        mlflow.pytorch.log_model(model, name="model", input_example=example, serialization_format="pickle")
        return run.info.run_id


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a traffic forecasting model.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--max-steps", type=int, default=None, help="cap batches per phase (smoke test)")
    parser.add_argument("--device", default=None, help="override config: cpu / cuda / mps / auto")
    parser.add_argument("--epochs", type=int, default=None, help="override config epochs")
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.device:
        cfg.train.device = args.device
    if args.epochs is not None:
        cfg.train.epochs = args.epochs
    run(cfg, max_steps=args.max_steps, use_mlflow=not args.no_mlflow)


if __name__ == "__main__":
    main()
