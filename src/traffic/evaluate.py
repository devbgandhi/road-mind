"""Compare all trained models: results table, figures, and export of the best one.

Reads the test metrics that ``train.py`` saved, so it runs in seconds.

Usage::

    python -m traffic.evaluate

Outputs: ``results/results_table.{md,csv}``, ``results/figures/*.png``, ``models/best.pt``, and a
new version in the MLflow Model Registry with the alias ``champion``.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import torch

from traffic.config import Config, load_config
from traffic.data.dataset import TrafficWindowDataset, load_split
from traffic.data.preprocess import Scaler
from traffic.models import DISPLAY_NAMES, load_checkpoint

matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt  # noqa: E402

# One fixed colour per model in every figure (a colour-blind-checked palette).
COLORS = {"baseline": "#257de0", "lstm": "#f47230", "graph_wavenet": "#00b894"}
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
COLUMNS = {
    "MAE @15": "mae_15min",
    "MAE @30": "mae_30min",
    "MAE @60": "mae_60min",
    "RMSE @60": "rmse_60min",
    "MAPE @60": "mape_60min",
}


def load_records(metrics_dir: Path) -> list[dict[str, Any]]:
    """Load real (non-smoke) results in a fixed model order."""
    paths = [metrics_dir / f"{name}.json" for name in DISPLAY_NAMES]
    return [json.loads(p.read_text()) for p in paths if p.exists()]


def pick_best(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Choose by *validation* MAE. Choosing by test MAE would turn the test set into part of
    model selection, and the reported test score would be too optimistic."""
    return min(records, key=lambda r: r["best_val_mae"])


def results_table(records: list[dict[str, Any]]) -> pd.DataFrame:
    """One row per model, numbers as reported (mph; MAPE in %)."""
    rows = [{"Model": r["display_name"], **{c: round(r["test"][k], 2) for c, k in COLUMNS.items()}} for r in records]
    return pd.DataFrame(rows)


def to_markdown(table: pd.DataFrame) -> str:
    """Small markdown writer (avoids adding the ``tabulate`` dependency)."""
    lines = ["| " + " | ".join(table.columns) + " |", "|" + "---|" * len(table.columns)]
    for row in table.itertuples(index=False):
        lines.append("| " + " | ".join([row[0], *(f"{v:.2f}" for v in row[1:])]) + " |")
    return "\n".join(lines).replace("MAPE @60", "MAPE @60 (%)") + "\n"


def _axes(title: str, ylabel: str) -> tuple[plt.Figure, plt.Axes]:
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    ax.set_title(title, loc="left", color=INK, fontsize=12)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)
    return fig, ax


def plot_error_vs_horizon(records: list[dict[str, Any]], path: Path) -> None:
    """How quickly does each model get worse as it looks further ahead?"""
    fig, ax = _axes("Test error by how far ahead we predict", "MAE (mph)")
    minutes = np.arange(5, 65, 5)
    for r in records:
        mae = r["test_per_step"]["mae"]
        ax.plot(minutes, mae, color=COLORS[r["model"]], linewidth=2, label=r["display_name"])
        ax.annotate(f"{r['display_name']} {mae[-1]:.2f}", (60, mae[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", color=INK, fontsize=9)
    ax.set_xlabel("Minutes ahead", color=MUTED)
    ax.set_xticks([15, 30, 45, 60])
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, loc="lower right", labelcolor=INK)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def busiest_sensor(train: np.ndarray) -> int:
    """Sensor with the lowest average weekday 17:00-18:00 speed in the *training* data."""
    tod, dow = train[:, 0, 1], np.round(train[:, 0, 2] * 7)
    speed = train[(tod >= 17 / 24) & (tod < 18 / 24) & (dow < 5), :, 0]
    reliable = (speed > 0).mean(0) > 0.9  # skip sensors that are often offline
    avg = speed.sum(0) / np.maximum((speed > 0).sum(0), 1)
    return int(np.where(reliable, avg, np.inf).argmin())


@torch.no_grad()
def plot_day(cfg: Config, records: list[dict[str, Any]], path: Path, day: str = "2012-06-13", step: int = 6) -> None:
    """Predicted (``step`` x 5 min ahead) vs actual speed for one busy sensor over one Wednesday."""
    d = cfg.data
    node = busiest_sensor(load_split(d.processed_dir, "train")[0])
    sensor_id = pd.read_csv(Path(d.processed_dir) / "sensors.csv", dtype=str)["sensor_id"][node]
    data, ts = load_split(d.processed_dir, "test")
    times = pd.DatetimeIndex(pd.to_datetime(ts, unit="ns"))
    ds = TrafficWindowDataset(data, ts, Scaler.from_json(Path(d.processed_dir) / "scaler.json"), d.seq_len, d.horizon)
    # Window i predicts row i + seq_len + step - 1, so shift back to find the windows we need.
    rows = np.flatnonzero(times.normalize() == pd.Timestamp(day))
    x = torch.stack([ds[int(r) - d.seq_len - step + 1][0] for r in rows])

    fig, ax = _axes(f"Sensor {sensor_id}, {day}: speed predicted {step * 5} min ahead", "Speed (mph)")
    actual = np.where(data[rows, node, 0] > 0, data[rows, node, 0], np.nan)
    ax.plot(times[rows], actual, color="#9c9c9c", linewidth=2, label="Actual")
    for r in records:
        model, _ = load_checkpoint(Path(cfg.output.models_dir) / f"{r['model']}.pt")
        pred = torch.cat([model(b)[:, step - 1, node] for b in x.split(32)])
        ax.plot(times[rows], pred.numpy(), color=COLORS[r["model"]], linewidth=1.5, label=r["display_name"])
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%H:%M"))
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, ncols=4, loc="upper center", bbox_to_anchor=(0.5, -0.1), labelcolor=INK)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def register_best(cfg: Config, best: dict[str, Any]) -> None:
    """Add the winner to the MLflow Model Registry and point the ``champion`` alias at it."""
    import mlflow

    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    name = cfg.mlflow.registered_model_name
    version = mlflow.register_model(f"runs:/{best['mlflow_run_id']}/model", name).version
    mlflow.MlflowClient().set_registered_model_alias(name, "champion", version)
    print(f"registered {name} v{version} as champion")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare trained models and export the best one.")
    parser.add_argument("--config", default="configs/graph_wavenet.yaml", help="used for paths only")
    parser.add_argument("--no-register", action="store_true", help="skip the MLflow Model Registry")
    args = parser.parse_args()
    cfg = load_config(args.config)
    results, models = Path(cfg.output.results_dir), Path(cfg.output.models_dir)
    (results / "figures").mkdir(parents=True, exist_ok=True)

    records = load_records(results / "metrics")
    if not records:
        raise SystemExit("No results found. Train a model first: make train")
    table = results_table(records)
    (results / "results_table.md").write_text(to_markdown(table))
    table.to_csv(results / "results_table.csv", index=False)
    print(to_markdown(table))

    plot_error_vs_horizon(records, results / "figures" / "error_vs_horizon.png")
    plot_day(cfg, records, results / "figures" / "busy_sensor_day.png")

    best = pick_best(records)
    shutil.copy(models / f"{best['model']}.pt", models / "best.pt")
    print(f"best model (validation MAE): {best['display_name']} -> {models / 'best.pt'}")
    if not args.no_register and best.get("mlflow_run_id"):
        register_best(cfg, best)


if __name__ == "__main__":
    main()
