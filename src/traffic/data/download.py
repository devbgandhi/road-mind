"""Download the raw METR-LA files into ``data/raw/``.

Sources (checked Nov 2026):
- ``adj_mx.pkl`` and ``graph_sensor_locations.csv`` come straight from the DCRNN authors'
  GitHub repo (Li et al., ICLR 2018), the paper that published METR-LA.
- ``metr-la.h5`` is hosted by the DCRNN authors on Google Drive / Baidu, which can't be
  downloaded reliably from a script, so we use a Hugging Face mirror. We pin the SHA-256 of
  the file so a changed or corrupted mirror is detected instead of silently used.

If a download fails, see the README for the manual (Kaggle / Google Drive) route.

Usage::

    python -m traffic.data.download --raw-dir data/raw
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import requests

DCRNN_RAW = "https://raw.githubusercontent.com/liyaguang/DCRNN/master/data/sensor_graph"

FILES: dict[str, tuple[str, str]] = {
    # filename: (url, expected sha256)
    "metr-la.h5": (
        "https://huggingface.co/datasets/jimmygao3218/METRLA/resolve/main/metr-la.h5",
        "64784b76d6fb8ec9bff4b6decafb354da2bb37840468fdccee5044e511277c05",
    ),
    "adj_mx.pkl": (
        f"{DCRNN_RAW}/adj_mx.pkl",
        "a35687c6e15aa228dc45027b0ed2a0ea0f4ec78f573deb992c595092d12f61b3",
    ),
    "graph_sensor_locations.csv": (
        f"{DCRNN_RAW}/graph_sensor_locations.csv",
        "eb8ea96e07358b45d0e4ba3b89c2673fa20c54af50150249e627389e749ade6f",
    ),
}


def sha256(path: Path) -> str:
    """Return the hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path, expected_sha: str) -> None:
    """Stream ``url`` to ``dest`` and verify its checksum. Skips files already present."""
    if dest.exists() and sha256(dest) == expected_sha:
        print(f"[skip] {dest.name} already downloaded")
        return
    print(f"[get ] {dest.name} <- {url}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
    actual = sha256(tmp)
    if actual != expected_sha:
        tmp.unlink()
        raise RuntimeError(f"Checksum mismatch for {dest.name}: got {actual}, expected {expected_sha}")
    tmp.rename(dest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--raw-dir", default="data/raw")
    args = parser.parse_args()
    raw_dir = Path(args.raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    for name, (url, digest) in FILES.items():
        download_file(url, raw_dir / name, digest)
    print("Done. Next: python -m traffic.data.preprocess")


if __name__ == "__main__":
    main()
