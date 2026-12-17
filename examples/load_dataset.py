"""Example: Load a bit-packed .npz shard from the RegMix + ILP dataset."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

from qec_stratified_training import load_shard


def main(dataset_dir: str) -> None:
    root = Path(dataset_dir)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    n_det = manifest["num_detectors"]
    first_npz = next(entry["path"] for entry in manifest["files"] if entry["path"].endswith(".npz"))
    shard = load_shard(root / first_npz, unpack=True, num_detectors=n_det)

    x, y, k = shard["x"], shard["y"], shard["k"]
    print(f"Loaded {first_npz}: x={x.shape}, y.mean={y.mean():.4f}, mean_K={k.mean():.2f}")

    if "ilp_clean_mask" in shard:
        mask = shard["ilp_clean_mask"]
        dc = shard["ilp_delta_c"]
        print(
            f"ILP clean mask: kept {mask.sum():,}/{len(mask):,} "
            f"({mask.mean() * 100:.3f}%), flagged={(~mask).sum():,}, finite_dc={np.isfinite(dc).sum():,}"
        )


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python examples/load_dataset.py <dataset_dir>")
    main(sys.argv[1])
