"""Bit-packed .npz dataset I/O, SHA-256 verification, and manifest management."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_json(path: str | Path, payload: dict[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")
    tmp.replace(target)


def atomic_save_npz(path: str | Path, **arrays: np.ndarray) -> str:
    """Atomically save compressed .npz arrays and return the file SHA-256 digest."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp")
    if tmp.exists():
        tmp.unlink()
    with tmp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    tmp.replace(target)
    return sha256_file(target)


def unpack_syndromes(x_packed: np.ndarray, num_detectors: int) -> np.ndarray:
    """Unpack little-endian bit-packed syndromes into uint8[N, num_detectors]."""
    return np.unpackbits(x_packed, axis=1, count=num_detectors, bitorder="little")


def load_shard(path: str | Path, *, unpack: bool = False, num_detectors: int | None = None) -> dict[str, np.ndarray]:
    """Load a single .npz shard (optionally unpacking syndromes)."""
    with np.load(Path(path), allow_pickle=False) as f:
        data = {key: f[key] for key in f.files}
    if unpack:
        if num_detectors is None:
            raise ValueError("num_detectors is required when unpack=True")
        data["x"] = unpack_syndromes(data["x"], num_detectors)
    return data


def verify_manifest(dataset_dir: str | Path) -> dict[str, Any]:
    """Verify every file listed in manifest.json against its recorded SHA-256 and size."""
    root = Path(dataset_dir)
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest.json in {root}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    checked = 0
    total_bytes = 0
    for entry in manifest.get("files", []):
        file_path = root / entry["path"]
        if not file_path.is_file():
            raise FileNotFoundError(f"Missing file listed in manifest: {file_path}")
        size = file_path.stat().st_size
        if "bytes" in entry and size != entry["bytes"]:
            raise ValueError(f"Size mismatch for {entry['path']}: got {size}, expected {entry['bytes']}")
        digest = sha256_file(file_path)
        if digest != entry["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {entry['path']}: got {digest}, expected {entry['sha256']}")
        checked += 1
        total_bytes += size
    return {"dataset_dir": str(root), "files_verified": checked, "total_bytes": total_bytes, "ok": True}
