#!/usr/bin/env python3
"""MirrorQ Validator Contract v3 for low-noise QEC stratified-training benchmarks.

Supports:
  - describe
  - generate --task <task_id> --view <view_id> --seed <hex> --job <dir>
  - score --job <dir>
  - self-test --job <dir>
  - artifact --task <task_id> --artifact <artifact_id> --job <dir>

Set QEC_VALIDATOR_DATA_DIR to the directory containing:
  test/<scene>/test.npz   (the 4 paper-locked test sets)
  test/<scene>/metadata/{circuit.stim,model.dem}
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import struct
import sys
import tarfile
from typing import Any

import numpy as np

from qec_stratified_training.circuits import SCENES, load_scene_circuit, load_scene_layout
from qec_stratified_training.stratified import sample_natural_dem

VALIDATOR_NAME = "qec-stratified-training"
VALIDATOR_VERSION = "1.0.0"
VIEW_ID = "syndromes_packed"
SUBMISSION_FILENAME = "pred.bin"

REPO_URL = "https://github.com/nzy1997/qec-stratified-training"
LICENSE_URL = f"{REPO_URL}/blob/main/LICENSE"

# Deterministic 1024-shot sample fixture seeds for preflight artifacts
SAMPLE_SHOTS = 1024


def _data_dir() -> Path | None:
    raw = os.getenv("QEC_VALIDATOR_DATA_DIR", "").strip()
    if raw:
        p = Path(raw)
        if p.is_dir():
            return p
    default = Path("/data")
    return default if default.is_dir() else None


def _is_smoke_mode() -> bool:
    return os.getenv("QEC_VALIDATOR_SMOKE", "").strip() in ("1", "true", "yes")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _gzip_deterministic(data: bytes) -> bytes:
    return gzip.compress(data, compresslevel=6, mtime=0)


def _load_task_arrays(task_id: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, str, str]:
    spec = SCENES[task_id]
    data_dir = _data_dir()
    if data_dir is not None and not _is_smoke_mode():
        tdir = data_dir / "test" / task_id
        npz_path = tdir / "test.npz"
        if npz_path.is_file():
            with np.load(npz_path, allow_pickle=False) as f:
                x, y, k = f["x"], f["y"], f["k"]
            stim_text = (tdir / "metadata" / "circuit.stim").read_text(encoding="utf-8")
            dem_text = (tdir / "metadata" / "model.dem").read_text(encoding="utf-8")
            return x, y, k, stim_text, dem_text

    # Deterministic fallback (smoke mode or when /data is not mounted)
    n_shots = SAMPLE_SHOTS if _is_smoke_mode() else spec.test_shots
    circ = load_scene_circuit(task_id)
    layout = load_scene_layout(task_id)
    x, y, k = sample_natural_dem(layout, n_shots, spec.test_seed)
    stim_text = str(circ) + "\n"
    dem_text = str(layout.dem) + "\n"
    return x, y, k, stim_text, dem_text


def _public_files_for_task(task_id: str) -> tuple[dict[str, bytes], dict[str, bytes]]:
    spec = SCENES[task_id]
    x, y, k, stim_text, dem_text = _load_task_arrays(task_id)
    n_shots = int(len(y))
    meta = {
        "task_id": task_id,
        "view_id": VIEW_ID,
        "family": spec.family,
        "distance": spec.distance,
        "rounds": spec.rounds,
        "target_p": spec.target_p,
        "num_shots": n_shots,
        "num_detectors": spec.num_detectors,
        "packed_bytes": int(x.shape[1]),
        "bitorder": "little",
        "submission_format": (
            f"Raw little-endian bit-packed uint8 bytes in {SUBMISSION_FILENAME}: "
            f"exact length {(n_shots + 7) // 8} bytes; trailing padding bits must be 0."
        ),
    }
    public_files = {
        "metadata.json": (json.dumps(meta, indent=2, sort_keys=True) + "\n").encode("utf-8"),
        "circuit.stim": stim_text.encode("utf-8"),
        "model.dem": dem_text.encode("utf-8"),
        "syndromes.bin.gz": _gzip_deterministic(np.ascontiguousarray(x, dtype=np.uint8).tobytes()),
    }
    task_names = tuple(SCENES.keys())
    private_files = {
        "scoring_key.bin": struct.pack("<II", task_names.index(task_id), n_shots),
        "labels.bin.gz": _gzip_deterministic(np.ascontiguousarray(y, dtype=np.uint8).tobytes()),
        "fault_counts.bin.gz": _gzip_deterministic(np.ascontiguousarray(k, dtype=np.int16).tobytes()),
    }
    return public_files, private_files


def _dataset_fingerprint(public_files: dict[str, bytes]) -> str:
    hashes = {name: _sha256_bytes(blob) for name, blob in public_files.items()}
    canonical = json.dumps(hashes, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
    return _sha256_bytes(canonical)


def _cached_fingerprints() -> dict[str, str]:
    data_dir = _data_dir()
    if data_dir is not None and not _is_smoke_mode():
        fp_file = data_dir / "validator_fingerprints.json"
        if fp_file.is_file():
            return json.loads(fp_file.read_text(encoding="utf-8"))
    out = {}
    for task_id in SCENES:
        pub, _ = _public_files_for_task(task_id)
        out[task_id] = _dataset_fingerprint(pub)
    return out


def _task_artifacts(task_id: str) -> list[dict[str, Any]]:
    return [
        {
            "artifact_id": "format_guide",
            "label": "Format guide",
            "filename": f"{task_id}_format_guide.md",
            "media_type": "text/markdown",
            "role": "guide",
            "description": "Input layout, bit-packing order, and submission byte-format specification.",
        },
        {
            "artifact_id": "preflight_sample",
            "label": "Preflight sample (1024 shots)",
            "filename": f"{task_id}_sample.tar",
            "media_type": "application/x-tar",
            "role": "sample",
            "description": "Small 1,024-shot dataset archive matching the exact formal input structure.",
        },
        {
            "artifact_id": "preflight_checker",
            "label": "Preflight format checker",
            "filename": "check_submission.py",
            "media_type": "text/x-python",
            "role": "checker",
            "description": "Standalone Python checker verifying pred.bin byte length and zero padding bits.",
        },
    ]


def build_manifest() -> dict[str, Any]:
    fps = _cached_fingerprints()

    def task_entry(task_id: str, s_val: float, timeout_s: int) -> dict[str, Any]:
        return {
            "task_id": task_id,
            "benchmark_version": VALIDATOR_VERSION,
            "program_timeout_seconds": timeout_s,
            "s": s_val,
            "views": [VIEW_ID],
            "execution_modes": ["local"],
            "dataset_mode": "fixed",
            "dataset_sha256": fps[task_id],
            "input_visibility": "downloadable",
            "artifacts": _task_artifacts(task_id),
            "preflight": {
                "sample_artifact_id": "preflight_sample",
                "checker_artifact_id": "preflight_checker",
            },
        }

    return {
        "contract_version": "3",
        "public_contract_version": "1",
        "name": VALIDATOR_NAME,
        "version": VALIDATOR_VERSION,
        "description": (
            "Low-noise circuit-level QEC neural decoding benchmark on locked 10M/20M shared test sets "
            "across rotated surface codes (d=5, d=7) and color codes (d=7)."
        ),
        "featured_task": {"id": f"{VALIDATOR_NAME}/surface_d5_p001", "version": VALIDATOR_VERSION},
        "self_test": True,
        "resources": [
            {
                "label": "GitHub Code, RegMix Quotas & ILP Cleaner",
                "url": REPO_URL,
                "description": "Full open-source generator, HiGHS ILP cleaner, 3D-CNN architecture, and training code.",
            },
        ],
        "usage_terms": {
            "label": "Apache-2.0 (code) / CC BY 4.0 (datasets)",
            "url": LICENSE_URL,
        },
        "views": [
            {
                "view_id": VIEW_ID,
                "label": "Bit-packed syndromes",
                "description": (
                    "Little-endian bit-packed detector syndromes (syndromes.bin.gz) together with "
                    "circuit.stim, unsplit model.dem, and metadata.json."
                ),
            }
        ],
        "problems": [
            {
                "problem_id": "surface_memory_d5",
                "title": "Rotated Surface Code Memory-Z (d=5, r=5)",
                "input_description": "20,000,000 locked target-noise circuit-level shots (120 detectors, 15 packed bytes/shot).",
                "display": {
                    "family": "surface_code:rotated_memory_z",
                    "distance": 5,
                    "rounds": 5,
                    "dataset_source": "Ni & Liu (2026) locked 20M test sets",
                    "dataset_version": "v1.0",
                    "p": [0.001, 0.005],
                },
                "sweep_key": "p",
                "submission": {"filename": SUBMISSION_FILENAME, "media_type": "application/octet-stream"},
                "tasks": [
                    task_entry("surface_d5_p001", 0.001, 7200),
                    task_entry("surface_d5_p005", 0.005, 7200),
                ],
            },
            {
                "problem_id": "color_memory_d7",
                "title": "Color Code Memory-XYZ (d=7, r=7)",
                "input_description": "20,000,000 locked target-noise circuit-level shots (126 detectors, 16 packed bytes/shot).",
                "display": {
                    "family": "color_code:memory_xyz",
                    "distance": 7,
                    "rounds": 7,
                    "dataset_source": "Ni & Liu (2026) locked 20M test set",
                    "dataset_version": "v1.0",
                    "p": [0.001],
                },
                "sweep_key": "p",
                "submission": {"filename": SUBMISSION_FILENAME, "media_type": "application/octet-stream"},
                "tasks": [
                    task_entry("color_d7_p001", 0.001, 7200),
                ],
            },
            {
                "problem_id": "surface_memory_d7",
                "title": "Rotated Surface Code Memory-Z (d=7, r=7)",
                "input_description": "10,000,000 locked target-noise circuit-level shots (336 detectors, 42 packed bytes/shot).",
                "display": {
                    "family": "surface_code:rotated_memory_z",
                    "distance": 7,
                    "rounds": 7,
                    "dataset_source": "Ni & Liu (2026) locked 10M test set",
                    "dataset_version": "v1.0",
                    "p": [0.002],
                },
                "sweep_key": "p",
                "submission": {"filename": SUBMISSION_FILENAME, "media_type": "application/octet-stream"},
                "tasks": [
                    task_entry("surface_d7_p002", 0.002, 7200),
                ],
            },
        ],
        "publish_conformance_pairs": [
            {"task_id": "surface_d5_p001", "view_id": VIEW_ID},
        ],
        "primary_metric": {
            "name": "ler",
            "label": "Logical Error Rate",
            "direction": "lower_is_better",
            "description": "Fraction of shots where predicted logical flip differs from the physical label y = Le.",
            "unit": "unitless",
        },
        "metrics": [
            {
                "name": "errors",
                "label": "Logical Errors",
                "direction": "lower_is_better",
                "description": "Total number of logical decoding errors across the locked test set.",
                "unit": "shots",
            }
        ],
        "leaderboard": {
            "ranking": [
                {"source": {"type": "metric", "name": "ler"}, "direction": "ascending"},
                {"source": {"type": "platform", "field": "runtime_seconds"}, "direction": "ascending"},
            ],
            "columns": [
                {"column_id": "rank", "label": "", "sources": [{"type": "platform", "field": "rank"}], "format": {"type": "integer"}},
                {"column_id": "solver", "label": "Decoder", "sources": [{"type": "platform", "field": "registered_name"}], "format": {"type": "text"}},
                {
                    "column_id": "ler",
                    "label": "LER",
                    "sources": [{"type": "metric", "name": "ler"}],
                    "format": {"type": "number", "notation": "scientific", "precision": {"mode": "significant_digits", "digits": 4}},
                },
                {"column_id": "errors", "label": "Errors", "sources": [{"type": "metric", "name": "errors"}], "format": {"type": "integer"}},
            ],
            "details": [
                {"detail_id": "username", "label": "Author", "sources": [{"type": "platform", "field": "username"}], "format": {"type": "text"}},
                {"detail_id": "device", "label": "Device", "sources": [{"type": "platform", "field": "device_name"}], "format": {"type": "text"}},
                {"detail_id": "shots", "label": "Test Shots", "sources": [{"type": "detail", "name": "num_shots"}], "format": {"type": "integer"}},
                {"detail_id": "reference_url", "label": "Source", "sources": [{"type": "platform", "field": "reference_url"}], "format": {"type": "link"}},
            ],
        },
    }


def _write_error(job_dir: Path, message: str) -> None:
    (job_dir / "error.json").write_text(json.dumps({"message": message}) + "\n", encoding="utf-8")


def cmd_describe(_args: argparse.Namespace) -> int:
    print(json.dumps(build_manifest(), indent=2))
    return 0


def cmd_generate(args: argparse.Namespace) -> int:
    if args.task not in SCENES:
        raise ValueError(f"Unknown task {args.task!r}")
    if args.view != VIEW_ID:
        raise ValueError(f"Unknown view {args.view!r}")
    job_dir = Path(args.job)
    pub_dir = job_dir / "public"
    priv_dir = job_dir / "private"
    pub_dir.mkdir(parents=True, exist_ok=True)
    priv_dir.mkdir(parents=True, exist_ok=True)

    public_files, private_files = _public_files_for_task(args.task)
    for name, blob in public_files.items():
        (pub_dir / name).write_bytes(blob)
    for name, blob in private_files.items():
        (priv_dir / name).write_bytes(blob)
    return 0


def _score_job(job_dir: Path) -> int:
    priv_dir = job_dir / "private"
    sub_path = job_dir / "submission" / SUBMISSION_FILENAME
    task_idx, n_shots = struct.unpack("<II", (priv_dir / "scoring_key.bin").read_bytes())
    task_id_str = tuple(SCENES.keys())[task_idx]
    expected_bytes = (n_shots + 7) // 8

    if not sub_path.is_file():
        _write_error(job_dir, f"Missing submission file {SUBMISSION_FILENAME}")
        return 2
    raw = sub_path.read_bytes()
    if len(raw) != expected_bytes:
        _write_error(job_dir, f"{SUBMISSION_FILENAME} has {len(raw)} bytes, expected {expected_bytes} for {n_shots} shots")
        return 2
    rem = n_shots % 8
    if rem and (raw[-1] >> rem):
        _write_error(job_dir, f"{SUBMISSION_FILENAME} has nonzero trailing padding bits")
        return 2

    packed = np.frombuffer(raw, dtype=np.uint8)
    preds = np.unpackbits(packed, bitorder="little")[:n_shots]
    y = np.frombuffer(gzip.decompress((priv_dir / "labels.bin.gz").read_bytes()), dtype=np.uint8)
    k = np.frombuffer(gzip.decompress((priv_dir / "fault_counts.bin.gz").read_bytes()), dtype=np.int16)

    wrong = preds != y
    errors = int(wrong.sum())
    ler = float(errors / n_shots)
    max_k = int(k.max()) if n_shots else 0
    errors_by_k = np.bincount(k[wrong], minlength=max_k + 1).astype(np.int64).tolist()

    result = {
        "metrics": {"ler": ler, "errors": errors},
        "details": {
            "task_id": task_id_str,
            "num_shots": n_shots,
            "prediction_ones": int(preds.sum()),
            "errors_by_k": errors_by_k,
        },
    }
    (job_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return 0


def cmd_score(args: argparse.Namespace) -> int:
    return _score_job(Path(args.job))


def cmd_self_test(args: argparse.Namespace) -> int:
    job_dir = Path(args.job)
    priv_dir = job_dir / "private"
    sub_dir = job_dir / "submission"
    priv_dir.mkdir(parents=True, exist_ok=True)
    sub_dir.mkdir(parents=True, exist_ok=True)

    # Known-valid 128-shot fixture kept strictly inside private/ & submission/
    n = 128
    y = np.zeros(n, dtype=np.uint8)
    y[5] = 1
    k = np.full(n, 2, dtype=np.int16)
    k[5] = 4
    preds = np.zeros(n, dtype=np.uint8)  # 1 error out of 128 => ler = 1/128
    (priv_dir / "scoring_key.bin").write_bytes(struct.pack("<II", 0, n))
    (priv_dir / "labels.bin.gz").write_bytes(_gzip_deterministic(y.tobytes()))
    (priv_dir / "fault_counts.bin.gz").write_bytes(_gzip_deterministic(k.tobytes()))
    (sub_dir / SUBMISSION_FILENAME).write_bytes(np.packbits(preds, bitorder="little").tobytes())
    return _score_job(job_dir)


def _make_sample_tar(task_id: str) -> bytes:
    spec = SCENES[task_id]
    circ = load_scene_circuit(task_id)
    layout = load_scene_layout(task_id)
    x, _, _ = sample_natural_dem(layout, SAMPLE_SHOTS, spec.test_seed ^ 0x5A5A)
    meta = {
        "task_id": task_id,
        "view_id": VIEW_ID,
        "num_shots": SAMPLE_SHOTS,
        "num_detectors": spec.num_detectors,
        "packed_bytes": int(x.shape[1]),
        "bitorder": "little",
        "sample_only": True,
    }
    files = {
        "metadata.json": (json.dumps(meta, indent=2, sort_keys=True) + "\n").encode("utf-8"),
        "circuit.stim": (str(circ) + "\n").encode("utf-8"),
        "model.dem": (str(layout.dem) + "\n").encode("utf-8"),
        "syndromes.bin.gz": _gzip_deterministic(np.ascontiguousarray(x, dtype=np.uint8).tobytes()),
    }
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for name in sorted(files):
            blob = files[name]
            info = tarfile.TarInfo(name=name)
            info.size = len(blob)
            info.mtime = 0
            info.mode = 0o644
            tf.addfile(info, io.BytesIO(blob))
    return buf.getvalue()


CHECKER_SCRIPT = '''#!/usr/bin/env python3
"""Preflight format checker for qec-stratified-training MirrorQ submissions."""
import json
from pathlib import Path
import sys


def main() -> int:
    if len(sys.argv) != 3:
        print("Usage: check_submission.py <sample_dir> <pred.bin>", file=sys.stderr)
        return 2
    sample_dir, pred_path = Path(sys.argv[1]), Path(sys.argv[2])
    meta = json.loads((sample_dir / "metadata.json").read_text(encoding="utf-8"))
    n_shots = int(meta["num_shots"])
    expected = (n_shots + 7) // 8
    raw = pred_path.read_bytes()
    if len(raw) != expected:
        print(f"Expected {expected} bytes for {n_shots} shots, got {len(raw)}", file=sys.stderr)
        return 1
    rem = n_shots % 8
    if rem and (raw[-1] >> rem):
        print("Nonzero trailing padding bits detected", file=sys.stderr)
        return 1
    print(f"OK: {pred_path.name} matches {n_shots} shots ({expected} bytes).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def cmd_artifact(args: argparse.Namespace) -> int:
    if args.task not in SCENES:
        raise ValueError(f"Unknown task {args.task!r}")
    spec = SCENES[args.task]
    pub_dir = Path(args.job) / "public"
    pub_dir.mkdir(parents=True, exist_ok=True)
    art_path = pub_dir / "artifact"
    prov_path = pub_dir / "provenance.json"

    if args.artifact == "format_guide":
        guide = (
            f"# {args.task} Format Guide\n\n"
            f"- Circuit family: `{spec.family}` (`d={spec.distance}`, `r={spec.rounds}`, `p={spec.target_p}`)\n"
            f"- Input files: `metadata.json`, `circuit.stim`, `model.dem`, `syndromes.bin.gz`\n"
            f"- Unpacking syndromes in Python:\n"
            f"  ```python\n"
            f"  import gzip, json, numpy as np\n"
            f"  meta = json.loads(open('metadata.json').read())\n"
            f"  raw = gzip.decompress(open('syndromes.bin.gz', 'rb').read())\n"
            f"  x_packed = np.frombuffer(raw, dtype=np.uint8).reshape(meta['num_shots'], meta['packed_bytes'])\n"
            f"  x = np.unpackbits(x_packed, axis=1, count=meta['num_detectors'], bitorder='little')\n"
            f"  ```\n"
            f"- Submission: write little-endian bit-packed predictions `np.packbits(preds.astype(np.uint8), bitorder='little').tobytes()` "
            f"to `{SUBMISSION_FILENAME}`.\n"
            f"- Training code & RegMix + ILP datasets: {REPO_URL}\n"
        )
        art_path.write_text(guide, encoding="utf-8")
    elif args.artifact == "preflight_sample":
        art_path.write_bytes(_make_sample_tar(args.task))
    elif args.artifact == "preflight_checker":
        art_path.write_text(CHECKER_SCRIPT, encoding="utf-8")
    else:
        raise ValueError(f"Unknown artifact_id {args.artifact!r}")

    provenance = {
        "validator": VALIDATOR_NAME,
        "version": VALIDATOR_VERSION,
        "task_id": args.task,
        "artifact_id": args.artifact,
        "source": REPO_URL,
    }
    prov_path.write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog=VALIDATOR_NAME)
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("describe").set_defaults(func=cmd_describe)

    p_gen = sub.add_parser("generate")
    p_gen.add_argument("--task", required=True)
    p_gen.add_argument("--view", required=True)
    p_gen.add_argument("--seed", required=True)
    p_gen.add_argument("--job", required=True)
    p_gen.set_defaults(func=cmd_generate)

    p_sc = sub.add_parser("score")
    p_sc.add_argument("--job", required=True)
    p_sc.set_defaults(func=cmd_score)

    p_st = sub.add_parser("self-test")
    p_st.add_argument("--job", required=True)
    p_st.set_defaults(func=cmd_self_test)

    p_art = sub.add_parser("artifact")
    p_art.add_argument("--task", required=True)
    p_art.add_argument("--artifact", required=True)
    p_art.add_argument("--job", required=True)
    p_art.set_defaults(func=cmd_artifact)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
