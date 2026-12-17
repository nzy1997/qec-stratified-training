"""Unified CLI for data generation, HiGHS ILP cleaning, 3D-CNN training, and evaluation."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import time
from typing import Any

import highspy
import ldpc
import numpy as np
import pymatching
import stim

from .circuits import (
    SCENES,
    circuit_to_layout,
    load_custom_circuit,
    load_scene_circuit,
    load_scene_layout,
    load_scene_quota,
)
from .evaluate import evaluate_mwpm, evaluate_neural_decoder
from .ilp_cleaner import GAP, generate_ilp_cleaned_shard
from .io import atomic_save_npz, atomic_write_json, load_shard, sha256_file, verify_manifest
from .stratified import sample_natural_dem, sample_stratified_block


def _software_versions() -> dict[str, str]:
    versions = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "stim": stim.__version__,
        "pymatching": pymatching.__version__,
        "ldpc": getattr(ldpc, "__version__", "unknown"),
        "highs": highspy.Highs().version(),
    }
    try:
        import torch

        versions["torch"] = torch.__version__
    except ImportError:
        pass
    return versions


def _shard_seed(base_seed: int, shard_idx: int) -> int:
    payload = f"qec-stratified-data-v1:{base_seed}:{shard_idx}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")


def _export_circuit_artifacts(out_dir: Path, circuit: stim.Circuit, flatten_loops: bool) -> list[dict[str, Any]]:
    meta_dir = out_dir / "metadata"
    meta_dir.mkdir(parents=True, exist_ok=True)
    stim_path = meta_dir / "circuit.stim"
    dem_path = meta_dir / "model.dem"
    stim_path.write_text(str(circuit) + "\n", encoding="utf-8")
    dem = circuit.detector_error_model(
        decompose_errors=False,
        approximate_disjoint_errors=False,
        flatten_loops=flatten_loops,
    )
    dem_path.write_text(str(dem) + "\n", encoding="utf-8")
    return [
        {"path": "metadata/circuit.stim", "bytes": stim_path.stat().st_size, "sha256": sha256_file(stim_path)},
        {"path": "metadata/model.dem", "bytes": dem_path.stat().st_size, "sha256": sha256_file(dem_path)},
    ]


def cmd_list_scenes(_args: argparse.Namespace) -> None:
    for name, spec in SCENES.items():
        print(
            f"{name:18s} | {spec.family:29s} | d={spec.distance} r={spec.rounds} p={spec.target_p} | "
            f"det={spec.num_detectors:3d} mech={spec.num_mechanisms:4d} | test={spec.test_shots:,}"
        )


def cmd_generate_test(args: argparse.Namespace) -> None:
    spec = SCENES[args.scene]
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_shots = spec.test_shots if args.shots is None else int(args.shots)
    seed = spec.test_seed if args.seed is None else int(args.seed)

    t0 = time.monotonic()
    circuit = load_scene_circuit(spec.name)
    layout = load_scene_layout(spec.name)
    x_packed, y, k = sample_natural_dem(layout, n_shots, seed)
    test_path = out_dir / "test.npz"
    digest = atomic_save_npz(test_path, x=x_packed, y=y, k=k)
    elapsed = time.monotonic() - t0

    matched_paper_sha = None
    if args.shots is None and args.seed is None:
        matched_paper_sha = digest == spec.test_sha256
        if not matched_paper_sha and args.strict_sha:
            raise RuntimeError(
                f"Locked test SHA mismatch for {spec.name}: got {digest}, expected {spec.test_sha256}"
            )

    files = _export_circuit_artifacts(out_dir, circuit, spec.flatten_loops)
    files.append({"path": "test.npz", "bytes": test_path.stat().st_size, "sha256": digest})
    manifest = {
        "format_version": "1.0",
        "kind": "locked_test_set",
        "scene": spec.name,
        "description": spec.description,
        "num_shots": n_shots,
        "num_detectors": layout.num_detectors,
        "num_mechanisms": layout.num_mechanisms,
        "packed_bytes": layout.packed_bytes,
        "bitorder": "little",
        "target_p": spec.target_p,
        "seed": seed,
        "matched_paper_test_sha256": matched_paper_sha,
        "positive_labels": int(y.sum()),
        "k_counts": np.bincount(k).tolist(),
        "wall_seconds": round(elapsed, 2),
        "versions": _software_versions(),
        "files": files,
    }
    atomic_write_json(out_dir / "manifest.json", manifest)
    print(f"[{spec.name}] saved {n_shots:,} test shots to {test_path} ({test_path.stat().st_size / 1024**2:.1f} MB)")


def _run_train_generation(
    *,
    scene_name: str,
    description: str,
    circuit: stim.Circuit,
    flatten_loops: bool,
    weights: np.ndarray,
    use_mwpm: bool,
    n_shots: int,
    shard_size: int,
    seed: int,
    ilp_clean: bool,
    bp_max_iter: int,
    ilp_time_limit: float,
    gap: float,
    workers: int,
    out_dir: Path,
    resume: bool,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    shards_dir = out_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    weights = np.asarray(weights, dtype=np.float64)
    weights = weights / weights.sum()
    quota_path = out_dir / "metadata" / "quota.json"
    atomic_write_json(quota_path, {"scene": scene_name, "levels": len(weights), "weights": weights.tolist()})
    files = _export_circuit_artifacts(out_dir, circuit, flatten_loops)
    files.append({"path": "metadata/quota.json", "bytes": quota_path.stat().st_size, "sha256": sha256_file(quota_path)})

    n_shards = (n_shots + shard_size - 1) // shard_size
    total_flagged = total_nominated = total_unverified = 0
    total_k_counts = np.zeros(len(weights), dtype=np.int64)
    total_k_flagged = np.zeros(len(weights), dtype=np.int64)
    t_all = time.monotonic()
    layout = circuit_to_layout(circuit, flatten_loops=flatten_loops)

    for shard_idx in range(n_shards):
        rows = min(shard_size, n_shots - shard_idx * shard_size)
        s_seed = _shard_seed(seed, shard_idx)
        shard_rel = f"shards/train_{shard_idx:04d}.npz"
        shard_path = out_dir / shard_rel
        receipt_path = shards_dir / f"train_{shard_idx:04d}.stats.json"

        if resume and shard_path.is_file() and receipt_path.is_file():
            rec = json.loads(receipt_path.read_text(encoding="utf-8"))
            if rec.get("rows") == rows and rec.get("seed") == s_seed:
                digest = sha256_file(shard_path)
                files.append({"path": shard_rel, "bytes": shard_path.stat().st_size, "sha256": digest})
                total_flagged += rec.get("flagged", 0)
                total_nominated += rec.get("nominated", 0)
                total_unverified += rec.get("unverified", 0)
                total_k_counts += np.asarray(rec["k_counts"], dtype=np.int64)
                if "k_flagged" in rec:
                    total_k_flagged += np.asarray(rec["k_flagged"], dtype=np.int64)
                continue

        if ilp_clean:
            arrays, stats = generate_ilp_cleaned_shard(
                circuit, weights, rows, s_seed, flatten_loops=flatten_loops, use_mwpm=use_mwpm,
                bp_max_iter=bp_max_iter, ilp_time_limit=ilp_time_limit, gap=gap, workers=workers,
            )
            digest = atomic_save_npz(shard_path, **arrays)
            rec = {"shard": shard_idx, "path": shard_rel, "rows": rows, "seed": s_seed,
                   "bytes": shard_path.stat().st_size, "sha256": digest, **stats}
            total_flagged += stats["flagged"]
            total_nominated += stats["nominated"]
            total_unverified += stats["unverified"]
            total_k_counts += np.asarray(stats["k_counts"], dtype=np.int64)
            total_k_flagged += np.asarray(stats["k_flagged"], dtype=np.int64)
        else:
            t0 = time.monotonic()
            x_packed, y, k = sample_stratified_block(layout, rows, weights, s_seed)
            digest = atomic_save_npz(shard_path, x=x_packed, y=y, k=k)
            k_counts = np.bincount(k, minlength=len(weights)).tolist()
            rec = {"shard": shard_idx, "path": shard_rel, "rows": rows, "seed": s_seed,
                   "bytes": shard_path.stat().st_size, "sha256": digest,
                   "k_counts": k_counts, "wall_s": round(time.monotonic() - t0, 2)}
            total_k_counts += np.asarray(k_counts, dtype=np.int64)

        atomic_write_json(receipt_path, rec)
        files.append({"path": shard_rel, "bytes": rec["bytes"], "sha256": digest})

    manifest: dict[str, Any] = {
        "format_version": "1.0",
        "kind": "stratified_ilp_cleaned_train" if ilp_clean else "stratified_train",
        "scene": scene_name,
        "description": description,
        "num_shots": n_shots,
        "shard_size": shard_size,
        "num_shards": n_shards,
        "num_detectors": layout.num_detectors,
        "num_mechanisms": layout.num_mechanisms,
        "packed_bytes": layout.packed_bytes,
        "bitorder": "little",
        "base_seed": seed,
        "ilp_cleaned": bool(ilp_clean),
        "label_semantics": (
            "y stores the physical logical label Le. When ilp_cleaned=true, ilp_clean_mask and "
            "ilp_delta_c certify single-history minimum DEM cost gaps Delta c > ln(10) + tol via "
            "BP+OSD-0 screening + HiGHS MILP dual bounds (NOT exact logical MAP posteriors)."
        ),
        "k_counts": total_k_counts.tolist(),
        "wall_seconds": round(time.monotonic() - t_all, 2),
        "versions": _software_versions(),
        "files": files,
    }
    if ilp_clean:
        manifest["ilp_summary"] = {
            "gap_threshold": gap,
            "bp_max_iter": bp_max_iter,
            "ilp_time_limit_s": ilp_time_limit,
            "nominated": int(total_nominated),
            "flagged": int(total_flagged),
            "flagged_rate": total_flagged / n_shots if n_shots else 0.0,
            "unverified": int(total_unverified),
            "k_flagged": total_k_flagged.tolist(),
        }
    atomic_write_json(out_dir / "manifest.json", manifest)


def cmd_generate_train(args: argparse.Namespace) -> None:
    spec = SCENES[args.scene]
    circuit = load_scene_circuit(spec.name)
    weights = (
        np.asarray(json.loads(Path(args.quota).read_text(encoding="utf-8"))["weights"], dtype=np.float64)
        if args.quota is not None
        else np.asarray(load_scene_quota(spec.name)["weights"], dtype=np.float64)
    )
    _run_train_generation(
        scene_name=spec.name, description=spec.description, circuit=circuit,
        flatten_loops=spec.flatten_loops, weights=weights, use_mwpm=(spec.reference_decoder == "mwpm"),
        n_shots=int(args.shots), shard_size=int(args.shard_size), seed=int(args.seed),
        ilp_clean=bool(args.ilp_clean), bp_max_iter=int(args.bp_max_iter),
        ilp_time_limit=float(args.ilp_time_limit), gap=float(args.gap),
        workers=int(args.workers), out_dir=Path(args.output), resume=bool(args.resume),
    )


def cmd_generate_custom(args: argparse.Namespace) -> None:
    circuit, _ = load_custom_circuit(args.stim, flatten_loops=not args.no_flatten_loops)
    weights = np.asarray(json.loads(Path(args.quota).read_text(encoding="utf-8"))["weights"], dtype=np.float64)
    _run_train_generation(
        scene_name=args.name or Path(args.stim).stem,
        description=f"Custom Stim circuit ({Path(args.stim).name})",
        circuit=circuit, flatten_loops=not args.no_flatten_loops, weights=weights, use_mwpm=bool(args.mwpm),
        n_shots=int(args.shots), shard_size=int(args.shard_size), seed=int(args.seed),
        ilp_clean=bool(args.ilp_clean), bp_max_iter=int(args.bp_max_iter),
        ilp_time_limit=float(args.ilp_time_limit), gap=float(args.gap),
        workers=int(args.workers), out_dir=Path(args.output), resume=bool(args.resume),
    )


def cmd_train(args: argparse.Namespace) -> None:
    from .train import train_decoder

    weights = (
        np.asarray(json.loads(Path(args.quota).read_text(encoding="utf-8"))["weights"], dtype=np.float64)
        if args.quota is not None else None
    )
    summary = train_decoder(
        args.scene,
        mode=args.mode,
        fixed_q=args.fixed_q,
        quota_weights=weights,
        steps=int(args.steps),
        batch_size=int(args.batch_size),
        block_steps=int(args.block_steps),
        eval_every=int(args.eval_every),
        seed=int(args.seed),
        loss_name=args.loss,
        head_activation=args.head_activation,
        test_npz=args.test_npz,
        eval_shots=args.eval_shots,
        device=args.device,
        output_dir=args.output,
    )
    print(json.dumps(summary, indent=2))


def cmd_eval(args: argparse.Namespace) -> None:
    spec = SCENES[args.scene]
    data = load_shard(args.test_npz)
    if args.mwpm:
        res = evaluate_mwpm(spec.name, data["x"], data["y"], data["k"], max_shots=args.max_shots)
        print(json.dumps(res, indent=2))
        return
    if args.checkpoint is None:
        raise SystemExit("Provide --checkpoint <path.pt> or --mwpm")
    import torch

    from .model import build_decoder

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    state_dict = ckpt.get("state_dict") or ckpt.get("model") or ckpt
    head_act = ckpt.get("head_activation", args.head_activation)
    dev = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    net = build_decoder(spec.name, head_activation=head_act).to(dev)
    net.load_state_dict(state_dict, strict=True)
    res = evaluate_neural_decoder(
        net, data["x"], data["y"], data["k"],
        num_detectors=spec.num_detectors, max_shots=args.max_shots, device=dev,
    )
    out = {k: v for k, v in res.items() if k != "predictions"}
    print(json.dumps(out, indent=2))


def cmd_verify(args: argparse.Namespace) -> None:
    print(json.dumps(verify_manifest(args.dataset_dir), indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qec-stratified-training",
        description="Stratified QEC training data generation, HiGHS ILP cleaning, 3D-CNN training, and evaluation.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list-scenes", help="List built-in paper scenes.").set_defaults(func=cmd_list_scenes)

    p_test = sub.add_parser("generate-test", help="Generate a locked target-noise benchmark test set.")
    p_test.add_argument("--scene", required=True, choices=sorted(SCENES))
    p_test.add_argument("--output", required=True)
    p_test.add_argument("--shots", type=int, default=None)
    p_test.add_argument("--seed", type=int, default=None)
    p_test.add_argument("--strict-sha", action="store_true")
    p_test.set_defaults(func=cmd_generate_test)

    p_train_data = sub.add_parser("generate-train", help="Generate stratified / ILP-cleaned training shards.")
    p_train_data.add_argument("--scene", required=True, choices=sorted(SCENES))
    p_train_data.add_argument("--shots", type=int, required=True)
    p_train_data.add_argument("--output", required=True)
    p_train_data.add_argument("--quota", type=str, default=None)
    p_train_data.add_argument("--shard-size", type=int, default=256_000)
    p_train_data.add_argument("--seed", type=int, default=20261216)
    p_train_data.add_argument("--ilp-clean", action="store_true")
    p_train_data.add_argument("--bp-max-iter", type=int, default=50)
    p_train_data.add_argument("--ilp-time-limit", type=float, default=0.25)
    p_train_data.add_argument("--gap", type=float, default=GAP)
    p_train_data.add_argument("--workers", type=int, default=8)
    p_train_data.add_argument("--resume", action="store_true")
    p_train_data.set_defaults(func=cmd_generate_train)

    p_custom = sub.add_parser("generate-custom", help="Generate stratified / ILP-cleaned data from any .stim file.")
    p_custom.add_argument("--stim", required=True)
    p_custom.add_argument("--quota", required=True)
    p_custom.add_argument("--shots", type=int, required=True)
    p_custom.add_argument("--output", required=True)
    p_custom.add_argument("--name", type=str, default=None)
    p_custom.add_argument("--shard-size", type=int, default=256_000)
    p_custom.add_argument("--seed", type=int, default=20261216)
    p_custom.add_argument("--ilp-clean", action="store_true")
    p_custom.add_argument("--mwpm", action="store_true")
    p_custom.add_argument("--no-flatten-loops", action="store_true")
    p_custom.add_argument("--bp-max-iter", type=int, default=50)
    p_custom.add_argument("--ilp-time-limit", type=float, default=0.25)
    p_custom.add_argument("--gap", type=float, default=GAP)
    p_custom.add_argument("--workers", type=int, default=8)
    p_custom.add_argument("--resume", action="store_true")
    p_custom.set_defaults(func=cmd_generate_custom)

    p_tr = sub.add_parser("train", help="Train a 3D-CNN neural decoder under a fixed optimizer-update budget.")
    p_tr.add_argument("--scene", required=True, choices=sorted(SCENES))
    p_tr.add_argument("--mode", default="regmix", choices=("regmix", "natural", "fixed_q"))
    p_tr.add_argument("--fixed-q", type=float, default=None)
    p_tr.add_argument("--quota", type=str, default=None)
    p_tr.add_argument("--steps", type=int, default=10_000)
    p_tr.add_argument("--batch-size", type=int, default=256)
    p_tr.add_argument("--block-steps", type=int, default=1_000)
    p_tr.add_argument("--eval-every", type=int, default=5_000)
    p_tr.add_argument("--seed", type=int, default=0)
    p_tr.add_argument("--loss", default="bce", choices=("bce", "focal"))
    p_tr.add_argument("--head-activation", default="gelu", choices=("gelu", "leaky_relu"))
    p_tr.add_argument("--test-npz", type=str, default=None)
    p_tr.add_argument("--eval-shots", type=int, default=None)
    p_tr.add_argument("--device", type=str, default=None)
    p_tr.add_argument("--output", type=str, default=None)
    p_tr.set_defaults(func=cmd_train)

    p_ev = sub.add_parser("eval", help="Evaluate a trained checkpoint or MWPM reference on a test .npz.")
    p_ev.add_argument("--scene", required=True, choices=sorted(SCENES))
    p_ev.add_argument("--test-npz", required=True)
    p_ev.add_argument("--checkpoint", type=str, default=None)
    p_ev.add_argument("--mwpm", action="store_true")
    p_ev.add_argument("--head-activation", default="gelu", choices=("gelu", "leaky_relu"))
    p_ev.add_argument("--max-shots", type=int, default=None)
    p_ev.add_argument("--device", type=str, default=None)
    p_ev.set_defaults(func=cmd_eval)

    p_ver = sub.add_parser("verify", help="Verify SHA-256 checksums of an exported dataset directory.")
    p_ver.add_argument("--dataset-dir", required=True)
    p_ver.set_defaults(func=cmd_verify)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
