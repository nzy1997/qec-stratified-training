"""Comprehensive unit and contract tests for qec-stratified-training."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from qec_stratified_training import (
    SCENES,
    FixedKDemSampler,
    TStratifiedDemSampler,
    design_candidates,
    evaluate_mwpm,
    generate_ilp_cleaned_shard,
    load_scene_circuit,
    load_scene_layout,
    load_scene_quota,
    load_shard,
    paired_ler_ci,
    sample_natural_dem,
    select_regmix_quota,
    verify_manifest,
)
from qec_stratified_training.cli import main as cli_main


def test_builtin_scenes_and_quotas() -> None:
    assert set(SCENES) == {"surface_d5_p001", "surface_d5_p005", "color_d7_p001", "surface_d7_p002"}
    for name, spec in SCENES.items():
        layout = load_scene_layout(name)
        assert layout.num_detectors == spec.num_detectors
        assert layout.num_mechanisms == spec.num_mechanisms
        quota = load_scene_quota(name)
        w = np.asarray(quota["weights"], dtype=np.float64)
        assert len(w) == spec.quota_levels
        assert np.isclose(w.sum(), 1.0, atol=1e-12)


def test_exact_conditional_fault_count_and_replay() -> None:
    layout = load_scene_layout("surface_d5_p001")
    sampler = FixedKDemSampler(layout, 13)
    orders = np.array([0, 1, 2, 3, 5, 8, 10, 13], dtype=np.int16)
    blk = sampler.draw(orders, np.random.default_rng(123))
    np.testing.assert_array_equal(np.bitwise_count(blk["history"]).sum(axis=1), orders)
    dx, dy, _ = layout.dem.compile_sampler(seed=99).sample(
        shots=len(orders), bit_packed=True, recorded_errors_to_replay=blk["history"]
    )
    np.testing.assert_array_equal(dx, np.packbits(blk["x"], axis=1, bitorder="little"))
    np.testing.assert_array_equal(dy[:, 0], blk["y"])


def test_regmix_surrogate_selection() -> None:
    pts = design_candidates(levels=14, n_candidates=28, seed=7)
    assert pts.shape == (28, 14)
    np.testing.assert_allclose(pts.sum(axis=1), 1.0)
    ks = np.arange(14, dtype=np.float64)
    fake_lers = 1e-4 * (1.0 + 0.1 * ((pts @ ks) - 8.0) ** 2)
    res = select_regmix_quota(pts, fake_lers, dev_shots=2_000_000, seed=11)
    w = np.asarray(res["weights"])
    assert w.shape == (14,) and np.isclose(w.sum(), 1.0)
    assert 5.0 < res["mean_k"] < 11.0


def test_3d_cnn_parameter_counts_and_forward() -> None:
    torch = pytest.importorskip("torch")
    from qec_stratified_training.model import build_decoder, count_parameters

    expected_params = {
        "surface_d5_p001": 670_593,
        "color_d7_p001": 1_004_097,
        "surface_d7_p002": 1_276_801,
    }
    for scene, expected in expected_params.items():
        net = build_decoder(scene, seed=0)
        assert count_parameters(net) == expected
        x = torch.zeros((4, SCENES[scene].num_detectors), dtype=torch.uint8)
        out = net(x)
        assert out.shape == (4,) and torch.isfinite(out).all()

    leaky = build_decoder("color_d7_p001", head_activation="leaky_relu", seed=0)
    assert count_parameters(leaky) == 1_004_097


def test_lr_schedule_loss_train_eval_and_paired_ci(tmp_path: Path) -> None:
    layout = load_scene_layout("surface_d5_p001")
    x_p, y, k = sample_natural_dem(layout, 256, seed=19)
    mwpm = evaluate_mwpm("surface_d5_p001", x_p, y, k)
    assert mwpm["num_shots"] == 256

    rng = np.random.default_rng(0)
    e_a = (rng.random((4, 1000)) < 0.01).astype(np.uint8)
    e_b = (rng.random((4, 1000)) < 0.05).astype(np.uint8)
    ci = paired_ler_ci(e_a, e_b, bonferroni=3)
    assert ci["mean_diff"] > 0 and ci["ci_low"] > 0

    torch = pytest.importorskip("torch")
    from qec_stratified_training.train import cosine_warmup_lr, focal_bce_loss, train_decoder

    assert np.isclose(cosine_warmup_lr(0), 3e-7)
    assert np.isclose(cosine_warmup_lr(999), 3e-4)
    assert np.isclose(cosine_warmup_lr(200_000), 3e-5)

    loss_val = focal_bce_loss(torch.zeros(8), torch.ones(8))
    assert torch.isfinite(loss_val) and loss_val.item() > 0

    test_npz = tmp_path / "mini_test.npz"
    np.savez_compressed(test_npz, x=x_p, y=y, k=k)
    summary = train_decoder(
        "surface_d5_p001", mode="regmix", steps=2, batch_size=16, block_steps=2,
        eval_every=2, seed=0, test_npz=test_npz, device="cpu", output_dir=tmp_path / "run",
    )
    assert summary["num_parameters"] == 670_593
    assert (tmp_path / "run/model_step2.pt").is_file()


def test_ilp_cleaner_and_cli_roundtrip(tmp_path: Path) -> None:
    circ = load_scene_circuit("surface_d5_p001")
    w = np.asarray(load_scene_quota("surface_d5_p001")["weights"], dtype=np.float64)
    arrays, stats = generate_ilp_cleaned_shard(circ, w, n_shots=256, seed=42, workers=1, chunk_size=128)
    assert arrays["x"].shape == (256, 15) and stats["rows"] == 256

    out_dir = tmp_path / "train_demo"
    cli_main([
        "generate-train", "--scene", "surface_d5_p001",
        "--shots", "256", "--shard-size", "128",
        "--ilp-clean", "--workers", "1", "--output", str(out_dir),
    ])
    assert verify_manifest(out_dir)["ok"]
    shard = load_shard(out_dir / "shards/train_0000.npz", unpack=True, num_detectors=120)
    assert shard["x"].shape == (128, 120)


def test_pss_exact_disjoint_mask_sampler() -> None:
    layout = load_scene_layout("surface_d5_p001")
    sampler = TStratifiedDemSampler(layout.dem, target_kbar=8.36, natural_frac=0.05)
    assert len(sampler.masks) == 9
    assert sorted(len(m.detectors) for m in sampler.masks) == [13, 13, 13, 13, 13, 13, 14, 14, 14]
    # Verify disjoint incident mechanism sets within every mask
    for plan in sampler.masks:
        flat = [m for grp in plan.groups for m in grp]
        assert len(flat) == len(set(flat))
    # Verify exact forced T_A(s) == t on conditional draws
    dets, obs, k_counts = sampler.sample_mask_t(mask_idx=0, t=4, n=64, seed=7)
    assert dets.shape == (64, layout.num_detectors)
    assert obs.shape == (64,) and k_counts.shape == (64,)
    assert np.all(dets[:, sampler.masks[0].detectors].sum(axis=1) == 4)
    assert np.all(k_counts >= 4)
    # Verify shuffled block output
    det_packed, y_blk, k_blk = sampler.sample_block(n_shots=256, seed=11, workers=1, pack_bits=True)
    assert det_packed.shape == (256, layout.packed_bytes)
    assert y_blk.shape == (256,) and k_blk.shape == (256,)


def test_mirrorq_validator_smoke(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    validator = repo_root / "mirrorq_validator" / "validator.py"
    env = dict(os.environ, QEC_VALIDATOR_SMOKE="1", PYTHONPATH=str(repo_root / "src"))

    desc = subprocess.run([sys.executable, str(validator), "describe"], capture_output=True, text=True, env=env, check=True)
    manifest = json.loads(desc.stdout)
    assert manifest["contract_version"] == "3" and manifest["self_test"] is True

    st_dir = tmp_path / "self_test"
    subprocess.run([sys.executable, str(validator), "self-test", "--job", str(st_dir)], env=env, check=True)
    st_res = json.loads((st_dir / "result.json").read_text())
    assert st_res["metrics"]["errors"] == 1

    job_dir = tmp_path / "gen_job"
    subprocess.run(
        [sys.executable, str(validator), "generate", "--task", "surface_d5_p001", "--view", "syndromes_packed", "--seed", "00", "--job", str(job_dir)],
        env=env, check=True,
    )
    (job_dir / "submission").mkdir(exist_ok=True)
    (job_dir / "submission" / "pred.bin").write_bytes(b"\x00" * (1024 // 8))
    subprocess.run([sys.executable, str(validator), "score", "--job", str(job_dir)], env=env, check=True)
    res = json.loads((job_dir / "result.json").read_text())
    assert "ler" in res["metrics"]
