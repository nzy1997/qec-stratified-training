"""Evaluation, MWPM reference scoring, per-K decomposition, and paired statistics."""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import t as student_t

from .circuits import SCENES, build_mwpm_matcher, load_scene_circuit


def evaluate_neural_decoder(
    net: Any,
    x_packed: np.ndarray,
    y: np.ndarray,
    k: np.ndarray,
    *,
    num_detectors: int,
    max_shots: int | None = None,
    batch_size: int = 8_192,
    device: Any = None,
) -> dict[str, Any]:
    """Evaluate a neural decoder on bit-packed syndromes using an all-zero fast path."""
    import torch

    net.eval()
    dev = next(net.parameters()).device if device is None else torch.device(device)
    n = len(y) if max_shots is None else min(int(max_shots), len(y))
    xp = x_packed[:n]
    ys = y[:n]
    ks = k[:n]

    preds = np.empty(n, dtype=np.uint8)
    zero_mask = ~np.any(xp, axis=1)
    with torch.inference_mode():
        if np.any(zero_mask):
            z_logit = float(net(torch.zeros((1, num_detectors), dtype=torch.uint8, device=dev))[0].item())
            preds[zero_mask] = np.uint8(1 if z_logit > 0.0 else 0)

        nz_idx = np.flatnonzero(~zero_mask)
        for lo in range(0, len(nz_idx), batch_size):
            idx = nz_idx[lo : lo + batch_size]
            unpacked = np.unpackbits(xp[idx], axis=1, count=num_detectors, bitorder="little")
            logits = net(torch.as_tensor(unpacked, dtype=torch.uint8, device=dev))
            preds[idx] = (logits > 0.0).to(torch.uint8).cpu().numpy()

    wrong = preds != ys
    errors = int(wrong.sum())
    max_k = int(ks.max()) if n else 0
    errors_by_k = np.bincount(ks[wrong], minlength=max_k + 1).astype(np.int64).tolist()
    shots_by_k = np.bincount(ks, minlength=max_k + 1).astype(np.int64).tolist()
    return {
        "num_shots": n,
        "errors": errors,
        "ler": float(errors / n) if n else 0.0,
        "prediction_ones": int(preds.sum()),
        "shots_by_k": shots_by_k,
        "errors_by_k": errors_by_k,
        "predictions": preds,
    }


def evaluate_mwpm(
    scene_name: str,
    x_packed: np.ndarray,
    y: np.ndarray,
    k: np.ndarray,
    *,
    max_shots: int | None = None,
    chunk_size: int = 100_000,
) -> dict[str, Any]:
    """Score the decomposed-DEM PyMatching MWPM reference on bit-packed test shots."""
    spec = SCENES[scene_name]
    if spec.reference_decoder != "mwpm":
        raise ValueError(f"Scene {scene_name} does not use MWPM reference decoding")
    matcher = build_mwpm_matcher(load_scene_circuit(scene_name))
    n = len(y) if max_shots is None else min(int(max_shots), len(y))
    preds = np.empty(n, dtype=np.uint8)
    for lo in range(0, n, chunk_size):
        hi = min(lo + chunk_size, n)
        unpacked = np.unpackbits(x_packed[lo:hi], axis=1, count=spec.num_detectors, bitorder="little")
        preds[lo:hi] = np.asarray(matcher.decode_batch(unpacked), dtype=np.uint8).reshape(-1)
    wrong = preds != y[:n]
    errors = int(wrong.sum())
    max_k = int(k[:n].max()) if n else 0
    return {
        "decoder": "mwpm",
        "scene": scene_name,
        "num_shots": n,
        "errors": errors,
        "ler": float(errors / n) if n else 0.0,
        "errors_by_k": np.bincount(k[:n][wrong], minlength=max_k + 1).astype(np.int64).tolist(),
    }


def paired_ler_ci(
    errors_a: np.ndarray,
    errors_b: np.ndarray,
    *,
    alpha: float = 0.05,
    bonferroni: int = 1,
) -> dict[str, float]:
    """Dual-paired (seed + shared test set) LER difference CI with Satterthwaite df.

    errors_a, errors_b: binary arrays of shape (n_seeds, n_shots) where 1 = error.
    Returns mean(LER_b - LER_a) > 0 when method A has lower error rate than B.
    """
    a = np.asarray(errors_a, dtype=np.float64)
    b = np.asarray(errors_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 2:
        raise ValueError("errors_a and errors_b must share shape (n_seeds, n_shots)")
    m, n = a.shape
    diff = b - a  # positive => A beats B
    per_seed = diff.mean(axis=1)
    mean_diff = float(per_seed.mean())

    var_seed = float(per_seed.var(ddof=1) / m) if m > 1 else 0.0
    mean_per_shot = diff.mean(axis=0)
    var_shot = float(mean_per_shot.var(ddof=1) / n) if n > 1 else 0.0
    total_var = max(var_seed, var_shot)
    se = float(np.sqrt(max(0.0, total_var)))

    if var_seed > 0.0 and var_shot > 0.0 and m > 1 and n > 1:
        df = (var_seed + var_shot) ** 2 / (var_seed ** 2 / (m - 1) + var_shot ** 2 / (n - 1))
    else:
        df = float(max(1, m - 1))

    eff_alpha = alpha / max(1, int(bonferroni))
    crit = float(student_t.ppf(1.0 - eff_alpha / 2.0, df))
    return {
        "mean_diff": mean_diff,
        "se": se,
        "df": float(df),
        "ci_low": mean_diff - crit * se,
        "ci_high": mean_diff + crit * se,
        "bonferroni": int(bonferroni),
    }
