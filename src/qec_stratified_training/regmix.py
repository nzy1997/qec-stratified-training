"""RegMix Gaussian-kernel surrogate quota selection and candidate design."""
from __future__ import annotations

from itertools import combinations

import numpy as np


def design_candidates(levels: int, n_candidates: int = 28, seed: int = 20261201) -> np.ndarray:
    """Construct baseline-free simplex proposals (uniform, spikes, windows, max-min Dirichlet)."""
    rng = np.random.default_rng(int(seed))
    support = np.arange(levels)
    points: list[np.ndarray] = [np.full(levels, 1.0 / levels, dtype=np.float64)]

    for k in np.round(np.linspace(0, levels - 1, min(15, levels))).astype(int):
        w = np.zeros(levels, dtype=np.float64)
        w[k] = 0.6
        if levels >= 5:
            w[rng.choice(support[support != k], 4, replace=False)] = 0.1
        else:
            w[support != k] = 0.4 / max(1, levels - 1)
        points.append(w)

    if levels >= 5:
        step = max(1, (levels - 5) // 5)
        for start in range(0, levels - 4, step):
            if len(points) >= n_candidates - 5:
                break
            w = np.zeros(levels, dtype=np.float64)
            w[start : start + 5] = 0.2
            points.append(w)

    pool = np.vstack([rng.dirichlet(np.full(levels, conc), 2048) for conc in (0.4, 1.0, 3.0)])
    pool = pool[pool.max(axis=1) <= 0.58]
    while len(points) < n_candidates:
        d2 = ((pool[:, None, :] - np.asarray(points)[None, :, :]) ** 2).sum(axis=2)
        points.append(pool[int(d2.min(axis=1).argmax())])
    return np.asarray(points[:n_candidates], dtype=np.float64)


def fit_gaussian_kernel(
    points: np.ndarray,
    values: np.ndarray,
    proposals: np.ndarray,
    bandwidth: float,
    *,
    ridge: float = 0.1,
) -> np.ndarray:
    """Predict smoothed log-LER via ridge-regularized Gaussian kernel regression."""
    def kernel(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        d2 = ((a[:, None] - b[None, :]) ** 2).sum(axis=2)
        return np.exp(-d2 / (2.0 * bandwidth ** 2))

    mean = float(values.mean())
    coef = np.linalg.solve(kernel(points, points) + ridge * np.eye(len(points)), values - mean)
    return mean + kernel(proposals, points) @ coef


def select_regmix_quota(
    points: np.ndarray,
    dev_lers: np.ndarray,
    dev_shots: int,
    *,
    seed: int = 20261202,
    top_k: int = 50,
) -> dict[str, object]:
    """Fit a RegMix surrogate on observed proposals and average the top-k local predictions."""
    points = np.asarray(points, dtype=np.float64)
    dev_lers = np.asarray(dev_lers, dtype=np.float64)
    if points.ndim != 2 or dev_lers.shape != (len(points),):
        raise ValueError("points must have shape (n_proposals, levels) matching dev_lers")

    rng = np.random.default_rng(int(seed))
    levels = points.shape[1]
    bandwidth = float(np.median([np.linalg.norm(a - b) for a, b in combinations(points, 2)]))
    values = np.log(dev_lers + 0.5 / dev_shots)

    top = np.argsort(dev_lers)[: min(6, len(points))]
    global_pool = np.vstack([rng.dirichlet(np.full(levels, conc), 3000) for conc in (0.22, 0.6, 2.0, 6.0)])
    internal = rng.dirichlet(np.full(len(points), 0.18), 14_000) @ points
    strength = rng.uniform(0.07, 0.65, 6000)[:, None]
    local = (1.0 - strength) * points[np.resize(top, len(strength))] + strength * global_pool[: len(strength)]
    candidates = np.vstack((internal, global_pool, local))

    nearest = np.abs(points[:, None] - points[None, :]).sum(axis=2) / 2.0
    np.fill_diagonal(nearest, np.inf)
    radius = float(np.quantile(nearest.min(axis=1), 0.9))
    tv = np.abs(candidates[:, None] - points[None, :]).sum(axis=2).min(axis=1) / 2.0
    candidates = candidates[(tv >= 0.025) & (tv <= radius)]
    if not len(candidates):
        raise RuntimeError("No surrogate candidates survived the TV neighborhood filter")

    pred_log = fit_gaussian_kernel(points, values, candidates, bandwidth)
    rank = np.argsort(pred_log)
    weights = candidates[rank[: min(top_k, len(rank))]].mean(axis=0)
    weights = weights / weights.sum()
    predicted_ler = float(np.exp(fit_gaussian_kernel(points, values, weights[None, :], bandwidth)[0]) - 0.5 / dev_shots)
    mean_k = float(np.dot(np.arange(levels, dtype=np.float64), weights))
    return {
        "weights": weights.tolist(),
        "predicted_dev_ler": predicted_ler,
        "bandwidth": bandwidth,
        "radius": radius,
        "mean_k": mean_k,
    }
