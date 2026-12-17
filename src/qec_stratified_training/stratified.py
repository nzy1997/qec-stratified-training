"""Exact fault-count-stratified sampling P_p(e | K=k) and natural DEM sampling."""
from __future__ import annotations

from operator import index

import numpy as np
from scipy import sparse

from .circuits import DemLayout


class ConditionalBernoulli:
    """Draw the exact conditional law of independent Bernoullis given their sum K.

    Each binary-tree node stores a CDF over the count allocated to its left child,
    computed in log-space so rare high-order fault strata remain numerically exact.
    """

    def __init__(self, probabilities: np.ndarray, max_order: int):
        probabilities = np.asarray(probabilities, dtype=np.float64)
        if probabilities.ndim != 1 or not probabilities.size or not np.all(
            (0.0 <= probabilities) & (probabilities <= 1.0)
        ):
            raise ValueError("Expected a nonempty vector of Bernoulli probabilities in [0, 1]")
        self.size = len(probabilities)
        self.max_order = index(max_order)
        self.forced = np.flatnonzero(probabilities == 1.0)
        self.active = np.flatnonzero((0.0 < probabilities) & (probabilities < 1.0))
        self.min_order = len(self.forced)
        if not self.min_order <= self.max_order <= self.min_order + len(self.active):
            raise ValueError("max_order lies outside the support of the Bernoulli vector")

        random_max = self.max_order - self.min_order
        self.levels: list[np.ndarray] = []
        if random_max == 0:
            return
        leaf_count = 1 << (len(self.active) - 1).bit_length()
        p = np.zeros(leaf_count, dtype=np.float64)
        p[: len(self.active)] = probabilities[self.active]
        log_one = np.full(leaf_count, -np.inf, dtype=np.float64)
        np.log(p, out=log_one, where=p > 0.0)
        masses = np.column_stack((np.log1p(-p), log_one))
        width = 1
        while len(masses) > 1:
            maximum = min(random_max, 2 * width)
            masses, cdf = self._merge(masses[::2], masses[1::2], maximum)
            self.levels.append(cdf)
            width *= 2
        self.levels.reverse()

    @staticmethod
    def _merge(left: np.ndarray, right: np.ndarray, maximum: int) -> tuple[np.ndarray, np.ndarray]:
        half_capacity = left.shape[1] - 1
        masses = np.full((len(left), maximum + 1), -np.inf, dtype=np.float64)
        cdf = np.ones((len(left), maximum + 1, half_capacity + 1), dtype=np.float64)
        for count in range(maximum + 1):
            lower = max(0, count - half_capacity)
            upper = min(count, half_capacity)
            split = np.arange(lower, upper + 1)
            terms = left[:, split] + right[:, count - split]
            normalizer = np.logaddexp.reduce(terms, axis=1)
            masses[:, count] = normalizer
            valid = np.isfinite(normalizer)
            weights = np.exp(terms[valid] - normalizer[valid, None])
            cdf[:, count, :lower] = 0.0
            cdf[valid, count, lower:upper] = np.minimum(np.cumsum(weights, axis=1)[:, :-1], 1.0)
        return masses, cdf

    def sample_indices(self, orders: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """Return parallel (row_index, mechanism_index) arrays for active faults."""
        orders = np.asarray(orders)
        if orders.ndim != 1 or orders.dtype.kind not in "iu" or np.any(
            (orders < self.min_order) | (orders > self.max_order)
        ):
            raise ValueError("orders must be an integer vector within [min_order, max_order]")
        counts = orders.astype(np.int64, copy=False) - self.min_order
        rows = np.flatnonzero(counts)
        counts = counts[rows]
        nodes = np.zeros(len(rows), dtype=np.intp)
        for cdf in self.levels:
            if not len(rows):
                break
            cursor = rng.random(len(rows))
            lower = np.zeros_like(counts)
            upper = np.minimum(counts, cdf.shape[2] - 1)
            for _ in range((cdf.shape[2] - 1).bit_length()):
                middle = (lower + upper) // 2
                go_right = cursor >= cdf[nodes, counts, middle]
                lower = np.where(go_right, middle + 1, lower)
                upper = np.where(go_right, upper, middle)
            right = counts - lower
            has_left, has_right = lower > 0, right > 0
            rows = np.concatenate((rows[has_left], rows[has_right]))
            nodes = 2 * np.concatenate((nodes[has_left], nodes[has_right]))
            nodes[np.count_nonzero(has_left) :] += 1
            counts = np.concatenate((lower[has_left], right[has_right]))

        mechanisms = self.active[nodes]
        if self.min_order:
            rows = np.concatenate((rows, np.repeat(np.arange(len(orders)), self.min_order)))
            mechanisms = np.concatenate((mechanisms, np.tile(self.forced, len(orders))))
        return rows, mechanisms


def allocate_quota_counts(total: int, weights: np.ndarray) -> np.ndarray:
    """Deterministically round a probability vector to exact integer counts summing to total."""
    p = np.asarray(weights, dtype=np.float64)
    if total < 0 or p.ndim != 1 or np.any(p < 0.0) or not np.isclose(p.sum(), 1.0, atol=1e-9):
        raise ValueError("weights must be a nonnegative 1-D vector summing to 1")
    expected = total * (p / p.sum())
    counts = np.floor(expected).astype(np.int64)
    order = np.argsort(counts - expected, kind="stable")
    counts[order[: total - int(counts.sum())]] += 1
    assert int(counts.sum()) == total and not np.any(counts[p == 0.0])
    return counts


class FixedKDemSampler:
    """Sample exact conditional DEM fault histories P_p(e | K = k)."""

    def __init__(self, layout: DemLayout, max_order: int):
        self.layout = layout
        self.bernoulli = ConditionalBernoulli(layout.probabilities, max_order)
        self.parity = sparse.vstack((layout.h, layout.l), format="csr").T.tocsr()
        self.cost = layout.costs

    def draw(self, orders: np.ndarray, rng: np.random.Generator) -> dict[str, np.ndarray]:
        """Draw fault histories with exact fault counts `orders`.

        Returns a dict with:
          - x: uint8[n, num_detectors] unpacked syndromes
          - y: uint8[n] physical logical labels
          - history: uint8[n, ceil(num_mechanisms/8)] little-endian packed fault vectors
          - actual_cost: float64[n] exact single-history DEM cost c_p(e)
        """
        rows, mechanisms = self.bernoulli.sample_indices(orders, rng)
        n, width = len(orders), self.bernoulli.size
        packed = np.zeros((n, (width + 7) // 8), dtype=np.uint8)
        np.bitwise_or.at(packed, (rows, mechanisms // 8), (1 << (mechanisms % 8)).astype(np.uint8))
        events = sparse.csr_matrix(
            (np.ones(len(rows), dtype=np.uint8), (rows, mechanisms)),
            shape=(n, width),
        )
        parity = (events @ self.parity).toarray() & 1
        cost = np.bincount(rows, weights=self.cost[mechanisms], minlength=n).astype(np.float64)
        return {
            "x": parity[:, :-1].copy(),
            "y": parity[:, -1].copy(),
            "history": packed,
            "actual_cost": cost,
        }


def sample_natural_dem(
    layout: DemLayout,
    n_shots: int,
    seed: int,
    *,
    chunk_size: int = 32_768,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample i.i.d. target-noise shots directly from the unsplit DEM.

    Matches the exact chunked sampling and little-endian bit-packing used to lock
    the paper's shared 10M/20M benchmark test sets.
    """
    sampler = layout.dem.compile_sampler(seed=int(seed))
    x_packed = np.empty((n_shots, layout.packed_bytes), dtype=np.uint8)
    y = np.empty(n_shots, dtype=np.uint8)
    k = np.empty(n_shots, dtype=np.int16)
    for offset in range(0, n_shots, chunk_size):
        size = min(chunk_size, n_shots - offset)
        rows = slice(offset, offset + size)
        dx, dy, hist = sampler.sample(size, bit_packed=True, return_errors=True)
        x_packed[rows] = dx
        y[rows] = dy[:, 0] & 1
        k[rows] = np.bitwise_count(hist).sum(axis=1)
    return x_packed, y, k


def sample_stratified_block(
    layout: DemLayout,
    n_shots: int,
    weights: np.ndarray,
    seed: int,
    *,
    chunk_size: int = 32_768,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample a shuffled fault-count-stratified block from Q_w(e) = sum_k w_k P_p(e | K=k)."""
    weights = np.asarray(weights, dtype=np.float64)
    counts = allocate_quota_counts(n_shots, weights)
    rng = np.random.default_rng(int(seed))
    k = np.repeat(np.arange(len(weights), dtype=np.int16), counts)
    rng.shuffle(k)

    sampler = FixedKDemSampler(layout, len(weights) - 1)
    x_packed = np.empty((n_shots, layout.packed_bytes), dtype=np.uint8)
    y = np.empty(n_shots, dtype=np.uint8)
    for offset in range(0, n_shots, chunk_size):
        rows = slice(offset, min(offset + chunk_size, n_shots))
        blk = sampler.draw(k[rows], rng)
        x_packed[rows] = np.packbits(blk["x"], axis=1, bitorder="little")
        y[rows] = blk["y"]
    return x_packed, y, k
