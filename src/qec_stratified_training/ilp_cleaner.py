"""BP+OSD-0 candidate screening and HiGHS ILP single-history conflict certification.

IMPORTANT DISTINCTION:
This module certifies single-history minimum negative-log-likelihood cost gaps
    Delta c = b(s, y) - c_p(e') > ln(10) + tol
where b(s, y) is a HiGHS MIP dual lower bound for the sampled logical class y and
c_p(e') is the cost of a feasible opposite-class fault history e' found by BP+OSD-0.
It does NOT compute exact logical MAP posteriors (which sum over all degenerate
histories in each logical class).
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import math
import multiprocessing as mp
import time
from typing import Any, Callable

import highspy
from ldpc import BpOsdDecoder
import numpy as np
import scipy.sparse as sp
import stim

from .circuits import DemLayout, build_mwpm_matcher, circuit_to_layout
from .stratified import FixedKDemSampler, allocate_quota_counts

GAP = math.log(10.0)
TOL = 1e-8

# Per-sample ilp_status encoding stored in exported datasets:
#   0 : not nominated by BP+OSD-0 opposite-class witness check
#   1 : nominated by BP+OSD-0, HiGHS ILP certified NO strong conflict
#   2 : nominated by BP+OSD-0, HiGHS ILP certified STRONG conflict (Delta c > ln 10 + tol)
#  -1 : nominated by BP+OSD-0, HiGHS ILP did not return a valid dual bound (e.g. timeout/budget)
STATUS_NOT_NOMINATED = np.int8(0)
STATUS_CERTIFIED_CLEAN = np.int8(1)
STATUS_CERTIFIED_CONFLICT = np.int8(2)
STATUS_UNVERIFIED = np.int8(-1)


def witness_nominated(
    candidate_cost: np.ndarray,
    valid: np.ndarray,
    candidate_label: np.ndarray,
    label: np.ndarray,
    actual_cost: np.ndarray,
    *,
    gap: float = GAP,
    tol: float = TOL,
) -> np.ndarray:
    """Flag shots where a valid opposite-class candidate beats the sampled history by > gap."""
    c = np.asarray(candidate_cost, dtype=np.float64)
    a = np.asarray(actual_cost, dtype=np.float64)
    v = np.asarray(valid, dtype=bool)
    l = np.asarray(candidate_label)
    y = np.asarray(label)
    m = v & (l != y)
    nominated = np.zeros(len(y), dtype=bool)
    if np.any(m):
        scale = np.maximum(1.0, np.maximum(np.abs(a[m]), np.abs(c[m])))
        nominated[m] = (a[m] - c[m]) > (gap + tol * scale)
    return nominated


def is_strong_conflict(
    lower_bound: float,
    opposite_upper: float,
    bound_valid: bool,
    *,
    gap: float = GAP,
    tol: float = TOL,
) -> bool:
    """Conservative single-history conflict certification under solver numerical tolerances."""
    if not bound_valid or not np.isfinite(lower_bound) or not np.isfinite(opposite_upper):
        return False
    margin = tol * max(1.0, abs(lower_bound), abs(opposite_upper))
    return bool((lower_bound - opposite_upper) > (gap + margin))


class WitnessBpOsd0Screener:
    """Deterministic syndrome-only parallel product-sum BP+OSD-0 opposite-class candidate screener."""

    def __init__(self, layout: DemLayout, *, max_iter: int = 50, cache_limit: int = 65_536):
        self.layout = layout
        self.costs = layout.costs
        self.decoder = BpOsdDecoder(
            layout.h,
            error_channel=layout.probabilities.tolist(),
            max_iter=int(max_iter),
            bp_method="product_sum",
            schedule="parallel",
            omp_thread_count=1,
            random_schedule_seed=20261105,
            osd_method="OSD_0",
            osd_order=0,
        )
        self.cache: dict[bytes, tuple[float, bool, int]] = {}
        self.cache_limit = int(cache_limit)
        self.calls = 0
        self.bp_converged_calls = 0
        self.osd_fallback_calls = 0

    def decide(self, syndrome: np.ndarray) -> tuple[float, bool, int]:
        s = np.asarray(syndrome, dtype=np.uint8)
        key = np.packbits(s, bitorder="little").tobytes()
        cached = self.cache.get(key)
        if cached is not None:
            return cached
        raw = np.asarray(self.decoder.decode(s))
        self.calls += 1
        e = raw.astype(np.uint8)
        if self.decoder.converge:
            self.bp_converged_calls += 1
        else:
            self.osd_fallback_calls += 1
        valid = bool(np.array_equal((self.layout.h @ e) % 2, s))
        logical = int(np.asarray(self.layout.l @ e).ravel()[0] % 2) if valid else -1
        cost = float(e @ self.costs) if valid else math.inf
        result = (cost, valid, logical)
        if len(self.cache) >= self.cache_limit:
            self.cache.clear()
        self.cache[key] = result
        return result


class OwnClassBoundVerifier:
    """Persistent HiGHS MILP verifier computing lower bounds for the sampled logical class.

    Uses stale-state rejection (`clearSolver()`) between queries so dual bounds from
    one syndrome can never leak into another.
    """

    def __init__(
        self,
        layout: DemLayout,
        *,
        time_limit: float = 0.25,
        max_calls: int | None = None,
        seed: int = 20261003,
    ):
        self.layout = layout
        self.limit = float(time_limit)
        self.max_calls = None if max_calls is None else int(max_calls)
        self.highs_version = highspy.Highs().version()

        parity = sp.vstack((layout.h, layout.l), format="csc").astype(np.float64)
        rows, n = parity.shape
        matrix = sp.hstack((parity, -2.0 * sp.eye(rows, format="csc")), format="csc")
        row_degree = np.asarray(parity.sum(axis=1)).reshape(-1)
        objective = np.concatenate((layout.costs, np.zeros(rows, dtype=np.float64)))
        upper = np.concatenate((np.ones(n, dtype=np.float64), np.floor(row_degree / 2.0)))

        model = highspy.HighsModel()
        lp = model.lp_
        lp.num_col_ = matrix.shape[1]
        lp.num_row_ = rows
        lp.col_cost_ = objective
        lp.col_lower_ = np.zeros(matrix.shape[1], dtype=np.float64)
        lp.col_upper_ = upper
        lp.row_lower_ = np.zeros(rows, dtype=np.float64)
        lp.row_upper_ = np.zeros(rows, dtype=np.float64)
        lp.integrality_ = [highspy.HighsVarType.kInteger] * matrix.shape[1]
        lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
        lp.a_matrix_.num_col_ = matrix.shape[1]
        lp.a_matrix_.num_row_ = rows
        lp.a_matrix_.start_ = matrix.indptr.astype(np.int32)
        lp.a_matrix_.index_ = matrix.indices.astype(np.int32)
        lp.a_matrix_.value_ = matrix.data

        solver = highspy.Highs()
        solver.setOptionValue("output_flag", False)
        solver.setOptionValue("mip_rel_gap", 0.0)
        solver.setOptionValue("time_limit", self.limit)
        for name, value in (
            ("threads", 1),
            ("random_seed", int(seed)),
            ("mip_abs_gap", 0.0),
            ("mip_feasibility_tolerance", 1e-8),
            ("primal_feasibility_tolerance", 1e-8),
            ("dual_feasibility_tolerance", 1e-8),
        ):
            if solver.setOptionValue(name, value) != highspy.HighsStatus.kOk:
                raise RuntimeError(f"Failed to configure HiGHS option {name}")
        if solver.passModel(model) != highspy.HighsStatus.kOk:
            raise RuntimeError("HiGHS rejected MILP parity model")

        self.solver = solver
        self.previous = np.zeros(rows, dtype=np.uint8)
        self.cache: dict[tuple[int, bytes], dict[str, Any]] = {}
        self.calls = 0

    def _set_rhs(self, rhs: np.ndarray) -> None:
        for row in np.flatnonzero(self.previous != rhs):
            val = float(rhs[row])
            if self.solver.changeRowBounds(int(row), val, val) != highspy.HighsStatus.kOk:
                raise RuntimeError("Failed to update MILP syndrome RHS")
        self.previous[:] = rhs

    def verify(self, syndrome: np.ndarray, logical: int, known_feasible_cost: float) -> dict[str, Any]:
        s = np.asarray(syndrome, dtype=np.uint8)
        key = (int(logical), np.packbits(s, bitorder="little").tobytes())
        if key in self.cache:
            res = dict(self.cache[key])
            res["cached"] = True
            return res
        if self.max_calls is not None and self.calls >= self.max_calls:
            return {"valid": False, "lower_bound": None, "status": "budget_exhausted", "cached": False}

        self._set_rhs(np.r_[s, np.uint8(logical)])
        if self.solver.clearSolver() != highspy.HighsStatus.kOk:
            raise RuntimeError("HiGHS clearSolver() failed")

        status = self.solver.run()
        self.calls += 1
        model_status = self.solver.getModelStatus()
        info = self.solver.getInfo()
        allowed = model_status in (
            highspy.HighsModelStatus.kOptimal,
            highspy.HighsModelStatus.kTimeLimit,
            highspy.HighsModelStatus.kIterationLimit,
        )
        bound = float(info.mip_dual_bound)
        valid = bool(
            status in (highspy.HighsStatus.kOk, highspy.HighsStatus.kWarning)
            and allowed
            and info.valid
            and np.isfinite(bound)
        )
        if valid and bound > known_feasible_cost + TOL * max(1.0, abs(bound), abs(known_feasible_cost)):
            raise ValueError("HiGHS dual bound exceeded verified feasible history cost")
        result = {
            "valid": valid,
            "lower_bound": bound if valid else None,
            "status": str(model_status).split(".")[-1],
            "cached": False,
            "optimal": bool(model_status == highspy.HighsModelStatus.kOptimal),
        }
        self.cache[key] = dict(result)
        return result


# Worker globals for ProcessPoolExecutor ("spawn" safe)
_WORKER: dict[str, Any] = {}


def _init_worker(
    circuit_str: str,
    flatten_loops: bool,
    max_order: int,
    bp_max_iter: int,
    ilp_time_limit: float,
    use_mwpm: bool,
) -> None:
    circ = stim.Circuit(circuit_str)
    layout = circuit_to_layout(circ, flatten_loops=flatten_loops)
    _WORKER["layout"] = layout
    _WORKER["sampler"] = FixedKDemSampler(layout, max_order)
    _WORKER["screener"] = WitnessBpOsd0Screener(layout, max_iter=bp_max_iter)
    _WORKER["verifier"] = OwnClassBoundVerifier(layout, time_limit=ilp_time_limit)
    _WORKER["matcher"] = build_mwpm_matcher(circ) if use_mwpm else None


def _score_chunk(
    chunk_index: int,
    orders: np.ndarray,
    seed: int,
    gap: float,
) -> tuple[int, dict[str, np.ndarray], dict[str, Any]]:
    t0 = time.monotonic()
    layout: DemLayout = _WORKER["layout"]
    sampler: FixedKDemSampler = _WORKER["sampler"]
    screener: WitnessBpOsd0Screener = _WORKER["screener"]
    verifier: OwnClassBoundVerifier = _WORKER["verifier"]
    matcher = _WORKER["matcher"]

    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(chunk_index), 11]))
    data = sampler.draw(orders, rng)
    x = data["x"]
    y = data["y"]
    actual_cost = data["actual_cost"]
    n = len(y)
    t_gen = time.monotonic()

    if matcher is not None:
        ref_pred = np.asarray(matcher.decode_batch(x), dtype=np.uint8).reshape(-1)
    else:
        ref_pred = np.full(n, 255, dtype=np.uint8)

    bp_calls_0 = screener.calls
    osd_calls_0 = screener.osd_fallback_calls
    cost = np.full(n, np.inf, dtype=np.float64)
    cand_label = np.full(n, -1, dtype=np.int8)
    cand_valid = np.zeros(n, dtype=bool)
    for row in range(n):
        cost[row], cand_valid[row], cand_label[row] = screener.decide(x[row])
    t_bp = time.monotonic()

    nominated = witness_nominated(cost, cand_valid, cand_label, y, actual_cost, gap=gap)
    selected = np.flatnonzero(nominated)

    ilp_status = np.full(n, STATUS_NOT_NOMINATED, dtype=np.int8)
    ilp_delta_c = np.full(n, np.nan, dtype=np.float32)
    clean_mask = np.ones(n, dtype=bool)
    ilp_calls_0 = verifier.calls
    statuses: Counter[str] = Counter()

    for row in selected:
        bound = verifier.verify(x[row], int(y[row]), float(actual_cost[row]))
        statuses[bound["status"]] += 1
        if bound["valid"]:
            lb = float(bound["lower_bound"])
            dc = lb - float(cost[row])
            ilp_delta_c[row] = np.float32(dc)
            if is_strong_conflict(lb, float(cost[row]), True, gap=gap):
                ilp_status[row] = STATUS_CERTIFIED_CONFLICT
                clean_mask[row] = False
            else:
                ilp_status[row] = STATUS_CERTIFIED_CLEAN
        else:
            ilp_status[row] = STATUS_UNVERIFIED

    t_ilp = time.monotonic()
    x_packed = np.packbits(x, axis=1, bitorder="little")
    arrays = {
        "x": x_packed,
        "y": y.astype(np.uint8, copy=False),
        "k": orders.astype(np.int16, copy=False),
        "ref_pred": ref_pred,
        "ilp_status": ilp_status,
        "ilp_delta_c": ilp_delta_c,
        "ilp_clean_mask": clean_mask,
    }
    stats = {
        "rows": n,
        "nominated": int(nominated.sum()),
        "flagged": int((~clean_mask).sum()),
        "unverified": int((ilp_status == STATUS_UNVERIFIED).sum()),
        "bp_calls": screener.calls - bp_calls_0,
        "osd_fallbacks": screener.osd_fallback_calls - osd_calls_0,
        "ilp_calls": verifier.calls - ilp_calls_0,
        "ilp_statuses": dict(statuses),
        "gen_s": t_gen - t0,
        "bp_s": t_bp - t_gen,
        "ilp_s": t_ilp - t_bp,
        "wall_s": t_ilp - t0,
    }
    return chunk_index, arrays, stats


def generate_ilp_cleaned_shard(
    circuit: stim.Circuit,
    weights: np.ndarray,
    n_shots: int,
    seed: int,
    *,
    flatten_loops: bool = False,
    use_mwpm: bool = True,
    bp_max_iter: int = 50,
    ilp_time_limit: float = 0.25,
    gap: float = GAP,
    chunk_size: int = 8_192,
    workers: int = 8,
    progress_cb: Callable[[int, int, dict[str, Any]], None] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Generate one stratified shard and certify single-history conflicts via BP+OSD-0 + HiGHS ILP."""
    t_start = time.monotonic()
    weights = np.asarray(weights, dtype=np.float64)
    counts = allocate_quota_counts(n_shots, weights)
    target_k = np.repeat(np.arange(len(weights), dtype=np.int16), counts)
    np.random.default_rng(np.random.SeedSequence([int(seed), 0, 73])).shuffle(target_k)

    layout = circuit_to_layout(circuit, flatten_loops=flatten_loops)
    out = {
        "x": np.empty((n_shots, layout.packed_bytes), dtype=np.uint8),
        "y": np.empty(n_shots, dtype=np.uint8),
        "k": target_k,
        "ref_pred": np.empty(n_shots, dtype=np.uint8),
        "ilp_status": np.empty(n_shots, dtype=np.int8),
        "ilp_delta_c": np.empty(n_shots, dtype=np.float32),
        "ilp_clean_mask": np.empty(n_shots, dtype=bool),
    }

    specs = [
        (i, offset, target_k[offset : offset + chunk_size])
        for i, offset in enumerate(range(0, n_shots, chunk_size))
    ]
    n_workers = max(1, min(int(workers), len(specs)))
    circuit_str = str(circuit)
    max_order = len(weights) - 1

    totals: dict[str, Any] = {
        "rows": n_shots,
        "nominated": 0,
        "flagged": 0,
        "unverified": 0,
        "bp_calls": 0,
        "osd_fallbacks": 0,
        "ilp_calls": 0,
        "ilp_statuses": Counter(),
        "gen_s": 0.0,
        "bp_s": 0.0,
        "ilp_s": 0.0,
    }

    done_rows = 0
    if n_workers == 1:
        _init_worker(circuit_str, flatten_loops, max_order, bp_max_iter, ilp_time_limit, use_mwpm)
        for i, offset, k_chunk in specs:
            _, res, st = _score_chunk(i, k_chunk, seed, gap)
            sl = slice(offset, offset + len(k_chunk))
            for key, arr in res.items():
                if key != "k":
                    out[key][sl] = arr
            done_rows += len(k_chunk)
            for key in ("nominated", "flagged", "unverified", "bp_calls", "osd_fallbacks", "ilp_calls", "gen_s", "bp_s", "ilp_s"):
                totals[key] += st[key]
            totals["ilp_statuses"].update(st["ilp_statuses"])
            if progress_cb is not None:
                progress_cb(done_rows, n_shots, st)
    else:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=n_workers,
            mp_context=ctx,
            initializer=_init_worker,
            initargs=(circuit_str, flatten_loops, max_order, bp_max_iter, ilp_time_limit, use_mwpm),
        ) as pool:
            future_map = {
                pool.submit(_score_chunk, i, k_chunk, seed, gap): (offset, len(k_chunk))
                for i, offset, k_chunk in specs
            }
            for fut in as_completed(future_map):
                offset, length = future_map[fut]
                _, res, st = fut.result()
                sl = slice(offset, offset + length)
                for key, arr in res.items():
                    if key != "k":
                        out[key][sl] = arr
                done_rows += length
                for key in ("nominated", "flagged", "unverified", "bp_calls", "osd_fallbacks", "ilp_calls", "gen_s", "bp_s", "ilp_s"):
                    totals[key] += st[key]
                totals["ilp_statuses"].update(st["ilp_statuses"])
                if progress_cb is not None:
                    progress_cb(done_rows, n_shots, st)

    totals["ilp_statuses"] = dict(totals["ilp_statuses"])
    totals["wall_s"] = time.monotonic() - t_start
    totals["flagged_rate"] = totals["flagged"] / n_shots if n_shots else 0.0
    totals["k_counts"] = np.bincount(target_k, minlength=len(weights)).tolist()
    totals["k_flagged"] = np.bincount(target_k[~out["ilp_clean_mask"]], minlength=len(weights)).tolist()
    totals["highs_version"] = highspy.Highs().version()
    return out, totals
