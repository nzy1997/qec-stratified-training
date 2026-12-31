"""Exact posterior-preserving T-stratified DEM sampler (vectorized two-step DP + Stim)."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math
import time

import numpy as np
import stim


@dataclass
class MaskPlan:
    detectors: list[int]
    groups: list[list[int]]
    u: np.ndarray            # (n,) activation probabilities
    F: np.ndarray            # (n+1, n+1) backward DP table
    B: list[np.ndarray]      # per-detector (h+1, 2) backward parity DP table
    free_dem: stim.DetectorErrorModel
    ek_given_t: np.ndarray   # (n+1,) exact E[K | T=t]
    pt: np.ndarray           # (n+1,) exact P(T=t)


def _poisson_binomial_pmf(ps: np.ndarray, k_cap: int) -> np.ndarray:
    pmf = np.zeros(k_cap + 1, dtype=np.float64)
    pmf[0] = 1.0
    for p in ps:
        pmf[1:] = pmf[1:] * (1.0 - p) + pmf[:-1] * p
        pmf[0] *= (1.0 - p)
    return pmf


def _mask_joint_k_t(probs: np.ndarray, det_mechs: list[list[int]], mask: list[int], k_cap: int):
    t_max = len(mask)
    used_mechs = set()
    dp = np.zeros((t_max + 1, k_cap + 1), dtype=np.float64)
    dp[0, 0] = 1.0

    for idx, d in enumerate(mask):
        mechs = det_mechs[d]
        for m in mechs:
            used_mechs.add(m)
        g_pmf = _poisson_binomial_pmf(probs[mechs], k_cap)
        even_pmf = np.zeros(k_cap + 1, dtype=np.float64)
        odd_pmf = np.zeros(k_cap + 1, dtype=np.float64)
        even_pmf[0::2] = g_pmf[0::2]
        odd_pmf[1::2] = g_pmf[1::2]

        e_nz = np.where(even_pmf > 1e-300)[0]
        o_nz = np.where(odd_pmf > 1e-300)[0]
        e_max = int(e_nz[-1]) if len(e_nz) else 0
        o_max = int(o_nz[-1]) if len(o_nz) else 0

        new_dp = np.zeros_like(dp)
        for t in range(idx + 1):
            row = dp[t]
            if not np.any(row):
                continue
            for dk in range(0, e_max + 1, 2):
                w = even_pmf[dk]
                if w > 0:
                    new_dp[t, dk:] += row[: k_cap + 1 - dk] * w
            for dk in range(1, o_max + 1, 2):
                w = odd_pmf[dk]
                if w > 0:
                    new_dp[t + 1, dk:] += row[: k_cap + 1 - dk] * w
        dp = new_dp

    free_mask = np.ones(len(probs), dtype=bool)
    for m in used_mechs:
        free_mask[m] = False
    free_pmf = _poisson_binomial_pmf(probs[free_mask], k_cap)
    f_nz = np.where(free_pmf > 1e-300)[0]
    f_max = int(f_nz[-1]) if len(f_nz) else 0

    joint = np.zeros_like(dp)
    for dk in range(0, f_max + 1):
        w = free_pmf[dk]
        if w > 0:
            joint[:, dk:] += dp[:, : k_cap + 1 - dk] * w

    ks = np.arange(k_cap + 1, dtype=np.float64)
    pt = joint.sum(axis=1)
    ek = np.zeros(t_max + 1, dtype=np.float64)
    for t in range(t_max + 1):
        if pt[t] > 0:
            ek[t] = (joint[t] @ ks) / pt[t]
    return pt, ek


class TStratifiedDemSampler:
    """Exact sampler for Q_v(e) = eps * P_p(e) + (1 - eps) * sum_{A,t} lambda_A v_{A,t} P_p(e | T_A = t)."""

    def __init__(
        self,
        dem: stim.DetectorErrorModel,
        target_kbar: float,
        natural_frac: float = 0.2,
        k_cap: int = 120,
    ):
        self.dem = dem
        self.n_det = dem.num_detectors
        self.n_obs = dem.num_observables
        assert self.n_obs == 1, f"Expected 1 observable, got {self.n_obs}"
        self.natural_frac = float(natural_frac)
        self.target_kbar = float(target_kbar)

        probs = []
        mech_dets = []
        mech_obs = []
        det_mechs = [[] for _ in range(self.n_det)]

        for inst in dem.flattened():
            if inst.type != "error":
                continue
            p = float(inst.args_copy()[0])
            if p <= 0.0:
                continue
            assert 0.0 < p < 0.5, f"Unsupported mechanism probability {p}"
            m_id = len(probs)
            probs.append(p)
            dets = set()
            obs = 0
            for t in inst.targets_copy():
                if t.is_relative_detector_id():
                    d = t.val
                    if d in dets:
                        dets.remove(d)
                    else:
                        dets.add(d)
                elif t.is_logical_observable_id():
                    if t.val == 0:
                        obs ^= 1
            dets_sorted = sorted(dets)
            mech_dets.append(dets_sorted)
            mech_obs.append(obs)
            for d in dets_sorted:
                det_mechs[d].append(m_id)

        self.probs = np.asarray(probs, dtype=np.float64)
        self.n_mech = len(probs)
        self.mech_dets = mech_dets
        self.mech_obs = np.asarray(mech_obs, dtype=np.uint8)
        self.det_mechs = det_mechs
        self.nat_kbar = float(self.probs.sum())

        # Greedy graph coloring: descending degree -> smallest compatible mask
        adj = [set() for _ in range(self.n_det)]
        for dets in mech_dets:
            for i in range(len(dets)):
                u = dets[i]
                for j in range(i + 1, len(dets)):
                    v = dets[j]
                    adj[u].add(v)
                    adj[v].add(u)

        degrees = [len(adj[i]) for i in range(self.n_det)]
        order = sorted(range(self.n_det), key=lambda i: (-degrees[i], i))
        raw_masks: list[list[int]] = []
        mask_sets: list[set[int]] = []
        for u in order:
            best_idx = None
            best_size = None
            for idx, mset in enumerate(mask_sets):
                if adj[u].isdisjoint(mset):
                    sz = len(mset)
                    if best_size is None or sz < best_size:
                        best_size = sz
                        best_idx = idx
            if best_idx is None:
                raw_masks.append([u])
                mask_sets.append({u})
            else:
                raw_masks[best_idx].append(u)
                mask_sets[best_idx].add(u)

        # Build DP tables and free sub-DEMs for each mask
        self.masks: list[MaskPlan] = []
        for raw in raw_masks:
            det_list = sorted(raw)
            n = len(det_list)
            groups = [list(det_mechs[d]) for d in det_list]
            used = set()
            u_arr = np.zeros(n, dtype=np.float64)
            B_list: list[np.ndarray] = []

            for i, g in enumerate(groups):
                for m in g:
                    assert m not in used
                    used.add(m)
                r = self.probs[g]
                u_arr[i] = 0.5 * (1.0 - float(np.prod(1.0 - 2.0 * r)))

                h = len(g)
                B = np.zeros((h + 1, 2), dtype=np.float64)
                B[h, 0] = 1.0
                B[h, 1] = 0.0
                for j in range(h - 1, -1, -1):
                    rj = r[j]
                    B[j, 0] = (1.0 - rj) * B[j + 1, 0] + rj * B[j + 1, 1]
                    B[j, 1] = (1.0 - rj) * B[j + 1, 1] + rj * B[j + 1, 0]
                B_list.append(B)

            F = np.zeros((n + 1, n + 1), dtype=np.float64)
            F[n, 0] = 1.0
            for i in range(n - 1, -1, -1):
                ui = u_arr[i]
                F[i, 0] = (1.0 - ui) * F[i + 1, 0]
                for k in range(1, n - i + 1):
                    F[i, k] = (1.0 - ui) * F[i + 1, k] + ui * F[i + 1, k - 1]

            # Build Stim sub-DEM containing ONLY free mechanisms (outside this mask)
            lines = []
            for m_id in range(self.n_mech):
                if m_id in used:
                    continue
                targets = [f"D{d}" for d in mech_dets[m_id]]
                if mech_obs[m_id]:
                    targets.append("L0")
                if targets:
                    lines.append(f"error({self.probs[m_id]:.17g}) " + " ".join(targets))
            # Ensure free_dem always has exact num_detectors and num_observables
            lines.append(f"detector D{self.n_det - 1}")
            lines.append("logical_observable L0")
            free_dem = stim.DetectorErrorModel("\n".join(lines))
            assert free_dem.num_detectors == self.n_det
            assert free_dem.num_observables == 1

            pt, ek = _mask_joint_k_t(self.probs, det_mechs, det_list, k_cap=k_cap)
            self.masks.append(MaskPlan(det_list, groups, u_arr, F, B_list, free_dem, ek, pt))

        self.quotas, self.achieved_kbar = self._calibrate_quotas(target_kbar)

    def _shift_quota_for_mask(self, mask_idx: int, shift: int) -> dict[int, float]:
        sz = len(self.masks[mask_idx].detectors)
        q: dict[int, float] = {}
        for base in (1, 2, 3, 4):
            t = min(base + shift, sz)
            q[t] = q.get(t, 0.0) + 0.25
        return q

    def _mean_k_for_shift(self, shift: int) -> float:
        forced_eks = []
        for idx, m in enumerate(self.masks):
            q = self._shift_quota_for_mask(idx, shift)
            forced_eks.append(sum(w * m.ek_given_t[t] for t, w in q.items()))
        return self.natural_frac * self.nat_kbar + (1.0 - self.natural_frac) * float(np.mean(forced_eks))

    def _calibrate_quotas(self, target_kbar: float) -> tuple[list[dict[int, float]], float]:
        max_sz = max(len(m.detectors) for m in self.masks)
        shifts = list(range(0, max_sz))
        means = [self._mean_k_for_shift(s) for s in shifts]

        if target_kbar <= means[0]:
            quotas = [self._shift_quota_for_mask(i, shifts[0]) for i in range(len(self.masks))]
            return quotas, means[0]
        if target_kbar >= means[-1]:
            quotas = [self._shift_quota_for_mask(i, shifts[-1]) for i in range(len(self.masks))]
            return quotas, means[-1]

        lo = 0
        for s_idx in range(len(shifts) - 1):
            if means[s_idx] <= target_kbar <= means[s_idx + 1]:
                lo = s_idx
                break
        hi = lo + 1
        alpha = (target_kbar - means[lo]) / max(means[hi] - means[lo], 1e-12)
        quotas = []
        for i in range(len(self.masks)):
            q_lo = self._shift_quota_for_mask(i, shifts[lo])
            q_hi = self._shift_quota_for_mask(i, shifts[hi])
            merged: dict[int, float] = {}
            for t in set(q_lo) | set(q_hi):
                merged[t] = (1.0 - alpha) * q_lo.get(t, 0.0) + alpha * q_hi.get(t, 0.0)
            quotas.append(merged)
        achieved = (1.0 - alpha) * means[lo] + alpha * means[hi]
        return quotas, achieved

    def sample_mask_t(
        self, mask_idx: int, t: int, n: int, seed: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Draw n exact i.i.d. samples from P_p(e | T_{mask_idx} = t)."""
        if n == 0:
            return (
                np.empty((0, self.n_det), dtype=np.uint8),
                np.empty((0,), dtype=np.uint8),
                np.empty((0,), dtype=np.int16),
            )
        m = self.masks[mask_idx]
        n_mask = len(m.detectors)
        assert 0 <= t <= n_mask

        rng = np.random.default_rng(seed)

        # Step 1: sample which t detectors in the mask fire (vectorized)
        rem_k = np.full(n, t, dtype=np.int32)
        a = np.zeros((n, n_mask), dtype=np.uint8)
        for i in range(n_mask):
            denom = m.F[i, rem_k]
            num = np.where(rem_k > 0, m.u[i] * m.F[i + 1, np.maximum(rem_k - 1, 0)], 0.0)
            p_fire = np.divide(num, denom, out=np.zeros_like(num), where=denom > 0)
            fired = rng.random(n) < p_fire
            a[:, i] = fired
            rem_k -= fired
        assert np.all(rem_k == 0), "Step 1 DP count invariant violated"

        # Step 3 (first, in C++ via Stim): sample free mechanisms outside this mask
        stim_seed = int(rng.integers(0, 2**63 - 1))
        free_sampler = m.free_dem.compile_sampler(seed=stim_seed)
        s_free_p, y_free_p, err_free_p = free_sampler.sample(n, bit_packed=True, return_errors=True)
        s = np.unpackbits(s_free_p, axis=1, count=self.n_det, bitorder="little")
        y = (y_free_p[:, 0] & 1).astype(np.uint8, copy=True)
        k_cnt = np.bitwise_count(err_free_p).sum(axis=1, dtype=np.int16)

        # Step 2: sample faults within each detector group conditioned on parity a[:, i]
        for i, group in enumerate(m.groups):
            B = m.B[i]
            b = a[:, i].copy()
            for idx, m_id in enumerate(group):
                r = self.probs[m_id]
                # Pr(e_j = 1 | remaining parity b) = r * B[idx+1, b ^ 1] / B[idx, b]
                p0 = r * B[idx + 1, 1] / B[idx, 0] if B[idx, 0] > 0 else 0.0
                p1 = r * B[idx + 1, 0] / B[idx, 1] if B[idx, 1] > 0 else 0.0
                p_e = np.where(b == 0, p0, p1)
                fired = np.flatnonzero(rng.random(n) < p_e)
                if len(fired):
                    b[fired] ^= 1
                    k_cnt[fired] += 1
                    for d in self.mech_dets[m_id]:
                        s[fired, d] ^= 1
                    if self.mech_obs[m_id]:
                        y[fired] ^= 1
            assert np.all(b == 0), "Step 2 DP parity invariant violated"

        # Sanity invariant: active detectors in mask A must equal t for every shot
        assert np.all(s[:, m.detectors].sum(axis=1) == t), "Mask count T_A != t!"
        return s, y, k_cnt

    def _largest_remainder(self, total: int, weights: dict[int, float]) -> dict[int, int]:
        items = sorted(weights.items())
        raw = [(t, total * w) for t, w in items]
        floors = {t: int(math.floor(v)) for t, v in raw}
        rem = total - sum(floors.values())
        order = sorted(raw, key=lambda kv: -(kv[1] - math.floor(kv[1])))
        for t, _ in order[:rem]:
            floors[t] += 1
        return floors

    def sample_block(
        self, n_shots: int, seed: int, workers: int = 8, pack_bits: bool = False
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Generate a full shuffled training block (natural_frac natural + forced T across all masks)."""
        rng = np.random.default_rng(seed)
        n_nat = int(round(n_shots * self.natural_frac))
        n_forced = n_shots - n_nat
        n_masks = len(self.masks)

        # Split forced shots evenly across masks
        base_per_mask = n_forced // n_masks
        rem_masks = n_forced % n_masks
        mask_totals = [base_per_mask + (1 if i < rem_masks else 0) for i in range(n_masks)]

        tasks = []
        for m_idx, m_tot in enumerate(mask_totals):
            counts = self._largest_remainder(m_tot, self.quotas[m_idx])
            for t, cnt in sorted(counts.items()):
                if cnt > 0:
                    sub_seed = int(rng.integers(0, 2**63 - 1))
                    tasks.append((m_idx, t, cnt, sub_seed))

        nat_seed = int(rng.integers(0, 2**63 - 1))

        def _nat_job():
            sampler = self.dem.compile_sampler(seed=nat_seed)
            sx_p, sy_p, se_p = sampler.sample(n_nat, bit_packed=True, return_errors=True)
            sx = np.unpackbits(sx_p, axis=1, count=self.n_det, bitorder="little")
            return sx, (sy_p[:, 0] & 1).astype(np.uint8), np.bitwise_count(se_p).sum(axis=1, dtype=np.int16)

        if workers <= 1:
            parts = [_nat_job()] + [self.sample_mask_t(m_idx, t, cnt, s) for m_idx, t, cnt, s in tasks]
        else:
            with ThreadPoolExecutor(max_workers=min(workers, len(tasks) + 1)) as pool:
                f_nat = pool.submit(_nat_job)
                f_masks = [pool.submit(self.sample_mask_t, m_idx, t, cnt, s) for m_idx, t, cnt, s in tasks]
                parts = [f_nat.result()] + [f.result() for f in f_masks]

        x = np.concatenate([p[0] for p in parts], axis=0)
        y = np.concatenate([p[1] for p in parts], axis=0)
        k = np.concatenate([p[2] for p in parts], axis=0)
        assert len(y) == n_shots

        # Cross-mask shuffle (crucial per Appendix A.3!)
        perm = rng.permutation(n_shots)
        x = np.ascontiguousarray(x[perm])
        y = np.ascontiguousarray(y[perm])
        k = np.ascontiguousarray(k[perm])

        if pack_bits:
            x = np.packbits(x, axis=1, bitorder="little")
        return x, y, k

    def summary(self) -> dict:
        return {
            "n_det": self.n_det,
            "n_mech": self.n_mech,
            "n_masks": len(self.masks),
            "mask_sizes": [len(m.detectors) for m in self.masks],
            "natural_kbar": self.nat_kbar,
            "natural_frac": self.natural_frac,
            "target_kbar": self.target_kbar,
            "achieved_kbar": self.achieved_kbar,
            "quotas_mask0": {str(k): round(v, 5) for k, v in sorted(self.quotas[0].items())},
        }


def _self_test():
    # 1. Exact posterior preservation check on a synthetic toy DEM with overlapping K=1,2,3 histories
    toy_dem = stim.DetectorErrorModel("""
        error(0.08) D0
        error(0.05) D0 D1 L0
        error(0.06) D1
        error(0.04) D2 L0
        error(0.07) D0 D2
        error(0.03) D1 D2 L0
    """)
    s_toy = TStratifiedDemSampler(toy_dem, target_kbar=1.5, natural_frac=0.2, k_cap=10)
    # Enumerate all 2^6 = 64 histories for exact P(y=1 | s)
    probs = s_toy.probs
    h = np.zeros((3, 6), dtype=np.uint8)
    l = np.zeros(6, dtype=np.uint8)
    for j in range(6):
        for d in s_toy.mech_dets[j]:
            h[d, j] = 1
        l[j] = s_toy.mech_obs[j]
    exact_s_y = {}
    for bits in range(64):
        e = np.array([(bits >> j) & 1 for j in range(6)], dtype=np.uint8)
        p = float(np.prod(np.where(e == 1, probs, 1.0 - probs)))
        s_key = tuple((h @ e) % 2)
        y_val = int((l @ e) % 2)
        exact_s_y.setdefault(s_key, [0.0, 0.0])[y_val] += p

    # Sample 400,000 shots from T-stratified sampler and verify empirical Q(y=1 | s) == P(y=1 | s)
    xs, ys, _ = s_toy.sample_block(400_000, seed=12345, workers=2)
    max_err = 0.0
    for s_key, (p0, p1) in exact_s_y.items():
        if p0 + p1 < 1e-6:
            continue
        true_post = p1 / (p0 + p1)
        mask = np.all(xs == np.array(s_key, dtype=np.uint8), axis=1)
        cnt = int(mask.sum())
        assert cnt > 1000, f"Low count for syndrome {s_key}: {cnt}"
        emp_post = float(ys[mask].mean())
        err = abs(emp_post - true_post)
        max_err = max(max_err, err)
        assert err < 0.008, f"Posterior shift on {s_key}: true={true_post:.4f}, emp={emp_post:.4f}"
    print(f"[PASS] Exact posterior preservation on toy DEM (max |Q(y|s)-P(y|s)| = {max_err:.5f})")

    # 2. Speed + calibration check on d=5 surface (p=0.001) and d=7 surface (p=0.002)
    for name, d, p, kbar in [("d5", 5, 0.001, 8.36), ("d7", 7, 0.002, 16.74)]:
        circ = stim.Circuit.generated(
            "surface_code:rotated_memory_z",
            distance=d,
            rounds=d,
            after_clifford_depolarization=p,
            before_round_data_depolarization=p,
            before_measure_flip_probability=p,
            after_reset_flip_probability=p,
        )
        dem = circ.detector_error_model(
            decompose_errors=False, approximate_disjoint_errors=False, flatten_loops=True
        )
        t0 = time.perf_counter()
        sampler = TStratifiedDemSampler(dem, target_kbar=kbar, natural_frac=0.2)
        t_init = time.perf_counter() - t0
        t1 = time.perf_counter()
        x, y, k = sampler.sample_block(256_000, seed=42, workers=8)
        t_blk = time.perf_counter() - t1
        emp_kbar = float(k.mean())
        print(
            f"[PASS] {name}: init={t_init:.2f}s, 256k_block={t_blk:.2f}s, "
            f"target_kbar={kbar:.2f}, theory={sampler.achieved_kbar:.3f}, emp={emp_kbar:.3f}"
        )
        assert abs(emp_kbar - sampler.achieved_kbar) < 0.08, (
            f"Mean K mismatch: emp={emp_kbar}, theory={sampler.achieved_kbar}"
        )


if __name__ == "__main__":
    _self_test()
