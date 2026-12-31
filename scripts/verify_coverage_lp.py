"""Numerical demonstration of Section 4 coverage-constrained LP and adaptive mask allocation.

Evaluates the exact generating-function costs (rho_b, mu_b), static LP minimum mean fault
count Kbar_min(tau), maximum common certified visit probability tau_*, max-weight independent-set
mask augmentation, and Proposition 4 adaptive coverage on the unsplit Stim 1.16.0 DEMs of:
  1. d=5 rotated surface code (rounds=5, p=0.001, 120 detectors, 9 greedy masks)
  2. d=7 cyclic-XYZ color code (rounds=7, p=0.001, 126 detectors, 15 greedy masks)
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import stim
from scipy.optimize import linprog


@dataclass
class DemData:
    name: str
    n_det: int
    rates: np.ndarray
    det_sets: list[tuple[int, ...]]
    obs_flips: np.ndarray
    adj: list[set[int]]
    det_mechs: list[list[int]]
    u_det: np.ndarray  # single-detector activation prob u_i


def build_dem(circuit_type: str, distance: int, rounds: int, p: float) -> DemData:
    circuit = stim.Circuit.generated(
        circuit_type,
        distance=distance,
        rounds=rounds,
        after_clifford_depolarization=p,
        before_round_data_depolarization=p,
        before_measure_flip_probability=p,
        after_reset_flip_probability=p,
    )
    dem = circuit.detector_error_model(
        decompose_errors=False,
        approximate_disjoint_errors=False,
    )
    n_det = dem.num_detectors
    rates: list[float] = []
    det_sets: list[tuple[int, ...]] = []
    obs_flips: list[int] = []
    adj: list[set[int]] = [set() for _ in range(n_det)]
    det_mechs: list[list[int]] = [[] for _ in range(n_det)]

    for inst in dem.flattened():
        if inst.type != "error":
            continue
        r = float(inst.args_copy()[0])
        dets: set[int] = set()
        oflip = 0
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                if t.val in dets:
                    dets.remove(t.val)
                else:
                    dets.add(t.val)
            elif t.is_logical_observable_id() and t.val == 0:
                oflip ^= 1
        mid = len(rates)
        rates.append(r)
        ds = tuple(sorted(dets))
        det_sets.append(ds)
        obs_flips.append(oflip)
        for d in ds:
            det_mechs[d].append(mid)
        for i in range(len(ds)):
            for j in range(i + 1, len(ds)):
                adj[ds[i]].add(ds[j])
                adj[ds[j]].add(ds[i])

    rates_arr = np.array(rates, dtype=np.float64)
    u_det = np.zeros(n_det, dtype=np.float64)
    for d in range(n_det):
        prod = 1.0
        for mid in det_mechs[d]:
            prod *= 1.0 - 2.0 * rates_arr[mid]
        u_det[d] = 0.5 * (1.0 - prod)

    return DemData(
        name=f"{circuit_type} d={distance} p={p}",
        n_det=n_det,
        rates=rates_arr,
        det_sets=det_sets,
        obs_flips=np.array(obs_flips, dtype=np.int8),
        adj=adj,
        det_mechs=det_mechs,
        u_det=u_det,
    )


def greedy_coloring_masks(dem: DemData) -> list[tuple[int, ...]]:
    """Balanced greedy coloring in descending detector degree (smallest compatible mask)."""
    order = sorted(range(dem.n_det), key=lambda d: (-len(dem.adj[d]), d))
    colors: list[list[int]] = []
    color_sets: list[set[int]] = []
    for d in order:
        best_idx = None
        best_size = None
        for idx, cset in enumerate(color_sets):
            if dem.adj[d].isdisjoint(cset):
                sz = len(cset)
                if best_size is None or sz < best_size:
                    best_size = sz
                    best_idx = idx
        if best_idx is None:
            colors.append([d])
            color_sets.append({d})
        else:
            colors[best_idx].append(d)
            color_sets[best_idx].add(d)
    masks = [tuple(sorted(c)) for c in colors]
    # Verify disjointness of incident mechanism sets within every mask
    for mask in masks:
        seen: set[int] = set()
        for d in mask:
            for mid in dem.det_mechs[d]:
                assert mid not in seen, f"Overlap in mask {mask} at mech {mid}"
                seen.add(mid)
    return masks


def mask_rho_and_cond_mean(dem: DemData, mask: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Exact rho_t = P_p(T_A = t) and E_p[K | T_A = t] for t=0..|A| via Phi_A(z, u) at z=1."""
    n = len(mask)
    if n == 0:
        return np.array([1.0]), np.array([float(dem.rates.sum())])

    in_mask_mechs: set[int] = set()
    # For each detector group G_i, evaluate D_{G_i}^+(1), D_{G_i}^-(1),
    # and derivatives d/dz D_{G_i}^+(1), d/dz D_{G_i}^-(1).
    # Note: D_J(1) = 1, D_J(-1) = prod_{j in J} (1 - 2 r_j)
    #       D_J'(1) = sum_{j in J} r_j
    #       D_J'(-1) = sum_{j in J} r_j * prod_{l != j} (1 - 2 r_l)
    p_even = np.zeros(n, dtype=np.float64)
    p_odd = np.zeros(n, dtype=np.float64)
    dp_even = np.zeros(n, dtype=np.float64)
    dp_odd = np.zeros(n, dtype=np.float64)

    for idx, d in enumerate(mask):
        mechs = dem.det_mechs[d]
        in_mask_mechs.update(mechs)
        r = dem.rates[mechs]
        a = 1.0 - 2.0 * r
        prod_all = float(np.prod(a))
        d1 = float(np.sum(r))
        # D'(-1) = sum_j r_j * prod_{l != j} (1 - 2 r_l)
        # Since r_j < 0.5, a_j > 0
        dm1 = float(np.sum(r * (prod_all / a)))
        p_even[idx] = 0.5 * (1.0 + prod_all)
        p_odd[idx] = 0.5 * (1.0 - prod_all)
        dp_even[idx] = 0.5 * (d1 - dm1)
        dp_odd[idx] = 0.5 * (d1 + dm1)

    # Free mechanisms U: D_U(1) = 1, D_U'(1) = sum_{j in U} r_j
    free_mean = float(dem.rates.sum() - sum(dem.rates[j] for j in in_mask_mechs))

    # Maintain polynomial P(u) = Phi_A(1, u) and Q(u) = d/dz Phi_A(z, u)|_{z=1}
    P = np.zeros(n + 1, dtype=np.float64)
    Q = np.zeros(n + 1, dtype=np.float64)
    P[0] = 1.0
    Q[0] = free_mean

    for idx in range(n):
        pe, po = p_even[idx], p_odd[idx]
        dpe, dpo = dp_even[idx], dp_odd[idx]
        newP = np.zeros(n + 1, dtype=np.float64)
        newQ = np.zeros(n + 1, dtype=np.float64)
        newP[: idx + 1] += P[: idx + 1] * pe
        newP[1 : idx + 2] += P[: idx + 1] * po
        newQ[: idx + 1] += Q[: idx + 1] * pe + P[: idx + 1] * dpe
        newQ[1 : idx + 2] += Q[: idx + 1] * po + P[: idx + 1] * dpo
        P, Q = newP, newQ

    cond_mean = np.divide(Q, P, out=np.zeros_like(Q), where=P > 0)
    return P, cond_mean


def max_weight_independent_set(nodes: list[int], adj: list[set[int]], weights: np.ndarray) -> tuple[tuple[int, ...], int]:
    """Exact maximum-weight independent set and maximum cardinality alpha_s on small induced subgraph."""
    k = len(nodes)
    # Branch-and-bound / backtracking over induced subgraph (|s| <= 25 here)
    nbr_mask = [0] * k
    idx_map = {v: i for i, v in enumerate(nodes)}
    for i, u in enumerate(nodes):
        m = 0
        for v in adj[u]:
            if v in idx_map:
                m |= 1 << idx_map[v]
        nbr_mask[i] = m

    w = [float(weights[u]) for u in nodes]
    best_w = -1.0
    best_set = 0
    best_card = 0

    # Suffix sums for pruning
    suf_w = [0.0] * (k + 1)
    for i in range(k - 1, -1, -1):
        suf_w[i] = suf_w[i + 1] + w[i]

    def dfs_weight(i: int, avail: int, cur_w: float, cur_set: int) -> None:
        nonlocal best_w, best_set
        if cur_w > best_w:
            best_w = cur_w
            best_set = cur_set
        if i == k or cur_w + suf_w[i] <= best_w:
            return
        if (avail >> i) & 1:
            dfs_weight(i + 1, avail & ~(nbr_mask[i] | (1 << i)), cur_w + w[i], cur_set | (1 << i))
        dfs_weight(i + 1, avail & ~(1 << i), cur_w, cur_set)

    def dfs_card(i: int, avail: int, cur_c: int) -> None:
        nonlocal best_card
        if cur_c > best_card:
            best_card = cur_c
        if i == k or cur_c + avail.bit_count() <= best_card:
            return
        if (avail >> i) & 1:
            dfs_card(i + 1, avail & ~(nbr_mask[i] | (1 << i)), cur_c + 1)
        dfs_card(i + 1, avail & ~(1 << i), cur_c)

    full = (1 << k) - 1
    dfs_weight(0, full, 0.0, 0)
    dfs_card(0, full, 0)
    chosen = tuple(sorted(nodes[i] for i in range(k) if (best_set >> i) & 1))
    return chosen, best_card


def sample_targets_by_k(
    dem: DemData,
    k_faults: int,
    n_targets: int,
    seed: int,
    require_flip: bool = False,
    max_weight_s: int | None = None,
) -> list[tuple[frozenset[int], float, int]]:
    """Sample distinct syndromes with exactly k_faults mechanisms, returning (syndrome, witness_prob, k)."""
    rng = np.random.default_rng(seed)
    odds = dem.rates / (1.0 - dem.rates)
    probs = odds / odds.sum()
    log_base = float(np.sum(np.log1p(-dem.rates)))
    seen: set[frozenset[int]] = set()
    targets: list[tuple[frozenset[int], float, int]] = []
    attempts = 0
    while len(targets) < n_targets and attempts < 200_000:
        attempts += 1
        mechs = rng.choice(len(dem.rates), size=k_faults, replace=False, p=probs)
        if require_flip and int(np.bitwise_xor.reduce(dem.obs_flips[mechs])) != 1:
            continue
        syn: set[int] = set()
        for m in mechs:
            for d in dem.det_sets[m]:
                if d in syn:
                    syn.remove(d)
                else:
                    syn.add(d)
        if not syn:
            continue
        if max_weight_s is not None and len(syn) > max_weight_s:
            continue
        fs = frozenset(syn)
        if fs in seen:
            continue
        seen.add(fs)
        # Exact single-history witness probability P_p(e_s)
        ell_s = math.exp(log_base + float(np.sum(np.log(odds[mechs]))))
        targets.append((fs, ell_s, k_faults))
    return targets


def solve_coverage_lps(
    dem: DemData,
    targets: list[tuple[frozenset[int], float, int]],
    masks: list[tuple[int, ...]],
    t_range: list[int],
    eps: float,
    N_budget: int,
    delta: float,
) -> dict:
    """Build B_{sb} and mu_b, solve max-tau_* LP and min-Kbar LP at tau = 1 - (delta/M)^(1/N)."""
    e_k_nat = float(dem.rates.sum())
    # Library starts with natural pair (empty mask, t=0)
    pairs: list[tuple[tuple[int, ...], int, float, float]] = [((), 0, 1.0, e_k_nat)]
    for mask in masks:
        rho, cond_m = mask_rho_and_cond_mean(dem, mask)
        for t in t_range:
            if 1 <= t <= len(mask) and rho[t] > 0:
                mu_b = eps * e_k_nat + (1.0 - eps) * float(cond_m[t])
                pairs.append((mask, t, float(rho[t]), mu_b))

    M = len(targets)
    P_cnt = len(pairs)
    B = np.zeros((M, P_cnt), dtype=np.float64)
    mu = np.array([pr[3] for pr in pairs], dtype=np.float64)

    for si, (syn, ell_s, _) in enumerate(targets):
        for bi, (mask, t, rho_b, _) in enumerate(pairs):
            if t == 0:
                lam = 1.0
            else:
                ta = sum(1 for d in mask if d in syn)
                lam = eps + ((1.0 - eps) / rho_b if ta == t else 0.0)
            B[si, bi] = ell_s * lam

    # 1. Solve max tau_* subject to (B x)_s >= tau_*, sum x = 1, x >= 0
    # Rescale B so HiGHS tolerances (~1e-7) do not clip tiny O(p^k) probabilities.
    row_min_max = float(np.min(np.max(B, axis=1)))
    scale = 1.0 / row_min_max if row_min_max > 0 else 1.0
    B_scaled = B * scale

    c_max = np.zeros(P_cnt + 1)
    c_max[-1] = -1.0
    A_ub = np.hstack([-B_scaled, np.ones((M, 1))])
    b_ub = np.zeros(M)
    A_eq = np.zeros((1, P_cnt + 1))
    A_eq[0, :P_cnt] = 1.0
    b_eq = np.array([1.0])
    bounds = [(0.0, None)] * P_cnt + [(0.0, None)]
    res_tau = linprog(c_max, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    tau_star = float(-res_tau.fun / scale) if res_tau.success else 0.0

    # 2. Required tau for simultaneous coverage at (N_budget, delta)
    tau_req = 1.0 - (delta / M) ** (1.0 / N_budget)
    feasible = tau_star >= tau_req
    kbar_min = float("nan")
    x_opt = None
    active_pairs = 0
    if feasible:
        res_k = linprog(
            mu,
            A_ub=-B_scaled,
            b_ub=-np.full(M, tau_req * scale),
            A_eq=np.ones((1, P_cnt)),
            b_eq=np.array([1.0]),
            bounds=[(0.0, None)] * P_cnt,
            method="highs",
        )
        if res_k.success:
            kbar_min = float(res_k.fun)
            x_opt = res_k.x
            active_pairs = int(np.sum(x_opt > 1e-9))

    # Count targets hit by at least one forced pair
    forced_hits = int(np.sum(np.any(B[:, 1:] > np.array([t[1] for t in targets])[:, None] * eps * 1.01, axis=1)))
    min_ell = min(t[1] for t in targets)
    n_nat_req = math.ceil(math.log(M / delta) / min_ell)
    n_lp_upper = math.ceil(math.log(M / delta) / tau_star) if tau_star > 0 else float("inf")
    n_lp_lower = (1.0 - delta) / tau_star if tau_star > 0 else float("inf")

    return {
        "n_pairs": P_cnt,
        "forced_hits": forced_hits,
        "tau_star": tau_star,
        "tau_req": tau_req,
        "feasible": feasible,
        "kbar_min": kbar_min,
        "active_pairs": active_pairs,
        "n_nat_req": n_nat_req,
        "n_lp_upper": n_lp_upper,
        "n_lp_lower": n_lp_lower,
        "B": B,
        "mu": mu,
        "x_opt": x_opt,
        "pairs": pairs,
    }


def simulate_adaptive_vs_static(
    B: np.ndarray,
    mu: np.ndarray,
    x_static: np.ndarray,
    tau_req: float,
    N_budget: int,
    n_trials: int,
    seed: int = 2026,
) -> dict:
    """Exact event-time simulation of Static LP vs. Proposition 4 Adaptive 2-pair rule."""
    rng = np.random.default_rng(seed)
    M, P_cnt = B.shape
    static_kbar = float(mu @ x_static)
    static_p = B @ x_static  # visit prob per draw for each target (disjoint events)

    # Exact static miss rate by Monte Carlo over geometric waiting times / multinomial
    # Actually, since targets are disjoint syndromes, at each draw we hit target s with prob static_p[s].
    # For fast exact simulation of N_budget draws, we sample the time to next unseen-set hit!
    def run_policy(adaptive: bool) -> tuple[float, float, int]:
        misses = 0
        total_mean_k = 0.0
        max_support = 0
        for _ in range(n_trials):
            unseen = list(range(M))
            draws_left = N_budget
            cum_k = 0.0
            while unseen and draws_left > 0:
                if not adaptive:
                    p_vec = static_p[unseen]
                    step_mu = static_kbar
                    supp = int(np.sum(x_static > 1e-9))
                else:
                    # Proposition 4: min mu^T x s.t. mean_{s in U} (B x)_s >= tau_req
                    v_b = B[unseen].mean(axis=0)
                    best_mu = float("inf")
                    best_pair = None
                    # Single-pair vertices
                    for b in range(P_cnt):
                        if v_b[b] >= tau_req - 1e-18 and mu[b] < best_mu:
                            best_mu = float(mu[b])
                            best_pair = (b, None, 1.0)
                    # Two-pair vertices
                    lo = np.where(v_b < tau_req)[0]
                    hi = np.where(v_b > tau_req)[0]
                    for b1 in lo:
                        for b2 in hi:
                            xb1 = (v_b[b2] - tau_req) / (v_b[b2] - v_b[b1])
                            m_val = xb1 * mu[b1] + (1.0 - xb1) * mu[b2]
                            if m_val < best_mu:
                                best_mu = float(m_val)
                                best_pair = (int(b1), int(b2), float(xb1))
                    assert best_pair is not None
                    b1, b2, xb1 = best_pair
                    if b2 is None:
                        p_vec = B[unseen, b1]
                        supp = 1
                    else:
                        p_vec = xb1 * B[unseen, b1] + (1.0 - xb1) * B[unseen, b2]
                        supp = 2
                    step_mu = best_mu
                max_support = max(max_support, supp)
                p_hit = float(np.sum(p_vec))
                # Geometric waiting time (1-indexed) to next hit of any unseen target
                wait = int(rng.geometric(p_hit))
                if wait > draws_left:
                    cum_k += draws_left * step_mu
                    draws_left = 0
                else:
                    cum_k += wait * step_mu
                    draws_left -= wait
                    # Choose which unseen target was hit
                    hit_idx = int(rng.choice(len(unseen), p=p_vec / p_hit))
                    unseen.pop(hit_idx)
            if unseen:
                misses += 1
            else:
                # After all targets seen, adaptive drops constraint -> natural pair (index 0)
                rem_mu = float(mu[0]) if adaptive else static_kbar
                cum_k += draws_left * rem_mu
            total_mean_k += cum_k / N_budget
        return misses / n_trials, total_mean_k / n_trials, max_support

    st_miss, st_k, st_supp = run_policy(adaptive=False)
    ad_miss, ad_k, ad_supp = run_policy(adaptive=True)
    return {
        "static_miss": st_miss,
        "static_kbar": st_k,
        "static_support": st_supp,
        "adaptive_miss": ad_miss,
        "adaptive_kbar": ad_k,
        "adaptive_max_support": ad_supp,
    }


def main() -> None:
    t0 = time.perf_counter()
    eps = 0.05
    delta = 0.05
    N_bench = 25_600_000  # 100k updates * batch size 256

    print(f"Stim {stim.__version__}, NumPy {np.__version__}")
    print(f"Protocol: eps={eps}, delta={delta}, N={N_bench:,}\n")

    # =========================================================================
    # 1. d=5 rotated surface code (p=0.001)
    # =========================================================================
    d5 = build_dem("surface_code:rotated_memory_z", distance=5, rounds=5, p=0.001)
    d5_masks = greedy_coloring_masks(d5)
    print(f"=== {d5.name} ===")
    print(f"n_det={d5.n_det}, m={len(d5.rates)}, E_p[K]={d5.rates.sum():.4f}, "
          f"greedy masks={len(d5_masks)} (sizes {min(len(m) for m in d5_masks)}--{max(len(m) for m in d5_masks)})")
    print(f"sum u_i/(1-u_i) = {np.sum(d5.u_det / (1.0 - d5.u_det)):.4f}")

    # Sample 20 distinct K=3 logical-flip syndromes
    d5_targets = sample_targets_by_k(d5, k_faults=3, n_targets=20, seed=42, require_flip=True)
    d5_alphas = []
    d5_aug_masks = list(d5_masks)
    seen_masks = set(d5_masks)
    neg_log_u = -np.log(np.maximum(d5.u_det, 1e-300))
    for syn, _, _ in d5_targets:
        mwis, alpha_s = max_weight_independent_set(sorted(syn), d5.adj, neg_log_u)
        d5_alphas.append(alpha_s)
        if mwis and mwis not in seen_masks:
            seen_masks.add(mwis)
            d5_aug_masks.append(mwis)
    print(f"d=5 targets: M={len(d5_targets)} distinct K=3 logical-flip syndromes; "
          f"alpha_s counts: min={min(d5_alphas)}, max={max(d5_alphas)}, alpha_s==3: {sum(a == 3 for a in d5_alphas)}/{len(d5_alphas)}")

    # Compare: (a) Benchmark window T=6..10 on 9 greedy masks (excludes k*=3!)
    res_d5_bench = solve_coverage_lps(d5, d5_targets, d5_masks, t_range=list(range(6, 11)), eps=eps, N_budget=N_bench, delta=delta)
    # (b) Greedy masks with t=1..6
    res_d5_greedy = solve_coverage_lps(d5, d5_targets, d5_masks, t_range=list(range(1, 7)), eps=eps, N_budget=N_bench, delta=delta)
    # (c) Augmented with MWIS masks, t=1..6
    res_d5_aug = solve_coverage_lps(d5, d5_targets, d5_aug_masks, t_range=list(range(1, 7)), eps=eps, N_budget=N_bench, delta=delta)

    for label, r in [(f"Benchmark window (T=6..10, {len(d5_masks)} masks)", res_d5_bench),
                     (f"Greedy library (T=1..6, {len(d5_masks)} masks)", res_d5_greedy),
                     ("MWIS-augmented (T=1..6)", res_d5_aug)]:
        print(f"  [{label}] pairs={r['n_pairs']}, forced_hits={r['forced_hits']}/20, "
              f"tau_*={r['tau_star']:.3e} (req={r['tau_req']:.3e}), feasible={r['feasible']}, "
              f"Kbar_min={r['kbar_min']:.3f}, active={r['active_pairs']}, "
              f"N_nat={r['n_nat_req']:.2e}, N_LP_upper={r['n_lp_upper']:.2e}")

    if res_d5_aug["feasible"]:
        sim_d5 = simulate_adaptive_vs_static(
            res_d5_aug["B"], res_d5_aug["mu"], res_d5_aug["x_opt"],
            res_d5_aug["tau_req"], N_bench, n_trials=2000, seed=101,
        )
        print(f"  [d=5 Adaptive vs Static (2000 trials at N=25.6M)] "
              f"Static: miss={sim_d5['static_miss']:.4f}, Kbar={sim_d5['static_kbar']:.4f} (supp={sim_d5['static_support']}); "
              f"Adaptive: miss={sim_d5['adaptive_miss']:.4f}, Kbar={sim_d5['adaptive_kbar']:.4f} (max_supp={sim_d5['adaptive_max_support']})")

    # =========================================================================
    # 2. d=7 cyclic-XYZ color code (p=0.001)
    # =========================================================================
    c7 = build_dem("color_code:memory_xyz", distance=7, rounds=7, p=0.001)
    c7_masks = greedy_coloring_masks(c7)
    print(f"\n=== {c7.name} ===")
    print(f"n_det={c7.n_det}, m={len(c7.rates)}, E_p[K]={c7.rates.sum():.4f}, "
          f"greedy masks={len(c7_masks)} (sizes {min(len(m) for m in c7_masks)}--{max(len(m) for m in c7_masks)})")
    print(f"sum u_i/(1-u_i) = {np.sum(c7.u_det / (1.0 - c7.u_det)):.4f}")

    # Sample 20 distinct K=4 syndromes with low-to-moderate |s| <= 12 (the regime where PSS trails FSS in Fig. 6(c))
    c7_targets = sample_targets_by_k(c7, k_faults=4, n_targets=20, seed=42, require_flip=True, max_weight_s=12)
    c7_alphas = []
    c7_aug_masks = list(c7_masks)
    seen_c7 = set(c7_masks)
    neg_log_u_c7 = -np.log(np.maximum(c7.u_det, 1e-300))
    for syn, _, _ in c7_targets:
        mwis, alpha_s = max_weight_independent_set(sorted(syn), c7.adj, neg_log_u_c7)
        c7_alphas.append(alpha_s)
        if mwis and mwis not in seen_c7:
            seen_c7.add(mwis)
            c7_aug_masks.append(mwis)
    alpha_hist = {a: c7_alphas.count(a) for a in sorted(set(c7_alphas))}
    print(f"d=7 color targets: M={len(c7_targets)} distinct K=4 logical-flip syndromes (|s|<=12); "
          f"alpha_s histogram={alpha_hist}")

    # (a) Benchmark window T=4..8 on 15 greedy masks
    res_c7_bench = solve_coverage_lps(c7, c7_targets, c7_masks, t_range=list(range(4, 9)), eps=eps, N_budget=N_bench, delta=delta)
    # (b) 15 greedy masks with relaxed window T=1..8
    res_c7_greedy = solve_coverage_lps(c7, c7_targets, c7_masks, t_range=list(range(1, 9)), eps=eps, N_budget=N_bench, delta=delta)
    # (c) MWIS-augmented masks with T=1..8
    res_c7_aug = solve_coverage_lps(c7, c7_targets, c7_aug_masks, t_range=list(range(1, 9)), eps=eps, N_budget=N_bench, delta=delta)
    # (d) Subset of targets with alpha_s == 4 under benchmark window T=4..8: greedy vs MWIS-augmented
    c7_a4_targets = [t for t, a in zip(c7_targets, c7_alphas) if a >= 4]
    res_c7_a4_greedy = solve_coverage_lps(c7, c7_a4_targets, c7_masks, t_range=list(range(4, 9)), eps=eps, N_budget=N_bench, delta=delta)
    res_c7_a4_aug = solve_coverage_lps(c7, c7_a4_targets, c7_aug_masks, t_range=list(range(4, 9)), eps=eps, N_budget=N_bench, delta=delta)

    for label, r in [("Benchmark window (T=4..8, 15 masks, all 20)", res_c7_bench),
                     ("Relaxed greedy (T=1..8, 15 masks, all 20)", res_c7_greedy),
                     ("MWIS-augmented (T=1..8, all 20)", res_c7_aug),
                     (f"alpha_s=4 subset ({len(c7_a4_targets)} targets, T=4..8, 15 masks)", res_c7_a4_greedy),
                     (f"alpha_s=4 subset ({len(c7_a4_targets)} targets, T=4..8, MWIS-aug)", res_c7_a4_aug)]:
        m_tot = r["B"].shape[0]
        print(f"  [{label}] pairs={r['n_pairs']}, forced_hits={r['forced_hits']}/{m_tot}, "
              f"tau_*={r['tau_star']:.3e} (req={r['tau_req']:.3e}), feasible={r['feasible']}, "
              f"Kbar_min={r['kbar_min']:.3f}, active={r['active_pairs']}, "
              f"N_nat={r['n_nat_req']:.2e}, N_LP_upper={r['n_lp_upper']:.2e}")

    if res_c7_aug["feasible"]:
        sim_c7 = simulate_adaptive_vs_static(
            res_c7_aug["B"], res_c7_aug["mu"], res_c7_aug["x_opt"],
            res_c7_aug["tau_req"], N_bench, n_trials=2000, seed=202,
        )
        print(f"  [d=7 color Adaptive vs Static (2000 trials at N=25.6M)] "
              f"Static: miss={sim_c7['static_miss']:.4f}, Kbar={sim_c7['static_kbar']:.4f} (supp={sim_c7['static_support']}); "
              f"Adaptive: miss={sim_c7['adaptive_miss']:.4f}, Kbar={sim_c7['adaptive_kbar']:.4f} (max_supp={sim_c7['adaptive_max_support']})")

    print(f"\nElapsed: {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
