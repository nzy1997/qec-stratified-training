"""Exact population verification of the two-round distance-3 surface-code stress test.

Propagates exact floating-point joint probabilities over (K, s, y) across all
2^16 syndromes and K <= K_cap for the unsplit Stim detector error model (DEM)
of `surface_code:rotated_memory_z` (distance=3, rounds=2, uniform noise p=0.001).

Verifies:
  1. Disjointness of mask A = {0, 3, 4, 11, 12, 15} and agreement between the
     exact propagated (K, T_A) joint law and the closed-form generating function
     Phi_A(z, u).
  2. Exact posterior preservation under PSS (95% forced T=2, 5% natural) vs.
     posterior reversal under the matched-K control on detector-2-only and
     exact target MAP logical error rates across all 2^16 syndromes.
  3. Detector-5-only target flip probability and the mild tilt g(s) ~ 10^{T(s)}.
"""
from __future__ import annotations

import numpy as np
import stim


def build_d3_dem(p: float = 0.001) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=3,
        rounds=2,
        after_clifford_depolarization=p,
        before_round_data_depolarization=p,
        before_measure_flip_probability=p,
        after_reset_flip_probability=p,
    )
    dem = circuit.detector_error_model(
        decompose_errors=False,
        approximate_disjoint_errors=False,
    )
    rates: list[float] = []
    det_masks: list[int] = []
    obs_flips: list[int] = []
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        rates.append(float(inst.args_copy()[0]))
        dmask = 0
        oflip = 0
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                dmask ^= 1 << t.val
            elif t.is_logical_observable_id() and t.val == 0:
                oflip ^= 1
        det_masks.append(dmask)
        obs_flips.append(oflip)
    return dem.num_detectors, np.array(rates, dtype=np.float64), np.array(det_masks, dtype=np.int32), np.array(obs_flips, dtype=np.int32)


def propagate_joint_mass(
    n_det: int,
    rates: np.ndarray,
    det_masks: np.ndarray,
    obs_flips: np.ndarray,
    k_cap: int = 16,
) -> tuple[np.ndarray, float]:
    """Propagate exact joint mass P_p(K, s, y) for K = 0..k_cap over all 2^n_det syndromes."""
    n_syn = 1 << n_det
    mass = np.zeros((k_cap + 1, n_syn, 2), dtype=np.float64)
    mass[0, 0, 0] = 1.0
    dropped = 0.0
    idx = np.arange(n_syn, dtype=np.int32)
    for r, dmask, oflip in zip(rates, det_masks, obs_flips):
        shifted_s = idx ^ dmask
        dropped += float(mass[k_cap].sum() * r)
        for k in range(k_cap, 0, -1):
            prev = mass[k - 1]
            if oflip:
                add0 = prev[shifted_s, 1]
                add1 = prev[shifted_s, 0]
            else:
                add0 = prev[shifted_s, 0]
                add1 = prev[shifted_s, 1]
            mass[k, :, 0] = mass[k, :, 0] * (1.0 - r) + add0 * r
            mass[k, :, 1] = mass[k, :, 1] * (1.0 - r) + add1 * r
        mass[0] *= (1.0 - r)
    return mass, dropped


def generating_function_joint(
    mask_detectors: list[int],
    rates: np.ndarray,
    det_masks: np.ndarray,
    k_cap: int,
) -> np.ndarray:
    """Compute [z^k u^t] Phi_A(z, u) directly from disjoint mechanism groups."""
    groups: dict[int, list[int]] = {d: [] for d in mask_detectors}
    free: list[int] = []
    for j, dm in enumerate(det_masks):
        hits = [d for d in mask_detectors if (dm >> d) & 1]
        assert len(hits) <= 1, f"Mechanism {j} hits multiple mask detectors: {hits}"
        if hits:
            groups[hits[0]].append(j)
        else:
            free.append(j)

    def poly_prod(indices: list[int]) -> np.ndarray:
        poly = np.zeros(k_cap + 1, dtype=np.float64)
        poly[0] = 1.0
        for j in indices:
            r = rates[j]
            poly[1:] = poly[1:] * (1.0 - r) + poly[:-1] * r
            poly[0] *= (1.0 - r)
        return poly

    n_mask = len(mask_detectors)
    phi = np.zeros((k_cap + 1, n_mask + 1), dtype=np.float64)
    phi[:, 0] = poly_prod(free)

    for d in mask_detectors:
        dj = poly_prod(groups[d])
        even = np.where(np.arange(k_cap + 1) % 2 == 0, dj, 0.0)
        odd = np.where(np.arange(k_cap + 1) % 2 == 1, dj, 0.0)
        nxt = np.zeros_like(phi)
        for t in range(n_mask + 1):
            c_even = np.convolve(phi[:, t], even)[: k_cap + 1]
            nxt[:, t] += c_even
            if t + 1 <= n_mask:
                c_odd = np.convolve(phi[:, t], odd)[: k_cap + 1]
                nxt[:, t + 1] += c_odd
        phi = nxt
    return phi


def main() -> None:
    p = 0.001
    k_cap = 16
    mask_detectors = [0, 3, 4, 11, 12, 15]
    n_det, rates, det_masks, obs_flips = build_d3_dem(p)
    print(f"Stim {stim.__version__}, NumPy {np.__version__}")
    print(f"d=3, rounds=2, p={p}: n_det={n_det}, n_mech={len(rates)}")

    mass, dropped = propagate_joint_mass(n_det, rates, det_masks, obs_flips, k_cap=k_cap)
    print(f"Omitted tail mass (K>{k_cap}): {dropped:.3e}")

    # Compute T_A(s) for all 2^16 syndromes
    n_syn = 1 << n_det
    s_vals = np.arange(n_syn, dtype=np.int32)
    t_of_s = np.zeros(n_syn, dtype=np.int32)
    for d in mask_detectors:
        t_of_s += (s_vals >> d) & 1

    # Verify joint (K, T_A) against generating function Phi_A(z, u)
    phi_gf = generating_function_joint(mask_detectors, rates, det_masks, k_cap=k_cap)
    mass_ks = mass.sum(axis=2)  # (K, s)
    phi_prop = np.zeros_like(phi_gf)
    for t in range(len(mask_detectors) + 1):
        phi_prop[:, t] = mass_ks[:, t_of_s == t].sum(axis=1)
    max_gf_diff = float(np.max(np.abs(phi_prop - phi_gf)))
    print(f"Max |Phi_A(prop) - Phi_A(GF)|: {max_gf_diff:.3e}")

    # Marginals pi_k = P_p(K=k), rho_t = P_p(T_A=t)
    pi_k = phi_prop.sum(axis=1)
    rho_t = phi_prop.sum(axis=0)

    # Stress-test PSS law: eps=0.05 natural + 0.95 forced T=2
    eps = 0.05
    v_t = eps * rho_t
    v_t[2] += 1.0 - eps
    w_match = np.sum(phi_prop * (v_t / rho_t)[None, :], axis=1)

    ratio_k2_k1 = (w_match[2] / pi_k[2]) / (w_match[1] / pi_k[1])
    print(f"w1={w_match[1]:.5f}, w2={w_match[2]:.5f}, (w2/pi2)/(w1/pi1)={ratio_k2_k1:.2f}")

    # Target physical joint P_p(s, y)
    p_sy = mass.sum(axis=0)  # (s, 2)
    p_s = p_sy.sum(axis=1)

    # PSS joint Q_v(s, y)
    mult_t = (v_t / rho_t)[t_of_s]
    q_pss_sy = p_sy * mult_t[:, None]

    # Matched-K joint Q_w(s, y)
    mult_k = np.divide(w_match, pi_k, out=np.zeros_like(w_match), where=pi_k > 0)
    q_mk_sy = np.tensordot(mult_k, mass, axes=(0, 0))  # (s, 2)

    # Check detector-2-only and detector-5-only syndromes
    s_det2 = 1 << 2
    s_det5 = 1 << 5
    p_flip_det2_phys = p_sy[s_det2, 1] / p_s[s_det2]
    p_flip_det2_pss = q_pss_sy[s_det2, 1] / q_pss_sy[s_det2].sum()
    p_flip_det2_mk = q_mk_sy[s_det2, 1] / q_mk_sy[s_det2].sum()
    p_flip_det5_phys = p_sy[s_det5, 1] / p_s[s_det5]
    print(
        f"Detector 2 only: phys={p_flip_det2_phys:.5f}, "
        f"PSS={p_flip_det2_pss:.5f}, Matched-K={p_flip_det2_mk:.5f}"
    )
    print(f"Detector 5 only: phys={p_flip_det5_phys:.4f}")

    # Evaluate target LER of MAP rules under PSS vs Matched-K
    dec_pss = (q_pss_sy[:, 1] > q_pss_sy[:, 0]).astype(np.int32)
    dec_mk = (q_mk_sy[:, 1] > q_mk_sy[:, 0]).astype(np.int32)
    ler_pss = float(p_sy[s_vals, 1 - dec_pss].sum())
    ler_mk = float(p_sy[s_vals, 1 - dec_mk].sum())
    print(f"Target MAP LER: PSS={ler_pss * 100:.5f}%, Matched-K={ler_mk * 100:.3f}%")

    # Mild tilt g(s) ~ 10^{T(s)}
    tilt = 10.0 ** np.arange(len(mask_detectors) + 1)
    v_mild = (rho_t * tilt) / float(np.sum(rho_t * tilt))
    w_mild = np.sum(phi_prop * (v_mild / rho_t)[None, :], axis=1)
    mult_k_mild = np.divide(w_mild, pi_k, out=np.zeros_like(w_mild), where=pi_k > 0)
    q_mild_sy = np.tensordot(mult_k_mild, mass, axes=(0, 0))
    dec_mild = (q_mild_sy[:, 1] > q_mild_sy[:, 0]).astype(np.int32)
    ler_mild = float(p_sy[s_vals, 1 - dec_mild].sum())
    rel_excess = (ler_mild - ler_pss) / ler_pss * 100.0
    print(f"Mild tilt g(s)~10^T(s): Matched-K LER={ler_mild * 100:.5f}%, rel excess={rel_excess:.3f}%")


if __name__ == "__main__":
    main()
