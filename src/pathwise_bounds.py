"""Three-term truncated pathwise identity (A) and two-sided KL/Jensen bounds (B).

Implements the exact error decomposition on the regularized window [t_min, T] for any
smooth surrogate potential V_hat in C^{2,1}(\bar{D} x [t_min, T]), keeping all three
error sources explicit:
  1. Boundary discrepancy:   delta_BC / eps = (V_hat - 0) / eps   on exit {tau_D < T - eta}
  2. Short-time discrepancy: delta_IC / eps = (V_hat - V) / eps   on non-exit {tau_D >= T - eta}
  3. Viscous HJB residual:   (1 / eps) int_0^sigma R_HJB[V_hat](X_s, T - s) ds
(plus optional reflecting local-time flux term on B1/B3).

By strong Markov property and Girsanov change of measure:
  Identity (A):  P_f / P_hat = E_{P_tilde}[exp(Z)],   P_hat / P_f = E_{P*}[exp(-Z)]
  Bound (B):     E_{P_tilde}[Z] <= log(P_f / P_hat) <= E_{P*}[Z] = E_{P_tilde}[Z e^Z] / E_{P_tilde}[e^Z]
with exact gaps KL(P_tilde || P*) on the left and KL(P* || P_tilde) on the right.
"""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np
from scipy.special import logsumexp


def compute_pathwise_summary(
    z_vals: np.ndarray,
    d_end_vals: np.ndarray,
    int_res_vals: np.ndarray,
    hit_mask: np.ndarray,
    v_hat_x0: float,
    eps: float,
    d_lt_vals: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute Identity (A), two-sided Bound (B), KL gaps, and 3-term error budget."""
    z = np.asarray(z_vals, dtype=np.float64)
    d_end = np.asarray(d_end_vals, dtype=np.float64)
    r_int = np.asarray(int_res_vals, dtype=np.float64)
    if eps <= 0.0:
        raise ValueError("eps must be strictly positive.")
    hit = np.asarray(hit_mask, dtype=bool)
    n = len(z)

    # Numerically stable Identity (A): log(P_f / P_hat) = log E_Ptilde[exp(Z)]
    log_e_ez = float(logsumexp(z) - math.log(n))
    # Self-normalized IS estimate of E_{P*}[Z] = E_{Ptilde}[Z e^Z] / E_{Ptilde}[e^Z]
    w_norm = np.exp(z - logsumexp(z))
    lb = float(np.mean(z))
    ub = float(np.sum(w_norm * z))
    # SE of Identity (A) in log space via delta method on exp(Z)
    ez_shifted = np.exp(z - np.max(z))
    m1 = float(np.mean(ez_shifted))
    se_m1 = float(np.std(ez_shifted, ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    se_log_ratio = se_m1 / max(m1, 1e-300)

    # KL gaps (exact up to MC sampling noise)
    kl_left = log_e_ez - lb   # KL(P_tilde || P*) >= 0
    kl_right = ub - log_e_ez  # KL(P* || P_tilde) >= 0

    # ESS of the self-normalized P* weights
    ess_pstar_pct = float(100.0 / (n * max(float(np.sum(w_norm * w_norm)), 1e-300)))

    # 3-term budget (in nats under P_tilde)
    term_bc = float(np.mean(np.abs(d_end[hit]))) if np.any(hit) else 0.0
    term_ic = float(np.mean(np.abs(d_end[~hit]))) if np.any(~hit) else 0.0
    term_res = float(np.mean(np.abs(r_int)))
    term_res_signed = float(np.mean(r_int))
    term_lt = float(np.mean(np.abs(d_lt_vals))) if d_lt_vals is not None else 0.0

    # Mode A implied log-probability and interval [log P_hat + LB, log P_hat + UB]
    log_p_hat = -float(v_hat_x0) / float(eps)
    log_p_a = log_p_hat + log_e_ez

    # Signed contributions of each term inside LB = E[Z]
    mean_bc_contrib = float(np.sum(d_end[hit]) / n) if np.any(hit) else 0.0
    mean_ic_contrib = float(np.sum(d_end[~hit]) / n) if np.any(~hit) else 0.0

    return {
        "n_paths": int(n),
        "hit_rate_tilted": float(np.mean(hit)),
        "log_ratio_identity_A": log_e_ez,
        "log_ratio_se": se_log_ratio,
        "log10_ratio_identity_A": log_e_ez / math.log(10.0),
        "bound_B_lb": lb,
        "bound_B_ub": ub,
        "bound_B_width_nats": ub - lb,
        "bound_B_width_decades": (ub - lb) / math.log(10.0),
        "kl_tilde_to_star": kl_left,
        "kl_star_to_tilde": kl_right,
        "ess_pstar_pct": ess_pstar_pct,
        "log_p_hat_modeA": log_p_hat,
        "log_p_identity_A": log_p_a,
        "pf_identity_A": float(math.exp(min(log_p_a, 50.0))),
        "budget_abs_bc_on_hit": term_bc,
        "budget_abs_ic_on_miss": term_ic,
        "budget_abs_res_int": term_res,
        "budget_signed_bc": mean_bc_contrib,
        "budget_signed_ic": mean_ic_contrib,
        "budget_signed_res": term_res_signed,
        "budget_abs_local_time": term_lt,
        "z_q50": float(np.quantile(z, 0.50)),
        "z_q95": float(np.quantile(z, 0.95)),
        "z_q99": float(np.quantile(z, 0.99)),
        "z_max": float(np.max(z)),
    }


def evaluate_pathwise_1d_slab(
    s0: float,
    t_horizon: float,
    t_min: float,
    eps: float,
    b_th: float,
    drift_fn: Callable[[np.ndarray], np.ndarray],
    v_hat_fn: Callable[[np.ndarray, float], np.ndarray],
    dv_ds_fn: Callable[[np.ndarray, float], np.ndarray],
    res_hjb_fn: Callable[[np.ndarray, float], np.ndarray],
    v_true_tmin_fn: Callable[[np.ndarray], np.ndarray],
    n_paths: int = 40000,
    dt: float = 0.0025,
    seed: int = 42,
    u_clip: float = 12.0,
) -> dict[str, Any]:
    """Run exact truncated [t_min, T] pathwise identity (A) and bound (B) on a 1-D slab."""
    rng = np.random.default_rng(seed)
    t_run = max(0.0, t_horizon - t_min)
    n_steps = int(round(t_run / dt))
    dt_eff = t_run / max(n_steps, 1)
    sqrt_dt = math.sqrt(dt_eff)
    sq_eps = math.sqrt(eps)
    sq_eps_dt = math.sqrt(eps * dt_eff)
    inv_sq_eps = 1.0 / math.sqrt(eps)

    s = np.full(n_paths, float(s0), dtype=np.float64)
    alive = np.abs(s) < b_th
    hit = ~alive
    int_res = np.zeros(n_paths, dtype=np.float64)
    log_rn_girsanov = np.zeros(n_paths, dtype=np.float64)
    v_end_hat = np.zeros(n_paths, dtype=np.float64)
    v_end_true = np.zeros(n_paths, dtype=np.float64)

    for k in range(n_steps):
        if not np.any(alive):
            break
        idx = np.flatnonzero(alive)
        sa = s[idx]
        t_rem = max(t_min, t_horizon - k * dt_eff)

        dv = np.asarray(dv_ds_fn(sa, t_rem), dtype=np.float64)
        u_raw = -inv_sq_eps * dv
        u_exec = np.clip(u_raw, -u_clip, u_clip)
        res = np.asarray(res_hjb_fn(sa, t_rem), dtype=np.float64)
        int_res[idx] += (res / eps) * dt_eff

        eta = rng.standard_normal(len(idx))
        # Exact discrete Girsanov Radon-Nikodym increment for the executed control
        log_rn_girsanov[idx] += -u_exec * eta * sqrt_dt - 0.5 * (u_exec * u_exec) * dt_eff

        f_val = np.asarray(drift_fn(sa), dtype=np.float64)
        s_next = sa + (f_val + sq_eps * u_exec) * dt_eff + sq_eps_dt * eta
        s[idx] = s_next

        newly = np.abs(s_next) >= b_th
        if np.any(newly):
            h_idx = idx[newly]
            hit[h_idx] = True
            alive[h_idx] = False
            t_hit = max(t_min, t_horizon - (k + 1) * dt_eff)
            # Clamp boundary projection for delta_BC evaluation
            s_bd = np.sign(s_next[newly]) * b_th
            v_end_hat[h_idx] = np.asarray(v_hat_fn(s_bd, t_hit), dtype=np.float64)
            v_end_true[h_idx] = 0.0

    # Non-exited paths stopped at sigma = T - t_min (remaining time = t_min)
    if np.any(alive):
        a_idx = np.flatnonzero(alive)
        sa = s[a_idx]
        v_end_hat[a_idx] = np.asarray(v_hat_fn(sa, t_min), dtype=np.float64)
        v_end_true[a_idx] = np.asarray(v_true_tmin_fn(sa), dtype=np.float64)

    v0_hat = float(np.asarray(v_hat_fn(np.array([s0]), t_horizon)).ravel()[0])
    d_end = (v_end_hat - v_end_true) / eps
    # Exact 3-term Z from Identity (A)
    z_formula = d_end + int_res
    # Cross-check with exact discrete Girsanov RN ratio: log(P_f/P_hat) = log E[exp(log_rn - v_end_true/eps + v0_hat/eps)]
    log_pf_girs = float(logsumexp(log_rn_girsanov - v_end_true / eps) - math.log(n_paths))
    log_ratio_girs = log_pf_girs + v0_hat / eps

    summary = compute_pathwise_summary(z_formula, d_end, int_res, hit, v0_hat, eps)
    summary["log_ratio_girsanov_exact"] = log_ratio_girs
    summary["pf_girsanov_exact"] = float(math.exp(min(log_pf_girs, 50.0)))
    summary["identity_A_minus_girsanov"] = summary["log_ratio_identity_A"] - log_ratio_girs
    return summary


def run_three_canary_checks_mathcheck(seed: int = 42) -> dict[str, Any]:
    """Reproduce and verify the 3 Math-Check Sec. 4.1 canary tests on 1-D B4 collective mode."""
    from src.physics_nd import CoupledChainDomain
    from src.reduced_b4 import solve_reduced_1d_b4, _b4_transverse_eigen_moments, _reduced_fs

    d = 8
    xi = (0.35, 0.05, 0.10, 1.05)
    kappa, delta, eps, b_th = xi
    dom = CoupledChainDomain(d=d, t_min=0.20, t_max=2.50)
    r2_mean, xi_var = _b4_transverse_eigen_moments(d, kappa, eps, dom.rho_corr)
    pde_true = solve_reduced_1d_b4(xi, d=d, domain=dom, ns=320, nt=1000)

    def drift_fn(s: np.ndarray) -> np.ndarray:
        return _reduced_fs(s, r2_mean, delta, d, dom, xi_var=xi_var)

    # Precompute interpolated helpers for a given PDE dict
    def _make_pde_fns(pde: dict[str, np.ndarray]):
        s_ext = pde["s_ext"]
        t_g = pde["t_grid"]
        v_ext = np.concatenate(
            [np.zeros((len(t_g), 1)), pde["v"], np.zeros((len(t_g), 1))], axis=1
        )
        # Finite-difference residual along interior
        dv_ds = pde["dv_ds_ext"]
        ds = float(s_ext[1] - s_ext[0])
        dt_g = float(t_g[1] - t_g[0])

        def v_fn(s: np.ndarray, t: float) -> np.ndarray:
            it = int(np.clip(round((t - t_g[0]) / dt_g), 0, len(t_g) - 1))
            return np.interp(s, s_ext, v_ext[it])

        def g_fn(s: np.ndarray, t: float) -> np.ndarray:
            it = int(np.clip(round((t - t_g[0]) / dt_g), 0, len(t_g) - 1))
            return np.interp(s, s_ext, dv_ds[it])

        return v_fn, g_fn

    v_true_fn, g_true_fn = _make_pde_fns(pde_true)
    pf_true_0 = float(np.exp(-v_true_fn(np.array([0.0]), dom.t_max)[0] / eps))
    v_true_tmin = lambda s: v_true_fn(s, dom.t_min)

    # Case 1: V_hat == 0 (delta_BC = 0, R_HJB = 0, ONLY delta_IC != 0!)
    zero_fn = lambda s, t: np.zeros_like(s, dtype=np.float64)
    c1 = evaluate_pathwise_1d_slab(
        0.0, dom.t_max, dom.t_min, eps, b_th, drift_fn,
        zero_fn, zero_fn, zero_fn, v_true_tmin,
        n_paths=40000, dt=0.0025, seed=seed,
    )
    c1["true_log_ratio"] = float(math.log(pf_true_0 / 1.0))

    # Case 2: Exact HJB solution with wrong initial data (shifted time t -> t + 0.6)
    def v_wrong_ic(s: np.ndarray, t: float) -> np.ndarray:
        return v_true_fn(s, min(dom.t_max, t + 0.60))

    def g_wrong_ic(s: np.ndarray, t: float) -> np.ndarray:
        return g_true_fn(s, min(dom.t_max, t + 0.60))

    # Wait: if t + 0.6 > t_max, clamp freezes time derivative -> use t_shifted <= t_max by solving up to T+0.6
    dom_ext = CoupledChainDomain(d=d, t_min=0.20, t_max=3.10)
    pde_ext = solve_reduced_1d_b4(xi, d=d, domain=dom_ext, ns=320, nt=1240)
    v_ext_fn, g_ext_fn = _make_pde_fns(pde_ext)
    v_wic = lambda s, t: v_ext_fn(s, t + 0.60)
    g_wic = lambda s, t: g_ext_fn(s, t + 0.60)
    c2 = evaluate_pathwise_1d_slab(
        0.0, dom.t_max, dom.t_min, eps, b_th, drift_fn,
        v_wic, g_wic, zero_fn, v_true_tmin,
        n_paths=40000, dt=0.0025, seed=seed + 1,
    )
    pf_wic_0 = float(math.exp(-v_wic(np.array([0.0]), dom.t_max)[0] / eps))
    c2["true_log_ratio"] = float(math.log(pf_true_0 / pf_wic_0))

    # Case 3: Perturbed potential (V_hat = V_true + alpha * (b_th^2 - s^2)/b_th^2 * (1 - exp(-2*t)))
    alpha_p = 0.025
    def v_pert(s: np.ndarray, t: float) -> np.ndarray:
        psi = (b_th * b_th - np.minimum(s * s, b_th * b_th)) / (b_th * b_th)
        return v_true_fn(s, t) + alpha_p * psi * (1.0 - math.exp(-2.0 * t))

    def g_pert(s: np.ndarray, t: float) -> np.ndarray:
        dpsi = -2.0 * s / (b_th * b_th)
        return g_true_fn(s, t) + alpha_p * dpsi * (1.0 - math.exp(-2.0 * t))

    def r_pert(s: np.ndarray, t: float) -> np.ndarray:
        # Since R_HJB[V_true] == 0, R_HJB[V_true + h] = h_t - f h_s - (eps/2) h_ss + g_true h_s + 0.5 h_s^2
        em = math.exp(-2.0 * t)
        psi = (b_th * b_th - s * s) / (b_th * b_th)
        ht = 2.0 * alpha_p * psi * em
        hs = alpha_p * (-2.0 * s / (b_th * b_th)) * (1.0 - em)
        hss = alpha_p * (-2.0 / (b_th * b_th)) * (1.0 - em)
        return ht - drift_fn(s) * hs - 0.5 * eps * hss + g_true_fn(s, t) * hs + 0.5 * hs * hs

    c3 = evaluate_pathwise_1d_slab(
        0.0, dom.t_max, dom.t_min, eps, b_th, drift_fn,
        v_pert, g_pert, r_pert, v_true_tmin,
        n_paths=40000, dt=0.0025, seed=seed + 2,
    )
    pf_pert_0 = float(math.exp(-v_pert(np.array([0.0]), dom.t_max)[0] / eps))
    c3["true_log_ratio"] = float(math.log(pf_true_0 / pf_pert_0))

    return {
        "case_1_v_zero": c1,
        "case_2_wrong_ic": c2,
        "case_3_nonzero_res": c3,
    }


def adaptive_self_certify_decision(
    bound_lb: float,
    bound_ub: float,
    tau_nats: float = 0.23,  # ~0.10 decade
    *,
    require_unshifted: bool = False,
) -> bool:
    """Return True if Mode A is self-certified under the KL bounds, False to trigger Mode B.

    When ``require_unshifted=False`` (default), checks the interval width ``bound_ub - bound_lb <= tau_nats``
    certifying the KL-shifted interval ``[log P_hat + LB, log P_hat + UB]``.
    When ``require_unshifted=True``, checks ``max(|bound_lb|, |bound_ub|) <= tau_nats`` to certify
    uncorrected Mode A ``log P_hat`` directly (rejecting constant-shift offsets ``V_hat = V + c``).
    """
    if require_unshifted:
        return max(abs(bound_lb), abs(bound_ub)) <= tau_nats
    return (bound_ub - bound_lb) <= tau_nats


def compute_mode_b_second_moment_summary(
    hit_mask: np.ndarray,
    e_hit_vals: np.ndarray,
    v_hat_x0: float,
    eps: float,
) -> dict[str, float]:
    """Compute Theorem 2 Mode B relative second-moment factorization and bounds.

    On hitting paths {tau_D <= T}, the stopped payoff is
    ``Y_hat = exp(-v_hat_x0 / eps) * exp(E_hit)``, so ``exp(-v_hat_x0 / eps)``
    cancels identically in the relative second moment ``E[Y^2] / E[Y]^2``.
    """
    if eps <= 0.0:
        raise ValueError("eps must be strictly positive.")
    hit = np.asarray(hit_mask, dtype=bool)
    e_all = np.asarray(e_hit_vals, dtype=np.float64)
    n = len(hit)
    if n == 0 or len(e_all) != n:
        raise ValueError("hit_mask and e_hit_vals must be non-empty and have matching lengths.")
    p_hit = float(np.mean(hit))
    if p_hit <= 0.0:
        return {
            "p_hit": 0.0,
            "m2_direct": float("inf"),
            "m2_factorized": float("inf"),
            "cond_dispersion": float("inf"),
            "floor_inv_phit": float("inf"),
            "ess_frac": 0.0,
            "ess_ceiling": 0.0,
            "ub_jensen_centered": float("inf"),
            "ub_kantorovich": float("inf"),
        }

    e_hit = e_all[hit]
    n_hit = len(e_hit)
    log_p0 = -float(v_hat_x0) / float(eps)

    # Direct full-sample relative second moment in log space: E[Y^2] / E[Y]^2
    log_y_hit = log_p0 + e_hit
    log_ey = float(logsumexp(log_y_hit) - math.log(n))
    log_ey2 = float(logsumexp(2.0 * log_y_hit) - math.log(n))
    m2_direct = float(math.exp(min(log_ey2 - 2.0 * log_ey, 700.0)))

    # Exact conditional factorization: (1 / p_hit) * E[exp(2E)|hit] / (E[exp(E)|hit])^2
    log_m1 = float(logsumexp(e_hit) - math.log(n_hit))
    log_m2 = float(logsumexp(2.0 * e_hit) - math.log(n_hit))
    cond_disp = float(math.exp(min(log_m2 - 2.0 * log_m1, 700.0)))
    m2_factorized = cond_disp / p_hit

    floor_inv_phit = 1.0 / p_hit
    e_mean = float(np.mean(e_hit))
    e_centered = e_hit - e_mean
    log_ub_j = float(logsumexp(2.0 * e_centered) - math.log(n_hit))
    ub_jensen_centered = float(math.exp(min(log_ub_j, 700.0))) / p_hit

    osc = float(np.max(e_hit) - np.min(e_hit))
    half_osc = 0.5 * osc
    log_cosh = half_osc + math.log1p(math.exp(-2.0 * half_osc)) - math.log(2.0)
    ub_kantorovich = float(math.exp(min(2.0 * log_cosh - math.log(p_hit), 700.0)))

    return {
        "p_hit": p_hit,
        "m2_direct": m2_direct,
        "m2_factorized": m2_factorized,
        "cond_dispersion": cond_disp,
        "floor_inv_phit": floor_inv_phit,
        "ess_frac": 1.0 / max(m2_direct, 1e-300),
        "ess_ceiling": p_hit,
        "ub_jensen_centered": ub_jensen_centered,
        "ub_kantorovich": ub_kantorovich,
    }


def compute_multiface_mode_b_summary(
    face_idx: np.ndarray,
    e_hit_vals: np.ndarray,
    v_hat_x0: float,
    eps: float,
    n_faces: int,
    gamma_true: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute Corollary 2.1 multi-face channel-allocation variance decomposition and chi-square floor.

    ``face_idx`` holds ``-1`` for non-exiting trajectories ({tau_D > T}) and ``0, ..., n_faces - 1``
    for exits through disjoint open faces dD_{k+1}^o. When ``gamma_true`` is omitted, the empirical
    branching shares ``gamma_hat_k = P_{f,hat,k} / sum_j P_{f,hat,j}`` are used so the sample
    second-moment decomposition matches identically.
    """
    if eps <= 0.0:
        raise ValueError("eps must be strictly positive.")
    if n_faces < 2:
        raise ValueError("n_faces must be at least 2.")

    faces = np.asarray(face_idx, dtype=np.int64)
    e_all = np.asarray(e_hit_vals, dtype=np.float64)
    n = len(faces)
    if n == 0 or len(e_all) != n:
        raise ValueError("face_idx and e_hit_vals must be non-empty and have matching lengths.")
    if np.any(faces < -1) or np.any(faces >= n_faces):
        raise ValueError(f"face_idx entries must lie in {{-1, 0, ..., {n_faces - 1}}}.")

    hit = faces >= 0
    p_hit_k = np.array([float(np.mean(faces == k)) for k in range(n_faces)], dtype=np.float64)
    p_hit = float(np.sum(p_hit_k))
    if p_hit <= 0.0:
        return {
            "p_hit": 0.0,
            "p_hit_k": p_hit_k,
            "q_k": np.zeros(n_faces, dtype=np.float64),
            "gamma_k": np.zeros(n_faces, dtype=np.float64),
            "pf_hat_k": np.zeros(n_faces, dtype=np.float64),
            "disp_k": np.full(n_faces, float("inf"), dtype=np.float64),
            "m2_face_k": np.full(n_faces, float("inf"), dtype=np.float64),
            "m2_total_direct": float("inf"),
            "m2_total_decomposed": float("inf"),
            "chi2_alloc": float("inf"),
            "floor_inv_phit": float("inf"),
            "floor_chi2": float("inf"),
            "ess_frac": 0.0,
            "ess_ceiling_chi2": 0.0,
            "ess_ceiling_phit": 0.0,
        }

    q_k = p_hit_k / p_hit
    log_p0 = -float(v_hat_x0) / float(eps)

    pf_hat_k = np.zeros(n_faces, dtype=np.float64)
    log_pf_k_arr = np.full(n_faces, -float("inf"), dtype=np.float64)
    disp_k = np.ones(n_faces, dtype=np.float64)
    m2_face_k = np.full(n_faces, float("inf"), dtype=np.float64)
    log_y_hit = log_p0 + e_all[hit]

    for k in range(n_faces):
        mask_k = faces == k
        n_k = int(np.sum(mask_k))
        if n_k == 0:
            disp_k[k] = float("nan")
            continue
        e_k = e_all[mask_k]
        log_m1 = float(logsumexp(e_k) - math.log(n_k))
        log_m2 = float(logsumexp(2.0 * e_k) - math.log(n_k))
        disp_k[k] = float(math.exp(min(log_m2 - 2.0 * log_m1, 700.0)))
        log_pf_k = log_p0 + log_m1 + math.log(p_hit_k[k])
        log_pf_k_arr[k] = log_pf_k
        pf_hat_k[k] = float(math.exp(min(log_pf_k, 700.0))) if log_pf_k > -745.0 else 0.0
        m2_face_k[k] = disp_k[k] / p_hit_k[k]

    log_pf_tot = float(logsumexp(log_pf_k_arr))
    gamma_sample = np.where(np.isfinite(log_pf_k_arr), np.exp(log_pf_k_arr - log_pf_tot), 0.0)
    if gamma_true is not None:
        gamma_k = np.asarray(gamma_true, dtype=np.float64)
        if (
            gamma_k.shape != (n_faces,)
            or not np.all(np.isfinite(gamma_k))
            or np.any(gamma_k < 0.0)
            or abs(float(np.sum(gamma_k)) - 1.0) > 1e-6
        ):
            raise ValueError("gamma_true must be a finite probability vector of length n_faces.")
    else:
        gamma_k = gamma_sample

    # Direct total relative second moment from Y = sum_k Y_k
    log_ey = float(logsumexp(log_y_hit) - math.log(n))
    log_ey2 = float(logsumexp(2.0 * log_y_hit) - math.log(n))
    m2_total_direct = float(math.exp(min(log_ey2 - 2.0 * log_ey, 700.0)))

    # Exact channel decomposition sum_{k: gamma_k > 0} (gamma_k^2 / p_hit_k) * D_k
    m2_total_decomposed = 0.0
    chi2_alloc = 0.0
    for k in range(n_faces):
        gk = float(gamma_k[k])
        qk = float(q_k[k])
        pk = float(p_hit_k[k])
        if gk > 0.0:
            if pk <= 0.0:
                m2_total_decomposed = float("inf")
                chi2_alloc = float("inf")
            else:
                if math.isfinite(m2_total_decomposed):
                    m2_total_decomposed += (gk * gk / pk) * float(disp_k[k])
                if math.isfinite(chi2_alloc):
                    chi2_alloc += ((gk - qk) ** 2) / qk
        elif qk > 0.0 and math.isfinite(chi2_alloc):
            chi2_alloc += ((gk - qk) ** 2) / qk

    floor_inv_phit = 1.0 / p_hit
    floor_chi2 = (1.0 + chi2_alloc) / p_hit if math.isfinite(chi2_alloc) else float("inf")
    ess_ceiling_chi2 = p_hit / (1.0 + chi2_alloc) if math.isfinite(chi2_alloc) else 0.0

    return {
        "p_hit": p_hit,
        "p_hit_k": p_hit_k,
        "q_k": q_k,
        "gamma_k": gamma_k,
        "gamma_sample_k": gamma_sample,
        "pf_hat_k": pf_hat_k,
        "disp_k": disp_k,
        "m2_face_k": m2_face_k,
        "m2_total_direct": m2_total_direct,
        "m2_total_decomposed": m2_total_decomposed,
        "chi2_alloc": chi2_alloc,
        "floor_inv_phit": floor_inv_phit,
        "floor_chi2": floor_chi2,
        "ess_frac": 1.0 / max(m2_total_direct, 1e-300),
        "ess_ceiling_chi2": ess_ceiling_chi2,
        "ess_ceiling_phit": p_hit,
    }
