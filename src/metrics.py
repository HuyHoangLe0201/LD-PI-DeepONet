"""Evaluation metrics: Log-Relative Error (LRE), stratified MRE, and FPFT W1/KS."""

from __future__ import annotations

import numpy as np
from scipy.stats import wasserstein_distance


def compute_tail_metrics(
    pf_pred: np.ndarray,
    pf_true: np.ndarray,
    eps_clip: float = 1e-12,
) -> dict[str, float]:
    """Compute overall and probability-band stratified tail reliability metrics."""
    p_true = np.asarray(pf_true, dtype=np.float64)
    p_pred = np.clip(np.asarray(pf_pred, dtype=np.float64), eps_clip, 1.0)
    valid = (p_true >= 1e-6) & (p_true <= 1.0)

    p_t = p_true[valid]
    p_p = p_pred[valid]

    log_t = np.log10(p_t)
    log_p = np.log10(p_p)
    lre_all = np.abs(log_p - log_t)
    mre_all = np.abs(p_p - p_t) / p_t

    ss_res = np.sum((log_p - log_t) ** 2)
    ss_tot = np.sum((log_t - np.mean(log_t)) ** 2) + 1e-12
    r2_log = float(1.0 - ss_res / ss_tot)

    out: dict[str, float] = {
        "n_eval": int(np.sum(valid)),
        "lre_overall": float(np.mean(lre_all)),
        "mre_overall_pct": float(100.0 * np.mean(mre_all)),
        "r2_log": r2_log,
        "mae": float(np.mean(np.abs(p_p - p_t))),
    }

    bands = [
        ("1e-6_1e-4", 1e-6, 1e-4),
        ("1e-6_1e-5", 1e-6, 1e-5),
        ("1e-5_1e-4", 1e-5, 1e-4),
        ("1e-4_1e-3", 1e-4, 1e-3),
        ("1e-4_1e-2", 1e-4, 1e-2),
        ("1e-3_1e-1", 1e-3, 1e-1),
    ]
    for name, lo, hi in bands:
        mask = (p_t >= lo) & (p_t < hi)
        if np.any(mask):
            out[f"lre_{name}"] = float(np.mean(lre_all[mask]))
            out[f"mre_{name}_pct"] = float(100.0 * np.mean(mre_all[mask]))
            out[f"n_{name}"] = int(np.sum(mask))
        else:
            out[f"lre_{name}"] = float("nan")
            out[f"mre_{name}_pct"] = float("nan")
            out[f"n_{name}"] = 0
    return out


def compute_fpft_metrics(
    t_grid: np.ndarray,
    pdf_pred: np.ndarray,
    pdf_true: np.ndarray,
) -> dict[str, float]:
    """Compute Wasserstein-1 and Kolmogorov-Smirnov distance on normalized conditional FPFT PDFs."""
    t = np.asarray(t_grid, dtype=np.float64)
    dt = np.diff(t)
    w_pred = np.maximum(np.asarray(pdf_pred, dtype=np.float64), 0.0)
    w_true = np.maximum(np.asarray(pdf_true, dtype=np.float64), 0.0)

    mass_pred = float(np.trapezoid(w_pred, t))
    mass_true = float(np.trapezoid(w_true, t))
    if mass_pred <= 1e-15 or mass_true <= 1e-15:
        return {"w1": float("nan"), "ks": float("nan"), "mass_pred": mass_pred, "mass_true": mass_true}

    p_norm = w_pred / mass_pred
    t_norm = w_true / mass_true

    cdf_pred = np.concatenate(([0.0], np.cumsum(0.5 * (p_norm[:-1] + p_norm[1:]) * dt)))
    cdf_true = np.concatenate(([0.0], np.cumsum(0.5 * (t_norm[:-1] + t_norm[1:]) * dt)))
    cdf_pred = np.clip(cdf_pred / max(cdf_pred[-1], 1e-15), 0.0, 1.0)
    cdf_true = np.clip(cdf_true / max(cdf_true[-1], 1e-15), 0.0, 1.0)

    ks = float(np.max(np.abs(cdf_pred - cdf_true)))
    w1 = float(wasserstein_distance(t, t, u_weights=p_norm + 1e-18, v_weights=t_norm + 1e-18))
    return {"w1": w1, "ks": ks, "mass_pred": mass_pred, "mass_true": mass_true}
