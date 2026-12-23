"""2D RUL Physics-informed losses for two-channel HJB log-domain and linear BKE."""

from __future__ import annotations

import torch

from src.models_rul_2d import LDPI_DeepONetRUL2D, VanillaBKE_PIDeepONetRUL2D, normalize_params_rul_2d
from src.physics_rul_2d import RUL2DDomain, drift_rul_2d_torch
from src.utils import compute_detached_hjb_weight


def compute_hjb_loss_rul_2d(
    model: LDPI_DeepONetRUL2D,
    xi: torch.Tensor,
    x: torch.Tensor,
    t: torch.Tensor,
    xi_ic: torch.Tensor,
    x_ic: torch.Tensor,
    v_true_ic: torch.Tensor,
    domain: RUL2DDomain = RUL2DDomain(),
    lambda_ic: float = 12.0,
    xi_unique: torch.Tensor | None = None,
    pde_idx: torch.Tensor | None = None,
    xi_ic_unique: torch.Tensor | None = None,
    ic_idx: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute 2-channel viscous HJB residual + weighted short-time RUL IC loss."""
    if xi_unique is not None and pde_idx is not None:
        b_pde = model.branch(normalize_params_rul_2d(xi_unique))[pde_idx]
    else:
        b_pde = model.branch(normalize_params_rul_2d(xi))

    if xi_ic_unique is not None and ic_idx is not None:
        b_ic = model.branch(normalize_params_rul_2d(xi_ic_unique))[ic_idx]
    else:
        b_ic = model.branch(normalize_params_rul_2d(xi_ic))

    f1, f2 = drift_rul_2d_torch(x, xi, domain=domain)
    eps = xi[:, 2:3]
    s1_sq = domain.sig1 * domain.sig1
    s2_sq = domain.sig2 * domain.sig2
    w_t = torch.sqrt(torch.clamp(t / 1.5, min=0.25, max=1.0))

    if getattr(model, "n_heads", 1) > 1:
        v_hat, _, _, vt, gamma, _, vx1_m, vx11_m, vx2_m, vx22_m, vt_m = model.forward_multihead_jet_with_branch(
            b_pde, xi, x, t
        )
        res_m = (
            -vt_m
            + f1 * vx1_m
            + f2 * vx2_m
            + 0.5 * eps * (s1_sq * vx11_m + s2_sq * vx22_m)
            - 0.5 * (s1_sq * (vx1_m * vx1_m) + s2_sq * (vx2_m * vx2_m))
        )
        res_hjb = torch.sum(gamma * res_m, dim=-1, keepdim=True)
        w_det_sq, scale_det = compute_detached_hjb_weight(
            v_hat, vt, eps, t, w_t, eps_ref=0.043, vt_coeff=0.03, v_coeff=0.12
        )
        r_norm = res_hjb / scale_det
        inv_huber = torch.rsqrt(1.0 + 0.05 * (w_t * r_norm.detach()).pow(2))
        rm_norm = res_m / scale_det
        inv_m = torch.rsqrt(1.0 + 0.05 * (w_t * rm_norm.detach()).pow(2))
        loss_pde = torch.mean(w_det_sq * inv_huber * (res_hjb * res_hjb)) + 0.05 * torch.mean(
            w_det_sq * torch.sum(gamma.detach() * inv_m * (res_m * res_m), dim=-1, keepdim=True)
        )
    else:
        v_hat, vx1, vx11, vx2, vx22, vt = model.forward_jet_with_branch(b_pde, xi, x, t)
        res_hjb = (
            -vt
            + f1 * vx1
            + f2 * vx2
            + 0.5 * eps * (s1_sq * vx11 + s2_sq * vx22)
            - 0.5 * (s1_sq * (vx1 * vx1) + s2_sq * (vx2 * vx2))
        )
        if getattr(model, "use_gated_mlp", False):
            w_det_sq, scale_det = compute_detached_hjb_weight(
            v_hat, vt, eps, t, w_t, eps_ref=0.043, vt_coeff=0.03, v_coeff=0.12
        )
            r_norm = res_hjb / scale_det
            inv_huber = torch.rsqrt(1.0 + 0.05 * (w_t * r_norm.detach()).pow(2))
            loss_pde = torch.mean(w_det_sq * inv_huber * (res_hjb * res_hjb))
        else:
            loss_pde = torch.mean((w_t * res_hjb) ** 2)

    t_ic = torch.full((len(x_ic), 1), float(domain.t_min), dtype=x_ic.dtype, device=x_ic.device)
    v_pred_ic = model.forward_with_branch(b_ic, xi_ic, x_ic, t_ic)
    w_eps_ic = torch.clamp(0.043 / torch.clamp(xi_ic[:, 2:3], min=1e-4), min=0.55, max=2.25).pow(0.75)
    w_ic = torch.sqrt(w_eps_ic) / (0.5 + v_true_ic)
    loss_ic = torch.mean((w_ic * (v_pred_ic - v_true_ic)) ** 2)

    total = loss_pde + lambda_ic * loss_ic
    stats = {
        "loss_total": float(total.detach()),
        "loss_pde": float(loss_pde.detach()),
        "loss_ic": float(loss_ic.detach()),
    }
    return total, stats


def compute_bke_loss_rul_2d(
    model: VanillaBKE_PIDeepONetRUL2D,
    xi: torch.Tensor,
    x: torch.Tensor,
    t: torch.Tensor,
    xi_ic: torch.Tensor,
    x_ic: torch.Tensor,
    pf_true_ic: torch.Tensor,
    domain: RUL2DDomain = RUL2DDomain(),
    lambda_ic: float = 15.0,
    xi_unique: torch.Tensor | None = None,
    pde_idx: torch.Tensor | None = None,
    xi_ic_unique: torch.Tensor | None = None,
    ic_idx: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute 2-channel linear Backward Kolmogorov residual + short-time RUL IC loss."""
    if xi_unique is not None and pde_idx is not None:
        b_pde = model.branch(normalize_params_rul_2d(xi_unique))[pde_idx]
    else:
        b_pde = model.branch(normalize_params_rul_2d(xi))

    if xi_ic_unique is not None and ic_idx is not None:
        b_ic = model.branch(normalize_params_rul_2d(xi_ic_unique))[ic_idx]
    else:
        b_ic = model.branch(normalize_params_rul_2d(xi_ic))

    _, pfx1, pfx11, pfx2, pfx22, pft = model.forward_jet_with_branch(b_pde, xi, x, t)
    f1, f2 = drift_rul_2d_torch(x, xi, domain=domain)
    eps = xi[:, 2:3]
    s1_sq = domain.sig1 * domain.sig1
    s2_sq = domain.sig2 * domain.sig2
    res_bke = -pft + f1 * pfx1 + f2 * pfx2 + 0.5 * eps * (s1_sq * pfx11 + s2_sq * pfx22)
    loss_pde = torch.mean(res_bke * res_bke)

    t_ic = torch.full((len(x_ic), 1), float(domain.t_min), dtype=x_ic.dtype, device=x_ic.device)
    pf_pred_ic = model.forward_with_branch(b_ic, xi_ic, x_ic, t_ic)
    loss_ic = torch.mean((pf_pred_ic - pf_true_ic) ** 2)

    total = loss_pde + lambda_ic * loss_ic
    stats = {
        "loss_total": float(total.detach()),
        "loss_pde": float(loss_pde.detach()),
        "loss_ic": float(loss_ic.detach()),
    }
    return total, stats
