"""2D Physics-informed loss functions for hypoelliptic HJB log-domain and linear BKE."""

from __future__ import annotations

import torch

from src.models_2d import LDPI_DeepONet2D, VanillaBKE_PIDeepONet2D, normalize_params_2d
from src.physics_2d import drift_2d_torch
from src.utils import compute_detached_hjb_weight


def compute_hjb_loss_2d(
    model: LDPI_DeepONet2D,
    xi: torch.Tensor,
    x: torch.Tensor,
    t: torch.Tensor,
    xi_ic: torch.Tensor,
    x_ic: torch.Tensor,
    v_true_ic: torch.Tensor,
    t0: float = 0.25,
    mu: float = 0.20,
    lambda_ic: float = 10.0,
    xi_unique: torch.Tensor | None = None,
    pde_idx: torch.Tensor | None = None,
    xi_ic_unique: torch.Tensor | None = None,
    ic_idx: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute 2D degenerate viscous HJB residual + weighted Kolmogorov short-time IC loss."""
    if xi_unique is not None and pde_idx is not None:
        b_pde = model.branch(normalize_params_2d(xi_unique))[pde_idx]
    else:
        b_pde = model.branch(normalize_params_2d(xi))

    if xi_ic_unique is not None and ic_idx is not None:
        b_ic = model.branch(normalize_params_2d(xi_ic_unique))[ic_idx]
    else:
        b_ic = model.branch(normalize_params_2d(xi_ic))

    f1, f2 = drift_2d_torch(x, xi, mu=mu)
    eps = xi[:, 2:3]
    w_t = torch.sqrt(torch.clamp(t / 1.5, min=0.25, max=1.0))
    if getattr(model, "n_heads", 1) > 1:
        v_hat, _, _, vt, gamma, _, vx1_m, vx2_m, vx22_m, vt_m = model.forward_multihead_jet_with_branch(
            b_pde, xi, x, t
        )
        res_m = -vt_m + f1 * vx1_m + f2 * vx2_m + 0.5 * eps * vx22_m - 0.5 * (vx2_m * vx2_m)
        res_hjb = torch.sum(gamma * res_m, dim=-1, keepdim=True)
        w_det_sq, scale_det = compute_detached_hjb_weight(
            v_hat, vt, eps, t, w_t, vt_coeff=0.02, v_coeff=0.10
        )
        r_norm = res_hjb / scale_det
        inv_huber = torch.rsqrt(1.0 + 0.05 * (w_t * r_norm.detach()).pow(2))
        rm_norm = res_m / scale_det
        inv_m = torch.rsqrt(1.0 + 0.05 * (w_t * rm_norm.detach()).pow(2))
        loss_pde = torch.mean(w_det_sq * inv_huber * (res_hjb * res_hjb)) + 0.10 * torch.mean(
            w_det_sq * torch.sum(gamma.detach() * inv_m * (res_m * res_m), dim=-1, keepdim=True)
        )
    else:
        v_hat, vx1, vx2, vx22, vt = model.forward_jet_with_branch(b_pde, xi, x, t)
        res_hjb = -vt + f1 * vx1 + f2 * vx2 + 0.5 * eps * vx22 - 0.5 * (vx2 * vx2)
        if getattr(model, "use_gated_mlp", False):
            w_det_sq, scale_det = compute_detached_hjb_weight(
                v_hat, vt, eps, t, w_t, vt_coeff=0.02, v_coeff=0.10
            )
            r_norm = res_hjb / scale_det
            inv_huber = torch.rsqrt(1.0 + 0.05 * (w_t * r_norm.detach()).pow(2))
            loss_pde = torch.mean(w_det_sq * inv_huber * (res_hjb * res_hjb))
        else:
            loss_pde = torch.mean((w_t * res_hjb) ** 2)

    t_ic = torch.full((len(x_ic), 1), float(t0), dtype=x_ic.dtype, device=x_ic.device)
    v_pred_ic = model.forward_with_branch(b_ic, xi_ic, x_ic, t_ic)
    w_ic = 1.0 / (1.0 + v_true_ic)
    loss_ic = torch.mean((w_ic * (v_pred_ic - v_true_ic)) ** 2)

    total = loss_pde + lambda_ic * loss_ic
    stats = {
        "loss_total": float(total.detach()),
        "loss_pde": float(loss_pde.detach()),
        "loss_ic": float(loss_ic.detach()),
    }
    return total, stats


def compute_bke_loss_2d(
    model: VanillaBKE_PIDeepONet2D,
    xi: torch.Tensor,
    x: torch.Tensor,
    t: torch.Tensor,
    xi_ic: torch.Tensor,
    x_ic: torch.Tensor,
    pf_true_ic: torch.Tensor,
    t0: float = 0.25,
    mu: float = 0.20,
    lambda_ic: float = 15.0,
    xi_unique: torch.Tensor | None = None,
    pde_idx: torch.Tensor | None = None,
    xi_ic_unique: torch.Tensor | None = None,
    ic_idx: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute 2D linear-domain Backward Kolmogorov residual + Kolmogorov IC loss."""
    if xi_unique is not None and pde_idx is not None:
        b_pde = model.branch(normalize_params_2d(xi_unique))[pde_idx]
    else:
        b_pde = model.branch(normalize_params_2d(xi))

    if xi_ic_unique is not None and ic_idx is not None:
        b_ic = model.branch(normalize_params_2d(xi_ic_unique))[ic_idx]
    else:
        b_ic = model.branch(normalize_params_2d(xi_ic))

    _, pfx1, pfx2, pfx22, pft = model.forward_jet_with_branch(b_pde, xi, x, t)
    f1, f2 = drift_2d_torch(x, xi, mu=mu)
    eps = xi[:, 2:3]
    res_bke = -pft + f1 * pfx1 + f2 * pfx2 + 0.5 * eps * pfx22
    loss_pde = torch.mean(res_bke * res_bke)

    t_ic = torch.full((len(x_ic), 1), float(t0), dtype=x_ic.dtype, device=x_ic.device)
    pf_pred_ic = model.forward_with_branch(b_ic, xi_ic, x_ic, t_ic)
    loss_ic = torch.mean((pf_pred_ic - pf_true_ic) ** 2)

    total = loss_pde + lambda_ic * loss_ic
    stats = {
        "loss_total": float(total.detach()),
        "loss_pde": float(loss_pde.detach()),
        "loss_ic": float(loss_ic.detach()),
    }
    return total, stats
