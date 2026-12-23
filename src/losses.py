"""Physics-informed loss functions using non-singular perturbation HJB and linear BKE."""

from __future__ import annotations

import torch

from src.models import LDPI_DeepONet, VanillaBKE_PIDeepONet, normalize_params, v_bm_jet
from src.physics import drift_torch, exact_ig_ic_1d_torch


def _resolve_branch(
    model: LDPI_DeepONet | VanillaBKE_PIDeepONet,
    xi: torch.Tensor,
    xi_aux: torch.Tensor,
    xi_unique: torch.Tensor | None,
    pde_idx: torch.Tensor | None,
    aux_idx: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if xi_unique is not None and pde_idx is not None and aux_idx is not None:
        b_u = model.branch(normalize_params(xi_unique))
        return b_u[pde_idx], b_u[aux_idx]
    return model.branch(normalize_params(xi)), model.branch(normalize_params(xi_aux))


def compute_hjb_loss(
    model: LDPI_DeepONet,
    xi: torch.Tensor,
    x: torch.Tensor,
    t: torch.Tensor,
    xi_bc: torch.Tensor,
    t_bc: torch.Tensor,
    x_left: float = -1.5,
    lambda_nbc: float = 1.0,
    xi_unique: torch.Tensor | None = None,
    pde_idx: torch.Tensor | None = None,
    bc_idx: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute singularity-subtracted viscous HJB perturbation loss + reflecting Neumann BC loss.

    All 1/t and 1/t^2 singularities cancel analytically between V_BM and W_tilde(x, 0) = U(x_b) - U(x).
    """
    b_pde, b_bc = _resolve_branch(model, xi, xi_bc, xi_unique, pde_idx, bc_idx)

    eps = xi[:, 2:3]
    eps_safe = torch.clamp(eps, min=1e-4)
    w_eps = torch.clamp(0.08 / eps_safe, min=0.60, max=2.80)
    f_val = drift_torch(x, xi)
    w_t = 1.0 + 0.6 * t
    is_gated = bool(getattr(model, "use_gated_mlp", False))
    if getattr(model, "n_heads", 1) > 1:
        _, _, _, gamma, _, wx_m, wxx_m, wt_m, _ = model.forward_multihead_w_jet_with_branch(
            b_pde, xi, x, t, clamp_sheets=False
        )
        _, vx_bm, _, _ = v_bm_jet(x, t, eps, xi[:, 3:4])
        res_m = -wt_m + f_val * wx_m + vx_bm * (f_val - wx_m) + 0.5 * eps * wxx_m - 0.5 * (wx_m * wx_m)
        res_w = torch.sum(gamma * res_m, dim=-1, keepdim=True)
        r_scaled = w_eps * w_t * res_w
        inv_huber = torch.rsqrt(1.0 + 0.05 * r_scaled.detach().pow(2))
        rm_scaled = w_eps * w_t * res_m
        inv_m = torch.rsqrt(1.0 + 0.05 * rm_scaled.detach().pow(2))
        loss_pde = torch.mean(inv_huber * r_scaled.pow(2)) + 0.02 * torch.mean(inv_m * rm_scaled.pow(2))
    else:
        _, wx, wxx, wt = model.forward_w_jet_with_branch(b_pde, xi, x, t)
        _, vx_bm, _, _ = v_bm_jet(x, t, eps, xi[:, 3:4])
        res_w = -wt + f_val * wx + vx_bm * (f_val - wx) + 0.5 * eps * wxx - 0.5 * (wx * wx)
        if is_gated:
            r_scaled = w_eps * w_t * res_w
            inv_huber = torch.rsqrt(1.0 + 0.05 * r_scaled.detach().pow(2))
            loss_pde = torch.mean(inv_huber * r_scaled.pow(2))
        else:
            loss_pde = torch.mean((w_t * res_w) ** 2)

    # Reflecting Neumann BC at x_left: dV_total/dx(x_left, t) = vx_bm + wx = 0
    x_bc = torch.full_like(t_bc, x_left)
    _, wx_bc, _, _ = model.forward_w_jet_with_branch(b_bc, xi_bc, x_bc, t_bc)
    _, vxbm_bc, _, _ = v_bm_jet(x_bc, t_bc, xi_bc[:, 2:3], xi_bc[:, 3:4])
    if is_gated:
        eps_bc = torch.clamp(xi_bc[:, 2:3], min=1e-4)
        w_nbc = (t_bc / (0.5 + t_bc)) * torch.clamp(0.08 / eps_bc, min=0.60, max=2.80)
        loss_nbc = torch.mean((w_nbc * (wx_bc + vxbm_bc)) ** 2)
    else:
        loss_nbc = torch.mean((wx_bc + vxbm_bc) ** 2)

    total = loss_pde + lambda_nbc * loss_nbc
    stats = {
        "loss_total": float(total.detach()),
        "loss_pde": float(loss_pde.detach()),
        "loss_ic": float(loss_nbc.detach()),
    }
    return total, stats


def compute_bke_loss(
    model: VanillaBKE_PIDeepONet,
    xi: torch.Tensor,
    x: torch.Tensor,
    t: torch.Tensor,
    xi_ic: torch.Tensor,
    x_ic: torch.Tensor,
    t0: float,
    lambda_ic: float = 15.0,
    xi_unique: torch.Tensor | None = None,
    pde_idx: torch.Tensor | None = None,
    ic_idx: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute linear-domain Backward Kolmogorov PDE residual loss + IC loss."""
    b_pde, b_ic = _resolve_branch(model, xi, xi_ic, xi_unique, pde_idx, ic_idx)

    _, dpf_dx, d2pf_dx2, dpf_dt = model.forward_jet_with_branch(b_pde, xi[:, 2:3], xi[:, 3:4], x, t)

    eps = xi[:, 2:3]
    f_val = drift_torch(x, xi)
    res_bke = -dpf_dt + f_val * dpf_dx + 0.5 * eps * d2pf_dx2
    loss_pde = torch.mean(res_bke * res_bke)

    t_ic = torch.full_like(x_ic, t0)
    pf_pred_ic = model.forward_with_branch(b_ic, xi_ic[:, 2:3], xi_ic[:, 3:4], x_ic, t_ic)
    pf_true_ic, _ = exact_ig_ic_1d_torch(x_ic, t0, xi_ic)
    loss_ic = torch.mean((pf_pred_ic - pf_true_ic) ** 2)

    total = loss_pde + lambda_ic * loss_ic
    stats = {
        "loss_total": float(total.detach()),
        "loss_pde": float(loss_pde.detach()),
        "loss_ic": float(loss_ic.detach()),
    }
    return total, stats
