"""High-dimensional Cole-Hopf HJB (with double-sample STDE) and Linear BKE losses."""

from __future__ import annotations

import torch

from src.models_nd import LDPI_DeepONetND, VanillaBKE_PIDeepONetND, normalize_params_nd
from src.physics_nd import CoupledChainDomain, chain_short_time_ic_nd_torch, drift_nd_torch
from src.utils import compute_detached_hjb_weight


def _dimensionless_hjb_weight_nd(
    v_hat: torch.Tensor,
    vt: torch.Tensor,
    adv_ref: torch.Tensor,
    eps_safe: torch.Tensor,
    t: torch.Tensor,
    w_t: torch.Tensor,
) -> torch.Tensor:
    """Compute probe-independent dimensionless 1/eps-scaled HJB residual weights."""
    act_ratio = v_hat.detach() / eps_safe
    scale_det = 1.0 + 0.03 * act_ratio + 0.02 * t * (torch.abs(vt.detach()) / eps_safe)
    w_act = 1.0 / (1.0 + torch.relu(act_ratio - 28.0).pow(2) / 64.0)
    r_adv = adv_ref.detach() / (eps_safe * scale_det)
    inv_huber = torch.rsqrt(1.0 + 0.05 * r_adv * r_adv)
    return w_act * (w_t / scale_det).pow(2) * inv_huber


def compute_hjb_loss_nd(
    model: LDPI_DeepONetND,
    xi: torch.Tensor,
    x: torch.Tensor,
    t: torch.Tensor,
    xi_ic: torch.Tensor,
    x_ic: torch.Tensor,
    v_true_ic: torch.Tensor,
    domain: CoupledChainDomain = CoupledChainDomain(),
    lambda_ic: float = 10.0,
    trace_mode: str = "stde",
    n_probes: int = 4,
    xi_unique: torch.Tensor | None = None,
    pde_idx: torch.Tensor | None = None,
    xi_ic_unique: torch.Tensor | None = None,
    ic_idx: torch.Tensor | None = None,
    bc_batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    lambda_bc: float = 20.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute d-dimensional viscous HJB residual with O(1) unbiased STDE trace."""
    if xi_unique is not None and pde_idx is not None:
        b_pde = model.branch(normalize_params_nd(xi_unique))[pde_idx]
    else:
        b_pde = model.branch(normalize_params_nd(xi))

    if xi_ic_unique is not None and ic_idx is not None:
        b_ic = model.branch(normalize_params_nd(xi_ic_unique))[ic_idx]
    else:
        b_ic = model.branch(normalize_params_nd(xi_ic))

    f_drift = drift_nd_torch(x, xi, domain=domain)
    eps = xi[:, 2:3]
    eps_safe = torch.clamp(eps, min=1e-4)
    sig = model.sigma_mat.to(device=x.device, dtype=x.dtype)
    w_t = torch.sqrt(torch.clamp(t / (0.6 * domain.t_max), min=0.15, max=1.0))
    w_t2 = w_t * w_t
    w_t_gated = torch.sqrt(torch.clamp((t - domain.t_min) / (0.55 * (domain.t_max - domain.t_min)), min=0.04, max=1.0))
    is_gated = bool(getattr(model, "use_gated_mlp", False))

    if getattr(model, "n_heads", 1) > 1:
        v_hat, vt, gamma, _, grad_v_m, vt_m, trace_m, trace_a_m, trace_b_m = model.forward_multihead_stde_jet_with_branch(
            b_pde, xi, x, t, trace_mode=trace_mode, n_probes=n_probes
        )
        sig_gv_m = torch.matmul(grad_v_m, sig)  # (N, M, d)
        quad_m = 0.5 * torch.sum(sig_gv_m * sig_gv_m, dim=-1)  # (N, M)
        drift_proj_m = torch.sum(f_drift.unsqueeze(1) * grad_v_m, dim=-1)  # (N, M)
        adv_m = -vt_m + drift_proj_m - quad_m  # (N, M)
        adv_comb = torch.sum(gamma * adv_m, dim=-1, keepdim=True)
        w_det_sq = _dimensionless_hjb_weight_nd(v_hat, vt, adv_comb, eps_safe, t, w_t_gated)
        if trace_a_m is not None and trace_b_m is not None:
            tr_a_comb = torch.sum(gamma * trace_a_m, dim=-1, keepdim=True)
            tr_b_comb = torch.sum(gamma * trace_b_m, dim=-1, keepdim=True)
            res_a = (adv_comb + 0.5 * eps * tr_a_comb) / eps_safe
            res_b = (adv_comb + 0.5 * eps * tr_b_comb) / eps_safe
            res_am = (adv_m + 0.5 * eps * trace_a_m) / eps_safe
            res_bm = (adv_m + 0.5 * eps * trace_b_m) / eps_safe
            loss_pde = torch.mean(w_det_sq * (res_a * res_b)) + 0.05 * torch.mean(
                w_det_sq * torch.sum(gamma.detach() * (res_am * res_bm), dim=-1, keepdim=True)
            )
        else:
            tr_comb = torch.sum(gamma * trace_m, dim=-1, keepdim=True)
            res = (adv_comb + 0.5 * eps * tr_comb) / eps_safe
            res_m = (adv_m + 0.5 * eps * trace_m) / eps_safe
            loss_pde = torch.mean(w_det_sq * (res * res)) + 0.05 * torch.mean(
                w_det_sq * torch.sum(gamma.detach() * (res_m * res_m), dim=-1, keepdim=True)
            )
    else:
        v_hat, grad_v, vt, trace_est, trace_a, trace_b = model.forward_stde_jet_with_branch(
            b_pde, xi, x, t, trace_mode=trace_mode, n_probes=n_probes
        )
        # Row-vector product computes (Sigma^T grad_x V)^T for general Sigma
        sig_gv = torch.matmul(grad_v, sig)
        quad_grad = 0.5 * torch.sum(sig_gv * sig_gv, dim=-1, keepdim=True)
        adv_minus_t = -vt + torch.sum(f_drift * grad_v, dim=-1, keepdim=True) - quad_grad

        if is_gated:
            # Strictly independent of random Rademacher probes z_A, z_B => E[w_det * R_A * R_B] = w_det * R_HJB^2
            w_det_sq = _dimensionless_hjb_weight_nd(v_hat, vt, adv_minus_t, eps_safe, t, w_t_gated)
            if trace_a is not None and trace_b is not None:
                res_a = (adv_minus_t + 0.5 * eps * trace_a) / eps_safe
                res_b = (adv_minus_t + 0.5 * eps * trace_b) / eps_safe
                loss_pde = torch.mean(w_det_sq * (res_a * res_b))
            else:
                res = (adv_minus_t + 0.5 * eps * trace_est) / eps_safe
                loss_pde = torch.mean(w_det_sq * (res * res))
        elif trace_a is not None and trace_b is not None:
            res_a = adv_minus_t + 0.5 * eps * trace_a
            res_b = adv_minus_t + 0.5 * eps * trace_b
            inv_scale = torch.rsqrt(1.0 + 0.05 * adv_minus_t.detach() * adv_minus_t.detach())
            loss_pde = torch.mean(w_t2 * (res_a * res_b) * inv_scale)
        else:
            res = adv_minus_t + 0.5 * eps * trace_est
            inv_scale = torch.rsqrt(1.0 + 0.05 * res.detach() * res.detach())
            loss_pde = torch.mean(w_t2 * (res * res) * inv_scale)

    t_ic = torch.full((len(x_ic), 1), float(domain.t_min), dtype=x_ic.dtype, device=x_ic.device)
    v_pred_ic = model.forward_with_branch(b_ic, xi_ic, x_ic, t_ic)
    if is_gated:
        eps_ic = torch.clamp(xi_ic[:, 2:3], min=1e-4)
        act_ic = v_true_ic / eps_ic
        w_valid_ic = 1.0 / (1.0 + torch.relu(act_ic - 10.0).pow(2) / 16.0)
        w_ic = torch.sqrt(w_valid_ic) / (eps_ic + v_true_ic)
    else:
        w_eps_ic = torch.clamp(0.085 / torch.clamp(xi_ic[:, 2:3], min=1e-4), min=0.55, max=2.25).pow(0.75)
        w_ic = torch.sqrt(w_eps_ic) / (0.75 + v_true_ic)
    loss_ic = torch.mean((w_ic * (v_pred_ic - v_true_ic)) ** 2)

    loss_bc = torch.zeros((), dtype=x.dtype, device=x.device)
    if (not model.hard_boundary_ansatz) and bc_batch is not None:
        xi_bc, x_bc, t_bc = bc_batch
        v_bc = model(xi_bc, x_bc, t_bc)
        if is_gated:
            v_bc = v_bc / torch.clamp(xi_bc[:, 2:3], min=1e-4)
        loss_bc = torch.mean(v_bc * v_bc)

    total = loss_pde + lambda_ic * loss_ic + lambda_bc * loss_bc
    stats = {
        "loss_total": float(total.detach()),
        "loss_pde": float(loss_pde.detach()),
        "loss_ic": float(loss_ic.detach()),
        "loss_bc": float(loss_bc.detach()),
    }
    return total, stats


def compute_bke_loss_nd(
    model: VanillaBKE_PIDeepONetND,
    xi: torch.Tensor,
    x: torch.Tensor,
    t: torch.Tensor,
    xi_ic: torch.Tensor,
    x_ic: torch.Tensor,
    pf_true_ic: torch.Tensor,
    bc_batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    domain: CoupledChainDomain = CoupledChainDomain(),
    lambda_ic: float = 15.0,
    lambda_bc: float = 10.0,
    trace_mode: str = "stde",
    n_probes: int = 4,
    xi_unique: torch.Tensor | None = None,
    pde_idx: torch.Tensor | None = None,
    xi_ic_unique: torch.Tensor | None = None,
    ic_idx: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute linear-domain BKE residual + IC + soft absorbing BC loss in d dimensions."""
    if xi_unique is not None and pde_idx is not None:
        b_pde = model.branch(normalize_params_nd(xi_unique))[pde_idx]
    else:
        b_pde = model.branch(normalize_params_nd(xi))

    if xi_ic_unique is not None and ic_idx is not None:
        b_ic = model.branch(normalize_params_nd(xi_ic_unique))[ic_idx]
    else:
        b_ic = model.branch(normalize_params_nd(xi_ic))

    _, grad_pf, pft, trace_est, trace_a, trace_b = model.forward_stde_jet_with_branch(
        b_pde, xi, x, t, trace_mode=trace_mode, n_probes=n_probes
    )
    f_drift = drift_nd_torch(x, xi, domain=domain)
    eps = xi[:, 2:3]
    adv_minus_t = -pft + torch.sum(f_drift * grad_pf, dim=-1, keepdim=True)

    if trace_a is not None and trace_b is not None:
        res_a = adv_minus_t + 0.5 * eps * trace_a
        res_b = adv_minus_t + 0.5 * eps * trace_b
        loss_pde = torch.mean(res_a * res_b)
    else:
        res = adv_minus_t + 0.5 * eps * trace_est
        loss_pde = torch.mean(res * res)

    t_ic = torch.full((len(x_ic), 1), float(domain.t_min), dtype=x_ic.dtype, device=x_ic.device)
    pf_pred_ic = model.forward_with_branch(b_ic, xi_ic, x_ic, t_ic)
    loss_ic = torch.mean((pf_pred_ic - pf_true_ic) ** 2)

    xi_bc, x_bc, t_bc = bc_batch
    pf_bc = model(xi_bc, x_bc, t_bc)
    loss_bc = torch.mean((pf_bc - 1.0) ** 2)

    total = loss_pde + lambda_ic * loss_ic + lambda_bc * loss_bc
    stats = {
        "loss_total": float(total.detach()),
        "loss_pde": float(loss_pde.detach()),
        "loss_ic": float(loss_ic.detach()),
        "loss_bc": float(loss_bc.detach()),
    }
    return total, stats
