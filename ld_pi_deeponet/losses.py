"""General viscous HJB loss with Proposition 1 superposition and split Rademacher-Sigma STDE."""

from __future__ import annotations

import torch

from ld_pi_deeponet.operator import LDPIDeepONet
from ld_pi_deeponet.problem import FirstPassageProblem


def _directional_trace_exact(
    grad_x_m: torch.Tensor,
    x: torch.Tensor,
    sigma_det: torch.Tensor,
) -> torch.Tensor:
    """Compute exact tr(Sigma Sigma^T nabla^2 V_m) with frozen Sigma(x) tangents."""
    q = sigma_det.shape[-1]
    trace = torch.zeros(len(x), device=x.device, dtype=x.dtype)
    for j in range(q):
        v_j = sigma_det[:, :, j]
        inner = (grad_x_m * v_j).sum()
        hvp = torch.autograd.grad(inner, x, create_graph=True, retain_graph=True)[0]
        trace = trace + (hvp * v_j).sum(dim=-1)
    return trace


def _directional_trace_split_stde(
    grad_x_m: torch.Tensor,
    x: torch.Tensor,
    v_all_det: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute disjoint half-split Rademacher-Sigma STDE traces (trace_a, trace_b)."""
    n_probes = v_all_det.shape[1]
    half = n_probes // 2
    sum_a = torch.zeros(len(x), device=x.device, dtype=x.dtype)
    sum_b = torch.zeros(len(x), device=x.device, dtype=x.dtype)
    for k in range(n_probes):
        v_k = v_all_det[:, k, :]
        inner = (grad_x_m * v_k).sum()
        hvp = torch.autograd.grad(inner, x, create_graph=True, retain_graph=True)[0]
        est_k = (hvp * v_k).sum(dim=-1)
        if k < half:
            sum_a = sum_a + est_k
        else:
            sum_b = sum_b + est_k
    inv_half = 1.0 / float(half)
    return sum_a * inv_half, sum_b * inv_half


def compute_general_hjb_loss(
    model: LDPIDeepONet,
    problem: FirstPassageProblem,
    xi: torch.Tensor,
    x: torch.Tensor,
    t: torch.Tensor,
    xi_ic: torch.Tensor | None = None,
    x_ic: torch.Tensor | None = None,
    v_ic_target: torch.Tensor | None = None,
    trace_mode: str = "auto",
    n_probes: int = 8,
    lambda_sheet: float = 0.05,
    lambda_ic: float = 10.0,
    normalize_by_eps: bool = True,
    c_r: float = 0.05,
    generator: torch.Generator | None = None,
    eta_override: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute unbiased Boltzmann-superposed viscous HJB loss plus optional short-time IC loss.

    Detaches directional tangent vectors v_k = Sigma(x) @ eta_k prior to computing second
    derivatives so state-dependent volatilities Sigma(x) yield exact v_k^T (nabla^2 V_m) v_k.
    """
    mode_req = trace_mode.lower()
    q = problem.effective_noise_dim
    if mode_req == "auto":
        mode = "exact" if q < n_probes else "stde"
    elif mode_req in {"exact", "stde"}:
        mode = mode_req
    else:
        raise ValueError(f"Unsupported trace_mode={trace_mode!r}; use 'auto', 'exact', or 'stde'.")

    if mode == "stde" and (n_probes < 2 or n_probes % 2 != 0):
        raise ValueError(f"Split STDE requires an even n_probes >= 2, got {n_probes}.")

    x_req = x.detach().requires_grad_(True)
    t_req = t.detach().requires_grad_(True)

    v_hat, v_m, _, gamma = model.boltzmann_sheets(xi, x_req, t_req)
    eps = problem.extract_eps(xi)
    eps_norm = eps if normalize_by_eps else torch.ones_like(eps)
    f_val = problem.drift(x_req, xi)
    sigma = problem.volatility(x_req, xi)
    sigma_det = sigma.detach()

    n_pts, n_heads = v_m.shape
    grad_list: list[torch.Tensor] = []
    vt_list: list[torch.Tensor] = []
    for m in range(n_heads):
        g_xm, vt_m = torch.autograd.grad(
            v_m[:, m].sum(),
            (x_req, t_req),
            create_graph=True,
            retain_graph=True,
        )
        grad_list.append(g_xm)
        vt_list.append(vt_m.squeeze(-1))

    grad_v_m = torch.stack(grad_list, dim=1)  # (N, M, d)
    vt_mat = torch.stack(vt_list, dim=1)  # (N, M)

    if mode == "exact":
        trace_a_list: list[torch.Tensor] = []
        for m in range(n_heads):
            trace_a_list.append(_directional_trace_exact(grad_list[m], x_req, sigma_det))
        trace_a_m = torch.stack(trace_a_list, dim=1)
        trace_b_m = trace_a_m
    else:
        if eta_override is not None:
            expected_shape = (n_pts, n_probes, q)
            if tuple(eta_override.shape) != expected_shape:
                raise ValueError(
                    f"eta_override must have shape {expected_shape}, got {tuple(eta_override.shape)}."
                )
            eta = eta_override.to(device=x.device, dtype=x.dtype)
        else:
            eta = (
                torch.randint(
                    0,
                    2,
                    (n_pts, n_probes, q),
                    device=x.device,
                    generator=generator,
                ).to(x.dtype)
                * 2.0
                - 1.0
            )
        v_all_det = torch.einsum("ndq,nkq->nkd", sigma_det, eta).detach()
        ta_list: list[torch.Tensor] = []
        tb_list: list[torch.Tensor] = []
        for m in range(n_heads):
            ta_m, tb_m = _directional_trace_split_stde(grad_list[m], x_req, v_all_det)
            ta_list.append(ta_m)
            tb_list.append(tb_m)
        trace_a_m = torch.stack(ta_list, dim=1)
        trace_b_m = torch.stack(tb_list, dim=1)

    sig_gv_m = torch.einsum("nmd,ndq->nmq", grad_v_m, sigma)
    quad_m = 0.5 * (sig_gv_m * sig_gv_m).sum(dim=-1)
    drift_proj_m = (f_val.unsqueeze(1) * grad_v_m).sum(dim=-1)
    adv_m = -vt_mat + drift_proj_m - quad_m
    adv_comb = (gamma * adv_m).sum(dim=-1, keepdim=True)
    vt_comb = (gamma * vt_mat).sum(dim=-1, keepdim=True)

    # Probe-independent detached stabilization weights (Appendix A.1)
    act_ratio = v_hat.detach() / eps
    w_t = torch.sqrt(
        torch.clamp(
            (t_req.detach() - problem.t_min) / max(0.55 * (problem.t_max - problem.t_min), 1e-4),
            min=0.04,
            max=1.0,
        )
    )
    scale_det = 1.0 + 0.03 * act_ratio + 0.02 * t_req.detach() * (torch.abs(vt_comb.detach()) / eps_norm)
    w_act = 1.0 / (1.0 + torch.relu(act_ratio - 28.0).pow(2) / 64.0)
    r_ref = adv_comb.detach() / (eps_norm * scale_det)
    inv_huber = torch.rsqrt(1.0 + float(c_r) * r_ref * r_ref)
    w_det_sq = w_act * (w_t / scale_det).pow(2) * inv_huber

    tr_a_comb = (gamma * trace_a_m).sum(dim=-1, keepdim=True)
    tr_b_comb = (gamma * trace_b_m).sum(dim=-1, keepdim=True)
    res_a = (adv_comb + 0.5 * eps * tr_a_comb) / eps_norm
    res_b = (adv_comb + 0.5 * eps * tr_b_comb) / eps_norm
    loss_pde = torch.mean(w_det_sq * (res_a * res_b))

    res_a_m = (adv_m + 0.5 * eps * trace_a_m) / eps_norm
    res_b_m = (adv_m + 0.5 * eps * trace_b_m) / eps_norm
    loss_sheet = float(lambda_sheet) * torch.mean(
        w_det_sq * (gamma.detach() * (res_a_m * res_b_m)).sum(dim=-1, keepdim=True)
    )

    loss_ic = torch.zeros((), device=x.device, dtype=x.dtype)
    if xi_ic is not None and x_ic is not None and float(lambda_ic) > 0.0:
        t_ic = torch.full((len(x_ic), 1), float(problem.t_min), device=x_ic.device, dtype=x_ic.dtype)
        v_pred_ic = model(xi_ic, x_ic, t_ic)
        if v_ic_target is None:
            _, v_target = problem.default_short_time_ic(x_ic, xi_ic, problem.t_min)
        else:
            v_target = v_ic_target
        eps_ic = problem.extract_eps(xi_ic)
        act_ic = v_target.detach() / eps_ic
        w_valid_ic = 1.0 / (1.0 + torch.relu(act_ic - 10.0).pow(2) / 16.0)
        w_ic = torch.sqrt(w_valid_ic) / (eps_ic + v_target.detach())
        loss_ic = torch.mean((w_ic * (v_pred_ic - v_target.detach())) ** 2)

    total = loss_pde + loss_sheet + float(lambda_ic) * loss_ic
    stats = {
        "loss_total": float(total.detach().item()),
        "loss_pde": float(loss_pde.detach().item()),
        "loss_sheet": float(loss_sheet.detach().item()),
        "loss_ic": float(loss_ic.detach().item()),
        "trace_mode": mode,
    }
    return total, stats
