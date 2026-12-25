"""Unit tests verifying Stage 1 revision mathematical & numerical invariants."""

from __future__ import annotations

import math

import numpy as np
import torch

from src.channel_resolved import channel_residual_tilde, combine_channel_residuals
from src.pathwise_bounds import adaptive_self_certify_decision, run_three_canary_checks_mathcheck
from src.physics_2d import girsanov_is_2d, polar_crank_nicolson_bke_2d
from src.physics_rul_2d import RUL2DDomain, solve_adi_central_rul_2d


def test_pathwise_three_term_identity_and_bounds() -> None:
    """Identity (A) matches true log-ratio and Bound (B) brackets it across all 3 failure modes."""
    res = run_three_canary_checks_mathcheck(seed=42)
    for name, d in res.items():
        true_lr = d["true_log_ratio"]
        a_lr = d["log_ratio_identity_A"]
        se = d["log_ratio_se"]
        lb = d["bound_B_lb"]
        ub = d["bound_B_ub"]
        assert abs(a_lr - true_lr) <= max(3.5 * se, 0.05), f"{name}: A={a_lr} vs true={true_lr}"
        assert lb <= a_lr + 1e-6 and a_lr <= ub + 1e-6, f"{name}: B=[{lb}, {ub}] missed A={a_lr}"
    # Case 1 (V_hat == 0) must show zero BC and residual terms, nonzero IC term!
    c1 = res["case_1_v_zero"]
    assert c1["budget_abs_bc_on_hit"] == 0.0
    assert c1["budget_abs_res_int"] == 0.0
    assert c1["budget_abs_ic_on_miss"] > 5.0
    assert adaptive_self_certify_decision(0.1, 0.2, tau_nats=0.23) is True
    assert adaptive_self_certify_decision(0.1, 0.5, tau_nats=0.23) is False
    assert adaptive_self_certify_decision(10.0, 10.1, tau_nats=0.23, require_unshifted=True) is False
    assert adaptive_self_certify_decision(-0.04, 0.06, tau_nats=0.184, require_unshifted=True) is True


def test_channel_resolved_singularity_free_residual_identity() -> None:
    """Verify R_HJB[V_hat] == sum_k w_mix_k * R_tilde_k[W_k] to machine precision."""
    torch.manual_seed(0)
    n, d = 12, 4
    x = (0.5 * torch.tanh(torch.randn(n, d, dtype=torch.float64))).detach().requires_grad_(True)
    t = torch.rand(n, 1, dtype=torch.float64, requires_grad=True) * 1.2 + 0.3
    eps = torch.full((n, 1), 0.14, dtype=torch.float64)
    b_th = torch.full((n, 1), 1.20, dtype=torch.float64)
    s1 = x[:, :2].sum(dim=-1, keepdim=True) / math.sqrt(2.0)
    s2 = x[:, 2:].sum(dim=-1, keepdim=True) / math.sqrt(2.0)
    den = (2.0 * b_th - s1 - s2).clamp(min=0.25)
    chi1 = (b_th - s2) / den
    chi2 = 1.0 - chi1
    w1 = 0.35 + 0.25 * (x[:, 0:1] ** 2) + 0.12 * x[:, 1:2] * t
    w2 = 0.45 + 0.20 * (x[:, 3:4] ** 2) - 0.10 * x[:, 0:1] * t
    f = -0.6 * x + 0.1 * torch.roll(x, -1, dims=-1)
    d_sig = 0.85 * torch.eye(d, dtype=torch.float64) + 0.05

    def _jet(u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ut = torch.autograd.grad(u.sum(), t, create_graph=True, allow_unused=True)[0]
        if ut is None:
            ut = torch.zeros(n, 1, dtype=torch.float64)
        ux = torch.autograd.grad(u.sum(), x, create_graph=True)[0]
        tr = torch.zeros(n, 1, dtype=torch.float64)
        for i in range(d):
            ui = torch.autograd.grad(ux[:, i].sum(), x, create_graph=True)[0]
            tr = tr + (ui * d_sig[i : i + 1, :]).sum(dim=-1, keepdim=True)
        return ut, ux, tr

    def _r_hjb(u: torch.Tensor) -> torch.Tensor:
        ut, ux, tr = _jet(u)
        return (
            ut
            - (f * ux).sum(dim=-1, keepdim=True)
            - 0.5 * eps * tr
            + 0.5 * (ux * (ux @ d_sig.T)).sum(dim=-1, keepdim=True)
        )

    v_direct = -eps * torch.log(chi1 * torch.exp(-w1 / eps) + chi2 * torch.exp(-w2 / eps))
    r_direct = _r_hjb(v_direct)
    _, gc1, trc1 = _jet(chi1)
    _, gc2, trc2 = _jet(chi2)
    wt1, wx1, tr1 = _jet(w1)
    wt2, wx2, tr2 = _jet(w2)
    rt1 = channel_residual_tilde(eps, chi1, gc1, trc1, f, d_sig, wt1, wx1, tr1)
    rt2 = channel_residual_tilde(eps, chi2, gc2, trc2, f, d_sig, wt2, wx2, tr2)
    v_comb, gam, r_comb = combine_channel_residuals([w1, w2], [chi1, chi2], [rt1, rt2], eps)

    assert float((v_comb - v_direct).detach().abs().max()) < 1e-12
    assert float((r_comb - r_direct).detach().abs().max()) < 1e-11
    assert float((gam.sum(dim=-1) - 1.0).detach().abs().max()) < 1e-12


def test_b2_verlet_step_size_invariance() -> None:
    """Symmetric Verlet splitting removes O(dt) anti-damping bias on B2."""
    xi = (0.22, 0.35, 0.08, 1.20)
    pde = polar_crank_nicolson_bke_2d(xi, mu=0.20, t_max=5.0, nr=64, nphi=96, nt=300)
    rg, pg, tg = pde["r_grid"], pde["phi_grid"], pde["t_grid"][1:]
    v = pde["v"][1:]
    dv_dr = np.gradient(v, rg, axis=1)
    dv_dp = (np.roll(v, -1, axis=2) - np.roll(v, 1, axis=2)) / (2.0 * (pg[1] - pg[0]))
    dv_dx2 = np.transpose(
        np.sin(pg)[None, None, :] * dv_dr + (np.cos(pg)[None, None, :] / rg[None, :, None]) * dv_dp,
        (1, 2, 0),
    )
    p_ref = float(pde["pf_origin"][-1])
    r_coarse = girsanov_is_2d(
        (0.0, 0.0), 5.0, xi, None, n_samples=4000, dt=0.01, t_min=float(tg[0]),
        seed=42, grad_polar_grid=(rg, pg, tg, dv_dx2), continuity_correction=True, integrator="verlet",
    )
    r_fine = girsanov_is_2d(
        (0.0, 0.0), 5.0, xi, None, n_samples=4000, dt=0.0025, t_min=float(tg[0]),
        seed=42, grad_polar_grid=(rg, pg, tg, dv_dx2), continuity_correction=True, integrator="verlet",
    )
    assert abs(r_coarse["pf_is"] - r_fine["pf_is"]) / p_ref < 0.04


def test_b3_adi_central_convergence() -> None:
    """ADI-central solver converges monotonically on B3 nominal case."""
    dom = RUL2DDomain()
    xi = (0.095, 1.40, 0.040, 1.22)
    s1 = solve_adi_central_rul_2d(xi, domain=dom, nx1=180, nx2=135, nt=300, save_stride=100)
    s2 = solve_adi_central_rul_2d(xi, domain=dom, nx1=270, nx2=203, nt=450, save_stride=150)
    p1 = float(s1["pf_nominal_full"][-1])
    p2 = float(s2["pf_nominal_full"][-1])
    assert 0.0 < p2 < 1.0
    assert abs(p1 - p2) / p2 < 0.04


def test_channel_resolved_analytical_jets_match_autograd() -> None:
    """Analytical jets for Slab & B5 CR operators match autograd to float32 tolerance."""
    from src.channel_resolved import ChannelResolvedB5Operator, ChannelResolvedSlabOperator
    from src.physics_b5_multichannel import B5MultiChannelDomain
    from src.physics_nd import CoupledChainDomain

    torch.manual_seed(7)
    # 1. Slab CR operator
    dom4 = CoupledChainDomain(d=4)
    slab = ChannelResolvedSlabOperator(dom4).eval()
    xi = torch.tensor([[0.35, 0.05, 0.08, 1.12]] * 5, dtype=torch.float32)
    x = (0.3 * torch.tanh(torch.randn(5, 4))).detach().requires_grad_(True)
    t = (torch.rand(5, 1) * 1.2 + 0.4).detach().requires_grad_(True)
    w_a, wt_a, gw_a, tr_a = slab.forward_jet_w_plus(xi, x.detach(), t.detach(), trace_mode="exact")
    w_ref = slab._eval_w_plus(xi, x, t)
    wt_ref = torch.autograd.grad(w_ref.sum(), t, create_graph=True)[0]
    gw_ref = torch.autograd.grad(w_ref.sum(), x, create_graph=True)[0]
    d_sig = slab.sigma_mat @ slab.sigma_mat.T
    tr_ref = sum((torch.autograd.grad(gw_ref[:, i].sum(), x, create_graph=True)[0] * d_sig[i : i + 1]).sum(-1, keepdim=True) for i in range(4))
    assert float((w_a - w_ref).detach().abs().max()) < 1e-5
    assert float((wt_a - wt_ref).detach().abs().max()) < 1e-4
    assert float((gw_a - gw_ref).detach().abs().max()) < 1e-4
    assert float((tr_a - tr_ref).detach().abs().max()) < 5e-4

    # 2. B5 CR operator
    dom5 = B5MultiChannelDomain(d=4)
    op5 = ChannelResolvedB5Operator(dom5).eval()
    xi5 = torch.tensor([[0.30, 0.03, 0.07, 1.15]] * 5, dtype=torch.float32)
    x5 = (0.3 * torch.tanh(torch.randn(5, 4))).detach().requires_grad_(True)
    t5 = (torch.rand(5, 1) * 1.2 + 0.4).detach().requires_grad_(True)
    jd = op5.forward_jet_faces(xi5, x5.detach(), t5.detach(), trace_mode="exact")
    _, w1_ref, w2_ref, _ = op5.forward_faces(xi5, x5, t5)
    wt1_ref = torch.autograd.grad(w1_ref.sum(), t5, create_graph=True)[0]
    gw1_ref = torch.autograd.grad(w1_ref.sum(), x5, create_graph=True)[0]
    d_sig5 = op5.sigma_mat @ op5.sigma_mat.T
    tr1_ref = sum((torch.autograd.grad(gw1_ref[:, i].sum(), x5, create_graph=True)[0] * d_sig5[i : i + 1]).sum(-1, keepdim=True) for i in range(4))
    assert float((jd["w1"] - w1_ref).detach().abs().max()) < 1e-5
    assert float((jd["wt1"] - wt1_ref).detach().abs().max()) < 1e-4
    assert float((jd["gw1"] - gw1_ref).detach().abs().max()) < 1e-4
    assert float((jd["tr1"] - tr1_ref).detach().abs().max()) < 5e-4


def test_public_library_exports_and_b5_preset() -> None:
    """Public ld_pi_deeponet exports and B5 preset preserve hard boundary & finite IC."""
    import ld_pi_deeponet as ld
    from ld_pi_deeponet import benchmarks as bm

    for sym in [
        "ChannelResolvedB5Operator",
        "ChannelResolvedSlabOperator",
        "adaptive_self_certify_decision",
        "compute_mode_b_second_moment_summary",
        "compute_multiface_mode_b_summary",
        "compute_pathwise_summary",
        "make_heterogeneous_multichannel_problem",
    ]:
        assert hasattr(ld, sym), f"Missing export {sym} in ld_pi_deeponet"
    for sym in [
        "B5MultiChannelDomain",
        "girsanov_is_b5",
        "neutral_tight_is_b4",
        "solve_adi_central_rul_2d",
        "solve_reduced_1d_b4",
        "solve_reduced_2d_b4",
        "subset_simulation_b5",
    ]:
        assert hasattr(bm, sym), f"Missing export {sym} in ld_pi_deeponet.benchmarks"

    prob = ld.make_heterogeneous_multichannel_problem(d=8)
    rng = np.random.default_rng(123)
    xi_np = prob.sample_params(6, rng)
    xi = torch.from_numpy(xi_np)
    x_int = prob.sample_interior(6, xi, rng)
    psi_int = prob.boundary_factor(x_int, xi)
    assert torch.all(psi_int > 0.0)
    # Place states on Face 1 (s1 = b_th) and Face 2 (s2 = b_th)
    x_f1 = torch.zeros(6, 8)
    x_f1[:, :4] = (xi[:, 3:4] / 2.0)  # s1 = 4 * (b_th/2) / sqrt(4) = b_th
    x_f2 = torch.zeros(6, 8)
    x_f2[:, 4:] = (xi[:, 3:4] / 2.0)
    assert float(prob.boundary_factor(x_f1, xi).abs().max()) < 1e-6
    assert float(prob.boundary_factor(x_f2, xi).abs().max()) < 1e-6
    assert bool(prob.check_absorbed(x_f1, xi).all())
    assert bool(prob.check_absorbed(x_f2, xi).all())
    pf_ic, v_ic = prob.default_short_time_ic(x_int, xi)
    assert torch.all(torch.isfinite(pf_ic)) and torch.all((pf_ic >= 0.0) & (pf_ic <= 1.0))
    assert torch.all(torch.isfinite(v_ic)) and torch.all(v_ic >= 0.0)


def test_channel_resolved_arrival_density_consistency() -> None:
    """Per-face arrival densities sum to total density and integrate to CDF increments."""
    from src.channel_resolved import ChannelResolvedB5Operator
    from src.physics_b5_multichannel import B5MultiChannelDomain

    torch.manual_seed(11)
    dom = B5MultiChannelDomain(d=4)
    op = ChannelResolvedB5Operator(dom).eval()
    n_t = 401
    t_grid = torch.linspace(dom.t_min, dom.t_max, n_t, dtype=torch.float32).unsqueeze(-1)
    xi = torch.tensor([[0.30, 0.03, 0.08, 1.15]], dtype=torch.float32).expand(n_t, -1)
    x = torch.tensor([[0.12, -0.05, -0.08, 0.06]], dtype=torch.float32).expand(n_t, -1)

    t_req = t_grid.clone().requires_grad_(True)
    v_hat, w1, w2, _ = op.forward_faces(xi, x, t_req)
    inv_sqh = 1.0 / math.sqrt(2.0)
    s1 = x[:, :2].sum(dim=-1, keepdim=True) * inv_sqh
    s2 = x[:, 2:].sum(dim=-1, keepdim=True) * inv_sqh
    d1 = torch.clamp(xi[:, 3:4] - s1, min=0.0)
    d2 = torch.clamp(xi[:, 3:4] - s2, min=0.0)
    den = torch.clamp(d1 + d2, min=1e-8)
    chi1, chi2 = d2 / den, d1 / den
    eps = xi[:, 2:3]
    p1 = chi1 * torch.exp(-w1 / eps)
    p2 = chi2 * torch.exp(-w2 / eps)
    p_tot = torch.exp(-v_hat / eps)

    f1 = torch.autograd.grad(p1.sum(), t_req, retain_graph=True)[0].detach().squeeze(-1)
    f2 = torch.autograd.grad(p2.sum(), t_req, retain_graph=True)[0].detach().squeeze(-1)
    f_tot = torch.autograd.grad(p_tot.sum(), t_req, retain_graph=False)[0].detach().squeeze(-1)

    assert float((f1 + f2 - f_tot).abs().max()) < 1e-5
    t_np = t_grid.squeeze(-1).numpy()
    for p_k, f_k in [(p1.detach().squeeze(-1).numpy(), f1.numpy()), (p2.detach().squeeze(-1).numpy(), f2.numpy())]:
        dp = float(p_k[-1] - p_k[0])
        integ = float(np.trapezoid(f_k, t_np))
        assert abs(integ - dp) / max(abs(dp), 1e-6) < 1e-3


def test_b5_corner_partition_of_unity() -> None:
    """At exact codimension-2 corner s1 = s2 = b_th, chi1 + chi2 == 1, V_hat == 0, and gamma1 == 0.5."""
    from src.channel_resolved import ChannelResolvedB5Operator, _corner_partition_and_dist
    from src.physics_b5_multichannel import B5MultiChannelDomain

    dom = B5MultiChannelDomain(d=8)
    op = ChannelResolvedB5Operator(dom).eval()
    b_th = 1.15
    xi = torch.tensor([[0.30, 0.02, 0.06, b_th]], dtype=torch.float32)
    x_corner = torch.full((1, 8), b_th / math.sqrt(4.0), dtype=torch.float32)
    t = torch.tensor([[1.0]], dtype=torch.float32)

    s1 = x_corner[:, :4].sum(dim=-1, keepdim=True) / math.sqrt(4.0)
    s2 = x_corner[:, 4:].sum(dim=-1, keepdim=True) / math.sqrt(4.0)
    _, [chi1, chi2] = _corner_partition_and_dist(s1, s2, xi[:, 3:4], power=1)
    assert abs(float((chi1 + chi2).item()) - 1.0) < 1e-7
    assert abs(float(chi1.item()) - 0.5) < 1e-7

    v_hat, w1, w2, gamma1 = op.forward_faces(xi, x_corner, t)
    assert abs(float(w1.item())) < 1e-7 and abs(float(w2.item())) < 1e-7
    assert abs(float(v_hat.item())) < 1e-7
    assert abs(float(gamma1.item()) - 0.5) < 1e-7

    jet = op.forward_jet_faces(xi, x_corner, t, trace_mode="exact")
    assert abs(float(jet["v_hat"].item())) < 1e-7
    assert abs(float((jet["chi1"] + jet["chi2"]).item()) - 1.0) < 1e-7
    assert abs(float(jet["gamma1"].item()) - 0.5) < 1e-7


def test_theorem2_mode_b_second_moment_factorization_and_shift_invariance() -> None:
    """Verify Theorem 2 exact factorization, shift invariance, V=0 collapse, and discrete clipping."""
    from src.pathwise_bounds import compute_mode_b_second_moment_summary

    rng = np.random.default_rng(2026)
    n = 2000
    hit = rng.random(n) < 0.37
    eps = 0.08
    e_hit = np.zeros(n, dtype=np.float64)
    e_hit[hit] = rng.normal(loc=0.15, scale=0.45, size=int(hit.sum()))
    v0 = 0.72

    s = compute_mode_b_second_moment_summary(hit, e_hit, v0, eps)
    assert abs(s["m2_direct"] - s["m2_factorized"]) < 1e-12
    assert s["m2_direct"] >= s["floor_inv_phit"] - 1e-12
    assert s["ess_frac"] <= s["ess_ceiling"] + 1e-12
    assert s["m2_direct"] <= s["ub_jensen_centered"] + 1e-12
    assert s["m2_direct"] <= s["ub_kantorovich"] + 1e-12

    # Constant shift invariance V_hat -> V_hat + c even under nonzero residual
    c = 0.31
    s_shift = compute_mode_b_second_moment_summary(hit, e_hit + c / eps, v0 + c, eps)
    assert abs(s_shift["m2_direct"] - s["m2_direct"]) < 1e-12
    assert abs(s_shift["cond_dispersion"] - s["cond_dispersion"]) < 1e-12

    # Zero-potential collapse (E_hit == 0 -> M2 == 1 / p_hit)
    s_zero = compute_mode_b_second_moment_summary(hit, np.zeros(n), 0.0, eps)
    assert abs(s_zero["m2_direct"] - 1.0 / s_zero["p_hit"]) < 1e-12
    assert abs(s_zero["ess_frac"] - s_zero["p_hit"]) < 1e-12

    # Discrete 1-D clamped-time + clipping Doleans-Dade identity
    u_bar = rng.normal(0.0, 2.5, size=(120, 40))
    u_clip = 1.5
    u_exec = np.clip(u_bar, -u_clip, u_clip)
    dt = 0.01
    dw_tilde = rng.normal(0.0, math.sqrt(dt), size=u_bar.shape)
    log_rn_exec = np.sum(-u_exec * dw_tilde - 0.5 * u_exec * u_exec * dt, axis=1)
    log_rn_raw = np.sum(
        -u_bar * (dw_tilde + (u_exec - u_bar) * dt) - 0.5 * u_bar * u_bar * dt,
        axis=1,
    )
    delta_clip = np.sum(
        (u_bar - u_exec) * dw_tilde - 0.5 * (u_bar - u_exec) ** 2 * dt,
        axis=1,
    )
    assert float(np.max(np.abs((log_rn_exec - log_rn_raw) - delta_clip))) < 1e-12


def test_proposition1_global_impossibility_and_triple_singularity_cancellation() -> None:
    """Verify global LSE boundary constancy vs. CR Kronecker separation and nonsingular gradient."""
    from src.channel_resolved import ChannelResolvedB5Operator
    from src.physics_b5_multichannel import B5MultiChannelDomain

    torch.manual_seed(17)
    dom = B5MultiChannelDomain(d=4)
    op = ChannelResolvedB5Operator(dom).double().eval()
    b_th = 1.15
    xi = torch.tensor([[0.30, 0.02, 0.06, b_th]], dtype=torch.float64)

    # 1. Global hard-BC LSE responsibilities equal pi_m identically on every face
    pi = torch.softmax(torch.tensor([0.2, -0.5, 0.7, -0.1], dtype=torch.float64), dim=0)
    eps = 0.06  # must match xi[:, 2:3] above
    for face_label in ("face1", "face2"):
        v_sheets = torch.zeros(4, dtype=torch.float64)
        gamma_global = torch.softmax(torch.log(pi) - v_sheets / eps, dim=0)
        assert float((gamma_global - pi).abs().max()) < 1e-14, face_label

    # 2. CR satisfies exact Kronecker separation gamma_k|_{dD_j^o} = delta_kj
    x_f1 = torch.tensor([[b_th / math.sqrt(2.0), b_th / math.sqrt(2.0), 0.1, -0.1]], dtype=torch.float64)
    x_f2 = torch.tensor([[0.1, -0.1, b_th / math.sqrt(2.0), b_th / math.sqrt(2.0)]], dtype=torch.float64)
    t_val = torch.tensor([[1.1]], dtype=torch.float64)
    _, _, _, g1_f1 = op.forward_faces(xi, x_f1, t_val)
    _, _, _, g1_f2 = op.forward_faces(xi, x_f2, t_val)
    assert abs(float(g1_f1.item()) - 1.0) < 1e-12
    assert abs(float(g1_f2.item()) - 0.0) < 1e-12

    # 3. Triple chi_k^{-1} cancellation in composite gradient matches autograd to float64 precision
    pts = torch.tensor(
        [
            [0.20, -0.10, 0.15, 0.05],
            [0.72, 0.72, 0.05, -0.05],   # very close to Face 1 (chi_2 -> 0+)
            [b_th / math.sqrt(2.0) - 1e-5, b_th / math.sqrt(2.0) - 1e-5, -0.2, 0.1],
        ],
        dtype=torch.float64,
        requires_grad=True,
    )
    xi_b = xi.expand(pts.shape[0], -1)
    t_b = t_val.expand(pts.shape[0], -1)
    v_hat, w1, w2, _ = op.forward_faces(xi_b, pts, t_b)
    inv_sqh = 1.0 / math.sqrt(2.0)
    s1 = pts[:, :2].sum(dim=-1, keepdim=True) * inv_sqh
    s2 = pts[:, 2:].sum(dim=-1, keepdim=True) * inv_sqh
    d1 = xi_b[:, 3:4] - s1
    d2 = xi_b[:, 3:4] - s2
    chi1 = d2 / (d1 + d2)
    chi2 = d1 / (d1 + d2)
    e1 = torch.exp(-w1 / eps)
    e2 = torch.exp(-w2 / eps)
    p_tot = chi1 * e1 + chi2 * e2
    gam1 = (chi1 * e1) / p_tot
    gam2 = (chi2 * e2) / p_tot

    gv_auto = torch.autograd.grad(v_hat.sum(), pts, retain_graph=True)[0]
    gw1 = torch.autograd.grad(w1.sum(), pts, retain_graph=True)[0]
    gw2 = torch.autograd.grad(w2.sum(), pts, retain_graph=True)[0]
    gc1 = torch.autograd.grad(chi1.sum(), pts, retain_graph=True)[0]
    gc2 = torch.autograd.grad(chi2.sum(), pts, retain_graph=False)[0]
    gv_nonsing = gam1 * gw1 + gam2 * gw2 - (eps / p_tot) * (e1 * gc1 + e2 * gc2)
    assert float((gv_nonsing - gv_auto).detach().abs().max()) < 1e-12


def test_proposition2_split_stde_unbiasedness_and_offdiag_variance_law() -> None:
    """Exact enumeration over all 2^q Rademacher probes verifies Proposition 2 identically."""
    import itertools

    q = 4
    eps = 0.13
    r_drift = 0.37
    # Symmetric matrix M = Sigma^T H_eff Sigma with nontrivial diagonal and off-diagonal parts
    mat = np.array(
        [
            [1.40, 0.35, -0.22, 0.18],
            [0.35, -0.60, 0.41, -0.15],
            [-0.22, 0.41, 0.95, 0.27],
            [0.18, -0.15, 0.27, 0.50],
        ],
        dtype=np.float64,
    )
    r_exact = r_drift - 0.5 * eps * float(np.trace(mat))
    offdiag = mat - np.diag(np.diag(mat))
    sigma_tr2 = 0.5 * eps * eps * float(np.sum(offdiag * offdiag))

    # All 2^4 = 16 single-probe Rademacher residual values
    etas = np.array(list(itertools.product([-1.0, 1.0], repeat=q)), dtype=np.float64)
    quads = np.einsum("ij,jk,ik->i", etas, mat, etas)
    r1 = r_drift - 0.5 * eps * quads

    assert abs(float(np.mean(r1)) - r_exact) < 1e-13
    assert abs(float(np.var(r1)) - sigma_tr2) < 1e-13

    # Exact population law for K = 4 (two independent 2-probe halves A and B)
    # Build exact empirical distribution over all 16^2 = 256 possible 2-probe averages
    half_vals = (r1[:, None] + r1[None, :]).ravel() * 0.5
    e_half = float(np.mean(half_vals))
    var_half = float(np.var(half_vals))
    # Independent product R_{K/2}^{(A)} * R_{K/2}^{(B)} has exact moments from independence
    k_total = 4
    e_split_prod = e_half * e_half
    e_split_prod_sq = float(np.mean(half_vals * half_vals)) ** 2
    var_split_prod = e_split_prod_sq - e_split_prod * e_split_prod
    var_theory = (4.0 / k_total) * r_exact * r_exact * sigma_tr2 + (4.0 / (k_total * k_total)) * sigma_tr2 * sigma_tr2

    assert abs(e_split_prod - r_exact * r_exact) < 1e-12
    assert abs(var_half - (2.0 / k_total) * sigma_tr2) < 1e-12
    assert abs(var_split_prod - var_theory) < 1e-12

    # Unsplit K = 2 bias == sigma_tr^2 / K
    unsplit_bias = float(np.mean(half_vals * half_vals)) - r_exact * r_exact
    assert abs(unsplit_bias - sigma_tr2 / 2.0) < 1e-12


def test_corollary2_1_multiface_channel_allocation_and_chi2_floor() -> None:
    """Verify Corollary 2.1 exact channel decomposition, chi-square floor, and starvation penalty."""
    from src.pathwise_bounds import compute_multiface_mode_b_summary

    rng = np.random.default_rng(2027)
    n = 3000
    eps = 0.09
    v0 = 0.85

    # 1. General F = 3 heterogeneous faces with within-face residual dispersion
    probs = np.array([0.45, 0.25, 0.12, 0.18])  # miss=-1, face 0, 1, 2
    faces = rng.choice(np.array([-1, 0, 1, 2]), size=n, p=probs)
    e_hit = np.zeros(n, dtype=np.float64)
    for k, (mu, sd) in enumerate([(0.10, 0.25), (-0.30, 0.40), (0.55, 0.20)]):
        m = faces == k
        e_hit[m] = rng.normal(mu, sd, size=int(np.sum(m)))

    s = compute_multiface_mode_b_summary(faces, e_hit, v0, eps, n_faces=3)
    assert abs(s["m2_total_direct"] - s["m2_total_decomposed"]) < 1e-12
    for k in range(3):
        assert s["m2_face_k"][k] >= 1.0 / s["p_hit_k"][k] - 1e-12
    assert s["m2_total_direct"] >= s["floor_chi2"] - 1e-12
    assert s["floor_chi2"] >= s["floor_inv_phit"] - 1e-12
    assert s["ess_frac"] <= s["ess_ceiling_chi2"] + 1e-12
    assert s["ess_ceiling_chi2"] <= s["ess_ceiling_phit"] + 1e-12

    # 2. Constant within-face error (D_k == 1) hits exact (1 + chi^2) / p_hit equality
    faces2 = np.array([0] * 990 + [1] * 10 + [-1] * 1000, dtype=np.int64)
    # Choose log-weights so empirical P_{f,1} == P_{f,2} (gamma* = (0.5, 0.5)) while q = (0.99, 0.01)
    e_starve = np.zeros_like(faces2, dtype=np.float64)
    e_starve[faces2 == 0] = math.log(0.5 / 0.99)
    e_starve[faces2 == 1] = math.log(0.5 / 0.01)
    st = compute_multiface_mode_b_summary(faces2, e_starve, v0, eps, n_faces=2)
    assert np.allclose(st["disp_k"], 1.0, atol=1e-12)
    assert np.allclose(st["gamma_k"], [0.5, 0.5], atol=1e-12)
    assert abs(st["m2_total_direct"] - st["floor_chi2"]) < 1e-12
    # Starvation inflates relative second moment > 25 / p_hit (ESS < 4% * p_hit)
    assert st["m2_total_direct"] > 25.0 / st["p_hit"]
    assert st["ess_frac"] < 0.04 * st["p_hit"]

    # 3. Matched allocation q_k == gamma_k* with D_k == 1 attains exact 1 / p_hit floor
    faces_opt = np.array([0] * 500 + [1] * 500 + [-1] * 1000, dtype=np.int64)
    s_opt = compute_multiface_mode_b_summary(faces_opt, np.zeros_like(faces_opt, dtype=np.float64), v0, eps, n_faces=2)
    assert abs(s_opt["chi2_alloc"]) < 1e-12
    assert abs(s_opt["m2_total_direct"] - 1.0 / s_opt["p_hit"]) < 1e-12
    assert abs(s_opt["ess_frac"] - s_opt["p_hit"]) < 1e-12

    # 4. Extreme underflow (log_p0 < -745) preserves exact log-space invariants
    s_uf = compute_multiface_mode_b_summary(
        np.array([0, 0, 1, 1, -1, -1], dtype=np.int64),
        np.array([0.1, 0.2, 0.3, 0.4, 0.0, 0.0], dtype=np.float64),
        v_hat_x0=50.0,
        eps=0.03,
        n_faces=2,
    )
    assert np.isfinite(s_uf["gamma_sample_k"]).all()
    assert abs(float(np.sum(s_uf["gamma_sample_k"])) - 1.0) < 1e-12
    assert abs(s_uf["m2_total_direct"] - s_uf["m2_total_decomposed"]) < 1e-12
    assert s_uf["ess_frac"] <= s_uf["ess_ceiling_chi2"] + 1e-12

    # 5. Non-finite gamma_true is rejected
    import pytest

    with pytest.raises(ValueError, match="finite"):
        compute_multiface_mode_b_summary(
            faces_opt, np.zeros_like(faces_opt, dtype=np.float64), v0, eps, n_faces=2, gamma_true=np.array([np.nan, np.nan])
        )


