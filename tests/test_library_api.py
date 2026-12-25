"""Unit tests verifying the reusable ld_pi_deeponet library API and mathematical invariants."""

from __future__ import annotations

import numpy as np
import pytest
import torch

import ld_pi_deeponet
from ld_pi_deeponet import (
    FirstPassageProblem,
    LDPIDeepONet,
    OperatorConfig,
    TrainingConfig,
    TwoPhaseTubeTrainer,
    benchmarks,
    certify_importance_sampling,
    compute_general_hjb_loss,
    inverse_gaussian_ic,
    make_coupled_ring_problem,
    make_double_well_problem,
    make_duffing_2d_problem,
)


def _direct_full_hessian_hjb_loss(
    model: LDPIDeepONet,
    problem: FirstPassageProblem,
    xi: torch.Tensor,
    x: torch.Tensor,
    t: torch.Tensor,
    lambda_sheet: float = 0.05,
    normalize_by_eps: bool = True,
    c_r: float = 0.05,
) -> torch.Tensor:
    """Reference loss computing exact full-Hessian HJB residual directly on V_hat."""
    x_req = x.detach().requires_grad_(True)
    t_req = t.detach().requires_grad_(True)
    v_hat, v_m, _, gamma = model.boltzmann_sheets(xi, x_req, t_req)
    eps = problem.extract_eps(xi)
    eps_norm = eps if normalize_by_eps else torch.ones_like(eps)
    f_val = problem.drift(x_req, xi)
    sigma = problem.volatility(x_req, xi).detach()
    d_mat = torch.einsum("ndq,nkq->ndk", sigma, sigma)

    gx, vt = torch.autograd.grad(v_hat.sum(), (x_req, t_req), create_graph=True)
    d = x_req.shape[-1]
    trace_hat = torch.zeros(len(x_req), 1, device=x.device, dtype=x.dtype)
    for i in range(d):
        gi_grad = torch.autograd.grad(gx[:, i].sum(), x_req, create_graph=True)[0]
        trace_hat = trace_hat + (d_mat[:, i, :] * gi_grad).sum(dim=-1, keepdim=True)
    sig_gx = torch.einsum("nd,ndq->nq", gx, sigma)
    quad_hat = 0.5 * (sig_gx * sig_gx).sum(dim=-1, keepdim=True)
    res_hat = (-vt + (f_val * gx).sum(dim=-1, keepdim=True) - quad_hat + 0.5 * eps * trace_hat) / eps_norm

    adv_m_list = []
    res_m_list = []
    vt_m_list = []
    for m in range(v_m.shape[1]):
        gxm, vtm = torch.autograd.grad(v_m[:, m].sum(), (x_req, t_req), create_graph=True)
        tr_m = torch.zeros(len(x_req), device=x.device, dtype=x.dtype)
        for i in range(d):
            gmi = torch.autograd.grad(gxm[:, i].sum(), x_req, create_graph=True)[0]
            tr_m = tr_m + (d_mat[:, i, :] * gmi).sum(dim=-1)
        sgm = torch.einsum("nd,ndq->nq", gxm, sigma)
        qm = 0.5 * (sgm * sgm).sum(dim=-1)
        advm = -vtm.squeeze(-1) + (f_val * gxm).sum(dim=-1) - qm
        adv_m_list.append(advm)
        res_m_list.append((advm + 0.5 * eps.squeeze(-1) * tr_m) / eps_norm.squeeze(-1))
        vt_m_list.append(vtm.squeeze(-1))

    adv_m = torch.stack(adv_m_list, dim=1)
    res_m = torch.stack(res_m_list, dim=1)
    vt_m_mat = torch.stack(vt_m_list, dim=1)
    adv_comb = (gamma * adv_m).sum(dim=-1, keepdim=True)
    vt_comb = (gamma * vt_m_mat).sum(dim=-1, keepdim=True)

    act_ratio = v_hat.detach() / eps
    w_t = torch.sqrt(
        torch.clamp(
            (t_req.detach() - problem.t_min) / max(0.55 * (problem.t_max - problem.t_min), 1e-4),
            min=0.04,
            max=1.0,
        )
    )
    scale_det = 1.0 + 0.03 * act_ratio + 0.02 * t_req.detach() * (torch.abs(vt_comb.detach()) / eps_norm)
    w_act = 1.0 / (1.0 + torch.relu(act_ratio - 24.0).pow(2) / 64.0)
    r_ref = adv_comb.detach() / (eps_norm * scale_det)
    inv_huber = torch.rsqrt(1.0 + float(c_r) * r_ref * r_ref)
    w_det_sq = w_act * (w_t / scale_det).pow(2) * inv_huber

    loss_pde = torch.mean(w_det_sq * (res_hat * res_hat))
    loss_sheet = float(lambda_sheet) * torch.mean(
        w_det_sq * (gamma.detach() * (res_m * res_m)).sum(dim=-1, keepdim=True)
    )
    return loss_pde + loss_sheet


def test_library_exports_and_benchmarks_reexport() -> None:
    assert ld_pi_deeponet.__version__ == "1.1.0"
    assert hasattr(benchmarks, "LDPI_DeepONet")
    assert hasattr(benchmarks, "LDPI_DeepONetND")
    assert hasattr(benchmarks, "subset_simulation_1d")


def test_inverse_gaussian_ic_bounds() -> None:
    d_n = torch.tensor([[0.0], [0.25], [1.2]], dtype=torch.float64)
    v_n = torch.tensor([[0.1], [-0.4], [0.2]], dtype=torch.float64)
    eps = torch.tensor([[0.05], [0.05], [0.05]], dtype=torch.float64)
    pf, v_ig = inverse_gaussian_ic(d_n, v_n, t0=0.2, eps=eps, sigma_n=1.0)
    assert torch.all((pf >= 0.0) & (pf <= 1.0))
    assert torch.all(v_ig >= 0.0)
    assert torch.all(torch.isfinite(pf)) and torch.all(torch.isfinite(v_ig))


@pytest.mark.parametrize("factory", [make_double_well_problem, make_duffing_2d_problem, lambda: make_coupled_ring_problem(8)])
def test_hard_dirichlet_boundary_and_probability_bounds(factory) -> None:
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    problem = factory()
    cfg = OperatorConfig(branch_hidden_dims=(32, 32), trunk_width=32, latent_dim_r=16, n_heads=4, n_lin=20)
    model = LDPIDeepONet(problem, config=cfg)

    n = 12
    xi = torch.from_numpy(problem.sample_params(n, rng))
    t = torch.from_numpy(rng.uniform(problem.t_min, problem.t_max, size=(n, 1)).astype(np.float32))
    x_int = problem.sample_interior(n, xi, rng)

    if problem.state_dim == 1:
        x_bd = xi[:, 3:4].clone()
    elif problem.state_dim == 2:
        ang = torch.linspace(0.0, 2.0 * np.pi, n).unsqueeze(-1)
        x_bd = torch.cat([xi[:, 3:4] * torch.cos(ang), xi[:, 3:4] * torch.sin(ang)], dim=-1)
    else:
        s_bd = xi[:, 3:4]
        x_bd = s_bd.expand(n, problem.state_dim) / np.sqrt(problem.state_dim)

    v_bd = model(xi, x_bd, t)
    pf_bd = model.failure_probability(xi, x_bd, t)
    pf_int = model.failure_probability(xi, x_int, t)

    assert torch.max(torch.abs(v_bd)).item() < 1e-6
    assert torch.allclose(pf_bd, torch.ones_like(pf_bd), atol=1e-5)
    assert torch.all((pf_int > 0.0) & (pf_int <= 1.0))


def test_proposition1_exactness_with_state_dependent_sigma() -> None:
    """Verify Proposition 1 matches direct full-Hessian autograd even when Sigma = Sigma(x)."""
    torch.manual_seed(7)

    def drift(x: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
        return -0.8 * x + 0.1 * xi[:, 0:1]

    def vol_state_dep(x: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
        # Smooth anisotropic state-dependent volatility matrix (N, 2, 2)
        s00 = 0.8 + 0.2 * torch.tanh(x[:, 0:1])
        s01 = 0.15 * torch.sin(x[:, 1:2])
        s10 = 0.10 * torch.cos(x[:, 0:1])
        s11 = 0.9 + 0.15 * torch.tanh(x[:, 1:2])
        row0 = torch.cat([s00, s01], dim=-1)
        row1 = torch.cat([s10, s11], dim=-1)
        return torch.stack([row0, row1], dim=1)

    def psi(x: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
        return torch.clamp(1.2 - (x * x).sum(dim=-1, keepdim=True) * 0.5, min=0.0)

    problem = FirstPassageProblem(
        state_dim=2,
        param_dim=2,
        eps_index=1,
        t_min=0.1,
        t_max=2.0,
        drift=drift,
        volatility=vol_state_dep,
        boundary_factor=psi,
        sample_params=lambda n, rng: np.tile(np.array([[0.2, 0.08]], dtype=np.float32), (n, 1)),
        sample_interior=lambda n, xi, rng: torch.zeros((n, 2), dtype=xi.dtype),
        name="state_dep_test",
    )
    cfg = OperatorConfig(branch_hidden_dims=(24, 24), trunk_width=24, latent_dim_r=16, n_heads=4, n_lin=12)
    model = LDPIDeepONet(problem, config=cfg).double()

    xi = torch.tensor([[0.2, 0.08], [-0.1, 0.11], [0.3, 0.07], [0.0, 0.09]], dtype=torch.float64)
    x = torch.tensor([[0.2, -0.3], [-0.4, 0.1], [0.1, 0.5], [0.0, -0.2]], dtype=torch.float64)
    t = torch.tensor([[0.5], [1.1], [1.7], [0.8]], dtype=torch.float64)

    loss_prop1, stats = compute_general_hjb_loss(
        model, problem, xi, x, t, trace_mode="exact", lambda_ic=0.0
    )
    loss_ref = _direct_full_hessian_hjb_loss(model, problem, xi, x, t)

    assert stats["trace_mode"] == "exact"
    assert abs(loss_prop1.item() - loss_ref.item()) < 1e-9


def test_split_stde_exact_rademacher_unbiasedness() -> None:
    """Verify exact finite-population expectation of 1+1 split STDE loss and gradient."""
    torch.manual_seed(11)

    def drift(x: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
        return -0.7 * x + 0.15 * xi[:, 0:1]

    def vol_aniso(x: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
        sig = torch.tensor([[1.0, 0.45], [0.30, 0.90]], device=x.device, dtype=x.dtype)
        return sig.unsqueeze(0).expand(len(x), -1, -1)

    def psi(x: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
        return torch.clamp(1.25 - 0.5 * (x * x).sum(dim=-1, keepdim=True), min=0.0)

    problem = FirstPassageProblem(
        state_dim=2,
        param_dim=2,
        eps_index=1,
        t_min=0.1,
        t_max=2.0,
        drift=drift,
        volatility=vol_aniso,
        boundary_factor=psi,
        sample_params=lambda n, rng: np.tile(np.array([[0.2, 0.08]], dtype=np.float32), (n, 1)),
        sample_interior=lambda n, xi, rng: torch.zeros((n, 2), dtype=xi.dtype),
        name="aniso_stde_exact_test",
    )
    cfg = OperatorConfig(branch_hidden_dims=(16, 16), trunk_width=16, latent_dim_r=16, n_heads=2, n_lin=8)
    model = LDPIDeepONet(problem, config=cfg).double()

    xi = torch.tensor([[0.2, 0.08], [-0.1, 0.11], [0.3, 0.07]], dtype=torch.float64)
    x = torch.tensor([[0.2, -0.3], [-0.3, 0.25], [0.1, 0.4]], dtype=torch.float64)
    t = torch.tensor([[0.5], [1.1], [1.7]], dtype=torch.float64)

    loss_ex, _ = compute_general_hjb_loss(model, problem, xi, x, t, trace_mode="exact", lambda_ic=0.0)
    loss_ex.backward()
    grad_ex = model.branch.linears[0].weight.grad.detach().clone()
    model.zero_grad(set_to_none=True)

    # Exact Rademacher expectation over the 2 sign-equivalence classes {(1,1), (1,-1)}^2
    basis = [
        torch.tensor([1.0, 1.0], dtype=torch.float64),
        torch.tensor([1.0, -1.0], dtype=torch.float64),
    ]
    n_pts = len(x)
    acc_loss = 0.0
    acc_grad = torch.zeros_like(grad_ex)
    count = 0
    for ea in basis:
        for eb in basis:
            eta_pair = torch.stack([ea, eb], dim=0).unsqueeze(0).expand(n_pts, -1, -1).contiguous()
            loss_st, stats = compute_general_hjb_loss(
                model,
                problem,
                xi,
                x,
                t,
                trace_mode="stde",
                n_probes=2,
                lambda_ic=0.0,
                eta_override=eta_pair,
            )
            assert stats["trace_mode"] == "stde"
            loss_st.backward()
            acc_loss += loss_st.item()
            acc_grad.add_(model.branch.linears[0].weight.grad.detach())
            model.zero_grad(set_to_none=True)
            count += 1

    mean_loss = acc_loss / count
    mean_grad = acc_grad / count
    rel_loss_err = abs(mean_loss - loss_ex.item()) / max(abs(loss_ex.item()), 1e-12)
    rel_grad_err = torch.linalg.norm(mean_grad - grad_ex).item() / max(torch.linalg.norm(grad_ex).item(), 1e-12)
    assert abs(mean_loss - loss_ex.item()) < 1e-10
    assert rel_loss_err < 1e-9
    assert rel_grad_err < 1e-9


def test_split_stde_stochastic_k8_smoke() -> None:
    """Fast stochastic n_probes=8 (4+4 split) check on 4D coupled ring."""
    torch.manual_seed(17)
    problem = make_coupled_ring_problem(d=4)
    cfg = OperatorConfig(branch_hidden_dims=(16, 16), trunk_width=16, latent_dim_r=16, n_heads=2, n_lin=8)
    model = LDPIDeepONet(problem, config=cfg)

    rng = np.random.default_rng(17)
    xi = torch.from_numpy(problem.sample_params(2, rng))
    x = problem.sample_interior(2, xi, rng)
    t = torch.tensor([[0.6], [1.4]], dtype=torch.float32)

    loss_ex, _ = compute_general_hjb_loss(model, problem, xi, x, t, trace_mode="exact", lambda_ic=0.0)
    loss_ex.backward()
    grad_ex = model.branch.linears[0].weight.grad.detach().clone()
    model.zero_grad(set_to_none=True)

    gen = torch.Generator().manual_seed(123)
    losses = []
    acc_grad = torch.zeros_like(grad_ex)
    n_draws = 8
    for _ in range(n_draws):
        loss_st, stats = compute_general_hjb_loss(
            model, problem, xi, x, t, trace_mode="stde", n_probes=8, lambda_ic=0.0, generator=gen
        )
        assert stats["trace_mode"] == "stde"
        assert np.isfinite(stats["loss_total"])
        loss_st.backward()
        grad_st = model.branch.linears[0].weight.grad.detach()
        assert torch.all(torch.isfinite(grad_st))
        losses.append(loss_st.item())
        acc_grad.add_(grad_st)
        model.zero_grad(set_to_none=True)

    mean_loss = float(np.mean(losses))
    mean_grad = acc_grad / float(n_draws)
    assert np.isfinite(mean_loss)
    cos = torch.nn.functional.cosine_similarity(
        mean_grad.reshape(1, -1), grad_ex.reshape(1, -1)
    ).item()
    assert cos > 0.5
    assert abs(mean_loss - loss_ex.item()) / max(abs(loss_ex.item()), 1e-6) < 0.75


def test_hypoelliptic_range_projection_and_fpft_density() -> None:
    torch.manual_seed(19)
    rng = np.random.default_rng(19)
    problem = make_duffing_2d_problem()
    cfg = OperatorConfig(branch_hidden_dims=(24, 24), trunk_width=24, latent_dim_r=16, n_heads=4, n_lin=0)
    model = LDPIDeepONet(problem, config=cfg).double()

    xi = torch.from_numpy(problem.sample_params(6, rng)).double()
    x = problem.sample_interior(6, xi, rng).double()
    t = torch.tensor([[0.6], [1.2], [1.8], [2.4], [3.0], [3.6]], dtype=torch.float64)

    f_raw = problem.drift(x, xi)
    u_hat, f_tilde = model.doob_control(xi, x, t, clip=12.0)
    assert u_hat.shape == (6, 1)
    assert torch.allclose(f_tilde[:, 0], f_raw[:, 0], atol=1e-12)

    h = 1e-5
    pdf_exact = model.fpft_density(xi, x, t, clamp_nonneg=False)
    pf_p = model.failure_probability(xi, x, t + h)
    pf_m = model.failure_probability(xi, x, t - h)
    pdf_fd = (pf_p - pf_m) / (2.0 * h)
    assert torch.allclose(pdf_exact, pdf_fd, atol=1e-5, rtol=1e-4)


def test_trainer_and_mode_b_certification_smoke() -> None:
    problem = make_double_well_problem()
    cfg = OperatorConfig(branch_hidden_dims=(24, 24), trunk_width=24, latent_dim_r=16, n_heads=4, n_lin=16)
    model = LDPIDeepONet(problem, config=cfg)
    train_cfg = TrainingConfig(
        warmup_epochs=3,
        tube_epochs=3,
        resample_interval=2,
        batch_size_params=4,
        collocation_points=24,
        ic_points=16,
        tube_trajectories=16,
        tube_steps=8,
        seed=42,
    )
    trainer = TwoPhaseTubeTrainer(problem, model, config=train_cfg)
    res = trainer.fit()
    assert len(res.loss_history) == 6
    assert all(np.isfinite(v) for v in res.loss_history)
    assert res.final_buffer_size > 0

    xi = torch.tensor([[1.0, 0.0, 0.09, 0.0]], dtype=torch.float32)
    x0 = torch.tensor([[-0.9]], dtype=torch.float32)
    for shift in (True, False):
        is_res = certify_importance_sampling(
            model, problem, xi, x0, t_horizon=2.0, n_paths=40, dt=0.02, gobet_shift=shift, seed=42
        )
        assert is_res.n_paths == 40
        assert np.isfinite(is_res.pf_est) and is_res.pf_est >= 0.0
        assert np.isfinite(is_res.se) and is_res.se >= 0.0
        assert 0.0 <= is_res.ess_pct <= 100.0 + 1e-6
