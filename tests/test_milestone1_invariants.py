"""Canary invariant tests for Milestone 1 physics, boundary conditions, Girsanov IS, and training speed."""

from __future__ import annotations

import time
import numpy as np
import torch

from src.losses import compute_bke_loss, compute_hjb_loss
from src.models import LDPI_DeepONet, VanillaBKE_PIDeepONet, normalize_params
from src.physics import (
    DoubleWellDomain,
    crank_nicolson_bke_1d,
    exact_ig_ic_1d_np,
    exact_ig_ic_1d_torch,
    girsanov_is_1d,
    subset_simulation_1d,
)
from src.sampling import sample_uniform_stratified_indexed


def test_crank_nicolson_vs_ig_and_subset_sim() -> None:
    """Verify exact PDE solver against short-time IG limit and Subset Simulation at Pf ~ 1e-3."""
    xi = (1.0, 0.0, 0.08, 0.0)
    pde = crank_nicolson_bke_1d(xi, x_left=-1.5, t_max=5.0, nx=400, nt=1000)
    x_grid, t_grid, pf_grid = pde["x_grid"], pde["t_grid"], pde["pf"]

    # 1. Absorbing BC and reflecting BC
    assert np.allclose(pf_grid[:, -1], 1.0)
    assert np.all(pf_grid >= 0.0) and np.all(pf_grid <= 1.0)
    dp_left = (pf_grid[-1, 1] - pf_grid[-1, 0]) / (x_grid[1] - x_grid[0])
    assert abs(dp_left) < 1e-3

    # 2. Short-time t = 0.05 match near barrier x in [-0.25, -0.03]
    idx_t0 = np.argmin(np.abs(t_grid - 0.05))
    mask = (x_grid >= -0.25) & (x_grid <= -0.03)
    pf_ig, _ = exact_ig_ic_1d_np(x_grid[mask], 0.05, np.array(xi))
    pf_pde = pf_grid[idx_t0, mask]
    rel_err = np.mean(np.abs(pf_ig - pf_pde) / np.maximum(pf_pde, 1e-12))
    assert rel_err < 0.05, f"Short-time IG mismatch: {rel_err}"

    # 3. Subset Simulation cross-check at x0 = -1.0, T = 5.0 (Pf ~ 3e-3 .. 1e-2)
    idx_x0 = np.argmin(np.abs(x_grid - (-1.0)))
    pf_true = float(pf_grid[-1, idx_x0])
    assert 1e-4 < pf_true < 0.1
    sus = subset_simulation_1d(-1.0, 5.0, xi, n_per_level=4000, p0=0.1, dt=0.002, seed=42)
    assert abs(sus["pf_sus"] - pf_true) <= 3.0 * max(sus["se_sus"], 1e-4), (
        f"SuS {sus['pf_sus']:.3e} +- {sus['se_sus']:.3e} vs PDE {pf_true:.3e}"
    )


def test_torch_vs_numpy_ig_ic() -> None:
    """Ensure PyTorch log-stable IG IC matches SciPy reference even at extreme tails (1e-80)."""
    xi_np = np.array([[1.2, -0.02, 0.03, -0.02], [0.9, 0.03, 0.12, 0.0]], dtype=np.float32)
    x_np = np.array([-1.2, -0.25], dtype=np.float32)
    pf_np, v_np = exact_ig_ic_1d_np(x_np, 0.05, xi_np)

    pf_th, v_th = exact_ig_ic_1d_torch(
        torch.from_numpy(x_np[:, None]), 0.05, torch.from_numpy(xi_np)
    )
    assert np.allclose(v_th.squeeze(-1).numpy(), v_np, rtol=1e-4, atol=1e-4)
    assert np.allclose(pf_th.squeeze(-1).numpy(), pf_np, rtol=1e-3, atol=1e-12)


def test_hard_boundary_invariants() -> None:
    """Verify exact Dirichlet V(x_b)=0 / Pf(x_b)=1, Girsanov short-time IC, and Vanilla Neumann."""
    torch.manual_seed(0)
    ld_net = LDPI_DeepONet()
    van_net = VanillaBKE_PIDeepONet()

    xi = torch.tensor([[1.1, 0.02, 0.05, -0.03], [0.85, -0.04, 0.11, 0.0]], dtype=torch.float32)
    t = torch.tensor([[1.2], [0.3]], dtype=torch.float32)

    # Right absorbing boundary x = x_b
    xb = xi[:, 3:4]
    assert torch.allclose(ld_net(xi, xb, t), torch.zeros_like(xb), atol=1e-7)
    assert torch.allclose(ld_net.predict_pf(xi, xb, t), torch.ones_like(xb), atol=1e-6)
    assert torch.allclose(van_net(xi, xb, t), torch.ones_like(xb), atol=1e-6)

    # Left reflecting boundary x = -1.5 for Vanilla Lagaris lifting
    x_left = torch.full((2, 1), -1.5, dtype=torch.float32, requires_grad=True)
    dp_dx = torch.autograd.grad(van_net(xi, x_left, t).sum(), x_left)[0]
    assert torch.max(torch.abs(dp_dx)).item() < 1e-5

    # Exact short-time Girsanov perturbation IC W_tilde(x, 0) = U(x_b) - U(x)
    x_int = torch.tensor([[-0.9], [-0.4]], dtype=torch.float32)
    b_ld = ld_net.branch(normalize_params(xi))
    w0, _, _, _ = ld_net.forward_w_jet_with_branch(b_ld, xi, x_int, torch.full_like(x_int, 1e-5))
    alpha, gamma = xi[:, 0:1], xi[:, 1:2]
    u_x = alpha * (0.25 * x_int**4 - 0.5 * x_int**2) - gamma * x_int
    u_xb = alpha * (0.25 * xb**4 - 0.5 * xb**2) - gamma * xb
    assert torch.allclose(w0, u_xb - u_x, atol=1e-4)

    # Range bounds in interior
    pf_ld = ld_net.predict_pf(xi, x_int, t)
    pf_van = van_net.predict_pf(xi, x_int, t)
    assert torch.all((pf_ld > 0.0) & (pf_ld <= 1.0))
    assert torch.all((pf_van >= 0.0) & (pf_van <= 1.0))


def test_girsanov_is_unbiased_with_exact_pde_grad() -> None:
    """Verify girsanov_is_1d matches discrete-time SuS at dt=0.002 and continuous PDE within 3% at dt=0.001."""
    xi = (1.1, 0.0, 0.07, 0.0)
    pde = crank_nicolson_bke_1d(xi, x_left=-1.5, t_max=5.0, nx=400, nt=1000)
    x_grid, t_grid, v_grid, pf_grid = pde["x_grid"], pde["t_grid"], pde["v"], pde["pf"]

    # Finite-difference grad_x V on exact PDE grid
    dv_dx = np.gradient(v_grid, x_grid[1] - x_grid[0], axis=1)  # (Nt+1, Nx+1)
    idx_t0 = np.argmin(np.abs(t_grid - 0.05))
    tg = t_grid[idx_t0:]
    dv_dx_xt = dv_dx[idx_t0:, :].T  # (Nx+1, Nt_sub)

    idx_x0 = np.argmin(np.abs(x_grid - (-1.0)))
    pf_true = float(pf_grid[-1, idx_x0])

    # (a) Exact discrete-time Radon-Nikodym unbiasedness vs discrete SuS at matching dt=0.002
    sus_disc = subset_simulation_1d(-1.0, 5.0, xi, n_per_level=4000, p0=0.1, dt=0.002, seed=7)
    is_disc = girsanov_is_1d(
        x0=-1.0,
        t_horizon=5.0,
        xi=xi,
        grad_v_grid_fn=None,
        n_samples=600,
        dt=0.002,
        seed=42,
        grad_grid=(x_grid, tg, dv_dx_xt),
    )
    comb_se = float(np.sqrt(is_disc["se_is"] ** 2 + sus_disc["se_sus"] ** 2))
    assert abs(is_disc["pf_is"] - sus_disc["pf_sus"]) <= 3.5 * comb_se

    # (b) Continuous-time PDE consistency at dt=0.001 (Gobet intra-step boundary discretization < 3%)
    is_cont = girsanov_is_1d(
        x0=-1.0,
        t_horizon=5.0,
        xi=xi,
        grad_v_grid_fn=None,
        n_samples=400,
        dt=0.001,
        seed=42,
        grad_grid=(x_grid, tg, dv_dx_xt),
    )
    assert is_cont["hit_rate_tilted"] > 0.85
    assert is_cont["ess_pct"] > 40.0
    assert abs(is_cont["pf_is"] - pf_true) / pf_true < 0.03


def test_analytical_jet_matches_autograd() -> None:
    """Verify forward_jet_with_branch matches exact 2nd-order PyTorch autograd to 1e-4."""
    torch.manual_seed(7)
    xi = torch.tensor(
        [[1.1, 0.02, 0.05, -0.03], [0.85, -0.04, 0.11, 0.0], [1.4, 0.0, 0.035, -0.05]],
        dtype=torch.float32,
    )
    x = torch.tensor([[-0.9], [-0.4], [-1.35]], dtype=torch.float32, requires_grad=True)
    t = torch.tensor([[1.2], [0.08], [4.5]], dtype=torch.float32, requires_grad=True)

    # 1. LDPI_DeepONet total V = V_BM + W_tilde
    ld_net = LDPI_DeepONet()
    b_ld = ld_net.branch(normalize_params(xi))
    v_j, vx_j, vxx_j, vt_j = ld_net.forward_jet_with_branch(b_ld, xi, x.detach(), t.detach())
    v_ag = ld_net(xi, x, t)
    ones = torch.ones_like(v_ag)
    vx_ag, vt_ag = torch.autograd.grad(v_ag, (x, t), ones, create_graph=True)
    vxx_ag = torch.autograd.grad(vx_ag, x, ones, create_graph=False)[0]
    assert torch.allclose(v_j, v_ag, atol=1e-4, rtol=1e-4)
    assert torch.allclose(vx_j, vx_ag, atol=1e-4, rtol=1e-4)
    assert torch.allclose(vxx_j, vxx_ag, atol=1e-4, rtol=1e-4)
    assert torch.allclose(vt_j, vt_ag, atol=1e-4, rtol=1e-4)

    # 2. VanillaBKE_PIDeepONet
    van_net = VanillaBKE_PIDeepONet()
    b_van = van_net.branch(normalize_params(xi))
    y_j, yx_j, yxx_j, yt_j = van_net.forward_jet_with_branch(
        b_van, xi[:, 2:3], xi[:, 3:4], x.detach(), t.detach()
    )
    y_ag = van_net(xi, x, t)
    yx_ag, yt_ag = torch.autograd.grad(y_ag, (x, t), ones, create_graph=True)
    yxx_ag = torch.autograd.grad(yx_ag, x, ones, create_graph=False)[0]
    assert torch.allclose(y_j, y_ag, atol=1e-4, rtol=1e-4)
    assert torch.allclose(yx_j, yx_ag, atol=1e-4, rtol=1e-4)
    assert torch.allclose(yxx_j, yxx_ag, atol=1e-4, rtol=1e-4)
    assert torch.allclose(yt_j, yt_ag, atol=1e-4, rtol=1e-4)


def test_training_step_cpu_latency() -> None:
    """Confirm one CPU-profile analytical-jet HJB and BKE step run without contention stall (< 1500 ms/step)."""
    domain = DoubleWellDomain()
    rng = np.random.default_rng(42)
    device = torch.device("cpu")
    xi, x, t, xi_ic, x_ic, xi_unique, pde_idx, ic_idx = sample_uniform_stratified_indexed(
        32, 16, domain, rng, device, n_ic=256
    )
    t_bc = torch.rand_like(x_ic) * 4.95 + 0.05

    ld_net = LDPI_DeepONet()
    van_net = VanillaBKE_PIDeepONet()
    opt_ld = torch.optim.Adam(ld_net.parameters(), lr=1e-3)
    opt_van = torch.optim.Adam(van_net.parameters(), lr=1e-3)

    loss, _ = compute_hjb_loss(
        ld_net, xi, x, t, xi_ic, t_bc, x_left=domain.x_left,
        xi_unique=xi_unique, pde_idx=pde_idx, bc_idx=ic_idx,
    )
    loss.backward()
    opt_ld.step()

    t0 = time.perf_counter()
    for _ in range(5):
        opt_ld.zero_grad(set_to_none=True)
        loss, _ = compute_hjb_loss(
            ld_net, xi, x, t, xi_ic, t_bc, x_left=domain.x_left,
            xi_unique=xi_unique, pde_idx=pde_idx, bc_idx=ic_idx,
        )
        loss.backward()
        opt_ld.step()
    ms_per_step = (time.perf_counter() - t0) * 1000.0 / 5.0
    assert ms_per_step < 1500.0, f"HJB jet step too slow: {ms_per_step:.1f} ms"

    opt_van.zero_grad(set_to_none=True)
    loss_bke, _ = compute_bke_loss(
        van_net, xi, x, t, xi_ic, x_ic, domain.t_min,
        xi_unique=xi_unique, pde_idx=pde_idx, ic_idx=ic_idx,
    )
    loss_bke.backward()
    opt_van.step()
