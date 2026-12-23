"""Canary invariant tests for Milestone 3 (2D RUL Paris-Erdogan & Bouc-Wen Load)."""

from __future__ import annotations

import math
import time

import numpy as np
import torch

from src.losses_rul_2d import compute_bke_loss_rul_2d, compute_hjb_loss_rul_2d
from src.models_rul_2d import (
    DataDriven_ForwardDeepONetRUL2D,
    LDPI_DeepONetRUL2D,
    VanillaBKE_PIDeepONetRUL2D,
    generate_sde_trajectory_dataset,
    normalize_params_rul_2d,
)
from src.physics_rul_2d import (
    RUL2DDomain,
    crude_mc_rul_2d,
    girsanov_is_rul_2d,
    interp_rect_pf_rul_2d,
    rect_crank_nicolson_bke_rul_2d,
    rul_short_time_ic_2d_np,
    subset_simulation_rul_2d,
)
from src.sampling_rul_2d import (
    build_ic_pool_rul_2d,
    sample_ic_batch_from_pool_rul_2d,
    sample_uniform_rul_stratified_indexed,
)


def test_rect_pde_vs_cmc_and_subset_sim_rul_2d() -> None:
    """Verify rectangular RUL PDE solver against Crude MC (N=120k) and Subset Simulation."""
    domain = RUL2DDomain()
    xi = (0.11, 1.30, 0.045, 1.18)
    pde = rect_crank_nicolson_bke_rul_2d(xi, domain=domain, nx1=96, nx2=65, nt=360)
    pf_hist = pde["pf"]

    assert np.all(pf_hist >= 0.0) and np.all(pf_hist <= 1.0)
    pf_pde = float(pde["pf_nominal"][-1])
    assert 1e-3 < pf_pde < 1e-2

    cmc = crude_mc_rul_2d((0.0, 0.0), domain.t_max, xi, n_samples=120000, dt=0.005, domain=domain, seed=7)
    sus = subset_simulation_rul_2d((0.0, 0.0), domain.t_max, xi, n_per_level=4000, p0=0.1, dt=0.005, domain=domain, seed=42)

    assert abs(cmc["pf_mc"] - pf_pde) <= 3.5 * cmc["se_mc"] + 2e-4, (
        f"RUL CMC {cmc['pf_mc']:.3e} vs PDE {pf_pde:.3e}"
    )
    assert abs(sus["pf_sus"] - pf_pde) <= 3.5 * sus["se_sus"] + 2e-4, (
        f"RUL SuS {sus['pf_sus']:.3e} vs PDE {pf_pde:.3e}"
    )


def test_rul_short_time_ic_vs_pde_2d() -> None:
    """Verify 2-channel integrated-variance IG IC agrees cleanly with rectangular PDE at t = 0.25."""
    domain = RUL2DDomain()
    xi = (0.10, 1.45, 0.040, 1.20)
    pde = rect_crank_nicolson_bke_rul_2d(xi, domain=domain, nx1=96, nx2=65, nt=360)

    x1_p = np.linspace(0.65, 1.16, 12)
    x2_p = np.array([-0.8, 0.0, 0.8])
    xx1, xx2 = np.meshgrid(x1_p, x2_p, indexing="ij")
    pts = np.stack([xx1.ravel(), xx2.ravel()], axis=-1)
    tq = np.full(len(pts), domain.t_min)

    pf_pde = interp_rect_pf_rul_2d(pde, pts, tq)
    pf_ic, _ = rul_short_time_ic_2d_np(pts, domain.t_min, np.array(xi, dtype=np.float32), domain=domain)
    mask = pf_pde > 1e-4
    assert np.any(mask)
    lre_ic = float(np.mean(np.abs(np.log10(np.maximum(pf_ic[mask], 1e-12)) - np.log10(pf_pde[mask]))))
    assert lre_ic < 0.28, f"RUL short-time IG IC mismatch: LRE={lre_ic:.3f}"


def test_hard_boundary_invariants_rul_2d() -> None:
    """Verify exact Dirichlet V(L_fail, x2, t)==0 and Pf(L_fail, x2, t)==1 for both RUL models."""
    torch.manual_seed(0)
    ld_net = LDPI_DeepONetRUL2D()
    van_net = VanillaBKE_PIDeepONetRUL2D()

    xi = torch.tensor([[0.10, 1.4, 0.04, 1.20], [0.12, 1.6, 0.06, 1.12]], dtype=torch.float32)
    t = torch.tensor([[1.5], [0.4]], dtype=torch.float32)
    x_wall = torch.cat([xi[:, 3:4], torch.tensor([[0.5], [-1.1]])], dim=-1)

    assert torch.allclose(ld_net(xi, x_wall, t), torch.zeros((2, 1)), atol=1e-6)
    assert torch.allclose(ld_net.predict_pf(xi, x_wall, t), torch.ones((2, 1)), atol=1e-6)
    assert torch.allclose(van_net(xi, x_wall, t), torch.ones((2, 1)), atol=1e-6)

    x_int = torch.tensor([[0.0, 0.0], [0.5, 0.7]], dtype=torch.float32)
    pf_ld = ld_net.predict_pf(xi, x_int, t)
    pf_van = van_net.predict_pf(xi, x_int, t)
    assert torch.all((pf_ld > 0.0) & (pf_ld <= 1.0))
    assert torch.all((pf_van >= 0.0) & (pf_van <= 1.0))


def test_two_channel_jet_matches_autograd_rul_2d() -> None:
    """Verify 2-channel RUL analytical jet (vx1, vx11, vx2, vx22, vt) matches 2nd-order autograd."""
    torch.manual_seed(7)
    xi = torch.tensor(
        [[0.095, 1.4, 0.032, 1.20], [0.11, 1.6, 0.06, 1.15], [0.085, 1.3, 0.025, 1.25]],
        dtype=torch.float32,
    )
    x = torch.tensor([[0.0, 0.0], [0.4, -0.7], [0.85, 1.1]], dtype=torch.float32, requires_grad=True)
    t = torch.tensor([[1.5], [0.4], [3.8]], dtype=torch.float32, requires_grad=True)

    ld_net = LDPI_DeepONetRUL2D()
    b_ld = ld_net.branch(normalize_params_rul_2d(xi))
    v_j, vx1_j, vx11_j, vx2_j, vx22_j, vt_j = ld_net.forward_jet_with_branch(b_ld, xi, x.detach(), t.detach())
    v_ag = ld_net(xi, x, t)
    ones = torch.ones_like(v_ag)
    gx, vt_ag = torch.autograd.grad(v_ag, (x, t), ones, create_graph=True)
    vx1_ag, vx2_ag = gx[:, 0:1], gx[:, 1:2]
    vx11_ag = torch.autograd.grad(vx1_ag, x, ones, create_graph=False, retain_graph=True)[0][:, 0:1]
    vx22_ag = torch.autograd.grad(vx2_ag, x, ones, create_graph=False, retain_graph=True)[0][:, 1:2]

    assert torch.allclose(v_j, v_ag, atol=1e-4, rtol=1e-4)
    assert torch.allclose(vx1_j, vx1_ag, atol=1e-4, rtol=1e-4)
    assert torch.allclose(vx11_j, vx11_ag, atol=1e-4, rtol=1e-4)
    assert torch.allclose(vx2_j, vx2_ag, atol=1e-4, rtol=1e-4)
    assert torch.allclose(vx22_j, vx22_ag, atol=1e-4, rtol=1e-4)
    assert torch.allclose(vt_j, vt_ag, atol=1e-4, rtol=1e-4)

    van_net = VanillaBKE_PIDeepONetRUL2D()
    b_van = van_net.branch(normalize_params_rul_2d(xi))
    y_j, yx1_j, yx11_j, yx2_j, yx22_j, yt_j = van_net.forward_jet_with_branch(b_van, xi, x.detach(), t.detach())
    y_ag = van_net(xi, x, t)
    gy_x, yt_ag = torch.autograd.grad(y_ag, (x, t), ones, create_graph=True)
    yx11_ag = torch.autograd.grad(gy_x[:, 0:1], x, ones, create_graph=False, retain_graph=True)[0][:, 0:1]
    yx22_ag = torch.autograd.grad(gy_x[:, 1:2], x, ones, create_graph=False)[0][:, 1:2]

    assert torch.allclose(y_j, y_ag, atol=1e-4, rtol=1e-4)
    assert torch.allclose(yx1_j, gy_x[:, 0:1], atol=1e-4, rtol=1e-4)
    assert torch.allclose(yx11_j, yx11_ag, atol=1e-4, rtol=1e-4)
    assert torch.allclose(yx2_j, gy_x[:, 1:2], atol=1e-4, rtol=1e-4)
    assert torch.allclose(yx22_j, yx22_ag, atol=1e-4, rtol=1e-4)
    assert torch.allclose(yt_j, yt_ag, atol=1e-4, rtol=1e-4)


def test_two_channel_girsanov_is_unbiased_with_pde_grad() -> None:
    """Verify two-channel RUL Girsanov IS using PDE (dV/dx1, dV/dx2) matches Subset Simulation."""
    domain = RUL2DDomain()
    xi = (0.10, 1.45, 0.040, 1.20)
    pde = rect_crank_nicolson_bke_rul_2d(xi, domain=domain, nx1=96, nx2=65, nt=360)

    x1g, x2g, tg, v_grid = pde["x1_grid"], pde["x2_grid"], pde["t_grid"], pde["v"]
    dx1 = float(x1g[1] - x1g[0])
    dx2 = float(x2g[1] - x2g[0])

    # Include boundary V(L_fail) == 0 column so outer gradient is smooth
    v_full = np.concatenate([v_grid, np.zeros((v_grid.shape[0], 1, v_grid.shape[2]))], axis=1)
    x1_full = np.append(x1g, float(pde["l_fail"]))
    dv_dx1 = np.gradient(v_full, dx1, axis=1)
    dv_dx2 = np.gradient(v_full, dx2, axis=2)

    idx_t0 = int(np.argmin(np.abs(tg - domain.t_min)))
    tg_sub = tg[idx_t0:]
    dv1_x1x2t = np.transpose(dv_dx1[idx_t0:, :, :], (1, 2, 0))
    dv2_x1x2t = np.transpose(dv_dx2[idx_t0:, :, :], (1, 2, 0))

    sus = subset_simulation_rul_2d((0.0, 0.0), domain.t_max, xi, n_per_level=4000, p0=0.1, dt=0.005, domain=domain, seed=11)
    is_res = girsanov_is_rul_2d(
        x0=(0.0, 0.0),
        t_horizon=domain.t_max,
        xi=xi,
        grad_grid_fn=None,
        n_samples=500,
        dt=0.005,
        domain=domain,
        seed=42,
        grad_rect_grid=(x1_full, x2g, tg_sub, dv1_x1x2t, dv2_x1x2t),
    )
    comb_se = math.sqrt(is_res["se_is"] ** 2 + sus["se_sus"] ** 2)
    assert is_res["hit_rate_tilted"] > 0.75
    assert is_res["ess_pct"] > 20.0
    assert abs(is_res["pf_is"] - sus["pf_sus"]) <= 3.5 * comb_se, (
        f"2-channel RUL IS {is_res['pf_is']:.3e} +- {is_res['se_is']:.3e} vs SuS {sus['pf_sus']:.3e} +- {sus['se_sus']:.3e}"
    )


def test_data_driven_deeponet_and_cpu_step_latency_rul_2d() -> None:
    """Confirm Data-Driven forward surrogate shapes/IC and CPU RUL training step latency (< 1500 ms)."""
    domain = RUL2DDomain()
    rng = np.random.default_rng(42)
    device = torch.device("cpu")

    # Data-Driven DeepONet checks: X1_hat(0) == x1_0 & predict_pf_mc shapes
    ds = generate_sde_trajectory_dataset(64, domain, rng, n_coarse=16, sub_steps=4)
    assert ds["dw"].shape == (64, 32)
    assert ds["x1_knots"].shape == (64, 16)
    dd_net = DataDriven_ForwardDeepONetRUL2D(n_coarse=16, domain=domain)
    x0_t = torch.from_numpy(ds["x0"][:4])
    x1_at_0 = dd_net.forward_path(
        torch.from_numpy(ds["xi"][:4]), x0_t, torch.from_numpy(ds["dw"][:4]), torch.zeros((4, 1))
    )
    assert torch.allclose(x1_at_0, x0_t[:, 0:1], atol=1e-6)
    with torch.no_grad():
        # Verify vectorized _eval_mc_x1_paths matches scalar forward_path identically at t > 0
        t_mid = torch.full((8, 1), 2.0)
        dw_chk = torch.from_numpy(ds["dw"][:8])
        x1_scalar = dd_net.forward_path(
            torch.from_numpy(ds["xi"][:1]).expand(8, -1), x0_t[:1].expand(8, -1), dw_chk, t_mid
        )
        x1_vec = dd_net._eval_mc_x1_paths(
            torch.from_numpy(ds["xi"][:1]), x0_t[:1], dw_chk, torch.tensor([1.0, 2.0, 4.0])
        )[:, 1:2]
        assert torch.allclose(x1_scalar, x1_vec, atol=1e-5)
    pf_mc = dd_net.predict_pf_mc(torch.from_numpy(ds["xi"][:4]), x0_t, torch.full((4, 1), 2.0), n_mc=64)
    assert pf_mc.shape == (4, 1) and torch.all((pf_mc >= 0.0) & (pf_mc <= 1.0))

    # Latency benchmark for HJB and BKE jet steps
    ic_pool = build_ic_pool_rul_2d(domain, rng, device, n_pool_params=32, pts_per_param=16)
    xi, x, t, xi_u, pde_idx = sample_uniform_rul_stratified_indexed(32, 16, domain, rng, device)
    xi_ic, x_ic, pf_ic, v_ic, xi_ic_u, ic_idx = sample_ic_batch_from_pool_rul_2d(ic_pool, 256, rng, device)

    ld_net = LDPI_DeepONetRUL2D()
    van_net = VanillaBKE_PIDeepONetRUL2D()
    opt_ld = torch.optim.Adam(ld_net.parameters(), lr=1.5e-3)
    opt_van = torch.optim.Adam(van_net.parameters(), lr=1.5e-3)

    loss, _ = compute_hjb_loss_rul_2d(
        ld_net, xi, x, t, xi_ic, x_ic, v_ic, domain=domain,
        xi_unique=xi_u, pde_idx=pde_idx, xi_ic_unique=xi_ic_u, ic_idx=ic_idx,
    )
    loss.backward()
    opt_ld.step()

    t0 = time.perf_counter()
    for _ in range(5):
        opt_ld.zero_grad(set_to_none=True)
        loss, _ = compute_hjb_loss_rul_2d(
            ld_net, xi, x, t, xi_ic, x_ic, v_ic, domain=domain,
            xi_unique=xi_u, pde_idx=pde_idx, xi_ic_unique=xi_ic_u, ic_idx=ic_idx,
        )
        loss.backward()
        opt_ld.step()
    ms_per_step = (time.perf_counter() - t0) * 1000.0 / 5.0
    assert ms_per_step < 1500.0, f"RUL HJB jet step too slow: {ms_per_step:.1f} ms"

    opt_van.zero_grad(set_to_none=True)
    loss_b, _ = compute_bke_loss_rul_2d(
        van_net, xi, x, t, xi_ic, x_ic, pf_ic, domain=domain,
        xi_unique=xi_u, pde_idx=pde_idx, xi_ic_unique=xi_ic_u, ic_idx=ic_idx,
    )
    loss_b.backward()
    opt_van.step()
