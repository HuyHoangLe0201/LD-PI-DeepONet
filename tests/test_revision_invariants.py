"""Unit tests verifying Round-4 revision bug fixes and Fair-Parity invariants."""

from __future__ import annotations

import numpy as np
import torch

from src.frontier_baselines import train_deepokan_hjb, train_piratenet_hjb_hardbc
from src.physics import DoubleWellDomain
from src.physics_nd import (
    CoupledChainDomain,
    chain_short_time_ic_nd_np,
    chain_short_time_ic_nd_torch,
)
from src.physics_rul_2d import RUL2DDomain, rul_short_time_ic_2d_torch


def test_b3_ic_unclamped_logspace_cancellation() -> None:
    """Ensure extreme 2*vn*d0/eps_eff > 80 remains finite without log-space clamp bias."""
    dom = RUL2DDomain()
    # Force high crack drift & small eps so 2*vn*d0/eps_eff >> 60
    x = torch.tensor([[-0.9, 2.2], [-0.5, 1.5], [0.5, 0.0], [1.0, -1.0]], dtype=torch.float32)
    xi = torch.tensor(
        [
            [0.13, 1.2, 0.022, 1.28],
            [0.12, 1.3, 0.025, 1.25],
            [0.10, 1.5, 0.040, 1.15],
            [0.09, 1.6, 0.060, 1.12],
        ],
        dtype=torch.float32,
    )
    pf, v_ic = rul_short_time_ic_2d_torch(x, dom.t_min, xi, domain=dom)
    assert torch.isfinite(pf).all()
    assert torch.isfinite(v_ic).all()
    assert (pf >= 0.0).all() and (pf <= 1.0).all()
    assert (v_ic >= 0.0).all()


def test_b4_ic_unclamped_torch_numpy_parity() -> None:
    """Ensure B4 torch and numpy unclamped short-time IG ICs agree and stay finite."""
    rng = np.random.default_rng(7)
    dom = CoupledChainDomain(d=8)
    x_np = rng.normal(0.0, 0.45, size=(128, 8)).astype(np.float32)
    xi_np = np.column_stack(
        [
            rng.uniform(0.20, 0.55, 128),
            rng.uniform(0.00, 0.22, 128),
            np.exp(rng.uniform(np.log(0.052), np.log(0.14), 128)),
            rng.uniform(1.02, 1.18, 128),
        ]
    ).astype(np.float32)
    pf_t, v_t = chain_short_time_ic_nd_torch(torch.from_numpy(x_np), dom.t_min, torch.from_numpy(xi_np), domain=dom)
    pf_n, v_n = chain_short_time_ic_nd_np(x_np, dom.t_min, xi_np, domain=dom)
    assert torch.isfinite(pf_t).all() and torch.isfinite(v_t).all()
    assert np.isfinite(pf_n).all() and np.isfinite(v_n).all()
    assert np.all((pf_n >= 0.0) & (pf_n <= 1.0))
    assert np.all(v_n >= 0.0)
    assert np.max(np.abs(v_t.squeeze(-1).numpy() - v_n)) < 1e-2


def test_train_deepokan_hjb_smoke_both_modes() -> None:
    """Regression test: train_deepokan_hjb must accept fair_parity without NameError."""
    device = torch.device("cpu")
    dom1 = DoubleWellDomain()
    m1_legacy, out1_legacy = train_deepokan_hjb("b1", dom1, 2, 32, 4, 1e-3, 11, device, fair_parity=False)
    m1_fp, out1_fp = train_deepokan_hjb("b1", dom1, 2, 32, 4, 1e-3, 11, device, fair_parity=True)
    assert out1_legacy["train_time_s"] > 0.0 and out1_fp["train_time_s"] > 0.0
    assert np.isfinite(out1_legacy["history"][-1]["loss_total"])
    assert np.isfinite(out1_fp["history"][-1]["loss_total"])

    dom4 = CoupledChainDomain(d=8)
    m4_fp, out4_fp = train_deepokan_hjb("b4", dom4, 2, 32, 4, 1e-3, 13, device, fair_parity=True)
    assert out4_fp["train_time_s"] > 0.0
    assert np.isfinite(out4_fp["history"][-1]["loss_total"])
    assert m1_legacy is not None and m1_fp is not None and m4_fp is not None


def test_train_piratenet_hjb_hardbc_fair_parity_smoke() -> None:
    """Verify Fair-Parity PirateNet-HJB runs cleanly on B1 (loss_ic=0) and B3 (raw v_ic)."""
    device = torch.device("cpu")
    dom1 = DoubleWellDomain()
    _, out1 = train_piratenet_hjb_hardbc("b1", dom1, 2, 32, 4, 1.5e-3, 21, device, fair_parity=True)
    assert np.isfinite(out1["history"][-1]["loss_total"])

    dom3 = RUL2DDomain()
    _, out3 = train_piratenet_hjb_hardbc("b3", dom3, 2, 32, 4, 1.5e-3, 23, device, fair_parity=True)
    assert np.isfinite(out3["history"][-1]["loss_total"])


def test_b1_multihead_clamped_sheet_jet_autograd_parity() -> None:
    """Verify B1 multi-head clamped-sheet analytical jet matches autograd and unclamped Prop 1 holds."""
    from src.models import LDPI_DeepONet, normalize_params, v_bm_jet
    from src.physics import drift_torch

    torch.manual_seed(0)
    net = LDPI_DeepONet(
        n_heads=4,
        use_gated_mlp=True,
        branch_hidden_dims=[32, 32],
        trunk_hidden_dims=[32, 32],
        latent_dim_r=16,
    ).double()
    net.eval()
    xi = torch.tensor([[1.0, 1.0, 0.08, 1.0]], dtype=torch.float64)
    x = torch.tensor([[-0.2]], dtype=torch.float64, requires_grad=True)
    t = torch.tensor([[0.6]], dtype=torch.float64, requires_grad=True)

    # Force sheet 0 strongly negative while sheets 1..3 stay strictly positive
    with torch.no_grad():
        net.branch.linears[-1].bias.zero_()
        # Set bias_m (indices after w_read) so sheet 0 << 0 and sheets 1..3 > 0
        m_bias_start = net.latent_dim_r
        net.branch.linears[-1].bias[m_bias_start] = -25.0
        for h in range(1, 4):
            net.branch.linears[-1].bias[m_bias_start + h] = 3.0

    b_out = net.branch(normalize_params(xi))
    v_hat, vx_hat, vxx_hat, vt_hat = net.forward_jet_with_branch(b_out, xi, x, t)
    v_raw_m = net.forward_multihead_w_jet_with_branch(b_out, xi, x, t, clamp_sheets=False)[4] + v_bm_jet(
        x, t, xi[:, 2:3], xi[:, 3:4]
    )[0]
    assert (v_raw_m[0, 0] < 0.0) and (v_raw_m[0, 1:] > 0.0).all()

    vx_ag = torch.autograd.grad(v_hat.sum(), x, create_graph=True)[0]
    vxx_ag = torch.autograd.grad(vx_ag.sum(), x, retain_graph=True)[0]
    vt_ag = torch.autograd.grad(v_hat.sum(), t, retain_graph=True)[0]
    assert torch.allclose(vx_hat, vx_ag, atol=1e-6, rtol=1e-6)
    assert torch.allclose(vxx_hat, vxx_ag, atol=1e-5, rtol=1e-5)
    assert torch.allclose(vt_hat, vt_ag, atol=1e-6, rtol=1e-6)

    # Check Prop 1 Boltzmann superposition identity on unclamped sheets (clamp_sheets=False)
    # Using exact analytical v_bm_jet derivatives for V_BM (which satisfies -vt_bm + 0.5*eps*vxx_bm - 0.5*vx_bm^2 == 0)
    # plus autograd on the mixture gauge w_u = v_u - v_bm.
    v_u, vx_u, vt_u, gamma, w_m, wx_m, wxx_m, wt_m, v_bm = net.forward_multihead_w_jet_with_branch(
        b_out, xi, x, t, clamp_sheets=False
    )
    _, vx_bm, vxx_bm, vt_bm = v_bm_jet(x, t, xi[:, 2:3], xi[:, 3:4])
    eps = xi[:, 2:3]
    f_val = drift_torch(x, xi)
    res_m = -wt_m + f_val * wx_m + vx_bm * (f_val - wx_m) + 0.5 * eps * wxx_m - 0.5 * (wx_m * wx_m)
    res_mix = torch.sum(gamma * res_m, dim=-1, keepdim=True)
    w_u = v_u - v_bm
    wx_u_ag = torch.autograd.grad(w_u.sum(), x, create_graph=True)[0]
    wxx_u_ag = torch.autograd.grad(wx_u_ag.sum(), x, retain_graph=True)[0]
    wt_u_ag = torch.autograd.grad(w_u.sum(), t, retain_graph=True)[0]
    vx_tot = vx_bm + wx_u_ag
    vxx_tot = vxx_bm + wxx_u_ag
    vt_tot = vt_bm + wt_u_ag
    res_ag = -vt_tot + f_val * vx_tot + 0.5 * eps * vxx_tot - 0.5 * (vx_tot * vx_tot)
    assert torch.allclose(res_mix, res_ag, atol=1e-6, rtol=1e-6)


def test_vargrad_soc_gradient_exactness() -> None:
    """Verify Nüsken-Richter VarGrad keeps stoch_int differentiable and groups share identical x0."""
    import inspect
    from src.models_nd import SingleQuery_VarGradSOC_ND
    from src.strong_baselines import train_amortized_vargrad_soc_nd

    src_sq = inspect.getsource(SingleQuery_VarGradSOC_ND.train_single_query)
    src_am = inspect.getsource(train_amortized_vargrad_soc_nd)
    assert "stoch_int.detach()" not in src_sq
    assert "stoch_int.detach()" not in src_am
    assert "v_det = u.detach()" in src_sq and "v_det = u.detach()" in src_am
    assert "x0_group[p_idx]" in src_am

    dom = CoupledChainDomain(d=4)
    sq = SingleQuery_VarGradSOC_ND(dom, hidden_dims=[16, 16])
    hr = sq.train_single_query([0.35, 0.0, 0.08, 1.08], n_iters=2, batch_paths=8, n_steps=6, seed=5)
    assert 0.0 <= hr <= 1.0

    am, meta = train_amortized_vargrad_soc_nd(
        dom, n_iters=2, batch_params=4, paths_per_param=4, n_steps=6, seed=5, hidden_dims=[16, 16]
    )
    assert meta["n_iters"] == 2 and meta["paths_per_param"] == 4
    assert am is not None

    # Numerical check: Nüsken-Richter VarGrad yields nonzero gradient through stochastic integral term
    u_var = torch.tensor([[0.2, -0.1], [0.2, -0.1], [0.2, -0.1], [0.2, -0.1]], requires_grad=True)
    v_det = u_var.detach()
    eta = torch.tensor([[1.0, 0.0], [-1.0, 0.2], [0.5, -0.7], [-0.4, 0.6]])
    psi = torch.tensor([3.0, 0.0, 2.0, 0.5])
    dt = 0.05
    log_rn = (torch.sum(u_var * v_det, dim=-1) - 0.5 * torch.sum(u_var * u_var, dim=-1)) * dt + torch.sum(u_var * eta, dim=-1) * (dt ** 0.5)
    loss_vg = torch.var(log_rn + psi, unbiased=False)
    loss_vg.backward()
    assert u_var.grad is not None and torch.norm(u_var.grad).item() > 1e-4


def test_b4_fair_parity_inv_sc_uses_residual_proxy() -> None:
    """Verify B4 Fair-Parity baselines no longer suppress tail loss via act_ratio inside inv_sc."""
    import inspect
    from src.frontier_baselines import (
        train_deepokan_hjb,
        train_piratenet_hjb_hardbc,
        train_score_logpde_hardbc,
    )

    for fn in (train_piratenet_hjb_hardbc, train_score_logpde_hardbc, train_deepokan_hjb):
        src = inspect.getsource(fn)
        assert "0.05 * act_ratio * act_ratio" not in src
        assert "0.05 * r_adv * r_adv" in src
        assert "_last_b4_det" in src
