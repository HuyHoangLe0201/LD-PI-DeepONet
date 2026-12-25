"""Stage 1 Revision Script C: Channel-Resolved Ansatz (LD-PI-DeepONet-CR) on:
  (A) Original B4 & True Bistable Multi-Saddle Two-Sided Slab (d=8, beta=2.65, verified 3+ equilibria)
  (B) Non-Reducible Two-Channel Benchmark B5 (d in {8, 20}, no 1-D/2-D closure)

Outputs:
  - results/rev_b5_multichannel.json
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.linalg import solve_banded
from scipy.special import logsumexp

from src.channel_resolved import (
    ChannelResolvedB5Operator,
    ChannelResolvedSlabOperator,
    _corner_partition_and_dist,
    _slab_partition_and_dist,
    channel_residual_tilde,
    combine_channel_residuals,
)
from src.models_nd import LDPI_DeepONetND, normalize_params_nd
from src.physics_b5_multichannel import (
    B5MultiChannelDomain,
    b5_drift_np,
    b5_drift_torch,
    b5_sigma_np,
    b5_stiffness_np,
    girsanov_is_b5,
    normalize_params_b5,
    sample_parameters_b5,
    subset_simulation_b5,
)
from src.physics_nd import (
    CoupledChainDomain,
    build_sigma_nd_np,
    build_sigma_nd_torch,
    chain_short_time_ic_nd_torch,
    drift_nd_torch,
    girsanov_is_nd,
    sample_parameters_nd,
)
from src.reduced_b4 import neutral_tight_is_b4, solve_reduced_1d_b4
from src.utils import set_seed


def _find_slab_equilibria(dom: CoupledChainDomain, delta: float, d: int = 8) -> list[float]:
    """Find on-axis equilibria of the B4 collective drift f_s(s; delta)."""
    ss = np.linspace(-1.6, 1.6, 3201)
    s2 = ss * ss
    inv_sqd = 1.0 / math.sqrt(d)
    x_coord = ss * inv_sqd
    fs = (
        -dom.alpha * ss
        + dom.beta * ss * s2 / (1.0 + s2 * s2)
        + delta * s2 / (1.0 + s2)
        - dom.eta_nl * math.sqrt(d) * (x_coord ** 3) / (1.0 + x_coord ** 2)
    )
    roots: list[float] = []
    for i in range(len(ss) - 1):
        if fs[i] * fs[i + 1] <= 0.0:
            r = float(0.5 * (ss[i] + ss[i + 1]))
            if abs(r) < 1e-3:
                r = 0.0
            if not roots or abs(r - roots[-1]) >= 1e-2:
                roots.append(round(r, 4))
    return roots


def _b4_channel_split_neutral_is(
    x0: np.ndarray,
    t_h: float,
    xi: tuple[float, float, float, float] | np.ndarray,
    dom: CoupledChainDomain,
    n_samples: int = 16000,
    dt: float = 0.005,
    seed: int = 42,
) -> dict[str, Any]:
    """Model-neutral full-d Gobet-shifted IS returning (P_f, SE, ESS, pos_exit_frac) on any B4 domain."""
    p1 = solve_reduced_1d_b4(xi, d=dom.d, domain=dom, ns=360, nt=800)
    return neutral_tight_is_b4(
        x0, t_h, xi, d=dom.d, n_samples=n_samples, dt=dt, domain=dom, seed=seed, pde_1d=p1
    )


def _train_cr_slab(
    dom: CoupledChainDomain,
    seed: int = 42,
    epochs: int = 1000,
    warmup_epochs: int = 400,
    resample_interval: int = 150,
    batch_xi: int = 24,
    batch_pts: int = 384,
    device: torch.device = torch.device("cpu"),
) -> tuple[ChannelResolvedSlabOperator, float]:
    """Train Z_2-equivariant Channel-Resolved LD-PI-DeepONet-CR with horizon/active weighting and 2-phase corridor sampling."""
    torch.set_num_threads(4)
    set_seed(seed)
    rng = np.random.default_rng(seed + 77)
    model = ChannelResolvedSlabOperator(dom, latent_dim_r=64, pirate_rff_sigma=0.50, pirate_n_lin=44).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1.5e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=8e-5)
    sig_t = build_sigma_nd_torch(dom.d, dom.rho_corr, device=device)
    d_sig = sig_t @ sig_t.T
    u1_t = torch.full((1, dom.d), 1.0 / math.sqrt(dom.d), device=device, dtype=torch.float32)

    corridor_buf: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None

    def _harvest_corridor() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        model.eval()
        n_p = 32
        trajs_per = 6
        n_st = 40
        dt_c = (dom.t_max - dom.t_min) / n_st
        xi_c = torch.from_numpy(sample_parameters_nd(n_p, dom, rng, canonical_prob=0.15)).to(device)
        xi_rep = xi_c.repeat_interleave(trajs_per, dim=0)
        n_tot = xi_rep.shape[0]
        eps_c = xi_rep[:, 2:3]
        b_c = xi_rep[:, 3:4]
        x_cur = torch.zeros(n_tot, dom.d, device=device)
        xs_keep, ts_keep, xis_keep = [], [], []
        for k in range(n_st):
            t_rem = max(dom.t_min, dom.t_max - k * dt_c)
            t_cur = torch.full((n_tot, 1), t_rem, device=device)
            x_req = x_cur.detach().requires_grad_(True)
            v_h, _, _, _ = model.forward_channels(xi_rep, x_req, t_cur)
            gx = torch.autograd.grad(v_h.sum(), x_req)[0].detach()
            with torch.no_grad():
                u_ctrl = torch.clamp(-(gx @ sig_t) / torch.sqrt(eps_c), -8.0, 8.0)
                f_c = drift_nd_torch(x_cur, xi_rep, dom)
                eta = torch.randn(n_tot, dom.d, device=device)
                x_next = x_cur + (f_c + torch.sqrt(eps_c) * (u_ctrl @ sig_t.T)) * dt_c + torch.sqrt(eps_c * dt_c) * (eta @ sig_t.T)
                s_next = torch.sum(x_next * u1_t, dim=-1, keepdim=True)
                alive = (torch.abs(s_next) < 0.97 * b_c).squeeze(-1)
                if k % 2 == 0 and bool(alive.any().item()):
                    idx_a = torch.nonzero(alive, as_tuple=False).squeeze(-1)
                    xs_keep.append(x_next[idx_a].detach())
                    ts_keep.append(t_cur[idx_a].detach())
                    xis_keep.append(xi_rep[idx_a].detach())
                # Respawn exited paths at origin to keep corridor dense
                if bool((~alive).any().item()):
                    x_next[~alive] = 0.0
                x_cur = x_next
        model.train()
        if not xs_keep:
            return xi_rep, torch.zeros(n_tot, dom.d, device=device), torch.full((n_tot, 1), 0.5 * (dom.t_min + dom.t_max), device=device)
        return torch.cat(xis_keep, dim=0), torch.cat(xs_keep, dim=0), torch.cat(ts_keep, dim=0)

    t0 = time.perf_counter()
    for ep in range(epochs):
        if ep >= warmup_epochs and (ep == warmup_epochs or (ep - warmup_epochs) % resample_interval == 0):
            corridor_buf = _harvest_corridor()

        model.train()
        if corridor_buf is not None and ep >= warmup_epochs and corridor_buf[0].shape[0] >= batch_pts:
            n_unif = int(0.35 * batch_pts)
            n_orig = int(0.25 * batch_pts)
            n_corr = batch_pts - n_unif - n_orig
            n_uo = n_unif + n_orig
            xi_uo = torch.from_numpy(sample_parameters_nd(batch_xi, dom, rng, canonical_prob=0.15)).to(device)
            reps = max(1, (n_uo + batch_xi - 1) // batch_xi)
            xi_uo = xi_uo.repeat_interleave(reps, dim=0)[:n_uo]
            b_uo = xi_uo[:, 3:4]
            eps_uo = xi_uo[:, 2:3]
            s_u = (torch.rand(n_unif, 1, device=device) * 2.0 - 1.0) * (0.98 * b_uo[:n_unif])
            s_o = (torch.rand(n_orig, 1, device=device) * 2.0 - 1.0) * (0.25 * b_uo[n_unif:])
            s_uo = torch.cat([s_u, s_o], dim=0)
            zp_uo = torch.randn(n_uo, dom.d, device=device) * (0.18 * torch.sqrt(eps_uo / 0.06))
            zp_uo = zp_uo - torch.sum(zp_uo * u1_t, dim=-1, keepdim=True) * u1_t
            x_uo = s_uo * u1_t + zp_uo
            u_t = torch.rand(n_uo, 1, device=device)
            t_uo = dom.t_min + (dom.t_max - dom.t_min) * (u_t ** 1.3)

            c_idx = torch.randint(0, corridor_buf[0].shape[0], (n_corr,), device=device)
            xi_b = torch.cat([xi_uo, corridor_buf[0][c_idx]], dim=0)
            x = torch.cat([x_uo, corridor_buf[1][c_idx]], dim=0).detach().requires_grad_(True)
            t = torch.cat([t_uo, corridor_buf[2][c_idx]], dim=0).detach().requires_grad_(True)
        else:
            xi_np = sample_parameters_nd(batch_xi, dom, rng, canonical_prob=0.15)
            xi_t = torch.from_numpy(xi_np).to(device)
            reps = batch_pts // batch_xi
            xi_b = xi_t.repeat_interleave(reps, dim=0)
            n_b = xi_b.shape[0]
            eps_tmp = xi_b[:, 2:3]
            b_tmp = xi_b[:, 3:4]
            n_orig = int(0.30 * n_b)
            n_unif = n_b - n_orig
            s_u = (torch.rand(n_unif, 1, device=device) * 2.0 - 1.0) * (0.98 * b_tmp[:n_unif])
            s_o = (torch.rand(n_orig, 1, device=device) * 2.0 - 1.0) * (0.25 * b_tmp[n_unif:])
            s_samp = torch.cat([s_u, s_o], dim=0)
            z_perp = torch.randn(n_b, dom.d, device=device) * (0.18 * torch.sqrt(eps_tmp / 0.06))
            z_perp = z_perp - (torch.sum(z_perp * u1_t, dim=-1, keepdim=True)) * u1_t
            x = (s_samp * u1_t + z_perp).detach().requires_grad_(True)
            u_t = torch.rand(n_b, 1, device=device)
            t = (dom.t_min + (dom.t_max - dom.t_min) * (u_t ** 1.3)).detach().requires_grad_(True)

        n_b = xi_b.shape[0]
        eps = torch.clamp(xi_b[:, 2:3], min=1e-4)
        b_th = xi_b[:, 3:4]

        # Pure decoupled singularity-free per-channel PDE residual R_tilde_+[W_+] == 0 (verified by task-23035!)
        # Avoids w_t/w_act early-time truncation and composite W_+ = W_- = 0 false cancellation.
        s_cur = torch.sum(x.detach() * u1_t, dim=-1, keepdim=True)
        _, chi_list, g_chi_s, lap_chi = _slab_partition_and_dist(s_cur, b_th, dom.d)
        f_dr = drift_nd_torch(x.detach(), xi_b, dom)

        wp, wpt, wpx, trp = model.forward_jet_w_plus(xi_b, x.detach(), t.detach(), trace_mode="exact")
        rp = channel_residual_tilde(eps, chi_list[0], g_chi_s[0] * u1_t, lap_chi[0], f_dr, d_sig, wpt, wpx, trp)
        sc_p = 1.0 + 0.03 * (wp.detach() / eps)
        rp_n = rp / (eps * sc_p)
        hp = torch.rsqrt(1.0 + 0.05 * (rp_n.detach() ** 2))
        loss_pde = torch.mean(hp * (rp_n ** 2))
        loss_ch = torch.tensor(0.0, device=device)

        # Full-interior path-averaged IG-IC at t_min (uniform relative weight keeps x=0 & far tail anchored!)
        n_ic = n_b
        xi_ic = torch.from_numpy(sample_parameters_nd(batch_xi, dom, rng, canonical_prob=0.15)).to(device)
        reps_ic = max(1, (n_ic + batch_xi - 1) // batch_xi)
        xi_ic = xi_ic.repeat_interleave(reps_ic, dim=0)[:n_ic]
        eps_ic = torch.clamp(xi_ic[:, 2:3], min=1e-4)
        b_ic = xi_ic[:, 3:4]
        s_ic = (torch.rand(n_ic, 1, device=device) * 2.0 - 1.0) * (0.98 * b_ic)
        zp_ic = torch.randn(n_ic, dom.d, device=device) * (0.16 * torch.sqrt(eps_ic / 0.06))
        zp_ic = zp_ic - (torch.sum(zp_ic * u1_t, dim=-1, keepdim=True)) * u1_t
        x_ic = s_ic * u1_t + zp_ic
        t_ic = torch.full((n_ic, 1), dom.t_min, device=device)
        d_pos_ic = torch.clamp(b_ic - s_ic, min=0.0)
        # 3-point Simpson path-averaged normal drift along s -> +b_th (fixes S1)
        f0 = torch.sum(drift_nd_torch(x_ic, xi_ic, dom) * u1_t, dim=-1, keepdim=True)
        fm = torch.sum(drift_nd_torch(x_ic + 0.5 * d_pos_ic * u1_t, xi_ic, dom) * u1_t, dim=-1, keepdim=True)
        fe = torch.sum(drift_nd_torch(x_ic + d_pos_ic * u1_t, xi_ic, dom) * u1_t, dim=-1, keepdim=True)
        vn_avg = (f0 + 4.0 * fm + fe) / 6.0
        den_ic = torch.sqrt(eps_ic * dom.t_min)
        lp1 = torch.special.log_ndtr((-d_pos_ic + vn_avg * dom.t_min) / den_ic)
        lp2 = torch.clamp(2.0 * d_pos_ic * vn_avg / eps_ic, max=80.0) + torch.special.log_ndtr((-d_pos_ic - vn_avg * dom.t_min) / den_ic)
        w_p_ic_tgt = torch.clamp(-eps_ic * torch.clamp(torch.logaddexp(lp1, lp2), max=0.0), min=0.0)
        chi_p_ic = torch.clamp((b_ic + s_ic) / (2.0 * b_ic), min=0.05, max=1.0)
        w_p_ic_adj = torch.clamp(w_p_ic_tgt + eps_ic * torch.log(chi_p_ic), min=0.0)
        wp_ic_pred = model._eval_w_plus(xi_ic, x_ic, t_ic)
        loss_ic = 15.0 * torch.mean(((wp_ic_pred - w_p_ic_adj) / (0.15 + w_p_ic_adj)) ** 2)

        loss = loss_pde + loss_ch + loss_ic
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()
        if (ep + 1) % 200 == 0 or ep == 0:
            print(f"    [CR slab ep {ep+1}/{epochs}] loss={float(loss.item()):.4f} pde={float(loss_pde.item()):.4f} ch={float(loss_ch.item()):.4f} ic={float(loss_ic.item()):.4f} ({time.perf_counter()-t0:.1f}s)")

    model.eval()
    return model, float(time.perf_counter() - t0)


def _solve_b5_meanfield_2d(
    xi: tuple[float, float, float, float] | np.ndarray,
    dom: B5MultiChannelDomain,
    ns: int = 84,
    nt: int = 400,
) -> dict[str, np.ndarray]:
    """Fast 2-D mean-field (s1, s2) ADI solver replacing heterogeneous a_i with group mean a_bar.

    Serves two roles:
      (1) Reduced-coordinate baseline quantifying B5's irreducible microscopic coupling error.
      (2) 100% network-independent neutral Girsanov IS proposal in full R^d.
    """
    kappa, delta, eps, b_th = map(float, xi)
    half = dom.d // 2
    a_bar = 0.5 * (dom.a_min + dom.a_max)
    s_min = -1.6
    s1 = np.linspace(s_min, b_th, ns + 1, dtype=np.float64)[:-1]
    s2 = np.linspace(s_min, b_th, ns + 1, dtype=np.float64)[:-1]
    ds = (b_th - s_min) / ns
    ss1, ss2 = np.meshgrid(s1, s2, indexing="ij")
    s1_2, s2_2 = ss1 * ss1, ss2 * ss2
    denom = 1.0 + s1_2 + s2_2

    # Projected mean-field drifts (neglecting within-group variance of x_i^3 / (1 + x_i^2))
    g_mean1 = ss1 / math.sqrt(half)
    g_mean2 = ss2 / math.sqrt(half)
    f1 = (
        -a_bar * ss1
        + dom.beta_ch * ss1 * s1_2 / (1.0 + s1_2 * s1_2)
        + delta * (0.45 + 0.55 * s1_2 / (1.0 + s1_2))
        - dom.lam_inh * s2_2 * ss1 / denom
        - dom.eta_nl * a_bar * math.sqrt(half) * (g_mean1 ** 3) / (1.0 + g_mean1 ** 2)
    )
    f2 = (
        -a_bar * ss2
        + dom.beta_ch * ss2 * s2_2 / (1.0 + s2_2 * s2_2)
        - delta * (0.45 + 0.55 * s2_2 / (1.0 + s2_2))
        - dom.lam_inh * s1_2 * ss2 / denom
        - dom.eta_nl * a_bar * math.sqrt(half) * (g_mean2 ** 3) / (1.0 + g_mean2 ** 2)
    )
    diff = 0.5 * eps
    # Scharfetter-Gummel weights along each axis for guaranteed positivity
    def _sg(b: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        pe = b * ds / (2.0 * max(diff, 1e-15))
        ape = np.abs(pe)
        rho = np.where(ape < 1e-3, 1.0 + pe * pe / 3.0, pe / np.tanh(np.where(ape < 1e-3, 1.0, pe)))
        de = diff * rho
        wp = de / (ds * ds) + b / (2.0 * ds)
        wm = de / (ds * ds) - b / (2.0 * ds)
        return wp, wm, -(wp + wm)

    w1p, w1m, w10 = _sg(f1)
    w2p, w2m, w20 = _sg(f2)
    # Reflecting at s_min (i=0 or j=0), absorbing P=1 at b_th (i=ns or j=ns)
    w1p_e = w1p.copy(); w1p_e[0, :] += w1m[0, :]
    w2p_e = w2p.copy(); w2p_e[:, 0] += w2m[:, 0]
    bc1 = w1p[-1, :].copy()
    bc2 = w2p[:, -1].copy()

    dt = dom.t_max / nt
    hd = 0.5 * dt
    t_grid = np.linspace(0.0, dom.t_max, nt + 1, dtype=np.float64)

    def _solve_tridiag_rows(ap: np.ndarray, a0: np.ndarray, am: np.ndarray, rhs: np.ndarray) -> np.ndarray:
        """Solve (I - hd L) x = rhs along axis 0 for matrix of shape (ns, ns)."""
        n = ap.shape[0]
        # Vectorized Thomas (small ns=84 -> super fast!)
        sup = -hd * ap[:-1, :]
        diag = 1.0 - hd * a0
        sub = -hd * am[1:, :]
        cs = np.empty((n - 1, n), dtype=np.float64)
        invd = np.empty((n, n), dtype=np.float64)
        invd[0] = 1.0 / diag[0]
        cs[0] = sup[0] * invd[0]
        for i in range(1, n - 1):
            invd[i] = 1.0 / (diag[i] - sub[i - 1] * cs[i - 1])
            cs[i] = sup[i] * invd[i]
        invd[n - 1] = 1.0 / (diag[n - 1] - sub[n - 2] * cs[n - 2])
        y = np.empty_like(rhs)
        y[0] = rhs[0] * invd[0]
        for i in range(1, n):
            y[i] = (rhs[i] - sub[i - 1] * y[i - 1]) * invd[i]
        x = np.empty_like(rhs)
        x[n - 1] = y[n - 1]
        for i in range(n - 2, -1, -1):
            x[i] = y[i] - cs[i] * x[i + 1]
        return x

    def _app1(u: np.ndarray) -> np.ndarray:
        r = w10 * u
        r[0] += w1p_e[0] * u[1]
        r[1:] += w1m[1:] * u[:-1]
        r[1:-1] += w1p[1:-1] * u[2:]
        r[-1] += bc1
        return r

    def _app2(u: np.ndarray) -> np.ndarray:
        r = w20 * u
        r[:, 0] += w2p_e[:, 0] * u[:, 1]
        r[:, 1:] += w2m[:, 1:] * u[:, :-1]
        r[:, 1:-1] += w2p[:, 1:-1] * u[:, 2:]
        r[:, -1] += bc2
        return r

    # Pre-factor axis 1 & 2 once for Peaceman-Rachford
    def _factor(ap: np.ndarray, a0: np.ndarray, am: np.ndarray):
        n = ap.shape[0]
        sup, diag, sub = -hd * ap[:-1, :], 1.0 - hd * a0, -hd * am[1:, :]
        cs = np.empty((n - 1, n), dtype=np.float64)
        invd = np.empty((n, n), dtype=np.float64)
        invd[0] = 1.0 / diag[0]
        cs[0] = sup[0] * invd[0]
        for i in range(1, n - 1):
            invd[i] = 1.0 / (diag[i] - sub[i - 1] * cs[i - 1])
            cs[i] = sup[i] * invd[i]
        invd[n - 1] = 1.0 / (diag[n - 1] - sub[n - 2] * cs[n - 2])
        return sub, cs, invd

    def _apply_fac(fac, rhs: np.ndarray) -> np.ndarray:
        sub, cs, invd = fac
        n = rhs.shape[0]
        y = np.empty_like(rhs)
        y[0] = rhs[0] * invd[0]
        for i in range(1, n):
            y[i] = (rhs[i] - sub[i - 1] * y[i - 1]) * invd[i]
        x = np.empty_like(rhs)
        x[n - 1] = y[n - 1]
        for i in range(n - 2, -1, -1):
            x[i] = y[i] - cs[i] * x[i + 1]
        return x

    fac1 = _factor(w1p_e, w10, w1m)
    fac2 = _factor(w2p_e.T, w20.T, w2m.T)

    # Save every 8th step for compact potential/gradient lookup
    stride = max(1, nt // 50)
    save_idx = list(range(0, nt + 1, stride))
    if save_idx[-1] != nt:
        save_idx.append(nt)
    save_set = {s: k for k, s in enumerate(save_idx)}
    pf_hist = np.zeros((len(save_idx), ns, ns), dtype=np.float64)
    u = np.zeros((ns, ns), dtype=np.float64)

    for step in range(nt):
        r1 = u + hd * _app2(u)
        r1[-1] += hd * bc1
        uh = _apply_fac(fac1, r1)
        r2 = uh + hd * _app1(uh)
        r2[:, -1] += hd * bc2
        u = np.clip(_apply_fac(fac2, r2.T).T, 0.0, 1.0)
        if (step + 1) in save_set:
            pf_hist[save_set[step + 1]] = u

    s_ext = np.append(s1, b_th)
    v_hist = -eps * np.log(np.maximum(pf_hist, 1e-300))
    # Pad V=0 at absorbing boundaries s1=b_th and s2=b_th
    v_ext = np.zeros((len(save_idx), ns + 1, ns + 1), dtype=np.float64)
    v_ext[:, :ns, :ns] = v_hist
    dv_ds1 = np.gradient(v_ext, s_ext, axis=1)
    dv_ds2 = np.gradient(v_ext, s_ext, axis=2)
    i0 = int(np.argmin(np.abs(s1 - 0.0)))
    return {
        "s_ext": s_ext, "t_grid": t_grid[save_idx], "pf_hist": pf_hist,
        "pf_origin": float(pf_hist[-1, i0, i0]),
        "dv_ds1": dv_ds1, "dv_ds2": dv_ds2, "b_th": np.float64(b_th), "a_bar": np.float64(a_bar),
    }


def _neutral_is_b5(
    x0: np.ndarray, t_h: float, xi: tuple[float, float, float, float], dom: B5MultiChannelDomain,
    pde2d: dict[str, np.ndarray] | None = None, n_samples: int = 12000, dt: float = 0.008, seed: int = 42,
) -> dict[str, Any]:
    """Network-independent full-d Girsanov IS on B5 using 2-D mean-field PDE control."""
    if pde2d is None:
        pde2d = _solve_b5_meanfield_2d(xi, dom, ns=80, nt=360)
    s_ext = pde2d["s_ext"]
    t_g = pde2d["t_grid"]
    g1_arr = pde2d["dv_ds1"]
    g2_arr = pde2d["dv_ds2"]
    ds = float(s_ext[1] - s_ext[0])
    dt_g = float(t_g[1] - t_g[0])
    ns_e = len(s_ext)
    nt_e = len(t_g)
    half = dom.d // 2
    inv_sqh = 1.0 / math.sqrt(half)

    def grad_v_fn(xa: np.ndarray, t_rem: float) -> np.ndarray:
        s1 = np.clip(np.sum(xa[:, :half], axis=1) * inv_sqh, s_ext[0], s_ext[-1] - 1e-9)
        s2 = np.clip(np.sum(xa[:, half:], axis=1) * inv_sqh, s_ext[0], s_ext[-1] - 1e-9)
        f1 = (s1 - s_ext[0]) / ds; i1 = f1.astype(np.int64); w1 = f1 - i1
        f2 = (s2 - s_ext[0]) / ds; i2 = f2.astype(np.int64); w2 = f2 - i2
        ft = np.clip((t_rem - t_g[0]) / dt_g, 0.0, nt_e - 1.000001); it = int(ft); wt = ft - it
        def _bi(arr, ti):
            v0 = (1.0 - w2) * arr[ti, i1, i2] + w2 * arr[ti, i1, i2 + 1]
            v1 = (1.0 - w2) * arr[ti, i1 + 1, i2] + w2 * arr[ti, i1 + 1, i2 + 1]
            return (1.0 - w1) * v0 + w1 * v1
        dvs1 = (1.0 - wt) * _bi(g1_arr, it) + wt * _bi(g1_arr, it + 1)
        dvs2 = (1.0 - wt) * _bi(g2_arr, it) + wt * _bi(g2_arr, it + 1)
        gv = np.empty_like(xa)
        gv[:, :half] = (dvs1 * inv_sqh)[:, None]
        gv[:, half:] = (dvs2 * inv_sqh)[:, None]
        return gv

    return girsanov_is_b5(x0, t_h, xi, grad_v_fn, n_samples=n_samples, dt=dt, domain=dom, seed=seed, continuity_correction=True)


class _GlobalB5Operator(nn.Module):
    """Global M-sheet LSE baseline on B5 with shared psi_dD = d1*d2/(d1+d2) vanishing on both faces."""

    def __init__(self, dom: B5MultiChannelDomain, n_heads: int = 4, latent_dim_r: int = 64) -> None:
        super().__init__()
        from src.models import build_branch_and_trunk
        self.dom = dom
        self.d = dom.d
        self.half = self.d // 2
        self.n_heads = n_heads
        self.r = latent_dim_r
        self.branch, self.trunk = build_branch_and_trunk(
            branch_input_dim=4, trunk_in_dim=self.d + 7,
            branch_hidden_dims=[84, 84, 84], trunk_hidden_dims=[76, 76, 76],
            latent_dim_r=latent_dim_r, activation="tanh", use_gated_mlp=True,
            n_heads=n_heads, use_pirate_trunk=True, pirate_rff_sigma=0.35, pirate_n_lin=44, macro_offset=0,
        )

    def forward_faces(self, xi: torch.Tensor, x: torch.Tensor, t: torch.Tensor):
        from src.channel_resolved import _localized_slope_and_derivs
        from src.models import unpack_branch_output, unpack_multihead_branch_output
        inv_sqh = 1.0 / math.sqrt(self.half)
        s1 = x[:, : self.half].sum(-1, keepdim=True) * inv_sqh
        s2 = x[:, self.half :].sum(-1, keepdim=True) * inv_sqh
        eps = torch.clamp(xi[:, 2:3], min=1e-6)
        b_th = torch.clamp(xi[:, 3:4], min=1e-4)
        d1 = torch.clamp(b_th - s1, min=0.0)
        d2 = torch.clamp(b_th - s2, min=0.0)
        psi = (d1 * d2) / torch.clamp(d1 + d2, min=1e-6)
        t_s = torch.clamp(t, min=1e-4)
        z = torch.cat([x / b_th, d1 / b_th, d2 / b_th, 0.25 * d1 / torch.sqrt(eps), 0.25 * d2 / torch.sqrt(eps), t_s / self.dom.t_max, (torch.log(t_s) + 0.5) / 1.5, self.dom.t_min / t_s], dim=-1)
        b_out = self.branch(normalize_params_b5(xi, self.dom))
        if self.n_heads == 1:
            w, b0, c_u, c_v = unpack_branch_output(b_out, self.r, True, self.trunk)
            tau = self.trunk(z, c_u=c_u, c_v=c_v)
            g = (w * tau).sum(-1, keepdim=True) + b0
            s0, _, _, _ = _localized_slope_and_derivs(psi, b_th, t_s)
            v = psi * F.softplus(g + s0)
            return v, v, v, torch.full_like(v, 0.5)
        w_read, bias_m, log_pi, c_u, c_v = unpack_multihead_branch_output(b_out, self.r, self.n_heads, True, self.trunk)
        tau = self.trunk(z, c_u=c_u, c_v=c_v)
        g_m = torch.einsum("nmr,nr->nm", w_read, tau) + bias_m
        s0, _, _, _ = _localized_slope_and_derivs(psi, b_th, t_s)
        vst = psi * F.softplus(g_m + s0)
        log_e = log_pi - vst / eps
        v_hat = torch.clamp(-eps * torch.logsumexp(log_e, dim=-1, keepdim=True), min=0.0)
        return v_hat, vst[:, 0:1], vst[:, 1:2], torch.full_like(v_hat, 0.5)


def _train_b5_operator(
    dom: B5MultiChannelDomain,
    mode: str,
    seed: int = 42,
    epochs: int = 1000,
    warmup_epochs: int = 400,
    resample_interval: int = 150,
    batch_xi: int = 24,
    batch_pts: int = 384,
    device: torch.device = torch.device("cpu"),
    use_stde: bool = False,
    n_probes: int = 8,
) -> tuple[nn.Module, float]:
    """Train matched-capacity B5 operator: 'cr', 'global_m4', or 'single_m1' with horizon/active weighting and 2-phase corridor sampling."""
    set_seed(seed)
    rng = np.random.default_rng(seed + 111)
    if mode == "cr":
        mdl: nn.Module = ChannelResolvedB5Operator(dom, latent_dim_r=64, n_faces=2, pirate_rff_sigma=0.35, pirate_n_lin=44).to(device)
    else:
        n_h = 4 if mode == "global_m4" else 1
        mdl = _GlobalB5Operator(dom, n_heads=n_h, latent_dim_r=64).to(device)
    opt = torch.optim.Adam(mdl.parameters(), lr=1.5e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=8e-5)
    sig_t = torch.tensor(b5_sigma_np(dom.d, dom.rho_corr), dtype=torch.float32, device=device)
    d_sig = sig_t @ sig_t.T
    half = dom.d // 2
    inv_sqh = 1.0 / math.sqrt(half)
    u1_t = torch.zeros(1, dom.d, device=device); u1_t[:, :half] = inv_sqh
    u2_t = torch.zeros(1, dom.d, device=device); u2_t[:, half:] = inv_sqh

    corridor_buf: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None

    def _harvest_b5_corridor() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mdl.eval()
        n_p = 32
        trajs_per = 6
        n_st = 40
        dt_c = (dom.t_max - dom.t_min) / n_st
        xi_c = torch.from_numpy(sample_parameters_b5(n_p, dom, rng)).to(device)
        xi_rep = xi_c.repeat_interleave(trajs_per, dim=0)
        n_tot = xi_rep.shape[0]
        eps_c = xi_rep[:, 2:3]
        b_c = xi_rep[:, 3:4]
        x_cur = torch.zeros(n_tot, dom.d, device=device)
        xs_keep, ts_keep, xis_keep = [], [], []
        for k in range(n_st):
            t_rem = max(dom.t_min, dom.t_max - k * dt_c)
            t_cur = torch.full((n_tot, 1), t_rem, device=device)
            x_req = x_cur.detach().requires_grad_(True)
            vh_c, _, _, _ = mdl.forward_faces(xi_rep, x_req, t_cur)
            gx = torch.autograd.grad(vh_c.sum(), x_req)[0].detach()
            with torch.no_grad():
                u_ctrl = torch.clamp(-(gx @ sig_t) / torch.sqrt(eps_c), -8.0, 8.0)
                f_c = b5_drift_torch(x_cur, xi_rep, dom)
                eta = torch.randn(n_tot, dom.d, device=device)
                x_next = x_cur + (f_c + torch.sqrt(eps_c) * (u_ctrl @ sig_t.T)) * dt_c + torch.sqrt(eps_c * dt_c) * (eta @ sig_t.T)
                s1_n = x_next[:, :half].sum(-1, keepdim=True) * inv_sqh
                s2_n = x_next[:, half:].sum(-1, keepdim=True) * inv_sqh
                alive = ((s1_n < 0.97 * b_c) & (s2_n < 0.97 * b_c)).squeeze(-1)
                if k % 2 == 0 and bool(alive.any().item()):
                    idx_a = torch.nonzero(alive, as_tuple=False).squeeze(-1)
                    xs_keep.append(x_next[idx_a].detach())
                    ts_keep.append(t_cur[idx_a].detach())
                    xis_keep.append(xi_rep[idx_a].detach())
                if bool((~alive).any().item()):
                    x_next[~alive] = 0.0
                x_cur = x_next
        mdl.train()
        if not xs_keep:
            return xi_rep, torch.zeros(n_tot, dom.d, device=device), torch.full((n_tot, 1), 0.5 * (dom.t_min + dom.t_max), device=device)
        return torch.cat(xis_keep, dim=0), torch.cat(xs_keep, dim=0), torch.cat(ts_keep, dim=0)

    def _trace_hutch(vx: torch.Tensor, x_in: torch.Tensor, z_p: torch.Tensor) -> torch.Tensor:
        """Unbiased Hutchinson/Rademacher trace estimate of tr(D_Sigma Hess v) for shape (N, 1)."""
        # z_p: (K, N, d); compute (z_p @ sig) . grad_x(vx . (z_p @ sig))
        v_dir = z_p @ sig_t.T  # (K, N, d)
        tr_acc = torch.zeros(x_in.shape[0], 1, device=device, dtype=vx.dtype)
        for kp in range(z_p.shape[0]):
            vd = v_dir[kp]
            inner = torch.sum(vx * vd, dim=-1)
            hv = torch.autograd.grad(inner.sum(), x_in, create_graph=True)[0]
            tr_acc = tr_acc + torch.sum(hv * vd, dim=-1, keepdim=True)
        return tr_acc / float(z_p.shape[0])

    t0 = time.perf_counter()
    for _ep in range(epochs):
        if _ep >= warmup_epochs and (_ep == warmup_epochs or (_ep - warmup_epochs) % resample_interval == 0):
            corridor_buf = _harvest_b5_corridor()

        mdl.train()
        if corridor_buf is not None and _ep >= warmup_epochs and corridor_buf[0].shape[0] >= batch_pts:
            n_unif = int(0.35 * batch_pts)
            n_orig = int(0.25 * batch_pts)
            n_corr = batch_pts - n_unif - n_orig
            n_uo = n_unif + n_orig
            xi_uo = torch.from_numpy(sample_parameters_b5(batch_xi, dom, rng)).to(device)
            reps = max(1, (n_uo + batch_xi - 1) // batch_xi)
            xi_uo = xi_uo.repeat_interleave(reps, dim=0)[:n_uo]
            b_uo = xi_uo[:, 3:4]
            s1_u = (torch.rand(n_unif, 1, device=device) * 2.0 - 0.5) * 0.65 * b_uo[:n_unif]
            s2_u = (torch.rand(n_unif, 1, device=device) * 2.0 - 0.5) * 0.65 * b_uo[:n_unif]
            s1_o = (torch.rand(n_orig, 1, device=device) * 2.0 - 1.0) * 0.25 * b_uo[n_unif:]
            s2_o = (torch.rand(n_orig, 1, device=device) * 2.0 - 1.0) * 0.25 * b_uo[n_unif:]
            s1_q = torch.cat([s1_u, s1_o], dim=0)
            s2_q = torch.cat([s2_u, s2_o], dim=0)
            dim_sc = 0.16 * (1.0 if dom.d <= 10 else math.sqrt(10.0 / float(dom.d)))
            zp = torch.randn(n_uo, dom.d, device=device) * dim_sc
            zp[:, :half] -= (zp[:, :half].sum(-1, keepdim=True) * inv_sqh) * inv_sqh
            zp[:, half:] -= (zp[:, half:].sum(-1, keepdim=True) * inv_sqh) * inv_sqh
            x_uo = s1_q * u1_t + s2_q * u2_t + zp
            u_t = torch.rand(n_uo, 1, device=device)
            t_uo = dom.t_min + (dom.t_max - dom.t_min) * (u_t ** 1.2)

            c_idx = torch.randint(0, corridor_buf[0].shape[0], (n_corr,), device=device)
            xi_b = torch.cat([xi_uo, corridor_buf[0][c_idx]], dim=0)
            x = torch.cat([x_uo, corridor_buf[1][c_idx]], dim=0).detach().requires_grad_(True)
            t = torch.cat([t_uo, corridor_buf[2][c_idx]], dim=0).detach().requires_grad_(True)
        else:
            xi_np = sample_parameters_b5(batch_xi, dom, rng)
            xi_t = torch.from_numpy(xi_np).to(device)
            reps = batch_pts // batch_xi
            xi_b = xi_t.repeat_interleave(reps, dim=0)
            n_b = xi_b.shape[0]
            b_tmp = xi_b[:, 3:4]
            n_orig = int(0.30 * n_b)
            n_unif = n_b - n_orig
            s1_u = (torch.rand(n_unif, 1, device=device) * 2.0 - 0.5) * 0.65 * b_tmp[:n_unif]
            s2_u = (torch.rand(n_unif, 1, device=device) * 2.0 - 0.5) * 0.65 * b_tmp[:n_unif]
            s1_o = (torch.rand(n_orig, 1, device=device) * 2.0 - 1.0) * 0.25 * b_tmp[n_unif:]
            s2_o = (torch.rand(n_orig, 1, device=device) * 2.0 - 1.0) * 0.25 * b_tmp[n_unif:]
            s1_q = torch.cat([s1_u, s1_o], dim=0)
            s2_q = torch.cat([s2_u, s2_o], dim=0)
            dim_sc = 0.16 * (1.0 if dom.d <= 10 else math.sqrt(10.0 / float(dom.d)))
            zp = torch.randn(n_b, dom.d, device=device) * dim_sc
            zp[:, :half] -= (zp[:, :half].sum(-1, keepdim=True) * inv_sqh) * inv_sqh
            zp[:, half:] -= (zp[:, half:].sum(-1, keepdim=True) * inv_sqh) * inv_sqh
            x = (s1_q * u1_t + s2_q * u2_t + zp).detach().requires_grad_(True)
            u_t = torch.rand(n_b, 1, device=device)
            t = (dom.t_min + (dom.t_max - dom.t_min) * (u_t ** 1.2)).detach().requires_grad_(True)

        n_b = xi_b.shape[0]
        eps = torch.clamp(xi_b[:, 2:3], min=1e-4)
        b_th = xi_b[:, 3:4]
        f_dr = b5_drift_torch(x.detach(), xi_b, dom)
        w_t = torch.sqrt(torch.clamp((t.detach() - dom.t_min) / (0.55 * (dom.t_max - dom.t_min)), min=0.04, max=1.0))

        def _exact_tr(vx: torch.Tensor) -> torch.Tensor:
            tr = torch.zeros(n_b, 1, device=device, dtype=vx.dtype)
            for i in range(dom.d):
                gi = torch.autograd.grad(vx[:, i].sum(), x, create_graph=True)[0]
                tr = tr + (gi * d_sig[i : i + 1, :]).sum(-1, keepdim=True)
            return tr

        def _r_hjb_pair(v_out: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            vt = torch.autograd.grad(v_out.sum(), t, create_graph=True)[0]
            vx = torch.autograd.grad(v_out.sum(), x, create_graph=True)[0]
            adv = vt - (f_dr * vx).sum(-1, keepdim=True) + 0.5 * (vx * (vx @ d_sig.T)).sum(-1, keepdim=True)
            if use_stde and dom.d > n_probes:
                hp = n_probes // 2
                za = torch.randint(0, 2, (hp, n_b, dom.d), device=device, dtype=x.dtype) * 2.0 - 1.0
                zb = torch.randint(0, 2, (hp, n_b, dom.d), device=device, dtype=x.dtype) * 2.0 - 1.0
                tra = _trace_hutch(vx, x, za)
                trb = _trace_hutch(vx, x, zb)
                return adv - 0.5 * eps * tra, adv - 0.5 * eps * trb
            tr = _exact_tr(vx)
            rc = adv - 0.5 * eps * tr
            return rc, rc

        if mode == "cr":
            jd = mdl.forward_jet_faces(xi_b, x.detach(), t.detach(), trace_mode="stde" if (use_stde and dom.d > n_probes) else "exact", n_probes=n_probes)
            vh, w1, w2 = jd["v_hat"], jd["w1"], jd["w2"]
            chi1, chi2 = jd["chi1"], jd["chi2"]
            d1_c = torch.clamp(jd["d1"], min=1e-4)
            d2_c = torch.clamp(jd["d2"], min=1e-4)
            den_c = d1_c + d2_c
            inv_den2 = 1.0 / (den_c * den_c)
            inv_den3 = inv_den2 / den_c
            g_c1 = torch.zeros_like(x)
            g_c1[:, :half] = (d2_c * inv_den2) * inv_sqh
            g_c1[:, half:] = -(d1_c * inv_den2) * inv_sqh
            tr_c1 = 2.0 * (d2_c - d1_c) * inv_den3

            if use_stde and dom.d > n_probes:
                r1a = channel_residual_tilde(eps, chi1, g_c1, tr_c1, f_dr, d_sig, jd["wt1"], jd["gw1"], jd["ta1"])
                r1b = channel_residual_tilde(eps, chi1, g_c1, tr_c1, f_dr, d_sig, jd["wt1"], jd["gw1"], jd["tb1"])
                r2a = channel_residual_tilde(eps, chi2, -g_c1, -tr_c1, f_dr, d_sig, jd["wt2"], jd["gw2"], jd["ta2"])
                r2b = channel_residual_tilde(eps, chi2, -g_c1, -tr_c1, f_dr, d_sig, jd["wt2"], jd["gw2"], jd["tb2"])
                _, _, ra_c = combine_channel_residuals([w1, w2], [chi1, chi2], [r1a, r2a], eps)
                _, _, rb_c = combine_channel_residuals([w1, w2], [chi1, chi2], [r1b, r2b], eps)
                w_act = 1.0 / (1.0 + torch.relu(vh.detach() / eps - 28.0).pow(2) / 64.0)
                sc = 1.0 + 0.03 * torch.abs(vh.detach()) / eps
                r_adv_ref = 0.5 * (ra_c.detach() + rb_c.detach()) / (eps * sc)
                w_h = torch.rsqrt(1.0 + 0.05 * (r_adv_ref ** 2))
                loss_pde = torch.mean(w_act * (w_t ** 2) * w_h * ((ra_c / (eps * sc)) * (rb_c / (eps * sc))))
                w_act_1 = 1.0 / (1.0 + torch.relu(w1.detach() / eps - 28.0).pow(2) / 64.0)
                w_act_2 = 1.0 / (1.0 + torch.relu(w2.detach() / eps - 28.0).pow(2) / 64.0)
                sc1 = 1.0 + 0.03 * (w1.detach() / eps)
                sc2 = 1.0 + 0.03 * (w2.detach() / eps)
                loss_ch = 0.50 * torch.mean((w_t ** 2) * (w_act_1 * ((r1a / (eps * sc1)) * (r1b / (eps * sc1))) + w_act_2 * ((r2a / (eps * sc2)) * (r2b / (eps * sc2)))))
            else:
                r1 = channel_residual_tilde(eps, chi1, g_c1, tr_c1, f_dr, d_sig, jd["wt1"], jd["gw1"], jd["tr1"])
                r2 = channel_residual_tilde(eps, chi2, -g_c1, -tr_c1, f_dr, d_sig, jd["wt2"], jd["gw2"], jd["tr2"])
                _, _, r_c = combine_channel_residuals([w1, w2], [chi1, chi2], [r1, r2], eps)
                w_act = 1.0 / (1.0 + torch.relu(vh.detach() / eps - 28.0).pow(2) / 64.0)
                sc = 1.0 + 0.03 * torch.abs(vh.detach()) / eps
                w_h = torch.rsqrt(1.0 + 0.05 * (r_c.detach() / (eps * sc)) ** 2)
                loss_pde = torch.mean(w_act * (w_t ** 2) * w_h * ((r_c / (eps * sc)) ** 2))
                w_act_1 = 1.0 / (1.0 + torch.relu(w1.detach() / eps - 28.0).pow(2) / 64.0)
                w_act_2 = 1.0 / (1.0 + torch.relu(w2.detach() / eps - 28.0).pow(2) / 64.0)
                sc1 = 1.0 + 0.03 * (w1.detach() / eps)
                sc2 = 1.0 + 0.03 * (w2.detach() / eps)
                r1n, r2n = r1 / (eps * sc1), r2 / (eps * sc2)
                h1 = torch.rsqrt(1.0 + 0.05 * (r1n.detach() ** 2))
                h2 = torch.rsqrt(1.0 + 0.05 * (r2n.detach() ** 2))
                loss_ch = 0.50 * torch.mean((w_t ** 2) * (w_act_1 * h1 * (r1n ** 2) + w_act_2 * h2 * (r2n ** 2)))
        else:
            vh, _, _, _ = mdl.forward_faces(xi_b, x, t)
            ra_c, rb_c = _r_hjb_pair(vh)
            w_act = 1.0 / (1.0 + torch.relu(vh.detach() / eps - 28.0).pow(2) / 64.0)
            sc = 1.0 + 0.03 * torch.abs(vh.detach()) / eps
            r_adv_ref = 0.5 * (ra_c.detach() + rb_c.detach()) / (eps * sc)
            w_h = torch.rsqrt(1.0 + 0.05 * (r_adv_ref ** 2))
            loss_pde = torch.mean(w_act * (w_t ** 2) * w_h * ((ra_c / (eps * sc)) * (rb_c / (eps * sc))))
            loss_ch = torch.tensor(0.0, device=device)

        # Path-averaged short-time IG-IC at t_min across FULL interior (NO W/eps <= 14 hard dropout!)
        from src.physics_b5_multichannel import b5_channel_short_time_ic_torch
        t_ic = torch.full((n_b, 1), dom.t_min, device=device)
        p1_ic, p2_ic, w1_ic, w2_ic = b5_channel_short_time_ic_torch(x.detach(), dom.t_min, xi_b, dom)
        v_ic_tot = torch.clamp(-eps * torch.log(torch.clamp(p1_ic + p2_ic, min=1e-30)), min=0.0)
        vh_ic, w1_p, w2_p, _ = mdl.forward_faces(xi_b, x.detach(), t_ic)
        w_val_tot = 1.0 / (1.0 + torch.relu(v_ic_tot / eps - 10.0).pow(2) / 16.0)
        wt_ic = torch.sqrt(w_val_tot) / (eps + v_ic_tot)
        loss_ic = 10.0 * torch.mean((wt_ic * (vh_ic - v_ic_tot)) ** 2) + 4.0 * torch.mean(((vh_ic - v_ic_tot) / (0.35 + v_ic_tot)) ** 2)
        if mode == "cr":
            d1_ic = torch.clamp(b_th - x.detach()[:, :half].sum(-1, keepdim=True) * inv_sqh, min=0.0)
            d2_ic = torch.clamp(b_th - x.detach()[:, half:].sum(-1, keepdim=True) * inv_sqh, min=0.0)
            den_ic = torch.clamp(d1_ic + d2_ic, min=1e-6)
            c1_ic = d2_ic / den_ic
            c2_ic = d1_ic / den_ic
            m1_ic = (c1_ic >= 0.08).to(x.dtype)
            m2_ic = (c2_ic >= 0.08).to(x.dtype)
            w1_adj = torch.clamp(w1_ic + eps * torch.log(torch.clamp(c1_ic, min=0.08, max=1.0)), min=0.0)
            w2_adj = torch.clamp(w2_ic + eps * torch.log(torch.clamp(c2_ic, min=0.08, max=1.0)), min=0.0)
            loss_ic_1 = torch.sum(m1_ic * ((w1_p - w1_adj) / (0.35 + w1_adj)) ** 2) / torch.clamp(m1_ic.sum(), min=1.0)
            loss_ic_2 = torch.sum(m2_ic * ((w2_p - w2_adj) / (0.35 + w2_adj)) ** 2) / torch.clamp(m2_ic.sum(), min=1.0)
            loss_ic = loss_ic + 6.0 * (loss_ic_1 + loss_ic_2)

        loss = loss_pde + loss_ch + loss_ic
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mdl.parameters(), 2.0)
        opt.step()
        sched.step()
        if (_ep + 1) % 200 == 0 or _ep == 0:
            print(f"    [B5 {mode} d={dom.d} ep {_ep+1}/{epochs}] loss={float(loss.item()):.4f} pde={float(loss_pde.item()):.4f} ch={float(loss_ch.item()):.4f} ic={float(loss_ic.item()):.4f} ({time.perf_counter()-t0:.1f}s)")

    mdl.eval()
    return mdl, float(time.perf_counter() - t0)


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--canary", action="store_true", help="Run fast seed=42 canary gate first.")
    parser.add_argument("--epochs", type=int, default=1000)
    args = parser.parse_args()

    torch.set_num_threads(4)
    set_seed(42)
    results_dir = Path("results")
    device = torch.device("cpu")
    out_name = "rev_b5_canary.json" if args.canary else "rev_b5_multichannel.json"
    out_path = results_dir / out_name
    if (not args.canary) and out_path.exists():
        out: dict[str, Any] = json.loads(out_path.read_text(encoding="utf-8"))
        out["canary"] = False
        out["epochs"] = int(args.epochs)
    else:
        out = {"canary": bool(args.canary), "epochs": int(args.epochs)}
    seeds = [42] if args.canary else [42, 142, 242]

    def _save_out() -> None:
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("================ PART A: ORIGINAL B4 & TRUE BISTABLE MULTI-SADDLE SLAB (d=8, beta=2.65) ================", flush=True)
    dom_orig = CoupledChainDomain(d=8)
    dom_bi = CoupledChainDomain(d=8, beta=2.65, b_th_range=(1.18, 1.32), eps_range=(0.055, 0.14))
    eq_orig = {f"d{d}": _find_slab_equilibria(dom_orig, d) for d in [0.0, 0.10, 0.22]}
    eq_bi = {f"d{d}": _find_slab_equilibria(dom_bi, d) for d in [0.0, 0.10, 0.22]}
    print("  Original B4 equilibria (beta=1.65):", eq_orig, flush=True)
    print("  Bistable B4 equilibria (beta=2.65):", eq_bi, flush=True)
    out["b4_equilibria_orig"] = eq_orig
    out["b4_equilibria_bistable"] = eq_bi

    deltas_orig = [0.0, 0.04, 0.08, 0.12, 0.16, 0.20]
    refs_orig = {
        dv: _b4_channel_split_neutral_is(np.zeros(8), dom_orig.t_max, (0.35, dv, 0.062, 1.12), dom_orig, n_samples=12000, dt=0.005, seed=100 + int(dv * 100))
        for dv in deltas_orig
    }
    bi_results = list(out.get("b4_cr_orig_seeds", []))
    done_orig_seeds = {int(r["seed"]) for r in bi_results}
    for sd in seeds:
        if sd in done_orig_seeds:
            print(f"  [skip] CR B4 orig seed={sd} already saved", flush=True)
            continue
        cr_orig, t_cr_o = _train_cr_slab(dom_orig, seed=sd, epochs=args.epochs, warmup_epochs=int(0.4 * args.epochs), batch_xi=24, batch_pts=384, device=device)
        br_rows = []
        for dv in deltas_orig:
            xi = (0.35, dv, 0.062, 1.12)
            ref = refs_orig[dv]
            with torch.no_grad():
                xi_t = torch.tensor([xi], dtype=torch.float32, device=device)
                x0_t = torch.zeros(1, 8, dtype=torch.float32, device=device)
                t_t = torch.full((1, 1), dom_orig.t_max, dtype=torch.float32, device=device)
                vh, _, _, gpos = cr_orig.forward_channels(xi_t, x0_t, t_t)
                pf_pred = float(torch.exp(-vh / xi_t[:, 2:3]).item())
                gpos_v = float(gpos.item())
            def _gv(xa: np.ndarray, tr: float) -> np.ndarray:
                xt = torch.from_numpy(xa.astype(np.float32)).to(device).requires_grad_(True)
                tt = torch.full((len(xa), 1), tr, dtype=torch.float32, device=device)
                xit = torch.tensor([xi], dtype=torch.float32, device=device).expand(len(xa), 4)
                vv, _, _, _ = cr_orig.forward_channels(xit, xt, tt)
                return torch.autograd.grad(vv.sum(), xt)[0].detach().cpu().numpy()
            mb = girsanov_is_nd(np.zeros(8), dom_orig.t_max, xi, _gv, n_samples=500, dt=0.005, domain=dom_orig, seed=sd + 9)
            br_rows.append({
                "delta": dv, "pf_ref": ref["pf_is"], "pf_cr": pf_pred,
                "lre": abs(math.log10(max(pf_pred, 1e-30)) - math.log10(max(ref["pf_is"], 1e-30))),
                "pos_ref": ref["pos_exit_frac"], "gamma_pos_modeA": gpos_v,
                "branch_err": abs(gpos_v - ref["pos_exit_frac"]),
                "modeB_ess": mb["ess_pct"], "modeB_pf": mb["pf_is"],
            })
        bi_results.append({"seed": sd, "train_s": t_cr_o, "branching_mae": float(np.mean([r["branch_err"] for r in br_rows])), "lre_mean": float(np.mean([r["lre"] for r in br_rows])), "rows": br_rows})
        out["b4_cr_orig_seeds"] = bi_results
        _save_out()
        print(f"  CR B4 orig seed={sd}: train={t_cr_o:.1f}s | LRE={bi_results[-1]['lre_mean']:.4f} | Branch MAE={bi_results[-1]['branching_mae']:.4f} | delta=0 gamma+={br_rows[0]['gamma_pos_modeA']:.4f}", flush=True)
    out["b4_cr_orig_seeds"] = bi_results

    if not args.canary:
        deltas_bi = [0.0, 0.08, 0.16, 0.20]
        refs_bi = {
            dv: _b4_channel_split_neutral_is(np.zeros(8), dom_bi.t_max, (0.35, dv, 0.075, 1.28), dom_bi, n_samples=16000, dt=0.005, seed=300 + int(dv * 100))
            for dv in deltas_bi
        }
        p1_bi_rows = []
        for dv in deltas_bi:
            xi = (0.35, dv, 0.075, 1.28)
            p1 = solve_reduced_1d_b4(xi, d=8, domain=dom_bi, ns=360, nt=800)
            from src.reduced_b4 import interp_reduced_1d_b4
            pf1 = float(interp_reduced_1d_b4(p1, np.array([0.0]), np.array([dom_bi.t_max]))[0])
            p1_bi_rows.append({"delta": dv, "pf_1d": pf1, "pf_ref": refs_bi[dv]["pf_is"], "lre": abs(math.log10(max(pf1, 1e-30)) - math.log10(max(refs_bi[dv]["pf_is"], 1e-30)))})
        out["b4_bistable_reduced_1d"] = p1_bi_rows
        _save_out()
        bi_true_seeds = list(out.get("b4_bistable_cr_3seed", []))
        done_bi_seeds = {int(r["seed"]) for r in bi_true_seeds}
        for sd in seeds:
            if sd in done_bi_seeds:
                print(f"  [skip] CR B4 BISTABLE seed={sd} already saved", flush=True)
                continue
            cr_bi, t_cr_bi = _train_cr_slab(dom_bi, seed=sd, epochs=args.epochs, warmup_epochs=int(0.4 * args.epochs), batch_xi=24, batch_pts=384, device=device)
            rows_bi = []
            for dv in deltas_bi:
                xi = (0.35, dv, 0.075, 1.28)
                ref = refs_bi[dv]
                with torch.no_grad():
                    xi_t = torch.tensor([xi], dtype=torch.float32, device=device)
                    x0_t = torch.zeros(1, 8, dtype=torch.float32, device=device)
                    t_t = torch.full((1, 1), dom_bi.t_max, dtype=torch.float32, device=device)
                    vh, _, _, gpos = cr_bi.forward_channels(xi_t, x0_t, t_t)
                    pf_pred = float(torch.exp(-vh / xi_t[:, 2:3]).item())
                    gpos_v = float(gpos.item())
                rows_bi.append({
                    "delta": dv, "pf_ref": ref["pf_is"], "pf_cr": pf_pred,
                    "lre": abs(math.log10(max(pf_pred, 1e-30)) - math.log10(max(ref["pf_is"], 1e-30))),
                    "pos_ref": ref["pos_exit_frac"], "gamma_pos_modeA": gpos_v,
                    "branch_err": abs(gpos_v - ref["pos_exit_frac"]),
                })
            bi_true_seeds.append({"seed": sd, "train_s": t_cr_bi, "lre_mean": float(np.mean([r["lre"] for r in rows_bi])), "branching_mae": float(np.mean([r["branch_err"] for r in rows_bi])), "rows": rows_bi})
            out["b4_bistable_cr_3seed"] = bi_true_seeds
            _save_out()
            print(f"  CR B4 BISTABLE (beta=2.65) seed={sd}: train={t_cr_bi:.1f}s | LRE={bi_true_seeds[-1]['lre_mean']:.4f} | Branch MAE={bi_true_seeds[-1]['branching_mae']:.4f}", flush=True)
        out["b4_bistable_cr_3seed"] = bi_true_seeds

    print("\n================ PART B: NON-REDUCIBLE B5 MULTI-CHANNEL (d=8) ================", flush=True)
    dom5 = B5MultiChannelDomain(d=8)
    eval_deltas = [-0.08, -0.04, 0.0, 0.04, 0.08]
    if "b5_refs_d8" in out and len(out["b5_refs_d8"]) == len(eval_deltas):
        b5_refs = out["b5_refs_d8"]
        print("  [skip] b5_refs_d8 already saved", flush=True)
    else:
        b5_refs = []
        for dv in eval_deltas:
            xi5 = (0.30, dv, 0.065, 1.15)
            mf = _solve_b5_meanfield_2d(xi5, dom5, ns=80, nt=360)
            nis = _neutral_is_b5(np.zeros(8), dom5.t_max, xi5, dom5, pde2d=mf, n_samples=16000, dt=0.008, seed=900 + int((dv + 0.1) * 100))
            lre_mf = abs(math.log10(max(mf["pf_origin"], 1e-30)) - math.log10(max(nis["pf_is"], 1e-30)))
            b5_refs.append({
                "delta": dv, "xi": list(xi5),
                "pf_mf2d": mf["pf_origin"], "pf_neutral_is": nis["pf_is"], "se_neutral_is": nis["se_is"],
                "rel_se_pct": 100.0 * nis["rel_se"], "ess_pct": nis["ess_pct"],
                "face1_ref": nis["face1_frac"], "lre_mf2d": lre_mf,
            })
            print(f"  B5 ref delta={dv:+.2f}: MF2D={mf['pf_origin']:.4e} | NeutralIS={nis['pf_is']:.4e} (relSE={100*nis['rel_se']:.2f}%, ESS={nis['ess_pct']:.1f}%) | MF2D_LRE={lre_mf:.4f} | Face1={100*nis['face1_frac']:.1f}%", flush=True)
        out["b5_refs_d8"] = b5_refs
        _save_out()

    modes_b5 = ["cr"] if args.canary else ["cr", "global_m4", "single_m1"]
    b5_models: dict[str, Any] = dict(out.get("b5_models_d8", {}))
    for mode in modes_b5:
        if mode in b5_models and len(b5_models[mode].get("per_seed", [])) == len(seeds):
            print(f"  [skip] B5 mode={mode} already complete", flush=True)
            continue
        per_seed = list(b5_models.get(mode, {}).get("per_seed", []))
        done_m_seeds = {int(s["seed"]) for s in per_seed}
        for sd in seeds:
            if sd in done_m_seeds:
                print(f"  [skip] B5 mode={mode} seed={sd} already saved", flush=True)
                continue
            mdl, t_tr = _train_b5_operator(dom5, mode=mode, seed=sd, epochs=args.epochs, warmup_epochs=int(0.4 * args.epochs), batch_xi=24, batch_pts=384, device=device)
            rows = []
            for r in b5_refs:
                xi5 = tuple(r["xi"])
                with torch.no_grad():
                    xi_t = torch.tensor([xi5], dtype=torch.float32, device=device)
                    x0_t = torch.zeros(1, 8, dtype=torch.float32, device=device)
                    t_t = torch.full((1, 1), dom5.t_max, dtype=torch.float32, device=device)
                    vh, _, _, g1 = mdl.forward_faces(xi_t, x0_t, t_t)
                    pf_p = float(torch.exp(-vh / xi_t[:, 2:3]).item())
                    g1_v = float(g1.item())
                def _gv5(xa: np.ndarray, tr: float) -> np.ndarray:
                    xt = torch.from_numpy(xa.astype(np.float32)).to(device).requires_grad_(True)
                    tt = torch.full((len(xa), 1), tr, dtype=torch.float32, device=device)
                    xit = torch.tensor([xi5], dtype=torch.float32, device=device).expand(len(xa), 4)
                    vv, _, _, _ = mdl.forward_faces(xit, xt, tt)
                    return torch.autograd.grad(vv.sum(), xt)[0].detach().cpu().numpy()
                mb5 = girsanov_is_b5(np.zeros(8), dom5.t_max, xi5, _gv5, n_samples=500, dt=0.008, domain=dom5, seed=sd + 31)
                rows.append({
                    "delta": r["delta"], "pf_pred": pf_p,
                    "lre": abs(math.log10(max(pf_p, 1e-30)) - math.log10(max(r["pf_neutral_is"], 1e-30))),
                    "gamma1_modeA": g1_v, "branch_err": abs(g1_v - r["face1_ref"]),
                    "modeB_ess": mb5["ess_pct"], "modeB_pf": mb5["pf_is"], "modeB_face1": mb5["face1_frac"],
                })
            per_seed.append({
                "seed": sd, "train_s": t_tr,
                "lre_mean": float(np.mean([rr["lre"] for rr in rows])),
                "branch_mae": float(np.mean([rr["branch_err"] for rr in rows])),
                "modeB_ess_mean": float(np.mean([rr["modeB_ess"] for rr in rows])),
                "rows": rows,
            })
            b5_models[mode] = {
                "lre_mean": float(np.mean([s["lre_mean"] for s in per_seed])),
                "lre_std": float(np.std([s["lre_mean"] for s in per_seed], ddof=1)) if len(per_seed) > 1 else 0.0,
                "branch_mae_mean": float(np.mean([s["branch_mae"] for s in per_seed])),
                "branch_mae_std": float(np.std([s["branch_mae"] for s in per_seed], ddof=1)) if len(per_seed) > 1 else 0.0,
                "per_seed": per_seed,
            }
            out["b5_models_d8"] = b5_models
            _save_out()
            print(f"  B5 {mode:10s} seed={sd}: train={t_tr:.1f}s | LRE={per_seed[-1]['lre_mean']:.4f} | Branch MAE={per_seed[-1]['branch_mae']:.4f} | ESS={per_seed[-1]['modeB_ess_mean']:.1f}%", flush=True)
        b5_models[mode] = {
            "lre_mean": float(np.mean([s["lre_mean"] for s in per_seed])),
            "lre_std": float(np.std([s["lre_mean"] for s in per_seed], ddof=1)) if len(per_seed) > 1 else 0.0,
            "branch_mae_mean": float(np.mean([s["branch_mae"] for s in per_seed])),
            "branch_mae_std": float(np.std([s["branch_mae"] for s in per_seed], ddof=1)) if len(per_seed) > 1 else 0.0,
            "per_seed": per_seed,
        }
    out["b5_models_d8"] = b5_models

    if (not args.canary) and ("b5_d20_cr" not in out):
        print("\n================ PART C: B5 d=20 SCALABILITY CHECK (STDE K=8) ================", flush=True)
        dom5_20 = B5MultiChannelDomain(d=20)
        b5_20_refs = []
        for dv in [-0.06, 0.0, 0.06]:
            xi5 = (0.30, dv, 0.065, 1.15)
            mf = _solve_b5_meanfield_2d(xi5, dom5_20, ns=80, nt=360)
            nis = _neutral_is_b5(np.zeros(20), dom5_20.t_max, xi5, dom5_20, pde2d=mf, n_samples=12000, dt=0.008, seed=1200 + int((dv + 0.1) * 100))
            b5_20_refs.append({"delta": dv, "xi": list(xi5), "pf_mf2d": mf["pf_origin"], "pf_neutral_is": nis["pf_is"], "ess_pct": nis["ess_pct"], "face1_ref": nis["face1_frac"], "lre_mf2d": abs(math.log10(max(mf["pf_origin"], 1e-30)) - math.log10(max(nis["pf_is"], 1e-30)))})
            print(f"  B5 d=20 ref delta={dv:+.2f}: MF2D={mf['pf_origin']:.4e} | NeutralIS={nis['pf_is']:.4e} (ESS={nis['ess_pct']:.1f}%) | Face1={100*nis['face1_frac']:.1f}%", flush=True)
        mdl20, t20 = _train_b5_operator(dom5_20, mode="cr", seed=42, epochs=750, warmup_epochs=300, batch_xi=20, batch_pts=240, device=device, use_stde=True, n_probes=8)
        rows20 = []
        for r in b5_20_refs:
            xi5 = tuple(r["xi"])
            with torch.no_grad():
                xi_t = torch.tensor([xi5], dtype=torch.float32, device=device)
                x0_t = torch.zeros(1, 20, dtype=torch.float32, device=device)
                t_t = torch.full((1, 1), dom5_20.t_max, dtype=torch.float32, device=device)
                vh, _, _, g1 = mdl20.forward_faces(xi_t, x0_t, t_t)
                pf_p = float(torch.exp(-vh / xi_t[:, 2:3]).item())
                g1_v = float(g1.item())
            rows20.append({"delta": r["delta"], "pf_pred": pf_p, "lre": abs(math.log10(max(pf_p, 1e-30)) - math.log10(max(r["pf_neutral_is"], 1e-30))), "gamma1_modeA": g1_v, "branch_err": abs(g1_v - r["face1_ref"])})
        out["b5_d20_cr"] = {"train_s": t20, "refs": b5_20_refs, "lre_mean": float(np.mean([rr["lre"] for rr in rows20])), "branch_mae": float(np.mean([rr["branch_err"] for rr in rows20])), "rows": rows20}
        _save_out()
        print(f"  B5 d=20 CR (STDE K=8): train={t20:.1f}s | LRE={out['b5_d20_cr']['lre_mean']:.4f} | Branch MAE={out['b5_d20_cr']['branch_mae']:.4f}", flush=True)

    _save_out()
    print(f"  Saved results/{out_name}", flush=True)


if __name__ == "__main__":
    main()
