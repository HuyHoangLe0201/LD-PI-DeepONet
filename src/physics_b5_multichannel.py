"""Benchmark B5: Non-reducible high-dimensional competing-channel diffusion (no 1-D/2-D closure).

State x in R^d (even d >= 4) splits into two nonlinearly cross-coupled heterogeneous groups
G_1 = {0, ..., d/2 - 1} and G_2 = {d/2, ..., d - 1} with non-uniform restoring rates
    a_i = 0.85 + 0.50 * i / (d - 1)   (breaks exchangeability and prevents exact 1-D/2-D reduction).

Two competing collective exit coordinates s_1 = sum_{i in G_1} w_i x_i and s_2 = sum_{j in G_2} w_j x_j
(with unit-norm weights w_i = sqrt(2/d) on each group) define a corner-smoothed two-face domain
    D = { s_1(x) < b_1,  s_2(x) < b_2 }
with absorbing faces dD_1 = {s_1 = b_1, s_2 < b_2} and dD_2 = {s_2 = b_2, s_1 < b_1}.

Cross-inhibitory rational coupling creates two competing escape channels separated by a switching
ridge; asymmetry delta in [-0.20, 0.20] shifts channel dominance smoothly from Face 2 to Face 1.
Parameters xi = [kappa, delta, eps, b_th] (with b_1 = b_2 = b_th).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable

import numpy as np
import torch
from scipy.special import log_ndtr


@dataclass(frozen=True)
class B5MultiChannelDomain:
    d: int = 8
    t_min: float = 0.20
    t_max: float = 2.50
    kappa_range: tuple[float, float] = (0.15, 0.45)
    delta_range: tuple[float, float] = (-0.08, 0.08)
    eps_range: tuple[float, float] = (0.045, 0.11)
    b_th_range: tuple[float, float] = (1.05, 1.25)
    a_min: float = 0.70
    a_max: float = 1.50
    beta_ch: float = 1.60      # per-channel cooperative boost s_m^3 / (1 + s_m^4)
    lam_inh: float = 0.55      # cross-inhibitory coupling between channels 1 and 2
    eta_nl: float = 0.18       # heterogeneous per-coordinate cubic saturation
    swirl: float = 0.15        # non-gradient intra-group circulation
    rho_corr: float = 0.08     # within-group diffusion correlation


def b5_stiffness_np(d: int, domain: B5MultiChannelDomain | None = None) -> np.ndarray:
    """Identical within-group heterogeneous restoring rates [a_min, a_max] preserving G1 <-> G2 symmetry."""
    dom = domain if domain is not None and domain.d == d else B5MultiChannelDomain(d=d)
    a_half = np.linspace(dom.a_min, dom.a_max, d // 2, dtype=np.float64)
    return np.concatenate([a_half, a_half], axis=0)


def b5_group_vectors_np(d: int) -> tuple[np.ndarray, np.ndarray]:
    """Unit-norm exit normals u_1, u_2 supported on G_1 and G_2 respectively."""
    if d % 2 != 0:
        raise ValueError(f"B5 requires even dimension d, got {d}.")
    half = d // 2
    u1 = np.zeros(d, dtype=np.float64)
    u2 = np.zeros(d, dtype=np.float64)
    val = 1.0 / math.sqrt(half)
    u1[:half] = val
    u2[half:] = val
    return u1, u2


def b5_sigma_np(d: int, rho_corr: float = 0.08) -> np.ndarray:
    """Block-circulant diffusion matrix preserving Sigma u_1 = u_1 and Sigma u_2 = u_2."""
    half = d // 2
    eye = np.eye(half, dtype=np.float64)
    sp = np.roll(eye, 1, axis=1)
    sm = np.roll(eye, -1, axis=1)
    blk = (1.0 - rho_corr) * eye + (0.5 * rho_corr) * (sp + sm)
    sig = np.zeros((d, d), dtype=np.float64)
    sig[:half, :half] = blk
    sig[half:, half:] = blk
    return sig


def b5_drift_np(
    x: np.ndarray,
    kappa: float | np.ndarray,
    delta: float | np.ndarray,
    domain: B5MultiChannelDomain | None = None,
) -> np.ndarray:
    """Vectorized B5 drift f(x; kappa, delta) for shape (..., d)."""
    d = x.shape[-1]
    half = d // 2
    dom = domain if domain is not None and domain.d == d else B5MultiChannelDomain(d=d)
    a = b5_stiffness_np(d, dom)
    inv_sqh = 1.0 / math.sqrt(half)

    g1 = x[..., :half]
    g2 = x[..., half:]
    s1 = np.sum(g1, axis=-1, keepdims=True) * inv_sqh
    s2 = np.sum(g2, axis=-1, keepdims=True) * inv_sqh
    s1_2, s2_2 = s1 * s1, s2 * s2
    denom = 1.0 + s1_2 + s2_2

    kap = np.asarray(kappa, dtype=np.float64)
    del_v = np.asarray(delta, dtype=np.float64)
    if kap.ndim == 1:
        kap = kap[:, None]
    if del_v.ndim == 1:
        del_v = del_v[:, None]

    # Intra-group coupling + non-gradient swirl
    g1_p, g1_m = np.roll(g1, -1, axis=-1), np.roll(g1, 1, axis=-1)
    g2_p, g2_m = np.roll(g2, -1, axis=-1), np.roll(g2, 1, axis=-1)
    c1 = kap * (g1_p - 2.0 * g1 + g1_m) + dom.swirl * (g1_p - g1_m)
    c2 = kap * (g2_p - 2.0 * g2 + g2_m) + dom.swirl * (g2_p - g2_m)

    # Competing collective boosts + cross-inhibition + asymmetry delta flipping dominance
    f_ch1 = (dom.beta_ch * s1 * s1_2 / (1.0 + s1_2 * s1_2) + del_v * (1.0 + s1_2) / (1.0 + s1_2) * 0.5) * inv_sqh
    # Use smooth bias that increases Face-1 push for delta > 0 and Face-2 push for delta < 0
    f_ch1 = (dom.beta_ch * s1 * s1_2 / (1.0 + s1_2 * s1_2) + del_v * (0.45 + 0.55 * s1_2 / (1.0 + s1_2))) * inv_sqh
    f_ch2 = (dom.beta_ch * s2 * s2_2 / (1.0 + s2_2 * s2_2) - del_v * (0.45 + 0.55 * s2_2 / (1.0 + s2_2))) * inv_sqh

    inh1 = -dom.lam_inh * s2_2 * g1 / denom
    inh2 = -dom.lam_inh * s1_2 * g2 / denom

    # Non-uniform restoring + heterogeneous cubic saturation (strongly couples microscopic modes)
    f1 = -a[:half] * g1 + c1 + f_ch1 + inh1 - dom.eta_nl * a[:half] * (g1 * g1 * g1) / (1.0 + g1 * g1)
    f2 = -a[half:] * g2 + c2 + f_ch2 + inh2 - dom.eta_nl * a[half:] * (g2 * g2 * g2) / (1.0 + g2 * g2)
    return np.concatenate([f1, f2], axis=-1)


def b5_drift_torch(
    x: torch.Tensor,
    xi: torch.Tensor,
    domain: B5MultiChannelDomain | None = None,
) -> torch.Tensor:
    """Vectorized PyTorch B5 drift f(x; xi) for shape (N, d)."""
    d = x.shape[-1]
    half = d // 2
    dom = domain if domain is not None and domain.d == d else B5MultiChannelDomain(d=d)
    a_half = torch.linspace(dom.a_min, dom.a_max, half, device=x.device, dtype=x.dtype)
    a = torch.cat([a_half, a_half], dim=0)
    inv_sqh = 1.0 / math.sqrt(half)

    kappa = xi[:, 0:1]
    delta = xi[:, 1:2]
    g1 = x[:, :half]
    g2 = x[:, half:]
    s1 = torch.sum(g1, dim=-1, keepdim=True) * inv_sqh
    s2 = torch.sum(g2, dim=-1, keepdim=True) * inv_sqh
    s1_2, s2_2 = s1 * s1, s2 * s2
    denom = 1.0 + s1_2 + s2_2

    g1_p, g1_m = torch.roll(g1, -1, dims=-1), torch.roll(g1, 1, dims=-1)
    g2_p, g2_m = torch.roll(g2, -1, dims=-1), torch.roll(g2, 1, dims=-1)
    c1 = kappa * (g1_p - 2.0 * g1 + g1_m) + dom.swirl * (g1_p - g1_m)
    c2 = kappa * (g2_p - 2.0 * g2 + g2_m) + dom.swirl * (g2_p - g2_m)

    f_ch1 = (dom.beta_ch * s1 * s1_2 / (1.0 + s1_2 * s1_2) + delta * (0.45 + 0.55 * s1_2 / (1.0 + s1_2))) * inv_sqh
    f_ch2 = (dom.beta_ch * s2 * s2_2 / (1.0 + s2_2 * s2_2) - delta * (0.45 + 0.55 * s2_2 / (1.0 + s2_2))) * inv_sqh

    inh1 = -dom.lam_inh * s2_2 * g1 / denom
    inh2 = -dom.lam_inh * s1_2 * g2 / denom

    a1, a2 = a[:half], a[half:]
    f1 = -a1 * g1 + c1 + f_ch1 + inh1 - dom.eta_nl * a1 * (g1 * g1 * g1) / (1.0 + g1 * g1)
    f2 = -a2 * g2 + c2 + f_ch2 + inh2 - dom.eta_nl * a2 * (g2 * g2 * g2) / (1.0 + g2 * g2)
    return torch.cat([f1, f2], dim=-1)


def b5_channel_short_time_ic_torch(
    x: torch.Tensor,
    t0: float,
    xi: torch.Tensor,
    domain: B5MultiChannelDomain | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-channel path-averaged inverse-Gaussian short-time IC (P_1, P_2, W_1, W_2).

    Averages normal drift along the straight segment from s_m(x) to b_th (fixing S1!).
    """
    d = x.shape[-1]
    half = d // 2
    dom = domain if domain is not None and domain.d == d else B5MultiChannelDomain(d=d)
    inv_sqh = 1.0 / math.sqrt(half)

    eps = xi[:, 2:3]
    b_th = xi[:, 3:4]
    s1 = torch.sum(x[:, :half], dim=-1, keepdim=True) * inv_sqh
    s2 = torch.sum(x[:, half:], dim=-1, keepdim=True) * inv_sqh
    d1 = torch.clamp(b_th - s1, min=0.0)
    d2 = torch.clamp(b_th - s2, min=0.0)

    # 3-point Simpson path-averaged normal drift along s_m -> b_th
    f_0 = b5_drift_torch(x, xi, dom)
    mu1_0 = torch.sum(f_0[:, :half], dim=-1, keepdim=True) * inv_sqh
    mu2_0 = torch.sum(f_0[:, half:], dim=-1, keepdim=True) * inv_sqh

    x1_mid = x.clone()
    x1_mid[:, :half] = x[:, :half] + (0.5 * d1) * inv_sqh
    x1_end = x.clone()
    x1_end[:, :half] = x[:, :half] + d1 * inv_sqh
    mu1_m = torch.sum(b5_drift_torch(x1_mid, xi, dom)[:, :half], dim=-1, keepdim=True) * inv_sqh
    mu1_e = torch.sum(b5_drift_torch(x1_end, xi, dom)[:, :half], dim=-1, keepdim=True) * inv_sqh
    v1_avg = (mu1_0 + 4.0 * mu1_m + mu1_e) / 6.0

    x2_mid = x.clone()
    x2_mid[:, half:] = x[:, half:] + (0.5 * d2) * inv_sqh
    x2_end = x.clone()
    x2_end[:, half:] = x[:, half:] + d2 * inv_sqh
    mu2_m = torch.sum(b5_drift_torch(x2_mid, xi, dom)[:, half:], dim=-1, keepdim=True) * inv_sqh
    mu2_e = torch.sum(b5_drift_torch(x2_end, xi, dom)[:, half:], dim=-1, keepdim=True) * inv_sqh
    v2_avg = (mu2_0 + 4.0 * mu2_m + mu2_e) / 6.0

    denom = torch.sqrt(eps * t0)

    def _ig_logp(dist: torch.Tensor, vn: torch.Tensor) -> torch.Tensor:
        z1 = (-dist + vn * t0) / denom
        z2 = (-dist - vn * t0) / denom
        lp1 = log_ndtr_torch(z1)
        lp2 = torch.clamp(2.0 * dist * vn / eps, max=80.0) + log_ndtr_torch(z2)
        return torch.clamp(torch.logaddexp(lp1, lp2), max=0.0)

    lp1 = _ig_logp(d1, v1_avg)
    lp2 = _ig_logp(d2, v2_avg)
    w1 = torch.clamp(-eps * lp1, min=0.0)
    w2 = torch.clamp(-eps * lp2, min=0.0)
    return torch.exp(lp1), torch.exp(lp2), w1, w2


def log_ndtr_torch(z: torch.Tensor) -> torch.Tensor:
    return torch.special.log_ndtr(z)


def sample_parameters_b5(
    n: int,
    domain: B5MultiChannelDomain,
    rng: np.random.Generator,
) -> np.ndarray:
    kappa = rng.uniform(domain.kappa_range[0], domain.kappa_range[1], size=n)
    delta = rng.uniform(domain.delta_range[0], domain.delta_range[1], size=n)
    eps = np.exp(rng.uniform(math.log(domain.eps_range[0]), math.log(domain.eps_range[1]), size=n))
    b_th = rng.uniform(domain.b_th_range[0], domain.b_th_range[1], size=n)
    return np.stack([kappa, delta, eps, b_th], axis=-1).astype(np.float32)


def normalize_params_b5(xi: torch.Tensor, domain: B5MultiChannelDomain) -> torch.Tensor:
    k0, k1 = domain.kappa_range
    d0, d1 = domain.delta_range
    e0, e1 = math.log(domain.eps_range[0]), math.log(domain.eps_range[1])
    b0, b1 = domain.b_th_range
    kn = 2.0 * (xi[:, 0:1] - k0) / (k1 - k0) - 1.0
    dn = 2.0 * (xi[:, 1:2] - d0) / (d1 - d0) - 1.0
    en = 2.0 * (torch.log(torch.clamp(xi[:, 2:3], min=1e-6)) - e0) / (e1 - e0) - 1.0
    bn = 2.0 * (xi[:, 3:4] - b0) / (b1 - b0) - 1.0
    return torch.cat([kn, dn, en, bn], dim=-1)


def subset_simulation_b5(
    x0: np.ndarray,
    t_horizon: float,
    xi: tuple[float, float, float, float] | np.ndarray,
    n_per_level: int = 8000,
    p0: float = 0.2,
    dt: float = 0.01,
    domain: B5MultiChannelDomain | None = None,
    seed: int = 42,
    max_levels: int = 12,
    continuity_correction: bool = True,
) -> dict[str, Any]:
    """Model-neutral Subset Simulation reference on B5 returning total P_f and channel split (P_1, P_2)."""
    x0_arr = np.asarray(x0, dtype=np.float64)
    d = x0_arr.shape[-1]
    half = d // 2
    dom = domain if domain is not None and domain.d == d else B5MultiChannelDomain(d=d)
    kappa, delta, eps, b_th = map(float, xi)
    sig_np = b5_sigma_np(d, dom.rho_corr)
    inv_sqh = 1.0 / math.sqrt(half)
    n_steps = int(round(t_horizon / dt))
    sq_eps_dt = math.sqrt(eps * dt)
    shift = 0.5826 * math.sqrt(eps * dt) if continuity_correction else 0.0
    b_eff = b_th - shift

    rng = np.random.default_rng(seed)

    def _rollout_scores(noise_z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Integrate trajectories from noise (N, n_steps, d) returning (max_s, hit_channel)."""
        n = noise_z.shape[0]
        x = np.broadcast_to(x0_arr[None, :], (n, d)).copy()
        max_sc = np.maximum(
            np.sum(x[:, :half], axis=1) * inv_sqh,
            np.sum(x[:, half:], axis=1) * inv_sqh,
        )
        ch = np.zeros(n, dtype=np.int64)  # 0=none, 1=Face1, 2=Face2
        alive = max_sc < b_eff
        for k in range(n_steps):
            if not np.any(alive):
                break
            idx = np.flatnonzero(alive)
            xa = x[idx]
            f_val = b5_drift_np(xa, kappa, delta, dom)
            xn = xa + f_val * dt + sq_eps_dt * (noise_z[idx, k, :] @ sig_np.T)
            x[idx] = xn
            s1 = np.sum(xn[:, :half], axis=1) * inv_sqh
            s2 = np.sum(xn[:, half:], axis=1) * inv_sqh
            sc = np.maximum(s1, s2)
            max_sc[idx] = np.maximum(max_sc[idx], sc)
            newly = sc >= b_eff
            if np.any(newly):
                h_idx = idx[newly]
                ch[h_idx] = np.where(s1[newly] >= s2[newly], 1, 2)
                alive[h_idx] = False
        return max_sc, ch

    # Use PyTorch vectorized fast path for Subset Simulation
    dev = torch.device("cpu")
    sig_t = torch.tensor(sig_np, dtype=torch.float32, device=dev)
    xi_t = torch.tensor([[kappa, delta, eps, b_th]], dtype=torch.float32, device=dev)
    x0_t = torch.tensor(x0_arr, dtype=torch.float32, device=dev)
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)

    def _sim_torch(z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n = z.shape[0]
        x = x0_t.unsqueeze(0).expand(n, d).clone()
        s1 = x[:, :half].sum(dim=-1) * inv_sqh
        s2 = x[:, half:].sum(dim=-1) * inv_sqh
        max_sc = torch.maximum(s1, s2)
        hit_ch = torch.zeros(n, dtype=torch.int64)
        hit_t = torch.full((n,), -1.0, dtype=torch.float32)
        alive = max_sc < b_eff
        xi_b = xi_t.expand(n, 4)
        sq_t = math.sqrt(eps * dt)
        for k in range(n_steps):
            if not bool(alive.any().item()):
                break
            idx = torch.nonzero(alive, as_tuple=False).squeeze(-1)
            xa = x[idx]
            fn = b5_drift_torch(xa, xi_b[idx], dom)
            xn = xa + fn * dt + sq_t * (z[idx, k] @ sig_t.T)
            x[idx] = xn
            s1n = xn[:, :half].sum(dim=-1) * inv_sqh
            s2n = xn[:, half:].sum(dim=-1) * inv_sqh
            scn = torch.maximum(s1n, s2n)
            max_sc[idx] = torch.maximum(max_sc[idx], scn)
            newly = scn >= b_eff
            if bool(newly.any().item()):
                h_idx = idx[newly]
                hit_ch[h_idx] = torch.where(s1n[newly] >= s2n[newly], 1, 2)
                hit_t[h_idx] = float((k + 1) * dt)
                alive[h_idx] = False
        return max_sc, hit_ch, hit_t

    z = torch.randn((n_per_level, n_steps, d), generator=gen, dtype=torch.float32)
    scores, chs, hts = _sim_torch(z)
    total_rollouts = n_per_level

    pf_est = 1.0
    rel_var_sum = 0.0
    nc = max(1, int(round(p0 * n_per_level)))
    for _lvl in range(max_levels):
        n_hit = int((scores >= b_eff).sum().item())
        if n_hit >= nc:
            p_last = n_hit / float(n_per_level)
            pf_est *= p_last
            rel_var_sum += (1.0 - p_last) / max(n_hit, 1)
            hit_m = scores >= b_eff
            ch_hit = chs[hit_m].numpy()
            ht_hit = hts[hit_m].numpy()
            f1_frac = float(np.mean(ch_hit == 1)) if len(ch_hit) > 0 else float("nan")
            return {
                "pf_sus": float(pf_est),
                "se_sus": float(pf_est * math.sqrt(rel_var_sum)),
                "rel_se": float(math.sqrt(rel_var_sum)),
                "face1_frac": f1_frac,
                "pf_face1": float(pf_est * f1_frac) if math.isfinite(f1_frac) else 0.0,
                "pf_face2": float(pf_est * (1.0 - f1_frac)) if math.isfinite(f1_frac) else 0.0,
                "hit_times": ht_hit,
                "hit_channels": ch_hit,
                "total_rollouts": int(total_rollouts),
            }
        order = torch.argsort(scores, descending=True)
        thr = float(scores[order[nc - 1]].item())
        pf_est *= p0
        rel_var_sum += (1.0 - p0) / max(nc, 1)
        seed_idx = order[:nc]
        z_seeds = z[seed_idx]
        s_seeds = scores[seed_idx]
        c_seeds = chs[seed_idx]
        t_seeds = hts[seed_idx]

        # Modified Metropolis algorithm with rho = 0.65 correlation update
        n_chain = n_per_level // nc
        new_z = torch.empty((n_per_level, n_steps, d), dtype=torch.float32)
        new_s = torch.empty(n_per_level, dtype=torch.float32)
        new_c = torch.empty(n_per_level, dtype=torch.int64)
        new_t = torch.empty(n_per_level, dtype=torch.float32)

        cur_z = z_seeds.clone()
        cur_s = s_seeds.clone()
        cur_c = c_seeds.clone()
        cur_t = t_seeds.clone()
        for step_m in range(n_chain):
            start = step_m * nc
            end = start + nc
            new_z[start:end] = cur_z
            new_s[start:end] = cur_s
            new_c[start:end] = cur_c
            new_t[start:end] = cur_t
            if step_m + 1 < n_chain:
                prop = 0.60 * cur_z + 0.80 * torch.randn_like(cur_z)
                ps, pc, pt = _sim_torch(prop)
                total_rollouts += nc
                acc = ps >= thr
                cur_z = torch.where(acc[:, None, None], prop, cur_z)
                cur_s = torch.where(acc, ps, cur_s)
                cur_c = torch.where(acc, pc, cur_c)
                cur_t = torch.where(acc, pt, cur_t)
        # Handle remainder if n_per_level not divisible by nc
        if n_chain * nc < n_per_level:
            rem = n_per_level - n_chain * nc
            new_z[n_chain * nc:] = cur_z[:rem]
            new_s[n_chain * nc:] = cur_s[:rem]
            new_c[n_chain * nc:] = cur_c[:rem]
            new_t[n_chain * nc:] = cur_t[:rem]
        z, scores, chs, hts = new_z, new_s, new_c, new_t

    return {
        "pf_sus": 0.0,
        "se_sus": 0.0,
        "rel_se": float("nan"),
        "face1_frac": float("nan"),
        "pf_face1": 0.0,
        "pf_face2": 0.0,
        "hit_times": np.array([], dtype=np.float32),
        "hit_channels": np.array([], dtype=np.int64),
        "total_rollouts": int(total_rollouts),
    }


def girsanov_is_b5(
    x0: np.ndarray,
    t_horizon: float,
    xi: tuple[float, float, float, float] | np.ndarray,
    grad_v_fn: Callable[[np.ndarray, float], np.ndarray],
    n_samples: int = 1000,
    dt: float = 0.01,
    domain: B5MultiChannelDomain | None = None,
    seed: int = 42,
    continuity_correction: bool = True,
    return_hit_times: bool = False,
) -> dict[str, Any]:
    """Full d-dimensional Gobet-shifted Girsanov IS for B5 returning total & per-face probabilities."""
    x0_arr = np.asarray(x0, dtype=np.float64)
    d = x0_arr.shape[-1]
    half = d // 2
    dom = domain if domain is not None and domain.d == d else B5MultiChannelDomain(d=d)
    sig_np = b5_sigma_np(d, dom.rho_corr)
    kappa, delta, eps, b_th = map(float, xi)
    rng = np.random.default_rng(seed)

    inv_sqh = 1.0 / math.sqrt(half)
    inv_sq_eps = 1.0 / math.sqrt(eps)
    sq_eps = math.sqrt(eps)
    sq_dt = math.sqrt(dt)
    sq_eps_dt = math.sqrt(eps * dt)
    n_steps = int(round(t_horizon / dt))
    b_eff = b_th - (0.5826 * math.sqrt(eps * dt) if continuity_correction else 0.0)

    if x0_arr.ndim == 1:
        x = np.broadcast_to(x0_arr[None, :], (n_samples, d)).copy()
    else:
        x = x0_arr.copy()

    s1_0 = np.sum(x[:, :half], axis=1) * inv_sqh
    s2_0 = np.sum(x[:, half:], axis=1) * inv_sqh
    alive = (s1_0 < b_eff) & (s2_0 < b_eff)
    hit = ~alive
    hit_ch = np.where(hit, np.where(s1_0 >= s2_0, 1, 2), 0)
    hit_time = np.where(hit, 0.0, np.nan)
    log_w = np.zeros(n_samples, dtype=np.float64)

    for k in range(n_steps):
        if not np.any(alive):
            break
        idx = np.flatnonzero(alive)
        xa = x[idx]
        t_rem = max(dom.t_min, t_horizon - k * dt)
        grad_v = np.asarray(grad_v_fn(xa, t_rem), dtype=np.float64)
        u = np.clip(-inv_sq_eps * (grad_v @ sig_np), -12.0, 12.0)

        eta = rng.standard_normal((len(idx), d))
        log_w[idx] += -np.sum(u * eta, axis=1) * sq_dt - 0.5 * np.sum(u * u, axis=1) * dt
        f_val = b5_drift_np(xa, kappa, delta, dom)
        x_next = xa + (f_val + sq_eps * (u @ sig_np.T)) * dt + sq_eps_dt * (eta @ sig_np.T)
        x[idx] = x_next

        s1 = np.sum(x_next[:, :half], axis=1) * inv_sqh
        s2 = np.sum(x_next[:, half:], axis=1) * inv_sqh
        newly = (s1 >= b_eff) | (s2 >= b_eff)
        if np.any(newly):
            h_idx = idx[newly]
            hit[h_idx] = True
            hit_ch[h_idx] = np.where(s1[newly] >= s2[newly], 1, 2)
            hit_time[h_idx] = (k + 1) * dt
            alive[h_idx] = False

    if np.any(hit):
        lw_hit = log_w[hit]
        max_lw = float(np.max(lw_hit))
        weights = np.where(hit, np.exp(np.clip(log_w, -700.0, 50.0)), 0.0)
        pf_is = float(np.mean(weights))
        var_is = float(np.var(weights, ddof=1)) if n_samples > 1 else 0.0
        m1 = float(np.sum(np.exp(np.clip(lw_hit - max_lw, -700.0, 0.0))))
        m2 = float(np.sum(np.exp(np.clip(2.0 * (lw_hit - max_lw), -700.0, 0.0))))
        ess_pct = float(100.0 * (m1 * m1) / (n_samples * max(m2, 1e-30)))
        pf1 = float(np.mean(np.where(hit_ch == 1, weights, 0.0)))
        pf2 = float(np.mean(np.where(hit_ch == 2, weights, 0.0)))
        face1_frac = pf1 / max(pf_is, 1e-300)
    else:
        weights = np.zeros(n_samples, dtype=np.float64)
        pf_is, var_is, ess_pct, pf1, pf2, face1_frac = 0.0, 0.0, 0.0, 0.0, 0.0, float("nan")
    se_is = float(math.sqrt(var_is / n_samples))
    out: dict[str, Any] = {
        "pf_is": pf_is,
        "se_is": se_is,
        "rel_se": se_is / max(pf_is, 1e-300),
        "ess_pct": ess_pct,
        "hit_rate_tilted": float(np.mean(hit)),
        "pf_face1": pf1,
        "pf_face2": pf2,
        "face1_frac": face1_frac,
    }
    if return_hit_times:
        out["hit_times"] = hit_time[hit]
        out["hit_weights"] = weights[hit]
        out["hit_channels"] = hit_ch[hit]
    return out
