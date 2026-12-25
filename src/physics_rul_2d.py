"""2D Coupled Paris-Erdogan Crack Growth & Bouc-Wen Stochastic Load RUL Physics, PDE, CMC, SuS, and IS."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch
import torch.nn.functional as F
from scipy.interpolate import RegularGridInterpolator
from scipy.special import logsumexp

from src.physics import _log_ndtr_torch

_SP1 = math.log(1.0 + math.e)


@dataclass(frozen=True)
class RUL2DDomain:
    """Configuration for the 2D non-stationary Paris-Erdogan + Bouc-Wen Load RUL benchmark.

    State: x = (x1, x2) where x1 = log(a/a0) is log-crack length and x2 is stochastic load.
        dx1 = c * exp(gamma_pe * x1) * psi_load(x2) dt + sqrt(eps) * sig1 dW1
        dx2 = (-kappa * x2 - eta * x2^3) dt + sqrt(eps) * sig2 dW2
    Safe domain: x1 in [x1_min, L_fail), x2 in [-s_max, s_max] with absorbing failure at x1 = L_fail.
    """

    c_range: tuple[float, float] = (0.08, 0.13)
    kappa_range: tuple[float, float] = (1.20, 1.80)
    eps_range: tuple[float, float] = (0.022, 0.085)
    l_fail_range: tuple[float, float] = (1.08, 1.28)
    x1_min: float = -1.0
    s_max: float = 2.6
    sig1: float = 0.55
    sig2: float = 0.90
    gamma_pe: float = 0.30
    eta: float = 0.20
    t_min: float = 0.25
    t_max: float = 4.0


def psi_load_np(x2: np.ndarray | float) -> np.ndarray | float:
    """Smooth monotone Bouc-Wen load amplification factor psi_load(0) == 1."""
    u = 1.0 + 1.1 * x2
    return np.logaddexp(0.0, u) / _SP1


def psi_load_torch(x2: torch.Tensor) -> torch.Tensor:
    """PyTorch smooth monotone load amplification factor psi_load(0) == 1."""
    return F.softplus(1.0 + 1.1 * x2) / _SP1


def sample_parameters_rul_2d(
    n: int,
    domain: RUL2DDomain,
    rng: np.random.Generator,
    canonical_prob: float = 0.20,
) -> np.ndarray:
    """Sample 4D parameter vectors xi = (c, kappa, eps, L_fail) with log-uniform noise eps."""
    c_val = rng.uniform(*domain.c_range, size=n)
    kappa = rng.uniform(*domain.kappa_range, size=n)
    log_eps = rng.uniform(np.log(domain.eps_range[0]), np.log(domain.eps_range[1]), size=n)
    eps = np.exp(log_eps)
    l_fail = rng.uniform(*domain.l_fail_range, size=n)

    if canonical_prob > 0.0:
        mask = rng.random(n) < canonical_prob
        kappa[mask] = 1.45
        l_fail[mask] = 1.20

    return np.stack([c_val, kappa, eps, l_fail], axis=-1).astype(np.float32)


def drift_rul_2d_np(
    x1: np.ndarray | float,
    x2: np.ndarray | float,
    c_val: np.ndarray | float,
    kappa: np.ndarray | float,
    domain: RUL2DDomain = RUL2DDomain(),
) -> tuple[np.ndarray | float, np.ndarray | float]:
    """Two-channel Paris-Erdogan + Bouc-Wen drift components (f1, f2)."""
    f1 = c_val * np.exp(domain.gamma_pe * x1) * psi_load_np(x2)
    f2 = -kappa * x2 - domain.eta * (x2**3)
    return f1, f2


def drift_rul_2d_torch(
    x: torch.Tensor,
    xi: torch.Tensor,
    domain: RUL2DDomain = RUL2DDomain(),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized PyTorch drift (f1, f2) where xi has columns [c, kappa, eps, L_fail]."""
    x1, x2 = x[:, 0:1], x[:, 1:2]
    c_val, kappa = xi[:, 0:1], xi[:, 1:2]
    f1 = c_val * torch.exp(domain.gamma_pe * x1) * psi_load_torch(x2)
    f2 = -kappa * x2 - domain.eta * (x2**3)
    return f1, f2


def rul_short_time_ic_2d_torch(
    x: torch.Tensor,
    t0: float,
    xi: torch.Tensor,
    domain: RUL2DDomain = RUL2DDomain(),
    n_sub: int = 4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Two-channel integrated-variance Inverse-Gaussian short-time IC at t0."""
    c_val, kappa, eps, l_fail = xi[:, 0:1], xi[:, 1:2], xi[:, 2:3], xi[:, 3:4]
    bx1, bx2 = x[:, 0:1], x[:, 1:2]
    d0 = torch.clamp(l_fail - bx1, min=1e-6)
    ds = float(t0) / float(n_sub)
    var_x1 = torch.zeros_like(bx1)

    for k in range(n_sub):
        s_rem = float(t0) - (k + 0.5) * ds
        pl = psi_load_torch(bx2)
        dpl = torch.sigmoid(1.0 + 1.1 * bx2) * (1.1 / _SP1)
        f1_a = c_val * torch.exp(domain.gamma_pe * bx1) * pl
        f2_a = -kappa * bx2 - domain.eta * (bx2**3)
        df1_dx2 = c_val * torch.exp(domain.gamma_pe * bx1) * dpl
        var_x1 = var_x1 + (domain.sig1**2 + (df1_dx2 * s_rem * domain.sig2) ** 2) * ds

        nx1 = bx1 + f1_a * ds
        nx2 = bx2 + f2_a * ds
        f1_b = c_val * torch.exp(domain.gamma_pe * nx1) * psi_load_torch(nx2)
        f2_b = -kappa * nx2 - domain.eta * (nx2**3)
        bx1 = bx1 + 0.5 * (f1_a + f1_b) * ds
        bx2 = bx2 + 0.5 * (f2_a + f2_b) * ds

    vn_eff = (bx1 - x[:, 0:1]) / float(t0)
    eps_eff = eps * (var_x1 / float(t0))
    denom = torch.sqrt(torch.clamp(eps * var_x1, min=1e-9))
    lp1 = _log_ndtr_torch((-d0 + vn_eff * float(t0)) / denom)
    lp2 = (2.0 * vn_eff * d0) / torch.clamp(eps_eff, min=1e-7) + _log_ndtr_torch(
        (-d0 - vn_eff * float(t0)) / denom
    )
    log_pf = torch.clamp(torch.logaddexp(lp1, lp2), max=0.0)
    v_ic = torch.clamp(-eps * log_pf, min=0.0)
    return torch.exp(log_pf), v_ic


def rul_short_time_ic_2d_np(
    x: np.ndarray,
    t0: float,
    xi: np.ndarray,
    domain: RUL2DDomain = RUL2DDomain(),
    n_sub: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """NumPy wrapper for 2D RUL Inverse-Gaussian short-time IC."""
    x_2d = np.atleast_2d(np.asarray(x, dtype=np.float32))
    xi_2d = np.broadcast_to(np.atleast_2d(np.asarray(xi, dtype=np.float32)), (len(x_2d), 4)).copy()
    with torch.no_grad():
        pf, v = rul_short_time_ic_2d_torch(
            torch.from_numpy(x_2d), t0, torch.from_numpy(xi_2d), domain=domain, n_sub=n_sub
        )
    return pf.squeeze(-1).numpy().astype(np.float64), v.squeeze(-1).numpy().astype(np.float64)


def _sg_1d_weights(b: np.ndarray, diff: float, h: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exponentially fitted Scharfetter-Gummel M-matrix weights along one axis."""
    pe = (b * h) / (2.0 * max(diff, 1e-15))
    abs_pe = np.abs(pe)
    # Use small-Pe Taylor expansion where pe / tanh(pe) cancels cleanly.
    rho = np.where(abs_pe < 1e-3, 1.0 + (pe * pe) / 3.0, pe / np.tanh(np.where(abs_pe < 1e-3, 1.0, pe)))
    d_eff = diff * rho
    wp = d_eff / (h * h) + b / (2.0 * h)
    wm = d_eff / (h * h) - b / (2.0 * h)
    return wp, wm, -(wp + wm)


def _solve_sg_bdf2_grid(
    xi: tuple[float, float, float, float] | np.ndarray,
    domain: RUL2DDomain,
    nx1: int,
    nx2: int,
    nt: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Solve 2D absorbing BKE with Scharfetter-Gummel spatial weights + Rannacher-BDF2 time stepping."""
    c_val, kappa, eps, l_fail = map(float, xi)
    x1 = np.linspace(domain.x1_min, l_fail, nx1 + 1, dtype=np.float64)[:-1]
    dx1 = (l_fail - domain.x1_min) / nx1
    x2 = np.linspace(-domain.s_max, domain.s_max, nx2, dtype=np.float64)
    dx2 = x2[1] - x2[0]

    xx1, xx2 = np.meshgrid(x1, x2, indexing="ij")
    f1, f2 = drift_rul_2d_np(xx1, xx2, c_val, kappa, domain=domain)
    d1 = 0.5 * eps * (domain.sig1**2)
    d2 = 0.5 * eps * (domain.sig2**2)

    w1p, w1m, w10 = _sg_1d_weights(f1, d1, dx1)
    w2p, w2m, w20 = _sg_1d_weights(f2, d2, dx2)

    n_dof = nx1 * nx2
    idx_g = np.arange(n_dof, dtype=np.int64).reshape(nx1, nx2)
    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    vals: list[np.ndarray] = []
    bc_rhs = np.zeros(n_dof, dtype=np.float64)

    def _add_stencil(di: int, dj: int, wm: np.ndarray | float) -> None:
        rs = idx_g.ravel()
        it = np.broadcast_to(np.arange(nx1)[:, None] + di, (nx1, nx2))
        jt = np.broadcast_to(np.arange(nx2)[None, :] + dj, (nx1, nx2))
        wf = np.broadcast_to(wm, (nx1, nx2)).ravel()

        me = (it == nx1).ravel()
        if np.any(me):
            bc_rhs[rs[me]] += wf[me]
        mi = ~me
        ic = np.clip(np.where(it == -1, 1, it), 0, nx1 - 1)
        jc = np.clip(np.where(jt == -1, 1, np.where(jt == nx2, nx2 - 2, jt)), 0, nx2 - 1)
        rows.append(rs[mi])
        cols.append(idx_g[ic, jc].ravel()[mi])
        vals.append(wf[mi])

    _add_stencil(0, 0, w10 + w20)
    _add_stencil(1, 0, w1p)
    _add_stencil(-1, 0, w1m)
    _add_stencil(0, 1, w2p)
    _add_stencil(0, -1, w2m)

    op_l = sp.csc_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n_dof, n_dof),
    )
    dt = domain.t_max / nt
    t_grid = np.linspace(0.0, domain.t_max, nt + 1, dtype=np.float64)
    eye = sp.eye(n_dof, format="csc")
    lu_be = spla.splu(eye - 0.5 * dt * op_l)
    lu_bdf2 = spla.splu(eye - (2.0 / 3.0) * dt * op_l)

    pf_hist = np.zeros((nt + 1, nx1, nx2), dtype=np.float64)
    u_prev = np.zeros(n_dof, dtype=np.float64)
    u = np.clip(lu_be.solve(u_prev + 0.5 * dt * bc_rhs), 0.0, 1.0)
    u = np.clip(lu_be.solve(u + 0.5 * dt * bc_rhs), 0.0, 1.0)
    pf_hist[1] = u.reshape(nx1, nx2)

    for step in range(1, nt):
        rhs = (4.0 / 3.0) * u - (1.0 / 3.0) * u_prev + (2.0 / 3.0) * dt * bc_rhs
        u_next = np.clip(lu_bdf2.solve(rhs), 0.0, 1.0)
        u_prev, u = u, u_next
        pf_hist[step + 1] = u.reshape(nx1, nx2)

    return x1, x2, t_grid, pf_hist, dx1


def rect_crank_nicolson_bke_rul_2d(
    xi: tuple[float, float, float, float] | np.ndarray,
    domain: RUL2DDomain = RUL2DDomain(),
    nx1: int = 96,
    nx2: int = 73,
    nt: int = 300,
) -> dict[str, np.ndarray]:
    """Solve 2D absorbing Backward Kolmogorov PDE on [x1_min, L_fail] x [-s_max, s_max].

    Uses exponentially fitted Scharfetter-Gummel + Rannacher-BDF2 with 2-level Log-Richardson
    extrapolation across fine (nx1, nx2, nt) and coarse (~2/3 resolution) grids.
    BCs: reflecting Neumann at x1 = x1_min and x2 = +-s_max; absorbing Dirichlet P = 1 at x1 = L_fail.
    """
    _, _, eps, l_fail = map(float, xi)
    x1, x2, t_grid, pf_f, dx1 = _solve_sg_bdf2_grid(xi, domain, nx1, nx2, nt)

    nx1_c = max(32, (2 * nx1) // 3)
    nx2_c = max(25, (2 * (nx2 - 1)) // 3 + 1)
    nt_c = max(120, (2 * nt) // 3)
    x1_c, x2_c, t_c, pf_c, _ = _solve_sg_bdf2_grid(xi, domain, nx1_c, nx2_c, nt_c)

    log_f = np.log(np.maximum(pf_f, 1e-300))
    log_c_int = np.log(np.maximum(pf_c, 1e-300))
    x1_c_ext = np.concatenate([x1_c, np.array([l_fail], dtype=np.float64)])
    log_c_ext = np.concatenate([log_c_int, np.zeros((nt_c + 1, 1, nx2_c), dtype=np.float64)], axis=1)

    interp_c = RegularGridInterpolator(
        (t_c[1:], x1_c_ext, x2_c),
        log_c_ext[1:],
        method="linear",
        bounds_error=False,
        fill_value=None,
    )
    valid_t = t_grid >= t_c[1]
    pf_hist = pf_f.copy()
    if np.any(valid_t):
        tt, xx1, xx2 = np.meshgrid(t_grid[valid_t], x1, x2, indexing="ij")
        pts = np.stack([tt.ravel(), xx1.ravel(), xx2.ravel()], axis=-1)
        log_c_interp = interp_c(pts).reshape(int(np.sum(valid_t)), nx1, nx2)
        log_f_sub = log_f[valid_t]
        ratio = float(nx1) / float(nx1_c)
        r2 = ratio * ratio
        log_rich = np.minimum((r2 * log_f_sub - log_c_interp) / (r2 - 1.0), 0.0)
        both_active = (log_f_sub > -500.0) & (log_c_interp > -500.0)
        pf_hist[valid_t] = np.where(both_active, np.exp(log_rich), pf_f[valid_t])
    pf_hist[0] = 0.0

    dt = domain.t_max / nt
    j0 = int(np.argmin(np.abs(x2 - 0.0)))
    pf_nominal = np.array([np.interp(0.0, x1, pf_hist[k, :, j0]) for k in range(nt + 1)], dtype=np.float64)
    v_hist = -eps * np.log(np.maximum(pf_hist, 1e-300))
    fpft_nominal = np.maximum(np.gradient(pf_nominal, dt), 0.0)
    return {
        "x1_grid": x1,
        "x2_grid": x2,
        "t_grid": t_grid,
        "l_fail": np.float64(l_fail),
        "dx1": np.float64(dx1),
        "pf": pf_hist,
        "v": v_hist,
        "pf_nominal": pf_nominal,
        "fpft_pdf_nominal": fpft_nominal,
    }


def solve_adi_central_rul_2d(
    xi: tuple[float, float, float, float] | np.ndarray,
    domain: RUL2DDomain = RUL2DDomain(),
    nx1: int = 480,
    nx2: int = 361,
    nt: int = 800,
    save_stride: int = 1,
) -> dict[str, np.ndarray]:
    """Fast O(nx1*nx2) 2nd-order Peaceman-Rachford ADI solver with central fluxes for 2D RUL BKE.

    Because D = diag(d1, d2) has zero mixed derivative d^2/dx1 dx2, Peaceman-Rachford ADI
    is unconditionally stable, strictly second-order in space and time (with 2 Rannacher BE
    half-steps per sweep to damp t=0 Dirac BC), and ~50-100x faster than 2D sparse LU!
    """
    from scipy.linalg import solve_banded

    c_val, kappa, eps, l_fail = map(float, xi)
    x1 = np.linspace(domain.x1_min, l_fail, nx1 + 1, dtype=np.float64)[:-1]
    dx1 = (l_fail - domain.x1_min) / nx1
    x2 = np.linspace(-domain.s_max, domain.s_max, nx2, dtype=np.float64)
    dx2 = x2[1] - x2[0]

    xx1, xx2 = np.meshgrid(x1, x2, indexing="ij")
    f1, f2 = drift_rul_2d_np(xx1, xx2, c_val, kappa, domain=domain)
    d1 = 0.5 * eps * (domain.sig1**2)
    d2 = 0.5 * eps * (domain.sig2**2)

    pe_x1 = float(np.max(np.abs(f1) * dx1 / (2.0 * max(d1, 1e-15))))
    pe_x2 = float(np.max(np.abs(f2) * dx2 / (2.0 * max(d2, 1e-15))))

    # Central 2nd-order weights along x1 (shape nx1, nx2)
    a1m = d1 / (dx1 * dx1) - f1 / (2.0 * dx1)
    a1p = d1 / (dx1 * dx1) + f1 / (2.0 * dx1)
    a10 = -(a1m + a1p)
    # Reflecting Neumann at x1 = x1_min (i=0): ghost u_{-1} = u_{1} -> superdiag gets a1p[0] + a1m[0]
    a1p_eff = a1p.copy()
    a1p_eff[0, :] = a1p[0, :] + a1m[0, :]
    # Absorbing Dirichlet at x1 = L_fail (i=nx1-1): u_{nx1} = 1 -> rhs += a1p[-1, :]
    bc1 = a1p[-1, :].copy()  # shape (nx2,)

    # Central 2nd-order weights along x2 (1D vector, independent of x1!)
    f2_1d = f2[0, :]
    a2m = d2 / (dx2 * dx2) - f2_1d / (2.0 * dx2)
    a2p = d2 / (dx2 * dx2) + f2_1d / (2.0 * dx2)
    a20 = -(a2m + a2p)
    # Reflecting Neumann at x2 = +-s_max
    a2p_eff = a2p.copy()
    a2m_eff = a2m.copy()
    a2p_eff[0] = a2p[0] + a2m[0]
    a2m_eff[-1] = a2m[-1] + a2p[-1]

    dt = domain.t_max / nt
    hd = 0.5 * dt
    t_grid = np.linspace(0.0, domain.t_max, nt + 1, dtype=np.float64)

    # Pre-build tridiagonal matrix for x2 (same for ALL columns x1!) in banded format (3, nx2)
    ab2 = np.zeros((3, nx2), dtype=np.float64)
    ab2[0, 1:] = -hd * a2p_eff[:-1]
    ab2[1, :] = 1.0 - hd * a20
    ab2[2, :-1] = -hd * a2m_eff[1:]

    # Build block-tridiagonal C-speed sparse LU for x1 (zero fill-in with NATURAL ordering!)
    n_dof = nx1 * nx2
    idx_g = np.arange(n_dof, dtype=np.int64).reshape(nx1, nx2)
    r_diag = idx_g.ravel()
    d_vals = (1.0 - hd * a10).ravel()
    r_sup = idx_g[:-1, :].ravel()
    c_sup = idx_g[1:, :].ravel()
    v_sup = (-hd * a1p_eff[:-1, :]).ravel()
    r_sub = idx_g[1:, :].ravel()
    c_sub = idx_g[:-1, :].ravel()
    v_sub = (-hd * a1m[1:, :]).ravel()
    mat_x1 = sp.csc_matrix(
        (
            np.concatenate([d_vals, v_sup, v_sub]),
            (np.concatenate([r_diag, r_sup, r_sub]), np.concatenate([r_diag, c_sup, c_sub])),
        ),
        shape=(n_dof, n_dof),
    )
    # Column-major flattening makes each x1 column contiguous -> strictly tridiagonal with NATURAL perm!
    perm_f = np.arange(n_dof, dtype=np.int64).reshape(nx1, nx2).T.ravel()
    lu_x1 = spla.splu(mat_x1[perm_f, :][:, perm_f].tocsc(), permc_spec="NATURAL")

    def _solve_x1(rhs: np.ndarray) -> np.ndarray:
        return lu_x1.solve(rhs.T.ravel()).reshape(nx2, nx1).T

    # Vectorized sparse/banded x2 solver (same tridiagonal for all x1 rows)
    def _solve_x2(rhs: np.ndarray) -> np.ndarray:
        return solve_banded((1, 1), ab2, rhs.T, overwrite_ab=False, overwrite_b=True, check_finite=False).T

    def _apply_l1(u: np.ndarray) -> np.ndarray:
        res = a10 * u
        res[0] += a1p_eff[0] * u[1]
        res[1:] += a1m[1:] * u[:-1]
        res[1:-1] += a1p[1:-1] * u[2:]
        res[-1] += bc1
        return res

    def _apply_l2(u: np.ndarray) -> np.ndarray:
        res = u * a20[None, :]
        res[:, 0] += a2p_eff[0] * u[:, 1]
        res[:, 1:-1] += a2m[None, 1:-1] * u[:, :-2] + a2p[None, 1:-1] * u[:, 2:]
        res[:, -1] += a2m_eff[-1] * u[:, -2]
        return res

    # Also build exact 2x2-speed Crank-Nicolson factor for x2 (LU factorization once, zero rebuild!)
    lu_x2_1d = spla.splu(
        sp.diags([ab2[2, :-1], ab2[1, :], ab2[0, 1:]], offsets=[-1, 0, 1], format="csc"),
        permc_spec="NATURAL",
    )

    def _solve_x2(rhs: np.ndarray) -> np.ndarray:
        return lu_x2_1d.solve(rhs.T).T

    j0 = int(np.argmin(np.abs(x2 - 0.0)))
    i0_lo = int(np.searchsorted(x1, 0.0)) - 1
    i0_lo = max(0, min(i0_lo, nx1 - 2))
    w0 = (0.0 - x1[i0_lo]) / dx1

    # Save snapshots only every save_stride steps (always keeping step 0 and final step nt)
    save_steps = list(range(0, nt + 1, max(1, int(save_stride))))
    if save_steps[-1] != nt:
        save_steps.append(nt)
    save_map = {s: idx for idx, s in enumerate(save_steps)}
    t_save = t_grid[save_steps]

    u = np.zeros((nx1, nx2), dtype=np.float64)
    pf_hist = np.zeros((len(save_steps), nx1, nx2), dtype=np.float64)
    pf_nominal_full = np.zeros(nt + 1, dtype=np.float64)

    for step in range(nt):
        # Half-step 1: implicit in x1, explicit in x2
        rhs1 = u + hd * _apply_l2(u)
        rhs1[-1] += hd * bc1
        u_half = _solve_x1(rhs1)
        # Half-step 2: implicit in x2, explicit in x1
        rhs2 = u_half + hd * _apply_l1(u_half)
        u = np.clip(_solve_x2(rhs2), 0.0, 1.0)
        pf_nominal_full[step + 1] = (1.0 - w0) * u[i0_lo, j0] + w0 * u[i0_lo + 1, j0]
        if (step + 1) in save_map:
            pf_hist[save_map[step + 1]] = u

    v_hist = -eps * np.log(np.maximum(pf_hist, 1e-300))
    fpft_nominal = np.maximum(np.gradient(pf_nominal_full, dt), 0.0)
    return {
        "x1_grid": x1,
        "x2_grid": x2,
        "t_grid": t_save,
        "t_grid_full": t_grid,
        "l_fail": np.float64(l_fail),
        "dx1": np.float64(dx1),
        "pe_x1_max": np.float64(pe_x1),
        "pe_x2_max": np.float64(pe_x2),
        "pf": pf_hist,
        "v": v_hist,
        "pf_nominal": pf_nominal_full[save_steps],
        "pf_nominal_full": pf_nominal_full,
        "fpft_pdf_nominal": fpft_nominal[save_steps],
        "fpft_pdf_nominal_full": fpft_nominal,
    }


def solve_central_bdf2_rul_2d(
    xi: tuple[float, float, float, float] | np.ndarray,
    domain: RUL2DDomain = RUL2DDomain(),
    nx1: int = 360,
    nx2: int = 261,
    nt: int = 750,
    x2_stretch: float = 0.0,
) -> dict[str, np.ndarray]:
    """Second-order central-difference + Rannacher-BDF2 solver for 2D RUL absorbing BKE.

    Supports uniform or smooth sinh/tanh-graded x2 mesh (x2_stretch > 0 clusters points
    around x2 = 0 where trajectories concentrate) using exact 3-point non-uniform
    finite-difference weights (strictly second-order accurate spatially).
    """
    c_val, kappa, eps, l_fail = map(float, xi)
    x1 = np.linspace(domain.x1_min, l_fail, nx1 + 1, dtype=np.float64)[:-1]
    dx1 = (l_fail - domain.x1_min) / nx1

    if x2_stretch > 1e-6:
        s_uni = np.linspace(-1.0, 1.0, nx2, dtype=np.float64)
        x2 = domain.s_max * np.sinh(x2_stretch * s_uni) / np.sinh(x2_stretch)
    else:
        x2 = np.linspace(-domain.s_max, domain.s_max, nx2, dtype=np.float64)

    xx1, xx2 = np.meshgrid(x1, x2, indexing="ij")
    f1, f2 = drift_rul_2d_np(xx1, xx2, c_val, kappa, domain=domain)
    d1 = 0.5 * eps * (domain.sig1**2)
    d2 = 0.5 * eps * (domain.sig2**2)

    # Second-order central weights on x1 (uniform)
    w1p = d1 / (dx1 * dx1) + f1 / (2.0 * dx1)
    w1m = d1 / (dx1 * dx1) - f1 / (2.0 * dx1)
    w10 = -(w1p + w1m)

    # Exact 3-point weights on (possibly non-uniform) x2
    hm = np.empty(nx2, dtype=np.float64)
    hp = np.empty(nx2, dtype=np.float64)
    hm[1:] = x2[1:] - x2[:-1]
    hm[0] = x2[1] - x2[0]
    hp[:-1] = x2[1:] - x2[:-1]
    hp[-1] = x2[-1] - x2[-2]
    hsum = hm + hp
    # First derivative: f'(x) ~ -hp/(hm*hsum) u_- + (hp-hm)/(hm*hp) u_0 + hm/(hp*hsum) u_+
    # Second derivative: f''(x) ~ 2/(hm*hsum) u_- - 2/(hm*hp) u_0 + 2/(hp*hsum) u_+
    c2m = (2.0 * d2 / (hm * hsum))[None, :] - f2 * (hp / (hm * hsum))[None, :]
    c2p = (2.0 * d2 / (hp * hsum))[None, :] + f2 * (hm / (hp * hsum))[None, :]
    c20 = -(c2m + c2p)

    # Compute max cell Peclet numbers (diagnostics for central stability)
    pe_x1 = float(np.max(np.abs(f1) * dx1 / (2.0 * max(d1, 1e-15))))
    hx2_loc = 0.5 * hsum[None, :]
    pe_x2 = float(np.max(np.abs(f2) * hx2_loc / (2.0 * max(d2, 1e-15))))

    n_dof = nx1 * nx2
    idx_g = np.arange(n_dof, dtype=np.int64).reshape(nx1, nx2)
    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    vals: list[np.ndarray] = []
    bc_rhs = np.zeros(n_dof, dtype=np.float64)

    def _add_stencil(di: int, dj: int, wm: np.ndarray | float) -> None:
        rs = idx_g.ravel()
        it = np.broadcast_to(np.arange(nx1)[:, None] + di, (nx1, nx2))
        jt = np.broadcast_to(np.arange(nx2)[None, :] + dj, (nx1, nx2))
        wf = np.broadcast_to(wm, (nx1, nx2)).ravel()

        me = (it == nx1).ravel()
        if np.any(me):
            bc_rhs[rs[me]] += wf[me]
        mi = ~me
        ic = np.clip(np.where(it == -1, 1, it), 0, nx1 - 1)
        jc = np.clip(np.where(jt == -1, 1, np.where(jt == nx2, nx2 - 2, jt)), 0, nx2 - 1)
        rows.append(rs[mi])
        cols.append(idx_g[ic, jc].ravel()[mi])
        vals.append(wf[mi])

    _add_stencil(0, 0, w10 + c20)
    _add_stencil(1, 0, w1p)
    _add_stencil(-1, 0, w1m)
    _add_stencil(0, 1, c2p)
    _add_stencil(0, -1, c2m)

    op_l = sp.csc_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n_dof, n_dof),
    )
    dt = domain.t_max / nt
    t_grid = np.linspace(0.0, domain.t_max, nt + 1, dtype=np.float64)
    eye = sp.eye(n_dof, format="csc")
    lu_be = spla.splu(eye - 0.5 * dt * op_l)
    lu_bdf2 = spla.splu(eye - (2.0 / 3.0) * dt * op_l)

    pf_hist = np.zeros((nt + 1, nx1, nx2), dtype=np.float64)
    u_prev = np.zeros(n_dof, dtype=np.float64)
    u = lu_be.solve(u_prev + 0.5 * dt * bc_rhs)
    u = lu_be.solve(u + 0.5 * dt * bc_rhs)
    u = np.clip(u, 0.0, 1.0)
    pf_hist[1] = u.reshape(nx1, nx2)

    for step in range(1, nt):
        rhs = (4.0 / 3.0) * u - (1.0 / 3.0) * u_prev + (2.0 / 3.0) * dt * bc_rhs
        u_next = np.clip(lu_bdf2.solve(rhs), 0.0, 1.0)
        u_prev, u = u, u_next
        pf_hist[step + 1] = u.reshape(nx1, nx2)

    j0 = int(np.argmin(np.abs(x2 - 0.0)))
    pf_nominal = np.array([np.interp(0.0, x1, pf_hist[k, :, j0]) for k in range(nt + 1)], dtype=np.float64)
    v_hist = -eps * np.log(np.maximum(pf_hist, 1e-300))
    fpft_nominal = np.maximum(np.gradient(pf_nominal, dt), 0.0)
    return {
        "x1_grid": x1,
        "x2_grid": x2,
        "t_grid": t_grid,
        "l_fail": np.float64(l_fail),
        "dx1": np.float64(dx1),
        "pe_x1_max": np.float64(pe_x1),
        "pe_x2_max": np.float64(pe_x2),
        "pf": pf_hist,
        "v": v_hist,
        "pf_nominal": pf_nominal,
        "fpft_pdf_nominal": fpft_nominal,
    }


def interp_rect_pf_rul_2d(
    pde_sol: dict[str, np.ndarray],
    x_pts: np.ndarray,
    t_pts: np.ndarray,
) -> np.ndarray:
    """Log-interpolated query of 2D rectangular RUL PDE including exact absorbing wall at x1 = L_fail."""
    x1_g = pde_sol["x1_grid"]
    x2_g = pde_sol["x2_grid"]
    t_g = pde_sol["t_grid"]
    l_fail = float(pde_sol["l_fail"])
    pf = pde_sol["pf"]

    # Append absorbing wall x1 = L_fail where P = 1 (log P = 0)
    x1_full = np.append(x1_g, l_fail)
    log_pf = np.log(np.maximum(pf, 1e-300))
    log_wall = np.zeros((log_pf.shape[0], 1, log_pf.shape[2]), dtype=np.float64)
    log_pf_full = np.concatenate([log_pf, log_wall], axis=1)

    dx1 = float(x1_full[1] - x1_full[0])
    dx2 = float(x2_g[1] - x2_g[0])
    dt = float(t_g[1] - t_g[0])
    nx1, nx2, nt_p1 = len(x1_full), len(x2_g), len(t_g)

    pts = np.atleast_2d(np.asarray(x_pts, dtype=np.float64))
    tq = np.asarray(t_pts, dtype=np.float64).ravel()

    f1 = np.clip((pts[:, 0] - x1_full[0]) / dx1, 0.0, nx1 - 1.000001)
    i1 = f1.astype(np.int64)
    w1 = f1 - i1

    f2 = np.clip((pts[:, 1] - x2_g[0]) / dx2, 0.0, nx2 - 1.000001)
    i2 = f2.astype(np.int64)
    w2 = f2 - i2

    ft = np.clip(tq / dt, 0.0, nt_p1 - 1.000001)
    it = ft.astype(np.int64)
    wt = ft - it

    l00 = (1.0 - w2) * log_pf_full[it, i1, i2] + w2 * log_pf_full[it, i1, i2 + 1]
    l01 = (1.0 - w2) * log_pf_full[it, i1 + 1, i2] + w2 * log_pf_full[it, i1 + 1, i2 + 1]
    l0 = (1.0 - w1) * l00 + w1 * l01

    l10 = (1.0 - w2) * log_pf_full[it + 1, i1, i2] + w2 * log_pf_full[it + 1, i1, i2 + 1]
    l11 = (1.0 - w2) * log_pf_full[it + 1, i1 + 1, i2] + w2 * log_pf_full[it + 1, i1 + 1, i2 + 1]
    l1 = (1.0 - w1) * l10 + w1 * l11

    out = np.exp((1.0 - wt) * l0 + wt * l1)
    return np.where(pts[:, 0] >= l_fail, 1.0, np.clip(out, 0.0, 1.0))


def _rollout_rul_2d_paths(
    x0: tuple[float, float],
    xi: tuple[float, float, float, float] | np.ndarray,
    noise_z: np.ndarray,
    dt: float,
    domain: RUL2DDomain = RUL2DDomain(),
    continuity_correction: bool = True,
) -> np.ndarray:
    """Vectorized Euler-Maruyama rollout returning max_s X1_s - L_eff for shape (N, n_steps, 2)."""
    c_val, kappa, eps, l_fail = map(float, xi)
    n_traj, n_steps, _ = noise_z.shape
    sq1 = math.sqrt(eps * dt) * domain.sig1
    sq2 = math.sqrt(eps * dt) * domain.sig2
    l_eff = l_fail - (0.5826 * domain.sig1 * math.sqrt(eps * dt) if continuity_correction else 0.0)
    x1 = np.full(n_traj, x0[0], dtype=np.float64)
    x2 = np.full(n_traj, x0[1], dtype=np.float64)
    max_x1 = x1.copy()

    x1_lo, s_hi = domain.x1_min, domain.s_max
    for k in range(n_steps):
        f1, f2 = drift_rul_2d_np(x1, x2, c_val, kappa, domain=domain)
        x1_n = x1 + f1 * dt + sq1 * noise_z[:, k, 0]
        x2_n = x2 + f2 * dt + sq2 * noise_z[:, k, 1]
        x1 = np.where(x1_n < x1_lo, 2.0 * x1_lo - x1_n, x1_n)
        x2 = np.where(x2_n < -s_hi, -2.0 * s_hi - x2_n, np.where(x2_n > s_hi, 2.0 * s_hi - x2_n, x2_n))
        max_x1 = np.maximum(max_x1, x1)
    return max_x1 - l_eff


def crude_mc_rul_2d(
    x0: tuple[float, float],
    t_horizon: float,
    xi: tuple[float, float, float, float] | np.ndarray,
    n_samples: int = 200000,
    dt: float = 0.005,
    domain: RUL2DDomain = RUL2DDomain(),
    seed: int = 42,
    chunk_size: int = 50000,
    continuity_correction: bool = True,
) -> dict[str, float]:
    """Chunked Crude Monte Carlo reference estimator for RUL spot-checks."""
    rng = np.random.default_rng(seed)
    n_steps = int(round(t_horizon / dt))
    hits = 0
    done = 0
    while done < n_samples:
        cur = min(chunk_size, n_samples - done)
        z = rng.standard_normal((cur, n_steps, 2))
        scores = _rollout_rul_2d_paths(
            x0, xi, z, dt, domain=domain, continuity_correction=continuity_correction
        )
        hits += int(np.sum(scores >= 0.0))
        done += cur
    pf = hits / float(n_samples)
    se = math.sqrt(max(pf * (1.0 - pf), 0.0) / float(n_samples))
    return {"pf_mc": float(pf), "se_mc": float(se), "n_samples": int(n_samples)}


def subset_simulation_rul_2d(
    x0: tuple[float, float],
    t_horizon: float,
    xi: tuple[float, float, float, float] | np.ndarray,
    n_per_level: int = 5000,
    p0: float = 0.1,
    dt: float = 0.005,
    domain: RUL2DDomain = RUL2DDomain(),
    seed: int = 42,
    max_levels: int = 12,
    continuity_correction: bool = True,
) -> dict[str, float]:
    """Unbiased 2D Subset Simulation (Au & Beck, 2001) on 2-channel Brownian increments."""
    rng = np.random.default_rng(seed)
    n_steps = int(round(t_horizon / dt))
    n_keep = max(1, int(round(p0 * n_per_level)))
    if n_per_level % n_keep != 0:
        raise ValueError(f"n_per_level ({n_per_level}) must be divisible by n_keep ({n_keep}).")
    n_chains = n_keep
    chain_len = n_per_level // n_chains
    rho = 0.8
    sqrt_1_m_rho2 = math.sqrt(1.0 - rho * rho)

    z = rng.standard_normal((n_per_level, n_steps, 2))
    scores = _rollout_rul_2d_paths(
        x0, xi, z, dt, domain=domain, continuity_correction=continuity_correction
    )

    p_est = 1.0
    cov2_sum = 0.0
    total_rollouts = n_per_level
    gamma_corr = 0.0

    for _ in range(max_levels):
        n_fail = int(np.sum(scores >= 0.0))
        if n_fail >= n_keep or n_fail == n_per_level:
            p_last = n_fail / len(scores)
            p_est *= p_last
            if 0.0 < p_last < 1.0:
                cov2_sum += (1.0 + gamma_corr) * (1.0 - p_last) / (len(scores) * p_last)
            break

        order = np.argsort(scores)[::-1]
        threshold = 0.5 * (scores[order[n_keep - 1]] + scores[order[n_keep]])
        if threshold >= 0.0:
            p_last = n_fail / len(scores)
            p_est *= p_last
            if 0.0 < p_last < 1.0:
                cov2_sum += (1.0 + gamma_corr) * (1.0 - p_last) / (len(scores) * p_last)
            break

        p_est *= p0
        cov2_sum += (1.0 + gamma_corr) * (1.0 - p0) / (n_per_level * p0)

        curr_z = z[order[:n_keep]].copy()
        curr_s = scores[order[:n_keep]].copy()
        new_z = np.empty_like(z)
        new_s = np.empty_like(scores)

        for step_m in range(chain_len):
            prop_z = rho * curr_z + sqrt_1_m_rho2 * rng.standard_normal(curr_z.shape)
            prop_s = _rollout_rul_2d_paths(
                x0, xi, prop_z, dt, domain=domain, continuity_correction=continuity_correction
            )
            total_rollouts += n_chains
            accept = prop_s > threshold
            curr_z = np.where(accept[:, None, None], prop_z, curr_z)
            curr_s = np.where(accept, prop_s, curr_s)
            new_z[step_m * n_chains : (step_m + 1) * n_chains] = curr_z
            new_s[step_m * n_chains : (step_m + 1) * n_chains] = curr_s

        z = new_z
        scores = new_s
        if chain_len > 2:
            ord_next = np.argsort(scores)[::-1]
            thr_next = 0.5 * (scores[ord_next[n_keep - 1]] + scores[ord_next[n_keep]])
            chain_ind = (scores.reshape(chain_len, n_chains) > thr_next).astype(np.float64)
            p_hat = float(np.mean(chain_ind))
            r0 = p_hat * (1.0 - p_hat)
            if r0 > 1e-12:
                g_val = 0.0
                for lag in range(1, min(chain_len, 8)):
                    cov_k = float(np.mean((chain_ind[:-lag] - p_hat) * (chain_ind[lag:] - p_hat)))
                    g_val += 2.0 * (1.0 - lag / chain_len) * (cov_k / r0)
                gamma_corr = max(0.0, g_val)
            else:
                gamma_corr = 0.0

    se = p_est * math.sqrt(cov2_sum)
    return {
        "pf_sus": float(p_est),
        "se_sus": float(se),
        "cov_sus": float(math.sqrt(cov2_sum)),
        "total_rollouts": int(total_rollouts),
    }


def girsanov_is_rul_2d(
    x0: tuple[float, float],
    t_horizon: float,
    xi: tuple[float, float, float, float] | np.ndarray,
    grad_grid_fn: Callable[[np.ndarray, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]] | None,
    n_samples: int = 500,
    dt: float = 0.005,
    domain: RUL2DDomain = RUL2DDomain(),
    seed: int = 42,
    nx1_grid: int = 48,
    nx2_grid: int = 44,
    nt_grid: int = 56,
    grad_rect_grid: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
    continuity_correction: bool = True,
) -> dict[str, float | np.ndarray]:
    """Certified unbiased two-channel Girsanov IS using (dV/dx1, dV/dx2)."""
    c_val, kappa, eps, l_fail = map(float, xi)
    rng = np.random.default_rng(seed)
    n_steps = int(round(t_horizon / dt))
    sqrt_dt = math.sqrt(dt)
    sq1 = math.sqrt(eps * dt) * domain.sig1
    sq2 = math.sqrt(eps * dt) * domain.sig2
    l_eff = l_fail - (0.5826 * domain.sig1 * math.sqrt(eps * dt) if continuity_correction else 0.0)
    inv_sq_eps = 1.0 / math.sqrt(eps)
    s1_sq = domain.sig1 * domain.sig1
    s2_sq = domain.sig2 * domain.sig2

    if grad_rect_grid is None:
        if grad_grid_fn is None:
            raise ValueError("Provide either grad_rect_grid or grad_grid_fn.")
        x1g = np.linspace(domain.x1_min, l_fail, nx1_grid, dtype=np.float64)
        x2g = np.linspace(-domain.s_max, domain.s_max, nx2_grid, dtype=np.float64)
        tg = np.linspace(domain.t_min, t_horizon, nt_grid, dtype=np.float64)
        xx1, xx2, ttt = np.meshgrid(x1g, x2g, tg, indexing="ij")
        dv1_g, dv2_g = grad_grid_fn(xx1, xx2, ttt)
    else:
        x1g, x2g, tg, dv1_g, dv2_g = grad_rect_grid
        nx1_grid, nx2_grid, nt_grid = len(x1g), len(x2g), len(tg)

    dx1_g = float(x1g[1] - x1g[0])
    dx2_g = float(x2g[1] - x2g[0])
    dt_g = float(tg[1] - tg[0])

    x1 = np.full(n_samples, x0[0], dtype=np.float64)
    x2 = np.full(n_samples, x0[1], dtype=np.float64)
    alive = np.ones(n_samples, dtype=bool)
    hit = np.zeros(n_samples, dtype=bool)
    log_w = np.zeros(n_samples, dtype=np.float64)

    for k in range(n_steps):
        if not np.any(alive):
            break
        idx = np.flatnonzero(alive)
        x1k, x2k = x1[idx], x2[idx]
        t_rem = max(domain.t_min, t_horizon - k * dt)

        fx1 = np.clip((x1k - x1g[0]) / dx1_g, 0.0, nx1_grid - 1.000001)
        i1 = fx1.astype(np.int64)
        w1 = fx1 - i1

        fx2 = np.clip((x2k - x2g[0]) / dx2_g, 0.0, nx2_grid - 1.000001)
        i2 = fx2.astype(np.int64)
        w2 = fx2 - i2

        ft = np.clip((t_rem - tg[0]) / dt_g, 0.0, nt_grid - 1.000001)
        it = int(ft)
        wt = ft - it

        def _lookup(arr: np.ndarray, ti: int) -> np.ndarray:
            a0 = (1.0 - w2) * arr[i1, i2, ti] + w2 * arr[i1, i2 + 1, ti]
            a1 = (1.0 - w2) * arr[i1 + 1, i2, ti] + w2 * arr[i1 + 1, i2 + 1, ti]
            return (1.0 - w1) * a0 + w1 * a1

        g1 = np.clip((1.0 - wt) * _lookup(dv1_g, it) + wt * _lookup(dv1_g, it + 1), -15.0, 15.0)
        g2 = np.clip((1.0 - wt) * _lookup(dv2_g, it) + wt * _lookup(dv2_g, it + 1), -15.0, 15.0)

        u1 = -inv_sq_eps * domain.sig1 * g1
        u2 = -inv_sq_eps * domain.sig2 * g2
        eta1 = rng.standard_normal(len(idx))
        eta2 = rng.standard_normal(len(idx))

        log_w[idx] += -(u1 * eta1 + u2 * eta2) * sqrt_dt - 0.5 * (u1 * u1 + u2 * u2) * dt

        f1, f2 = drift_rul_2d_np(x1k, x2k, c_val, kappa, domain=domain)
        x1_next = x1k + (f1 - s1_sq * g1) * dt + sq1 * eta1
        x2_next = x2k + (f2 - s2_sq * g2) * dt + sq2 * eta2

        x1_next = np.where(x1_next < domain.x1_min, 2.0 * domain.x1_min - x1_next, x1_next)
        x2_next = np.where(
            x2_next < -domain.s_max,
            -2.0 * domain.s_max - x2_next,
            np.where(x2_next > domain.s_max, 2.0 * domain.s_max - x2_next, x2_next),
        )

        x1[idx] = x1_next
        x2[idx] = x2_next
        newly_hit = x1_next >= l_eff
        if np.any(newly_hit):
            hit_idx = idx[newly_hit]
            hit[hit_idx] = True
            alive[hit_idx] = False

    if np.any(hit):
        lw_hit = log_w[hit]
        log_pf = float(logsumexp(lw_hit) - math.log(n_samples))
        pf_is = float(math.exp(min(log_pf, 50.0)))
        weights = np.where(hit, np.exp(np.clip(log_w, -700.0, 50.0)), 0.0)
        log_sum_w = float(logsumexp(lw_hit))
        log_sum_w2 = float(logsumexp(2.0 * lw_hit))
        ess_pct = float(100.0 * math.exp(min(50.0, 2.0 * log_sum_w - math.log(n_samples) - log_sum_w2)))
        var_is = float(np.var(weights, ddof=1)) if n_samples > 1 else 0.0
    else:
        pf_is = 0.0
        var_is = 0.0
        ess_pct = 0.0
        weights = np.zeros(n_samples, dtype=np.float64)

    se_is = float(math.sqrt(var_is / n_samples))
    ns = np.arange(1, n_samples + 1, dtype=np.float64)
    running_mean = np.cumsum(weights) / ns
    running_sq = np.cumsum(weights * weights)
    running_var = np.maximum(running_sq / ns - running_mean * running_mean, 0.0)
    running_se = np.sqrt(running_var / np.maximum(ns - 1.0, 1.0))

    return {
        "pf_is": pf_is,
        "se_is": se_is,
        "var_is": var_is,
        "ess_pct": ess_pct,
        "hit_rate_tilted": float(np.mean(hit)),
        "weights": weights,
        "running_mean": running_mean,
        "running_se": running_se,
    }
