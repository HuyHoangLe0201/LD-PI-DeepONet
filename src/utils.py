"""Utility helpers for reproducibility, configuration loading, and device selection."""

from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

logger = logging.getLogger("ld_pi_deeponet")


def set_seed(seed: int) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load a YAML experiment configuration file."""
    with Path(config_path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_device(requested: str = "cuda", cpu_threads: int = 4) -> torch.device:
    """Resolve requested compute device with graceful CPU fallback."""
    if requested.startswith("cuda") and torch.cuda.is_available():
        return torch.device(requested)
    if requested.startswith("cuda"):
        logger.warning("CUDA requested (%s) but unavailable; falling back to CPU.", requested)
    torch.set_num_threads(cpu_threads)
    return torch.device("cpu")


def ensure_dir(path: str | Path) -> Path:
    """Create directory if missing and return its Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


class EMAModel:
    """Exponential moving average of model weights for variance-free inference."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.996) -> None:
        self.decay = float(decay)
        self.shadow: dict[str, torch.Tensor] = {
            name: p.detach().clone()
            for name, p in model.named_parameters()
            if p.requires_grad
        }
        self._initialized = False

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        if not self._initialized:
            for name, p in model.named_parameters():
                if name in self.shadow:
                    self.shadow[name].copy_(p.detach())
            self._initialized = True
            return
        d = self.decay
        one_minus_d = 1.0 - d
        for name, p in model.named_parameters():
            if name in self.shadow:
                self.shadow[name].mul_(d).add_(p.detach(), alpha=one_minus_d)

    @torch.no_grad()
    def copy_to(self, model: torch.nn.Module) -> None:
        if not self._initialized:
            return
        for name, p in model.named_parameters():
            if name in self.shadow:
                p.detach().copy_(self.shadow[name])

    def state_dict_for(self, model: torch.nn.Module) -> dict[str, torch.Tensor]:
        """Return merged state_dict (EMA shadow params + model buffers) without mutating model."""
        if not self._initialized:
            return model.state_dict()
        return {
            k: (self.shadow[k].detach().clone() if k in self.shadow else v.detach().clone())
            for k, v in model.state_dict().items()
        }


def sample_multi_horizon_np(
    n_traj: int,
    t_min: float,
    t_max: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Stratified 3-band horizons (35% log-early, 35% mid-late, 30% T_max) for Phase-2 rollouts."""
    n1 = int(round(0.35 * n_traj))
    n2 = int(round(0.35 * n_traj))
    t_lo = t_min + 0.12 * (t_max - t_min)
    t_mid_hi = 0.65 * t_max
    t_mid_lo = 0.45 * t_max

    t_hor = np.empty(n_traj, dtype=np.float32)
    t_hor[:n1] = np.exp(rng.uniform(np.log(t_lo), np.log(t_mid_hi), size=n1)).astype(np.float32)
    t_hor[n1 : n1 + n2] = rng.uniform(t_mid_lo, t_max, size=n2).astype(np.float32)
    t_hor[n1 + n2 :] = float(t_max)
    rng.shuffle(t_hor)
    return t_hor


def filter_action_corridor(
    buf_pidx: list[torch.Tensor],
    buf_x: list[torch.Tensor],
    buf_t: list[torch.Tensor],
    buf_v_over_eps: list[torch.Tensor],
    max_action_ratio: float = 22.0,
    min_keep: int = 512,
    buf_priority: list[torch.Tensor] | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Concatenate tube rollout steps, filter to V/eps <= 22 corridor, and optionally residual-prioritize."""
    pidx_all = torch.cat(buf_pidx, dim=0)
    x_all = torch.cat(buf_x, dim=0)
    t_all = torch.cat(buf_t, dim=0)
    ratio_all = torch.cat(buf_v_over_eps, dim=0)
    mask = ratio_all <= max_action_ratio
    if int(torch.sum(mask).item()) >= min_keep:
        pidx_all, x_all, t_all = pidx_all[mask], x_all[mask], t_all[mask]
        prio_all = torch.cat(buf_priority, dim=0)[mask] if buf_priority is not None else None
    else:
        prio_all = torch.cat(buf_priority, dim=0) if buf_priority is not None else None

    if prio_all is not None and rng is not None and len(x_all) > 16:
        n_keep = len(x_all)
        w_raw = np.nan_to_num(
            prio_all.detach().cpu().numpy().astype(np.float64),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        w_raw = np.maximum(w_raw, 0.0)
        q95 = float(np.quantile(w_raw, 0.95))
        if q95 > 1e-12:
            w_clip = np.clip(w_raw, 0.0, q95) + 1e-6 * q95
            probs = 0.50 / n_keep + 0.50 * (w_clip / np.sum(w_clip))
            cdf = np.cumsum(probs)
            cdf[-1] = 1.0
            positions = (np.arange(n_keep, dtype=np.float64) + float(rng.random())) / float(n_keep)
            idx_sys = np.clip(np.searchsorted(cdf, positions, side="right"), 0, n_keep - 1)
            idx_t = torch.from_numpy(idx_sys.astype(np.int64)).to(x_all.device)
            return pidx_all[idx_t], x_all[idx_t], t_all[idx_t]
    return pidx_all, x_all, t_all


def compute_detached_hjb_weight(
    v_hat: torch.Tensor,
    vt: torch.Tensor,
    eps: torch.Tensor,
    t: torch.Tensor,
    w_t: torch.Tensor,
    ref_flux: torch.Tensor | None = None,
    eps_ref: float | None = None,
    vt_coeff: float = 0.12,
    v_coeff: float = 0.30,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (w_det_sq, scale_det) independent of random STDE Hessian probes."""
    scale_det = 1.0 + float(v_coeff) * v_hat.detach() + float(vt_coeff) * t * torch.abs(vt.detach())
    act_ratio = v_hat.detach() / torch.clamp(eps, min=1e-4)
    w_act = 1.0 / (1.0 + torch.relu(act_ratio - 18.0).pow(2) / 36.0)
    if eps_ref is not None:
        eps_safe = torch.clamp(eps.detach(), min=1e-4)
        w_eps = torch.clamp(float(eps_ref) / eps_safe, min=0.55, max=2.25).pow(0.75)
    else:
        w_eps = torch.ones_like(scale_det)
    if ref_flux is not None:
        r_ref = ref_flux.detach() / scale_det
        inv_huber = torch.rsqrt(1.0 + 0.05 * r_ref * r_ref)
    else:
        inv_huber = torch.ones_like(scale_det)
    w_det_sq = w_eps * w_act * (w_t / scale_det).pow(2) * inv_huber
    return w_det_sq, scale_det
