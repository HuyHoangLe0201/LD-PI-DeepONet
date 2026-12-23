"""Two-phase active Doob--Girsanov corridor trainer for LDPIDeepONet."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from ld_pi_deeponet.losses import compute_general_hjb_loss
from ld_pi_deeponet.operator import LDPIDeepONet
from ld_pi_deeponet.problem import FirstPassageProblem
from src.utils import EMAModel, filter_action_corridor, sample_multi_horizon_np, set_seed


@dataclass
class TrainingConfig:
    """Hyperparameters for two-phase warm-up + active Doob--Girsanov tube training."""

    warmup_epochs: int = 200
    tube_epochs: int = 300
    resample_interval: int = 50
    batch_size_params: int = 16
    collocation_points: int = 128
    ic_points: int = 64
    tube_fraction: float = 0.65
    tube_trajectories: int = 64
    tube_steps: int = 25
    max_action_ratio: float = 22.0
    control_clip: float = 12.0
    learning_rate: float = 1.5e-3
    ema_decay: float = 0.992
    trace_mode: str = "auto"
    n_probes: int = 8
    lambda_sheet: float = 0.05
    lambda_ic: float = 10.0
    normalize_by_eps: bool = True
    seed: int = 42
    device: str = "cpu"


@dataclass
class TrainingResult:
    """Summary metrics produced by TwoPhaseTubeTrainer.fit."""

    loss_history: list[float] = field(default_factory=list)
    pde_history: list[float] = field(default_factory=list)
    ic_history: list[float] = field(default_factory=list)
    final_buffer_size: int = 0
    trace_mode: str = "auto"


class TwoPhaseTubeTrainer:
    """Algorithm 1: Global warm-up followed by active Doob--Girsanov corridor refinement."""

    def __init__(
        self,
        problem: FirstPassageProblem,
        model: LDPIDeepONet,
        config: TrainingConfig | None = None,
    ) -> None:
        self.problem = problem
        self.model = model
        self.config = TrainingConfig() if config is None else config
        self.device = torch.device(self.config.device)
        self.model.to(self.device)

    def _sample_batch(
        self,
        rng: np.random.Generator,
        n_params: int,
        n_pts: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        xi_np = self.problem.sample_params(n_params, rng)
        idx = rng.integers(0, n_params, size=n_pts)
        xi_pts = torch.from_numpy(xi_np[idx]).to(self.device)
        x_pts = self.problem.sample_interior(n_pts, xi_pts, rng).to(self.device)
        t_np = rng.uniform(self.problem.t_min, self.problem.t_max, size=(n_pts, 1)).astype(np.float32)
        t_pts = torch.from_numpy(t_np).to(self.device)
        return xi_pts, x_pts, t_pts

    def _build_tube_buffer(
        self,
        rng: np.random.Generator,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cfg = self.config
        n_traj = max(8, int(cfg.tube_trajectories))
        n_steps = max(4, int(cfg.tube_steps))
        q = self.problem.effective_noise_dim

        xi_np = self.problem.sample_params(n_traj, rng)
        xi = torch.from_numpy(xi_np).to(self.device)
        x = self.problem.sample_interior(n_traj, xi, rng).to(self.device)
        t_hor_np = sample_multi_horizon_np(n_traj, self.problem.t_min, self.problem.t_max, rng)
        t_hor = torch.from_numpy(t_hor_np[:, None]).to(self.device)
        dt = (t_hor - self.problem.t_min) / float(n_steps)
        sqrt_dt = torch.sqrt(torch.clamp(dt, min=1e-6))
        eps = self.problem.extract_eps(xi)
        sqrt_eps = torch.sqrt(eps)
        alive = torch.ones(n_traj, dtype=torch.bool, device=self.device)

        buf_xi: list[torch.Tensor] = []
        buf_x: list[torch.Tensor] = []
        buf_t: list[torch.Tensor] = []
        buf_ratio: list[torch.Tensor] = []

        self.model.eval()
        for step in range(n_steps):
            if not bool(torch.any(alive).item()):
                break
            idx_alive = torch.nonzero(alive, as_tuple=False).squeeze(-1)
            xi_a = xi[idx_alive]
            x_a = x[idx_alive]
            t_rem_a = torch.clamp(t_hor[idx_alive] - step * dt[idx_alive], min=self.problem.t_min)
            eps_a = eps[idx_alive]

            with torch.no_grad():
                v_a = self.model(xi_a, x_a, t_rem_a)
            buf_xi.append(xi_a.detach())
            buf_x.append(x_a.detach())
            buf_t.append(t_rem_a.detach())
            buf_ratio.append((v_a / eps_a).squeeze(-1).detach())

            _, f_tilde = self.model.doob_control(xi_a, x_a, t_rem_a, clip=cfg.control_clip)
            with torch.no_grad():
                sigma_a = self.problem.volatility(x_a, xi_a)
                noise_np = rng.standard_normal((len(idx_alive), q)).astype(np.float32)
                z_a = torch.from_numpy(noise_np).to(self.device)
                diff_a = sqrt_eps[idx_alive] * torch.einsum("ndq,nq->nd", sigma_a, z_a) * sqrt_dt[idx_alive]
                x_next = x_a + f_tilde * dt[idx_alive] + diff_a
                if self.problem.reflect_step is not None:
                    x_next = self.problem.reflect_step(x_next, xi_a)
                x[idx_alive] = x_next
                hit = self.problem.check_absorbed(x_next, xi_a)
                if bool(torch.any(hit).item()):
                    alive[idx_alive[hit]] = False

        self.model.train()
        if not buf_x:
            xi_fb, x_fb, t_fb = self._sample_batch(rng, n_traj, max(16, cfg.collocation_points))
            return xi_fb, x_fb, t_fb

        return filter_action_corridor(
            buf_xi,
            buf_x,
            buf_t,
            buf_ratio,
            max_action_ratio=cfg.max_action_ratio,
            min_keep=min(64, sum(len(b) for b in buf_x)),
        )

    def fit(self) -> TrainingResult:
        """Run Phase-1 warm-up and Phase-2 Doob--Girsanov corridor refinement."""
        cfg = self.config
        set_seed(cfg.seed)
        rng = np.random.default_rng(cfg.seed)
        result = TrainingResult()

        total_epochs = max(1, int(cfg.warmup_epochs) + int(cfg.tube_epochs))
        optimizer = torch.optim.Adam(self.model.parameters(), lr=float(cfg.learning_rate))
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=total_epochs, eta_min=float(cfg.learning_rate) * 0.05
        )
        ema_1 = EMAModel(self.model, decay=cfg.ema_decay)
        ema_2 = EMAModel(self.model, decay=cfg.ema_decay)
        warm_ema_start = max(1, int(cfg.warmup_epochs) // 2)
        tube_ema_start = int(cfg.warmup_epochs) + max(1, int(cfg.tube_epochs) // 2)

        buf_xi: torch.Tensor | None = None
        buf_x: torch.Tensor | None = None
        buf_t: torch.Tensor | None = None

        self.model.train()
        for epoch in range(1, total_epochs + 1):
            in_tube = epoch > int(cfg.warmup_epochs)
            if in_tube:
                step_in_phase = epoch - int(cfg.warmup_epochs) - 1
                if buf_x is None or (step_in_phase % max(1, int(cfg.resample_interval)) == 0):
                    buf_xi, buf_x, buf_t = self._build_tube_buffer(rng)
                    result.final_buffer_size = int(len(buf_x))

                n_tube = int(round(cfg.tube_fraction * cfg.collocation_points))
                n_glob = max(1, int(cfg.collocation_points) - n_tube)
                xi_g, x_g, t_g = self._sample_batch(rng, cfg.batch_size_params, n_glob)
                if n_tube > 0 and buf_x is not None and len(buf_x) > 0:
                    sel_np = rng.integers(0, len(buf_x), size=n_tube)
                    sel = torch.from_numpy(sel_np).to(self.device)
                    xi_batch = torch.cat([buf_xi[sel], xi_g], dim=0)
                    x_batch = torch.cat([buf_x[sel], x_g], dim=0)
                    t_batch = torch.cat([buf_t[sel], t_g], dim=0)
                else:
                    xi_batch, x_batch, t_batch = xi_g, x_g, t_g
            else:
                xi_batch, x_batch, t_batch = self._sample_batch(
                    rng, cfg.batch_size_params, cfg.collocation_points
                )

            xi_ic: torch.Tensor | None = None
            x_ic: torch.Tensor | None = None
            if cfg.ic_points > 0 and float(cfg.lambda_ic) > 0.0:
                xi_ic, x_ic, _ = self._sample_batch(rng, cfg.batch_size_params, cfg.ic_points)

            optimizer.zero_grad(set_to_none=True)
            loss, stats = compute_general_hjb_loss(
                self.model,
                self.problem,
                xi_batch,
                x_batch,
                t_batch,
                xi_ic=xi_ic,
                x_ic=x_ic,
                trace_mode=cfg.trace_mode,
                n_probes=cfg.n_probes,
                lambda_sheet=cfg.lambda_sheet,
                lambda_ic=cfg.lambda_ic,
                normalize_by_eps=cfg.normalize_by_eps,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=10.0)
            optimizer.step()
            scheduler.step()

            if (not in_tube) and epoch >= warm_ema_start:
                ema_1.update(self.model)
            elif in_tube and epoch >= tube_ema_start:
                ema_2.update(self.model)

            result.loss_history.append(stats["loss_total"])
            result.pde_history.append(stats["loss_pde"])
            result.ic_history.append(stats["loss_ic"])
            result.trace_mode = str(stats["trace_mode"])

        if cfg.tube_epochs > 0 and ema_2._initialized:
            ema_2.copy_to(self.model)
        elif ema_1._initialized:
            ema_1.copy_to(self.model)
        return result
