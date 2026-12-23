"""Quickstart example: define a custom parametric SDE and run LD-PI-DeepONet end to end."""

from __future__ import annotations

import argparse

import numpy as np
import torch

from ld_pi_deeponet import (
    FirstPassageProblem,
    LDPIDeepONet,
    OperatorConfig,
    TrainingConfig,
    TwoPhaseTubeTrainer,
    certify_importance_sampling,
)


def build_custom_nonlinear_oscillator() -> FirstPassageProblem:
    """Create a 2D parametric damped nonlinear potential escape problem."""

    def drift(x: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
        alpha = xi[:, 0:1]
        gamma = xi[:, 1:2]
        x1, x2 = x[:, 0:1], x[:, 1:2]
        f1 = -alpha * (x1**3 - x1) + gamma - 0.15 * x2
        f2 = -1.2 * x2 + 0.15 * x1
        return torch.cat([f1, f2], dim=-1)

    def volatility(x: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
        eye = torch.eye(2, device=x.device, dtype=x.dtype).unsqueeze(0)
        return eye.expand(len(x), -1, -1)

    def boundary_factor(x: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
        x_b = xi[:, 3:4]
        return torch.clamp(x_b - x[:, 0:1], min=0.0)

    def sample_params(n: int, rng: np.random.Generator) -> np.ndarray:
        alpha = rng.uniform(0.8, 1.3, size=n)
        gamma = rng.uniform(-0.04, 0.04, size=n)
        eps = np.exp(rng.uniform(np.log(0.05), np.log(0.15), size=n))
        x_b = rng.uniform(-0.05, 0.05, size=n)
        return np.stack([alpha, gamma, eps, x_b], axis=-1).astype(np.float32)

    def sample_interior(n: int, xi: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
        x_b = xi[:, 3:4].detach().cpu().numpy()
        x1 = -1.4 + rng.random((n, 1), dtype=np.float32) * np.maximum(x_b + 1.395, 0.05)
        x2 = rng.uniform(-1.2, 1.2, size=(n, 1)).astype(np.float32)
        return torch.from_numpy(np.concatenate([x1, x2], axis=-1)).to(device=xi.device, dtype=xi.dtype)

    def reflect_step(x: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
        out = x.clone()
        out[:, 0] = torch.where(out[:, 0] < -1.4, -2.8 - out[:, 0], out[:, 0])
        out[:, 0] = torch.clamp(out[:, 0], min=-1.4)
        out[:, 1] = torch.clamp(out[:, 1], min=-1.5, max=1.5)
        return out

    return FirstPassageProblem(
        state_dim=2,
        param_dim=4,
        eps_index=2,
        t_min=0.10,
        t_max=3.0,
        drift=drift,
        volatility=volatility,
        boundary_factor=boundary_factor,
        sample_params=sample_params,
        sample_interior=sample_interior,
        is_absorbed=lambda x, xi: x[:, 0] >= xi[:, 3],
        reflect_step=reflect_step,
        normal_volatility=lambda x, xi: torch.ones((len(x), 1), device=x.device, dtype=x.dtype),
        name="custom_2d_escape",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="LD-PI-DeepONet custom SDE quickstart.")
    parser.add_argument("--epochs", type=int, default=20, help="Total training epochs (split warm-up + tube).")
    parser.add_argument("--n-paths", type=int, default=200, help="Mode B Girsanov IS rollouts.")
    parser.add_argument("--dt", type=float, default=0.01, help="Euler-Maruyama time step for Mode B IS.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    problem = build_custom_nonlinear_oscillator()
    op_cfg = OperatorConfig(
        branch_hidden_dims=(64, 64),
        trunk_width=64,
        trunk_blocks=2,
        latent_dim_r=32,
        n_heads=4,
        n_lin=36,
        rff_sigma=0.5,
    )
    model = LDPIDeepONet(problem, config=op_cfg)

    warm = max(1, args.epochs // 2)
    tube = max(0, args.epochs - warm)
    train_cfg = TrainingConfig(
        warmup_epochs=warm,
        tube_epochs=tube,
        resample_interval=max(1, tube // 2),
        batch_size_params=8,
        collocation_points=64,
        ic_points=32,
        tube_trajectories=32,
        tube_steps=16,
        seed=args.seed,
    )
    trainer = TwoPhaseTubeTrainer(problem, model, config=train_cfg)
    result = trainer.fit()

    xi_query = torch.tensor([[1.0, 0.0, 0.08, 0.0]], dtype=torch.float32)
    x0_query = torch.tensor([[-1.0, 0.0]], dtype=torch.float32)
    t_query = torch.tensor([[2.5]], dtype=torch.float32)

    pf_mode_a = float(model.failure_probability(xi_query, x0_query, t_query).item())
    pdf_mode_a = float(model.fpft_density(xi_query, x0_query, t_query).item())
    is_res = certify_importance_sampling(
        model,
        problem,
        xi_query,
        x0_query,
        t_horizon=2.5,
        n_paths=args.n_paths,
        dt=args.dt,
        gobet_shift=True,
        seed=args.seed,
    )

    print(f"Finished {args.epochs} epochs | final_loss={result.loss_history[-1]:.4e} | mode={result.trace_mode}")
    print(f"Mode A screening: P_f={pf_mode_a:.4e} | f_tau(2.5)={pdf_mode_a:.4e}")
    print(
        f"Mode B Girsanov IS ({is_res.n_paths} paths): "
        f"P_f={is_res.pf_est:.4e} +/- {is_res.se:.2e} | "
        f"ESS={is_res.ess_pct:.1f}% | hit_rate={100.0 * is_res.hit_rate:.1f}%"
    )


if __name__ == "__main__":
    main()
