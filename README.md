# LD-PI-DeepONet

**Large-Deviations Deep Operator Networks for Rare-Event First-Passage and Importance Sampling**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![CI](https://github.com/HuyHoangLe0201/LD-PI-DeepONet/actions/workflows/ci.yml/badge.svg)](https://github.com/HuyHoangLe0201/LD-PI-DeepONet/actions/workflows/ci.yml)

**Authors:** Huy Hoang Le<sup>1</sup>, Kim-Anh Nguyen<sup>2,\*</sup>, and Guang Lin<sup>3,\*</sup>

<sup>1</sup> R&amp;D Department, PowerMore Ltd., Da Nang 550000, Vietnam  
<sup>2</sup> Department of Electrical Engineering, University of Science and Technology, the University of Danang, Da Nang 550000, Vietnam  
<sup>3</sup> Department of Mathematics, Purdue University, West Lafayette, IN 47907, USA  
<sup>\*</sup> Corresponding authors (`nkanh@dut.udn.vn`, `guanglin@purdue.edu`)

Official reusable PyTorch library (`ld_pi_deeponet`) and reproducibility package accompanying the manuscript submitted to *Computer Methods in Applied Mechanics and Engineering* (CMAME).

---

## Overview

**LD-PI-DeepONet** solves parametric absorbing Backward Kolmogorov Equations (BKE) for rare-event failure probabilities $P_f(x, t; \boldsymbol{\xi}) = \mathbb{P}_x(\tau_D \le t)$ and continuous first-passage failure time (FPFT) arrival densities $f_{\tau_D}(t \mid x; \boldsymbol{\xi}) = \partial_t P_f(x, t; \boldsymbol{\xi})$ in Fleming--Cole--Hopf logarithmic coordinates $V = -\varepsilon \log P_f$.

Core features implemented in both the reusable library (`ld_pi_deeponet/`) and benchmark drivers (`src/`, `experiments/`):

- **Three-Term Truncated Pathwise Identity & Exit-Face Mixture (`LD-PI-DeepONet-CR`):** Decomposes surrogate log-error into boundary discrepancy, short-time truncation mismatch, and integrated viscous HJB residual with two-sided KL bounds (Theorem 1), paired with a hard-boundary partition-of-unity exit-face mixture that cancels cross-sheet variance at finite noise and outputs physical face-exit probabilities without rollouts (Proposition 1).
- **Exact & Split Rademacher--$\Sigma$ STDE Trace Sweeps:** Hybrid dispatcher using exact directional jets when $d \le K$ and disjoint half-split, detached-weight Rademacher--$\Sigma$ stochastic Taylor derivative estimation in high dimensions with constant sweep count and state-dependent $\Sigma(x)$ support.
- **Two-Phase Active Doob--Girsanov Tube Training:** Global warm-up with short-time inverse-Gaussian asymptotics followed by multi-horizon controlled trajectory-tube refinement using live-policy rollouts (Algorithm 1).
- **Dual-Mode Inference:** Mode A sub-millisecond batched rare-tail screening and continuous FPFT differentiation, combined with Mode B discrete-chain unbiased Doob--Girsanov importance sampling using executed clipped controls, Gobet--Menozzi boundary shifts on planar/slab exits, and symmetric Verlet splitting on hypoelliptic B2.

---

## Part 1 — Reusable Python Library (`ld_pi_deeponet`)

### Installation

Python `>= 3.10` is required. Install directly from GitHub or from a local clone:

```bash
# Install directly as a library
pip install git+https://github.com/HuyHoangLe0201/LD-PI-DeepONet.git

# Or clone for development and paper reproduction
git clone https://github.com/HuyHoangLe0201/LD-PI-DeepONet.git
cd LD-PI-DeepONet
pip install -e ".[dev]"
```

### Quickstart on a Custom Parametric SDE

```python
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

# 1. Define any d-dimensional parametric SDE: dX = f(X; xi) dt + sqrt(eps) Sigma(X; xi) dW
problem = FirstPassageProblem(
    state_dim=2,
    param_dim=4,
    eps_index=2,
    t_min=0.10,
    t_max=3.0,
    drift=lambda x, xi: torch.cat([
        -xi[:, 0:1] * (x[:, 0:1]**3 - x[:, 0:1]) + xi[:, 1:2] - 0.15 * x[:, 1:2],
        -1.2 * x[:, 1:2] + 0.15 * x[:, 0:1],
    ], dim=-1),
    volatility=lambda x, xi: torch.eye(2, device=x.device, dtype=x.dtype).unsqueeze(0).expand(len(x), -1, -1),
    boundary_factor=lambda x, xi: torch.clamp(xi[:, 3:4] - x[:, 0:1], min=0.0),
    sample_params=lambda n, rng: np.stack([
        rng.uniform(0.8, 1.3, size=n),
        rng.uniform(-0.04, 0.04, size=n),
        np.exp(rng.uniform(np.log(0.05), np.log(0.15), size=n)),
        rng.uniform(-0.05, 0.05, size=n),
    ], axis=-1).astype(np.float32),
    sample_interior=lambda n, xi, rng: torch.from_numpy(
        np.concatenate([
            -1.4 + rng.random((n, 1), dtype=np.float32) * np.maximum(xi[:, 3:4].cpu().numpy() + 1.395, 0.05),
            rng.uniform(-1.2, 1.2, size=(n, 1)).astype(np.float32),
        ], axis=-1)
    ).to(device=xi.device, dtype=xi.dtype),
    is_absorbed=lambda x, xi: x[:, 0] >= xi[:, 3],
)

# 2. Construct and train the multi-head hard-boundary operator
model = LDPIDeepONet(problem, config=OperatorConfig(n_heads=4, trunk_width=64, latent_dim_r=32))
trainer = TwoPhaseTubeTrainer(problem, model, config=TrainingConfig(warmup_epochs=100, tube_epochs=150))
trainer.fit()

# 3. Mode A: fast rare-tail screening and continuous FPFT density
xi_q = torch.tensor([[1.0, 0.0, 0.08, 0.0]])
x0_q = torch.tensor([[-1.0, 0.0]])
t_q = torch.tensor([[2.5]])
pf_mode_a = model.failure_probability(xi_q, x0_q, t_q)
pdf_mode_a = model.fpft_density(xi_q, x0_q, t_q)

# 4. Mode B: unbiased Girsanov importance sampling with Gobet-Menozzi boundary shift
is_res = certify_importance_sampling(model, problem, xi_q, x0_q, t_horizon=2.5, n_paths=500, dt=0.005, gobet_shift=True)
print(f"P_f = {is_res.pf_est:.3e} +/- {is_res.se:.2e} | ESS = {is_res.ess_pct:.1f}% | 95% CI = {is_res.ci95}")
```

Run the self-contained example script directly:

```bash
python examples/quickstart_custom_sde.py --epochs 20 --n-paths 200
```

### Library API Overview

| Module | Key Symbols | Purpose |
| :--- | :--- | :--- |
| `ld_pi_deeponet.problem` | `FirstPassageProblem`, `inverse_gaussian_ic`, `make_double_well_problem`, `make_duffing_2d_problem`, `make_rul_2d_problem`, `make_coupled_ring_problem`, `make_heterogeneous_multichannel_problem` | Parametric SDE specification, log-stable short-time IG-IC, and built-in B1--B5 presets |
| `ld_pi_deeponet.operator` | `OperatorConfig`, `LDPIDeepONet`, `ChannelResolvedSlabOperator`, `ChannelResolvedB5Operator` | Multi-head Boltzmann LSE and exit-face partition-of-unity operators, Mode A `failure_probability`, `fpft_density`, and range-projected `doob_control` |
| `ld_pi_deeponet.losses` | `compute_general_hjb_loss` | Proposition 1 viscous HJB loss with detached weights and exact/split-STDE trace dispatch |
| `ld_pi_deeponet.trainer` | `TrainingConfig`, `TrainingResult`, `TwoPhaseTubeTrainer` | Two-phase global warm-up and active Doob--Girsanov corridor curriculum (Algorithm 1) |
| `ld_pi_deeponet.certification` | `ISResult`, `certify_importance_sampling`, `compute_pathwise_summary`, `adaptive_self_certify_decision` | Discrete-chain unbiased Mode B Girsanov IS with optional Gobet--Menozzi shift, 3-term pathwise KL bounds, and ESS/VRF diagnostics |
| `ld_pi_deeponet.benchmarks` | Re-exports from `src.*` | Exact B1--B5 reference PDE solvers (CN, Polar CN, 2nd-order ADI central-difference, reduced 1-D/2-D B4 PDEs), symmetric Verlet B2 IS, SuS, AMS, CMC, and paper models |

---

## Part 2 — Paper Reproducibility (Benchmarks B1--B5)

### Repository Structure

```text
.
├── ld_pi_deeponet/          # Reusable general-purpose Python library
├── examples/                # Self-contained custom SDE quickstart
├── configs/                 # YAML configurations for Benchmarks B1-B4 (GPU & CPU profiles)
├── src/                     # Core benchmark models, losses, PDE/SuS/AMS solvers, B5 physics, and 15 baselines
├── experiments/             # Training, evaluation, major-revision audit (`run_rev_*.py`), and plotting scripts
├── scripts/                 # Multi-seed aggregation and verification utilities
├── tests/                   # Mathematical invariant (`test_revision_invariants.py`) and library API tests
└── .github/workflows/ci.yml # Automated CI across Python 3.10 and 3.12
```

### Paper-to-Script Reproducibility Matrix

| Paper Item | Description | Exact Command |
| :--- | :--- | :--- |
| **Table 2, Fig. C.1--C.3** | Benchmark B1 (1D Double-Well Kramers Escape), Crank--Nicolson PDE reference, Gobet-shifted Mode B IS | `python experiments/run_milestone1.py --config configs/default.yaml` |
| **Table 2--3, Fig. 6--8, C.4** | Benchmark B2 (refined Polar CN `160x224x800`, symmetric Verlet IS) and B3 (2D Crack-Load RUL, 2nd-order ADI-central `480x361x800`) | `python experiments/run_rev_b2_b3.py` |
| **Table 3--4, C.1b--c, Fig. C.6** | Benchmark B4 (Two-Sided Slab Ring, $d \in \{4,8,10,20,50\}$), tight neutral 1-D-guided IS, Reduced 1-D/2-D PDEs, off-axis, eCDF FPFT | `python experiments/run_rev_b4_diag.py --part b4` |
| **FPFT & Pathwise Diagnostics** | Raw negative derivative frequency, clamping excess, pre-$t_{\min}$ mass, STDE memory scaling, and pathwise canaries | `python experiments/run_rev_b4_diag.py --part diag` |
| **Table 5, Fig. 9** | `LD-PI-DeepONet-CR` on original/bistable B4 ($\beta_{\mathrm{nl}}=1.65, 2.65$) and heterogeneous non-reducible B5 ($d=8, 20$) | `python experiments/run_rev_multichannel.py --epochs 1000` |
| **Table 6, 7(b)--(d), B.2c, d=50 3s** | Three-term pathwise budget, Matched-Uniform, STDE $K=2/8$ ablations, 3-repeat Mode B timings, and 3-seed $d=50$ audit | `python experiments/run_rev_extra_audits.py --part pathwise` (or `stde`, `timing`, `d50`) |
| **Final Strengthening Audit** | Neutral off-axis model comparison (`Table C.1b`), `P95`/max & interior/boundary splits, Richardson orders, B5 channel arrival densities, B4 $\Delta_{\mathrm{KL}}$ trajectory | `python -m experiments.run_rev_final_polish` |
| **Tables 2--3, 7(a), Fig. 2** | Three-seed (`42, 142, 242`) deterministic runs, cross-seed statistics, and Wilcoxon tests | `python scripts/run_multiseed_v3.py --seeds 42 142 242` |
| **Figures 1--5** | Architecture schematic, empirical overview, and positioning / mechanism diagrams | `python experiments/plot_fig1_overview.py` and `python experiments/plot_paper_schematics.py` |
| **Figures 6--11, C.1--C.6** | Benchmark plots (run after generating corresponding milestone & revision JSONs) | `python experiments/plot_milestone1.py` ... `plot_milestone4.py` |
| **Invariant Unit Tests** | 61 checks including 3-term identity, CR residual & arrival-density identity, B2 Verlet, B5 preset, and library exports | `python -m pytest -q` |

Pass `--eval-only` to `run_milestone*.py` to evaluate existing checkpoints without retraining, or swap in `configs/cpu_m1.yaml` through `configs/cpu_m4.yaml` for CPU reproduction runs.

---

## Part 3 — Verification & Tests

Run the full invariant and library test suite (covering hard Dirichlet BCs, Proposition 1 Boltzmann superposition including state-dependent $\Sigma(x)$, split Rademacher--$\Sigma$ STDE unbiasedness, hypoelliptic range projection, FPFT differentiation, analytical jets, and Mode B certification):

```bash
python -m pytest -q
```

---

## Citation

If you use this library or reproducibility package in your research, please cite:

```bibtex
@article{le2026ldpideeponet,
  title   = {Large-Deviations Deep Operator Networks for Rare-Event First-Passage and Importance Sampling},
  author  = {Le, Huy Hoang and Nguyen, Kim-Anh and Lin, Guang},
  journal = {Computer Methods in Applied Mechanics and Engineering},
  year    = {2026},
  note    = {Submitted. Code: https://github.com/HuyHoangLe0201/LD-PI-DeepONet}
}
```

Metadata is also available in [`CITATION.cff`](CITATION.cff).

---

## License

This project is licensed under the [MIT License](LICENSE).
