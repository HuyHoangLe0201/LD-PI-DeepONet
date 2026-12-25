"""LD-PI-DeepONet: Reusable library for rare-event first-passage and importance sampling."""

from ld_pi_deeponet import benchmarks
from ld_pi_deeponet.certification import ISResult, certify_importance_sampling
from ld_pi_deeponet.losses import compute_general_hjb_loss
from ld_pi_deeponet.operator import LDPIDeepONet, OperatorConfig
from ld_pi_deeponet.problem import (
    FirstPassageProblem,
    inverse_gaussian_ic,
    make_coupled_ring_problem,
    make_double_well_problem,
    make_duffing_2d_problem,
    make_heterogeneous_multichannel_problem,
    make_rul_2d_problem,
)
from ld_pi_deeponet.trainer import TrainingConfig, TrainingResult, TwoPhaseTubeTrainer
from src.channel_resolved import ChannelResolvedB5Operator, ChannelResolvedSlabOperator
from src.pathwise_bounds import (
    adaptive_self_certify_decision,
    compute_mode_b_second_moment_summary,
    compute_multiface_mode_b_summary,
    compute_pathwise_summary,
)

__version__ = "1.1.0"

__all__ = [
    "ChannelResolvedB5Operator",
    "ChannelResolvedSlabOperator",
    "FirstPassageProblem",
    "ISResult",
    "LDPIDeepONet",
    "OperatorConfig",
    "TrainingConfig",
    "TrainingResult",
    "TwoPhaseTubeTrainer",
    "__version__",
    "adaptive_self_certify_decision",
    "benchmarks",
    "certify_importance_sampling",
    "compute_general_hjb_loss",
    "compute_mode_b_second_moment_summary",
    "compute_multiface_mode_b_summary",
    "compute_pathwise_summary",
    "inverse_gaussian_ic",
    "make_coupled_ring_problem",
    "make_double_well_problem",
    "make_duffing_2d_problem",
    "make_heterogeneous_multichannel_problem",
    "make_rul_2d_problem",
]
