"""LD-PI-DeepONet: Large-Deviations and HJB-Guided PI-DeepONet for Rare Events (Gap 3)."""

from src.losses import compute_bke_loss, compute_hjb_loss
from src.losses_2d import compute_bke_loss_2d, compute_hjb_loss_2d
from src.losses_nd import compute_bke_loss_nd, compute_hjb_loss_nd
from src.losses_rul_2d import compute_bke_loss_rul_2d, compute_hjb_loss_rul_2d
from src.metrics import compute_fpft_metrics, compute_tail_metrics
from src.models import LDPI_DeepONet, VanillaBKE_PIDeepONet
from src.models_2d import LDPI_DeepONet2D, VanillaBKE_PIDeepONet2D
from src.models_nd import LDPI_DeepONetND, SingleQuery_VarGradSOC_ND, VanillaBKE_PIDeepONetND
from src.models_rul_2d import (
    DataDriven_ForwardDeepONetRUL2D,
    LDPI_DeepONetRUL2D,
    VanillaBKE_PIDeepONetRUL2D,
)
from src.physics import (
    DoubleWellDomain,
    crank_nicolson_bke_1d,
    exact_ig_ic_1d_np,
    exact_ig_ic_1d_torch,
    girsanov_is_1d,
    sample_parameters,
    subset_simulation_1d,
)
from src.physics_2d import (
    Duffing2DDomain,
    freidlin_wentzell_quasipotential_2d,
    girsanov_is_2d,
    interp_polar_pf_2d,
    kolmogorov_ic_2d_np,
    kolmogorov_ic_2d_torch,
    polar_crank_nicolson_bke_2d,
    sample_parameters_2d,
    subset_simulation_2d,
)
from src.physics_nd import (
    CoupledChainDomain,
    ams_nd,
    build_sigma_nd_np,
    build_sigma_nd_torch,
    chain_short_time_ic_nd_np,
    chain_short_time_ic_nd_torch,
    crude_mc_nd,
    girsanov_is_nd,
    sample_parameters_nd,
    subset_simulation_nd,
)
from src.physics_rul_2d import (
    RUL2DDomain,
    crude_mc_rul_2d,
    girsanov_is_rul_2d,
    interp_rect_pf_rul_2d,
    rect_crank_nicolson_bke_rul_2d,
    rul_short_time_ic_2d_np,
    rul_short_time_ic_2d_torch,
    sample_parameters_rul_2d,
    subset_simulation_rul_2d,
)
from src.utils import ensure_dir, load_config, resolve_device, set_seed

__version__ = "0.4.0"

__all__ = [
    "CoupledChainDomain",
    "DataDriven_ForwardDeepONetRUL2D",
    "DoubleWellDomain",
    "Duffing2DDomain",
    "LDPI_DeepONet",
    "LDPI_DeepONet2D",
    "LDPI_DeepONetND",
    "LDPI_DeepONetRUL2D",
    "RUL2DDomain",
    "SingleQuery_VarGradSOC_ND",
    "VanillaBKE_PIDeepONet",
    "VanillaBKE_PIDeepONet2D",
    "VanillaBKE_PIDeepONetND",
    "VanillaBKE_PIDeepONetRUL2D",
    "ams_nd",
    "build_sigma_nd_np",
    "build_sigma_nd_torch",
    "chain_short_time_ic_nd_np",
    "chain_short_time_ic_nd_torch",
    "compute_bke_loss",
    "compute_bke_loss_2d",
    "compute_bke_loss_nd",
    "compute_bke_loss_rul_2d",
    "compute_fpft_metrics",
    "compute_hjb_loss",
    "compute_hjb_loss_2d",
    "compute_hjb_loss_nd",
    "compute_hjb_loss_rul_2d",
    "compute_tail_metrics",
    "crank_nicolson_bke_1d",
    "crude_mc_nd",
    "crude_mc_rul_2d",
    "ensure_dir",
    "exact_ig_ic_1d_np",
    "exact_ig_ic_1d_torch",
    "freidlin_wentzell_quasipotential_2d",
    "girsanov_is_1d",
    "girsanov_is_2d",
    "girsanov_is_nd",
    "girsanov_is_rul_2d",
    "interp_polar_pf_2d",
    "interp_rect_pf_rul_2d",
    "kolmogorov_ic_2d_np",
    "kolmogorov_ic_2d_torch",
    "load_config",
    "polar_crank_nicolson_bke_2d",
    "rect_crank_nicolson_bke_rul_2d",
    "resolve_device",
    "rul_short_time_ic_2d_np",
    "rul_short_time_ic_2d_torch",
    "sample_parameters",
    "sample_parameters_2d",
    "sample_parameters_nd",
    "sample_parameters_rul_2d",
    "set_seed",
    "subset_simulation_1d",
    "subset_simulation_2d",
    "subset_simulation_nd",
    "subset_simulation_rul_2d",
]
