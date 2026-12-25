"""A10/A11/A12-SpireNet: Real Slay the Spire 2 (`sts2_rs`) Next-Gen Architecture Lab.

Compares strictly parameter-matched (~1.06M–1.08M), strict no-SL Entity-Transformer
architectures on the REAL Rust Slay the Spire 2 engine (`RsE2EEnv` + `tokens.Tok`):
  - `base`:     Original `spire-mentor` stateless `E2ENet` (`RMSNorm + SDPA + SwiGLU`)
  - `lv6`:      Modernized stateless `E2ENet` (`+ QK-Norm + G1 Sigmoid Output Gate`)
  - `gdn`:      `Lv6` + Cross-Decision System 2 Gershgorin Write-Gated Delta Scratchpad
  - `a10`:      `Lv6` + Full `A10` Cross-Decision Tri-Memory (System 2 + System 3 + DAG)
  - `rcot`:     Recurrent-Depth / Latent CoT Entity-Transformer (`Prelude + Core×R + Coda`)
  - `gdn_rcot`: `rcot` + Cross-Decision System 2 GDN Scratchpad
  - `a11`:      4L Entity-Transformer + Action-Conditioned JEPA World Model +
                Surprise-Gated Closed-Form Fast Dynamics + 2-Step Latent Imagination
  - `rcot_a11`: 4-block Recurrent-Depth CoT + A11 JEPA World Model & Fast Dynamics
  - `a12`:      Grand Unification: Recurrent-Depth CoT + GDN Scratchpad + A11 World Model
  - `a12_lwm`:  Paradigm I: 4L Entity-Transformer + Multi-Step Latent Beam World Model
  - `a12_tcr`:  Paradigm II: Closed-Loop Think-Critique-Refine Recurrent Entity Trunk
"""

from .a11_world_model import (
    A11PlanOut,
    EntityWorldModelPlanner,
    FastDynamicsMemoryState,
)
from .a12_lwm_search import (
    A12LwmPlanOut,
    LatentBeamWorldModel,
)
from .a12_tcr import (
    TCRConfig,
    TCRCritiqueOut,
    TCRStepSnapshot,
    ThinkCritiqueRefineTrunk,
)
from .model import (
    AUX_TARGET_DIM,
    FEEDBACK_DIM,
    RunMemoryState,
    SpireE2EModel,
    SpireModelConfig,
    SpireStepOut,
    build_spire_model,
)
from .ops import HAS_TRITON, episodic_bank_readout, gated_delta_scan
from .phys_obs import (
    PHYS_DIM,
    PHYS_NAMES,
    compute_phys_deltas,
    extract_phys_dense,
    extract_phys_packed,
)
from .recurrent_cot import (
    RecurrentDepthConfig,
    RecurrentDepthEntityTrunk,
)

__all__ = [
    "A11PlanOut",
    "A12LwmPlanOut",
    "AUX_TARGET_DIM",
    "EntityWorldModelPlanner",
    "FEEDBACK_DIM",
    "FastDynamicsMemoryState",
    "HAS_TRITON",
    "LatentBeamWorldModel",
    "PHYS_DIM",
    "PHYS_NAMES",
    "RecurrentDepthConfig",
    "RecurrentDepthEntityTrunk",
    "RunMemoryState",
    "SpireE2EModel",
    "SpireModelConfig",
    "SpireStepOut",
    "TCRConfig",
    "TCRCritiqueOut",
    "TCRStepSnapshot",
    "ThinkCritiqueRefineTrunk",
    "build_spire_model",
    "compute_phys_deltas",
    "episodic_bank_readout",
    "extract_phys_dense",
    "extract_phys_packed",
    "gated_delta_scan",
]

