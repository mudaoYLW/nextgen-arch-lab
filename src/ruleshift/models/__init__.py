"""Frontier dynamic-memory, fast/slow-weight, and test-time learning baseline models."""

from ruleshift.models.causal_delta_value import (
    CausalDeltaValueAgent,
    SlowBasePhysics,
    SlowInvariantValue,
)
from ruleshift.models.causal_imagination_v2 import CanonicalValueNet, CausalImaginationV2Agent
from ruleshift.models.dual_fast_cdv import AsymmetricDualFastNet, DualFastLatentCDVAgent
from ruleshift.models.entity_triple_fast_cdv import (
    EntityTripleFastCDVAgent,
    GatedEntityBlock,
    TripleFastCDVBlock,
    card_obs_to_entities,
    grid_obs_to_entities,
    seq_obs_to_entities,
)
from ruleshift.models.fast_slow_lora import FastSlowActorCritic, FastSlowLinear, FastSlowLoRAAgent
from ruleshift.models.gated_deltanet import GatedDeltaNetAgent, GatedDeltaNetNetwork
from ruleshift.models.gated_triple_fast_cdv import GatedTripleFastCDVAgent, TripleFastCDVNet
from ruleshift.models.latent_cdv import LatentCDVAgent, LatentCDVNetwork
from ruleshift.models.titans_memory import TitansMemoryAgent, TitansNetwork
from ruleshift.models.ttt_world_model import LatentActorCritic, PredictiveWorldModel, TTTWorldModelAgent
from ruleshift.models.universal_latent_cdv import UniversalLatentCDVAgent

__all__ = [
    "AsymmetricDualFastNet",
    "CanonicalValueNet",
    "CausalDeltaValueAgent",
    "CausalImaginationV2Agent",
    "DualFastLatentCDVAgent",
    "EntityTripleFastCDVAgent",
    "FastSlowActorCritic",
    "FastSlowLinear",
    "FastSlowLoRAAgent",
    "GatedDeltaNetAgent",
    "GatedDeltaNetNetwork",
    "GatedEntityBlock",
    "GatedTripleFastCDVAgent",
    "LatentActorCritic",
    "LatentCDVAgent",
    "LatentCDVNetwork",
    "PredictiveWorldModel",
    "SlowBasePhysics",
    "SlowInvariantValue",
    "TTTWorldModelAgent",
    "TitansMemoryAgent",
    "TitansNetwork",
    "TripleFastCDVBlock",
    "TripleFastCDVNet",
    "UniversalLatentCDVAgent",
    "card_obs_to_entities",
    "grid_obs_to_entities",
    "seq_obs_to_entities",
]
