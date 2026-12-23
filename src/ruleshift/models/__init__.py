"""Frontier dynamic-memory, fast/slow-weight, and test-time learning baseline models."""

from ruleshift.models.causal_delta_value import (
    CausalDeltaValueAgent,
    SlowBasePhysics,
    SlowInvariantValue,
)
from ruleshift.models.causal_imagination_v2 import CanonicalValueNet, CausalImaginationV2Agent
from ruleshift.models.dual_fast_cdv import AsymmetricDualFastNet, DualFastLatentCDVAgent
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
    "FastSlowActorCritic",
    "FastSlowLinear",
    "FastSlowLoRAAgent",
    "GatedDeltaNetAgent",
    "GatedDeltaNetNetwork",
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
    "TripleFastCDVNet",
    "UniversalLatentCDVAgent",
]
