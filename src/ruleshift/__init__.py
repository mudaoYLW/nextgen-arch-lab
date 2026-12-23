"""RuleShift Lab: Fast scientific sandbox for Few-Shot Rule Induction & Continual Learning."""

from ruleshift.cards import CARD_SPECS, CardId, CardSpec, NUM_CARD_TYPES
from ruleshift.env import NUM_ACTIONS, OBS_DIM, RuleShiftEnv, StepResult
from ruleshift.worlds import NAMED_WORLDS, WorldLaw, get_world, sample_procedural_world

__all__ = [
    "CARD_SPECS",
    "CardId",
    "CardSpec",
    "NAMED_WORLDS",
    "NUM_ACTIONS",
    "NUM_CARD_TYPES",
    "OBS_DIM",
    "RuleShiftEnv",
    "StepResult",
    "WorldLaw",
    "get_world",
    "sample_procedural_world",
]
