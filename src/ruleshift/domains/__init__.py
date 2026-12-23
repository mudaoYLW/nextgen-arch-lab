"""Cross-domain non-card benchmark environments for testing architectural universality."""

from ruleshift.domains.grid_env import (
    GRID_HELD_OUT_WORLDS,
    GRID_NAMED_WORLDS,
    GRID_TRAIN_WORLDS,
    GridWorldLaw,
    RuleShiftGridEnv,
    get_grid_world,
    sample_procedural_grid_world,
)
from ruleshift.domains.scale_env import (
    SCALE_HELD_OUT_WORLDS,
    SCALE_TIERS,
    RuleShiftScaleEnv,
    ScaleTierSpec,
    ScaleWorldLaw,
    get_scale_world,
    make_scale_slot_parser,
    sample_procedural_scale_world,
    scale_slot_edges,
)
from ruleshift.domains.seq_env import (
    SEQ_HELD_OUT_WORLDS,
    SEQ_NAMED_WORLDS,
    SEQ_TRAIN_WORLDS,
    RuleShiftSeqEnv,
    SeqWorldLaw,
    get_seq_world,
    sample_procedural_seq_world,
    seq_bfs_first_action,
)

__all__ = [
    "GRID_HELD_OUT_WORLDS",
    "GRID_NAMED_WORLDS",
    "GRID_TRAIN_WORLDS",
    "GridWorldLaw",
    "RuleShiftGridEnv",
    "RuleShiftScaleEnv",
    "RuleShiftSeqEnv",
    "SCALE_HELD_OUT_WORLDS",
    "SCALE_TIERS",
    "SEQ_HELD_OUT_WORLDS",
    "SEQ_NAMED_WORLDS",
    "SEQ_TRAIN_WORLDS",
    "ScaleTierSpec",
    "ScaleWorldLaw",
    "SeqWorldLaw",
    "get_grid_world",
    "get_scale_world",
    "get_seq_world",
    "make_scale_slot_parser",
    "sample_procedural_grid_world",
    "sample_procedural_scale_world",
    "sample_procedural_seq_world",
    "scale_slot_edges",
    "seq_bfs_first_action",
]
