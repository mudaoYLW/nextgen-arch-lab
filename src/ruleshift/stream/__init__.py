"""Domain 5 (`RuleShift-Stream`) & `A10` (`TriMemoryTransformer`) pure-token sequence package."""

from ruleshift.stream.benchmark import (
    STREAM_TASKS,
    VOCAB_SIZE,
    StreamBatch,
    sample_stream_batch,
)
from ruleshift.stream.models import (
    GatedCausalAttention,
    GatedDeltaNetFastLayer,
    StreamLanguageModel,
    StreamModelConfig,
    TitansFastMLPLayer,
    TriMemoryFastLayer,
    TriMemoryState,
    build_stream_model,
)

__all__ = [
    "GatedCausalAttention",
    "GatedDeltaNetFastLayer",
    "STREAM_TASKS",
    "StreamBatch",
    "StreamLanguageModel",
    "StreamModelConfig",
    "TitansFastMLPLayer",
    "TriMemoryFastLayer",
    "TriMemoryState",
    "VOCAB_SIZE",
    "build_stream_model",
    "sample_stream_batch",
]
