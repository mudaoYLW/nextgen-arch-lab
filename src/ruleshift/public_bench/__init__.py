"""Public third-party sequence/memory benchmarks and fair parameter-matched baselines.

Zero custom disjoint-vocab shortcuts, zero domain-specific hardcoding:
  - `mqar.py`   : Official Zoology MQAR (Arora et al., ICLR 2024), 4x/8x length extrapolation,
                  and Stateful Key-Overwrite Recall (shared vocab V=8192/4096).
  - `models.py` : Strictly 1-mixer-per-block models with <3% parameter spread:
                  Transformer (RoPE / NoPE / SWA), Exact Per-Token GatedDeltaNet (WY + ShortConv),
                  Official `fla` GatedDeltaNet wrapper, SWA+GDN Hybrid, and SWA+TriMemory.
  - `text_lm.py`: Real English Causal LM (WikiText-103, GPT-2 BPE) validation PPL,
                  1K-8K Passkey Retrieval, and VRAM / throughput profiling.
"""

from ruleshift.public_bench.models import (
    PUBLIC_ARCHS,
    PublicModelConfig,
    PublicSequenceLM,
    build_public_model,
    has_official_fla,
    split_weight_decay_params,
)
from ruleshift.public_bench.mqar import (
    MQARBatch,
    generate_mqar_batch,
    generate_overwrite_mqar_batch,
)

__all__ = [
    "MQARBatch",
    "PUBLIC_ARCHS",
    "PublicModelConfig",
    "PublicSequenceLM",
    "build_public_model",
    "generate_mqar_batch",
    "generate_overwrite_mqar_batch",
    "has_official_fla",
    "split_weight_decay_params",
]
