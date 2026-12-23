"""Unified Agent protocol for RuleShift-Lab experiments.

Every architecture—from pure PPO and Transformer baselines to Gated DeltaNet,
Titans, Fast-LoRA, or novel original architectures—implements this minimal
interface so all models are judged on the exact same 4-exam benchmark.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import numpy as np


class BaseAgent(ABC):
    """Minimal agent contract for RuleShift benchmarks."""

    name: str = "unnamed_agent"

    @abstractmethod
    def act(self, obs: np.ndarray, legal_mask: np.ndarray, *, deterministic: bool = False) -> int:
        """Select a legal action given observation and boolean legal mask."""

    def observe_transition(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
        deltas: np.ndarray,
        legal_mask: np.ndarray,
        next_legal_mask: np.ndarray,
        *,
        allow_adapt: bool = True,
    ) -> None:
        """Optional hook called after every environment step.

        - Online/fast-weight/surprise architectures can update fast memory here when allow_adapt=True.
        - Standard RL baselines can buffer transitions here.
        """

    def on_episode_end(self, *, won: bool, allow_adapt: bool = True) -> None:
        """Optional hook called at the end of every episode."""

    def reset_fast_state(self) -> None:
        """Reset intra-world / intra-episode fast memory (if any) without wiping slow weights."""

    def num_parameters(self) -> int:
        """Return trainable parameter count for strict param-parity comparisons."""
        return 0
