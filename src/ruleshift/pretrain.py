"""Shared meta-pretraining loop ensuring identical world budgets across all agents.

Strictly separates training worlds from held-out test worlds:
- Training worlds: TRAIN_NAMED_WORLDS + procedural seeds [0..29]
- Held-out test worlds (NEVER seen here): HELD_OUT_TEST_WORLDS + procedural seeds [900+]
"""

from __future__ import annotations

import numpy as np

from ruleshift.agent import BaseAgent
from ruleshift.env import RuleShiftEnv
from ruleshift.eval_suite import TRAIN_NAMED_WORLDS, run_episode
from ruleshift.worlds import WorldLaw, get_world, sample_procedural_world


def build_training_world_pool(num_procedural: int = 24) -> list[WorldLaw]:
    """Build the strictly disjoint training world pool."""
    pool: list[WorldLaw] = [get_world(name) for name in TRAIN_NAMED_WORLDS]
    for s in range(num_procedural):
        pool.append(sample_procedural_world(seed=s))
    return pool


def meta_pretrain(
    agent: BaseAgent,
    *,
    num_world_cycles: int = 50,
    episodes_per_world: int = 10,
    tier: int = 2,
    seed: int = 2026,
    verbose: bool = False,
) -> dict[str, float]:
    """Pre-train an agent across the shared training world pool.

    Always starts with 4 cycles on `standard` so every model establishes basic
    combat fundamentals, then cycles uniformly through the full training pool.
    If an agent exposes `set_training_mode(bool)` or `consolidate_sleep()`, those
    hooks are invoked cleanly at world boundaries.
    """
    rng = np.random.default_rng(seed)
    pool = build_training_world_pool(num_procedural=24)

    if hasattr(agent, "set_training_mode"):
        agent.set_training_mode(True)  # type: ignore[attr-defined]

    total_wins = 0
    total_eps = 0
    recent_wins: list[int] = []

    for cycle in range(num_world_cycles):
        if cycle < 4 or cycle % 6 == 0:
            world = get_world("standard")
        else:
            world = pool[int(rng.integers(0, len(pool)))]

        agent.reset_fast_state()
        env = RuleShiftEnv(world=world, tier=tier)

        for ep in range(episodes_per_world):
            out = run_episode(
                env,
                agent,
                seed=seed + cycle * 100 + ep,
                allow_adapt=True,
                deterministic=False,
            )
            w_int = int(out.won)
            total_wins += w_int
            total_eps += 1
            recent_wins.append(w_int)
            if len(recent_wins) > 100:
                recent_wins.pop(0)

        if hasattr(agent, "consolidate_sleep"):
            agent.consolidate_sleep()  # type: ignore[attr-defined]

        if verbose and (cycle + 1) % 10 == 0:
            print(
                f"  [{agent.name}] cycle {cycle+1}/{num_world_cycles} "
                f"recent100_wr={np.mean(recent_wins)*100:5.1f}%"
            )

    if hasattr(agent, "set_training_mode"):
        agent.set_training_mode(False)  # type: ignore[attr-defined]
    agent.reset_fast_state()

    return {
        "total_episodes": float(total_eps),
        "overall_wr": total_wins / float(max(1, total_eps)),
        "recent100_wr": float(np.mean(recent_wins)) if recent_wins else 0.0,
    }
