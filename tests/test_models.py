"""Unit tests for all frontier baseline architectures (B1..B4)."""

from __future__ import annotations

import pytest

from ruleshift.baselines import PurePPOAgent
from ruleshift.env import RuleShiftEnv
from ruleshift.eval_suite import evaluate_frozen, run_episode
from ruleshift.models import (
    CausalDeltaValueAgent,
    CausalImaginationV2Agent,
    FastSlowLoRAAgent,
    GatedDeltaNetAgent,
    LatentCDVAgent,
    TitansMemoryAgent,
    TTTWorldModelAgent,
)
from ruleshift.pretrain import meta_pretrain


@pytest.mark.parametrize(
    "factory",
    [
        lambda: PurePPOAgent(hidden_dim=64, update_every_episodes=2, ppo_epochs=2, seed=1),
        lambda: FastSlowLoRAAgent(hidden_dim=64, rank=4, ppo_epochs=2, seed=1),
        lambda: GatedDeltaNetAgent(hidden_dim=48, num_heads=4, head_dim=8, update_every=2, ppo_epochs=2, seed=1),
        lambda: TitansMemoryAgent(hidden_dim=48, key_dim=8, mem_hidden=16, val_dim=8, seed=1),
        lambda: TTTWorldModelAgent(hidden_dim=48, latent_dim=8, train_update_every=2, ppo_epochs=2, seed=1),
        lambda: CausalDeltaValueAgent(phys_hidden=48, value_hidden=64, learned_basis_dim=8, seed=1),
        lambda: CausalImaginationV2Agent(phys_hidden=48, value_hidden=64, learned_basis_dim=8, seed=1),
        lambda: LatentCDVAgent(latent_dim=16, hidden_dim=48, nl_basis_dim=16, seed=1),
    ],
)
def test_agent_pretrain_clone_and_adapt(factory) -> None:
    agent = factory()
    assert agent.num_parameters() > 0

    stats = meta_pretrain(agent, num_world_cycles=3, episodes_per_world=3, tier=1, seed=11)
    assert stats["total_episodes"] == 9.0

    cloned = agent.clone()
    env = RuleShiftEnv(world="thorns", tier=1)
    for ep in range(3):
        run_episode(env, cloned, seed=100 + ep, allow_adapt=True)

    wr = evaluate_frozen(cloned, "thorns", episodes=4, tier=1, base_seed=500)
    assert 0.0 <= wr <= 1.0
