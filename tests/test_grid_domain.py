"""Unit tests for the cross-domain RuleShift-Grid environment and UniversalLatentCDVAgent."""

from __future__ import annotations

import numpy as np

from ruleshift.domains import GRID_NAMED_WORLDS, RuleShiftGridEnv
from ruleshift.env import NUM_ACTIONS, OBS_DIM
from ruleshift.eval_suite import run_episode
from ruleshift.models.universal_latent_cdv import UniversalLatentCDVAgent


def test_grid_env_shapes_and_inverted_axes() -> None:
    env = RuleShiftGridEnv(world="inverted_axes")
    obs, mask = env.reset(seed=7)
    assert obs.shape == (OBS_DIM,)
    assert mask.shape == (NUM_ACTIONS,)
    assert mask.all()

    # Place agent in center (2,2) with empty cell below (3,2) and press UP (action 0 -> moves DOWN!)
    env.grid.fill(0)
    env.grid[0, 0] = 2  # Goal
    env.agent_r, env.agent_c = 2, 2
    env.step(0)  # UP -> inverted to DOWN (+1, 0)
    assert (env.agent_r, env.agent_c) == (3, 2)


def test_grid_lava_swap_inverts_lethality() -> None:
    env = RuleShiftGridEnv(world="lava_swap")
    env.reset(seed=3)
    env.grid.fill(0)
    env.grid[0, 0] = 2
    env.grid[1, 2] = 3  # Tile-A (now SAFE boost!)
    env.grid[3, 2] = 4  # Tile-B (now LETHAL!)
    env.agent_r, env.agent_c = 2, 2

    res_a = env.step(0)  # UP onto Tile-A -> survives!
    assert not res_a.done

    env.agent_r, env.agent_c = 2, 2
    res_b = env.step(1)  # DOWN onto Tile-B -> instant lethal!
    assert res_b.done and not res_b.won


def test_all_grid_worlds_reset_and_step_cleanly() -> None:
    for name in GRID_NAMED_WORLDS:
        env = RuleShiftGridEnv(world=name)
        obs, mask = env.reset(seed=11)
        assert obs.shape == (OBS_DIM,)
        res = env.step(4)
        assert res.obs.shape == (OBS_DIM,)
        assert res.deltas.shape == (8,)


def test_universal_latent_cdv_on_grid() -> None:
    ag = UniversalLatentCDVAgent(latent_dim=16, hidden_dim=48, nl_basis_dim=16, seed=1)
    ag.set_training_mode(True)
    env = RuleShiftGridEnv(world="standard")
    for ep in range(6):
        run_episode(env, ag, seed=10 + ep, allow_adapt=True)
    cloned = ag.clone()
    env_test = RuleShiftGridEnv(world="inverted_axes")
    for ep in range(3):
        out = run_episode(env_test, cloned, seed=100 + ep, allow_adapt=True)
        assert isinstance(out.won, bool)


def test_dual_fast_cdv_on_grid() -> None:
    from ruleshift.models import DualFastLatentCDVAgent

    ag = DualFastLatentCDVAgent(latent_dim=16, hidden_dim=48, nl_basis_dim=16, seed=1)
    ag.set_training_mode(True)
    env = RuleShiftGridEnv(world="standard")
    for ep in range(6):
        run_episode(env, ag, seed=10 + ep, allow_adapt=True)
    cloned = ag.clone()
    env_test = RuleShiftGridEnv(world="inverted_axes")
    for ep in range(3):
        out = run_episode(env_test, cloned, seed=100 + ep, allow_adapt=True)
        assert isinstance(out.won, bool)
    # Input rebinding matrix fast_E should have moved away from exact identity after inverted steps
    assert float((cloned.fast_E - cloned._eye_a_t).abs().max().item()) > 1e-4


def test_dual_fast_cdv_scale_invariant_prior_and_card_compat() -> None:
    from ruleshift.env import RuleShiftEnv
    from ruleshift.models import DualFastLatentCDVAgent
    from ruleshift.models.latent_cdv import ACTION_TOKEN_DIM, extract_option_token

    ag_grid = DualFastLatentCDVAgent(action_dim=5, rebind_prior_p0=0.90, seed=0)
    ag_card = DualFastLatentCDVAgent(
        action_dim=ACTION_TOKEN_DIM,
        action_encoder=extract_option_token,
        rebind_prior_p0=0.90,
        seed=0,
    )
    assert np.allclose(np.diag(ag_grid.fast_E.numpy()), 0.90, atol=1e-4)
    assert np.allclose(np.diag(ag_card.fast_E.numpy()), 0.90, atol=1e-4)

    ag_card.set_training_mode(True)
    env = RuleShiftEnv(world="standard", tier=2)
    for ep in range(4):
        run_episode(env, ag_card, seed=20 + ep, allow_adapt=True)
    cloned = ag_card.clone()
    out = run_episode(RuleShiftEnv(world="mirror_curse", tier=2), cloned, seed=99, allow_adapt=True)
    assert isinstance(out.won, bool)


def test_a5_gated_triple_fast_grid_and_card() -> None:
    from ruleshift.env import RuleShiftEnv
    from ruleshift.models import GatedTripleFastCDVAgent
    from ruleshift.models.latent_cdv import ACTION_TOKEN_DIM, extract_option_token

    # 1. Grid: verify param budget, Bayesian gate, KV memory, and 2-step imagination
    ag_g = GatedTripleFastCDVAgent(seed=1)
    assert ag_g.num_parameters() < 24_606
    ag_g.set_training_mode(True)
    env_g = RuleShiftGridEnv(world="standard")
    for ep in range(6):
        run_episode(env_g, ag_g, seed=10 + ep, allow_adapt=True)
    cg = ag_g.clone()
    assert 0.0 < cg.rebind_weight < 0.25
    env_inv = RuleShiftGridEnv(world="inverted_axes")
    for ep in range(3):
        out = run_episode(env_inv, cg, seed=200 + ep, allow_adapt=True)
        assert isinstance(out.won, bool)
    assert float((cg.fast_E - cg._eye_a_t).abs().max().item()) > 1e-4

    # 2. Card: verify same class runs cleanly with option tokens & scale-invariant prior
    ag_c = GatedTripleFastCDVAgent(
        action_dim=ACTION_TOKEN_DIM,
        action_encoder=extract_option_token,
        gamma=0.99,
        seed=1,
    )
    assert ag_c.num_parameters() < 24_606
    assert np.allclose(np.diag(ag_c.fast_E.numpy()), 0.90, atol=1e-4)
    ag_c.set_training_mode(True)
    env_c = RuleShiftEnv(world="standard", tier=2)
    for ep in range(4):
        run_episode(env_c, ag_c, seed=30 + ep, allow_adapt=True)
    cc = ag_c.clone()
    out_c = run_episode(RuleShiftEnv(world="thorns", tier=2), cc, seed=77, allow_adapt=True)
    assert isinstance(out_c.won, bool)


def test_a6_entity_triple_fast_grid_and_card() -> None:
    from ruleshift.env import RuleShiftEnv
    from ruleshift.models import EntityTripleFastCDVAgent, card_obs_to_entities, grid_obs_to_entities
    from ruleshift.models.latent_cdv import ACTION_TOKEN_DIM, extract_option_token

    ag_g = EntityTripleFastCDVAgent(entity_parser=grid_obs_to_entities, global_dim=16, content_in_dim=6, pos_dim=3, seed=1)
    assert ag_g.num_parameters() < 24_606
    ag_g.set_training_mode(True)
    env_g = RuleShiftGridEnv(world="standard")
    for ep in range(6):
        run_episode(env_g, ag_g, seed=10 + ep, allow_adapt=True)
    cg = ag_g.clone()
    out_g = run_episode(RuleShiftGridEnv(world="lava_swap"), cg, seed=201, allow_adapt=True)
    assert isinstance(out_g.won, bool)

    ag_c = EntityTripleFastCDVAgent(
        action_dim=ACTION_TOKEN_DIM,
        action_encoder=extract_option_token,
        entity_parser=card_obs_to_entities,
        global_dim=16,
        content_in_dim=11,
        pos_dim=3,
        gamma=0.99,
        seed=1,
    )
    assert ag_c.num_parameters() < 24_606
    ag_c.set_training_mode(True)
    env_c = RuleShiftEnv(world="standard", tier=2)
    for ep in range(4):
        run_episode(env_c, ag_c, seed=30 + ep, allow_adapt=True)
    cc = ag_c.clone()
    out_c = run_episode(RuleShiftEnv(world="mirror_curse", tier=2), cc, seed=88, allow_adapt=True)
    assert isinstance(out_c.won, bool)



