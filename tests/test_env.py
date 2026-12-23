"""Unit tests for RuleShift-Card environment and hidden WorldLaws."""

from __future__ import annotations

import numpy as np
import pytest

from ruleshift import CardId, NAMED_WORLDS, NUM_ACTIONS, OBS_DIM, RuleShiftEnv, sample_procedural_world
from ruleshift.env import END_TURN_ACTION


def test_reset_determinism_and_shapes() -> None:
    e1 = RuleShiftEnv(world="standard", tier=2)
    e2 = RuleShiftEnv(world="standard", tier=2)
    o1, m1 = e1.reset(seed=77)
    o2, m2 = e2.reset(seed=77)

    assert o1.shape == (OBS_DIM,)
    assert o1.dtype == np.float32
    assert m1.shape == (NUM_ACTIONS,)
    assert m1.dtype == bool
    assert np.array_equal(o1, o2)
    assert np.array_equal(m1, m2)
    assert m1[END_TURN_ACTION]


def test_illegal_action_raises() -> None:
    env = RuleShiftEnv(world="standard", tier=2)
    env.reset(seed=1)
    env.energy = 0
    env.hand = [CardId.HEAVY_BLOW, None, None, None]
    mask = env.legal_mask()
    assert not mask[0]
    with pytest.raises(ValueError):
        env.step(0)


def test_thorns_law_punishes_multihit_flurry() -> None:
    env = RuleShiftEnv(world="thorns", tier=2)
    env.reset(seed=1)
    env.hand = [CardId.FLURRY, None, None, None]
    env.energy = 3
    hp_before = env.player_hp
    res = env.step(0)
    # Flurry hits 3 times -> 3 * 5 thorns = 15 damage to player
    assert env.player_hp == hp_before - 15
    assert res.deltas[0] < 0.0


def test_shield_master_grants_strength_and_retains_block() -> None:
    env = RuleShiftEnv(world="shield_master", tier=2)
    env.reset(seed=1)
    env.hand = [CardId.IRON_WALL, None, None, None]
    env.energy = 3
    env.intent_dmg = 3
    env.step(0)
    assert env.player_str == 3
    assert env.player_block == 13
    # End turn: enemy hits for 3 -> 10 block remains -> 80% retained = 8
    env.step(END_TURN_ACTION)
    assert env.player_block == 8


def test_mirror_curse_flips_strike_and_defend() -> None:
    env = RuleShiftEnv(world="mirror_curse", tier=2)
    env.reset(seed=1)
    env.hand = [CardId.STRIKE, CardId.DEFEND, None, None]
    env.energy = 3
    hp0 = env.player_hp
    ehp0 = env.enemy_hp

    env.step(0)  # Strike hurts self by 8
    assert env.player_hp == hp0 - 8

    ehp1 = env.enemy_hp
    env.step(1)  # Defend deals 11 damage to enemy
    assert env.enemy_hp == ehp1 - 11
    assert ehp1 < ehp0


def test_procedural_worlds_are_valid() -> None:
    for s in range(25):
        w = sample_procedural_world(seed=100 + s)
        env = RuleShiftEnv(world=w, tier=2)
        obs, mask = env.reset(seed=s)
        assert obs.shape == (OBS_DIM,)
        assert mask[END_TURN_ACTION]
        res = env.step(END_TURN_ACTION)
        assert res.obs.shape == (OBS_DIM,)


def test_all_named_worlds_complete_cleanly() -> None:
    for name in NAMED_WORLDS:
        env = RuleShiftEnv(world=name, tier=2)
        obs, mask = env.reset(seed=9)
        done = False
        steps = 0
        while not done and steps < 200:
            res = env.step(END_TURN_ACTION)
            done = res.done
            steps += 1
        assert done
