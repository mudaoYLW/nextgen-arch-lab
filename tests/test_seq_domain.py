"""Unit tests for Domain 3 (RuleShift-Seq symbolic 4-register sequence machine) and A5/A6 compatibility."""

from __future__ import annotations

import numpy as np
import torch

from ruleshift.domains import (
    SEQ_NAMED_WORLDS,
    RuleShiftSeqEnv,
    get_seq_world,
    seq_bfs_first_action,
)
from ruleshift.env import NUM_ACTIONS, OBS_DIM
from ruleshift.eval_suite import run_episode
from ruleshift.models import (
    EntityTripleFastCDVAgent,
    EquivariantEntityCDVAgent,
    GatedTripleFastCDVAgent,
    seq_obs_to_entities,
    seq_obs_to_equivariant,
)


def test_seq_env_shapes_and_cursed_symbol_fault() -> None:
    env = RuleShiftSeqEnv(world="cursed_symbol")
    obs, mask = env.reset(seed=7)
    assert obs.shape == (OBS_DIM,)
    assert mask.shape == (NUM_ACTIONS,)
    assert mask.all()

    # Place symbol 1 under cursor; INC (+1 -> 2) triggers lethal fault, OP4 (complement 4-1=3) jumps safely over 2!
    env.seq = (1, 0, 0, 0)
    env.goal = (3, 0, 0, 0)
    env.pos = 0
    env.done = False
    res_safe = env.step(4)  # Complement 4 - 1 = 3 -> reaches goal safely!
    assert res_safe.won and res_safe.done

    env.reset(seed=7)
    env.seq = (1, 0, 0, 0)
    env.goal = (3, 0, 0, 0)
    env.pos = 0
    env.done = False
    res_fault = env.step(0)  # INC 1 -> 2 (forbidden symbol!) -> instant fault!
    assert res_fault.done and (not res_fault.won) and (res_fault.reward <= -1.2)


def test_seq_env_mod_multiply_inverse_and_bfs_solvable() -> None:
    law = get_seq_world("mod_multiply")
    for s in range(5):
        # Verify OP1=(3s+1)%5 is exact inverse of OP0=(2s+3)%5 over F_5
        y = (law.mul_a * s + law.add_a) % 5
        x_back = (law.mul_b * y + law.add_b) % 5
        assert x_back == s

    for name in SEQ_NAMED_WORLDS:
        env = RuleShiftSeqEnv(world=name)
        obs, _ = env.reset(seed=13)
        assert obs.shape == (OBS_DIM,)
        a, dist = seq_bfs_first_action(env.seq, env.pos, env.goal, get_seq_world(name), max_depth=6)
        assert a >= 0 and dist <= 6


def test_a5_and_a6_run_cleanly_on_seq() -> None:
    for agent in [
        GatedTripleFastCDVAgent(seed=1),
        EntityTripleFastCDVAgent(
            entity_parser=seq_obs_to_entities,
            global_dim=16,
            content_in_dim=12,
            pos_dim=3,
            seed=1,
        ),
    ]:
        assert agent.num_parameters() < 24_606
        agent.set_training_mode(True)
        env = RuleShiftSeqEnv(world="standard")
        for ep in range(4):
            run_episode(env, agent, seed=10 + ep, allow_adapt=True)
        cloned = agent.clone()
        out = run_episode(RuleShiftSeqEnv(world="op_permute"), cloned, seed=99, allow_adapt=True)
        assert isinstance(out.won, bool)


def test_a7_equivariant_cdv_invariants_and_zero_drift() -> None:
    # 1. Pure splitter must completely ignore precomputed match_frac / circular-distance shortcuts obs[4..9], obs[12..15]
    env = RuleShiftSeqEnv(world="standard")
    obs, _ = env.reset(seed=42)
    obs_corrupted = obs.copy()
    obs_corrupted[4:10] = 999.0
    obs_corrupted[12:16] = -999.0
    g1, u1, c1, p1 = seq_obs_to_equivariant(obs)
    g2, u2, c2, p2 = seq_obs_to_equivariant(obs_corrupted)
    assert g1.shape == (5,) and u1.shape == (4, 5) and c1.shape == (4, 5) and p1.shape == (4, 4)
    assert np.array_equal(g1, g2) and np.array_equal(u1, u2) and np.array_equal(c1, c2) and np.array_equal(p1, p2)

    # 2. Strict parameter parity (< 24,606) + clean pretrain & H=1/2/3 rollout modes
    agent = EquivariantEntityCDVAgent(seed=7)
    assert agent.num_parameters() < 24_606
    agent.set_training_mode(True)
    for ep in range(8):
        run_episode(env, agent, seed=20 + ep, allow_adapt=True)

    cloned = agent.clone()
    slow_snapshot = [p.detach().clone() for p in cloned.net.parameters()]

    # 3. Verify zero reliance on `deltas` (NaN deltas must not corrupt fast weights!) & exact 0.0 slow-weight drift
    for depth, world in [(1, "cipher_invert"), (2, "cursed_symbol"), (3, "mod_multiply")]:
        cloned.rollout_depth = depth
        cloned.reset_fast_state()
        env_w = RuleShiftSeqEnv(world=world)
        o, m = env_w.reset(seed=100 + depth)
        for _ in range(6):
            a = cloned.act(o, m, deterministic=False)
            res = env_w.step(a)
            cloned.observe_transition(
                o, a, res.reward, res.obs, res.done,
                np.full_like(res.deltas, np.nan),  # poisoned deltas must be strictly ignored!
                m, res.legal_mask, allow_adapt=True,
            )
            o, m = res.obs, res.legal_mask
            if res.done:
                break
        assert np.isfinite(cloned.tok_rls_id.S).all()
        assert np.isfinite(cloned.copy_rls_id.S).all()
        assert np.isfinite(cloned.glob_rls_id.S).all()
        assert np.isfinite(cloned.out_rls_id.S).all()

    for before, after in zip(slow_snapshot, cloned.net.parameters()):
        assert torch.equal(before, after)
