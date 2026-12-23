"""Domain 3 Blind Test: 8 architectures (B0..B4 vs A4.2, A5.1, A6) on RuleShift-Seq.

Pure Symbolic / Algorithmic 4-Register Sequence Rule Induction (ZERO cards, ZERO spatial grid!):
- Training pool (disjoint): standard, step2_arith, auto_advance, coupled_neighbor + 20 procedural rules.
- Strictly held-out unseen symbolic worlds:
    1. cipher_invert  (inverted +1<->-1, R<->L, tape rotate)
    2. mod_multiply   (nonlinear Galois-field F_5 affine (2s+3)%5 + coupled ripple + rotate)
    3. op_permute     (all 5 CPU opcodes scrambled into unknown ISA)
    4. cursed_symbol  (lethal forbidden symbol s==2 fault + complement operator 4-s)
- Equal ~20K-24.6K parameter budget & identical 1,800-episode pretraining across all 8 architectures.
- B2/B3/B4 receive full 8-dim deltas; A4/A5/A6 ignore deltas completely with ZERO test-time backprop!
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time
import numpy as np
import torch

from ruleshift.baselines import PurePPOAgent
from ruleshift.domains import (
    SEQ_HELD_OUT_WORLDS,
    SEQ_TRAIN_WORLDS,
    RuleShiftSeqEnv,
    get_seq_world,
    sample_procedural_seq_world,
)
from ruleshift.eval_suite import run_episode
from ruleshift.models import (
    DeltaWorldTransformerAgent,
    DualFastLatentCDVAgent,
    EntityTripleFastCDVAgent,
    EquivariantEntityCDVAgent,
    EquivariantSlotCDVAgent,
    FastSlowLoRAAgent,
    GatedDeltaNetAgent,
    GatedTripleFastCDVAgent,
    TitansMemoryAgent,
    TTTWorldModelAgent,
    seq_obs_to_entities,
    seq_obs_to_slots,
    seq_slot_edges,
)


def build_seq_contenders(seed: int = 42) -> list[tuple[str, object]]:
    return [
        ("B0", PurePPOAgent(hidden_dim=112, lr=1.5e-3, update_every_episodes=4, ppo_epochs=3, seed=seed, name="B0_pure_ppo")),
        ("B1", FastSlowLoRAAgent(hidden_dim=104, rank=8, slow_lr=1.5e-3, fast_lr=8e-3, ppo_epochs=3, seed=seed, name="B1_fast_slow_lora")),
        ("B2", GatedDeltaNetAgent(hidden_dim=64, num_heads=4, head_dim=16, lr=1.5e-3, update_every=4, ppo_epochs=3, seed=seed, name="B2_gated_deltanet")),
        ("B3", TitansMemoryAgent(hidden_dim=64, key_dim=16, mem_hidden=32, val_dim=16, lr=1.5e-3, seed=seed, name="B3_titans_memory")),
        ("B4", TTTWorldModelAgent(hidden_dim=64, latent_dim=16, wm_lr=2e-3, policy_lr=1.5e-3, fast_lr=6e-3, ppo_epochs=3, seed=seed, name="B4_ttt_world_model")),
        ("A4", DualFastLatentCDVAgent(latent_dim=20, hidden_dim=64, nl_basis_dim=24, lr=1.5e-3, seed=seed, name="A4_dual_fast_cdv")),
        ("A5", GatedTripleFastCDVAgent(seed=seed, name="A5_gated_triple_fast")),
        (
            "A6",
            EntityTripleFastCDVAgent(
                entity_parser=seq_obs_to_entities,
                global_dim=16,
                content_in_dim=12,
                pos_dim=3,
                seed=seed,
                name="A6_entity_triple_fast",
            ),
        ),
        (
            "A7",
            EquivariantEntityCDVAgent(
                seed=seed,
                name="A7_equivariant_cdv",
            ),
        ),
        (
            "A8",
            EquivariantSlotCDVAgent(
                slot_parser=seq_obs_to_slots,
                rel_edges=seq_slot_edges(),
                g_dim=5,
                x_dim=5,
                c_dim=5,
                p_dim=4,
                gamma=0.96,
                seed=seed,
                name="A8_equivariant_slot",
            ),
        ),
        (
            "A9",
            DeltaWorldTransformerAgent(
                slot_parser=seq_obs_to_slots,
                rel_edges=seq_slot_edges(),
                g_dim=5,
                x_dim=5,
                c_dim=5,
                p_dim=4,
                gamma=0.96,
                scale="tiny",
                seed=seed,
                name="A9_delta_world",
            ),
        ),
    ]


def seq_meta_pretrain(agent, *, cycles: int = 180, eps_per_world: int = 10, seed: int = 42) -> float:
    rng = np.random.default_rng(seed)
    pool = [get_seq_world(w) for w in SEQ_TRAIN_WORLDS] + [
        sample_procedural_seq_world(s) for s in range(20)
    ]
    if hasattr(agent, "set_training_mode"):
        agent.set_training_mode(True)

    recent: list[int] = []
    for c in range(cycles):
        world = get_seq_world("standard") if (c < 15 or c % 3 == 0) else pool[int(rng.integers(0, len(pool)))]
        agent.reset_fast_state()
        env = RuleShiftSeqEnv(world=world)
        for ep in range(eps_per_world):
            out = run_episode(env, agent, seed=seed + c * 100 + ep, allow_adapt=True, deterministic=False)
            recent.append(int(out.won))
            if len(recent) > 100:
                recent.pop(0)
        if hasattr(agent, "consolidate_sleep"):
            agent.consolidate_sleep()

    if hasattr(agent, "set_training_mode"):
        agent.set_training_mode(False)
    agent.reset_fast_state()
    return float(np.mean(recent)) if recent else 0.0


def eval_seq_frozen(agent, world, *, episodes: int = 50, noise_level: float = 0.0, base_seed: int = 50_000) -> float:
    env = RuleShiftSeqEnv(world=world, noise_level=noise_level)
    wins = 0
    for ep in range(episodes):
        out = run_episode(env, agent, seed=base_seed + ep, allow_adapt=False, deterministic=True)
        wins += int(out.won)
    return wins / float(episodes)


def run_seq_four_exams(agent_factory, *, eval_eps: int = 50, seed: int = 42) -> dict:
    checkpoints = (1, 5, 10, 25)
    max_ep = max(checkpoints)
    exam1: dict[int, list[float]] = {k: [] for k in checkpoints}
    per_world_ep10: dict[str, float] = {}

    probe = agent_factory()
    steps = 0
    t0 = time.perf_counter()

    # Exam 1: Strictly Held-Out Algorithmic Shift Worlds
    for wi, w_name in enumerate(SEQ_HELD_OUT_WORLDS):
        ag = agent_factory()
        ag.reset_fast_state()
        env = RuleShiftSeqEnv(world=w_name)
        for ep in range(1, max_ep + 1):
            out = run_episode(env, ag, seed=seed + wi * 1000 + ep, allow_adapt=True)
            steps += max(1, out.turns)
            if ep in exam1:
                wr = eval_seq_frozen(ag, w_name, episodes=eval_eps, base_seed=50_000 + wi * 1000)
                exam1[ep].append(wr)
                if ep == 10:
                    per_world_ep10[w_name] = wr

    step_ms = (time.perf_counter() - t0) * 1000.0 / max(1, steps)

    # Exam 2: Zero Forgetting on standard after traversing all 4 conflicting symbolic worlds
    ag_c = agent_factory()
    ag_c.reset_fast_state()
    env_c = RuleShiftSeqEnv(world="standard")
    for ep in range(1, 6):
        run_episode(env_c, ag_c, seed=seed + 10_000 + ep, allow_adapt=True)
    w0_before = eval_seq_frozen(ag_c, "standard", episodes=eval_eps, base_seed=60_000)

    for wi, w_name in enumerate(SEQ_HELD_OUT_WORLDS, start=1):
        ag_c.reset_fast_state()
        env_c.set_world(w_name)
        for ep in range(1, 21):
            run_episode(env_c, ag_c, seed=seed + 10_000 + wi * 500 + ep, allow_adapt=True)

    ag_c.reset_fast_state()
    w0_after = eval_seq_frozen(ag_c, "standard", episodes=eval_eps, base_seed=60_000)

    # Exam 4: Noise robustness (50% opcode jitter on held-out symbolic worlds)
    noisy_scores = []
    for wi, w_name in enumerate(["cipher_invert", "op_permute", "cursed_symbol"]):
        ag_n = agent_factory()
        ag_n.reset_fast_state()
        env_n = RuleShiftSeqEnv(world=w_name, noise_level=0.5)
        for ep in range(1, 11):
            run_episode(env_n, ag_n, seed=seed + 30_000 + wi * 500 + ep, allow_adapt=True)
        noisy_scores.append(
            eval_seq_frozen(ag_n, w_name, episodes=eval_eps, noise_level=0.5, base_seed=80_000 + wi * 500)
        )

    return {
        "agent_name": probe.name,
        "params": probe.num_parameters(),
        "exam1": {k: float(np.mean(v)) for k, v in exam1.items()},
        "per_world_ep10": per_world_ep10,
        "w0_before": w0_before,
        "w0_after": w0_after,
        "forgetting_pp": (w0_before - w0_after) * 100.0,
        "exam4_noisy": float(np.mean(noisy_scores)),
        "step_ms": step_ms,
    }


def _worker(job: tuple[str, int, int, int, int]) -> dict:
    tag, cycles, eps_per_world, eval_eps, seed = job
    torch.set_num_threads(1)
    agent = dict(build_seq_contenders(seed=seed))[tag]
    t0 = time.perf_counter()
    pre_wr = seq_meta_pretrain(agent, cycles=cycles, eps_per_world=eps_per_world, seed=seed)
    pt_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    res = run_seq_four_exams(agent.clone, eval_eps=eval_eps, seed=seed)
    ev_s = time.perf_counter() - t1
    res["tag"] = tag
    res["pre_wr"] = pre_wr
    res["pretrain_s"] = pt_s
    res["eval_s"] = ev_s
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Domain 3 blind test on RuleShift-Seq")
    parser.add_argument("--cycles", type=int, default=180)
    parser.add_argument("--eps-per-world", type=int, default=10)
    parser.add_argument("--eval-eps", type=int, default=50)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--only", type=str, default="")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-json", type=str, default="")
    args = parser.parse_args()

    all_tags = ["B0", "B1", "B2", "B3", "B4", "A4", "A5", "A6", "A7", "A8", "A9"]
    tags = [t.strip() for t in args.only.split(",") if t.strip()] if args.only else all_tags
    jobs = [(t, args.cycles, args.eps_per_world, args.eval_eps, args.seed) for t in tags]

    print(
        f"=== DOMAIN 3 BLIND TEST: RuleShift-Seq (4-Register Symbolic Rule Induction) ===\n"
        f"Pretraining: {args.cycles} cycles x {args.eps_per_world} eps = {args.cycles*args.eps_per_world} eps/model | eval_eps={args.eval_eps}\n",
        flush=True,
    )
    t_all = time.perf_counter()
    results = []
    with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
        for r in pool.map(_worker, jobs):
            pw = " ".join(f"{k[:4]}={v*100:4.0f}%" for k, v in r["per_world_ep10"].items())
            e1 = r["exam1"]
            print(
                f"[{r['tag']}] {r['agent_name']:<21} params={r['params']:>6,} pre={r['pretrain_s']:4.1f}s ev={r['eval_s']:4.1f}s "
                f"({r['step_ms']:5.2f}ms/st) | PreWR={r['pre_wr']*100:4.1f}% | "
                f"E1: ep1={e1[1]*100:5.1f}% ep5={e1[5]*100:5.1f}% ep10={e1[10]*100:5.1f}% ep25={e1[25]*100:5.1f}% | "
                f"[{pw}] | W0={r['w0_before']*100:4.0f}->{r['w0_after']*100:4.0f}% | E4={r['exam4_noisy']*100:5.1f}%",
                flush=True,
            )
            results.append(r)

    print(f"\n================ DOMAIN 3 SYMBOLIC LEADERBOARD (wall={time.perf_counter()-t_all:.1f}s) ================")
    hdr = f"{'ID':<4} {'Model':<21} {'Params':>7} {'PreWR':>6} {'E1@1':>6} {'E1@5':>6} {'E1@10':>6} {'E1@25':>6} {'ciph/mod/perm/curs @10':<24} {'W0->W0':>11} {'E4(Nse)':>8} {'ms/st':>7}"
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        e1 = r["exam1"]
        pw = r["per_world_ep10"]
        pws = f"{pw['cipher_invert']*100:3.0f}/{pw['mod_multiply']*100:3.0f}/{pw['op_permute']*100:3.0f}/{pw['cursed_symbol']*100:3.0f}%"
        print(
            f"{r['tag']:<4} {r['agent_name']:<21} {r['params']:>7,} {r['pre_wr']*100:5.1f}% "
            f"{e1[1]*100:5.1f}% {e1[5]*100:5.1f}% {e1[10]*100:5.1f}% {e1[25]*100:5.1f}% "
            f"{pws:<24} {r['w0_before']*100:4.0f}->{r['w0_after']*100:4.0f}% {r['exam4_noisy']*100:7.1f}% {r['step_ms']:6.2f}"
        )

    if args.out_json:
        p = Path(args.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
