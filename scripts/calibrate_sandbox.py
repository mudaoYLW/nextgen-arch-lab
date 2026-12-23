"""Sandbox calibration & baseline benchmark script.

Verifies three essential scientific properties of RuleShift-Card:
1. Speed: Environment throughput (steps/sec) is fast enough for rapid architecture iteration.
2. Calibration: Random scores low, Standard-Locked collapses on shifted worlds,
   and World-Aware Oracle scores high across every world (proving solvability).
3. Baseline floor: Runs the 4-Exam Evaluation Suite on PurePPOAgent.
"""

from __future__ import annotations

import time
import numpy as np

from ruleshift import NAMED_WORLDS, RuleShiftEnv
from ruleshift.baselines import PurePPOAgent, RandomAgent, RuleHeuristicAgent
from ruleshift.eval_suite import evaluate_frozen, run_four_exams


def benchmark_speed(n_episodes: int = 500, tier: int = 2) -> tuple[float, float]:
    env = RuleShiftEnv(world="standard", tier=tier, seed=0)
    agent = RandomAgent(seed=0)
    steps = 0
    t0 = time.perf_counter()
    for ep in range(n_episodes):
        obs, mask = env.reset(seed=ep)
        done = False
        while not done:
            action = agent.act(obs, mask)
            res = env.step(action)
            obs, mask, done = res.obs, res.legal_mask, res.done
            steps += 1
    dt = time.perf_counter() - t0
    return steps / dt, n_episodes / dt


def run_calibration(episodes_per_world: int = 120, tier: int = 2) -> None:
    print(f"\n=== RuleShift-Card Calibration (Tier {tier}, {episodes_per_world} eps/world) ===")
    print(f"{'World':<16} {'Random':>8} {'Std-Lock':>10} {'Oracle':>8} {'Gap(O-S)':>10}")
    print("-" * 56)

    std_agent = RuleHeuristicAgent("standard", name="std_locked")
    rand_agent = RandomAgent(seed=123)

    gaps = []
    for w_name, world in NAMED_WORLDS.items():
        oracle = RuleHeuristicAgent(world, name=f"oracle_{w_name}")
        r_wr = evaluate_frozen(rand_agent, world, episodes=episodes_per_world, tier=tier, deterministic=False)
        s_wr = evaluate_frozen(std_agent, world, episodes=episodes_per_world, tier=tier, deterministic=True)
        o_wr = evaluate_frozen(oracle, world, episodes=episodes_per_world, tier=tier, deterministic=True)
        gap = (o_wr - s_wr) * 100.0
        if w_name != "standard":
            gaps.append(gap)
        print(f"{w_name:<16} {r_wr*100:7.1f}% {s_wr*100:9.1f}% {o_wr*100:7.1f}% {gap:+9.1f}pp")

    print("-" * 56)
    print(f"Mean Oracle vs Std-Locked gap on shifted worlds: {np.mean(gaps):+.1f}pp\n")


def main() -> None:
    steps_s, eps_s = benchmark_speed(n_episodes=400, tier=2)
    print(f"Throughput (Tier 2, 1 CPU core): {steps_s:,.0f} steps/s  ({eps_s:,.0f} episodes/s)")

    run_calibration(episodes_per_world=120, tier=2)

    print("Running 4-Exam Evaluation Suite on PurePPOAgent (control baseline)...")
    t0 = time.perf_counter()
    report = run_four_exams(
        lambda: PurePPOAgent(hidden_dim=64, lr=1e-3, seed=42),
        tier=2,
        eval_episodes=30,
        checkpoints=(1, 5, 10, 25),
        num_transfer_worlds=6,
        seed=42,
    )
    dt = time.perf_counter() - t0
    print(report.summary_table())
    print(f"4-Exam wall time: {dt:.2f}s")


if __name__ == "__main__":
    main()
