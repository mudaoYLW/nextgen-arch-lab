"""A9 Multi-Scale Parameter Expansion & Theoretical Showdown Runner (CPU & NVIDIA L4/A100 CUDA).

Runs controlled Scaling Law experiments on Domain 4 (`RuleShift-Scale`: S1 / S2 / S3), comparing:
  1. `A9-Full` across scales: `tiny (~25K) -> small (~155K) -> medium (~720K) -> large (~2.6M)` (+ `xl ~9.2M`)
  2. `B0-Entity` (Scaled Static Entity-Transformer PPO baseline with matching width/depth, zero fast weights)
  3. Theoretical fast-weight ablations at matching scale (`small` / `medium`):
       - `A9-GDN1st`   (1st-order Gated DeltaNet replacing Block-Woodbury Kalman-Delta)
       - `A9-NoEpi`    (Scratchpad-only, disabling infinite-rank Episodic Entity Attention)
       - `A9-NoScratch`(Episodic-only, disabling Kalman-Delta Scratchpad & Peer Transport)
  4. Fast-memory & latency scaling profile comparing `A9` (Zero-Kronecker) vs `A8` (Kronecker RLS).

Example (local CPU quick test):
  uv run python scripts/run_a9_scaling_curve.py --tier S2 --scales tiny,small --cycles 120 --device cpu

Example (NVIDIA L4 GPU full scaling curve):
  uv run python scripts/run_a9_scaling_curve.py --tier S2 --scales tiny,small,medium,large --ablations --cycles 260 --device cuda
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ruleshift.agent import BaseAgent
from ruleshift.domains import (
    SCALE_HELD_OUT_WORLDS,
    SCALE_TIERS,
    RuleShiftScaleEnv,
    make_scale_slot_parser,
    sample_procedural_scale_world,
    scale_slot_edges,
)
from ruleshift.eval_suite import run_episode
from ruleshift.models import (
    DeltaWorldConfig,
    DeltaWorldTransformerAgent,
    GatedEntityBlock,
)


# ---------------------------------------------------------------------------
# Fair Scaled Static Baseline (`B0-Entity`: Matching GatedEntityBlock Transformer, Zero Fast Weights)
# ---------------------------------------------------------------------------

class ScaledEntityPPOAgent(BaseAgent):
    """Static Entity-Transformer actor-critic baseline with exact matching `DeltaWorldConfig` scale."""

    def __init__(
        self,
        *,
        tier: str = "S2",
        scale: str = "small",
        gamma: float = 0.96,
        lr: float | None = None,
        device: str | torch.device = "cpu",
        seed: int = 42,
        name: str = "B0_scaled_entity_ppo",
    ) -> None:
        torch.manual_seed(seed)
        self.name = name
        self.rng = np.random.default_rng(seed)
        self.device = torch.device(device)
        self.spec = SCALE_TIERS[tier]
        self.slot_parser = make_scale_slot_parser(tier)
        self.gamma = float(gamma)
        self.cfg = DeltaWorldConfig.from_scale(scale)

        c = self.cfg
        self.glob_embed = nn.Sequential(nn.Linear(self.spec.g_dim, c.d_model), nn.RMSNorm(c.d_model), nn.SiLU())
        self.ent_in = nn.Sequential(
            nn.Linear(self.spec.x_dim + self.spec.c_dim + self.spec.p_dim, c.d_model),
            nn.RMSNorm(c.d_model),
            nn.SiLU(),
            nn.Linear(c.d_model, c.d_model),
        )
        self.blocks = nn.ModuleList(
            [GatedEntityBlock(c.d_model, num_heads=c.num_heads, ffn_mult=c.ffn_mult) for _ in range(c.num_layers)]
        )
        self.final_norm = nn.RMSNorm(c.d_model)
        feat_dim = c.d_model * 2 + self.spec.g_dim
        self.actor = nn.Sequential(
            nn.Linear(feat_dim, c.val_hidden),
            nn.RMSNorm(c.val_hidden),
            nn.SiLU(),
            nn.Linear(c.val_hidden, self.spec.num_actions),
        )
        self.critic = nn.Sequential(
            nn.Linear(feat_dim, c.val_hidden),
            nn.RMSNorm(c.val_hidden),
            nn.SiLU(),
            nn.Linear(c.val_hidden, 1),
        )
        self.net = nn.ModuleList([self.glob_embed, self.ent_in, self.blocks, self.final_norm, self.actor, self.critic]).to(self.device)
        auto_lr = 1.5e-3 / (max(1.0, c.d_model / 24.0) ** 0.35)
        self.opt = torch.optim.AdamW(self.net.parameters(), lr=auto_lr if lr is None else lr, weight_decay=1e-4)
        self.training_mode = False
        self._buf: list[tuple[np.ndarray, int, float, float, float, bool]] = []

    def set_training_mode(self, mode: bool) -> None:
        self.training_mode = mode

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.net.parameters() if p.requires_grad)

    def reset_fast_state(self) -> None:
        self._buf.clear()

    def _forward(self, obs_list: list[np.ndarray]) -> tuple[torch.Tensor, torch.Tensor]:
        gs, xs, cs, ps = [], [], [], []
        for o in obs_list:
            g, x, c, p = self.slot_parser(o)
            gs.append(g)
            xs.append(x)
            cs.append(c)
            ps.append(p)
        g_t = torch.from_numpy(np.asarray(gs, dtype=np.float32)).to(self.device)
        x_t = torch.from_numpy(np.asarray(xs, dtype=np.float32)).to(self.device)
        c_t = torch.from_numpy(np.asarray(cs, dtype=np.float32)).to(self.device)
        p_t = torch.from_numpy(np.asarray(ps, dtype=np.float32)).to(self.device)

        gtok = self.glob_embed(g_t).unsqueeze(1)
        etok = self.ent_in(torch.cat([x_t, c_t, p_t], dim=-1))
        h = torch.cat([gtok, etok], dim=1)
        for blk in self.blocks:
            h = blk(h)
        h = self.final_norm(h)
        feat = torch.cat([h[:, 0, :], h[:, 1:, :].mean(dim=1), g_t], dim=-1)
        return self.actor(feat), self.critic(feat).squeeze(-1)

    @torch.no_grad()
    def act(self, obs: np.ndarray, legal_mask: np.ndarray, *, deterministic: bool = False) -> int:
        logits, _ = self._forward([obs])
        logits_np = logits[0].detach().cpu().numpy()
        logits_np = np.where(legal_mask, logits_np, -1e9)
        if deterministic:
            return int(np.argmax(logits_np))
        shifted = logits_np - logits_np.max()
        probs = np.exp(np.clip(shifted, -30.0, 0.0))
        probs = probs / probs.sum()
        return int(self.rng.choice(len(probs), p=probs))

    @torch.no_grad()
    def act_batch(self, obs_list: list[np.ndarray], *, deterministic: bool = True) -> list[int]:
        if not obs_list:
            return []
        logits, _ = self._forward(obs_list)
        if deterministic:
            return logits.argmax(dim=-1).detach().cpu().tolist()
        probs = F.softmax(logits, dim=-1).detach().cpu().numpy()
        return [int(self.rng.choice(probs.shape[1], p=p)) for p in probs]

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
        del next_obs, deltas, legal_mask, next_legal_mask
        if not allow_adapt or not self.training_mode:
            return
        with torch.no_grad():
            logits, val = self._forward([obs])
            logp = float(F.log_softmax(logits[0], dim=-1)[action].item())
            v = float(val[0].item())
        self._buf.append((obs.copy(), int(action), float(reward), logp, v, bool(done)))

    def on_episode_end(self, *, won: bool, allow_adapt: bool = True) -> None:
        del won
        if not allow_adapt or not self.training_mode or len(self._buf) < 128:
            return
        obs_l = [b[0] for b in self._buf]
        act_t = torch.tensor([b[1] for b in self._buf], dtype=torch.long, device=self.device)
        rew_l = [b[2] for b in self._buf]
        old_lp = torch.tensor([b[3] for b in self._buf], dtype=torch.float32, device=self.device)
        val_l = [b[4] for b in self._buf]
        done_l = [b[5] for b in self._buf]

        rets = np.zeros(len(self._buf), dtype=np.float32)
        advs = np.zeros(len(self._buf), dtype=np.float32)
        gae = 0.0
        for t in reversed(range(len(self._buf))):
            next_v = 0.0 if (done_l[t] or t + 1 == len(self._buf)) else val_l[t + 1]
            delta = rew_l[t] + self.gamma * next_v - val_l[t]
            gae = delta + (0.0 if done_l[t] else self.gamma * 0.95 * gae)
            advs[t] = gae
            rets[t] = gae + val_l[t]
        adv_t = torch.from_numpy((advs - advs.mean()) / (advs.std() + 1e-6)).to(self.device)
        ret_t = torch.from_numpy(rets).to(self.device)

        for _ in range(3):
            logits, vals = self._forward(obs_l)
            lp = F.log_softmax(logits, dim=-1).gather(1, act_t.unsqueeze(1)).squeeze(1)
            ratio = torch.exp((lp - old_lp).clamp(-10.0, 10.0))
            pol_loss = -torch.minimum(ratio * adv_t, ratio.clamp(0.8, 1.2) * adv_t).mean()
            val_loss = F.smooth_l1_loss(vals, ret_t)
            ent = -(F.softmax(logits, dim=-1) * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()
            loss = pol_loss + 0.5 * val_loss - 0.02 * ent
            self.opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
            self.opt.step()
        self._buf.clear()

    def clone(self) -> ScaledEntityPPOAgent:
        cl = copy.deepcopy(self)
        cl.set_training_mode(False)
        cl._buf.clear()
        return cl


# ---------------------------------------------------------------------------
# Pretraining & GPU-Batched Evaluation Harness for `RuleShift-Scale`
# ---------------------------------------------------------------------------

def make_a9_scale(
    *,
    tier: str,
    scale: str,
    seed: int,
    device: str,
    fast_rule_mode: str = "kalman",
    enable_scratchpad: bool = True,
    enable_episodic_kv: bool = True,
    batch_size: int = 128,
) -> DeltaWorldTransformerAgent:
    spec = SCALE_TIERS[tier]
    cfg = DeltaWorldConfig.from_scale(scale)
    # Gentle width-scaled AdamW LR so 24K -> 2.7M all converge smoothly within identical cycle budgets!
    lr = 1.5e-3 / (max(1.0, cfg.d_model / 24.0) ** 0.35)
    return DeltaWorldTransformerAgent(
        obs_dim=spec.obs_dim,
        num_actions=spec.num_actions,
        action_dim=spec.num_actions,
        slot_parser=make_scale_slot_parser(tier),
        rel_edges=scale_slot_edges(tier),
        g_dim=spec.g_dim,
        x_dim=spec.x_dim,
        c_dim=spec.c_dim,
        p_dim=spec.p_dim,
        scale=scale,
        fast_rule_mode=fast_rule_mode,
        enable_scratchpad=enable_scratchpad,
        enable_episodic_kv=enable_episodic_kv,
        max_branch_a=min(6, spec.num_actions),
        rollout_depth_comp=3,
        lr=lr,
        gamma=0.96,
        replay_capacity=20000,
        batch_size=batch_size,
        device=device,
        seed=seed,
        name=f"A9_{scale}_{fast_rule_mode}",
    )


def _run_scale_train_episode(
    env: RuleShiftScaleEnv,
    agent: BaseAgent,
    *,
    seed: int,
    scramble_range: tuple[int, int] | None = None,
) -> bool:
    obs, mask = env.reset(seed=seed, scramble_range=scramble_range)
    won = False
    done = False
    while not done:
        action = agent.act(obs, mask, deterministic=False)
        res = env.step(action)
        agent.observe_transition(
            obs, action, res.reward, res.obs, res.done, res.deltas, mask, res.legal_mask, allow_adapt=True
        )
        obs, mask = res.obs, res.legal_mask
        done = res.done
        won = res.won
    agent.on_episode_end(won=won, allow_adapt=True)
    return won


def pretrain_scale(agent: BaseAgent, *, tier: str, cycles: int, eps_per_world: int, seed: int, label: str = "") -> float:
    """Shared fair pretraining across coherent procedural worlds with 25% warm-start (scramble 1..2) -> 75% full (2..4)."""
    spec = SCALE_TIERS[tier]
    agent.set_training_mode(True)
    wins: list[int] = []
    env = RuleShiftScaleEnv(tier=tier, world="standard")
    warm_cycles = max(1, cycles // 4)
    log_every = max(10, cycles // 6)
    t_start = time.perf_counter()
    for c in range(cycles):
        if c < 15 or c % 3 == 0:
            env.set_world("standard")
        else:
            env.set_world(sample_procedural_scale_world(seed * 1000 + c, spec.num_actions))
        scr = (1, 2) if c < warm_cycles else (spec.min_scramble, spec.max_scramble)
        agent.reset_fast_state()
        for e in range(eps_per_world):
            won = _run_scale_train_episode(
                env, agent, seed=seed * 100_000 + c * 100 + e, scramble_range=scr
            )
            wins.append(int(won))
        if (c + 1) % log_every == 0 or (c + 1) == cycles:
            recent = float(np.mean(wins[-100:])) if wins else 0.0
            wb = float(agent.path_b_weight) if hasattr(agent, "path_b_weight") else 0.0
            print(
                f"  [{label or agent.name}] cycle {c+1:3d}/{cycles} (scr={scr[0]}..{scr[1]}) | "
                f"recent100_WR={recent*100:5.1f}% | wB={wb:.3f} | {time.perf_counter()-t_start:5.1f}s",
                flush=True,
            )
    agent.set_training_mode(False)
    return float(np.mean(wins[-100:])) if wins else 0.0


def eval_scale_frozen(
    agent: BaseAgent, *, tier: str, world: str, episodes: int = 40, noise_level: float = 0.0, base_seed: int = 50_000
) -> float:
    """GPU-vectorized frozen evaluation (always uses full hard scramble_range `(min_scramble, max_scramble)`!)."""
    if hasattr(agent, "act_batch"):
        envs = [RuleShiftScaleEnv(tier=tier, world=world, noise_level=noise_level) for _ in range(episodes)]
        obs_list = [env.reset(seed=base_seed + ep)[0] for ep, env in enumerate(envs)]
        active = list(range(episodes))
        wins = 0
        while active:
            actions = agent.act_batch([obs_list[i] for i in active], deterministic=True)
            next_active: list[int] = []
            for idx, act in zip(active, actions):
                res = envs[idx].step(act)
                obs_list[idx] = res.obs
                if res.done:
                    wins += int(res.won)
                else:
                    next_active.append(idx)
            active = next_active
        return float(wins) / float(episodes)

    env = RuleShiftScaleEnv(tier=tier, world=world, noise_level=noise_level)
    wins = 0
    for ep in range(episodes):
        out = run_episode(env, agent, seed=base_seed + ep, allow_adapt=False, deterministic=True)
        wins += int(out.won)
    return float(wins) / float(episodes)


def benchmark_model(
    label: str,
    agent: BaseAgent,
    *,
    tier: str,
    cycles: int,
    eps_per_world: int,
    eval_eps: int,
    seed: int,
) -> dict:
    t0 = time.perf_counter()
    pre_wr = pretrain_scale(agent, tier=tier, cycles=cycles, eps_per_world=eps_per_world, seed=seed, label=label)
    pt_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    checkpoints = (1, 5, 10, 25)
    e1: dict[int, list[float]] = {k: [] for k in checkpoints}
    pw10: dict[str, float] = {}
    pw25: dict[str, float] = {}
    wbs: list[float] = []
    kv_slots: list[int] = []
    steps = 0

    for wi, wn in enumerate(SCALE_HELD_OUT_WORLDS):
        c = agent.clone()
        c.reset_fast_state()
        env = RuleShiftScaleEnv(tier=tier, world=wn)
        for ep in range(1, 26):
            out = run_episode(env, c, seed=seed + wi * 1000 + ep, allow_adapt=True)
            steps += max(1, out.turns)
            if ep in e1:
                wr = eval_scale_frozen(c, tier=tier, world=wn, episodes=eval_eps, base_seed=50_000 + wi * 1000)
                e1[ep].append(wr)
                if ep == 10:
                    pw10[wn] = wr
                if ep == 25:
                    pw25[wn] = wr
        if hasattr(c, "path_b_weight"):
            wbs.append(float(c.path_b_weight))
        if hasattr(c, "ent_epi_id"):
            kv_slots.append(int(c.ent_epi_id.size))

    step_ms = (time.perf_counter() - t1) * 1000.0 / max(1, steps)

    # Exam 2: Continual Zero-Forgetting Return to W0 ("standard")
    ac = agent.clone()
    ac.reset_fast_state()
    env_c = RuleShiftScaleEnv(tier=tier, world="standard")
    for ep in range(1, 6):
        run_episode(env_c, ac, seed=seed + 10_000 + ep, allow_adapt=True)
    w0_b = eval_scale_frozen(ac, tier=tier, world="standard", episodes=eval_eps, base_seed=60_000)
    for wi, wn in enumerate(SCALE_HELD_OUT_WORLDS, start=1):
        ac.reset_fast_state()
        env_c.set_world(wn)
        for ep in range(1, 16):
            run_episode(env_c, ac, seed=seed + 10_000 + wi * 500 + ep, allow_adapt=True)
    ac.reset_fast_state()
    w0_a = eval_scale_frozen(ac, tier=tier, world="standard", episodes=eval_eps, base_seed=60_000)

    # Exam 4: 50% Opcode-Jitter Noise on 3 held-out worlds
    nsc = []
    for wi, wn in enumerate(["op_scramble", "dual_invert", "cursed_tag_trap"]):
        an = agent.clone()
        an.reset_fast_state()
        en = RuleShiftScaleEnv(tier=tier, world=wn, noise_level=0.5)
        for ep in range(1, 16):
            run_episode(en, an, seed=seed + 30_000 + wi * 500 + ep, allow_adapt=True)
        nsc.append(eval_scale_frozen(an, tier=tier, world=wn, episodes=eval_eps, noise_level=0.5, base_seed=80_000 + wi * 500))

    ev_s = time.perf_counter() - t1
    fast_fl = agent.fast_memory_floats() if hasattr(agent, "fast_memory_floats") else 0
    res = {
        "label": label,
        "tier": tier,
        "seed": seed,
        "params": agent.num_parameters(),
        "fast_floats": fast_fl,
        "pt_s": pt_s,
        "ev_s": ev_s,
        "step_ms": step_ms,
        "pre_wr": pre_wr,
        "e1": {k: float(np.mean(v)) for k, v in e1.items()},
        "pw10": pw10,
        "pw25": pw25,
        "w0_b": w0_b,
        "w0_a": w0_a,
        "e4": float(np.mean(nsc)),
        "wb_online": float(np.mean(wbs)) if wbs else 0.0,
        "kv_slots": float(np.mean(kv_slots)) if kv_slots else 0.0,
    }
    p10 = " ".join(f"{k[:4]}={v*100:4.0f}%" for k, v in pw10.items())
    p25 = " ".join(f"{k[:4]}={v*100:4.0f}%" for k, v in pw25.items())
    print(
        f"\n[{label:<22} | {tier} s={seed}] params={res['params']:9,d} | fast={fast_fl:7,d} | "
        f"pre={pt_s:5.1f}s ev={ev_s:5.1f}s ({step_ms:5.1f}ms/st) | PreWR={pre_wr*100:4.1f}% | wB={res['wb_online']:.3f} | kv={res['kv_slots']:.0f}\n"
        f"  E1: @1={res['e1'][1]*100:4.1f}%  @5={res['e1'][5]*100:4.1f}%  @10={res['e1'][10]*100:4.1f}%  @25={res['e1'][25]*100:4.1f}%\n"
        f"  @10: [{p10}] | @25: [{p25}]\n"
        f"  W0: {w0_b*100:4.0f}->{w0_a*100:4.0f}% | E4(50% noise): {res['e4']*100:4.1f}%",
        flush=True,
    )
    return res


def profile_memory_and_gpu_throughput(tier: str, device: str) -> list[dict]:
    """Compare exact fast-memory footprint & GPU batched forward throughput of A9 vs Kronecker A8 across scales."""
    spec = SCALE_TIERS[tier]
    out = []
    print(f"\n=== MEMORY & GPU THROUGHPUT PROFILE (tier={tier}, N={spec.num_entities}, A={spec.num_actions}, device={device}) ===", flush=True)
    for scale in ("tiny", "small", "medium", "large", "xl"):
        cfg = DeltaWorldConfig.from_scale(scale)
        ag = make_a9_scale(tier=tier, scale=scale, seed=1, device=device)
        # Theoretical Kronecker A8 `b_tok` alone: K = R * A * Ds -> 2 copies * (K*Ds + K^2)
        K_kron = cfg.num_rel_gates * spec.num_actions * cfg.slot_dim
        kron_btok_floats = 2 * (K_kron * cfg.slot_dim + K_kron * K_kron)
        a9_fast = ag.fast_memory_floats()

        # Measure batched forward speed (B=128)
        g = torch.randn(128, spec.g_dim, device=device)
        x = torch.randn(128, spec.num_entities, spec.x_dim, device=device)
        c = torch.randn(128, spec.num_entities, spec.c_dim, device=device)
        p = torch.randn(128, spec.num_entities, spec.p_dim, device=device)
        ea = torch.randn(128, spec.num_actions, device=device)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            for _ in range(20):
                s = ag.net.encode_slots(x)
                z, hg, E = ag.net.evaluate_state(g, s, c, p)
                ag.net.forward_equivariant_dynamics(g, s, p, ea, ag._rel_edges_t, compute_fast_bases=True)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        fwd_ms = (time.perf_counter() - t0) * 1000.0 / 20.0
        row = {
            "scale": scale,
            "slow_params": ag.num_parameters(),
            "a9_fast_floats": a9_fast,
            "kron_btok_floats": kron_btok_floats,
            "mem_reduction_x": round(kron_btok_floats / max(1, a9_fast), 2),
            "batch128_fwd_ms": round(fwd_ms, 2),
        }
        out.append(row)
        print(
            f"  {scale:<6} | slow={row['slow_params']:9,d} | A9_fast={a9_fast*4/1024:7.1f} KB vs A8_Kron_btok={kron_btok_floats*4/1024:9.1f} KB "
            f"({row['mem_reduction_x']:6.1f}x smaller) | batch128_fwd={fwd_ms:5.2f} ms",
            flush=True,
        )
    return out


def build_model_by_spec(spec_name: str, *, tier: str, seed: int, device: str, batch_size: int) -> BaseAgent:
    """Build a named model spec such as `A9-Full-medium`, `B0-Static-small`, `A9-GDN1st-medium`, `A9-NoEpi-medium`, `A9-NoScratch-medium`."""
    parts = spec_name.split("-")
    if len(parts) != 3:
        raise ValueError(f"Invalid model spec {spec_name!r}; expected `<Family>-<Variant>-<scale>`")
    fam, var, sc = parts
    if fam == "B0" and var == "Static":
        return ScaledEntityPPOAgent(tier=tier, scale=sc, seed=seed, device=device)
    if fam == "A9":
        kw: dict = {}
        if var == "Full":
            pass
        elif var == "GDN1st":
            kw["fast_rule_mode"] = "gdn_1st"
        elif var == "NoEpi":
            kw["enable_episodic_kv"] = False
        elif var == "NoScratch":
            kw["enable_scratchpad"] = False
        else:
            raise ValueError(f"Unknown A9 variant {var!r}")
        return make_a9_scale(tier=tier, scale=sc, seed=seed, device=device, batch_size=batch_size, **kw)
    raise ValueError(f"Unknown model family {fam!r}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", default="S2", choices=list(SCALE_TIERS))
    ap.add_argument("--scales", default="tiny,small,medium,large")
    ap.add_argument("--only-models", default="", help="Optional comma-separated explicit model specs (e.g. A9-Full-medium,B0-Static-medium)")
    ap.add_argument("--skip-profile", action="store_true")
    ap.add_argument("--cycles", type=int, default=200)
    ap.add_argument("--eps-per-world", type=int, default=10)
    ap.add_argument("--eval-eps", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--seeds", default="42")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--include-baselines", action="store_true")
    ap.add_argument("--ablations", action="store_true")
    ap.add_argument("--ablation-scale", default="medium")
    ap.add_argument("--out", default="a9_scaling_results.json")
    args = ap.parse_args()

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device == "cpu":
        torch.set_num_threads(1)
    print(f"=== A9 SCALING LAW BENCHMARK | tier={args.tier} | device={device} | cycles={args.cycles} ===", flush=True)
    if device.startswith("cuda"):
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    prof = [] if args.skip_profile else profile_memory_and_gpu_throughput(args.tier, device)
    results = []

    if args.only_models.strip():
        model_specs = [m.strip() for m in args.only_models.split(",") if m.strip()]
    else:
        scales = [s.strip() for s in args.scales.split(",") if s.strip()]
        model_specs = []
        for sc in scales:
            model_specs.append(f"A9-Full-{sc}")
            if args.include_baselines and sc in ("tiny", "small", "medium", "large"):
                model_specs.append(f"B0-Static-{sc}")
        if args.ablations:
            sc_ab = args.ablation_scale
            model_specs.extend([f"A9-GDN1st-{sc_ab}", f"A9-NoEpi-{sc_ab}", f"A9-NoScratch-{sc_ab}"])

    for seed in seeds:
        for spec_name in model_specs:
            ag = build_model_by_spec(spec_name, tier=args.tier, seed=seed, device=device, batch_size=args.batch_size)
            results.append(
                benchmark_model(
                    spec_name, ag, tier=args.tier, cycles=args.cycles, eps_per_world=args.eps_per_world, eval_eps=args.eval_eps, seed=seed
                )
            )

    payload = {"tier": args.tier, "device": device, "cycles": args.cycles, "profile": prof, "results": results}
    Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved full scaling results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
