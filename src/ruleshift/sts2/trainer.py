"""Dual-Clock Sequence-Chunked Recurrent PPO Trainer for Real Slay the Spire 2 (`sts2_rs`).

Matches `spire-mentor`'s proven Dual-Clock GAE (`gamma=1.0`, `lam_combat=0.95`, `lam_run=0.97`,
separate combat/OOC advantage normalization, dual-clipped PPO, normalized entropy bonus,
separate `lr_trunk` / `lr_value`, EMA `0.99` weights) while preserving exact contiguous
`[B, L]` trajectory chunks so cross-decision memory models (`gdn`, `a10`) receive clean,
exact BPTT gradients matching their streaming rollout log-probs to `< 1e-4`!
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import math
import time
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from ppo.e2e.tokens import Tok

from .env_pool import SpireVecEnv, evaluate_paired_runs, row_batches_to_batch, toks_to_batch
from .model import AUX_TARGET_DIM, FEEDBACK_DIM, RunMemoryState, SpireE2EModel, build_spire_model


@dataclass
class TrainConfig:
    arch: str = "a10"
    character: str = "Ironclad"
    ascension: int = 0
    total_decisions: int = 2_000_000
    n_envs: int = 64
    n_workers: int = 8
    chunk_len: int = 32          # Decisions per env per rollout iteration
    ppo_epochs: int = 2
    minibatch_envs: int = 16     # Envs per minibatch (minibatch_envs * chunk_len decisions)
    gamma: float = 1.0
    lam_combat: float = 0.95
    lam_run: float = 0.97
    clip_eps: float = 0.2
    dual_clip: float = 3.0
    vf_coef: float = 1.0
    vf_coef_run: float | None = None  # Optional higher OOC critic weight (spire-mentor convention)
    ent_combat_start: float = 0.012
    ent_combat_end: float = 0.0025
    ent_ooc_start: float = 0.020
    ent_ooc_end: float = 0.006
    ooc_pi_weight: float = 1.5   # Gentle OOC boost matching spire-mentor ironclad-a0 recipe
    aux_weight: float = 0.15     # Symmetric next-step transition loss (applied identically across arms!)
    aux_weight_end: float | None = None  # Optional linear decay end weight (None = constant)
    aux_epi_weight: float = 0.0  # Dedicated System-3 aux alignment loss during Warm-Ramp
    s3_warmup_start: float = 1.0 # Starting System-3 fusion scale (0.0 = Warm-Ramp from pure System 2!)
    s3_warmup_decisions: int = 0 # Decisions over which s3_scale ramps from s3_warmup_start -> 1.0
    lr_trunk: float = 1.5e-4
    lr_value: float = 4.0e-4
    lr_floor: float = 0.15       # Cosine schedule floor fraction
    kl_adaptive: bool = False    # spire-mentor KL-adaptive LR brake + hard epoch stop
    kl_low: float = 0.001
    kl_high: float = 0.012
    kl_stop: float = 0.045
    kl_mult: float = 1.25
    kl_m_min: float = 0.25
    kl_m_max: float = 1.0
    value_only_iters: int = 0    # spire-mentor V-warm: first N iters train value + aux only!
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    ema_decay: float = 0.995
    seed: int = 42
    train_seed_base: int = 1_000_000_000
    eval_seed_start: int = 160_000_000  # spire-mentor DEV_1000 slice (strictly disjoint!)
    eval_n_seeds: int = 100
    eval_every_decisions: int = 500_000
    eval_batch_size: int = 64
    use_bf16: bool = True
    use_compile: bool = True
    use_custom_ops: bool = True
    dim: int = 128
    n_layers: int = 4
    n_heads: int = 4
    ffn: int = 352
    num_hidden: int = 256
    head_hidden: int = 128
    epi_bank_size: int = 384
    save_best_path: str | None = None
    save_latest_path: str | None = None
    progress_json_path: str | None = None


def compute_dual_clock_gae(
    rewards: np.ndarray,      # [B, L] float32
    dones: np.ndarray,        # [B, L] bool
    is_combat: np.ndarray,    # [B, L] bool
    values: np.ndarray,       # [B, L] float32 (v_combat on combat rows, v_run on OOC rows)
    next_values: np.ndarray,  # [B] float32 (bootstrap value at t = L)
    *,
    gamma: float = 1.0,
    lam_combat: float = 0.95,
    lam_run: float = 0.97,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact `spire-mentor` Dual-Clock GAE over `[B, L]` trajectories."""
    B, L = rewards.shape
    adv = np.zeros((B, L), dtype=np.float32)
    ret = np.zeros((B, L), dtype=np.float32)

    for b in range(B):
        # 1. Combat chain (step-by-step adjacency; breaks at non-combat or terminal)
        adv_c_next = 0.0
        for t in range(L - 1, -1, -1):
            if dones[b, t]:
                v_succ = 0.0
                chain_c = 0.0
            elif t + 1 < L:
                v_succ = float(values[b, t + 1])
                chain_c = adv_c_next if is_combat[b, t + 1] else 0.0
            else:
                v_succ = float(next_values[b])
                chain_c = 0.0
            delta_c = float(rewards[b, t]) + gamma * v_succ - float(values[b, t])
            cur_c = delta_c + gamma * lam_combat * chain_c
            if is_combat[b, t]:
                adv[b, t] = cur_c
                ret[b, t] = cur_c + float(values[b, t])
            adv_c_next = cur_c

        # 2. Run (OOC) chain (folds intervening combat rewards into preceding OOC row!)
        acc_rew = 0.0
        next_ooc_v = float(next_values[b])
        next_ooc_adv = 0.0
        for t in range(L - 1, -1, -1):
            if dones[b, t]:
                acc_rew = 0.0
                next_ooc_v = 0.0
                next_ooc_adv = 0.0
            acc_rew += float(rewards[b, t])
            if not is_combat[b, t]:
                delta_r = acc_rew + gamma * next_ooc_v - float(values[b, t])
                cur_r = delta_r + gamma * lam_run * next_ooc_adv
                adv[b, t] = cur_r
                ret[b, t] = cur_r + float(values[b, t])
                acc_rew = 0.0
                next_ooc_v = float(values[b, t])
                next_ooc_adv = cur_r

    return adv, ret


@torch.no_grad()
def _update_ema(ema_model: SpireE2EModel, model: SpireE2EModel, decay: float) -> None:
    for pe, p in zip(ema_model.parameters(), model.parameters(), strict=True):
        pe.lerp_(p, 1.0 - decay)


def _strip_per_seed_eval(ev: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in ev.items() if not k.startswith("per_seed_")}


def train_spire_arm(
    cfg: TrainConfig,
    *,
    device: torch.device | str = "auto",
    init_state_dict: dict[str, Any] | None = None,
    resume_ckpt: str | None = None,
    log_prefix: str = "",
) -> tuple[SpireE2EModel, SpireE2EModel, dict[str, Any]]:
    """Train one arm (`base`, `lv6`, `gdn`, or `a10`) on real `sts2_rs` and evaluate paired seeds."""
    import json
    from pathlib import Path

    dev = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if str(device) == "auto"
        else torch.device(device)
    )
    if dev.type == "cpu":
        torch.set_num_threads(min(4, max(1, torch.get_num_threads())))
    else:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    model = build_spire_model(
        cfg.arch,
        seed=cfg.seed,
        dim=cfg.dim,
        n_layers=cfg.n_layers,
        n_heads=cfg.n_heads,
        ffn=cfg.ffn,
        num_hidden=cfg.num_hidden,
        head_hidden=cfg.head_hidden,
        epi_bank_size=cfg.epi_bank_size,
        use_custom_ops=cfg.use_custom_ops,
    ).to(dev)
    if init_state_dict is not None:
        model.load_state_dict(init_state_dict, strict=False)

    ema_model = copy.deepcopy(model).to(dev)
    for p in ema_model.parameters():
        p.requires_grad_(False)

    n_params = model.num_parameters()
    breakdown = model.param_breakdown()
    opt = torch.optim.AdamW(
        model.param_groups_split(cfg.lr_trunk, cfg.lr_value, wd=cfg.weight_decay),
        betas=(0.9, 0.999),
        eps=1e-5,
    )

    start_it = 1
    decisions_done = 0
    history: list[dict[str, Any]] = []
    eval_history: list[dict[str, Any]] = []
    kl_m = 1.0
    best_eval_key = (-1.0, -1.0, -1.0, -1.0)
    elapsed_offset = 0.0

    if resume_ckpt and Path(resume_ckpt).exists():
        ck = torch.load(resume_ckpt, map_location=dev, weights_only=False)
        if "model_state_dict" in ck:
            model.load_state_dict(ck["model_state_dict"], strict=True)
        elif "ema_state_dict" in ck:
            model.load_state_dict(ck["ema_state_dict"], strict=True)
        if "ema_state_dict" in ck:
            ema_model.load_state_dict(ck["ema_state_dict"], strict=True)
        if "opt_state_dict" in ck:
            opt.load_state_dict(ck["opt_state_dict"])
        decisions_done = int(ck.get("decisions", 0))
        start_it = int(ck.get("iter", 0)) + 1
        kl_m = float(ck.get("kl_m", 1.0))
        elapsed_offset = float(ck.get("elapsed_s", 0.0))
        history = list(ck.get("history", []))
        eval_history = list(ck.get("eval_history", []))
        for ev in eval_history:
            ek = (float(ev["win_rate"]), float(ev["act2_clear"]), float(ev["act1_clear"]), float(ev["mean_floor"]))
            if ek > best_eval_key:
                best_eval_key = ek
        print(f"{log_prefix}[RESUME] Loaded {resume_ckpt} @ dec={decisions_done:,} (iter={start_it-1})", flush=True)

    # Compile per entity block on CUDA with dynamic shapes (avoids recompiles across STS2 token buckets!)
    if cfg.use_compile and dev.type == "cuda":
        for i in range(len(model.blocks)):
            model.blocks[i] = torch.compile(model.blocks[i], dynamic=True)

    amp_dtype = torch.bfloat16 if (cfg.use_bf16 and dev.type == "cuda") else torch.float32

    vec = SpireVecEnv(
        cfg.n_envs,
        character=cfg.character,
        ascension=cfg.ascension,
        seed_base=cfg.train_seed_base + decisions_done,
        n_workers=cfg.n_workers,
    )

    eval_seeds = list(range(cfg.eval_seed_start, cfg.eval_seed_start + cfg.eval_n_seeds))
    decs_per_iter = cfg.n_envs * cfg.chunk_len
    total_iters = max(1, math.ceil(cfg.total_decisions / decs_per_iter))
    warmup_iters = max(5, min(60, total_iters // 20))

    print(
        f"\n{log_prefix}=== TRAIN [{cfg.arch.upper():<4} | {cfg.character} A{cfg.ascension} | "
        f"params={n_params:,} | decs={cfg.total_decisions:,} | envs={cfg.n_envs}x{cfg.chunk_len} | "
        f"lr={cfg.lr_trunk:.1e}/{cfg.lr_value:.1e} kl_adapt={cfg.kl_adaptive} ops={cfg.use_custom_ops} "
        f"s3_warm={cfg.s3_warmup_start:.1f}->{1.0:.1f}@{cfg.s3_warmup_decisions/1e6:.1f}M | dev={dev}] ===",
        flush=True,
    )

    use_pingpong = vec.supports_pingpong
    if use_pingpong:
        (cur_rbs_0, cur_fb_0), (cur_rbs_1, cur_fb_1) = vec.reset_grouped()
        cur_rbs = [cur_rbs_0, cur_rbs_1]
        cur_fb_g = [cur_fb_0, cur_fb_1]
        (g0_s, g0_e), (g1_s, g1_e) = vec.group_env_ranges
        cur_rst_g = [np.ones(g0_e - g0_s, dtype=bool), np.ones(g1_e - g1_s, dtype=bool)]
        mem_g: list[RunMemoryState | None] = [
            model.init_memory(g0_e - g0_s, dev),
            model.init_memory(g1_e - g1_s, dev),
        ]
        cur_toks: list[Tok] = []
        cur_fb = np.zeros((0, FEEDBACK_DIM), dtype=np.float32)
        cur_reset = np.zeros(0, dtype=bool)
        mem_state: RunMemoryState | None = None
    else:
        cur_toks, cur_fb = vec.reset()
        cur_reset = np.ones(cfg.n_envs, dtype=bool)
        mem_state = model.init_memory(cfg.n_envs, dev)
        cur_rbs, cur_fb_g, cur_rst_g, mem_g = [], [], [], []
        g0_s = g0_e = g1_s = g1_e = 0

    recent_eps: list[dict[str, Any]] = []
    next_eval_at = ((decisions_done // max(1, cfg.eval_every_decisions)) + 1) * cfg.eval_every_decisions
    t0 = time.perf_counter() - elapsed_offset

    def _cur_s3_scale(decs: int) -> float:
        if cfg.s3_warmup_decisions <= 0:
            return float(cfg.s3_warmup_start)
        frac = min(1.0, max(0.0, float(decs) / float(cfg.s3_warmup_decisions)))
        return float(cfg.s3_warmup_start + frac * (1.0 - cfg.s3_warmup_start))

    try:
        for it in range(start_it, total_iters + 1):
            prog = min(1.0, float(it - 1) / float(max(1, total_iters - 1)))
            # Linear warmup + gentle cosine decay floor + optional KL-adaptive multiplier
            if it <= warmup_iters:
                lr_mult = float(it) / float(warmup_iters)
            else:
                p_cos = float(it - warmup_iters) / float(max(1, total_iters - warmup_iters))
                lr_mult = cfg.lr_floor + (1.0 - cfg.lr_floor) * 0.5 * (1.0 + math.cos(math.pi * p_cos))
            eff_mult = lr_mult * (kl_m if cfg.kl_adaptive else 1.0)
            for pg in opt.param_groups:
                pg["lr"] = pg["base_lr"] * eff_mult

            ent_c = cfg.ent_combat_start + prog * (cfg.ent_combat_end - cfg.ent_combat_start)
            ent_o = cfg.ent_ooc_start + prog * (cfg.ent_ooc_end - cfg.ent_ooc_start)
            aux_w_cur = (
                cfg.aux_weight + prog * (cfg.aux_weight_end - cfg.aux_weight)
                if cfg.aux_weight_end is not None
                else cfg.aux_weight
            )
            aux_epi_cur = (
                cfg.aux_epi_weight * (aux_w_cur / max(1e-6, cfg.aux_weight))
                if cfg.aux_epi_weight > 0.0
                else 0.0
            )
            s3_s = _cur_s3_scale(decisions_done)
            model.set_s3_scale(s3_s)
            ema_model.set_s3_scale(s3_s)

            # ── 1. Collect contiguous [B, L] rollout chunk (Ping-Pong CPU/GPU overlap when n_workers>=2!) ──
            model.eval()
            buf_actions = np.zeros((cfg.n_envs, cfg.chunk_len), dtype=np.int64)
            buf_logp = np.zeros((cfg.n_envs, cfg.chunk_len), dtype=np.float32)
            buf_vals = np.zeros((cfg.n_envs, cfg.chunk_len), dtype=np.float32)
            buf_rews = np.zeros((cfg.n_envs, cfg.chunk_len), dtype=np.float32)
            buf_dones = np.zeros((cfg.n_envs, cfg.chunk_len), dtype=bool)
            buf_combat = np.zeros((cfg.n_envs, cfg.chunk_len), dtype=bool)
            buf_fb = np.zeros((cfg.n_envs, cfg.chunk_len, FEEDBACK_DIM), dtype=np.float32)
            buf_reset = np.zeros((cfg.n_envs, cfg.chunk_len), dtype=bool)
            buf_aux_tgt = np.zeros((cfg.n_envs, cfg.chunk_len, AUX_TARGET_DIM), dtype=np.float32)
            buf_ncls = np.zeros((cfg.n_envs, cfg.chunk_len), dtype=np.int64)

            if use_pingpong:
                init_mem_g = [m.detach().clone() if m is not None else None for m in mem_g]
                chunk_init_state = None
                worker_rbs: list[list[dict[str, np.ndarray]]] = [[] for _ in range(len(vec.worker_ranges))]
                tok_grid = []

                def _rollout_half(g: int, t_step: int) -> np.ndarray:
                    s_g, e_g = vec.group_env_ranges[g]
                    for wi, rb in zip(vec.group_workers[g], cur_rbs[g], strict=True):
                        worker_rbs[wi].append(rb)
                        ws, we = vec.worker_ranges[wi]
                        buf_combat[ws:we, t_step] = rb["is_combat"]
                        buf_ncls[ws:we, t_step] = rb["n_classes"]
                    buf_fb[s_g:e_g, t_step] = cur_fb_g[g]
                    buf_reset[s_g:e_g, t_step] = cur_rst_g[g]

                    tb_g = row_batches_to_batch(cur_rbs[g], dev)
                    fb_t = torch.from_numpy(cur_fb_g[g]).to(dev)
                    rst_t = torch.from_numpy(cur_rst_g[g]).to(dev)
                    with torch.amp.autocast(
                        device_type=dev.type, dtype=amp_dtype, enabled=(amp_dtype == torch.bfloat16)
                    ):
                        out_g, new_m = model.forward_step(
                            tb_g, fb_t, rst_t, mem_g[g], compute_value=True, inplace=True
                        )
                    probs_g = torch.softmax(out_g.logits, dim=-1)
                    act_t = torch.multinomial(probs_g, num_samples=1).squeeze(-1)
                    logp_t = torch.gather(out_g.logp, 1, act_t[:, None]).squeeze(-1)
                    mem_g[g] = model.record_step_action(new_m, out_g, act_t)

                    acts_np = act_t.cpu().numpy()
                    buf_actions[s_g:e_g, t_step] = acts_np
                    buf_logp[s_g:e_g, t_step] = logp_t.cpu().numpy()
                    buf_vals[s_g:e_g, t_step] = out_g.value.cpu().numpy()
                    return acts_np

                def _finish_half(g: int, t_step: int) -> None:
                    s_g, e_g = vec.group_env_ranges[g]
                    rbs_n, rews_n, dones_n, fb_n, aux_n, eps_n = vec.recv_step_group(g)
                    buf_rews[s_g:e_g, t_step] = rews_n
                    buf_dones[s_g:e_g, t_step] = dones_n
                    buf_aux_tgt[s_g:e_g, t_step] = aux_n
                    if eps_n:
                        recent_eps.extend(eps_n)
                        if len(recent_eps) > 600:
                            del recent_eps[:-600]
                    cur_rbs[g] = rbs_n
                    cur_fb_g[g] = fb_n
                    cur_rst_g[g] = dones_n

                def _bootstrap_half(g: int) -> np.ndarray:
                    tb_b = row_batches_to_batch(cur_rbs[g], dev)
                    fb_b = torch.from_numpy(cur_fb_g[g]).to(dev)
                    rst_b = torch.from_numpy(cur_rst_g[g]).to(dev)
                    bm = mem_g[g].clone() if mem_g[g] is not None else None
                    with torch.amp.autocast(
                        device_type=dev.type, dtype=amp_dtype, enabled=(amp_dtype == torch.bfloat16)
                    ):
                        out_b, _ = model.forward_step(
                            tb_b, fb_b, rst_b, bm, compute_value=True, inplace=True
                        )
                    return out_b.value.cpu().numpy()

                with torch.no_grad():
                    for t in range(cfg.chunk_len):
                        acts0 = _rollout_half(0, t)
                        vec.send_step_group(0, acts0)
                        if t > 0:
                            _finish_half(1, t - 1)
                        acts1 = _rollout_half(1, t)
                        vec.send_step_group(1, acts1)
                        _finish_half(0, t)

                    next_vals_np = np.zeros(cfg.n_envs, dtype=np.float32)
                    next_vals_np[g0_s:g0_e] = _bootstrap_half(0)
                    _finish_half(1, cfg.chunk_len - 1)
                    next_vals_np[g1_s:g1_e] = _bootstrap_half(1)
            else:
                init_mem_g = []
                worker_rbs = []
                chunk_init_state = mem_state.detach().clone() if mem_state is not None else None
                tok_grid = [[] for _ in range(cfg.n_envs)]
                with torch.no_grad():
                    for t in range(cfg.chunk_len):
                        for b_i in range(cfg.n_envs):
                            tok_grid[b_i].append(cur_toks[b_i])
                            buf_combat[b_i, t] = cur_toks[b_i].is_combat
                            buf_ncls[b_i, t] = cur_toks[b_i].n_classes
                        buf_fb[:, t] = cur_fb
                        buf_reset[:, t] = cur_reset

                        tb = toks_to_batch(cur_toks, dev)
                        fb_t = torch.from_numpy(cur_fb).to(dev)
                        rst_t = torch.from_numpy(cur_reset).to(dev)
                        with torch.amp.autocast(
                            device_type=dev.type, dtype=amp_dtype, enabled=(amp_dtype == torch.bfloat16)
                        ):
                            out, mem_state = model.forward_step(
                                tb, fb_t, rst_t, mem_state, compute_value=True, inplace=True
                            )
                        probs = torch.softmax(out.logits, dim=-1)
                        act_t = torch.multinomial(probs, num_samples=1).squeeze(-1)
                        logp_t = torch.gather(out.logp, 1, act_t[:, None]).squeeze(-1)
                        mem_state = model.record_step_action(mem_state, out, act_t)

                        acts_np = act_t.cpu().numpy()
                        buf_actions[:, t] = acts_np
                        buf_logp[:, t] = logp_t.cpu().numpy()
                        buf_vals[:, t] = out.value.cpu().numpy()

                        next_toks, rews, dones, next_fb, aux_tgt, eps = vec.step(acts_np)
                        buf_rews[:, t] = rews
                        buf_dones[:, t] = dones
                        buf_aux_tgt[:, t] = aux_tgt
                        if eps:
                            recent_eps.extend(eps)
                            if len(recent_eps) > 600:
                                recent_eps = recent_eps[-600:]

                        cur_toks = next_toks
                        cur_fb = next_fb
                        cur_reset = dones

                    # Bootstrap value at t = L (without mutating live mem_state!)
                    tb_boot = toks_to_batch(cur_toks, dev)
                    fb_boot = torch.from_numpy(cur_fb).to(dev)
                    rst_boot = torch.from_numpy(cur_reset).to(dev)
                    boot_mem = mem_state.clone() if mem_state is not None else None
                    with torch.amp.autocast(
                        device_type=dev.type, dtype=amp_dtype, enabled=(amp_dtype == torch.bfloat16)
                    ):
                        out_boot, _ = model.forward_step(
                            tb_boot, fb_boot, rst_boot, boot_mem, compute_value=True, inplace=True
                        )
                    next_vals_np = out_boot.value.cpu().numpy()

            decisions_done += decs_per_iter

            # ── 2. Dual-Clock GAE + Separate Combat / OOC Advantage Normalization ──
            adv_np, ret_np = compute_dual_clock_gae(
                buf_rews,
                buf_dones,
                buf_combat,
                buf_vals,
                next_vals_np,
                gamma=cfg.gamma,
                lam_combat=cfg.lam_combat,
                lam_run=cfg.lam_run,
            )
            adv_norm = np.zeros_like(adv_np)
            for m in (buf_combat, ~buf_combat):
                if m.sum() >= 4:
                    vals_m = adv_np[m]
                    adv_norm[m] = (vals_m - vals_m.mean()) / (vals_m.std() + 1e-6)
                elif m.any():
                    adv_norm[m] = adv_np[m]

            # ── 3. Sequence-Chunked Recurrent PPO Update ──
            model.train()
            is_v_warm = it <= cfg.value_only_iters
            stat_pi, stat_v, stat_aux, stat_aux_epi, stat_kl, stat_ent_c, stat_ent_o = [], [], [], [], [], [], []

            # Pre-pack each minibatch ONCE and reuse across `ppo_epochs`
            packed_mbs: list[tuple[np.ndarray, Any, RunMemoryState | None, bool]] = []
            if use_pingpong:
                w_perm = np.arange(len(vec.worker_ranges))
                np.random.shuffle(w_perm)
                g0_set = set(vec.group_workers[0])
                for wi in w_perm:
                    ws, we = vec.worker_ranges[int(wi)]
                    idx_np = np.arange(ws, we, dtype=np.int64)
                    if int(wi) in g0_set:
                        loc = torch.arange(ws - g0_s, we - g0_s, dtype=torch.long, device=dev)
                        init_mb = init_mem_g[0].slice_batch(loc) if init_mem_g[0] is not None else None
                    else:
                        loc = torch.arange(ws - g1_s, we - g1_s, dtype=torch.long, device=dev)
                        init_mb = init_mem_g[1].slice_batch(loc) if init_mem_g[1] is not None else None
                    tb_mb = row_batches_to_batch(worker_rbs[int(wi)], dev)
                    packed_mbs.append((idx_np, tb_mb, init_mb, True))
            else:
                mb_envs = min(cfg.minibatch_envs, cfg.n_envs)
                env_perm = np.arange(cfg.n_envs)
                np.random.shuffle(env_perm)
                for s0 in range(0, cfg.n_envs, mb_envs):
                    idx_np = env_perm[s0 : s0 + mb_envs].copy()
                    flat_toks: list[Tok] = []
                    for ei in idx_np:
                        flat_toks.extend(tok_grid[ei])
                    idx_t = torch.from_numpy(idx_np).to(dev)
                    init_mb = chunk_init_state.slice_batch(idx_t) if chunk_init_state is not None else None
                    packed_mbs.append((idx_np, toks_to_batch(flat_toks, dev), init_mb, False))

            for _ep in range(cfg.ppo_epochs):
                ep_kls: list[float] = []
                for idx_np, tb_mb, init_mb, is_tm in packed_mbs:
                    B_mb = len(idx_np)
                    L = cfg.chunk_len

                    act_mb = torch.from_numpy(buf_actions[idx_np]).to(dev)
                    old_logp_mb = torch.from_numpy(buf_logp[idx_np]).to(dev)
                    adv_mb = torch.from_numpy(adv_norm[idx_np]).to(dev)
                    ret_mb = torch.from_numpy(ret_np[idx_np]).to(dev)
                    fb_mb = torch.from_numpy(buf_fb[idx_np]).to(dev)
                    rst_mb = torch.from_numpy(buf_reset[idx_np]).to(dev)
                    cm_mb = torch.from_numpy(buf_combat[idx_np]).to(dev)
                    aux_tgt_mb = torch.from_numpy(buf_aux_tgt[idx_np]).to(dev)
                    ncls_mb = torch.from_numpy(buf_ncls[idx_np]).to(dev).float()

                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast(
                        device_type=dev.type, dtype=amp_dtype, enabled=(amp_dtype == torch.bfloat16)
                    ):
                        out_mb, _ = model.forward_chunk(
                            tb_mb, B_mb, L, act_mb, fb_mb, rst_mb, init_mb, time_major=is_tm
                        )

                    # PPO loss strictly in fp32 (transpose back to [B_mb, L, ...] if time-major!)
                    A_pad = out_mb.logp.shape[-1]
                    if is_tm:
                        logp_all = out_mb.logp.view(L, B_mb, A_pad).transpose(0, 1)
                        v_pred = out_mb.value.view(L, B_mb).transpose(0, 1)
                        aux_all = out_mb.aux_pred.view(L, B_mb, A_pad, AUX_TARGET_DIM).transpose(0, 1)
                        epi_all = (
                            out_mb.aux_epi_pred.view(L, B_mb, A_pad, AUX_TARGET_DIM).transpose(0, 1)
                            if out_mb.aux_epi_pred is not None
                            else None
                        )
                    else:
                        logp_all = out_mb.logp.view(B_mb, L, A_pad)
                        v_pred = out_mb.value.view(B_mb, L)
                        aux_all = out_mb.aux_pred.view(B_mb, L, A_pad, AUX_TARGET_DIM)
                        epi_all = (
                            out_mb.aux_epi_pred.view(B_mb, L, A_pad, AUX_TARGET_DIM)
                            if out_mb.aux_epi_pred is not None
                            else None
                        )

                    new_logp = torch.gather(logp_all, 2, act_mb[:, :, None]).squeeze(-1)
                    log_ratio = (new_logp - old_logp_mb).clamp(min=-15.0, max=15.0)
                    ratio = torch.exp(log_ratio)

                    surr1 = ratio * adv_mb
                    surr2 = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv_mb
                    clipped = torch.minimum(surr1, surr2)
                    dual = torch.where(
                        adv_mb < 0.0,
                        torch.maximum(clipped, cfg.dual_clip * adv_mb),
                        clipped,
                    )
                    pi_w = torch.where(cm_mb, 1.0, float(cfg.ooc_pi_weight))
                    pi_loss = -(dual * pi_w).mean()

                    # Normalized entropy bonus: H / log(n_classes)
                    probs_all = torch.exp(logp_all.clamp(min=-40.0))
                    ent_raw = -(probs_all * logp_all.clamp(min=-40.0)).sum(dim=-1)
                    ent_norm = ent_raw / torch.log(ncls_mb.clamp(min=2.0))
                    ent_coef = torch.where(cm_mb, ent_c, ent_o)
                    ent_loss = -(ent_coef * ent_norm).mean()

                    # Value MSE loss (unclipped, optional higher OOC weight matching spire-mentor!)
                    sq_v = 0.5 * (v_pred - ret_mb) ** 2
                    if cfg.vf_coef_run is not None:
                        vf_w = torch.where(cm_mb, float(cfg.vf_coef), float(cfg.vf_coef_run))
                        v_loss_weighted = (vf_w * sq_v).mean()
                    else:
                        v_loss_weighted = float(cfg.vf_coef) * sq_v.mean()
                    v_loss = sq_v.mean()

                    # Symmetric auxiliary next-step transition prediction loss
                    aux_chosen = torch.gather(
                        aux_all, 2, act_mb[:, :, None, None].expand(B_mb, L, 1, AUX_TARGET_DIM)
                    ).squeeze(2)
                    aux_loss = F.smooth_l1_loss(aux_chosen, aux_tgt_mb)

                    # Optional dedicated System-3 alignment loss
                    if cfg.aux_epi_weight > 0.0 and epi_all is not None:
                        epi_chosen = torch.gather(
                            epi_all, 2, act_mb[:, :, None, None].expand(B_mb, L, 1, AUX_TARGET_DIM)
                        ).squeeze(2)
                        aux_epi_loss = F.smooth_l1_loss(epi_chosen, aux_tgt_mb)
                    else:
                        aux_epi_loss = torch.zeros((), dtype=torch.float32, device=dev)

                    if is_v_warm:
                        loss = v_loss_weighted + aux_w_cur * aux_loss + aux_epi_cur * aux_epi_loss
                    else:
                        loss = (
                            pi_loss
                            + v_loss_weighted
                            + ent_loss
                            + aux_w_cur * aux_loss
                            + aux_epi_cur * aux_epi_loss
                        )
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                    opt.step()
                    _update_ema(ema_model, model, cfg.ema_decay)

                    with torch.no_grad():
                        approx_kl = float(((ratio - 1.0) - log_ratio).mean().item())
                        ep_kls.append(approx_kl)
                        stat_pi.append(float(pi_loss.item()))
                        stat_v.append(float(v_loss.item()))
                        stat_aux.append(float(aux_loss.item()))
                        stat_aux_epi.append(float(aux_epi_loss.item()))
                        stat_kl.append(approx_kl)
                        if cm_mb.any():
                            stat_ent_c.append(float(ent_norm[cm_mb].mean().item()))
                        if (~cm_mb).any():
                            stat_ent_o.append(float(ent_norm[~cm_mb].mean().item()))

                if cfg.kl_adaptive and (not is_v_warm) and ep_kls and (float(np.mean(ep_kls)) > cfg.kl_stop):
                    break

            # KL-adaptive LR multiplier update (after warmup + V-warm)
            if cfg.kl_adaptive and (not is_v_warm) and it > warmup_iters and stat_kl:
                iter_kl = float(np.mean(stat_kl))
                if iter_kl > cfg.kl_high:
                    kl_m = max(cfg.kl_m_min, kl_m / cfg.kl_mult)
                elif iter_kl < cfg.kl_low:
                    kl_m = min(cfg.kl_m_max, kl_m * (1.0 + 0.25 * (cfg.kl_mult - 1.0)))

            # Periodic console progress (~20 log lines across full run)
            log_every = max(1, total_iters // 20)
            if it % log_every == 0 or it == total_iters:
                dt = time.perf_counter() - t0
                dps = decisions_done / max(1e-6, dt)
                ep_wr = float(np.mean([e["won"] for e in recent_eps])) if recent_eps else 0.0
                ep_fl = float(np.mean([e["floor"] for e in recent_eps])) if recent_eps else 0.0
                ep_a1 = float(np.mean([e["bosses"] >= 1 for e in recent_eps])) if recent_eps else 0.0
                ep_a2 = float(np.mean([e["bosses"] >= 2 for e in recent_eps])) if recent_eps else 0.0
                cur_lr = float(opt.param_groups[0]["lr"])
                alpha_m = float(model.run_mem._last_alpha_mean) if model.run_mem is not None else 0.0
                row_log = {
                    "iter": it,
                    "decisions": decisions_done,
                    "time_s": round(dt, 1),
                    "dec_per_s": round(dps, 1),
                    "train_wr": round(ep_wr, 4),
                    "train_a1": round(ep_a1, 4),
                    "train_a2": round(ep_a2, 4),
                    "train_floor": round(ep_fl, 2),
                    "v_loss": round(float(np.mean(stat_v)), 5),
                    "aux_loss": round(float(np.mean(stat_aux)), 5),
                    "aux_epi_loss": round(float(np.mean(stat_aux_epi)), 5),
                    "kl": round(float(np.mean(stat_kl)), 5),
                    "kl_m": round(kl_m, 3),
                    "lr": round(cur_lr, 7),
                    "s3_scale": round(s3_s, 3),
                    "alpha_mean": round(alpha_m, 4),
                    "ent_c": round(float(np.mean(stat_ent_c)) if stat_ent_c else 0.0, 4),
                    "ent_o": round(float(np.mean(stat_ent_o)) if stat_ent_o else 0.0, 4),
                }
                history.append(row_log)
                print(
                    f"  [{cfg.arch.upper():<4}] dec={decisions_done/1e6:5.2f}M/{cfg.total_decisions/1e6:.2f}M | "
                    f"fl={ep_fl:4.1f} a1={ep_a1*100:4.1f}% a2={ep_a2*100:4.1f}% wr={ep_wr*100:4.1f}% | "
                    f"vl={row_log['v_loss']:.4f} aux={row_log['aux_loss']:.4f} kl={row_log['kl']:.4f} "
                    f"lr={cur_lr:.1e} s3={s3_s:.2f}(α={alpha_m:.2f}) | {dps:6.0f} dec/s | {dt:6.1f}s",
                    flush=True,
                )

            # Strictly paired unseen DEV evaluation at decision milestones (using EMA weights!)
            if cfg.eval_n_seeds > 0 and (decisions_done >= next_eval_at or it == total_iters):
                ev = evaluate_paired_runs(
                    ema_model,
                    eval_seeds,
                    character=cfg.character,
                    ascension=cfg.ascension,
                    device=dev,
                    batch_size=min(cfg.eval_batch_size, len(eval_seeds)),
                    use_bf16=cfg.use_bf16,
                )
                ev_rec = {
                    "decisions": decisions_done,
                    "time_s": round(time.perf_counter() - t0, 1),
                    **ev,
                }
                eval_history.append(ev_rec)
                print(
                    f"  >>> [PAIRED EVAL {cfg.arch.upper():<4} @ {decisions_done/1e6:.2f}M | {len(eval_seeds)} seeds | A{cfg.ascension}] "
                    f"WR={ev['win_rate']*100:5.1f}% | Act1={ev['act1_clear']*100:5.1f}% | "
                    f"Act2={ev['act2_clear']*100:5.1f}% | Floor={ev['mean_floor']:5.2f} | "
                    f"Rew={ev['mean_reward']:.4f}",
                    flush=True,
                )
                eval_key = (
                    float(ev["win_rate"]),
                    float(ev["act2_clear"]),
                    float(ev["act1_clear"]),
                    float(ev["mean_floor"]),
                )
                if cfg.save_best_path and eval_key > best_eval_key:
                    best_eval_key = eval_key
                    Path(cfg.save_best_path).parent.mkdir(parents=True, exist_ok=True)
                    torch.save(
                        {
                            "arch": cfg.arch,
                            "decisions": decisions_done,
                            "eval": _strip_per_seed_eval(ev_rec),
                            "ema_state_dict": ema_model.state_dict(),
                        },
                        cfg.save_best_path,
                    )
                if cfg.save_latest_path:
                    Path(cfg.save_latest_path).parent.mkdir(parents=True, exist_ok=True)
                    raw_sd = {
                        k.replace("._orig_mod.", "."): v.detach().cpu()
                        for k, v in model.state_dict().items()
                    }
                    torch.save(
                        {
                            "arch": cfg.arch,
                            "iter": it,
                            "decisions": decisions_done,
                            "kl_m": kl_m,
                            "elapsed_s": round(time.perf_counter() - t0, 1),
                            "eval": _strip_per_seed_eval(ev_rec),
                            "history": history,
                            "eval_history": [_strip_per_seed_eval(e) for e in eval_history],
                            "model_state_dict": raw_sd,
                            "ema_state_dict": {k: v.detach().cpu() for k, v in ema_model.state_dict().items()},
                            "opt_state_dict": opt.state_dict(),
                        },
                        cfg.save_latest_path,
                    )
                if cfg.progress_json_path:
                    Path(cfg.progress_json_path).parent.mkdir(parents=True, exist_ok=True)
                    snap = {
                        "arch": cfg.arch,
                        "character": cfg.character,
                        "ascension": cfg.ascension,
                        "params": n_params,
                        "param_breakdown": breakdown,
                        "decisions_done": decisions_done,
                        "total_decisions": cfg.total_decisions,
                        "elapsed_s": round(time.perf_counter() - t0, 1),
                        "dec_per_s": round(decisions_done / max(1e-6, time.perf_counter() - t0), 1),
                        "history": history,
                        "eval_history": [_strip_per_seed_eval(e) for e in eval_history],
                    }
                    Path(cfg.progress_json_path).write_text(json.dumps(snap, indent=2), encoding="utf-8")

                while next_eval_at <= decisions_done:
                    next_eval_at += cfg.eval_every_decisions
    finally:
        vec.close()

    # Unwrap compiled blocks cleanly before returning
    if cfg.use_compile and dev.type == "cuda":
        for i in range(len(model.blocks)):
            if hasattr(model.blocks[i], "_orig_mod"):
                model.blocks[i] = model.blocks[i]._orig_mod

    total_s = time.perf_counter() - t0
    summary = {
        "arch": cfg.arch,
        "character": cfg.character,
        "ascension": cfg.ascension,
        "params": n_params,
        "param_breakdown": breakdown,
        "total_decisions": decisions_done,
        "aux_weight": cfg.aux_weight,
        "train_s": round(total_s, 1),
        "dec_per_s": round(decisions_done / max(1e-6, total_s), 1),
        "history": history,
        "eval_history": eval_history,
        "final_eval": eval_history[-1] if eval_history else None,
    }
    return model, ema_model, summary
