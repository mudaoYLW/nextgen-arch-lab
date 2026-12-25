"""Unified 4-Arm Real Slay the Spire 2 Entity-Transformer + A10 Tri-Memory (`SpireE2EModel`).

Built directly on top of `spire-mentor`'s real `ppo.e2e.net` input stems, `TokenBatch`,
`PolicyHead`, and asymmetric `PRIV`-isolated `ValueModule`, guaranteeing:
  1. Strict no-SL: Policy path NEVER touches `PRIV` tokens (verified by unit test).
  2. Strict parameter parity (~1.82M across `base`, `lv6`, `gdn`, `a10`, < 3% spread).
  3. Exact mathematical equivalence between parallel chunked PPO updates (`forward_chunk`)
     and bounded-O(1) streaming rollout/evaluation (`forward_step`), even across mid-chunk
     run resets (`max_abs_diff < 1e-4`, verified by unit test).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ppo.e2e import content_prior as _content_prior
from ppo.e2e import net as _e2e_net

from .ops import episodic_bank_readout, gated_delta_scan


# Honest observable transition feedback vector fed causally at step t (from t-1 -> t):
# [prev_reward_scaled, prev_is_combat, cur_is_combat, entered_combat,
#  exited_combat, hp_delta, floor_delta, act_norm]
FEEDBACK_DIM = 8

# Honest observable next-step auxiliary prediction targets (identical across ALL 4 arms!):
# [next_hp_delta, next_reward_scaled, next_is_combat, combat_won_flag, run_lost_flag]
AUX_TARGET_DIM = 5


@dataclass(frozen=True)
class SpireModelConfig:
    """Strictly parameter-matched configuration for all real-STS2 arms."""

    arch: str = "a10"  # "base" | "lv6" | "gdn" | "a10" | "rcot" | "gdn_rcot" | "a11" | "rcot_a11" | "a12" | "a12_lwm" | "a12_tcr"
    dim: int = 128
    n_heads: int = 4
    n_layers: int = 4  # base/lv6/rcot/a11/a12_lwm use 4 blocks; gdn/a10/gdn_rcot/a12 use 3 + module; a12_tcr uses 2 wider core blocks
    ffn: int = 352
    num_hidden: int = 256
    head_hidden: int = 128
    value_layers: int = 1
    emb_std: float = 0.4
    epi_bank_size: int = 384  # Covers an entire 3-Act STS2 run without eviction!
    use_content_prior: bool = True
    use_custom_ops: bool = True  # Use registered PyTorch/Triton custom ops in forward_chunk!
    # Recurrent-Depth / Latent CoT (`rcot`, `gdn_rcot`, `a12`, `rcot_a11`)
    rcot_k_think: int = 4
    rcot_eval_steps: int = 2
    rcot_bptt_steps: int = 2
    rcot_train_choices: tuple[int, ...] = (1, 2, 3)
    rcot_train_probs: tuple[float, ...] = (0.25, 0.50, 0.25)
    # A11 / A12 World-Model + Surprise-Gated Fast Dynamics + Latent Imagination
    wm_imag_steps: int | None = None  # Default: 2 for `a11`, 1 for `a12`
    wm_key_dim: int = 32
    wm_fast_dim: int = 32
    wm_kv_slots: int = 64
    # A12 Paradigm I: Latent Beam World Model (`a12_lwm`)
    lwm_head_hidden: int = 72
    lwm_beam_width: int = 6
    lwm_branch_top_m: int = 3
    lwm_eval_steps: int = 1
    lwm_unroll_k: int = 4
    # A12 Paradigm II: Think-Critique-Refine Recurrent Trunk (`a12_tcr`)
    tcr_eval_steps: int = 3
    tcr_bptt_steps: int = 3
    tcr_k_think: int = 4

    @property
    def head_dim(self) -> int:
        assert self.dim % self.n_heads == 0
        return self.dim // self.n_heads

    @property
    def has_memory(self) -> bool:
        return self.arch in ("gdn", "a10", "gdn_rcot", "a12")

    @property
    def enable_episodic(self) -> bool:
        return self.arch == "a10"

    @property
    def use_rcot(self) -> bool:
        return self.arch in ("rcot", "gdn_rcot", "a12", "rcot_a11")

    @property
    def use_world_model(self) -> bool:
        return self.arch in ("a11", "a12", "rcot_a11")

    @property
    def use_lwm_search(self) -> bool:
        return self.arch == "a12_lwm"

    @property
    def use_tcr(self) -> bool:
        return self.arch == "a12_tcr"

    @property
    def effective_wm_imag_steps(self) -> int:
        if self.wm_imag_steps is not None:
            return int(self.wm_imag_steps)
        return 2 if self.arch in ("a11", "rcot_a11") else 1

    @property
    def effective_trunk_ffn(self) -> int:
        # Keep `a11`/`a12`/`rcot_a11`/`a12_lwm` (4L trunk + WorldModel) within ±1.0% of LV6-1M (1.069M)!
        if self.arch in ("a11", "a12", "rcot_a11", "a12_lwm"):
            return max(64, (int(self.ffn * 2 // 3) // 32) * 32)
        # Keep `a12_tcr` (2 wider core blocks + critique head = 408K trunk) within +0.15% of LV6-1M!
        if self.arch == "a12_tcr":
            return max(64, int(round(self.ffn * 1.5 / 32.0)) * 32)
        return self.ffn

    @property
    def qk_norm(self) -> bool:
        return self.arch != "base"

    @property
    def attn_gate(self) -> bool:
        return self.arch != "base"

    @property
    def n_entity_layers(self) -> int:
        # `gdn`/`a10`/`gdn_rcot`/`a12` trade 1 block for TriMemoryRunLayer; `a11`/`a12_lwm` keep all 4 attention layers!
        return self.n_layers - 1 if self.has_memory else self.n_layers


class GatedEntityBlock(nn.Module):
    """Unordered Entity-Transformer block with optional Lv.6 QK-Norm & G1 Output Gate.

    When `qk_norm=False` and `attn_gate=False`, this is mathematically identical to
    `spire-mentor`'s original `ppo.e2e.net.Block`.
    """

    def __init__(
        self,
        dim: int,
        heads: int,
        ffn: int,
        *,
        qk_norm: bool = False,
        attn_gate: bool = False,
    ) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.n1 = nn.RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim) if qk_norm else None
        self.k_norm = nn.RMSNorm(self.head_dim) if qk_norm else None
        self.gate = nn.Linear(dim, dim, bias=False) if attn_gate else None
        self.out = nn.Linear(dim, dim, bias=False)
        self.n2 = nn.RMSNorm(dim)
        self.w1 = nn.Linear(dim, ffn, bias=False)
        self.v = nn.Linear(dim, ffn, bias=False)
        self.w2 = nn.Linear(ffn, dim, bias=False)

    def forward(self, x: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
        """`x`: `[B, T, D]`, `keep`: `[B, 1, 1, T]` bool (True = valid key)."""
        b, t, d = x.shape
        h1 = self.n1(x)
        q, k, v = self.qkv(h1).view(b, t, 3, self.heads, self.head_dim).unbind(2)
        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)
        a = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=keep
        )
        a = a.transpose(1, 2).reshape(b, t, d)
        if self.gate is not None:
            a = a * torch.sigmoid(self.gate(h1))
        x = x + self.out(a)
        h2 = self.n2(x)
        return x + self.w2(F.silu(self.w1(h2)) * self.v(h2))


@dataclass
class RunMemoryState:
    """Bounded-O(1) persistent per-run fast memory state for `GDN-SpireNet` / `A10-SpireNet`.

    Carries exact causal history across turns, combats, and floors inside a run, and resets
    cleanly on run boundaries (or stays alive across attempts for zero-backprop TTA!).
    """

    M_lin: torch.Tensor        # [B, H, d_h, d_h] fp32 — System 2 Delta Scratchpad
    epi_k: torch.Tensor        # [B, H, M_bank, d_h] fp32 — System 3 Episodic Keys
    epi_v: torch.Tensor        # [B, H, M_bank, d_h] fp32 — System 3 Episodic Values
    epi_w: torch.Tensor        # [B, H, M_bank] fp32 — System 3 Write Weights (0 = empty)
    epi_haz: torch.Tensor      # [B, H, M_bank] fp32 — Cumulative Content-Overwrite Hazard
    epi_rid: torch.Tensor      # [B, M_bank] int64 — Run-ID tag per slot (-1 = empty)
    epi_ptr: torch.Tensor      # [B] int64 — Ring-buffer write cursor in [0, M_bank)
    cur_rid: torch.Tensor      # [B] int64 — Active run-ID per environment slot
    prev_act_h: torch.Tensor   # [B, D] fp32 — Chosen option trunk embedding at t-1
    prev_state_h: torch.Tensor # [B, D] fp32 — RUNCTX trunk embedding at t-1

    def detach(self) -> RunMemoryState:
        return RunMemoryState(
            M_lin=self.M_lin.detach(),
            epi_k=self.epi_k.detach(),
            epi_v=self.epi_v.detach(),
            epi_w=self.epi_w.detach(),
            epi_haz=self.epi_haz.detach(),
            epi_rid=self.epi_rid.detach(),
            epi_ptr=self.epi_ptr.detach(),
            cur_rid=self.cur_rid.detach(),
            prev_act_h=self.prev_act_h.detach(),
            prev_state_h=self.prev_state_h.detach(),
        )

    def clone(self) -> RunMemoryState:
        return RunMemoryState(
            M_lin=self.M_lin.clone(),
            epi_k=self.epi_k.clone(),
            epi_v=self.epi_v.clone(),
            epi_w=self.epi_w.clone(),
            epi_haz=self.epi_haz.clone(),
            epi_rid=self.epi_rid.clone(),
            epi_ptr=self.epi_ptr.clone(),
            cur_rid=self.cur_rid.clone(),
            prev_act_h=self.prev_act_h.clone(),
            prev_state_h=self.prev_state_h.clone(),
        )

    def to(self, device: torch.device | str) -> RunMemoryState:
        return RunMemoryState(
            M_lin=self.M_lin.to(device),
            epi_k=self.epi_k.to(device),
            epi_v=self.epi_v.to(device),
            epi_w=self.epi_w.to(device),
            epi_haz=self.epi_haz.to(device),
            epi_rid=self.epi_rid.to(device),
            epi_ptr=self.epi_ptr.to(device),
            cur_rid=self.cur_rid.to(device),
            prev_act_h=self.prev_act_h.to(device),
            prev_state_h=self.prev_state_h.to(device),
        )

    def slice_batch(self, idx: torch.Tensor) -> RunMemoryState:
        return RunMemoryState(
            M_lin=self.M_lin[idx],
            epi_k=self.epi_k[idx],
            epi_v=self.epi_v[idx],
            epi_w=self.epi_w[idx],
            epi_haz=self.epi_haz[idx],
            epi_rid=self.epi_rid[idx],
            epi_ptr=self.epi_ptr[idx],
            cur_rid=self.cur_rid[idx],
            prev_act_h=self.prev_act_h[idx],
            prev_state_h=self.prev_state_h[idx],
        )


class TriMemoryRunLayer(nn.Module):
    """Cross-Decision A10 Tri-Memory Layer for Real Slay the Spire 2 Trajectories.

    Operates over a run's sequence of decisions `t = 0, 1, ..., T`:
      - **WRITE** (at step `t`, whenever `~reset[t]`):
        - Key `k_t`: L2-normalized projection of `(prev_act_h, prev_state_h)` —
          *"what card/option in what board state did we just execute?"*
        - Value `v_t`: projection of the observed transition outcome `e_t`
          (`h_state_t`, `h_state_t - prev_state_h`, `prev_act_h`, honest scalar feedback
          `[prev_reward, hp_delta, combat_change, floor_delta, ...]`) —
          *"what actually happened right after?"*
        - Updates BOTH System 2 (Write-Gated Gershgorin Delta Scratchpad `M_lin`)
          AND System 3 (Infinite-Rank Multi-Regime Content-Overwrite Episodic Bank).
      - **READ** (at step `t`, for BOTH `h_state_t` AND every legal candidate option `h_opt_{t,a}`!):
        - State query `q_state_t` reads global run/combat memory `m_state_t`.
        - Option queries `q_opt_{t,a}` project `(h_opt_{t,a}, h_state_t)` into the EXACT same
          key space as `(prev_act_h, prev_state_h)` writes, retrieving via Cycle-Free Bayesian
          DAG fusion `alpha * y_epi + (1 - alpha) * y_lin` what happened earlier in THIS run/combat
          when taking this (or a similar) action!
    """

    def __init__(
        self,
        dim: int,
        n_heads: int,
        *,
        epi_bank_size: int = 384,
        enable_episodic: bool = True,
        use_custom_ops: bool = True,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.epi_bank_size = epi_bank_size
        self.enable_episodic = enable_episodic
        self.use_custom_ops = use_custom_ops

        # Transition event & conjunctive key/query encoders
        self.fb_proj = nn.Linear(FEEDBACK_DIM, dim, bias=True)
        self.event_proj = nn.Linear(3 * dim, dim, bias=False)  # [prev_act, delta_state, fb_emb]
        self.event_norm = nn.RMSNorm(dim)

        self.pair_norm = nn.RMSNorm(dim)
        self.key_proj = nn.Linear(2 * dim, dim, bias=False)     # [prev_act, prev_state] -> K
        self.val_proj = nn.Linear(dim, dim, bias=False)         # event_t -> V (shared stationary target!)
        self.q_state_proj = nn.Linear(dim, dim, bias=False)     # h_state -> Q_state
        self.q_opt_proj = nn.Linear(2 * dim, dim, bias=False)   # [h_opt, h_state] -> Q_opt

        # System 2 write-gate & decay (sparse bias encourages selective durable writing)
        self.lin_write_proj = nn.Linear(dim, n_heads, bias=True)
        self.lin_decay_proj = nn.Linear(dim, n_heads, bias=True)
        nn.init.constant_(self.lin_write_proj.bias, -0.5)
        nn.init.constant_(self.lin_decay_proj.bias, 2.2)  # sigmoid(2.2) ≈ 0.90 slow base decay

        # System 3 episodic write-gate & multi-regime per-head parameters
        self.epi_write_proj = nn.Linear(dim, n_heads, bias=True)
        nn.init.constant_(self.epi_write_proj.bias, -0.5)

        # Smooth non-vanishing beta init (softplus(3.0) + 1.0 ≈ 4.05) + balanced ridge (~0.48)
        self.epi_beta_raw = nn.Parameter(torch.full((n_heads,), 3.0))
        self.epi_ridge_raw = nn.Parameter(torch.full((n_heads,), -0.5))
        # Multi-regime per-head overwrite hazard: head 0 consensus (noise-tolerant) .. head H-1 sharp 1-shot overwrite!
        ow_init = torch.linspace(-2.0, 2.5, n_heads) if n_heads > 1 else torch.tensor([0.5])
        self.epi_ow_logit = nn.Parameter(ow_init)

        # Output projections + gentle residual gates (non-zero init for immediate step-1 gradients)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.out_norm = nn.RMSNorm(dim)
        self.gate_state = nn.Parameter(torch.full((dim,), 0.15))
        self.gate_opt = nn.Parameter(torch.full((dim,), 0.15))

        # Warm-Ramp System 3 fusion scale in [0, 1] (1.0 = full A10; 0.0 -> 1.0 eliminates RL cold-start lag!)
        self.register_buffer("s3_scale", torch.tensor(1.0, dtype=torch.float32))
        self._last_epi_aux: tuple[torch.Tensor, torch.Tensor] | None = None
        self._last_alpha_mean: float = 0.0

    def set_s3_scale(self, scale: float) -> None:
        self.s3_scale.fill_(float(max(0.0, min(1.0, scale))))

    def init_state(self, batch_size: int, device: torch.device | str) -> RunMemoryState:
        dev = torch.device(device)
        H, dh, M, D = self.n_heads, self.head_dim, self.epi_bank_size, self.dim
        return RunMemoryState(
            M_lin=torch.zeros((batch_size, H, dh, dh), dtype=torch.float32, device=dev),
            epi_k=torch.zeros((batch_size, H, M, dh), dtype=torch.float32, device=dev),
            epi_v=torch.zeros((batch_size, H, M, dh), dtype=torch.float32, device=dev),
            epi_w=torch.zeros((batch_size, H, M), dtype=torch.float32, device=dev),
            epi_haz=torch.zeros((batch_size, H, M), dtype=torch.float32, device=dev),
            epi_rid=torch.full((batch_size, M), -1, dtype=torch.int64, device=dev),
            epi_ptr=torch.zeros((batch_size,), dtype=torch.int64, device=dev),
            cur_rid=torch.zeros((batch_size,), dtype=torch.int64, device=dev),
            prev_act_h=torch.zeros((batch_size, D), dtype=torch.float32, device=dev),
            prev_state_h=torch.zeros((batch_size, D), dtype=torch.float32, device=dev),
        )

    def _epi_params(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        beta = F.softplus(self.epi_beta_raw).float() + 1.0         # [H]
        ridge = F.softplus(self.epi_ridge_raw).float() + 1e-3      # [H]
        ow_scale = 8.0 * torch.sigmoid(self.epi_ow_logit).float()  # [H] in (0, 8)
        return beta, ridge, ow_scale

    def _step_core(
        self,
        h_state: torch.Tensor,      # [B, D]
        h_opts: torch.Tensor,       # [B, A, D]
        prev_act_h: torch.Tensor,   # [B, D]
        prev_state_h: torch.Tensor, # [B, D]
        prev_fb: torch.Tensor,      # [B, FEEDBACK_DIM]
        reset: torch.Tensor,        # [B] bool
        M_lin: torch.Tensor,        # [B, H, dh, dh]
        epi_k: torch.Tensor,        # [B, H, M, dh]
        epi_v: torch.Tensor,        # [B, H, M, dh]
        epi_w: torch.Tensor,        # [B, H, M]
        epi_haz: torch.Tensor,      # [B, H, M]
        epi_rid: torch.Tensor,      # [B, M]
        epi_ptr: torch.Tensor,      # [B]
        cur_rid: torch.Tensor,      # [B]
        *,
        inplace: bool = False,
    ) -> tuple[
        torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor, torch.Tensor,
    ]:
        """Single causal step (out-of-place for autograd; zero-clone `inplace=True` under `no_grad`)."""
        B, A, D = h_opts.shape
        H, dh, M = self.n_heads, self.head_dim, self.epi_bank_size
        can_inplace = bool(inplace and not torch.is_grad_enabled())

        rst = reset.bool()
        keep_f = (~rst).float()
        M_lin = M_lin * keep_f[:, None, None, None]
        cur_rid = cur_rid + rst.long()
        pa = prev_act_h.float() * keep_f[:, None]
        ps = prev_state_h.float() * keep_f[:, None]
        fb = prev_fb.float() * keep_f[:, None]
        hs = h_state.float()
        ho = h_opts.float()
        delta_s = (hs - ps) * keep_f[:, None]

        # Build causal event token e_t and write projections (strictly fp32 for memory precision)
        with torch.autocast(hs.device.type, enabled=False):
            ev_in = torch.cat([pa, delta_s, self.fb_proj(fb)], dim=-1)
            e_t = self.event_norm(hs + self.event_proj(ev_in))

            # Write key: conjunctive (prev_act, prev_state); Write value: observed outcome e_t
            k_raw = self.key_proj(torch.cat([self.pair_norm(pa), self.pair_norm(ps)], dim=-1))
            k_t = F.normalize(k_raw.view(B, H, dh), dim=-1, eps=1e-6)
            v_t = self.val_proj(e_t).view(B, H, dh)

            # Write mask = 0 on step 0 of a run (no previous action yet!)
            w_lin = torch.sigmoid(self.lin_write_proj(e_t)) * keep_f[:, None]     # [B, H]
            gamma = torch.sigmoid(self.lin_decay_proj(e_t))                        # [B, H]
            gamma_eff = 1.0 - w_lin * (1.0 - gamma)                                # [B, H]

            # System 2: Write-Gated Gershgorin Delta update
            pred_v = torch.einsum("bhij,bhj->bhi", M_lin, k_t)                     # [B, H, dh]
            err_v = v_t - pred_v
            M_lin = (
                gamma_eff[:, :, None, None] * M_lin
                + w_lin[:, :, None, None] * torch.einsum("bhi,bhj->bhij", err_v, k_t)
            )

            # System 3: Infinite-Rank Content-Overwrite Episodic Bank update
            beta, ridge, ow_scale = self._epi_params()
            if self.enable_episodic:
                w_epi = torch.sigmoid(self.epi_write_proj(e_t)) * keep_f[:, None]  # [B, H]
                same_run = (epi_rid == cur_rid[:, None]) & (epi_w.sum(dim=1) > 0.0) # [B, M]

                # Content-overwrite hazard on existing slots in the SAME run
                sim_old = torch.einsum("bhmd,bhd->bhm", epi_k, k_t)                # [B, H, M]
                haz_inc = (
                    ow_scale[None, :, None]
                    * w_epi[:, :, None]
                    * torch.exp((beta[None, :, None] * (sim_old - 1.0)).clamp(min=-30.0, max=0.0))
                    * same_run[:, None, :].float()
                )
                if can_inplace:
                    epi_haz.add_(haz_inc).clamp_(max=40.0)
                else:
                    epi_haz = (epi_haz + haz_inc).clamp(max=40.0)

                # Ring-buffer write at epi_ptr (only when ~reset!)
                if not torch.is_grad_enabled():
                    write_rows = torch.nonzero(~rst, as_tuple=False).squeeze(-1)
                    if write_rows.numel() > 0:
                        if not can_inplace:
                            epi_k = epi_k.clone()
                            epi_v = epi_v.clone()
                            epi_w = epi_w.clone()
                            epi_haz = epi_haz.clone()
                            epi_rid = epi_rid.clone()
                        ptrs = epi_ptr[write_rows]
                        epi_k[write_rows, :, ptrs, :] = k_t[write_rows]
                        epi_v[write_rows, :, ptrs, :] = v_t[write_rows]
                        epi_w[write_rows, :, ptrs] = w_epi[write_rows]
                        epi_haz[write_rows, :, ptrs] = 0.0
                        epi_rid[write_rows, ptrs] = cur_rid[write_rows]
                else:
                    slot_idx = torch.arange(M, device=hs.device)[None, :]              # [1, M]
                    write_slot = (slot_idx == epi_ptr[:, None]) & (~rst[:, None])      # [B, M]
                    epi_k = torch.where(write_slot[:, None, :, None], k_t[:, :, None, :], epi_k)
                    epi_v = torch.where(write_slot[:, None, :, None], v_t[:, :, None, :], epi_v)
                    epi_w = torch.where(write_slot[:, None, :], w_epi[:, :, None], epi_w)
                    epi_haz = torch.where(write_slot[:, None, :], torch.zeros_like(epi_haz), epi_haz)
                    epi_rid = torch.where(write_slot, cur_rid[:, None], epi_rid)
                epi_ptr = (epi_ptr + (~rst).long()) % M

            # Batched READ for [q_state; q_opt_0 .. q_opt_{A-1}] simultaneously!
            q_state = F.normalize(self.q_state_proj(hs).view(B, 1, H, dh), dim=-1, eps=1e-6)
            hs_exp = self.pair_norm(hs)[:, None, :].expand(B, A, D)
            q_opt_in = torch.cat([self.pair_norm(ho), hs_exp], dim=-1)             # [B, A, 2D]
            q_opt = F.normalize(self.q_opt_proj(q_opt_in).view(B, A, H, dh), dim=-1, eps=1e-6)
            Q = torch.cat([q_state, q_opt], dim=1).transpose(1, 2)                 # [B, H, 1+A, dh]

            # System 2 linear scratchpad readout: [B, H, 1+A, dh]
            y_lin = torch.matmul(Q, M_lin.transpose(-1, -2))

            s3_s = self.s3_scale
            if self.enable_episodic and float(s3_s.item()) > 0.0:
                alive = (
                    torch.exp(-epi_haz)
                    * (epi_rid == cur_rid[:, None])[:, None, :].float()
                    * (epi_w > 0.0).float()
                )                                                                  # [B, H, M]
                eff_w = alive * epi_w                                              # [B, H, M]
                if self.use_custom_ops and Q.is_cuda:
                    W_3d, num_3d = episodic_bank_readout(
                        Q.unsqueeze(2), epi_k, epi_v, eff_w.unsqueeze(2), beta, use_custom_op=True
                    )
                    W_mass = W_3d.squeeze(2).unsqueeze(-1)
                    y_epi = num_3d.squeeze(2) / (W_mass + 1e-6)
                else:
                    sim_q = torch.einsum("bhqd,bhmd->bhqm", Q, epi_k)              # [B, H, 1+A, M]
                    kern = eff_w[:, :, None, :] * torch.exp(
                        (beta[None, :, None, None] * (sim_q - 1.0)).clamp(min=-30.0, max=0.0)
                    )                                                              # [B, H, 1+A, M]
                    W_mass = kern.sum(dim=-1, keepdim=True)                        # [B, H, 1+A, 1]
                    y_epi = torch.einsum("bhqm,bhmd->bhqd", kern, epi_v) / (W_mass + 1e-6)
                alpha = s3_s * (W_mass / (ridge[None, :, None, None] + W_mass))
                y_mem = alpha * y_epi + (1.0 - alpha) * y_lin
            else:
                y_mem = y_lin

            y_flat = y_mem.transpose(1, 2).reshape(B, 1 + A, D)
            y_out = self.out_norm(self.o_proj(y_flat))
            m_state = y_out[:, 0]                                                  # [B, D]
            m_opts = y_out[:, 1:]                                                  # [B, A, D]

            h_state_aug = hs + torch.tanh(self.gate_state)[None, :] * m_state
            h_opts_aug = ho + torch.tanh(self.gate_opt)[None, None, :] * m_opts

        return (
            h_state_aug, h_opts_aug,
            M_lin, epi_k, epi_v, epi_w, epi_haz, epi_rid, epi_ptr, cur_rid,
        )

    def forward_step(
        self,
        h_state: torch.Tensor,
        h_opts: torch.Tensor,
        prev_fb: torch.Tensor,
        reset: torch.Tensor,
        state: RunMemoryState,
        *,
        inplace: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, RunMemoryState]:
        """Streaming 1-decision step (pass `inplace=True` under `no_grad` for zero-clone rollout!)."""
        (
            h_state_aug, h_opts_aug,
            M_lin, epi_k, epi_v, epi_w, epi_haz, epi_rid, epi_ptr, cur_rid,
        ) = self._step_core(
            h_state, h_opts, state.prev_act_h, state.prev_state_h, prev_fb, reset,
            state.M_lin, state.epi_k, state.epi_v, state.epi_w, state.epi_haz,
            state.epi_rid, state.epi_ptr, state.cur_rid,
            inplace=inplace,
        )
        new_state = RunMemoryState(
            M_lin=M_lin,
            epi_k=epi_k,
            epi_v=epi_v,
            epi_w=epi_w,
            epi_haz=epi_haz,
            epi_rid=epi_rid,
            epi_ptr=epi_ptr,
            cur_rid=cur_rid,
            prev_act_h=state.prev_act_h,     # updated after action is sampled!
            prev_state_h=h_state.detach(),   # store pre-memory trunk state for exact chunk match!
        )
        return h_state_aug, h_opts_aug, new_state

    def forward_chunk(
        self,
        h_state: torch.Tensor,   # [B, L, D]
        h_opts: torch.Tensor,    # [B, L, A, D]
        actions: torch.Tensor,   # [B, L] int64 (taken actions during rollout)
        prev_fb: torch.Tensor,   # [B, L, FEEDBACK_DIM]
        reset: torch.Tensor,     # [B, L] bool
        init_state: RunMemoryState,
    ) -> tuple[torch.Tensor, torch.Tensor, RunMemoryState]:
        """Fused PyTorch/Triton custom-op chunked forward over `L` decisions (bit-exact `<1e-4` with streaming!)."""
        B, L, A, D = h_opts.shape
        H, dh, M = self.n_heads, self.head_dim, self.epi_bank_size
        dev = h_state.device

        rst = reset.bool()                                                             # [B, L]
        wrote = ~rst                                                                   # [B, L]
        keep_f = wrote.float()                                                         # [B, L]
        cur_rid_seq = init_state.cur_rid[:, None] + rst.long().cumsum(dim=1)           # [B, L]

        # Shift chosen option & trunk state by 1 step to form exact (prev_act, prev_state) pairs
        act_idx = actions.clamp(min=0, max=A - 1)[:, :, None, None].expand(B, L, 1, D)
        chosen_h = torch.gather(h_opts.float(), 2, act_idx).squeeze(2)                 # [B, L, D]
        hs = h_state.float()                                                           # [B, L, D]
        ho = h_opts.float()                                                            # [B, L, A, D]

        pa = torch.cat([init_state.prev_act_h.float()[:, None, :], chosen_h[:, :-1, :]], dim=1) * keep_f[:, :, None]
        ps = torch.cat([init_state.prev_state_h.float()[:, None, :], hs[:, :-1, :]], dim=1) * keep_f[:, :, None]
        fb = prev_fb.float() * keep_f[:, :, None]
        delta_s = (hs - ps) * keep_f[:, :, None]

        self._last_epi_aux = None
        with torch.autocast(dev.type, enabled=False):
            # 1. Single batched projection pass across all [B, L] steps!
            ev_in = torch.cat([pa, delta_s, self.fb_proj(fb)], dim=-1)                 # [B, L, 3D]
            e_all = self.event_norm(hs + self.event_proj(ev_in))                       # [B, L, D]

            k_raw = self.key_proj(torch.cat([self.pair_norm(pa), self.pair_norm(ps)], dim=-1))
            k_all = F.normalize(k_raw.view(B, L, H, dh), dim=-1, eps=1e-6)             # [B, L, H, dh]
            v_all = self.val_proj(e_all).view(B, L, H, dh)                             # [B, L, H, dh]

            w_lin_all = torch.sigmoid(self.lin_write_proj(e_all)) * keep_f[:, :, None] # [B, L, H]
            gamma_all = torch.sigmoid(self.lin_decay_proj(e_all))                      # [B, L, H]
            gamma_eff_all = 1.0 - w_lin_all * (1.0 - gamma_all)                        # [B, L, H]

            # Batched queries: [B, H, L, 1+A, dh]
            q_state = F.normalize(self.q_state_proj(hs).view(B, L, 1, H, dh), dim=-1, eps=1e-6)
            hs_pn = self.pair_norm(hs)[:, :, None, :].expand(B, L, A, D)
            q_opt_in = torch.cat([self.pair_norm(ho), hs_pn], dim=-1)                  # [B, L, A, 2D]
            q_opt = F.normalize(self.q_opt_proj(q_opt_in).view(B, L, A, H, dh), dim=-1, eps=1e-6)
            Q_bhl = torch.cat([q_state, q_opt], dim=2).permute(0, 3, 1, 2, 4)          # [B, H, L, 1+A, dh]

            # 2. System 2: Registered PyTorch/Triton custom op (`a10_spire::gated_delta_scan`) + batched GEMM!
            K_new = k_all.permute(0, 2, 1, 3)                                          # [B, H, L, dh]
            V_new = v_all.permute(0, 2, 1, 3)                                          # [B, H, L, dh]
            W_lin_bhl = w_lin_all.permute(0, 2, 1)                                     # [B, H, L]
            G_lin_bhl = gamma_eff_all.permute(0, 2, 1)                                 # [B, H, L]
            M_all, M_lin = gated_delta_scan(
                init_state.M_lin.float(),
                K_new,
                V_new,
                W_lin_bhl,
                G_lin_bhl,
                keep_f,
                use_custom_op=self.use_custom_ops,
            )
            # Single cuBLAS Tensor-Core batched GEMM: [B, H, L, 1+A, dh] @ [B, H, L, dh, dh]
            y_lin = torch.matmul(Q_bhl, M_all.transpose(-1, -2))                       # [B, H, L, 1+A, dh]

            # 3. System 3: Tiled Flash-style episodic content-overwrite & readout!
            init_k = init_state.epi_k.float()
            init_v = init_state.epi_v.float()
            init_w = init_state.epi_w.float()
            init_haz = init_state.epi_haz.float()
            init_rid = init_state.epi_rid
            init_ptr = init_state.epi_ptr

            if self.enable_episodic:
                assert L <= M, f"chunk_len {L} must be <= epi_bank_size {M}"
                beta, ridge, ow_scale = self._epi_params()
                w_epi_all = torch.sigmoid(self.epi_write_proj(e_all)) * keep_f[:, :, None]  # [B, L, H]
                W_new = w_epi_all.permute(0, 2, 1)                                     # [B, H, L]

                # Track exact ring-buffer slot written at each step t (only when wrote[b, t])
                write_rank = wrote.long().cumsum(dim=1) - 1                            # [B, L]
                slot_of_t = (init_ptr[:, None] + write_rank.clamp(min=0)) % M          # [B, L]
                slots_m = torch.arange(M, device=dev)[None, None, :]                   # [1, 1, M]
                hit_im = (slot_of_t[:, :, None] == slots_m) & wrote[:, :, None]        # [B, L, M]
                init_not_wrapped = hit_im.long().cumsum(dim=1) == 0                    # [B, L, M]

                # 3a. Cumulative overwrite hazard onto init_bank slots from chunk writes u <= t
                init_valid = init_w.sum(dim=1) > 0.0                                   # [B, M]
                same_run_iu = (
                    (init_rid[:, None, :] == cur_rid_seq[:, :, None])
                    & init_valid[:, None, :]
                    & wrote[:, :, None]
                )                                                                      # [B, L, M]
                sim_iu = torch.matmul(K_new, init_k.transpose(-1, -2))                 # [B, H, L, M]
                haz_iu = (
                    ow_scale[None, :, None, None]
                    * W_new[:, :, :, None]
                    * torch.exp((beta[None, :, None, None] * (sim_iu - 1.0)).clamp(min=-30.0, max=0.0))
                    * same_run_iu[:, None, :, :].float()
                )                                                                      # [B, H, L, M]
                haz_init_at_t = (init_haz[:, :, None, :] + haz_iu.cumsum(dim=2)).clamp(max=40.0)

                # 3b. Cumulative overwrite hazard onto chunk write s from later chunk writes u (s < u <= t)
                tril_strict = torch.tril(torch.ones((L, L), dtype=torch.bool, device=dev), diagonal=-1)  # u > s
                same_run_us = (
                    (cur_rid_seq[:, :, None] == cur_rid_seq[:, None, :])
                    & wrote[:, :, None]
                    & wrote[:, None, :]
                    & tril_strict[None, :, :]
                )                                                                      # [B, L, L]
                sim_us = torch.matmul(K_new, K_new.transpose(-1, -2))                  # [B, H, L, L]
                haz_us = (
                    ow_scale[None, :, None, None]
                    * W_new[:, :, :, None]
                    * torch.exp((beta[None, :, None, None] * (sim_us - 1.0)).clamp(min=-30.0, max=0.0))
                    * same_run_us[:, None, :, :].float()
                )                                                                      # [B, H, L, L]
                haz_new_at_t = haz_us.cumsum(dim=2).clamp(max=40.0)                    # [B, H, L, L]

                # 3c. Tiled Flash-style query readout against init_bank (`a10_spire::episodic_bank_readout`)!
                alive_init = (
                    torch.exp(-haz_init_at_t)
                    * init_not_wrapped[:, None, :, :].float()
                    * (init_rid[:, None, None, :] == cur_rid_seq[:, None, :, None]).float()
                    * (init_w[:, :, None, :] > 0.0).float()
                )                                                                      # [B, H, L, M]
                eff_w_init = alive_init * init_w[:, :, None, :]                        # [B, H, L, M]
                W_init_3d, num_init = episodic_bank_readout(
                    Q_bhl,
                    init_k,
                    init_v,
                    eff_w_init,
                    beta,
                    use_custom_op=self.use_custom_ops,
                    skip_zero_ew=True,
                )
                W_init = W_init_3d.unsqueeze(-1)                                       # [B, H, L, 1+A, 1]

                # Small intra-chunk readout (`L <= 48`, tiny tensor!)
                tril_inc = torch.tril(torch.ones((L, L), dtype=torch.bool, device=dev), diagonal=0)      # s <= t
                same_run_ts = (
                    (cur_rid_seq[:, :, None] == cur_rid_seq[:, None, :])
                    & wrote[:, None, :]
                    & tril_inc[None, :, :]
                )                                                                      # [B, L, L]
                alive_new = (
                    torch.exp(-haz_new_at_t)
                    * same_run_ts[:, None, :, :].float()
                    * (W_new[:, :, None, :] > 0.0).float()
                )                                                                      # [B, H, L, L]
                sim_q_new = torch.einsum("bhlqd,bhsd->bhlqs", Q_bhl, K_new)            # [B, H, L, 1+A, L]
                kern_new = (
                    alive_new[:, :, :, None, :]
                    * W_new[:, :, None, None, :]
                    * torch.exp((beta[None, :, None, None, None] * (sim_q_new - 1.0)).clamp(min=-30.0, max=0.0))
                )
                W_new_m = kern_new.sum(dim=-1, keepdim=True)
                num_new = torch.einsum("bhlqs,bhsd->bhlqd", kern_new, V_new)

                W_mass = W_init + W_new_m
                y_epi = (num_init + num_new) / (W_mass + 1e-6)
                alpha_raw = W_mass / (ridge[None, :, None, None, None] + W_mass)
                alpha = self.s3_scale * alpha_raw
                y_mem = alpha * y_epi + (1.0 - alpha) * y_lin
                self._last_alpha_mean = float(alpha.detach().mean().item())

                # Dedicated System 3 auxiliary readout (keeps System 3 pre-aligning smoothly even at s3_scale=0!)
                if torch.is_grad_enabled():
                    y_epi_flat = (alpha_raw * y_epi).permute(0, 2, 3, 1, 4).reshape(B, L, 1 + A, D)
                    y_epi_out = self.out_norm(self.o_proj(y_epi_flat))
                    hs_epi = hs.detach() + torch.tanh(self.gate_state)[None, None, :] * y_epi_out[:, :, 0, :]
                    ho_epi = ho.detach() + torch.tanh(self.gate_opt)[None, None, None, :] * y_epi_out[:, :, 1:, :]
                    self._last_epi_aux = (hs_epi, ho_epi)

                # 3d. Reconstruct exact final ring-buffer state (detached for next chunk / testing!)
                final_epi_k = init_k.clone()
                final_epi_v = init_v.clone()
                final_epi_w = init_w.clone()
                final_epi_haz = haz_init_at_t[:, :, -1, :].clone()
                final_epi_rid = init_rid.clone()
                final_haz_new = haz_new_at_t[:, :, -1, :]                              # [B, H, L]
                hit_f = hit_im.float()                                                 # [B, L, M]
                any_hit = hit_im.any(dim=1)                                            # [B, M]
                sc_k = torch.einsum("blm,bhld->bhmd", hit_f, K_new)
                sc_v = torch.einsum("blm,bhld->bhmd", hit_f, V_new)
                sc_w = torch.einsum("blm,bhl->bhm", hit_f, W_new)
                sc_h = torch.einsum("blm,bhl->bhm", hit_f, final_haz_new)
                sc_r = (hit_im.long() * cur_rid_seq[:, :, None]).sum(dim=1)
                final_epi_k = torch.where(any_hit[:, None, :, None], sc_k, final_epi_k)
                final_epi_v = torch.where(any_hit[:, None, :, None], sc_v, final_epi_v)
                final_epi_w = torch.where(any_hit[:, None, :], sc_w, final_epi_w)
                final_epi_haz = torch.where(any_hit[:, None, :], sc_h, final_epi_haz)
                final_epi_rid = torch.where(any_hit, sc_r, final_epi_rid)
                final_epi_ptr = (init_ptr + wrote.long().sum(dim=1)) % M
            else:
                y_mem = y_lin
                self._last_alpha_mean = 0.0
                final_epi_k, final_epi_v, final_epi_w = init_k, init_v, init_w
                final_epi_haz, final_epi_rid, final_epi_ptr = init_haz, init_rid, init_ptr

            # 4. Single batched output projection across all [B, L, 1+A, D]
            y_flat = y_mem.permute(0, 2, 3, 1, 4).reshape(B, L, 1 + A, D)
            y_out = self.out_norm(self.o_proj(y_flat))
            m_state = y_out[:, :, 0, :]                                                # [B, L, D]
            m_opts = y_out[:, :, 1:, :]                                                # [B, L, A, D]

            h_state_aug = hs + torch.tanh(self.gate_state)[None, None, :] * m_state
            h_opts_aug = ho + torch.tanh(self.gate_opt)[None, None, None, :] * m_opts

        final_state = RunMemoryState(
            M_lin=M_lin,
            epi_k=final_epi_k,
            epi_v=final_epi_v,
            epi_w=final_epi_w,
            epi_haz=final_epi_haz,
            epi_rid=final_epi_rid,
            epi_ptr=final_epi_ptr,
            cur_rid=cur_rid_seq[:, -1],
            prev_act_h=chosen_h[:, -1],
            prev_state_h=hs[:, -1],
        )
        return h_state_aug, h_opts_aug, final_state


class SpireStepOut(NamedTuple):
    logits: torch.Tensor              # [..., A] fp32 (-inf off opt_mask)
    logp: torch.Tensor                # [..., A] fp32
    v_combat: torch.Tensor            # [...] fp32
    v_run: torch.Tensor               # [...] fp32
    value: torch.Tensor               # [...] fp32
    aux_pred: torch.Tensor            # [..., A, AUX_TARGET_DIM] fp32 (per-option next-step transition pred)
    h_state_raw: torch.Tensor         # [..., D] pre-memory trunk state
    h_opts_raw: torch.Tensor          # [..., A, D] pre-memory option embeddings
    aux_epi_pred: torch.Tensor | None = None  # [..., A, AUX_TARGET_DIM] System-3 alignment aux pred (A10 train)
    plan_out: Any | None = None               # Optional A11PlanOut / A12LwmPlanOut / TCRCritiqueOut
    h_state_aug: torch.Tensor | None = None   # [..., D] post-memory trunk state (equals h_state_raw if no run_mem)
    tcr_snapshots: list[Any] | None = None    # Optional per-step TCRStepSnapshot list (`a12_tcr` deep supervision)
    logits_base: torch.Tensor | None = None   # Optional [..., A] fp32 pre-plan_bonus policy logits (-inf off opt_mask)


class SpireE2EModel(nn.Module):
    """Unified Multi-Arm Real Slay the Spire 2 Entity-Transformer.

    Supports `base`, `lv6`, `gdn`, `a10`, `rcot` (Recurrent-Depth / Latent CoT),
    `gdn_rcot`, `a11` (JEPA World Model + Surprise-Gated Fast Dynamics + Latent Imagination),
    `rcot_a11`, `a12` (Grand Unification), `a12_lwm` (Paradigm I: Latent Beam World Model),
    and `a12_tcr` (Paradigm II: Think-Critique-Refine Recurrent Trunk).

    Reuses `spire-mentor`'s exact `E2ENet` token embedding layout, `NumStem`, `PolicyHead`,
    and asymmetric `PRIV`-isolated `ValueModule`. Policy NEVER reads any `PRIV` field!
    """

    def __init__(self, cfg: SpireModelConfig, *, seed: int = 42) -> None:
        super().__init__()
        self.cfg = cfg
        filled = ("content-prior",) if cfg.use_content_prior else ()
        self.layout = _e2e_net.layout(filled)
        L, d = self.layout, cfg.dim

        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(int(seed))
            self._build(cfg, L, d)

        if cfg.use_content_prior:
            tbl = torch.from_numpy(_content_prior.table().copy()).float()
            self.prior.copy_(tbl)

    def _build(self, cfg: SpireModelConfig, L: _e2e_net.Layout, d: int) -> None:
        self.ids = nn.Embedding(L.vocab_rows, d, padding_idx=0)
        live = torch.tensor([1.0 if x else 0.0 for x in L.id_live])
        self.id_gain = nn.Parameter(live[:, None].repeat(1, d))
        self.priv_id_gain = nn.Parameter(torch.ones(len(L.id_cols), d))
        self.pool_gain = nn.Parameter(torch.ones(d))
        self.small = nn.Embedding(L.small_rows, d, padding_idx=0)
        self.sec = nn.Embedding(L.n_section, d)
        self.num = _e2e_net.NumStem(L.stem_in, cfg.num_hidden, d, L.zero_stem_cols)

        trunk_ffn = cfg.effective_trunk_ffn

        # System 1: Intra-Decision Entity Transformer Trunk (Static, Recurrent-CoT, OR TCR)
        if cfg.use_rcot:
            from .recurrent_cot import RecurrentDepthConfig, RecurrentDepthEntityTrunk

            n_core = max(1, cfg.n_entity_layers - 2)
            rcot_cfg = RecurrentDepthConfig(
                dim=d,
                n_heads=cfg.n_heads,
                ffn=trunk_ffn,
                qk_norm=cfg.qk_norm,
                attn_gate=cfg.attn_gate,
                n_core=n_core,
                k_think=cfg.rcot_k_think,
                train_steps_choices=cfg.rcot_train_choices,
                train_steps_probs=cfg.rcot_train_probs,
                eval_steps=cfg.rcot_eval_steps,
                bptt_steps=cfg.rcot_bptt_steps,
            )
            self.rcot_trunk: Any | None = RecurrentDepthEntityTrunk(rcot_cfg)
            self.tcr_trunk: Any | None = None
            self.blocks = nn.ModuleList()
            self.norm: nn.Module = nn.Identity()
        elif cfg.use_tcr:
            from .a12_tcr import TCRConfig, ThinkCritiqueRefineTrunk

            tcr_cfg = TCRConfig(
                dim=d,
                n_heads=cfg.n_heads,
                ffn=trunk_ffn,
                qk_norm=cfg.qk_norm,
                attn_gate=cfg.attn_gate,
                n_core=2,
                k_think=cfg.tcr_k_think,
                eval_steps=cfg.tcr_eval_steps,
                bptt_steps=cfg.tcr_bptt_steps,
            )
            self.rcot_trunk = None
            self.tcr_trunk = ThinkCritiqueRefineTrunk(tcr_cfg)
            self.blocks = nn.ModuleList()
            self.norm = nn.Identity()
        else:
            self.rcot_trunk = None
            self.tcr_trunk = None
            self.blocks = nn.ModuleList(
                GatedEntityBlock(
                    d, cfg.n_heads, trunk_ffn, qk_norm=cfg.qk_norm, attn_gate=cfg.attn_gate
                )
                for _ in range(cfg.n_entity_layers)
            )
            self.norm = nn.RMSNorm(d)

        # System 2 + System 3: Cross-Decision Tri-Memory Run Layer (`gdn`, `a10`, `gdn_rcot`, `a12`)
        self.run_mem: TriMemoryRunLayer | None = (
            TriMemoryRunLayer(
                d,
                cfg.n_heads,
                epi_bank_size=cfg.epi_bank_size,
                enable_episodic=cfg.enable_episodic,
                use_custom_ops=cfg.use_custom_ops,
            )
            if cfg.has_memory
            else None
        )

        # A11 / A12: Action-Conditioned Entity World Model + Surprise-Gated Fast Dynamics + Latent Imagination
        if cfg.use_world_model:
            from .a11_world_model import EntityWorldModelPlanner

            self.wm_planner: Any | None = EntityWorldModelPlanner(
                dim=d,
                head_hidden=cfg.head_hidden,
                key_dim=cfg.wm_key_dim,
                fast_dim=cfg.wm_fast_dim,
                kv_slots=cfg.wm_kv_slots,
                imag_steps=cfg.effective_wm_imag_steps,
            )
        else:
            self.wm_planner = None

        # A12 Paradigm I: Latent Beam World Model (`a12_lwm`)
        if cfg.use_lwm_search:
            from .a12_lwm_search import LatentBeamWorldModel

            self.lwm_planner: Any | None = LatentBeamWorldModel(
                dim=d,
                head_hidden=cfg.lwm_head_hidden,
                beam_width=cfg.lwm_beam_width,
                branch_top_m=cfg.lwm_branch_top_m,
                eval_steps=cfg.lwm_eval_steps,
            )
        else:
            self.lwm_planner = None

        # Policy heads (exact spire-mentor combat + OOC split!)
        self.kind = nn.Embedding(L.n_kind, d)
        self.head_combat = _e2e_net.PolicyHead(d, cfg.head_hidden)
        self.head_ooc = _e2e_net.PolicyHead(d, cfg.head_hidden)

        # Symmetric auxiliary transition predictor (identical across ALL arms!)
        self.aux_opt = nn.Linear(d, cfg.head_hidden)
        self.aux_state = nn.Linear(d, cfg.head_hidden, bias=False)
        self.aux_out = nn.Linear(cfg.head_hidden, AUX_TARGET_DIM)

        # Asymmetric ValueModule (exact spire-mentor PRIV block + V_combat / V_run)
        val_cfg = _e2e_net.NetConfig(
            dim=d,
            n_layers=cfg.n_entity_layers,
            n_heads=cfg.n_heads,
            ffn=cfg.ffn,
            num_hidden=cfg.num_hidden,
            head_hidden=cfg.head_hidden,
            value_layers=cfg.value_layers,
        )
        self.value = _e2e_net.ValueModule(val_cfg)

        self.register_buffer("prior", torch.zeros(L.vocab_rows, L.n_prior))
        self.register_buffer("id_cols", torch.tensor(L.id_cols), persistent=False)
        self.register_buffer("small_cols", torch.tensor(L.small_cols), persistent=False)
        self.register_buffer("small_absent", torch.tensor(L.small_absent), persistent=False)
        self.register_buffer("small_off", torch.tensor(L.small_offsets), persistent=False)

        with torch.no_grad():
            for emb in (self.ids, self.sec, self.kind, self.small):
                nn.init.normal_(emb.weight, 0.0, cfg.emb_std)
            self.ids.weight[0] = 0.0
            self.small.weight[0] = 0.0
            for off, size, absent, ok in zip(
                L.small_offsets, L.small_sizes, L.small_absent, L.small_live, strict=True
            ):
                if not ok:
                    self.small.weight[off : off + size] = 0.0
                self.small.weight[off + absent] = 0.0
            self.sec.weight[list(L.reserved_sections)] = 0.0
            dead_kinds = sorted(set(range(L.n_kind)) - set(L.live_kinds))
            self.kind.weight[dead_kinds] = 0.0
            self.ids.weight[list(_e2e_net.zero_id_rows(L.filled))] = 0.0

    def set_s3_scale(self, scale: float) -> None:
        if self.run_mem is not None:
            self.run_mem.set_s3_scale(scale)

    def set_eval_steps(self, n_steps: int) -> None:
        if self.rcot_trunk is not None:
            self.rcot_trunk.set_eval_steps(int(n_steps))
        if self.lwm_planner is not None:
            self.lwm_planner.set_eval_steps(int(n_steps))
        if self.tcr_trunk is not None:
            self.tcr_trunk.set_eval_steps(int(n_steps))

    def set_fast_scale(self, scale: float) -> None:
        if self.wm_planner is not None:
            self.wm_planner.set_fast_scale(float(scale))

    def set_plan_scale(self, mult: float) -> None:
        if self.wm_planner is not None:
            self.wm_planner.set_plan_scale(float(mult))
        if self.lwm_planner is not None:
            self.lwm_planner.set_plan_scale(float(mult))
        if self.tcr_trunk is not None:
            self.tcr_trunk.set_plan_scale(float(mult))

    def set_plan_override(self, value: float | None) -> None:
        if self.wm_planner is not None:
            self.wm_planner.set_plan_override(value)
        if self.lwm_planner is not None:
            self.lwm_planner.set_plan_override(value)
        if self.tcr_trunk is not None:
            self.tcr_trunk.set_plan_override(value)

    def init_memory(self, batch_size: int, device: torch.device | str) -> RunMemoryState | None:
        if self.run_mem is None:
            return None
        return self.run_mem.init_state(batch_size, device)

    def init_fast_dyn(self, batch_size: int, device: torch.device | str) -> Any | None:
        if self.wm_planner is None:
            return None
        return self.wm_planner.init_memory(batch_size, device)

    def record_step_fast_dyn(
        self,
        fast_state: Any | None,
        cur_phys: torch.Tensor,
        out: SpireStepOut,
        actions: torch.Tensor,
        *,
        inplace: bool = True,
    ) -> Any | None:
        if fast_state is None or self.wm_planner is None or out.plan_out is None:
            return fast_state
        h_use = out.h_state_aug if out.h_state_aug is not None else out.h_state_raw
        return self.wm_planner.record_action(
            fast_state, cur_phys, h_use, out.plan_out, actions, inplace=inplace
        )

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def param_breakdown(self) -> dict[str, int]:
        def _n(m: Any) -> int:
            return 0 if m is None else sum(p.numel() for p in m.parameters())

        stems = _n(self.sec) + _n(self.small) + _n(self.num) + (
            self.id_gain.numel() + self.priv_id_gain.numel() + self.pool_gain.numel()
        )
        if self.rcot_trunk is not None:
            trunk = _n(self.rcot_trunk)
        elif self.tcr_trunk is not None:
            trunk = _n(self.tcr_trunk)
        else:
            trunk = _n(self.blocks) + _n(self.norm)
        mem = _n(self.run_mem)
        wm = _n(self.wm_planner)
        lwm = _n(self.lwm_planner)
        heads = _n(self.kind) + _n(self.head_combat) + _n(self.head_ooc)
        aux = _n(self.aux_opt) + _n(self.aux_state) + _n(self.aux_out)
        val = _n(self.value)
        out = {
            "id_table": _n(self.ids),
            "stems": stems,
            "entity_trunk": trunk,
            "run_memory": mem,
            "policy_heads": heads,
            "aux_head": aux,
            "value_module": val,
            "total": self.num_parameters(),
        }
        if wm > 0:
            out["world_model"] = wm
        if lwm > 0:
            out["lwm_planner"] = lwm
        return out

    def _lookups(
        self, cat: torch.Tensor, sec: torch.Tensor, priv: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        gain = self.priv_id_gain if priv else self.id_gain
        x = self.sec(sec)
        for k, col in enumerate(self.layout.id_cols):
            x = x + self.ids(cat[:, col]) * gain[k]
        v = cat[:, self.small_cols]
        idx = torch.where(v == self.small_absent, 0, v + self.small_off)
        x = x + _e2e_net.small_bag(idx, self.small.weight)
        return x, self.prior[cat[:, self.layout.main_col]]

    def embed(
        self,
        cat: torch.Tensor,
        cont: torch.Tensor,
        sec: torch.Tensor,
        pool_t: torch.Tensor,
        pool_ok: torch.Tensor,
        pool_cnt: torch.Tensor,
        *,
        priv: bool = False,
    ) -> torch.Tensor:
        b, t, n_cat = cat.shape
        d = self.cfg.dim
        with torch.autocast(cat.device.type, enabled=False):
            x, prior = self._lookups(cat.reshape(b * t, n_cat), sec.reshape(b * t), priv)
            x, prior = x.view(b, t, d), prior.view(b, t, -1)
            if pool_cnt.shape[1]:
                cnt = pool_cnt.float()
                w = cnt.sum(-1, keepdim=True).clamp(min=1.0)
                pe = torch.matmul(cnt, self.ids.weight) / w
                pp = torch.matmul(cnt, self.prior) / w
                at = torch.arange(t, device=cat.device)
                hot = ((at[None, :, None] == pool_t[:, None, :]) & pool_ok[:, None, :]).float()
                x = x + torch.matmul(hot, pe * self.pool_gain)
                prior = prior + torch.matmul(hot, pp)
        return x + self.num(torch.cat([cont, prior], -1))

    def _policy_head_logits(
        self,
        h_state: torch.Tensor,    # [..., D]
        h_opts: torch.Tensor,     # [..., A, D]
        e_kind: torch.Tensor,     # [..., A, D]
        opt_mask: torch.Tensor,   # [..., A] bool
        is_combat: torch.Tensor,  # [...] bool
        *,
        mask_invalid: bool = True,
    ) -> torch.Tensor:
        """Compute base policy logits `[..., A]` via `head_combat` / `head_ooc`."""
        lead = h_state.shape[:-1]
        A = h_opts.shape[-2]
        D = h_state.shape[-1]
        hs_2d = h_state.reshape(-1, D)
        ho_3d = h_opts.reshape(-1, A, D)
        ek_3d = e_kind.reshape(-1, A, D)
        cm_1d = is_combat.reshape(-1).bool()
        w_dtype = self.head_combat.opt.weight.dtype
        hs_c = hs_2d.to(dtype=w_dtype)
        ho_c = ho_3d.to(dtype=w_dtype)
        ek_c = ek_3d.to(dtype=w_dtype)
        zc = self.head_combat(ho_c, hs_c, ek_c)
        zo = self.head_ooc(ho_c, hs_c, ek_c)
        logits = torch.where(cm_1d[:, None], zc, zo).reshape(*lead, A).float()
        if mask_invalid:
            logits = logits.masked_fill(~opt_mask.bool(), float("-inf"))
        return logits

    def _entity_trunk(
        self,
        b: _e2e_net.TokenBatch,
        *,
        n_steps: int | None = None,
        bptt_steps: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run System 1 Entity-Transformer over honest tokens only (ZERO PRIV access!).

        Returns `(x_res [N, T, D], h_state [N, D], h_opts [N, A, D])`.
        """
        x = self.embed(b.cat, b.cont, b.sec, b.pool_t, b.pool_ok, b.pool_cnt)
        keep = (~b.pad)[:, None, None, :]
        if self.rcot_trunk is not None:
            return self.rcot_trunk.forward_dense(
                x, keep, b.cls_pos, n_steps=n_steps, bptt_steps=bptt_steps
            )
        if self.tcr_trunk is not None:
            e_kind = self.kind(b.cls_kind)
            x_res, h_state, h_opts, _ = self.tcr_trunk.forward_dense(
                x,
                keep,
                b.cls_pos,
                e_kind,
                b.opt_mask,
                b.is_combat,
                n_steps=n_steps,
                bptt_steps=bptt_steps,
                policy_head_fn=self._policy_head_logits,
                return_all_steps=False,
            )
            return x_res, h_state, h_opts
        for blk in self.blocks:
            x = blk(x, keep)
        h = self.norm(x)
        h_state = h[:, 0]
        h_opts = torch.gather(h, 1, b.cls_pos[..., None].expand(-1, -1, h.shape[-1]))
        return x, h_state, h_opts

    def _entity_trunk_with_tcr(
        self,
        b: _e2e_net.TokenBatch,
        *,
        n_steps: int | None = None,
        bptt_steps: int | None = None,
        return_all_steps: bool = False,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        Any | None,
        list[Any] | None,
        torch.Tensor | None,
    ]:
        if self.tcr_trunk is not None:
            x = self.embed(b.cat, b.cont, b.sec, b.pool_t, b.pool_ok, b.pool_cnt)
            keep = (~b.pad)[:, None, None, :]
            e_kind = self.kind(b.cls_kind)
            res = self.tcr_trunk.forward_dense(
                x,
                keep,
                b.cls_pos,
                e_kind,
                b.opt_mask,
                b.is_combat,
                n_steps=n_steps,
                bptt_steps=bptt_steps,
                policy_head_fn=self._policy_head_logits,
                return_all_steps=return_all_steps,
            )
            if return_all_steps:
                x_res, h_state, h_opts, crit_out, snapshots = res
            else:
                x_res, h_state, h_opts, crit_out = res
                snapshots = None
            return x_res, h_state, h_opts, crit_out, snapshots, e_kind
        x_res, h_state, h_opts = self._entity_trunk(b, n_steps=n_steps, bptt_steps=bptt_steps)
        return x_res, h_state, h_opts, None, None, None

    def _heads_and_value(
        self,
        b: _e2e_net.TokenBatch,
        x_res: torch.Tensor,
        h_state_raw: torch.Tensor,
        h_opts_raw: torch.Tensor,
        h_state_aug: torch.Tensor,
        h_opts_aug: torch.Tensor,
        *,
        compute_value: bool = True,
        epi_aux_pair: tuple[torch.Tensor, torch.Tensor] | None = None,
        fast_dyn_state: Any | None = None,
        fast_scale: float | None = None,
        surprise: torch.Tensor | None = None,
        n_steps: int | None = None,
        tcr_crit_out: Any | None = None,
        tcr_snapshots: list[Any] | None = None,
        e_kind_precomputed: torch.Tensor | None = None,
    ) -> SpireStepOut:
        e_kind = e_kind_precomputed if e_kind_precomputed is not None else self.kind(b.cls_kind)
        zc = self.head_combat(h_opts_aug.to(e_kind.dtype), h_state_aug.to(e_kind.dtype), e_kind)
        zo = self.head_ooc(h_opts_aug.to(e_kind.dtype), h_state_aug.to(e_kind.dtype), e_kind)
        logits_base_raw = torch.where(b.is_combat[:, None], zc, zo)
        logits_base = logits_base_raw.float().masked_fill(~b.opt_mask, float("-inf"))
        logits = logits_base_raw

        plan_out: Any | None = None
        if self.wm_planner is not None:
            plan_out = self.wm_planner(
                h_state_aug,
                h_opts_aug,
                e_kind,
                b.opt_mask,
                b.is_combat,
                fast_dyn_state,
                fast_scale=fast_scale,
                surprise=surprise,
                detach_plan_inputs=True,
            )
            logits = logits_base_raw.float() + plan_out.plan_bonus.float()
        elif self.lwm_planner is not None:
            plan_out = self.lwm_planner(
                h_state_aug,
                h_opts_aug,
                e_kind,
                b.opt_mask,
                b.is_combat,
                prior_logits=logits_base.detach(),
                search_steps=n_steps,
                detach_plan_inputs=True,
            )
            logits = logits_base_raw.float() + plan_out.plan_bonus.float()
        elif tcr_crit_out is not None:
            plan_out = tcr_crit_out
            logits = logits_base_raw.float() + tcr_crit_out.plan_bonus.float()

        logits = logits.masked_fill(~b.opt_mask, float("-inf"))
        logp = torch.log_softmax(logits.float(), dim=-1)

        # Symmetric auxiliary transition prediction head (all arms!)
        with torch.autocast(logits.device.type, enabled=False):
            aux_h = F.silu(
                self.aux_opt(h_opts_aug.float()) + self.aux_state(h_state_aug.float())[:, None, :]
            )
            aux_pred = self.aux_out(aux_h)
            aux_epi_pred: torch.Tensor | None = None
            if epi_aux_pair is not None:
                hs_e, ho_e = epi_aux_pair
                aux_eh = F.silu(self.aux_opt(ho_e.float()) + self.aux_state(hs_e.float())[:, None, :])
                aux_epi_pred = self.aux_out(aux_eh)

        if compute_value:
            # Inject memory delta cleanly into token 0 (RUNCTX) of residual stream for ValueModule!
            mem_delta = (h_state_aug.float() - h_state_raw.float()).to(x_res.dtype)
            x_val = x_res.clone()
            x_val[:, 0] = x_val[:, 0] + mem_delta
            e_priv = self.embed(
                b.pcat, b.pcont, b.psec, b.ppool_t, b.ppool_ok, b.ppool_cnt, priv=True
            )
            v_combat, v_run = self.value(x_val, b.pad, e_priv, b.ppad)
            value = torch.where(b.is_combat, v_combat, v_run)
        else:
            zeros = torch.zeros(logits.shape[0], dtype=torch.float32, device=logits.device)
            v_combat = v_run = value = zeros

        return SpireStepOut(
            logits=logits.float(),
            logp=logp,
            v_combat=v_combat.float(),
            v_run=v_run.float(),
            value=value.float(),
            aux_pred=aux_pred.float(),
            h_state_raw=h_state_raw.float(),
            h_opts_raw=h_opts_raw.float(),
            aux_epi_pred=aux_epi_pred.float() if aux_epi_pred is not None else None,
            plan_out=plan_out,
            h_state_aug=h_state_aug.float(),
            tcr_snapshots=tcr_snapshots,
            logits_base=logits_base,
        )

    def forward_step(
        self,
        b: _e2e_net.TokenBatch,
        prev_fb: torch.Tensor | None = None,
        reset: torch.Tensor | None = None,
        state: RunMemoryState | None = None,
        *,
        compute_value: bool = True,
        inplace: bool = False,
        n_steps: int | None = None,
        fast_dyn_state: Any | None = None,
        fast_scale: float | None = None,
        update_fast_dyn: bool = False,
        reset_fast_dyn: bool = True,
        obs_phys: torch.Tensor | None = None,
        surprise: torch.Tensor | None = None,
        return_all_steps: bool = False,
    ) -> tuple[SpireStepOut, RunMemoryState | None]:
        """Single-step streaming forward pass over `B` parallel runs."""
        x_res, h_state, h_opts, tcr_crit_out, tcr_snapshots, e_kind_pre = (
            self._entity_trunk_with_tcr(
                b, n_steps=n_steps, return_all_steps=return_all_steps
            )
        )
        if self.run_mem is not None:
            B = h_state.shape[0]
            if state is None:
                state = self.run_mem.init_state(B, h_state.device)
            if prev_fb is None:
                prev_fb = torch.zeros((B, FEEDBACK_DIM), dtype=torch.float32, device=h_state.device)
            if reset is None:
                reset = torch.zeros((B,), dtype=torch.bool, device=h_state.device)
            h_state_aug, h_opts_aug, new_state = self.run_mem.forward_step(
                h_state, h_opts, prev_fb, reset, state, inplace=inplace
            )
        else:
            h_state_aug, h_opts_aug, new_state = h_state, h_opts, None

        if self.wm_planner is not None and fast_dyn_state is not None and update_fast_dyn:
            if obs_phys is None:
                from .phys_obs import extract_phys_dense

                obs_phys = extract_phys_dense(b)
            fast_dyn_state, surprise = self.wm_planner.update_fast_memory(
                fast_dyn_state,
                obs_phys,
                h_state_aug,
                reset,
                reset_memory=reset_fast_dyn,
                inplace=inplace,
            )

        out = self._heads_and_value(
            b,
            x_res,
            h_state,
            h_opts,
            h_state_aug,
            h_opts_aug,
            compute_value=compute_value,
            fast_dyn_state=fast_dyn_state,
            fast_scale=fast_scale,
            surprise=surprise,
            n_steps=n_steps,
            tcr_crit_out=tcr_crit_out,
            tcr_snapshots=tcr_snapshots,
            e_kind_precomputed=e_kind_pre,
        )
        return out, new_state

    @staticmethod
    def record_step_action(
        state: RunMemoryState | None,
        out: SpireStepOut,
        actions: torch.Tensor,
    ) -> RunMemoryState | None:
        """Store chosen option trunk embedding into `state.prev_act_h` after sampling `actions`."""
        if state is None:
            return None
        B, A, D = out.h_opts_raw.shape
        idx = actions.clamp(min=0, max=A - 1)[:, None, None].expand(B, 1, D)
        chosen = torch.gather(out.h_opts_raw.detach(), 1, idx).squeeze(1)
        return RunMemoryState(
            M_lin=state.M_lin,
            epi_k=state.epi_k,
            epi_v=state.epi_v,
            epi_w=state.epi_w,
            epi_haz=state.epi_haz,
            epi_rid=state.epi_rid,
            epi_ptr=state.epi_ptr,
            cur_rid=state.cur_rid,
            prev_act_h=chosen,
            prev_state_h=state.prev_state_h,
        )

    def forward_chunk(
        self,
        b_flat: _e2e_net.TokenBatch,
        B: int,
        L: int,
        actions: torch.Tensor,      # [B, L] int64
        prev_fb: torch.Tensor,      # [B, L, FEEDBACK_DIM]
        reset: torch.Tensor,        # [B, L] bool
        init_state: RunMemoryState | None,
        *,
        time_major: bool = False,
        n_steps: int | None = None,
        bptt_steps: int | None = None,
        return_all_steps: bool = False,
    ) -> tuple[SpireStepOut, RunMemoryState | None]:
        """Batched chunked PPO forward pass over `B` environments × `L` sequential decisions.

        When `time_major=False` (default), `b_flat` rows are laid out as `(env_i * L + t)`.
        When `time_major=True`, `b_flat` rows are laid out as `(t * B + env_i)` (zero-reindexing
        direct concatenation of per-step worker-packed row batches!), and `SpireStepOut` tensors
        are returned in matching `(t * B + env_i)` order.
        """
        x_res, h_state_flat, h_opts_flat, tcr_crit_out, tcr_snapshots, e_kind_pre = (
            self._entity_trunk_with_tcr(
                b_flat,
                n_steps=n_steps,
                bptt_steps=bptt_steps,
                return_all_steps=return_all_steps,
            )
        )
        A, D = h_opts_flat.shape[1], h_opts_flat.shape[2]
        epi_aux_pair: tuple[torch.Tensor, torch.Tensor] | None = None
        if self.run_mem is not None:
            assert init_state is not None
            if time_major:
                h_state_seq = h_state_flat.view(L, B, D).transpose(0, 1).contiguous()
                h_opts_seq = h_opts_flat.view(L, B, A, D).transpose(0, 1).contiguous()
            else:
                h_state_seq = h_state_flat.view(B, L, D)
                h_opts_seq = h_opts_flat.view(B, L, A, D)
            hs_aug_seq, ho_aug_seq, final_state = self.run_mem.forward_chunk(
                h_state_seq, h_opts_seq, actions, prev_fb, reset, init_state
            )
            if time_major:
                h_state_aug = hs_aug_seq.transpose(0, 1).reshape(L * B, D)
                h_opts_aug = ho_aug_seq.transpose(0, 1).reshape(L * B, A, D)
            else:
                h_state_aug = hs_aug_seq.reshape(B * L, D)
                h_opts_aug = ho_aug_seq.reshape(B * L, A, D)
            if self.run_mem._last_epi_aux is not None:
                hs_e, ho_e = self.run_mem._last_epi_aux
                if time_major:
                    epi_aux_pair = (
                        hs_e.transpose(0, 1).reshape(L * B, D),
                        ho_e.transpose(0, 1).reshape(L * B, A, D),
                    )
                else:
                    epi_aux_pair = (hs_e.reshape(B * L, D), ho_e.reshape(B * L, A, D))
        else:
            h_state_aug, h_opts_aug, final_state = h_state_flat, h_opts_flat, None

        out = self._heads_and_value(
            b_flat,
            x_res,
            h_state_flat,
            h_opts_flat,
            h_state_aug,
            h_opts_aug,
            compute_value=True,
            epi_aux_pair=epi_aux_pair,
            n_steps=n_steps,
            tcr_crit_out=tcr_crit_out,
            tcr_snapshots=tcr_snapshots,
            e_kind_precomputed=e_kind_pre,
        )
        return out, final_state

    def param_groups_split(self, lr_trunk: float, lr_value: float, wd: float = 0.01) -> list[dict[str, Any]]:
        val_ids = {id(p) for p in self.value.parameters()}
        trunk_decay, trunk_nodecay, val_decay, val_nodecay = [], [], [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            is_val = id(p) in val_ids
            no_decay = (
                p.ndim < 2
                or "norm" in name
                or "bias" in name
                or "ids" in name
                or "small" in name
                or "sec" in name
                or "kind" in name
                or "gain" in name
                or "epi_" in name
                or "gate_" in name
            )
            if is_val:
                (val_nodecay if no_decay else val_decay).append(p)
            else:
                (trunk_nodecay if no_decay else trunk_decay).append(p)
        return [
            {"params": trunk_decay, "lr": lr_trunk, "base_lr": lr_trunk, "weight_decay": wd},
            {"params": trunk_nodecay, "lr": lr_trunk, "base_lr": lr_trunk, "weight_decay": 0.0},
            {"params": val_decay, "lr": lr_value, "base_lr": lr_value, "weight_decay": wd},
            {"params": val_nodecay, "lr": lr_value, "base_lr": lr_value, "weight_decay": 0.0},
        ]


def build_spire_model(arch: str, *, seed: int = 42, **overrides: Any) -> SpireE2EModel:
    cfg = SpireModelConfig(arch=arch.lower(), **overrides)
    return SpireE2EModel(cfg, seed=seed)
