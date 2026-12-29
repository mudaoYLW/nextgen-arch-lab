"""Unified Sequence Language Model Wrapper & Helpers for Phase 8 Track A Flagships.

Wraps all 5 pre-registered Phase 8 Flagship architectures into a single drop-in
`FlagshipSequenceLM` matching the exact API, initialization (`N(0, 0.02)` + `1/sqrt(2L)`
residual scaling), alternating `["swa", arch]` schedule, `O(1)` streaming semantics,
exact live state float accounting, and zero-auxiliary-loss contract of `TrackASequenceLM`
and `Stage2SGFastSlowLM`:

  1. `df_sdn_v2`             : `DFSDNv2Layer(use_oab_metamem=False)`
  2. `df_sdn_v2_oab`         : `DFSDNv2Layer(use_oab_metamem=True)` (Stage A1 / Iso-State `<= 1,600`)
  3. `bayes_delta_sr_v2`     : `BayesDeltaSRv2Layer`
  4. `bayes_delta_sr_v2_atcd`: `BayesDeltaSRv2Layer` + final-layer `ATCDLogitHead` (Lock L6)
  5. `sbrm_pebf_cste`        : `SBRMPEBFCSTELayer` (`IT-SBRM v2` + `PEBF-MultiScale v2` + `AP-CSTE v2`)

Supports `use_rb_cusum: bool = False` (default `False` for Stage A1; `True` for Stage A2 `1D-ARC`
per Theorem 2 Asymmetric Refractory-Budget CUSUM) threaded cleanly to flagship layers.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch
import torch.nn as nn

from ruleshift.phase8.track_a.flagships.bayes_delta_sr_v2 import (
    ATCDHeadState,
    ATCDLogitHead,
    BayesDeltaSRv2Layer,
    BayesDeltaSRv2State,
    clone_bayes_delta_state,
    count_bayes_delta_live_state_floats,
)
from ruleshift.phase8.track_a.flagships.context_rope_gdn import (
    ContextRoPEGDNLayer,
    ContextRoPEGDNState,
    clone_context_rope_gdn_state,
    count_context_rope_gdn_live_state_floats,
)
from ruleshift.phase8.track_a.flagships.df_sdn_v2 import (
    DFSDNv2Layer,
    DFSDNv2State,
    clone_df_sdn_state,
    count_df_sdn_live_state_floats,
)
from ruleshift.phase8.track_a.flagships.minimal_fw_moe import (
    CleanGDNLayer,
    MinimalFastWeightMoELayer,
    MinimalFWMoEState,
    clone_minimal_fw_moe_state,
    count_minimal_fw_moe_live_state_floats,
)
from ruleshift.phase8.track_a.flagships.minimal_kalman_delta import (
    MinimalKalmanDeltaLayer,
    MinimalKalmanDeltaState,
    clone_minimal_kalman_state,
    count_minimal_kalman_live_state_floats,
)
from ruleshift.phase8.track_a.flagships.sbrm_pebf_cste import (
    SBRMPEBFCSTELayer,
    SBRMPEBFCSTEState,
    clone_sbrm_cste_state,
    count_sbrm_cste_live_state_floats,
)
from ruleshift.phase8.track_a.models import (
    TrackAModelConfig,
    clip_track_a_gradients,
    split_track_a_weight_decay_params,
)
from ruleshift.phase8.track_a.stage2.models import (
    Stage2ModelConfig,
    clone_stage2_state_tree,
    count_stage2_live_state_floats,
)
from ruleshift.stream.models import GatedCausalAttention, SwiGLU


FLAGSHIP_ARCHS: tuple[str, ...] = (
    "df_sdn_v2",
    "df_sdn_v2_oab",
    "bayes_delta_sr_v2",
    "bayes_delta_sr_v2_atcd",
    "sbrm_pebf_cste",
    "kalman_delta_minimal",
    "kalman_delta_huber",
    "kalman_delta_flush",
    "gdn_clean",
    "gdn_fw_moe",
    "kalman_fw_moe",
    "gdn_s45_conv",
    "gdn_ctx_add",
    "cr_gdn_wide",
    "cr_gdn_pure",
)


@dataclass(frozen=True)
class FlagshipModelConfig:
    """Unified model configuration for all 5 Phase 8 Track A Flagship architectures."""

    vocab_size: int = 64
    d_model: int = 64
    n_layers: int = 4
    n_heads: int = 4
    ffn_mult: float = 2.667
    window_size: int = 12
    chunk_size: int = 8
    epi_bank_size: int = 32
    epi_write_thresh: float = 0.05
    rope_theta: float = 10000.0
    short_conv_k: int = 4
    tie_embeddings: bool = True
    iso_state: bool = False
    use_rb_cusum: bool = False
    p_tight: float = 0.35
    noise_std: float = 0.05
    m_lo_frac: float = 0.25

    @property
    def head_dim(self) -> int:
        assert self.d_model % self.n_heads == 0, f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
        return self.d_model // self.n_heads

    @property
    def effective_epi_bank_size(self) -> int:
        if self.iso_state:
            return max(4, self.head_dim // 2)
        return int(self.epi_bank_size)

    def to_track_a_config(self) -> TrackAModelConfig:
        return TrackAModelConfig(
            vocab_size=self.vocab_size,
            d_model=self.d_model,
            n_layers=self.n_layers,
            n_heads=self.n_heads,
            ffn_mult=self.ffn_mult,
            window_size=self.window_size,
            chunk_size=self.chunk_size,
            epi_bank_size=self.epi_bank_size,
            epi_write_thresh=self.epi_write_thresh,
            rope_theta=self.rope_theta,
            short_conv_k=self.short_conv_k,
            tie_embeddings=self.tie_embeddings,
            iso_state=self.iso_state,
            p_tight=self.p_tight,
            noise_std=self.noise_std,
            m_lo_frac=self.m_lo_frac,
        )

    def to_stage2_config(self) -> Stage2ModelConfig:
        return Stage2ModelConfig(
            vocab_size=self.vocab_size,
            d_model=self.d_model,
            n_layers=self.n_layers,
            n_heads=self.n_heads,
            ffn_mult=self.ffn_mult,
            window_size=self.window_size,
            chunk_size=self.chunk_size,
            epi_bank_size=self.epi_bank_size,
            epi_write_thresh=self.epi_write_thresh,
            rope_theta=self.rope_theta,
            short_conv_k=self.short_conv_k,
            tie_embeddings=self.tie_embeddings,
            iso_state=self.iso_state,
            p_tight=self.p_tight,
            noise_std=self.noise_std,
            m_lo_frac=self.m_lo_frac,
        )


# ---------------------------------------------------------------------------
# Recursive State Cloning & Exact Live Float Counter
# ---------------------------------------------------------------------------

def clone_flagship_state_tree(obj: Any) -> Any:
    """Deep-clone any Flagship, Stage A1, or Stage A2 streaming state tree without mutating originals."""
    if isinstance(obj, ContextRoPEGDNState):
        return clone_context_rope_gdn_state(obj)
    if isinstance(obj, DFSDNv2State):
        return clone_df_sdn_state(obj)
    if isinstance(obj, (BayesDeltaSRv2State, ATCDHeadState)):
        return clone_bayes_delta_state(obj)
    if isinstance(obj, MinimalFWMoEState):
        return clone_minimal_fw_moe_state(obj)
    if isinstance(obj, MinimalKalmanDeltaState):
        return clone_minimal_kalman_state(obj)
    if isinstance(obj, SBRMPEBFCSTEState):
        return clone_sbrm_cste_state(obj)
    if isinstance(obj, tuple):
        return tuple(clone_flagship_state_tree(x) for x in obj)
    if isinstance(obj, list):
        return [clone_flagship_state_tree(x) for x in obj]
    if isinstance(obj, dict):
        return {k: clone_flagship_state_tree(v) for k, v in obj.items()}
    return clone_stage2_state_tree(obj)


def count_flagship_live_state_floats(obj: Any) -> int:
    """Count exact total floating-point elements currently stored in a live Flagship/Track A state tree."""
    if isinstance(obj, ContextRoPEGDNState):
        return count_context_rope_gdn_live_state_floats(obj)
    if isinstance(obj, DFSDNv2State):
        return count_df_sdn_live_state_floats(obj)
    if isinstance(obj, (BayesDeltaSRv2State, ATCDHeadState)):
        return count_bayes_delta_live_state_floats(obj)
    if isinstance(obj, MinimalFWMoEState):
        return count_minimal_fw_moe_live_state_floats(obj)
    if isinstance(obj, MinimalKalmanDeltaState):
        return count_minimal_kalman_live_state_floats(obj)
    if isinstance(obj, SBRMPEBFCSTEState):
        return count_sbrm_cste_live_state_floats(obj)
    if isinstance(obj, (tuple, list)):
        return sum(count_flagship_live_state_floats(x) for x in obj)
    if isinstance(obj, dict):
        return sum(count_flagship_live_state_floats(v) for v in obj.values())
    return count_stage2_live_state_floats(obj)


# ---------------------------------------------------------------------------
# Flagship Blocks (Standard Alternating & Final-Layer ATCD-Head Block)
# ---------------------------------------------------------------------------

class _ATCDPrecisionEngine(BayesDeltaSRv2Layer):
    """`BayesDeltaSRv2Layer` precision/context/CUSUM/WY engine specialized for final-layer `ATCDLogitHead`.

    Prunes the standard-mixer projections (`qvg_proj`, `k_proj`, `q_ctx_proj`, `k_ctx_proj`,
    `eta_proj`, `o_norm`, `o_proj`) that `ATCDLogitHead` replaces with its pure-token consequent
    map `W_v`, soft multi-lag cause-key latch `k_reg`, double-blind `eta_proj(h_{t-2})`, and
    folded single-GEMM tied-`E_hat^T` readout — plus `ctx_down`/`ctx_norm` (and `rho_proj` when
    `use_rb_cusum=False`) when `n_groups == 1` since group `g = 0` pins `R(theta_0) === I`.
    Guarantees zero dead parameters and single-state Iso-State accounting on Layer `L - 1`.
    """

    _PRUNED_ATTRS: tuple[str, ...] = (
        "qvg_proj",
        "k_proj",
        "q_ctx_proj",
        "k_ctx_proj",
        "eta_proj",
        "o_norm",
        "o_proj",
    )

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        prune = list(self._PRUNED_ATTRS)
        if self.n_groups == 1:
            prune.extend(("ctx_down", "ctx_norm"))
            if not self.use_rb_cusum:
                prune.append("rho_proj")
        self._pruned_param_count: int = 0
        for attr in prune:
            sub = getattr(self, attr)
            self._pruned_param_count += sum(p.numel() for p in sub.parameters())
            delattr(self, attr)

    def _compute_context_and_salience(
        self, u: torch.Tensor, c_init: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.n_groups > 1:
            return super()._compute_context_and_salience(u, c_init)
        B, T, _ = u.shape
        c_zero = torch.zeros((B, T, self.ctx_rank), dtype=u.dtype, device=u.device)
        c_last = torch.zeros_like(c_init.float())
        if not self.use_rb_cusum:
            sal_all = torch.zeros((B, T), dtype=torch.float32, device=u.device)
            return c_zero, c_zero, c_last, sal_all
        rho_logit = self.rho_proj(u).squeeze(-1).float()
        with torch.amp.autocast(device_type=u.device.type, enabled=False):
            one_minus_rho = torch.sigmoid(-rho_logit)
            s_hard = torch.relu(one_minus_rho - self.rb_tau_s) / (1.0 - self.rb_tau_s)
            sal_all = (
                s_hard + 1e-2 * (one_minus_rho - one_minus_rho.detach())
                if self.training
                else s_hard
            )
        return c_zero, c_zero, c_last, sal_all

    def aux_probe_loss(self) -> torch.Tensor:
        return torch.zeros((), device=self.alpha_proj.weight.device, dtype=torch.float32)


class FlagshipBlock(nn.Module):
    """Pre-RMSNorm + Mixer (`swa` or Flagship layer) + SwiGLU block matching `TrackABlock` API."""

    def __init__(self, mixer_type: str, cfg: FlagshipModelConfig, *, d_ff: int) -> None:
        super().__init__()
        self.mixer_type = mixer_type
        self.cfg = cfg
        self.norm1 = nn.RMSNorm(cfg.d_model)

        if mixer_type == "swa":
            self.mixer: nn.Module = GatedCausalAttention(
                cfg.d_model,
                cfg.n_heads,
                window_size=cfg.window_size,
                rope_theta=cfg.rope_theta,
                use_rope=True,
            )
        elif mixer_type == "df_sdn_v2":
            self.mixer = DFSDNv2Layer(
                cfg.d_model,
                cfg.n_heads,
                chunk_size=cfg.chunk_size,
                epi_bank_size=cfg.epi_bank_size,
                iso_state=cfg.iso_state,
                use_oab_metamem=False,
                use_rb_cusum=cfg.use_rb_cusum,
                window_size=cfg.window_size,
            )
        elif mixer_type == "df_sdn_v2_oab":
            self.mixer = DFSDNv2Layer(
                cfg.d_model,
                cfg.n_heads,
                chunk_size=cfg.chunk_size,
                epi_bank_size=cfg.epi_bank_size,
                iso_state=cfg.iso_state,
                use_oab_metamem=True,
                use_rb_cusum=cfg.use_rb_cusum,
                window_size=cfg.window_size,
            )
        elif mixer_type == "bayes_delta_sr_v2":
            self.mixer = BayesDeltaSRv2Layer(
                cfg.d_model,
                cfg.n_heads,
                chunk_size=cfg.chunk_size,
                epi_bank_size=cfg.epi_bank_size,
                iso_state=cfg.iso_state,
                use_rb_cusum=cfg.use_rb_cusum,
                window_size=cfg.window_size,
            )
        elif mixer_type == "sbrm_pebf_cste":
            self.mixer = SBRMPEBFCSTELayer(
                cfg.d_model,
                cfg.n_heads,
                chunk_size=cfg.chunk_size,
                epi_bank_size=cfg.epi_bank_size,
                iso_state=cfg.iso_state,
                use_rb_cusum=cfg.use_rb_cusum,
                window_size=cfg.window_size,
            )
        elif mixer_type in ("kalman_delta_minimal", "kalman_delta_huber", "kalman_delta_flush"):
            use_huber = mixer_type in ("kalman_delta_huber", "kalman_delta_flush")
            use_flush = mixer_type == "kalman_delta_flush"
            self.mixer = MinimalKalmanDeltaLayer(
                cfg.d_model,
                cfg.n_heads,
                chunk_size=cfg.chunk_size,
                iso_state=cfg.iso_state,
                use_huber=use_huber,
                use_flush=use_flush,
                use_rb_cusum=cfg.use_rb_cusum,
                window_size=cfg.window_size,
            )
        elif mixer_type == "gdn_clean":
            self.mixer = CleanGDNLayer(
                cfg.d_model,
                cfg.n_heads,
                chunk_size=cfg.chunk_size,
                iso_state=cfg.iso_state,
            )
        elif mixer_type in ("gdn_fw_moe", "kalman_fw_moe"):
            self.mixer = MinimalFastWeightMoELayer(
                cfg.d_model,
                cfg.n_heads,
                chunk_size=cfg.chunk_size,
                iso_state=cfg.iso_state,
                use_kalman=(mixer_type == "kalman_fw_moe"),
            )
            # Match block non-embedding parameter count to standard 5*D^2 mixer (same pattern as FlagshipATCDFinalBlock)
            mixer_params = sum(p.numel() for p in self.mixer.parameters())
            deficit = max(0, 5 * cfg.d_model * cfg.d_model - mixer_params)
            d_ff = d_ff + int(round((deficit / (3.0 * float(cfg.d_model))) / 16.0)) * 16
        elif mixer_type == "gdn_s45_conv":
            self.mixer = ContextRoPEGDNLayer(
                cfg.d_model,
                cfg.n_heads,
                chunk_size=cfg.chunk_size,
                iso_state=cfg.iso_state,
                wide_key=False,
                n_groups=cfg.n_heads,
                use_short_conv=True,
                short_conv_k=cfg.short_conv_k,
                ctx_mode="none",
                archive_frac=0.0,
                alpha_bias=4.5,
                eta_bias=-0.5,
            )
        elif mixer_type == "gdn_ctx_add":
            n_grp = 1 if cfg.iso_state else ((cfg.n_heads // 2) if (cfg.n_heads >= 4 and cfg.n_heads % 2 == 0) else 1)
            self.mixer = ContextRoPEGDNLayer(
                cfg.d_model,
                cfg.n_heads,
                chunk_size=cfg.chunk_size,
                iso_state=cfg.iso_state,
                wide_key=False,
                n_groups=n_grp,
                use_short_conv=False,
                ctx_mode="add",
                archive_frac=0.0,
                alpha_bias=4.5,
                eta_bias=-0.5,
                rho_bias=3.0,
            )
        elif mixer_type in ("cr_gdn_wide", "cr_gdn_pure"):
            self.mixer = ContextRoPEGDNLayer(
                cfg.d_model,
                cfg.n_heads,
                chunk_size=cfg.chunk_size,
                iso_state=cfg.iso_state,
                wide_key=True,
                use_short_conv=True,
                short_conv_k=cfg.short_conv_k,
                ctx_mode="rope",
                archive_frac=1.0 if mixer_type == "cr_gdn_pure" else 0.5,
                alpha_bias=4.5,
                eta_bias=-0.5,
                rho_bias=3.0,
            )
            # Keep Stage A2 total FLAGSHIP_ARCHS spread < 5% with zero FFN change on Stage A1 (delta_ff=0 at d=64, +16 at d=128)
            mixer_params = sum(p.numel() for p in self.mixer.parameters())
            deficit = max(0, int(4.5 * cfg.d_model * cfg.d_model) - mixer_params)
            d_ff = d_ff + int((deficit / (3.0 * float(cfg.d_model))) // 16.0) * 16
        else:
            raise ValueError(f"Unsupported FlagshipBlock mixer_type {mixer_type!r}")

        self.norm2 = nn.RMSNorm(cfg.d_model)
        self.ffn = SwiGLU(cfg.d_model, d_ff)

    def init_state(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
        *,
        max_seq_len: int | None = None,
    ) -> Any:
        del max_seq_len
        if self.mixer_type == "swa":
            return None
        return self.mixer.init_state(batch_size, device, dtype)

    def state_floats(self, batch_size: int = 1, *, seq_len: int = 128) -> int:
        B = int(batch_size)
        if self.mixer_type == "swa":
            keep = min(int(seq_len), max(0, self.cfg.window_size - 1))
            return 2 * B * self.cfg.n_heads * keep * self.cfg.head_dim
        return int(self.mixer.state_floats(B))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = self.norm1(x)
        if self.mixer_type == "swa":
            m_out, _ = self.mixer(u)
        else:
            m_out = self.mixer(u)
        x = x + m_out
        x = x + self.ffn(self.norm2(x))
        return x

    @torch.no_grad()
    def forward_streaming_chunk(self, x_chunk: torch.Tensor, state: Any) -> tuple[torch.Tensor, Any]:
        u = self.norm1(x_chunk)
        if self.mixer_type == "swa":
            m_out, new_state = self.mixer(u, kv_cache=state, use_cache=True)
        else:
            m_out, new_state = self.mixer.forward_streaming_chunk(u, state)
        x = x_chunk + m_out
        x = x + self.ffn(self.norm2(x))
        return x, new_state


class FlagshipATCDFinalBlock(nn.Module):
    """Final-layer `ATCD-Head @ BayesDelta-SR v2` readout block for `bayes_delta_sr_v2_atcd`.

    Applies the final-layer SwiGLU residual (parameter-matched to `BayesDeltaSRv2Layer`), then
    runs `ATCDLogitHead` directly over the single Layer `L - 1` `_ATCDPrecisionEngine` so live
    state adds ONLY `ATCDHeadState` (`+81` at `d=64 G=1`, `+161` at `d=128 G=1`) and every
    trainable parameter receives live gradients from Step 0.
    """

    def __init__(self, cfg: FlagshipModelConfig, *, d_ff_base: int) -> None:
        super().__init__()
        self.mixer_type = "bayes_delta_sr_v2_atcd"
        self.cfg = cfg
        self.mixer = _ATCDPrecisionEngine(
            cfg.d_model,
            cfg.n_heads,
            chunk_size=cfg.chunk_size,
            epi_bank_size=cfg.epi_bank_size,
            iso_state=cfg.iso_state,
            use_rb_cusum=cfg.use_rb_cusum,
            window_size=cfg.window_size,
        )
        self.atcd_head = ATCDLogitHead(
            cfg.d_model,
            cfg.n_heads,
            n_groups=self.mixer.n_groups,
            iso_state=cfg.iso_state,
            chunk_size=cfg.chunk_size,
            ctx_rank=self.mixer.ctx_rank,
        )
        # Match final-block non-embedding parameter count to standard `BayesDeltaSRv2Layer` block
        atcd_params = sum(p.numel() for p in self.atcd_head.parameters())
        deficit = max(0, self.mixer._pruned_param_count - atcd_params)
        delta_ff = int(round((deficit / (3.0 * float(cfg.d_model))) / 16.0)) * 16
        d_ff_atcd = d_ff_base + delta_ff

        self.norm2 = nn.RMSNorm(cfg.d_model)
        self.ffn = SwiGLU(cfg.d_model, d_ff_atcd)

    def init_state(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
        *,
        max_seq_len: int | None = None,
    ) -> tuple[BayesDeltaSRv2State, ATCDHeadState]:
        del max_seq_len
        return (
            self.mixer.init_state(batch_size, device, dtype),
            self.atcd_head.init_state(batch_size, device, dtype),
        )

    def state_floats(self, batch_size: int = 1, *, seq_len: int = 128) -> int:
        del seq_len
        B = int(batch_size)
        return int(self.mixer.state_floats(B) + self.atcd_head.state_floats(B))

    def forward_logits(
        self,
        x: torch.Tensor,
        tokens: torch.Tensor,
        tok_emb_weight: torch.Tensor,
    ) -> torch.Tensor:
        h = x + self.ffn(self.norm2(x))
        return self.atcd_head.forward_on_bayes_layer(tokens, h, tok_emb_weight, self.mixer)

    @torch.no_grad()
    def forward_streaming_logits(
        self,
        x_chunk: torch.Tensor,
        tokens_chunk: torch.Tensor,
        tok_emb_weight: torch.Tensor,
        state: tuple[BayesDeltaSRv2State, ATCDHeadState],
    ) -> tuple[torch.Tensor, tuple[BayesDeltaSRv2State, ATCDHeadState]]:
        h_chunk = x_chunk + self.ffn(self.norm2(x_chunk))
        bayes_state, atcd_state = state
        logits, next_bayes, next_atcd = self.atcd_head.forward_streaming_chunk_on_bayes_layer(
            tokens_chunk, h_chunk, tok_emb_weight, self.mixer, bayes_state, atcd_state
        )
        return logits, (next_bayes, next_atcd)


# ---------------------------------------------------------------------------
# Unified Flagship Sequence LM
# ---------------------------------------------------------------------------

def _flagship_layer_schedule(arch: str, n_layers: int) -> list[str]:
    if arch not in FLAGSHIP_ARCHS:
        raise ValueError(f"Unknown Flagship arch {arch!r}; choose from {FLAGSHIP_ARCHS}")
    if arch == "bayes_delta_sr_v2_atcd":
        if n_layers < 2 or (n_layers % 2 != 0):
            raise ValueError(
                f"Arch 'bayes_delta_sr_v2_atcd' requires even n_layers >= 2 so Layer L-1 is a BayesDelta layer, got {n_layers}"
            )
        sched = ["swa" if (i % 2 == 0) else "bayes_delta_sr_v2" for i in range(n_layers - 1)]
        sched.append("bayes_delta_sr_v2_atcd")
        return sched
    return ["swa" if (i % 2 == 0) else arch for i in range(n_layers)]


class FlagshipSequenceLM(nn.Module):
    """Unified Causal Sequence LM for all 5 Phase 8 Track A Flagships (`TrackASequenceLM` API parity)."""

    def __init__(self, arch: str, cfg: FlagshipModelConfig) -> None:
        super().__init__()
        if arch not in FLAGSHIP_ARCHS:
            raise ValueError(f"Unknown Flagship arch {arch!r}; choose from {FLAGSHIP_ARCHS}")
        self.arch = arch
        self.cfg = cfg
        self.uses_atcd_head: bool = arch == "bayes_delta_sr_v2_atcd"

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        d_ff = int(round(cfg.d_model * cfg.ffn_mult / 16.0)) * 16
        schedule = _flagship_layer_schedule(arch, cfg.n_layers)

        blocks: list[nn.Module] = []
        for mt in schedule:
            if mt == "bayes_delta_sr_v2_atcd":
                blocks.append(FlagshipATCDFinalBlock(cfg, d_ff_base=d_ff))
            else:
                blocks.append(FlagshipBlock(mt, cfg, d_ff=d_ff))
        self.blocks = nn.ModuleList(blocks)

        if self.uses_atcd_head:
            # ATCDLogitHead owns its own RMSNorm (`h_norm`) and tied normalized vocab readout (`E_hat^T`).
            self.final_norm: nn.Module = nn.Identity()
            self.lm_head: nn.Linear | None = None
        else:
            self.final_norm = nn.RMSNorm(cfg.d_model)
            self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
            if cfg.tie_embeddings:
                self.lm_head.weight = self.tok_emb.weight

        # Identical N(0, 0.02) + 1/sqrt(2L) residual scaling across all Track A arms
        # (strictly preserves non-Linear params like `ATCDLogitHead.W_v`, all custom gate biases, and `P_tag`!).
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        if self.lm_head is not None and not cfg.tie_embeddings:
            nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)
        res_scale = 1.0 / math.sqrt(2.0 * float(cfg.n_layers))
        for blk in self.blocks:
            for m in blk.ffn.modules():
                if isinstance(m, nn.Linear):
                    nn.init.normal_(m.weight, mean=0.0, std=0.02)
            for m in blk.mixer.modules():
                if isinstance(m, nn.Linear):
                    nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if isinstance(blk, FlagshipATCDFinalBlock):
                for m in blk.atcd_head.modules():
                    if isinstance(m, nn.Linear):
                        nn.init.normal_(m.weight, mean=0.0, std=0.02)
            o_proj = getattr(blk.mixer, "o_proj", None)
            if o_proj is not None:
                nn.init.normal_(o_proj.weight, mean=0.0, std=0.02 * res_scale)
            nn.init.normal_(blk.ffn.w_down.weight, mean=0.0, std=0.02 * res_scale)

    def num_parameters(self, *, exclude_embeddings: bool = False) -> int:
        if exclude_embeddings:
            emb_ids = {id(self.tok_emb.weight)}
            if self.lm_head is not None:
                emb_ids.add(id(self.lm_head.weight))
            return sum(p.numel() for p in self.parameters() if p.requires_grad and id(p) not in emb_ids)
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def state_floats_breakdown(self, batch_size: int = 1, *, seq_len: int = 128) -> dict[str, int]:
        attn_kv = 0
        mem_layers = 0
        for blk in self.blocks:
            sf = blk.state_floats(batch_size=batch_size, seq_len=seq_len)
            if blk.mixer_type == "swa":
                attn_kv += sf
            else:
                mem_layers += sf
        return {
            "total": attn_kv + mem_layers,
            "memory_layers": mem_layers,
            "attn_kv_cache": attn_kv,
        }

    def state_floats(self, batch_size: int = 1, *, seq_len: int = 128) -> int:
        return self.state_floats_breakdown(batch_size=batch_size, seq_len=seq_len)["total"]

    def set_capacity_scale(self, scale: float) -> None:
        for blk in self.blocks:
            if hasattr(blk.mixer, "set_capacity_scale"):
                blk.mixer.set_capacity_scale(scale)

    def aux_probe_loss(self) -> torch.Tensor:
        """Strictly zero auxiliary loss scalar tensor with `requires_grad=False` (Phase 8 Lock)."""
        return torch.zeros((), dtype=torch.float32, device=self.tok_emb.weight.device, requires_grad=False)

    def get_last_diagnostics(self) -> dict[int, dict[str, torch.Tensor | None]]:
        out: dict[int, dict[str, torch.Tensor | None]] = {}
        for li, blk in enumerate(self.blocks):
            if hasattr(blk.mixer, "get_last_diagnostics"):
                out[li] = blk.mixer.get_last_diagnostics()
            elif hasattr(blk.mixer, "get_last_surprise_signals"):
                out[li] = blk.mixer.get_last_surprise_signals()
        return out

    def get_last_surprise_signals(self) -> dict[int, dict[str, torch.Tensor | None]]:
        return self.get_last_diagnostics()

    def probe_parameter_names(self) -> set[str]:
        """Strictly empty: Flagships use zero detached predictive-coding probes."""
        return set()

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(tokens)
        if self.uses_atcd_head:
            for blk in self.blocks[:-1]:
                x = blk(x)
            atcd_blk = self.blocks[-1]
            assert isinstance(atcd_blk, FlagshipATCDFinalBlock)
            return atcd_blk.forward_logits(x, tokens, self.tok_emb.weight)
        for blk in self.blocks:
            x = blk(x)
        assert self.lm_head is not None
        return self.lm_head(self.final_norm(x))

    def init_streaming_state(
        self,
        batch_size: int,
        *,
        max_seq_len: int = 1024,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> list[Any]:
        dev = self.tok_emb.weight.device if device is None else device
        dt = self.tok_emb.weight.dtype if dtype is None else dtype
        return [blk.init_state(batch_size, dev, dt, max_seq_len=max_seq_len) for blk in self.blocks]

    @staticmethod
    def clone_streaming_state(state: list[Any]) -> list[Any]:
        return clone_flagship_state_tree(state)

    @torch.no_grad()
    def forward_streaming_step(
        self,
        tokens_chunk: torch.Tensor,
        state: list[Any],
        *,
        chunk_size: int | None = None,
    ) -> tuple[torch.Tensor, list[Any]]:
        T = tokens_chunk.shape[1]
        C = self.cfg.chunk_size if chunk_size is None else int(chunk_size)
        cur_state = list(state)
        logits_chunks: list[torch.Tensor] = []
        for start in range(0, T, C):
            end = min(T, start + C)
            tok_c = tokens_chunk[:, start:end]
            x = self.tok_emb(tok_c)
            if self.uses_atcd_head:
                for li in range(len(self.blocks) - 1):
                    x, cur_state[li] = self.blocks[li].forward_streaming_chunk(x, cur_state[li])
                atcd_blk = self.blocks[-1]
                assert isinstance(atcd_blk, FlagshipATCDFinalBlock)
                logits_c, cur_state[-1] = atcd_blk.forward_streaming_logits(
                    x, tok_c, self.tok_emb.weight, cur_state[-1]
                )
                logits_chunks.append(logits_c)
            else:
                for li, blk in enumerate(self.blocks):
                    x, cur_state[li] = blk.forward_streaming_chunk(x, cur_state[li])
                assert self.lm_head is not None
                logits_chunks.append(self.lm_head(self.final_norm(x)))
        return torch.cat(logits_chunks, dim=1), cur_state

    @torch.no_grad()
    def forward_streaming(
        self,
        tokens: torch.Tensor,
        *,
        chunk_size: int | None = None,
        return_state: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, list[Any]]:
        B, T = tokens.shape
        state = self.init_streaming_state(B, max_seq_len=T, device=tokens.device, dtype=self.tok_emb.weight.dtype)
        logits, final_state = self.forward_streaming_step(tokens, state, chunk_size=chunk_size)
        if return_state:
            return logits, final_state
        return logits


def build_flagship_model(
    arch: str,
    cfg: FlagshipModelConfig | None = None,
    **overrides: Any,
) -> FlagshipSequenceLM:
    """Build any of the 5 Phase 8 Track A Flagship architectures."""
    if cfg is None:
        cfg = FlagshipModelConfig(**overrides)
    elif overrides:
        base = {f.name: getattr(cfg, f.name) for f in cfg.__dataclass_fields__.values()}
        base.update(overrides)
        cfg = FlagshipModelConfig(**base)
    return FlagshipSequenceLM(arch, cfg)


__all__ = [
    "FLAGSHIP_ARCHS",
    "FlagshipModelConfig",
    "FlagshipBlock",
    "FlagshipATCDFinalBlock",
    "FlagshipSequenceLM",
    "build_flagship_model",
    "clone_flagship_state_tree",
    "count_flagship_live_state_floats",
    "split_track_a_weight_decay_params",
    "clip_track_a_gradients",
]
