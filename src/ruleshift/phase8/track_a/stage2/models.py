"""Phase 8 Track A Stage A2 Sequence Architectures — 6 Frozen Stage A1 Arms + 7th Arm `sg_fast_slow`.

Strictly follows `docs/22_phase8_preregistration.md` (§7.2 Amendment v3.0) and
`docs/26_track_a_stage2_1d_arc_blackboard.md` §4:

  - Reuses ALL 6 frozen Stage A1 arms read-only via `ruleshift.phase8.track_a.models` (ZERO edits to Stage A1!).
  - Adds the 7th Arm **`sg_fast_slow`** (`SurpriseGatedFastSlowLayer`):
      1. **50% Fast `SG-GDN` Heads**:
         Zero-extra-read detached Delta-Rule predictive innovation from pre-chunk fast matrix `M_{prev}`:
           `z_t = 2 * RMS(sg(v_t) - sg(v_hat_t)) / sqrt(0.5*(RMS(v_t)^2 + RMS(v_hat_t)^2) + eps)`
           `a_t = ||sg(v_hat_t)||_2^2 / (||sg(v_hat_t)||_2^2 + tau_a^2)`
         Causal event-weighted Huber-CUSUM (`S_t`, `g_reset`, `u_out`) modulating GDN plasticity:
           `alpha_tilde = clamp(alpha_base * (1 - lam_flush * g_reset), 1e-4, 1 - 1e-5)`
           `beta_tilde  = clamp(beta_base * (1 - lam_damp * u_out + lam_boost * g_reset), 0.0, 1.95)`
         Guarantees unconditional spectral contraction `||alpha_tilde * (I - beta_tilde * k k^T)||_2 < 1`
         for all `t` and arbitrary `T -> inf`, with bit-exact chunked parallel vs `O(1)` streaming parity.
      2. **50% Patched `gamma === 1.0` Archival Episodic Heads**:
         - Fixes v2.0 outlier insertion leak: damps candidate write weight `w_c <- w_c * (1 - lam_damp * u_out)`
           on unconfirmed high-conflict outliers (never boosting `w_c` until CUSUM confirms shift!).
         - Synchronizes archival overwrite flush with fast `SG-GDN`'s confirmed `g_reset` on same-tag silent shifts.
         - Uses symmetric tag-clean keys (`k = W_k u`, `q = W_q u`) eliminating long-horizon `c_t` drift on
           600+ token Exam 2 zero-reminder BWT.
         - Retains strictly detached heteroscedastic `DetachedLocalPredictor` (zero trunk gradient leakage!).
  - Strictly enforces `< 5%` non-embedding parameter parity across all 7 arms, identical `N(0, 0.02)` init +
    `1 / sqrt(2L)` residual scaling, `split_track_a_weight_decay_params`, and independent `clip_track_a_gradients`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any
import torch
import torch.nn as nn
import torch.nn.functional as F

from ruleshift.public_bench.models import CausalShortConv1d
from ruleshift.stream.models import GatedCausalAttention, GatedDeltaNetFastLayer, StaticKVCache, SwiGLU
from ruleshift.phase8.track_a.models import (
    TRACK_A_ARCHS,
    DetachedLocalPredictor,
    TrackABlock,
    TrackAModelConfig,
    TrackASequenceLM,
    _causal_ema_scan,
    _inv_sigmoid,
    build_track_a_model,
    clip_track_a_gradients,
    clone_state_tree,
    count_live_state_floats,
    split_track_a_weight_decay_params,
)
from ruleshift.phase8.track_a.stage2.continual_stream import ARC_VOCAB_SIZE, STAGE2_WINDOW_SIZE


STAGE2_ARCHS: tuple[str, ...] = TRACK_A_ARCHS + ("sg_fast_slow",)


@dataclass(frozen=True)
class Stage2ModelConfig:
    vocab_size: int = ARC_VOCAB_SIZE
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    ffn_mult: float = 2.667
    window_size: int = STAGE2_WINDOW_SIZE
    chunk_size: int = 8
    epi_bank_size: int = 64
    epi_write_thresh: float = 0.05
    rope_theta: float = 10000.0
    short_conv_k: int = 4
    tie_embeddings: bool = True
    iso_state: bool = False
    p_tight: float = 0.35
    noise_std: float = 0.05
    m_lo_frac: float = 0.25

    @property
    def head_dim(self) -> int:
        assert self.d_model % self.n_heads == 0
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


# ---------------------------------------------------------------------------
# Stage A2 State Dataclasses, Deep Cloner & Live Float Counter
# ---------------------------------------------------------------------------

@dataclass
class PatchedArchivalState:
    bank_k: torch.Tensor        # [B, H_s, M, d] fp32
    bank_v: torch.Tensor        # [B, H_s, M, d] fp32
    bank_w: torch.Tensor        # [B, H_s, M] fp32
    last_u: torch.Tensor        # [B, 1, D_in] fp32
    ema_loc_pers: torch.Tensor  # [B, H_s] fp32
    cusum_S: torch.Tensor       # [B, H_s] fp32
    step_count: int = 0


@dataclass
class SGFastSlowState:
    fast_state: dict[str, Any]      # M [B, H_f, d, d], qc/kc/vc conv buffers, cusum_S_fast [B, H_f]
    slow_state: PatchedArchivalState


def clone_stage2_state_tree(obj: Any) -> Any:
    """Deep-clone any Stage A1 or Stage A2 streaming state tree without mutating originals."""
    if isinstance(obj, PatchedArchivalState):
        return PatchedArchivalState(
            bank_k=obj.bank_k.clone(),
            bank_v=obj.bank_v.clone(),
            bank_w=obj.bank_w.clone(),
            last_u=obj.last_u.clone(),
            ema_loc_pers=obj.ema_loc_pers.clone(),
            cusum_S=obj.cusum_S.clone(),
            step_count=int(obj.step_count),
        )
    if isinstance(obj, SGFastSlowState):
        return SGFastSlowState(
            fast_state=clone_stage2_state_tree(obj.fast_state),
            slow_state=clone_stage2_state_tree(obj.slow_state),
        )
    if isinstance(obj, tuple):
        return tuple(clone_stage2_state_tree(x) for x in obj)
    if isinstance(obj, list):
        return [clone_stage2_state_tree(x) for x in obj]
    if isinstance(obj, dict):
        return {k: clone_stage2_state_tree(v) for k, v in obj.items()}
    return clone_state_tree(obj)


def count_stage2_live_state_floats(obj: Any) -> int:
    """Count exact total floating-point elements currently stored in a Stage A1 or Stage A2 live state tree."""
    if isinstance(obj, PatchedArchivalState):
        return int(
            obj.bank_k.numel()
            + obj.bank_v.numel()
            + obj.bank_w.numel()
            + obj.last_u.numel()
            + obj.ema_loc_pers.numel()
            + obj.cusum_S.numel()
        )
    if isinstance(obj, SGFastSlowState):
        return count_stage2_live_state_floats(obj.fast_state) + count_stage2_live_state_floats(obj.slow_state)
    if isinstance(obj, (tuple, list)):
        return sum(count_stage2_live_state_floats(x) for x in obj)
    if isinstance(obj, dict):
        return sum(count_stage2_live_state_floats(v) for v in obj.values())
    return count_live_state_floats(obj)


# ---------------------------------------------------------------------------
# Patched Archival Episodic Slow Branch (gamma === 1.0, Outlier Insertion Damped)
# ---------------------------------------------------------------------------

class PatchedArchivalEpisodicBranch(nn.Module):
    """Patched `gamma === 1.0` Archival Episodic Branch for `SG-FastSlow`.

    Fixes both v2.0 Stage A2 vulnerabilities identified in `docs/26` §1.2:
      1. Outlier insertion damping: `w_c <- w_c * (1 - lam_damp * u_out)` suppresses unconfirmed
         single-demo outlier insertion while `g_sync` boosts & flushes on confirmed same-tag shifts.
      2. Tag-clean symmetric keys (`q = W_q u`, `k = W_k u`): eliminates long-horizon `c_t` drift
         on 600+ token zero-reminder Exam 2 BWT probes.
    """

    def __init__(
        self,
        d_in: int,
        d_out: int,
        n_heads: int,
        *,
        chunk_size: int = 8,
        epi_bank_size: int = 64,
        epi_write_thresh: float = 0.05,
        p_tight: float = 0.35,
        noise_std: float = 0.05,
        m_lo_frac: float = 0.25,
        c_huber: float = 2.0,
        cusum_max: float = 10.0,
    ) -> None:
        super().__init__()
        assert d_out % n_heads == 0
        self.d_in = int(d_in)
        self.d_out = int(d_out)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_out // self.n_heads
        self.chunk_size = int(chunk_size)
        self.epi_bank_size = int(epi_bank_size)
        self.epi_write_thresh = float(epi_write_thresh)
        self.p_tight = float(p_tight)
        self.noise_std = float(noise_std)
        self.m_lo_frac = float(m_lo_frac)
        self.c_huber = float(c_huber)
        self.cusum_max = float(cusum_max)
        self._capacity_scale: float = 1.0

        # Strictly detached heteroscedastic local predictive-coding probe (zero trunk grad leak!)
        self.local_probe = DetachedLocalPredictor(self.d_in)

        self.qkvg_proj = nn.Linear(self.d_in, 4 * self.d_out, bias=False)
        self.write_proj = nn.Linear(self.d_in, self.n_heads, bias=True)
        nn.init.constant_(self.write_proj.bias, -1.8)

        # Archival RBF + overwrite hyperparams (pure gamma === 1.0, zero passive temporal decay!)
        self.epi_beta_raw = nn.Parameter(torch.full((1, self.n_heads, 1, 1), 11.0))
        self.epi_ow_logit = nn.Parameter(torch.full((1, self.n_heads, 1, 1), 1.5))
        self.epi_ow_thresh_logit = nn.Parameter(torch.full((1, self.n_heads, 1, 1), 0.72))
        self.epi_ridge_raw = nn.Parameter(torch.full((1, self.n_heads, 1, 1), -1.0))

        pers_init = torch.linspace(1.2, -1.0, self.n_heads) if self.n_heads > 1 else torch.tensor([0.0])
        self.pers_loc_logit = nn.Parameter(pers_init.view(1, self.n_heads))

        # Slow Huber-CUSUM + outlier insertion damping parameters
        kappa_targets = torch.linspace(0.68, 0.80, self.n_heads) if self.n_heads > 1 else torch.tensor([0.74])
        h_targets = torch.linspace(1.95, 2.15, self.n_heads) if self.n_heads > 1 else torch.tensor([2.05])
        kappa_logits = torch.tensor([_inv_sigmoid((float(v) - 0.2) / 1.3) for v in kappa_targets])
        h_logits = torch.tensor([_inv_sigmoid((float(v) - 0.5) / 3.5) for v in h_targets])
        self.cusum_kappa_logit = nn.Parameter(kappa_logits.view(1, self.n_heads))
        self.cusum_h_logit = nn.Parameter(h_logits.view(1, self.n_heads))
        self.cusum_sharp_raw = nn.Parameter(torch.full((1, self.n_heads), 1.85))
        self.gamma_out_raw = nn.Parameter(torch.full((1, self.n_heads), 1.85))
        self.lam_damp_logit = nn.Parameter(torch.full((1, self.n_heads), 1.4))  # sigmoid(1.4) ~= 0.80

        self.alpha_loc = nn.Parameter(torch.full((1, self.n_heads, 1), 1.0))
        self.alpha_pers = nn.Parameter(torch.full((1, self.n_heads, 1), 0.5))
        self.alpha_cusum = nn.Parameter(torch.full((1, self.n_heads, 1), 1.0))

        self._last_probe_loss: torch.Tensor | None = None
        self._last_e_loc: torch.Tensor | None = None
        self._last_cusum_S: torch.Tensor | None = None
        self._last_u_out: torch.Tensor | None = None
        self._last_w_c: torch.Tensor | None = None

    def set_capacity_scale(self, scale: float) -> None:
        self._capacity_scale = max(0.0, min(1.0, float(scale)))

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32) -> PatchedArchivalState:
        H, d, M_epi = self.n_heads, self.head_dim, self.epi_bank_size
        return PatchedArchivalState(
            bank_k=torch.zeros(batch_size, H, M_epi, d, dtype=torch.float32, device=device),
            bank_v=torch.zeros(batch_size, H, M_epi, d, dtype=torch.float32, device=device),
            bank_w=torch.zeros(batch_size, H, M_epi, dtype=torch.float32, device=device),
            last_u=torch.zeros(batch_size, 1, self.d_in, dtype=torch.float32, device=device),
            ema_loc_pers=torch.zeros(batch_size, H, dtype=torch.float32, device=device),
            cusum_S=torch.zeros(batch_size, H, dtype=torch.float32, device=device),
            step_count=0,
        )

    def state_floats(self, batch_size: int = 1) -> int:
        H, d, M_epi = self.n_heads, self.head_dim, self.epi_bank_size
        return int(batch_size) * (H * M_epi * (2 * d + 1) + self.d_in + 2 * H)

    def aux_probe_loss(self) -> torch.Tensor:
        if self._last_probe_loss is None:
            return next(self.parameters()).new_zeros(())
        return self._last_probe_loss

    def cusum_hyperparams(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        kappa = 0.2 + 1.3 * torch.sigmoid(self.cusum_kappa_logit.float())
        h_thr = 0.5 + 3.5 * torch.sigmoid(self.cusum_h_logit.float())
        sharp = F.softplus(self.cusum_sharp_raw.float()) + 1.0
        gamma_out = F.softplus(self.gamma_out_raw.float()) + 1.0
        lam_damp = torch.sigmoid(self.lam_damp_logit.float())
        return kappa, h_thr, sharp, gamma_out, lam_damp

    def step_huber_cusum(
        self,
        z_t: torch.Tensor,
        alpha_t: torch.Tensor,
        S_prev: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(S_seq, S_last, g_reset_slow, u_out_slow)`."""
        kappa, h_thr, sharp, gamma_out, _ = self.cusum_hyperparams()
        c = float(self.c_huber)
        psi = c * torch.tanh(z_t.float() / c)
        delta = alpha_t.float() * (psi - kappa.unsqueeze(-1))
        cur = S_prev.float()
        outs: list[torch.Tensor] = []
        for t in range(z_t.shape[-1]):
            cur = (cur + delta[:, :, t]).clamp(min=0.0, max=self.cusum_max)
            outs.append(cur)
        S_seq = torch.stack(outs, dim=-1)
        g_reset = torch.sigmoid(sharp.unsqueeze(-1) * (S_seq - h_thr.unsqueeze(-1)))
        u_out = alpha_t.float() * torch.sigmoid(gamma_out.unsqueeze(-1) * (psi - kappa.unsqueeze(-1))) * (1.0 - g_reset)
        return S_seq, cur, g_reset, u_out

    def _compute_local_surprise(
        self, u: torch.Tensor, prev_u: torch.Tensor, *, is_stream_start: bool, record_loss: bool
    ) -> torch.Tensor:
        u_curr_sg = u.detach()
        prev_0 = torch.zeros_like(u_curr_sg[:, :1, :]) if is_stream_start else prev_u.detach().to(u_curr_sg.dtype)
        u_prev_sg = torch.cat([prev_0, u_curr_sg[:, :-1, :]], dim=1)
        u_hat, log_sigma = self.local_probe(u_prev_sg)
        if record_loss:
            if is_stream_start:
                if u.shape[1] > 1:
                    err2 = (u_curr_sg[:, 1:, :].float() - u_hat[:, 1:, :].float()).pow(2)
                    ls = log_sigma[:, 1:, :].float()
                    self._last_probe_loss = (0.5 * (err2 * torch.exp(-2.0 * ls) + 2.0 * ls) + 2.0).mean()
                else:
                    self._last_probe_loss = (u_hat * 0.0 + log_sigma * 0.0).sum()
            else:
                err2 = (u_curr_sg.float() - u_hat.float()).pow(2)
                ls = log_sigma.float()
                self._last_probe_loss = (0.5 * (err2 * torch.exp(-2.0 * ls) + 2.0 * ls) + 2.0).mean()

        sigma_det = torch.exp(log_sigma.detach().float())
        z_loc = (u_curr_sg.float() - u_hat.detach().float()) / sigma_det
        e_loc = (z_loc * z_loc).mean(dim=-1)
        if is_stream_start:
            e_loc = e_loc.clone()
            e_loc[:, 0] = 0.0
        return e_loc

    def _project(self, u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, _ = u.shape
        H, d = self.n_heads, self.head_dim
        q, k, v, g = self.qkvg_proj(u).chunk(4, dim=-1)
        q_f = F.normalize(q.view(B, T, H, d).transpose(1, 2).float(), p=2, dim=-1, eps=1e-5)
        k_f = F.normalize(k.view(B, T, H, d).transpose(1, 2).float(), p=2, dim=-1, eps=1e-5)
        v_f = v.view(B, T, H, d).transpose(1, 2).float()
        g_sig = torch.sigmoid(g)
        w_base = self.write_proj(u).transpose(1, 2).float()
        return q_f, k_f, v_f, g_sig, w_base

    def _step_chunk(
        self,
        q_c: torch.Tensor,
        k_c: torch.Tensor,
        v_c: torch.Tensor,
        w_base_c: torch.Tensor,
        e_loc_c: torch.Tensor,
        u_last_c: torch.Tensor,
        g_reset_fast_c: torch.Tensor,  # [B, 1, C_act] detached mean reset signal from SG-GDN heads
        u_out_fast_c: torch.Tensor,    # [B, 1, C_act] detached mean outlier suspicion from SG-GDN heads
        state: PatchedArchivalState,
        *,
        m_eff_bh: torch.Tensor | None = None,
        noise_c: torch.Tensor | None = None,
        update_bank: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, PatchedArchivalState]:
        B, H, C_act, d = q_c.shape
        M_epi = state.bank_w.shape[2]
        epi_beta = F.softplus(self.epi_beta_raw) + 1.0
        eta_ow = torch.sigmoid(self.epi_ow_logit)
        tau_ow = 0.35 + 0.55 * torch.sigmoid(self.epi_ow_thresh_logit)
        epi_ridge = F.softplus(self.epi_ridge_raw) + 0.01
        _, _, _, _, lam_damp = self.cusum_hyperparams()

        e_loc_h = e_loc_c.unsqueeze(1).expand(B, H, C_act)
        lam_loc = torch.sigmoid(self.pers_loc_logit.float())
        s_pers, new_ema_loc = _causal_ema_scan(e_loc_h, lam_loc, state.ema_loc_pers)

        if state.step_count == 0:
            y_epi = torch.zeros((B, H, C_act, d), dtype=torch.float32, device=q_c.device)
            w_sum = torch.zeros((B, H, C_act, 1), dtype=torch.float32, device=q_c.device)
            z_innov = torch.zeros((B, H, C_act), dtype=torch.float32, device=q_c.device)
            alpha_kb = torch.zeros((B, H, C_act), dtype=torch.float32, device=q_c.device)
        else:
            sim_q = torch.matmul(q_c, state.bank_k.transpose(-1, -2))
            kern_q = torch.exp((epi_beta * (sim_q - 1.0)).clamp(min=-30.0, max=0.0))
            att_q = kern_q * state.bank_w[:, :, None, :]
            w_sum = att_q.sum(dim=-1, keepdim=True)
            y_epi = torch.matmul(att_q, state.bank_v) / (w_sum + 1e-6)

            with torch.no_grad():
                sim_kb = torch.matmul(k_c.detach(), state.bank_k.detach().transpose(-1, -2))
                kern_kb = torch.exp((epi_beta.detach() * (sim_kb - 1.0)).clamp(min=-30.0, max=0.0))
                att_kb = kern_kb * state.bank_w.detach()[:, :, None, :]
                m_sum = att_kb.sum(dim=-1, keepdim=True)
                alpha_kb = (m_sum / (epi_ridge.detach() + m_sum)).squeeze(-1)
                y_mem_prev = torch.matmul(att_kb, state.bank_v.detach()) / (m_sum + 1e-6)
                diff_v = v_c.detach() - y_mem_prev
                rms_scale = torch.sqrt(
                    0.5 * (v_c.detach().pow(2).mean(dim=-1) + y_mem_prev.pow(2).mean(dim=-1)) + 1e-6
                )
                z_innov = 2.0 * torch.sqrt(diff_v.pow(2).mean(dim=-1) + 1e-8) / (rms_scale + 1e-4)

        S_seq, new_cusum_S, g_reset_slow, u_out_slow = self.step_huber_cusum(z_innov, alpha_kb, state.cusum_S)

        # Synchronize confirmed shift reset & unconfirmed outlier suspicion across fast SG-GDN and slow archival heads!
        g_sync = 1.0 - (1.0 - g_reset_slow) * (1.0 - g_reset_fast_c)
        u_out_sync = (1.0 - (1.0 - u_out_slow) * (1.0 - u_out_fast_c)) * (1.0 - g_sync)

        if not update_bank:
            new_st = PatchedArchivalState(
                bank_k=state.bank_k,
                bank_v=state.bank_v,
                bank_w=state.bank_w,
                last_u=u_last_c,
                ema_loc_pers=new_ema_loc,
                cusum_S=new_cusum_S,
                step_count=state.step_count + C_act,
            )
            return y_epi, w_sum, S_seq, u_out_sync, torch.zeros_like(S_seq), new_st

        # Patched write gate: damp unconfirmed high-conflict outlier insertion `w_c <- w_c * (1 - lam_damp * u_out)`!
        w_logit = (
            w_base_c
            + self.alpha_loc.float() * torch.tanh(e_loc_h)
            + self.alpha_pers.float() * torch.tanh(s_pers)
            + self.alpha_cusum.float() * g_sync
        )
        w_raw = torch.sigmoid(w_logit) * (1.0 - lam_damp.unsqueeze(-1) * u_out_sync)
        w_c = torch.where(w_raw > self.epi_write_thresh, w_raw, torch.zeros_like(w_raw)) if self.epi_write_thresh > 0.0 else w_raw

        # Pure gamma === 1.0 archival retention + synchronized confirmed-shift overwrite flush
        if state.step_count == 0:
            w_dec = state.bank_w
        else:
            ow_scale = 3.0 / (1.0 - tau_ow).clamp_min(0.05)
            s_ow = F.relu((torch.matmul(k_c, state.bank_k.transpose(-1, -2)) - tau_ow) * ow_scale)
            haz_sum = (eta_ow * (w_c * g_sync)[:, :, :, None] * s_ow).sum(dim=2)
            haz_sum = torch.where(state.bank_w > 0.0, haz_sum, torch.zeros_like(haz_sum))
            w_dec = state.bank_w * torch.exp(-haz_sum.clamp(max=20.0))

        cand_w = torch.cat([w_dec, w_c], dim=-1)
        cand_k = torch.cat([state.bank_k, k_c], dim=2)
        cand_v = torch.cat([state.bank_v, v_c], dim=2)
        with torch.no_grad():
            if noise_c is not None:
                score = torch.where(cand_w > 0.0, (cand_w + noise_c).clamp_min(1e-12), torch.full_like(cand_w, -1.0))
            else:
                score = torch.where(cand_w > 0.0, cand_w, torch.full_like(cand_w, -1.0))
            _, top_src = torch.topk(score, k=M_epi, dim=-1, largest=True, sorted=True)

        top_src_d = top_src.unsqueeze(-1).expand(-1, -1, -1, d)
        next_w = torch.gather(cand_w, -1, top_src)
        keep = next_w.detach() > 0.0
        if m_eff_bh is not None:
            rank_m = torch.arange(M_epi, device=q_c.device).view(1, 1, M_epi)
            keep = keep & (rank_m < m_eff_bh[:, :, None])
        keep_d = keep.unsqueeze(-1)
        new_bank_w = torch.where(keep, next_w, torch.zeros_like(next_w))
        new_bank_k = torch.where(keep_d, torch.gather(cand_k, 2, top_src_d), torch.zeros_like(state.bank_k))
        new_bank_v = torch.where(keep_d, torch.gather(cand_v, 2, top_src_d), torch.zeros_like(state.bank_v))

        new_st = PatchedArchivalState(
            bank_k=new_bank_k,
            bank_v=new_bank_v,
            bank_w=new_bank_w,
            last_u=u_last_c,
            ema_loc_pers=new_ema_loc,
            cusum_S=new_cusum_S,
            step_count=state.step_count + C_act,
        )
        return y_epi, w_sum, S_seq, u_out_sync, w_c, new_st

    def forward_with_fast_signals(
        self,
        u: torch.Tensor,
        g_reset_fast: torch.Tensor,  # [B, 1, T] detached
        u_out_fast: torch.Tensor,    # [B, 1, T] detached
    ) -> torch.Tensor:
        B, T, _ = u.shape
        H = self.n_heads
        C = self.chunk_size
        M = self.epi_bank_size
        N_c = math.ceil(T / C)

        zero_prev = torch.zeros((B, 1, self.d_in), dtype=u.dtype, device=u.device)
        e_loc_all = self._compute_local_surprise(u, zero_prev, is_stream_start=True, record_loss=True)
        q_f, k_f, v_f, g_sig, w_base = self._project(u)
        epi_ridge = F.softplus(self.epi_ridge_raw) + 0.01

        m_eff_bh: torch.Tensor | None = None
        eff_noise = 0.0
        if self.training and N_c > 1:
            scale = self._capacity_scale
            eff_p_tight = self.p_tight * scale
            if eff_p_tight > 0.0 and M >= 8:
                u_mode = torch.rand(B, H, device=u.device)
                is_tight = u_mode < eff_p_tight
                m_lo = max(4, int(min(M, T) * self.m_lo_frac))
                m_hi = max(m_lo + 1, min(M, max(m_lo + 2, T // 3)))
                if m_lo < M:
                    m_tight = torch.randint(m_lo, min(M, m_hi) + 1, (B, H), device=u.device)
                    m_eff_bh = torch.where(is_tight, m_tight, torch.full((B, H), M, dtype=torch.long, device=u.device))
            eff_noise = self.noise_std * scale

        state = self.init_state(B, u.device, u.dtype)
        ys: list[torch.Tensor] = []
        ws: list[torch.Tensor] = []
        s_list: list[torch.Tensor] = []
        u_list: list[torch.Tensor] = []
        wc_list: list[torch.Tensor] = []

        for ci in range(N_c):
            t0 = ci * C
            t1 = min(T, t0 + C)
            c_act = t1 - t0
            is_last = ci == (N_c - 1)
            noise_c = (
                eff_noise * torch.rand(B, H, M + c_act, dtype=torch.float32, device=u.device)
                if (eff_noise > 0.0 and not is_last)
                else None
            )
            y_c, w_sum_c, S_c, u_c, wc_c, state = self._step_chunk(
                q_f[:, :, t0:t1, :],
                k_f[:, :, t0:t1, :],
                v_f[:, :, t0:t1, :],
                w_base[:, :, t0:t1],
                e_loc_all[:, t0:t1],
                u[:, t1 - 1 : t1, :].detach().float(),
                g_reset_fast[:, :, t0:t1],
                u_out_fast[:, :, t0:t1],
                state,
                m_eff_bh=m_eff_bh if not is_last else None,
                noise_c=noise_c,
                update_bank=not is_last,
            )
            ys.append(y_c)
            ws.append(w_sum_c)
            s_list.append(S_c)
            u_list.append(u_c)
            wc_list.append(wc_c)

        self._last_e_loc = e_loc_all.detach()
        self._last_cusum_S = torch.cat(s_list, dim=-1).detach()
        self._last_u_out = torch.cat(u_list, dim=-1).detach()
        self._last_w_c = torch.cat(wc_list, dim=-1).detach()

        y_epi = torch.cat(ys, dim=2)
        w_sum = torch.cat(ws, dim=2)
        alpha = w_sum / (epi_ridge + w_sum)
        y = (alpha * y_epi).to(u.dtype).transpose(1, 2).reshape(B, T, self.d_out)
        return y * g_sig

    @torch.no_grad()
    def forward_streaming_chunk(
        self,
        u_chunk: torch.Tensor,
        g_reset_fast_c: torch.Tensor,
        u_out_fast_c: torch.Tensor,
        state: PatchedArchivalState,
    ) -> tuple[torch.Tensor, PatchedArchivalState]:
        B, C_act, _ = u_chunk.shape
        e_loc_c = self._compute_local_surprise(
            u_chunk, state.last_u, is_stream_start=(state.step_count == 0), record_loss=False
        )
        q_f, k_f, v_f, g_sig, w_base = self._project(u_chunk)
        y_epi, w_sum, S_c, u_c, wc_c, new_st = self._step_chunk(
            q_f,
            k_f,
            v_f,
            w_base,
            e_loc_c,
            u_chunk[:, -1:, :].detach().float(),
            g_reset_fast_c,
            u_out_fast_c,
            state,
            m_eff_bh=None,
            noise_c=None,
            update_bank=True,
        )
        self._last_e_loc = e_loc_c.detach()
        self._last_cusum_S = S_c.detach()
        self._last_u_out = u_c.detach()
        self._last_w_c = wc_c.detach()

        epi_ridge = F.softplus(self.epi_ridge_raw) + 0.01
        alpha = w_sum / (epi_ridge + w_sum)
        y = (alpha * y_epi).to(u_chunk.dtype).transpose(1, 2).reshape(B, C_act, self.d_out)
        return y * g_sig, new_st


# ---------------------------------------------------------------------------
# Arm 7: SurpriseGatedFastSlowLayer (`sg_fast_slow`)
# ---------------------------------------------------------------------------

class SurpriseGatedFastSlowLayer(nn.Module):
    """7th Arm (`sg_fast_slow`): 50% Surprise-Gated GDN (`SG-GDN`) + 50% Patched `gamma === 1.0` Archival Episodic.

    Unconditionally spectrally contractive fast weights (`||alpha_tilde (I - beta_tilde k k^T)||_2 < 1`)
    coupled directly to causal event-weighted Huber-CUSUM (`S_t, g_reset, u_out`) + outlier-damped archival slots.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        chunk_size: int = 8,
        epi_bank_size: int = 64,
        epi_write_thresh: float = 0.05,
        short_conv_k: int = 4,
        p_tight: float = 0.35,
        noise_std: float = 0.05,
        m_lo_frac: float = 0.25,
        c_huber: float = 2.0,
        cusum_max: float = 10.0,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0 and n_heads >= 2
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.n_fast_heads = self.n_heads // 2
        self.n_slow_heads = self.n_heads - self.n_fast_heads
        self.d_fast = self.n_fast_heads * self.head_dim
        self.d_slow = self.n_slow_heads * self.head_dim
        self.chunk_size = int(chunk_size)
        self.short_conv_k = int(short_conv_k)
        self.c_huber = float(c_huber)
        self.cusum_max = float(cusum_max)

        # ---- Fast Branch: Surprise-Gated GDN (`SG-GDN`, `n_fast_heads`) ----
        self.q_fast_proj = nn.Linear(d_model, self.d_fast, bias=False)
        self.k_fast_proj = nn.Linear(d_model, self.d_fast, bias=False)
        self.v_fast_proj = nn.Linear(d_model, self.d_fast, bias=False)
        self.g_fast_proj = nn.Linear(d_model, self.d_fast, bias=False)
        if self.short_conv_k > 1:
            self.q_conv: CausalShortConv1d | None = CausalShortConv1d(self.d_fast, self.short_conv_k)
            self.k_conv: CausalShortConv1d | None = CausalShortConv1d(self.d_fast, self.short_conv_k)
            self.v_conv: CausalShortConv1d | None = CausalShortConv1d(self.d_fast, self.short_conv_k)
        else:
            self.q_conv = self.k_conv = self.v_conv = None
        self.decay_fast_proj = nn.Linear(d_model, self.n_fast_heads, bias=True)
        nn.init.constant_(self.decay_fast_proj.bias, 3.0)
        self.beta_fast_proj = nn.Linear(d_model, self.n_fast_heads, bias=True)
        nn.init.constant_(self.beta_fast_proj.bias, -0.5)
        self.o_norm_fast = nn.RMSNorm(self.head_dim)

        # SG-GDN Huber-CUSUM & Plasticity Modulation Parameters (all 1D / per-head -> weight_decay == 0.0!)
        self.tau_a_raw = nn.Parameter(torch.full((1, self.n_fast_heads), -1.5))  # softplus(-1.5)+0.05 ~= 0.251
        fk_targets = torch.linspace(0.65, 0.75, self.n_fast_heads) if self.n_fast_heads > 1 else torch.tensor([0.70])
        fh_targets = torch.linspace(1.90, 2.05, self.n_fast_heads) if self.n_fast_heads > 1 else torch.tensor([1.95])
        self.fast_kappa_logit = nn.Parameter(
            torch.tensor([_inv_sigmoid((float(v) - 0.2) / 1.3) for v in fk_targets]).view(1, self.n_fast_heads)
        )
        self.fast_h_logit = nn.Parameter(
            torch.tensor([_inv_sigmoid((float(v) - 0.5) / 3.5) for v in fh_targets]).view(1, self.n_fast_heads)
        )
        self.fast_gamma_h_raw = nn.Parameter(torch.full((1, self.n_fast_heads), 1.85))    # ~= 3.0
        self.fast_gamma_out_raw = nn.Parameter(torch.full((1, self.n_fast_heads), 1.85))  # ~= 3.0
        self.lam_flush_logit = nn.Parameter(torch.full((1, self.n_fast_heads), 1.1))      # sigmoid ~= 0.75
        self.lam_damp_logit = nn.Parameter(torch.full((1, self.n_fast_heads), 1.4))       # sigmoid ~= 0.80
        self.lam_boost_raw = nn.Parameter(torch.full((1, self.n_fast_heads), -0.4))       # softplus ~= 0.51

        # ---- Slow Branch: Patched `gamma === 1.0` Archival Episodic (`n_slow_heads`) ----
        self.slow_epi = PatchedArchivalEpisodicBranch(
            d_in=d_model,
            d_out=self.d_slow,
            n_heads=self.n_slow_heads,
            chunk_size=chunk_size,
            epi_bank_size=epi_bank_size,
            epi_write_thresh=epi_write_thresh,
            p_tight=p_tight,
            noise_std=noise_std,
            m_lo_frac=m_lo_frac,
            c_huber=c_huber,
            cusum_max=cusum_max,
        )

        # Shared output projection fusing fast SG-GDN + slow patched archival streams
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        # Diagnostics (non-persistent)
        self._last_fast_cusum_S: torch.Tensor | None = None
        self._last_fast_g_reset: torch.Tensor | None = None
        self._last_fast_u_out: torch.Tensor | None = None
        self._last_alpha_tilde: torch.Tensor | None = None
        self._last_beta_tilde: torch.Tensor | None = None

    @property
    def epi_bank_size(self) -> int:
        return self.slow_epi.epi_bank_size

    @epi_bank_size.setter
    def epi_bank_size(self, value: int) -> None:
        self.slow_epi.epi_bank_size = int(value)

    def set_capacity_scale(self, scale: float) -> None:
        self.slow_epi.set_capacity_scale(scale)

    def aux_probe_loss(self) -> torch.Tensor:
        return self.slow_epi.aux_probe_loss()

    def get_last_surprise_signals(self) -> dict[str, torch.Tensor | None]:
        return {
            "e_loc": self.slow_epi._last_e_loc,
            "cusum_S": self.slow_epi._last_cusum_S,
            "fast_cusum_S": self._last_fast_cusum_S,
            "fast_g_reset": self._last_fast_g_reset,
            "fast_u_out": self._last_fast_u_out,
            "slow_u_out": self.slow_epi._last_u_out,
            "alpha_tilde": self._last_alpha_tilde,
            "beta_tilde": self._last_beta_tilde,
        }

    def fast_cusum_hyperparams(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        tau_a = F.softplus(self.tau_a_raw.float()) + 0.05
        kappa = 0.2 + 1.3 * torch.sigmoid(self.fast_kappa_logit.float())
        h_thr = 0.5 + 3.5 * torch.sigmoid(self.fast_h_logit.float())
        gamma_h = F.softplus(self.fast_gamma_h_raw.float()) + 1.0
        gamma_out = F.softplus(self.fast_gamma_out_raw.float()) + 1.0
        lam_flush = torch.sigmoid(self.lam_flush_logit.float())
        lam_damp = torch.sigmoid(self.lam_damp_logit.float())
        lam_boost = F.softplus(self.lam_boost_raw.float())
        return tau_a, kappa, h_thr, gamma_h, gamma_out, lam_flush, lam_damp, lam_boost

    def step_fast_huber_cusum(
        self,
        z_t: torch.Tensor,      # [B, H_f, L]
        a_t: torch.Tensor,      # [B, H_f, L] in [0, 1]
        S_prev: torch.Tensor,   # [B, H_f]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Causal event-weighted Huber-CUSUM for `SG-GDN` returning `(S_seq, S_last, g_reset, u_out)`."""
        _, kappa, h_thr, gamma_h, gamma_out, _, _, _ = self.fast_cusum_hyperparams()
        c = float(self.c_huber)
        psi = c * torch.tanh(z_t.float() / c)
        delta = a_t.float() * (psi - kappa.unsqueeze(-1))
        cur = S_prev.float()
        outs: list[torch.Tensor] = []
        for t in range(z_t.shape[-1]):
            cur = (cur + delta[:, :, t]).clamp(min=0.0, max=self.cusum_max)
            outs.append(cur)
        S_seq = torch.stack(outs, dim=-1)
        g_reset = torch.sigmoid(gamma_h.unsqueeze(-1) * (S_seq - h_thr.unsqueeze(-1)))
        u_out = a_t.float() * torch.sigmoid(gamma_out.unsqueeze(-1) * (psi - kappa.unsqueeze(-1))) * (1.0 - g_reset)
        return S_seq, cur, g_reset, u_out

    def modulate_fast_gates(
        self,
        alpha_base: torch.Tensor,  # [B, H_f, L] in (0, 1)
        beta_base: torch.Tensor,   # [B, H_f, L] in (0, 2)
        g_reset: torch.Tensor,     # [B, H_f, L] in (0, 1)
        u_out: torch.Tensor,       # [B, H_f, L] in [0, 1]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute unconditionally spectrally contractive `alpha_tilde in (0, 1)` & `beta_tilde in [0, 1.95]`."""
        _, _, _, _, _, lam_flush, lam_damp, lam_boost = self.fast_cusum_hyperparams()
        alpha_tilde = (alpha_base.float() * (1.0 - lam_flush.unsqueeze(-1) * g_reset)).clamp(min=1e-4, max=1.0 - 1e-5)
        beta_tilde = (
            beta_base.float() * (1.0 - lam_damp.unsqueeze(-1) * u_out + lam_boost.unsqueeze(-1) * g_reset)
        ).clamp(min=0.0, max=1.95)
        return alpha_tilde, beta_tilde

    def init_state(
        self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32
    ) -> SGFastSlowState:
        fast_st: dict[str, Any] = {
            "M": torch.zeros(batch_size, self.n_fast_heads, self.head_dim, self.head_dim, dtype=torch.float32, device=device),
            "cusum_S_fast": torch.zeros(batch_size, self.n_fast_heads, dtype=torch.float32, device=device),
        }
        if self.q_conv is not None:
            fast_st["qc"] = self.q_conv.init_state(batch_size, device, dtype)
            fast_st["kc"] = self.k_conv.init_state(batch_size, device, dtype)
            fast_st["vc"] = self.v_conv.init_state(batch_size, device, dtype)
        slow_st = self.slow_epi.init_state(batch_size, device, dtype)
        return SGFastSlowState(fast_state=fast_st, slow_state=slow_st)

    def state_floats(self, batch_size: int = 1) -> int:
        B = int(batch_size)
        fast_m = B * self.n_fast_heads * self.head_dim * self.head_dim
        fast_conv = B * 3 * self.d_fast * (self.short_conv_k - 1) if self.q_conv is not None else 0
        fast_cusum = B * self.n_fast_heads
        return fast_m + fast_conv + fast_cusum + self.slow_epi.state_floats(B)

    def _step_fast_chunk(
        self,
        q_c: torch.Tensor,          # [B, H_f, C_act, d] fp32
        k_c: torch.Tensor,          # [B, H_f, C_act, d] fp32
        v_c: torch.Tensor,          # [B, H_f, C_act, d] fp32
        alpha_base_c: torch.Tensor, # [B, H_f, C_act] fp32
        beta_base_c: torch.Tensor,  # [B, H_f, C_act] fp32
        M_prev: torch.Tensor,       # [B, H_f, d, d] fp32
        S_prev: torch.Tensor,       # [B, H_f] fp32
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Execute one exact causal chunk of `SG-GDN` (identical between `forward()` and `forward_streaming_chunk()`)."""
        tau_a = F.softplus(self.tau_a_raw.float()) + 0.05  # [1, H_f]

        # Zero-extra-read detached Delta-Rule predictive innovation from strictly pre-chunk state M_prev!
        with torch.no_grad():
            v_hat_c = torch.matmul(k_c.detach(), M_prev.detach().transpose(-1, -2))  # [B, H_f, C_act, d]
            diff_v = v_c.detach() - v_hat_c
            rms_scale = torch.sqrt(
                0.5 * (v_c.detach().pow(2).mean(dim=-1) + v_hat_c.pow(2).mean(dim=-1)) + 1e-6
            )
            z_t = 2.0 * torch.sqrt(diff_v.pow(2).mean(dim=-1) + 1e-8) / (rms_scale + 1e-4)
            v_hat_norm2 = v_hat_c.pow(2).sum(dim=-1)

        # Differentiable confidence weight a_t -> tau_a_raw gets crisp gradients!
        a_t = v_hat_norm2 / (v_hat_norm2 + tau_a.pow(2).unsqueeze(-1))

        # Causal Huber-CUSUM + modulated plasticity gates
        S_seq, S_next, g_reset, u_out = self.step_fast_huber_cusum(z_t, a_t, S_prev)
        alpha_tilde, beta_tilde = self.modulate_fast_gates(alpha_base_c, beta_base_c, g_reset, u_out)
        log_a_tilde = torch.log(alpha_tilde)

        y_c, M_next = GatedDeltaNetFastLayer._wy_chunkwise(
            q_c.unsqueeze(2),
            k_c.unsqueeze(2),
            v_c.unsqueeze(2),
            log_a_tilde.unsqueeze(2),
            beta_tilde.unsqueeze(2),
            M_prev,
        )
        return y_c, M_next, S_seq, S_next, g_reset, u_out, alpha_tilde, beta_tilde

    def _forward_fast(self, u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, _ = u.shape
        Hf, d = self.n_fast_heads, self.head_dim
        C = self.chunk_size

        q = self.q_fast_proj(u)
        k = self.k_fast_proj(u)
        v = self.v_fast_proj(u)
        if self.q_conv is not None:
            q = self.q_conv(q)
            k = self.k_conv(k)
            v = self.v_conv(v)
        else:
            q, k, v = F.silu(q), F.silu(k), F.silu(v)
        g = F.silu(self.g_fast_proj(u))

        q_f = F.normalize(q.view(B, T, Hf, d).transpose(1, 2).float(), p=2, dim=-1, eps=1e-5)
        k_f = F.normalize(k.view(B, T, Hf, d).transpose(1, 2).float(), p=2, dim=-1, eps=1e-5)
        v_f = v.view(B, T, Hf, d).transpose(1, 2).float()
        alpha_base = torch.sigmoid(self.decay_fast_proj(u).transpose(1, 2).float())
        beta_base = 2.0 * torch.sigmoid(self.beta_fast_proj(u).transpose(1, 2).float())

        M = torch.zeros(B, Hf, d, d, dtype=torch.float32, device=u.device)
        S = torch.zeros(B, Hf, dtype=torch.float32, device=u.device)

        ys: list[torch.Tensor] = []
        s_list: list[torch.Tensor] = []
        gr_list: list[torch.Tensor] = []
        uo_list: list[torch.Tensor] = []
        at_list: list[torch.Tensor] = []
        bt_list: list[torch.Tensor] = []

        for start in range(0, T, C):
            end = min(T, start + C)
            y_c, M, S_c, S, gr_c, uo_c, at_c, bt_c = self._step_fast_chunk(
                q_f[:, :, start:end, :],
                k_f[:, :, start:end, :],
                v_f[:, :, start:end, :],
                alpha_base[:, :, start:end],
                beta_base[:, :, start:end],
                M,
                S,
            )
            ys.append(y_c)
            s_list.append(S_c)
            gr_list.append(gr_c)
            uo_list.append(uo_c)
            at_list.append(at_c)
            bt_list.append(bt_c)

        y_all = torch.cat(ys, dim=2).to(u.dtype)
        g_reset_all = torch.cat(gr_list, dim=-1)
        u_out_all = torch.cat(uo_list, dim=-1)

        self._last_fast_cusum_S = torch.cat(s_list, dim=-1).detach()
        self._last_fast_g_reset = g_reset_all.detach()
        self._last_fast_u_out = u_out_all.detach()
        self._last_alpha_tilde = torch.cat(at_list, dim=-1).detach()
        self._last_beta_tilde = torch.cat(bt_list, dim=-1).detach()

        y_out = self.o_norm_fast(y_all).transpose(1, 2).contiguous().view(B, T, self.d_fast)
        return y_out * g, g_reset_all.detach().mean(dim=1, keepdim=True), u_out_all.detach().mean(dim=1, keepdim=True)

    @torch.no_grad()
    def _forward_fast_streaming(
        self, u_chunk: torch.Tensor, fast_state: dict[str, Any]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        B, C_act, _ = u_chunk.shape
        Hf, d = self.n_fast_heads, self.head_dim

        q = self.q_fast_proj(u_chunk)
        k = self.k_fast_proj(u_chunk)
        v = self.v_fast_proj(u_chunk)
        new_st = dict(fast_state)
        if self.q_conv is not None:
            q, new_st["qc"] = self.q_conv.forward_streaming_chunk(q, fast_state["qc"])
            k, new_st["kc"] = self.k_conv.forward_streaming_chunk(k, fast_state["kc"])
            v, new_st["vc"] = self.v_conv.forward_streaming_chunk(v, fast_state["vc"])
        else:
            q, k, v = F.silu(q), F.silu(k), F.silu(v)
        g = F.silu(self.g_fast_proj(u_chunk))

        q_f = F.normalize(q.view(B, C_act, Hf, d).transpose(1, 2).float(), p=2, dim=-1, eps=1e-5)
        k_f = F.normalize(k.view(B, C_act, Hf, d).transpose(1, 2).float(), p=2, dim=-1, eps=1e-5)
        v_f = v.view(B, C_act, Hf, d).transpose(1, 2).float()
        alpha_base = torch.sigmoid(self.decay_fast_proj(u_chunk).transpose(1, 2).float())
        beta_base = 2.0 * torch.sigmoid(self.beta_fast_proj(u_chunk).transpose(1, 2).float())

        y_c, M_next, S_c, S_next, gr_c, uo_c, at_c, bt_c = self._step_fast_chunk(
            q_f, k_f, v_f, alpha_base, beta_base, fast_state["M"], fast_state["cusum_S_fast"]
        )
        new_st["M"] = M_next
        new_st["cusum_S_fast"] = S_next

        self._last_fast_cusum_S = S_c.detach()
        self._last_fast_g_reset = gr_c.detach()
        self._last_fast_u_out = uo_c.detach()
        self._last_alpha_tilde = at_c.detach()
        self._last_beta_tilde = bt_c.detach()

        y_out = self.o_norm_fast(y_c.to(u_chunk.dtype)).transpose(1, 2).contiguous().view(B, C_act, self.d_fast)
        return y_out * g, gr_c.detach().mean(dim=1, keepdim=True), uo_c.detach().mean(dim=1, keepdim=True), new_st

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        y_fast, g_reset_mean, u_out_mean = self._forward_fast(u)
        y_slow = self.slow_epi.forward_with_fast_signals(u, g_reset_mean, u_out_mean)
        return self.o_proj(torch.cat([y_fast, y_slow], dim=-1))

    @torch.no_grad()
    def forward_streaming_chunk(
        self, u_chunk: torch.Tensor, state: SGFastSlowState
    ) -> tuple[torch.Tensor, SGFastSlowState]:
        y_fast, gr_mean, uo_mean, new_fast = self._forward_fast_streaming(u_chunk, state.fast_state)
        y_slow, new_slow = self.slow_epi.forward_streaming_chunk(u_chunk, gr_mean, uo_mean, state.slow_state)
        out = self.o_proj(torch.cat([y_fast, y_slow], dim=-1))
        return out, SGFastSlowState(fast_state=new_fast, slow_state=new_slow)


# ---------------------------------------------------------------------------
# Stage A2 Unified Block & Sequence LM (for `sg_fast_slow`, matching TrackASequenceLM API!)
# ---------------------------------------------------------------------------

class Stage2SGFastSlowBlock(nn.Module):
    def __init__(self, mixer_type: str, cfg: Stage2ModelConfig, *, d_ff: int) -> None:
        super().__init__()
        self.mixer_type = mixer_type
        self.cfg = cfg
        self.norm1 = nn.RMSNorm(cfg.d_model)
        eff_m = cfg.effective_epi_bank_size
        if mixer_type == "swa":
            self.mixer: nn.Module = GatedCausalAttention(
                cfg.d_model, cfg.n_heads, window_size=cfg.window_size, rope_theta=cfg.rope_theta, use_rope=True
            )
        elif mixer_type == "sg_fast_slow":
            self.mixer = SurpriseGatedFastSlowLayer(
                cfg.d_model,
                cfg.n_heads,
                chunk_size=cfg.chunk_size,
                epi_bank_size=eff_m,
                epi_write_thresh=cfg.epi_write_thresh,
                short_conv_k=cfg.short_conv_k,
                p_tight=cfg.p_tight,
                noise_std=cfg.noise_std,
                m_lo_frac=cfg.m_lo_frac,
            )
        else:
            raise ValueError(f"Unsupported Stage2SGFastSlowBlock mixer_type {mixer_type!r}")
        self.norm2 = nn.RMSNorm(cfg.d_model)
        self.ffn = SwiGLU(cfg.d_model, d_ff)

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype, *, max_seq_len: int | None = None) -> Any:
        if self.mixer_type == "swa":
            return None
        return self.mixer.init_state(batch_size, device, dtype)

    def state_floats(self, batch_size: int = 1, *, seq_len: int = 256) -> int:
        B = int(batch_size)
        if self.mixer_type == "swa":
            keep = min(int(seq_len), max(0, self.cfg.window_size - 1))
            return 2 * B * self.cfg.n_heads * keep * self.cfg.head_dim
        return self.mixer.state_floats(B)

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


class Stage2SGFastSlowLM(nn.Module):
    """Causal Sequence LM for 7th Arm `sg_fast_slow`, sharing identical init & streaming API with `TrackASequenceLM`."""

    def __init__(self, cfg: Stage2ModelConfig) -> None:
        super().__init__()
        self.arch = "sg_fast_slow"
        self.cfg = cfg

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        d_ff = int(round(cfg.d_model * cfg.ffn_mult / 16.0)) * 16
        schedule = ["swa" if (i % 2 == 0) else "sg_fast_slow" for i in range(cfg.n_layers)]
        self.blocks = nn.ModuleList([Stage2SGFastSlowBlock(mt, cfg, d_ff=d_ff) for mt in schedule])
        self.final_norm = nn.RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

        # Identical N(0, 0.02) + 1/sqrt(2L) residual scaling across ALL 7 arms!
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        if not cfg.tie_embeddings:
            nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)
        res_scale = 1.0 / math.sqrt(2.0 * float(cfg.n_layers))
        for blk in self.blocks:
            for m in blk.ffn.modules():
                if isinstance(m, nn.Linear):
                    nn.init.normal_(m.weight, mean=0.0, std=0.02)
            for m in blk.mixer.modules():
                if isinstance(m, nn.Linear):
                    nn.init.normal_(m.weight, mean=0.0, std=0.02)
            o_proj = getattr(blk.mixer, "o_proj", None)
            if o_proj is not None:
                nn.init.normal_(o_proj.weight, mean=0.0, std=0.02 * res_scale)
            nn.init.normal_(blk.ffn.w_down.weight, mean=0.0, std=0.02 * res_scale)

    def num_parameters(self, *, exclude_embeddings: bool = False) -> int:
        if exclude_embeddings:
            emb_ids = {id(self.tok_emb.weight), id(self.lm_head.weight)}
            return sum(p.numel() for p in self.parameters() if p.requires_grad and id(p) not in emb_ids)
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def state_floats_breakdown(self, batch_size: int = 1, *, seq_len: int = 256) -> dict[str, int]:
        attn_kv = 0
        mem_layers = 0
        for blk in self.blocks:
            sf = blk.state_floats(batch_size=batch_size, seq_len=seq_len)
            if blk.mixer_type == "swa":
                attn_kv += sf
            else:
                mem_layers += sf
        return {"total": attn_kv + mem_layers, "memory_layers": mem_layers, "attn_kv_cache": attn_kv}

    def state_floats(self, batch_size: int = 1, *, seq_len: int = 256) -> int:
        return self.state_floats_breakdown(batch_size=batch_size, seq_len=seq_len)["total"]

    def set_capacity_scale(self, scale: float) -> None:
        for blk in self.blocks:
            if hasattr(blk.mixer, "set_capacity_scale"):
                blk.mixer.set_capacity_scale(scale)

    def aux_probe_loss(self) -> torch.Tensor:
        losses = [blk.mixer.aux_probe_loss() for blk in self.blocks if hasattr(blk.mixer, "aux_probe_loss")]
        return sum(losses) / float(len(losses)) if losses else self.tok_emb.weight.new_zeros(())

    def get_last_surprise_signals(self) -> dict[int, dict[str, torch.Tensor | None]]:
        return {
            li: blk.mixer.get_last_surprise_signals()
            for li, blk in enumerate(self.blocks)
            if hasattr(blk.mixer, "get_last_surprise_signals")
        }

    def probe_parameter_names(self) -> set[str]:
        return {name for name, _ in self.named_parameters() if "local_probe." in name}

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(tokens)
        for blk in self.blocks:
            x = blk(x)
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
        return clone_stage2_state_tree(state)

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
            x = self.tok_emb(tokens_chunk[:, start:end])
            for li, blk in enumerate(self.blocks):
                x, cur_state[li] = blk.forward_streaming_chunk(x, cur_state[li])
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


def build_stage2_model(
    arch: str,
    cfg: Stage2ModelConfig | None = None,
    **overrides: Any,
) -> TrackASequenceLM | Stage2SGFastSlowLM:
    """Build any of the 7 Stage A2 architectures (`6` frozen Stage A1 arms + `sg_fast_slow`)."""
    if cfg is None:
        cfg = Stage2ModelConfig(**overrides)
    elif overrides:
        base = {f.name: getattr(cfg, f.name) for f in cfg.__dataclass_fields__.values()}
        base.update(overrides)
        cfg = Stage2ModelConfig(**base)
    if arch == "sg_fast_slow":
        return Stage2SGFastSlowLM(cfg)
    if arch in TRACK_A_ARCHS:
        return build_track_a_model(arch, cfg.to_track_a_config())
    raise ValueError(f"Unknown Stage A2 arch {arch!r}; choose from {STAGE2_ARCHS}")


__all__ = [
    "STAGE2_ARCHS",
    "Stage2ModelConfig",
    "PatchedArchivalState",
    "SGFastSlowState",
    "PatchedArchivalEpisodicBranch",
    "SurpriseGatedFastSlowLayer",
    "Stage2SGFastSlowBlock",
    "Stage2SGFastSlowLM",
    "build_stage2_model",
    "clone_stage2_state_tree",
    "count_stage2_live_state_floats",
    "split_track_a_weight_decay_params",
    "clip_track_a_gradients",
]
