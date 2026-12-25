"""A11 Action-Conditioned Entity World Model, Fast Online Dynamics Corrector & Latent Planner.

Brings the core architecture of `A6` (Model-Based Action-Conditioned Latent Dynamics +
Surprise-Gated Closed-Form Fast Dynamics Corrector + Differentiable/Test-Time Latent Value
Imagination) onto real Slay the Spire 2 (`sts2_rs`, strict `no-SL`) within a frugal parameter
budget (`~64K` at `d=96, imag_steps=1`, `~80K` at `d=96, imag_steps=2`, keeping total `A11`
matched to `1.06M`).

Strict `no-SL` & zero-backprop guarantees:
  1. `EntityWorldModelPlanner` NEVER reads any `PRIV` token or privileged field. Its observable
     latent value heads (`v_imag_combat`, `v_imag_run`) are trained purely by stop-gradient
     distillation from the asymmetric `PRIV` Critic (`v_combat_critic`, `v_run_critic`).
  2. `update_fast_memory` and `record_action` execute strictly under `@torch.no_grad()` using
     closed-form surprise-gated normalized-LMS (`W_p`, `W_z`) and high-surprise 1-shot episodic
     KV memory (`epi_k`, `epi_ep`, `epi_ez`, `epi_w`) — ZERO test-time backprop, ZERO slow-weight
     drift, and 100% fixed-shape GPU tensors (CUDA-Graph & `torch.compile` friendly).
  3. Episode-boundary safety: `update_fast_memory` NEVER computes cross-episode deltas when
     `reset=True`; `reset_memory=True` wipes fast weights per episode, while `reset_memory=False`
     preserves `W_p, W_z, epi_*` across episodes for Zero-Backprop Cross-Episode TTA while still
     clearing `has_prev` at boundaries.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .phys_obs import PHYS_DIM, PHYS_IDX


# =============================================================================
# Domain-Grounded Initial Physical Value Prior (Strictly Learnable!)
# =============================================================================
# Gives immediate physical sensitivity to (+hp, +block, -unblocked, -enemy_hp, +relics)
# at step 0 while remaining a plain learnable `nn.Linear(PHYS_DIM, 1, bias=False)` so PPO
# refines the exact weights end-to-end on real STS2.

_DEFAULT_PHYS_VAL_PRIOR: Final[dict[str, float]] = {
    "R_HP_FRAC": 1.0,
    "R_HP": 0.8,
    "R_MAXHP": 0.5,
    "R_GOLD": 0.2,
    "R_DECK": 0.0,
    "R_DECK_UPG": 0.2,
    "R_RELICS": 0.6,
    "R_POTIONS": 0.2,
    "R_FLOOR": 0.3,
    "R_IN_COMBAT": 0.0,
    "BLOCK": 0.5,
    "ENERGY": 0.1,
    "ROUND": 0.0,
    "N_HAND": 0.05,
    "N_DRAW": 0.0,
    "N_DISC": 0.0,
    "N_EXH": 0.0,
    "INCOMING": -0.4,
    "UNBLOCKED": -1.0,
    "SUM_E_HP": -0.9,
    "SUM_E_BLOCK": -0.3,
    "SUM_E_ALIVE_NORM": -0.6,
    "SUM_E_TOT": -0.4,
}


# =============================================================================
# Fixed-Shape GPU Fast Dynamics Memory State
# =============================================================================


@dataclass
class FastDynamicsMemoryState:
    """Fixed-shape GPU/CPU fast-dynamics memory state for `EntityWorldModelPlanner`.

    Combines:
      - Online closed-form normalized-LMS residual correctors (`W_p`, `W_z`),
      - High-surprise 1-shot episodic KV residual slots (`epi_k`, `epi_ep`, `epi_ez`, `epi_w`),
      - Previous-step prediction anchors (`prev_*`, `has_prev`) and running `ema_surprise`.

    Every tensor has a static shape across rollout steps for CUDA-Graph / `torch.compile` safety.
    """

    W_p: torch.Tensor           # [B, D_k, PHYS_DIM] fp32 — LMS physical residual corrector
    W_z: torch.Tensor           # [B, D_k, D_fast]   fp32 — LMS latent residual corrector
    epi_k: torch.Tensor         # [B, K_slots, D_k]  fp32 — 1-shot episodic residual keys (unit L2)
    epi_ep: torch.Tensor        # [B, K_slots, PHYS_DIM] fp32 — 1-shot physical residuals
    epi_ez: torch.Tensor        # [B, K_slots, D_fast]   fp32 — 1-shot latent residuals
    epi_w: torch.Tensor         # [B, K_slots]       fp32 — slot valid/strength mask (0 = empty)
    epi_ptr: torch.Tensor       # [B]                int64 — ring-buffer write pointer
    prev_phys: torch.Tensor     # [B, PHYS_DIM]      fp32 — physical state at t-1
    prev_h: torch.Tensor        # [B, D]             fp32 — latent state at t-1
    prev_pred_dp: torch.Tensor  # [B, PHYS_DIM]      fp32 — slow predicted dp for chosen action at t-1
    prev_pred_dz: torch.Tensor  # [B, D]             fp32 — slow predicted dz for chosen action at t-1
    prev_key: torch.Tensor      # [B, D_k]           fp32 — normalized key for chosen action at t-1
    has_prev: torch.Tensor      # [B]                bool — True iff prev_* holds a valid same-ep step
    ema_surprise: torch.Tensor  # [B]                fp32 — running EMA of physical surprise

    def detach(self) -> FastDynamicsMemoryState:
        return FastDynamicsMemoryState(
            W_p=self.W_p.detach(),
            W_z=self.W_z.detach(),
            epi_k=self.epi_k.detach(),
            epi_ep=self.epi_ep.detach(),
            epi_ez=self.epi_ez.detach(),
            epi_w=self.epi_w.detach(),
            epi_ptr=self.epi_ptr.detach(),
            prev_phys=self.prev_phys.detach(),
            prev_h=self.prev_h.detach(),
            prev_pred_dp=self.prev_pred_dp.detach(),
            prev_pred_dz=self.prev_pred_dz.detach(),
            prev_key=self.prev_key.detach(),
            has_prev=self.has_prev.detach(),
            ema_surprise=self.ema_surprise.detach(),
        )

    def clone(self) -> FastDynamicsMemoryState:
        return FastDynamicsMemoryState(
            W_p=self.W_p.clone(),
            W_z=self.W_z.clone(),
            epi_k=self.epi_k.clone(),
            epi_ep=self.epi_ep.clone(),
            epi_ez=self.epi_ez.clone(),
            epi_w=self.epi_w.clone(),
            epi_ptr=self.epi_ptr.clone(),
            prev_phys=self.prev_phys.clone(),
            prev_h=self.prev_h.clone(),
            prev_pred_dp=self.prev_pred_dp.clone(),
            prev_pred_dz=self.prev_pred_dz.clone(),
            prev_key=self.prev_key.clone(),
            has_prev=self.has_prev.clone(),
            ema_surprise=self.ema_surprise.clone(),
        )

    def to(self, device: torch.device | str) -> FastDynamicsMemoryState:
        return FastDynamicsMemoryState(
            W_p=self.W_p.to(device),
            W_z=self.W_z.to(device),
            epi_k=self.epi_k.to(device),
            epi_ep=self.epi_ep.to(device),
            epi_ez=self.epi_ez.to(device),
            epi_w=self.epi_w.to(device),
            epi_ptr=self.epi_ptr.to(device),
            prev_phys=self.prev_phys.to(device),
            prev_h=self.prev_h.to(device),
            prev_pred_dp=self.prev_pred_dp.to(device),
            prev_pred_dz=self.prev_pred_dz.to(device),
            prev_key=self.prev_key.to(device),
            has_prev=self.has_prev.to(device),
            ema_surprise=self.ema_surprise.to(device),
        )

    def slice_batch(self, idx: torch.Tensor) -> FastDynamicsMemoryState:
        return FastDynamicsMemoryState(
            W_p=self.W_p[idx],
            W_z=self.W_z[idx],
            epi_k=self.epi_k[idx],
            epi_ep=self.epi_ep[idx],
            epi_ez=self.epi_ez[idx],
            epi_w=self.epi_w[idx],
            epi_ptr=self.epi_ptr[idx],
            prev_phys=self.prev_phys[idx],
            prev_h=self.prev_h[idx],
            prev_pred_dp=self.prev_pred_dp[idx],
            prev_pred_dz=self.prev_pred_dz[idx],
            prev_key=self.prev_key[idx],
            has_prev=self.has_prev[idx],
            ema_surprise=self.ema_surprise[idx],
        )

    def num_fast_floats_per_env(self) -> int:
        B = max(1, int(self.W_p.shape[0]))
        return int(
            (
                self.W_p.numel()
                + self.W_z.numel()
                + self.epi_k.numel()
                + self.epi_ep.numel()
                + self.epi_ez.numel()
                + self.epi_w.numel()
            )
            // B
        )


# =============================================================================
# Imagination Output Contract
# =============================================================================


class A11PlanOut(NamedTuple):
    """Outputs of `EntityWorldModelPlanner.imagine_action_values`."""

    q_imag: torch.Tensor        # [..., A] fp32 imagined action values (invalid slots < min valid)
    q_adv: torch.Tensor         # [..., A] fp32 normalized counterfactual advantage (0 off opt_mask)
    plan_bonus: torch.Tensor    # [..., A] fp32 plan_scale * q_adv (0 off opt_mask)
    pred_dz: torch.Tensor       # [..., A, D] fp32 slow world-model latent delta
    pred_dp: torch.Tensor       # [..., A, PHYS_DIM] fp32 slow world-model physical delta
    pred_r: torch.Tensor        # [..., A] fp32 slow world-model step reward
    v_imag_cur_c: torch.Tensor  # [...] fp32 strictly no-SL observable combat value V_imag_c(h)
    v_imag_cur_r: torch.Tensor  # [...] fp32 strictly no-SL observable run value V_imag_r(h)
    key: torch.Tensor           # [..., A, D_k] fp32 unit-L2 action-state fast memory key
    surprise: torch.Tensor      # [...] fp32 physical surprise tracker


# =============================================================================
# EntityWorldModelPlanner
# =============================================================================


class EntityWorldModelPlanner(nn.Module):
    """A11 Action-Conditioned World Model, Surprise-Gated Fast Corrector & Latent Planner.

    Parameter footprint at `dim=96, head_hidden=80, phys_dim=23, key_dim=32, fast_dim=32`:
      - `imag_steps=1`: ~64K parameters
      - `imag_steps=2`: ~80K parameters
    """

    def __init__(
        self,
        dim: int,
        head_hidden: int = 80,
        phys_dim: int = PHYS_DIM,
        key_dim: int = 32,
        fast_dim: int = 32,
        kv_slots: int = 64,
        imag_steps: int = 1,
        *,
        gamma_imag: float = 0.95,
        surprise_thresh: float = 0.06,
        surprise_scale: float = 0.05,
        eta_base: float = 0.10,
        eta_max: float = 0.85,
        lms_decay: float = 0.995,
        kv_sim_thresh: float = 0.55,
        kv_merge_thresh: float = 0.85,
        err_clip: float = 3.0,
        w_clip: float = 2.5,
        plan_scale_init: float = 0.05,
    ) -> None:
        super().__init__()
        if imag_steps < 1:
            raise ValueError(f"imag_steps must be >= 1, got {imag_steps}")
        if not (0.0 < eta_base <= eta_max < 1.0):
            raise ValueError(f"Expected 0 < eta_base ({eta_base}) <= eta_max ({eta_max}) < 1")

        self.dim = int(dim)
        self.head_hidden = int(head_hidden)
        self.phys_dim = int(phys_dim)
        self.key_dim = int(key_dim)
        self.fast_dim = int(fast_dim)
        self.kv_slots = int(kv_slots)
        self.imag_steps = int(imag_steps)

        self.gamma_imag = float(gamma_imag)
        self.surprise_thresh = float(surprise_thresh)
        self.surprise_scale = float(surprise_scale)
        self.eta_base = float(eta_base)
        self.eta_max = float(eta_max)
        self.lms_decay = float(lms_decay)
        self.kv_sim_thresh = float(kv_sim_thresh)
        self.kv_merge_thresh = float(kv_merge_thresh)
        self.err_clip = float(err_clip)
        self.w_clip = float(w_clip)

        D, H, P, Dk, Df = self.dim, self.head_hidden, self.phys_dim, self.key_dim, self.fast_dim

        # ── 1. Action-Conditioned Slow World Model ─────────────────────────────
        self.W_opt = nn.Linear(D, H, bias=True)
        self.W_state = nn.Linear(D, H, bias=False)
        self.W_kind = nn.Linear(D, H, bias=False)
        self.u_norm = nn.RMSNorm(H)
        self.u_res = nn.Linear(H, H, bias=True)

        self.head_dz = nn.Linear(H, D, bias=True)
        self.head_dp = nn.Linear(H, P, bias=True)
        self.head_r = nn.Linear(H, 1, bias=True)

        # ── 2. Fast Residual Memory Projections & Controllable Ablation Knobs ──
        self.key_proj = nn.Linear(H, Dk, bias=False)
        self.down_z = nn.Linear(D, Df, bias=False)
        self.up_z = nn.Linear(Df, D, bias=False)

        # Learnable KV cosine sharpness: tau = softplus(kv_tau_raw) + 4.0 (~12.0 at init)
        self.kv_tau_raw = nn.Parameter(torch.tensor([8.0], dtype=torch.float32))
        # Learnable fast-residual gain (starts at exact 1.0 for immediate 1-shot override!)
        self.fast_gain = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
        # Controllable ablation buffer (0.0 disables all fast residuals; 1.0 = full fast memory)
        self.register_buffer("fast_scale", torch.tensor(1.0, dtype=torch.float32))

        # ── 3. Latent Rollout Normalization & Optional 2nd-Step Dynamics ───────
        self.z_norm = nn.RMSNorm(D)
        if self.imag_steps >= 2:
            self.step2_fc1 = nn.Linear(D, H, bias=True)
            self.step2_fc2 = nn.Linear(H, D, bias=True)
            # sigmoid(-2.0) ≈ 0.12 so step 2 starts gentle yet receives immediate gradients
            self.step2_gate = nn.Parameter(torch.full((D,), -2.0, dtype=torch.float32))
        else:
            self.step2_fc1 = None
            self.step2_fc2 = None
            self.step2_gate = None

        # ── 4. Strictly `no-SL` Observable Value Heads & Physical Consequence Head
        self.v_norm = nn.RMSNorm(D)
        self.v_combat_net = nn.Sequential(
            nn.Linear(D, H, bias=True),
            nn.SiLU(),
            nn.Linear(H, 1, bias=True),
        )
        self.v_run_net = nn.Sequential(
            nn.Linear(D, H, bias=True),
            nn.SiLU(),
            nn.Linear(H, 1, bias=True),
        )
        self.phys_val_w = nn.Linear(P, 1, bias=False)

        # Small-init learnable plan bonus scale + controllable ablation multiplier
        self.plan_scale = nn.Parameter(torch.tensor(float(plan_scale_init), dtype=torch.float32))
        self.register_buffer("plan_mult", torch.tensor(1.0, dtype=torch.float32))
        # Non-persistent test-time override (NaN = use learned plan_scale * plan_mult).
        # persistent=False guarantees 100% strict=True checkpoint backward compatibility.
        self.register_buffer(
            "plan_override", torch.tensor(float("nan"), dtype=torch.float32), persistent=False
        )

        self._init_weights()

    def _init_weights(self) -> None:
        with torch.no_grad():
            # Small-init residual refinement & world-model heads for step-0 stability
            nn.init.normal_(self.u_res.weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.u_res.bias)

            nn.init.normal_(self.head_dz.weight, mean=0.0, std=0.01)
            nn.init.zeros_(self.head_dz.bias)
            nn.init.normal_(self.head_dp.weight, mean=0.0, std=0.01)
            nn.init.zeros_(self.head_dp.bias)
            nn.init.normal_(self.head_r.weight, mean=0.0, std=0.005)
            nn.init.zeros_(self.head_r.bias)

            # Orthonormal bottleneck (up_z(down_z(v)) is an exact orthogonal projection at init!)
            nn.init.orthogonal_(self.key_proj.weight)
            nn.init.orthogonal_(self.down_z.weight)
            self.up_z.weight.copy_(self.down_z.weight.t())

            if self.step2_fc2 is not None:
                nn.init.normal_(self.step2_fc2.weight, mean=0.0, std=0.01)
                nn.init.zeros_(self.step2_fc2.bias)

            # Small-init value heads (near-zero output at init, non-zero step-1 grads everywhere)
            for net in (self.v_combat_net, self.v_run_net):
                last = net[-1]
                assert isinstance(last, nn.Linear)
                nn.init.normal_(last.weight, mean=0.0, std=0.01)
                nn.init.zeros_(last.bias)

            # Physically grounded learnable prior on phys_val_w (when phys_dim == PHYS_DIM)
            if self.phys_dim == PHYS_DIM:
                prior = torch.zeros(PHYS_DIM, dtype=torch.float32)
                for name, val in _DEFAULT_PHYS_VAL_PRIOR.items():
                    prior[PHYS_IDX[name]] = float(val)
                self.phys_val_w.weight.copy_(prior.unsqueeze(0))
            else:
                nn.init.normal_(self.phys_val_w.weight, mean=0.0, std=0.1)

    # ── Controllable Ablation & Introspection Helpers ──────────────────────────

    def set_fast_scale(self, scale: float) -> None:
        """Set controllable fast-residual scale (`0.0` = slow-only ablation, `1.0` = full fast)."""
        self.fast_scale.fill_(float(max(0.0, scale)))

    def set_plan_scale(self, mult: float) -> None:
        """Set controllable planning-bonus multiplier (`0.0` = policy-only ablation, `1.0` = on)."""
        self.plan_mult.fill_(float(max(0.0, mult)))

    def set_plan_override(self, value: float | None) -> None:
        """Force an explicit effective planning weight at test time without altering parameters.

        Pass `None` to restore the learned `plan_mult * 2 * tanh(0.5 * plan_scale)`.
        """
        if value is None:
            self.plan_override.fill_(float("nan"))
        else:
            self.plan_override.fill_(float(value))

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def param_breakdown(self) -> dict[str, int]:
        def _n(m: nn.Module | nn.Parameter | None) -> int:
            if m is None:
                return 0
            if isinstance(m, nn.Parameter):
                return m.numel()
            return sum(p.numel() for p in m.parameters())

        slow_dyn = (
            _n(self.W_opt)
            + _n(self.W_state)
            + _n(self.W_kind)
            + _n(self.u_norm)
            + _n(self.u_res)
            + _n(self.head_dz)
            + _n(self.head_dp)
            + _n(self.head_r)
        )
        fast_proj = (
            _n(self.key_proj)
            + _n(self.down_z)
            + _n(self.up_z)
            + _n(self.kv_tau_raw)
            + _n(self.fast_gain)
        )
        rollout_step2 = _n(self.z_norm) + _n(self.step2_fc1) + _n(self.step2_fc2) + _n(self.step2_gate)
        imag_val = (
            _n(self.v_norm)
            + _n(self.v_combat_net)
            + _n(self.v_run_net)
            + _n(self.phys_val_w)
            + _n(self.plan_scale)
        )
        return {
            "slow_dynamics": slow_dyn,
            "fast_projections": fast_proj,
            "rollout_step2": rollout_step2,
            "imag_value": imag_val,
            "total": self.num_parameters(),
        }

    def init_memory(self, batch_size: int, device: torch.device | str) -> FastDynamicsMemoryState:
        """Allocate a fresh zeroed fixed-shape `FastDynamicsMemoryState` for `batch_size` envs."""
        dev = torch.device(device)
        B = int(batch_size)
        D, P, Dk, Df, K = self.dim, self.phys_dim, self.key_dim, self.fast_dim, self.kv_slots
        return FastDynamicsMemoryState(
            W_p=torch.zeros((B, Dk, P), dtype=torch.float32, device=dev),
            W_z=torch.zeros((B, Dk, Df), dtype=torch.float32, device=dev),
            epi_k=torch.zeros((B, K, Dk), dtype=torch.float32, device=dev),
            epi_ep=torch.zeros((B, K, P), dtype=torch.float32, device=dev),
            epi_ez=torch.zeros((B, K, Df), dtype=torch.float32, device=dev),
            epi_w=torch.zeros((B, K), dtype=torch.float32, device=dev),
            epi_ptr=torch.zeros((B,), dtype=torch.int64, device=dev),
            prev_phys=torch.zeros((B, P), dtype=torch.float32, device=dev),
            prev_h=torch.zeros((B, D), dtype=torch.float32, device=dev),
            prev_pred_dp=torch.zeros((B, P), dtype=torch.float32, device=dev),
            prev_pred_dz=torch.zeros((B, D), dtype=torch.float32, device=dev),
            prev_key=torch.zeros((B, Dk), dtype=torch.float32, device=dev),
            has_prev=torch.zeros((B,), dtype=torch.bool, device=dev),
            ema_surprise=torch.zeros((B,), dtype=torch.float32, device=dev),
        )

    # ── 1. Action-Conditioned Slow World Model ─────────────────────────────────

    def slow_dynamics(
        self,
        h_state: torch.Tensor,  # [..., D]
        h_opts: torch.Tensor,   # [..., A, D]
        e_kind: torch.Tensor,   # [..., A, D]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute slow world-model predictions `(pred_dz, pred_dp, pred_r, key)` in fp32."""
        with torch.autocast(h_state.device.type, enabled=False):
            hs = h_state.float()
            ho = h_opts.float()
            ek = e_kind.float()
            u0 = F.silu(self.W_opt(ho) + self.W_state(hs).unsqueeze(-2) + self.W_kind(ek))
            u = u0 + self.u_res(F.silu(self.u_norm(u0)))
            pred_dz = self.head_dz(u)
            pred_dp = self.head_dp(u)
            pred_r = self.head_r(u).squeeze(-1)
            k_raw = self.key_proj(u)
            key = F.normalize(k_raw - k_raw.mean(dim=-1, keepdim=True), dim=-1, eps=1e-6)
        return pred_dz, pred_dp, pred_r, key

    # ── 2. Fast Online Residual Readout ────────────────────────────────────────

    def read_fast_residual(
        self,
        key: torch.Tensor,                           # [B, A, D_k], [B, L, A, D_k], or [B, D_k]
        mem_state: FastDynamicsMemoryState | None,
        *,
        fast_scale: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Read `(corr_dp [..., PHYS_DIM], corr_dz [..., D])` from linear LMS + 1-shot KV memory.

        Empty or unmatched KV queries (`max_sim <= kv_sim_thresh`) receive exact zero KV weight,
        falling back cleanly to smooth linear generalization from `(W_p, W_z)`. When `mem_state`
        is `None` or `fast_scale == 0.0`, returns exact zeros.
        """
        lead_shape = key.shape[:-1]
        if mem_state is None:
            return (
                key.new_zeros((*lead_shape, self.phys_dim), dtype=torch.float32),
                key.new_zeros((*lead_shape, self.dim), dtype=torch.float32),
            )
        if fast_scale is not None and float(fast_scale) == 0.0:
            return (
                key.new_zeros((*lead_shape, self.phys_dim), dtype=torch.float32),
                key.new_zeros((*lead_shape, self.dim), dtype=torch.float32),
            )

        with torch.autocast(key.device.type, enabled=False):
            k = key.float()
            squeezed_2d = False
            if k.ndim == 2:
                k = k.unsqueeze(1)  # [B, 1, D_k]
                squeezed_2d = True

            W_p = mem_state.W_p.detach().float()         # [B, D_k, P]
            W_z = mem_state.W_z.detach().float()         # [B, D_k, D_fast]
            epi_k = mem_state.epi_k.detach().float()     # [B, K, D_k]
            epi_ep = mem_state.epi_ep.detach().float()   # [B, K, P]
            epi_ez = mem_state.epi_ez.detach().float()   # [B, K, D_fast]
            epi_w = mem_state.epi_w.detach().float()     # [B, K]

            if k.ndim == 4:
                # [B, L, A, D_k] -> broadcast per-env fast memory along time axis L
                W_p = W_p.unsqueeze(1)
                W_z = W_z.unsqueeze(1)
                epi_k = epi_k.unsqueeze(1)
                epi_ep = epi_ep.unsqueeze(1)
                epi_ez = epi_ez.unsqueeze(1)
                epi_w = epi_w.unsqueeze(1)
            elif k.ndim != 3:
                raise ValueError(f"Expected key with 2, 3, or 4 dims, got shape {tuple(key.shape)}")

            # 2a. Linear LMS residual readout
            dp_lin = torch.matmul(k, W_p)          # [..., A, P]
            dz_fast_lin = torch.matmul(k, W_z)     # [..., A, D_fast]

            # 2b. High-surprise 1-shot KV residual readout (NaN-free on empty bank!)
            slot_valid = (epi_w > 0.0).unsqueeze(-2)              # [..., 1, K]
            any_valid = slot_valid.any(dim=-1, keepdim=True)      # [..., 1, 1]
            sim = torch.matmul(k, epi_k.transpose(-1, -2))        # [..., A, K]

            sim_valid = torch.where(slot_valid, sim, torch.full_like(sim, -1.0))
            max_sim = sim_valid.max(dim=-1, keepdim=True).values  # [..., A, 1]

            tau = F.softplus(self.kv_tau_raw).float() + 4.0
            log_w = torch.log(epi_w.clamp(min=1e-6)).unsqueeze(-2)  # [..., 1, K]
            logits = torch.where(slot_valid, tau * sim + log_w, torch.full_like(sim, -1e4))
            # Shift by max over slots so softmax never overflows/NaNs even when all invalid
            logits = logits - logits.max(dim=-1, keepdim=True).values
            attn = torch.softmax(logits, dim=-1) * slot_valid.float()
            attn = attn / attn.sum(dim=-1, keepdim=True).clamp(min=1e-6)
            attn = attn * any_valid.float()

            # Exact-zero gate when bank is empty OR max_sim <= kv_sim_thresh
            sim_excess = (max_sim - self.kv_sim_thresh).clamp(min=0.0)
            kv_gate = (sim_excess / max(1.0 - self.kv_sim_thresh, 1e-4)).clamp(max=1.0)
            kv_gate = kv_gate * any_valid.float()                 # [..., A, 1]

            dp_kv = torch.matmul(attn, epi_ep)                    # [..., A, P]
            dz_fast_kv = torch.matmul(attn, epi_ez)               # [..., A, D_fast]

            # Convex blend avoids double-counting overshoot on exact 1-shot revisits!
            dp_fast = kv_gate * dp_kv + (1.0 - kv_gate) * dp_lin
            dz_fast = kv_gate * dz_fast_kv + (1.0 - kv_gate) * dz_fast_lin

            # Scale by controllable fast_scale * learnable bounded fast_gain
            scale_buf = (
                torch.as_tensor(float(fast_scale), dtype=torch.float32, device=k.device)
                if fast_scale is not None
                else self.fast_scale.float()
            )
            eff_scale = scale_buf * self.fast_gain.float().clamp(0.0, 2.0)

            corr_dp = eff_scale * dp_fast
            corr_dz = eff_scale * self.up_z(dz_fast)

            if squeezed_2d:
                corr_dp = corr_dp.squeeze(1)
                corr_dz = corr_dz.squeeze(1)
        return corr_dp, corr_dz

    # ── 3. Closed-Form Zero-Backprop Online Fast Memory Update ─────────────────

    @torch.no_grad()
    def update_fast_memory(
        self,
        mem_state: FastDynamicsMemoryState,
        cur_phys: torch.Tensor,                 # [B, PHYS_DIM]
        cur_h: torch.Tensor,                    # [B, D]
        reset: torch.Tensor | None = None,      # [B] bool (True at start of new episode)
        *,
        reset_memory: bool = True,
        inplace: bool = False,
    ) -> tuple[FastDynamicsMemoryState, torch.Tensor]:
        """Closed-form surprise-gated normalized-LMS + 1-shot KV update (ZERO backprop!).

        Args:
            mem_state: Current per-environment `FastDynamicsMemoryState`.
            cur_phys: Current observable physical state `[B, PHYS_DIM]`.
            cur_h: Current trunk latent state `[B, D]`.
            reset: Optional `[B]` bool mask indicating an episode boundary since the last step.
            reset_memory: If `True`, resets `W_p, W_z, epi_*, ema_surprise` on `reset=True` envs.
                If `False`, keeps learned fast weights across episodes for Zero-Backprop
                Cross-Episode TTA while STILL blocking cross-episode transition deltas and
                clearing `has_prev`!
            inplace: If `True`, mutates `mem_state` tensors in place (zero allocation for CUDA
                Graph capture); if `False`, returns a fresh `FastDynamicsMemoryState`.

        Returns:
            `(next_mem_state, surprise)` where `surprise` is `[B]` fp32 (`0.0` on reset / no-prev).
        """
        dev = cur_phys.device
        B = cur_phys.shape[0]
        K = self.kv_slots

        rst = (
            reset.bool().to(dev)
            if reset is not None
            else torch.zeros((B,), dtype=torch.bool, device=dev)
        )
        cp = cur_phys.detach().float()
        ch = cur_h.detach().float()

        W_p = mem_state.W_p.detach().float()
        W_z = mem_state.W_z.detach().float()
        epi_k = mem_state.epi_k.detach().float()
        epi_ep = mem_state.epi_ep.detach().float()
        epi_ez = mem_state.epi_ez.detach().float()
        epi_w = mem_state.epi_w.detach().float()
        epi_ptr = mem_state.epi_ptr.detach().long()
        ema_surp = mem_state.ema_surprise.detach().float()

        # Episode-done memory reset (only when reset_memory=True; TTA keeps W_p, W_z, epi_*!)
        if reset_memory:
            keep_mem = (~rst).float()
            W_p = W_p * keep_mem[:, None, None]
            W_z = W_z * keep_mem[:, None, None]
            epi_k = epi_k * keep_mem[:, None, None]
            epi_ep = epi_ep * keep_mem[:, None, None]
            epi_ez = epi_ez * keep_mem[:, None, None]
            epi_w = epi_w * keep_mem[:, None]
            epi_ptr = torch.where(rst, torch.zeros_like(epi_ptr), epi_ptr)
            ema_surp = ema_surp * keep_mem

        # Only update on valid same-episode transitions (never across episode boundaries!)
        valid_upd = mem_state.has_prev.bool() & (~rst)  # [B]
        valid_f = valid_upd.float()                     # [B]

        # Observed transition & slow prediction errors
        actual_dp = cp - mem_state.prev_phys.detach().float()
        actual_dz = ch - mem_state.prev_h.detach().float()
        err_p = (actual_dp - mem_state.prev_pred_dp.detach().float()) * valid_f[:, None]
        err_z = self.down_z(actual_dz - mem_state.prev_pred_dz.detach().float()) * valid_f[:, None]

        # Physical RMS surprise: s = sqrt(mean(err_p^2)) (exact 0 where ~valid_upd)
        surprise = err_p.pow(2).mean(dim=-1).sqrt() * valid_f  # [B]

        err_p_c = err_p.clamp(-self.err_clip, self.err_clip)
        err_z_c = err_z.clamp(-self.err_clip, self.err_clip)

        # Read pre-update fast prediction at prev_key (used for smart KV merge alpha)
        prev_key = mem_state.prev_key.detach().float()  # [B, D_k]
        prev_fast_dp, _ = self.read_fast_residual(
            prev_key.unsqueeze(1), mem_state, fast_scale=1.0
        )
        innov_surp = (
            (err_p_c - prev_fast_dp.squeeze(1)).pow(2).mean(dim=-1).sqrt() * valid_f
        )

        # ── 3a. Surprise-Gated Normalized-LMS Delta Rule for (W_p, W_z) ────────
        surp_gate = surprise / (surprise + self.surprise_scale)
        eta = (self.eta_base + (self.eta_max - self.eta_base) * surp_gate) * valid_f  # [B]
        k_norm_sq = prev_key.pow(2).sum(dim=-1).clamp(min=1e-6)                       # [B]

        pred_lin_p = torch.bmm(prev_key.unsqueeze(1), W_p).squeeze(1)                 # [B, P]
        pred_lin_z = torch.bmm(prev_key.unsqueeze(1), W_z).squeeze(1)                 # [B, D_fast]
        innov_p = (err_p_c - pred_lin_p).clamp(-self.err_clip, self.err_clip)
        innov_z = (err_z_c - pred_lin_z).clamp(-self.err_clip, self.err_clip)

        step_scale = (eta / k_norm_sq)[:, None, None]
        W_p_cand = self.lms_decay * W_p + step_scale * torch.bmm(
            prev_key.unsqueeze(2), innov_p.unsqueeze(1)
        )
        W_z_cand = self.lms_decay * W_z + step_scale * torch.bmm(
            prev_key.unsqueeze(2), innov_z.unsqueeze(1)
        )
        W_p_next = torch.where(valid_upd[:, None, None], W_p_cand, W_p).clamp(
            -self.w_clip, self.w_clip
        )
        W_z_next = torch.where(valid_upd[:, None, None], W_z_cand, W_z).clamp(
            -self.w_clip, self.w_clip
        )

        # ── 3b. High-Surprise 1-Shot Episodic KV Write (Only when s > thresh!) ─
        high_surp = valid_upd & (surprise > self.surprise_thresh)                     # [B]
        sim_slots = torch.einsum("bd,bkd->bk", prev_key, epi_k)                       # [B, K]
        slot_valid = epi_w > 0.0                                                      # [B, K]
        sim_valid = torch.where(slot_valid, sim_slots, torch.full_like(sim_slots, -2.0))
        best_sim, best_idx = sim_valid.max(dim=-1)                                    # [B], [B]
        has_match = best_sim >= self.kv_merge_thresh                                  # [B]

        target_slot = torch.where(has_match, best_idx, epi_ptr)                       # [B]
        slot_range = torch.arange(K, device=dev, dtype=torch.int64)[None, :]          # [1, K]
        is_target = slot_range == target_slot[:, None]                                # [B, K]

        # Fresh write uses alpha=1.0 (instant 1-shot!); matched revisit uses fast alpha on
        # rule reversal (innov_surp > thresh) or 0.5 EMA denoising otherwise!
        match_alpha = torch.where(innov_surp > self.surprise_thresh, 0.85, 0.50)
        alpha_val = torch.where(has_match, match_alpha, torch.ones_like(match_alpha))
        alpha_key = torch.where(has_match, torch.full_like(match_alpha, 0.20), torch.ones_like(match_alpha))

        write_mask = is_target & high_surp[:, None]                                   # [B, K]
        wm_f = write_mask.float()
        av = (alpha_val[:, None] * wm_f).unsqueeze(-1)                                # [B, K, 1]
        ak = (alpha_key[:, None] * wm_f).unsqueeze(-1)                                # [B, K, 1]

        merged_k = F.normalize(
            (1.0 - ak) * epi_k + ak * prev_key[:, None, :], dim=-1, eps=1e-6
        )
        epi_k_next = torch.where(write_mask.unsqueeze(-1), merged_k, epi_k)
        epi_ep_next = ((1.0 - av) * epi_ep + av * err_p_c[:, None, :]).clamp(
            -self.err_clip, self.err_clip
        )
        epi_ez_next = ((1.0 - av) * epi_ez + av * err_z_c[:, None, :]).clamp(
            -self.err_clip, self.err_clip
        )
        epi_w_next = torch.where(write_mask, torch.ones_like(epi_w), epi_w)

        # Gently fade stale shocks when matching key returns to normal (s <= surprise_thresh)
        stale_mask = (
            valid_upd[:, None]
            & (~high_surp[:, None])
            & slot_valid
            & (sim_slots >= self.kv_merge_thresh)
        )
        epi_w_next = torch.where(stale_mask, epi_w_next * 0.70, epi_w_next)
        epi_w_next = torch.where(epi_w_next < 1e-2, torch.zeros_like(epi_w_next), epi_w_next)

        adv_ptr = high_surp & (~has_match)
        epi_ptr_next = (epi_ptr + adv_ptr.long()) % K

        # Running surprise EMA (snaps directly to s on first valid transition after 0)
        ema_cand = torch.where(ema_surp <= 0.0, surprise, 0.85 * ema_surp + 0.15 * surprise)
        ema_surp_next = torch.where(valid_upd, ema_cand, ema_surp)

        # Clear prev_* / has_prev so no transition can ever be double-counted or leak across resets
        zero_phys = torch.zeros_like(mem_state.prev_phys)
        zero_h = torch.zeros_like(mem_state.prev_h)
        zero_key = torch.zeros_like(mem_state.prev_key)
        false_prev = torch.zeros_like(mem_state.has_prev)

        if inplace:
            mem_state.W_p.copy_(W_p_next)
            mem_state.W_z.copy_(W_z_next)
            mem_state.epi_k.copy_(epi_k_next)
            mem_state.epi_ep.copy_(epi_ep_next)
            mem_state.epi_ez.copy_(epi_ez_next)
            mem_state.epi_w.copy_(epi_w_next)
            mem_state.epi_ptr.copy_(epi_ptr_next)
            mem_state.prev_phys.zero_()
            mem_state.prev_h.zero_()
            mem_state.prev_pred_dp.zero_()
            mem_state.prev_pred_dz.zero_()
            mem_state.prev_key.zero_()
            mem_state.has_prev.zero_()
            mem_state.ema_surprise.copy_(ema_surp_next)
            return mem_state, surprise

        next_state = FastDynamicsMemoryState(
            W_p=W_p_next,
            W_z=W_z_next,
            epi_k=epi_k_next,
            epi_ep=epi_ep_next,
            epi_ez=epi_ez_next,
            epi_w=epi_w_next,
            epi_ptr=epi_ptr_next,
            prev_phys=zero_phys,
            prev_h=zero_h,
            prev_pred_dp=zero_phys.clone(),
            prev_pred_dz=zero_h.clone(),
            prev_key=zero_key,
            has_prev=false_prev,
            ema_surprise=ema_surp_next,
        )
        return next_state, surprise

    @torch.no_grad()
    def record_action(
        self,
        mem_state: FastDynamicsMemoryState,
        cur_phys: torch.Tensor,    # [B, PHYS_DIM]
        cur_h: torch.Tensor,       # [B, D]
        plan_out: A11PlanOut,      # single-step plan_out with [B, A, ...] fields
        actions: torch.Tensor,     # [B] int64 chosen action index
        *,
        inplace: bool = False,
    ) -> FastDynamicsMemoryState:
        """Record the chosen action's slow predictions & key for next step's `update_fast_memory`."""
        B, A, _ = plan_out.pred_dp.shape
        act = actions.long().clamp(min=0, max=A - 1)

        chosen_dp = torch.gather(
            plan_out.pred_dp.detach().float(),
            1,
            act[:, None, None].expand(B, 1, self.phys_dim),
        ).squeeze(1)
        chosen_dz = torch.gather(
            plan_out.pred_dz.detach().float(),
            1,
            act[:, None, None].expand(B, 1, self.dim),
        ).squeeze(1)
        chosen_key = torch.gather(
            plan_out.key.detach().float(),
            1,
            act[:, None, None].expand(B, 1, self.key_dim),
        ).squeeze(1)

        cp = cur_phys.detach().float()
        ch = cur_h.detach().float()
        ones_prev = torch.ones((B,), dtype=torch.bool, device=cp.device)

        if inplace:
            mem_state.prev_phys.copy_(cp)
            mem_state.prev_h.copy_(ch)
            mem_state.prev_pred_dp.copy_(chosen_dp)
            mem_state.prev_pred_dz.copy_(chosen_dz)
            mem_state.prev_key.copy_(chosen_key)
            mem_state.has_prev.fill_(True)
            return mem_state

        return FastDynamicsMemoryState(
            W_p=mem_state.W_p,
            W_z=mem_state.W_z,
            epi_k=mem_state.epi_k,
            epi_ep=mem_state.epi_ep,
            epi_ez=mem_state.epi_ez,
            epi_w=mem_state.epi_w,
            epi_ptr=mem_state.epi_ptr,
            prev_phys=cp,
            prev_h=ch,
            prev_pred_dp=chosen_dp,
            prev_pred_dz=chosen_dz,
            prev_key=chosen_key,
            has_prev=ones_prev,
            ema_surprise=mem_state.ema_surprise,
        )

    # ── 4. Strictly `no-SL` Differentiable Latent Value & Imagination Scoring ──

    def eval_imag_value(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate strictly `no-SL` observable `(v_combat, v_run)` on latent state(s) `z [..., D]`."""
        with torch.autocast(z.device.type, enabled=False):
            zn = self.v_norm(z.float())
            v_c = self.v_combat_net(zn).squeeze(-1)
            v_r = self.v_run_net(zn).squeeze(-1)
        return v_c, v_r

    def imagine_action_values(
        self,
        h_state: torch.Tensor,                        # [..., D]
        h_opts: torch.Tensor,                         # [..., A, D]
        e_kind: torch.Tensor,                         # [..., A, D]
        opt_mask: torch.Tensor,                       # [..., A] bool
        is_combat: torch.Tensor,                      # [...] bool
        mem_state: FastDynamicsMemoryState | None = None,
        *,
        fast_scale: float | None = None,
        surprise: torch.Tensor | None = None,
        detach_plan_inputs: bool = False,
    ) -> A11PlanOut:
        """Roll out 1- or 2-step action-conditioned latent + physical imagination across all options.

        Supports both streaming single-step `[B, ...]` and chunked `[B, L, ...]` shapes.
        """
        pred_dz, pred_dp, pred_r, key = self.slow_dynamics(h_state, h_opts, e_kind)
        corr_dp, corr_dz = self.read_fast_residual(key, mem_state, fast_scale=fast_scale)

        with torch.autocast(h_state.device.type, enabled=False):
            hs = h_state.float()
            v_imag_cur_c, v_imag_cur_r = self.eval_imag_value(hs)

            if detach_plan_inputs:
                dz_use = pred_dz.detach() + corr_dz.detach()
                dp_use = pred_dp.detach() + corr_dp.detach()
                r_use = pred_r.detach()
                hs_use = hs.detach()
            else:
                dz_use = pred_dz + corr_dz
                dp_use = pred_dp + corr_dp
                r_use = pred_r
                hs_use = hs

            # 1-step imagined next latent state
            z_next1 = self.z_norm(hs_use.unsqueeze(-2) + dz_use)  # [..., A, D]

            # Optional 2nd latent rollout step blended via learnable per-dim gate
            if self.imag_steps >= 2 and self.step2_fc1 is not None and self.step2_fc2 is not None:
                step2_delta = self.step2_fc2(F.silu(self.step2_fc1(z_next1)))
                z_next2 = self.z_norm(z_next1 + step2_delta)
                g2 = torch.sigmoid(self.step2_gate.float())  # [D]
                z_eval = (1.0 - g2) * z_next1 + g2 * z_next2
            else:
                z_eval = z_next1

            v_next_c, v_next_r = self.eval_imag_value(z_eval)
            cm = is_combat.bool().unsqueeze(-1)
            v_imag_next = torch.where(cm, v_next_c, v_next_r)

            phys_val = self.phys_val_w(dp_use).squeeze(-1)
            q_raw = r_use + phys_val + self.gamma_imag * v_imag_next  # [..., A]

            # Normalized counterfactual advantage across valid legal actions (NaN-free for A_valid=1!)
            mask = opt_mask.bool()
            mask_f = mask.float()
            n_valid = mask_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
            q_mean = (q_raw * mask_f).sum(dim=-1, keepdim=True) / n_valid
            q_centered = (q_raw - q_mean) * mask_f
            q_var = (q_centered.pow(2) * mask_f).sum(dim=-1, keepdim=True) / n_valid
            q_std = (q_var + 1e-8).sqrt()
            q_adv = (q_centered / (q_std + 1e-4)) * mask_f

            # Smoothly bounded learnable plan_scale (slope=1 near 0, range (-2, 2)) * ablation mult
            learned_ps = self.plan_mult.float() * (2.0 * torch.tanh(0.5 * self.plan_scale.float()))
            eff_plan_scale = torch.where(
                torch.isnan(self.plan_override),
                learned_ps,
                self.plan_override.float(),
            )
            plan_bonus = eff_plan_scale * q_adv

            # Keep q_imag strictly finite while guaranteeing argmax(q_imag) only selects valid options
            q_min = torch.where(mask, q_raw, torch.full_like(q_raw, 1e9)).min(
                dim=-1, keepdim=True
            ).values
            has_any = mask.any(dim=-1, keepdim=True)
            q_fill = torch.where(has_any, q_min - 1.0, torch.zeros_like(q_min))
            q_imag = torch.where(mask, q_raw, q_fill)

            lead_shape = hs.shape[:-1]
            if surprise is not None:
                surp_out = surprise.detach().float()
            elif mem_state is not None:
                surp_out = mem_state.ema_surprise.detach().float()
                if len(lead_shape) == 2 and surp_out.ndim == 1:
                    surp_out = surp_out.unsqueeze(1).expand(lead_shape)
            else:
                surp_out = hs.new_zeros(lead_shape, dtype=torch.float32)

        return A11PlanOut(
            q_imag=q_imag,
            q_adv=q_adv,
            plan_bonus=plan_bonus,
            pred_dz=pred_dz,
            pred_dp=pred_dp,
            pred_r=pred_r,
            v_imag_cur_c=v_imag_cur_c,
            v_imag_cur_r=v_imag_cur_r,
            key=key,
            surprise=surp_out,
        )

    def forward(
        self,
        h_state: torch.Tensor,
        h_opts: torch.Tensor,
        e_kind: torch.Tensor,
        opt_mask: torch.Tensor,
        is_combat: torch.Tensor,
        mem_state: FastDynamicsMemoryState | None = None,
        *,
        fast_scale: float | None = None,
        surprise: torch.Tensor | None = None,
        detach_plan_inputs: bool = False,
    ) -> A11PlanOut:
        return self.imagine_action_values(
            h_state,
            h_opts,
            e_kind,
            opt_mask,
            is_combat,
            mem_state,
            fast_scale=fast_scale,
            surprise=surprise,
            detach_plan_inputs=detach_plan_inputs,
        )

    def predict_effective_deltas(
        self,
        plan_out: A11PlanOut,
        mem_state: FastDynamicsMemoryState | None,
        *,
        fast_scale: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return fast-corrected `(pred_dp + corr_dp, pred_dz + corr_dz)` for telemetry & TTA eval."""
        corr_dp, corr_dz = self.read_fast_residual(plan_out.key, mem_state, fast_scale=fast_scale)
        return plan_out.pred_dp + corr_dp, plan_out.pred_dz + corr_dz

    # ── 5. World-Model & Value-Distillation Losses + Telemetry ─────────────────

    def compute_world_model_losses(
        self,
        plan_out: A11PlanOut,
        actions: torch.Tensor,               # [B, L] or [N] int64 chosen action index
        delta_phys: torch.Tensor,            # [B, L, PHYS_DIM] or [N, PHYS_DIM]
        valid_mask: torch.Tensor,            # [B, L] or [N] bool (False on episode done!)
        rewards: torch.Tensor,               # [B, L] or [N] observed step reward
        v_combat_critic: torch.Tensor,       # [B, L] or [N] PRIV critic combat value (stop-grad!)
        v_run_critic: torch.Tensor,          # [B, L] or [N] PRIV critic run value (stop-grad!)
        *,
        is_combat: torch.Tensor | None = None,  # [B, L] or [N] bool (selects active clock for V_imag)
        h_cur_ema: torch.Tensor | None = None,  # [B, L, D] or [N, D] target-EMA h_t
        h_next_ema: torch.Tensor | None = None, # [B, L, D] or [N, D] target-EMA h_{t+1}
        target_dz: torch.Tensor | None = None,  # Optional direct [..., D] sg(h_next_ema - h_cur_ema)
        w_dp: float = 1.0,
        w_dz: float = 0.5,
        w_r: float = 1.0,
        w_v_imag: float = 1.0,
        w_z_ae: float = 0.05,
        beta_dp: float = 0.1,
        beta_dz: float = 0.25,
        beta_r: float = 0.05,
        beta_v: float = 0.25,
    ) -> dict[str, torch.Tensor]:
        """Compute differentiable world-model & distillation losses plus detached R²/error telemetry.

        Returns a dict containing:
          - Differentiable scalar losses: `loss_total`, `loss_dp`, `loss_dz`, `loss_r`, `loss_v_imag`
          - Detached telemetry tensors (zero `.item()` sync!):
            `dp_mse`, `dp_mae`, `dp_r2`, `dz_cos`, `r_mae`, `v_imag_mae`, `valid_frac`
        """
        with torch.autocast(plan_out.pred_dp.device.type, enabled=False):
            A = plan_out.pred_dp.shape[-2]
            act = actions.long().clamp(min=0, max=A - 1)
            vm = valid_mask.bool()
            vm_f = vm.float()
            n_valid = vm_f.sum().clamp(min=1.0)

            # Gather chosen action predictions
            act_dp_idx = act.unsqueeze(-1).unsqueeze(-1).expand(*act.shape, 1, self.phys_dim)
            chosen_dp = torch.gather(plan_out.pred_dp.float(), -2, act_dp_idx).squeeze(-2)

            act_dz_idx = act.unsqueeze(-1).unsqueeze(-1).expand(*act.shape, 1, self.dim)
            chosen_dz = torch.gather(plan_out.pred_dz.float(), -2, act_dz_idx).squeeze(-2)

            chosen_r = torch.gather(plan_out.pred_r.float(), -1, act.unsqueeze(-1)).squeeze(-1)

            # 1. Physical transition delta loss (SmoothL1, masked by valid_mask)
            dp_tgt = delta_phys.detach().float()
            dp_elem = F.smooth_l1_loss(chosen_dp, dp_tgt, beta=beta_dp, reduction="none").mean(
                dim=-1
            )
            loss_dp = (dp_elem * vm_f).sum() / n_valid

            # 2. JEPA latent transition delta loss (cosine + SmoothL1 vs sg(h_next_ema - h_cur_ema))
            if target_dz is not None:
                dz_tgt = target_dz.detach().float()
            elif h_cur_ema is not None and h_next_ema is not None:
                dz_tgt = (h_next_ema - h_cur_ema).detach().float()
            else:
                dz_tgt = None

            if dz_tgt is not None:
                dz_l1 = F.smooth_l1_loss(chosen_dz, dz_tgt, beta=beta_dz, reduction="none").mean(
                    dim=-1
                )
                pred_n = F.normalize(chosen_dz, dim=-1, eps=1e-6)
                tgt_norm = dz_tgt.norm(dim=-1)
                tgt_n = dz_tgt / tgt_norm.clamp(min=1e-6).unsqueeze(-1)
                cos_sim = (pred_n * tgt_n).sum(dim=-1)
                has_move = (tgt_norm > 1e-4).float()
                dz_cos_loss = (1.0 - cos_sim) * has_move

                # Lightweight PCA-style subspace alignment keeps down_z / up_z locked to real dz!
                dz_recon = self.up_z(self.down_z(dz_tgt))
                z_ae_elem = F.smooth_l1_loss(
                    dz_recon, dz_tgt, beta=beta_dz, reduction="none"
                ).mean(dim=-1)

                loss_dz = (
                    (dz_l1 + 0.5 * dz_cos_loss + w_z_ae * z_ae_elem) * vm_f
                ).sum() / n_valid
                with torch.no_grad():
                    move_mask = vm_f * has_move
                    dz_cos_mean = (cos_sim * move_mask).sum() / move_mask.sum().clamp(min=1.0)
            else:
                loss_dz = chosen_dz.sum() * 0.0
                dz_cos_mean = chosen_dz.new_zeros(())

            # 3. Step reward prediction loss (includes terminal reward steps!)
            r_tgt = rewards.detach().float()
            loss_r = F.smooth_l1_loss(chosen_r, r_tgt, beta=beta_r, reduction="mean")

            # 4. Observable V_imag distillation from strictly stop-grad PRIV critic
            vc_tgt = v_combat_critic.detach().float()
            vr_tgt = v_run_critic.detach().float()
            vc_pred = plan_out.v_imag_cur_c.float()
            vr_pred = plan_out.v_imag_cur_r.float()
            loss_vc_elem = F.smooth_l1_loss(vc_pred, vc_tgt, beta=beta_v, reduction="none")
            loss_vr_elem = F.smooth_l1_loss(vr_pred, vr_tgt, beta=beta_v, reduction="none")
            if is_combat is not None:
                cm = is_combat.bool()
                loss_v_imag = torch.where(cm, loss_vc_elem, loss_vr_elem).mean()
                with torch.no_grad():
                    v_imag_mae = torch.where(
                        cm, (vc_pred - vc_tgt).abs(), (vr_pred - vr_tgt).abs()
                    ).mean()
            else:
                loss_v_imag = 0.5 * (loss_vc_elem.mean() + loss_vr_elem.mean())
                with torch.no_grad():
                    v_imag_mae = 0.5 * ((vc_pred - vc_tgt).abs().mean() + (vr_pred - vr_tgt).abs().mean())

            loss_total = (
                float(w_dp) * loss_dp
                + float(w_dz) * loss_dz
                + float(w_r) * loss_r
                + float(w_v_imag) * loss_v_imag
            )

            # Detached physical prediction R² & error telemetry
            with torch.no_grad():
                w = vm_f.unsqueeze(-1)
                denom = (w.sum() * self.phys_dim).clamp(min=1.0)
                diff = (chosen_dp - dp_tgt) * w
                dp_mse = diff.pow(2).sum() / denom
                dp_mae = diff.abs().sum() / denom
                y_mean = (dp_tgt * w).sum() / denom
                y_var = ((dp_tgt - y_mean) * w).pow(2).sum() / denom
                dp_r2 = 1.0 - dp_mse / (y_var + 1e-6)
                r_mae = (chosen_r - r_tgt).abs().mean()
                valid_frac = vm_f.mean()

        return {
            "loss_total": loss_total,
            "loss_dp": loss_dp,
            "loss_dz": loss_dz,
            "loss_r": loss_r,
            "loss_v_imag": loss_v_imag,
            "dp_mse": dp_mse,
            "dp_mae": dp_mae,
            "dp_r2": dp_r2,
            "dz_cos": dz_cos_mean,
            "r_mae": r_mae,
            "v_imag_mae": v_imag_mae,
            "valid_frac": valid_frac,
        }
