"""A12 Paradigm I: Latent Beam World Model (`LatentBeamWorldModel`) for Pure-Neural Test-Time Compute.

Implements true pure-neural test-time compute scaling (`R = 0 < R = 1 < R = 2 < R = 4 < R = 6`)
on 100% frozen slow weights with ZERO simulator calls and strict `no-SL` isolation:

  1. Strict `no-SL` guarantee:
     `LatentBeamWorldModel` NEVER reads any privileged (`PRIV`) token or field. Its observable
     latent value heads (`v_combat_net`, `v_run_net`) are trained purely via stop-gradient
     distillation from the asymmetric `PRIV` Critic and return calibration from GAE returns.
  2. Frugal parameter parity (`~84K` at `dim=96, head_hidden=72, phys_dim=23`, within the
     `75K–92K` budget so a 4-layer `GatedEntityBlock` (`ffn=128`) + `LatentBeamWorldModel`
     totals `~1.07M–1.09M`, matching `LV6-1M = 1,069,289` within ±2%).
  3. Five learned fp32-safe neural operators:
       - `T_act(z, h_opt, e_kind)`: action-conditioned transition predicting `(dz, dp, r, end_logit)`
         with `z_next = z_norm(z + dz)`.
       - `update_options(h_opt, z_next, dz)`: factorized residual FiLM updater adapting remaining
         unplayed hand options to imagined post-action board states.
       - `T_cont(z)`: policy-averaged continuation transition across End-Turn / card draw / OOC
         boundaries with `z_cont = z_norm(z + cont_dz)`.
       - `latent_policy(z, h_opt, e_kind)`: lightweight option prior distilled from the base
         policy to propose top-M legal follow-up branches inside imagined states.
       - `eval_imag_value(z)` + return-calibrated `phys_val_w` (`eff_phys_scale` init `0.05`),
         learnable `plan_scale` (init `0.25`), and learnable depth discount `gamma_imag` (init `0.95`).
  4. Pure-GPU vectorized Soft-Bellman Latent Beam Search (`imagine_action_values`):
       - `R = 0`: pure reactive instinct (exact zero `plan_bonus`, zero rollout FLOPs in eval).
       - `R = 1`: exact 1-step imagination across all legal options (zero loops, `torch.compile`-safe).
       - `R >= 2`: vectorized multi-step Soft-Bellman beam search over top `K_root = min(A, beam_width)`
         root actions and top `M = min(A, branch_top_m)` remaining follow-ups per depth step,
         blending crisp same-turn combo rollouts (`T_act` + `update_options`) with turn-boundary /
         OOC continuations (`T_cont`) via predicted `p_end = sigmoid(pred_end_logit)` — ZERO
         Python loops over batch/envs and ZERO host-device syncs!
  5. Open-loop multi-step training (`compute_multistep_losses`):
       Trains `k = 1` exact 1-step dynamics, `Q_1` return calibration, `latent_policy` distillation,
       same-turn `FiLM_opt` consistency, and `k = 2 .. unroll_k` open-loop (zero teacher forcing)
       unrolls for both `T_act` and `T_cont` masked strictly to unbroken same-episode spans.
"""

from __future__ import annotations

import math
from typing import Final, NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .a11_world_model import _DEFAULT_PHYS_VAL_PRIOR
from .phys_obs import PHYS_DIM, PHYS_IDX, compute_phys_deltas


# =============================================================================
# Constants & Output Contract
# =============================================================================

_PHYS_SCALE_MAX: Final[float] = 0.25
_GAMMA_MIN: Final[float] = 0.50
_GAMMA_SPAN: Final[float] = 0.495  # eff_gamma in (0.50, 0.995)


class A12LwmPlanOut(NamedTuple):
    """Outputs of `LatentBeamWorldModel.imagine_action_values`."""

    q_imag: torch.Tensor          # [..., A] fp32 imagined action values (invalid < min valid)
    q_adv: torch.Tensor           # [..., A] fp32 normalized counterfactual advantage (0 off opt_mask)
    plan_bonus: torch.Tensor      # [..., A] fp32 eff_plan_scale * q_adv (0 off opt_mask & at R=0)
    q1_raw: torch.Tensor          # [..., A] fp32 raw 1-step action value r1 + phys_val + gamma*V(z1)
    pred_dz: torch.Tensor         # [..., A, D] fp32 1-step action-conditioned latent delta
    pred_dp: torch.Tensor         # [..., A, PHYS_DIM] fp32 1-step action-conditioned physical delta
    pred_r: torch.Tensor          # [..., A] fp32 1-step action-conditioned reward prediction
    pred_end_logit: torch.Tensor  # [..., A] fp32 1-step turn/context-transition logit
    v_imag_cur_c: torch.Tensor    # [...] fp32 strictly no-SL observable combat value V_imag_c(h)
    v_imag_cur_r: torch.Tensor    # [...] fp32 strictly no-SL observable run value V_imag_r(h)
    lat_logits: torch.Tensor      # [..., A] fp32 latent option policy logits at current state


# =============================================================================
# Helper Math (Zero-Sync, NaN-Free)
# =============================================================================


def _round_down_8(val: int, floor: int = 16) -> int:
    return max(floor, (int(val) // 8) * 8)


def _logit(p: float) -> float:
    p_c = min(max(float(p), 1e-6), 1.0 - 1e-6)
    return math.log(p_c / (1.0 - p_c))


def _masked_r2(
    pred: torch.Tensor,  # [..., P]
    tgt: torch.Tensor,   # [..., P]
    mask_f: torch.Tensor,  # [...] float 0/1
) -> torch.Tensor:
    """Compute detached physical R² over valid elements (exact 0.0 when no valid elements)."""
    P = pred.shape[-1]
    valid_cnt = mask_f.sum()
    has_valid = (valid_cnt > 0.0).float()
    w = mask_f.unsqueeze(-1)
    denom = (valid_cnt * float(P)).clamp(min=1.0)
    diff = (pred - tgt) * w
    mse = diff.pow(2).sum() / denom
    y_mean = (tgt * w).sum() / denom
    y_var = ((tgt - y_mean) * w).pow(2).sum() / denom
    return (1.0 - mse / (y_var + 1e-6)) * has_valid


def _latent_delta_loss_and_cos(
    pred_dz: torch.Tensor,   # [..., D]
    tgt_dz: torch.Tensor,    # [..., D]
    mask_f: torch.Tensor,    # [...] float 0/1
    beta_dz: float,
    *,
    z_hat: torch.Tensor | None = None,
    h_next_tgt: torch.Tensor | None = None,
    w_z_anchor: float = 0.25,
) -> tuple[torch.Tensor, torch.Tensor]:
    """JEPA latent delta SmoothL1 + directional cosine + optional post-RMSNorm state anchor."""
    denom = mask_f.sum().clamp(min=1.0)
    dz_l1 = F.smooth_l1_loss(pred_dz, tgt_dz, beta=beta_dz, reduction="none").mean(dim=-1)
    pred_n = F.normalize(pred_dz, dim=-1, eps=1e-6)
    tgt_norm = tgt_dz.norm(dim=-1)
    tgt_n = tgt_dz / tgt_norm.clamp(min=1e-6).unsqueeze(-1)
    cos_sim = (pred_n * tgt_n).sum(dim=-1)
    has_move = (tgt_norm > 1e-4).float()
    dz_cos_loss = (1.0 - cos_sim) * has_move

    elem = dz_l1 + 0.5 * dz_cos_loss
    if z_hat is not None and h_next_tgt is not None and w_z_anchor > 0.0:
        z_anchor = F.smooth_l1_loss(z_hat, h_next_tgt, beta=beta_dz, reduction="none").mean(dim=-1)
        elem = elem + float(w_z_anchor) * z_anchor

    loss = (elem * mask_f).sum() / denom
    with torch.no_grad():
        move_mask = mask_f * has_move
        cos_mean = (cos_sim * move_mask).sum() / move_mask.sum().clamp(min=1.0)
    return loss, cos_mean


# =============================================================================
# LatentBeamWorldModel
# =============================================================================


class LatentBeamWorldModel(nn.Module):
    """A12 Paradigm I: Pure-Neural Multi-Step Latent Beam Search World Model.

    Parameter footprint at default `dim=96, head_hidden=72, phys_dim=23`:
      - `T_act` + `z_norm`:       35,065
      - `update_options` (Ho=32): 12,608
      - `T_cont` (Hc=48):         12,936
      - `latent_policy` (Hp=32):   9,281
      - `imag_value` + scalars:   14,236
      - **Total**:                84,126 (within the 75K–92K budget!)
    """

    def __init__(
        self,
        dim: int,
        head_hidden: int = 72,
        phys_dim: int = PHYS_DIM,
        *,
        opt_hidden: int | None = None,
        cont_hidden: int | None = None,
        pi_hidden: int | None = None,
        eval_steps: int = 1,
        beam_width: int = 4,
        branch_top_m: int = 3,
        search_tau: float = 0.25,
        gamma_imag: float = 0.95,
        phys_scale_init: float = 0.05,
        plan_scale_init: float = 0.25,
    ) -> None:
        super().__init__()
        if eval_steps < 0:
            raise ValueError(f"eval_steps must be >= 0, got {eval_steps}")
        if beam_width < 1:
            raise ValueError(f"beam_width must be >= 1, got {beam_width}")
        if branch_top_m < 1:
            raise ValueError(f"branch_top_m must be >= 1, got {branch_top_m}")
        if search_tau <= 0.0:
            raise ValueError(f"search_tau must be > 0, got {search_tau}")
        if not (_GAMMA_MIN < gamma_imag < _GAMMA_MIN + _GAMMA_SPAN):
            raise ValueError(
                f"gamma_imag must lie in ({_GAMMA_MIN}, {_GAMMA_MIN + _GAMMA_SPAN}), got {gamma_imag}"
            )
        if not (0.0 < phys_scale_init < _PHYS_SCALE_MAX):
            raise ValueError(
                f"phys_scale_init must lie in (0, {_PHYS_SCALE_MAX}), got {phys_scale_init}"
            )

        self.dim = int(dim)
        self.head_hidden = int(head_hidden)
        self.phys_dim = int(phys_dim)
        self.opt_hidden = (
            int(opt_hidden) if opt_hidden is not None else _round_down_8(head_hidden // 2, 16)
        )
        self.cont_hidden = (
            int(cont_hidden)
            if cont_hidden is not None
            else _round_down_8((head_hidden * 2) // 3, 16)
        )
        self.pi_hidden = (
            int(pi_hidden) if pi_hidden is not None else _round_down_8(head_hidden // 2, 16)
        )

        self.eval_steps = int(eval_steps)
        self.beam_width = int(beam_width)
        self.branch_top_m = int(branch_top_m)
        self.search_tau = float(search_tau)
        self.gamma_imag_init = float(gamma_imag)

        D, H, P = self.dim, self.head_hidden, self.phys_dim
        Ho, Hc, Hp = self.opt_hidden, self.cont_hidden, self.pi_hidden

        # ── 1. Action Transition T_act(z, h_opt, e_kind) ───────────────────────
        self.W_opt = nn.Linear(D, H, bias=True)
        self.W_state = nn.Linear(D, H, bias=False)
        self.W_kind = nn.Linear(D, H, bias=False)
        self.u_norm = nn.RMSNorm(H)
        self.u_res = nn.Linear(H, H, bias=True)

        self.head_dz = nn.Linear(H, D, bias=True)
        self.head_dp = nn.Linear(H, P, bias=True)
        self.head_r = nn.Linear(H, 1, bias=True)
        self.head_end = nn.Linear(H, 1, bias=True)
        self.z_norm = nn.RMSNorm(D)

        # ── 2. Option-State FiLM Updater update_options(h_opt, z_next, dz) ────
        self.W_oo = nn.Linear(D, Ho, bias=True)
        self.W_oz = nn.Linear(D, Ho, bias=False)
        self.W_od = nn.Linear(D, Ho, bias=False)
        self.W_opt_out = nn.Linear(Ho, D, bias=True)
        # sigmoid(-1.5) ≈ 0.182: gentle initial update with strong step-1 gradients
        self.opt_gate = nn.Parameter(torch.full((D,), -1.5, dtype=torch.float32))
        self.opt_norm = nn.RMSNorm(D)

        # ── 3. Continuation Transition T_cont(z) ───────────────────────────────
        self.cont_in = nn.Linear(D, Hc, bias=True)
        self.cont_norm = nn.RMSNorm(Hc)
        self.cont_res = nn.Linear(Hc, Hc, bias=True)
        self.cont_dz = nn.Linear(Hc, D, bias=True)
        self.cont_dp = nn.Linear(Hc, P, bias=True)
        self.cont_r = nn.Linear(Hc, 1, bias=True)

        # ── 4. Latent Option Policy latent_policy(z, h_opt, e_kind) ────────────
        self.pi_opt = nn.Linear(D, Hp, bias=True)
        self.pi_state = nn.Linear(D, Hp, bias=False)
        self.pi_kind = nn.Linear(D, Hp, bias=False)
        self.pi_out = nn.Linear(Hp, 1, bias=True)

        # ── 5. Strictly `no-SL` Calibrated Observable Value Heads & Scalars ────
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
        # Bounded learnable phys_scale = 0.25 * sigmoid(phys_scale_logit), init = 0.05
        self.phys_scale_logit = nn.Parameter(
            torch.tensor(_logit(phys_scale_init / _PHYS_SCALE_MAX), dtype=torch.float32)
        )
        # Learnable depth-step discount = 0.50 + 0.495 * sigmoid(gamma_imag_logit), init = 0.95
        self.gamma_imag_logit = nn.Parameter(
            torch.tensor(_logit((gamma_imag - _GAMMA_MIN) / _GAMMA_SPAN), dtype=torch.float32)
        )
        # Learnable planning bonus scale (init 0.25 -> non-trivial gradient, bounded via 2*tanh(0.5*s))
        self.plan_scale = nn.Parameter(torch.tensor(float(plan_scale_init), dtype=torch.float32))
        self.register_buffer("plan_mult", torch.tensor(1.0, dtype=torch.float32))
        # Non-persistent test-time override (NaN = use learned plan_mult * 2*tanh(0.5*plan_scale))
        self.register_buffer(
            "plan_override", torch.tensor(float("nan"), dtype=torch.float32), persistent=False
        )

        self._init_weights()

    def _init_weights(self) -> None:
        with torch.no_grad():
            # Action transition small-init residual & heads for step-0 stability
            nn.init.normal_(self.u_res.weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.u_res.bias)
            nn.init.normal_(self.head_dz.weight, mean=0.0, std=0.01)
            nn.init.zeros_(self.head_dz.bias)
            nn.init.normal_(self.head_dp.weight, mean=0.0, std=0.01)
            nn.init.zeros_(self.head_dp.bias)
            nn.init.normal_(self.head_r.weight, mean=0.0, std=0.005)
            nn.init.zeros_(self.head_r.bias)
            nn.init.normal_(self.head_end.weight, mean=0.0, std=0.01)
            nn.init.zeros_(self.head_end.bias)

            # Option-state FiLM updater: near-identity start with non-zero step-1 grads
            nn.init.normal_(self.W_opt_out.weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.W_opt_out.bias)

            # Continuation transition small-init residual & heads
            nn.init.normal_(self.cont_res.weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.cont_res.bias)
            nn.init.normal_(self.cont_dz.weight, mean=0.0, std=0.01)
            nn.init.zeros_(self.cont_dz.bias)
            nn.init.normal_(self.cont_dp.weight, mean=0.0, std=0.01)
            nn.init.zeros_(self.cont_dp.bias)
            nn.init.normal_(self.cont_r.weight, mean=0.0, std=0.005)
            nn.init.zeros_(self.cont_r.bias)

            # Latent option policy small-init output head
            nn.init.normal_(self.pi_out.weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.pi_out.bias)

            # Small-init value heads (near-zero output at init, non-zero step-1 grads)
            for net in (self.v_combat_net, self.v_run_net):
                last = net[-1]
                assert isinstance(last, nn.Linear)
                nn.init.normal_(last.weight, mean=0.0, std=0.01)
                nn.init.zeros_(last.bias)

            # Domain-grounded learnable physical value prior
            if self.phys_dim == PHYS_DIM:
                prior = torch.zeros(PHYS_DIM, dtype=torch.float32)
                for name, val in _DEFAULT_PHYS_VAL_PRIOR.items():
                    prior[PHYS_IDX[name]] = float(val)
                self.phys_val_w.weight.copy_(prior.unsqueeze(0))
            else:
                nn.init.normal_(self.phys_val_w.weight, mean=0.0, std=0.1)

    # ── Controllable Test-Time Compute & Introspection API ─────────────────────

    def set_eval_steps(self, n_steps: int) -> None:
        """Set test-time mental lookahead depth `R >= 0` on frozen slow weights.

        `0` = zero-lookahead reactive instinct only (`plan_bonus == 0`).
        `1` = exact 1-step imagination across all legal options.
        `2, 3, 4, 6, ...` = vectorized multi-step Soft-Bellman latent beam search.
        """
        n = int(n_steps)
        if n < 0:
            raise ValueError(f"n_steps must be >= 0, got {n}")
        self.eval_steps = n

    def set_plan_scale(self, mult: float) -> None:
        """Set controllable planning-bonus multiplier (`0.0` = policy-only ablation, `1.0` = on)."""
        self.plan_mult.fill_(float(max(0.0, mult)))

    def set_plan_override(self, val: float | None) -> None:
        """Force an explicit effective planning weight at test time without altering parameters.

        Pass `None` to restore the learned `plan_mult * 2 * tanh(0.5 * plan_scale)`.
        """
        if val is None:
            self.plan_override.fill_(float("nan"))
        else:
            self.plan_override.fill_(float(val))

    def eff_phys_scale(self) -> torch.Tensor:
        """Return bounded learnable physical value scale in `(0, 0.25)` (init `0.05`)."""
        return _PHYS_SCALE_MAX * torch.sigmoid(self.phys_scale_logit.float())

    def eff_gamma(self) -> torch.Tensor:
        """Return bounded learnable depth-step discount in `(0.50, 0.995)` (init `0.95`)."""
        return _GAMMA_MIN + _GAMMA_SPAN * torch.sigmoid(self.gamma_imag_logit.float())

    @property
    def gamma_imag(self) -> float:
        """Current effective depth-step discount as Python float (diagnostic helper)."""
        return float(self.eff_gamma().detach().item())

    def eff_plan_scale(self) -> torch.Tensor:
        """Return effective planning bonus weight (respects `plan_mult` and `plan_override`)."""
        learned_ps = self.plan_mult.float() * (2.0 * torch.tanh(0.5 * self.plan_scale.float()))
        return torch.where(
            torch.isnan(self.plan_override),
            learned_ps,
            self.plan_override.float(),
        )

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def param_breakdown(self) -> dict[str, int]:
        def _n(m: nn.Module | nn.Parameter) -> int:
            if isinstance(m, nn.Parameter):
                return m.numel()
            return sum(p.numel() for p in m.parameters())

        t_act = (
            _n(self.W_opt)
            + _n(self.W_state)
            + _n(self.W_kind)
            + _n(self.u_norm)
            + _n(self.u_res)
            + _n(self.head_dz)
            + _n(self.head_dp)
            + _n(self.head_r)
            + _n(self.head_end)
            + _n(self.z_norm)
        )
        upd_opt = (
            _n(self.W_oo)
            + _n(self.W_oz)
            + _n(self.W_od)
            + _n(self.W_opt_out)
            + _n(self.opt_gate)
            + _n(self.opt_norm)
        )
        t_cont = (
            _n(self.cont_in)
            + _n(self.cont_norm)
            + _n(self.cont_res)
            + _n(self.cont_dz)
            + _n(self.cont_dp)
            + _n(self.cont_r)
        )
        lat_pi = _n(self.pi_opt) + _n(self.pi_state) + _n(self.pi_kind) + _n(self.pi_out)
        imag_val = (
            _n(self.v_norm)
            + _n(self.v_combat_net)
            + _n(self.v_run_net)
            + _n(self.phys_val_w)
            + _n(self.phys_scale_logit)
            + _n(self.gamma_imag_logit)
            + _n(self.plan_scale)
        )
        return {
            "t_act": t_act,
            "update_options": upd_opt,
            "t_cont": t_cont,
            "latent_policy": lat_pi,
            "imag_value": imag_val,
            "total": self.num_parameters(),
        }

    # ── Core Learned Neural Operators (All fp32-Safe!) ─────────────────────────

    def T_act(
        self,
        z: torch.Tensor,      # [..., D]
        h_opt: torch.Tensor,  # [..., A, D]
        e_kind: torch.Tensor, # [..., A, D]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Action-conditioned transition operator predicting `(pred_dz, pred_dp, pred_r, pred_end_logit)`."""
        with torch.autocast(z.device.type, enabled=False):
            zf = z.float()
            hf = h_opt.float()
            ef = e_kind.float()
            u0 = F.silu(self.W_opt(hf) + self.W_state(zf).unsqueeze(-2) + self.W_kind(ef))
            u = u0 + self.u_res(F.silu(self.u_norm(u0)))
            pred_dz = self.head_dz(u)
            pred_dp = self.head_dp(u)
            pred_r = self.head_r(u).squeeze(-1)
            pred_end_logit = self.head_end(u).squeeze(-1)
        return pred_dz, pred_dp, pred_r, pred_end_logit

    def update_options(
        self,
        h_opt: torch.Tensor,   # [..., A, D]
        z_next: torch.Tensor,  # [..., D]
        dz: torch.Tensor,      # [..., D]
    ) -> torch.Tensor:
        """Factorized residual FiLM updater adapting unplayed options to post-action state `(z_next, dz)`."""
        with torch.autocast(h_opt.device.type, enabled=False):
            ho = h_opt.float()
            zn = z_next.float().unsqueeze(-2)
            dzf = dz.float().unsqueeze(-2)
            u = F.silu(self.W_oo(ho) + self.W_oz(zn) + self.W_od(dzf))
            gate = torch.sigmoid(self.opt_gate.float())  # [D]
            out = self.opt_norm(ho + gate * self.W_opt_out(u))
        return out

    def T_cont(
        self,
        z: torch.Tensor,  # [..., D]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Policy-averaged continuation transition predicting `(cont_dz, cont_dp, cont_r)`."""
        with torch.autocast(z.device.type, enabled=False):
            zf = z.float()
            u0 = F.silu(self.cont_in(zf))
            u = u0 + self.cont_res(F.silu(self.cont_norm(u0)))
            cont_dz = self.cont_dz(u)
            cont_dp = self.cont_dp(u)
            cont_r = self.cont_r(u).squeeze(-1)
        return cont_dz, cont_dp, cont_r

    def latent_policy(
        self,
        z: torch.Tensor,      # [..., D]
        h_opt: torch.Tensor,  # [..., A, D]
        e_kind: torch.Tensor, # [..., A, D]
    ) -> torch.Tensor:
        """Lightweight latent option prior `lat_logits [..., A]` over options in imagined state `z`."""
        with torch.autocast(z.device.type, enabled=False):
            zf = z.float()
            hf = h_opt.float()
            ef = e_kind.float()
            u = F.silu(self.pi_opt(hf) + self.pi_state(zf).unsqueeze(-2) + self.pi_kind(ef))
            lat_logits = self.pi_out(u).squeeze(-1)
        return lat_logits

    def eval_imag_value(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate strictly `no-SL` observable `(v_combat, v_run)` on latent state(s) `z [..., D]`."""
        with torch.autocast(z.device.type, enabled=False):
            zn = self.v_norm(z.float())
            v_c = self.v_combat_net(zn).squeeze(-1)
            v_r = self.v_run_net(zn).squeeze(-1)
        return v_c, v_r

    def eval_phys_val(self, dp: torch.Tensor) -> torch.Tensor:
        """Return calibrated physical delta value `eff_phys_scale * (phys_val_w @ dp)`."""
        with torch.autocast(dp.device.type, enabled=False):
            return self.eff_phys_scale() * self.phys_val_w(dp.float()).squeeze(-1)

    # ── Pure-Neural Vectorized GPU Multi-Step Latent Beam Search ───────────────

    def imagine_action_values(
        self,
        h_state: torch.Tensor,                    # [..., D]
        h_opts: torch.Tensor,                     # [..., A, D]
        e_kind: torch.Tensor,                     # [..., A, D]
        opt_mask: torch.Tensor,                   # [..., A] bool
        is_combat: torch.Tensor,                  # [...] bool
        *,
        prior_logits: torch.Tensor | None = None, # Optional [..., A] base policy logits
        search_steps: int | None = None,          # Override self.eval_steps (R >= 0)
        beam_width: int | None = None,            # Override self.beam_width
        branch_top_m: int | None = None,          # Override self.branch_top_m
        search_tau: float | None = None,          # Override self.search_tau
        detach_plan_inputs: bool = False,
    ) -> A12LwmPlanOut:
        """Run `R`-step pure-neural latent imagination / Soft-Bellman beam search.

        Supports both single-step `[B, ...]` and chunked `[B, L, ...]` shapes with ZERO
        Python loops over batch/envs and ZERO host-device syncs.
        """
        R = self.eval_steps if search_steps is None else int(search_steps)
        if R < 0:
            raise ValueError(f"search_steps must be >= 0, got {R}")

        with torch.autocast(h_state.device.type, enabled=False):
            hs = h_state.float()
            ho = h_opts.float()
            ek = e_kind.float()
            mask = opt_mask.bool()
            cm = is_combat.bool()

            lead_shape = hs.shape[:-1]
            A = ho.shape[-2]
            D = hs.shape[-1]

            # Observable current state value (cheap, always populated for every R >= 0)
            v_imag_cur_c, v_imag_cur_r = self.eval_imag_value(hs)

            # ── R == 0: Pure Reactive Instinct (ZERO world-model lookahead bonus!) ──
            if R == 0 and (not self.training) and (not torch.is_grad_enabled()):
                zeros_a = hs.new_zeros((*lead_shape, A), dtype=torch.float32)
                zeros_dz = hs.new_zeros((*lead_shape, A, D), dtype=torch.float32)
                zeros_dp = hs.new_zeros((*lead_shape, A, self.phys_dim), dtype=torch.float32)
                has_any = mask.any(dim=-1, keepdim=True)
                q_fill = torch.where(has_any, torch.full_like(zeros_a, -1.0), zeros_a)
                q_imag = torch.where(mask, zeros_a, q_fill)
                return A12LwmPlanOut(
                    q_imag=q_imag,
                    q_adv=zeros_a,
                    plan_bonus=zeros_a,
                    q1_raw=zeros_a,
                    pred_dz=zeros_dz,
                    pred_dp=zeros_dp,
                    pred_r=zeros_a,
                    pred_end_logit=zeros_a,
                    v_imag_cur_c=v_imag_cur_c,
                    v_imag_cur_r=v_imag_cur_r,
                    lat_logits=zeros_a,
                )

            # ── Step 1: Exact 1-Step Action-Conditioned Imagination ───────────
            pred_dz, pred_dp, pred_r, pred_end_logit = self.T_act(hs, ho, ek)
            lat_logits = self.latent_policy(hs, ho, ek)

            if detach_plan_inputs:
                hs_use = hs.detach()
                ho_use = ho.detach()
                ek_use = ek.detach()
                dz_use = pred_dz.detach()
                dp_use = pred_dp.detach()
                r_use = pred_r.detach()
                end_logit_use = pred_end_logit.detach()
            else:
                hs_use = hs
                ho_use = ho
                ek_use = ek
                dz_use = pred_dz
                dp_use = pred_dp
                r_use = pred_r
                end_logit_use = pred_end_logit

            gamma = self.eff_gamma()
            z_1 = self.z_norm(hs_use.unsqueeze(-2) + dz_use)           # [..., A, D]
            v1_c, v1_r = self.eval_imag_value(z_1)                     # [..., A]
            v_imag_1 = torch.where(cm.unsqueeze(-1), v1_c, v1_r)       # [..., A]
            r1_tot = r_use + self.eval_phys_val(dp_use)                # [..., A]
            q1_raw = r1_tot + gamma * v_imag_1                         # [..., A]

            if R == 0:
                # Training / grad-enabled R == 0: predictions populated, exact zero plan_bonus!
                zeros_a = torch.zeros_like(q1_raw)
                q_min = torch.where(mask, q1_raw, torch.full_like(q1_raw, 1e9)).min(
                    dim=-1, keepdim=True
                ).values
                has_any = mask.any(dim=-1, keepdim=True)
                q_fill = torch.where(has_any, q_min - 1.0, torch.zeros_like(q_min))
                q_imag = torch.where(mask, q1_raw, q_fill)
                return A12LwmPlanOut(
                    q_imag=q_imag,
                    q_adv=zeros_a,
                    plan_bonus=zeros_a,
                    q1_raw=q1_raw,
                    pred_dz=pred_dz,
                    pred_dp=pred_dp,
                    pred_r=pred_r,
                    pred_end_logit=pred_end_logit,
                    v_imag_cur_c=v_imag_cur_c,
                    v_imag_cur_r=v_imag_cur_r,
                    lat_logits=lat_logits,
                )

            # ── R == 1 vs R >= 2 Multi-Step Soft-Bellman Latent Beam Search ──
            if R == 1 or A == 0 or hs.numel() == 0:
                q_raw = q1_raw
            else:
                N = int(math.prod(lead_shape)) if len(lead_shape) > 0 else 1
                bw = self.beam_width if beam_width is None else int(beam_width)
                bm = self.branch_top_m if branch_top_m is None else int(branch_top_m)
                tau = max(1e-3, float(self.search_tau if search_tau is None else search_tau))
                K_root = min(A, max(1, bw))
                M = min(A, max(1, bm))

                ho_f = ho_use.reshape(N, A, D)
                ek_f = ek_use.reshape(N, A, D)
                mask_f = mask.reshape(N, A)
                cm_f = cm.reshape(N)
                z1_f = z_1.reshape(N, A, D)
                dz1_f = dz_use.reshape(N, A, D)
                r1_f = r1_tot.reshape(N, A)
                q1_f = q1_raw.reshape(N, A)
                p_end_1_f = torch.sigmoid(end_logit_use).reshape(N, A)

                # Select top K_root legal root actions per batch item
                if prior_logits is not None:
                    pr_clean = torch.where(
                        mask_f,
                        torch.nan_to_num(
                            prior_logits.detach().float().reshape(N, A),
                            nan=0.0,
                            posinf=20.0,
                            neginf=-20.0,
                        ),
                        torch.zeros_like(q1_f),
                    )
                    root_score = q1_f + 0.25 * pr_clean
                else:
                    root_score = q1_f
                root_score = torch.where(mask_f, root_score, torch.full_like(root_score, -1e9))
                _, topk_idx = torch.topk(
                    root_score, k=K_root, dim=-1, largest=True, sorted=True
                )  # [N, K_root]

                # Initialize per-root-branch states after executing root action a_1
                topk_d = topk_idx.unsqueeze(-1).expand(N, K_root, D)
                z_cur = torch.gather(z1_f, 1, topk_d)             # [N, K_root, D]
                dz_1_sel = torch.gather(dz1_f, 1, topk_d)         # [N, K_root, D]
                r1_sel = torch.gather(r1_f, 1, topk_idx)          # [N, K_root]
                p_end_1_sel = torch.gather(p_end_1_f, 1, topk_idx)  # [N, K_root]

                # Adapt remaining unplayed options to post-action-1 imagined board state
                ho_exp = ho_f.unsqueeze(1).expand(N, K_root, A, D)
                ek_exp = ek_f.unsqueeze(1).expand(N, K_root, A, D)
                H_opts_cur = self.update_options(ho_exp, z_cur, dz_1_sel)  # [N, K_root, A, D]

                # Available remaining options (mask out chosen root action a_1)
                avail = mask_f.unsqueeze(1).expand(N, K_root, A).clone()
                avail.scatter_(2, topk_idx.unsqueeze(-1), False)

                # Probability that this branch has left the known hand (OOC or turn ended)
                p_cont_mode = torch.where(
                    cm_f.unsqueeze(1), p_end_1_sel, torch.ones_like(p_end_1_sel)
                )  # [N, K_root]

                cum_imm = hs.new_zeros((N, K_root), dtype=torch.float32)
                gamma_pow = gamma  # gamma ** (d - 1); at d = 2 this is gamma ** 1
                Q_root_R: torch.Tensor | None = None

                # Unroll d = 2 .. R purely vectorized on GPU
                for d in range(2, R + 1):
                    # 1. Continuation branch T_cont(z_cur)
                    c_dz, c_dp, c_r = self.T_cont(z_cur)               # [N, K_root, ...]
                    z_c = self.z_norm(z_cur + c_dz)                    # [N, K_root, D]
                    imm_c = c_r + self.eval_phys_val(c_dp)             # [N, K_root]

                    # 2. Same-turn combo branch over top-M remaining options via T_act
                    lat_step = self.latent_policy(z_cur, H_opts_cur, ek_exp)  # [N, K_root, A]
                    lat_masked = torch.where(avail, lat_step, torch.full_like(lat_step, -1e9))
                    # Shift-invariant bounded log-prior over available remaining options
                    lat_shift = lat_masked - lat_masked.max(dim=-1, keepdim=True).values
                    lat_logp_all = F.log_softmax(lat_shift, dim=-1).clamp(min=-6.0)

                    _, topm_idx = torch.topk(
                        lat_masked, k=M, dim=-1, largest=True, sorted=True
                    )  # [N, K_root, M]
                    topm_valid = torch.gather(avail, 2, topm_idx)       # [N, K_root, M]
                    topm_logp = torch.gather(lat_logp_all, 2, topm_idx) # [N, K_root, M]

                    topm_d = topm_idx.unsqueeze(-1).expand(N, K_root, M, D)
                    ho_m = torch.gather(H_opts_cur, 2, topm_d)          # [N, K_root, M, D]
                    ek_m = torch.gather(ek_exp, 2, topm_d)              # [N, K_root, M, D]

                    dz_m, dp_m, r_m, end_logit_m = self.T_act(z_cur, ho_m, ek_m)
                    z_m = self.z_norm(z_cur.unsqueeze(-2) + dz_m)       # [N, K_root, M, D]
                    imm_m = r_m + self.eval_phys_val(dp_m)              # [N, K_root, M]
                    vm_c, vm_r = self.eval_imag_value(z_m)              # [N, K_root, M]
                    v_m = torch.where(cm_f[:, None, None], vm_c, vm_r)  # [N, K_root, M]
                    s_m = imm_m + gamma * v_m                           # [N, K_root, M]
                    p_end_m = torch.sigmoid(end_logit_m)                # [N, K_root, M]

                    # KL-regularized Soft-Bellman policy weights w_m over valid follow-ups (NaN-free!)
                    any_m = topm_valid.any(dim=-1, keepdim=True)        # [N, K_root, 1]
                    bellman_raw = (s_m + 0.25 * topm_logp) / tau
                    bellman_masked = torch.where(
                        topm_valid, bellman_raw, torch.full_like(bellman_raw, -1e9)
                    )
                    bellman_shift = bellman_masked - bellman_masked.max(dim=-1, keepdim=True).values
                    w_m = torch.softmax(bellman_shift, dim=-1) * topm_valid.float()
                    w_m = w_m / w_m.sum(dim=-1, keepdim=True).clamp(min=1e-6)
                    w_m = w_m * any_m.float()                           # [N, K_root, M]

                    # Blend factor: continuation whenever turn ended, OOC, or no remaining options
                    has_avail = avail.any(dim=-1) & cm_f.unsqueeze(1)   # [N, K_root]
                    use_cont = torch.where(
                        has_avail, p_cont_mode, torch.ones_like(p_cont_mode)
                    )  # [N, K_root]

                    if d == R:
                        # Final leaf step: exact Soft-Bellman value backup (zero imm/V mismatch!)
                        q_act_R = (w_m * s_m).sum(dim=-1)               # [N, K_root]
                        vc_c, vc_r = self.eval_imag_value(z_c)          # [N, K_root]
                        v_c = torch.where(cm_f.unsqueeze(1), vc_c, vc_r)
                        q_cont_R = imm_c + gamma * v_c                  # [N, K_root]
                        q_tail = (1.0 - use_cont) * q_act_R + use_cont * q_cont_R
                        Q_root_R = r1_sel + cum_imm + gamma_pow * q_tail
                    else:
                        # Intermediate step: crisp principal-variation discrete transition m*
                        # keeps z_act strictly on-manifold (no blurred card superpositions!)
                        m_star = bellman_masked.argmax(dim=-1)          # [N, K_root]
                        m_star_1 = m_star.unsqueeze(-1)                 # [N, K_root, 1]
                        m_star_d = m_star_1.unsqueeze(-1).expand(N, K_root, 1, D)

                        imm_act = torch.gather(imm_m, 2, m_star_1).squeeze(-1) * any_m.squeeze(-1).float()
                        z_act = torch.gather(z_m, 2, m_star_d).squeeze(2)       # [N, K_root, D]
                        p_end_step = torch.gather(p_end_m, 2, m_star_1).squeeze(-1)

                        step_imm = (1.0 - use_cont) * imm_act + use_cont * imm_c
                        cum_imm = cum_imm + gamma_pow * step_imm

                        uc_d = use_cont.unsqueeze(-1)
                        z_next_cur = self.z_norm((1.0 - uc_d) * z_act + uc_d * z_c)
                        dz_step = z_next_cur - z_cur
                        H_opts_cur = self.update_options(H_opts_cur, z_next_cur, dz_step)

                        # Mask chosen follow-up action out of avail for deeper steps
                        chosen_act = torch.gather(topm_idx, 2, m_star_1)  # [N, K_root, 1]
                        avail = avail.clone()
                        avail.scatter_(2, chosen_act, False)

                        p_cont_mode = (use_cont + (1.0 - use_cont) * p_end_step).clamp(0.0, 1.0)
                        z_cur = z_next_cur
                        gamma_pow = gamma_pow * gamma

                assert Q_root_R is not None
                q_raw_f = q1_f.clone()
                q_raw_f.scatter_(1, topk_idx, Q_root_R)
                q_raw = q_raw_f.reshape(*lead_shape, A)

            # ── Normalized Counterfactual Advantage & Bounded Plan Bonus ──────
            mask_fl = mask.float()
            n_valid = mask_fl.sum(dim=-1, keepdim=True).clamp(min=1.0)
            q_mean = (q_raw * mask_fl).sum(dim=-1, keepdim=True) / n_valid
            q_centered = (q_raw - q_mean) * mask_fl
            q_var = (q_centered.pow(2) * mask_fl).sum(dim=-1, keepdim=True) / n_valid
            q_std = (q_var + 1e-8).sqrt()
            q_adv = (q_centered / (q_std + 1e-4)) * mask_fl

            plan_bonus = self.eff_plan_scale() * q_adv

            # Keep q_imag strictly finite while guaranteeing argmax(q_imag) only picks valid slots
            q_min = torch.where(mask, q_raw, torch.full_like(q_raw, 1e9)).min(
                dim=-1, keepdim=True
            ).values
            has_any = mask.any(dim=-1, keepdim=True)
            q_fill = torch.where(has_any, q_min - 1.0, torch.zeros_like(q_min))
            q_imag = torch.where(mask, q_raw, q_fill)

        return A12LwmPlanOut(
            q_imag=q_imag,
            q_adv=q_adv,
            plan_bonus=plan_bonus,
            q1_raw=q1_raw,
            pred_dz=pred_dz,
            pred_dp=pred_dp,
            pred_r=pred_r,
            pred_end_logit=pred_end_logit,
            v_imag_cur_c=v_imag_cur_c,
            v_imag_cur_r=v_imag_cur_r,
            lat_logits=lat_logits,
        )

    def forward(
        self,
        h_state: torch.Tensor,
        h_opts: torch.Tensor,
        e_kind: torch.Tensor,
        opt_mask: torch.Tensor,
        is_combat: torch.Tensor,
        *,
        prior_logits: torch.Tensor | None = None,
        search_steps: int | None = None,
        beam_width: int | None = None,
        branch_top_m: int | None = None,
        search_tau: float | None = None,
        detach_plan_inputs: bool = False,
    ) -> A12LwmPlanOut:
        return self.imagine_action_values(
            h_state,
            h_opts,
            e_kind,
            opt_mask,
            is_combat,
            prior_logits=prior_logits,
            search_steps=search_steps,
            beam_width=beam_width,
            branch_top_m=branch_top_m,
            search_tau=search_tau,
            detach_plan_inputs=detach_plan_inputs,
        )

    # ── Multi-Step Open-Loop Training Loss & Telemetry ─────────────────────────

    def compute_multistep_losses(
        self,
        h_seq: torch.Tensor,            # [B, L, D] trunk h_state
        h_opts_seq: torch.Tensor,       # [B, L, A, D]
        e_kind_seq: torch.Tensor,       # [B, L, A, D]
        opt_mask_seq: torch.Tensor,     # [B, L, A] bool
        is_combat_seq: torch.Tensor,    # [B, L] bool
        actions: torch.Tensor,          # [B, L] int64
        phys_seq: torch.Tensor,         # [B, L, PHYS_DIM]
        next_phys: torch.Tensor,        # [B, PHYS_DIM]
        next_h: torch.Tensor,           # [B, D]
        rewards: torch.Tensor,          # [B, L]
        dones: torch.Tensor,            # [B, L] bool
        v_combat_critic: torch.Tensor,  # [B, L] PRIV critic combat value (stop-grad!)
        v_run_critic: torch.Tensor,     # [B, L] PRIV critic run value (stop-grad!)
        returns: torch.Tensor,          # [B, L] GAE returns for Q_1 calibration (stop-grad!)
        policy_logits: torch.Tensor,    # [B, L, A] policy logits for latent_policy (stop-grad!)
        *,
        unroll_k: int = 4,
        unroll_decay: float = 0.7,
        w_dp: float = 1.0,
        w_dz: float = 0.5,
        w_r: float = 1.0,
        w_end: float = 0.5,
        w_v_imag: float = 1.0,
        w_q_cal: float = 0.5,
        w_lat_pi: float = 0.25,
        w_cont: float = 0.5,
        w_unroll: float = 0.5,
        w_film: float = 0.25,
        beta_dp: float = 0.1,
        beta_dz: float = 0.25,
        beta_r: float = 0.05,
        beta_v: float = 0.25,
    ) -> dict[str, torch.Tensor]:
        """Compute exact `k=1` + open-loop `k=2..unroll_k` world-model losses & detached telemetry.

        Strict stop-grad isolation: NEVER backpropagates into `h_seq`, `h_opts_seq`, `e_kind_seq`,
        `next_h`, `v_combat_critic`, `v_run_critic`, `returns`, or `policy_logits`.
        """
        if unroll_k < 1:
            raise ValueError(f"unroll_k must be >= 1, got {unroll_k}")

        with torch.autocast(h_seq.device.type, enabled=False):
            B, L, D = h_seq.shape
            A = h_opts_seq.shape[2]

            if B == 0 or L == 0:
                z0 = h_seq.new_zeros((), dtype=torch.float32)
                return {
                    "loss_total": z0,
                    "loss_dp_1": z0,
                    "loss_dz_1": z0,
                    "loss_r_1": z0,
                    "loss_end_1": z0,
                    "loss_v_imag": z0,
                    "loss_q_cal": z0,
                    "loss_lat_pi": z0,
                    "loss_unroll_act": z0,
                    "loss_unroll_cont": z0,
                    "loss_film": z0,
                    "dp_r2_k1": z0.detach(),
                    "dp_r2_k4": z0.detach(),
                    "dz_cos_k1": z0.detach(),
                    "dz_cos_k4": z0.detach(),
                    "end_acc": z0.detach(),
                    "q_cal_mae": z0.detach(),
                    "v_imag_mae": z0.detach(),
                    "valid_frac": z0.detach(),
                }

            # Strictly stop-gradient targets & encoder inputs
            h_sg = h_seq.detach().float()                    # [B, L, D]
            ho_sg = h_opts_seq.detach().float()              # [B, L, A, D]
            ek_sg = e_kind_seq.detach().float()              # [B, L, A, D]
            next_h_sg = next_h.detach().float()              # [B, D]
            phys_sg = phys_seq.detach().float()              # [B, L, P]
            next_phys_sg = next_phys.detach().float()        # [B, P]
            rew_sg = rewards.detach().float()                # [B, L]
            dones_b = dones.bool()                           # [B, L]
            cm = is_combat_seq.bool()                        # [B, L]
            mask = opt_mask_seq.bool()                       # [B, L, A]
            vc_sg = v_combat_critic.detach().float()         # [B, L]
            vr_sg = v_run_critic.detach().float()            # [B, L]
            ret_sg = returns.detach().float()                # [B, L]
            pi_sg = policy_logits.detach().float()           # [B, L, A]

            # Extended [B, L+1, ...] sequences for exact t -> t+1 indexing through t = L-1
            h_all = torch.cat([h_sg, next_h_sg.unsqueeze(1)], dim=1)          # [B, L+1, D]
            phys_all = torch.cat([phys_sg, next_phys_sg.unsqueeze(1)], dim=1) # [B, L+1, P]

            # Exact 1-step episode-boundary-safe physical & latent targets
            delta_phys_1, valid_1 = compute_phys_deltas(phys_sg, next_phys_sg, dones_b)
            valid_1_f = valid_1.float()
            n_valid_1 = valid_1_f.sum().clamp(min=1.0)
            delta_h_1 = h_all[:, 1:, :] - h_all[:, :-1, :]                    # [B, L, D]

            # Observable turn/context-transition target strictly from phys_obs + dones
            if self.phys_dim == PHYS_DIM:
                round_cur = phys_all[:, :L, PHYS_IDX["ROUND"]]
                round_nxt = phys_all[:, 1:, PHYS_IDX["ROUND"]]
                in_combat_nxt = phys_all[:, 1:, PHYS_IDX["R_IN_COMBAT"]] > 0.5
                end_turn_tgt = ((round_nxt - round_cur).abs() > 1e-4) | (~in_combat_nxt) | dones_b
            else:
                end_turn_tgt = dones_b

            # Gather executed option embeddings [B, L, D]
            act = actions.long().clamp(min=0, max=max(0, A - 1))
            act_d = act.unsqueeze(-1).unsqueeze(-1).expand(B, L, 1, D)
            chosen_ho = torch.gather(ho_sg, 2, act_d).squeeze(2)              # [B, L, D]
            chosen_ek = torch.gather(ek_sg, 2, act_d).squeeze(2)              # [B, L, D]

            # ── 1. k = 1 Exact Action-Conditioned Predictions ─────────────────
            dz1_raw, dp1_raw, r1_raw, end1_raw = self.T_act(
                h_sg, chosen_ho.unsqueeze(2), chosen_ek.unsqueeze(2)
            )
            chosen_dz_1 = dz1_raw.squeeze(2)       # [B, L, D]
            chosen_dp_1 = dp1_raw.squeeze(2)       # [B, L, P]
            chosen_r_1 = r1_raw.squeeze(2)         # [B, L]
            chosen_end_1 = end1_raw.squeeze(2)     # [B, L]
            z_hat_1 = self.z_norm(h_sg + chosen_dz_1)  # [B, L, D]

            # 1a. Physical delta loss (k = 1)
            dp1_elem = F.smooth_l1_loss(
                chosen_dp_1, delta_phys_1, beta=beta_dp, reduction="none"
            ).mean(dim=-1)
            loss_dp_1 = (dp1_elem * valid_1_f).sum() / n_valid_1

            # 1b. Latent delta + post-norm state-anchor loss (k = 1)
            loss_dz_1, dz_cos_k1 = _latent_delta_loss_and_cos(
                chosen_dz_1,
                delta_h_1,
                valid_1_f,
                beta_dz,
                z_hat=z_hat_1,
                h_next_tgt=h_all[:, 1:, :],
            )

            # 1c. Step reward loss (includes terminal rewards!)
            loss_r_1 = F.smooth_l1_loss(chosen_r_1, rew_sg, beta=beta_r, reduction="mean")

            # 1d. Observable turn/context-transition BCE loss
            loss_end_1 = F.binary_cross_entropy_with_logits(
                chosen_end_1, end_turn_tgt.float(), reduction="mean"
            )

            # 1e. Observable V_imag distillation from strictly stop-grad PRIV critic
            v_cur_c, v_cur_r = self.eval_imag_value(h_sg)
            loss_vc = F.smooth_l1_loss(v_cur_c, vc_sg, beta=beta_v, reduction="none")
            loss_vr = F.smooth_l1_loss(v_cur_r, vr_sg, beta=beta_v, reduction="none")
            loss_v_cur = torch.where(cm, loss_vc, loss_vr).mean()

            v1_c, v1_r = self.eval_imag_value(z_hat_1)
            if L > 1:
                v1_next_active = torch.where(cm[:, 1:], v1_c[:, : L - 1], v1_r[:, : L - 1])
                v_crit_next = torch.where(cm[:, 1:], vc_sg[:, 1:], vr_sg[:, 1:])
                vm_next_f = valid_1_f[:, : L - 1]
                v1_elem = F.smooth_l1_loss(v1_next_active, v_crit_next, beta=beta_v, reduction="none")
                loss_v_hat1 = (v1_elem * vm_next_f).sum() / vm_next_f.sum().clamp(min=1.0)
                loss_v_imag = loss_v_cur + 0.5 * loss_v_hat1
            else:
                loss_v_imag = loss_v_cur

            # 1f. Direct Q_1 calibration against GAE returns (calibrates phys_val_w, phys_scale, gamma!)
            gamma = self.eff_gamma()
            v1_same_clock = torch.where(cm, v1_c, v1_r)
            phys_val_1 = self.eval_phys_val(chosen_dp_1.detach())
            q1_chosen = chosen_r_1 + valid_1_f * (phys_val_1 + gamma * v1_same_clock)
            loss_q_cal = F.smooth_l1_loss(q1_chosen, ret_sg, beta=beta_v, reduction="mean")

            # 1g. Latent option policy distillation from detached policy_logits (NaN-free!)
            lat_logits_seq = self.latent_policy(h_sg, ho_sg, ek_sg)  # [B, L, A]
            has_multi = (mask.sum(dim=-1) >= 2).float()              # [B, L]
            tgt_clean = torch.where(
                mask,
                torch.nan_to_num(pi_sg, nan=0.0, posinf=50.0, neginf=-50.0),
                torch.full_like(lat_logits_seq, -1e9),
            )
            tgt_clean = tgt_clean - tgt_clean.max(dim=-1, keepdim=True).values
            tgt_p = torch.softmax(tgt_clean, dim=-1) * mask.float()
            tgt_p = tgt_p / tgt_p.sum(dim=-1, keepdim=True).clamp(min=1e-6)

            stu_clean = torch.where(mask, lat_logits_seq, torch.full_like(lat_logits_seq, -1e9))
            stu_clean = stu_clean - stu_clean.max(dim=-1, keepdim=True).values
            stu_logp = F.log_softmax(stu_clean, dim=-1)

            tgt_logp = torch.log(tgt_p.clamp(min=1e-8))
            kl_elem = (tgt_p * (tgt_logp - stu_logp) * mask.float()).sum(dim=-1)
            loss_lat_pi = (kl_elem * has_multi).sum() / has_multi.sum().clamp(min=1.0)

            # ── 2. k = 1 Continuation Transition T_cont(h_sg) ─────────────────
            cdz_1, cdp_1, cr_1 = self.T_cont(h_sg)
            z_cont_1 = self.z_norm(h_sg + cdz_1)

            cdp1_elem = F.smooth_l1_loss(
                cdp_1, delta_phys_1, beta=beta_dp, reduction="none"
            ).mean(dim=-1)
            loss_cont_dp_1 = (cdp1_elem * valid_1_f).sum() / n_valid_1
            loss_cont_dz_1, _ = _latent_delta_loss_and_cos(
                cdz_1,
                delta_h_1,
                valid_1_f,
                beta_dz,
                z_hat=z_cont_1,
                h_next_tgt=h_all[:, 1:, :],
            )
            loss_cont_r_1 = F.smooth_l1_loss(cr_1, rew_sg, beta=beta_r, reduction="mean")
            loss_cont_k1 = (
                float(w_dp) * loss_cont_dp_1
                + float(w_dz) * loss_cont_dz_1
                + float(w_r) * loss_cont_r_1
            )
            if L > 1:
                vc1_c, vc1_r = self.eval_imag_value(z_cont_1[:, : L - 1])
                vc1_active = torch.where(cm[:, 1:], vc1_c, vc1_r)
                v_crit_next = torch.where(cm[:, 1:], vc_sg[:, 1:], vr_sg[:, 1:])
                vm_next_f = valid_1_f[:, : L - 1]
                vc1_elem = F.smooth_l1_loss(vc1_active, v_crit_next, beta=beta_v, reduction="none")
                loss_cont_v_1 = (vc1_elem * vm_next_f).sum() / vm_next_f.sum().clamp(min=1.0)
                loss_cont_k1 = loss_cont_k1 + 0.5 * float(w_v_imag) * loss_cont_v_1

            # ── 3. k = 2 .. unroll_k Open-Loop Unrolls (ZERO Teacher Forcing!) ─
            z_hat_cur = z_hat_1      # [B, L, D]
            z_cont_cur = z_cont_1    # [B, L, D]
            alive_prev = valid_1     # [B, L] True iff t -> t+1 did not terminate

            unroll_act_acc = h_sg.new_zeros(())
            unroll_cont_acc = h_sg.new_zeros(())
            unroll_w_sum = 0.0

            with torch.no_grad():
                dp_r2_k1 = _masked_r2(chosen_dp_1, delta_phys_1, valid_1_f)
                dp_r2_k4 = dp_r2_k1.clone()
                dz_cos_k4 = dz_cos_k1.clone()

            target_k_metric = min(4, int(unroll_k), L)

            for k in range(2, int(unroll_k) + 1):
                S = L - k + 1
                if S <= 0:
                    break

                # Origin slice [0..S-1] stepping from tau = t+k-1 in [k-1..L-1] to t+k in [k..L]
                alive_to_cur = alive_prev[:, :S]                       # [B, S]
                alive_after = alive_to_cur & (~dones_b[:, k - 1 : L])  # [B, S]
                alive_cur_f = alive_to_cur.float()
                alive_aft_f = alive_after.float()
                n_cur = alive_cur_f.sum().clamp(min=1.0)
                n_aft = alive_aft_f.sum().clamp(min=1.0)

                dp_tgt_k = phys_all[:, k : L + 1, :] - phys_all[:, k - 1 : L, :]
                dz_tgt_k = h_all[:, k : L + 1, :] - h_all[:, k - 1 : L, :]
                h_tgt_k = h_all[:, k : L + 1, :]
                r_tgt_k = rew_sg[:, k - 1 : L]
                end_tgt_k = end_turn_tgt[:, k - 1 : L].float()

                # 3a. Action-conditioned open-loop step
                z_hat_in = z_hat_cur[:, :S, :]
                dz_k_raw, dp_k_raw, r_k_raw, end_k_raw = self.T_act(
                    z_hat_in,
                    chosen_ho[:, k - 1 : L, :].unsqueeze(2),
                    chosen_ek[:, k - 1 : L, :].unsqueeze(2),
                )
                dz_k = dz_k_raw.squeeze(2)
                dp_k = dp_k_raw.squeeze(2)
                r_k = r_k_raw.squeeze(2)
                end_k = end_k_raw.squeeze(2)
                z_hat_next = self.z_norm(z_hat_in + dz_k)

                l_dp_k = (
                    F.smooth_l1_loss(dp_k, dp_tgt_k, beta=beta_dp, reduction="none").mean(dim=-1)
                    * alive_aft_f
                ).sum() / n_aft
                l_dz_k, cos_k = _latent_delta_loss_and_cos(
                    dz_k,
                    dz_tgt_k,
                    alive_aft_f,
                    beta_dz,
                    z_hat=z_hat_next,
                    h_next_tgt=h_tgt_k,
                )
                l_r_k = (
                    F.smooth_l1_loss(r_k, r_tgt_k, beta=beta_r, reduction="none") * alive_cur_f
                ).sum() / n_cur
                l_end_k = (
                    F.binary_cross_entropy_with_logits(end_k, end_tgt_k, reduction="none")
                    * alive_cur_f
                ).sum() / n_cur

                step_act_loss = (
                    float(w_dp) * l_dp_k
                    + float(w_dz) * l_dz_k
                    + float(w_r) * l_r_k
                    + 0.5 * float(w_end) * l_end_k
                )

                # 3b. Continuation open-loop step
                z_cont_in = z_cont_cur[:, :S, :]
                cdz_k, cdp_k, cr_k = self.T_cont(z_cont_in)
                z_cont_next = self.z_norm(z_cont_in + cdz_k)

                l_cdp_k = (
                    F.smooth_l1_loss(cdp_k, dp_tgt_k, beta=beta_dp, reduction="none").mean(dim=-1)
                    * alive_aft_f
                ).sum() / n_aft
                l_cdz_k, _ = _latent_delta_loss_and_cos(
                    cdz_k,
                    dz_tgt_k,
                    alive_aft_f,
                    beta_dz,
                    z_hat=z_cont_next,
                    h_next_tgt=h_tgt_k,
                )
                l_cr_k = (
                    F.smooth_l1_loss(cr_k, r_tgt_k, beta=beta_r, reduction="none") * alive_cur_f
                ).sum() / n_cur

                step_cont_loss = (
                    float(w_dp) * l_cdp_k + float(w_dz) * l_cdz_k + float(w_r) * l_cr_k
                )

                # 3c. Future V_imag supervision on open-loop imagined states (for t + k < L)
                S_v = L - k
                if S_v > 0:
                    cm_v = cm[:, k:L]
                    vc_tgt_k = torch.where(cm_v, vc_sg[:, k:L], vr_sg[:, k:L])
                    vm_v = alive_aft_f[:, :S_v]
                    n_v = vm_v.sum().clamp(min=1.0)

                    va_c, va_r = self.eval_imag_value(z_hat_next[:, :S_v, :])
                    va_act = torch.where(cm_v, va_c, va_r)
                    l_va_k = (
                        F.smooth_l1_loss(va_act, vc_tgt_k, beta=beta_v, reduction="none") * vm_v
                    ).sum() / n_v
                    step_act_loss = step_act_loss + 0.5 * float(w_v_imag) * l_va_k

                    vc_c, vc_r = self.eval_imag_value(z_cont_next[:, :S_v, :])
                    vc_act = torch.where(cm_v, vc_c, vc_r)
                    l_vc_k = (
                        F.smooth_l1_loss(vc_act, vc_tgt_k, beta=beta_v, reduction="none") * vm_v
                    ).sum() / n_v
                    step_cont_loss = step_cont_loss + 0.5 * float(w_v_imag) * l_vc_k

                step_w = float(unroll_decay) ** (k - 1)
                unroll_act_acc = unroll_act_acc + step_w * step_act_loss
                unroll_cont_acc = unroll_cont_acc + step_w * step_cont_loss
                unroll_w_sum += step_w

                if k == target_k_metric:
                    with torch.no_grad():
                        dp_r2_k4 = _masked_r2(dp_k, dp_tgt_k, alive_aft_f)
                        dz_cos_k4 = cos_k.detach()

                z_hat_cur = z_hat_next
                z_cont_cur = z_cont_next
                alive_prev = alive_after

            if unroll_w_sum > 0.0:
                loss_unroll_act = unroll_act_acc / unroll_w_sum
                loss_unroll_cont = 0.5 * loss_cont_k1 + 0.5 * (unroll_cont_acc / unroll_w_sum)
            else:
                loss_unroll_act = h_sg.new_zeros(())
                loss_unroll_cont = loss_cont_k1

            # ── 4. Same-Turn FiLM_opt Consistency Loss (update_options) ───────
            if L >= 2 and A >= 2:
                rem_mask = mask[:, : L - 1, :].clone()
                rem_mask.scatter_(2, act[:, : L - 1].unsqueeze(-1), False)
                has_rem = rem_mask.any(dim=-1)
                same_turn = (
                    (~end_turn_tgt[:, : L - 1])
                    & valid_1[:, : L - 1]
                    & cm[:, : L - 1]
                    & cm[:, 1:]
                    & has_rem
                )  # [B, L-1]

                H_opts_1 = self.update_options(
                    ho_sg[:, : L - 1, :, :],
                    z_hat_1[:, : L - 1, :].detach(),
                    chosen_dz_1[:, : L - 1, :].detach(),
                )  # [B, L-1, A, D]

                tgt_opt = chosen_ho[:, 1:, :]  # [B, L-1, D] (already detached)
                with torch.no_grad():
                    cand_n = F.normalize(H_opts_1.detach(), dim=-1, eps=1e-6)
                    tgt_n = F.normalize(tgt_opt, dim=-1, eps=1e-6).unsqueeze(-2)
                    cos_all = (cand_n * tgt_n).sum(dim=-1)  # [B, L-1, A]
                    cos_masked = torch.where(rem_mask, cos_all, torch.full_like(cos_all, -2.0))
                    best_opt_idx = cos_masked.argmax(dim=-1)  # [B, L-1]

                matched_pred = torch.gather(
                    H_opts_1,
                    2,
                    best_opt_idx.unsqueeze(-1).unsqueeze(-1).expand(B, L - 1, 1, D),
                ).squeeze(2)  # [B, L-1, D]

                film_l1 = F.smooth_l1_loss(
                    matched_pred, tgt_opt, beta=beta_dz, reduction="none"
                ).mean(dim=-1)
                mp_n = F.normalize(matched_pred, dim=-1, eps=1e-6)
                to_n = F.normalize(tgt_opt, dim=-1, eps=1e-6)
                film_cos = 1.0 - (mp_n * to_n).sum(dim=-1)
                fv = same_turn.float()
                loss_film = ((film_l1 + 0.5 * film_cos) * fv).sum() / fv.sum().clamp(min=1.0)
            else:
                loss_film = h_sg.new_zeros(())

            # ── 5. Total Differentiable Loss & Detached Telemetry ─────────────
            loss_total = (
                float(w_dp) * loss_dp_1
                + float(w_dz) * loss_dz_1
                + float(w_r) * loss_r_1
                + float(w_end) * loss_end_1
                + float(w_v_imag) * loss_v_imag
                + float(w_q_cal) * loss_q_cal
                + float(w_lat_pi) * loss_lat_pi
                + float(w_unroll) * loss_unroll_act
                + float(w_cont) * loss_unroll_cont
                + float(w_film) * loss_film
            )

            with torch.no_grad():
                end_acc = ((chosen_end_1 > 0.0) == end_turn_tgt).float().mean()
                q_cal_mae = (q1_chosen - ret_sg).abs().mean()
                v_imag_mae = torch.where(
                    cm, (v_cur_c - vc_sg).abs(), (v_cur_r - vr_sg).abs()
                ).mean()
                valid_frac = valid_1_f.mean()

        return {
            "loss_total": loss_total,
            "loss_dp_1": loss_dp_1,
            "loss_dz_1": loss_dz_1,
            "loss_r_1": loss_r_1,
            "loss_end_1": loss_end_1,
            "loss_v_imag": loss_v_imag,
            "loss_q_cal": loss_q_cal,
            "loss_lat_pi": loss_lat_pi,
            "loss_unroll_act": loss_unroll_act,
            "loss_unroll_cont": loss_unroll_cont,
            "loss_film": loss_film,
            "dp_r2_k1": dp_r2_k1.detach(),
            "dp_r2_k4": dp_r2_k4.detach(),
            "dz_cos_k1": dz_cos_k1.detach(),
            "dz_cos_k4": dz_cos_k4.detach(),
            "end_acc": end_acc.detach(),
            "q_cal_mae": q_cal_mae.detach(),
            "v_imag_mae": v_imag_mae.detach(),
            "valid_frac": valid_frac.detach(),
        }
