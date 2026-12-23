"""A7: Equivariant Token-Space Fast-Weight World Model (Equivariant-CDV).

Built directly from the controlled X-ray of Domain 3 (`RuleShift-Seq mod_multiply`):
- X-ray Part 1 proved that frozen `V_slow` ALREADY achieves 80%-95% on `mod_multiply` at H=2..3
  when fed accurate next states (`100%` on all other worlds at H=2).
- X-ray Part 2 proved that monolithic global-latent `S_fast` (`A6.1`) could NOT reduce `mod_multiply`
  prediction MSE (`0.056 -> 0.059`) because global `delta_z` tangles `(slot_index, symbol, goal)`,
  causing updates across different slots and goals to cancel out!

Architectural Breakthrough in A7 (~21K slow params, ZERO `deltas`, ZERO test-time backprop):
1. **Mixture-of-Relations Slow Dynamics + Relative-Edge Peer Attention**:
   - `rel_i = Softmax(rel_net(p_i))` gates `R=3` slow dynamics experts with NO direct `p_i` bypass,
     so slow dynamics backprop AUTOMATICALLY discovers crisp relation prototypes (e.g., cursor,
     right neighbor, inactive/far entities) with zero hand-labeling.
   - `peer_edge_net(edge_ij)` attends over pairwise relative offsets `edge_ij` (T5/RoPE-style
     translation equivariance), so local `swap` during pretraining transfers 100% zero-shot to
     global cyclic `rotate_left` across all 4 registers!

2. **Symmetric Equivariant Per-Entity Fast Dynamics (`S_tok` + `S_copy` shared across ALL N tokens)**:
   - Every entity token's next mutable state `u'_i` is predicted by ONE shared equivariant fast operator:
       u'_i = u_i + f_slow(u_i, m_i, rel_i, e_tilde)
                  + x_copy(rel_i, e_tilde, m_i - u_i)^T S_copy
                  + psi_local(rel_i, e_tilde, u_i)^T S_tok
   - ALL `R=3` relation gates carry the full Kronecker `(e_tilde x u_i)` block (zero gate-permutation
     asymmetry!), giving exact closed-form linear expressivity for ANY nonlinear finite-field rule
     like `(2s+3)%5` plus coupled neighbor ripples, while `S_copy` adapts global `rotate_left` in 1 shot!
   - Every real transition yields `N` equivariant samples (`4x` data efficiency) that transfer 100%
     zero-shot across ALL register slots and ALL target goals!

3. **Invariant Next-State Outcome Head + Written-Entity Fast Hazard Residual + Recursive H=3 Beam**:
   - Imagined `(g'_mut, u'_1..N, c_static, p')` feeds directly back into frozen `GatedEntityBlock`
     -> `z_next` -> `V_slow(z_next)` AND invariant `trans_rew_head(z_cur, z_next)` + `trans_done_head(z_next)`,
     so reaching a goal under an unseen algebraic law (`mod_multiply`) IMMEDIATELY triggers the exact
     invariant victory reward & termination with ZERO hardcoded match/distance formulas!
   - Novel world-specific hazards (`cursed_symbol`) are captured in 1 shot by `out_rls + Surprise KV`
     keyed on modified entity states (`written_u_rel`) + action.
   - Strict parameter parity (`< 24,606`), ZERO `WorldLaw` leakage, ZERO `deltas`, `0.0pp` forgetting.
"""

from __future__ import annotations

import copy
from typing import Callable
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ruleshift.agent import BaseAgent
from ruleshift.env import NUM_ACTIONS, OBS_DIM
from ruleshift.models.entity_triple_fast_cdv import GatedEntityBlock
from ruleshift.models.gated_triple_fast_cdv import _SurpriseKVMemory
from ruleshift.models.latent_cdv import _vicreg_loss
from ruleshift.models.universal_latent_cdv import default_onehot_action_encoder


# --- Pure Observation Splitters & Relative Topology Helpers ---
# ZERO WorldLaw leakage, ZERO hardcoded match/distance formulas!

_SEQ_REL_TABLE = np.zeros((4, 4, 4), dtype=np.float32)
for _cur in range(4):
    for _i in range(4):
        _SEQ_REL_TABLE[_cur, _i, (_i - _cur) % 4] = 1.0

# Static pairwise relative-offset edge matrix for a 4-register cyclic tape: edge[i, j, (j-i)%4] = 1
_SEQ_REL_EDGES = np.zeros((4, 4, 4), dtype=np.float32)
for _i in range(4):
    for _j in range(4):
        _SEQ_REL_EDGES[_i, _j, (_j - _i) % 4] = 1.0


def seq_pos_from_global(g_mut: np.ndarray) -> np.ndarray:
    """Compute `(4, 4)` relative-to-cursor features smoothly from `g_mut[:4]`."""
    if g_mut.ndim == 1:
        cur_p = np.clip(g_mut[:4], 0.0, 1.0)
        s = float(cur_p.sum())
        cur_p = cur_p / s if s > 1e-6 else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        return np.einsum("c,cid->id", cur_p, _SEQ_REL_TABLE).astype(np.float32)
    cur_p = np.clip(g_mut[:, :4], 0.0, 1.0)
    s = np.maximum(cur_p.sum(axis=-1, keepdims=True), 1e-6)
    cur_p = cur_p / s
    return np.einsum("bc,cid->bid", cur_p, _SEQ_REL_TABLE).astype(np.float32)


def seq_pos_from_global_torch(g_mut: torch.Tensor) -> torch.Tensor:
    """Torch version of `seq_pos_from_global` for batched recursive rollouts."""
    tbl = torch.from_numpy(_SEQ_REL_TABLE).to(g_mut.device)
    cur_p = torch.clamp(g_mut[:, :4], 0.0, 1.0)
    cur_p = cur_p / cur_p.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    return torch.einsum("bc,cid->bid", cur_p, tbl)


def seq_obs_to_equivariant(obs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pure state view for RuleShift-Seq: mutable cursor/step + 4 mutable symbols + 4 static goals.

    Strictly omits precomputed match_frac / circular-distance shortcuts (`obs[4..9]`, `obs[12..15]`)
    so the entity encoder learns goal matching cleanly and supports self-contained multi-step rollouts!
    """
    g_mut = np.concatenate([obs[0:4], obs[10:11]]).astype(np.float32)  # (5,)
    u = np.zeros((4, 5), dtype=np.float32)
    c_stat = np.zeros((4, 5), dtype=np.float32)
    for i in range(4):
        u[i] = obs[16 + i * 5 : 16 + (i + 1) * 5]
        c_stat[i] = obs[36 + i * 5 : 36 + (i + 1) * 5]
    p = seq_pos_from_global(g_mut)
    return g_mut, u, c_stat, p


def seq_rel_edges() -> np.ndarray:
    """Return static `(4, 4, 4)` pairwise cyclic-offset edges for RuleShift-Seq."""
    return _SEQ_REL_EDGES.copy()


class _BlockSPDLinearRLS:
    """Anisotropic Joseph-Form SPD-RLS supporting arbitrary feature blocks."""

    __slots__ = ("basis_dim", "out_dim", "rls_gamma", "clip_err", "clip_w", "_eye_k", "_prior_P0", "S", "P")

    def __init__(
        self,
        block_dims: tuple[int, ...],
        block_lambdas: tuple[float, ...],
        out_dim: int,
        *,
        rls_gamma: float = 0.996,
        clip_err: float = 1.5,
        clip_w: float = 2.5,
    ) -> None:
        self.basis_dim = sum(block_dims)
        self.out_dim = out_dim
        self.rls_gamma = float(rls_gamma)
        self.clip_err = float(clip_err)
        self.clip_w = float(clip_w)

        self._eye_k = np.eye(self.basis_dim, dtype=np.float32)
        prior_diag = np.concatenate(
            [np.full(d, 1.0 / float(lam), dtype=np.float32) for d, lam in zip(block_dims, block_lambdas)]
        )
        self._prior_P0 = np.diag(prior_diag)
        self.S = np.zeros((self.basis_dim, out_dim), dtype=np.float32)
        self.P = self._prior_P0.copy()

    def reset(self) -> None:
        self.S.fill(0.0)
        self.P = self._prior_P0.copy()

    def predict(self, psi: np.ndarray) -> np.ndarray:
        return psi @ self.S

    def uncertainty(self, psi: np.ndarray) -> np.ndarray:
        p_psi = psi @ self.P
        return np.sqrt(np.maximum(0.0, np.sum(psi * p_psi, axis=-1)))

    def update(self, psi: np.ndarray, residual: np.ndarray, *, obs_noise_var: float = 1.0) -> None:
        err = np.clip(residual, -self.clip_err, self.clip_err)
        p_psi = self.P @ psi
        r_var = max(float(obs_noise_var), 1e-3)
        denom = r_var + float(np.dot(psi, p_psi))
        gain = p_psi / max(denom, 1e-6)

        self.S = np.clip(self.S + np.outer(gain, err), -self.clip_w, self.clip_w)
        # Exact O(K^2) algebraic identity for Kalman Joseph form (I - g psi^T) P (I - psi g^T) + R * g g^T
        gv = np.outer(gain, p_psi)
        P_post = self.P - gv - gv.T + denom * np.outer(gain, gain)
        leak = 1.0 - self.rls_gamma
        self.P = (1.0 - leak) * P_post + leak * self._prior_P0
        self.P = 0.5 * (self.P + self.P.T)


class EquivariantEntityWorldNet(nn.Module):
    """~21K-param Equivariant Entity-Transformer + Per-Entity World Model + Invariant Value & Outcome."""

    def __init__(
        self,
        *,
        g_mut_dim: int = 5,
        u_dim: int = 5,
        c_static_dim: int = 5,
        pos_dim: int = 4,
        edge_dim: int = 4,
        action_dim: int = NUM_ACTIONS,
        d_model: int = 24,
        num_heads: int = 2,
        num_layers: int = 1,
        ffn_mult: int = 2,
        num_rel_gates: int = 3,
        num_peer_heads: int = 2,
        latent_dim: int = 20,
        out_hidden: int = 36,
        out_nl_dim: int = 12,
        val_hidden: int = 48,
    ) -> None:
        super().__init__()
        self.g_mut_dim = g_mut_dim
        self.u_dim = u_dim
        self.c_static_dim = c_static_dim
        self.pos_dim = pos_dim
        self.edge_dim = edge_dim
        self.action_dim = action_dim
        self.d_model = d_model
        self.num_rel_gates = num_rel_gates
        self.num_peer_heads = num_peer_heads
        self.latent_dim = latent_dim
        self.out_hidden = out_hidden
        self.out_nl_dim = out_nl_dim

        # Symmetric Equivariant Fast Basis Dims (zero gate-permutation asymmetry!)
        # 1. Local symbol transitions: ALL R gates carry full Kronecker (e_tilde x u_i)
        self.local_tok_basis_dim = num_rel_gates * action_dim * u_dim  # e.g. 3*5*5 = 75
        # 2. Equivariant peer-copy: global (A*Hp) + per-relation (R*A*Hp) scalar weights on (m_i - u_i)
        self.peer_copy_global_dim = action_dim * num_peer_heads  # e.g. 10 (1-shot rotate_left!)
        self.peer_copy_rel_dim = num_rel_gates * action_dim * num_peer_heads  # e.g. 30 (swap!)
        self.peer_copy_basis_dim = self.peer_copy_global_dim + self.peer_copy_rel_dim  # 40
        # 3. Global mutable pointer transitions: e_tilde + (g_mut x e_tilde)
        self.glob_basis_dim = action_dim + g_mut_dim * action_dim  # e.g. 30
        # 4. World-specific outcome hazard residual: e_tilde + written_u_rel + next_u_rel + nl_out
        self.out_basis_dim = action_dim + num_rel_gates * u_dim + num_rel_gates * u_dim + out_nl_dim
        self.out_key_dim = num_rel_gates * u_dim + action_dim + latent_dim

        # 1. Nonlinear 2-Layer Entity Input Encoder + GatedEntityBlock Transformer
        #    2-layer ent_in_proj lets each entity compute exact state-vs-goal comparison BEFORE attention!
        self.ent_in_proj = nn.Sequential(
            nn.Linear(u_dim + c_static_dim + pos_dim, d_model),
            nn.RMSNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.glob_embed = nn.Sequential(
            nn.Linear(g_mut_dim, d_model),
            nn.RMSNorm(d_model),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList(
            [GatedEntityBlock(d_model, num_heads=num_heads, ffn_mult=ffn_mult) for _ in range(num_layers)]
        )
        self.final_norm = nn.RMSNorm(d_model)
        self.z_proj = nn.Linear(d_model * 2 + g_mut_dim, latent_dim)

        # 2. Mixture-of-Relations Gate Network (rel_net(p) -> R prototypes)
        self.rel_net = nn.Sequential(
            nn.Linear(pos_dim, 16),
            nn.SiLU(),
            nn.Linear(16, num_rel_gates),
        )

        # 3. Translation-Equivariant Relative-Edge Peer Attention (automatically discovers +1/-1 neighbors!)
        self.peer_edge_net = nn.Linear(edge_dim, num_peer_heads, bias=False)

        # 4. Mixture-of-Relations Slow Per-Entity Dynamics Prior (NO raw `p` bypass! Forces crisp `rel`!)
        #    Strictly ignores c_static_i (goal) so slow physics is 100% goal-invariant!
        self.tok_stem = nn.Sequential(
            nn.Linear(u_dim * (1 + num_peer_heads) + action_dim, 36),
            nn.RMSNorm(36),
            nn.SiLU(),
        )
        self.tok_experts = nn.Linear(36, num_rel_gates * u_dim)

        # 5. Global Mutable Pointer Dynamics Prior: (g_mut, e_a) -> prior_dg
        self.glob_dyn = nn.Sequential(
            nn.Linear(g_mut_dim + action_dim, 32),
            nn.RMSNorm(32),
            nn.SiLU(),
            nn.Linear(32, g_mut_dim),
        )

        # 6. Invariant State-Transition Outcome Prior: (z_cur, z_next) -> (prior_rew, done_logit)
        #    100% invariant to world physics shifts! Goal wins fire immediately on imagined z_next!
        self.trans_out_trunk = nn.Sequential(
            nn.Linear(latent_dim * 3, out_hidden),
            nn.RMSNorm(out_hidden),
            nn.SiLU(),
            nn.Linear(out_hidden, out_hidden),
            nn.RMSNorm(out_hidden),
            nn.SiLU(),
        )
        self.trans_rew_head = nn.Linear(out_hidden, 1)
        self.trans_done_head = nn.Linear(out_hidden, 1)
        self.out_basis_h = nn.Linear(out_hidden, out_nl_dim)

        # 7. Invariant Latent Value Head V_slow(z) -> scalar
        self.value_head = nn.Sequential(
            nn.Linear(latent_dim, val_hidden),
            nn.RMSNorm(val_hidden),
            nn.SiLU(),
            nn.Linear(val_hidden, val_hidden),
            nn.RMSNorm(val_hidden),
            nn.SiLU(),
            nn.Linear(val_hidden, 1),
        )

    def encode_state(
        self,
        g_mut: torch.Tensor,
        u: torch.Tensor,
        c_static: torch.Tensor,
        p: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode `(g_mut[B,Dg], u[B,N,Du], c_static[B,N,Dc], p[B,N,Dp])` -> `(z, h_state, E_ctx)`."""
        g_tok = self.glob_embed(g_mut).unsqueeze(1)  # (B, 1, D)
        e_in = self.ent_in_proj(torch.cat([u, c_static, p], dim=-1))  # (B, N, D)
        x = torch.cat([g_tok, e_in], dim=1)  # (B, 1+N, D)
        for blk in self.blocks:
            x = blk(x)
        x = self.final_norm(x)
        h_glob = x[:, 0, :]
        E_ctx = x[:, 1:, :]
        h_pool = E_ctx.mean(dim=1)
        h_state = torch.cat([h_glob, h_pool], dim=-1)
        z = self.z_proj(torch.cat([h_state, g_mut], dim=-1))
        return z, h_state, E_ctx

    def peer_and_relations(
        self,
        u: torch.Tensor,
        p: torch.Tensor,
        rel_edges: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute translation-equivariant peer states `m [B,N,Hp,Du]`, `beta [Hp,N,N]`, and `rel [B,N,R]`."""
        B, N, _ = u.shape
        rel = F.softmax(self.rel_net(p), dim=-1)  # (B, N, R)

        # Pairwise relative-edge attention logits: (N, N, Hp) -> (Hp, N, N), self-masked!
        logits = self.peer_edge_net(rel_edges).permute(2, 0, 1) * 3.0  # (Hp, N, N)
        eye = torch.eye(N, device=u.device, dtype=torch.bool).unsqueeze(0)
        logits = logits.masked_fill(eye, -1e9)
        beta = F.softmax(logits, dim=-1)  # (Hp, N, N)
        m = torch.einsum("hij,bjd->bihd", beta, u)  # (B, N, Hp, Du)
        return m, rel, beta

    def forward_dynamics_priors(
        self,
        g_mut: torch.Tensor,
        u: torch.Tensor,
        p: torch.Tensor,
        e_tilde: torch.Tensor,
        rel_edges: torch.Tensor,
        *,
        compute_fast_bases: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Compute equivariant per-entity & global dynamics priors (+ optional fast feature bases)."""
        B, N, Du = u.shape
        A = self.action_dim
        Hp = self.num_peer_heads
        R = self.num_rel_gates

        m, rel, beta = self.peer_and_relations(u, p, rel_edges)  # m: (B,N,Hp,Du), rel: (B,N,R)
        m_flat = m.reshape(B, N, Hp * Du)
        e_exp = e_tilde.unsqueeze(1).expand(B, N, A)

        # 1. Mixture-of-Relations Slow Per-Entity Prior (NO direct `p` input -> forces crisp `rel`!)
        h_tok = self.tok_stem(torch.cat([u, m_flat, e_exp], dim=-1))  # (B, N, 36)
        expert_outs = self.tok_experts(h_tok).view(B, N, R, Du)
        prior_du = torch.einsum("bnr,bnrd->bnd", rel, expert_outs)  # (B, N, Du)

        # 4. Global Mutable Pointer Prior
        prior_dg = self.glob_dyn(torch.cat([g_mut, e_tilde], dim=-1))

        out: dict[str, torch.Tensor] = {
            "prior_du": prior_du,
            "prior_dg": prior_dg,
            "rel": rel,
            "beta": beta,
        }
        if not compute_fast_bases:
            return out

        # 2. Symmetric Equivariant Local Fast Basis: ALL R gates carry full Kronecker (e_tilde x u_i)!
        eu_outer = torch.einsum("bna,bnd->bnad", e_exp, u).reshape(B, N, A * Du)
        psi_local = torch.einsum("bnr,bnk->bnrk", rel, eu_outer).reshape(B, N, R * A * Du)

        # 3. Equivariant Peer-Copy Fast Regressors: Global (A*Hp) + Per-Relation (R*A*Hp)
        peer_diffs = m - u.unsqueeze(2)  # (B, N, Hp, Du)
        x_copy_glob = torch.einsum("ba,bnhd->bndah", e_tilde, peer_diffs).reshape(B, N, Du, A * Hp)
        ra_gate = torch.einsum("bnr,ba->bnra", rel, e_tilde)
        x_copy_rel = torch.einsum("bnra,bnhd->bndrah", ra_gate, peer_diffs).reshape(B, N, Du, R * A * Hp)
        x_copy = torch.cat([x_copy_glob, x_copy_rel], dim=-1)  # (B, N, Du, A*Hp + R*A*Hp)

        ga_outer = torch.einsum("bg,ba->bga", g_mut, e_tilde).reshape(B, self.g_mut_dim * A)
        psi_glob = torch.cat([e_tilde, 0.7 * ga_outer], dim=-1)

        out["psi_local"] = psi_local
        out["x_copy"] = x_copy
        out["psi_glob"] = psi_glob
        return out

    def forward_outcome(
        self,
        z_cur: torch.Tensor,
        z_next: torch.Tensor,
        u_cur: torch.Tensor,
        u_next: torch.Tensor,
        rel: torch.Tensor,
        e_tilde: torch.Tensor,
        *,
        compute_fast_bases: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Compute invariant state-transition outcome prior `(z_cur, z_next)` (+ optional fast hazard basis)."""
        B, N, Du = u_cur.shape
        R = self.num_rel_gates

        oh = self.trans_out_trunk(torch.cat([z_cur, z_next, z_next - z_cur], dim=-1))
        prior_rew = self.trans_rew_head(oh).squeeze(-1)
        done_logit = self.trans_done_head(oh).squeeze(-1)
        out: dict[str, torch.Tensor] = {
            "prior_rew": prior_rew,
            "done_logit": done_logit,
        }
        if not compute_fast_bases:
            return out

        nl_out = torch.tanh(self.out_basis_h(oh))
        write_mask = ((u_next - u_cur).abs().sum(dim=-1) * 0.5).clamp(0.0, 1.0)  # (B, N)
        rel_norm = rel / rel.sum(dim=1, keepdim=True).clamp_min(1e-4)  # normalize per gate across N
        written_u_rel = torch.einsum("bnr,bn,bnd->brd", rel_norm, write_mask, u_next).reshape(B, R * Du)
        next_u_rel = torch.einsum("bnr,bnd->brd", rel_norm, u_next).reshape(B, R * Du)

        psi_out = torch.cat([e_tilde, written_u_rel, 0.45 * next_u_rel, 0.45 * nl_out], dim=-1)
        key_out = F.normalize(
            torch.cat(
                [
                    0.80 * F.normalize(written_u_rel, p=2, dim=-1, eps=1e-6),
                    0.55 * F.normalize(e_tilde, p=2, dim=-1, eps=1e-6),
                    0.25 * F.normalize(z_next, p=2, dim=-1, eps=1e-6),
                ],
                dim=-1,
            ),
            p=2,
            dim=-1,
        )
        out["psi_out"] = psi_out
        out["key_out"] = key_out
        return out

    def value(self, z: torch.Tensor) -> torch.Tensor:
        return self.value_head(z).squeeze(-1)


class EquivariantEntityCDVAgent(BaseAgent):
    """A7: Equivariant Per-Entity Fast-Weight World Model + Recursive H=3 Beam Imagination."""

    def __init__(
        self,
        *,
        obs_dim: int = OBS_DIM,
        num_actions: int = NUM_ACTIONS,
        action_dim: int | None = None,
        action_encoder: Callable[[np.ndarray, int], np.ndarray] | None = None,
        obs_splitter: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = seq_obs_to_equivariant,
        pos_updater_torch: Callable[[torch.Tensor], torch.Tensor] = seq_pos_from_global_torch,
        rel_edges: np.ndarray | None = None,
        g_mut_dim: int = 5,
        u_dim: int = 5,
        c_static_dim: int = 5,
        pos_dim: int = 4,
        # Planning horizon (batched H=3 beam imagination inside equivariant entity world model!)
        rollout_depth: int = 3,
        beam_per_branch: int = 2,
        step_blend_h2: float = 0.72,
        step_blend_h3: float = 0.65,
        # Bayesian Input Rebinding & Model-Selection Gate
        enable_rebind: bool = True,
        enable_bma_gate: bool = True,
        rebind_temp: float = 0.08,
        rebind_prior_p0: float = 0.90,
        rebind_decay: float = 0.96,
        bma_prior_logit: float = -2.0,
        bma_temp: float = 0.05,
        bma_decay: float = 0.96,
        # Fast-weight regularization
        rls_gamma: float = 0.996,
        enable_kv_memory: bool = True,
        expectile_tau: float = 0.65,
        explore_bonus: float = 0.14,
        adapt_temp: float = 0.07,
        lr: float = 1.5e-3,
        gamma: float = 0.96,
        replay_capacity: int = 10000,
        seed: int = 0,
        name: str = "A7_equivariant_cdv",
    ) -> None:
        torch.manual_seed(seed)
        self.name = name
        self.rng = np.random.default_rng(seed)

        self.obs_dim = obs_dim
        self.num_actions = num_actions
        self.action_dim = num_actions if action_dim is None else action_dim
        self.action_encoder = (
            default_onehot_action_encoder(num_actions) if action_encoder is None else action_encoder
        )
        self.obs_splitter = obs_splitter
        self.pos_updater_torch = pos_updater_torch
        edges_np = seq_rel_edges() if rel_edges is None else np.asarray(rel_edges, dtype=np.float32)
        self._rel_edges_t = torch.from_numpy(edges_np)
        self.g_mut_dim = g_mut_dim
        self.u_dim = u_dim
        self.c_static_dim = c_static_dim
        self.pos_dim = pos_dim

        self.net = EquivariantEntityWorldNet(
            g_mut_dim=g_mut_dim,
            u_dim=u_dim,
            c_static_dim=c_static_dim,
            pos_dim=pos_dim,
            edge_dim=edges_np.shape[-1],
            action_dim=self.action_dim,
        )
        self.ema_net = copy.deepcopy(self.net)
        for p in self.ema_net.parameters():
            p.requires_grad_(False)
        self.opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=1e-4)

        self.rollout_depth = int(rollout_depth)
        self.beam_per_branch = int(beam_per_branch)
        self.step_blend_h2 = float(step_blend_h2)
        self.step_blend_h3 = float(step_blend_h3)
        self.enable_rebind = bool(enable_rebind)
        self.enable_bma_gate = bool(enable_bma_gate)
        self.rebind_temp = float(rebind_temp)
        p0 = float(np.clip(rebind_prior_p0, 0.5, 0.99))
        self.rebind_prior_bias = float(np.log((p0 / (1.0 - p0)) * max(1, self.action_dim - 1)))
        self.rebind_decay = float(rebind_decay)
        self.bma_prior_logit = float(bma_prior_logit)
        self.bma_temp = float(bma_temp)
        self.bma_decay = float(bma_decay)
        self.enable_kv_memory = bool(enable_kv_memory)
        self.expectile_tau = float(expectile_tau)
        self.explore_bonus = float(explore_bonus)
        self.adapt_temp = float(adapt_temp)
        self.gamma = float(gamma)
        self.replay_capacity = replay_capacity

        self.training_mode: bool = False
        self._train_episodes: int = 0

        # Fast Memory 1: Scale-Invariant Bayesian Action Rebinding
        self._eye_a_np = np.eye(self.action_dim, dtype=np.float32)
        self._eye_a_t = torch.eye(self.action_dim, dtype=torch.float32)
        self._prior_L0 = self.rebind_prior_bias * self._eye_a_np
        self.fast_L = self._prior_L0.copy()
        self.fast_E = self._eye_a_t.clone()
        self._sync_fast_E()

        # Fast Memory 2: Symmetric Equivariant Per-Entity World Model (H_id vs H_rebind)
        A, Du, R = self.action_dim, self.u_dim, self.net.num_rel_gates
        tok_blocks = tuple(A * Du for _ in range(R))
        tok_lams = tuple(0.16 for _ in range(R))
        self.tok_rls_id = _BlockSPDLinearRLS(tok_blocks, tok_lams, Du, rls_gamma=rls_gamma)
        self.tok_rls_rb = _BlockSPDLinearRLS(tok_blocks, tok_lams, Du, rls_gamma=rls_gamma)

        # Peer-copy fast weights: global (1-shot rotate_left!) + per-relation (swap!)
        copy_blocks = (self.net.peer_copy_global_dim, self.net.peer_copy_rel_dim)
        copy_lams = (0.18, 0.40)
        self.copy_rls_id = _BlockSPDLinearRLS(copy_blocks, copy_lams, 1, rls_gamma=rls_gamma)
        self.copy_rls_rb = _BlockSPDLinearRLS(copy_blocks, copy_lams, 1, rls_gamma=rls_gamma)

        # Global mutable pointer fast weights
        self.glob_rls_id = _BlockSPDLinearRLS((A, g_mut_dim * A), (0.35, 0.45), g_mut_dim, rls_gamma=rls_gamma)
        self.glob_rls_rb = _BlockSPDLinearRLS((A, g_mut_dim * A), (0.35, 0.45), g_mut_dim, rls_gamma=rls_gamma)

        # Outcome hazard residual [reward, done] + 1-Shot Surprise KV
        out_blocks = (A, R * Du, R * Du, self.net.out_nl_dim)
        out_lams = (0.85, 0.22, 0.65, 2.0)
        self.out_rls_id = _BlockSPDLinearRLS(out_blocks, out_lams, 2, rls_gamma=rls_gamma)
        self.out_rls_rb = _BlockSPDLinearRLS(out_blocks, out_lams, 2, rls_gamma=rls_gamma)
        self.kv_id = _SurpriseKVMemory(self.net.out_key_dim, 2, capacity=48, sim_thresh=0.72, beta=14.0, ridge=0.06)
        self.kv_rb = _SurpriseKVMemory(self.net.out_key_dim, 2, capacity=48, sim_thresh=0.72, beta=14.0, ridge=0.06)

        self.bma_logit: float = self.bma_prior_logit
        self._fast_steps: int = 0

        # Replay buffers (store pre-split entity tuples so _train_step does zero per-batch splitting!)
        self._ep_cur: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        self._ep_tok: list[np.ndarray] = []
        self._ep_nxt: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        self._ep_rewards: list[float] = []
        self._ep_dones: list[bool] = []
        self._episodes_since_update: int = 0

        self._rep_g: list[np.ndarray] = []
        self._rep_u: list[np.ndarray] = []
        self._rep_c: list[np.ndarray] = []
        self._rep_p: list[np.ndarray] = []
        self._rep_tok: list[np.ndarray] = []
        self._rep_ng: list[np.ndarray] = []
        self._rep_nu: list[np.ndarray] = []
        self._rep_nc: list[np.ndarray] = []
        self._rep_np: list[np.ndarray] = []
        self._rep_reward: list[float] = []
        self._rep_done: list[bool] = []
        self._rep_mc_ret: list[float] = []

    def set_training_mode(self, mode: bool) -> None:
        self.training_mode = mode

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.net.parameters() if p.requires_grad)

    @property
    def rebind_weight(self) -> float:
        if not self.enable_rebind or self.training_mode:
            return 0.0
        if not self.enable_bma_gate:
            return 1.0
        return float(1.0 / (1.0 + np.exp(-np.clip(self.bma_logit, -15.0, 15.0))))

    def reset_fast_state(self) -> None:
        self.fast_L = self._prior_L0.copy()
        self._sync_fast_E()
        self.tok_rls_id.reset()
        self.tok_rls_rb.reset()
        self.copy_rls_id.reset()
        self.copy_rls_rb.reset()
        self.glob_rls_id.reset()
        self.glob_rls_rb.reset()
        self.out_rls_id.reset()
        self.out_rls_rb.reset()
        self.kv_id.reset()
        self.kv_rb.reset()
        self.bma_logit = self.bma_prior_logit
        self._fast_steps = 0
        self._ep_cur.clear()
        self._ep_tok.clear()
        self._ep_nxt.clear()
        self._ep_rewards.clear()
        self._ep_dones.clear()

    def _sync_fast_E(self) -> None:
        if not self.enable_rebind:
            self.fast_E = self._eye_a_t.clone()
            return
        shifted = self.fast_L - self.fast_L.max(axis=-1, keepdims=True)
        exps = np.exp(np.clip(shifted, -30.0, 0.0))
        probs = exps / np.maximum(exps.sum(axis=-1, keepdims=True), 1e-8)
        self.fast_E = torch.from_numpy(probs.astype(np.float32))

    def _split_batch(self, obs_list: list[np.ndarray]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        gs, us, cs, ps = [], [], [], []
        for o in obs_list:
            g, u, c, p = self.obs_splitter(o)
            gs.append(g)
            us.append(u)
            cs.append(c)
            ps.append(p)
        return (
            torch.from_numpy(np.asarray(gs, dtype=np.float32)),
            torch.from_numpy(np.asarray(us, dtype=np.float32)),
            torch.from_numpy(np.asarray(cs, dtype=np.float32)),
            torch.from_numpy(np.asarray(ps, dtype=np.float32)),
        )

    def _imagine_step_batch(
        self,
        g_mut: torch.Tensor,
        u: torch.Tensor,
        c_static: torch.Tensor,
        p: torch.Tensor,
        z_cur: torch.Tensor,
        tok_t: torch.Tensor,
        use_rb: bool,
        *,
        need_sigma: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray, np.ndarray, np.ndarray | None]:
        """Imagine ONE batched equivariant step -> `(next_g, next_u, next_p, z_next, r_hat, d_hat, sigma)`."""
        e_t = tok_t @ self.fast_E if use_rb else tok_t
        use_fast = not self.training_mode

        pr = self.net.forward_dynamics_priors(
            g_mut, u, p, e_t, self._rel_edges_t, compute_fast_bases=use_fast
        )

        # 1. Equivariant per-entity next mutable state
        if use_fast:
            tok_rls = self.tok_rls_rb if use_rb else self.tok_rls_id
            copy_rls = self.copy_rls_rb if use_rb else self.copy_rls_id
            glob_rls = self.glob_rls_rb if use_rb else self.glob_rls_id
            out_rls = self.out_rls_rb if use_rb else self.out_rls_id
            kv = self.kv_rb if use_rb else self.kv_id

            du_copy = (pr["x_copy"].numpy() @ copy_rls.S).squeeze(-1)  # (B, N, Du)
            psi_loc_np = pr["psi_local"].numpy()
            du_loc = psi_loc_np @ tok_rls.S  # (B, N, Du)
            next_u_np = np.clip(u.numpy() + pr["prior_du"].numpy() + du_copy + du_loc, 0.0, 1.0)
            next_g_np = np.clip(g_mut.numpy() + pr["prior_dg"].numpy() + (pr["psi_glob"].numpy() @ glob_rls.S), 0.0, 1.0)
        else:
            next_u_np = np.clip(u.numpy() + pr["prior_du"].numpy(), 0.0, 1.0)
            next_g_np = np.clip(g_mut.numpy() + pr["prior_dg"].numpy(), 0.0, 1.0)

        u_sum = np.maximum(next_u_np.sum(axis=-1, keepdims=True), 1e-5)
        next_u_t = torch.from_numpy((next_u_np / u_sum).astype(np.float32))

        c_sum = np.maximum(next_g_np[:, :4].sum(axis=-1, keepdims=True), 1e-5)
        next_g_np[:, :4] /= c_sum
        next_g_t = torch.from_numpy(next_g_np.astype(np.float32))
        next_p_t = self.pos_updater_torch(next_g_t)

        # 2. Encode imagined next entity state -> Invariant Outcome Prior (+ Fast Hazard Residual)
        z_next, _, _ = self.net.encode_state(next_g_t, next_u_t, c_static, next_p_t)
        out_pr = self.net.forward_outcome(
            z_cur, z_next, u, next_u_t, pr["rel"], e_t, compute_fast_bases=use_fast
        )

        r_hat = out_pr["prior_rew"].numpy().astype(np.float32)
        d_hat = torch.sigmoid(out_pr["done_logit"]).numpy().astype(np.float32)
        sigmas: np.ndarray | None = None

        if use_fast:
            psi_o_np = out_pr["psi_out"].numpy()
            fast_out = out_rls.predict(psi_o_np)
            if self.enable_kv_memory:
                fast_out = fast_out + kv.query(out_pr["key_out"].numpy())
            r_hat = r_hat + fast_out[:, 0]
            d_hat = np.clip(d_hat + fast_out[:, 1], 0.0, 1.0)
            if need_sigma:
                sig_out = out_rls.uncertainty(psi_o_np)
                B_sz, N_ent, K_loc = psi_loc_np.shape
                sig_tok = tok_rls.uncertainty(psi_loc_np.reshape(B_sz * N_ent, K_loc)).reshape(B_sz, N_ent).mean(axis=1)
                sigmas = 0.45 * sig_out + 0.55 * sig_tok

        return next_g_t, next_u_t, next_p_t, z_next, r_hat, d_hat, sigmas

    @torch.no_grad()
    def act(self, obs: np.ndarray, legal_mask: np.ndarray, *, deterministic: bool = False) -> int:
        legal_actions = [int(a) for a in np.flatnonzero(legal_mask)]
        if len(legal_actions) == 1:
            return legal_actions[0]

        if self.training_mode and not deterministic:
            eps_floor = max(0.05, 0.30 * (1.0 - self._train_episodes / 300.0))
            if self._train_episodes < 20 or self.rng.random() < eps_floor:
                return legal_actions[int(self.rng.integers(0, len(legal_actions)))]

        n_act = len(legal_actions)
        g0, u0, c0, p0 = self._split_batch([obs])
        z0, _, _ = self.net.encode_state(g0, u0, c0, p0)

        toks = np.asarray([self.action_encoder(obs, a) for a in legal_actions], dtype=np.float32)
        tok_t = torch.from_numpy(toks)
        use_rb = self.rebind_weight >= 0.50

        # --- Depth 1: All legal actions in 1 batched equivariant pass ---
        c1 = c0.expand(n_act, -1, -1)
        g1, u1, p1, z1, r1, d1, sigmas = self._imagine_step_batch(
            g0.expand(n_act, -1),
            u0.expand(n_act, -1, -1),
            c1,
            p0.expand(n_act, -1, -1),
            z0.expand(n_act, -1),
            tok_t,
            use_rb=use_rb,
            need_sigma=(not deterministic) and (not self.training_mode),
        )
        v1 = self.net.value(z1).numpy().astype(np.float32)

        # Fast H=1 during pretraining (zero fast weights, TD+MC teaches V_slow cleanly), full H=3 at test time!
        eff_depth = 1 if self.training_mode else self.rollout_depth

        if eff_depth >= 2:
            # --- Depth 2: All n_act x n_act = 25 pairs in 1 batched pass ---
            g1_rep = g1.repeat_interleave(n_act, dim=0)
            u1_rep = u1.repeat_interleave(n_act, dim=0)
            c1_rep = c1.repeat_interleave(n_act, dim=0)
            p1_rep = p1.repeat_interleave(n_act, dim=0)
            z1_rep = z1.repeat_interleave(n_act, dim=0)
            tok2 = tok_t.repeat(n_act, 1)

            g2, u2, p2, z2, r2, d2, _ = self._imagine_step_batch(
                g1_rep, u1_rep, c1_rep, p1_rep, z1_rep, tok2, use_rb=use_rb, need_sigma=False
            )
            v2_flat = self.net.value(z2).numpy().astype(np.float32)
            q2_flat = r2 + self.gamma * (1.0 - d2) * v2_flat
            q2_mat = q2_flat.reshape(n_act, n_act)

            if eff_depth >= 3:
                # --- Depth 3: Top-K children per Depth-1 branch -> (n_act*K)*n_act in 1 batched pass! ---
                K = min(self.beam_per_branch, n_act)
                top_j = np.argpartition(-q2_mat, K - 1, axis=1)[:, :K]  # (n_act, K)
                flat_idx = (np.arange(n_act)[:, None] * n_act + top_j).reshape(-1)  # (n_act * K,)
                idx_t = torch.from_numpy(flat_idx)
                B_beam = flat_idx.shape[0]

                g2_b = g2[idx_t].repeat_interleave(n_act, dim=0)
                u2_b = u2[idx_t].repeat_interleave(n_act, dim=0)
                c2_b = c1_rep[idx_t].repeat_interleave(n_act, dim=0)
                p2_b = p2[idx_t].repeat_interleave(n_act, dim=0)
                z2_b = z2[idx_t].repeat_interleave(n_act, dim=0)
                tok3 = tok_t.repeat(B_beam, 1)

                _, _, _, z3, r3, d3, _ = self._imagine_step_batch(
                    g2_b, u2_b, c2_b, p2_b, z2_b, tok3, use_rb=use_rb, need_sigma=False
                )
                v3_flat = self.net.value(z3).numpy().astype(np.float32)
                q3_max = (r3 + self.gamma * (1.0 - d3) * v3_flat).reshape(B_beam, n_act).max(axis=1)

                # Unbiased Bellman backup on evaluated beam nodes
                v2_eff = (1.0 - self.step_blend_h3) * v2_flat[flat_idx] + self.step_blend_h3 * q3_max
                q2_backed = r2[flat_idx] + self.gamma * (1.0 - d2[flat_idx]) * v2_eff
                q2_mat_upd = q2_mat.copy()
                q2_mat_upd[np.repeat(np.arange(n_act), K), top_j.reshape(-1)] = q2_backed
                q2_max = q2_mat_upd.max(axis=1)
            else:
                q2_max = q2_mat.max(axis=1)

            v_eff = (1.0 - self.step_blend_h2) * v1 + self.step_blend_h2 * q2_max
        else:
            v_eff = v1

        scores = r1 + self.gamma * (1.0 - d1) * v_eff

        if (not deterministic) and (sigmas is not None):
            exp_scale = self.explore_bonus / (1.0 + 0.012 * self._fast_steps)
            scores = scores + exp_scale * np.minimum(sigmas, 2.5)

        if deterministic:
            return legal_actions[int(np.argmax(scores))]

        if self.training_mode:
            frac = min(1.0, self._train_episodes / 360.0)
            temp = 0.30 * (1.0 - frac) + 0.08 * frac
        else:
            temp = self.adapt_temp

        shifted = (scores - scores.max()) / max(temp, 1e-4)
        probs = np.exp(np.clip(shifted, -30.0, 0.0))
        probs = probs / probs.sum()
        return legal_actions[int(self.rng.choice(n_act, p=probs))]

    def observe_transition(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
        deltas: np.ndarray,  # STRICTLY UNUSED
        legal_mask: np.ndarray,
        next_legal_mask: np.ndarray,
        *,
        allow_adapt: bool = True,
    ) -> None:
        del deltas, legal_mask, next_legal_mask
        if not allow_adapt:
            return

        tok = self.action_encoder(obs, action).copy()
        actual_r = float(reward)
        actual_d = 1.0 if done else 0.0

        if self.training_mode:
            # During slow pretraining, fast weights are frozen at 0 — store pre-split entity tuples directly!
            self._ep_cur.append(self.obs_splitter(obs))
            self._ep_tok.append(tok)
            self._ep_nxt.append(self.obs_splitter(next_obs))
            self._ep_rewards.append(actual_r)
            self._ep_dones.append(bool(done))
            self._fast_steps += 1
            return

        with torch.no_grad():
            g_pair, u_pair, c_pair, p_pair = self._split_batch([obs, next_obs])
            z_pair, _, _ = self.net.encode_state(g_pair, u_pair, c_pair, p_pair)
            g_cur, u_cur, p_cur, z_cur = g_pair[0:1], u_pair[0:1], p_pair[0:1], z_pair[0:1]
            u_nxt, z_nxt = u_pair[1:2], z_pair[1:2]
            actual_du_t = u_pair[1] - u_pair[0]  # (N, Du)
            actual_du = actual_du_t.numpy().astype(np.float32)
            actual_dg_t = g_pair[1] - g_pair[0]  # (Dg,)
            actual_dg = actual_dg_t.numpy().astype(np.float32)
            actual_out = np.array([actual_r, actual_d], dtype=np.float32)
            tok_t = torch.from_numpy(tok).unsqueeze(0)

            if self.enable_rebind:
                # Fuse [H_id, H_rb_pre, all A primitives] into ONE batched forward pass!
                e_rb_pre = tok_t @ self.fast_E
                e_batch = torch.cat([tok_t, e_rb_pre, self._eye_a_t], dim=0)
                M = 2 + self.action_dim
                pr = self.net.forward_dynamics_priors(
                    g_cur.expand(M, -1),
                    u_cur.expand(M, -1, -1),
                    p_cur.expand(M, -1, -1),
                    e_batch,
                    self._rel_edges_t,
                )

                # Prequential error comparison for BMA Gate (H_id vs H_rebind)
                def _branch_preq_loss(idx_row: int, tok_rls, copy_rls, glob_rls) -> tuple[float, float]:
                    pdu = pr["prior_du"][idx_row].numpy()
                    pdg = pr["prior_dg"][idx_row].numpy()
                    xc = pr["x_copy"][idx_row].numpy()
                    pl = pr["psi_local"][idx_row].numpy()
                    pg = pr["psi_glob"][idx_row].numpy()
                    pred_du = pdu + (xc @ copy_rls.S).squeeze(-1) + (pl @ tok_rls.S)
                    pred_dg = pdg + (pg @ glob_rls.S)
                    prior_e = float(np.mean((pdu - actual_du) ** 2) + 0.5 * np.mean((pdg - actual_dg) ** 2))
                    full_e = float(np.mean((pred_du - actual_du) ** 2) + 0.5 * np.mean((pred_dg - actual_dg) ** 2))
                    return full_e, prior_e

                if self.enable_bma_gate:
                    full_i, prior_i = _branch_preq_loss(0, self.tok_rls_id, self.copy_rls_id, self.glob_rls_id)
                    full_r, prior_r = _branch_preq_loss(1, self.tok_rls_rb, self.copy_rls_rb, self.glob_rls_rb)
                    delta_logit = np.clip((0.5 * (full_i - full_r) + 0.5 * (prior_i - prior_r)) / self.bma_temp, -2.0, 2.0)
                    self.bma_logit = float(
                        np.clip(
                            self.bma_decay * self.bma_logit
                            + (1.0 - self.bma_decay) * self.bma_prior_logit
                            + delta_logit,
                            -6.0,
                            6.0,
                        )
                    )

                # Closed-Form Bayesian Action Rebinding (Goodness-of-Fit Gated!)
                p_du_all = pr["prior_du"][2:]  # (A, N, Du)
                p_dg_all = pr["prior_dg"][2:]  # (A, Dg)
                du_mse = ((p_du_all - actual_du_t.unsqueeze(0)) ** 2).mean(dim=(1, 2)).numpy()
                dg_mse = ((p_dg_all - actual_dg_t.unsqueeze(0)) ** 2).mean(dim=-1).numpy()
                total_err = du_mse + 0.5 * dg_mse
                min_err = float(total_err.min())
                fit_conf = float(np.exp(-min_err / 0.12))
                log_ev = -fit_conf * (total_err - min_err) / self.rebind_temp

                active_w = np.clip(tok, 0.0, 1.0)
                for a_idx in np.flatnonzero(active_w > 0.1):
                    self.fast_L[a_idx] = (
                        self.rebind_decay * self.fast_L[a_idx]
                        + (1.0 - self.rebind_decay) * self._prior_L0[a_idx]
                        + active_w[a_idx] * log_ev
                    )
                    self.fast_L[a_idx] -= self.fast_L[a_idx].max()
                    np.clip(self.fast_L[a_idx], -12.0, 0.0, out=self.fast_L[a_idx])
                self._sync_fast_E()

                # Update H_id branch from row 0
                out_id = self.net.forward_outcome(z_cur, z_nxt, u_cur, u_nxt, pr["rel"][0:1], tok_t)
                self._update_branch(
                    pr, 0, out_id, actual_du, actual_dg, actual_out,
                    self.tok_rls_id, self.copy_rls_id, self.glob_rls_id, self.out_rls_id, self.kv_id,
                )
                # Update H_rebind branch from refreshed fast_E
                e_rb = tok_t @ self.fast_E
                pr_rb = self.net.forward_dynamics_priors(g_cur, u_cur, p_cur, e_rb, self._rel_edges_t)
                out_rb = self.net.forward_outcome(z_cur, z_nxt, u_cur, u_nxt, pr_rb["rel"], e_rb)
                self._update_branch(
                    pr_rb, 0, out_rb, actual_du, actual_dg, actual_out,
                    self.tok_rls_rb, self.copy_rls_rb, self.glob_rls_rb, self.out_rls_rb, self.kv_rb,
                )
            else:
                pr = self.net.forward_dynamics_priors(g_cur, u_cur, p_cur, tok_t, self._rel_edges_t)
                out_id = self.net.forward_outcome(z_cur, z_nxt, u_cur, u_nxt, pr["rel"], tok_t)
                self._update_branch(
                    pr, 0, out_id, actual_du, actual_dg, actual_out,
                    self.tok_rls_id, self.copy_rls_id, self.glob_rls_id, self.out_rls_id, self.kv_id,
                )

        self._fast_steps += 1

    def _update_branch(
        self,
        pr: dict[str, torch.Tensor],
        row: int,
        out_pr: dict[str, torch.Tensor],
        actual_du: np.ndarray,
        actual_dg: np.ndarray,
        actual_out: np.ndarray,
        tok_rls: _BlockSPDLinearRLS,
        copy_rls: _BlockSPDLinearRLS,
        glob_rls: _BlockSPDLinearRLS,
        out_rls: _BlockSPDLinearRLS,
        kv: _SurpriseKVMemory,
    ) -> None:
        pdu = pr["prior_du"][row].numpy()         # (N, Du)
        xc = pr["x_copy"][row].numpy()            # (N, Du, K_copy)
        pl = pr["psi_local"][row].numpy()         # (N, K_loc)
        N, Du = actual_du.shape

        # 1. Equivariant Peer-Copy Fast Update FIRST across ALL N entities (1-shot rotate_left!)
        pred_du_loc = pl @ tok_rls.S
        for i in range(N):
            for d in range(Du):
                x_vec = xc[i, d]
                if float(np.dot(x_vec, x_vec)) > 1e-6:
                    pred_c = float(np.dot(x_vec, copy_rls.S[:, 0]))
                    err_c = float(actual_du[i, d] - (pdu[i, d] + pred_du_loc[i, d] + pred_c))
                    copy_rls.update(x_vec, np.array([err_c], dtype=np.float32))

        # 2. Equivariant Local Symbol Fast Update across ALL N entities (4x equivariant data!)
        pred_du_copy = (xc @ copy_rls.S).squeeze(-1)  # (N, Du)
        for i in range(N):
            err_i = actual_du[i] - (pdu[i] + pred_du_copy[i] + (pl[i] @ tok_rls.S))
            tok_rls.update(pl[i], err_i)

        # 3. Global Mutable Pointer Fast Update
        pdg = pr["prior_dg"][row].numpy()
        pg = pr["psi_glob"][row].numpy()
        glob_rls.update(pg, actual_dg - (pdg + glob_rls.predict(pg)))

        # 4. World-Specific Outcome Hazard Residual + 1-Shot Surprise KV
        po = np.array(
            [float(out_pr["prior_rew"][0].item()), float(torch.sigmoid(out_pr["done_logit"][0]).item())],
            dtype=np.float32,
        )
        psi_o = out_pr["psi_out"][0].numpy()
        key_o = out_pr["key_out"][0].numpy()
        err_o = actual_out - (po + out_rls.predict(psi_o))
        shock = max(abs(float(err_o[0])), abs(float(err_o[1])))
        if self.enable_kv_memory and shock >= 0.45:
            # Protect global action intercept from single-symbol lethal shocks; put full weight on written_u_rel!
            psi_local_o = psi_o.copy()
            psi_local_o[: self.action_dim] *= 0.10
            out_rls.update(psi_local_o, err_o)
        else:
            out_rls.update(psi_o, err_o)

        if self.enable_kv_memory:
            post_res = actual_out - (po + out_rls.predict(psi_o))
            kv.observe(key_o, post_res, shock_mag=max(abs(float(post_res[0])), abs(float(post_res[1]))))

    def _append_replay(
        self,
        cur: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        tok: np.ndarray,
        nxt: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        reward: float,
        done: bool,
        mc_ret: float,
    ) -> None:
        g, u, c, p = cur
        ng, nu, nc, np_ = nxt
        if len(self._rep_g) >= self.replay_capacity:
            idx = int(self.rng.integers(0, len(self._rep_g)))
            self._rep_g[idx], self._rep_u[idx], self._rep_c[idx], self._rep_p[idx] = g, u, c, p
            self._rep_tok[idx] = tok
            self._rep_ng[idx], self._rep_nu[idx], self._rep_nc[idx], self._rep_np[idx] = ng, nu, nc, np_
            self._rep_reward[idx] = reward
            self._rep_done[idx] = done
            self._rep_mc_ret[idx] = mc_ret
        else:
            self._rep_g.append(g)
            self._rep_u.append(u)
            self._rep_c.append(c)
            self._rep_p.append(p)
            self._rep_tok.append(tok)
            self._rep_ng.append(ng)
            self._rep_nu.append(nu)
            self._rep_nc.append(nc)
            self._rep_np.append(np_)
            self._rep_reward.append(reward)
            self._rep_done.append(done)
            self._rep_mc_ret.append(mc_ret)

    def on_episode_end(self, *, won: bool, allow_adapt: bool = True) -> None:
        if not allow_adapt or not self.training_mode:
            return
        self._train_episodes += 1
        G = 0.0
        n = len(self._ep_rewards)
        mc_returns = [0.0] * n
        for t in reversed(range(n)):
            G = self._ep_rewards[t] + (0.0 if self._ep_dones[t] else self.gamma * G)
            mc_returns[t] = G
        for t in range(n):
            self._append_replay(
                self._ep_cur[t], self._ep_tok[t], self._ep_nxt[t],
                self._ep_rewards[t], self._ep_dones[t], mc_returns[t],
            )
        self._ep_cur.clear()
        self._ep_tok.clear()
        self._ep_nxt.clear()
        self._ep_rewards.clear()
        self._ep_dones.clear()

        self._episodes_since_update += 1
        if self._episodes_since_update >= 4 and len(self._rep_g) >= 64:
            self._train_step()
            self._episodes_since_update = 0

    def _train_step(self) -> None:
        batch_size = 128
        n_rep = len(self._rep_g)
        tau = self.expectile_tau

        for _ in range(5):
            idx = self.rng.integers(0, n_rep, size=min(batch_size, n_rep))
            B = len(idx)
            g_cur = torch.from_numpy(np.asarray([self._rep_g[int(i)] for i in idx], dtype=np.float32))
            u_cur = torch.from_numpy(np.asarray([self._rep_u[int(i)] for i in idx], dtype=np.float32))
            c_cur = torch.from_numpy(np.asarray([self._rep_c[int(i)] for i in idx], dtype=np.float32))
            p_cur = torch.from_numpy(np.asarray([self._rep_p[int(i)] for i in idx], dtype=np.float32))
            g_nxt = torch.from_numpy(np.asarray([self._rep_ng[int(i)] for i in idx], dtype=np.float32))
            u_nxt = torch.from_numpy(np.asarray([self._rep_nu[int(i)] for i in idx], dtype=np.float32))
            c_nxt = torch.from_numpy(np.asarray([self._rep_nc[int(i)] for i in idx], dtype=np.float32))
            p_nxt = torch.from_numpy(np.asarray([self._rep_np[int(i)] for i in idx], dtype=np.float32))
            tok_t = torch.from_numpy(np.asarray([self._rep_tok[int(i)] for i in idx], dtype=np.float32))
            r_t = torch.tensor([self._rep_reward[int(i)] for i in idx], dtype=torch.float32)
            done_t = torch.tensor([float(self._rep_done[int(i)]) for i in idx], dtype=torch.float32)
            mc_t = torch.tensor([self._rep_mc_ret[int(i)] for i in idx], dtype=torch.float32)

            # Fuse cur + nxt into ONE batched Transformer forward pass!
            z_both, _, _ = self.net.encode_state(
                torch.cat([g_cur, g_nxt], dim=0),
                torch.cat([u_cur, u_nxt], dim=0),
                torch.cat([c_cur, c_nxt], dim=0),
                torch.cat([p_cur, p_nxt], dim=0),
            )
            z_cur, z_nxt = z_both[:B], z_both[B:]

            with torch.no_grad():
                z_nxt_ema, _, _ = self.ema_net.encode_state(g_nxt, u_nxt, c_nxt, p_nxt)
                v_next_ema = self.ema_net.value(z_nxt_ema)
                td_target = r_t + self.gamma * (1.0 - done_t) * v_next_ema
                val_target = 0.50 * mc_t + 0.50 * td_target

            # 1. Expectile Optimal Value Loss V*(z)
            v_cur = self.net.value(z_cur)
            diff = val_target - v_cur
            exp_w = torch.where(diff > 0.0, tau, 1.0 - tau) * 2.0
            loss_val = (exp_w * F.smooth_l1_loss(v_cur, val_target, reduction="none")).mean()

            # 2. Equivariant Per-Entity & Global Slow Dynamics Losses (compute_fast_bases=False -> 4x faster!)
            pr = self.net.forward_dynamics_priors(
                g_cur, u_cur, p_cur, tok_t, self._rel_edges_t, compute_fast_bases=False
            )
            loss_tok_du = F.mse_loss(pr["prior_du"], u_nxt - u_cur)
            loss_glob_dg = F.mse_loss(pr["prior_dg"], g_nxt - g_cur)

            # 3. Invariant State-Transition Outcome Loss (trains goal-win reward & termination on z_nxt!)
            out_pr = self.net.forward_outcome(
                z_cur, z_nxt, u_cur, u_nxt, pr["rel"].detach(), tok_t, compute_fast_bases=False
            )
            loss_rew = F.smooth_l1_loss(out_pr["prior_rew"], r_t)
            loss_done = F.binary_cross_entropy_with_logits(out_pr["done_logit"], done_t)

            # 4. Mild Relation-Gate & Peer-Attention Diversity Regularizers (crisp prototypes & distinct peers!)
            rel = pr["rel"]
            rel_ent = -(rel * torch.log(rel.clamp_min(1e-6))).sum(dim=-1).mean()
            rel_mean = rel.mean(dim=(0, 1))
            rel_bal = (rel_mean * torch.log(rel_mean.clamp_min(1e-6))).sum()
            loss_rel = 0.08 * rel_ent + 0.12 * rel_bal

            beta = pr["beta"]  # (Hp, N, N)
            beta_ent = -(beta * torch.log(beta.clamp_min(1e-6))).sum(dim=-1).mean()
            beta_mean = beta.mean(dim=0)  # (N, N): push peer heads to pick DISTINCT relative neighbors
            beta_bal = (beta_mean * torch.log(beta_mean.clamp_min(1e-6))).sum(dim=-1).mean()
            loss_beta = 0.08 * beta_ent + 0.15 * beta_bal

            loss_vic = _vicreg_loss(z_cur)

            loss = (
                1.8 * loss_val
                + 3.0 * loss_tok_du
                + 1.5 * loss_glob_dg
                + 1.5 * loss_rew
                + 0.60 * loss_done
                + loss_rel
                + loss_beta
                + 0.20 * loss_vic
            )

            self.opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
            self.opt.step()

        with torch.no_grad():
            for tp, p in zip(self.ema_net.parameters(), self.net.parameters()):
                tp.mul_(0.92).add_(p, alpha=0.08)

    def clone(self) -> EquivariantEntityCDVAgent:
        cloned = copy.deepcopy(self)
        cloned.set_training_mode(False)
        for lst in (
            cloned._rep_g, cloned._rep_u, cloned._rep_c, cloned._rep_p, cloned._rep_tok,
            cloned._rep_ng, cloned._rep_nu, cloned._rep_nc, cloned._rep_np,
            cloned._rep_reward, cloned._rep_done, cloned._rep_mc_ret,
        ):
            lst.clear()
        cloned.reset_fast_state()
        return cloned
