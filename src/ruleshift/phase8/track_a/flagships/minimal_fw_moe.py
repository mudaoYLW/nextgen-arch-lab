"""Zero-Confounder `gdn_clean` & 3-Line Aux-Loss-Free Shared-KV Fast-Weight MoE (`gdn_fw_moe`, `kalman_fw_moe`).

Pure chunk-WY algebraic arms (zero HMM, zero CUSUM, zero probes, zero aux loss):
  1. `gdn_clean`     : Zero-confounder 1st-order GDN matching `kalman_delta_minimal`'s exact backbone
                       (no `ShortConv1d`, L2 Q/K, `alpha_bias=3.0`, `eta_bias=-0.5`, `RMSNorm`, `silu(g)`).
  2. `gdn_fw_moe`    : DeepSeek-V3 3-line Aux-Loss-Free Top-1 STE Shared-KV Fast-Weight MoE on GDN
                       (`H_sh` generalist heads + `E=4` shared-KV banks freezing `1.0*M + 0` when `p_e=0`).
  3. `kalman_fw_moe` : Grand Synthesis: 4-line Block-Woodbury Cholesky-WY (per-bank frozen SPD `Sigma^(e)`)
                       + 3-line Aux-Loss-Free Shared-KV Fast-Weight MoE (`<= 1,600` A1 / `<= 5,248` A2).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ruleshift.phase8.track_a.flagships.minimal_kalman_delta import _inv_sigmoid, _pack_sym_tril, _unpack_sym_tril
from ruleshift.stream.models import GatedDeltaNetFastLayer


@dataclass
class MinimalFWMoEState:
    M: torch.Tensor                         # [B, H_tot, d_v, d_k] fp32
    Sigma_tril: torch.Tensor | None = None  # [B, E, d_k*(d_k+1)//2] fp32 (kalman_fw_moe only)
    step_count: int = 0


def clone_minimal_fw_moe_state(state: MinimalFWMoEState) -> MinimalFWMoEState:
    return MinimalFWMoEState(
        M=state.M.clone(),
        Sigma_tril=None if state.Sigma_tril is None else state.Sigma_tril.clone(),
        step_count=int(state.step_count),
    )


def count_minimal_fw_moe_live_state_floats(state: MinimalFWMoEState) -> int:
    return int(state.M.numel() + (0 if state.Sigma_tril is None else state.Sigma_tril.numel()))


class CleanGDNLayer(nn.Module):
    """Zero-confounder 1st-order GDN control matching `MinimalKalmanDeltaLayer`'s exact backbone."""

    def __init__(self, d_model: int, n_heads: int, *, chunk_size: int = 8, iso_state: bool = False, **kwargs: Any) -> None:
        super().__init__()
        del kwargs
        assert d_model % n_heads == 0
        self.d_model, self.n_heads, self.head_dim = int(d_model), int(n_heads), int(d_model) // int(n_heads)
        self.chunk_size, self.iso_state = int(chunk_size), bool(iso_state)
        self.n_groups = 1 if self.iso_state else ((self.n_heads // 2) if (self.n_heads >= 4 and self.n_heads % 2 == 0) else 1)
        self.heads_per_group = self.n_heads // self.n_groups
        self.qvg_proj = nn.Linear(self.d_model, 3 * self.d_model, bias=False)
        self.k_proj = nn.Linear(self.d_model, self.n_groups * self.head_dim, bias=False)
        self.alpha_proj = nn.Linear(self.d_model, self.n_groups, bias=True)
        self.eta_proj = nn.Linear(self.d_model, self.n_groups, bias=True)
        self.o_norm = nn.RMSNorm(self.head_dim, eps=1e-5)
        self.o_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
        nn.init.constant_(self.alpha_proj.bias, 3.0)
        nn.init.constant_(self.eta_proj.bias, -0.5)

    def set_capacity_scale(self, scale: float) -> None: del scale
    def aux_probe_loss(self) -> torch.Tensor: return torch.zeros((), device=self.o_proj.weight.device, dtype=torch.float32)
    def state_floats(self, batch_size: int = 1) -> int: return int(batch_size) * self.n_heads * self.head_dim * self.head_dim

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32) -> MinimalFWMoEState:
        del dtype
        return MinimalFWMoEState(M=torch.zeros((int(batch_size), self.n_heads, self.head_dim, self.head_dim), dtype=torch.float32, device=device))

    def _run(self, u: torch.Tensor, M0: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, D = u.shape
        H, G, hpg, d, C = self.n_heads, self.n_groups, self.heads_per_group, self.head_dim, self.chunk_size
        q_u, v_u, g_u = self.qvg_proj(u).chunk(3, dim=-1)
        q = F.normalize(q_u.view(B, T, H, d).transpose(1, 2).float(), p=2, dim=-1, eps=1e-5)
        k = F.normalize(self.k_proj(u).view(B, T, G, d).transpose(1, 2).float(), p=2, dim=-1, eps=1e-5)
        v = v_u.view(B, T, H, d).transpose(1, 2).float()
        la = F.logsigmoid(self.alpha_proj(u).transpose(1, 2).float())
        be = 2.0 * torch.sigmoid(self.eta_proj(u).transpose(1, 2).float())
        if hpg > 1:
            k, la, be = k.repeat_interleave(hpg, 1), la.repeat_interleave(hpg, 1), be.repeat_interleave(hpg, 1)
        pad = (C - (T % C)) % C
        if pad > 0:
            q, k, v = F.pad(q, (0, 0, 0, pad)), F.pad(k, (0, 0, 0, pad)), F.pad(v, (0, 0, 0, pad))
            la, be = F.pad(la, (0, pad), value=0.0), F.pad(be, (0, pad), value=0.0)
        N_c = q.shape[2] // C
        with torch.amp.autocast(device_type=u.device.type, enabled=False):
            y_all, M_next = GatedDeltaNetFastLayer._wy_chunkwise(
                q.view(B, H, N_c, C, d), k.view(B, H, N_c, C, d), v.view(B, H, N_c, C, d),
                la.view(B, H, N_c, C), be.view(B, H, N_c, C), M0.float(),
            )
        y_out = self.o_norm(y_all[:, :, :T, :].to(u.dtype)).transpose(1, 2).contiguous().view(B, T, D)
        return self.o_proj(y_out * F.silu(g_u)), M_next

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        return self._run(u, torch.zeros((u.shape[0], self.n_heads, self.head_dim, self.head_dim), dtype=torch.float32, device=u.device))[0]

    @torch.no_grad()
    def forward_streaming_chunk(self, u_chunk: torch.Tensor, state: MinimalFWMoEState) -> tuple[torch.Tensor, MinimalFWMoEState]:
        out, M_next = self._run(u_chunk, state.M)
        return out, MinimalFWMoEState(M=M_next, step_count=state.step_count + int(u_chunk.shape[1]))


class MinimalFastWeightMoELayer(nn.Module):
    """3-line Aux-Loss-Free Shared-KV Fast-Weight MoE on GDN (`use_kalman=False`) or Cholesky-WY (`use_kalman=True`)."""

    def __init__(
        self, d_model: int, n_heads: int, *, chunk_size: int = 8, iso_state: bool = False,
        use_kalman: bool = False, n_experts: int = 4, bal_step: float = 0.05, **kwargs: Any,
    ) -> None:
        super().__init__()
        del kwargs
        assert d_model % n_heads == 0
        self.d_model, self.n_heads, self.head_dim = int(d_model), int(n_heads), int(d_model) // int(n_heads)
        self.chunk_size, self.sub_chunk_size = int(chunk_size), min(int(chunk_size), 8)
        self.iso_state, self.use_kalman, self.n_experts, self.bal_step = bool(iso_state), bool(use_kalman), int(n_experts), float(bal_step)

        state_cap = self.n_heads * self.head_dim * self.head_dim + 3 * self.d_model * 3
        self.d_v = self.head_dim
        if self.use_kalman:
            self.n_shared = 0
            dk = self.head_dim
            while dk > 4 and self.n_experts * (self.d_v * dk + dk * (dk + 1) // 2) > state_cap:
                dk -= 2
            self.d_k, self._sym_tril_size = dk, dk * (dk + 1) // 2
        else:
            self.d_k, self._sym_tril_size = self.head_dim, 0
            self.n_shared = 2 if (2 + self.n_experts) * self.head_dim * self.head_dim <= state_cap else 1

        self.n_streams = self.n_shared + 1
        d_q, d_v_tot = self.n_shared * self.head_dim + self.d_k, self.n_streams * self.d_v
        self.q_proj, self.k_proj = nn.Linear(self.d_model, d_q, bias=False), nn.Linear(self.d_model, d_q, bias=False)
        self.v_proj, self.g_proj = nn.Linear(self.d_model, d_v_tot, bias=False), nn.Linear(self.d_model, d_v_tot, bias=False)
        self.alpha_proj, self.eta_proj = nn.Linear(self.d_model, self.n_streams, bias=True), nn.Linear(self.d_model, self.n_streams, bias=True)
        self.router = nn.Linear(self.d_model, self.n_experts, bias=False)
        self.register_buffer("bal_bias", torch.zeros(self.n_experts, dtype=torch.float32), persistent=True)
        self.o_norm, self.o_proj = nn.RMSNorm(self.d_v, eps=1e-5), nn.Linear(d_v_tot, self.d_model, bias=False)

        if self.use_kalman:
            self.sig_ale2_logit: nn.Parameter | None = nn.Parameter(torch.full((1,), _inv_sigmoid((0.50 - 0.15) / 1.85)))
            tril_idx = torch.tril_indices(self.d_k, self.d_k)
            self.register_buffer("_tril_rows", tril_idx[0], persistent=False)
            self.register_buffer("_tril_cols", tril_idx[1], persistent=False)
            self.register_buffer("_I_dk", torch.eye(self.d_k, dtype=torch.float32), persistent=False)
            C_s = self.sub_chunk_size
            self.register_buffer("_I_sub", torch.eye(C_s, dtype=torch.float32), persistent=False)
            self.register_buffer("_tril0_sub", torch.tril(torch.ones((C_s, C_s), dtype=torch.float32)), persistent=False)
            self.register_buffer("_tril_s_sub", torch.tril(torch.ones((C_s, C_s), dtype=torch.float32), diagonal=-1), persistent=False)
        else:
            self.sig_ale2_logit = None
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
        nn.init.constant_(self.alpha_proj.bias, 4.5)
        nn.init.constant_(self.eta_proj.bias, -0.5)

    def set_capacity_scale(self, scale: float) -> None: del scale
    def aux_probe_loss(self) -> torch.Tensor: return torch.zeros((), device=self.o_proj.weight.device, dtype=torch.float32)

    def state_floats(self, batch_size: int = 1) -> int:
        return int(batch_size) * ((self.n_shared + self.n_experts) * self.d_v * self.d_k + (self.n_experts * self._sym_tril_size if self.use_kalman else 0))

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32) -> MinimalFWMoEState:
        del dtype
        B = int(batch_size)
        M = torch.zeros((B, self.n_shared + self.n_experts, self.d_v, self.d_k), dtype=torch.float32, device=device)
        if not self.use_kalman:
            return MinimalFWMoEState(M=M)
        eye_tril = _pack_sym_tril(self._I_dk.to(device=device, dtype=torch.float32), self._tril_rows, self._tril_cols)
        return MinimalFWMoEState(M=M, Sigma_tril=eye_tril.view(1, 1, self._sym_tril_size).expand(B, self.n_experts, -1).contiguous())

    def _route_top1(self, u: torch.Tensor) -> torch.Tensor:
        z = self.router(u).float()
        p_s = F.softmax(z, dim=-1)
        p = F.one_hot((z + self.bal_bias.float()).argmax(dim=-1), self.n_experts).to(p_s.dtype) + (p_s - p_s.detach())
        if self.training:
            with torch.no_grad():
                self.bal_bias.add_(self.bal_step * torch.sign(1.0 / float(self.n_experts) - p.detach().mean(dim=(0, 1))))
                self.bal_bias.sub_(self.bal_bias.mean())
        return p.transpose(1, 2).contiguous()  # [B, E, T]

    def _run_gdn_moe(self, u: torch.Tensor, M0: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = u.shape
        H_sh, E, d, C, n_b = self.n_shared, self.n_experts, self.d_v, self.chunk_size, self.n_shared + self.n_experts
        p = self._route_top1(u)
        q_a = F.normalize(self.q_proj(u).view(B, T, H_sh + 1, d).transpose(1, 2).float(), p=2, dim=-1, eps=1e-5)
        k_a = F.normalize(self.k_proj(u).view(B, T, H_sh + 1, d).transpose(1, 2).float(), p=2, dim=-1, eps=1e-5)
        v_a = self.v_proj(u).view(B, T, H_sh + 1, d).transpose(1, 2).float()
        la_a, be_a = F.logsigmoid(self.alpha_proj(u).transpose(1, 2).float()), 2.0 * torch.sigmoid(self.eta_proj(u).transpose(1, 2).float())

        q_b = torch.cat([q_a[:, :H_sh], q_a[:, H_sh:].expand(B, E, T, d)], dim=1)
        k_b = torch.cat([k_a[:, :H_sh], k_a[:, H_sh:].expand(B, E, T, d)], dim=1)
        v_b = torch.cat([v_a[:, :H_sh], v_a[:, H_sh:].expand(B, E, T, d)], dim=1)
        la_b, be_b = torch.cat([la_a[:, :H_sh], p * la_a[:, H_sh:]], dim=1), torch.cat([be_a[:, :H_sh], p * be_a[:, H_sh:]], dim=1)
        pad = (C - (T % C)) % C
        if pad > 0:
            q_b, k_b, v_b = F.pad(q_b, (0, 0, 0, pad)), F.pad(k_b, (0, 0, 0, pad)), F.pad(v_b, (0, 0, 0, pad))
            la_b, be_b = F.pad(la_b, (0, pad), value=0.0), F.pad(be_b, (0, pad), value=0.0)
        N_c = q_b.shape[2] // C
        with torch.amp.autocast(device_type=u.device.type, enabled=False):
            y_b, M_next = GatedDeltaNetFastLayer._wy_chunkwise(
                q_b.view(B, n_b, N_c, C, d), k_b.view(B, n_b, N_c, C, d), v_b.view(B, n_b, N_c, C, d),
                la_b.view(B, n_b, N_c, C), be_b.view(B, n_b, N_c, C), M0.float(),
            )
            y_cat = torch.cat([y_b[:, :H_sh, :T], (p.unsqueeze(-1) * y_b[:, H_sh:, :T]).sum(dim=1, keepdim=True)], dim=1)
        y_out = self.o_norm(y_cat.to(u.dtype)).transpose(1, 2).contiguous().view(B, T, (H_sh + 1) * d)
        return self.o_proj(y_out * torch.sigmoid(self.g_proj(u))), M_next

    def _run_kalman_moe(self, u: torch.Tensor, M0: torch.Tensor, Sig0: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert self.sig_ale2_logit is not None
        B, T, _ = u.shape
        E, dk, dv, C = self.n_experts, self.d_k, self.d_v, self.sub_chunk_size
        p = self._route_top1(u)
        q_s, k_s = F.normalize(self.q_proj(u).float(), p=2, dim=-1, eps=1e-5), F.normalize(self.k_proj(u).float(), p=2, dim=-1, eps=1e-5)
        v_s = self.v_proj(u).float()
        la_eff = p * F.logsigmoid(self.alpha_proj(u).transpose(1, 2).float())
        sw_eff = p * torch.sqrt(torch.sigmoid(self.eta_proj(u).transpose(1, 2).float()).clamp_min(1e-6))

        with torch.amp.autocast(device_type=u.device.type, enabled=False):
            r = 0.15 + 1.85 * torch.sigmoid(self.sig_ale2_logit.float())
            I_dk = self._I_dk.to(device=u.device, dtype=torch.float32)
            M, Sig, ys = M0.float(), Sig0.float(), []
            for start in range(0, T, C):
                end = min(T, start + C)
                c = end - start
                if c == C:
                    I_c, t0, ts = self._I_sub.float(), self._tril0_sub.float(), self._tril_s_sub.float()
                else:
                    ones = torch.ones((c, c), dtype=torch.float32, device=u.device)
                    I_c, t0, ts = torch.eye(c, dtype=torch.float32, device=u.device), torch.tril(ones), torch.tril(ones, diagonal=-1)
                qc, kc, vc = q_s[:, start:end].unsqueeze(1).expand(B, E, c, dk), k_s[:, start:end].unsqueeze(1).expand(B, E, c, dk), v_s[:, start:end].unsqueeze(1).expand(B, E, c, dv)
                sw_c, la_c, p_c = sw_eff[:, :, start:end], la_eff[:, :, start:end], p[:, :, start:end]

                k_til = sw_c.unsqueeze(-1) * kc
                S_K = torch.matmul(k_til, Sig)
                L_ch = torch.linalg.cholesky(r.view(1, 1, 1, 1) * I_c + torch.matmul(S_K, k_til.transpose(-1, -2)))
                Z = torch.linalg.solve_triangular(L_ch, S_K, upper=False)
                G_gain = (sw_c / torch.diagonal(L_ch, dim1=-2, dim2=-1)).unsqueeze(-1) * Z
                Sig_post = Sig - torch.matmul(Z.transpose(-1, -2), Z)

                L_a = torch.cumsum(la_c, dim=-1)
                exp_df = torch.exp((L_a.unsqueeze(-1) - L_a.unsqueeze(-2)).clamp(min=-60.0, max=0.0))
                e_L, L_end = torch.exp(L_a.clamp(min=-60.0)), L_a[..., -1:]
                e_end, e_tot = torch.exp((L_end - L_a).clamp(min=-60.0, max=0.0)), torch.exp(L_end.clamp(min=-60.0)).unsqueeze(-1)

                U = torch.linalg.solve_triangular(I_c + (exp_df * ts) * torch.matmul(kc, G_gain.transpose(-1, -2)), vc - e_L.unsqueeze(-1) * torch.matmul(kc, M.transpose(-1, -2)), upper=False, unitriangular=True)
                y_c = e_L.unsqueeze(-1) * torch.matmul(qc, M.transpose(-1, -2)) + torch.matmul((exp_df * t0) * torch.matmul(qc, G_gain.transpose(-1, -2)), U)
                ys.append((p_c.unsqueeze(-1) * y_c).sum(dim=1))
                M = e_tot * M + torch.matmul((e_end.unsqueeze(-1) * U).transpose(-1, -2), G_gain)
                rho_end = torch.minimum(e_tot, 1.0 - 1e-4 * p_c.mean(dim=-1, keepdim=True).unsqueeze(-1))
                Sig = rho_end * (0.5 * (Sig_post + Sig_post.transpose(-1, -2))) + (1.0 - rho_end) * I_dk
            y_all = torch.cat(ys, dim=1)
        return self.o_proj(self.o_norm(y_all.to(u.dtype)) * torch.sigmoid(self.g_proj(u))), M, Sig

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        B = u.shape[0]
        M0 = torch.zeros((B, self.n_shared + self.n_experts, self.d_v, self.d_k), dtype=torch.float32, device=u.device)
        if not self.use_kalman:
            return self._run_gdn_moe(u, M0)[0]
        Sig0 = self._I_dk.to(device=u.device, dtype=torch.float32).view(1, 1, self.d_k, self.d_k).expand(B, self.n_experts, -1, -1).contiguous()
        return self._run_kalman_moe(u, M0, Sig0)[0]

    @torch.no_grad()
    def forward_streaming_chunk(self, u_chunk: torch.Tensor, state: MinimalFWMoEState) -> tuple[torch.Tensor, MinimalFWMoEState]:
        if not self.use_kalman:
            out, M_next = self._run_gdn_moe(u_chunk, state.M)
            return out, MinimalFWMoEState(M=M_next, step_count=state.step_count + int(u_chunk.shape[1]))
        assert state.Sigma_tril is not None
        Sig0 = _unpack_sym_tril(state.Sigma_tril.float(), self.d_k, self._tril_rows, self._tril_cols)
        out, M_next, Sig_next = self._run_kalman_moe(u_chunk, state.M, Sig0)
        return out, MinimalFWMoEState(M=M_next, Sigma_tril=_pack_sym_tril(Sig_next, self._tril_rows, self._tril_cols), step_count=state.step_count + int(u_chunk.shape[1]))


__all__ = [
    "MinimalFWMoEState",
    "CleanGDNLayer",
    "MinimalFastWeightMoELayer",
    "clone_minimal_fw_moe_state",
    "count_minimal_fw_moe_live_state_floats",
]
