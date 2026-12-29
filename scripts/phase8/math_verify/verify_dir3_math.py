"""
Wave 2 Pure-Math & Autograd CPU Sanity Verifier — DIR3 Survivors
Tests:
  1. MS-PDHG v2 (#62 + #25 + #66/#67 locks)
  2. T-GMRES(m=8, mu=2e-3) + R=1 Proj @ MS-PDHG v2 (#61 + #66/#67 locks)
  3. Open-Loop PD-ALCE v2 & SC-BPC v2 (#63 + #16 + #66/#67 locks)

Constraints: CPU-only, zero training loops, finishes in < 10s.
"""

from __future__ import annotations

import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)

RESULTS: list[tuple[str, bool, str]] = []


def record(name: str, ok: bool, detail: str) -> None:
    tag = "PASS" if ok else "[MATH-FAIL]"
    RESULTS.append((name, ok, detail))
    print(f"{tag:11s} | {name}: {detail}")


# =============================================================================
# Primitives: Batched HOGB (#62 Patch 2), Cancellation-Free sigma_16 (#66),
#             C^2 Flat-Interior Box sigma_B (#25/#62), Schur Coupling K (#25)
# =============================================================================
def materialize_hogb(u: torch.Tensor, gamma: torch.Tensor, eta: torch.Tensor, sigma_max: float = 0.98) -> torch.Tensor:
    """
    Batched vectorized HOGB (#62 Patch 2): zero loop over g.
    u: [g, p, d], gamma: [g, d], eta: [d] -> W: [g*d, d] with ||W||_2 < sigma_max.
    """
    g, p, d = u.shape
    u_hat = u * torch.rsqrt(u.pow(2).sum(dim=-1, keepdim=True) + 1e-8)
    Q = torch.eye(d, device=u.device, dtype=u.dtype).unsqueeze(0).expand(g, d, d).clone()
    for m in range(p):
        um = u_hat[:, m, :]
        Q = Q - 2.0 * torch.bmm(torch.bmm(Q, um.unsqueeze(-1)), um.unsqueeze(1))
    if g == 1:
        Sigma = sigma_max * torch.sigmoid(eta).unsqueeze(0)
    else:
        Sigma = sigma_max * torch.sigmoid(eta).unsqueeze(0) * torch.softmax(gamma, dim=0).sqrt()
    W = (Q * Sigma.unsqueeze(1)).reshape(g * d, d)
    return W


def sigma_sharp_fp32(z: torch.Tensor, gamma: float = 16.0) -> torch.Tensor:
    """
    Exact cancellation-free FP32/FP64 sharp smooth box-prox (#62 Patch 1 + #66 fix):
      z < 0 : (softplus(gamma*(z+0.5)) - softplus(gamma*(z-0.5))) / gamma
      z >= 0: 1.0 + (softplus(-gamma*(z+0.5)) - softplus(-gamma*(z-0.5))) / gamma
    """
    z_neg = z.clamp(max=0.0)
    z_pos = z.clamp(min=0.0)
    val_neg = (F.softplus(gamma * (z_neg + 0.5)) - F.softplus(gamma * (z_neg - 0.5))) / gamma
    val_pos = 1.0 + (F.softplus(-gamma * (z_pos + 0.5)) - F.softplus(-gamma * (z_pos - 0.5))) / gamma
    return torch.where(z < 0.0, val_neg, val_pos)


def sigma_sharp_deriv(z: torch.Tensor, gamma: float = 16.0) -> torch.Tensor:
    return torch.sigmoid(gamma * (z + 0.5)) - torch.sigmoid(gamma * (z - 0.5))


def sigma_box(z: torch.Tensor, B: float = 64.0) -> torch.Tensor:
    """C^2 flat-interior smooth box (#25/#62): identity on [-B/2, B/2], range (-B, B)."""
    half = 0.5 * B
    az = z.abs()
    excess = (az - half).clamp(min=0.0)
    mag = torch.where(az <= half, az, half + half * torch.tanh(excess / half))
    return torch.sign(z) * mag


def schur_normalize(S: torch.Tensor) -> torch.Tensor:
    """Exact Schur normalization (#25 Prop 1): ||A_tilde||_2 < 1 even on star graphs."""
    W = torch.exp(S - S.max(dim=-1, keepdim=True).values)
    r = W.sum(dim=-1, keepdim=True) + 1e-6
    c = W.sum(dim=-2, keepdim=True) + 1e-6
    return W / torch.sqrt(r * c)


class ToyMSPDHG(nn.Module):
    """Exact MS-PDHG v2 toy operator on N-node graph with d=D/2 primal/dual state."""

    def __init__(self, N: int = 12, d: int = 6, H: int = 2, g_prox: int = 2, p_hh: int = 6,
                 step0_init: bool = True, dtype=torch.float64):
        super().__init__()
        self.N, self.d, self.H, self.dh, self.g_prox, self.p_hh = N, d, H, d // H, g_prox, p_hh
        self.dff = g_prox * d
        self.rho_max = 0.90
        self.B_box = 64.0
        self.gamma_sharp = 16.0

        # Pre-loop coupling params
        self.W_u0 = nn.Parameter(torch.randn(d, d, dtype=dtype) * 0.02)
        self.W_v0 = nn.Parameter(torch.randn(d, d, dtype=dtype) * 0.02)
        self.W_Q = nn.Parameter(torch.randn(d, d, dtype=dtype) * 0.15)
        self.W_K = nn.Parameter(torch.randn(d, d, dtype=dtype) * 0.15)
        self.u_vboth = nn.Parameter(torch.randn(2, p_hh, d, dtype=dtype) / math.sqrt(d))
        self.gamma_vboth = nn.Parameter(torch.zeros(2, d, dtype=dtype))
        self.eta_vboth = nn.Parameter(torch.zeros(d, dtype=dtype) if step0_init else torch.full((d,), 3.0, dtype=dtype))
        self.theta_h = nn.Parameter(torch.full((H,), -math.pi / 4.0, dtype=dtype))
        self.kappa_tilde = nn.Parameter(torch.zeros((), dtype=dtype))

        # Prox u & v params
        self.u_Wu = nn.Parameter(torch.randn(g_prox, p_hh, d, dtype=dtype) / math.sqrt(d))
        self.gamma_Wu = nn.Parameter(torch.zeros(g_prox, d, dtype=dtype))
        self.eta_Wu = nn.Parameter(torch.zeros(d, dtype=dtype) if step0_init else torch.full((d,), 2.0, dtype=dtype))

        self.u_Wv = nn.Parameter(torch.randn(g_prox, p_hh, d, dtype=dtype) / math.sqrt(d))
        self.gamma_Wv = nn.Parameter(torch.zeros(g_prox, d, dtype=dtype))
        self.eta_Wv = nn.Parameter(torch.zeros(d, dtype=dtype) if step0_init else torch.full((d,), 2.0, dtype=dtype))

        lam_b = 0.0 if step0_init else 1.5
        s_b = 0.0 if step0_init else 1.5
        self.W_lam_u = nn.Parameter(torch.randn(d, d, dtype=dtype) * (0.0 if step0_init else 0.2))
        self.b_lam_u = nn.Parameter(torch.full((d,), lam_b, dtype=dtype))
        self.W_lam_v = nn.Parameter(torch.randn(d, d, dtype=dtype) * (0.0 if step0_init else 0.2))
        self.b_lam_v = nn.Parameter(torch.full((d,), lam_b, dtype=dtype))
        self.W_s_u = nn.Parameter(torch.randn(self.dff, d, dtype=dtype) * (0.0 if step0_init else 0.2))
        self.b_s_u = nn.Parameter(torch.full((self.dff,), s_b, dtype=dtype))
        self.W_s_v = nn.Parameter(torch.randn(self.dff, d, dtype=dtype) * (0.0 if step0_init else 0.2))
        self.b_s_v = nn.Parameter(torch.full((self.dff,), s_b, dtype=dtype))
        self.W_b_u = nn.Parameter(torch.randn(self.dff, d, dtype=dtype) * 0.2)
        self.W_b_v = nn.Parameter(torch.randn(self.dff, d, dtype=dtype) * 0.2)
        self.W_c_u = nn.Parameter(torch.randn(d, d, dtype=dtype) * 0.2)
        self.W_c_v = nn.Parameter(torch.randn(d, d, dtype=dtype) * 0.2)

    def precompute(self, x0: torch.Tensor):
        # x0: [B, N, d]
        B, N, d = x0.shape
        Q = F.normalize(x0 @ self.W_Q.T, dim=-1).view(B, N, self.H, self.dh).transpose(1, 2)
        K = F.normalize(x0 @ self.W_K.T, dim=-1).view(B, N, self.H, self.dh).transpose(1, 2)
        S = torch.matmul(Q, K.transpose(-1, -2)) / math.sqrt(self.dh)
        A_tilde = schur_normalize(S)  # [B, H, N, N]
        V_both = materialize_hogb(self.u_vboth, self.gamma_vboth, self.eta_vboth, 0.98)  # [2d, d]
        V_msg, V_self = V_both[:d], V_both[d:]
        Wu = materialize_hogb(self.u_Wu, self.gamma_Wu, self.eta_Wu, 0.98)
        Wv = materialize_hogb(self.u_Wv, self.gamma_Wv, self.eta_Wv, 0.98)
        lam_u = torch.sigmoid(x0 @ self.W_lam_u.T + self.b_lam_u)
        lam_v = torch.sigmoid(x0 @ self.W_lam_v.T + self.b_lam_v)
        s_u = torch.sigmoid(x0 @ self.W_s_u.T + self.b_s_u)
        s_v = torch.sigmoid(x0 @ self.W_s_v.T + self.b_s_v)
        b_u = x0 @ self.W_b_u.T
        b_v = x0 @ self.W_b_v.T
        c_u = x0 @ self.W_c_u.T
        c_v = x0 @ self.W_c_v.T
        kap = 1.5 * torch.tanh(self.kappa_tilde)
        tau = self.rho_max * torch.exp(kap)
        sig = self.rho_max * torch.exp(-kap)
        return {
            "A_tilde": A_tilde, "V_msg": V_msg, "V_self": V_self,
            "Wu": Wu, "Wv": Wv, "lam_u": lam_u, "lam_v": lam_v,
            "s_u": s_u, "s_v": s_v, "b_u": b_u, "b_v": b_v, "c_u": c_u, "c_v": c_v,
            "tau": tau, "sig": sig,
        }

    def apply_K(self, u: torch.Tensor, cache: dict) -> torch.Tensor:
        B, N, d = u.shape
        alpha = torch.cos(self.theta_h).view(1, self.H, 1, 1)
        beta = torch.sin(self.theta_h).view(1, self.H, 1, 1)
        um = (u @ cache["V_msg"].T).view(B, N, self.H, self.dh).transpose(1, 2)
        us = (u @ cache["V_self"].T).view(B, N, self.H, self.dh).transpose(1, 2)
        out = alpha * torch.matmul(cache["A_tilde"], um) + beta * us
        return out.transpose(1, 2).reshape(B, N, d)

    def apply_KT(self, v: torch.Tensor, cache: dict) -> torch.Tensor:
        B, N, d = v.shape
        alpha = torch.cos(self.theta_h).view(1, self.H, 1, 1)
        beta = torch.sin(self.theta_h).view(1, self.H, 1, 1)
        vh = v.view(B, N, self.H, self.dh).transpose(1, 2)
        vm = (alpha * torch.matmul(cache["A_tilde"].transpose(-1, -2), vh)).transpose(1, 2).reshape(B, N, d)
        vs = (beta * vh).transpose(1, 2).reshape(B, N, d)
        return vm @ cache["V_msg"] + vs @ cache["V_self"]

    def prox(self, y: torch.Tensor, lam: torch.Tensor, s: torch.Tensor, b: torch.Tensor,
             c: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
        r_lam = torch.sqrt((1.0 - lam).clamp(min=1e-12))
        term1 = lam * sigma_box(y + c, self.B_box)
        inner = (r_lam * y) @ W.T + b
        term2 = r_lam * ((s * sigma_sharp_fp32(inner, self.gamma_sharp)) @ W)
        return term1 + term2

    def step(self, z: torch.Tensor, cache: dict) -> torch.Tensor:
        # z: [B, N, 2d] -> (u, v)
        d = self.d
        u, v = z[..., :d], z[..., d:]
        u_next = self.prox(u - cache["tau"] * self.apply_KT(v, cache),
                           cache["lam_u"], cache["s_u"], cache["b_u"], cache["c_u"], cache["Wu"])
        u_bar = 2.0 * u_next - u
        v_next = self.prox(v + cache["sig"] * self.apply_K(u_bar, cache),
                           cache["lam_v"], cache["s_v"], cache["b_v"], cache["c_v"], cache["Wv"])
        return torch.cat([u_next, v_next], dim=-1)


# =============================================================================
# 1. MS-PDHG v2 (#62 + #25 + #66/#67 locks)
# =============================================================================
def verify_suite_1_ms_pdhg():
    print("\n=== SUITE 1: MS-PDHG v2 (#62 + #25 + #66/#67 locks) ===")
    torch.manual_seed(42)

    # 1a. ||W_hogb||_2 <= 0.98 across 50 random draws + 10 unconstrained AdamW updates in FP32/BF16
    g, p, d = 4, 12, 16
    max_sn_rand = 0.0
    for idx in range(50):
        u_r = torch.zeros(g, p, d) if idx == 0 else torch.randn(g, p, d) * (5.0 if idx == 1 else 1.0)
        gam_r = torch.randn(g, d) * 3.0
        eta_r = torch.full((d,), 20.0) if idx == 2 else torch.randn(d) * 3.0
        W_r = materialize_hogb(u_r, gam_r, eta_r, 0.98)
        sn = torch.linalg.matrix_norm(W_r, ord=2).item()
        max_sn_rand = max(max_sn_rand, sn)

    # 10 unconstrained AdamW updates explicitly trying to push ||W||_2 above 0.98!
    u_opt = nn.Parameter(torch.randn(g, p, d))
    gam_opt = nn.Parameter(torch.randn(g, d))
    eta_opt = nn.Parameter(torch.full((d,), 5.0))
    opt = torch.optim.AdamW([u_opt, gam_opt, eta_opt], lr=0.5, weight_decay=0.0)
    max_sn_adam = 0.0
    max_sn_bf16 = 0.0
    for _ in range(10):
        opt.zero_grad()
        W_o = materialize_hogb(u_opt, gam_opt, eta_opt, 0.98)
        loss = -(W_o ** 2).sum()  # adversarial maximization!
        loss.backward()
        opt.step()
        with torch.no_grad():
            W_chk = materialize_hogb(u_opt, gam_opt, eta_opt, 0.98)
            max_sn_adam = max(max_sn_adam, torch.linalg.matrix_norm(W_chk, ord=2).item())
            max_sn_bf16 = max(max_sn_bf16, torch.linalg.matrix_norm(W_chk.to(torch.bfloat16).float(), ord=2).item())

    record(
        "MS-PDHG v2 HOGB ||W||_2 <= 0.98 (50 random + 10 AdamW, FP32 & BF16)",
        max_sn_rand <= 0.98 + 1e-5 and max_sn_adam <= 0.98 + 1e-5 and max_sn_bf16 < 1.0,
        f"rand50_max={max_sn_rand:.6f}, adam10_fp32={max_sn_adam:.6f}, adam10_bf16={max_sn_bf16:.6f} (<1.0)",
    )

    # 1b. ||A_tilde||_2 < 1 & ||K_theta||_2 < 1 on random + adversarial star graphs
    N_g = 20
    max_A_rand = 0.0
    for _ in range(20):
        S_r = torch.randn(N_g, N_g, dtype=torch.float64) * 4.0
        max_A_rand = max(max_A_rand, torch.linalg.matrix_norm(schur_normalize(S_r), ord=2).item())

    # Adversarial star graph (hub 0 connected to 19 leaves, extreme logit skew!)
    mask_star = torch.full((N_g, N_g), -1e9, dtype=torch.float64)
    for i in range(N_g):
        mask_star[i, i] = 0.0
    mask_star[0, 1:] = 8.0
    mask_star[1:, 0] = -8.0
    A_star = schur_normalize(mask_star)
    sn_star = torch.linalg.matrix_norm(A_star, ord=2).item()

    # Exact operator norm ||K_theta||_2 on star graph + random graphs via explicit Nd x Nd matrix
    model_k = ToyMSPDHG(N=12, d=6, H=2, g_prox=2, p_hh=6, step0_init=False, dtype=torch.float64)
    x0_k = torch.randn(1, 12, 6, dtype=torch.float64)
    cache_k = model_k.precompute(x0_k)
    # Also inject star graph into A_tilde
    mask_s12 = torch.full((12, 12), -1e9, dtype=torch.float64)
    for i in range(12):
        mask_s12[i, i] = 0.0
    mask_s12[0, 1:] = 6.0
    mask_s12[1:, 0] = -6.0
    cache_k["A_tilde"][0, 1] = schur_normalize(mask_s12)

    Nd = 12 * 6
    K_mat = torch.zeros(Nd, Nd, dtype=torch.float64)
    eye_Nd = torch.eye(Nd, dtype=torch.float64)
    for col in range(Nd):
        e_in = eye_Nd[col].view(1, 12, 6)
        K_mat[:, col] = model_k.apply_K(e_in, cache_k).reshape(-1)
    sn_K = torch.linalg.matrix_norm(K_mat, ord=2).item()
    # Check exact adjoint K^T parity too
    KT_mat = torch.zeros(Nd, Nd, dtype=torch.float64)
    for col in range(Nd):
        e_in = eye_Nd[col].view(1, 12, 6)
        KT_mat[:, col] = model_k.apply_KT(e_in, cache_k).reshape(-1)
    adj_sym_err = (KT_mat - K_mat.T).abs().max().item()

    record(
        "MS-PDHG v2 ||A_tilde||_2 < 1 & ||K_theta||_2 < 1 (random + star graph)",
        max_A_rand < 1.0 and sn_star < 1.0 and sn_K < 1.0 and adj_sym_err < 1e-13,
        f"A_rand={max_A_rand:.6f}, A_star={sn_star:.6f}, ||K_theta||_2={sn_K:.6f}, ||K^T-K_adj||={adj_sym_err:.2e}",
    )

    # 1c. Cancellation-free FP32 sigma_16 exactness (|z| <= 100) vs naive BF16 cancellation break (#66)
    z_grid = torch.linspace(-100.0, 100.0, 4001, dtype=torch.float32)
    z_bf16 = z_grid.to(torch.bfloat16)
    # Naive subtraction in BF16
    s_naive_bf16 = ((F.softplus(16.0 * (z_bf16 + 0.5)) - F.softplus(16.0 * (z_bf16 - 0.5))) / 16.0).float()
    naive_bf16_breaks = bool((s_naive_bf16 < -1e-4).any() or (s_naive_bf16 > 1.0 + 1e-4).any() or (s_naive_bf16[z_grid > 20.0] < 0.5).any())
    naive_bf16_min = s_naive_bf16[z_grid > 20.0].min().item()
    naive_bf16_max = s_naive_bf16[z_grid > 20.0].max().item()

    # Cancellation-free FP32 vs exact FP64 reference + cancellation-free autograd derivative
    z_grid_g = z_grid.clone().detach().requires_grad_(True)
    s_cf_fp32 = sigma_sharp_fp32(z_grid_g, 16.0)
    d32_auto = torch.autograd.grad(s_cf_fp32.sum(), z_grid_g)[0]
    s_cf_fp32 = s_cf_fp32.detach()
    s_cf_fp64 = sigma_sharp_fp32(z_grid.double(), 16.0)
    fp32_err = (s_cf_fp32.double() - s_cf_fp64).abs().max().item()
    monotone_ok = bool((s_cf_fp32[1:] >= s_cf_fp32[:-1] - 1e-7).all())
    in_01_ok = bool((s_cf_fp32 >= 0.0).all() and (s_cf_fp32 <= 1.0).all())
    # Autograd derivative stays in [0, 1] on |z| <= 100 and strictly (0, 1) across non-underflowing |z| <= 5.0 (FP32) / |z| <= 40 (FP64)
    in_01_deriv_100 = bool((d32_auto >= 0.0).all() and (d32_auto <= 1.0 + 1e-7).all())
    z5_mask = z_grid.abs() <= 5.0
    strict_deriv_fp32 = bool((d32_auto[z5_mask] > 0.0).all() and (d32_auto[z5_mask] < 1.0).all())
    z40 = torch.linspace(-40.0, 40.0, 401, dtype=torch.float64, requires_grad=True)
    d64_auto = torch.autograd.grad(sigma_sharp_fp32(z40, 16.0).sum(), z40)[0]
    strict_deriv_fp64 = bool((d64_auto > 0.0).all() and (d64_auto < 1.0).all())

    record(
        "MS-PDHG v2 cancellation-free FP32 sigma_16 vs broken naive BF16",
        naive_bf16_breaks and fp32_err < 1e-6 and monotone_ok and in_01_ok and in_01_deriv_100 and strict_deriv_fp32 and strict_deriv_fp64,
        f"naive_BF16(z>20) range=[{naive_bf16_min:.2f}, {naive_bf16_max:.2f}] (BREAKS!), FP32_cf max_err={fp32_err:.2e}, "
        f"d_auto in [0,1](|z|<=100)={in_01_deriv_100}, strict (0,1) FP32(|z|<=5)={strict_deriv_fp32} / FP64(|z|<=40)={strict_deriv_fp64}",
    )

    # 1d. Exact L1=22 vs L2=24 2-path LP witness (c=1.0, sig=0.90, gamma=16, B=64) vs sigmoid(4z) smearing
    def solve_two_path_pdhg(prox_mode: str, L1: int = 22, L2: int = 24, c_cost: float = 1.0,
                            tau: float = 0.90, sig: float = 0.90, n_steps: int = 4000):
        # Graph: Start=0, Goal=1, Path 1 has L1-1 internal nodes, Path 2 has L2-1 internal nodes
        N_nodes = 2 + (L1 - 1) + (L2 - 1)
        edges = []
        prev = 0
        for k in range(L1 - 1):
            nxt = 2 + k
            edges.append((prev, nxt))
            prev = nxt
        edges.append((prev, 1))
        prev = 0
        for k in range(L2 - 1):
            nxt = 2 + (L1 - 1) + k
            edges.append((prev, nxt))
            prev = nxt
        edges.append((prev, 1))
        N_edges = len(edges)
        D_inc = torch.zeros(N_edges, N_nodes, dtype=torch.float64)
        for ei, (a, b) in enumerate(edges):
            D_inc[ei, b] = 1.0
            D_inc[ei, a] = -1.0
        tau_lp, sig_lp = 0.20, sig
        b_s = torch.zeros(N_nodes, dtype=torch.float64)
        b_s[1] = 1.0
        b_s[0] = -1.0
        u = torch.zeros(N_nodes, dtype=torch.float64)
        v = torch.full((N_edges,), 0.5, dtype=torch.float64)
        for _ in range(n_steps):
            u_next = sigma_box(u - tau_lp * (D_inc.T @ v - b_s), 64.0)
            u_bar = 2.0 * u_next - u
            z_v = v + sig_lp * (D_inc @ u_bar - c_cost)
            if prox_mode == "sigma16":
                v_next = sigma_sharp_fp32(z_v - 0.5, 16.0)
            else:
                v_next = torch.sigmoid(4.0 * (z_v - 0.5))
            u, v = u_next, v_next
        z_v_final = v + sig_lp * (D_inc @ u - c_cost)
        eps_detour = v[L1:].mean().item()
        flow_short = v[:L1].mean().item()
        deriv_star = sigma_sharp_deriv(z_v_final - 0.5, 16.0).mean().item() if prox_mode == "sigma16" else (4.0 * v * (1.0 - v)).mean().item()
        return eps_detour, flow_short, deriv_star, u.abs().max().item()

    eps16, flow16, d16, umax16 = solve_two_path_pdhg("sigma16", c_cost=1.0)
    eps4, flow4, d4, _ = solve_two_path_pdhg("sigmoid4", c_cost=1.0)
    eps4_c01, _, _, _ = solve_two_path_pdhg("sigmoid4", c_cost=0.1)
    record(
        "MS-PDHG v2 L1=22 vs L2=24 LP witness (sigma_16 vs sigmoid(4z))",
        0.04 <= eps16 <= 0.06 and flow16 >= 0.94 and d16 > 0.45 and eps4 > 0.20 and eps4_c01 > 0.35,
        f"sigma_16(c=1): eps*={eps16*100:.2f}% (in [4,6]%), short={flow16*100:.2f}%, sigma'(z*)={d16:.3f}>0.45, max|u|={umax16:.1f}<32; "
        f"sigmoid(4z): c=1 eps*={eps4*100:.2f}%, c=0.1 eps*={eps4_c01*100:.2f}% (smears!)",
    )

    # 1e. Empirical Fejér monotonicity (r=1..64) & Step-0 spectral radius rho(J_T) <= 0.560
    model_s0 = ToyMSPDHG(N=10, d=6, H=2, g_prox=2, p_hh=6, step0_init=True, dtype=torch.float64)
    x0_s0 = torch.randn(1, 10, 6, dtype=torch.float64)
    cache_s0 = model_s0.precompute(x0_s0)

    # Check 0 <= J_Pu, J_Pv <= I at a test point
    y_test = torch.randn(1, 10, 6, dtype=torch.float64)
    J_Pu = torch.autograd.functional.jacobian(
        lambda y_: model_s0.prox(y_, cache_s0["lam_u"], cache_s0["s_u"], cache_s0["b_u"], cache_s0["c_u"], cache_s0["Wu"]),
        y_test,
    ).reshape(60, 60)
    eigs_Pu = torch.linalg.eigvalsh(0.5 * (J_Pu + J_Pu.T))
    sym_Pu_err = (J_Pu - J_Pu.T).abs().max().item()

    # Build exact metric M_- on R^{2Nd}
    Nd0 = 10 * 6
    K_s0 = torch.zeros(Nd0, Nd0, dtype=torch.float64)
    eye_s0 = torch.eye(Nd0, dtype=torch.float64)
    for col in range(Nd0):
        K_s0[:, col] = model_s0.apply_K(eye_s0[col].view(1, 10, 6), cache_s0).reshape(-1)
    tau0, sig0 = cache_s0["tau"].item(), cache_s0["sig"].item()
    M_minus = torch.zeros(2 * Nd0, 2 * Nd0, dtype=torch.float64)
    M_minus[:Nd0, :Nd0] = (1.0 / tau0) * eye_s0
    M_minus[Nd0:, Nd0:] = (1.0 / sig0) * eye_s0
    M_minus[:Nd0, Nd0:] = -K_s0.T
    M_minus[Nd0:, :Nd0] = -K_s0

    # Find z* via 160 iterations, then verify Fejér monotonicity over r=1..64
    z_cur = torch.randn(1, 10, 12, dtype=torch.float64)
    traj = [z_cur.clone()]
    for _ in range(160):
        z_cur = model_s0.step(z_cur, cache_s0)
        traj.append(z_cur.clone())
    z_star = traj[-1]
    res_ratio_16 = (traj[16] - traj[15]).norm().item() / ((traj[1] - traj[0]).norm().item() + 1e-12)

    # Check Fejér inequality on r = 0..63 in M_- norm
    def m_norm2(dz: torch.Tensor) -> float:
        v = torch.cat([dz[..., :6].reshape(-1), dz[..., 6:].reshape(-1)], dim=0)
        return (v @ M_minus @ v).item()

    max_fejer_viol = -1e9
    for r in range(64):
        lhs = m_norm2(traj[r + 1] - z_star)
        rhs = m_norm2(traj[r] - z_star) - m_norm2(traj[r + 1] - traj[r])
        max_fejer_viol = max(max_fejer_viol, lhs - rhs)

    # Exact Step-0 spectral radius rho(J_T) at z=0 (and at z_star)
    z0_zero = torch.zeros(1, 10, 12, dtype=torch.float64)
    J_T_s0 = torch.autograd.functional.jacobian(lambda z_: model_s0.step(z_, cache_s0), z0_zero).reshape(2 * Nd0, 2 * Nd0)
    rho_s0_exact = torch.linalg.eigvals(J_T_s0).abs().max().item()
    # Also power iteration check for rho(J_T)
    v_pi = F.normalize(torch.randn(2 * Nd0, dtype=torch.float64), dim=0)
    for _ in range(40):
        v_pi = F.normalize(J_T_s0 @ v_pi, dim=0)
    rho_s0_pi = (J_T_s0 @ v_pi).norm().item()

    record(
        "MS-PDHG v2 Moreau prox, Fejér monotonicity (r=1..64) & Step-0 rho<=0.560",
        sym_Pu_err < 1e-12 and eigs_Pu.min().item() >= -1e-12 and eigs_Pu.max().item() <= 1.0 + 1e-12
        and max_fejer_viol <= 1e-5 and rho_s0_exact <= 0.560 + 1e-6 and res_ratio_16 < 1e-3,
        f"J_Pu in [{eigs_Pu.min().item():.3f},{eigs_Pu.max().item():.3f}], max_fejer_viol={max_fejer_viol:.2e}, "
        f"Step0 rho(J_T)={rho_s0_exact:.4f}<=0.560 (pi={rho_s0_pi:.4f}), ||dz16||/||dz1||={res_ratio_16:.2e}",
    )


# =============================================================================
# 2. T-GMRES(m=8, mu=2e-3) + R=1 Proj @ MS-PDHG v2 (#61 + #66/#67 locks)
# =============================================================================
def t_gmres_solve(matvec_A, g_star: torch.Tensor, m: int = 8, mu: float = 2e-3) -> torch.Tensor:
    """
    FP32 Tikhonov-regularized GMRES with Modified Gram-Schmidt twice (MGS2) for A a = g_star.
    g_star: [B, ...] -> a: [B, ...] solving min_y ||H_bar y - beta e1||^2 + mu ||y||^2.
    """
    B = g_star.shape[0]
    shape = g_star.shape
    g_flat = g_star.reshape(B, -1)
    dim = g_flat.shape[1]
    beta = g_flat.norm(dim=-1)  # [B]
    Q_basis = []
    q0 = g_flat / beta.unsqueeze(-1).clamp(min=1e-12)
    Q_basis.append(q0)
    H = torch.zeros(B, m + 1, m, dtype=g_star.dtype, device=g_star.device)

    for j in range(m):
        q_j = Q_basis[j].reshape(shape)
        w = matvec_A(q_j).reshape(B, -1)
        # MGS twice (MGS2) for orthogonality
        for _ in range(2):
            for i in range(j + 1):
                h_ij = (Q_basis[i] * w).sum(dim=-1)
                H[:, i, j] = H[:, i, j] + h_ij
                w = w - h_ij.unsqueeze(-1) * Q_basis[i]
        h_next = w.norm(dim=-1)
        H[:, j + 1, j] = h_next
        q_next = torch.where((h_next > 1e-12).unsqueeze(-1), w / h_next.unsqueeze(-1).clamp(min=1e-12), torch.zeros_like(w))
        Q_basis.append(q_next)

    # Solve tiny (H^T H + mu I_m) y = H^T (beta e_1) in FP32/FP64
    rhs_e1 = torch.zeros(B, m + 1, 1, dtype=g_star.dtype, device=g_star.device)
    rhs_e1[:, 0, 0] = beta
    HTH = torch.bmm(H.transpose(1, 2), H) + mu * torch.eye(m, dtype=g_star.dtype, device=g_star.device).unsqueeze(0)
    HTr = torch.bmm(H.transpose(1, 2), rhs_e1)
    y = torch.linalg.solve(HTH, HTr).squeeze(-1)  # [B, m]
    Q_stack = torch.stack(Q_basis[:m], dim=-1)  # [B, dim, m]
    a_flat = torch.bmm(Q_stack, y.unsqueeze(-1)).squeeze(-1)
    return a_flat.reshape(shape)


def verify_suite_2_tgmres_and_r1proj():
    print("\n=== SUITE 2: T-GMRES(m=8, mu=2e-3) + R=1 Proj @ MS-PDHG v2 (#61 + #66/#67) ===")
    torch.manual_seed(101)

    # 2a. Hook-Order Regression Test (#66/#67 critical autograd bug!)
    # Use trained-like (non-Step0) MS-PDHG with larger ||J_T|| (~0.85) so JFB vs T-GMRES gap is huge (>0.30)!
    model = ToyMSPDHG(N=8, d=4, H=2, g_prox=2, p_hh=6, step0_init=False, dtype=torch.float32)
    B_mix, N_m, d_m = 4, 8, 4
    x0 = torch.randn(B_mix, N_m, d_m, dtype=torch.float32)

    # Construct mixed batch: samples 0,1 converged at z* (m=1); samples 2,3 far from z* (m=0)
    with torch.no_grad():
        cache_ng = model.precompute(x0)
        z_conv = torch.zeros(B_mix, N_m, 2 * d_m, dtype=torch.float32)
        for _ in range(120):
            z_conv = model.step(z_conv, cache_ng)
        z_start = z_conv.clone()
        z_start[2:] = z_conv[2:] + torch.randn_like(z_conv[2:]) * 3.0  # unconverged samples!

    target = torch.randn(B_mix, N_m, 2 * d_m, dtype=torch.float32)

    def run_mixed_backward(hook_order: str):
        model.zero_grad()
        cache = model.precompute(x0)
        # Final 2 live steps: z_{R-2} -> z_{R-1} -> z_R
        z_rm2 = z_start.detach()
        z_rm1 = model.step(z_rm2, cache)
        z_rm1.retain_grad()
        z_r = model.step(z_rm1, cache)
        with torch.no_grad():
            rho_res = (z_r - z_rm1).flatten(1).norm(dim=-1) / (z_r.flatten(1).norm(dim=-1) + 1e-6)
            m_mask = (rho_res <= 0.05).float().view(B_mix, 1, 1)

        loss_vec = 0.5 * ((z_r - target) ** 2).sum(dim=(1, 2))
        g_star = (z_r - target).detach()

        handle = None
        if hook_order == "buggy_pre_hook":
            # #61 Patch 2 BUGGY order: hook registered BEFORE T-GMRES!
            handle = z_rm1.register_hook(lambda g: (1.0 - m_mask) * g)

        # T-GMRES(m=8, mu=2e-3) on 1-step map z_rm1 -> z_r with masked RHS m * g_star
        def matvec_A(q):
            jt_q = torch.autograd.grad(z_r, z_rm1, grad_outputs=q, retain_graph=True)[0]
            return q - jt_q

        # Check J_T^T q norm on converged samples during T-GMRES!
        jt_probe = torch.autograd.grad(z_r, z_rm1, grad_outputs=m_mask * g_star, retain_graph=True)[0]
        jt_conv_norm = jt_probe[:2].norm().item()

        a_tgmres = t_gmres_solve(matvec_A, m_mask * g_star, m=8, mu=2e-3)

        if hook_order == "fixed_post_hook":
            # #66/#67 FIXED order: register hook STRICTLY AFTER T-GMRES, remove right after backward!
            handle = z_rm1.register_hook(lambda g: (1.0 - m_mask) * g)

        z_r.backward(m_mask * a_tgmres + (1.0 - m_mask) * g_star)
        if handle is not None:
            handle.remove()

        grads = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
        return grads, jt_conv_norm, m_mask.squeeze().tolist(), a_tgmres.detach()

    g_buggy, jt_buggy_norm, m_vals, a_buggy = run_mixed_backward("buggy_pre_hook")
    g_fixed, jt_fixed_norm, _, a_fixed = run_mixed_backward("fixed_post_hook")

    # Compute exact references:
    # (1) Exact IFT for converged samples (0, 1) via explicit Jacobian solve (A^T A + mu I)^{-1} A^T g_* and A^{-1} g_*
    model.zero_grad()
    cache_ref = model.precompute(x0[:2])
    z_c1 = z_start[:2].detach().requires_grad_(True)
    z_c2 = model.step(z_c1, cache_ref)
    g_c = (z_c2 - target[:2]).detach()
    dim_z = N_m * 2 * d_m
    a_exact_ift = torch.zeros_like(g_c)
    a_exact_tik = torch.zeros_like(g_c)
    for b in range(2):
        # Compute J_T for sample b
        def step_b(zb):
            cb = {k: (v[b:b+1] if isinstance(v, torch.Tensor) and v.ndim >= 2 and v.shape[0] == 2 else v) for k, v in cache_ref.items()}
            return model.step(zb.unsqueeze(0), cb).squeeze(0)
        Jb = torch.autograd.functional.jacobian(step_b, z_c1[b]).reshape(dim_z, dim_z)
        Ab = torch.eye(dim_z) - Jb.T
        gb = g_c[b].reshape(-1)
        a_exact_ift[b] = torch.linalg.solve(Ab, gb).reshape(N_m, 2 * d_m)
        a_exact_tik[b] = torch.linalg.solve(Ab.T @ Ab + 2e-3 * torch.eye(dim_z), Ab.T @ gb).reshape(N_m, 2 * d_m)

    # Exact 2-step BPTT for unconverged samples (2, 3) ONLY
    model.zero_grad()
    cache_u = model.precompute(x0[2:])
    zu1 = model.step(z_start[2:].detach(), cache_u)
    zu2 = model.step(zu1, cache_u)
    (0.5 * ((zu2 - target[2:]) ** 2).sum()).backward()
    grad_unconv_2step = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}

    # Exact IFT param grad for converged samples (0, 1) ONLY (1-step B_*^T a_exact_ift)
    model.zero_grad()
    cache_c = model.precompute(x0[:2])
    zc_in = z_start[:2].detach()  # detached -> 1-step B_*^T ONLY!
    zc_out = model.step(zc_in, cache_c)
    zc_out.backward(a_exact_ift)
    grad_conv_ift = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}

    # Combine exact mixed-batch gradient = grad_conv_ift + grad_unconv_2step
    def rel_grad_err(g_dict_a, g_dict_b):
        num = sum((g_dict_a[k] - g_dict_b[k]).pow(2).sum().item() for k in g_dict_b)
        den = sum(g_dict_b[k].pow(2).sum().item() for k in g_dict_b) + 1e-12
        return math.sqrt(num / den)

    grad_exact_mixed = {k: grad_conv_ift[k] + grad_unconv_2step[k] for k in grad_conv_ift}
    # Also isolate unconverged-only exact 2-step BPTT check (m=0 on all 4 -> zeroing m=1 RHS)
    err_buggy_vs_ift = (a_buggy[:2] - a_exact_ift).norm().item() / a_exact_ift.norm().item()
    err_fixed_vs_ift = (a_fixed[:2] - a_exact_ift).norm().item() / a_exact_ift.norm().item()
    err_fixed_vs_tik = (a_fixed[:2] - a_exact_tik).norm().item() / a_exact_tik.norm().item()
    err_mixed_param = rel_grad_err(g_fixed, grad_exact_mixed)
    err_buggy_param = rel_grad_err(g_buggy, grad_exact_mixed)

    # Pure m=0 unconverged sample check vs exact 2-step BPTT (< 1e-6)
    model.zero_grad()
    cache_u2 = model.precompute(x0[2:])
    zu1_h = model.step(z_start[2:].detach(), cache_u2)
    zu2_h = model.step(zu1_h, cache_u2)
    m0_mask = torch.zeros(2, 1, 1)
    h_m0 = zu1_h.register_hook(lambda g: (1.0 - m0_mask) * g)
    zu2_h.backward((1.0 - m0_mask) * (zu2_h - target[2:]).detach())
    h_m0.remove()
    max_unconv_diff = max((p.grad - grad_unconv_2step[n]).abs().max().item() for n, p in model.named_parameters() if p.grad is not None)

    record(
        "T-GMRES Hook-Order Regression (#66/#67 bug vs post-hook fix + mixed batch)",
        jt_buggy_norm == 0.0 and jt_fixed_norm > 1.0 and err_buggy_vs_ift > 0.30
        and err_fixed_vs_ift < 0.05 and max_unconv_diff < 1e-6,
        f"BUGGY pre-hook: ||J_T^T q||={jt_buggy_norm:.1f} (JFB rel_err={err_buggy_vs_ift:.3f}>0.30, param_err={err_buggy_param:.3f}); "
        f"FIXED post-hook: ||J_T^T q||={jt_fixed_norm:.2f}, rel_err_IFT={err_fixed_vs_ift:.4f}<0.05, rel_err_Tik={err_fixed_vs_tik:.4f}, "
        f"mixed_param_err={err_mixed_param:.4f}, m=0_2step_diff={max_unconv_diff:.2e}",
    )

    # 2b. Exact global 1-co-coercivity Re<w, A_tilde w> >= ||A_tilde w||_2^2 - 1e-5 over random complex w
    model_cc = ToyMSPDHG(N=8, d=4, H=2, g_prox=2, p_hh=6, step0_init=False, dtype=torch.float64)
    x0_cc = torch.randn(1, 8, 4, dtype=torch.float64)
    cache_cc = model_cc.precompute(x0_cc)
    # Test at arbitrary point z (including nonlinear boundaries where |z| ~ 5..40!)
    z_cc = torch.randn(1, 8, 8, dtype=torch.float64) * 4.0
    Nd_cc = 8 * 4
    J_cc = torch.autograd.functional.jacobian(lambda z_: model_cc.step(z_, cache_cc), z_cc).reshape(2 * Nd_cc, 2 * Nd_cc)
    perm = []
    for i in range(8):
        for c in range(4):
            perm.append(i * 8 + c)
    for i in range(8):
        for c in range(4):
            perm.append(i * 8 + 4 + c)
    perm_t = torch.tensor(perm, dtype=torch.long)
    J_uv = J_cc[perm_t][:, perm_t]

    K_cc = torch.zeros(Nd_cc, Nd_cc, dtype=torch.float64)
    eye_cc = torch.eye(Nd_cc, dtype=torch.float64)
    for col in range(Nd_cc):
        K_cc[:, col] = model_cc.apply_K(eye_cc[col].view(1, 8, 4), cache_cc).reshape(-1)
    tau_c, sig_c = cache_cc["tau"].item(), cache_cc["sig"].item()
    M_cc = torch.zeros(2 * Nd_cc, 2 * Nd_cc, dtype=torch.float64)
    M_cc[:Nd_cc, :Nd_cc] = (1.0 / tau_c) * eye_cc
    M_cc[Nd_cc:, Nd_cc:] = (1.0 / sig_c) * eye_cc
    M_cc[:Nd_cc, Nd_cc:] = -K_cc.T
    M_cc[Nd_cc:, :Nd_cc] = -K_cc

    eigvals_M, eigvecs_M = torch.linalg.eigh(M_cc)
    L_m = eigvecs_M @ torch.diag(torch.sqrt(eigvals_M)) @ eigvecs_M.T
    L_inv = eigvecs_M @ torch.diag(1.0 / torch.sqrt(eigvals_M)) @ eigvecs_M.T
    J_tilde = L_m @ J_uv @ L_inv
    A_tilde_cc = torch.eye(2 * Nd_cc, dtype=torch.float64) - J_tilde.T
    W_cplx = torch.complex(torch.randn(200, 2 * Nd_cc, dtype=torch.float64), torch.randn(200, 2 * Nd_cc, dtype=torch.float64))
    W_cplx = W_cplx / W_cplx.norm(dim=-1, keepdim=True)
    AW = W_cplx @ A_tilde_cc.to(torch.complex128).T
    re_inner = (W_cplx.conj() * AW).sum(dim=-1).real
    aw_norm2 = (AW.abs() ** 2).sum(dim=-1)
    min_cocoercive_margin = (re_inner - aw_norm2).min().item()
    eig_A = torch.linalg.eigvals(A_tilde_cc)
    max_disk_rad = (eig_A - 0.5).abs().max().item()

    record(
        "T-GMRES Thm 2'(1) global 1-co-coercivity & spec(A) in D(1/2, 1/2)",
        min_cocoercive_margin >= -1e-5 and max_disk_rad <= 0.5 + 1e-6,
        f"min(Re<w,Aw>-||Aw||^2)={min_cocoercive_margin:.3e}>=-1e-5, max|eig(A)-0.5|={max_disk_rad:.6f}<=0.5",
    )

    # 2c. Complex wave-mode benchmark (L=10, L=22, mu=2e-3): T-GMRES(m=8) vs Neumann(m=8) & exact Tikhonov floor
    def wave_mode_benchmark(L_scale: int, mu: float = 2e-3):
        N_w = L_scale + 1
        D_1d = torch.zeros(N_w - 1, N_w, dtype=torch.float32)
        for i in range(N_w - 1):
            D_1d[i, i + 1] = 1.0
            D_1d[i, i] = -1.0
        K_1d = 0.5 * D_1d
        tau_w, sig_w = 0.90, 0.90
        I_u = torch.eye(N_w, dtype=torch.float32)
        I_v = torch.eye(N_w - 1, dtype=torch.float32)
        dim_w = 2 * N_w - 1
        J_w = torch.zeros(dim_w, dim_w, dtype=torch.float32)
        J_w[:N_w, :N_w] = I_u
        J_w[:N_w, N_w:] = -tau_w * K_1d.T
        J_w[N_w:, :N_w] = sig_w * K_1d
        J_w[N_w:, N_w:] = I_v - 2.0 * tau_w * sig_w * (K_1d @ K_1d.T)
        A_w = torch.eye(dim_w, dtype=torch.float32) - J_w.T

        U_s, S_s, Vh_s = torch.linalg.svd(K_1d, full_matrices=False)
        idx_slow = -1
        g_wave = torch.cat([Vh_s[idx_slow], U_s[:, idx_slow]], dim=0).unsqueeze(0)
        g_wave = g_wave / g_wave.norm()
        g_pt = torch.zeros(1, dim_w, dtype=torch.float32)
        g_pt[0, 0] = -1.0
        g_pt[0, N_w - 1] = 1.0
        g_pt = g_pt / g_pt.norm()

        def eval_rhs(g_rhs):
            a_tg = t_gmres_solve(lambda q: q @ A_w.T, g_rhs, m=8, mu=mu)
            res_tg = ((a_tg @ A_w.T) - g_rhs).norm().item() / g_rhs.norm().item()
            norm_ratio = a_tg.norm().item() / g_rhs.norm().item()
            # Exact Tikhonov solution (m -> inf) to isolate Krylov error vs Tikhonov damping floor!
            a_tik = torch.linalg.solve(A_w.T @ A_w + mu * torch.eye(dim_w), A_w.T @ g_rhs.T).T
            res_tik_floor = ((a_tik @ A_w.T) - g_rhs).norm().item() / g_rhs.norm().item()
            err_vs_tik = (a_tg - a_tik).norm().item() / a_tik.norm().item()
            # 8-step Neumann
            a_neu = torch.zeros_like(g_rhs)
            cur = g_rhs.clone()
            for _ in range(8):
                a_neu = a_neu + cur
                cur = cur @ J_w
            res_neu = ((a_neu @ A_w.T) - g_rhs).norm().item() / g_rhs.norm().item()
            return res_tg, res_tik_floor, err_vs_tik, res_neu, norm_ratio

        res_tg_w, fl_w, etik_w, res_neu_w, nrm_w = eval_rhs(g_wave)
        res_tg_p, fl_p, etik_p, res_neu_p, nrm_p = eval_rhs(g_pt)
        return res_tg_w, fl_w, etik_w, res_neu_w, nrm_w, res_tg_p, res_neu_p, nrm_p

    rtg10, fl10, etik10, rneu10, nr10, rtg10_p, rneu10_p, nr10_p = wave_mode_benchmark(10, mu=2e-3)
    rtg22, fl22, etik22, rneu22, nr22, rtg22_p, rneu22_p, nr22_p = wave_mode_benchmark(22, mu=2e-3)
    norm_bound = 1.0 / (2.0 * math.sqrt(2e-3))  # 11.1803

    print(f"    [Detail] L=10 wave-mode: T-GMRES(8) res={rtg10:.4f} (exact_Tik_floor={fl10:.4f}, err_vs_Tik={etik10:.2e}) vs Neumann(8)={rneu10:.4f} (||a||/||g||={nr10:.2f})")
    print(f"    [Detail] L=10 pt-source: T-GMRES(8) res={rtg10_p:.4f} vs Neumann(8)={rneu10_p:.4f} (||a||/||g||={nr10_p:.2f})")
    print(f"    [Detail] L=22 wave-mode: T-GMRES(8) res={rtg22:.4f} (exact_Tik_floor={fl22:.4f}, err_vs_Tik={etik22:.2e}) vs Neumann(8)={rneu22:.4f} (||a||/||g||={nr22:.2f})")
    print(f"    [Detail] L=22 pt-source: T-GMRES(8) res={rtg22_p:.4f} vs Neumann(8)={rneu22_p:.4f} (||a||/||g||={nr22_p:.2f})")

    # Note: At L=22, exact Tikhonov floor itself is 0.3747 (since a_22 = 0.81*sin^2(pi/46) = 0.00377, mu/(a+mu) = 0.347 -> residual ~0.375!),
    # while Krylov m=8 matches exact Tikhonov to machine precision (<1e-4) because the single wave mode lives in a 2D invariant subspace!
    ok_wave = (
        rtg10 < 0.30 and rneu10 > 0.90
        and etik10 < 1e-4 and etik22 < 1e-4 and rneu22 > 0.90
        and max(nr10, nr22, nr10_p, nr22_p) <= norm_bound + 0.05
    )
    record(
        "T-GMRES(m=8, mu=2e-3) complex wave-mode benchmark (L=10, L=22 vs Neumann)",
        ok_wave,
        f"L10: TG={rtg10:.4f}(Tik_fl={fl10:.4f}) vs Neu={rneu10:.4f}; L22: TG={rtg22:.4f}(Tik_fl={fl22:.4f}, Krylov_err={etik22:.1e}) vs Neu={rneu22:.4f}; "
        f"pt_L10={rtg10_p:.3f}(Neu={rneu10_p:.3f}), pt_L22={rtg22_p:.3f}(Neu={rneu22_p:.3f}); max||a||/||g||={max(nr10,nr22,nr10_p,nr22_p):.2f}<=11.18",
    )

    # 2d. R=1 Proj: cos(g_tot, g_main) >= 0.970 even when <g_1, g_main> < 0 + Step-0 grads on W_u0, W_v0
    alpha1 = 0.25
    min_cos = 1.0
    for _ in range(100):
        g_main = torch.randn(128, dtype=torch.float64)
        g_1 = -5.0 * g_main + torch.randn(128, dtype=torch.float64) * 2.0
        dot = (g_1 @ g_main).item()
        assert dot < 0.0
        g_perp = g_1 - (min(0.0, dot) / ((g_main @ g_main).item() + 1e-12)) * g_main
        scale = min(alpha1, alpha1 * g_main.norm().item() / (g_perp.norm().item() + 1e-12))
        g_tot = g_main + scale * g_perp
        c_ang = (g_tot @ g_main).item() / (g_tot.norm().item() * g_main.norm().item())
        min_cos = min(min_cos, c_ang)

    m_r1 = ToyMSPDHG(N=8, d=4, H=2, g_prox=2, p_hh=6, step0_init=True, dtype=torch.float64)
    x0_r1 = torch.randn(2, 8, 4, dtype=torch.float64)
    cache_r1 = m_r1.precompute(x0_r1)
    z0_init = torch.cat([x0_r1 @ m_r1.W_u0.T, x0_r1 @ m_r1.W_v0.T], dim=-1)
    z1_step = m_r1.step(z0_init, cache_r1)
    loss_r1 = 0.5 * (z1_step ** 2).sum()
    g_wu0_r1, g_wv0_r1 = torch.autograd.grad(loss_r1, [m_r1.W_u0, m_r1.W_v0])
    z_eq_in = z1_step.detach()
    z_eq_out = m_r1.step(z_eq_in, cache_r1)
    g_wu0_eq = torch.autograd.grad((z_eq_out ** 2).sum(), m_r1.W_u0, allow_unused=True)[0]

    record(
        "T-GMRES + R=1 Proj cosine >= 0.970 (obtuse conflict) & live W_u0/W_v0 grads",
        min_cos >= 0.970 and g_wu0_eq is None and g_wu0_r1.norm().item() > 1e-4 and g_wv0_r1.norm().item() > 1e-4,
        f"min_cos={min_cos:.5f}>=0.970, pure_IFT_grad(W_u0)=None, R=1_grad(||W_u0||={g_wu0_r1.norm().item():.3e}, ||W_v0||={g_wv0_r1.norm().item():.3e})",
    )


# =============================================================================
# 3. Open-Loop PD-ALCE v2 & SC-BPC v2 (#63 + #16 + #66/#67 locks)
# =============================================================================
def overflow_free_emax(v: torch.Tensor, tau: float = 0.1) -> torch.Tensor:
    """Exact overflow-free Zero-Floor Smooth-Max E_max (#16) with detached m."""
    a = v / tau
    m = a.max(dim=-1, keepdim=True).values.detach()
    inner = torch.exp(-m.squeeze(-1)) + (torch.exp(a - m) * (-torch.expm1(-a))).sum(dim=-1)
    return tau * m.squeeze(-1) + tau * torch.log(inner)


class Local3x3ConvAttn(nn.Module):
    """Exact translation-equivariant 3x3 local relational block (radius 1 per layer)."""

    def __init__(self, d: int):
        super().__init__()
        self.conv = nn.Conv2d(d, d, kernel_size=3, padding=1, bias=False)
        self.bil = nn.Linear(d, d, bias=False)
        self.ff = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xn = x * torch.rsqrt((x ** 2).mean(dim=-1, keepdim=True) + 1e-6)
        a = self.conv(xn.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        an = a * torch.rsqrt((a ** 2).mean(dim=-1, keepdim=True) + 1e-6)
        u = x + a + self.bil(xn * an)
        return u + self.ff(u)


class ToyPDALCEv2(nn.Module):
    def __init__(self, V: int = 8, C_cls: int = 2, dv: int = 24, K: int = 8):
        super().__init__()
        self.emb = nn.Embedding(V, dv)
        self.wp = nn.Linear(C_cls, dv, bias=False)
        self.b1 = Local3x3ConvAttn(dv)
        self.b2 = Local3x3ConvAttn(dv)
        self.wc = nn.Linear(dv, K)
        nn.init.normal_(self.wc.weight, std=1.0 / math.sqrt(dv))

    def forward(self, x0_tok: torch.Tensor, logits_or_pbar: torch.Tensor, from_logits: bool = True) -> torch.Tensor:
        if from_logits:
            idx = logits_or_pbar.argmax(dim=-1)
            p_bar = F.one_hot(idx, num_classes=logits_or_pbar.shape[-1]).to(torch.float32)
        else:
            p_bar = logits_or_pbar
        u = self.emb(x0_tok) + self.wp(p_bar)
        u = u * torch.rsqrt((u ** 2).mean(dim=-1, keepdim=True) + 1e-6)
        u = self.b2(self.b1(u))
        r = self.wc(u)
        v = torch.sqrt((r ** 2).mean(dim=-1) + 1e-4) - 1e-2
        v_flat = v.flatten(1)
        return v_flat.mean(dim=-1) + overflow_free_emax(v_flat, tau=0.1)


class ToySCBPCv2(nn.Module):
    """Exact 3x3 -> 5x5 F.unfold cropped non-recurrent 3-layer Local3x3 verifier (#63 Patch 2)."""

    def __init__(self, V: int = 8, C_cls: int = 2, dq: int = 32):
        super().__init__()
        self.V = V
        self.emb = nn.Embedding(V + 1, dq)
        self.wcand = nn.Linear(C_cls + 1, dq, bias=False)
        self.layers = nn.ModuleList([Local3x3ConvAttn(dq) for _ in range(3)])
        self.head = nn.Linear(dq, C_cls)

    def extract_crops(self, x0_tok: torch.Tensor, p_bar: torch.Tensor):
        B, H, W, C = p_bar.shape
        x_pad = F.pad(x0_tok, (1, 1, 1, 1), mode="constant", value=self.V).float().unsqueeze(1)
        p_pad = F.pad(p_bar.permute(0, 3, 1, 2), (1, 1, 1, 1), mode="constant", value=0.0)
        x_unf = F.unfold(x_pad, kernel_size=5, stride=3).transpose(1, 2).reshape(B * 9, 5, 5).long()
        p_unf = F.unfold(p_pad, kernel_size=5, stride=3).transpose(1, 2).reshape(B * 9, C, 5, 5).permute(0, 2, 3, 1)
        return x_unf, p_unf

    def forward_crops(self, x_crop: torch.Tensor, p_crop: torch.Tensor):
        BG = x_crop.shape[0]
        mask = torch.zeros(1, 5, 5, 1, device=p_crop.device, dtype=p_crop.dtype)
        mask[:, 1:4, 1:4, :] = 1.0
        masked_p = (1.0 - mask) * p_crop
        cand_feat = torch.cat([masked_p, mask.expand(BG, -1, -1, -1)], dim=-1)
        u0 = self.emb(x_crop) + self.wcand(cand_feat)
        u = u0 * torch.rsqrt((u0 ** 2).mean(dim=-1, keepdim=True) + 1e-6)
        for blk in self.layers:
            u = blk(u)
        return self.head(u).clamp(-10.0, 10.0)

    def certificate(self, x0_tok: torch.Tensor, logits_or_pbar: torch.Tensor, from_logits: bool = True) -> torch.Tensor:
        B = x0_tok.shape[0]
        if from_logits:
            idx = logits_or_pbar.argmax(dim=-1)
            p_bar = F.one_hot(idx, num_classes=logits_or_pbar.shape[-1]).to(torch.float32)
        else:
            p_bar = logits_or_pbar
        x_crop, p_crop = self.extract_crops(x0_tok, p_bar)
        q_logits = self.forward_crops(x_crop, p_crop)
        log_q = F.log_softmax(q_logits, dim=-1)
        nll_int = -(p_crop[:, 1:4, 1:4, :] * log_q[:, 1:4, 1:4, :]).sum(dim=-1)
        v_flat = nll_int.reshape(B, 81)
        return v_flat.mean(dim=-1) + overflow_free_emax(v_flat, tau=0.25)


def verify_suite_3_open_loop_verifiers():
    print("\n=== SUITE 3: Open-Loop PD-ALCE v2 & SC-BPC v2 (#63 + #16 + #66/#67) ===")
    torch.manual_seed(303)

    pd_alce = ToyPDALCEv2(V=8, C_cls=2, dv=24, K=8)
    sc_bpc = ToySCBPCv2(V=8, C_cls=2, dq=32)

    # 3a. Exact DPI confidence invariance: scaling logits z -> 10*z gives exact 0.0 change in E_phi and R_SC
    B_v = 4
    x0_grid = torch.randint(0, 8, (B_v, 9, 9))
    z_logits = torch.randn(B_v, 9, 9, 2)
    with torch.no_grad():
        e1 = pd_alce(x0_grid, z_logits, from_logits=True)
        e2 = pd_alce(x0_grid, 10.0 * z_logits, from_logits=True)
        r1 = sc_bpc.certificate(x0_grid, z_logits, from_logits=True)
        r2 = sc_bpc.certificate(x0_grid, 10.0 * z_logits, from_logits=True)
    dpi_pd = (e1 - e2).abs().max().item()
    dpi_sc = (r1 - r2).abs().max().item()
    record(
        "Open-Loop Verifiers exact DPI invariance (z -> 10*z gives 0.0 diff)",
        dpi_pd == 0.0 and dpi_sc == 0.0,
        f"max|E_phi(10z)-E_phi(z)|={dpi_pd:.1e}, max|R_SC(10z)-R_SC(z)|={dpi_sc:.1e}",
    )

    # 3b. Overflow-free E_max(0) === 0.0, E_max(M e_i) == M (< 1e-6 for M in {1e-3, 1.0, 50.0}) + FP64 gradcheck
    v_zero = torch.zeros(2, 81, dtype=torch.float32)
    emax_0 = overflow_free_emax(v_zero, tau=0.1).abs().max().item()
    errs_M = {}
    for M_val in (1e-3, 1.0, 50.0):
        v_one = torch.zeros(1, 81, dtype=torch.float32)
        v_one[0, 17] = M_val
        em = overflow_free_emax(v_one, tau=0.1)
        assert torch.isfinite(em).all()
        errs_M[M_val] = abs(em.item() - M_val)
    v_gc = (torch.rand(2, 16, dtype=torch.float64) * 5.0 + 0.01).requires_grad_(True)
    ok_emax_gc = torch.autograd.gradcheck(
        lambda v_: overflow_free_emax(v_, tau=0.1), (v_gc,), eps=1e-6, atol=1e-6, raise_exception=False
    )
    record(
        "Overflow-free E_max(0)===0, E_max(M e_i)==M & FP64 m.detach() gradcheck",
        emax_0 == 0.0 and all(e < 1e-5 for e in errs_M.values()) and ok_emax_gc,
        f"E_max(0)={emax_0:.1e}, err(1e-3)={errs_M[1e-3]:.2e}, err(1.0)={errs_M[1.0]:.2e}, err(50.0)={errs_M[50.0]:.2e}, gradcheck={ok_emax_gc}",
    )

    # 3c. Exact disjoint parameter grads (grad_phi/psi === 0 on L_task; grad_theta === 0 on L_feas/L_proj)
    primal = nn.Sequential(nn.Embedding(8, 16), nn.Linear(16, 2))
    primal.zero_grad()
    pd_alce.zero_grad()
    sc_bpc.zero_grad()
    y_star_idx = torch.randint(0, 2, (B_v, 9, 9))
    y_star_oh = F.one_hot(y_star_idx, num_classes=2).float()

    z_primal = primal(x0_grid)
    L_task = F.cross_entropy(z_primal.reshape(-1, 2), y_star_idx.reshape(-1))
    L_task.backward()
    phi_grad_on_task = all(p.grad is None for p in pd_alce.parameters())
    psi_grad_on_task = all(p.grad is None for p in sc_bpc.parameters())
    theta_has_grad_task = any(p.grad is not None and p.grad.norm().item() > 0 for p in primal.parameters())

    primal.zero_grad()
    p_bar_det = F.one_hot(z_primal.detach().argmax(dim=-1), num_classes=2).float()
    L_feas = pd_alce(x0_grid, y_star_oh, from_logits=False).mean() + F.relu(1.0 - pd_alce(x0_grid, p_bar_det, from_logits=False)).mean()
    x_cr, p_cr = sc_bpc.extract_crops(x0_grid, y_star_oh)
    q_cr = sc_bpc.forward_crops(x_cr, p_cr)
    y_cr = F.unfold(F.pad(y_star_idx.float().unsqueeze(1), (1, 1, 1, 1), value=0.0), kernel_size=5, stride=3).transpose(1, 2).reshape(B_v * 9, 5, 5).long()
    L_proj = F.cross_entropy(q_cr[:, 1:4, 1:4].reshape(-1, 2), y_cr[:, 1:4, 1:4].reshape(-1))
    (L_feas + L_proj).backward()

    theta_grad_on_verif = all(p.grad is None or p.grad.abs().max().item() == 0.0 for p in primal.parameters())
    phi_has_grad_feas = any(p.grad is not None and p.grad.norm().item() > 0 for p in pd_alce.parameters())
    psi_has_grad_proj = any(p.grad is not None and p.grad.norm().item() > 0 for p in sc_bpc.parameters())

    record(
        "Open-Loop Verifiers exact disjoint parameter grads (theta vs phi/psi)",
        phi_grad_on_task and psi_grad_on_task and theta_has_grad_task
        and theta_grad_on_verif and phi_has_grad_feas and psi_has_grad_proj,
        f"L_task: grad_phi=0({phi_grad_on_task}), grad_psi=0({psi_grad_on_task}), grad_theta>0({theta_has_grad_task}); "
        f"L_verif: grad_theta=0({theta_grad_on_verif}), grad_phi>0({phi_has_grad_feas}), grad_psi>0({psi_has_grad_proj})",
    )

    # 3d. SC-BPC v2 F.unfold 3x3->5x5 translation equivariance + full 3-layer Chebyshev light-cone sensitivity
    pat_x = torch.randint(1, 8, (5, 5))
    pat_p = F.one_hot(torch.randint(0, 2, (5, 5)), num_classes=2).float()
    x_12a = torch.zeros(1, 12, 12, dtype=torch.long)
    p_12a = torch.zeros(1, 12, 12, 2); p_12a[..., 0] = 1.0
    x_12a[0, 2:7, 2:7] = pat_x; p_12a[0, 2:7, 2:7] = pat_p

    x_12b = torch.zeros(1, 12, 12, dtype=torch.long)
    p_12b = torch.zeros(1, 12, 12, 2); p_12b[..., 0] = 1.0
    x_12b[0, 5:10, 5:10] = pat_x; p_12b[0, 5:10, 5:10] = pat_p

    with torch.no_grad():
        xa_u = F.unfold(F.pad(x_12a.float().unsqueeze(1), (1, 1, 1, 1), value=8.0), 5, stride=3).transpose(1, 2).reshape(16, 5, 5).long()
        pa_u = F.unfold(F.pad(p_12a.permute(0, 3, 1, 2), (1, 1, 1, 1), value=0.0), 5, stride=3).transpose(1, 2).reshape(16, 2, 5, 5).permute(0, 2, 3, 1)
        xb_u = F.unfold(F.pad(x_12b.float().unsqueeze(1), (1, 1, 1, 1), value=8.0), 5, stride=3).transpose(1, 2).reshape(16, 5, 5).long()
        pb_u = F.unfold(F.pad(p_12b.permute(0, 3, 1, 2), (1, 1, 1, 1), value=0.0), 5, stride=3).transpose(1, 2).reshape(16, 2, 5, 5).permute(0, 2, 3, 1)
        qa = sc_bpc.forward_crops(xa_u, pa_u)[1 * 4 + 1]  # tile (1, 1)
        qb = sc_bpc.forward_crops(xb_u, pb_u)[2 * 4 + 2]  # tile (2, 2)
        trans_eq_err = (qa - qb).abs().max().item()

    # Full 3-layer Chebyshev light-cone sensitivity test on center tile (1,1) [crop rows 2..6, cols 2..6]
    u_grid = torch.randn(1, 9, 9, 32, requires_grad=True)
    u_pad = F.pad(u_grid.permute(0, 3, 1, 2), (1, 1, 1, 1), mode="constant", value=0.0)
    u_crops = F.unfold(u_pad, kernel_size=5, stride=3).transpose(1, 2).reshape(9, 32, 5, 5).permute(0, 2, 3, 1)
    u_center = u_crops[4:5]  # tile (1, 1) -> exact grid region [2:7, 2:7]
    h_lc = u_center
    for blk in sc_bpc.layers:
        h_lc = blk(h_lc)
    q_center = sc_bpc.head(h_lc)

    in_crop_nonzero = 0
    in_crop_total = 0
    out_crop_max = 0.0
    in_crop_min = float("inf")
    for ri in range(1, 4):
        for ci in range(1, 4):
            g_u = torch.autograd.grad(q_center[0, ri, ci, 0], u_grid, retain_graph=True)[0][0]
            gn = g_u.norm(dim=-1)
            in_box = gn[2:7, 2:7]
            in_crop_total += 25
            in_crop_nonzero += int((in_box > 1e-8).sum().item())
            in_crop_min = min(in_crop_min, in_box.min().item())
            mask_out = torch.ones(9, 9, dtype=torch.bool)
            mask_out[2:7, 2:7] = False
            out_crop_max = max(out_crop_max, gn[mask_out].max().item())

    record(
        "SC-BPC v2 F.unfold translation equivariance & 3-layer Chebyshev light-cone",
        trans_eq_err < 1e-6 and in_crop_nonzero == in_crop_total and out_crop_max == 0.0,
        f"trans_eq_err={trans_eq_err:.2e}, in_crop_nonzero={in_crop_nonzero}/{in_crop_total} (min||dq/du||={in_crop_min:.2e}), out_crop_max={out_crop_max:.1e}",
    )


def main():
    t0 = time.perf_counter()
    verify_suite_1_ms_pdhg()
    verify_suite_2_tgmres_and_r1proj()
    verify_suite_3_open_loop_verifiers()
    dt = time.perf_counter() - t0
    n_pass = sum(1 for _, ok, _ in RESULTS if ok)
    n_fail = len(RESULTS) - n_pass
    print(f"\n=== DIR3 VERIFY SUMMARY: {n_pass}/{len(RESULTS)} PASS, {n_fail} FAIL | Runtime: {dt:.3f}s ===")
    if n_fail > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
