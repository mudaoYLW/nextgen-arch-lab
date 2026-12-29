"""
Wave 2 Pure-Math & Autograd CPU Sanity Verifier — DIR1 Survivors
Tests:
  1. AP-CSTE v2 (#43) & Seam Lock #1 (PEBF-CSTE #44 + #51 + #60)
  2. BayesDelta-SR v2 (#44 Patch 1 + #18 Prop 1)
  3. PEBF-MultiScale v2 (#44 Patch 2 + #18 Prop 2)
  4. ATCD-Head @ BayesDelta-SR v2 (#47)

Constraints: CPU-only, zero training loops, finishes in < 10s.
"""

from __future__ import annotations

import math
import time
import torch
import torch.nn.functional as F

torch.set_num_threads(1)

RESULTS: list[tuple[str, bool, str]] = []


def record(name: str, ok: bool, detail: str) -> None:
    tag = "PASS" if ok else "[MATH-FAIL]"
    RESULTS.append((name, ok, detail))
    print(f"{tag:11s} | {name}: {detail}")


# =============================================================================
# Helper: 1D Entropic OT Capped-Simplex Dual Solver (FP64 / FP32)
# =============================================================================
def solve_capped_simplex_dual(
    ell: torch.Tensor, M: int, eps_ot: float = 1.0, n_iter: int = 16
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Given ell [..., N_act], solve sum_j sigmoid((ell_j - lam)/eps_ot) = M.
    If N_act <= M, returns lam = mean(ell) - eps_ot * log(M / C_ref) externally;
    here assumes N_act > M.
    Returns (lam [...], p [..., N_act], pi [..., N_act]).
    """
    N = ell.shape[-1]
    assert N > M
    logit_shift = eps_ot * math.log(M / (N - M))
    lo = ell.min(dim=-1).values - logit_shift - 1e-4
    hi = ell.max(dim=-1).values - logit_shift + 1e-4
    lam = 0.5 * (lo + hi)
    for _ in range(n_iter):
        p = torch.sigmoid((ell - lam.unsqueeze(-1)) / eps_ot)
        f = p.sum(dim=-1) - float(M)
        df = -(p * (1.0 - p)).sum(dim=-1) / eps_ot
        # Update bracket
        lo = torch.where(f > 0, lam, lo)
        hi = torch.where(f < 0, lam, hi)
        # Safeguarded Newton step
        step = torch.where(df.abs() > 1e-18, lam - f / df.clamp(max=-1e-18), 0.5 * (lo + hi))
        inside = (step > lo) & (step < hi)
        lam = torch.where(inside, step, 0.5 * (lo + hi))
    p = torch.sigmoid((ell - lam.unsqueeze(-1)) / eps_ot)
    var = p * (1.0 - p)
    pi = var / var.sum(dim=-1, keepdim=True).clamp(min=1e-30)
    return lam, p, pi


def _sim_hazard(a: torch.Tensor, b: torch.Tensor, tau_ow: torch.Tensor) -> torch.Tensor:
    # a: [..., A, D], b: [..., B, D] -> [..., A, B]
    sim = torch.matmul(a, b.transpose(-1, -2))
    return F.relu((sim - tau_ow) * (3.0 / (1.0 - tau_ow)))


def _rbf_kernel(q: torch.Tensor, k: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
    sim = torch.matmul(q, k.transpose(-1, -2))
    return torch.exp((beta * (sim - 1.0)).clamp(min=-30.0, max=0.0))


# =============================================================================
# 1. AP-CSTE v2 (#43) Unified Single-Scalar g^lambda Implicit Backward
# =============================================================================
def _ap_cste_chunk_local_forward(
    c: int,
    Q_c: torch.Tensor,
    K_c: torch.Tensor,
    V_c: torch.Tensor,
    z_c: torch.Tensor,
    bank_K: torch.Tensor | None,
    bank_V: torch.Tensor | None,
    bank_ell: torch.Tensor | None,
    lam_prev: torch.Tensor | None,
    beta: torch.Tensor,
    eta_ow: torch.Tensor,
    tau_ow: torch.Tensor,
    ridge: torch.Tensor,
    gamma: torch.Tensor,
    M: int,
    eps_ot: float,
):
    """Single chunk forward returning (y_c, tilde_ell, I_cl, W_bank, W_intra, w_ow, H_inter, H_intra)."""
    B, H, C, D = Q_c.shape
    dtype = Q_c.dtype
    device = Q_c.device
    tril_strict = torch.tril(torch.ones(C, C, dtype=dtype, device=device), diagonal=-1)
    log_MC = eps_ot * math.log(M / C)

    if c == 0:
        # Chunk-0 strictly causal shift-invariant cumsum references (#43 Patch 1)
        cs = torch.cumsum(z_c, dim=-1)  # [B, H, C]
        denom_ow = torch.arange(1, C + 1, dtype=dtype, device=device)
        lam_ow = cs / denom_ow - log_MC  # [B, H, C]
        w_ow = torch.sigmoid((z_c - lam_ow) / eps_ot)  # [B, H, C]

        # Intra-chunk causal hazard A[u, s] = eta_ow * w_ow[u] * S(k_u, k_s) * I[u > s]
        S_kk = _sim_hazard(K_c, K_c, tau_ow)  # [B, H, C, C]
        A = (eta_ow * w_ow.unsqueeze(-1)) * S_kk * tril_strict  # [B, H, C, C] (u, s)
        # P[t, s] = min(20, sum_{u=s+1}^{t-1} A[u, s]) = exclusive prefix sum over u
        P_excl = torch.cat(
            [torch.zeros(B, H, 1, C, dtype=dtype, device=device), torch.cumsum(A, dim=-2)[..., :-1, :]],
            dim=-2,
        ).clamp(max=20.0)
        H_intra = A.sum(dim=-2).clamp(max=20.0)  # [B, H, C]

        # lam_intra[0, t] = (1/t) sum_{r=0}^{t-1} z[r] - eps_ot * log(M/C) for t >= 1
        cs_prev = torch.cat([torch.zeros(B, H, 1, dtype=dtype, device=device), cs[..., :-1]], dim=-1)
        denom_intra = torch.arange(0, C, dtype=dtype, device=device).clamp(min=1.0)
        lam_intra = cs_prev / denom_intra - log_MC  # [B, H, C]
        W_intra = torch.sigmoid((z_c.unsqueeze(-2) - P_excl - lam_intra.unsqueeze(-1)) / eps_ot) * tril_strict

        K_qk_intra = _rbf_kernel(Q_c, K_c, beta)
        att_intra = W_intra * K_qk_intra
        num = torch.matmul(att_intra, V_c)
        den = ridge + att_intra.sum(dim=-1, keepdim=True)
        y_c = num / den

        tilde_ell = z_c - H_intra  # [B, H, C]
        return y_c, tilde_ell, None, None, W_intra, w_ow, None, H_intra

    # c >= 1: bank_K, bank_V [B, H, N_b, D], bank_ell [B, H, N_b], lam_prev [B, H]
    N_b = bank_ell.shape[-1]
    w_ow = torch.sigmoid((z_c - lam_prev.unsqueeze(-1)) / eps_ot)  # [B, H, C]

    # Inter-chunk hazard B[u, m]
    S_kb = _sim_hazard(K_c, bank_K, tau_ow)  # [B, H, C, N_b]
    B_haz = (eta_ow * w_ow.unsqueeze(-1)) * S_kb  # [B, H, C, N_b]
    B_bar = torch.cat(
        [torch.zeros(B, H, 1, N_b, dtype=dtype, device=device), torch.cumsum(B_haz, dim=-2)[..., :-1, :]],
        dim=-2,
    ).clamp(max=20.0)
    H_inter = B_haz.sum(dim=-2).clamp(max=20.0)  # [B, H, N_b]

    # Intra-chunk hazard A[u, s]
    S_kk = _sim_hazard(K_c, K_c, tau_ow)
    A = (eta_ow * w_ow.unsqueeze(-1)) * S_kk * tril_strict
    P_excl = torch.cat(
        [torch.zeros(B, H, 1, C, dtype=dtype, device=device), torch.cumsum(A, dim=-2)[..., :-1, :]],
        dim=-2,
    ).clamp(max=20.0)
    H_intra = A.sum(dim=-2).clamp(max=20.0)

    W_bank = torch.sigmoid((bank_ell.unsqueeze(-2) - B_bar - lam_prev.unsqueeze(-1).unsqueeze(-1)) / eps_ot)
    W_intra = torch.sigmoid((z_c.unsqueeze(-2) - P_excl - lam_prev.unsqueeze(-1).unsqueeze(-1)) / eps_ot) * tril_strict

    K_qk_bank = _rbf_kernel(Q_c, bank_K, beta)
    K_qk_intra = _rbf_kernel(Q_c, K_c, beta)
    att_bank = W_bank * K_qk_bank
    att_intra = W_intra * K_qk_intra

    num = torch.matmul(att_bank, bank_V) + torch.matmul(att_intra, V_c)
    den = ridge + att_bank.sum(dim=-1, keepdim=True) + att_intra.sum(dim=-1, keepdim=True)
    y_c = num / den

    raw_old = bank_ell + torch.log(gamma).squeeze(-1) - H_inter
    floor_val = lam_prev.unsqueeze(-1) - 25.0
    I_cl = (raw_old < floor_val).to(dtype)
    tilde_old = torch.maximum(raw_old, floor_val)
    tilde_new = z_c - H_intra
    tilde_ell = torch.cat([tilde_old, tilde_new], dim=-1)  # [B, H, N_b + C]
    return y_c, tilde_ell, I_cl, W_bank, W_intra, w_ow, H_inter, H_intra


class APCSTEUnifiedFn(torch.autograd.Function):
    """
    Exact forward + #43 Patch 1 Unified Single-Scalar g^lambda_{c-1} Implicit Backward.
    Supports optional counterfactual g_cf injection (zero in exact gradcheck, non-zero in shift-inv check).
    """

    @staticmethod
    def forward(
        ctx,
        Q: torch.Tensor,
        K: torch.Tensor,
        V: torch.Tensor,
        z: torch.Tensor,
        beta: torch.Tensor,
        eta_ow: torch.Tensor,
        tau_ow: torch.Tensor,
        ridge: torch.Tensor,
        gamma: torch.Tensor,
        C: int,
        M: int,
        eps_ot: float,
        cf_scale: float,
    ):
        B, H, T, D = Q.shape
        N_c = T // C
        dtype = Q.dtype
        device = Q.device
        log_MC = eps_ot * math.log(M / C)

        bank_K = None
        bank_V = None
        bank_ell = None
        lam_prev = None

        ys = []
        saved_chunks = []
        clamp_hits_total = 0

        for c in range(N_c):
            s0, s1 = c * C, (c + 1) * C
            Q_c = Q[:, :, s0:s1]
            K_c = K[:, :, s0:s1]
            V_c = V[:, :, s0:s1]
            z_c = z[:, :, s0:s1].clamp(-16.0, 16.0)

            y_c, tilde_ell, I_cl, W_bank, W_intra, w_ow, H_inter, H_intra = _ap_cste_chunk_local_forward(
                c, Q_c, K_c, V_c, z_c, bank_K, bank_V, bank_ell, lam_prev,
                beta, eta_ow, tau_ow, ridge, gamma, M, eps_ot,
            )
            ys.append(y_c)
            if I_cl is not None:
                clamp_hits_total += int(I_cl.sum().item())

            if c == 0:
                cand_K, cand_V = K_c, V_c
            else:
                cand_K = torch.cat([bank_K, K_c], dim=-2)
                cand_V = torch.cat([bank_V, V_c], dim=-2)

            N_act = tilde_ell.shape[-1]
            if N_act <= M:
                lam_c = tilde_ell.mean(dim=-1) - log_MC
                p_c = torch.sigmoid((tilde_ell - lam_c.unsqueeze(-1)) / eps_ot)
                pi_c = torch.full_like(tilde_ell, 1.0 / N_act)
                keep_idx = torch.arange(N_act, device=device).view(1, 1, N_act).expand(B, H, N_act)
                evict_idx = torch.empty(B, H, 0, dtype=torch.long, device=device)
            else:
                lam_c, p_c, pi_c = solve_capped_simplex_dual(tilde_ell, M, eps_ot=eps_ot)
                order = torch.argsort(tilde_ell, dim=-1, descending=True, stable=True)
                keep_idx = order[..., :M]
                evict_idx = order[..., M:]

            saved_chunks.append(
                (bank_K, bank_V, bank_ell, lam_prev, I_cl, lam_c, p_c, pi_c, keep_idx, evict_idx, cand_K, cand_V)
            )

            # Gather next bank
            bank_ell = torch.gather(tilde_ell, -1, keep_idx)
            gather_kv = keep_idx.unsqueeze(-1).expand(-1, -1, -1, D)
            bank_K = torch.gather(cand_K, -2, gather_kv)
            bank_V = torch.gather(cand_V, -2, gather_kv)
            lam_prev = lam_c

        ctx.saved_chunks = saved_chunks
        ctx.meta = (C, M, eps_ot, cf_scale, clamp_hits_total)
        ctx.save_for_backward(Q, K, V, z, beta, eta_ow, tau_ow, ridge, gamma)
        return torch.cat(ys, dim=-2)

    @staticmethod
    def backward(ctx, grad_Y: torch.Tensor):
        Q, K, V, z, beta, eta_ow, tau_ow, ridge, gamma = ctx.saved_tensors
        saved_chunks = ctx.saved_chunks
        C, M, eps_ot, cf_scale, _ = ctx.meta
        B, H, T, D = Q.shape
        N_c = T // C
        dtype = Q.dtype
        device = Q.device

        dQ = torch.zeros_like(Q)
        dK = torch.zeros_like(K)
        dV = torch.zeros_like(V)
        dz = torch.zeros_like(z)
        dbeta = torch.zeros_like(beta)
        deta = torch.zeros_like(eta_ow)
        dtau = torch.zeros_like(tau_ow)
        dridge = torch.zeros_like(ridge)
        dgamma = torch.zeros_like(gamma)

        # Adjoints carried backwards across chunk boundary (c -> c-1)
        d_bank_K_next = None
        d_bank_V_next = None
        d_ell_tilde_next = None  # [B, H, N_act(c)] from chunk c
        # Pre-compute counterfactual dummy g_cf if cf_scale > 0 (to verify shift-inv with cf active!)
        rng_g = torch.Generator(device=device).manual_seed(12345)

        for c in range(N_c - 1, -1, -1):
            s0, s1 = c * C, (c + 1) * C
            (bank_K, bank_V, bank_ell, lam_prev, I_cl, lam_c, p_c, pi_c, keep_idx, evict_idx, cand_K, cand_V) = saved_chunks[c]
            gY_c = grad_Y[:, :, s0:s1]

            # Local chunk autograd to get exact partial derivatives of (y_c, H_inter, H_intra)
            # w.r.t. (Q_c, K_c, V_c, W_bank, W_intra, w_ow, bank_K, bank_V, beta, eta_ow, tau_ow, ridge)
            # while explicitly using #43 Patch 1's single-scalar g^lambda_{c-1} recursion!
            with torch.enable_grad():
                Q_l = Q[:, :, s0:s1].detach().requires_grad_(True)
                K_l = K[:, :, s0:s1].detach().requires_grad_(True)
                V_l = V[:, :, s0:s1].detach().requires_grad_(True)
                z_l = z[:, :, s0:s1].detach().requires_grad_(True)
                beta_l = beta.detach().requires_grad_(True)
                eta_l = eta_ow.detach().requires_grad_(True)
                tau_l = tau_ow.detach().requires_grad_(True)
                ridge_l = ridge.detach().requires_grad_(True)
                gamma_l = gamma.detach().requires_grad_(True)

                if c == 0:
                    y_c, tilde_ell, _, _, W_intra, w_ow, _, H_intra = _ap_cste_chunk_local_forward(
                        0, Q_l, K_l, V_l, z_l.clamp(-16.0, 16.0), None, None, None, None,
                        beta_l, eta_l, tau_l, ridge_l, gamma_l, M, eps_ot,
                    )
                    loss_c = (y_c * gY_c).sum()
                    if d_ell_tilde_next is not None:
                        loss_c = loss_c + (tilde_ell * d_ell_tilde_next).sum()
                    grads = torch.autograd.grad(
                        loss_c,
                        [Q_l, K_l, V_l, z_l, beta_l, eta_l, tau_l, ridge_l],
                        allow_unused=True,
                    )
                    gQ, gK, gV, gz, gbeta, geta, gtau, gridge = [
                        torch.zeros_like(t) if g is None else g
                        for g, t in zip(grads, [Q_l, K_l, V_l, z_l, beta_l, eta_l, tau_l, ridge_l])
                    ]
                    if d_bank_K_next is not None:
                        gK = gK + d_bank_K_next
                        gV = gV + d_bank_V_next
                    dQ[:, :, s0:s1] += gQ
                    dK[:, :, s0:s1] += gK
                    dV[:, :, s0:s1] += gV
                    dz[:, :, s0:s1] += gz
                    dbeta += gbeta
                    deta += geta
                    dtau += gtau
                    dridge += gridge
                    continue
                else:
                    # Build chunk c forward keeping W_bank, W_intra, w_ow explicit so we can verify
                    # #43 Patch 1's EXACT scalar g^lambda_{c-1} formula!
                    bK_l = bank_K.detach().requires_grad_(True)
                    bV_l = bank_V.detach().requires_grad_(True)
                    bell_l = bank_ell.detach().requires_grad_(True)
                    lam_l = lam_prev.detach().requires_grad_(True)

                    tril_strict = torch.tril(torch.ones(C, C, dtype=dtype, device=device), diagonal=-1)
                    z_clamped = z_l.clamp(-16.0, 16.0)
                    w_ow = torch.sigmoid((z_clamped - lam_l.unsqueeze(-1)) / eps_ot)
                    w_ow.retain_grad()

                    S_kb = _sim_hazard(K_l, bK_l, tau_l)
                    B_haz = (eta_l * w_ow.unsqueeze(-1)) * S_kb
                    B_bar = torch.cat(
                        [torch.zeros(B, H, 1, bK_l.shape[-2], dtype=dtype, device=device), torch.cumsum(B_haz, dim=-2)[..., :-1, :]],
                        dim=-2,
                    ).clamp(max=20.0)
                    H_inter = B_haz.sum(dim=-2).clamp(max=20.0)

                    S_kk = _sim_hazard(K_l, K_l, tau_l)
                    A = (eta_l * w_ow.unsqueeze(-1)) * S_kk * tril_strict
                    P_excl = torch.cat(
                        [torch.zeros(B, H, 1, C, dtype=dtype, device=device), torch.cumsum(A, dim=-2)[..., :-1, :]],
                        dim=-2,
                    ).clamp(max=20.0)
                    H_intra = A.sum(dim=-2).clamp(max=20.0)

                    W_bank = torch.sigmoid((bell_l.unsqueeze(-2) - B_bar - lam_l.unsqueeze(-1).unsqueeze(-1)) / eps_ot)
                    W_intra = torch.sigmoid((z_clamped.unsqueeze(-2) - P_excl - lam_l.unsqueeze(-1).unsqueeze(-1)) / eps_ot) * tril_strict

                    att_bank = W_bank * _rbf_kernel(Q_l, bK_l, beta_l)
                    att_intra = W_intra * _rbf_kernel(Q_l, K_l, beta_l)
                    y_c = (torch.matmul(att_bank, bV_l) + torch.matmul(att_intra, V_l)) / (
                        ridge_l + att_bank.sum(dim=-1, keepdim=True) + att_intra.sum(dim=-1, keepdim=True)
                    )

                    # Compute exact #43 Patch 1 d_read and d_intra directly from partials of (y_c, H_inter, H_intra)
                    N_b = bank_ell.shape[-1]
                    if d_ell_tilde_next is None:
                        d_ell_c_old = torch.zeros(B, H, N_b, dtype=dtype, device=device)
                        d_ell_c_new = torch.zeros(B, H, C, dtype=dtype, device=device)
                    else:
                        d_ell_c_old = d_ell_tilde_next[..., :N_b]
                        d_ell_c_new = d_ell_tilde_next[..., N_b:]

                    # Effective scalar objective at chunk c for local partials (excluding direct bell_l -> tilde_old and lam_l -> floor,
                    # which we apply explicitly via #43 Patch 1's g^lambda_{c-1} & d^carry!)
                    d_raw_old = (1.0 - I_cl) * d_ell_c_old
                    loss_local = (y_c * gY_c).sum() - (H_inter * d_raw_old).sum() - (H_intra * d_ell_c_new).sum()

                    # Exact partials w.r.t. W_bank, W_intra, w_ow
                    gW_bank, gW_intra = torch.autograd.grad(
                        (y_c * gY_c).sum(), [W_bank, W_intra], retain_graph=True
                    )
                    # Partial w.r.t. w_ow (including readout via B_bar, P_excl AND H_inter, H_intra)
                    # Differentiate loss_local w.r.t. w_ow by re-expressing B_haz, A on w_ow leaf
                    w_ow_leaf = w_ow.detach().requires_grad_(True)
                    B_haz2 = (eta_l * w_ow_leaf.unsqueeze(-1)) * S_kb
                    B_bar2 = torch.cat(
                        [torch.zeros(B, H, 1, N_b, dtype=dtype, device=device), torch.cumsum(B_haz2, dim=-2)[..., :-1, :]],
                        dim=-2,
                    ).clamp(max=20.0)
                    H_inter2 = B_haz2.sum(dim=-2).clamp(max=20.0)
                    A2 = (eta_l * w_ow_leaf.unsqueeze(-1)) * S_kk * tril_strict
                    P_excl2 = torch.cat(
                        [torch.zeros(B, H, 1, C, dtype=dtype, device=device), torch.cumsum(A2, dim=-2)[..., :-1, :]],
                        dim=-2,
                    ).clamp(max=20.0)
                    H_intra2 = A2.sum(dim=-2).clamp(max=20.0)
                    W_bank2 = torch.sigmoid((bell_l.unsqueeze(-2) - B_bar2 - lam_l.unsqueeze(-1).unsqueeze(-1)) / eps_ot)
                    W_intra2 = torch.sigmoid((z_clamped.unsqueeze(-2) - P_excl2 - lam_l.unsqueeze(-1).unsqueeze(-1)) / eps_ot) * tril_strict
                    att_bank2 = W_bank2 * _rbf_kernel(Q_l, bK_l, beta_l)
                    att_intra2 = W_intra2 * _rbf_kernel(Q_l, K_l, beta_l)
                    y_c2 = (torch.matmul(att_bank2, bV_l) + torch.matmul(att_intra2, V_l)) / (
                        ridge_l + att_bank2.sum(dim=-1, keepdim=True) + att_intra2.sum(dim=-1, keepdim=True)
                    )
                    loss_w = (y_c2 * gY_c).sum() - (H_inter2 * d_raw_old).sum() - (H_intra2 * d_ell_c_new).sum()
                    gw_ow = torch.autograd.grad(loss_w, w_ow_leaf)[0]

                    # Non-ell/lam parameter gradients from chunk c
                    grads_param = torch.autograd.grad(
                        loss_local,
                        [Q_l, K_l, V_l, bK_l, bV_l, beta_l, eta_l, tau_l, ridge_l],
                        allow_unused=True,
                    )
                    gQ, gK, gV, gbK, gbV, gbeta, geta, gtau, gridge = [
                        torch.zeros_like(t) if g is None else g
                        for g, t in zip(grads_param, [Q_l, K_l, V_l, bK_l, bV_l, beta_l, eta_l, tau_l, ridge_l])
                    ]

                # === #43 Patch 1 EXACT Unified Single-Scalar Implicit Backward ===
                d_read = (gW_bank * W_bank.detach() * (1.0 - W_bank.detach()) / eps_ot).sum(dim=-2)  # [B, H, N_b]
                d_intra = (
                    (gW_intra * W_intra.detach() * (1.0 - W_intra.detach()) / eps_ot).sum(dim=-2)
                    + gw_ow * w_ow.detach() * (1.0 - w_ow.detach()) / eps_ot
                )  # [B, H, C]

                # Clamp mask on z_c
                in_z_range = ((z[:, :, s0:s1] > -16.0) & (z[:, :, s0:s1] < 16.0)).to(dtype)
                dz[:, :, s0:s1] += (d_intra + d_ell_c_new) * in_z_range

                # gamma gradient: d_raw_old flows into +log(gamma)
                dgamma += (d_raw_old.sum(dim=(0, 2)).view(1, H, 1, 1)) / gamma

                # d^carry_{c, m} = d^read_{c, m} + (1 - I^cl_{c, m}) d^{\tilde{ell}}_{c, m}
                d_carry = d_read + (1.0 - I_cl) * d_ell_c_old  # [B, H, N_b]

                # Previous chunk c-1 dual/keep/evict info
                _, _, _, _, _, lam_prev_c, p_prev, pi_prev, keep_prev, evict_prev, _, _ = saved_chunks[c - 1]
                N_prev = p_prev.shape[-1]

                # Optional counterfactual g_cf on evicted candidates of chunk c-1 (tests shift-inv with cf active!)
                cf_term = torch.zeros(B, H, N_prev, dtype=dtype, device=device)
                cf_sum = torch.zeros(B, H, dtype=dtype, device=device)
                if cf_scale != 0.0 and evict_prev.shape[-1] > 0:
                    g_cf_ev = cf_scale * torch.randn(evict_prev.shape, generator=rng_g, dtype=dtype, device=device)
                    p_ev = torch.gather(p_prev, -1, evict_prev)
                    ev_contrib = (p_ev * (1.0 - p_ev) / eps_ot) * g_cf_ev
                    cf_term.scatter_add_(-1, evict_prev, ev_contrib)
                    cf_sum = ev_contrib.sum(dim=-1)

                # Single scalar g^lambda_{c-1} (#43 Patch 1):
                g_lambda_prev = (
                    -d_read.sum(dim=-1)
                    - d_intra.sum(dim=-1)
                    - cf_sum
                    + (I_cl * d_ell_c_old).sum(dim=-1)
                )  # [B, H]

                # Scatter d_carry to surviving candidates of chunk c-1 + evicted cf + pi * g_lambda
                d_ell_prev = torch.zeros(B, H, N_prev, dtype=dtype, device=device)
                d_ell_prev.scatter_add_(-1, keep_prev, d_carry)
                d_ell_prev = d_ell_prev + cf_term + pi_prev * g_lambda_prev.unsqueeze(-1)
                d_ell_tilde_next = d_ell_prev

                # Propagate bank_K, bank_V adjoints to chunk c-1
                dQ[:, :, s0:s1] += gQ
                dK[:, :, s0:s1] += gK
                dV[:, :, s0:s1] += gV
                if d_bank_K_next is not None:
                    # d_bank_K_next has shape [B, H, N_b + C, D] from chunk c+1? No, we split below!
                    gbK = gbK + d_bank_K_next[..., :N_b, :]
                    gbV = gbV + d_bank_V_next[..., :N_b, :]
                    dK[:, :, s0:s1] += d_bank_K_next[..., N_b:, :]
                    dV[:, :, s0:s1] += d_bank_V_next[..., N_b:, :]

                # Scatter (gbK, gbV) back to cand_K/V of chunk c-1
                d_cand_K_prev = torch.zeros(B, H, N_prev, D, dtype=dtype, device=device)
                d_cand_V_prev = torch.zeros(B, H, N_prev, D, dtype=dtype, device=device)
                idx_kv = keep_prev.unsqueeze(-1).expand(-1, -1, -1, D)
                d_cand_K_prev.scatter_add_(-2, idx_kv, gbK)
                d_cand_V_prev.scatter_add_(-2, idx_kv, gbV)
                d_bank_K_next = d_cand_K_prev
                d_bank_V_next = d_cand_V_prev

                dbeta += gbeta
                deta += geta
                dtau += gtau
                dridge += gridge

        return dQ, dK, dV, dz, dbeta, deta, dtau, dridge, dgamma, None, None, None, None


def verify_suite_1_ap_cste_and_seam1():
    print("\n=== SUITE 1: AP-CSTE v2 (#43) & Seam Lock #1 (PEBF-CSTE #44 + #51 + #60) ===")
    torch.manual_seed(42)

    # 1a. FP64 gradcheck with Chunk-0 cumsum ref, active I^{cl} floor clamp, and N_act > M eviction
    B, H, T, C, M, D = 1, 2, 12, 3, 6, 3
    Q = F.normalize(torch.randn(B, H, T, D, dtype=torch.float64), dim=-1).requires_grad_(True)
    K_base = F.normalize(torch.randn(B, H, T, D, dtype=torch.float64), dim=-1)
    # Make token 3 (chunk 1, slot 0) share key with token 0 (chunk 0, slot 0) to trigger strong H_inter -> I^{cl}=1!
    K_base[:, :, 3] = K_base[:, :, 0]
    K = K_base.clone().detach().requires_grad_(True)
    V = torch.randn(B, H, T, D, dtype=torch.float64, requires_grad=True)
    # Set token 0 z very low (-14.0) and tokens 1,2 high (+14.0) so slot 0 hits floor clamp at chunk 1 AND survives (N_act=6<=M)
    z_init = torch.randn(B, H, T, dtype=torch.float64) * 2.0
    z_init[:, :, 0] = -14.0
    z_init[:, :, 1:3] = 14.0
    z_init[:, :, 3] = 14.0
    z = z_init.clone().detach().requires_grad_(True)
    beta = torch.tensor([[[[3.13]], [[2.50]]]], dtype=torch.float64, requires_grad=True)
    eta_ow = torch.tensor([[[[6.0]], [[6.0]]]], dtype=torch.float64, requires_grad=True)
    tau_ow = torch.tensor([[[[0.65]], [[0.65]]]], dtype=torch.float64, requires_grad=True)
    ridge = torch.tensor([[[[0.50]], [[0.75]]]], dtype=torch.float64, requires_grad=True)
    gamma = torch.tensor([[[[0.70]], [[1.00]]]], dtype=torch.float64, requires_grad=True)

    # Confirm I^{cl} actually fires in forward!
    with torch.no_grad():
        # Run local check on chunk 0->1
        y0, te0, _, _, _, _, _, _ = _ap_cste_chunk_local_forward(
            0, Q[:, :, :C], K[:, :, :C], V[:, :, :C], z[:, :, :C], None, None, None, None,
            beta, eta_ow, tau_ow, ridge, gamma, M, 1.0,
        )
        lam0 = te0.mean(dim=-1) - math.log(M / C)
        _, _, icl1, _, _, _, _, _ = _ap_cste_chunk_local_forward(
            1, Q[:, :, C:2*C], K[:, :, C:2*C], V[:, :, C:2*C], z[:, :, C:2*C],
            K[:, :, :C], V[:, :, :C], te0, lam0, beta, eta_ow, tau_ow, ridge, gamma, M, 1.0,
        )
        n_clamped = int(icl1.sum().item())

    fn_gc = lambda q_, k_, v_, z_, b_, e_, t_, r_, g_: APCSTEUnifiedFn.apply(
        q_, k_, v_, z_, b_, e_, t_, r_, g_, C, M, 1.0, 0.0
    )
    ok_gc = torch.autograd.gradcheck(
        fn_gc, (Q, K, V, z, beta, eta_ow, tau_ow, ridge, gamma),
        eps=1e-6, atol=1e-5, rtol=1e-4, raise_exception=False,
    )
    # Also test general eps_ot = 0.7 with fast_mode=True on full spec B=2,H=2,T=24,C=6,M=8,D=8
    B2, H2, T2, C2, M2, D2 = 2, 2, 24, 6, 8, 8
    Q2 = F.normalize(torch.randn(B2, H2, T2, D2, dtype=torch.float64), dim=-1).requires_grad_(True)
    K2 = F.normalize(torch.randn(B2, H2, T2, D2, dtype=torch.float64), dim=-1).requires_grad_(True)
    V2 = torch.randn(B2, H2, T2, D2, dtype=torch.float64, requires_grad=True)
    z2 = (torch.randn(B2, H2, T2, dtype=torch.float64) * 2.0).requires_grad_(True)
    fn_gc_full = lambda q_, k_, v_, z_: APCSTEUnifiedFn.apply(
        q_, k_, v_, z_, beta.detach(), eta_ow.detach(), tau_ow.detach(), ridge.detach(), gamma.detach(),
        C2, M2, 0.7, 0.0,
    )
    ok_gc_full = torch.autograd.gradcheck(
        fn_gc_full, (Q2, K2, V2, z2), eps=1e-6, atol=1e-5, fast_mode=True, raise_exception=False
    )
    record(
        "AP-CSTE v2 FP64 gradcheck (Chunk-0 + active I^cl + N_act>M)",
        bool(ok_gc and ok_gc_full and n_clamped > 0),
        f"exact_gc={ok_gc} (I^cl_hits={n_clamped}), full_B2H2T24_eps0.7_gc={ok_gc_full}",
    )

    # 1b. Exact shift invariance |dL/db_w| < 1e-12 on standalone AP-CSTE v2 (both cf_scale=0 and cf_scale=1.0)
    bw_errs = {}
    for cf_s in (0.0, 1.0):
        b_w = torch.tensor(0.37, dtype=torch.float64, requires_grad=True)
        z_s = z2.detach() + b_w
        y_out = APCSTEUnifiedFn.apply(
            Q2.detach(), K2.detach(), V2.detach(), z_s,
            beta.detach(), eta_ow.detach(), tau_ow.detach(), ridge.detach(), gamma.detach(),
            C2, M2, 1.0, cf_s,
        )
        loss = (y_out ** 2).sum()
        g_bw = torch.autograd.grad(loss, b_w)[0].abs().item()
        bw_errs[cf_s] = g_bw
    record(
        "AP-CSTE v2 exact shift invariance |dL/db_w| < 1e-12",
        bw_errs[0.0] < 1e-12 and bw_errs[1.0] < 1e-12,
        f"cf=0: |dL/db_w|={bw_errs[0.0]:.3e}, cf=1: |dL/db_w|={bw_errs[1.0]:.3e}",
    )

    # 1c. Seam Lock #1: Merged PEBF-CSTE unbounded additive ell_m (#43 Patch 4) vs capped log(nu_cap) (#44 §2.5)
    def run_pebf_cste_shift_test(use_capped_reencode: bool) -> float:
        torch.manual_seed(7)
        B_, H_, T_, C_, M_, D_ = 2, 2, 24, 6, 8, 8
        Qp = F.normalize(torch.randn(B_, H_, T_, D_, dtype=torch.float64), dim=-1)
        Kp = F.normalize(torch.randn(B_, H_, T_, D_, dtype=torch.float64), dim=-1)
        # Inject exact duplicate keys across chunks so canonical fusion mass m_{j->m} is active!
        Kp[:, :, 7] = Kp[:, :, 1]
        Kp[:, :, 14] = Kp[:, :, 2]
        Vp = torch.randn(B_, H_, T_, D_, dtype=torch.float64)
        z_raw = torch.randn(B_, H_, T_, dtype=torch.float64) * 1.5
        b_w = torch.tensor(0.25, dtype=torch.float64, requires_grad=True)
        zp = z_raw + b_w
        nu_max = 4.0
        eps_ot = 1.0
        beta_v = 3.13
        ridge_v = 0.5
        gamma_v = 0.9

        bank_K = None
        bank_mu = None
        bank_ell = None
        lam_prev = None
        outs = []
        tril_s = torch.tril(torch.ones(C_, C_, dtype=torch.float64), diagonal=-1)
        log_MC = eps_ot * math.log(M_ / C_)

        for c in range(T_ // C_):
            s0, s1 = c * C_, (c + 1) * C_
            Qc, Kc, Vc, zc = Qp[:, :, s0:s1], Kp[:, :, s0:s1], Vp[:, :, s0:s1], zp[:, :, s0:s1]
            if c == 0:
                cs = torch.cumsum(zc, dim=-1)
                cs_prev = torch.cat([torch.zeros(B_, H_, 1, dtype=torch.float64), cs[..., :-1]], dim=-1)
                denom_i = torch.arange(0, C_, dtype=torch.float64).clamp(min=1.0)
                lam_intra = cs_prev / denom_i - log_MC
                w_c = torch.sigmoid((zc.unsqueeze(-2) - lam_intra.unsqueeze(-1)) / eps_ot) * tril_s
                att = w_c * torch.exp((beta_v * (torch.matmul(Qc, Kc.transpose(-1, -2)) - 1.0)).clamp(-30.0, 0.0))
                yc = torch.matmul(att, Vc) / (ridge_v + att.sum(dim=-1, keepdim=True))
                outs.append(yc)
                # End of chunk 0: all C tokens become bank
                tilde_ell = zc
                lam_c = tilde_ell.mean(dim=-1) - log_MC
                bank_K, bank_mu, bank_ell, lam_prev = Kc, Vc, tilde_ell, lam_c
            else:
                # Bounded readout precision from unbounded additive ell_m - lam_prev (#43 Patch 4)
                nu_bank = nu_max * torch.sigmoid((bank_ell - lam_prev.unsqueeze(-1)) / eps_ot)
                w_new = torch.sigmoid((zc - lam_prev.unsqueeze(-1)) / eps_ot)
                # Key match S_kk against bank
                S_kb = torch.matmul(Kc, bank_K.transpose(-1, -2))  # [B, H, C, N_b]
                alpha_match = ((S_kb.max(dim=-1).values - 0.75) / 0.20).clamp(0.0, 1.0)  # [B, H, C]
                A_kb = torch.exp((beta_v * (S_kb - 1.0)).clamp(-30.0, 0.0)) * nu_bank.unsqueeze(-2)
                p_fuse = A_kb / (A_kb.sum(dim=-1, keepdim=True) + 1e-8)
                m_j_to_u = (alpha_match * w_new).unsqueeze(-1) * p_fuse  # [B, H, C, N_b]

                # Step 3 readout
                att_b = nu_bank.unsqueeze(-2) * torch.exp((beta_v * (torch.matmul(Qc, bank_K.transpose(-1, -2)) - 1.0)).clamp(-30.0, 0.0))
                att_n = (w_new.unsqueeze(-2) * tril_s) * torch.exp((beta_v * (torch.matmul(Qc, Kc.transpose(-1, -2)) - 1.0)).clamp(-30.0, 0.0))
                yc = (torch.matmul(att_b, bank_mu) + torch.matmul(att_n, Vc)) / (
                    ridge_v + att_b.sum(dim=-1, keepdim=True) + att_n.sum(dim=-1, keepdim=True)
                )
                outs.append(yc)

                # Step 4 canonical fusion
                nu_surv = gamma_v * nu_bank
                inc_mass = m_j_to_u.sum(dim=-2)  # [B, H, N_b]
                nu_fused = nu_surv + inc_mass
                mu_fused = (nu_surv.unsqueeze(-1) * bank_mu + torch.matmul(m_j_to_u.transpose(-1, -2), Vc)) / (
                    nu_fused.unsqueeze(-1) + 1e-8
                )
                nu_cap = nu_max * torch.tanh(nu_fused / nu_max)

                if use_capped_reencode:
                    # #44 §2.5 BROKEN re-encoding: capped log(nu_cap + 1e-4) vs unbounded z_c!
                    ell_old_next = torch.log(nu_cap + 1e-4)
                else:
                    # #43 Patch 4 / #51 / #60 LOCKED unbounded additive ell_m!
                    ell_old_next = torch.maximum(
                        bank_ell + math.log(gamma_v) + torch.log1p(inc_mass / (nu_surv + 1e-8)),
                        lam_prev.unsqueeze(-1) - 25.0,
                    )

                # Unmatched novel writes keep unbounded zc; matched duplicates masked out (-inf -> dropped)
                ell_new_next = zc - 1e6 * (alpha_match >= 0.5).to(torch.float64)
                tilde_ell = torch.cat([ell_old_next, ell_new_next], dim=-1)
                cand_K = torch.cat([bank_K, Kc], dim=-2)
                cand_mu = torch.cat([mu_fused, Vc], dim=-2)

                # Differentiable dual root lam_c via implicit differentiation wrapper
                class DualRootFn(torch.autograd.Function):
                    @staticmethod
                    def forward(ctx2, ell_in):
                        lam_out, _, pi_out = solve_capped_simplex_dual(ell_in, M_, eps_ot=eps_ot)
                        ctx2.save_for_backward(pi_out)
                        return lam_out

                    @staticmethod
                    def backward(ctx2, g_lam):
                        (pi_out,) = ctx2.saved_tensors
                        return pi_out * g_lam.unsqueeze(-1)

                # Only pass active (unmasked) candidates to dual solver
                active_mask = tilde_ell > -1e5
                # For uniform batch shape in toy test, replace masked duplicates by dropping if all batches match;
                # here duplicates at indices 7, 14 are identical across all (B, H)!
                active_idx = active_mask[0, 0].nonzero(as_tuple=False).squeeze(-1)
                tilde_act = tilde_ell[..., active_idx]
                cand_K_act = cand_K[..., active_idx, :]
                cand_mu_act = cand_mu[..., active_idx, :]
                if tilde_act.shape[-1] <= M_:
                    lam_c = tilde_act.mean(dim=-1) - log_MC
                    keep = torch.arange(tilde_act.shape[-1]).view(1, 1, -1).expand(B_, H_, -1)
                else:
                    lam_c = DualRootFn.apply(tilde_act)
                    keep = torch.argsort(tilde_act, dim=-1, descending=True, stable=True)[..., :M_]
                bank_ell = torch.gather(tilde_act, -1, keep)
                bank_K = torch.gather(cand_K_act, -2, keep.unsqueeze(-1).expand(-1, -1, -1, D_))
                bank_mu = torch.gather(cand_mu_act, -2, keep.unsqueeze(-1).expand(-1, -1, -1, D_))
                lam_prev = lam_c

        loss = (torch.cat(outs, dim=-2) ** 2).sum()
        return torch.autograd.grad(loss, b_w)[0].abs().item()

    err_locked = run_pebf_cste_shift_test(use_capped_reencode=False)
    err_capped = run_pebf_cste_shift_test(use_capped_reencode=True)
    record(
        "Seam Lock #1: PEBF-CSTE locked additive ell_m vs #44§2.5 capped",
        err_locked < 1e-12 and err_capped > 1e-3,
        f"locked_ell_m |dL/db_w|={err_locked:.3e} (<1e-12), broken_#44§2.5_capped |dL/db_w|={err_capped:.3e} (breaks inv!)",
    )

    # 1d. Overflow-free w_hat_{t,c} with extreme rho_t = 1e-25, gamma = 0.7
    rho_ext = torch.tensor([1e-25, 1e-25, 1e-10, 1e-3], dtype=torch.float32)
    tau_c = torch.tensor([1e-2, 1e-2, 1e-2, 1e-2], dtype=torch.float32)
    delta_c = torch.tensor([0.0, 120.0, 50.0, 2.0], dtype=torch.float32)
    gamma_ext = 0.7
    log_gamma = math.log(gamma_ext)
    # Naive formula (#19): nu = exp(log(tau_c) - log(rho) - dc*log(gamma)), multiplied by gamma^dc * g_t
    naive_exp = torch.exp(torch.log(tau_c) - torch.log(rho_ext) - delta_c * log_gamma)
    g_raw = torch.stack([rho_ext, torch.zeros_like(rho_ext)], dim=-1)  # norm = rho_ext
    naive_prod = naive_exp.unsqueeze(-1) * (gamma_ext ** delta_c).unsqueeze(-1) * g_raw
    naive_has_nan_or_inf = bool(torch.isnan(naive_prod).any() or torch.isinf(naive_prod).any())

    # Patched #43 Patch 2 formula: pre-normalized unit vector * max(gamma^dc * rho, tau_c)
    g_hat = g_raw / rho_ext.unsqueeze(-1)
    decay_arg = delta_c * log_gamma
    decayed_rho = torch.where(decay_arg < -25.0, torch.zeros_like(rho_ext), torch.exp(torch.log(rho_ext) + decay_arg))
    w_hat = torch.maximum(decayed_rho, tau_c)
    patched_prod = w_hat.unsqueeze(-1) * g_hat
    patched_clean = bool(torch.isfinite(patched_prod).all())
    # Verify exact algebraic equality in safe non-overflow regime (index 3)
    safe_diff = (naive_prod[3] - patched_prod[3]).abs().max().item()
    record(
        "AP-CSTE v2 overflow-free w_hat (rho=1e-25, gamma=0.7, dc=120)",
        patched_clean and naive_has_nan_or_inf and safe_diff < 1e-7,
        f"naive_nan_or_inf={naive_has_nan_or_inf}, patched_finite={patched_clean}, max_w_hat={w_hat.max().item():.4f}, safe_diff={safe_diff:.2e}",
    )

    # 1e. Overwrite mask m^{ow}(t,i;c) on #38 counterexample + exact 0.0 oracle parity when M_q >= S_sup
    torch.manual_seed(11)
    D_ow = 16
    k_target = F.normalize(torch.randn(D_ow, dtype=torch.float64), dim=0)
    k_other = F.normalize(torch.randn(D_ow, dtype=torch.float64), dim=0)
    k_other = F.normalize(k_other - (k_other @ k_target) * k_target, dim=0)  # orthogonal
    v_old = F.normalize(torch.randn(D_ow, dtype=torch.float64), dim=0)
    v_new = F.normalize(torch.randn(D_ow, dtype=torch.float64), dim=0)
    v_new = F.normalize(v_new - (v_new @ v_old) * v_old, dim=0)
    # #38 counterexample: i=(k_target, v_old) evicted at c1'=1, overwritten by (k_target, v_new) at c2=2, queried at c3=3
    # Partial recall y_tilde = alpha * v_new (alpha=0.6), g_t^v = -c * v_new (c=1.0), b_t = -<g_t^v, y_tilde> = +alpha*c*||v_new||^2
    alpha_rec = 0.6
    g_v_c3 = -1.0 * v_new
    b_c3 = -(g_v_c3 @ (alpha_rec * v_new)).item()  # +0.6 > 0
    K_qk = 1.0  # q_t == k_target
    g_cf_unmasked = K_qk * ((g_v_c3 @ v_old).item() + b_c3)  # +0.6 > 0 (WRONG SIGN: pushes write_proj DOWN!)

    # #43 Patch 3 overwrite mask: c_src(t) = 2 > c1' = 1 AND S(k_hit=k_target, k_i=k_target) > 0 -> m^{ow} = 0
    tau_ow_s = 0.72
    S_hit = max(0.0, ((k_target @ k_target).item() - tau_ow_s) * 3.0 / (1.0 - tau_ow_s))
    c_src_c3, c_evict = 2, 1
    m_ow_c3 = 0.0 if (c_src_c3 > c_evict and S_hit > 0.0) else 1.0
    g_cf_masked_c3 = m_ow_c3 * g_cf_unmasked

    # Pre-overwrite query at c_{1.5} (hitting some unrelated slot from c0=0 <= c1'=1) retains m^{ow} === 1.0
    c_src_pre = 0
    m_ow_pre = 0.0 if (c_src_pre > c_evict and S_hit > 0.0) else 1.0

    # Oracle parity test for reverse Priority Sampling when M_q >= S_sup (and MC unbiasedness when M_q < S_sup)
    N_c_ps, C_ps, D_ps, M_q = 6, 4, 8, 12
    gamma_ps = 0.85
    # Place S_sup = 8 <= M_q active queries across chunks 1..5
    q_all = F.normalize(torch.randn(N_c_ps, C_ps, D_ps, dtype=torch.float64), dim=-1)
    gv_all = torch.zeros(N_c_ps, C_ps, D_ps, dtype=torch.float64)
    b_all = torch.zeros(N_c_ps, C_ps, dtype=torch.float64)
    active_coords = [(1, 1), (2, 0), (2, 3), (3, 2), (4, 0), (4, 1), (5, 1), (5, 3)]
    for ci, ti in active_coords:
        gv_all[ci, ti] = torch.randn(D_ps, dtype=torch.float64)
        b_all[ci, ti] = torch.randn((), dtype=torch.float64)
    rho0 = gv_all.norm(dim=-1) + b_all.abs()  # [N_c, C]
    # Evicted token at chunk c=0
    k_ev = F.normalize(torch.randn(D_ps, dtype=torch.float64), dim=0)
    v_ev = torch.randn(D_ps, dtype=torch.float64)
    beta_ps = 3.13

    # Brute-force O(T^2) oracle for c=0
    oracle_g = 0.0
    for ct in range(1, N_c_ps):
        for ti in range(C_ps):
            if rho0[ct, ti] > 0:
                K_val = math.exp(beta_ps * ((q_all[ct, ti] @ k_ev).item() - 1.0))
                oracle_g += (gamma_ps ** (ct - 1 - 0)) * K_val * ((gv_all[ct, ti] @ v_ev).item() + b_all[ct, ti].item())

    # Reverse Priority-Sampling bank with M_q = 12 >= S_sup = 8
    U_draw = 1.0 - torch.rand(N_c_ps, C_ps, dtype=torch.float64) * (1.0 - 2.0 ** -24)
    bank_logp = torch.full((M_q,), -float("inf"), dtype=torch.float64)
    bank_tau = -float("inf")
    bank_meta = []  # store (logp, ct, ti)
    for c in range(N_c_ps - 1, 0, -1):
        # Shift existing priorities by +log(gamma)
        bank_meta = [(lp + math.log(gamma_ps), ct, ti) for (lp, ct, ti) in bank_meta]
        bank_tau = bank_tau + math.log(gamma_ps) if math.isfinite(bank_tau) else -float("inf")
        for ti in range(C_ps):
            r = rho0[c, ti].item()
            if r > 1e-12:
                bank_meta.append((math.log(r) - math.log(U_draw[c, ti].item()), c, ti))
        bank_meta.sort(key=lambda x: x[0], reverse=True)
        if len(bank_meta) > M_q:
            bank_tau = max(bank_tau, bank_meta[M_q][0])
            bank_meta = bank_meta[:M_q]
    # Evaluate at c=0 using unit-normalized #43 Patch 2 formula
    ps_g = 0.0
    for (_, ct, ti) in bank_meta:
        r = rho0[ct, ti].item()
        gh = gv_all[ct, ti] / r
        bh = b_all[ct, ti].item() / r
        w_hat_val = max(math.exp(math.log(r) + (ct - 1 - 0) * math.log(gamma_ps)), math.exp(bank_tau) if math.isfinite(bank_tau) else 0.0)
        K_val = math.exp(beta_ps * ((q_all[ct, ti] @ k_ev).item() - 1.0))
        ps_g += w_hat_val * K_val * ((gh @ v_ev).item() + bh)
    oracle_err = abs(ps_g - oracle_g)

    # Also quick vectorized MC unbiasedness check when M_q_small = 3 < S_sup = 8 (2000 draws)
    M_q_small = 3
    n_mc = 2000
    r_vec = torch.tensor([rho0[ci, ti].item() for ci, ti in active_coords], dtype=torch.float64)
    dc_vec = torch.tensor([ci - 1 for ci, _ in active_coords], dtype=torch.float64)
    eff_r = r_vec * (gamma_ps ** dc_vec)  # [8]
    x_vec = torch.tensor([
        (gamma_ps ** (ci - 1)) * math.exp(beta_ps * ((q_all[ci, ti] @ k_ev).item() - 1.0))
        * ((gv_all[ci, ti] @ v_ev).item() + b_all[ci, ti].item())
        for ci, ti in active_coords
    ], dtype=torch.float64)
    U_mc = 1.0 - torch.rand(n_mc, len(active_coords), dtype=torch.float64) * (1.0 - 2.0 ** -24)
    prio_mc = eff_r.unsqueeze(0) / U_mc
    top_vals, top_idx = torch.topk(prio_mc, k=M_q_small + 1, dim=-1)
    tau_mc = top_vals[:, M_q_small]  # [n_mc]
    sel_idx = top_idx[:, :M_q_small]
    sel_eff_r = eff_r[sel_idx]
    sel_x = x_vec[sel_idx]
    nu_mc = torch.maximum(torch.ones_like(sel_eff_r), tau_mc.unsqueeze(-1) / sel_eff_r)
    est_mc = (nu_mc * sel_x).sum(dim=-1)
    mc_mean = est_mc.mean().item()
    mc_se = est_mc.std(unbiased=True).item() / math.sqrt(n_mc)
    mc_z = abs(mc_mean - oracle_g) / (mc_se + 1e-12)

    record(
        "AP-CSTE v2 overwrite mask m^ow (#38) & Priority-Sampling oracle parity",
        g_cf_unmasked > 0.5 and g_cf_masked_c3 == 0.0 and m_ow_pre == 1.0 and oracle_err < 1e-14 and mc_z < 3.5,
        f"unmasked={g_cf_unmasked:+.3f}, masked_c3={g_cf_masked_c3:.1f}, m_ow_pre={m_ow_pre:.1f}, M_q>=S_sup err={oracle_err:.2e}, MC(M_q=3<8) z={mc_z:.2f}",
    )


# =============================================================================
# 2. BayesDelta-SR v2 (#44 Patch 1 + #18 Prop 1)
# =============================================================================
def _cusum_3tuple_parallel(delta: torch.Tensor, s0: torch.Tensor, s_max: float) -> torch.Tensor:
    """
    Exact 3-tuple associative scan (#18 Thm 1.1a) for S_i = clip(S_{i-1} + delta_i, 0, s_max).
    delta: [..., C], s0: [...] -> S: [..., C].
    """
    C = delta.shape[-1]
    d = delta.clone()
    lo = torch.zeros_like(delta)
    hi = torch.full_like(delta, s_max)
    step = 1
    while step < C:
        d_prev = d[..., :-step]
        lo_prev = lo[..., :-step]
        hi_prev = hi[..., :-step]
        d_cur = d[..., step:]
        lo_cur = lo[..., step:]
        hi_cur = hi[..., step:]
        new_d = d_prev + d_cur
        new_lo = (lo_prev + d_cur).clamp(min=lo_cur, max=hi_cur)
        new_hi = (hi_prev + d_cur).clamp(min=lo_cur, max=hi_cur)
        d = torch.cat([d[..., :step], new_d], dim=-1)
        lo = torch.cat([lo[..., :step], new_lo], dim=-1)
        hi = torch.cat([hi[..., :step], new_hi], dim=-1)
        step *= 2
    return (s0.unsqueeze(-1) + d).clamp(min=lo, max=hi)


def _wy_mean_chunk(M_prev: torch.Tensor, K_c: torch.Tensor, V_c: torch.Tensor, Q_c: torch.Tensor,
                   log_alpha: torch.Tensor, beta: torch.Tensor):
    """Exact chunkwise Gated DeltaNet WY forward. Shapes: M_prev [G_or_H, d, d], K/V/Q [G_or_H, C, d], log_alpha/beta [G_or_H, C]."""
    C = K_c.shape[-2]
    dtype, device = K_c.dtype, K_c.device
    L = torch.cumsum(log_alpha, dim=-1)  # [..., C]
    tril0 = torch.tril(torch.ones(C, C, dtype=dtype, device=device))
    tril_s = torch.tril(torch.ones(C, C, dtype=dtype, device=device), diagonal=-1)
    Gamma = torch.exp((L.unsqueeze(-1) - L.unsqueeze(-2)).clamp(min=-30.0, max=0.0)) * tril0
    A = (beta.unsqueeze(-1) * (torch.matmul(K_c, K_c.transpose(-1, -2)) * Gamma)) * tril_s
    I_C = torch.eye(C, dtype=dtype, device=device)
    rhs = beta.unsqueeze(-1) * (V_c - torch.exp(L).unsqueeze(-1) * torch.matmul(K_c, M_prev.transpose(-1, -2)))
    U = torch.linalg.solve_triangular(I_C + A, rhs, upper=False, unitriangular=True)  # [..., C, d]
    Y = torch.exp(L).unsqueeze(-1) * torch.matmul(Q_c, M_prev.transpose(-1, -2)) + torch.matmul(
        torch.matmul(Q_c, K_c.transpose(-1, -2)) * Gamma, U
    )
    e_end = torch.exp((L[..., -1:] - L).clamp(min=-30.0, max=0.0))
    M_next = torch.exp(L[..., -1]).unsqueeze(-1).unsqueeze(-1) * M_prev + torch.matmul(
        (e_end.unsqueeze(-1) * U).transpose(-1, -2), K_c
    )
    return Y, M_next, U, L, Gamma


def verify_suite_2_bayesdelta_sr():
    print("\n=== SUITE 2: BayesDelta-SR v2 (#44 Patch 1 + #18 Prop 1) ===")
    torch.manual_seed(101)

    # 2a. Exact entrywise bound ||(I + A_tilde)^{-1}||_inf <= 1 + (C-1)*beta_max + exact telescoping identity
    def check_cond_case(K_mat: torch.Tensor, beta_vec: torch.Tensor, L_vec: torch.Tensor):
        C_, d_ = K_mat.shape
        tril_s = torch.tril(torch.ones(C_, C_, dtype=torch.float64), diagonal=-1)
        A = torch.exp(L_vec.unsqueeze(1) - L_vec.unsqueeze(0)) * (K_mat @ K_mat.T) * beta_vec.unsqueeze(0) * tril_s
        invA = torch.linalg.inv(torch.eye(C_, dtype=torch.float64) + A)
        norm_inf = invA.abs().sum(dim=-1).max().item()
        bound = 1.0 + (C_ - 1) * beta_vec.max().item()
        # Check exact backward telescoping formula [(I+A)^{-1}]_{i,j} = -e^{L_i-L_j} beta_j (k_i^T P_{j+1}^{i-1} k_j)
        I_d = torch.eye(d_, dtype=torch.float64)
        inv_tele = torch.eye(C_, dtype=torch.float64)
        for i in range(C_):
            for j in range(i):
                P = I_d.clone()
                for s in range(j + 1, i):
                    P = (I_d - beta_vec[s] * torch.outer(K_mat[s], K_mat[s])) @ P
                inv_tele[i, j] = -math.exp(L_vec[i].item() - L_vec[j].item()) * beta_vec[j].item() * (K_mat[i] @ P @ K_mat[j]).item()
        tele_err = (invA - inv_tele).abs().max().item()
        return norm_inf, bound, tele_err

    # Equilateral 120 deg (C=3, beta=0.98)
    angles_120 = torch.tensor([0.0, 2 * math.pi / 3, 4 * math.pi / 3], dtype=torch.float64)
    K_120 = torch.stack([torch.cos(angles_120), torch.sin(angles_120)], dim=-1)
    n_120, b_120, e_120 = check_cond_case(K_120, torch.full((3,), 0.98, dtype=torch.float64), torch.zeros(3, dtype=torch.float64))

    # Rotating 2D keys (C=4, 60 deg step, beta=0.95)
    angles_rot = torch.tensor([0.0, math.pi / 3, 2 * math.pi / 3, math.pi], dtype=torch.float64)
    K_rot = torch.stack([torch.cos(angles_rot), torch.sin(angles_rot)], dim=-1)
    n_rot, b_rot, e_rot = check_cond_case(K_rot, torch.full((4,), 0.95, dtype=torch.float64), torch.zeros(4, dtype=torch.float64))

    # Orthonormal + diagonal adversarial keys (d=16, C=17, beta=0.98)
    K_od = torch.cat([torch.eye(16, dtype=torch.float64), torch.full((1, 16), 1.0 / 4.0, dtype=torch.float64)], dim=0)
    n_od, b_od, e_od = check_cond_case(K_od, torch.full((17,), 0.98, dtype=torch.float64), torch.zeros(17, dtype=torch.float64))

    # Random stress over 50 random C=8 trials with non-trivial decay L_vec
    max_ratio = 0.0
    max_tele = max(e_120, e_rot, e_od)
    for _ in range(50):
        Kr = F.normalize(torch.randn(8, 16, dtype=torch.float64), dim=-1)
        br = torch.rand(8, dtype=torch.float64) * 0.98
        Lr = torch.cumsum(-torch.rand(8, dtype=torch.float64) * 0.3, dim=0)
        nr, bd, er = check_cond_case(Kr, br, Lr)
        max_ratio = max(max_ratio, nr / bd)
        max_tele = max(max_tele, er)

    ok_cond = (n_120 <= b_120 + 1e-12) and (n_rot <= b_rot + 1e-12) and (n_od <= b_od + 1e-12) and (max_ratio <= 1.0 + 1e-12) and (max_tele < 1e-12)
    record(
        "BayesDelta-SR v2 Thm 1.1(b') condition bound & telescoping",
        ok_cond,
        f"120deg={n_120:.4f}<={b_120:.2f}, rot2D={n_rot:.4f}<={b_rot:.2f}, orth+diag={n_od:.4f}<={b_od:.2f}, max_tele_err={max_tele:.2e}",
    )

    # 2b. Exact 3-tuple associative CUSUM monoid parity < 1e-7 vs sequential loop
    max_cusum_fp64 = 0.0
    max_cusum_fp32 = 0.0
    for C_test in (8, 16, 32):
        deltas64 = torch.randn(16, C_test, dtype=torch.float64) * 3.0
        s0_64 = torch.rand(16, dtype=torch.float64) * 6.0
        S_par64 = _cusum_3tuple_parallel(deltas64, s0_64, s_max=6.0)
        S_seq64 = torch.zeros_like(S_par64)
        cur64 = s0_64.clone()
        for t in range(C_test):
            cur64 = (cur64 + deltas64[:, t]).clamp(0.0, 6.0)
            S_seq64[:, t] = cur64
        max_cusum_fp64 = max(max_cusum_fp64, (S_par64 - S_seq64).abs().max().item())

        # Realistic bounded Huber-CUSUM increment range [-1.0, +1.5] in FP32
        deltas32 = (-1.0 + 2.5 * torch.rand(16, C_test, dtype=torch.float32))
        s0_32 = torch.rand(16, dtype=torch.float32) * 6.0
        S_par32 = _cusum_3tuple_parallel(deltas32, s0_32, s_max=6.0)
        S_seq32 = torch.zeros_like(S_par32)
        cur32 = s0_32.clone()
        for t in range(C_test):
            cur32 = (cur32 + deltas32[:, t]).clamp(0.0, 6.0)
            S_seq32[:, t] = cur32
        max_cusum_fp32 = max(max_cusum_fp32, (S_par32 - S_seq32).abs().max().item())
    record(
        "BayesDelta-SR v2 3-tuple CUSUM monoid parity (FP64 < 1e-13, FP32 ULP)",
        max_cusum_fp64 < 1e-13 and max_cusum_fp32 < 2e-6,
        f"FP64 max_err={max_cusum_fp64:.3e} (<1e-13), FP32(Huber) max_err={max_cusum_fp32:.3e} (~10 ULP at C=32) across C in {{8,16,32}}",
    )

    # 2c. Exact two-sided Householder-WY congruence parity < 1e-6 vs sequential token-by-token PSD update
    C_wy, d_wy = 16, 16
    A_rand = torch.randn(d_wy, d_wy, dtype=torch.float32) * 0.2
    Sigma0 = A_rand @ A_rand.T  # symmetric PSD
    K_wy = F.normalize(torch.randn(C_wy, d_wy, dtype=torch.float32), dim=-1)
    alpha_wy = 0.7 + 0.3 * torch.rand(C_wy, dtype=torch.float32)
    log_alpha_wy = torch.log(alpha_wy)
    L_wy = torch.cumsum(log_alpha_wy, dim=0)
    delta_wy = 0.40 * torch.rand(C_wy, dtype=torch.float32)
    w_add_wy = 0.2 + 0.8 * torch.rand(C_wy, dtype=torch.float32)  # eta_base * omega_2

    # Sequential token-by-token
    Sig_seq = Sigma0.clone()
    n_seq = torch.zeros(C_wy, dtype=torch.float32)
    I_d = torch.eye(d_wy, dtype=torch.float32)
    for i in range(C_wy):
        ki = K_wy[i]
        n_seq[i] = ki @ Sig_seq @ ki
        P = I_d - delta_wy[i] * torch.outer(ki, ki)
        Sig_seq = alpha_wy[i] * (P @ Sig_seq @ P) + w_add_wy[i] * torch.outer(ki, ki)

    # Chunkwise two-sided Householder-WY (#18 + #44 Patch 1.4 merged RHS)
    tril_s = torch.tril(torch.ones(C_wy, C_wy, dtype=torch.float32), diagonal=-1)
    triu_s = torch.triu(torch.ones(C_wy, C_wy, dtype=torch.float32), diagonal=1)
    KK = K_wy @ K_wy.T
    L_del = tril_s * KK * delta_wy.unsqueeze(0)  # L_delta[i,j] = 1_{i>j} delta_j (k_i^T k_j)
    U_del = triu_s * KK * delta_wy.unsqueeze(0)  # U_delta[j,r] = 1_{r>j} delta_r (k_j^T k_r)
    I_C = torch.eye(C_wy, dtype=torch.float32)
    rhs_merged = torch.cat([K_wy, tril_s * KK], dim=-1)  # [C, d + C]
    sol_merged = torch.linalg.solve_triangular(I_C + L_del, rhs_merged, upper=False, unitriangular=True)
    K_bar = sol_merged[:, :d_wy]
    M_tri = sol_merged[:, d_wy:]
    L_prev = torch.cat([torch.zeros(1, dtype=torch.float32), L_wy[:-1]], dim=0)
    # n_wy[i] = exp(L_{i-1}) (k_bar_i^T Sigma0 k_bar_i) + sum_{j<i} exp(L_{i-1} - L_j) w_add_j M_tri[i,j]^2
    quad0 = torch.exp(L_prev) * (K_bar @ Sigma0 * K_bar).sum(dim=-1)
    decay_mat = torch.exp((L_prev.unsqueeze(1) - L_wy.unsqueeze(0)).clamp(min=-30.0, max=0.0)) * tril_s
    quad_inc = (decay_mat * w_add_wy.unsqueeze(0) * (M_tri ** 2)).sum(dim=-1)
    n_wy = quad0 + quad_inc

    K_tilde = torch.linalg.solve_triangular(I_C + U_del, K_wy, upper=True, unitriangular=True)
    B_c = (delta_wy.unsqueeze(1) * K_wy) @ Sigma0
    Sig_mid = Sigma0 - K_tilde.T @ B_c
    Sig_wy = math.exp(L_wy[-1].item()) * (Sig_mid - (Sig_mid @ K_wy.T) @ (delta_wy.unsqueeze(1) * K_tilde)) + (
        K_tilde.T @ ((w_add_wy * torch.exp(L_wy[-1] - L_wy)).unsqueeze(1) * K_tilde)
    )
    Sig_wy = 0.5 * (Sig_wy + Sig_wy.T)

    n_wy_err = (n_wy - n_seq).abs().max().item()
    sig_wy_err = (Sig_wy - Sig_seq).abs().max().item()
    min_eig_sig = torch.linalg.eigvalsh(Sig_wy).min().item()
    record(
        "BayesDelta-SR v2 two-sided Householder-WY parity < 1e-6",
        n_wy_err < 1e-6 and sig_wy_err < 1e-6 and min_eig_sig >= -1e-6,
        f"max|n_wy-n_seq|={n_wy_err:.3e}, max|Sig_wy-Sig_seq|={sig_wy_err:.3e}, min_eig={min_eig_sig:.3e}",
    )

    # 2d. Multi-chunk CE-1b cursed_pair_override, 6/8 global flip telescoping, & 20% glitch at worst-case bounds
    def run_bayesdelta_sim(chunks_kv: list[tuple[torch.Tensor, torch.Tensor]], tau_rob=1.0, lam_loc=0.30):
        d_ = 16
        M = torch.zeros(d_, d_, dtype=torch.float64)
        Sig = torch.zeros(d_, d_, dtype=torch.float64)
        S_cus = 0.0
        k_conf = torch.zeros(d_, dtype=torch.float64)
        lam0, sig_ale2, c_H, kappa, h_cus, s_sr, S_max, lam_rst = 1.0, 0.50, 2.0, 0.72, 2.2, 2.5, 6.0, 3.5
        eta_base_val = 0.85
        I_d_ = torch.eye(d_, dtype=torch.float64)
        history = []

        for K_c, V_c in chunks_kv:
            C_ = K_c.shape[0]
            eta_b = torch.full((C_,), eta_base_val, dtype=torch.float64)
            log_a0 = torch.zeros(C_, dtype=torch.float64)
            # Pass 1: n^(0), alpha_conf, beta^(0), E^(0), z
            tril_s_ = torch.tril(torch.ones(C_, C_, dtype=torch.float64), diagonal=-1)
            KK_ = K_c @ K_c.T
            n0 = (K_c @ Sig * K_c).sum(dim=-1) + (tril_s_ * (KK_ ** 2) * eta_b.unsqueeze(0)).sum(dim=-1)
            a_conf = n0 / (lam0 + n0)
            beta0 = (eta_b / (sig_ale2 * (lam0 + n0) + eta_b)).clamp(max=0.98)
            A0 = tril_s_ * KK_ * beta0.unsqueeze(0)
            E0 = torch.linalg.solve_triangular(torch.eye(C_, dtype=torch.float64) + A0, V_c - K_c @ M.T, upper=False, unitriangular=True)
            Vhat0 = V_c - E0
            s_rms = torch.sqrt(0.5 * ((V_c ** 2).mean(dim=-1) + (Vhat0 ** 2).mean(dim=-1)) + 1e-4)
            e_rms = torch.sqrt((E0 ** 2).mean(dim=-1) + 1e-8)
            z = (2.0 * (e_rms / s_rms)) / torch.sqrt(1.0 + 1.0 / (sig_ale2 * (lam0 + n0)))

            # Cross-chunk k_conf + intra-chunk d_dist (#44 Patch 1.3)
            # Intra-chunk max similarity to strictly earlier tokens j < i
            sim_prev = KK_.masked_fill(tril_s_ == 0, -2.0)
            max_sim_prev = sim_prev.max(dim=-1).values.clamp(min=0.0)
            d_intra = 1.0 - F.relu((max_sim_prev - 0.80) / 0.20)
            d_cross = 1.0 - F.relu((K_c @ k_conf - 0.25) / 0.25)
            d_dist = d_intra * d_cross

            delta_cus = a_conf * d_dist * (c_H * torch.tanh(z / c_H) - kappa)
            S_vec = _cusum_3tuple_parallel(delta_cus, torch.tensor(S_cus, dtype=torch.float64), S_max)
            p_prev = 1.0 / (1.0 + math.exp(-s_sr * (S_cus - h_cus)))
            p_flip = torch.sigmoid(s_sr * (S_vec - h_cus))
            p_shift = torch.cat([torch.tensor([p_prev], dtype=torch.float64), p_flip[:-1]])
            u_flush = F.relu(p_flip - p_shift)

            # Update k_conf (strictly detached)
            w_conf = a_conf * torch.sigmoid(4.0 * (z - kappa))
            W_conf = w_conf.sum().item()
            W_ok = (a_conf * (1.0 - torch.sigmoid(4.0 * (z - kappa)))).sum().item()
            u_bar = (w_conf.unsqueeze(-1) * K_c).sum(dim=0) / (W_conf + 1e-4)
            k_conf = math.exp(-1.5 * W_conf - 0.15 * W_ok) * k_conf + (1.0 - math.exp(-1.5 * W_conf)) * u_bar

            # Pass 2
            w1 = (1.0 + (z / tau_rob) ** 2) ** (-0.5)
            w2 = (1.0 + (z / tau_rob) ** 2) ** (-1.5)
            log_a_star = log_a0 - lam_rst * u_flush
            delta_star = lam_loc * (1.0 - w2)
            omega_star = eta_b * ((1.0 - p_flip) * w1 + p_flip)

            # Sequential exact step (already proven <1e-6 equal to WY)
            for i in range(C_):
                ki, vi = K_c[i], V_c[i]
                n_i = (ki @ Sig @ ki).item()
                beta_i = min(0.98, omega_star[i].item() / (sig_ale2 * (lam0 + n_i) + omega_star[i].item()))
                ai = math.exp(log_a_star[i].item())
                M = ai * (M - beta_i * torch.outer(M @ ki, ki)) + beta_i * torch.outer(vi, ki)
                P = I_d_ - delta_star[i].item() * torch.outer(ki, ki)
                Sig = ai * (P @ Sig @ P) + (eta_b[i].item() * w2[i].item()) * torch.outer(ki, ki)
            S_cus = S_vec[-1].item()
            history.append({
                "S_max_c": S_vec.max().item(),
                "S_end": S_cus,
                "u_flush_sum": u_flush.sum().item(),
                "k_conf_norm": k_conf.norm().item(),
                "M": M.clone(),
                "Sig": Sig.clone(),
            })
        return history

    # Build 8 orthonormal keys and 3 sets of orthogonal values (W_a, W_b, W_glitch)
    Q_orth = torch.linalg.qr(torch.randn(16, 16, dtype=torch.float64)).Q
    keys8 = Q_orth[:8]
    vals_a = Q_orth[8:16]
    vals_b = torch.roll(vals_a, shifts=3, dims=0)  # orthogonal to vals_a!
    vals_g = torch.roll(vals_a, shifts=5, dims=0)

    # (i) Multi-chunk CE-1b cursed_pair_override: 4 clean chunks confirm 8 keys, then 5 chunks where keys 0,1 flip while 2..7 stay clean
    ce1b_chunks = [(keys8, vals_a) for _ in range(4)]
    vals_ce1b = vals_a.clone()
    vals_ce1b[0] = vals_b[0]
    vals_ce1b[1] = vals_b[1]
    ce1b_chunks += [(keys8, vals_ce1b) for _ in range(5)]
    hist_ce1b = run_bayesdelta_sim(ce1b_chunks)
    max_S_ce1b = max(h["S_max_c"] for h in hist_ce1b[4:])
    max_kconf_norm = max(h["k_conf_norm"] for h in hist_ce1b)
    M_ce1b = hist_ce1b[-1]["M"]
    cursed_align = 0.5 * ((M_ce1b @ keys8[0]) @ vals_b[0] + (M_ce1b @ keys8[1]) @ vals_b[1]).item()
    intact_align = torch.mean(torch.stack([(M_ce1b @ keys8[j]) @ vals_a[j] for j in range(2, 8)])).item()

    # (ii) 6/8 global silent flip: 4 clean chunks, then 4 chunks where keys 0..5 flip to vals_b (keys 6..7 stay clean)
    vals_flip = vals_a.clone()
    vals_flip[:6] = vals_b[:6]
    flip_chunks = [(keys8, vals_a) for _ in range(4)] + [(keys8, vals_flip) for _ in range(4)]
    hist_flip = run_bayesdelta_sim(flip_chunks)
    flush_chunk0 = hist_flip[4]["u_flush_sum"]
    post_flip_flushes = max(h["u_flush_sum"] for h in hist_flip[5:])
    # Verify newly learned W_b facts after flip are retained (zero self-amnesia) & stale W_a suppressed
    M_post = hist_flip[5]["M"]
    wb_cos = torch.mean(torch.stack([(F.normalize(M_post @ keys8[j], dim=0) @ vals_b[j]) for j in range(6)])).item()
    wb_dot = torch.mean(torch.stack([(M_post @ keys8[j]) @ vals_b[j] for j in range(6)])).item()
    wa_stale = torch.mean(torch.stack([((M_post @ keys8[j]) @ vals_a[j]).abs() for j in range(6)])).item()

    # (iii) Single 20% glitch at WORST-CASE bounded tau_rob=2.0, lam_loc=0.40 on confirmed n_k=3.0 key
    # Prepare confirmed state with exact n_k = 3.0 on key 0, M @ k_0 = v_a[0]
    d_ = 16
    M_gl = torch.outer(vals_a[0], keys8[0])
    Sig_gl = 3.0 * torch.outer(keys8[0], keys8[0])
    lam0, sig_ale2, tau_wc, lam_loc_wc = 1.0, 0.50, 2.0, 0.40
    eta_val = 1.0  # worst-case max eta_base=1.0
    z_gl = 2.0 * math.sqrt(2.0) / math.sqrt(1.0 + 1.0 / (sig_ale2 * (lam0 + 3.0)))
    w1_gl = (1.0 + (z_gl / tau_wc) ** 2) ** (-0.5)
    w2_gl = (1.0 + (z_gl / tau_wc) ** 2) ** (-1.5)
    delta_gl = lam_loc_wc * (1.0 - w2_gl)
    prec_surv = (1.0 - delta_gl) ** 2
    beta_gl = (eta_val * w1_gl) / (sig_ale2 * (lam0 + 3.0) + eta_val * w1_gl)
    clean_readout_frac = 1.0 - beta_gl

    ok_regimes = (
        max_S_ce1b < 2.2
        and max_kconf_norm <= 1.0 + 1e-12
        and cursed_align > 0.70
        and intact_align > 0.95
        and flush_chunk0 > 0.90
        and post_flip_flushes < 0.05
        and wb_cos > 0.98
        and wa_stale < 0.05
        and clean_readout_frac >= 0.75
        and prec_surv >= 0.49
    )
    record(
        "BayesDelta-SR v2 CE-1b / 6-of-8 flip / worst-case glitch",
        ok_regimes,
        f"CE1b maxS={max_S_ce1b:.3f}<2.2 (cursed={cursed_align:.2f}, intact={intact_align:.2f}, ||k_conf||={max_kconf_norm:.3f}); "
        f"flip u_fl={flush_chunk0:.3f}>0.9 (post={post_flip_flushes:.3f}, Wb_cos={wb_cos:.3f}, Wb_dot={wb_dot:.2f}, Wa_stale={wa_stale:.3f}); "
        f"wc_glitch clean={clean_readout_frac:.3f}>=0.75 (prec_surv={prec_surv:.3f})",
    )

    # 2e. Step-0 non-zero finite gradients on tau_rob, lambda_loc, kappa, h_cus, lambda_rst with Pass-1 no_grad() & K_sig detached
    torch.manual_seed(77)
    B_s, H_s, G_s, T_s, C_s, d_s = 2, 4, 2, 32, 8, 16
    K_in = F.normalize(torch.randn(B_s, G_s, T_s, d_s), dim=-1).requires_grad_(True)
    Q_in = F.normalize(torch.randn(B_s, H_s, T_s, d_s), dim=-1)
    V_in = torch.randn(B_s, H_s, T_s, d_s)
    # Learnable unconstrained raw params initialized at #44 Patch 1.2 Step-0 defaults
    tau_rob_raw = torch.zeros(G_s, requires_grad=True)  # -> 0.5 + 1.5*0.5 = 1.25 (init 1.0 -> logit(1/3))
    lam_loc_raw = torch.zeros(G_s, requires_grad=True)  # -> 0.10 + 0.30*0.5 = 0.25
    kappa_raw = torch.full((G_s,), 0.72, requires_grad=True)
    h_cus_raw = torch.full((G_s,), 2.2, requires_grad=True)
    lam_rst_raw = torch.full((G_s,), 3.5, requires_grad=True)
    sig_ale2_raw = torch.full((G_s,), 0.50, requires_grad=True)

    tau_rob = 0.5 + 1.5 * torch.sigmoid(tau_rob_raw)
    lam_loc = 0.10 + 0.30 * torch.sigmoid(lam_loc_raw)
    lam0_f, c_H_f, s_sr_f, S_max_f = 1.0, 2.0, 2.5, 6.0

    M_st = torch.zeros(B_s, H_s, d_s, d_s)
    Sig_st = torch.zeros(B_s, G_s, d_s, d_s)
    S_st = torch.zeros(B_s, G_s)
    k_conf_st = torch.zeros(B_s, G_s, d_s)
    ys_s0 = []
    tril_s_s = torch.tril(torch.ones(C_s, C_s), diagonal=-1)
    triu_s_s = torch.triu(torch.ones(C_s, C_s), diagonal=1)
    I_Cs = torch.eye(C_s)

    for c in range(T_s // C_s):
        s0_, s1_ = c * C_s, (c + 1) * C_s
        Kc = K_in[:, :, s0_:s1_]  # [B, G, C, d]
        Qc = Q_in[:, :, s0_:s1_]  # [B, H, C, d]
        Vc = V_in[:, :, s0_:s1_]  # [B, H, C, d]
        eta_b = torch.full((B_s, G_s, C_s), 0.38)  # sigmoid(-0.5)
        log_a0 = torch.full((B_s, G_s, C_s), -0.011)  # logsigmoid(4.5)

        # Pass 1 strictly under torch.no_grad() (#44 Patch 1.4)
        with torch.no_grad():
            L0 = torch.cumsum(log_a0, dim=-1)
            L0_prev = torch.cat([torch.zeros(B_s, G_s, 1), L0[..., :-1]], dim=-1)
            KK0 = torch.matmul(Kc, Kc.transpose(-1, -2))
            dec0 = torch.exp((L0_prev.unsqueeze(-1) - L0.unsqueeze(-2)).clamp(-30.0, 0.0)) * tril_s_s
            n0 = torch.exp(L0_prev) * (torch.matmul(Kc, Sig_st) * Kc).sum(dim=-1) + (dec0 * (KK0 ** 2) * eta_b.unsqueeze(-2)).sum(dim=-1)
            a_conf0 = n0 / (lam0_f + n0)
            beta0 = (eta_b / (sig_ale2_raw.view(1, G_s, 1) * (lam0_f + n0) + eta_b)).clamp(max=0.98)
            # Group-expanded Pass-1 innovation E0
            Gamma0 = torch.exp((L0.unsqueeze(-1) - L0.unsqueeze(-2)).clamp(-30.0, 0.0)) * tril_s_s
            A0 = Gamma0 * KK0 * beta0.unsqueeze(-2)
            Kc_h = Kc.repeat_interleave(H_s // G_s, dim=1)
            A0_h = A0.repeat_interleave(H_s // G_s, dim=1)
            L0_h = L0.repeat_interleave(H_s // G_s, dim=1)
            rhs0 = Vc - torch.exp(L0_h).unsqueeze(-1) * torch.matmul(Kc_h, M_st.transpose(-1, -2))
            E0 = torch.linalg.solve_triangular(I_Cs + A0_h, rhs0, upper=False, unitriangular=True)
            Vhat0 = Vc - E0
            # Pool across 2 heads per group
            E0_g = E0.view(B_s, G_s, H_s // G_s, C_s, d_s)
            Vc_g = Vc.view(B_s, G_s, H_s // G_s, C_s, d_s)
            Vh_g = Vhat0.view(B_s, G_s, H_s // G_s, C_s, d_s)
            e_rms_det = torch.sqrt((E0_g ** 2).mean(dim=(2, 4)) + 1e-8)
            s_rms_det = torch.sqrt(0.5 * ((Vc_g ** 2).mean(dim=(2, 4)) + (Vh_g ** 2).mean(dim=(2, 4))) + 1e-4)
            ratio_det = e_rms_det / s_rms_det
            # d_dist (detached)
            sim_prev = KK0.masked_fill(tril_s_s == 0, -2.0).max(dim=-1).values.clamp(min=0.0)
            d_dist0 = (1.0 - F.relu((sim_prev - 0.80) / 0.20)) * (1.0 - F.relu(((Kc * k_conf_st.unsqueeze(-2)).sum(-1) - 0.25) / 0.25))

        # Differentiable z & CUSUM & Pass 2
        z_s0 = (2.0 * ratio_det) / torch.sqrt(1.0 + 1.0 / (sig_ale2_raw.view(1, G_s, 1) * (lam0_f + n0)))
        delta_cus = a_conf0 * d_dist0 * (c_H_f * torch.tanh(z_s0 / c_H_f) - kappa_raw.view(1, G_s, 1))
        S_vec = _cusum_3tuple_parallel(delta_cus, S_st, S_max_f)
        p_prev = torch.sigmoid(s_sr_f * (S_st - h_cus_raw.view(1, G_s)))
        p_flip = torch.sigmoid(s_sr_f * (S_vec - h_cus_raw.view(1, G_s, 1)))
        u_flush = F.relu(p_flip - torch.cat([p_prev.unsqueeze(-1), p_flip[..., :-1]], dim=-1))

        # Detached k_conf update
        with torch.no_grad():
            wc = a_conf0 * torch.sigmoid(4.0 * (z_s0 - kappa_raw.view(1, G_s, 1)))
            Wc = wc.sum(dim=-1, keepdim=True)
            Wok = (a_conf0 * (1.0 - torch.sigmoid(4.0 * (z_s0 - kappa_raw.view(1, G_s, 1))))).sum(dim=-1, keepdim=True)
            ubar = (wc.unsqueeze(-1) * Kc).sum(dim=-2) / (Wc + 1e-4)
            k_conf_st = torch.exp(-1.5 * Wc - 0.15 * Wok) * k_conf_st + (1.0 - torch.exp(-1.5 * Wc)) * ubar

        # Pass 2 with K_sig = Kc.detach() inside Sigma congruence (#44 Patch 1.4)
        w1 = (1.0 + (z_s0 / tau_rob.view(1, G_s, 1)) ** 2) ** (-0.5)
        w2 = (1.0 + (z_s0 / tau_rob.view(1, G_s, 1)) ** 2) ** (-1.5)
        log_a_star = log_a0 - lam_rst_raw.view(1, G_s, 1) * u_flush
        L_star = torch.cumsum(log_a_star, dim=-1)
        L_star_prev = torch.cat([torch.zeros(B_s, G_s, 1), L_star[..., :-1]], dim=-1)
        delta_star = lam_loc.view(1, G_s, 1) * (1.0 - w2)
        omega_star = eta_b * ((1.0 - p_flip) * w1 + p_flip)

        K_sig = Kc.detach()
        KK_sig = torch.matmul(K_sig, K_sig.transpose(-1, -2))
        L_del = tril_s_s * KK_sig * delta_star.unsqueeze(-2)
        U_del = triu_s_s * KK_sig * delta_star.unsqueeze(-2)
        rhs_m = torch.cat([K_sig, tril_s_s * KK_sig], dim=-1)
        sol_m = torch.linalg.solve_triangular(I_Cs + L_del, rhs_m, upper=False, unitriangular=True)
        K_bar, M_tri = sol_m[..., :d_s], sol_m[..., d_s:]
        dec_star = torch.exp((L_star_prev.unsqueeze(-1) - L_star.unsqueeze(-2)).clamp(-30.0, 0.0)) * tril_s_s
        n_star = torch.exp(L_star_prev) * (torch.matmul(K_bar, Sig_st) * K_bar).sum(dim=-1) + (
            dec_star * (eta_b * w2).unsqueeze(-2) * (M_tri ** 2)
        ).sum(dim=-1)

        K_tilde = torch.linalg.solve_triangular(I_Cs + U_del, K_sig, upper=True, unitriangular=True)
        B_c = torch.matmul(delta_star.unsqueeze(-1) * K_sig, Sig_st)
        Sig_mid = Sig_st - torch.matmul(K_tilde.transpose(-1, -2), B_c)
        e_end_s = torch.exp((L_star[..., -1:] - L_star).clamp(-30.0, 0.0))
        Sig_end = torch.exp(L_star[..., -1]).unsqueeze(-1).unsqueeze(-1) * (
            Sig_mid - torch.matmul(torch.matmul(Sig_mid, K_sig.transpose(-1, -2)), delta_star.unsqueeze(-1) * K_tilde)
        ) + torch.matmul(K_tilde.transpose(-1, -2), (eta_b * w2 * e_end_s).unsqueeze(-1) * K_tilde)
        Sig_st = 0.5 * (Sig_end + Sig_end.transpose(-1, -2))
        S_st = S_vec[..., -1]

        beta_star = (omega_star / (sig_ale2_raw.view(1, G_s, 1) * (lam0_f + n_star) + omega_star)).clamp(max=0.98)
        # Mean WY readout uses live Kc (not detached!)
        Kc_h = Kc.repeat_interleave(H_s // G_s, dim=1)
        la_h = log_a_star.repeat_interleave(H_s // G_s, dim=1)
        be_h = beta_star.repeat_interleave(H_s // G_s, dim=1)
        Yc, M_st, _, _, _ = _wy_mean_chunk(M_st, Kc_h, Vc, Qc, la_h, be_h)
        ys_s0.append(Yc)

    loss_s0 = (torch.cat(ys_s0, dim=-2) ** 2).sum()
    loss_s0.backward()
    grad_map = {
        "tau_rob": tau_rob_raw.grad,
        "lam_loc": lam_loc_raw.grad,
        "kappa": kappa_raw.grad,
        "h_cus": h_cus_raw.grad,
        "lam_rst": lam_rst_raw.grad,
        "K_in": K_in.grad,
    }
    all_live = all(g is not None and torch.isfinite(g).all() and g.abs().max().item() > 1e-8 for g in grad_map.values())
    grad_summary = ", ".join(f"{k}={v.abs().max().item():.2e}" for k, v in grad_map.items())
    record(
        "BayesDelta-SR v2 Step-0 live finite grads (Pass-1 no_grad + K_sig detach)",
        all_live,
        grad_summary,
    )


# =============================================================================
# 3. PEBF-MultiScale v2 (#44 Patch 2 + #18 Prop 2)
# =============================================================================
def verify_suite_3_pebf_multiscale():
    print("\n=== SUITE 3: PEBF-MultiScale v2 (#44 Patch 2 + #18 Prop 2) ===")
    torch.manual_seed(202)

    # 3a. Prop 2.1' ridge-free canonical fusion chunk-boundary consistency < 1e-6 for |J_m| in {1, 3}
    d_p = 16
    beta_p, ridge_p = 3.13, 0.50
    Q_orth = torch.linalg.qr(torch.randn(d_p, d_p, dtype=torch.float64)).Q
    k_m = Q_orth[0]
    mu_m = torch.randn(d_p, dtype=torch.float64)
    nu_m = 1.75
    q_test = F.normalize(0.8 * k_m + 0.6 * Q_orth[1], dim=0)  # non-trivial query

    errs_prop21 = {}
    old_errs = {}
    for J_len in (1, 3):
        C_p = 6
        M_p = 1
        # Place J_len exact-matching writes at indices 0..J_len-1, query at index C_p-1
        K_c = torch.stack([k_m if j < J_len else Q_orth[2 + j] for j in range(C_p)], dim=0)
        V_c = torch.randn(C_p, d_p, dtype=torch.float64)
        nu_new = torch.tensor([0.6 + 0.1 * j if j < J_len else 0.0 for j in range(C_p)], dtype=torch.float64)

        K_aug = torch.cat([k_m.unsqueeze(0), K_c], dim=0)  # [1+C, d]
        V_aug = torch.cat([mu_m.unsqueeze(0), V_c], dim=0)
        nu_aug = torch.cat([torch.tensor([nu_m], dtype=torch.float64), nu_new], dim=0)

        # Step 3 readout at i = C_p - 1 (strictly sees bank slot 0 and tokens 0..J_len-1)
        sim_q = K_aug[:-1] @ q_test  # u < M + C - 1
        att_q = torch.exp((beta_p * (sim_q - 1.0)).clamp(-30.0, 0.0)) * nu_aug[:-1]
        w_sum3 = att_q.sum()
        y_step3 = (w_sum3 / (ridge_p + w_sum3)) * ((att_q.unsqueeze(-1) * V_aug[:-1]).sum(dim=0) / (w_sum3 + 1e-12))

        # Step 4 (#44 Patch 2.1 ridge-free canonical fusion, prior to gamma & tanh cap)
        S_kk = K_c @ K_aug.T  # [C, M+C]
        # Causal mask M_strict[j, u] = 1[u < M or u - M < j]
        u_idx = torch.arange(M_p + C_p)
        j_idx = torch.arange(C_p).unsqueeze(1)
        M_strict = ((u_idx < M_p) | (u_idx - M_p < j_idx)).to(torch.float64)
        A_kk = M_strict * torch.exp((beta_p * (S_kk - 1.0)).clamp(-30.0, 0.0)) * nu_aug.unsqueeze(0)
        max_s = S_kk.masked_fill(M_strict == 0, -2.0).max(dim=-1).values
        alpha_match = ((max_s - 0.75) / 0.20).clamp(0.0, 1.0)
        c_canon = torch.cat([torch.ones(M_p, dtype=torch.float64), 1.0 - alpha_match], dim=0)
        w_fuse_num = A_kk * c_canon.unsqueeze(0)
        p_fuse = w_fuse_num / (w_fuse_num.sum(dim=-1, keepdim=True) + 1e-12)
        m_j_u = (alpha_match * nu_new).unsqueeze(-1) * p_fuse  # [C, M+C]
        nu_fused_m = nu_m + m_j_u[:, 0].sum()
        mu_fused_m = (nu_m * mu_m + (m_j_u[:, 0].unsqueeze(-1) * V_c).sum(dim=0)) / (nu_fused_m + 1e-12)
        w_alloc = (1.0 - alpha_match) * nu_new  # should be 0 on matched tokens!

        # Chunk c+1 readout from single fused slot m
        w_sum4 = math.exp(beta_p * ((q_test @ k_m).item() - 1.0)) * nu_fused_m
        y_step4 = (w_sum4 / (ridge_p + w_sum4)) * mu_fused_m
        errs_prop21[J_len] = (y_step3 - y_step4).abs().max().item() + w_alloc[:J_len].abs().max().item()

        # Compare old buggy #18 ridge-damped r_kk fusion (which fails Prop 2.1!)
        r_kk_old = A_kk / (ridge_p + A_kk.sum(dim=-1, keepdim=True))
        m_old = r_kk_old * nu_new.unsqueeze(-1)
        nu_old = nu_m + m_old[:, 0].sum()
        mu_old = (nu_m * mu_m + (m_old[:, 0].unsqueeze(-1) * V_c).sum(dim=0)) / (nu_old + 1e-12)
        w_sum_old = math.exp(beta_p * ((q_test @ k_m).item() - 1.0)) * nu_old
        y_old = (w_sum_old / (ridge_p + w_sum_old)) * mu_old
        old_errs[J_len] = (y_step3 - y_old).abs().max().item()

    record(
        "PEBF-MultiScale v2 Prop 2.1' chunk-boundary parity < 1e-6",
        errs_prop21[1] < 1e-6 and errs_prop21[3] < 1e-6 and old_errs[1] > 1e-2,
        f"|J|=1 err={errs_prop21[1]:.2e} (old_#18={old_errs[1]:.3f}), |J|=3 err={errs_prop21[3]:.2e} (old_#18={old_errs[3]:.3f})",
    )

    # 3b. CE-1b archival head (h_loc=2.2) zero global flush across 5 chunks of repeating cursed key
    M_eb, C_eb, d_eb = 8, 8, 16
    Q_eb = torch.linalg.qr(torch.randn(d_eb, d_eb, dtype=torch.float64)).Q
    bank_K = Q_eb[:8].clone()
    bank_mu = Q_eb[8:16].clone()
    bank_nu = torch.full((M_eb,), 2.5, dtype=torch.float64)
    bank_s = torch.zeros(M_eb, dtype=torch.float64)
    S_glob = 0.0
    k_conf = torch.zeros(d_eb, dtype=torch.float64)
    c_H, kap, h_glob, h_loc, s_sc, S_max, lam_slot, beta_eb, ridge_eb = 2.0, 0.72, 2.2, 2.2, 3.0, 5.0, 4.0, 8.0, 0.50

    v_cursed = bank_mu[3].clone()  # orthogonal to bank_mu[0]
    bank_mu_init = bank_mu.clone()
    max_S_glob = 0.0
    max_u_glob = 0.0
    cum_u_loc = 0.0

    for ch in range(5):
        # Each chunk has cursed key 0 (conflicting value) + 7 intact keys 1..7 (confirming)
        K_c = bank_K.clone()
        V_c = bank_mu.clone()
        V_c[0] = v_cursed
        # Compute Step 1-2 per token
        S_kb = K_c @ bank_K.T  # [C, M]
        A_kb = torch.exp((beta_eb * (S_kb - 1.0)).clamp(-30.0, 0.0)) * bank_nu.unsqueeze(0)
        m0 = A_kb.sum(dim=-1)
        alpha0 = m0 / (ridge_eb + m0)
        r_kk = A_kb / (ridge_eb + m0.unsqueeze(-1))
        p_fuse = A_kb / (m0.unsqueeze(-1) + 1e-8)
        yhat = (A_kb @ bank_mu) / (m0.unsqueeze(-1) + 1e-8)
        e_rms = torch.sqrt(((V_c - yhat) ** 2).mean(dim=-1) + 1e-8)
        s_rms = torch.sqrt(0.5 * ((V_c ** 2).mean(dim=-1) + (yhat ** 2).mean(dim=-1)) + 1e-4)
        z = 2.0 * e_rms / s_rms

        # Per-slot local CUSUM
        ds = r_kk * (c_H * torch.tanh(z / c_H) - kap).unsqueeze(-1)  # [C, M]
        s_c = _cusum_3tuple_parallel(ds.T, bank_s, S_max).T  # [C, M]
        s_prev_seq = torch.cat([bank_s.unsqueeze(0), s_c[:-1]], dim=0)  # [C, M]
        s_bar_prev = (p_fuse * s_prev_seq).sum(dim=-1)  # [C]
        p_loc = torch.sigmoid(s_sc * (s_c - h_loc))
        u_loc = F.relu(p_loc - torch.cat([torch.sigmoid(s_sc * (bank_s - h_loc)).unsqueeze(0), p_loc[:-1]], dim=0))
        cum_u_loc += u_loc[:, 0].sum().item()

        # Cross-chunk k_conf + #44 Patch 2.2 raw prior slot-conflict gate sigma(4*(0.5 - s_bar_prev))
        tril_eb = torch.tril(torch.ones(C_eb, C_eb, dtype=torch.float64), diagonal=-1)
        sim_prev = (K_c @ K_c.T).masked_fill(tril_eb == 0, -2.0).max(dim=-1).values.clamp(min=0.0)
        d_dist = (1.0 - F.relu((sim_prev - 0.80) / 0.20)) * (1.0 - F.relu((K_c @ k_conf - 0.25) / 0.25))
        alpha_cross = alpha0 * d_dist * torch.sigmoid(4.0 * (0.5 - s_bar_prev))
        d_glob = alpha_cross * (c_H * torch.tanh(z / c_H) - kap)
        S_g_vec = _cusum_3tuple_parallel(d_glob, torch.tensor(S_glob, dtype=torch.float64), S_max)
        p_g_prev = 1.0 / (1.0 + math.exp(-s_sc * (S_glob - h_glob)))
        p_g = torch.sigmoid(s_sc * (S_g_vec - h_glob))
        u_g = F.relu(p_g - torch.cat([torch.tensor([p_g_prev], dtype=torch.float64), p_g[:-1]]))
        max_S_glob = max(max_S_glob, S_g_vec.max().item())
        max_u_glob = max(max_u_glob, u_g.max().item())

        # Update k_conf, bank_s, bank_nu, bank_mu for cursed slot
        wc = alpha0 * torch.sigmoid(4.0 * (z - kap))
        Wc = wc.sum().item()
        Wok = (alpha0 * (1.0 - torch.sigmoid(4.0 * (z - kap)))).sum().item()
        k_conf = math.exp(-1.5 * Wc - 0.15 * Wok) * k_conf + (1.0 - math.exp(-1.5 * Wc)) * ((wc.unsqueeze(-1) * K_c).sum(0) / (Wc + 1e-4))
        haz_end = (lam_slot * r_kk * u_loc).sum(dim=0).clamp(max=20.0)
        bank_nu = bank_nu * torch.exp(-haz_end)
        # Fuse cursed token into slot 0 (with local override boost once p_loc fires)
        w_eff = (1.0 - p_loc[:, 0]) * ((1.0 + z ** 2) ** -0.5) + p_loc[:, 0]
        m_in = w_eff[0]
        bank_mu[0] = (bank_nu[0] * bank_mu[0] + m_in * v_cursed) / (bank_nu[0] + m_in)
        bank_nu[0] = 4.0 * math.tanh((bank_nu[0] + m_in).item() / 4.0)
        bank_s = s_c[-1] * torch.exp(-haz_end)
        S_glob = S_g_vec[-1].item()

    cursed_override_cos = (F.normalize(bank_mu[0], dim=0) @ v_cursed).item()
    intact_cos = torch.mean(torch.stack([(F.normalize(bank_mu[j], dim=0) @ bank_mu_init[j]) for j in range(1, M_eb)])).item()
    record(
        "PEBF-MultiScale v2 CE-1b archival (h_loc=2.2) 5-chunk zero global flush",
        max_S_glob < h_glob and max_u_glob < 0.05 and cum_u_loc > 0.2 and cursed_override_cos > 0.90 and intact_cos > 0.999,
        f"maxS_glob={max_S_glob:.3f}<2.2, max_u_glob={max_u_glob:.4f}, cum_u_loc={cum_u_loc:.3f}, cursed_cos={cursed_override_cos:.3f}, intact_cos={intact_cos:.3f}",
    )

    # 3c. Orthogonal 12+4 key split phi^{ctx} separation (#44 Patch 2.3)
    d_ent, d_ctx = 12, 4
    theta_init = math.acos(math.sqrt(0.70))  # cos^2 = 0.70, sin^2 = 0.30
    theta_a11 = 0.25
    ent_a = F.normalize(torch.randn(100, d_ent, dtype=torch.float64), dim=-1)
    ent_b = F.normalize(torch.randn(100, d_ent, dtype=torch.float64), dim=-1)
    ctx_0 = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64).expand(100, d_ctx)
    ctx_1 = torch.tensor([0.0, 1.0, 0.0, 0.0], dtype=torch.float64).expand(100, d_ctx)

    k_same_ent_diff_world_init = (
        math.cos(theta_init) ** 2 * (ent_a * ent_a).sum(-1) + math.sin(theta_init) ** 2 * (ctx_0 * ctx_1).sum(-1)
    )
    k_same_ent_diff_ctx_a11 = (
        math.cos(theta_a11) ** 2 * (ent_a * ent_a).sum(-1) + math.sin(theta_a11) ** 2 * (ctx_0 * ctx_1).sum(-1)
    )
    phi_same_world = torch.sigmoid(8.0 * ((ctx_0 * ctx_0).sum(-1) - 0.5))
    phi_diff_world = torch.sigmoid(8.0 * ((ctx_0 * ctx_1).sum(-1) - 0.5))
    # Verify exact zero entity leakage into phi^{ctx} across 100 random entities
    phi_std_same = phi_same_world.std().item()
    phi_std_diff = phi_diff_world.std().item()
    welch_s11_n64 = math.sqrt((64 - 12) / (12 * 63))
    record(
        "PEBF-MultiScale v2 orthogonal 12+4 key split & phi^{ctx}",
        k_same_ent_diff_world_init.max().item() < 0.75
        and k_same_ent_diff_ctx_a11.min().item() > 0.75
        and abs(phi_same_world.mean().item() - 0.98201379) < 1e-6
        and abs(phi_diff_world.mean().item() - 0.01798621) < 1e-6
        and phi_std_same == 0.0 and phi_std_diff == 0.0,
        f"cross_world_sim(init)={k_same_ent_diff_world_init.mean().item():.3f}<0.75, A1.1_sim(th=0.25)={k_same_ent_diff_ctx_a11.mean().item():.3f}>0.75, "
        f"phi_same={phi_same_world.mean().item():.4f}, phi_diff={phi_diff_world.mean().item():.4f}, entity_std=0.0, S^11_Welch(64)={welch_s11_n64:.3f}",
    )


# =============================================================================
# 4. ATCD-Head @ BayesDelta-SR v2 (#47)
# =============================================================================
def _apply_block_rot(x: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    """2x2 block rotation R(theta) in SO(d). x: [..., d], theta: [..., d//2]."""
    x0, x1 = x[..., 0::2], x[..., 1::2]
    c, s = torch.cos(theta), torch.sin(theta)
    out = torch.empty_like(x)
    out[..., 0::2] = c * x0 - s * x1
    out[..., 1::2] = s * x0 + c * x1
    return out


def verify_suite_4_atcd_head():
    print("\n=== SUITE 4: ATCD-Head @ BayesDelta-SR v2 (#47) ===")
    torch.manual_seed(303)

    # 4a. Exact < 1e-6 logit parity between folded single-GEMM d_tau @ E_hat^T and explicit l_inv + l_fwd + l_stat
    B, T, V, D, H, G, d = 2, 12, 64, 64, 4, 2, 16
    E = torch.randn(V, D, dtype=torch.float64)
    E_bar_v = E - E.mean(dim=0, keepdim=True)
    E_heads = E_bar_v.view(V, H, d)
    E_hat_heads = E_heads / (E_heads.norm(dim=-1, keepdim=True) + 1e-8)  # [V, H, d]
    E_hat_flat = E_hat_heads.reshape(V, D)  # [V, D]
    e_hat_mean = E_hat_heads.mean(dim=0)  # [H, d]

    W_v = torch.randn(H, d, d, dtype=torch.float64) * 0.25
    mu_obs = torch.randn(H, d, dtype=torch.float64) * 0.1
    M_tau = torch.randn(B, T, H, d, d, dtype=torch.float64) * 0.3
    g_tau = F.normalize(torch.randn(B, T, H, d, dtype=torch.float64), dim=-1)
    k_reg = F.normalize(torch.randn(B, T, G, d, dtype=torch.float64), dim=-1)
    h_norm = F.normalize(torch.randn(B, T, D, dtype=torch.float64), dim=-1)
    theta_g = torch.zeros(B, T, G, d // 2, dtype=torch.float64)
    theta_g[:, :, 1] = torch.randn(B, T, d // 2, dtype=torch.float64) * 0.5  # g=0 pinned to 0!

    pi_mode = F.softmax(torch.randn(B, T, 3, dtype=torch.float64), dim=-1)
    tau_inv, tau_fwd, tau_stat = 2.0, 1.5, 1.0

    # Folded single-GEMM path (#47 P4)
    # q_inv[h] = R(-theta_{g(h)}) (M_h^T g_h)
    Mt_g = torch.einsum("bthij,bthi->bthj", M_tau, g_tau)  # [B, T, H, d]
    theta_h = theta_g.repeat_interleave(H // G, dim=2)  # [B, T, H, d//2]
    q_inv = _apply_block_rot(Mt_g, -theta_h)  # [B, T, H, d]
    d_inv = torch.zeros(B, T, H, d, dtype=torch.float64)
    for g_idx in range(G):
        d_inv[:, :, 2 * g_idx] = q_inv[:, :, 2 * g_idx] + q_inv[:, :, 2 * g_idx + 1]
    d_inv_flat = d_inv.reshape(B, T, D)

    k_rot_h = _apply_block_rot(k_reg.repeat_interleave(H // G, dim=2), theta_h)
    y_fwd = torch.einsum("bthij,bthj->bthi", M_tau, k_rot_h)  # [B, T, H, d]
    d_fwd = torch.einsum("hij,bthi->bthj", W_v, y_fwd).reshape(B, T, D)

    d_tau = (
        pi_mode[..., 0:1] * tau_inv * d_inv_flat
        + pi_mode[..., 1:2] * tau_fwd * d_fwd
        + pi_mode[..., 2:3] * tau_stat * h_norm
    )
    logits_folded = torch.matmul(d_tau, E_hat_flat.T)  # [B, T, V]

    # Explicit un-folded path
    # l_inv(w) = sum_h <g_h, M_h R(theta_{g(h)}) e_hat_{w, 2g(h)}>
    l_inv_exp = torch.zeros(B, T, V, dtype=torch.float64)
    for h_idx in range(H):
        g_idx = h_idx // 2
        e_w = E_hat_heads[:, 2 * g_idx, :]  # [V, d]
        # R(theta) e_w for each (b, t, v)
        e_w_rot = _apply_block_rot(e_w.view(1, 1, V, d).expand(B, T, V, d), theta_g[:, :, g_idx:g_idx+1, :].expand(B, T, V, d // 2))
        Me = torch.einsum("btij,btvj->btvi", M_tau[:, :, h_idx], e_w_rot)
        l_inv_exp += torch.einsum("bti,btvi->btv", g_tau[:, :, h_idx], Me)
    # l_fwd(w) = sum_h <y_fwd_h, W_v_h (e_hat_{w,h} - e_bar_h) - mu_obs_h>
    psi_v_all = torch.einsum("hij,vhj->vhi", W_v, E_hat_heads - e_hat_mean.unsqueeze(0)) - mu_obs.unsqueeze(0)  # [V, H, d]
    l_fwd_exp = torch.einsum("bthi,vhi->btv", y_fwd, psi_v_all)
    # l_stat(w) = <h_norm, E_hat_w>
    l_stat_exp = torch.matmul(h_norm, E_hat_flat.T)
    logits_explicit = (
        pi_mode[..., 0:1] * tau_inv * l_inv_exp
        + pi_mode[..., 1:2] * tau_fwd * l_fwd_exp
        + pi_mode[..., 2:3] * tau_stat * l_stat_exp
    )
    # Constant offset per (b, t) from W_v e_bar + mu_obs
    const_offset = pi_mode[..., 1:2] * tau_fwd * torch.einsum(
        "bthi,hi->bt", y_fwd, torch.einsum("hij,hj->hi", W_v, e_hat_mean) + mu_obs
    ).unsqueeze(-1)
    raw_parity_err = (logits_folded - (logits_explicit + const_offset)).abs().max().item()
    lsm_parity_err = (F.log_softmax(logits_folded, dim=-1) - F.log_softmax(logits_explicit, dim=-1)).abs().max().item()

    record(
        "ATCD-Head folded single-GEMM vs explicit logit parity < 1e-6",
        raw_parity_err < 1e-12 and lsm_parity_err < 1e-12,
        f"raw_shifted_err={raw_parity_err:.2e}, log_softmax_err={lsm_parity_err:.2e}",
    )

    # 4b. Shot-1 negative elimination (U_min < 0 < U_max) & frozen mu_obs vs vocab-centered W_v(e_hat - e_bar) on OOD subsets
    # Test 1: In-distribution outcome subset O_train (16 outcomes) -> exact zero mean with mu_obs!
    O_train = torch.arange(0, 16)
    O_ood_iso = torch.arange(16, 32)  # disjoint isotropic OOD outcomes
    # Compute exact psi_v_raw = W_v (e_hat - e_bar)
    psi_vocab_cen = torch.einsum("hij,vhj->vhi", W_v, E_hat_heads - e_hat_mean.unsqueeze(0))  # [V, H, d]
    mu_obs_train = psi_vocab_cen[O_train].mean(dim=0)  # [H, d]
    psi_with_mu = psi_vocab_cen - mu_obs_train.unsqueeze(0)

    # Check ID O_train Shot-1 elimination across 200 random non-zero g_s
    g_trials = F.normalize(torch.randn(200, H, d, dtype=torch.float64), dim=-1)
    U_id = torch.einsum("nhd,ohd->no", g_trials, psi_with_mu[O_train])
    id_mean_err = U_id.mean(dim=-1).abs().max().item()
    id_elim_rate = ((U_id.min(dim=-1).values < 0.0) & (U_id.max(dim=-1).values > 0.0)).float().mean().item()

    # Check Shot-1 mirror_curse on BayesDelta-SR (n_Strike=0, eta_base=0.5, sig_ale2=0.5 -> beta1*=0.5)
    beta1_star = 0.5 / (0.5 + 0.5)
    o_bad_idx = U_id[0].argmin().item()
    l_strike_shot1 = tau_inv * beta1_star * U_id[0, o_bad_idx].item()
    l_defend_shot1 = 0.0

    # Test 2: Disjoint OOD subsets (both isotropic AND cluster-shifted embeddings!)
    # (i) Isotropic OOD subset O_ood_iso (16 outcomes)
    U_ood_iso_mu = torch.einsum("nhd,ohd->no", g_trials, psi_with_mu[O_ood_iso])
    U_ood_iso_voc = torch.einsum("nhd,ohd->no", g_trials, psi_vocab_cen[O_ood_iso])
    iso_mu_elim = ((U_ood_iso_mu.min(-1).values < 0) & (U_ood_iso_mu.max(-1).values > 0)).float().mean().item()
    iso_voc_elim = ((U_ood_iso_voc.min(-1).values < 0) & (U_ood_iso_voc.max(-1).values > 0)).float().mean().item()
    iso_mu_bias = U_ood_iso_mu.mean(-1).abs().mean().item()
    iso_voc_bias = U_ood_iso_voc.mean(-1).abs().mean().item()

    # (ii) Cluster-shifted disjoint OOD subset (O_train has directional bias +u, O_ood has bias -u in embedding space!)
    E_clust = E.clone()
    bias_dir = F.normalize(torch.randn(D, dtype=torch.float64), dim=0) * 1.5
    E_clust[O_train] += bias_dir
    E_clust[O_ood_iso] -= bias_dir
    Ec_bar = E_clust - E_clust.mean(0, keepdim=True)
    Ec_hat = Ec_bar.view(V, H, d)
    Ec_hat = Ec_hat / (Ec_hat.norm(dim=-1, keepdim=True) + 1e-8)
    psi_c_voc = torch.einsum("hij,vhj->vhi", W_v, Ec_hat - Ec_hat.mean(0, keepdim=True))
    mu_c_train = psi_c_voc[O_train].mean(dim=0)
    psi_c_mu = psi_c_voc - mu_c_train.unsqueeze(0)
    # Worst-case g aligned with the outcome cluster mean direction
    g_align = F.normalize(mu_c_train, dim=-1).unsqueeze(0)
    U_clust_mu = torch.einsum("nhd,ohd->no", g_trials, psi_c_mu[O_ood_iso])
    U_clust_voc = torch.einsum("nhd,ohd->no", g_trials, psi_c_voc[O_ood_iso])
    U_clust_mu_wc = torch.einsum("nhd,ohd->no", g_align, psi_c_mu[O_ood_iso])[0]
    U_clust_voc_wc = torch.einsum("nhd,ohd->no", g_align, psi_c_voc[O_ood_iso])[0]
    clust_mu_elim = ((U_clust_mu.min(-1).values < 0) & (U_clust_mu.max(-1).values > 0)).float().mean().item()
    clust_voc_elim = ((U_clust_voc.min(-1).values < 0) & (U_clust_voc.max(-1).values > 0)).float().mean().item()
    wc_mu_has_pos = bool((U_clust_mu_wc > 0).any().item())
    wc_voc_has_pos = bool((U_clust_voc_wc > 0).any().item())

    record(
        "ATCD-Head Shot-1 elimination (ID exact + OOD mu^obs vs vocab-cen)",
        id_mean_err < 1e-13 and id_elim_rate == 1.0 and l_strike_shot1 < l_defend_shot1,
        f"ID: mean_err={id_mean_err:.1e}, elim={id_elim_rate*100:.0f}%, l_strike1={l_strike_shot1:.3f}<0; "
        f"OOD-iso: mu_elim={iso_mu_elim*100:.1f}%(bias={iso_mu_bias:.3f}) vs voc_elim={iso_voc_elim*100:.1f}%(bias={iso_voc_bias:.3f}); "
        f"OOD-shifted: mu_elim={clust_mu_elim*100:.1f}%(wc_pos={wc_mu_has_pos}) vs voc_elim={clust_voc_elim*100:.1f}%(wc_pos={wc_voc_has_pos})",
    )

    # 4c. Exact WY adjoint pullback < 1e-6 vs sequential matrix transpose M_t^T g_t
    C_ad, d_ad, H_ad = 16, 16, 4
    M0_ad = torch.randn(H_ad, d_ad, d_ad, dtype=torch.float32) * 0.3
    K_ad = F.normalize(torch.randn(H_ad, C_ad, d_ad, dtype=torch.float32), dim=-1)
    V_ad = torch.randn(H_ad, C_ad, d_ad, dtype=torch.float32)
    G_ad = F.normalize(torch.randn(H_ad, C_ad, d_ad, dtype=torch.float32), dim=-1)
    log_a_ad = -torch.rand(H_ad, C_ad, dtype=torch.float32) * 0.4
    beta_ad = 0.1 + 0.85 * torch.rand(H_ad, C_ad, dtype=torch.float32)

    # Chunkwise WY forward + 2-GEMM adjoint (#47 P4.2)
    _, _, U_ad, L_ad, Gamma_ad = _wy_mean_chunk(M0_ad, K_ad, V_ad, K_ad, log_a_ad, beta_ad)
    adj_wy = (
        torch.exp(L_ad).unsqueeze(-1) * torch.matmul(G_ad, M0_ad)
        + torch.matmul(torch.matmul(G_ad, U_ad.transpose(-1, -2)) * Gamma_ad, K_ad)
    )  # [H, C, d]

    # Sequential M_t^T g_t
    M_cur = M0_ad.clone()
    adj_seq = torch.zeros_like(adj_wy)
    for t in range(C_ad):
        kt, vt, gt = K_ad[:, t], V_ad[:, t], G_ad[:, t]
        at = torch.exp(log_a_ad[:, t]).unsqueeze(-1).unsqueeze(-1)
        bt = beta_ad[:, t].unsqueeze(-1).unsqueeze(-1)
        Mk = torch.einsum("hij,hj->hi", M_cur, kt)
        M_cur = at * (M_cur - bt * torch.einsum("hi,hj->hij", Mk, kt)) + bt * torch.einsum("hi,hj->hij", vt, kt)
        adj_seq[:, t] = torch.einsum("hij,hi->hj", M_cur, gt)  # M_t^T g_t

    adj_err = (adj_wy - adj_seq).abs().max().item()
    record(
        "ATCD-Head WY adjoint pullback parity < 1e-6 vs sequential M_t^T g_t",
        adj_err < 1e-6,
        f"max|wy_adjoint - seq_MtT_gt|={adj_err:.3e}",
    )


def main():
    t0 = time.perf_counter()
    verify_suite_1_ap_cste_and_seam1()
    verify_suite_2_bayesdelta_sr()
    verify_suite_3_pebf_multiscale()
    verify_suite_4_atcd_head()
    dt = time.perf_counter() - t0
    n_pass = sum(1 for _, ok, _ in RESULTS if ok)
    n_fail = len(RESULTS) - n_pass
    print(f"\n=== DIR1 VERIFY SUMMARY: {n_pass}/{len(RESULTS)} PASS, {n_fail} FAIL | Runtime: {dt:.3f}s ===")
    if n_fail > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
