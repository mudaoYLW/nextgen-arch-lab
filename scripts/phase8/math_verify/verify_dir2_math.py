"""
Wave 2 Pure-Math & Autograd CPU Sanity Verifier — DIR2 Survivors
Tests:
  1. Salvaged Nonlinear C_{t,m} Probe (#52) & Seam Lock #2 (#59/#60)
  2. DF-SDN v2 & IT-SBRM v2 (#55) & Critical Bug Fix #3 (#59/#60)
  3. OAB-MetaMem v2 Plug-In (#54 + #59 2x FLOP cut)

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
# Helper: Closed-Form Exact Entmax-1.5 (#17 §1.4)
# =============================================================================
def entmax15(logits: torch.Tensor, tau_pi: float = 0.75, dim: int = -1) -> torch.Tensor:
    """Exact closed-form entmax-1.5(logits / tau_pi). Exact 0 when max - l_m >= 2*tau_pi."""
    z = logits / (2.0 * tau_pi)
    z_sorted, _ = torch.sort(z, dim=dim, descending=True)
    R = z.shape[dim]
    ks = torch.arange(1, R + 1, dtype=z.dtype, device=z.device)
    view_shape = [1] * z.ndim
    view_shape[dim] = R
    ks_v = ks.view(*view_shape)

    cs1 = torch.cumsum(z_sorted, dim=dim)
    cs2 = torch.cumsum(z_sorted * z_sorted, dim=dim)
    m1 = cs1 / ks_v
    m2 = cs2 / ks_v
    var = (m2 - m1 * m1).clamp(min=0.0)
    disc = (1.0 / ks_v - var).clamp(min=0.0)
    tau_k = m1 - torch.sqrt(disc)

    # Support size k = max {k : z_sorted[..., k-1] > tau_k[..., k-1]} (with valid 1/k >= var)
    valid = (z_sorted > tau_k) & ((1.0 / ks_v - var) >= -1e-12)
    support_size = valid.to(torch.long).sum(dim=dim, keepdim=True).clamp(min=1) - 1
    tau_star = torch.gather(tau_k, dim, support_size)
    p = F.relu(z - tau_star) ** 2
    return p


def _wy_chunk_augmented(
    S_prev: torch.Tensor,
    K_c: torch.Tensor,
    V_aug_c: torch.Tensor,
    log_alpha: torch.Tensor,
    beta: torch.Tensor,
):
    """Exact WY pass on augmented [S; C] of shape [..., d_out, d]."""
    C = K_c.shape[-2]
    dtype, device = K_c.dtype, K_c.device
    L = torch.cumsum(log_alpha, dim=-1)
    tril0 = torch.tril(torch.ones(C, C, dtype=dtype, device=device))
    tril_s = torch.tril(torch.ones(C, C, dtype=dtype, device=device), diagonal=-1)
    Gamma = torch.exp((L.unsqueeze(-1) - L.unsqueeze(-2)).clamp(min=-30.0, max=0.0)) * tril0
    A = (beta.unsqueeze(-1) * (torch.matmul(K_c, K_c.transpose(-1, -2)) * Gamma)) * tril_s
    I_C = torch.eye(C, dtype=dtype, device=device)
    rhs = beta.unsqueeze(-1) * (V_aug_c - torch.exp(L).unsqueeze(-1) * torch.matmul(K_c, S_prev.transpose(-1, -2)))
    Delta = torch.linalg.solve_triangular(I_C + A, rhs, upper=False, unitriangular=True)
    e_end = torch.exp((L[..., -1:] - L).clamp(min=-30.0, max=0.0))
    S_next = torch.exp(L[..., -1]).unsqueeze(-1).unsqueeze(-1) * S_prev + torch.matmul(
        (e_end.unsqueeze(-1) * Delta).transpose(-1, -2), K_c
    )
    return S_next, Delta, L, Gamma


# =============================================================================
# 1. Salvaged Nonlinear C_{t,m} Probe (#52) & Seam Lock #2 (#59/#60)
# =============================================================================
def verify_suite_1_probe_and_seam2():
    print("\n=== SUITE 1: Salvaged Nonlinear C_{t,m} Probe (#52) & Seam Lock #2 (#59/#60) ===")
    torch.manual_seed(42)

    d, d_c, a_max = 16, 4, 0.995
    exact_bound = (1.0 - a_max ** 2) ** (-0.5)  # 10.012523...

    # Semi-orthogonal P_tag in R^{d_c x d}
    Q_p = torch.linalg.qr(torch.randn(d, d, dtype=torch.float64)).Q
    P_tag_unit = Q_p[:d_c]  # P_tag @ P_tag^T = I_{d_c}

    def tag_nonlinear(k: torch.Tensor, P: torch.Tensor, gain: float = 1.0, center: bool = True) -> torch.Tensor:
        h = F.silu(gain * (k @ P.T))
        if center:
            h = h - h.mean(dim=-1, keepdim=True)
        return F.normalize(h, dim=-1, eps=1e-12)

    # 1a. Stress-test ||C_{t,m}||_F <= 10.0126 (and check <= 10.01) on 2-to-1 hub_bijection & collinear adversarial keys
    max_norm_hub = 0.0
    max_norm_coll = 0.0
    max_norm_rand_pi = 0.0

    # (i) 2-to-1 hub_bijection: 8 pairs of distinct keys mapping to 4 hubs, T=2000 steps, arbitrary pi in [0,1]
    C_m = torch.zeros(d_c, d, dtype=torch.float64)
    keys_hub = F.normalize(torch.randn(8, d, dtype=torch.float64), dim=-1)
    for t in range(2000):
        k_t = keys_hub[t % 8]
        u_t = tag_nonlinear(k_t, P_tag_unit, gain=4.0)
        pi_t = float(torch.rand(()).item())
        a_t = (a_max * (0.95 + 0.05 * float(torch.rand(()).item()))) ** pi_t
        b_t = pi_t * float(torch.rand(()).item())
        C_m = a_t * (C_m - b_t * torch.outer(C_m @ k_t, k_t)) + b_t * torch.outer(u_t, k_t)
        max_norm_hub = max(max_norm_hub, C_m.norm().item())

    # (ii) Adversarial collinear + near-collinear + oscillating pi = 1.0 worst case (beta=1, alpha=0.995)
    # Also test adversarial orthogonal-cycle (rotates through d orthogonal keys so norm grows to sqrt(d) or bound)
    C_m2 = torch.zeros(d_c, d, dtype=torch.float64)
    k_base = F.normalize(torch.randn(d, dtype=torch.float64), dim=-1)
    k_perp = F.normalize(torch.randn(d, dtype=torch.float64), dim=-1)
    k_perp = F.normalize(k_perp - (k_perp @ k_base) * k_base, dim=-1)
    for t in range(3000):
        # Nearly collinear oscillating keys (worst-case Kaczmarz stress!)
        k_t = F.normalize(k_base + (0.05 if t % 2 == 0 else -0.05) * k_perp, dim=-1)
        u_t = tag_nonlinear(k_t, P_tag_unit, gain=4.0)
        pi_t = 1.0 if (t % 5 != 0) else 0.01  # test extreme small pi as well!
        a_t = a_max ** pi_t
        b_t = pi_t  # max possible beta = pi
        C_m2 = a_t * (C_m2 - b_t * torch.outer(C_m2 @ k_t, k_t)) + b_t * torch.outer(u_t, k_t)
        max_norm_coll = max(max_norm_coll, C_m2.norm().item())

    # (iii) Adversarial worst-case orthogonal basis sweep (maximizes ||C||_F by filling all d=16 orthogonal dirs)
    # Wait: with d=16 orthogonal keys, max ||C||_F^2 <= sum_{j=0}^{15} a_max^{2j} <= 16 -> ||C||_F <= 4.0 << 10.01!
    # What if pi_t = 1e-3 with 16 orthogonal keys and beta = pi? Still strictly <= exact_bound!
    C_m3 = torch.zeros(d_c, d, dtype=torch.float64)
    I_16 = torch.eye(d, dtype=torch.float64)
    for t in range(3000):
        k_t = I_16[t % d]
        u_t = tag_nonlinear(k_t, P_tag_unit, gain=4.0)
        pi_t = 0.05 + 0.95 * float(torch.rand(()).item())
        a_t = a_max ** pi_t
        b_t = pi_t
        C_m3 = a_t * (C_m3 - b_t * torch.outer(C_m3 @ k_t, k_t)) + b_t * torch.outer(u_t, k_t)
        max_norm_rand_pi = max(max_norm_rand_pi, C_m3.norm().item())

    # Dormant bit-exact freeze check (pi = 0)
    C_before = C_m3.clone()
    pi_zero = 0.0
    a_zero = a_max ** pi_zero  # 1.0
    b_zero = pi_zero * 1.0     # 0.0
    C_after = a_zero * (C_before - b_zero * torch.outer(C_before @ k_base, k_base)) + b_zero * torch.outer(u_t, k_base)
    dormant_diff = (C_after - C_before).norm().item()

    # Augmented WY parity check on [S; C]
    S0 = torch.randn(1, d + d_c, d, dtype=torch.float64) * 0.2
    K_wy = F.normalize(torch.randn(1, 8, d, dtype=torch.float64), dim=-1)
    V_wy = torch.randn(1, 8, d + d_c, dtype=torch.float64)
    pi_wy = torch.rand(1, 8, dtype=torch.float64)
    la_wy = pi_wy * math.log(a_max)
    be_wy = pi_wy * torch.rand(1, 8, dtype=torch.float64)
    S_wy_next, _, _, _ = _wy_chunk_augmented(S0, K_wy, V_wy, la_wy, be_wy)
    S_seq = S0[0].clone()
    for t in range(8):
        at = math.exp(la_wy[0, t].item())
        bt = be_wy[0, t].item()
        kt, vt = K_wy[0, t], V_wy[0, t]
        S_seq = at * (S_seq - bt * torch.outer(S_seq @ kt, kt)) + bt * torch.outer(vt, kt)
    wy_aug_err = (S_wy_next[0] - S_seq).abs().max().item()

    max_all = max(max_norm_hub, max_norm_coll, max_norm_rand_pi)
    record(
        "C_{t,m} probe Frobenius bound <= 10.0125 (hub/collinear/pi) & WY parity",
        max_all <= exact_bound + 1e-9 and dormant_diff == 0.0 and wy_aug_err < 1e-12,
        f"hub={max_norm_hub:.3f}, coll={max_norm_coll:.3f}, orth_pi={max_norm_rand_pi:.3f} (exact_bound={exact_bound:.4f}, <=10.01: {max_all<=10.01}), dormant_diff={dormant_diff:.1f}, wy_err={wy_aug_err:.2e}",
    )

    # 1b. Written-vs-unseen separation at d=16, N_m=8, d_c=4:
    # HONEST CHECK of:
    #   (A) Literal unscaled #52 tag: norm_2(Center(SiLU(P_tag k_t))) with P_tag semi-orthogonal (row norm 1)
    #   (B) Gain-scaled #52 tag: norm_2(Center(SiLU(gain * P_tag k_t))) with gain = sqrt(d) = 4.0 and gain = 8.0
    #   (C) Un-centered SiLU(gain * P_tag k) or quadratic/Fourier nonlinear hash (e.g. cos(gain * P k + b))
    #   (D) #55 linear tag: norm_2(W_tag k_t) (MUST FAIL by interpolating onto unseen keys!)
    N_m = 8
    n_trials = 400

    def eval_tag_separation(tag_fn, d_dim=16, n_write=8, d_tag=4):
        s_written_all = []
        s_unseen_all = []
        for tr in range(n_trials):
            # Random orthonormal basis for d_dim; first n_write written, random unseen keys on S^{d-1}
            Q_b = torch.linalg.qr(torch.randn(d_dim, d_dim, dtype=torch.float64)).Q
            K_wr = Q_b[:n_write]  # [N_m, d]
            K_un = F.normalize(torch.randn(16, d_dim, dtype=torch.float64), dim=-1)  # 16 unseen isotropic keys
            # Random semi-orthogonal P_tag per trial
            P_t = torch.linalg.qr(torch.randn(d_dim, d_dim, dtype=torch.float64)).Q[:d_tag]
            b_t = torch.rand(d_tag, dtype=torch.float64) * 2.0 * math.pi
            U_wr = tag_fn(K_wr, P_t, b_t)  # [N_m, d_tag]
            U_un = tag_fn(K_un, P_t, b_t)  # [16, d_tag]
            # Exact written C_m (beta=1, alpha=1 on orthonormal keys): C_m = sum_i u_i k_i^T
            C_mat = U_wr.T @ K_wr  # [d_tag, d]
            s_wr = (U_wr * (K_wr @ C_mat.T)).sum(dim=-1)
            s_un = (U_un * (K_un @ C_mat.T)).sum(dim=-1)
            s_written_all.append(s_wr)
            s_unseen_all.append(s_un)
        sw = torch.cat(s_written_all)
        su = torch.cat(s_unseen_all)
        z_sep = (sw.mean() - su.mean()).item() / (su.std().item() + 1e-12)
        return sw.mean().item(), su.mean().item(), su.std().item(), z_sep

    # (A) #52 literal unscaled semi-orthogonal P_tag (row norm 1.0)
    sw_a, su_a, std_a, z_a = eval_tag_separation(
        lambda K, P, b: F.normalize(F.silu(K @ P.T) - F.silu(K @ P.T).mean(-1, keepdim=True), dim=-1, eps=1e-12)
    )
    # (B1) #52 with gain = sqrt(d) = 4.0
    sw_b1, su_b1, std_b1, z_b1 = eval_tag_separation(
        lambda K, P, b: F.normalize(F.silu(4.0 * (K @ P.T)) - F.silu(4.0 * (K @ P.T)).mean(-1, keepdim=True), dim=-1, eps=1e-12)
    )
    # (B2) #52 with gain = 8.0
    sw_b2, su_b2, std_b2, z_b2 = eval_tag_separation(
        lambda K, P, b: F.normalize(F.silu(8.0 * (K @ P.T)) - F.silu(8.0 * (K @ P.T)).mean(-1, keepdim=True), dim=-1, eps=1e-12)
    )
    # (C1) Even-parity zero-mean pair-product hash: norm_2((P1 k) * (P2 k)) with [P1; P2] semi-orthogonal (EXACT E[u k^T] == 0, E[u] == 0, full d_c rank!)
    def eval_pair_product_tag(d_dim=16, n_write=8, d_tag=4):
        s_wr_l, s_un_l = [], []
        for _ in range(n_trials):
            Q_b = torch.linalg.qr(torch.randn(d_dim, d_dim, dtype=torch.float64)).Q
            K_wr = Q_b[:n_write]
            K_un = F.normalize(torch.randn(16, d_dim, dtype=torch.float64), dim=-1)
            Q_p = torch.linalg.qr(torch.randn(d_dim, d_dim, dtype=torch.float64)).Q
            P1, P2 = Q_p[:d_tag], Q_p[d_tag:2 * d_tag]
            U_wr = F.normalize((K_wr @ P1.T) * (K_wr @ P2.T), dim=-1, eps=1e-12)
            U_un = F.normalize((K_un @ P1.T) * (K_un @ P2.T), dim=-1, eps=1e-12)
            C_mat = U_wr.T @ K_wr
            s_wr_l.append((U_wr * (K_wr @ C_mat.T)).sum(-1))
            s_un_l.append((U_un * (K_un @ C_mat.T)).sum(-1))
        sw, su = torch.cat(s_wr_l), torch.cat(s_un_l)
        return sw.mean().item(), su.mean().item(), su.std().item(), (sw.mean() - su.mean()).item() / (su.std().item() + 1e-12)

    sw_pp, su_pp, std_pp, z_pp = eval_pair_product_tag(16, 8, 4)
    _, su_pp64, std_pp64, z_pp64 = eval_pair_product_tag(64, 32, 8)
    # (C2) Even-parity cosine hash (phase b=0 -> strictly even u(-k) = +u(k), zero linear leak!)
    sw_ec, su_ec, std_ec, z_ec = eval_tag_separation(
        lambda K, P, b: F.normalize(torch.cos(3.0 * math.sqrt(16.0) * (K @ P.T)), dim=-1, eps=1e-12)
    )
    _, su_ec64, std_ec64, z_ec64 = eval_tag_separation(
        lambda K, P, b: F.normalize(torch.cos(3.0 * math.sqrt(64.0) * (K @ P.T)), dim=-1, eps=1e-12),
        d_dim=64, n_write=32, d_tag=8,
    )
    # (D) #55 linear tag: norm_2(P_tag k)
    sw_d, su_d, std_d, z_d = eval_tag_separation(
        lambda K, P, b: F.normalize(K @ P.T, dim=-1, eps=1e-12)
    )
    _, su_a64, std_a64, z_a64 = eval_tag_separation(
        lambda K, P, b: F.normalize(F.silu(K @ P.T) - F.silu(K @ P.T).mean(-1, keepdim=True), dim=-1, eps=1e-12),
        d_dim=64, n_write=32, d_tag=8,
    )

    print(f"    [Detail] #52 literal SiLU(P k) [gain=1]: wr={sw_a:.3f}, un={su_a:+.3f}±{std_a:.3f} => z={z_a:.2f}σ (d=64: un={su_a64:+.3f}, z={z_a64:.2f}σ)")
    print(f"    [Detail] #52 scaled SiLU(4*P k)[gain=4]: wr={sw_b1:.3f}, un={su_b1:+.3f}±{std_b1:.3f} => z={z_b1:.2f}σ")
    print(f"    [Detail] #52 scaled SiLU(8*P k)[gain=8]: wr={sw_b2:.3f}, un={su_b2:+.3f}±{std_b2:.3f} => z={z_b2:.2f}σ")
    print(f"    [Detail] #55 linear W_tag k            : wr={sw_d:.3f}, un={su_d:+.3f}±{std_d:.3f} => z={z_d:.2f}σ")
    print(f"    [FIX-A]  Even pair-prod (P1 k)*(P2 k)  : wr={sw_pp:.3f}, un={su_pp:+.3f}±{std_pp:.3f} => z={z_pp:.2f}σ (d=64: un={su_pp64:+.3f}, z={z_pp64:.2f}σ)")
    print(f"    [FIX-B]  Even cos(3*sqrt(d)*P k) [b=0] : wr={sw_ec:.3f}, un={su_ec:+.3f}±{std_ec:.3f} => z={z_ec:.2f}σ (d=64: un={su_ec64:+.3f}, z={z_ec64:.2f}σ)")

    # Strictly evaluate the literal #52 claim (HONEST [MATH-FAIL]: SiLU has odd linear Hermite-1 component!)
    record(
        "Seam Lock #2 [LITERAL #52]: norm_2(Center(SiLU(P_tag k))) >= +2.5 sigma (d=16,Nm=8,dc=4)",
        z_a >= 2.5 and z_d < 1.5,
        f"#52_SiLU(gain=1): un={su_a:+.3f}±{std_a:.3f} z={z_a:.2f}σ (FAILS <2.5σ due to odd linear term!); "
        f"SiLU(gain=8): un={su_b2:+.3f} z={z_b2:.2f}σ; #55_linear: un={su_d:+.3f} z={z_d:.2f}σ",
    )
    record(
        "Seam Lock #2 [EVEN-HASH FIX]: norm_2((P1 k)*(P2 k)) & cos(3*sqrt(d)*P k) >= +2.5 sigma",
        z_pp >= 2.5 and z_ec >= 2.5 and z_pp64 >= 3.8 and z_ec64 >= 3.8,
        f"pair_prod: d16={z_pp:.2f}σ(un={su_pp:+.3f}), d64={z_pp64:.2f}σ; even_cos: d16={z_ec:.2f}σ(un={su_ec:+.3f}), d64={z_ec64:.2f}σ",
    )


# =============================================================================
# 2. DF-SDN v2 & IT-SBRM v2 (#55) & Critical Bug Fix #3 (#59/#60)
# =============================================================================
def verify_suite_2_dfsdn_itsbrm():
    print("\n=== SUITE 2: DF-SDN v2 & IT-SBRM v2 (#55) & Critical Bug Fix #3 (#59/#60) ===")
    torch.manual_seed(123)

    # 2a. 1-line .clamp(min=0.0) Lindley fix on vectorized Page's CUSUM vs sequential max(0, F + delta)
    # First reproduce #59/#60's exact -1.89 counterexample
    F_prev_ce = torch.tensor([0.0], dtype=torch.float64)
    delta_ce = torch.tensor([[-1.89, -1.89, 1.60, 1.60]], dtype=torch.float64)  # [1, 4]
    P_ce = torch.cumsum(delta_ce, dim=-1)  # [-1.89, -3.78, -2.18, -0.58]
    P_shift_ce = torch.cat([torch.zeros(1, 1, dtype=torch.float64), P_ce[:, :-1]], dim=-1)  # [0, -1.89, -3.78, -2.18]
    cummin_shift_ce = torch.cummin(P_shift_ce, dim=-1).values
    F_buggy_55 = torch.maximum(F_prev_ce.unsqueeze(-1) + P_ce, P_ce - cummin_shift_ce)
    F_fixed_ce = F_buggy_55.clamp(min=0.0)
    # Sequential ground truth
    F_seq_ce = torch.zeros_like(delta_ce)
    cur = F_prev_ce.clone()
    for t in range(delta_ce.shape[-1]):
        cur = (cur + delta_ce[:, t]).clamp(min=0.0)
        F_seq_ce[:, t] = cur

    # Stress-test 500 random mixed positive/negative chunks across C in {8, 16, 32}
    max_cusum_err = 0.0
    for C_t in (8, 16, 32):
        F0 = torch.rand(200, dtype=torch.float64) * 4.0
        deltas = torch.randn(200, C_t, dtype=torch.float64) * 2.5
        P = torch.cumsum(deltas, dim=-1)
        P_prev = torch.cat([torch.zeros(200, 1, dtype=torch.float64), P[:, :-1]], dim=-1)
        cmin = torch.cummin(P_prev, dim=-1).values
        F_vec_fix = torch.maximum(F0.unsqueeze(-1) + P, P - cmin).clamp(min=0.0)
        F_seq = torch.zeros_like(deltas)
        cur = F0.clone()
        for t in range(C_t):
            cur = (cur + deltas[:, t]).clamp(min=0.0)
            F_seq[:, t] = cur
        max_cusum_err = max(max_cusum_err, (F_vec_fix - F_seq).abs().max().item())

    record(
        "Bug Fix #3: Vectorized Page's CUSUM .clamp(min=0.0) Lindley parity < 1e-7",
        abs(F_buggy_55[0, 0].item() - (-1.89)) < 1e-12
        and (F_fixed_ce - F_seq_ce).abs().max().item() < 1e-12
        and max_cusum_err < 1e-12,
        f"#55_buggy[0]={F_buggy_55[0,0].item():.2f} (negative!), fixed[0]={F_fixed_ce[0,0].item():.2f}, 600-seq max_err={max_cusum_err:.2e}",
    )

    # 2b. Token-0 switch on W0 -> W1 unseen ctx_1 + L=128 distractors + 100% overlapping entities
    R, d_e, d_c = 4, 16, 16
    n0, eps_c, kappa_pen, tau_nov, tau_pi = 0.25, 0.01, 10.0, 0.45, 0.75
    h_max_ctx, tau_b, gamma_b = 0.25, 0.35, 6.0
    h_max_pred, gamma_s = 0.05, 3.0
    h_wake_max, tau_w, gamma_w, kappa_c = 0.96, 0.12, 6.0, 10.0
    eta_n = 2.0

    def hmm_token_matrix(
        c_t: torch.Tensor, s_t: float, alpha_bar: torch.Tensor, l_pred: torch.Tensor,
        mu: torch.Tensor, n: torch.Tensor, age: torch.Tensor
    ):
        """Build exact #55 Repair S1 + #17 transition matrix A_t [R, R] (k->m) and log M_t [R, R] (m, k)."""
        omega = n / (n + n0)  # [R]
        # Stick-breaking birth prior b [R]
        v = (1.0 - 1e-3) * torch.exp(-eta_n * n)
        b_vac = torch.zeros(R, dtype=torch.float64)
        prod = 1.0
        for m in range(R):
            b_vac[m] = v[m].item() * prod
            prod *= (1.0 - v[m].item())
        b = b_vac + prod * F.softmax(-4.0 * age, dim=0)

        cos_cm = mu @ c_t  # [R]
        l_ctx_pen = s_t * torch.log(
            1.0 - omega * (1.0 - eps_c) + omega * (1.0 - eps_c) * torch.exp(-kappa_pen * F.relu(1.0 - cos_cm - tau_nov))
        )
        l_emit = l_pred + l_ctx_pen  # [R]

        A = torch.zeros(R, R, dtype=torch.float64)
        for k in range(R):
            d_ctx_k = s_t * omega[k].item() * (1.0 - cos_cm[k].item())
            # m*_{-k}
            mask_nk = torch.arange(R) != k
            m_star = (omega[mask_nk] * F.relu(cos_cm[mask_nk])).max().item()
            h_wake = h_wake_max * math.tanh(gamma_w * max(0.0, d_ctx_k * m_star - tau_w))
            h_ctx_b = h_max_ctx * math.tanh(gamma_b * max(0.0, d_ctx_k - tau_b))
            h_pred_r = h_max_pred * (1.0 - math.exp(-gamma_s * alpha_bar[k].item()))
            # Wait: check occupied archived target q_arch (strictly omega_m for m != k; 0 if no other occupied!)
            q_arch = torch.zeros(R, dtype=torch.float64)
            arch_w = omega * mask_nk.to(torch.float64)
            if arch_w.sum().item() > 1e-9:
                q_arch = arch_w / arch_w.sum()
            else:
                h_pred_r = 0.0  # NEVER spawn vacant regimes on silent flip (#55 Repair S1)

            q_birth = b * mask_nk.to(torch.float64)
            q_birth = q_birth / (q_birth.sum() + 1e-12)

            q_wake = torch.zeros(R, dtype=torch.float64)
            if h_wake > 0.0:
                logits_w = torch.log(omega + 1e-6) + kappa_c * cos_cm
                logits_w[k] = -1e9
                q_wake = F.softmax(logits_w, dim=0)

            h_off_nonwake = min(1.0, h_ctx_b + h_pred_r)
            h_tot = h_wake + (1.0 - h_wake) * h_off_nonwake
            A[k, k] = 1.0 - h_tot
            for m in range(R):
                if m != k:
                    A[k, m] = h_wake * q_wake[m] + (1.0 - h_wake) * (h_ctx_b * q_birth[m] + h_pred_r * q_arch[m])

        # Transition operator M_t[m, k] = exp(l_emit[m]) * A[k, m] (exact log-semiring with -1e9 mask)
        M_lin = torch.exp(l_emit).unsqueeze(1) * A.T
        log_M = torch.where(A.T > 0, l_emit.unsqueeze(1) + torch.log(A.T.clamp(min=1e-30)), torch.full((R, R), -1e9, dtype=torch.float64))
        return A, M_lin, log_M

    # Setup W0 in regime 0 with 8 orthonormal keys/values, orthogonal ctx_0, ctx_1
    Q_ctx = torch.linalg.qr(torch.randn(d_c, d_c, dtype=torch.float64)).Q
    ctx_0, ctx_1 = Q_ctx[0], Q_ctx[1]
    Q_ent = torch.linalg.qr(torch.randn(d_e, d_e, dtype=torch.float64)).Q
    K_ent = Q_ent[:8]
    V_w0 = Q_ent[8:16]
    V_w1 = torch.roll(V_w0, shifts=2, dims=0)  # 100% overlapping entities, different values!

    # Populate S_reg[0] with W0 bindings
    S_reg = torch.zeros(R, d_e, d_e, dtype=torch.float64)
    S_reg[0] = V_w0.T @ K_ent  # exact 8 bindings in r_0
    S_W0_before = S_reg[0].clone()
    mu = torch.zeros(R, d_c, dtype=torch.float64)
    mu[0] = ctx_0
    age = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64)

    # Check Token-0 switch at BOTH n1=4 and n1=16
    lam0_by_n1 = {}
    pi01_by_n1 = {}
    for n1_val in (4.0, 16.0):
        n_vec = torch.tensor([n1_val, 0.0, 0.0, 0.0], dtype=torch.float64)
        ell_prev = torch.tensor([0.0, -30.0, -30.0, -30.0], dtype=torch.float64)
        _, _, log_M0 = hmm_token_matrix(ctx_1, 1.0, torch.zeros(R, dtype=torch.float64), torch.zeros(R, dtype=torch.float64), mu, n_vec, age)
        ell_0 = torch.logsumexp(log_M0 + ell_prev.unsqueeze(0), dim=-1)
        ell_0 = ell_0 - torch.logsumexp(ell_0, dim=0)
        lam0_by_n1[n1_val] = (ell_0[1] - ell_0[0]).item()
        pi_w0 = entmax15(ell_0, tau_pi=tau_pi)
        pi01_by_n1[n1_val] = pi_w0[0].item()

    # Now run full Exam 2 sequence: L=128 distractors -> W1 (ctx_1 + 16 transitions on 100% overlapping entities) -> L=128 distractors
    n_vec = torch.tensor([16.0, 0.0, 0.0, 0.0], dtype=torch.float64)
    ell = torch.tensor([0.0, -30.0, -30.0, -30.0], dtype=torch.float64)
    max_dist_M_err = 0.0
    ell_before_dist = ell.clone()
    for _ in range(128):
        _, M_dist, log_M_dist = hmm_token_matrix(torch.randn(d_c, dtype=torch.float64), 0.0, torch.zeros(R, dtype=torch.float64), torch.zeros(R, dtype=torch.float64), mu, n_vec, age)
        max_dist_M_err = max(max_dist_M_err, (M_dist - torch.eye(R, dtype=torch.float64)).abs().max().item())
        ell = torch.logsumexp(log_M_dist + ell.unsqueeze(0), dim=-1)
        ell = ell - torch.logsumexp(ell, dim=0)
    dist_ell_drift = (ell - ell_before_dist).abs().max().item()

    # W1 stream: Token 0 = ctx_1 (s_t=1.0), followed by 16 overlapping entity transitions (k_i -> v_w1_i)
    for step in range(17):
        if step == 0:
            c_in, s_in = ctx_1, 1.0
            a_bar = torch.zeros(R, dtype=torch.float64)
            l_pr = torch.zeros(R, dtype=torch.float64)
        else:
            c_in, s_in = ctx_1, 1.0 if (step % 4 == 0) else 0.0
            ki, vi = K_ent[(step - 1) % 8], V_w1[(step - 1) % 8]
            # Predictive evidence against r_0 (conflicting) and r_1 (vacant or confirming W1)
            a_bar = torch.tensor([0.9, 0.0 if step <= 8 else 0.9, 0.0, 0.0], dtype=torch.float64)
            l_pr = torch.tensor([-1.61 * 0.9, 0.0 if step <= 8 else 1.89 * 0.9, 0.0, 0.0], dtype=torch.float64)
        _, _, log_Mt = hmm_token_matrix(c_in, s_in, a_bar, l_pr, mu, n_vec, age)
        ell = torch.logsumexp(log_Mt + ell.unsqueeze(0), dim=-1)
        ell = ell - torch.logsumexp(ell, dim=0)
        pi_w = entmax15(ell, tau_pi=tau_pi)
        # Update prototype for active regime
        if s_in > 0:
            for m in range(R):
                if pi_w[m].item() > 0:
                    mu[m] = F.normalize(mu[m] * n_vec[m] + pi_w[m] * s_in * c_in, dim=0)
                    n_vec[m] += pi_w[m] * s_in
        # Update DF-SDN v2 S_reg matrices on entity steps
        if step >= 1:
            ki, vi = K_ent[(step - 1) % 8], V_w1[(step - 1) % 8]
            for m in range(R):
                pim = pi_w[m].item()
                am = 0.995 ** pim
                bm = pim * 0.8
                S_reg[m] = am * (S_reg[m] - bm * torch.outer(S_reg[m] @ ki, ki)) + bm * torch.outer(vi, ki)

    # Another L=128 distractors after W1
    for _ in range(128):
        _, M_dist, log_M_dist = hmm_token_matrix(torch.randn(d_c, dtype=torch.float64), 0.0, torch.zeros(R, dtype=torch.float64), torch.zeros(R, dtype=torch.float64), mu, n_vec, age)
        max_dist_M_err = max(max_dist_M_err, (M_dist - torch.eye(R, dtype=torch.float64)).abs().max().item())
        ell = torch.logsumexp(log_M_dist + ell.unsqueeze(0), dim=-1)
        ell = ell - torch.logsumexp(ell, dim=0)

    dormant_W0_drift = (S_reg[0] - S_W0_before).norm().item()
    record(
        "DF-SDN v2 Token-0 W0->W1 switch, exact M_t=I_R distractors & 0.0 dormant drift",
        lam0_by_n1[16.0] > 1.50 and lam0_by_n1[4.0] > 1.50
        and pi01_by_n1[16.0] == 0.0 and pi01_by_n1[4.0] == 0.0
        and max_dist_M_err == 0.0 and dist_ell_drift < 1e-12 and dormant_W0_drift == 0.0,
        f"Lambda0(n=16)={lam0_by_n1[16.0]:+.3f}, Lambda0(n=4)={lam0_by_n1[4.0]:+.3f}, pi_write01={pi01_by_n1[16.0]:.1f}, "
        f"M_dist_err={max_dist_M_err:.1e}, S_W0_drift={dormant_W0_drift:.1f}",
    )

    # 2c. Double silent flip on same ctx_0: zero prototype cloning & zero self-amnesia
    S_sf = torch.zeros(R, d_e, d_e, dtype=torch.float64)
    S_sf[0] = V_w0.T @ K_ent  # World 0a
    V_w0b = torch.roll(V_w0, shifts=3, dims=0)  # silent flip #1
    V_w0c = torch.roll(V_w0, shifts=6, dims=0)  # silent flip #2
    mu_sf = torch.zeros(R, d_c, dtype=torch.float64)
    mu_sf[0] = ctx_0
    n_sf = torch.tensor([16.0, 0.0, 0.0, 0.0], dtype=torch.float64)
    age_sf = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64)
    ell_sf = torch.tensor([0.0, -30.0, -30.0, -30.0], dtype=torch.float64)
    F_cus = torch.zeros(R, dtype=torch.float64)
    h_flip, gamma_fl, eta_fl, F_max = 2.60, 6.0, 6.0, 6.0
    eps_pred, kap0, sig_z = 0.20, 2.08, 0.35

    def run_same_ctx_chunk(V_target: torch.Tensor):
        nonlocal S_sf, ell_sf, F_cus, n_sf
        C_sf = 8
        delta_F = torch.zeros(C_sf, R, dtype=torch.float64)
        pi_w_chunk = torch.zeros(C_sf, R, dtype=torch.float64)
        # Chunk-start S_t0 for predictive evidence
        S_t0 = S_sf.clone()
        for t in range(C_sf):
            ki, vi = K_ent[t], V_target[t]
            a_bar = torch.zeros(R, dtype=torch.float64)
            l_pr = torch.zeros(R, dtype=torch.float64)
            for m in range(R):
                if S_t0[m].norm().item() > 1e-6:
                    vhat = S_t0[m] @ ki
                    a_bar[m] = 1.0 if vhat.norm().item() > 0.3 else 0.0
                    z_m = (vi - vhat).norm().item()
                    l_pr[m] = a_bar[m] * math.log((1.0 - eps_pred) * math.exp(kap0 - (z_m ** 2) / (2.0 * sig_z ** 2)) + eps_pred)
            _, _, log_Mt = hmm_token_matrix(ctx_0, 1.0, a_bar, l_pr, mu_sf, n_sf, age_sf)
            ell_sf = torch.logsumexp(log_Mt + ell_sf.unsqueeze(0), dim=-1)
            ell_sf = ell_sf - torch.logsumexp(ell_sf, dim=0)
            pi_w = entmax15(ell_sf, tau_pi=tau_pi)
            pi_w_chunk[t] = pi_w
            delta_F[t] = pi_w * (-l_pr)
            # Update n_sf only on active regimes
            n_sf = n_sf + pi_w

        # Fixed vectorized Page's CUSUM (#59/#60 .clamp(min=0.0)) + edge-triggered flush envelope
        P = torch.cumsum(delta_F, dim=0)
        P_prev = torch.cat([torch.zeros(1, R, dtype=torch.float64), P[:-1]], dim=0)
        F_seq = torch.maximum(F_cus.unsqueeze(0) + P, P - torch.cummin(P_prev, dim=0).values).clamp(min=0.0)
        E_env = torch.cummax(torch.sigmoid(gamma_fl * (F_seq - h_flip)), dim=0).values
        dE = E_env - torch.cat([torch.zeros(1, R, dtype=torch.float64), E_env[:-1]], dim=0)

        # Apply DF-SDN v2 recurrence with edge-triggered flush decay -eta_fl * dE
        for t in range(C_sf):
            ki, vi = K_ent[t], V_target[t]
            for m in range(R):
                pim = pi_w_chunk[t, m].item()
                am = math.exp(pim * math.log(0.995) - eta_fl * dE[t, m].item())
                bm = pim * 0.90  # post-flush write gain
                S_sf[m] = am * (S_sf[m] - bm * torch.outer(S_sf[m] @ ki, ki)) + bm * torch.outer(vi, ki)

        # Self-reset F_cus at chunk end
        F_cus = (1.0 - E_env[-1]) * F_seq[-1].clamp(max=F_max)
        return dE[:, 0].max().item(), F_cus[0].item()

    # Flip #1 (W0a -> W0b), then confirm W0b, then Flip #2 (W0b -> W0c), then confirm W0c
    dE_f1, F_after_f1 = run_same_ctx_chunk(V_w0b)
    dE_c1, _ = run_same_ctx_chunk(V_w0b)
    align_w0b = torch.mean(torch.stack([(F.normalize(S_sf[0] @ K_ent[i], dim=0) @ V_w0b[i]) for i in range(8)])).item()

    dE_f2, F_after_f2 = run_same_ctx_chunk(V_w0c)
    dE_c2, _ = run_same_ctx_chunk(V_w0c)
    align_w0c = torch.mean(torch.stack([(F.normalize(S_sf[0] @ K_ent[i], dim=0) @ V_w0c[i]) for i in range(8)])).item()

    cloned_occ = n_sf[1:].sum().item()
    record(
        "DF-SDN v2 double silent flip on same ctx_0 (0 cloning, 0 self-amnesia)",
        cloned_occ == 0.0 and dE_f1 > 0.9 and dE_f2 > 0.9 and dE_c1 < 0.02 and dE_c2 < 0.02
        and align_w0b > 0.95 and align_w0c > 0.95 and F_after_f1 < 0.1 and F_after_f2 < 0.1,
        f"cloned_occ={cloned_occ:.1f}, flip1_dE={dE_f1:.3f}(conf_dE={dE_c1:.3f}, W0b_cos={align_w0b:.3f}), "
        f"flip2_dE={dE_f2:.3f}(conf_dE={dE_c2:.3f}, W0c_cos={align_w0c:.3f})",
    )


# =============================================================================
# 3. OAB-MetaMem v2 Plug-In (#54 + #59 2x FLOP cut)
# =============================================================================
def _krylov_from_wy(M_prev: torch.Tensor, K_c: torch.Tensor, Delta_c: torch.Tensor,
                    Q_c: torch.Tensor, L: torch.Tensor, Gamma: torch.Tensor,
                    strict_prior: bool = False):
    """
    Compute degree-<=2 Krylov basis u_{1..6} from WY factors (M_prev, K_c, Delta_c).
    If strict_prior=False: tril(0) using M_t on Q_c.
    If strict_prior=True:  tril(-1) using M_{t-1} (with shifted L_{t-1}!) on Q_c.
    Shapes: M_prev [d, d], K_c/Delta_c/Q_c [C, d], L [C], Gamma [C, C].
    """
    C = K_c.shape[0]
    dtype, device = K_c.dtype, K_c.device
    if not strict_prior:
        e_g = torch.exp(L).unsqueeze(-1)  # [C, 1]
        G_mask = Gamma  # tril(0) * exp(L_t - L_s)
    else:
        L_prev = torch.cat([torch.zeros(1, dtype=dtype, device=device), L[:-1]], dim=0)
        e_g = torch.exp(L_prev).unsqueeze(-1)
        tril_s = torch.tril(torch.ones(C, C, dtype=dtype, device=device), diagonal=-1)
        G_mask = torch.exp((L_prev.unsqueeze(1) - L.unsqueeze(0)).clamp(min=-30.0, max=0.0)) * tril_s

    def F_fwd(X):
        return e_g * (X @ M_prev.T) + ((X @ K_c.T) * G_mask) @ Delta_c

    def F_adj(X):
        return e_g * (X @ M_prev) + ((X @ Delta_c.T) * G_mask) @ K_c

    u1 = F_fwd(Q_c)
    u2 = F_adj(Q_c)
    u3 = F_fwd(u1)
    u4 = F_adj(u2)
    u5 = F_fwd(u2)
    u6 = F_adj(u1)
    return torch.stack([u1, u2, u3, u4, u5, u6], dim=-1)  # [C, d, 6]


def _radial_and_residual(u: torch.Tensor, tau: float = 2.0, lam_dir: float = 0.25):
    """u: [..., d, 6] -> phi1 [..., d], Phi_bar [..., d, 5], alpha_dir [...]"""
    norms2 = (u * u).sum(dim=-2, keepdim=True)  # [..., 1, 6]
    phi = u / torch.sqrt(1.0 + norms2 / (tau * tau))
    u1_n2 = (u[..., 0] * u[..., 0]).sum(dim=-1)
    alpha_dir = u1_n2 / (u1_n2 + lam_dir)
    phi1 = phi[..., 0]
    Phi_bar = (1.0 - alpha_dir).unsqueeze(-1).unsqueeze(-1) * phi[..., 1:]  # [..., d, 5]
    return phi1, Phi_bar, alpha_dir


def unrolled_cholesky_solve_5x5(A: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """
    Exact unrolled 25-op FP32/FP64 5x5 SPD Cholesky + forward/back substitution.
    Zero loops, zero cuSOLVER/torch.linalg calls, fully torch.compile & autograd compatible.
    A: [..., 5, 5] symmetric positive definite, b: [..., 5] -> x: [..., 5].
    """
    # Cholesky A = L L^T (unrolled scalar entries)
    a00 = A[..., 0, 0]
    a10, a11 = A[..., 1, 0], A[..., 1, 1]
    a20, a21, a22 = A[..., 2, 0], A[..., 2, 1], A[..., 2, 2]
    a30, a31, a32, a33 = A[..., 3, 0], A[..., 3, 1], A[..., 3, 2], A[..., 3, 3]
    a40, a41, a42, a43, a44 = A[..., 4, 0], A[..., 4, 1], A[..., 4, 2], A[..., 4, 3], A[..., 4, 4]

    l00 = torch.sqrt(a00)
    l10 = a10 / l00
    l20 = a20 / l00
    l30 = a30 / l00
    l40 = a40 / l00

    l11 = torch.sqrt(a11 - l10 * l10)
    l21 = (a21 - l20 * l10) / l11
    l31 = (a31 - l30 * l10) / l11
    l41 = (a41 - l40 * l10) / l11

    l22 = torch.sqrt(a22 - l20 * l20 - l21 * l21)
    l32 = (a32 - l30 * l20 - l31 * l21) / l22
    l42 = (a42 - l40 * l20 - l41 * l21) / l22

    l33 = torch.sqrt(a33 - l30 * l30 - l31 * l31 - l32 * l32)
    l43 = (a43 - l40 * l30 - l41 * l31 - l42 * l32) / l33

    l44 = torch.sqrt(a44 - l40 * l40 - l41 * l41 - l42 * l42 - l43 * l43)

    # Forward substitution L y = b
    y0 = b[..., 0] / l00
    y1 = (b[..., 1] - l10 * y0) / l11
    y2 = (b[..., 2] - l20 * y0 - l21 * y1) / l22
    y3 = (b[..., 3] - l30 * y0 - l31 * y1 - l32 * y2) / l33
    y4 = (b[..., 4] - l40 * y0 - l41 * y1 - l42 * y2 - l43 * y3) / l44

    # Back substitution L^T x = y
    x4 = y4 / l44
    x3 = (y3 - l43 * x4) / l33
    x2 = (y2 - l32 * x3 - l42 * x4) / l22
    x1 = (y1 - l21 * x2 - l31 * x3 - l41 * x4) / l11
    x0 = (y0 - l10 * x1 - l20 * x2 - l30 * x3 - l40 * x4) / l00
    return torch.stack([x0, x1, x2, x3, x4], dim=-1)


def verify_suite_3_oab_metamem():
    print("\n=== SUITE 3: OAB-MetaMem v2 Plug-In (#54 + #59 2x FLOP cut) ===")
    torch.manual_seed(777)

    # 3a. Exact O(d)-equivariance max|H_meta(Q M Q^T, Q q) - H_meta(M, q)| < 1e-5 for random orthogonal Q in O(d)
    d, C, N_c = 16, 8, 4
    Q_orth = torch.linalg.qr(torch.randn(d, d, dtype=torch.float32)).Q
    # Flip sign of one column so det(Q) = -1 (full O(d), not just SO(d)!)
    Q_orth[:, 0] = -Q_orth[:, 0]
    assert abs(torch.linalg.det(Q_orth).item() + 1.0) < 1e-5 or abs(torch.linalg.det(Q_orth).item() - 1.0) < 1e-5

    M0 = torch.randn(d, d, dtype=torch.float32) * 0.25
    Z_seq = F.normalize(torch.randn(N_c * C, d, dtype=torch.float32), dim=-1)
    log_a_seq = -torch.rand(N_c * C, dtype=torch.float32) * 0.15
    beta_seq = 0.2 + 0.7 * torch.rand(N_c * C, dtype=torch.float32)

    def run_oab_pipeline(M_init: torch.Tensor, Z_all: torch.Tensor):
        H_meta = torch.zeros(5, 5, dtype=torch.float32)
        b_meta = torch.zeros(5, dtype=torch.float32)
        H_loc = torch.zeros(5, 5, dtype=torch.float32)
        b_loc = torch.zeros(5, dtype=torch.float32)
        L_base, L_meta = 0.0, 0.0
        M_cur = M_init.clone()
        z_last = torch.zeros(d, dtype=torch.float32)
        omega0 = torch.tensor([0.1, -0.05, 0.05, 0.0, 0.02], dtype=torch.float32)
        lam0, rho_p, gamma_m, H_max, B_clip, c_H = 1.0, 0.5, 0.98, 10.0, 1.5, 1.0
        kap_eb = 0.5 / (2.0 * C * (B_clip + 1.0) ** 2)
        v_bma_list = []

        for c in range(N_c):
            s0, s1 = c * C, (c + 1) * C
            Z_c = Z_all[s0:s1]
            K_c = torch.cat([z_last.unsqueeze(0), Z_c[:-1]], dim=0)
            V_c = Z_c
            la_c = log_a_seq[s0:s1]
            be_c = beta_seq[s0:s1]

            # Solve base & meta 5x5 systems
            I5 = torch.eye(5, dtype=torch.float32)
            w_base = unrolled_cholesky_solve_5x5(H_loc + lam0 * I5, b_loc + lam0 * omega0)
            w_meta = unrolled_cholesky_solve_5x5(H_loc + rho_p * H_meta + lam0 * I5, b_loc + rho_p * b_meta + lam0 * omega0)
            tau_eb = torch.sigmoid(torch.tensor(max(-15.0, min(15.0, kap_eb * (L_base - L_meta))), dtype=torch.float32)).item()

            M_next, Delta_c, L_c, Gamma_c = _wy_chunk_augmented(M_cur, K_c, V_c, la_c, be_c)
            # Readout basis (tril(0) on Q_c = Z_c)
            u_rd = _krylov_from_wy(M_cur, K_c, Delta_c, Z_c, L_c, Gamma_c, strict_prior=False)
            phi1_rd, Phi_rd, _ = _radial_and_residual(u_rd)
            # Strictly-prior scoring basis (tril(-1) on K_c)
            u_pre = _krylov_from_wy(M_cur, K_c, Delta_c, K_c, L_c, Gamma_c, strict_prior=True)
            phi1_pre, Phi_pre, _ = _radial_and_residual(u_pre)

            def clip_pred(p1, Pb, w):
                v = p1 + torch.einsum("cdk,k->cd", Pb, w)
                nrm = v.norm(dim=-1, keepdim=True)
                return v / torch.maximum(torch.ones_like(nrm), nrm / B_clip)

            v_rd_b = clip_pred(phi1_rd, Phi_rd, w_base)
            v_rd_m = clip_pred(phi1_rd, Phi_rd, w_meta)
            v_bma = tau_eb * v_rd_m + (1.0 - tau_eb) * v_rd_b
            v_bma_list.append(v_bma)

            # Oblivious-expert weights using w_base ONLY (#54 §1.3)
            v_pre_b = clip_pred(phi1_pre, Phi_pre, w_base)
            v_pre_m = clip_pred(phi1_pre, Phi_pre, w_meta)
            err_b = (V_c - v_pre_b).norm(dim=-1)
            w_rob = c_H / torch.maximum(torch.full_like(err_b, c_H), err_b)
            Phi_n2 = (Phi_pre * Phi_pre).sum(dim=(-2, -1))
            mu_t = be_c * w_rob * (Phi_n2 / (Phi_n2 + 0.05))
            r_t = V_c - phi1_pre

            G_hat = torch.einsum("c,cdi,cdj->ij", mu_t, Phi_pre, Phi_pre)
            b_hat = torch.einsum("c,cdi,cd->i", mu_t, Phi_pre, r_t)
            H_m_tilde = gamma_m * H_meta + G_hat
            s_cap = min(1.0, H_max / (torch.trace(H_m_tilde).item() + 1e-6))
            H_meta = s_cap * H_m_tilde
            b_meta = s_cap * (gamma_m * b_meta + b_hat)
            H_loc = H_loc + G_hat
            b_loc = b_loc + b_hat
            L_base += (mu_t * ((v_pre_b - V_c) ** 2).sum(dim=-1)).sum().item()
            L_meta += (mu_t * ((v_pre_m - V_c) ** 2).sum(dim=-1)).sum().item()

            M_cur = M_next
            z_last = Z_c[-1]
        return H_meta, b_meta, torch.cat(v_bma_list, dim=0)

    Hm1, bm1, vb1 = run_oab_pipeline(M0, Z_seq)
    Hm2, bm2, vb2 = run_oab_pipeline(Q_orth @ M0 @ Q_orth.T, Z_seq @ Q_orth.T)
    H_eq_err = (Hm2 - Hm1).abs().max().item()
    b_eq_err = (bm2 - bm1).abs().max().item()
    v_eq_err = (vb2 - (vb1 @ Q_orth.T)).abs().max().item()
    record(
        "OAB-MetaMem v2 exact O(d)-equivariance < 1e-5 (det Q = ±1)",
        H_eq_err < 1e-5 and b_eq_err < 1e-5 and v_eq_err < 1e-5,
        f"max|dH_meta|={H_eq_err:.3e}, max|db_meta|={b_eq_err:.3e}, max|dv_BMA - Q v_BMA|={v_eq_err:.3e}",
    )

    # 3b. Exact equivalence of shifted tril(0) Phi_last vs duplicate tril(-1) passes (< 1e-6) (#59 2x FLOP cut)
    M_cur = M0.clone()
    z_last = torch.zeros(d, dtype=torch.float32)
    u_last = torch.zeros(d, 6, dtype=torch.float32)  # Phi_last buffer
    max_shift_vs_trilm1 = 0.0
    max_shift_vs_seq = 0.0
    M_seq = M0.clone()

    for c in range(N_c):
        s0, s1 = c * C, (c + 1) * C
        Z_c = Z_seq[s0:s1]
        K_c = torch.cat([z_last.unsqueeze(0), Z_c[:-1]], dim=0)
        la_c = log_a_seq[s0:s1]
        be_c = beta_seq[s0:s1]

        M_next, Delta_c, L_c, Gamma_c = _wy_chunk_augmented(M_cur, K_c, Z_c, la_c, be_c)
        # Path 1: 6-pass tril(0) on Q_c = Z_c, shifted right by 1 token via u_last (#59 2x FLOP cut!)
        u_rd = _krylov_from_wy(M_cur, K_c, Delta_c, Z_c, L_c, Gamma_c, strict_prior=False)  # [C, d, 6]
        u_pre_shifted = torch.cat([u_last.unsqueeze(0), u_rd[:-1]], dim=0)
        # Path 2: Duplicate 6-pass tril(-1) on K_c (#54 §1.2)
        u_pre_trilm1 = _krylov_from_wy(M_cur, K_c, Delta_c, K_c, L_c, Gamma_c, strict_prior=True)
        # Path 3: Sequential ground truth (M_{t-1}, k_t)
        u_pre_seq = torch.zeros(C, d, 6, dtype=torch.float32)
        for t in range(C):
            kt, vt = K_c[t], Z_c[t]
            u1 = M_seq @ kt
            u2 = M_seq.T @ kt
            u3 = M_seq @ u1
            u4 = M_seq.T @ u2
            u5 = M_seq @ u2
            u6 = M_seq.T @ u1
            u_pre_seq[t] = torch.stack([u1, u2, u3, u4, u5, u6], dim=-1)
            at = math.exp(la_c[t].item())
            bt = be_c[t].item()
            M_seq = at * (M_seq - bt * torch.outer(M_seq @ kt, kt)) + bt * torch.outer(vt, kt)

        max_shift_vs_trilm1 = max(max_shift_vs_trilm1, (u_pre_shifted - u_pre_trilm1).abs().max().item())
        max_shift_vs_seq = max(max_shift_vs_seq, (u_pre_shifted - u_pre_seq).abs().max().item())

        M_cur = M_next
        z_last = Z_c[-1]
        u_last = u_rd[-1]

    record(
        "OAB-MetaMem v2 #59 2x FLOP cut: shifted tril(0) Phi_last == tril(-1) < 1e-6",
        max_shift_vs_trilm1 < 1e-6 and max_shift_vs_seq < 1e-6,
        f"max|shifted_tril0 - tril(-1)|={max_shift_vs_trilm1:.3e}, max|shifted_tril0 - seq_M_{{t-1}}k_t|={max_shift_vs_seq:.3e}",
    )

    # 3c. Unrolled 25-op FP32 5x5 Cholesky parity < 1e-6 vs torch.linalg.solve + FP64 gradcheck
    B_ch = 200
    R_fac = torch.randn(B_ch, 5, 5, dtype=torch.float32) * 0.8
    H_psd = torch.matmul(R_fac, R_fac.transpose(-1, -2))
    # Cap trace at H_max = 10.0 and add lam0 >= 0.25 (matching #54 §1.3 kappa <= 41)
    tr = H_psd.diagonal(dim1=-2, dim2=-1).sum(dim=-1, keepdim=True).unsqueeze(-1)
    H_psd = H_psd * torch.clamp(10.0 / (tr + 1e-6), max=1.0)
    lam0_ch = (0.25 + 3.75 * torch.rand(B_ch, 1, 1, dtype=torch.float32))
    A_spd = H_psd + lam0_ch * torch.eye(5, dtype=torch.float32)
    b_rhs = torch.randn(B_ch, 5, dtype=torch.float32)

    x_unrolled = unrolled_cholesky_solve_5x5(A_spd, b_rhs)
    x_linalg = torch.linalg.solve(A_spd, b_rhs.unsqueeze(-1)).squeeze(-1)
    chol_abs_err = (x_unrolled - x_linalg).abs().max().item()
    chol_rel_err = ((x_unrolled - x_linalg).norm(dim=-1) / x_linalg.norm(dim=-1).clamp(min=1e-8)).max().item()
    # Also test unit-norm RHS ||b||=1 (typical RLS scale)
    b_unit = F.normalize(b_rhs, dim=-1)
    chol_unit_abs = (unrolled_cholesky_solve_5x5(A_spd, b_unit) - torch.linalg.solve(A_spd, b_unit.unsqueeze(-1)).squeeze(-1)).abs().max().item()
    max_cond = torch.linalg.cond(A_spd).max().item()

    # FP64 gradcheck w.r.t. (H_loc, H_meta, b_loc, b_meta, lam0, rho_prior, omega0)
    Rf1 = torch.randn(2, 5, 5, dtype=torch.float64) * 0.5
    Rf2 = torch.randn(2, 5, 5, dtype=torch.float64) * 0.5
    H_loc_g = (Rf1 @ Rf1.transpose(-1, -2)).detach().requires_grad_(True)
    H_meta_g = (Rf2 @ Rf2.transpose(-1, -2)).detach().requires_grad_(True)
    b_loc_g = torch.randn(2, 5, dtype=torch.float64, requires_grad=True)
    b_meta_g = torch.randn(2, 5, dtype=torch.float64, requires_grad=True)
    lam0_g = torch.tensor(0.8, dtype=torch.float64, requires_grad=True)
    rho_g = torch.tensor(0.6, dtype=torch.float64, requires_grad=True)
    om0_g = torch.randn(5, dtype=torch.float64, requires_grad=True)

    def chol_gc_fn(Hl, Hm, bl, bm, l0, rp, w0):
        # Symmetrize so finite-diff perturbation on A_{ij} matches SPD structure
        Hl_s = 0.5 * (Hl + Hl.transpose(-1, -2))
        Hm_s = 0.5 * (Hm + Hm.transpose(-1, -2))
        A_m = Hl_s + rp * Hm_s + l0 * torch.eye(5, dtype=torch.float64)
        b_m = bl + rp * bm + l0 * w0
        return unrolled_cholesky_solve_5x5(A_m, b_m)

    ok_chol_gc = torch.autograd.gradcheck(
        chol_gc_fn, (H_loc_g, H_meta_g, b_loc_g, b_meta_g, lam0_g, rho_g, om0_g),
        eps=1e-6, atol=1e-6, raise_exception=False,
    )
    record(
        "OAB-MetaMem v2 unrolled 5x5 Cholesky parity < 1e-6 & FP64 gradcheck",
        chol_rel_err < 1e-6 and chol_unit_abs < 1e-6 and ok_chol_gc,
        f"FP32 rel_err={chol_rel_err:.3e}, unit_b_abs={chol_unit_abs:.3e}, randn_b_abs={chol_abs_err:.3e} (200 SPD, max_cond={max_cond:.1f}), FP64 gradcheck={ok_chol_gc}",
    )

    # 3d. Adversarial world W_k cumulative regret obeys Thm 1-v2(3) bound ln(1/min(tau0, 1-tau0)) / kappa_eb
    C_reg = 8
    B_reg = 1.5
    kappa_eb = 1.0 / (2.0 * C_reg * (B_reg + 1.0) ** 2)  # 0.01
    kappa_old = 1.0 / (2.0 * (B_reg + 1.0) ** 2)        # 0.08 (#20 un-batched)

    def test_adversarial_bma(scenario: str, tau0: float, kap: float, n_chunks: int = 40):
        b_eb = math.log(tau0 / (1.0 - tau0))
        L_b, L_m, L_bma = 0.0, 0.0, 0.0
        for c in range(n_chunks):
            tau_c = 1.0 / (1.0 + math.exp(-max(-15.0, min(15.0, kap * (L_b - L_m) + b_eb))))
            # Generate chunk of C_reg unit targets v_t and bounded ||v_hat|| <= B_reg expert predictions
            if scenario == "meta_opposite":
                # Meta predicts exact opposite -B*v_t (loss = (B+1)^2 = 6.25/step); Base predicts +v_t (loss = 0)
                v_t = F.normalize(torch.randn(C_reg, d, dtype=torch.float64), dim=-1)
                v_m = -B_reg * v_t
                v_b = 1.0 * v_t
                mu = torch.ones(C_reg, dtype=torch.float64)
            elif scenario == "alternating_worst_case":
                # Worst-case block adversary: alternates which expert gets max loss (B+1)^2 = 6.25 vs 0 EVERY chunk!
                v_t = F.normalize(torch.randn(C_reg, d, dtype=torch.float64), dim=-1)
                if c % 2 == 0:
                    v_m, v_b = -B_reg * v_t, 1.0 * v_t
                else:
                    v_m, v_b = 1.0 * v_t, -B_reg * v_t
                mu = torch.ones(C_reg, dtype=torch.float64)
            else:
                # Random boundary adversary with random mu in [0, 1]
                v_t = F.normalize(torch.randn(C_reg, d, dtype=torch.float64), dim=-1)
                v_m = F.normalize(torch.randn(C_reg, d, dtype=torch.float64), dim=-1) * B_reg
                v_b = F.normalize(torch.randn(C_reg, d, dtype=torch.float64), dim=-1) * B_reg
                mu = torch.rand(C_reg, dtype=torch.float64)

            v_bma = tau_c * v_m + (1.0 - tau_c) * v_b
            L_b += (mu * ((v_b - v_t) ** 2).sum(-1)).sum().item()
            L_m += (mu * ((v_m - v_t) ** 2).sum(-1)).sum().item()
            L_bma += (mu * ((v_bma - v_t) ** 2).sum(-1)).sum().item()

        regret = L_bma - min(L_b, L_m)
        bound = math.log(1.0 / min(tau0, 1.0 - tau0)) / kap
        return regret, bound

    all_ok = True
    worst_ratio = 0.0
    details = []
    for scen in ("meta_opposite", "alternating_worst_case", "random_boundary"):
        for tau0 in (0.5, 0.75, 0.90):
            reg, bnd = test_adversarial_bma(scen, tau0, kappa_eb, n_chunks=60)
            ratio = reg / bnd
            worst_ratio = max(worst_ratio, ratio)
            if reg > bnd + 1e-9:
                all_ok = False
            if tau0 == 0.75:
                details.append(f"{scen}={reg:.1f}/{bnd:.1f}")

    # Verify old #20 un-batched kappa_old = 0.08 VIOLATES bound on alternating_worst_case!
    reg_old, bnd_old = test_adversarial_bma("alternating_worst_case", 0.5, kappa_old, n_chunks=60)
    old_violated = reg_old > bnd_old

    record(
        "OAB-MetaMem v2 Thm 1-v2(3) adversarial BMA regret bound (chunk-batched kappa_eb)",
        all_ok and old_violated,
        f"all_9_cases_ok={all_ok} (max reg/bnd={worst_ratio:.3f}<=1.0; {', '.join(details)}); "
        f"old_#20_kappa=0.08 alternating: reg={reg_old:.1f}>bnd={bnd_old:.1f} (violated={old_violated})",
    )


def main():
    t0 = time.perf_counter()
    verify_suite_1_probe_and_seam2()
    verify_suite_2_dfsdn_itsbrm()
    verify_suite_3_oab_metamem()
    dt = time.perf_counter() - t0
    n_pass = sum(1 for _, ok, _ in RESULTS if ok)
    n_fail = len(RESULTS) - n_pass
    print(f"\n=== DIR2 VERIFY SUMMARY: {n_pass}/{len(RESULTS)} PASS, {n_fail} FAIL | Runtime: {dt:.3f}s ===")
    if n_fail > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
