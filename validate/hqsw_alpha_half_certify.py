#!/usr/bin/env python3
"""
Infinite-dimensional rational-map CAP for the full-plane 1D-gSQG self-similar
profile at alpha = 1/2 (Hou-Qin-Sire-Wu, DCDS 2026; logarithmic kernel,
c = -1, mu = L).

Working space: unweighted real Chebyshev coefficient space ell^1(N_0) on z = (x/L)^2 in [0, 1].
Key ingredients at alpha = 1/2:
  1. Exact continuum Galerkin matrix Q_{j,k} (no Lobatto aliasing):
       Q_{0,0} = 1/2,  Q_{0,k} = 0 (k odd),  Q_{0,k} = -1/(2(k^2-1)) (k >= 2 even),
       Q_{j,k} = (-1)^j * (2 Q_{0,k} - (8/pi) sum_{m=0}^{j-1} (-1)^m I_{m,k}/(2m+1))  (j >= 1),
       I_{m,k} = (1/2) * ((k+1)/((2k+2)^2 - (2m+1)^2) - (k-1)/((2k-2)^2 - (2m+1)^2)).
  2. Exact closed-form endpoint functionals:
       phi0(e_k) = 2 / (pi * (1 - 4*k^2)),
       phi1(e_0) = 1/pi,  phi1(e_1) = 1/(3*pi),
       phi1(e_k) = (1/(2*pi)) * (O_{k+1}/(k+1) - O_{k-1}/(k-1))  (k >= 2),  O_r = sum_{m=0}^{r-1} 1/(2m+1).
  3. Exact rational-map remainder:
       F(a) = c*a - c*e_0 + mu(a)*((phi0.a)*a - Q*a),  mu(a) = -c / (phi1.a),  c = -1,
       A F(a+h) = A F(a) + A DF(a) h + Bop(h, h) / (1 + beta(h)),
       beta(h) = (phi1.h) / (phi1.a),  R = A(DF(a) - c*I),  Bop(h,h) = mu*(phi0.h)*A h - beta(h)*R h.
  4. Elementary all-k continuum tail bounds (log-convexity + alternating series + telescoping sum).

All interval computations use 60-digit mpmath.iv with directed binary64 summaries and
lossless exact integer endpoint tuples (via hqsw_interval.py).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
from mpmath import iv, mp

from hqsw_interval import hi, lo, upper, lower, maximum, encode, l1, column_norms, rational_budget

if not __debug__:
    raise RuntimeError("Interval checks must run without Python -O")


# ---------------------------------------------------------------------------
# 1. Exact closed-form continuum operators at alpha = 1/2 (float64 + iv)
# ---------------------------------------------------------------------------

def build_exact_Q_phi_float(N: int):
    """Build exact continuum Q[:N+1, :N+1], phi0[:N+1], phi1[:N+1] in float64
    for candidate/preconditioner generation only (not a proof input)."""
    Q = np.zeros((N + 1, N + 1))
    phi0 = np.zeros(N + 1)
    phi1 = np.zeros(N + 1)

    # Odd harmonic numbers O_r = sum_{m=0}^{r-1} 1/(2m+1)
    O = np.zeros(N + 3)
    for r in range(1, N + 3):
        O[r] = O[r - 1] + 1.0 / (2 * r - 1)

    for k in range(N + 1):
        phi0[k] = (2.0 / np.pi) / (1.0 - 4.0 * k * k)
        if k == 0:
            phi1[k] = 1.0 / np.pi
            Q[0, k] = 0.5
        elif k == 1:
            phi1[k] = 1.0 / (3.0 * np.pi)
            Q[0, k] = 0.0
        else:
            phi1[k] = (0.5 / np.pi) * (O[k + 1] / (k + 1) - O[k - 1] / (k - 1))
            Q[0, k] = 0.0 if (k % 2 == 1) else -0.5 / (k * k - 1.0)

    # Forward recurrence for j <= k, backward alternating sum for j > k (avoids cancellation!)
    M_tail = max(4 * N + 200, 1000)
    ms_all = np.arange(M_tail, dtype=float)
    odd_all = 2.0 * ms_all + 1.0
    for k in range(N + 1):
        Imk = 0.5 * ((k + 1.0) / ((2 * k + 2.0) ** 2 - odd_all ** 2) - (k - 1.0) / ((2 * k - 2.0) ** 2 - odd_all ** 2))
        terms = ((-1.0) ** ms_all) * Imk / odd_all
        rev = np.cumsum(terms[::-1])[::-1]
        for j in range(1, N + 1):
            Q[j, k] = (8.0 / np.pi) * ((-1.0) ** j) * rev[j]
    return Q, phi0, phi1


def solve_candidate_float(N: int = 96):
    """High-precision float64 Newton solve of the exact continuum Galerkin map F_N(a) = 0."""
    Q, phi0, phi1 = build_exact_Q_phi_float(N)
    c = -1.0
    # Initial guess from (1 - z)^2 in shifted Chebyshev basis:
    # (1-z)^2 = ((1 - y)/2)^2 = (1 - 2y + y^2)/4 = (3/8) T_0 - (1/2) T_1 + (1/8) T_2
    a = np.zeros(N + 1)
    a[0] = 0.375
    a[1] = -0.5
    a[2] = 0.125
    e0 = np.zeros(N + 1)
    e0[0] = 1.0

    for _ in range(30):
        p0 = float(phi0 @ a)
        p1 = float(phi1 @ a)
        mu = -c / p1
        Qa = Q @ a
        F = (c + mu * p0) * a - c * e0 - mu * Qa
        if np.max(np.abs(F)) < 1e-15:
            break
        J = (
            (c + mu * p0) * np.eye(N + 1)
            + mu * np.outer(a, phi0)
            - mu * Q
            - (mu / p1) * np.outer(p0 * a - Qa, phi1)
        )
        a = a + np.linalg.solve(J, -F)

    p0 = float(phi0 @ a)
    p1 = float(phi1 @ a)
    mu = -c / p1
    Qa = Q @ a
    J = (
        (c + mu * p0) * np.eye(N + 1)
        + mu * np.outer(a, phi0)
        - mu * Q
        - (mu / p1) * np.outer(p0 * a - Qa, phi1)
    )
    A_G = np.linalg.inv(J)
    return a, A_G, mu


def I_mk_iv(m: int, k: int):
    """Exact interval evaluation of I_{m,k}."""
    odd2 = iv.mpf((2 * m + 1) ** 2)
    t1 = iv.mpf(k + 1) / (iv.mpf((2 * k + 2) ** 2) - odd2)
    t2 = iv.mpf(k - 1) / (iv.mpf((2 * k - 2) ** 2) - odd2)
    return (t1 - t2) / 2


def Q0k_iv(k: int):
    if k == 0:
        return iv.mpf(1) / 2
    if k % 2 == 1:
        return iv.mpf(0)
    return -iv.mpf(1) / (2 * (k * k - 1))


def build_Q_phi_iv(N: int, J_extra: int = 80):
    """
    Rigorous 60-digit interval evaluation of:
      - phi0[0..N], phi1[0..N]
      - Q[0..N+J_extra, 0..N]
    Note: for j <= k we use the exact finite forward sum (exact, no truncation!).
    For j > k we use the exact finite forward sum too — wait: at 60-digit iv precision,
    is forward sum stable for j <= N + J_extra?
    Let's check: the terms are O(1) and Q_{j,k} is O(10^-6), so 60 digits loses at most
    6 digits, leaving >50 exact digits! Even better, for j > k we can enclose via
    the exact forward sum (zero truncation error!).
    """
    iv.dps = 60
    mp.dps = 60

    O = [iv.mpf(0)] * (N + 3)
    for r in range(1, N + 3):
        O[r] = O[r - 1] + iv.mpf(1) / (2 * r - 1)

    phi0 = [iv.mpf(2) / (iv.pi * (1 - 4 * k * k)) for k in range(N + 1)]
    phi1 = []
    for k in range(N + 1):
        if k == 0:
            phi1.append(iv.mpf(1) / iv.pi)
        elif k == 1:
            phi1.append(iv.mpf(1) / (3 * iv.pi))
        else:
            phi1.append((O[k + 1] / (k + 1) - O[k - 1] / (k - 1)) / (2 * iv.pi))

    J_tot = N + J_extra
    Q_full = iv.matrix(J_tot + 1, N + 1)
    eight_over_pi = iv.mpf(8) / iv.pi

    for k in range(N + 1):
        q0 = Q0k_iv(k)
        Q_full[0, k] = q0
        acc = iv.mpf(0)
        sign_m = 1
        sign_j = -1
        for j in range(1, J_tot + 1):
            m = j - 1
            acc = acc + sign_m * I_mk_iv(m, k) / (2 * m + 1)
            Q_full[j, k] = sign_j * (2 * q0 - eight_over_pi * acc)
            sign_m = -sign_m
            sign_j = -sign_j

    return Q_full, phi0, phi1


# ---------------------------------------------------------------------------
# 2. Rigorous elementary all-k continuum tail bounds (human-verifiable!)
# ---------------------------------------------------------------------------

def tail_sum_Q_column_gt_J(k: int, J_start: int):
    """
    Rigorous interval upper bound on sum_{j >= J_start} |Q_{j,k}| for 0 <= k < J_start.
    Proof (elementary, 2 lines):
      For all m >= j >= J_start > k:
        I_{m,k} = -((2m+1)^2 + 4(k^2-1)) / (((2m+1)^2-(2k-2)^2)((2m+1)^2-(2k+2)^2)) < 0
      and |I_{m,k}|/(2m+1) is strictly decreasing in m.
      By the alternating series test:
        |Q_{j,k}| <= (8/pi) * |I_{j,k}| / (2j+1).
      Moreover, for all j >= J_start > k, writing u = 2j+1 >= 2*J_start+1 > 2k+2:
        u^2 + 4(k^2-1) < 2*u^2,
        (u^2 - (2k-2)^2) >= (u^2 - (2k+2)^2),
        (u^2 - (2k+2)^2) = u^2 * (1 - ((2k+2)/u)^2) >= u^2 * (1 - ((2k+2)/(2*J_start+1))^2).
      Hence |I_{j,k}|/(2j+1) <= C_k / (2j+1)^3 where
        C_k = 2 / (1 - ((2k+2)/(2*J_start+1))^2)^2,
      and sum_{j >= J_start} 1/(2j+1)^3 <= int_{J_start - 1/2}^inf dx / (2x+1)^3 = 1 / (16 * J_start^2).
      Wait: even tighter! Keep the exact first term (or use exact denominator ratio):
      |I_{j,k}|/(2j+1) <= ((1 + 4(k^2-1)/u_0^2) / ((1 - (2k-2)^2/u_0^2)*(1 - (2k+2)^2/u_0^2))) / (2j+1)^3
      with u_0 = 2*J_start + 1 (for k >= 1 each factor decreases in u >= u_0; for k = 0 the
      exact quotient cancels to 1/(1 - 4/u^2), which is strictly decreasing in u >= u_0).
    """
    assert J_start >= k + 1
    u0 = iv.mpf(2 * J_start + 1)
    u0_sq = u0 * u0
    num_fac = iv.mpf(1) + iv.mpf(4 * (k * k - 1)) / u0_sq
    den1 = iv.mpf(1) - iv.mpf((2 * k - 2) ** 2) / u0_sq
    den2 = iv.mpf(1) - iv.mpf((2 * k + 2) ** 2) / u0_sq
    assert lo(den1) > 0 and lo(den2) > 0
    C_k = num_fac / (den1 * den2)
    # sum_{j >= J_start} 1/(2j+1)^3 <= int_{J_start - 1}^inf dt / (2t+1)^3 = 1 / (4 * (2*J_start - 1)^2)
    sum_inv_u3 = iv.mpf(1) / (4 * iv.mpf(2 * J_start - 1) ** 2)
    return upper((iv.mpf(8) / iv.pi) * C_k * sum_inv_u3)


def tail_sum_Q_diff_gt_J(k: int, J_start: int):
    """
    Rigorous interval upper bound on sum_{j >= J_start} |Q_{j,k} - Q_{j,0}| for 1 <= k < J_start.
    Exact algebraic identity (Lean-verified):
      I_{m,0} - I_{m,k} = 4 k^2 (3 u^2 - 4(k^2 - 1)) / ((u^2 - 4)(u^2 - (2k-2)^2)(u^2 - (2k+2)^2)) > 0
    for all u = 2m+1 >= 2*J_start+1 > 2k+2.
    The product (I_{m,0} - I_{m,k}) / u is strictly positive and strictly decreasing in u >= u_0 = 2*J_start+1
    (log-derivative pairs 6u/(3u^2 - 4(k^2-1)) < 2u/(u^2 - (2k+2)^2) for all u > 2k+2, and 3u^2 - 4(k^2-1) <= 3u^2).
    By the alternating series test:
      |Q_{j,k} - Q_{j,0}| <= (8/pi) * (I_{j,0} - I_{j,k}) / (2j+1) <= (8/pi) * C_diff(k) / (2j+1)^5,
    and sum_{j >= J_start} 1/(2j+1)^5 <= int_{J_start - 1}^inf dt / (2t+1)^5 = 1 / (8 * (2*J_start - 1)^4).
    """
    assert 1 <= k < J_start
    u0 = iv.mpf(2 * J_start + 1)
    u0_sq = u0 * u0
    den0 = iv.mpf(1) - iv.mpf(4) / u0_sq
    den1 = iv.mpf(1) - iv.mpf((2 * k - 2) ** 2) / u0_sq
    den2 = iv.mpf(1) - iv.mpf((2 * k + 2) ** 2) / u0_sq
    assert lo(den0) > 0 and lo(den1) > 0 and lo(den2) > 0
    C_diff = iv.mpf(12 * k * k) / (den0 * den1 * den2)
    sum_inv_u5 = iv.mpf(1) / (8 * iv.mpf(2 * J_start - 1) ** 4)
    return upper((iv.mpf(8) / iv.pi) * C_diff * sum_inv_u5)


def all_k_Q_col_l1_bound(k_min: int):
    """
    Rigorous elementary all-k upper bound on sup_{k >= k_min} ||Q e_k||_1 (for k_min >= 10).
    Proof (every inequality elementary for all k >= k_min >= 10):
      1. j = 0: |Q_{0,k}| <= 1 / (2*(k^2 - 1)).
      2. j >= k + 1:
         For u = 2j+1 = 2k+3+2n (n >= 0), (u+2k-2)(u+2k+2) = (u+2k)^2 - 4 > u^2 + 4(k^2-1),
         so |I_{j,k}|/(2j+1) < 1 / ((2k+3)*(2n+1)*(2n+5)).
         By alternating series + telescoping sum_{n>=0} 1/((2n+1)(2n+5)) = 1/3:
           sum_{j >= k+1} |Q_{j,k}| <= 8 / (3 * pi * (2k+3)).
      3. 1 <= j <= k - 1:
         u_m = |I_{m,k}|/(2m+1) is strictly log-convex on [0, k-2] (all 4 second derivatives of
         ln u(t) are > 0 on (0, 2k-3] for k >= 2 since t^2 <= (2k-3)^2 < 4(k^2-1)).
         Hence u_m is convex (quasiconvex, valley-shaped) on {0, ..., k-2}, so for every 1 <= j <= k-1:
           |sum_{m=0}^{j-1} (-1)^m u_m| <= u_0 + u_{j-1},
           |Q_{j,k}| <= 2|Q_{0,k}| + (8/pi)*(u_0 + u_{j-1}).
         Summing over j = 1..k-1:
           sum_{j=1}^{k-1} |Q_{j,k}| <= (k-1)/(k^2-1) + (8/pi)*((k-1)*u_0 + sum_{m=0}^{k-2} u_m).
         Bounds for all k >= k_min >= 10:
           - u_0 = (4k^2-3)/(((2k-2)^2-1)((2k+2)^2-1)) <= 4k^2 / ((4(k-2)^2)*(4k^2)) = 1/(4(k-2)^2).
           - Split sum_{m=0}^{k-2} u_m at m_0 = floor(k/2):
             * 0 <= m <= m_0 (t = 2m+1 <= k+1):
               t^2 + 4(k^2-1) <= 5k^2 + 2k <= 5.2*k^2,
               (2k-2)^2 - t^2 >= (2k-2)^2 - (k+1)^2 = 3k^2 - 10k + 3 >= 2*k^2 (for k >= 10),
               (2k+2)^2 - t^2 >= (2k+2)^2 - (k+1)^2 = 3k^2 + 6k + 3 >= 3*k^2,
               so u_m <= (5.2 / (6 * k^2)) / (2m+1) <= (1 / k^2) / (2m+1).
               Summing over m = 0..m_0: sum <= (1/k^2) * (1 + (1/2)*ln(2*m_0 + 1)) <= (1 + 0.5*ln(k+1))/k^2.
             * m_0 < m <= k-2 (t = 2m+1 >= k):
               Let n = k - 2 - m >= 0, so (2k-2)-t = 2n+1, (2k+2)-t = 2n+5.
               t^2 + 4(k^2-1) < 8*k^2,
               t*((2k-2)+t)*((2k+2)+t) >= k*(3k-2)*(3k+2) = k*(9k^2 - 4) > 8*k^3 (for k >= 2).
               Hence u_m < 1 / (k*(2n+1)*(2n+5)), and sum_{n>=0} <= 1/(3*k).
      4. j = k:
         |Q_{k,k}| <= 2|Q_{0,k}| + (8/pi)*(u_0 + u_{k-2} + |I_{k-1,k}|/(2k-1)),
         with u_{k-2} < 1/(5*k) (from n=0 above) and
         |I_{k-1,k}|/(2k-1) = ((2k-1)^2 + 4(k^2-1)) / ((2k-1)*(4k-3)*(12k+3))
           = (8k^2 - 4k - 3) / (96k^3 - 96k^2 + 6k + 9)
           < 8k^2 / (48k^3 - 36k^2) = (1 / (6*k)) * (1 / (1 - 3/(4*k)))
         (valid for all k >= 2 since 96k^3 - 96k^2 + 6k + 9 > 48k^3 - 36k^2).
    Every term is strictly decreasing in k for k >= k_min >= 10, so evaluating at k = k_min bounds ALL k >= k_min!
    """
    assert k_min >= 10
    k = iv.mpf(k_min)
    eight_pi = iv.mpf(8) / iv.pi
    term_j0 = iv.mpf(1) / (2 * (k * k - 1))
    term_gt = iv.mpf(8) / (3 * iv.pi * (2 * k + 3))
    u0_ub = iv.mpf(1) / (4 * (k - 2) ** 2)
    sum_um_low = (iv.mpf(1) + iv.mpf(1) / 2 * iv.log(k + 1)) / (k * k)
    sum_um_high = iv.mpf(1) / (3 * k)
    term_le = (k - 1) / (k * k - 1) + eight_pi * ((k - 1) * u0_ub + sum_um_low + sum_um_high)
    ukm2_ub = iv.mpf(1) / (5 * k)
    ukm1_ub = iv.mpf(1) / (6 * k * (1 - iv.mpf(3) / (4 * k)))
    term_jk = iv.mpf(1) / (k * k - 1) + eight_pi * (u0_ub + ukm2_ub + ukm1_ub)
    return upper(term_j0 + term_gt + term_le + term_jk)


def all_k_phi0_tail_bound(k_min: int):
    """Exact bound: |phi0(e_k)| = 2 / (pi * (4k^2 - 1)) <= 2 / (pi * (4*k_min^2 - 1)) for all k >= k_min."""
    k = iv.mpf(k_min)
    return upper(iv.mpf(2) / (iv.pi * (4 * k * k - 1)))


def all_k_phi1_tail_bound(k_min: int):
    """Exact bound: for all k >= k_min >= 2,
      |phi1(e_k)| < O_{k-1} / (pi * (k^2 - 1)) <= (1 + (1/2)*ln(2k-1)) / (pi * (k^2 - 1)).
    Strictly decreasing in k for k >= 2."""
    assert k_min >= 2
    k = iv.mpf(k_min)
    return upper((iv.mpf(1) + iv.mpf(1) / 2 * iv.log(2 * k - 1)) / (iv.pi * (k * k - 1)))


# ---------------------------------------------------------------------------
# 3. Main rigorous interval certification pipeline
# ---------------------------------------------------------------------------

def _run(root: Path, N: int = 96, J_extra: int = 80, output: Path | None = None):
    t0 = time.time()
    iv.dps = 60
    mp.dps = 60

    # 1. Generate exact dyadic candidate & preconditioner
    a_fl, AG_fl, mu_fl = solve_candidate_float(N)
    # Save dyadic candidate and preconditioner snapshot for reproducibility
    cand_path = root / "hqsw_alpha_half_candidate.json"
    cand_path.write_text(json.dumps(dict(
        N=N,
        a=[float(x) for x in a_fl],
        AG=[[float(x) for x in row] for row in AG_fl],
        mu_float=float(mu_fl),
    ), indent=2) + "\n")

    # 2. Exact continuum interval Q[0..N+J_extra, 0..N], phi0, phi1
    t1 = time.time()
    Q_full, phi0, phi1 = build_Q_phi_iv(N, J_extra=J_extra)
    print(f"  built 60-digit exact continuum Q ({N+J_extra+1}x{N+1}) in {time.time()-t1:.2f}s", flush=True)

    c = iv.mpf(-1)
    a = iv.matrix([iv.mpf(float(x)) for x in a_fl])
    A = iv.matrix([[iv.mpf(float(x)) for x in row] for row in AG_fl])
    Q = iv.matrix(N + 1, N + 1)
    for i in range(N + 1):
        for j in range(N + 1):
            Q[i, j] = Q_full[i, j]

    p0 = sum((phi0[k] * a[k] for k in range(N + 1)), iv.mpf(0))
    d = sum((phi1[k] * a[k] for k in range(N + 1)), iv.mpf(0))
    if lo(d) <= 0:
        raise ValueError("Candidate denominator d = phi1 . a is not positively separated from zero")
    mu = -c / d
    v0 = c + mu * p0
    if lo(v0) <= 0:
        raise ValueError("v0 = c + mu*p0 is not positive")
    # Exact dyadic tail diagonal preconditioner delta
    delta = iv.mpf(hi(1 / v0))

    beta = [x / d for x in phi1]
    p = [mu * x for x in phi0]
    Qa = Q * a
    H = iv.matrix([p0 * a[i] - Qa[i] for i in range(N + 1)])
    F = iv.matrix([c * a[i] - c * int(i == 0) + mu * H[i] for i in range(N + 1)])

    J = iv.matrix(N + 1, N + 1)
    for i in range(N + 1):
        for j in range(N + 1):
            J[i, j] = c * int(i == j) + mu * (phi0[j] * a[i] + p0 * int(i == j) - Q[i, j] - beta[j] * H[i])

    AJ = A * J
    R = AJ - c * A
    Y_fin = l1(A * F)
    Z_fin = maximum(column_norms(iv.eye(N + 1) - AJ))
    An = maximum(column_norms(A))
    AH_fin = l1(A * H)
    Aa = l1(A * a)

    # Exact symmetric bilinear finite block norm Bfin
    Bfin = iv.mpf(0)
    Bpair = None
    for i in range(N + 1):
        for j in range(i, N + 1):
            bij = l1((p[i] * A[k, j] + p[j] * A[k, i] - beta[i] * R[k, j] - beta[j] * R[k, i]) / 2
                     for k in range(N + 1))
            if bij > Bfin:
                Bfin, Bpair = bij, [i, j]
    print(f"  finite interval Y_fin={hi(Y_fin):.3e}, Z_fin={hi(Z_fin):.3e}, B_fin={hi(Bfin):.6f}", flush=True)

    # 3. Continuum tail bounds (ZERO aliasing error because Q is exact continuum!)
    # Only infinite rows j >= N+1 of Q*e_k and Q*a contribute to Delta Q!
    # Wait: because Q is exact continuum (no Lobatto aliasing), the finite rows 0..N of Q
    # are EXACT! So (A Delta Q e_k) has ONLY tail rows (scaled by |delta|), NOT finite rows!
    # Let's verify: (Q_cont - Q_N) e_k has 0 in rows 0..N and Q_{j,k} in rows j >= N+1!
    # So ||A (Q_cont - Q_N) e_k||_1 = |delta| * sum_{j >= N+1} |Q_{j,k}| = |delta| * T_k!
    J_cut = N + J_extra + 1
    Tk = []
    for k in range(N + 1):
        s_mid = l1(Q_full[j, k] for j in range(N + 1, J_cut))
        s_far = tail_sum_Q_column_gt_J(k, J_cut)
        Tk.append(upper(s_mid + s_far))

    # Tail of Q*a: sum_{j >= N+1} |(Q a)_j|
    # Use exact subtraction (Q a)_j = (sum a_k) * Q_{j,0} + sum_{k=1}^N a_k (Q_{j,k} - Q_{j,0})
    # for j >= J_cut, since sum a_k = g(1) ~ 1e-16 cancels the leading O(j^-3) term!
    qa_mid = l1(
        sum((Q_full[j, k] * a[k] for k in range(N + 1)), iv.mpf(0))
        for j in range(N + 1, J_cut)
    )
    sum_a = sum((a[k] for k in range(N + 1)), iv.mpf(0))
    qa_far = upper(
        abs(sum_a) * tail_sum_Q_column_gt_J(0, J_cut)
        + sum((abs(a[k]) * tail_sum_Q_diff_gt_J(k, J_cut) for k in range(1, N + 1)), iv.mpf(0))
    )
    qa = upper(qa_mid + qa_far)

    # All-k bounds for tail columns k >= N+1
    Qtail = all_k_Q_col_l1_bound(N + 1)
    p0tail = all_k_phi0_tail_bound(N + 1)
    p1tail = all_k_phi1_tail_bound(N + 1)

    un = upper(abs(mu))
    bn = maximum(abs(x) for x in beta)
    pn = maximum(abs(x) for x in p)
    invd = upper(abs(1 / d))
    bt = upper(p1tail * invd)
    pt = upper(un * p0tail)
    de = upper(abs(delta))
    Ainf = maximum([An, de])

    # Because finite rows of Q are exact (zero aliasing), Delta Q lives purely in tail rows j >= N+1,
    # where A acts as delta * I_tail!
    Da = upper(de * qa)
    Dj = [upper(un * de * (Tk[k] + abs(beta[k]) * qa)) for k in range(N + 1)]
    Dmax = maximum(Dj)

    Y = upper(Y_fin + un * Da)
    Z0 = upper(Z_fin + Dmax)
    AH = upper(AH_fin + Da)
    diag_defect = upper(abs(1 - delta * v0))
    Z1 = upper(diag_defect + un * (p0tail * Aa + bt * AH + Ainf * Qtail))
    Z = maximum([Z0, Z1])

    Bfinite = upper(Bfin + bn * Dmax)
    Rfinite = upper(maximum(column_norms(R)) + Dmax)
    Rtail = upper(un * (abs(p0) * de + p0tail * Aa + bt * AH + Ainf * Qtail))
    Bmixed = upper((pn * de + pt * An + bn * Rtail + bt * Rfinite) / 2)
    Btail = upper(pt * de + bt * Rtail)
    B = maximum([Bfinite, Bmixed, Btail])
    kappa = maximum([bn, bt])

    print(
        f"  inf-dim bounds: Y={hi(Y):.3e}, Z0={hi(Z0):.4e}, Z1={hi(Z1):.6f}, "
        f"B={hi(B):.6f}, kappa={hi(kappa):.6f}, Qtail={hi(Qtail):.6f}",
        flush=True,
    )

    # 4. Exact rational witnesses (for Lean 4 algebraic backbone)
    witness = dict(
        Y=iv.mpf(5) / 10 ** 8,       # 5e-8
        Z=iv.mpf(46) / 100,          # 0.46
        B=iv.mpf(5),                 # 5
        kappa=iv.mpf(46) / 10,       # 4.6
    )
    for name, val in witness.items():
        got = locals()[name]
        if not hi(got) <= lo(val):
            raise AssertionError(f"{name} exceeds rational witness: {hi(got)} > {lo(val)}")

    rlo = iv.mpf(1) / 10 ** 7       # 1e-7
    rhi = iv.mpf(3) / 100           # 0.03
    checks = [rational_budget(**witness, r=r) for r in (rlo, rhi)]
    if not all(hi(q["self_mapping_ratio"]) < 1 for q in checks):
        raise AssertionError(f"Rational self-mapping/contraction witness failed: {checks}")
    proof_checks = [rational_budget(Y=Y, Z=Z, B=B, kappa=kappa, r=r) for r in (rlo, rhi)]
    if not all(hi(q["self_mapping_ratio"]) < 1 for q in proof_checks):
        raise AssertionError(f"Proof-bound self-mapping/contraction check failed: {proof_checks}")
    s_lo_hi = hi(proof_checks[0]["self_mapping_ratio"])
    s_hi_hi = hi(proof_checks[1]["self_mapping_ratio"])
    print(
        f"  proof-bound contraction ratios: "
        f"S(1e-7) <= {math.ceil(s_lo_hi * 10 ** 6) / 10 ** 6:.6f} ({s_lo_hi:.12f}), "
        f"S(0.03) <= {math.ceil(s_hi_hi * 10 ** 6) / 10 ** 6:.6f} ({s_hi_hi:.12f})",
        flush=True,
    )

    # Rigorous enclosure of support radius L* = mu(a*) on B(a, r_lo):
    # |mu(a*) - mu(a)| = |mu(a) * beta(h) / (1 + beta(h))| <= |mu| * kappa * r_lo / (1 - kappa * r_lo)
    L_err = upper(un * kappa * rlo / (1 - kappa * rlo))
    L_lo = lo(mu - L_err)
    L_hi = hi(mu + L_err)

    b_dict = dict(
        Y=Y, Z=Z, B=B, kappa=kappa, Ainf=Ainf, Z0=Z0, Z1=Z1,
        Bfinite=Bfinite, Bmixed=Bmixed, Btail=Btail,
        qa=qa, qa_mid=qa_mid, qa_far=qa_far, max_T=maximum(Tk),
        Qtail=Qtail, p0tail=p0tail, p1tail=p1tail,
        L_star_lo=iv.mpf(L_lo), L_star_hi=iv.mpf(L_hi),
    )

    data = dict(
        status="CERTIFIED",
        scope=(
            "60-digit interval-arithmetic CAP for the reduced full-plane 1D-gSQG profile map at alpha=1/2 "
            "(c=-1, mu=L) in unweighted shifted-Chebyshev space ell^1(N_0), using the exact continuum "
            "Galerkin operator Q and elementary all-k analytic tail bounds."
        ),
        alpha="1/2",
        formulation="F(a)=c*a-c*e0+mu(a)*((phi0*a)*a-Q*a), mu(a)=-c/(phi1*a), c=-1, mu=L",
        N=N,
        J_extra=J_extra,
        arithmetic="60-digit mpmath.iv exact continuum Q/phi0/phi1/F/DF/products; exact dyadic candidate/A",
        proof_bounds={k: encode(v) for k, v in b_dict.items()},
        rational_witness={k: encode(v) for k, v in witness.items()},
        summaries={k: hi(v) for k, v in b_dict.items()},
        support_radius_enclosure=dict(L_lo=L_lo, L_hi=L_hi, half_width=hi(L_err)),
        rational_remainder="Bop(h,h)/(1+beta(h)); ||Bop||<=B, ||beta||<=kappa",
        radii=dict(
            r_lo=1e-7,
            r_hi=0.03,
            r_lo_exact=[1, 10 ** 7],
            r_hi_exact=[3, 100],
            S_r_lo=s_lo_hi,
            S_r_hi=s_hi_hi,
            proof_endpoints=[{k: hi(v) for k, v in q.items()} for q in proof_checks],
            proof_endpoint_intervals=[{k: encode(v) for k, v in q.items()} for q in proof_checks],
            endpoints=[{k: hi(v) for k, v in q.items()} for q in checks],
            endpoint_intervals=[{k: encode(v) for k, v in q.items()} for q in checks],
            full_interval_reason="S(r)=Y/r+Z+(B/kappa)*((1-kappa*r)^(-2)-1) is convex; endpoint S<1 covers the entire interval",
        ),
        finite=dict(Y=hi(Y_fin), Z=hi(Z_fin), B=hi(Bfin), B_argmax=Bpair),
        auxiliary_lean_scope="algebraic identities, elementary tail inequalities, and rational endpoint inequalities",
        source_hashes={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [Path(__file__), root / "hqsw_interval.py", cand_path]
        },
        runtime=time.time() - t0,
    )

    out_path = Path(output or root / "hqsw_alpha_half_certified.json")
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(out_path)
    print(
        json.dumps(
            dict(
                status=data["status"],
                L_enclosure=data["support_radius_enclosure"],
                bounds={k: data["summaries"][k] for k in ("Y", "Z0", "Z1", "Z", "B", "kappa", "Qtail")},
                radii=dict(
                    r_lo=data["radii"]["r_lo"],
                    r_hi=data["radii"]["r_hi"],
                    S_1e_7=s_lo_hi,
                    S_0p03=s_hi_hi,
                    proof_endpoints=data["radii"]["proof_endpoints"],
                    witness_endpoints=data["radii"]["endpoints"],
                ),
                runtime=data["runtime"],
            ),
            indent=2,
        ),
        flush=True,
    )
    return data


def run(root=None, N: int = 96, J_extra: int = 80, output=None):
    root = Path(root or os.environ.get("HQSW_OUT", Path(__file__).parent))
    out_path = Path(output or root / "hqsw_alpha_half_certified.json")

    def write_status(payload):
        tmp = out_path.with_suffix(out_path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2) + "\n")
        tmp.replace(out_path)

    write_status(dict(status="RUNNING", certified=False))
    try:
        return _run(root=root, N=N, J_extra=J_extra, output=out_path)
    except Exception as exc:
        write_status(dict(status="FAILED", certified=False, error=str(exc)))
        raise


if __name__ == "__main__":
    run()
