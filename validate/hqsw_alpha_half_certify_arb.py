#!/usr/bin/env python3
"""
Independent FLINT/Arb (python-flint) ball-arithmetic cross-verification of the
alpha = 1/2 full-plane 1D-gSQG computer-assisted proof (Theorem 4 and Corollary 5).

Uses certified outward-rounded C ball arithmetic via flint.arb at 60 decimal digits
(flint.ctx.dps = 60, prec = 203 bits), with ZERO mpmath or NumPy dependencies:
  1. Independently constructs the exact zero-aliasing shifted-Chebyshev continuum
     Galerkin matrix Q_{j,k} (0 <= j <= N + J_extra, 0 <= k <= N) and closed-form
     endpoint functionals phi_0, phi_1 in flint.arb.
  2. Certifies all infinite-dimensional rational-map radii-polynomial bounds
     (Y, Z_0, Z_1, Z, B, kappa), verifies bijectivity of A (Z_fin < 1, delta != 0),
     and verifies S(1e-7) < 1 and S(0.03) < 1 (both proof bounds and rational witness).
  3. Certifies two-sided outward-rounded enclosures of L*(1/2), W0*, mu*/W0*, and
     lambda* = W0*/L*(1/2), and verifies the Hilbert-Schmidt leading-eigenvalue
     inequality 2*(lambda*)^2 > ||T||_HS^2 = 1/9 + 1/(3*pi^2).
  4. Independently certifies global positivity a*(z) > 0 on [0, 1) (4000 subintervals
     on [0, 0.9998] + 5000-subinterval positive kernel integral on [0, 0.999] +
     analytic tail bound on [0.999, 1)) and the free-boundary slope lower bound
     c_1 = -a*'(1) >= 0.1867.

Outputs lossless exact endpoint tuples and directed binary64 summaries to
validate/hqsw_alpha_half_certified_arb.json.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from pathlib import Path

import flint
from flint import arb, arb_mat

if not __debug__:
    raise RuntimeError("Ball-arithmetic checks must run without Python -O")


# ---------------------------------------------------------------------------
# 1. Certified outward-rounded FLINT/Arb helpers
# ---------------------------------------------------------------------------

def upper_arb(x: arb) -> arb:
    """Return an exact arb point >= sup(x)."""
    u = x.upper()
    assert u.is_exact() and u >= x
    return u


def lower_arb(x: arb) -> arb:
    """Return an exact arb point <= inf(x)."""
    l = x.lower()
    assert l.is_exact() and l <= x
    return l


def abs_upper_arb(x: arb) -> arb:
    """Return an exact arb point >= sup(|x|)."""
    u = x.abs_upper()
    assert u.is_exact() and u >= abs(x)
    return u


def hi_f64(x: arb) -> float:
    """Directed upward-rounded binary64 upper bound on sup(x)."""
    u = upper_arb(x)
    f = float(u)
    if math.isnan(f) or math.isinf(f):
        raise ValueError(f"Non-finite upper bound for {x}")
    while not (arb(f) >= u):
        f = math.nextafter(f, math.inf)
    assert arb(f) >= x
    return f


def lo_f64(x: arb) -> float:
    """Directed downward-rounded binary64 lower bound on inf(x)."""
    l = lower_arb(x)
    f = float(l)
    if math.isnan(f) or math.isinf(f):
        raise ValueError(f"Non-finite lower bound for {x}")
    while not (arb(f) <= l):
        f = math.nextafter(f, -math.inf)
    assert arb(f) <= x
    return f


def fmt_up(x: float, decimals: int = 6) -> str:
    """Format a float strictly rounded upward to `decimals` fixed decimal places."""
    scale = 10 ** decimals
    return f"{math.ceil(x * scale) / scale:.{decimals}f}"


def fmt_dn(x: float, decimals: int = 6) -> str:
    """Format a float strictly rounded downward to `decimals` fixed decimal places."""
    scale = 10 ** decimals
    return f"{math.floor(x * scale) / scale:.{decimals}f}"


def fmt_up_sci(x: float, sig: int = 4) -> str:
    """Format a positive float strictly rounded upward in scientific notation."""
    if x == 0.0:
        return f"{0.0:.{sig - 1}e}"
    exp = math.floor(math.log10(abs(x)))
    scale = 10.0 ** (sig - 1 - exp)
    val = math.ceil(x * scale) / scale
    return f"{val:.{sig - 1}e}"


def fmt_dn_sci(x: float, sig: int = 5) -> str:
    """Format a positive float strictly rounded downward in scientific notation."""
    if x == 0.0:
        return f"{0.0:.{sig - 1}e}"
    exp = math.floor(math.log10(abs(x)))
    scale = 10.0 ** (sig - 1 - exp)
    val = math.floor(x * scale) / scale
    return f"{val:.{sig - 1}e}"


def encode_arb(x: arb) -> dict:
    """Lossless exact dyadic endpoint encoding [[m_lo, e_lo], [m_hi, e_hi]] for m * 2^e."""
    lm, le = lower_arb(x).man_exp()
    um, ue = upper_arb(x).man_exp()
    return {"lo_man_exp": [int(lm), int(le)], "hi_man_exp": [int(um), int(ue)]}


def arb_max_upper(values) -> arb:
    """Exact arb upper bound >= max_i sup(values[i])."""
    vals = list(values)
    if not vals:
        raise ValueError("Empty sequence in arb_max_upper")
    best = upper_arb(vals[0])
    for v in vals[1:]:
        u = upper_arb(v)
        if u > best:
            best = u
    assert all(best >= v for v in vals)
    return best


def arb_l1(values) -> arb:
    """Exact arb upper bound on sum_i |values[i]|."""
    acc = arb(0)
    for v in values:
        acc += abs(v)
    return upper_arb(acc)


def column_norms_arb(mat: arb_mat) -> list[arb]:
    """Column ell^1 norms of an arb_mat (exact arb upper bounds)."""
    nrows = mat.nrows()
    ncols = mat.ncols()
    norms = []
    for j in range(ncols):
        acc = arb(0)
        for i in range(nrows):
            acc += abs(mat[i, j])
        norms.append(upper_arb(acc))
    return norms


def rational_budget_arb(Y: arb, Z: arb, B: arb, kappa: arb, r: arb) -> dict[str, arb]:
    """Certified rational-map contraction/self-mapping budget on radius-r ball."""
    if not all(x >= arb(0) for x in (Y, Z, B, kappa)):
        raise ValueError("Norm bounds must be nonnegative")
    if not (r > arb(0) and kappa * r < arb(1)):
        raise ValueError("Radius reaches denominator singularity")
    one_minus = arb(1) - kappa * r
    q = Z + B * r * (arb(2) - kappa * r) / (one_minus * one_minus)
    return {"contraction": q, "self_mapping_ratio": Y / r + q}


# ---------------------------------------------------------------------------
# 2. Exact continuum Q_{j,k}, phi_0, phi_1 and elementary all-k tail bounds
# ---------------------------------------------------------------------------

def I_mk_arb(m: int, k: int) -> arb:
    """Exact ball evaluation of I_{m,k}."""
    odd2 = arb((2 * m + 1) ** 2)
    t1 = arb(k + 1) / (arb((2 * k + 2) ** 2) - odd2)
    t2 = arb(k - 1) / (arb((2 * k - 2) ** 2) - odd2)
    return (t1 - t2) / arb(2)


def Q0k_arb(k: int) -> arb:
    if k == 0:
        return arb(1) / arb(2)
    if k % 2 == 1:
        return arb(0)
    return -arb(1) / arb(2 * (k * k - 1))


def build_Q_phi_arb(N: int, J_extra: int = 80):
    """Certified 60-digit FLINT/Arb construction of Q[0..N+J_extra, 0..N], phi0, phi1."""
    pi = arb.pi()
    O = [arb(0)] * (N + 3)
    for r in range(1, N + 3):
        O[r] = O[r - 1] + arb(1) / arb(2 * r - 1)

    phi0 = [arb(2) / (pi * arb(1 - 4 * k * k)) for k in range(N + 1)]
    phi1 = []
    for k in range(N + 1):
        if k == 0:
            phi1.append(arb(1) / pi)
        elif k == 1:
            phi1.append(arb(1) / (arb(3) * pi))
        else:
            phi1.append((O[k + 1] / arb(k + 1) - O[k - 1] / arb(k - 1)) / (arb(2) * pi))

    J_tot = N + J_extra
    Q_cols: list[list[arb]] = []
    eight_over_pi = arb(8) / pi

    for k in range(N + 1):
        col = [arb(0)] * (J_tot + 1)
        q0 = Q0k_arb(k)
        col[0] = q0
        acc = arb(0)
        sign_m = 1
        sign_j = -1
        for j in range(1, J_tot + 1):
            m = j - 1
            term = I_mk_arb(m, k) / arb(2 * m + 1)
            acc = acc + term if sign_m == 1 else acc - term
            val = arb(2) * q0 - eight_over_pi * acc
            col[j] = val if sign_j == 1 else -val
            sign_m = -sign_m
            sign_j = -sign_j
        Q_cols.append(col)

    return Q_cols, phi0, phi1


def tail_sum_Q_column_gt_J_arb(k: int, J_start: int) -> arb:
    """Certified upper bound on sum_{j >= J_start} |Q_{j,k}| for 0 <= k < J_start."""
    assert J_start >= k + 1
    u0 = arb(2 * J_start + 1)
    u0_sq = u0 * u0
    num_fac = arb(1) + arb(4 * (k * k - 1)) / u0_sq
    den1 = arb(1) - arb((2 * k - 2) ** 2) / u0_sq
    den2 = arb(1) - arb((2 * k + 2) ** 2) / u0_sq
    assert den1 > arb(0) and den2 > arb(0)
    C_k = num_fac / (den1 * den2)
    sum_inv_u3 = arb(1) / (arb(4) * arb((2 * J_start - 1) ** 2))
    return upper_arb((arb(8) / arb.pi()) * C_k * sum_inv_u3)


def tail_sum_Q_diff_gt_J_arb(k: int, J_start: int) -> arb:
    """Certified upper bound on sum_{j >= J_start} |Q_{j,k} - Q_{j,0}| for 1 <= k < J_start."""
    assert 1 <= k < J_start
    u0 = arb(2 * J_start + 1)
    u0_sq = u0 * u0
    den0 = arb(1) - arb(4) / u0_sq
    den1 = arb(1) - arb((2 * k - 2) ** 2) / u0_sq
    den2 = arb(1) - arb((2 * k + 2) ** 2) / u0_sq
    assert den0 > arb(0) and den1 > arb(0) and den2 > arb(0)
    C_diff = arb(12 * k * k) / (den0 * den1 * den2)
    sum_inv_u5 = arb(1) / (arb(8) * arb((2 * J_start - 1) ** 4))
    return upper_arb((arb(8) / arb.pi()) * C_diff * sum_inv_u5)


def all_k_Q_col_l1_bound_arb(k_min: int) -> arb:
    """Certified elementary all-k upper bound on sup_{k >= k_min} ||Q e_k||_1 (Lemma 2(3))."""
    assert k_min >= 10
    pi = arb.pi()
    k = arb(k_min)
    eight_pi = arb(8) / pi
    term_j0 = arb(1) / (arb(2) * (k * k - arb(1)))
    term_gt = arb(8) / (arb(3) * pi * (arb(2) * k + arb(3)))
    u0_ub = arb(1) / (arb(4) * (k - arb(2)) * (k - arb(2)))
    sum_um_low = (arb(1) + (k + arb(1)).log() / arb(2)) / (k * k)
    sum_um_high = arb(1) / (arb(3) * k)
    term_le = (k - arb(1)) / (k * k - arb(1)) + eight_pi * ((k - arb(1)) * u0_ub + sum_um_low + sum_um_high)
    ukm2_ub = arb(1) / (arb(5) * k)
    ukm1_ub = arb(1) / (arb(6) * k * (arb(1) - arb(3) / (arb(4) * k)))
    term_jk = arb(1) / (k * k - arb(1)) + eight_pi * (u0_ub + ukm2_ub + ukm1_ub)
    return upper_arb(term_j0 + term_gt + term_le + term_jk)


def all_k_phi0_tail_bound_arb(k_min: int) -> arb:
    """Certified bound on sup_{k >= k_min} |phi_0(e_k)|."""
    k = arb(k_min)
    return upper_arb(arb(2) / (arb.pi() * (arb(4) * k * k - arb(1))))


def all_k_phi1_tail_bound_arb(k_min: int) -> arb:
    """Certified bound on sup_{k >= k_min} |phi_1(e_k)|."""
    assert k_min >= 2
    k = arb(k_min)
    return upper_arb((arb(1) + (arb(2) * k - arb(1)).log() / arb(2)) / (arb.pi() * (k * k - arb(1))))


# ---------------------------------------------------------------------------
# 3. Shifted-Chebyshev Clenshaw evaluation (for global positivity)
# ---------------------------------------------------------------------------

def eval_cheb_star_arb(a_arb: list[arb], z_arb: arb) -> arb:
    """Certified ball Clenshaw evaluation of sum_{k=0}^N a_k T_k(2z - 1)."""
    u = arb(2) * z_arb - arb(1)
    two_u = arb(2) * u
    b_next = arb(0)
    b_curr = arb(0)
    for k in range(len(a_arb) - 1, 0, -1):
        b_new = a_arb[k] + two_u * b_curr - b_next
        b_next = b_curr
        b_curr = b_new
    return a_arb[0] + u * b_curr - b_next


# ---------------------------------------------------------------------------
# 4. Main independent FLINT/Arb certification pipeline
# ---------------------------------------------------------------------------

def run(root=None, J_extra: int = 80, output=None):
    t0 = time.time()
    flint.ctx.dps = 60
    root = Path(root or os.environ.get("HQSW_OUT", Path(__file__).parent))
    cand_path = root / "hqsw_alpha_half_candidate.json"
    cand = json.loads(cand_path.read_text())

    N = int(cand["N"])
    assert N == 96 and len(cand["a"]) == N + 1 and len(cand["AG"]) == N + 1

    # Exact dyadic conversion of binary64 candidate and preconditioner (zero rounding)
    a_list = [arb(float(x)) for x in cand["a"]]
    assert all(x.is_exact() for x in a_list)
    AG_rows = [[arb(float(x)) for x in row] for row in cand["AG"]]
    assert all(x.is_exact() for row in AG_rows for x in row)

    a_vec = arb_mat(N + 1, 1, a_list)
    A_mat = arb_mat(N + 1, N + 1, [x for row in AG_rows for x in row])

    # Step 1: Build exact continuum Q_{j,k}, phi_0, phi_1 in FLINT/Arb
    t1 = time.time()
    Q_cols, phi0, phi1 = build_Q_phi_arb(N, J_extra=J_extra)
    print(
        f"  [FLINT/Arb dps={flint.ctx.dps}, prec={flint.ctx.prec}] built continuum Q "
        f"({N + J_extra + 1}x{N + 1}) in {time.time() - t1:.2f}s",
        flush=True,
    )

    Q_mat = arb_mat(N + 1, N + 1, [Q_cols[k][j] for j in range(N + 1) for k in range(N + 1)])

    c = arb(-1)
    p0 = sum((phi0[k] * a_list[k] for k in range(N + 1)), arb(0))
    d = sum((phi1[k] * a_list[k] for k in range(N + 1)), arb(0))
    assert d > arb(0), "Denominator d = phi1 . a is not strictly positive"
    mu = -c / d
    v0 = c + mu * p0
    assert v0 > arb(0), "v0 = c + mu * p0 is not strictly positive"

    # Exact binary64 dyadic tail preconditioner delta
    delta_f64 = hi_f64(arb(1) / v0)
    delta = arb(delta_f64)
    assert delta.is_exact() and delta > arb(0)

    beta = [x / d for x in phi1]
    p_vec = [mu * x for x in phi0]
    Qa_vec = Q_mat * a_vec
    H_list = [p0 * a_list[i] - Qa_vec[i, 0] for i in range(N + 1)]
    H_vec = arb_mat(N + 1, 1, H_list)
    F_vec = arb_mat(
        N + 1,
        1,
        [c * a_list[i] - (c if i == 0 else arb(0)) + mu * H_list[i] for i in range(N + 1)],
    )

    J_entries = []
    for i in range(N + 1):
        for j in range(N + 1):
            diag = arb(1) if i == j else arb(0)
            J_entries.append(
                c * diag + mu * (phi0[j] * a_list[i] + p0 * diag - Q_cols[j][i] - beta[j] * H_list[i])
            )
    J_mat = arb_mat(N + 1, N + 1, J_entries)

    AJ_mat = A_mat * J_mat
    R_mat = AJ_mat - A_mat * c  # AJ - c * A
    I_mat = arb_mat(N + 1, N + 1, [arb(1) if i == j else arb(0) for i in range(N + 1) for j in range(N + 1)])

    AF_vec = A_mat * F_vec
    AH_vec = A_mat * H_vec
    Aa_vec = A_mat * a_vec

    Y_fin = arb_l1(AF_vec[i, 0] for i in range(N + 1))
    Z_fin = arb_max_upper(column_norms_arb(I_mat - AJ_mat))
    assert Z_fin < arb(1), f"A_G is not certified invertible: Z_fin = {Z_fin}"
    An = arb_max_upper(column_norms_arb(A_mat))
    AH_fin = arb_l1(AH_vec[i, 0] for i in range(N + 1))
    Aa = arb_l1(Aa_vec[i, 0] for i in range(N + 1))

    # Extract columns of A_mat and R_mat as lists for fast exact B_fin scan
    A_cols = [[A_mat[k, j] for k in range(N + 1)] for j in range(N + 1)]
    R_cols = [[R_mat[k, j] for k in range(N + 1)] for j in range(N + 1)]
    half = arb(1) / arb(2)

    B_fin = arb(0)
    B_pair = [0, 0]
    for i in range(N + 1):
        pi_i = p_vec[i]
        bi_i = beta[i]
        Ai = A_cols[i]
        Ri = R_cols[i]
        for j in range(i, N + 1):
            pi_j = p_vec[j]
            bi_j = beta[j]
            Aj = A_cols[j]
            Rj = R_cols[j]
            acc = arb(0)
            for k in range(N + 1):
                acc += abs((pi_i * Aj[k] + pi_j * Ai[k] - bi_i * Rj[k] - bi_j * Ri[k]) * half)
            bij = upper_arb(acc)
            if bij > B_fin:
                B_fin = bij
                B_pair = [i, j]

    print(
        f"  [FLINT/Arb] finite: Y_fin <= {fmt_up_sci(hi_f64(Y_fin), 4)}, "
        f"Z_fin <= {fmt_up_sci(hi_f64(Z_fin), 4)}, B_fin <= {fmt_up(hi_f64(B_fin), 6)}",
        flush=True,
    )

    # Step 2: Continuum tail bounds (zero Lobatto aliasing)
    J_cut = N + J_extra + 1
    Tk = []
    for k in range(N + 1):
        s_mid = arb_l1(Q_cols[k][j] for j in range(N + 1, J_cut))
        s_far = tail_sum_Q_column_gt_J_arb(k, J_cut)
        Tk.append(upper_arb(s_mid + s_far))

    qa_mid = arb_l1(
        sum((Q_cols[k][j] * a_list[k] for k in range(N + 1)), arb(0))
        for j in range(N + 1, J_cut)
    )
    sum_a = sum(a_list, arb(0))
    qa_far = upper_arb(
        abs(sum_a) * tail_sum_Q_column_gt_J_arb(0, J_cut)
        + sum((abs(a_list[k]) * tail_sum_Q_diff_gt_J_arb(k, J_cut) for k in range(1, N + 1)), arb(0))
    )
    qa = upper_arb(qa_mid + qa_far)

    Qtail = all_k_Q_col_l1_bound_arb(N + 1)
    p0tail = all_k_phi0_tail_bound_arb(N + 1)
    p1tail = all_k_phi1_tail_bound_arb(N + 1)

    un = abs_upper_arb(mu)
    bn = arb_max_upper(abs(x) for x in beta)
    pn = arb_max_upper(abs(x) for x in p_vec)
    invd = abs_upper_arb(arb(1) / d)
    bt = upper_arb(p1tail * invd)
    pt = upper_arb(un * p0tail)
    de = abs_upper_arb(delta)
    Ainf = arb_max_upper([An, de])

    Da = upper_arb(de * qa)
    Dj = [upper_arb(un * de * (Tk[k] + abs(beta[k]) * qa)) for k in range(N + 1)]
    Dmax = arb_max_upper(Dj)

    Y = upper_arb(Y_fin + un * Da)
    Z0 = upper_arb(Z_fin + Dmax)
    AH = upper_arb(AH_fin + Da)
    diag_defect = abs_upper_arb(arb(1) - delta * v0)
    Z1 = upper_arb(diag_defect + un * (p0tail * Aa + bt * AH + Ainf * Qtail))
    Z = arb_max_upper([Z0, Z1])

    Bfinite = upper_arb(B_fin + bn * Dmax)
    Rfinite = upper_arb(arb_max_upper(column_norms_arb(R_mat)) + Dmax)
    Rtail = upper_arb(un * (abs(p0) * de + p0tail * Aa + bt * AH + Ainf * Qtail))
    Bmixed = upper_arb((pn * de + pt * An + bn * Rtail + bt * Rfinite) * half)
    Btail = upper_arb(pt * de + bt * Rtail)
    B = arb_max_upper([Bfinite, Bmixed, Btail])
    kappa = arb_max_upper([bn, bt])

    print(
        f"  [FLINT/Arb] inf-dim: Y <= {fmt_up_sci(hi_f64(Y), 5)}, Z0 <= {fmt_up_sci(hi_f64(Z0), 5)}, "
        f"Z1 <= {fmt_up(hi_f64(Z1), 6)}, B <= {fmt_up(hi_f64(B), 6)}, kappa <= {fmt_up(hi_f64(kappa), 6)}, "
        f"Qtail <= {fmt_up(hi_f64(Qtail), 6)}",
        flush=True,
    )

    # Step 3: Verify rational witnesses and S(1e-7) < 1, S(0.03) < 1
    witness = {
        "Y": arb(5) / arb(10 ** 8),
        "Z": arb(46) / arb(100),
        "B": arb(5),
        "kappa": arb(46) / arb(10),
    }
    bounds_map = {"Y": Y, "Z": Z, "B": B, "kappa": kappa}
    for name, w_val in witness.items():
        assert bounds_map[name] <= w_val, f"{name} exceeds rational witness: {bounds_map[name]} > {w_val}"

    r_lo = arb(1) / arb(10 ** 7)
    r_hi = arb(3) / arb(100)

    proof_lo = rational_budget_arb(Y=Y, Z=Z, B=B, kappa=kappa, r=r_lo)
    proof_hi = rational_budget_arb(Y=Y, Z=Z, B=B, kappa=kappa, r=r_hi)
    wit_lo = rational_budget_arb(**witness, r=r_lo)
    wit_hi = rational_budget_arb(**witness, r=r_hi)

    assert proof_lo["self_mapping_ratio"] < arb(1), f"S(1e-7) failed: {proof_lo}"
    assert proof_hi["self_mapping_ratio"] < arb(1), f"S(0.03) failed: {proof_hi}"
    assert wit_lo["self_mapping_ratio"] < arb(1), f"Witness S(1e-7) failed: {wit_lo}"
    assert wit_hi["self_mapping_ratio"] < arb(1), f"Witness S(0.03) failed: {wit_hi}"

    s_lo_hi = hi_f64(proof_lo["self_mapping_ratio"])
    s_hi_hi = hi_f64(proof_hi["self_mapping_ratio"])
    print(
        f"  [FLINT/Arb] contraction ratios: "
        f"S(1e-7) <= {math.ceil(s_lo_hi * 10 ** 6) / 10 ** 6:.6f} ({s_lo_hi:.12f}), "
        f"S(0.03) <= {math.ceil(s_hi_hi * 10 ** 6) / 10 ** 6:.6f} ({s_hi_hi:.12f})",
        flush=True,
    )

    # Step 4: Certified enclosures of L*(1/2), W0*, mu*/W0*, lambda*, and HS leading-eigenvalue gap
    L_err = upper_arb(un * kappa * r_lo / (arb(1) - kappa * r_lo))
    L_star = (mu - L_err).union(mu + L_err)
    L_lo = lo_f64(L_star)
    L_hi = hi_f64(L_star)

    pi = arb.pi()
    p0_err = upper_arb((arb(2) / pi) * r_lo)
    p0_star = (p0 - p0_err).union(p0 + p0_err)
    W0_star = arb(-1) + L_star * p0_star
    assert W0_star > arb(0), f"W0_star not certified positive: {W0_star}"
    ratio_star = L_star / W0_star
    lambda_star = W0_star / L_star

    # Hilbert-Schmidt leading-eigenvalue certificate: 2 * (lambda*)^2 > ||T||_HS^2 = 1/9 + 1/(3*pi^2)
    hs_norm_sq = arb(1) / arb(9) + arb(1) / (arb(3) * pi * pi)
    two_lam_sq = arb(2) * lambda_star * lambda_star
    assert two_lam_sq > hs_norm_sq, f"HS leading-eigenvalue gap failed: {two_lam_sq} <= {hs_norm_sq}"

    print(
        f"  [FLINT/Arb] L*(1/2) in [{fmt_dn(L_lo, 8)}, {fmt_up(L_hi, 8)}] "
        f"(half-width <= {fmt_up_sci(hi_f64(L_err), 4)})",
        flush=True,
    )
    print(
        f"  [FLINT/Arb] W0* in [{fmt_dn(lo_f64(W0_star), 6)}, {fmt_up(hi_f64(W0_star), 6)}], "
        f"lambda* in [{fmt_dn(lo_f64(lambda_star), 8)}, {fmt_up(hi_f64(lambda_star), 8)}]",
        flush=True,
    )
    print(
        f"  [FLINT/Arb] HS leading-eigenvalue check: "
        f"2*(lambda*)^2 >= {fmt_dn(lo_f64(two_lam_sq), 8)} > ||T||_HS^2 <= {fmt_up(hi_f64(hs_norm_sq), 8)}",
        flush=True,
    )

    # Step 5: Independent global positivity on [0, 1) and slope c_1 >= 0.1867 (Corollary 5(3)-(4))
    a_l1 = upper_arb(sum((abs(x) for x in a_list), arb(0)) + r_lo)
    deriv_ub = upper_arb(sum((arb(2 * k * k) * abs(a_list[k]) for k in range(1, N + 1)), arb(0)))

    z_split = arb(99) / arb(100)
    z_end = arb(9998) / arb(10000)
    edges = [z_split * arb(i) / arb(2000) for i in range(2001)]
    edges += [z_split + (z_end - z_split) * arb(i) / arb(2000) for i in range(1, 2001)]

    min_a_star_lo: arb | None = None
    for i in range(len(edges) - 1):
        z_mid = (edges[i] + edges[i + 1]) * half
        half_w = (edges[i + 1] - edges[i]) * half
        val_mid = eval_cheb_star_arb(a_list, z_mid)
        cell_lo = lower_arb(val_mid - deriv_ub * half_w - r_lo)
        if min_a_star_lo is None or cell_lo < min_a_star_lo:
            min_a_star_lo = cell_lo
    assert min_a_star_lo is not None and min_a_star_lo > arb(624) / arb(10 ** 7)
    print(
        f"  [FLINT/Arb] min a*(z) on [0, 0.9998] >= {fmt_dn_sci(lo_f64(min_a_star_lo), 6)} > 0",
        flush=True,
    )

    # 5000-subinterval positive kernel integral on [0, 0.999]
    sig0 = arb(999) / arb(1000)
    M_int = 5000
    I_pos = arb(0)
    for i in range(M_int):
        t0_s = sig0 * arb(i) / arb(M_int)
        t1_s = sig0 * arb(i + 1) / arb(M_int)
        z_mid = (t0_s * t0_s + t1_s * t1_s) * half
        z_hw = (t1_s * t1_s - t0_s * t0_s) * half
        a_lo = lower_arb(eval_cheb_star_arb(a_list, z_mid) - deriv_ub * z_hw - r_lo)
        assert a_lo > arb(0), f"Non-positive subinterval in positive kernel integral at i={i}"
        k_lo = (arb(2) * t0_s * t0_s) / (pi * (arb(1) - t0_s * t0_s))
        I_pos += a_lo * k_lo * (t1_s - t0_s)

    pos_coeff = ratio_star * I_pos
    assert pos_coeff > arb(0)

    # Analytic upper bound on [0.999, 1] tail for s in [sqrt(0.9998), 1)
    tail_len = arb(1) - sig0  # exact 1/1000
    eps_max = arb(10001) / arb(10 ** 8)
    s_min_exact = z_end.sqrt()
    assert arb(1) - s_min_exact < eps_max, "eps_max does not strictly bound 1 - sqrt(0.9998)"
    s_min = arb(1) - eps_max

    C_A = ratio_star * a_l1
    ln2 = arb(2).log()
    phi_tail = tail_len * (arb(2) + (arb(1) / tail_len).log() / pi)
    phi_2eps = (arb(2) * eps_max) * (arb(2) + (arb(1) / (arb(2) * eps_max)).log() / pi)

    term1 = (phi_tail / (pi * s_min)) * tail_len * (ln2 + arb(1) + (arb(2) / tail_len).log())
    term2 = (tail_len * phi_tail) / pi
    term3a = (arb(4) * ln2 * phi_2eps) / pi
    term3b = (arb(2) * tail_len * (arb(2) + arb(1) / pi + (arb(1) / tail_len).log() / pi)) / pi

    tail_coeff = ratio_star * C_A * (term1 + term2 + term3a + term3b)
    net_slope_s = pos_coeff - tail_coeff
    net_slope_z = net_slope_s * half  # 1 - s = (1 - z)/(1 + s) >= (1 - z)/2
    assert net_slope_z > arb(1867) / arb(10000), f"Slope bound failed: {net_slope_z}"

    print(
        f"  [FLINT/Arb] pos_coeff >= {fmt_dn(lo_f64(pos_coeff), 6)}, "
        f"tail_coeff <= {fmt_up(hi_f64(tail_coeff), 6)}, "
        f"c_1 = -a*'(1) >= {fmt_dn(lo_f64(net_slope_z), 6)} >= 0.1867",
        flush=True,
    )

    elapsed = time.time() - t0
    b_dict = {
        "Y": Y,
        "Z": Z,
        "B": B,
        "kappa": kappa,
        "Ainf": Ainf,
        "Z0": Z0,
        "Z1": Z1,
        "Bfinite": Bfinite,
        "Bmixed": Bmixed,
        "Btail": Btail,
        "qa": qa,
        "qa_mid": qa_mid,
        "qa_far": qa_far,
        "max_T": arb_max_upper(Tk),
        "Qtail": Qtail,
        "p0tail": p0tail,
        "p1tail": p1tail,
    }

    data = {
        "status": "CERTIFIED",
        "backend": {
            "library": "python-flint (FLINT/Arb C ball arithmetic)",
            "python_flint_version": flint.__version__,
            "dps": flint.ctx.dps,
            "prec_bits": flint.ctx.prec,
            "mpmath_used": False,
        },
        "alpha": "1/2",
        "N": N,
        "J_extra": J_extra,
        "finite": {
            "Y": hi_f64(Y_fin),
            "Z": hi_f64(Z_fin),
            "B": hi_f64(B_fin),
            "B_argmax": B_pair,
        },
        "summaries": {k: hi_f64(v) for k, v in b_dict.items()},
        "exact_endpoints": {k: encode_arb(v) for k, v in b_dict.items()},
        "radii": {
            "r_lo": 1e-7,
            "r_hi": 0.03,
            "S_r_lo": s_lo_hi,
            "S_r_hi": s_hi_hi,
            "contraction_r_lo": hi_f64(proof_lo["contraction"]),
            "contraction_r_hi": hi_f64(proof_hi["contraction"]),
            "witness_S_r_lo": hi_f64(wit_lo["self_mapping_ratio"]),
            "witness_S_r_hi": hi_f64(wit_hi["self_mapping_ratio"]),
        },
        "enclosures": {
            "L_star_lo": L_lo,
            "L_star_hi": L_hi,
            "L_star_half_width": hi_f64(L_err),
            "W0_star_lo": lo_f64(W0_star),
            "W0_star_hi": hi_f64(W0_star),
            "ratio_mu_over_W0_lo": lo_f64(ratio_star),
            "ratio_mu_over_W0_hi": hi_f64(ratio_star),
            "lambda_star_lo": lo_f64(lambda_star),
            "lambda_star_hi": hi_f64(lambda_star),
            "hs_norm_sq_ub": hi_f64(hs_norm_sq),
            "two_lambda_star_sq_lo": lo_f64(two_lam_sq),
        },
        "positivity_and_slope": {
            "status": "CERTIFIED-GLOBAL-POSITIVITY-ON-0-1",
            "min_a_star_on_0_0p9998_lo": lo_f64(min_a_star_lo),
            "pos_integral_coeff_lo": lo_f64(pos_coeff),
            "tail_upper_coeff_ub": hi_f64(tail_coeff),
            "net_slope_1_minus_s_lo": lo_f64(net_slope_s),
            "net_slope_1_minus_z_lo": lo_f64(net_slope_z),
            "deriv_ub": hi_f64(deriv_ub),
        },
        "source_hashes": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [Path(__file__), cand_path]
        },
        "runtime": elapsed,
    }

    out_path = Path(output or root / "hqsw_alpha_half_certified_arb.json")
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(out_path)

    print("CERTIFIED (FLINT/Arb independent cross-verification complete)", flush=True)
    print(f"Wrote {out_path.name} in {elapsed:.2f}s", flush=True)
    return data


if __name__ == "__main__":
    run()
