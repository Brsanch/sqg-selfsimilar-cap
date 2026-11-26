#!/usr/bin/env python3
"""
Rigorous 60-digit pure-interval certification of global positivity a*(z) > 0 on ALL of [0, 1)
and non-degenerate linear free-boundary vanishing a*(z) >= 0.1867 (1 - z) for z in [0.9998, 1),
for the certified alpha = 1/2 full-plane solution of hqsw_alpha_half_certified.json.

All arithmetic stays strictly inside 60-digit mpmath.iv intervals until final outward-rounded
reporting (zero round-to-nearest float64 subtraction inside proof bounds).
"""
from __future__ import annotations

import json
from pathlib import Path
from mpmath import iv, mp

from hqsw_interval import decode, hi, lo


def eval_cheb_star_iv(a_iv: list, z_iv):
    """Exact interval Clenshaw evaluation of sum_{k=0}^N a_k T_k(2z - 1)."""
    u = iv.mpf(2) * z_iv - iv.mpf(1)
    n = len(a_iv) - 1
    b_next = iv.mpf(0)
    b_curr = iv.mpf(0)
    two_u = iv.mpf(2) * u
    for k in range(n, 0, -1):
        b_new = a_iv[k] + two_u * b_curr - b_next
        b_next = b_curr
        b_curr = b_new
    return a_iv[0] + u * b_curr - b_next


def main() -> None:
    if not __debug__:
        raise RuntimeError("verify_global_positivity.py requires assertions enabled (do not run with -O)")
    iv.dps = 60
    mp.dps = 60
    root = Path(__file__).parent
    cand = json.loads((root / "hqsw_alpha_half_candidate.json").read_text())
    cert = json.loads((root / "hqsw_alpha_half_certified.json").read_text())

    a_iv = [iv.mpf(x) for x in cand["a"]]
    N = len(a_iv) - 1
    r = iv.mpf(1) / iv.mpf(10 ** 7)  # exact rational 10^-7

    # Certified L* = mu(a*) and W0(a*) = -1 + mu(a*) * (phi0 . a*)
    L_lo = decode(cert["proof_bounds"]["L_star_lo"])
    L_hi = decode(cert["proof_bounds"]["L_star_hi"])
    L_star = iv.mpf([lo(L_lo), hi(L_hi)])

    p0_bar = iv.mpf(0)
    for k in range(N + 1):
        p0_bar += (iv.mpf(2) / (iv.pi * iv.mpf(1 - 4 * k * k))) * a_iv[k]
    p0_err = (iv.mpf(2) / iv.pi) * r
    p0_star = p0_bar + iv.mpf([-hi(p0_err), hi(p0_err)])
    W0_star = iv.mpf(-1) + L_star * p0_star
    assert lo(W0_star) > 0
    ratio_star = L_star / W0_star  # mu* / W0*
    lambda_star = W0_star / L_star  # leading eigenvalue of K a = lambda a
    a_l1 = sum(abs(x) for x in a_iv) + r

    # 1. Certify a*(z) > 0 on [0, 9998/10000] via 4000 subintervals (2000 on [0, 0.99], 2000 on [0.99, 0.9998])
    deriv_ub = sum(iv.mpf(2 * k * k) * abs(a_iv[k]) for k in range(1, N + 1))
    z_split = iv.mpf(99) / iv.mpf(100)
    z_end = iv.mpf(9998) / iv.mpf(10000)
    edges = [z_split * i / 2000 for i in range(2001)]
    edges += [z_split + (z_end - z_split) * i / 2000 for i in range(1, 2001)]

    min_a_star_iv = None
    for i in range(len(edges) - 1):
        z_mid = (edges[i] + edges[i + 1]) / 2
        half_w = (edges[i + 1] - edges[i]) / 2
        val_mid = eval_cheb_star_iv(a_iv, z_mid)
        cell_lo_iv = val_mid - deriv_ub * half_w - r
        if min_a_star_iv is None or lo(cell_lo_iv) < lo(min_a_star_iv):
            min_a_star_iv = cell_lo_iv
    assert min_a_star_iv is not None and lo(min_a_star_iv) > 6.24e-5
    print(f"CERTIFIED: min a*(z) on [0, 0.9998] >= {lo(min_a_star_iv):.10e} > 0")

    # 2. Certified lower bound on positive kernel integral over [0, 999/1000] via 5000 subintervals
    sig0 = iv.mpf(999) / iv.mpf(1000)
    M_int = 5000
    I_pos_iv = iv.mpf(0)
    for i in range(M_int):
        t0 = sig0 * i / M_int
        t1 = sig0 * (i + 1) / M_int
        z_mid = (t0 * t0 + t1 * t1) / 2
        z_hw = (t1 * t1 - t0 * t0) / 2
        a_lo_iv = eval_cheb_star_iv(a_iv, z_mid) - deriv_ub * z_hw - r
        assert lo(a_lo_iv) > 0
        k_lo_iv = iv.mpf(2) * t0 * t0 / (iv.pi * (iv.mpf(1) - t0 * t0))
        I_pos_iv += a_lo_iv * k_lo_iv * (t1 - t0)

    pos_coeff_iv = ratio_star * I_pos_iv
    print(f"CERTIFIED positive integral coeff (mu*/W0*)*I_pos >= {lo(pos_coeff_iv):.10f} * (1 - s)")

    # 3. Elementary analytic upper bound on [sig0, 1] tail for s in [sqrt(9998/10000), 1):
    #    eps = 1 - s <= eps_max = 10001 / 10^8 (rigorously verified below).
    #    int_{sig0}^1 log(1/|s-sig|) dsig <= delta * (1 + log(2/delta)) (attained at midpoint s = sig0 + delta/2).
    delta = iv.mpf(1) - sig0  # exact 1/1000
    eps_max = iv.mpf(10001) / iv.mpf(10 ** 8)
    s_min_exact = iv.sqrt(z_end)
    assert hi(iv.mpf(1) - s_min_exact) < lo(eps_max), "eps_max does not bound 1 - sqrt(0.9998)"
    s_min = iv.mpf(1) - eps_max

    C_A = ratio_star * a_l1
    phi_delta = delta * (iv.mpf(2) + iv.log(iv.mpf(1) / delta) / iv.pi)
    phi_2eps = (iv.mpf(2) * eps_max) * (iv.mpf(2) + iv.log(iv.mpf(1) / (iv.mpf(2) * eps_max)) / iv.pi)

    term1 = (phi_delta / (iv.pi * s_min)) * delta * (iv.log(iv.mpf(2)) + iv.mpf(1) + iv.log(iv.mpf(2) / delta))
    term2 = (delta * phi_delta) / iv.pi
    term3a = (iv.mpf(4) * iv.log(iv.mpf(2)) * phi_2eps) / iv.pi
    term3b = (iv.mpf(2) * delta * (iv.mpf(2) + iv.mpf(1) / iv.pi + iv.log(iv.mpf(1) / delta) / iv.pi)) / iv.pi

    tail_coeff_iv = ratio_star * C_A * (term1 + term2 + term3a + term3b)
    net_slope_s_iv = pos_coeff_iv - tail_coeff_iv
    net_slope_z_iv = net_slope_s_iv / iv.mpf(2)  # 1 - s = (1 - z)/(1 + s) >= (1 - z)/2

    print(f"CERTIFIED tail upper bound coeff <= {hi(tail_coeff_iv):.10f} * (1 - s)")
    print(f"CERTIFIED net linear lower bound: a*(s^2) >= {lo(net_slope_s_iv):.10f}*(1-s) >= {lo(net_slope_z_iv):.10f}*(1-z)")
    assert lo(net_slope_z_iv) > 0.1867

    out = {
        "status": "CERTIFIED-GLOBAL-POSITIVITY-ON-0-1",
        "min_a_star_on_0_0p9998_lo": float(lo(min_a_star_iv)),
        "pos_integral_coeff_lo": float(lo(pos_coeff_iv)),
        "tail_upper_coeff_ub": float(hi(tail_coeff_iv)),
        "net_slope_1_minus_s_lo": float(lo(net_slope_s_iv)),
        "net_slope_1_minus_z_lo": float(lo(net_slope_z_iv)),
        "ratio_mu_over_W0_lo": float(lo(ratio_star)),
        "ratio_mu_over_W0_hi": float(hi(ratio_star)),
        "W0_star_lo": float(lo(W0_star)),
        "W0_star_hi": float(hi(W0_star)),
        "lambda_star_lo": float(lo(lambda_star)),
        "lambda_star_hi": float(hi(lambda_star)),
    }
    (root / "hqsw_alpha_half_positivity.json").write_text(json.dumps(out, indent=2) + "\n")
    print("Wrote hqsw_alpha_half_positivity.json")


if __name__ == "__main__":
    main()
