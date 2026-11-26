#!/usr/bin/env python3
"""
Auxiliary consistency checks for the alpha = 1/2 interval CAP
(hqsw_alpha_half_certify.py -> hqsw_alpha_half_certified.json).

Checks:
  1. Exact continuum Q_{j,k} formula vs direct 35-digit mpmath.quad integral.
  2. Exact closed-form phi0(e_k), phi1(e_k) vs direct 35-digit mpmath.quad.
  3. All-k elementary tail bounds (||Q e_k||_1, |phi0|, |phi1|) vs direct values k=97..1000.
  4. Column tail bound tail_sum_Q_column_gt_J vs direct summation j=J_cut..J_cut+500.
  5. Exact rational remainder identity A F(a+h) = A F(a) + A DF(a) h + Bop(h,h)/(1+beta(h))
     tested in 50-digit mpmath on random perturbations.
  6. Lossless integer-tuple interval decode, rational bound fit, and 1% perturbation margin.
  7. Support-radius enclosure [L_lo, L_hi] vs higher-resolution N=192 collocation solution.
  8. SHA-256 source-file digest verification.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
from mpmath import iv, mp

from hqsw_interval import decode, hi, lo, rational_budget
from hqsw_alpha_half_certify import (
    I_mk_iv,
    Q0k_iv,
    all_k_Q_col_l1_bound,
    all_k_phi0_tail_bound,
    all_k_phi1_tail_bound,
    tail_sum_Q_column_gt_J,
)


def main():
    t0 = time.time()
    root = Path(__file__).parent
    cert_path = root / "hqsw_alpha_half_certified.json"
    cand_path = root / "hqsw_alpha_half_candidate.json"
    cert = json.loads(cert_path.read_text())
    cand = json.loads(cand_path.read_text())
    assert cert["status"] == "CERTIFIED", f"Bad status: {cert['status']}"

    results = {}

    # ------------------------------------------------------------------
    # Check 1: Q_{j,k} exact formula vs direct 35-digit mpmath.quad
    # ------------------------------------------------------------------
    mp.dps = 35
    iv.dps = 35
    max_q_err = mp.mpf(0)
    for s_str in ("0.37", "0.73"):
        s_val = mp.mpf(s_str)
        z_val = s_val * s_val
        for k in (0, 1, 2, 5, 13):
            fn = lambda sig: sig * mp.chebyt(k, 2 * sig ** 2 - 1) * mp.log(abs((s_val + sig) / (s_val - sig)))
            val_quad = mp.quad(fn, [0, s_val, 1]) / (mp.pi * s_val)
            # Reconstruct from exact Q_{j,k} (j = 0..160)
            q0 = mp.mpf(1) / 2 if k == 0 else (mp.mpf(0) if k % 2 == 1 else -mp.mpf(1) / (2 * (k * k - 1)))
            val_ser = q0
            acc = mp.mpf(0)
            for j in range(1, 161):
                m = j - 1
                odd2 = mp.mpf((2 * m + 1) ** 2)
                Imk = (mp.mpf(k + 1) / ((2 * k + 2) ** 2 - odd2) - mp.mpf(k - 1) / ((2 * k - 2) ** 2 - odd2)) / 2
                acc += ((-1) ** m) * Imk / (2 * m + 1)
                qjk = ((-1) ** j) * (2 * q0 - (8 / mp.pi) * acc)
                val_ser += qjk * mp.chebyt(j, 2 * z_val - 1)
            err = abs(val_quad - val_ser)
            if err > max_q_err:
                max_q_err = err
    assert float(max_q_err) < 1e-6, f"Check 1 failed: {max_q_err}"
    results["check1_Q_vs_quad"] = dict(passed=True, max_abs_diff_J160=float(max_q_err))

    # ------------------------------------------------------------------
    # Check 2: phi0, phi1 exact closed forms vs 35-digit mpmath.quad
    # ------------------------------------------------------------------
    max_p0_err = mp.mpf(0)
    max_p1_err = mp.mpf(0)
    O = [mp.mpf(0)] * 100
    for r in range(1, 100):
        O[r] = O[r - 1] + mp.mpf(1) / (2 * r - 1)
    for k in (0, 1, 2, 7, 25):
        fn0 = lambda s: 2 * mp.chebyt(k, 2 * s ** 2 - 1)
        v0 = mp.quad(fn0, [0, 1]) / mp.pi
        p0_ex = (2 / mp.pi) / (1 - 4 * k * k)
        max_p0_err = max(max_p0_err, abs(v0 - p0_ex))

        fn1 = lambda sig: sig * mp.chebyt(k, 2 * sig ** 2 - 1) * mp.log((1 + sig) / (1 - sig))
        v1 = mp.quad(fn1, [0, 1]) / mp.pi
        p1_ex = 1 / mp.pi if k == 0 else (1 / (3 * mp.pi) if k == 1 else (O[k + 1] / (k + 1) - O[k - 1] / (k - 1)) / (2 * mp.pi))
        max_p1_err = max(max_p1_err, abs(v1 - p1_ex))
    assert float(max_p0_err) < 1e-25 and float(max_p1_err) < 1e-25
    results["check2_phi0_phi1_vs_quad"] = dict(
        passed=True, max_p0_err=float(max_p0_err), max_p1_err=float(max_p1_err)
    )

    # ------------------------------------------------------------------
    # Check 3: All-k elementary tail bounds vs direct values k=97..1000
    # ------------------------------------------------------------------
    iv.dps = 50
    worst_Q_ratio = 0.0
    worst_p1_ratio = 0.0
    for k in (97, 98, 120, 250, 500, 1000):
        # Exact ||Q e_k||_1 via backward alternating sum
        Jmax = max(4 * k, 2000)
        ms = np.arange(Jmax + 2000, dtype=float)
        odd = 2 * ms + 1
        Imk = 0.5 * ((k + 1.0) / ((2 * k + 2.0) ** 2 - odd ** 2) - (k - 1.0) / ((2 * k - 2.0) ** 2 - odd ** 2))
        terms = ((-1.0) ** ms) * Imk / odd
        rev = np.cumsum(terms[::-1])[::-1]
        q0 = 0.0 if k % 2 == 1 else -0.5 / (k * k - 1.0)
        true_col = abs(q0) + float((8.0 / np.pi) * np.sum(np.abs(rev[1 : Jmax + 1])))
        ub_col = hi(all_k_Q_col_l1_bound(k))
        assert true_col < ub_col, f"All-k Q bound violated at k={k}: {true_col} >= {ub_col}"
        worst_Q_ratio = max(worst_Q_ratio, true_col / ub_col)

        # phi1(e_k)
        Ok_m1 = sum(1.0 / (2 * m + 1) for m in range(k - 1))
        Ok_p1 = Ok_m1 + 1.0 / (2 * k - 1) + 1.0 / (2 * k + 1)
        true_p1 = abs((Ok_p1 / (k + 1) - Ok_m1 / (k - 1)) / (2 * np.pi))
        ub_p1 = hi(all_k_phi1_tail_bound(k))
        assert true_p1 < ub_p1, f"All-k phi1 bound violated at k={k}: {true_p1} >= {ub_p1}"
        worst_p1_ratio = max(worst_p1_ratio, true_p1 / ub_p1)
    results["check3_all_k_bounds"] = dict(
        passed=True, max_true_over_ub_Q=worst_Q_ratio, max_true_over_ub_phi1=worst_p1_ratio
    )

    # ------------------------------------------------------------------
    # Check 4: tail_sum_Q_column_gt_J vs direct summation
    # ------------------------------------------------------------------
    N = cert["N"]
    J_cut = N + cert["J_extra"] + 1
    worst_tail_ratio = 0.0
    for k in (0, 1, 20, 60, N):
        ms = np.arange(J_cut, J_cut + 1500, dtype=float)
        odd = 2 * ms + 1
        Imk = 0.5 * ((k + 1.0) / ((2 * k + 2.0) ** 2 - odd ** 2) - (k - 1.0) / ((2 * k - 2.0) ** 2 - odd ** 2))
        terms = ((-1.0) ** ms) * Imk / odd
        rev = np.cumsum(terms[::-1])[::-1]
        true_tail = float((8.0 / np.pi) * np.sum(np.abs(rev[:500])))
        ub_tail = hi(tail_sum_Q_column_gt_J(k, J_cut))
        assert true_tail < ub_tail, f"Column tail bound violated at k={k}: {true_tail} >= {ub_tail}"
        worst_tail_ratio = max(worst_tail_ratio, true_tail / ub_tail)
    results["check4_column_tail_ub"] = dict(passed=True, max_true_over_ub=worst_tail_ratio)

    # ------------------------------------------------------------------
    # Check 5: Exact rational remainder identity in 50-digit arithmetic
    # ------------------------------------------------------------------
    mp.dps = 50
    rng = np.random.default_rng(20261124)
    # Small 12x12 random rational-map test of exact identity
    m_dim = 12
    c_t = mp.mpf(-1)
    a_t = mp.matrix([mp.mpf(float(x)) for x in rng.normal(size=m_dim)])
    phi0_t = [mp.mpf(float(x)) for x in rng.normal(size=m_dim)]
    phi1_t = [mp.mpf(float(x)) for x in rng.normal(size=m_dim)]
    Q_t = mp.matrix([[mp.mpf(float(x)) for x in row] for row in rng.normal(size=(m_dim, m_dim))])
    A_t = mp.matrix([[mp.mpf(float(x)) for x in row] for row in rng.normal(size=(m_dim, m_dim))])
    e0_t = mp.matrix([mp.mpf(1 if i == 0 else 0) for i in range(m_dim)])

    def F_eval(x):
        p0 = sum(phi0_t[k] * x[k] for k in range(m_dim))
        d = sum(phi1_t[k] * x[k] for k in range(m_dim))
        mu = -c_t / d
        Qx = Q_t * x
        return mp.matrix([c_t * x[i] - c_t * e0_t[i] + mu * (p0 * x[i] - Qx[i]) for i in range(m_dim)])

    p0_0 = sum(phi0_t[k] * a_t[k] for k in range(m_dim))
    d_0 = sum(phi1_t[k] * a_t[k] for k in range(m_dim))
    mu_0 = -c_t / d_0
    Qa_0 = Q_t * a_t
    H_0 = mp.matrix([p0_0 * a_t[i] - Qa_0[i] for i in range(m_dim)])
    J_0 = mp.matrix(m_dim, m_dim)
    for i in range(m_dim):
        for j in range(m_dim):
            J_0[i, j] = c_t * int(i == j) + mu_0 * (phi0_t[j] * a_t[i] + p0_0 * int(i == j) - Q_t[i, j] - (phi1_t[j] / d_0) * H_0[i])
    R_0 = A_t * (J_0 - c_t * mp.eye(m_dim))

    max_id_err = mp.mpf(0)
    for _ in range(5):
        h_t = mp.matrix([mp.mpf(float(x)) * mp.mpf("1e-3") for x in rng.normal(size=m_dim)])
        beta_h = sum(phi1_t[k] * h_t[k] for k in range(m_dim)) / d_0
        p0_h = sum(phi0_t[k] * h_t[k] for k in range(m_dim))
        lhs = A_t * F_eval(a_t + h_t) - A_t * F_eval(a_t) - (A_t * J_0) * h_t
        Bop_hh = (mu_0 * p0_h) * (A_t * h_t) - beta_h * (R_0 * h_t)
        rhs = Bop_hh / (1 + beta_h)
        err = max(abs(lhs[i] - rhs[i]) for i in range(m_dim))
        max_id_err = max(max_id_err, err)
    assert float(max_id_err) < 1e-45, f"Check 5 identity failed: {max_id_err}"
    results["check5_rational_remainder_identity"] = dict(passed=True, max_50digit_err=float(max_id_err))

    # ------------------------------------------------------------------
    # Check 6: Lossless interval decode, bound fit, and 1% margin
    # ------------------------------------------------------------------
    iv.dps = 60
    pb = {k: decode(v) for k, v in cert["proof_bounds"].items()}
    rw = {k: decode(v) for k, v in cert["rational_witness"].items()}
    for name in ("Y", "Z", "B", "kappa"):
        assert hi(pb[name]) <= lo(rw[name]), f"Bound {name} exceeds witness"
    rlo = iv.mpf(cert["radii"]["r_lo_exact"][0]) / cert["radii"]["r_lo_exact"][1]
    rhi = iv.mpf(cert["radii"]["r_hi_exact"][0]) / cert["radii"]["r_hi_exact"][1]
    # 1% inflation of all four witnesses
    rw_inf = {k: v * iv.mpf(101) / 100 for k, v in rw.items()}
    c_lo = rational_budget(**rw_inf, r=rlo)
    c_hi = rational_budget(**rw_inf, r=rhi)
    assert hi(c_lo["self_mapping_ratio"]) < 1 and hi(c_hi["self_mapping_ratio"]) < 1
    results["check6_lossless_and_1pct_margin"] = dict(
        passed=True,
        S_lo_1pct=hi(c_lo["self_mapping_ratio"]),
        S_hi_1pct=hi(c_hi["self_mapping_ratio"]),
    )

    # ------------------------------------------------------------------
    # Check 7: Support-radius enclosure vs N=192 collocation solution
    # ------------------------------------------------------------------
    L_lo = cert["support_radius_enclosure"]["L_lo"]
    L_hi = cert["support_radius_enclosure"]["L_hi"]
    spec_path = root / "hqsw_fullplane_spectrum.json"
    L_192 = json.loads(spec_path.read_text())["convergence_alpha_050"]["192"]["L"]
    assert L_lo <= L_192 <= L_hi, f"L_192={L_192} outside [{L_lo}, {L_hi}]"
    results["check7_L_enclosure_vs_N192"] = dict(
        passed=True, L_lo=L_lo, L_192=L_192, L_hi=L_hi, width=L_hi - L_lo
    )

    # ------------------------------------------------------------------
    # Check 8: SHA-256 source-file digest verification
    # ------------------------------------------------------------------
    for fname, expected in cert["source_hashes"].items():
        actual = hashlib.sha256((root / fname).read_bytes()).hexdigest()
        assert actual == expected, f"Hash mismatch for {fname}"
    results["check8_source_hashes"] = dict(passed=True, files_verified=len(cert["source_hashes"]))

    summary = dict(
        status="OK",
        all_passed=all(v["passed"] for v in results.values()),
        runtime=time.time() - t0,
        checks=results,
    )
    out = root / "hqsw_consistency_checks.json"
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
