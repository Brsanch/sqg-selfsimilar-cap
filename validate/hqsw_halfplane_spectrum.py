#!/usr/bin/env python3
"""
Half-plane 1D-gSQG focusing profile: polynomially weighted linearized collocation
diagnostics (Hou-Qin-Sire-Wu, DCDS 2026).

Builds the weighted linearized operator L_{y, gamma} on
  eta(x) = x * (1 + x^2)^(-p/2) * y^(-gamma) * h(y),   y = (1 + x^2)^(-beta_inf) in [0, 1],
for gamma in (0, 1) (keeping p_eff = p - 2*gamma*beta_inf > 1 - 2*alpha integrable).
Shifting by gamma moves the far-field essential spectrum left by -gamma, exposing:
  - Symmetry modes: lambda = +1 (time-shift) and lambda = 0 (spatial scaling)
  - Nontrivial discretized weighted eigenvalues in Re(lambda) < 0 across alpha in [0.10, 0.49].
Diagnostics:
  1. gamma-invariance check (gamma = 0.65, 0.80, 0.90)
  2. Resolution check (N = 48 vs 64)
  3. Alpha sweep across [0.10, 0.49] at N = 56, gamma in {0.75, 0.88}.
"""
import json
import time
import numpy as np
from scipy.special import roots_jacobi, roots_legendre
from hqsw_halfplane_clean import (
    C_hp_const,
    c0_const,
    cheb_T,
    cheb_diff_01,
    dct_lobatto,
    lobatto_01,
    solve_hp_clean,
)


def build_M_y_weighted(alpha, p, gamma, N, nq=None):
    """
    Build M_g[i, k] on the background y-grid y = (1 + x^2)^(-beta_inf) (beta_inf = (p + 2a - 1)/2)
    such that for perturbation
      f_pert(xi) = (1 + xi^2)^(-p_eff / 2) * T*_k(y(xi)),   p_eff = p - 2*gamma*beta_inf,
    we have:
      (U[xi * f_pert](x_i) / x_i) = sum_k M_g[i, k] a_k.
    Requires 0 <= gamma < 1 so p_eff > 1 - 2*alpha (strictly integrable at xi = inf).
    """
    assert 0.0 <= gamma < 1.0
    beta_inf = 0.5 * (p + 2.0 * alpha - 1.0)
    inv_b = 1.0 / beta_inf
    p_eff = p - 2.0 * gamma * beta_inf
    C_hp = C_hp_const(alpha)
    c0a = c0_const(alpha)
    y = lobatto_01(N)
    if nq is None:
        nq = max(N + 40, 80)

    M = np.zeros((N + 1, N + 1))

    # Row N (x = 0, y = 1):
    # U'(0) = -(2*c0a/b) * int_0^1 y^(-gamma) * (1 - y^(1/b))^(-a - 1/2) * T*_k(y) dy
    # Weight on [-1, 1]: (1-t)^(-a - 1/2) * (1+t)^(-gamma), scale = 0.5^(1 - a - 0.5 - gamma) = 0.5^(0.5 - a - gamma)
    t0, w0 = roots_jacobi(nq, -alpha - 0.5, -gamma)
    omy0 = 0.5 * (1.0 - t0)
    one_minus_y0b = -np.expm1(np.log1p(-omy0) * inv_b)
    ratio0 = one_minus_y0b / omy0
    fac0 = (0.5 ** (0.5 - alpha - gamma)) * (2.0 * c0a * inv_b)
    M[N, :] = -fac0 * (cheb_T(N, t0) @ (w0 * (ratio0 ** (-alpha - 0.5))))

    t_s, wt_s = roots_jacobi(nq, -2.0 * alpha, 0.0)
    tg, wg = roots_legendre(nq)
    t2a, wt2a = roots_jacobi(nq, 0.0, -gamma)  # exact (y')^(-gamma) on [0, y_mid]!

    for i in range(1, N):
        yi = y[i]
        yib = yi ** inv_b
        xi = np.sqrt(-np.expm1(np.log(yi) * inv_b) / yib)

        # --- Panel 1: xi' in [0, xi] (exact same as unweighted, just p -> p_eff!)
        if xi > 2.0:
            xip = 0.5 * (1.0 + tg)
            yp = (1.0 + xip * xip) ** (-beta_inf)
            I1_a = cheb_T(N, 2.0 * yp - 1.0) @ (
                wg * 0.5 * xip * ((1.0 + xip * xip) ** (-0.5 * p_eff))
                * ((xi - xip) ** (-2.0 * alpha) - (xi + xip) ** (-2.0 * alpha))
            )
            hb = xi - 1.0
            xip_s = 1.0 + 0.5 * hb * (1.0 + t_s)
            yp_s = (1.0 + xip_s * xip_s) ** (-beta_inf)
            I1_bs = cheb_T(N, 2.0 * yp_s - 1.0) @ (
                wt_s * ((0.5 * hb) ** (1.0 - 2.0 * alpha)) * xip_s * ((1.0 + xip_s * xip_s) ** (-0.5 * p_eff))
            )
            xip_g = 1.0 + 0.5 * hb * (1.0 + tg)
            yp_g = (1.0 + xip_g * xip_g) ** (-beta_inf)
            I1_bg = cheb_T(N, 2.0 * yp_g - 1.0) @ (
                wg * (0.5 * hb) * xip_g * ((1.0 + xip_g * xip_g) ** (-0.5 * p_eff)) * ((xi + xip_g) ** (-2.0 * alpha))
            )
            I1 = I1_a + (I1_bs - I1_bg)
        else:
            xip_s = 0.5 * xi * (1.0 + t_s)
            yp_s = (1.0 + xip_s * xip_s) ** (-beta_inf)
            I1_s = cheb_T(N, 2.0 * yp_s - 1.0) @ (
                wt_s * ((0.5 * xi) ** (1.0 - 2.0 * alpha)) * xip_s * ((1.0 + xip_s * xip_s) ** (-0.5 * p_eff))
            )
            xip_g = 0.5 * xi * (1.0 + tg)
            yp_g = (1.0 + xip_g * xip_g) ** (-beta_inf)
            I1_g = cheb_T(N, 2.0 * yp_g - 1.0) @ (
                wg * (0.5 * xi) * xip_g * ((1.0 + xip_g * xip_g) ** (-0.5 * p_eff)) * ((xi + xip_g) ** (-2.0 * alpha))
            )
            I1 = I1_s - I1_g

        # --- Panel 2: y' in [0, yi], extra factor (y')^(-gamma) compared to unweighted!
        y_mid = 0.5 * yi

        # Panel 2a: y' in [0, y_mid] with GJ(0, -gamma):
        yp = 0.5 * y_mid * (1.0 + t2a)
        omypb = -np.expm1(np.log(yp) * inv_b)
        r = xi * (yp ** (0.5 * inv_b)) / np.sqrt(omypb)
        diff_a = ((1.0 + r) ** (-2.0 * alpha)) * np.expm1(2.0 * alpha * (np.log1p(r) - np.log1p(-r))) / r
        fac2a = (0.5 * y_mid) ** (1.0 - gamma)
        I2a = cheb_T(N, 2.0 * yp - 1.0) @ (
            wt2a * fac2a * (0.5 * xi * inv_b) * (omypb ** (-alpha - 0.5)) * diff_a
        )

        # Panel 2b: y' in [y_mid, yi] (bounded away from 0, so (y')^(-gamma) is smooth!)
        h2 = yi - y_mid
        yp = y_mid + 0.5 * h2 * (1.0 + t_s)
        yi_minus_yp = 0.5 * h2 * (1.0 - t_s)
        omypb = -np.expm1(np.log(yp) * inv_b)
        xip = np.sqrt(omypb) / (yp ** (0.5 * inv_b))
        log_ratio = np.log1p(-yi_minus_yp / yi)
        num_diff = -np.expm1(log_ratio * inv_b)
        scale_sing = (xip + xi) * (yp ** inv_b) * (yi_minus_yp / num_diff)
        fac2bs = (0.5 * h2) ** (1.0 - 2.0 * alpha)
        yp_exp = (-1.0 - 2.0 * alpha) * 0.5 * inv_b - gamma
        I2b_s = cheb_T(N, 2.0 * yp - 1.0) @ (
            wt_s * fac2bs * (0.5 * inv_b) * (yp ** yp_exp) * (scale_sing ** (2.0 * alpha))
        )

        yp = y_mid + 0.5 * h2 * (1.0 + tg)
        omypb = -np.expm1(np.log(yp) * inv_b)
        xip = np.sqrt(omypb) / (yp ** (0.5 * inv_b))
        I2b_g = cheb_T(N, 2.0 * yp - 1.0) @ (
            wg * (0.5 * h2) * (0.5 * inv_b) * (yp ** yp_exp) * ((xip + xi) ** (-2.0 * alpha))
        )

        I2 = I2a + (I2b_s - I2b_g)
        M[i, :] = -(C_hp / xi) * (I1 + I2)

    return y, M


def compute_weighted_spectrum(sol, gamma):
    """
    Build L_{y, gamma} acting on h(y) where eta(x) = x*(1+x^2)^(-p/2)*y^(-gamma)*h(y).
    At y = 0:
      - L_loc gives diag(-gamma)
      - y^gamma * M_g(y) -> 0 as y -> 0 (wait: U[eta](x)/x ~ y^(1-gamma), so y^gamma * U/x ~ y^1 -> 0!)
    """
    alpha = sol["alpha"]
    N = sol["N"]
    y = sol["y"]
    g = sol["g"]
    V = sol["V"]
    p = sol["p"]
    b = sol["beta_inf"]
    inv_b = 1.0 / b
    p_eff = p - 2.0 * gamma * b
    c_l = sol["c_l"]
    tct = sol["tilde_c_theta"]
    lam = sol["lam"]

    Dy = cheb_diff_01(N)
    gp = Dy @ g
    T_inv = np.column_stack([dct_lobatto(np.eye(N + 1)[:, j]) for j in range(N + 1)])
    _, Mg = build_M_y_weighted(alpha, p, gamma, N)
    Mg_op = Mg @ T_inv

    omyb = np.zeros(N + 1)
    omyb[0] = 1.0
    omyb[1:] = -np.expm1(np.log(y[1:]) * inv_b)
    theta_p = (1.0 - p * omyb) * g - 2.0 * b * y * omyb * gp

    L_loc = np.eye(N + 1) - np.diag(V) @ (np.diag(1.0 - p_eff * omyb) - 2.0 * b * np.diag(y * omyb) @ Dy)
    y_pow_g = np.zeros(N + 1)
    y_pow_g[1:] = y[1:] ** gamma
    L_nl = -np.diag(y_pow_g * theta_p) * lam @ Mg_op
    L_g = tct * (L_loc + L_nl)

    # Note: row 0 (y=0) is [-gamma, 0, ..., 0] (essential-spectrum boundary value).
    # Eigenvalues of L_g[1:, 1:] correspond to h(0) = 0, i.e. eta(x) = o(x^(1-p+2*gamma*b))!
    # For gamma > 0: BOTH lambda = +1 (h_time * y^gamma vanishes at 0) AND lambda = 0
    # (h_scale * y^gamma vanishes at 0!) satisfy h(0) = 0 and appear in L_g[1:, 1:]!
    ev = np.linalg.eigvals(L_g[1:, 1:])
    ev = ev[np.argsort(-ev.real)]
    return ev


def main():
    t0 = time.time()
    print("=== 1. Gamma-invariance & N-convergence test at alpha = 0.45 (near Burgers) and alpha = 0.25 ===")
    for alpha in [0.45, 0.25]:
        print(f"\n--- alpha = {alpha:.2f} ---")
        for N in [48, 64]:
            sol = solve_hp_clean(alpha, N=N)
            for gamma in [0.65, 0.80, 0.90]:
                ev = compute_weighted_spectrum(sol, gamma)
                # Print top 6 eigenvalues
                top6 = " | ".join(
                    f"{e.real:+.6f}{e.imag:+.5f}j" if abs(e.imag) > 1e-5 else f"{e.real:+.6f}"
                    for e in ev[:6]
                )
                print(f"  N={N:2d} gamma={gamma:.2f}: {top6}")

    print("\n=== 2. Full Half-Plane Discrete Spectrum Map lambda_k(alpha) across alpha in [0.10, 0.49] ===")
    # Use gamma = 0.85 and N = 48 (and verify against gamma = 0.75 to flag ONLY gamma-invariant modes!)
    alphas = [0.49, 0.45, 0.40, 0.35, 0.30, 0.25, 0.20, 0.15, 0.10]
    spectrum_map = {}
    for alpha in alphas:
        sol = solve_hp_clean(alpha, N=56)
        ev1 = compute_weighted_spectrum(sol, gamma=0.75)
        ev2 = compute_weighted_spectrum(sol, gamma=0.88)
        # Match eigenvalues between gamma=0.75 and gamma=0.88 within 1e-3 (true discrete modes!)
        discrete = []
        for e in ev2[:12]:
            dmin = float(np.min(np.abs(ev1 - e)))
            if dmin < 5e-3 and abs(e.imag) < 1e-3:
                discrete.append((float(e.real), dmin))
        # Deduplicate close real modes
        discrete.sort(key=lambda x: -x[0])
        modes_str = ", ".join(f"{val:+.6f} (Δγ={d:.1e})" for val, d in discrete)
        # Also report max Re of remaining (non-symmetry) modes at gamma=0.88
        nontriv = [e for e in ev2 if abs(e - 1.0) > 1e-2 and abs(e) > 1e-2]
        max_nontriv = float(max(e.real for e in nontriv))
        print(
            f"alpha={alpha:.2f} (tc_th={sol['tilde_c_theta']:.5f}) | "
            f"max_Re_nontriv={max_nontriv:+.6f} | discrete: [{modes_str}]"
        )
        spectrum_map[f"{alpha:.2f}"] = {
            "tilde_c_l": sol["tilde_c_l"],
            "tilde_c_theta": sol["tilde_c_theta"],
            "c_l": sol["c_l"],
            "discrete_modes": [{"lambda": val, "gamma_diff": d} for val, d in discrete],
            "max_re_nontriv_g088": max_nontriv,
            "top8_g088": [(float(e.real), float(e.imag)) for e in ev2[:8]],
        }

    from pathlib import Path
    out = Path(__file__).parent / "hqsw_halfplane_spectrum.json"
    with open(out, "w") as fp:
        json.dump(dict(spectrum_map=spectrum_map, elapsed=time.time() - t0), fp, indent=2)
    print(f"\nSaved to {out} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
