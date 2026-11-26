#!/usr/bin/env python3
"""
Half-plane 1D-gSQG focusing profile (Hou-Qin-Sire-Wu, DCDS 2026; alpha in (0, 1/2)):
Algebraic compactification y = (1 + x^2)^(-beta_inf) in [0, 1],
where beta_inf = (p + 2*alpha - 1)/2 and p = 1 - c_theta / c_l.

Properties of y = (1 + x^2)^(-beta_inf):
  - As x -> 0:   y = 1 - beta_inf * x^2 + O(x^4), so even smooth f(x) maps smoothly at y = 1.
  - As x -> inf: (1 + x^2)^(p/2) f(x) = A_inf + d_1 * y + O(y^2) (up to O(y^(1/beta_inf))).
  - Spatial scale pinned by f(1) = 1/2 (g(y(1)) = 2^(p/2 - 1)), keeping the profile
    width O(1) uniformly as alpha -> 1/2- (Burgers limit).
  - Exact infinite-domain integration of U(x)/x using Gauss-Jacobi panels (no domain truncation).
"""
import json
import time
import numpy as np
from scipy.special import roots_jacobi, roots_legendre, gamma as Gamma


def c0_const(alpha):
    return (2.0 ** (2.0 * alpha - 1.0)) * Gamma(1.0 + alpha) / (np.pi * Gamma(1.0 - alpha))


def C_hp_const(alpha):
    return c0_const(alpha) / alpha


def cheb_T(K, u):
    th = np.arccos(np.clip(u, -1.0, 1.0))
    return np.cos(np.outer(np.arange(K + 1), th))


def lobatto_01(N):
    # y_0 = 0 (x = inf) ... y_N = 1 (x = 0)
    i = np.arange(N + 1)
    return 0.5 * (1.0 - np.cos(np.pi * i / N))


def dct_lobatto(vals):
    N = len(vals) - 1
    v = vals[::-1]
    w = np.ones(N + 1)
    w[0] = 0.5
    w[N] = 0.5
    j = np.arange(N + 1)
    Cmat = np.cos(np.outer(j, j) * np.pi / N)
    a = (2.0 / N) * (Cmat @ (w * v))
    a[0] *= 0.5
    a[N] *= 0.5
    return a


def cheb_diff_01(N):
    j = np.arange(N + 1)
    x = np.cos(np.pi * j / N)
    c = np.ones(N + 1)
    c[0] = 2.0
    c[N] = 2.0
    c = c * ((-1.0) ** j)
    X = np.tile(x[:, None], (1, N + 1))
    dX = X - X.T
    Dx = (np.outer(c, 1.0 / c)) / (dX + np.eye(N + 1))
    Dx = Dx - np.diag(np.sum(Dx, axis=1))
    return 2.0 * Dx[::-1, ::-1]


def build_M_y(alpha, p, N, nq=None):
    """
    Build M[i, k] (i=0..N, k=0..N) on Lobatto grid y_0=0 (x=inf) .. y_N=1 (x=0),
    where y = (1 + x^2)^(-beta_inf), beta_inf = (p + 2*alpha - 1)/2:
      f(xi) = (1 + xi^2)^(-p/2) * sum_{k=0}^N a_k T*_k(y(xi))
      (U(x_i) / x_i) = sum_k M[i, k] a_k
    Row 0 (y=0, x=inf): 0.
    Row N (y=1, x=0):   U'(0).
    """
    beta_inf = 0.5 * (p + 2.0 * alpha - 1.0)
    inv_b = 1.0 / beta_inf
    C_hp = C_hp_const(alpha)
    c0a = c0_const(alpha)
    y = lobatto_01(N)
    if nq is None:
        nq = max(N + 40, 80)

    M = np.zeros((N + 1, N + 1))

    # Row N (x = 0, y = 1):
    # U'(0) = -4 * c0a * int_0^inf f(xi) xi^(-2a) dxi
    # Substitute y = (1 + xi^2)^(-beta_inf) => 1 + xi^2 = y^(-1/beta_inf),
    # xi = sqrt(y^(-1/beta_inf) - 1) = y^(-1/(2*beta_inf)) * sqrt(1 - y^(1/beta_inf)),
    # xi dxi = -dy / (2 * beta_inf * y^(1 + 1/beta_inf)).
    # Thus f(xi) xi^(-2a) dxi = (1+xi^2)^(-p/2) * xi^(-2a - 1) * (xi dxi) * g(y)
    #   = y^(p/(2*beta_inf)) * y^((2a+1)/(2*beta_inf)) * (1 - y^(1/beta_inf))^(-a - 1/2)
    #     * dy / (2 * beta_inf * y^(1 + 1/beta_inf)) * g(y)
    # Exponent of y: (p + 2a + 1 - 2) / (2*beta_inf) - 1 = (2*beta_inf)/(2*beta_inf) - 1 = 0.
    # Thus U'(0) = -(2 * c0a / beta_inf) * int_0^1 (1 - y^(1/beta_inf))^(-a - 1/2) * g(y) dy.
    # Near y = 1: 1 - y^(1/beta_inf) ~ (1/beta_inf) * (1 - y), yielding Jacobi weight (1 - y)^(-a - 1/2).
    t0, w0 = roots_jacobi(nq, -alpha - 0.5, 0.0)
    y0 = 0.5 * (1.0 + t0)
    omy0 = 0.5 * (1.0 - t0)
    # Compute (1 - y0^(1/beta_inf)) / (1 - y0) without cancellation near y0 = 1:
    # 1 - y0^(1/b) = -expm1(log1p(-omy0) / b)
    one_minus_y0b = -np.expm1(np.log1p(-omy0) * inv_b)
    ratio0 = one_minus_y0b / omy0
    fac0 = (0.5 ** (0.5 - alpha)) * (2.0 * c0a * inv_b)
    M[N, :] = -fac0 * (cheb_T(N, t0) @ (w0 * (ratio0 ** (-alpha - 0.5))))

    # Interior rows i = 1..N-1 (y_i in (0, 1), x_i = sqrt(y_i^(-1/b) - 1)):
    t_s, wt_s = roots_jacobi(nq, -2.0 * alpha, 0.0)
    tg, wg = roots_legendre(nq)

    for i in range(1, N):
        yi = y[i]
        omyi = 1.0 - yi
        # x_i = sqrt(y_i^(-1/b) - 1) = sqrt(-expm1(log(yi)/b) / yi^(1/b))
        yib = yi ** inv_b
        xi = np.sqrt(-np.expm1(np.log(yi) * inv_b) / yib)

        # --- Panel 1: xi' in [0, xi] (y' in [yi, 1])
        # Split singular (xi - xip)^(-2a) and smooth (xi + xip)^(-2a), split at 1 if xi > 2
        if xi > 2.0:
            # [0, 1] smooth GL for both
            xip = 0.5 * (1.0 + tg)
            yp = (1.0 + xip * xip) ** (-beta_inf)
            I1_a = cheb_T(N, 2.0 * yp - 1.0) @ (
                wg * 0.5 * xip * ((1.0 + xip * xip) ** (-0.5 * p))
                * ((xi - xip) ** (-2.0 * alpha) - (xi + xip) ** (-2.0 * alpha))
            )
            # [1, xi]: singular with GJ(-2a, 0), smooth with GL
            hb = xi - 1.0
            xip_s = 1.0 + 0.5 * hb * (1.0 + t_s)
            yp_s = (1.0 + xip_s * xip_s) ** (-beta_inf)
            I1_bs = cheb_T(N, 2.0 * yp_s - 1.0) @ (
                wt_s * ((0.5 * hb) ** (1.0 - 2.0 * alpha)) * xip_s * ((1.0 + xip_s * xip_s) ** (-0.5 * p))
            )
            xip_g = 1.0 + 0.5 * hb * (1.0 + tg)
            yp_g = (1.0 + xip_g * xip_g) ** (-beta_inf)
            I1_bg = cheb_T(N, 2.0 * yp_g - 1.0) @ (
                wg * (0.5 * hb) * xip_g * ((1.0 + xip_g * xip_g) ** (-0.5 * p)) * ((xi + xip_g) ** (-2.0 * alpha))
            )
            I1 = I1_a + (I1_bs - I1_bg)
        else:
            xip_s = 0.5 * xi * (1.0 + t_s)
            yp_s = (1.0 + xip_s * xip_s) ** (-beta_inf)
            I1_s = cheb_T(N, 2.0 * yp_s - 1.0) @ (
                wt_s * ((0.5 * xi) ** (1.0 - 2.0 * alpha)) * xip_s * ((1.0 + xip_s * xip_s) ** (-0.5 * p))
            )
            xip_g = 0.5 * xi * (1.0 + tg)
            yp_g = (1.0 + xip_g * xip_g) ** (-beta_inf)
            I1_g = cheb_T(N, 2.0 * yp_g - 1.0) @ (
                wg * (0.5 * xi) * xip_g * ((1.0 + xip_g * xip_g) ** (-0.5 * p)) * ((xi + xip_g) ** (-2.0 * alpha))
            )
            I1 = I1_s - I1_g

        # --- Panel 2: y' in [0, yi] (xi' in [xi, inf])!
        # In y' variable, the integrand is:
        #   xi' * (1+xi'^2)^(-p/2) * [(xi'-xi)^(-2a) - (xi'+xi)^(-2a)] * dxi'
        # With y' = (1+xi'^2)^(-b), xi' dxi' = -dy' / (2*b*y'^(1+1/b)),
        # and xi' = y'^(-1/(2b)) * sqrt(1 - y'^(1/b)):
        # Factor out xi'^(-2a) * r where r = xi / xi':
        #   (1+xi'^2)^(-p/2) * xi'^(-2a) * r * (xi' dxi')
        #   = y'^(p/(2b)) * y'^(a/b) * (1 - y'^(1/b))^(-a) * xi * y'^(1/(2b)) * (1 - y'^(1/b))^(-1/2)
        #     * dy' / (2*b*y'^(1+1/b))
        # Exponent of y': (p + 2a + 1 - 2) / (2b) - 1 = 0 identically,
        # so the algebraic y' singularity at y' = 0 (xi' = inf) cancels identically.
        # Integrand on [0, yi]:
        #   (xi / (2*b)) * (1 - y'^(1/b))^(-a - 1/2) * [(1-r)^(-2a) - (1+r)^(-2a)] / r  dy'.
        # Split [0, yi] at y_mid = 0.5 * yi:
        #   - Panel 2a [0, y_mid]: smooth everywhere -> Gauss-Legendre.
        #   - Panel 2b [y_mid, yi]: singular (yi - y')^(-2a) at y' = yi -> split GJ(-2a, 0) + GL.
        y_mid = 0.5 * yi

        # Panel 2a: y' in [0, y_mid]
        yp = 0.5 * y_mid * (1.0 + tg)
        ypb = yp ** inv_b
        omypb = -np.expm1(np.log(yp) * inv_b)
        r = xi * (yp ** (0.5 * inv_b)) / np.sqrt(omypb)
        diff_a = ((1.0 + r) ** (-2.0 * alpha)) * np.expm1(2.0 * alpha * (np.log1p(r) - np.log1p(-r))) / r
        I2a = cheb_T(N, 2.0 * yp - 1.0) @ (
            wg * (0.5 * y_mid) * (0.5 * xi * inv_b) * (omypb ** (-alpha - 0.5)) * diff_a
        )

        # Panel 2b: y' in [y_mid, yi], h2 = yi - y_mid = 0.5 * yi
        h2 = yi - y_mid
        # Singular part (1 - r)^(-2a):
        yp = y_mid + 0.5 * h2 * (1.0 + t_s)
        yi_minus_yp = 0.5 * h2 * (1.0 - t_s)
        omypb = -np.expm1(np.log(yp) * inv_b)
        xip = np.sqrt(omypb) / (yp ** (0.5 * inv_b))
        # (xip - xi) = (xip^2 - xi^2) / (xip + xi) = (yp^(-1/b) - yi^(-1/b)) / (xip + xi)
        # Note (yp^(-1/b) - yi^(-1/b)) / (yi - yp) = yp^(-1/b) * (-expm1(log(yp/yi)/b)) / (yi - yp)
        # Compute (yi - yp) / (xip - xi) without cancellation:
        log_ratio = np.log1p(-yi_minus_yp / yi)  # log(yp / yi) < 0
        # 1 - (yp/yi)^(1/b) = -expm1(log_ratio / b)
        num_diff = -np.expm1(log_ratio * inv_b)  # = 1 - (yp/yi)^(1/b) > 0
        # xip^2 - xi^2 = num_diff / yp^(1/b)
        # => (yi - yp) / (xip - xi) = (xip + xi) * (yp^(1/b)) * (yi - yp) / num_diff
        scale_sing = (xip + xi) * (yp ** inv_b) * (yi_minus_yp / num_diff)
        # Integrand for singular term: (1/(2b)) * y'^(p/(2b) - 1 - 1/b) * (xip - xi)^(-2a) dy'
        # Wait: simpler! In terms of r:
        # (xi / (2b)) * omypb^(-a - 1/2) * (1 - r)^(-2a) / r
        #   = (1 / (2b)) * yp^(-1/(2b)) * omypb^(-a) * (1 - r)^(-2a)
        #   = (1 / (2b)) * yp^(-1/(2b)) * omypb^(-a) * (xip / (xip - xi))^(2a)
        #   = (1 / (2b)) * yp^((-1 - 2a)/(2b)) * (xip - xi)^(-2a)
        #   = (1 / (2b)) * yp^((-1 - 2a)/(2b)) * (yi - yp)^(-2a) * scale_sing^(2a)!!
        # Wait: check y' exponent: p/(2b) - 1 - 1/b = (2b + 1 - 2a)/(2b) - 1 - 1/b = (-1 - 2a)/(2b)!! EXACT!!
        fac2bs = (0.5 * h2) ** (1.0 - 2.0 * alpha)
        I2b_s = cheb_T(N, 2.0 * yp - 1.0) @ (
            wt_s * fac2bs * (0.5 * inv_b) * (yp ** ((-1.0 - 2.0 * alpha) * 0.5 * inv_b)) * (scale_sing ** (2.0 * alpha))
        )

        # Smooth part (xip + xi)^(-2a):
        yp = y_mid + 0.5 * h2 * (1.0 + tg)
        omypb = -np.expm1(np.log(yp) * inv_b)
        xip = np.sqrt(omypb) / (yp ** (0.5 * inv_b))
        I2b_g = cheb_T(N, 2.0 * yp - 1.0) @ (
            wg * (0.5 * h2) * (0.5 * inv_b) * (yp ** ((-1.0 - 2.0 * alpha) * 0.5 * inv_b)) * ((xip + xi) ** (-2.0 * alpha))
        )

        I2 = I2a + (I2b_s - I2b_g)
        M[i, :] = -(C_hp / xi) * (I1 + I2)

    return y, M


def solve_hp_clean(alpha, N=48, g_init=None, p_init=None, max_iter=40, tol=1e-12):
    """
    Solve the half-plane profile ODE in smooth y = (1 + x^2)^(-beta_inf) coordinates!
    Recall: in x-coordinates, with spatial scale L0 (so x = L0 * x_tilde, f(x) = f_tilde(x/L0)):
      We solve directly in normalized x_tilde where f_tilde(0) = 1, f_tilde(1) = 1/2!
      Rescaling U: U_unscaled(L0 * x_tilde) / (L0 * x_tilde) = L0^(1 - 2*alpha) * (U_tilde(x_tilde) / x_tilde)!
      Wait: in (c_l * x_tilde + lam * U_tilde(x_tilde)) * Theta_tilde' = Theta_tilde,
      with lam = L0^(1 - 2*alpha) > 0:
        V(x_tilde) = c_l + lam * (U_tilde(x_tilde) / x_tilde),
        V(0) = 1 => c_l = 1 - lam * U_tilde'(0),
        p = 1 - 1 / c_l = -lam * U_tilde'(0) / (1 - lam * U_tilde'(0))!
      AND lam is determined UNIQUELY by f_tilde(1) = 1/2!
      Specifically, ln(f_tilde(x_tilde)) = int_0^{x_tilde} (1 - V(s)) / (s V(s)) ds,
      so at x_tilde = 1, ln(1/2) = -ln(2) pins lam!
    EVEN SIMPLER: in y-coordinates (y = (1 + x_tilde^2)^(-beta_inf)):
      x_tilde d/dx_tilde = -2 * beta_inf * y * (1 - y^(1/beta_inf)) d/dy!
      ODE: x_tilde V f' = (1 - V) f, with f = y^(p/(2*beta_inf)) * g(y):
        x_tilde f'/f = -p * (1 - y^(1/beta_inf)) - 2 * beta_inf * y * (1 - y^(1/beta_inf)) * g'(y)/g(y)!
      So:
        g'(y) / g(y) = (1 - V(y) + p*(1 - y^(1/beta_inf))*V(y)) / (-2 * beta_inf * y * (1 - y^(1/beta_inf)) * V(y))
                     = (V(y)*(1 - p*(1 - y^(1/beta_inf))) - 1) / (2 * beta_inf * y * (1 - y^(1/beta_inf)) * V(y))!
        # Check endpoints of q(y) = g'(y)/g(y):
        #   - At y = 1 (x = 0): V(1) = 1 => numerator = 0, cancelling (1 - y^(1/b)).
        #   - At y = 0 (x = inf): V(0) = c_l = 1/(1 - p) => numerator = O(y), cancelling y.
        # Hence q(y) is regular on the closed interval y in [0, 1].
    """
    y = lobatto_01(N)
    Dy = cheb_diff_01(N)
    T_inv = np.column_stack([dct_lobatto(np.eye(N + 1)[:, j]) for j in range(N + 1)])
    xg, wg = roots_legendre(12)

    # Initial guesses
    if p_init is None:
        # Burgers limit: p = 2/3 at alpha = 0.5; larger p for smaller alpha (must satisfy p > 1 - 2a)
        p = max(1.0 - 2.0 * alpha + 0.12, 0.67)
        p = min(p, 0.95)
    else:
        p = float(p_init)

    if g_init is None:
        g = np.ones(N + 1)
    else:
        g = g_init.copy()

    lam = 1.0  # L0^(1 - 2*alpha)

    def eval_fp(g_vec, p_val, lam_val):
        beta_inf = 0.5 * (p_val + 2.0 * alpha - 1.0)
        inv_b = 1.0 / beta_inf
        a = T_inv @ g_vec
        _, M = build_M_y(alpha, p_val, N)
        u_over_x = M @ a  # u_over_x[0] = 0, u_over_x[N] = U'(0) < 0
        Up0 = float(u_over_x[N])

        # Given u_over_x, find lam_new so that f_tilde(1) = 1/2 (i.e. ln f_tilde(1) = -ln 2)!
        # Note V(y; lam) = (1 - lam*Up0) + lam*u_over_x(y) = 1 + lam*(u_over_x(y) - Up0)
        # As lam increases from 0 to inf, V(y) >= 1 increases, so (1 - V)/V becomes MORE negative
        # and ln f_tilde(1) decreases monotonically from 0 to -inf! Unique root by 1D Newton/bisect!
        u_coeffs = T_inv @ u_over_x
        y_at_1 = 2.0 ** (-beta_inf)  # y(x_tilde = 1)

        def log_f_at_1(lam_try):
            # ln f(1) = int_0^1 (1 - V(x)) / (x V(x)) dx = int_{y(1)}^1 (V(y) - 1) / (2*b*y*(1-y^(1/b))*V(y)) dy
            # Wait: sign check! dx/x = -dy / (2*b*y*(1-y^(1/b))), so
            # int_0^1 (1-V)/(x V) dx = int_{y(1)}^1 (1-V)/(2*b*y*(1-y^(1/b))*V) dy < 0!
            # Use 24-pt GL on [y(1), 1] (100% smooth since (1-V)/(1-y^(1/b)) is finite at y=1!)
            tg24, wg24 = roots_legendre(24)
            h = 1.0 - y_at_1
            ys = y_at_1 + 0.5 * h * (1.0 + tg24)
            us = cheb_T(N, 2.0 * ys - 1.0).T @ u_coeffs
            Vs = 1.0 + lam_try * (us - Up0)
            omysb = -np.expm1(np.log(ys) * inv_b)
            integrand = (1.0 - Vs) / (2.0 * beta_inf * ys * omypb_safe(ys, inv_b) * Vs)
            return 0.5 * h * float(wg24 @ integrand)

        # Bracket & bisect lam_new so log_f_at_1(lam_new) = -ln 2
        target = -np.log(2.0)
        lo_l, hi_l = 1e-6, max(10.0, 2.0 * lam_val)
        while log_f_at_1(hi_l) > target:
            hi_l *= 2.0
        while log_f_at_1(lo_l) < target:
            lo_l *= 0.5
        for _ in range(60):
            mid = 0.5 * (lo_l + hi_l)
            if log_f_at_1(mid) > target:
                lo_l = mid
            else:
                hi_l = mid
        lam_new = 0.5 * (lo_l + hi_l)

        c_l = 1.0 - lam_new * Up0
        p_new = -lam_new * Up0 / c_l
        V_nodal = 1.0 + lam_new * (u_over_x - Up0)
        v_coeffs = T_inv @ V_nodal

        # Now integrate q(y) = g'(y)/g(y) from y = 1 (where g(1) = 1) DOWN to y_i for i = N-1..0!
        # Since g'(y)/g(y) = (V(y)*(1 - p_new*(1 - y^(1/b))) - 1) / (2*b*y*(1 - y^(1/b))*V(y)):
        # Wait: note we used beta_inf from p_val in y(x), so at fixed point p_new = p_val,
        # the y -> 0 numerator vanishes identically! During iteration use p_new:
        log_g = np.zeros(N + 1)
        for i in range(N - 1, -1, -1):
            ya, yb = y[i], y[i + 1]
            h = yb - ya
            ys = 0.5 * (ya + yb) + 0.5 * h * xg
            Vs = cheb_T(N, 2.0 * ys - 1.0).T @ v_coeffs
            omysb = omypb_safe(ys, inv_b)
            qs = (Vs * (1.0 - p_new * omysb) - 1.0) / (2.0 * beta_inf * ys * omysb * Vs)
            # int_{yb}^{ya} q(y) dy = - int_{ya}^{yb} q(y) dy
            log_g[i] = log_g[i + 1] - 0.5 * h * float(wg @ qs)

        g_new = np.exp(log_g)
        return g_new, p_new, lam_new, c_l, V_nodal

    def omypb_safe(ys, inv_b):
        return -np.expm1(np.log(ys) * inv_b)

    # Anderson acceleration on (g, p)
    X_hist, F_hist = [], []
    m_aa = 6
    x_cur = np.append(g, p)
    res_fp = 1.0
    for it in range(max_iter):
        g_new, p_new, lam, c_l, V_nodal = eval_fp(x_cur[:-1], x_cur[-1], lam)
        x_fp = np.append(g_new, p_new)
        f_cur = x_fp - x_cur
        res_fp = float(np.max(np.abs(f_cur)))
        if res_fp < tol:
            x_cur = x_fp
            break
        X_hist.append(x_cur.copy())
        F_hist.append(f_cur.copy())
        if len(X_hist) > m_aa:
            X_hist.pop(0)
            F_hist.pop(0)
        if len(X_hist) == 1:
            x_cur = 0.5 * x_cur + 0.5 * x_fp
        else:
            k_aa = len(X_hist) - 1
            dF = np.column_stack([F_hist[j + 1] - F_hist[j] for j in range(k_aa)])
            dX = np.column_stack([X_hist[j + 1] - X_hist[j] for j in range(k_aa)])
            gamma_aa, _, _, _ = np.linalg.lstsq(dF, f_cur, rcond=None)
            x_cur = x_fp - (dX + dF) @ gamma_aa
            x_cur[-1] = np.clip(x_cur[-1], 1.0 - 2.0 * alpha + 1e-3, 0.995)

    g_sol = x_cur[:-1]
    p_sol = float(x_cur[-1])
    beta_inf = 0.5 * (p_sol + 2.0 * alpha - 1.0)
    inv_b = 1.0 / beta_inf
    _, M_sol = build_M_y(alpha, p_sol, N)
    a_sol = T_inv @ g_sol
    u_over_x = M_sol @ a_sol
    Up0 = float(u_over_x[N])
    c_l = 1.0 - lam * Up0
    V_sol = 1.0 + lam * (u_over_x - Up0)

    # Check direct differential ODE residual on interior nodes 1..N-1!
    gp = Dy @ g_sol
    omyb = -np.expm1(np.log(y[1:N]) * inv_b)
    res_ode = 2.0 * beta_inf * y[1:N] * omyb * V_sol[1:N] * gp[1:N] - (V_sol[1:N] * (1.0 - p_sol * omyb) - 1.0) * g_sol[1:N]

    tilde_c_theta = 1.0 / (2.0 * alpha * c_l - 1.0)
    tilde_c_l = c_l / (2.0 * alpha * c_l - 1.0)
    return {
        "alpha": alpha,
        "N": N,
        "p": p_sol,
        "beta_inf": beta_inf,
        "lam": lam,
        "c_l": c_l,
        "tilde_c_l": tilde_c_l,
        "tilde_c_theta": tilde_c_theta,
        "A_inf": float(g_sol[0]),
        "res_fp": res_fp,
        "res_ode_inf": float(np.max(np.abs(res_ode))),
        "g": g_sol,
        "a": a_sol,
        "V": V_sol,
        "M": M_sol,
        "y": y,
        "iters": it + 1,
    }


def main():
    t0 = time.time()
    print("=== 1. Quadrature validation in smooth y = (1+x^2)^(-beta_inf) ===")
    _, M60 = build_M_y(0.25, 0.65, 32, nq=60)
    _, M120 = build_M_y(0.25, 0.65, 32, nq=120)
    qerr = float(np.max(np.abs(M60 - M120)) / np.max(np.abs(M120)))
    print(f"Max rel diff M(nq=60) vs M(nq=120): {qerr:.3e}")

    print("\n=== 2. Half-Plane Free Eigenvalue Sweep (Burgers limit: c_l/c_th -> 3, tc_l -> 1.5, tc_th -> 0.5) ===")
    alphas = [0.49, 0.45, 0.35, 0.25, 0.15, 0.10]
    results = {}
    for alpha in alphas:
        sol = solve_hp_clean(alpha, N=48)
        print(
            f"alpha={alpha:.2f} | c_l/c_th={sol['c_l']:.10f} (lb {0.5/alpha:.4f}) "
            f"| tc_l={sol['tilde_c_l']:.8f}, tc_th={sol['tilde_c_theta']:.8f} "
            f"| p={sol['p']:.8f}, b_inf={sol['beta_inf']:.5f} "
            f"| res_fp={sol['res_fp']:.2e}, res_ode={sol['res_ode_inf']:.2e} ({sol['iters']} it)"
        )
        results[f"{alpha:.2f}"] = {
            k: sol[k] for k in ("alpha", "N", "p", "beta_inf", "lam", "c_l", "tilde_c_l", "tilde_c_theta", "A_inf", "res_fp", "res_ode_inf", "iters")
        }

    print("\n=== 3. Resolution Convergence at alpha = 0.25 (N = 24, 32, 48, 64) ===")
    conv = {}
    for N in [24, 32, 48, 64]:
        sol = solve_hp_clean(0.25, N=N)
        print(
            f"N={N:2d} | c_l/c_th={sol['c_l']:.14f} | tc_l={sol['tilde_c_l']:.12f} "
            f"| res_fp={sol['res_fp']:.2e} | res_ode={sol['res_ode_inf']:.2e} | |a_N|={abs(sol['a'][-1]):.2e}"
        )
        conv[str(N)] = {
            "c_l": sol["c_l"],
            "tilde_c_l": sol["tilde_c_l"],
            "tilde_c_theta": sol["tilde_c_theta"],
            "res_ode_inf": sol["res_ode_inf"],
            "last_coeff": float(abs(sol["a"][-1])),
        }

    from pathlib import Path
    out = Path(__file__).parent / "hqsw_halfplane_clean.json"
    with open(out, "w") as fp:
        json.dump(dict(quad_err=qerr, sweep=results, conv_025=conv, elapsed=time.time() - t0), fp, indent=2)
    print(f"\nSaved to {out} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
