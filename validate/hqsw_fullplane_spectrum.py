#!/usr/bin/env python3
"""
Full-plane 1D-gSQG profile and linearized collocation spectrum diagnostics
(Hou-Qin-Sire-Wu, DCDS 2026) for alpha in {0.30, 0.40, 0.45, 0.49, 0.50}:
  1. High-precision profile solve (with exact log-kernel quadrature at alpha=1/2)
  2. Linearized stability spectrum L_alpha across alpha and resolution N in {48, 64, 96, 128, 192}
  3. Numerical rational-map CAP feasibility estimate (Y, Z0, Z1, B, kappa, radius window).
"""
import json
import time
import numpy as np
from scipy.special import roots_jacobi, roots_legendre, eval_legendre, gamma as Gamma
from scipy.integrate import quad


def c1_const(a):
    return 2.0 ** (2.0 * a - 1.0) * Gamma(0.5 + a) / (np.sqrt(np.pi) * Gamma(1.0 - a))


def cheb_T(K, y):
    th = np.arccos(np.clip(y, -1.0, 1.0))
    return np.cos(np.outer(np.arange(K + 1), th))


def lobatto_z(N):
    i = np.arange(N + 1)
    return 0.5 * (1.0 - np.cos(np.pi * i / N))  # z_0 = 0 ... z_N = 1


def dct_lobatto_coeffs(vals):
    """Values on z_i = (1 - cos(pi i / N))/2 -> Chebyshev T*_k(z) = T_k(2z-1) coeffs."""
    N = len(vals) - 1
    # Note: 2*z_i - 1 = -cos(pi*i/N) = cos(pi*(N-i)/N)
    # So vals[::-1] are at cos(pi*j/N), standard Chebyshev-Lobatto!
    v = vals[::-1]
    # Standard Type-I DCT
    w = np.ones(N + 1)
    w[0] = 0.5
    w[N] = 0.5
    j = np.arange(N + 1)
    Cmat = np.cos(np.outer(j, j) * np.pi / N)
    a = (2.0 / N) * (Cmat @ (w * v))
    a[0] *= 0.5
    a[N] *= 0.5
    return a


def cheb_diff_matrix_z(N):
    """Differentiation matrix D_z on z_i = (1 - cos(pi*i/N))/2 in [0, 1]."""
    # Standard Chebyshev-Lobatto diff matrix on x_j = cos(pi*j/N) in [-1, 1]
    j = np.arange(N + 1)
    x = np.cos(np.pi * j / N)
    c = np.ones(N + 1)
    c[0] = 2.0
    c[N] = 2.0
    c = c * ((-1.0) ** j)
    X = np.tile(x[:, None], (1, N + 1))  # X[i, j] = x[i]
    dX = X - X.T  # dX[i, j] = x[i] - x[j]
    Dx = (np.outer(c, 1.0 / c)) / (dX + np.eye(N + 1))
    Dx = Dx - np.diag(np.sum(Dx, axis=1))
    # z_i = (1 + x_{N-i})/2  =>  d/dz = 2 d/dx, with reversed index order
    Dz = 2.0 * Dx[::-1, ::-1]
    return Dz


def log_quad_weights_01(nq, deg_exact):
    """
    Gauss-Legendre nodes t in (0, 1) and modified weights w_log such that
      sum_j w_log[j] * p(t[j]) = int_0^1 p(t) log(t) dt
    EXACTLY for all polynomials p of degree <= deg_exact (provided 2*nq - 1 >= deg_exact).
    Uses shifted Legendre moments:
      int_0^1 P_0(2t-1) log(t) dt = -1
      int_0^1 P_n(2t-1) log(t) dt = (-1)^(n+1) / (n*(n+1))  for n >= 1.
    """
    xg, wg = roots_legendre(nq)
    t = 0.5 * (1.0 + xg)
    w_std = 0.5 * wg
    # Evaluate P_n(xg) for n = 0..deg_exact via 3-term recurrence
    P = np.zeros((deg_exact + 1, nq))
    P[0] = 1.0
    if deg_exact >= 1:
        P[1] = xg
    for n in range(1, deg_exact):
        P[n + 1] = ((2 * n + 1) * xg * P[n] - n * P[n - 1]) / (n + 1)
    moments = np.zeros(deg_exact + 1)
    moments[0] = -1.0
    ns = np.arange(1, deg_exact + 1, dtype=float)
    moments[1:] = ((-1.0) ** (ns + 1)) / (ns * (ns + 1.0))
    factors = (2.0 * np.arange(deg_exact + 1) + 1.0) * moments
    w_log = w_std * (factors @ P)
    return t, w_std, w_log


def build_C(alpha, N, nq=None):
    """
    Build C[i, k] such that psi(L s_i) = mu * sum_{k=0}^N C[i, k] a_k,
    where mu = L^(2 - 2*alpha), z_i = s_i^2 in [0, 1].
    Handles both alpha != 1/2 (power kernel) and alpha = 1/2 (exact log kernel).
    """
    c1a = c1_const(alpha)
    z = lobatto_z(N)
    s = np.sqrt(z)
    if nq is None:
        nq = N + 40
    C = np.zeros((N + 1, N + 1))

    # Row 0: C[0, k] = c1a * int_0^1 u^(-alpha) T*_k(u) du
    if abs(alpha - 0.5) < 1e-14:
        ks = np.arange(N + 1, dtype=float)
        C[0, :] = (2.0 / np.pi) / (1.0 - 4.0 * ks * ks)
    else:
        x0, w0 = roots_jacobi(nq, 0.0, -alpha)  # weight (1+x)^(-alpha) on [-1, 1]
        u = 0.5 * (1.0 + x0)
        Tk0 = cheb_T(N, 2.0 * u - 1.0)
        C[0, :] = c1a * (Tk0 @ (w0 * (0.5 ** (1.0 - alpha))))

    if abs(alpha - 0.5) < 1e-14:
        # Exact log kernel:
        # C[i, k] = (1/(pi*s_i)) * int_0^1 sigma T*_k(sigma^2) [log(s_i + sigma) - log|s_i - sigma|] dsigma
        deg_exact = 2 * N + 2
        # Need 2*nq_log - 1 >= 2*deg_exact so shifted-Legendre projections of degree-deg_exact
        # polynomials are EXACT to machine precision!
        nq_log = max(nq, deg_exact + 8)
        t, w_std, w_log = log_quad_weights_01(nq_log, deg_exact)
        for i in range(1, N + 1):
            si = s[i]
            # Panel 1: [0, si], sigma = si * (1 - t), si - sigma = si * t
            # log|si - sigma| = log(si) + log(t)
            sig1 = si * (1.0 - t)
            T1 = cheb_T(N, 2.0 * sig1 ** 2 - 1.0)
            TB1 = T1 @ (si * sig1 * (np.log(si) * w_std + w_log))
            TA1 = T1 @ (si * sig1 * np.log(si + sig1) * w_std)

            # Panel 2: [si, 1], sigma = si + h * t, sigma - si = h * t
            h = 1.0 - si
            if h > 0.0:
                sig2 = si + h * t
                T2 = cheb_T(N, np.clip(2.0 * sig2 ** 2 - 1.0, -1.0, 1.0))
                TB2 = T2 @ (h * sig2 * (np.log(h) * w_std + w_log))
                # For TA2, if si is very small, split [si, 1] at min(1, 4*si) for smooth log(si+sig)
                if si < 0.15:
                    a_mid = min(1.0, 4.0 * si)
                    h1 = a_mid - si
                    s2a = si + h1 * t
                    TA2a = cheb_T(N, np.clip(2.0 * s2a ** 2 - 1.0, -1.0, 1.0)) @ (h1 * s2a * np.log(si + s2a) * w_std)
                    h2 = 1.0 - a_mid
                    s2b = a_mid + h2 * t
                    TA2b = cheb_T(N, np.clip(2.0 * s2b ** 2 - 1.0, -1.0, 1.0)) @ (h2 * s2b * np.log(si + s2b) * w_std)
                    TA2 = TA2a + TA2b
                else:
                    TA2 = T2 @ (h * sig2 * np.log(si + sig2) * w_std)
            else:
                TA2 = 0.0
                TB2 = 0.0

            C[i, :] = (c1a / si) * ((TA1 + TA2) - (TB1 + TB2))
    else:
        g = 1.0 - 2.0 * alpha
        xR, wR = roots_jacobi(nq, g, 0.0)
        xL, wL = roots_jacobi(nq, 0.0, g)
        xg, wg = roots_legendre(nq)
        for i in range(1, N + 1):
            si = s[i]
            sig = si * (1.0 + xR) / 2.0
            wt = wR * (si / 2.0) ** (g + 1.0)
            TB1 = cheb_T(N, 2.0 * sig ** 2 - 1.0) @ (wt * sig)

            h = 1.0 - si
            if h > 0.0:
                sig = si + h * (1.0 + xL) / 2.0
                wt = wL * (h / 2.0) ** (g + 1.0)
                TB2 = cheb_T(N, np.clip(2.0 * sig ** 2 - 1.0, -1.0, 1.0)) @ (wt * sig)
            else:
                TB2 = 0.0

            sig = si * (1.0 + xg) / 2.0
            wt = wg * (si / 2.0)
            TA1 = cheb_T(N, 2.0 * sig ** 2 - 1.0) @ (wt * sig * (si + sig) ** g)
            if h > 0.0:
                sig = si + h * (1.0 + xg) / 2.0
                wt = wg * (h / 2.0)
                TA2 = cheb_T(N, np.clip(2.0 * sig ** 2 - 1.0, -1.0, 1.0)) @ (wt * sig * (si + sig) ** g)
            else:
                TA2 = 0.0

            C[i, :] = (c1a / g) * (1.0 / si) * ((TA1 + TA2) - (TB1 + TB2))
    return z, s, C


def validate_C_alpha_half(N=48):
    """Independent spot-check of C at alpha=1/2 against 30-digit mpmath.quad."""
    import mpmath as mp

    mp.mp.dps = 30
    z, s, C = build_C(0.5, N)
    pairs = [(0, 0), (0, 17), (0, N), (1, 5), (1, N), (N // 3, 17), (N // 3, N), (N - 1, N), (N, 5), (N, N)]
    max_err = 0.0
    for i, k in pairs:
        si = mp.mpf(s[i])
        if i == 0:
            val = float((2 / mp.pi) / (1 - 4 * k * k))
        else:
            fn = lambda sig: sig * mp.chebyt(k, 2 * sig ** 2 - 1) * mp.log(abs((si + sig) / (si - sig)))
            val = float((mp.quad(fn, [0, si, 1]) if si < 1 else mp.quad(fn, [0, 1])) / (mp.pi * si))
        err = abs(val - C[i, k]) / max(1e-14, abs(val))
        max_err = max(max_err, err)
    return max_err


def solve_profile(alpha, N, a_init=None, mu_init=None, max_iter=30, tol=1e-14):
    """
    Solve the reduced rational-map profile equation in Chebyshev coeffs a in R^{N+1}:
      mu(a) = -c / (C[N, :] @ a)
      F(a) = (c + mu(a) * (C[0, :] @ a)) * a - c * e_0 - mu(a) * Q @ a = 0
    where Q = T_inv @ C (maps Chebyshev coeffs a -> Chebyshev coeffs of psi/mu).
    """
    z, s, C = build_C(alpha, N)
    c = -1.0 / (2.0 - 2.0 * alpha)

    # T_val[i, k] = T*_k(z_i), T_inv maps nodal values -> Chebyshev coeffs
    T_val = cheb_T(N, 2.0 * z - 1.0).T  # (N+1, N+1)
    # Build T_inv explicitly via dct_lobatto_coeffs on identity
    T_inv = np.column_stack([dct_lobatto_coeffs(np.eye(N + 1)[:, j]) for j in range(N + 1)])
    Q = T_inv @ C

    phi0 = C[0, :].copy()
    phi1 = C[N, :].copy()

    if a_init is None:
        # Initial guess: g(z) = (1 - z)^2  (exact endpoint power at alpha=1/2)
        g0 = (1.0 - z) ** (3.0 - 2.0 * alpha)
        a = dct_lobatto_coeffs(g0)
    else:
        a = np.zeros(N + 1)
        m = min(len(a_init), N + 1)
        a[:m] = a_init[:m]

    e0 = np.zeros(N + 1)
    e0[0] = 1.0

    for it in range(max_iter):
        p0 = float(phi0 @ a)
        p1 = float(phi1 @ a)
        mu = -c / p1
        Qa = Q @ a
        F = (c + mu * p0) * a - c * e0 - mu * Qa
        res = np.max(np.abs(F))
        if res < tol:
            break
        # Jacobian DF(a) h:
        # d(mu) = (c / p1^2) (phi1 . h) = -(mu / p1) (phi1 . h)
        # DF(a) = (c + mu*p0)*I + mu * outer(a, phi0) - mu * Q
        #         - (mu / p1) * outer(p0 * a - Qa, phi1)
        J = (
            (c + mu * p0) * np.eye(N + 1)
            + mu * np.outer(a, phi0)
            - mu * Q
            - (mu / p1) * np.outer(p0 * a - Qa, phi1)
        )
        da = np.linalg.solve(J, -F)
        a = a + da

    p0 = float(phi0 @ a)
    p1 = float(phi1 @ a)
    mu = -c / p1
    L = mu ** (1.0 / (2.0 - 2.0 * alpha))
    W0 = c + mu * p0  # v'(0)
    Qa = Q @ a
    F = W0 * a - c * e0 - mu * Qa
    g_nodal = T_val @ a
    # Rescale both space and c_l to HQSW normalization f(0) = 1, f''(0) = -2:
    # Under x_hqsw = beta * x, Omega_hqsw(x_hqsw) = beta * Omega(x_hqsw / beta),
    # f_hqsw(x_hqsw) = g((x_hqsw / (beta * L))^2) satisfies f_hqsw(0) = 1 and
    # f_hqsw''(0) = 2 g'(0) / (beta^2 L^2) = -2 => L_hqsw = beta * L = sqrt(-g'(0)),
    # with c_l^hqsw = beta * c_l = -L_hqsw / L at alpha = 1/2.
    Dz = cheb_diff_matrix_z(N)
    gprime0 = float((Dz @ g_nodal)[0])
    L_hqsw = np.sqrt(-gprime0)

    return {
        "alpha": alpha,
        "N": N,
        "c": c,
        "a": a,
        "mu": mu,
        "L": L,
        "L_hqsw": L_hqsw,
        "W0": W0,
        "res_inf": float(np.max(np.abs(F))),
        "res_l1": float(np.sum(np.abs(F))),
        "g_nodal": g_nodal,
        "z": z,
        "s": s,
        "C": C,
        "Q": Q,
        "T_val": T_val,
        "T_inv": T_inv,
        "Dz": Dz,
        "iters": it + 1,
    }


def compute_linearized_spectrum(sol):
    """
    Build the linearized operator L_alpha on h(z) (z in [0, 1]):
      (L_alpha h)(z) = 2*W0*z*(g'(z)*h(z) - g(z)*h'(z))
                     + 2*mu*z*(g(z)*(C_op h)'(z) - g'(z)*(C_op h)(z))
    where C_op = C @ T_inv maps nodal values h -> nodal values of q/mu.
    """
    N = sol["N"]
    z = sol["z"]
    g = sol["g_nodal"]
    Dz = sol["Dz"]
    gp = Dz @ g
    W0 = sol["W0"]
    mu = sol["mu"]
    C_op = sol["C"] @ sol["T_inv"]  # nodal -> nodal

    # Matrix form on all N+1 nodes:
    # Local part: 2*W0*diag(z*gp) - 2*W0*diag(z*g) @ Dz
    L_loc = 2.0 * W0 * (np.diag(z * gp) - np.diag(z * g) @ Dz)
    # Nonlocal part: 2*mu*diag(z*g) @ Dz @ C_op - 2*mu*diag(z*gp) @ C_op
    L_nl = 2.0 * mu * (np.diag(z * g) @ (Dz @ C_op) - np.diag(z * gp) @ C_op)
    Lmat = L_loc + L_nl

    # Verify exact symmetry modes on the discrete operator!
    h_time = z * gp
    h_scale = (2.0 - 2.0 * sol["alpha"]) * g + 2.0 * z * gp
    res_time = np.linalg.norm(Lmat @ h_time - 1.0 * h_time) / np.linalg.norm(h_time)
    res_scale = np.linalg.norm(Lmat @ h_scale) / np.linalg.norm(h_scale)

    # Note: row 0 (z = 0) is identically zero because of the factor z, whereas
    # at z = 1, g(1) = 0 but g'(1) != 0 (linear free-boundary vanishing!), so row N
    # is NONZERO and MUST be retained (keeping h(1) free, as required by h_time(1) = g'(1) != 0).
    # Stripping row 0 alone gives L_bdy = Lmat[1:, 1:] (the physical free-boundary operator);
    # the full (N+1)x(N+1) matrix Lmat recovers both lambda = 1 and lambda = 0.
    evals_full = np.linalg.eigvals(Lmat)
    idx_full = np.argsort(-evals_full.real)
    evals_full = evals_full[idx_full]

    L_bdy = Lmat[1:, 1:]
    evals_bdy = np.linalg.eigvals(L_bdy)
    idx_bdy = np.argsort(-evals_bdy.real)
    evals_bdy = evals_bdy[idx_bdy]

    # Legacy Dirichlet-clamped interior block (h(1) = 0), kept for diagnostic comparison only:
    L_int = Lmat[1:N, 1:N]
    evals_int = np.linalg.eigvals(L_int)
    evals_int = evals_int[np.argsort(-evals_int.real)]

    # Identify time-shift mode (~1.0) and leading nontrivial modes on the physical L_bdy
    nontriv = [ev for ev in evals_bdy if abs(ev - 1.0) > 1e-2]
    return {
        "res_time_mode": float(res_time),
        "res_scale_mode": float(res_scale),
        "g_prime_1": float(gp[-1]),
        "top_full_evals": [(float(ev.real), float(ev.imag)) for ev in evals_full[:12]],
        "top_bdy_evals": [(float(ev.real), float(ev.imag)) for ev in evals_bdy[:12]],
        "top_int_evals": [(float(ev.real), float(ev.imag)) for ev in evals_int[:12]],
        "leading_nontriv": [(float(ev.real), float(ev.imag)) for ev in nontriv[:10]],
        "max_re_nontriv": float(max(ev.real for ev in nontriv)),
        "num_unstable_nontriv": int(sum(1 for ev in nontriv if ev.real > 1e-6)),
    }


def cap_feasibility_forecast(sol, M_ext=192):
    """
    Numerical rational-map CAP feasibility estimate in unweighted Chebyshev l1(N_0):
      A = A_G (+) delta * I_tail,   delta = 1 / W0,   W0 = c + mu * p0
      Y  >= ||A F(a)||_1
      Z  >= ||I - A DF(a)||_{1->1}
      B  >= ||Bop||_{1,1->1},  Bop(h,h) = mu*(phi0.h)*A h - beta(h)*R h
      kappa >= ||beta||_1 = ||phi1||_inf / |p1|
    """
    alpha = sol["alpha"]
    N = sol["N"]
    c = sol["c"]
    a = sol["a"]
    mu = sol["mu"]
    W0 = sol["W0"]
    Q = sol["Q"]
    phi0 = sol["C"][0, :]
    phi1 = sol["C"][N, :]
    p0 = float(phi0 @ a)
    p1 = float(phi1 @ a)
    Qa = Q @ a

    # Finite Jacobian J_G and inverse A_G
    J_G = (
        W0 * np.eye(N + 1)
        + mu * np.outer(a, phi0)
        - mu * Q
        - (mu / p1) * np.outer(p0 * a - Qa, phi1)
    )
    A_G = np.linalg.inv(J_G)
    norm_AG = float(np.max(np.sum(np.abs(A_G), axis=0)))
    delta = 1.0 / W0
    sigma_min = float(np.linalg.svd(J_G, compute_uv=False)[-1])

    # Extended resolution M_ext to measure finite->tail residual and tail columns of Q
    _, _, C_ext = build_C(alpha, M_ext)
    T_inv_ext = np.column_stack([dct_lobatto_coeffs(np.eye(M_ext + 1)[:, j]) for j in range(M_ext + 1)])
    Q_ext = T_inv_ext @ C_ext
    a_ext = np.zeros(M_ext + 1)
    a_ext[: N + 1] = a
    phi0_ext = C_ext[0, :]
    phi1_ext = C_ext[M_ext, :]
    Qa_ext = Q_ext @ a_ext
    e0_ext = np.zeros(M_ext + 1)
    e0_ext[0] = 1.0
    F_ext = W0 * a_ext - c * e0_ext - mu * Qa_ext

    # Y = ||A_G F_finite||_1 + |delta| * ||F_tail||_1
    Y_fin = float(np.sum(np.abs(A_G @ F_ext[: N + 1])))
    Y_tail = float(abs(delta) * np.sum(np.abs(F_ext[N + 1 :])))
    Y = Y_fin + Y_tail

    # Measure ||Q_ext e_k||_1 for tail columns k = N+1 .. M_ext
    col_l1_Q = np.sum(np.abs(Q_ext), axis=0)
    tail_Q_max = float(np.max(col_l1_Q[N + 1 :]))
    # Fit tail decay law ||Q e_k||_1 ~ C_Q * k^(-p) on k in [N+1, M_ext]
    ks = np.arange(N + 1, M_ext + 1, dtype=float)
    slope_Q, intercept_Q = np.polyfit(np.log(ks), np.log(col_l1_Q[N + 1 :]), 1)

    # Tail columns of (I - A DF(a)):
    # For k > N, (I - A DF(a)) e_k = -A_G (DF(a) e_k)_fin + (I - delta*W0) e_k - delta*(DF(a) e_k)_tail
    # Since delta * W0 = 1, the diagonal cancels!
    # DF(a) e_k = W0 e_k + mu * phi0[k] * a - mu * Q e_k - (mu / p1) * phi1[k] * (p0*a - Qa)
    Z_tail_cols = []
    for k in range(N + 1, M_ext + 1):
        v = mu * phi0_ext[k] * a_ext - mu * Q_ext[:, k] - (mu / p1) * phi1_ext[k] * (p0 * a_ext - Qa_ext)
        Av_fin = A_G @ v[: N + 1]
        Av_tail = delta * v[N + 1 :]
        Z_tail_cols.append(float(np.sum(np.abs(Av_fin)) + np.sum(np.abs(Av_tail))))
    Z_tail_max = float(max(Z_tail_cols))

    # Finite columns of (I - A DF(a)) (aliasing + tail rows):
    Z_fin_cols = []
    for k in range(N + 1):
        v_tail = -mu * Q_ext[N + 1 :, k] + (mu / p1) * phi1_ext[k] * Qa_ext[N + 1 :]
        Z_fin_cols.append(float(abs(delta) * np.sum(np.abs(v_tail))))
    Z_fin_max = float(max(Z_fin_cols))
    Z = max(Z_fin_max, Z_tail_max)

    # kappa = ||phi1||_inf / |p1|
    kappa = float(np.max(np.abs(phi1_ext)) / abs(p1))

    # B = ||Bop|| where Bop(h, h) = mu * (phi0.h) * A h - beta(h) * R h, R = A(J - c I)
    # Quick conservative upper bound (and exact finite-block check):
    # ||A|| = max(||A_G||, |delta|), ||R|| <= ||I - c A|| + Z
    norm_A = max(norm_AG, abs(delta))
    # Exact finite R_G = A_G (J_G - c I) = I - c A_G
    R_G = np.eye(N + 1) - c * A_G
    norm_RG = float(np.max(np.sum(np.abs(R_G), axis=0)))
    norm_R_tail = abs(1.0 - c * delta) + Z_tail_max
    norm_R = max(norm_RG, norm_R_tail)
    B_est = abs(mu) * float(np.max(np.abs(phi0_ext))) * norm_A + kappa * norm_R

    # Check radii polynomial S(r) = Y/r + Z + B*r*(2 - kappa*r)/(1 - kappa*r)^2 < 1
    rs = np.logspace(-13, -1, 5000)
    valid = []
    for r in rs:
        if kappa * r >= 0.99:
            continue
        S = Y / r + Z + B_est * r * (2.0 - kappa * r) / ((1.0 - kappa * r) ** 2)
        if S < 1.0:
            valid.append((r, S))

    return {
        "N": N,
        "M_ext": M_ext,
        "sigma_min_JG": sigma_min,
        "norm_AG": norm_AG,
        "delta": delta,
        "Y_fin": Y_fin,
        "Y_tail": Y_tail,
        "Y": Y,
        "Z_fin_max": Z_fin_max,
        "Z_tail_max": Z_tail_max,
        "Z": Z,
        "tail_Q_max": tail_Q_max,
        "tail_Q_slope": float(slope_Q),
        "kappa": kappa,
        "B_est": B_est,
        "cap_passes": len(valid) > 0,
        "r_lo": float(valid[0][0]) if valid else None,
        "r_hi": float(valid[-1][0]) if valid else None,
        "decades": float(np.log10(valid[-1][0] / valid[0][0])) if valid else 0.0,
        "min_S": float(min(v[1] for v in valid)) if valid else None,
    }


def main():
    t0 = time.time()
    print("=== 1. Quadrature validation at alpha = 0.5 ===")
    qerr = validate_C_alpha_half(N=48)
    print(f"Max relative error of build_C(0.5, 48) vs 30-digit mpmath: {qerr:.3e}")
    assert qerr < 1e-10, f"Quadrature check failed: {qerr}"

    print("\n=== 2. Profile + Linearized Spectrum Sweep (alpha -> 1/2) ===")
    alphas = [0.30, 0.40, 0.45, 0.49, 0.50]
    sweep_results = {}
    a_prev = None
    for alpha in alphas:
        sol96 = solve_profile(alpha, 96, a_init=a_prev)
        a_prev = sol96["a"]
        spec96 = compute_linearized_spectrum(sol96)

        # Coefficient decay slope on k in [20, 80]
        ks = np.arange(20, 81, dtype=float)
        ak = np.abs(sol96["a"][20:81])
        mask = ak > 1e-15
        slope_a = float(np.polyfit(np.log(ks[mask]), np.log(ak[mask]), 1)[0]) if np.sum(mask) > 5 else float("nan")

        print(
            f"alpha={alpha:.2f} | L={sol96['L']:.10f} (L_hqsw={sol96['L_hqsw']:.10f}) "
            f"| W0={sol96['W0']:.8f} | res={sol96['res_inf']:.2e} "
            f"| a_k~k^{slope_a:.2f} (pred -{7-4*alpha:.2f})"
        )
        print(
            f"   spec(N=96): res_time={spec96['res_time_mode']:.2e}, res_scale={spec96['res_scale_mode']:.2e}, "
            f"unstable_nontriv={spec96['num_unstable_nontriv']}, max_Re_nontriv={spec96['max_re_nontriv']:.6f}"
        )
        top5 = ", ".join(f"{r:.5f}{i:+.5f}j" if abs(i) > 1e-6 else f"{r:.5f}" for r, i in spec96["leading_nontriv"][:5])
        print(f"   top 5 nontrivial: [{top5}]")

        sweep_results[f"{alpha:.2f}"] = {
            "L": sol96["L"],
            "L_hqsw": sol96["L_hqsw"],
            "W0": sol96["W0"],
            "mu": sol96["mu"],
            "res_inf": sol96["res_inf"],
            "coeff_slope": slope_a,
            "pred_slope": -(7.0 - 4.0 * alpha),
            "spec96": spec96,
        }

    print("\n=== 3. Resolution Convergence at alpha = 0.50 (N = 48, 64, 96, 128, 192) ===")
    conv_05 = {}
    a_prev = None
    for N in [48, 64, 96, 128, 192]:
        sol = solve_profile(0.50, N, a_init=a_prev)
        a_prev = sol["a"]
        spec = compute_linearized_spectrum(sol)
        top5 = ", ".join(f"{r:.6f}{i:+.6f}j" if abs(i) > 1e-6 else f"{r:.6f}" for r, i in spec["leading_nontriv"][:5])
        print(
            f"N={N:3d} | L={sol['L']:.12f} | res={sol['res_inf']:.2e} "
            f"| unstable={spec['num_unstable_nontriv']} | max_Re_nontriv={spec['max_re_nontriv']:.8f}"
        )
        print(f"       top 5 nontrivial: [{top5}]")
        conv_05[str(N)] = {
            "L": sol["L"],
            "L_hqsw": sol["L_hqsw"],
            "W0": sol["W0"],
            "res_inf": sol["res_inf"],
            "spec": spec,
        }

    print("\n=== 4. CAP Feasibility Forecast at alpha = 0.50 (N=96, M_ext=192) ===")
    sol96_05 = solve_profile(0.50, 96)
    cap_05 = cap_feasibility_forecast(sol96_05, M_ext=192)
    for k, v in cap_05.items():
        print(f"  {k}: {v}")

    print("\n=== 5. Cross-check CAP Feasibility at alpha = 0.30 (N=96, M_ext=192) ===")
    sol96_03 = solve_profile(0.30, 96)
    cap_03 = cap_feasibility_forecast(sol96_03, M_ext=192)
    for k, v in cap_03.items():
        print(f"  {k}: {v}")

    from pathlib import Path
    out_path = Path(__file__).parent / "hqsw_fullplane_spectrum.json"
    with open(out_path, "w") as fp:
        json.dump(
            {
                "quad_err_alpha_half": qerr,
                "sweep": sweep_results,
                "convergence_alpha_050": conv_05,
                "cap_forecast_050": cap_05,
                "cap_forecast_030": cap_03,
                "elapsed_sec": time.time() - t0,
            },
            fp,
            indent=2,
        )
    print(f"\nSaved results to {out_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
