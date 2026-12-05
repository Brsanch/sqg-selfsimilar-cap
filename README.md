# sqg-selfsimilar-cap

Companion code and data for the paper:

> **Computer-Assisted Enclosures for the Critical 1D Generalized SQG Profile and Algebraic Compactification for Half-Plane Profiles**  
> Bryan Sanchez (`bryansanchez.bas@gmail.com`, ORCID `0009-0000-6080-5407`)  
> Release: [`v1.0.2`](https://github.com/Brsanch/sqg-selfsimilar-cap/releases/tag/v1.0.2) · License: [MIT `LICENSE`](LICENSE)  
> Manuscript: [`paper/sqg_selfsimilar_cap_and_compactification.pdf`](paper/sqg_selfsimilar_cap_and_compactification.pdf) ([LaTeX source](paper/sqg_selfsimilar_cap_and_compactification.tex))

**Preprint.**

## What this adds

The qualitative theory at $\alpha = 1/2$ (existence, positivity, simplicity of the leading eigenvalue, uniqueness up to scaling) is due to Huang, Tong, and Wei, who also computed the leading eigenvalue numerically ($\approx 0.2896$), and the one-dimensional gSQG profiles are due to Hou, Qin, Sire, and Wu. This repository supplies interval-arithmetic enclosures of the exact critical profile in $\ell^1$ Chebyshev coordinates, of the support radius $L^*(1/2)$, of the leading eigenvalue, and of the free-boundary slope, plus a closed-form zero-aliasing Galerkin operator for the logarithmic kernel. The techniques (radii polynomials, Chebyshev series, interval and ball arithmetic) are standard; the contribution is their validated application to this profile. The essential-spectrum statement for the local linearized operator is proved on paper, the half-plane compactification rests on an analytic cancellation identity (proved on paper) together with floating-point numerics, and the half-plane and spectral-diagnostic parts are not computer-assisted proofs.

## Overview

This repository provides interval- and ball-arithmetic verification scripts and floating-point spectral diagnostics for the one-dimensional self-similar finite-time blowup profiles of the inviscid generalized surface quasi-geostrophic (gSQG) reductions studied by Hou, Qin, Sire, and Wu (*Discrete Contin. Dyn. Syst.* **56** (2026), 379–421; `arXiv:2603.11301`). At the critical logarithmic parameter $\alpha = 1/2$, the full-plane profile equation reduces to the compact self-adjoint De Gregorio eigenproblem of Huang, Tong, and Wei (*Comm. Math. Phys.* **402** (2023), 2791–2829; `arXiv:2209.08232`; see also Huang, Qin, Wang, and Wei, *Arch. Ration. Mech. Anal.* **248** (2024), art. 22), where qualitative existence, positivity on $(0, 1)$, simplicity of the leading eigenvalue, and global uniqueness up to scaling among positive profiles were established for its leading eigenfunction.

The codebase separates **rigorous 60-digit interval- and ball-arithmetic CAP scripts** from **floating-point numerical diagnostic scripts**:

### 1. Rigorous Interval- and Ball-Arithmetic Proofs ($\alpha = 1/2$, Full-Plane)

- **Profile, support-radius, and eigenvalue enclosure (`validate/hqsw_alpha_half_certify.py`):**
  Uses the exact zero-aliasing shifted-Chebyshev continuum Galerkin matrix $Q_{j,k}$, closed-form endpoint functionals $\phi_0, \phi_1$, elementary all-$k$ $\ell^1(\mathbb{N}_0)$ tail bounds, and a nonlinear rational-map radii-polynomial argument in 60-digit `mpmath.iv` interval arithmetic at $N = 96$ ($J_{\mathrm{extra}} = 80$). Certifies an exact solution $a^* \in \ell^1(\mathbb{N}_0)$ with $\|a^* - \bar{a}\|_1 \le 10^{-7}$ (locally unique in $\overline{B}_{0.03}(\bar{a})$) and outward-rounded support-radius enclosure (under $a(0) = 1$, $c_l = -1$)
  $$L^*(1/2) \in [14.30328480,\; 14.30329784].$$
- **Global positivity, $C^1([0, 1])$ slope, and eigenvalue enclosure (`validate/verify_global_positivity.py`):**
  Pure 60-digit `mpmath.iv` interval subdivision on $[0, 0.9998]$ combined with an interval kernel estimate on $[0, 0.999]$ and analytic tail bound on $[0.999, 1)$ certifies $a^*(z) > 0$ for all $z \in [0, 1)$, the boundary-slope bound $c_1 = -a^{*\prime}(1) \ge 0.1867$, $W_0^* \in [4.141874, 4.141882]$, and the simple leading eigenvalue $\lambda^* = W_0^*/L^*(1/2) \in [0.28957481, 0.28957554]$.
- **FLINT/Arb C ball-arithmetic re-implementation (`validate/hqsw_alpha_half_certify_arb.py`):**
  Self-contained re-implementation using outward-rounded FLINT/Arb C ball arithmetic (`python-flint` 0.9.0, `flint.arb` at 60 decimal digits / 203-bit precision, with zero `mpmath` or NumPy calls). It shares the analytic formulas and the dyadic witness with the `mpmath.iv` script, so agreement tests the arithmetic and the implementation, not the formulas. It reconstructs $Q_{j,k}, \phi_0, \phi_1$, verifies all operator bounds ($Y, Z_0, Z_1, Z, B, \kappa$) and contraction ratios $S(10^{-7}) \le 0.468335 < 1$, $S(0.03) \le 0.825037 < 1$ (agreeing to all binary64 digits with `mpmath.iv`), encloses $L^*(1/2), W_0^*, \lambda^*$, verifies the Hilbert–Schmidt leading-eigenvalue inequality $2(\lambda^*)^2 > \|\mathcal{T}\|_{\mathrm{HS}}^2 = \frac{1}{9} + \frac{1}{3\pi^2}$, and re-certifies global positivity on $[0, 1)$ and $c_1 \ge 0.1867$ in $< 1$ s, writing `validate/hqsw_alpha_half_certified_arb.json`.
- **Auxiliary consistency checks (`validate/hqsw_consistency_checks.py`):**
  Cross-checks the closed-form operators against 35-digit adaptive quadrature, tests tail bounds against direct summations up to $k = 1000$, verifies the remainder identity in 50-digit arithmetic, checks lossless integer-tuple interval decoding under $1\%$ bound inflation, compares $L^*(1/2)$ against the $N = 192$ collocation solution, and verifies SHA-256 digests of the certificate inputs.
- **Auxiliary Lean 4 algebraic checks (`lean/SqgSelfSimilar/HqswAlphaHalfBackbone.lean`):**
  Checks the scalar algebraic identities, elementary polynomial inequalities, and rational endpoint inequalities used in Sections 2 and 3.

### 2. Floating-Point Numerical Diagnostics (Non-Rigorous)

- **Full-plane linearized collocation (`validate/hqsw_fullplane_spectrum.py`):**
  Computes Chebyshev collocation spectra of the linearized operator across $\alpha \in [0.30, 0.50]$ and $N \in \{48, 64, 96, 128, 192\}$, illustrating recovery of $\lambda_{\mathrm{time}} = 1$, finite-$N$ drift of the rightmost nontrivial collocation eigenvalues, and the spurious boundary pair induced by erroneously clamping $h(1) = 0$.
- **Half-plane algebraic compactification (`validate/hqsw_halfplane_clean.py`):**
  Solves the half-plane focusing profile equation ($\alpha \in [0.10, 0.49]$) in the compactified coordinate $y = (1 + x^2)^{-\beta_\infty}$ ($\beta_\infty = (p + 2\alpha - 1)/2$), eliminating far-field Jacobian singularity and infinite-domain truncation error.
- **Half-plane weighted linearized collocation (`validate/hqsw_halfplane_spectrum.py`):**
  Computes polynomially weighted Chebyshev collocation spectra ($\gamma \in \{0.75, 0.88\}$, $N = 56$) across $\alpha \in [0.10, 0.49]$.

## Reproducing the Results

Originally run with Python 3.9.6, `mpmath` 1.3.0, `python-flint` 0.9.0 (FLINT/Arb), `numpy` 2.0.2, `scipy` 1.13.1, and `matplotlib` 3.9.4. Steps 1 to 5 were re-run for this release under Python 3.13.9 with `mpmath` 1.3.0 and `python-flint` 0.9.0 and reproduced the committed certificates.

```bash
# 1. Re-run the 60-digit mpmath.iv interval CAP from scratch
python3 validate/hqsw_alpha_half_certify.py

# 2. Certify global positivity on [0, 1), slope c_1 >= 0.1867, and lambda* (mpmath.iv)
python3 validate/verify_global_positivity.py

# 3. FLINT/Arb C ball-arithmetic re-implementation (zero mpmath calls)
uv run --with python-flint python3 validate/hqsw_alpha_half_certify_arb.py

# 4. Run auxiliary consistency checks against quadrature, N=192, and SHA-256 digests
python3 validate/hqsw_consistency_checks.py

# 5. Run floating-point numerical diagnostics (optional)
python3 validate/hqsw_fullplane_spectrum.py
python3 validate/hqsw_halfplane_clean.py
python3 validate/hqsw_halfplane_spectrum.py

# 6. Regenerate vector figures
python3 paper/scripts/make_sqg_figures.py

# 7. Everything above plus the Lean build, pinned digests and a zero-warning LaTeX build
scripts/gate.sh
```

`SHA256SUMS` pins the digests of the manuscript, scripts, certificates, and Lean sources. The Lean file checks scalar algebraic identities and rational inequalities only, not the full theorem. `lean/` builds against Lean 4.29.0 and Mathlib `v4.29.0` (`cd lean && lake build`).

## Repository Structure

```text
.
├── LICENSE
├── SHA256SUMS                           Pinned digests of the files that define the results
├── AI_USAGE.md                          Log of AI-assisted work
├── scripts/
│   ├── gate.sh                          Re-runs certificates, Lean, LaTeX, digest and hygiene checks
│   └── compare_json.py                  Tolerance-aware comparison used by the gate
├── paper/
│   ├── sqg_selfsimilar_cap_and_compactification.{tex,pdf}
│   ├── figures/                         Vector PDF figures (Figures 1–3)
│   └── scripts/make_sqg_figures.py      Reproducible figure generator
├── validate/
│   ├── hqsw_interval.py                 Lossless 60-digit mpmath.iv interval helpers
│   ├── hqsw_alpha_half_certify.py       Infinite-dimensional mpmath.iv CAP at alpha = 1/2
│   ├── hqsw_alpha_half_certify_arb.py   60-digit FLINT/Arb re-implementation
│   ├── verify_global_positivity.py      60-digit global positivity and slope certifier
│   ├── hqsw_consistency_checks.py       Auxiliary quadrature, tail, and digest checks
│   ├── hqsw_fullplane_spectrum.py       Full-plane linearized collocation diagnostic
│   ├── hqsw_halfplane_clean.py          Compactified half-plane profile solver
│   ├── hqsw_halfplane_spectrum.py       Weighted half-plane collocation diagnostic
│   └── *.json                           Lossless interval/ball certificates and diagnostic data
└── lean/
    ├── lakefile.toml
    ├── lean-toolchain
    └── SqgSelfSimilar/HqswAlphaHalfBackbone.lean
```

## License

This project is licensed under the MIT License; see [LICENSE](LICENSE). Tagged release: [`v1.0.2`](https://github.com/Brsanch/sqg-selfsimilar-cap/releases/tag/v1.0.2).
