"""Generate publication-grade vector figures for the HQSW 1D-gSQG CAP & compactification paper.

Outputs:
  paper/figures/fig1_alpha_half_cap.pdf
  paper/figures/fig2_halfplane_compactification.pdf
  paper/figures/fig3_spectral_contrast.pdf
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[2]
VAL = REPO / "validate"
OUT = REPO / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
})


def make_fig1() -> None:
    cand = json.loads((VAL / "hqsw_alpha_half_candidate.json").read_text())
    cert = json.loads((VAL / "hqsw_alpha_half_certified.json").read_text())
    a = np.array(cand["a"], dtype=float)
    N = len(a) - 1

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.7), dpi=300)

    # Panel (a): Numerical Chebyshev coefficient decay |\bar{a}_k| vs k^-5 prediction + inset profile \bar{a}(z)
    ks = np.arange(1, N + 1)
    ak = np.abs(a[1:])
    ax1.loglog(ks, ak, "o-", markersize=2.6, linewidth=0.9, color="#1F5A92",
               label=r"$|\bar{a}_k|$ ($N=96$; $\ell^1$ err $\leq 10^{-7}$)")
    ref_k = np.array([10.0, 96.0])
    c_ref = ak[29] * (30.0 ** 5)
    ax1.loglog(ref_k, c_ref * ref_k ** (-5.0), "--", color="#C0392B", linewidth=1.2,
               label=r"Asymptotic $O(k^{-5})$ (measured slope $-4.91$)")
    ax1.set_xlabel(r"Chebyshev index $k$")
    ax1.set_ylabel(r"Coefficient magnitude $|\bar{a}_k|$")
    ax1.set_title(r"(a) Numerical $\alpha = 1/2$ spectrum ($L^* \in [14.30328480, 14.30329784]$)", fontsize=9.6)
    ax1.legend(loc="lower left", frameon=True, framealpha=0.92)
    ax1.grid(True, which="both", linestyle=":", alpha=0.35)

    # Inset: physical profile \bar{a}(z) on z = (x/L)^2 in [0, 1]
    ax_in = ax1.inset_axes([0.54, 0.54, 0.43, 0.40])
    z = np.linspace(0.0, 1.0, 200)
    u = 2.0 * z - 1.0
    th = np.arccos(np.clip(u, -1.0, 1.0))
    T = np.cos(np.outer(np.arange(N + 1), th))
    prof = a @ T
    ax_in.plot(z, prof, color="#1F5A92", linewidth=1.4)
    ax_in.set_xlabel(r"$z = (x/L)^2$", fontsize=7.2, labelpad=1)
    ax_in.set_ylabel(r"$\bar{a}(z)$", fontsize=7.2, labelpad=1)
    ax_in.tick_params(labelsize=6.8)
    ax_in.grid(True, linestyle=":", alpha=0.4)

    # Panel (b): Contraction ratio S(r) < 1 on certified interval [1e-7, 0.03]
    pb = cert["summaries"]
    Y_c, Z_c, B_c, k_c = pb["Y"], pb["Z"], pb["B"], pb["kappa"]

    rs = np.logspace(-9.0, -1.30, 600)
    S_cert = Y_c / rs + Z_c + B_c * rs * (2.0 - k_c * rs) / (1.0 - k_c * rs) ** 2

    ax2.semilogx(rs, S_cert, color="#1F5A92", linewidth=1.8,
                 label=r"60-digit interval bound $S(r)$ ($Y \leq 1.5135\times 10^{-9}$)")
    ax2.axhline(1.0, color="#C0392B", linestyle=":", linewidth=1.3,
                label=r"Contraction threshold $S(r) = 1$")
    ax2.axvspan(1e-7, 0.03, color="#2CA02C", alpha=0.11,
                label=r"Certified contraction range $[10^{-7}, 0.03]$")
    ax2.set_ylim(0.35, 1.25)
    ax2.set_xlim(1e-9, 5e-2)
    ax2.set_xlabel(r"Ball radius $r$ in $\ell^1(\mathbb{N}_0)$")
    ax2.set_ylabel(r"Contraction ratio $S(r)$")
    ax2.set_title(r"(b) Infinite-dimensional contraction certificate ($S(r) < 1$)")
    ax2.legend(loc="upper center", frameon=True, framealpha=0.94, fontsize=7.6)
    ax2.grid(True, which="both", linestyle=":", alpha=0.35)

    plt.tight_layout(w_pad=1.6)
    fig.savefig(OUT / "fig1_alpha_half_cap.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig2() -> None:
    hp = json.loads((VAL / "hqsw_halfplane_clean.json").read_text())
    sw = hp["sweep"]
    alphas = sorted(float(k) for k in sw.keys())
    cl_cth = [sw[f"{a:.2f}"]["c_l"] for a in alphas]
    tcl = [sw[f"{a:.2f}"]["tilde_c_l"] for a in alphas]
    tcth = [sw[f"{a:.2f}"]["tilde_c_theta"] for a in alphas]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.65), dpi=300)

    # Panel (a): Free exponents across alpha in [0.10, 0.49] approaching exact Burgers at 0.5
    ax1.semilogy(alphas, cl_cth, "o-", color="#1F5A92", linewidth=1.5, label=r"$c_l / c_\theta$")
    ax1.semilogy(alphas, tcl, "s-", color="#D95F02", linewidth=1.4, label=r"$\tilde{c}_l$")
    ax1.semilogy(alphas, tcth, "^-", color="#1B7837", linewidth=1.4, label=r"$\tilde{c}_\theta$")
    # Exact Burgers limit at alpha = 0.5
    ax1.scatter([0.5, 0.5, 0.5], [3.0, 1.5, 0.5], marker="*", s=75, color="#C0392B", zorder=5,
                label=r"Exact Burgers limit $(3, 1.5, 0.5)$")
    ax1.set_xlabel(r"Fractional order $\alpha$")
    ax1.set_ylabel("Self-similar scaling exponents")
    ax1.set_xlim(0.08, 0.52)
    ax1.set_title(r"(a) Half-plane compactified exponents ($N = 48$)")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92)
    ax1.grid(True, which="both", linestyle=":", alpha=0.35)

    # Panel (b): Geometric convergence at alpha = 0.25
    conv = hp["conv_025"]
    Ns = sorted(int(k) for k in conv.keys())
    last_c = [conv[str(n)]["last_coeff"] for n in Ns]
    res_ode = [conv[str(n)]["res_ode_inf"] for n in Ns]
    ax2.semilogy(Ns, last_c, "o-", color="#1F5A92", linewidth=1.6,
                 label=r"Last coeff. $|a_N|$ ($\sim 1.334^{-N}$)")
    ax2.semilogy(Ns, res_ode, "s--", color="#D95F02", linewidth=1.5,
                 label=r"ODE residual $\|\mathrm{res}\|_\infty$")
    ax2.axhline(1.1e-2, color="#C0392B", linestyle=":", linewidth=1.3,
                label=r"Truncated-domain error ($1.1\times 10^{-2}$)")
    ax2.set_xlabel(r"Chebyshev degree $N$")
    ax2.set_ylabel("Error / tail coefficient")
    ax2.set_xticks(Ns)
    ax2.set_ylim(1e-11, 2e-1)
    ax2.set_title(r"(b) Pre-asymptotic geometric decay at $\alpha = 0.25$")
    ax2.legend(loc="upper right", bbox_to_anchor=(0.99, 0.85), frameon=True, framealpha=0.94, fontsize=7.4)
    ax2.grid(True, which="both", linestyle=":", alpha=0.35)

    plt.tight_layout(w_pad=1.6)
    fig.savefig(OUT / "fig2_halfplane_compactification.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig3() -> None:
    fspec = json.loads((VAL / "hqsw_fullplane_spectrum.json").read_text())
    hspec = json.loads((VAL / "hqsw_halfplane_spectrum.json").read_text())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.85), dpi=300)

    # Panel (a): Full-plane alpha=1/2 free-boundary collocation vs clamped h(1)=0 artifact
    conv50 = fspec["convergence_alpha_050"]
    Ns = sorted(int(k) for k in conv50.keys())
    re_bdy = [conv50[str(n)]["spec"]["max_re_nontriv"] for n in Ns]
    re_int = [conv50[str(n)]["spec"]["top_int_evals"][1][0] for n in Ns]
    ax1.plot(Ns, re_bdy, "o-", color="#1F5A92", linewidth=1.8,
             label=r"Free-boundary $L_{\mathrm{bdy}}$ ($\max\,\mathrm{Re}\,\lambda_{\mathrm{nontriv}}$)")
    ax1.plot(Ns, re_int, "s--", color="#C0392B", linewidth=1.4, alpha=0.85,
             label=r"Clamped $h(1)=0$ artifact ($L_{\mathrm{int}}$)")
    ax1.axhline(0.0, color="#222222", linestyle=":", linewidth=1.0,
                label=r"Stability threshold $\mathrm{Re}\,\lambda = 0$")
    for n_val, r_val in zip(Ns, re_bdy):
        ax1.text(n_val, r_val - 0.08, f"${r_val:.3f}$", ha="center", va="top", fontsize=7.5, color="#1F5A92")
    for n_val, r_val in zip(Ns, re_int):
        ax1.text(n_val, r_val + 0.06, f"${r_val:.3f}$", ha="center", va="bottom", fontsize=7.3, color="#7B1D1D")
    ax1.set_xlabel(r"Chebyshev degree $N$ (full-plane $\alpha = 1/2$)")
    ax1.set_ylabel(r"$\mathrm{Re}\,\lambda$")
    ax1.set_xticks(Ns)
    ax1.set_ylim(-2.35, 0.22)
    ax1.set_title(r"(a) Full-plane $\alpha = 1/2$ collocation drift vs. clamped $h(1)=0$")
    ax1.legend(loc="upper left", bbox_to_anchor=(0.01, 0.89), frameon=True, framealpha=0.94, fontsize=7.4)
    ax1.grid(True, linestyle=":", alpha=0.4)

    # Panel (b): Half-plane weighted collocation diagnostic across alpha
    smap = hspec["spectrum_map"]
    alphas = sorted(float(k) for k in smap.keys())
    gaps = [smap[f"{a:.2f}"]["max_re_nontriv_g088"] for a in alphas]
    ax2.plot(alphas, gaps, "s-", color="#1B7837", linewidth=1.8, markersize=5.5,
             label=r"$\max\,\mathrm{Re}\,\lambda_{\mathrm{nontriv}}$ ($\gamma = 0.88$)")
    ax2.fill_between(alphas, gaps, -0.40, color="#1B7837", alpha=0.12)
    ax2.axhline(0.0, color="#222222", linestyle="--", linewidth=1.0,
                label=r"Stability threshold $\mathrm{Re}\,\lambda = 0$")
    ax2.set_xlabel(r"Fractional order $\alpha$ (half-plane focusing)")
    ax2.set_ylabel(r"Max nontrivial $\mathrm{Re}\,\lambda$")
    ax2.set_ylim(-0.39, 0.06)
    ax2.set_title(r"(b) Half-plane weighted collocation ($\gamma = 0.88$, $N = 56$)")
    ax2.legend(loc="upper left", bbox_to_anchor=(0.02, 0.84), frameon=True, framealpha=0.94, fontsize=7.6)
    ax2.grid(True, linestyle=":", alpha=0.4)

    plt.tight_layout(w_pad=1.6)
    fig.savefig(OUT / "fig3_spectral_contrast.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    print("Wrote fig1_alpha_half_cap.pdf, fig2_halfplane_compactification.pdf, fig3_spectral_contrast.pdf")
