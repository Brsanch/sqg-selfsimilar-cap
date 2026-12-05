# AI-assisted internal review, 2026-12-05

This is an AI-assisted internal read-through of the manuscript and code. It is not a substitute for expert human review, and it does not certify the results.

- Reviewer: OpenAI Codex CLI 0.174.0 (an AI tool), run read-only on a frozen copy of the repository.
- Reviewed state: commit `817fa75` of this repository (manuscript `.tex` SHA-256 `00eb44ac70bf97c42aa06eb3c632e41a0b95056d93ff3a0b83183f7752bae331`, `.pdf` SHA-256 `f5fd270a2c71dcdd45d5e855ccfd76e0c09dcf49de80583425cc890fede43940`).
- Scope: claims versus statements, line-by-line mathematical checks, reconciliation of figures and tables against the archived JSON, the Lean file, prior-work attribution, and reproducibility.
- The certificate scripts were re-run separately by the author's tooling (outputs compared to the committed JSON by `scripts/gate.sh`).
- The findings below were all addressed in the text or accepted as limitations in the commits that follow `817fa75` on this branch. Dispositions are listed honestly, including what was not done.

| ID | Topic | Disposition |
|---|---|---|
| F01 | Lemma 2(4): fourth-order tail claim ignored the constant column | Fixed: two-term bound stated; the constant-column term is kept, as the code does. |
| F02 | Claims about a non-self-adjoint alpha != 1/2 family | Fixed: claims removed; the argument is described as not using self-adjointness of the alpha = 1/2 operator. |
| F03 | Comparison against a truncated-domain number from earlier work | Fixed: comparison and plotted benchmark line removed from text, caption and Figure 2(b). |
| F04 | Half-plane convergence claims lacking archived data | Fixed: claims restricted to what `validate/hqsw_halfplane_clean.json` archives (alpha = 0.25 sweep over N, N = 48 residuals). |
| F05 | Endpoint multiplier presented as a continuum spectral statement | Fixed: restated as a property of the discretized operator only. |
| F06 | Symmetry-mode filter in spectral diagnostics | Partly fixed: filter stated, rightmost raw eigenvalues archived; full raw spectra are not archived (accepted limitation). |
| F07 | Normalization not in the headline claims | Fixed in the abstract (`a(0) = 1`, `c_l = -1`). |
| F08 | Boundary expansion and Burgers limit presented too strongly | Fixed: stated as observed numerically, not proved. |
| F09 | Simplicity of the leading eigenvalue on l^1 | Narrowed: leading eigenvalue with one-dimensional eigenspace on l^1; algebraic multiplicity on l^1 is not addressed. Endpoint integral derivations not expanded (accepted limitation). |
| F10 | Time-shift hypothesis, extrapolation from finite matrices | Fixed: hypothesis a'(0) != 0 stated, wording about finite-matrix behavior tightened. |
| F11 | Quadrature called exact | Fixed: wording corrected. The description of the half-plane solver is unchanged (accepted limitation). |
| F12 | Prior-work attribution and citation metadata | Fixed: DOIs checked against Crossref and added, related logarithmic-kernel Galerkin and Arb references added, one sentence about recent work on a different model reworded. |
| F13 | Release and path mismatch, Lean toolchain | Addressed by the v1.0.2 package: pinned `SHA256SUMS`, Lean manifest committed, `scripts/gate.sh`. |
| F14 | Independence of the two arithmetic backends | Fixed: both are described as sharing formulas and the dyadic witness. |
| F15 | Caption inputs, contraction rounding, extremum selection | Not addressed (minor). |
| F16 | Lean header count | Not addressed (minor). |
| F17 | Dense prose, float placement | Not addressed (minor). |
