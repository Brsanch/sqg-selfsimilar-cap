/-
# HqswAlphaHalfBackbone.lean — Auxiliary Algebraic & Polynomial Inequalities
# for the alpha = 1/2 Full-Plane 1D-gSQG Profile CAP

Checks six scalar algebraic identities and elementary polynomial inequalities
used in `validate/hqsw_alpha_half_certify.py`, together with four rational
endpoint inequalities:

1. `I_mk_single_fraction`:
   Single-fraction algebraic form of the Fourier-Chebyshev kernel coefficient `I_{m,k}`.
2. `I_mk_diff_identity`:
   Algebraic cancellation identity for `I_{m,0} - I_{m,k}`.
3. `log_convexity_fourth_term_pos`:
   `t^2 < 4(k^2 - 1)` for `k >= 2` and `0 <= t <= 2k - 3`.
4. `gt_k_denom_bound`, `high_m_denom_bound`, `low_m_denom_bound`:
   Elementary polynomial bounds used in the all-`k` column norm estimate for `Q`.
5. `rational_remainder_identity`:
   Scalar rational identity `(H0 + H1 + H2)/(1 + b) - H0 - (H1 - b*H0) = (H2 - b*H1 + b^2*H0)/(1 + b)`.
6. Rational endpoint inequalities at `r_lo = 10^-7` and `r_hi = 3/100`
   with `(Y, Z, B, kappa) = (5e-8, 46/100, 5, 46/10)`.

Scope: auxiliary check of scalar algebraic identities, elementary polynomial
inequalities, and rational endpoint inequalities only. Analytic derivations,
60-digit interval arithmetic, and Banach-space contraction bounds are performed
in `validate/hqsw_alpha_half_certify.py` and `validate/hqsw_consistency_checks.py`.
-/
import Mathlib

namespace HqswAlphaHalfBackbone

/-! ### 1. Exact closed-form algebraic identities for `I_{m,k}` -/

theorem I_mk_single_fraction (u k : ℝ)
    (h1 : (2 * k + 2) ^ 2 - u ^ 2 ≠ 0)
    (h2 : (2 * k - 2) ^ 2 - u ^ 2 ≠ 0) :
    ((k + 1) / ((2 * k + 2) ^ 2 - u ^ 2) - (k - 1) / ((2 * k - 2) ^ 2 - u ^ 2)) / 2 =
      -(u ^ 2 + 4 * (k ^ 2 - 1)) / ((u ^ 2 - (2 * k - 2) ^ 2) * (u ^ 2 - (2 * k + 2) ^ 2)) := by
  have h1' : u ^ 2 - (2 * k + 2) ^ 2 ≠ 0 := by intro h; apply h1; linarith
  have h2' : u ^ 2 - (2 * k - 2) ^ 2 ≠ 0 := by intro h; apply h2; linarith
  rw [div_sub_div _ _ h1 h2, div_div,
      div_eq_div_iff (mul_ne_zero (mul_ne_zero h1 h2) (by norm_num)) (mul_ne_zero h2' h1')]
  ring

theorem I_mk_diff_identity (u k : ℝ)
    (h0 : u ^ 2 - 4 ≠ 0)
    (h1 : u ^ 2 - (2 * k - 2) ^ 2 ≠ 0)
    (h2 : u ^ 2 - (2 * k + 2) ^ 2 ≠ 0) :
    -(1 / (u ^ 2 - 4)) -
      (-(u ^ 2 + 4 * (k ^ 2 - 1)) / ((u ^ 2 - (2 * k - 2) ^ 2) * (u ^ 2 - (2 * k + 2) ^ 2))) =
      4 * k ^ 2 * (3 * u ^ 2 - 4 * (k ^ 2 - 1)) /
        ((u ^ 2 - 4) * (u ^ 2 - (2 * k - 2) ^ 2) * (u ^ 2 - (2 * k + 2) ^ 2)) := by
  have h12 : (u ^ 2 - (2 * k - 2) ^ 2) * (u ^ 2 - (2 * k + 2) ^ 2) ≠ 0 := mul_ne_zero h1 h2
  have h012 : (u ^ 2 - 4) * (u ^ 2 - (2 * k - 2) ^ 2) * (u ^ 2 - (2 * k + 2) ^ 2) ≠ 0 :=
    mul_ne_zero (mul_ne_zero h0 h1) h2
  rw [neg_div', div_sub_div _ _ h0 h12, div_eq_div_iff (mul_ne_zero h0 h12) h012]
  ring

/-! ### 2. Log-convexity & elementary all-`k` polynomial bounds for `‖Q e_k‖₁` -/

theorem log_convexity_fourth_term_pos (k t : ℝ) (hk : 2 ≤ k) (ht0 : 0 ≤ t) (ht : t ≤ 2 * k - 3) :
    t ^ 2 < 4 * (k ^ 2 - 1) := by
  nlinarith

theorem gt_k_denom_bound (k u : ℝ) (hk : 1 ≤ k) (hu : 2 * k + 2 < u) :
    u ^ 2 + 4 * (k ^ 2 - 1) < (u + 2 * k - 2) * (u + 2 * k + 2) := by
  nlinarith

theorem high_m_denom_bound (k t : ℝ) (hk : 3 ≤ k) (ht : k ≤ t) :
    8 * k ^ 3 < t * (2 * k - 2 + t) * (2 * k + 2 + t) := by
  have h1 : (3 * k - 2) * (3 * k + 2) ≤ (2 * k - 2 + t) * (2 * k + 2 + t) := by nlinarith
  have h2 : 8 * k ^ 2 < (3 * k - 2) * (3 * k + 2) := by nlinarith
  nlinarith

theorem low_m_denom_bound (k t : ℝ) (hk : 10 ≤ k) (ht0 : 1 ≤ t) (ht : t ≤ k + 1) :
    2 * k ^ 2 ≤ (2 * k - 2) ^ 2 - t ^ 2 ∧
    3 * k ^ 2 ≤ (2 * k + 2) ^ 2 - t ^ 2 ∧
    t ^ 2 + 4 * (k ^ 2 - 1) ≤ 6 * k ^ 2 := by
  refine ⟨?_, ?_, ?_⟩ <;> nlinarith

/-! ### 3. Exact rational remainder identity -/

theorem rational_remainder_identity (H0 H1 H2 b : ℝ) (hb : 1 + b ≠ 0) :
    (H0 + H1 + H2) / (1 + b) - H0 - (H1 - b * H0) =
      (H2 - b * H1 + b ^ 2 * H0) / (1 + b) := by
  field_simp
  ring

/-! ### 4. Rational contraction/self-mapping witnesses for α = 1/2 -/

noncomputable def rationalRadiiRatio (Y Z B k r : ℝ) : ℝ :=
  Y / r + Z + B * r * (2 - k * r) / (1 - k * r) ^ 2

theorem alpha_half_radii_witness_lo :
    rationalRadiiRatio (5 / 10 ^ 8) (46 / 100) 5 (46 / 10) (1 / 10 ^ 7) < 1 := by
  unfold rationalRadiiRatio
  norm_num

theorem alpha_half_radii_witness_hi :
    rationalRadiiRatio (5 / 10 ^ 8) (46 / 100) 5 (46 / 10) (3 / 100) < 1 := by
  unfold rationalRadiiRatio
  norm_num

theorem alpha_half_radii_domain_hi : (46 / 10 : ℝ) * (3 / 100) < 1 := by
  norm_num

theorem alpha_half_radii_headroom :
    (3 * 10 ^ 5 : ℝ) * (1 / 10 ^ 7) ≤ (3 / 100) := by
  norm_num

end HqswAlphaHalfBackbone
