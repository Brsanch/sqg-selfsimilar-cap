#!/usr/bin/env bash
# Verification gate for sqg-selfsimilar-cap.
# Exit status 0 only if every step ran and passed. A skipped step makes the exit status non-zero.
#   GATE_SKIP_LEAN=1  skip the Lean build (exit status 3 even if everything else passes)
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
fail=0
step() { printf '\n=== %s ===\n' "$1"; }
bad() { printf 'FAIL: %s\n' "$1" >&2; fail=1; }

step "1. pinned SHA-256 digests"
shasum -a 256 -c SHA256SUMS >"$TMP/sha.log" 2>&1 && tail -1 "$TMP/sha.log" || { cat "$TMP/sha.log" >&2; bad "SHA256SUMS mismatch"; }

step "2. re-run the interval and ball arithmetic certificates in a scratch copy"
mkdir -p "$TMP/work"
git ls-files -z | rsync -a --from0 --files-from=- ./ "$TMP/work/" || bad "could not copy tracked files"
(
  cd "$TMP/work"
  python3 validate/hqsw_alpha_half_certify.py >"$TMP/certify.log" 2>&1 || exit 11
  python3 validate/verify_global_positivity.py >"$TMP/positivity.log" 2>&1 || exit 12
  python3 validate/hqsw_alpha_half_certify_arb.py >"$TMP/arb.log" 2>&1 || exit 13
  python3 validate/hqsw_consistency_checks.py >"$TMP/consistency.log" 2>&1 || exit 14
  for s in hqsw_fullplane_spectrum hqsw_halfplane_clean hqsw_halfplane_spectrum; do
    python3 validate/$s.py >"$TMP/$s.log" 2>&1 || exit 15
  done
) || { bad "a certificate script failed (see scratch logs; rerun the script directly)"; }
for f in hqsw_alpha_half_certified hqsw_alpha_half_certified_arb hqsw_alpha_half_positivity hqsw_consistency_checks; do
  python3 scripts/compare_json.py "validate/$f.json" "$TMP/work/validate/$f.json" 1e-12 || bad "$f.json differs from the committed certificate"
done
for f in hqsw_fullplane_spectrum hqsw_halfplane_clean hqsw_halfplane_spectrum; do
  python3 scripts/compare_json.py "validate/$f.json" "$TMP/work/validate/$f.json" 1e-6 || bad "$f.json (floating-point diagnostic) differs beyond 1e-6"
done
grep -q "CERTIFIED" "$TMP/positivity.log" || bad "positivity script did not print CERTIFIED"
grep -q "CERTIFIED (FLINT/Arb independent cross-verification complete)" "$TMP/arb.log" || bad "Arb script did not print CERTIFIED"

step "3. Lean build, sorry and axiom check"
if [ "${GATE_SKIP_LEAN:-0}" = "1" ]; then
  echo "SKIPPED (GATE_SKIP_LEAN=1)"; skipped=1
else
  if grep -rn "sorry" lean/SqgSelfSimilar lean/SqgSelfSimilar.lean >/dev/null 2>&1; then bad "sorry found in Lean sources"; fi
  ( cd lean && lake build >"$TMP/lean.log" 2>&1 ) && tail -1 "$TMP/lean.log" || { tail -20 "$TMP/lean.log" >&2; bad "lake build failed"; }
  {
    echo "import SqgSelfSimilar"
    grep -oE "^theorem +[A-Za-z0-9_.']+" lean/SqgSelfSimilar/HqswAlphaHalfBackbone.lean | awk '{print "#print axioms HqswAlphaHalfBackbone." $2}'
  } > "$TMP/ax.lean"
  ( cd lean && lake env lean "$TMP/ax.lean" >"$TMP/ax.log" 2>&1 ) || bad "axiom listing failed"
  if grep -v "depends on axioms: \[propext, Classical.choice, Quot.sound\]" "$TMP/ax.log" | grep -q .; then bad "unexpected axioms"; cat "$TMP/ax.log" >&2; else echo "all theorems use only propext, Classical.choice, Quot.sound"; fi
fi

step "4. LaTeX build with zero warnings"
cp -R paper "$TMP/paper_build"
( cd "$TMP/paper_build" && latexmk -pdf -interaction=nonstopmode -halt-on-error sqg_selfsimilar_cap_and_compactification.tex >"$TMP/latex.out" 2>&1 ) || bad "latexmk failed"
if grep -E "Warning|Overfull|Underfull|undefined|Missing" "$TMP/paper_build/sqg_selfsimilar_cap_and_compactification.log" | grep -q .; then
  bad "LaTeX warnings present"; grep -E "Warning|Overfull|Underfull|undefined|Missing" "$TMP/paper_build/sqg_selfsimilar_cap_and_compactification.log" >&2
else echo "0 warnings"; fi

step "5. public-text hygiene"
pat='^$a'  # matches nothing; patterns come from the optional external file below
# Optional extra forbidden patterns, kept outside the repository: GATE_EXTRA_PATTERNS_FILE=/path/to/file (one extended regex per line, for example local paths or words that must not appear in public text)
if [ -n "${GATE_EXTRA_PATTERNS_FILE:-}" ] && [ -s "$GATE_EXTRA_PATTERNS_FILE" ]; then pat="$(paste -sd'|' "$GATE_EXTRA_PATTERNS_FILE")"; fi
if git ls-files -z -- README.md CITATION.cff LICENSE paper/*.tex validate/*.py lean/SqgSelfSimilar paper/scripts scripts/gate.sh | xargs -0 grep -nEi "$pat" 2>/dev/null | grep -v "scripts/gate.sh" | grep -q .; then
  bad "forbidden text in public files"; git ls-files -z -- README.md CITATION.cff paper/*.tex validate/*.py lean/SqgSelfSimilar paper/scripts | xargs -0 grep -nEi "$pat" >&2
else echo "clean"; fi

echo
if [ "$fail" -ne 0 ]; then echo "GATE FAIL"; exit 1; fi
if [ "${skipped:-0}" -ne 0 ]; then echo "GATE PARTIAL (a step was skipped)"; exit 3; fi
echo "GATE PASS"
