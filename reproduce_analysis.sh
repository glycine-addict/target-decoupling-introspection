#!/bin/bash
# Recomputes every deterministic analysis output and figure of this release in
# a temporary directory, then byte-compares them against the tracked files.
# Exits non-zero on any mismatch. Does not modify any tracked file.
#
# Needs: python3 (3.12 tested) with code/requirements-local.txt installed.
# Runtime: roughly 10 minutes on CPU. No GPU required.
set -euo pipefail
cd "$(dirname "$0")"

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
echo "workdir: $TMP"

echo "== [1/5] main pre-specified analysis (correct-code clustering) =="
mkdir -p "$TMP/raw/results"
tar xzf data/raw_results.tgz -C "$TMP/raw/results"
python3 code/dm_analyze.py --outdir "$TMP/raw/results" \
  --arms R N_42 S_42 S_43 N_43 E_big E0_big P --cluster correct > /dev/null

echo "== [2/5] robustness analysis (trial clustering, 7 arms as released) =="
python3 code/dm_analyze.py --outdir "$TMP/raw/results" \
  --arms S_42 N_42 S_43 N_43 E_big E0_big P --cluster trial > /dev/null

echo "== [3/5] post-hoc addendum =="
mkdir -p "$TMP/v2"
tar xzf data/raw_results_v2.tgz -C "$TMP/v2"
DM_RESULTS="$TMP/v2" DM_V2_OUT="$TMP/raw/results/analysis_v2.json" \
  python3 code/analyze_v2.py > /dev/null

echo "== [4/5] corpus audit (six seed pairs) =="
mkdir -p "$TMP/audit/data"
tar xzf data/corpora.tgz -C "$TMP/audit/data"
DM_ROOT="$TMP/audit" python3 code/dm_audit.py --max-rows 3500 \
  --out "$TMP/raw/results/audit.json" > /dev/null

echo "== [5/5] figures from the recomputed JSONs =="
DM_RESULTS="$TMP/raw/results" DM_FIGURES="$TMP/figures" \
  python3 code/make_figures.py > /dev/null

echo "== comparing against the release =="
fail=0
check () {
  if cmp -s "$1" "$2"; then
    echo "  OK   $1"
  else
    echo "  FAIL $1"
    fail=1
  fi
}
check results/analysis_correct.json "$TMP/raw/results/analysis_correct.json"
check results/analysis_trial.json   "$TMP/raw/results/analysis_trial.json"
check results/analysis_v2.json      "$TMP/raw/results/analysis_v2.json"
check results/audit.json            "$TMP/raw/results/audit.json"
check figures/fig1_forest.png       "$TMP/figures/fig1_forest.png"
check figures/fig2_provenance.png   "$TMP/figures/fig2_provenance.png"
check figures/fig3_audit.png        "$TMP/figures/fig3_audit.png"

if [ "$fail" -ne 0 ]; then
  echo "FAIL: at least one recomputed output differs from the release."
  exit 1
fi
echo "PASS: all deterministic analysis outputs and figures match the release."
