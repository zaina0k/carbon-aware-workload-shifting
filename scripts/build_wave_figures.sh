#!/usr/bin/env bash
# Reproduce all dissertation evaluation figures (Waves 1-5) into one
# assessor-friendly location: ./dissertation-figures/
#
# Run from the mza16/ project root with the venv active:
#     source .venv/bin/activate
#     bash scripts/build_wave_figures.sh
#
# The script is idempotent — re-running overwrites previous PNGs in place.
# It depends on the pre-computed CSVs already checked into the repo:
#   experiments/cp12-matrix/recommendation_matrix.csv
#   experiments/cp12-threshold-sensitivity/threshold_sensitivity.csv
# If you re-ran the CP12 matrix sweep (step 5 of the README), regenerate
# recommendation_matrix.csv via `PYTHONPATH=. python scripts/build_matrix.py`
# before invoking this script.

set -euo pipefail
cd "$(dirname "$0")/.."

OUT_DIR="dissertation-figures"
mkdir -p "$OUT_DIR"

# The two source plotting scripts write into paths *outside* the mza16/ git
# root (../Docs/... and ../dissertation/figures/) to match the user's local
# workspace layout. Create those directories defensively so a fresh clone of
# only mza16/ does not crash on a missing parent.
mkdir -p ../Docs/diagrams/dissertation
mkdir -p ../dissertation/figures

run_step() {
    printf '\n=== %s ===\n' "$1"
}

# ---------------------------------------------------------------------------
# Wave 1 — Baseline correctness on the canonical mixed/week-27 fixture.
# Verifies the simulator runs deterministically; assessor compares
# summary.csv against locked anchor totals.
# ---------------------------------------------------------------------------
run_step "Wave 1 — Baseline correctness check (canonical mixed/week-27)"
python -m src.main \
    --carbon-trace data/snapshots_2026-02-10_GB-2025-5_minute.csv \
    --task-trace   data/profiles/ricc-mixed.csv \
    --carbon-start-hour    4536 \
    --carbon-window-hours  168 \
    --task-window-ticks    120960 \
    --policy               baseline \
    --waiting-times        6x24 \
    --output-dir           experiments/out/wave1-baseline
cp experiments/out/wave1-baseline/charts/carbon_timeline.png \
    "$OUT_DIR/wave1-carbon-timeline.png"
cp experiments/out/wave1-baseline/charts/decision_overlay.png \
    "$OUT_DIR/wave1-decision-overlay.png"

# ---------------------------------------------------------------------------
# Wave 2 — Per-season policy ranking bars (Chapter 6, fig:cp12-bars)
# Sourced from the CP12 matrix sweep CSV.
# ---------------------------------------------------------------------------
run_step "Wave 2 — Per-season policy ranking bars"
python scripts/plot_seasonal_from_matrix.py
cp ../dissertation/figures/cp12-policy-ranking-bars.png \
    "$OUT_DIR/wave2-policy-ranking-bars.png"

# ---------------------------------------------------------------------------
# Wave 3 — Seasonal variability of GB carbon intensity (Chapter 6,
# fig:cp12-seasonal-variability). Reads the carbon trace directly.
# ---------------------------------------------------------------------------
run_step "Wave 3 — Seasonal variability trace"
python scripts/plot_seasonal_variability.py
cp ../dissertation/figures/cp12-seasonal-variability.png \
    "$OUT_DIR/wave3-seasonal-variability.png"

# ---------------------------------------------------------------------------
# Wave 4 — Explainability output (Chapter 6, decision-table example).
# Re-runs the canonical week-27 fixture under WindowOptimal and emits the
# decision-explainability chart for one task whose duration matches the
# dissertation's table (~500 ticks, ~42 minutes).
# ---------------------------------------------------------------------------
run_step "Wave 4 — Decision explainability for task 1845 (WindowOptimal)"
python -m src.main \
    --carbon-trace data/snapshots_2026-02-10_GB-2025-5_minute.csv \
    --task-trace   data/profiles/ricc-mixed.csv \
    --carbon-start-hour    4536 \
    --carbon-window-hours  168 \
    --task-window-ticks    120960 \
    --policy               window \
    --waiting-times        6x24 \
    --explain-task         1845 \
    --output-dir           experiments/out/wave4-explain-window
cp experiments/out/wave4-explain-window/charts/decision_explainability.png \
    "$OUT_DIR/wave4-decision-explainability.png"

# ---------------------------------------------------------------------------
# Wave 5 — Recommendation matrix heatmap and threshold sensitivity curve
# (Chapter 6, fig:matrix and fig:threshold-sensitivity).
# Plots are derived from the same CP12 CSVs used in Wave 2.
# ---------------------------------------------------------------------------
run_step "Wave 5 — Recommendation matrix + threshold sensitivity"
PYTHONPATH=. python scripts/plot_matrix.py
cp ../Docs/diagrams/dissertation/cp12-recommendation-heatmap.png \
    "$OUT_DIR/wave5-recommendation-heatmap.png"
cp ../Docs/diagrams/dissertation/cp12-threshold-sensitivity.png \
    "$OUT_DIR/wave5-threshold-sensitivity.png"
cp ../Docs/diagrams/dissertation/cp12-carbon-delay-scatter.png \
    "$OUT_DIR/wave5-carbon-delay-scatter.png"

printf '\n=== Done ===\n'
printf 'All wave figures consolidated in: %s/\n\n' "$(pwd)/$OUT_DIR"
ls -1 "$OUT_DIR/"
