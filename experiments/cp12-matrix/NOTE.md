# NOTE: Pre-fix Threshold rows preserved deliberately

**Status:** This matrix was generated **before** the ThresholdDeferralPolicy
unit-scale fix (commits `ef6f575`, `653e3a4`, `9425d89`). Its 60 Threshold rows
record pre-fix behaviour and are **retained intentionally** as the "before"
half of a discovered-bug-then-fix narrative for the dissertation.

**Do not re-run this matrix.** Re-running would overwrite the pre-fix Threshold
rows with their post-fix equivalents, destroying the empirical evidence that
surfaced the bug in the first place.

## What the pre-fix Threshold rows show

All 60 cells (`threshold_*` runs) report `pct_vs_baseline = 0.0%`. The pre-fix
policy compared an hourly-scale threshold (0.150 kgCO2/kWh) directly against
tick-scale `CarbonTrace.intensity_at()` values (~720× smaller), so every task
took the immediate-execution branch — Threshold degenerated to BaselinePolicy
silently. The bug was not detectable from `policy_name` alone; only the
empirical 0% column revealed it.

## Where post-fix Threshold evidence lives

- **Sensitivity sweep:** `experiments/cp12-threshold-sensitivity/threshold_sensitivity.csv`
  — characterises the post-fix curve over the correct hourly-scale grid
  (commit `9425d89` rescaled the grid; the on-disk CSV must be regenerated
  before any post-fix figure is included in the dissertation).
- **Validator:** `src/policy.py::validate_threshold_against_trace` — pure
  helper invoked by `main.py` and `run_threshold_sensitivity.py` after every
  trace load; surfaces a warning whenever the configured threshold lands
  outside the trace's tick-intensity envelope.

## Where the retention decision is documented

`docs/dissertation-notes/limitations.md`, entry titled
"`ThresholdDeferralPolicy` unit-scale mismatch — discovered bug, fixed at
commit `653e3a4`, pre-fix evidence retained" and the immediately-following
"Decision: do not re-run the CP12 recommendation matrix" entry.

`docs/dissertation-notes/evaluation.md`, the "Threshold policy" paragraph
under the CP12 matrix discussion.

## Commits in the bug-then-fix sequence

| Commit | Subject |
|---|---|
| `ef6f575` | refactor(models): rename DEFAULT_THRESHOLD_INTENSITY → DEFAULT_THRESHOLD_KGCO2_PER_KWH_HOURLY |
| `653e3a4` | fix(policy,scripts): convert ThresholdDeferralPolicy to internal tick-scale; add validator helper |
| `9425d89` | fix(scripts): rescale threshold sensitivity grid to hourly-scale; drop redundant threshold_hourly_equiv column |

Date of decision: 2026-04-27.
