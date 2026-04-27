# CP12 Recommendation Matrix — Post-fix Re-run (2026-04-27)

**Status:** This matrix was **regenerated post-fix** on 2026-04-27. All 60 cells
now reflect the corrected `ThresholdDeferralPolicy` behaviour. The Threshold
column shows real carbon savings (roughly −5% to −25% depending on profile and
carbon window), completing the four-policy comparison.

## Historical context

The original 60-run sweep (at CP12, commit `65412b8`) was executed **before**
the threshold unit-scale fix. All 60 Threshold rows recorded `pct_vs_baseline =
0.0%` because the policy compared an hourly-scale threshold (0.150 kgCO2/kWh)
directly against tick-scale `CarbonTrace.intensity_at()` values (~720× smaller),
causing every task to take the immediate-execution branch silently.

A retention decision (`db992aa`, 2026-04-27) initially preserved those pre-fix
rows as the "before" half of a bug-then-fix narrative. That decision was
**reversed on the same date**: a heatmap with a completely empty Threshold column
is more likely to mislead an examiner than inform them; the bug narrative is fully
documented in `dissertation-notes/limitations.md` and the git history. The re-run
is low-cost (~80 s) and produces a complete four-policy matrix.

Pre-fix evidence is preserved in git history: all `threshold_*` runs at commits
prior to the re-run show `pct_vs_baseline = 0.0`.

## Bug-then-fix commit chain (for dissertation citation)

| Commit | Subject |
|---|---|
| `ef6f575` | refactor(models): rename DEFAULT_THRESHOLD_INTENSITY → DEFAULT_THRESHOLD_KGCO2_PER_KWH_HOURLY |
| `653e3a4` | fix(policy,scripts): convert ThresholdDeferralPolicy to internal tick-scale; add validator helper |
| `9425d89` | fix(scripts): rescale threshold sensitivity grid to hourly-scale; drop redundant threshold_hourly_equiv column |
| `db992aa` | docs(experiments): retention decision for pre-fix CP12 matrix Threshold rows *(superseded by re-run)* |
