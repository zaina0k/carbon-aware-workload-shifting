# Project Log: Carbon-Aware Workload Shifting

---

## Entry 1: Project Setup and Workflow Environment
**Period**: 2026-04-09
**Related milestone**: Pre-development setup

### Work Done
- Established full repository documentation structure (docs/ tree)
- Created operational blueprint with status tracking (docs/blueprint.md)
- Authored three-level CLAUDE.md agent guidance (root, src/, docs/)
- Created all 10 workflow skill files (docs/skills/)
- Created handoff and checkpoint templates
- Defined implementation knowledge organising scheme
- Initialised dissertation note streams with seed questions
- Scaffolded source and test directory structures
- Set up project dependencies (requirements.txt, pyproject.toml)

### Key Decisions
- Adopted dual-source truth model (blueprint truth vs implementation truth)
- Skills built from day one for iterative testing and refinement
- Feature-by-checkpoint organisation for implementation knowledge
- Three-tier diagram lifecycle (working -> reference -> dissertation)
- Conventional commits with type(scope): summary format

### Evidence Preserved
- Complete docs/ tree structure
- CLAUDE.md files at three levels
- 10 skill instruction files
- Templates for handoffs and checkpoints
- Seeded dissertation notes

### Risks
- No simulation code yet — implementation must begin promptly
- Skills are untested — will need iteration after first real use
- Timeline is tight (submission 27 April 2026)

### Dissertation Relevance
- Methodology section: development process, tooling, and workflow design
- Project log itself is assessed artefact

---

## Entry 2: Reset to Python Simulation and Domain Foundation
**Period**: 2026-02-10 — 2026-02-16
**Related milestone**: Checkpoint 01 (domain foundation) → start of Checkpoint 02 (data pipeline)

Hard reset of the repository from an earlier Next.js frontend prototype to a Python simulation codebase, followed by full project scaffolding: dependencies, docstring-only module contracts, mirrored empty test stubs, shared dataclasses, simulation constants, CLI argument parsing, and `SimulationConfig`. Carbon and task-trace input CSVs were committed alongside the first real loaders — `carbon_data` (ingest, validation, tick expansion) and `workload` (loading, filtering, classification, queue assignment) — each paired with a dedicated test commit so the test tree mirrored `src/` from day one. Closes Checkpoint 01 and opens Checkpoint 02.

---

## Entry 3: Data Pipeline Close, Baseline Simulation, Lowest-Intensity Policy
**Period**: 2026-02-17 — 2026-02-23
**Related milestone**: Checkpoint 02 close → Checkpoint 03 → start of Checkpoint 04

Closed Checkpoint 02 with a real-data integration test and mypy configuration, then built the entire baseline simulation in a single focused day in granular layers — `SchedulingPolicy` ABC + `BaselinePolicy`, scheduler, carbon and cost accountants, tick-loop simulator, output writers, and the CLI entry point — merging as Checkpoint 03 with baseline reference CSVs preserved as comparison artefacts. The first optimisation policy (`LowestIntensityPolicy`) followed in four commits (core tick-offset scan, bookkeeping fields, decision reason string, registry registration) with layered tests and a full-dataset reference run. The four-commit policy shape established here became the reusable pattern for every subsequent policy implementation.

---

## Entry 4: Checkpoint 04 Merge and Lowest-Policy Metric Correction
**Period**: 2026-02-24 — 2026-03-02
**Related milestone**: Checkpoint 04 merge and post-merge correction

Merged the lowest-intensity policy into main, then corrected `LowestIntensityPolicy` to use the instantaneous-intensity metric per blueprint §6.2.2 as a deliberate behavioural change rather than rewriting the merged history, and regenerated the full-dataset reference run under the corrected metric so the canonical artefact stayed aligned with policy code. Three commits across the week — pace deliberately lighter than the prior fortnight, but the merge → correction → re-run cycle is itself the dissertation-relevant pattern of catching policy-definition drift against the strategic document.

---

## Entry 5: WindowOptimalPolicy Implementation and Tests
**Period**: 2026-03-03 — 2026-03-09
**Related milestone**: Checkpoint 05 (window policy) implementation and tests

Implemented `WindowOptimalPolicy` by reusing the four-commit shape from the lowest policy (core scan → bookkeeping → reason string → registry), this time with an hourly-offset integrated-carbon scan to distinguish the window metric from the instantaneous metric. Tests landed in matching layers: happy-path units, edge cases, bookkeeping/reason-string verification, and a long-task integration fixture. Implementation and test scope for Checkpoint 05 are complete on the feature branch — merge and reference run remain outstanding into the following week.

---

## Entry 6: Window-Policy Reference Run and Checkpoint 05 Close
**Period**: 2026-03-10 — 2026-03-16
**Related milestone**: Checkpoint 05 close-out

Generated the window-policy full-dataset reference run on the feature branch, then merged Checkpoint 05 into main, ordering the work so the canonical artefact was produced against the feature branch and carried onto main intact. The lowest-policy (`fd1476c`) and window-policy (`0d43293`) reference outputs now sit alongside each other on main as the first committed pair of artefacts supporting a quantitative cross-policy carbon-saving comparison. Two commits — a deliberate close-out week with most CP05 work having landed the previous week.

---

## Entry 7: 5-Minute Carbon Trace Migration Begins
**Period**: 2026-03-17 — 2026-03-23
**Related milestone**: Checkpoint 06 — Workstream A (resolution refactor)

Opened Checkpoint 06's first workstream: migrating the carbon trace pipeline from hourly resolution to a 5-minute source resolution. `SimulationConfig` gained a `source_resolution_minutes` field guarded by `__post_init__` (only 5 accepted), and the `carbon_data` loader was refactored to retire the hourly pipeline entirely, with the trace's hourly-intensities attribute renamed `source_intensities` to reflect post-retirement semantics. Two contract-shaping commits — the test-fixture migration and reference-run regeneration follow the next week.

---

## Entry 8: 5-Minute Migration — Tick-Expansion Fix, Fixture Migration, Reference Refresh
**Period**: 2026-03-24 — 2026-03-30
**Related milestone**: Checkpoint 06 — Workstream A close-out

Followed up the 5-minute migration with a tick-expansion divisor bug fix in `carbon_data` (catching `TICKS_PER_5MIN` used in place of the correct `TICKS_PER_HOUR = 720`) before any absolute-total figures were committed, then migrated both the small-lowest and small-window integration fixtures to 5-minute resolution. All three cross-policy reference runs (baseline, lowest, window) were regenerated on the new 5-minute trace so every committed artefact stayed aligned with the new resolution before any evaluation work began. The standalone bug-fix commit is itself a dissertation-relevant data point on the granular-commit discipline.

---

## Entry 9: Evaluation Metrics Engine
**Period**: 2026-03-31 — 2026-04-06
**Related milestone**: Checkpoint 06 — Workstream B (metrics)

Opened Checkpoint 06's second workstream: an evaluation metrics engine in `src/metrics.py`. The `EvaluationReport` frozen dataclass landed first, with `from_run()` producing delay quantiles and categorical breakdowns; the `PolicyComparison` dataclass followed, exposing carbon delta, delay delta, and carbon-based ranking against the baseline. Six commits, each corresponding to a discrete capability — giving the metrics module the same per-feature commit narrative previously established for policies.

---

## Entry 10: Checkpoint 06 Close, RICC Trace Ingestion, Visualisation Pipeline Begins
**Period**: 2026-04-07 — 2026-04-13
**Related milestone**: Checkpoint 06 close → RICC trace work → start of Checkpoint 07 (visualisation)

Closed Checkpoint 06 by adding Pareto-frontier detection, the `comparison.csv` writer, the terminal ranking formatter, the `--compare` CLI flag, and an end-to-end three-way comparison test before merging the metrics workstream into main. A dedicated RICC ingestion notebook was then built incrementally (SWF parsing, cleaning rules with per-step drop tracking, byte-equivalence check, then arrival/length/CPU/status/cleaning-funnel/resource-class plots) to replace the legacy `convert_ricc.py` script and produce `ricc-input.csv` as the canonical workload trace. The week ended with Checkpoint 07's visualisation pipeline scaffolded — the `VisualisationEngine`, palette, and the first six chart types (intensity timeline, comparison bar, carbon-vs-delay scatter with Pareto frontier, Gantt, dual-axis decision overlay, savings waterfall) all landed alongside fixtures.

---

## Entry 11: Four Checkpoints in Seven Days — CP07, CP08, CP09, CP10
**Period**: 2026-04-14 — 2026-04-20
**Related milestone**: Checkpoints 07, 08, 09, and 10 — all merged

Four checkpoints merged in seven days. **CP07** closed with the full chart suite wired into `main` for single-run and `--compare` modes plus an integration test on the RICC-1-week canonical reference triple. **CP08** added per-task decision explainability: `TaskResult` extended with `candidates_evaluated` and `best_alternative_carbon` audit fields, the `--explain-task` CLI flag wired through `main`, a `scan_candidates` helper exposed by both optimisation policies, and chart 7 (decision-explainability plot). **CP09** delivered the YAML-driven experiment configuration system — `CarbonWindow`, `TaskWindow`, `ExperimentConfig`, `ExperimentResults` dataclasses; parser; run enumeration over Cartesian sweep axes; the batch `run_experiment` driver; per-slice aggregate CSVs and charts; reproducibility metadata sidecar; YAML CLI entry point. **CP10** added instance-type cost differentiation (`InstanceType` enum, per-type pricing in `SimulationConfig`, optional CSV column, `CostAccountant` rewritten to drive rate from `task.instance_type`, propagated breakdowns), followed by a `ThresholdDeferralPolicy` and `build_profiles.py` materialising `ricc-{short, long, mixed}` profile CSVs to feed the upcoming recommendation matrix.

---

## Entry 12: Recommendation Matrix, Spot Preemption, Capacity Provisioning, Submission Cleanup
**Period**: 2026-04-21 — 2026-04-27
**Related milestone**: Checkpoints 12, 13, 14, and 15 — final pre-submission week

The dissertation's primary evaluative artefact landed with **CP12**: `build_windows.py` materialising five canonical carbon-window start hours, the `cp12-matrix.yaml` 60-cell sweep (3 profiles × 5 windows × 4 policies), the recommendation matrix CSV builder, a threshold-sensitivity sweep across the tick-scale intensity range, and four dissertation figures generated from the matrix and sensitivity outputs. **CP13** restored the spot-preemption and instance-mix scope previously cut from CP10: the `InstanceMix` dataclass, a seeded `SpotPreemptionEngine` with geometric inter-arrival, instance-mix-aware workload loading, simulator integration, accountant proration for preempted tasks, and the 288-run dissertation-matrix plus 12-run preemption-sensitivity outputs. **CP14** added a three-tier capacity-constrained compute pool — `CapacityPool` with spot-first allocation, on-demand provisioning, and idle decommission — gated behind an unlimited-mode invariant so all prior experiment configurations run unchanged, plus matching CSV/YAML/CLI extensions and an end-to-end integration test. **CP15** (submission cleanup) closed the week with assessor-facing entry points (`scripts/setup.sh`, `scripts/test.sh` with coverage, README rewritten as an assessor walkthrough), pytest marker hygiene, type and style passes, dependency pinning, and gzipping experiment `details.csv` outputs to shrink the repo before the 2026-04-27 deadline.
