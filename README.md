# Carbon-Aware Workload Shifting Simulator

Discrete-event simulation platform for evaluating carbon-aware scheduling
policies on real HPC workload traces against UK grid carbon-intensity data.

## Quick-start (assessor walkthrough)

Requires Python 3.11+. Each step prints what it is doing and where outputs
land — there is no silent step.

Steps 1–5 are the recommended assessor path; everything else is optional.


| Step | Command                                     | Time                                  |
| ---- | ------------------------------------------- | ------------------------------------- |
| 1    | `git clone`                                 | a few seconds                         |
| 2    | `bash scripts/setup.sh`                     | ~30–60 s (creates venv + pip install) |
| 3    | `bash scripts/test.sh --fast`               | **~14 s** (591 tests)                 |
| 4    | baseline run on canonical week-27 fixture   | **~1.5 s**                            |
| 5    | CP12 matrix experiment (60 cells)           | **~80 s**                             |
| 6    | three-policy showcase on one carbon week    | **~5 s** total (1.5 s × 3)            |
| 7    | capacity and seeded spot showcase (2 seeds) | **~4 s** total (2 s × 2)              |
| —    | `bash scripts/test.sh --full`               | ~75 s (676 tests)                     |
| —    | `bash scripts/test.sh --coverage`           | ~3 min (full suite + coverage)        |
| —    | dissertation-matrix sweep (288 cells)       | ~7 min                                |


```bash
# 1. Clone and enter the repository  (~few seconds)
git clone <repo-url>
cd mza16

# 2. Create a virtual environment and install dependencies  (~30–60 s)
bash scripts/setup.sh
source .venv/bin/activate

# 3. Run the fast test subset to verify the installation  (~14 s, 591 tests)
bash scripts/test.sh --fast
```

Expected: `591 passed, 85 deselected` in ~14 s.

```bash
# 4. Run the baseline policy on the canonical week-27 fixture  (~1.5 s)
#    This is the reference figure the policy showcase in step 6 compares against.
python -m src.main \
    --carbon-trace data/snapshots_2026-02-10_GB-2025-5_minute.csv \
    --task-trace   data/profiles/ricc-short.csv \
    --carbon-start-hour    4536 \
    --carbon-window-hours  168 \
    --task-window-ticks    120960 \
    --policy               baseline \
    --waiting-times        24 \
    --output-dir           experiments/out/showcase-baseline
```

Expected: a configuration banner, "Running simulation...", then a results
block. Under `--policy baseline` every task runs at its arrival tick, so
delays are zero and the total carbon is the no-deferral reference figure
that steps 6a–6c are compared against:

```
tasks executed:  919
total carbon:    9141.10 kgCO2
mean delay:      0.0 ticks (0.00 h)
max delay:       0 ticks (0.00 h)
```

Inspect the outputs:


| File                                                            | What it contains                                                              |
| --------------------------------------------------------------- | ----------------------------------------------------------------------------- |
| `experiments/out/showcase-baseline/summary.csv`                 | One row of run-level KPIs (carbon, cost, delays, capacity stats)              |
| `experiments/out/showcase-baseline/details.csv`                 | One row per task: arrival/scheduled/start ticks, carbon cost, decision reason |
| `experiments/out/showcase-baseline/charts/carbon_timeline.png`  | Carbon intensity over the simulated window                                    |
| `experiments/out/showcase-baseline/charts/task_trace.png`       | Task arrivals and runtimes                                                    |
| `experiments/out/showcase-baseline/charts/decision_overlay.png` | Where each task was placed against the carbon curve                           |


```bash
# 5. Run a multi-policy YAML experiment — CP12 recommendation matrix  (~80 s, 60 cells)
python -m src.experiment experiments/cp12-matrix/cp12-matrix.yaml --skip-charts
```

Expected: header listing 60 runs, one progress line per cell
(`[ 23/60] window on ricc-mixed.csv (cs=4536, w=168h)` and a `-> N tasks, X kgCO2, mean_delay=Y ticks` follow-up), then a summary block. Inspect:


| Path                                                         | What it contains                                        |
| ------------------------------------------------------------ | ------------------------------------------------------- |
| `experiments/cp12-matrix/runs/<cell>/summary.csv`            | Per-cell run-level metrics                              |
| `experiments/cp12-matrix/comparisons/<slice>/comparison.csv` | Per-slice ranking with carbon savings vs. the baseline  |
| `experiments/cp12-matrix/recommendation_matrix.csv`          | Wide-form policy × slice matrix                         |
| `experiments/cp12-matrix/metadata.yaml`                      | Python/package versions, input SHA-256s, run timestamps |


> **Note:** The `recommendation_matrix.csv` and dissertation figures are
> produced by a post-processing step:
>
> ```bash
> PYTHONPATH=. python scripts/build_matrix.py
> ```
>
> The pre-computed outputs are already included in the repository.
> Re-run this only if you re-ran the experiment sweep above.

### Policy showcase — three policies on one carbon week (~5 s total)

The single-task fixture in step 4 is enough to verify the simulator runs
end-to-end, but it cannot exhibit deferral behaviour. The three commands
below run each non-baseline policy on the same canonical week of GB
carbon data (week-27, July 2025) against the `ricc-short` workload
profile so the trade-offs between policies are directly comparable.

```bash
# 6a. Lowest-intensity policy — defer to the single tick of minimum intensity (~1.5 s)
python -m src.main \
    --carbon-trace data/snapshots_2026-02-10_GB-2025-5_minute.csv \
    --task-trace   data/profiles/ricc-short.csv \
    --carbon-start-hour    4536 \
    --carbon-window-hours  168 \
    --task-window-ticks    120960 \
    --policy               lowest \
    --waiting-times        24 \
    --output-dir           experiments/out/showcase-lowest

# 6b. Window-optimal policy — defer to the contiguous block with lowest integrated cost (~1.5 s)
python -m src.main \
    --carbon-trace data/snapshots_2026-02-10_GB-2025-5_minute.csv \
    --task-trace   data/profiles/ricc-short.csv \
    --carbon-start-hour    4536 \
    --carbon-window-hours  168 \
    --task-window-ticks    120960 \
    --policy               window \
    --waiting-times        24 \
    --output-dir           experiments/out/showcase-window

# 6c. Threshold-deferral policy — run immediately if intensity ≤ 0.150 kgCO2/kWh, else use Window scan (~1.5 s)
python -m src.main \
    --carbon-trace data/snapshots_2026-02-10_GB-2025-5_minute.csv \
    --task-trace   data/profiles/ricc-short.csv \
    --carbon-start-hour    4536 \
    --carbon-window-hours  168 \
    --task-window-ticks    120960 \
    --policy               threshold \
    --waiting-times        24 \
    --output-dir           experiments/out/showcase-threshold
```

Each command runs the same 919 tasks against the same 168-hour carbon
slice. Compare the **total carbon** and **mean delay** lines in each
`Results — policy: ...` block. Expected (deterministic under
`--seed 42`):


| Step                  | Policy    | total carbon | Δ vs baseline | mean delay | max delay |
| --------------------- | --------- | ------------ | ------------- | ---------- | --------- |
| (step 4 baseline ref) | baseline  | ~9141 kgCO2  | —             | 0 h        | 0 h       |
| 6a                    | lowest    | ~4154 kgCO2  | **−55%**      | ~11.0 h    | 24.0 h    |
| 6b                    | window    | ~3915 kgCO2  | **−57%**      | ~11.4 h    | 24.0 h    |
| 6c                    | threshold | ~4703 kgCO2  | **−49%**      | ~2.1 h     | 19.0 h    |


This illustrates each policy's position on the delay-vs-savings
frontier: **window** achieves the deepest cut by integrating carbon
across a contiguous block, **lowest** is close behind by chasing the
single cheapest tick, and **threshold** trades roughly half the
savings of `window` for an order of magnitude less mean delay because
its gate keeps low-intensity tasks running immediately. Each
`experiments/out/showcase-<policy>/charts/decision_overlay.png`
visualises *where* on the carbon curve that policy chose to place its
tasks.

### Step 7 — Spot instances and capacity-aware provisioning

The default simulator mode treats capacity as unlimited — tasks provision without constraint. Passing `--reserved-cpu-capacity` and `--spot-cpu-capacity` activates a three-tier pool: tasks fill reserved slots first, then spot slots, then wait; when a task's waiting budget expires before a slot opens, the pool provisions an on-demand instance. Spot slots are subject to stochastic preemption — `--preemption-rate-per-hour` is the Bernoulli-per-hour rate at which a SPOT-allocated task is interrupted, and `--seed` governs the realised preemption history per task. The two commands below run the window policy on the canonical ricc-mixed week-27 fixture with 32 reserved and 8 spot CPU slots, preemption rate 0.05/hour, under seeds 42 and 99. Comparing the two outputs confirms that the seeded preemption engine introduces real, deterministic-per-seed variability into capacity provisioning and carbon outcomes.

```bash
# 7a. Window policy under capacity pressure — reserved=32, spot=8, preemption 0.05/h, seed 42 (~2 s)
python -m src.main \
    --carbon-trace data/snapshots_2026-02-10_GB-2025-5_minute.csv \
    --task-trace   data/profiles/ricc-mixed.csv \
    --carbon-start-hour          4536 \
    --carbon-window-hours        168 \
    --task-window-ticks          120960 \
    --policy                     window \
    --waiting-times              6x24 \
    --reserved-cpu-capacity      32 \
    --spot-cpu-capacity          8 \
    --preemption-rate-per-hour   0.05 \
    --seed                       42 \
    --skip-charts \
    --output-dir experiments/out/capacity-showcase-window-preempt

# 7b. Same configuration with --seed 99 — diverges from 7a because preemption is on (~2 s)
python -m src.main \
    --carbon-trace data/snapshots_2026-02-10_GB-2025-5_minute.csv \
    --task-trace   data/profiles/ricc-mixed.csv \
    --carbon-start-hour          4536 \
    --carbon-window-hours        168 \
    --task-window-ticks          120960 \
    --policy                     window \
    --waiting-times              6x24 \
    --reserved-cpu-capacity      32 \
    --spot-cpu-capacity          8 \
    --preemption-rate-per-hour   0.05 \
    --seed                       99 \
    --skip-charts \
    --output-dir experiments/out/capacity-showcase-window-preempt-seed99
```

Expected — `experiments/out/capacity-showcase-window-preempt/summary.csv` and the
seed-99 equivalent. Carbon saving is relative to a capacity-constrained baseline
on the same fixture under the same preemption rate (`--policy baseline
--preemption-rate-per-hour 0.05`, 64 354.0 kgCO₂; task count differs because
deferred tasks hold capacity slots longer, reducing throughput within the
simulation window).


| Metric                             | Seed 42      | Seed 99      |
| ---------------------------------- | ------------ | ------------ |
| total_carbon (kgCO₂)               | 46 988.63    | 47 019.59    |
| Δ vs capacity-constrained baseline | −26.99%      | −26.94%      |
| total_cost (£)                     | 71 429.37    | 71 472.32    |
| tasks_executed                     | 2 957        | 2 955        |
| on_demand_provisions               | 2 747        | 2 746        |
| on_demand_decommissions            | 787          | 786          |
| tasks_forced_to_on_demand          | 2 747        | 2 746        |
| tasks_queued_for_capacity          | 2 889        | 2 887        |
| capacity_wait_ticks_mean           | 13 392.64    | 13 388.35    |
| cost_reserved (£)                  | 253.27       | 245.47       |
| cost_on_demand (£)                 | 71 105.26    | 71 155.11    |
| cost_spot (£)                      | 70.83        | 71.73        |
| mean delay (h)                     | 23.51        | 23.51        |
| max delay (h)                      | 48.00        | 48.00        |


The two seeds now diverge in every column driven by spot allocation:
total_carbon differs by ~31 kgCO₂ (~0.07%), total_cost by ~£43, and the
provisioning counters (`on_demand_provisions`, `tasks_queued_for_capacity`,
`cost_spot`) all move by small but non-zero amounts. Mean and max delay are
unchanged at this rate because the dominant queueing behaviour is set by the
fixed waiting budgets, not by individual preemption events. This confirms
the stochastic preemption model is wired through end-to-end: identical
configuration, different seed → reproducibly different output.

> **Why earlier README revisions reported byte-identical seeds:** the original
> step 7 commands omitted `--preemption-rate-per-hour`, so the rate defaulted
> to 0.0 and `SpotPreemptionEngine` short-circuited to a no-op
> ([src/spot.py](src/spot.py#L31-L34)) — `--seed` had no observable effect. With
> a non-zero rate, the seeded engine fires and the seeds diverge as expected.

See `notebooks/demo.ipynb` Slice E for a five-seed sensitivity plot under non-zero
spot preemption.

## Test entry points

```bash
bash scripts/test.sh --fast        # 591 unit tests, ~14 s  — recommended first check
bash scripts/test.sh --full        # 676 tests, ~75 s       — adds integration tests
bash scripts/test.sh --coverage    # full suite, ~3 min     — also writes htmlcov/
```

`--fast` excludes tests marked `@pytest.mark.slow` (full-trace loads and
multi-run batch executions). `--coverage` writes `htmlcov/index.html` with
a per-line coverage breakdown (current overall: ~98%). See
`scripts/test.sh --help` for all options.

## Reproducing the dissertation matrix (~7 min, 288 cells)

The main experimental results are checked in under
`experiments/dissertation-matrix/` and can be re-run from the YAML:

```bash
# ~7 minutes — prints a [ i / N ] progress line per cell
python -m src.experiment \
    experiments/dissertation-matrix/dissertation-matrix.yaml \
    --skip-charts
```

The runner prints a `[ i / N]` progress line per cell and a final summary.
Pre-computed outputs that ship with the repository:


| Path                                                                 | What it contains                                                       |
| -------------------------------------------------------------------- | ---------------------------------------------------------------------- |
| `experiments/dissertation-matrix/recommendation_matrix.csv`          | Wide-form policy × slice carbon-saving matrix (Ch5 dissertation table) |
| `experiments/dissertation-matrix/metadata.yaml`                      | Python/package versions, input SHA-256s, run timestamps                |
| `experiments/dissertation-matrix/comparisons/<slice>/comparison.csv` | Per-slice rankings and baseline deltas                                 |
| `experiments/dissertation-matrix/runs/<cell>/`                       | Per-cell `summary.csv` and `details.csv`                               |


## Policies


| Name        | Description                                                         |
| ----------- | ------------------------------------------------------------------- |
| `baseline`  | Run each task at arrival tick — zero delay                          |
| `lowest`    | Defer to the tick with the lowest instantaneous carbon intensity    |
| `window`    | Defer to the 2-hour window with the lowest integrated carbon cost   |
| `threshold` | Run immediately if intensity ≤ threshold; otherwise use Window scan |


## Project layout

```
src/                  Simulation modules — see table below
tests/                pytest test suite (676 tests)
data/                 Carbon intensity CSVs and task trace CSVs
experiments/          YAML sweep configs and generated outputs
scripts/              Helper scripts; scripts/test.sh and scripts/setup.sh
                      are the primary assessor entry points
notebooks/            Data-preparation notebooks (RICC-2010-2 ingestion)
```

### `src/` modules

Modules listed in dependency order: data contracts → I/O → core →
orchestration → reporting.

| Module | Responsibility |
|--------|----------------|
| `models.py` | Frozen dataclasses and constants defining the data contract (`Task`, `CarbonTrace`, `ScheduleDecision`, `SimulationConfig`, `TaskResult`, `SimulationSummary`). |
| `config.py` | CLI argument parsing and YAML config loading with schema validation. |
| `carbon_data.py` | Carbon-intensity CSV loading, validation, and tick-resolution expansion. |
| `workload.py` | Task-trace CSV loading, instance-mix normalisation, and resource-class classification. |
| `policy.py` | `SchedulingPolicy` interface and the four concrete policies (`baseline`, `lowest`, `window`, `threshold`). |
| `scheduler.py` | Dispatch queue that releases tasks at their scheduled tick. |
| `capacity.py` | Three-tier compute pool (reserved → spot → on-demand fallback). |
| `spot.py` | Seeded Bernoulli spot-preemption engine. |
| `accounting.py` | Per-task carbon and monetary cost computation. |
| `simulator.py` | Tick-by-tick simulation loop driving policy → scheduler → capacity → accounting. |
| `metrics.py` | Cross-policy comparison: baseline deltas, Pareto frontier, recommendation tables. |
| `visualisation.py` | Matplotlib chart generation for the six dissertation chart types. |
| `experiment.py` | YAML-driven multi-run experiment orchestration. |
| `output.py` | CSV writers for `summary.csv` and `details.csv`. |
| `main.py` | Single-run CLI entry point. |

For function signatures, design decisions, and exact exports, read the
module docstrings directly in `src/`.

## Key data files


| File                                             | Contents                                                          |
| ------------------------------------------------ | ----------------------------------------------------------------- |
| `data/snapshots_2026-02-10_GB-2025-5_minute.csv` | GB 2025 carbon intensity at 5-minute resolution (105 120 samples) |
| `data/ricc-input.csv`                            | RICC-2010-2 HPC trace — 306 129 tasks after 5-minute filter       |
| `data/profiles/ricc-{short,long,mixed}.csv`      | Workload profiles derived from RICC trace                         |


