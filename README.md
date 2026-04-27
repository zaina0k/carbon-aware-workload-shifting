# Carbon-Aware Workload Shifting Simulator

Discrete-event simulation platform for evaluating carbon-aware scheduling
policies on real HPC workload traces against UK grid carbon-intensity data.

## Quick-start (assessor walkthrough)

Requires Python 3.11+. Each step prints what it is doing and where outputs
land — there is no silent step.

**Approximate runtimes** (M1/M2-class laptop, no GPU). Steps 1–5 are the
recommended assessor path; everything else is optional.

| Step | Command | Time |
|------|---------|------|
| 1 | `git clone` | a few seconds |
| 2 | `bash scripts/setup.sh` | ~30–60 s (creates venv + pip install) |
| 3 | `bash scripts/test.sh --fast` | **~14 s** (580 tests) |
| 4 | single-run baseline on small fixture | **~1 s** |
| 5 | CP12 matrix experiment (60 cells) | **~80 s** |
| — | `bash scripts/test.sh --full` | ~75 s (665 tests) |
| — | `bash scripts/test.sh --coverage` | ~3 min (full suite + coverage) |
| — | dissertation-matrix sweep (288 cells) | ~7 min |
| — | CP13 instance-mix pilot (long sweep) | ~6 h — **skip unless reproducing Ch6** |

```bash
# 1. Clone and enter the repository  (~few seconds)
git clone <repo-url>
cd mza16

# 2. Create a virtual environment and install dependencies  (~30–60 s)
bash scripts/setup.sh
source .venv/bin/activate

# 3. Run the fast test subset to verify the installation  (~14 s, 580 tests)
bash scripts/test.sh --fast
```

Expected: `580 passed, 85 deselected` followed by the matplotlib parser
warnings (third-party, not project code).

```bash
# 4. Run a single baseline simulation on the small fixture  (~1 s)
python -m src.main \
    --carbon-trace data/small-GB-5min.csv \
    --task-trace   data/small-ricc-input.csv \
    --policy       baseline \
    --output-dir   experiments/out \
    --waiting-times 24 \
    --carbon-window-hours 1
```

Expected: a configuration banner, "Running simulation...", then a results
block (`tasks executed`, `total carbon`, `total cost`, `mean delay`) and
the list of files written. Inspect them:

| File | What it contains |
|------|------------------|
| `experiments/out/summary.csv` | One row of run-level KPIs (carbon, cost, delays, capacity stats) |
| `experiments/out/details.csv` | One row per task: arrival/scheduled/start ticks, carbon cost, decision reason |
| `experiments/out/charts/carbon_timeline.png` | Carbon intensity over the simulated window |
| `experiments/out/charts/task_trace.png` | Task arrivals and runtimes |
| `experiments/out/charts/decision_overlay.png` | Where each task was placed against the carbon curve |

```bash
# 5. Run a multi-policy YAML experiment — CP12 recommendation matrix  (~80 s, 60 cells)
python -m src.experiment experiments/cp12-matrix/cp12-matrix.yaml --skip-charts
```

Expected: header listing 60 runs, one progress line per cell
(`[ 23/60] window on ricc-mixed.csv (cs=4536, w=168h)` and a `-> N tasks,
X kgCO2, mean_delay=Y ticks` follow-up), then a summary block. Inspect:

| Path | What it contains |
|------|------------------|
| `experiments/cp12-matrix/runs/<cell>/summary.csv` | Per-cell run-level metrics |
| `experiments/cp12-matrix/comparisons/<slice>/comparison.csv` | Per-slice ranking with carbon savings vs. the baseline |
| `experiments/cp12-matrix/recommendation_matrix.csv` | Wide-form policy × slice matrix |
| `experiments/cp12-matrix/metadata.yaml` | Python/package versions, input SHA-256s, run timestamps |

## Test entry points

```bash
bash scripts/test.sh --fast        # 580 unit tests, ~14 s  — recommended first check
bash scripts/test.sh --full        # 665 tests, ~75 s       — adds integration tests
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

| Path | What it contains |
|------|------------------|
| `experiments/dissertation-matrix/recommendation_matrix.csv` | Wide-form policy × slice carbon-saving matrix (Ch5 dissertation table) |
| `experiments/dissertation-matrix/metadata.yaml` | Python/package versions, input SHA-256s, run timestamps |
| `experiments/dissertation-matrix/comparisons/<slice>/comparison.csv` | Per-slice rankings and baseline deltas |
| `experiments/dissertation-matrix/runs/<cell>/` | Per-cell `summary.csv` and `details.csv` |

## Policies

| Name | Description |
|------|-------------|
| `baseline` | Run each task at arrival tick — zero delay |
| `lowest` | Defer to the tick with the lowest instantaneous carbon intensity |
| `window` | Defer to the 2-hour window with the lowest integrated carbon cost |
| `threshold` | Run immediately if intensity ≤ threshold; otherwise use Window scan |

## Project layout

```
src/                  Simulation modules (models, policies, simulator, accounting …)
                      See CODEBASE_CONTEXT.md for module-level descriptions.
tests/                pytest test suite (665 tests)
data/                 Carbon intensity CSVs and task trace CSVs
experiments/          YAML sweep configs and generated outputs
scripts/              Helper scripts; scripts/test.sh and scripts/setup.sh
                      are the primary assessor entry points
notebooks/            Data-preparation notebooks (RICC-2010-2 ingestion)
```

For module-level detail — public interfaces, design decisions, dependency
order — see `CODEBASE_CONTEXT.md`.

## Key data files

| File | Contents |
|------|----------|
| `data/snapshots_2026-02-10_GB-2025-5_minute.csv` | GB 2025 carbon intensity at 5-minute resolution (105 120 samples) |
| `data/ricc-input.csv` | RICC-2010-2 HPC trace — 306 129 tasks after 5-minute filter |
| `data/profiles/ricc-{short,long,mixed}.csv` | Workload profiles derived from RICC trace |

## Running the CP13 instance-mix pilot (offline, ~6 hours)

This is a long-running sweep — assessors do **not** need to run it. The
pre-computed outputs are not checked in (size); the YAML and the
post-processing scripts are.

```bash
# Run 36-cell sweep (4 policies x 3 mixes x 3 preemption rates).  (~6 h)
# Prints progress per cell and a summary on completion.
python -m src.experiment \
    experiments/instance-mix-pilot/instance-mix-pilot.yaml \
    --skip-charts

# Build recommendation matrix from sweep outputs  (~5 s)
python scripts/build_matrix.py \
    --runs-dir experiments/instance-mix-pilot/runs \
    --output   experiments/instance-mix-pilot/recommendation_matrix.csv

# Plot Ch6 figure (writes to the matrix's parent directory)  (~2 s)
python scripts/plot_instance_mix.py \
    --matrix experiments/instance-mix-pilot/recommendation_matrix.csv
```

