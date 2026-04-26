# Carbon-Aware Workload Shifting Simulator

Discrete-event simulation platform for evaluating carbon-aware scheduling
policies on real HPC workload traces against UK grid carbon-intensity data.

## Quick-start

Requires Python 3.11+.

```bash
# 1. Clone and enter the repository
git clone <repo-url>
cd mza16

# 2. Create a virtual environment and install dependencies
bash scripts/setup.sh
source .venv/bin/activate

# 3. Run the fast test subset to verify the installation (~14s)
bash scripts/test.sh --fast

# 4. Run a single baseline simulation on the small fixture
python -m src.main \
    --carbon-trace data/small-GB-5min.csv \
    --task-trace   data/small-ricc-input.csv \
    --policy       baseline \
    --output-dir   experiments/out \
    --waiting-times 24 \
    --carbon-window-hours 1

# 5. Run a multi-policy YAML experiment (e.g. CP12 recommendation matrix)
python -m src.experiment experiments/cp12-matrix/cp12-matrix.yaml --skip-charts
```

Outputs (`summary.csv`, `details.csv`) are written to the directory specified
by `--output-dir` or the YAML `output_dir` field.

## Quick test (fast subset)

```bash
bash scripts/test.sh --fast        # 580 unit tests, ~14s
bash scripts/test.sh --full        # 665 tests including integration, ~75s
bash scripts/test.sh --coverage    # full suite with HTML coverage report
```

`--fast` excludes tests marked `@pytest.mark.slow` (full-trace loads and
multi-run batch executions). It is the recommended first check after setup.
See `scripts/test.sh --help` for all options.

## Reproducing the dissertation matrix

The main experimental results are stored under `experiments/dissertation-matrix/`.
The sweep was run with:

```bash
python -m src.experiment \
    experiments/dissertation-matrix/dissertation-matrix.yaml \
    --skip-charts
```

The output recommendation matrix is at
`experiments/dissertation-matrix/recommendation_matrix.csv`.
Run metadata (Python version, package versions, input SHA-256s, timestamps)
is in `experiments/dissertation-matrix/metadata.yaml`.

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

```bash
# Run 36-cell sweep (4 policies x 3 mixes x 3 preemption rates)
python -m src.experiment \
    experiments/instance-mix-pilot/instance-mix-pilot.yaml \
    --skip-charts

# Build recommendation matrix from sweep outputs
python scripts/build_matrix.py \
    --runs-dir experiments/instance-mix-pilot/runs \
    --output   experiments/instance-mix-pilot/recommendation_matrix.csv

# Plot Ch6 figure
python scripts/plot_instance_mix.py \
    --matrix experiments/instance-mix-pilot/recommendation_matrix.csv
```

## Agent guidance files

`CLAUDE.md` and `src/CLAUDE.md` are intentionally absent from the repository
(they are listed in `.gitignore`). These files contain agent-targeted operating
instructions and are not intended for human readers. For a human-readable
description of the codebase structure, modules, and design decisions, see
`CODEBASE_CONTEXT.md`.

## Dependencies

See `requirements.txt` for pinned versions. Runtime: `numpy`, `pandas`,
`matplotlib`, `pyyaml`. Dev: `pytest`, `mypy`, `ruff`, `black`.
