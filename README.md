# Carbon-Aware Workload Shifting Simulator

Discrete-event simulation platform for evaluating carbon-aware scheduling
policies on real HPC workload traces against UK grid carbon-intensity data.

## Quick-start

Requires Python 3.11+.

```bash
# 1. Clone and enter the repository
git clone <repo-url>
cd mza16

# 2. Install dependencies (optionally inside a virtual environment)
pip install -r requirements.txt

# 3. Run the test suite to verify the installation
python -m pytest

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
tests/                pytest test suite (580 tests)
data/                 Carbon intensity CSVs and task trace CSVs
experiments/          YAML sweep configs and generated outputs
scripts/              Post-processing scripts (build_matrix.py, plot_matrix.py …)
notebooks/            Data-preparation notebooks (RICC-2010-2 ingestion)
```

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

## Dependencies

See `requirements.txt` for pinned versions. Runtime: `numpy`, `pandas`,
`matplotlib`, `pyyaml`. Dev: `pytest`, `mypy`, `ruff`, `black`.
