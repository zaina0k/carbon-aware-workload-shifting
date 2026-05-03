"""Threshold sensitivity sweep for ThresholdDeferralPolicy.

Sweeps a configurable number of threshold values against the fixed
mixed/week-27 configuration (the CP9 canonical anchor) and records
total_carbon, carbon-saving % vs baseline, and mean_delay_ticks for
each threshold. After the CSV is written, the dissertation figure
``cp12-threshold-sensitivity.png`` is regenerated with the new grid.

UNIT NOTE (post-fix): grid values are hourly-scale kgCO2/kWh — the unit
ThresholdDeferralPolicy.__init__ has expected since commit 653e3a4. Prior
to that commit this sweep required tick-scale inputs (~720x smaller) to
work around a unit mismatch where the policy compared an hourly-scale
threshold directly against tick-scale CarbonTrace.intensity_at() values.
The mismatch silently degenerated the policy to BaselinePolicy on every
CP12 matrix Threshold row; the fix converts the hourly threshold to tick
scale internally. Grid range spans [0, 0.180] kgCO2/kWh hourly,
straddling DEFAULT_THRESHOLD_KGCO2_PER_KWH_HOURLY=0.150 to make the
sensitivity curve interpretable on the standard kgCO2/kWh axis.

The grid always includes both degenerate endpoints:
  - 0.0     → always defers → identical to WindowOptimalPolicy
  - inf     → always immediate → identical to BaselinePolicy
The remaining (--num-points - 2) values are evenly spaced between
those endpoints; raising --num-points produces a smoother sensitivity
curve at the cost of more simulation runs.

Output:
    experiments/cp12-threshold-sensitivity/threshold_sensitivity.csv
    ../dissertation/figures/cp12-threshold-sensitivity.png

Usage:
    PYTHONPATH=. python scripts/run_threshold_sensitivity.py
    PYTHONPATH=. python scripts/run_threshold_sensitivity.py --num-points 40
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.carbon_data import load_carbon_trace
from src.models import (
    DEFAULT_THRESHOLD_KGCO2_PER_KWH_HOURLY,
    TICKS_PER_HOUR,
    SimulationConfig,
)
from src.policy import (
    BaselinePolicy,
    ThresholdDeferralPolicy,
    validate_threshold_against_trace,
)
from src.simulator import run_simulation
from src.workload import load_tasks

# ---------------------------------------------------------------------------
# Path constants
# ---------------------------------------------------------------------------

_REPO_ROOT = Path(__file__).parent.parent
_CARBON_CSV = _REPO_ROOT / "data" / "snapshots_2026-02-10_GB-2025-5_minute.csv"
_TASK_CSV = _REPO_ROOT / "data" / "profiles" / "ricc-mixed.csv"
_OUT_DIR = _REPO_ROOT / "experiments" / "cp12-threshold-sensitivity"
_OUTPUT = _OUT_DIR / "threshold_sensitivity.csv"
_CHART_OUT = (
    _REPO_ROOT / ".." / "dissertation" / "figures" / "cp12-threshold-sensitivity.png"
)

# ---------------------------------------------------------------------------
# Fixed sweep parameters — mixed profile, week-27 window, 6x24 waiting times
# ---------------------------------------------------------------------------

_CARBON_START_HOUR: int = 4536
_CARBON_WINDOW_HOURS: int = 168
_TASK_START_TICK: int = 604800
_TASK_WINDOW_TICKS: int = 120960
_WAITING_TIMES: tuple[int, ...] = (6 * TICKS_PER_HOUR, 24 * TICKS_PER_HOUR)
_RANDOM_SEED: int = 42

# ---------------------------------------------------------------------------
# Threshold-grid configuration.
#
# GB 2025 week-27 tick-intensity range is min≈3.4e-5, mean≈1.4e-4,
# max≈2.6e-4 kgCO2/kWh per tick. Multiplied by TICKS_PER_HOUR=720 for
# the hourly-scale axis: min≈0.024, mean≈0.099, max≈0.186 kgCO2/kWh.
# The finite portion of the grid spans [0.0, _FINITE_UPPER_BOUND] which
# straddles DEFAULT_THRESHOLD_KGCO2_PER_KWH_HOURLY=0.150 and the observed
# trace envelope so the sensitivity curve sweeps from "almost always
# defer" to "almost always immediate".
# ---------------------------------------------------------------------------

_FINITE_UPPER_BOUND: float = 0.180
_DEFAULT_NUM_POINTS: int = 20


def _build_threshold_grid(num_points: int) -> list[float]:
    """Generate the threshold sweep grid.

    Returns ``num_points`` total values: 0.0 (always defer), then
    ``num_points - 2`` evenly-spaced finite points up to
    ``_FINITE_UPPER_BOUND``, then ``math.inf`` (never defer).

    The default ``num_points = 20`` produces 18 evenly-spaced inner
    points (≈0.01 step) plus the two degenerate endpoints, giving 19
    plotted points after ``math.inf`` is filtered out by the chart.
    Raise ``num_points`` for a smoother curve.
    """
    if num_points < 3:
        raise ValueError(
            f"num_points must be >= 3 (got {num_points}); the two "
            "degenerate endpoints (0.0 and inf) require at least one "
            "finite inner point."
        )
    n_inner = num_points - 2
    inner = np.linspace(_FINITE_UPPER_BOUND / n_inner, _FINITE_UPPER_BOUND, n_inner)
    return [0.0] + [float(v) for v in inner] + [math.inf]


def _make_config(policy_label: str) -> SimulationConfig:
    """Build a SimulationConfig for the fixed mixed/week-27 run."""
    return SimulationConfig(
        carbon_trace_path=_CARBON_CSV,
        task_trace_path=_TASK_CSV,
        carbon_start_hour=_CARBON_START_HOUR,
        carbon_window_hours=_CARBON_WINDOW_HOURS,
        waiting_times=_WAITING_TIMES,
        policy_name=policy_label,
        output_dir=_OUT_DIR,
        verbose=False,
        random_seed=_RANDOM_SEED,
        tick_seconds=5,
        source_resolution_minutes=5,
        task_start_tick=_TASK_START_TICK,
        task_window_ticks=_TASK_WINDOW_TICKS,
    )


def run_sensitivity(num_points: int = _DEFAULT_NUM_POINTS) -> pd.DataFrame:
    """Execute the threshold sensitivity sweep and return results as a DataFrame."""
    thresholds = _build_threshold_grid(num_points)
    config = _make_config("baseline")
    carbon_trace = load_carbon_trace(config)
    tasks = load_tasks(config)

    # Baseline anchor — run once.
    baseline_summary, _ = run_simulation(config, carbon_trace, tasks, BaselinePolicy())
    baseline_carbon = baseline_summary.total_carbon

    rows: list[dict] = []
    for threshold in thresholds:
        for warning in validate_threshold_against_trace(
            threshold,
            carbon_trace,
            policy_name=f"threshold_sensitivity[{threshold}]",
        ):
            print(f"warning: {warning}", file=sys.stderr)

        policy = ThresholdDeferralPolicy(threshold_hourly=threshold)
        summary, task_results = run_simulation(config, carbon_trace, tasks, policy)

        delays = [r.delay_ticks for r in task_results]
        mean_delay = sum(delays) / len(delays) if delays else 0.0
        pct_vs_baseline = (
            (summary.total_carbon - baseline_carbon) / baseline_carbon * 100.0
            if baseline_carbon > 0
            else 0.0
        )

        threshold_label = "inf" if math.isinf(threshold) else f"{threshold:.6f}"
        rows.append(
            {
                "threshold": threshold_label,
                "threshold_value": threshold if not math.isinf(threshold) else None,
                "total_carbon": summary.total_carbon,
                "pct_vs_baseline": pct_vs_baseline,
                "mean_delay_ticks": mean_delay,
            }
        )

        print(
            f"  threshold={threshold_label:>8}  "
            f"carbon={summary.total_carbon:>12,.2f} kgCO2  "
            f"pct={pct_vs_baseline:>+7.3f}%  "
            f"delay={mean_delay:>8,.1f} ticks"
        )

    return pd.DataFrame(rows)


def _regenerate_chart() -> None:
    """Re-render the dissertation chart from the current CSV.

    Imports the existing ``plot_threshold_sensitivity`` renderer from
    ``scripts.plot_matrix`` so the chart style stays consistent with the
    other CP12 dissertation figures.
    """
    # Local import: keeps run_sensitivity() callable without matplotlib loaded.
    from scripts.plot_matrix import plot_threshold_sensitivity

    sens = pd.read_csv(_OUTPUT)
    _CHART_OUT.parent.mkdir(parents=True, exist_ok=True)
    plot_threshold_sensitivity(sens, _CHART_OUT)
    print(f"Chart re-rendered: {_CHART_OUT.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Sweep ThresholdDeferralPolicy across a configurable threshold "
            "grid and regenerate the dissertation sensitivity chart."
        )
    )
    parser.add_argument(
        "--num-points",
        type=int,
        default=_DEFAULT_NUM_POINTS,
        help=(
            f"Total number of threshold values to sweep, including the two "
            f"degenerate endpoints 0.0 and inf. Must be >= 3. Default: "
            f"{_DEFAULT_NUM_POINTS}. Raise for a smoother curve."
        ),
    )
    parser.add_argument(
        "--no-chart",
        action="store_true",
        help="Skip regeneration of the dissertation chart (CSV only).",
    )
    args = parser.parse_args()

    _OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(
        f"Threshold sensitivity sweep — mixed profile, week-27 window "
        f"({args.num_points} points)"
    )
    print(
        f"{'threshold':>10}  {'carbon':>18}  {'pct_vs_baseline':>10}  {'mean_delay':>12}"
    )
    print("-" * 60)

    df = run_sensitivity(num_points=args.num_points)
    df.to_csv(_OUTPUT, index=False)

    print()
    print(f"Written {len(df)} rows to {_OUTPUT.relative_to(_REPO_ROOT)}")

    if not args.no_chart:
        _regenerate_chart()


if __name__ == "__main__":
    main()
