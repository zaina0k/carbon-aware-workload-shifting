"""Threshold sensitivity sweep for ThresholdDeferralPolicy.

Sweeps 10 threshold values against the fixed mixed/week-27 configuration
(the CP9 canonical anchor) and records total_carbon, carbon-saving %
vs baseline, and mean_delay_ticks for each threshold.

UNIT NOTE: ThresholdDeferralPolicy compares against trace.intensity_at(),
which returns per-tick intensities (source kgCO2/kWh divided by
TICKS_PER_HOUR=720, not by ticks-per-sample). For GB 2025 week-27 data,
tick-level intensities range from ~0.000034 to ~0.000258. The DEFAULT_
THRESHOLD_INTENSITY constant (0.150 kgCO2/kWh hourly-scale) is ~720×
above the observed maximum tick value, so the default always triggers
immediate scheduling (identical to BaselinePolicy). This sweep uses
tick-scale thresholds that actually span the observed range.
The column ``threshold_hourly_equiv`` (= threshold × 720) is included
for dissertation axis labelling in standard kgCO2/kWh units.

Threshold range spans both degenerate endpoints:
  - 0.0     → always defers → identical to WindowOptimalPolicy
  - inf     → always immediate → identical to BaselinePolicy

Output: experiments/cp12-threshold-sensitivity/threshold_sensitivity.csv

Usage:
    PYTHONPATH=. python scripts/run_threshold_sensitivity.py
"""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

import sys

from src.carbon_data import load_carbon_trace
from src.models import TICKS_PER_HOUR, SimulationConfig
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
# Threshold sweep values — 10 tick-scale values spanning [0, inf].
#
# Tick intensities are source_intensity / TICKS_PER_HOUR (÷720), so
# GB 2025 week-27 tick-intensity range: min≈0.000034, mean≈0.000138,
# max≈0.000258. DEFAULT_THRESHOLD_KGCO2_PER_KWH_HOURLY (0.150 kgCO2/kWh) in
# tick units = 0.150/720 ≈ 0.000208. Values below span the full observed range.
# ---------------------------------------------------------------------------

_THRESHOLDS: list[float] = [
    0.0,  # degenerate: always defer → WindowOptimalPolicy
    0.000050,
    0.000075,
    0.000100,
    0.000125,
    0.000150,
    0.000175,
    0.000208,  # ≈ DEFAULT_THRESHOLD_KGCO2_PER_KWH_HOURLY / 720 (tick-scale equivalent)
    0.000250,
    math.inf,  # degenerate: never defer → BaselinePolicy
]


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


def run_sensitivity() -> pd.DataFrame:
    """Execute the threshold sensitivity sweep and return results as a DataFrame."""
    config = _make_config("baseline")
    carbon_trace = load_carbon_trace(config)
    tasks = load_tasks(config)

    # Baseline anchor — run once.
    baseline_summary, _ = run_simulation(config, carbon_trace, tasks, BaselinePolicy())
    baseline_carbon = baseline_summary.total_carbon

    rows: list[dict] = []
    for threshold in _THRESHOLDS:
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
        hourly_equiv = None if math.isinf(threshold) else threshold * 720
        rows.append(
            {
                "threshold": threshold_label,
                "threshold_value": threshold if not math.isinf(threshold) else None,
                "threshold_hourly_equiv": hourly_equiv,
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


def main() -> None:
    _OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Threshold sensitivity sweep — mixed profile, week-27 window")
    print(
        f"{'threshold':>10}  {'carbon':>18}  {'pct_vs_baseline':>10}  {'mean_delay':>12}"
    )
    print("-" * 60)

    df = run_sensitivity()
    df.to_csv(_OUTPUT, index=False)

    print()
    print(f"Written {len(df)} rows to {_OUTPUT.relative_to(_REPO_ROOT)}")


if __name__ == "__main__":
    main()
