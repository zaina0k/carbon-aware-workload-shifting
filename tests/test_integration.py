"""Integration tests for the Checkpoint 2 data pipeline and Checkpoint 3 simulation.

Verifies that load_carbon_trace() and load_tasks() produce correct
outputs when run against the real data files in data/. These tests
exercise the full load path from CSV on disk to typed in-memory objects,
confirming counts, known values, and cross-module compatibility.

Checkpoint 3 tests run the complete baseline simulation pipeline via
main() against the small fixture files, asserting CSV schema correctness
and the zero-delay invariant.
"""

import csv
import hashlib
from pathlib import Path

import numpy as np
import pytest
import yaml

pytestmark = [pytest.mark.slow, pytest.mark.integration]

from src.carbon_data import TICKS_PER_5MIN, load_carbon_trace
from src.experiment import run_experiment
from src.main import main
from src.models import (
    INSTANCE_TYPE_PRICES,
    RESERVED_PRICE_PER_CPU_HOUR,
    TICKS_PER_HOUR,
    InstanceMix,
    InstanceType,
    SimulationConfig,
)
from src.policy import BaselinePolicy, POLICY_REGISTRY
from src.simulator import run_simulation
from src.workload import load_tasks

_SMOKE_CARBON = Path("tests/fixtures/cp9_smoke_carbon.csv")
_SMOKE_TASKS = Path("tests/fixtures/cp9_smoke_tasks.csv")

# ---------------------------------------------------------------------------
# Shared config fixtures
# ---------------------------------------------------------------------------

# Full 2025 trace at 5-minute resolution: 365 days × 24 h × 12 samples/h = 105 120.
_FULL_TRACE_SAMPLES = 105_120

_FULL_CONFIG = SimulationConfig(
    carbon_trace_path=Path("data/snapshots_2026-02-10_GB-2025-5_minute.csv"),
    task_trace_path=Path("data/ricc-input.csv"),
    carbon_start_hour=0,
    carbon_window_hours=0,
    waiting_times=(4320, 8640),
    policy_name="baseline",
    output_dir=Path("experiments/out"),
    verbose=False,
    random_seed=42,
    tick_seconds=5,
)

_SMALL_CONFIG = SimulationConfig(
    carbon_trace_path=Path("data/small-GB-5min.csv"),
    task_trace_path=Path("data/small-ricc-input.csv"),
    carbon_start_hour=0,
    carbon_window_hours=720,
    waiting_times=(4320,),
    policy_name="baseline",
    output_dir=Path("experiments/out"),
    verbose=False,
    random_seed=42,
    tick_seconds=5,
)


# ---------------------------------------------------------------------------
# Carbon trace — full file
# ---------------------------------------------------------------------------


def test_full_carbon_trace_sample_count() -> None:
    """5-minute CSV covers all 365 days of 2025 = 105 120 samples."""
    trace = load_carbon_trace(_FULL_CONFIG)
    assert trace.source_intensities.shape == (_FULL_TRACE_SAMPLES,)


def test_full_carbon_trace_tick_count() -> None:
    trace = load_carbon_trace(_FULL_CONFIG)
    assert trace.tick_intensities.shape == (_FULL_TRACE_SAMPLES * TICKS_PER_5MIN,)


def test_full_carbon_trace_first_value() -> None:
    """Row 0 of the 2025 5-min trace: 45.04 gCO2/kWh -> 0.04504 kgCO2/kWh."""
    trace = load_carbon_trace(_FULL_CONFIG)
    np.testing.assert_allclose(trace.source_intensities[0], 45.04 / 1000.0)


def test_full_carbon_trace_last_value() -> None:
    """Last row of the 2025 5-min trace: 89.00 gCO2/kWh -> 0.08900 kgCO2/kWh."""
    trace = load_carbon_trace(_FULL_CONFIG)
    np.testing.assert_allclose(trace.source_intensities[-1], 89.00 / 1000.0)


def test_full_carbon_trace_tick_integral_first_hour() -> None:
    """Sum of 720 ticks for hour 0 must equal the mean of its 12 source samples."""
    trace = load_carbon_trace(_FULL_CONFIG)
    tick_sum = trace.tick_intensities[:TICKS_PER_HOUR].sum()
    expected = trace.source_intensities[:12].mean()
    np.testing.assert_allclose(tick_sum, expected, rtol=1e-10)


def test_full_carbon_trace_tick_integral_last_hour() -> None:
    trace = load_carbon_trace(_FULL_CONFIG)
    tick_sum = trace.tick_intensities[-TICKS_PER_HOUR:].sum()
    expected = trace.source_intensities[-12:].mean()
    np.testing.assert_allclose(tick_sum, expected, rtol=1e-10)


def test_full_carbon_trace_all_values_non_negative() -> None:
    trace = load_carbon_trace(_FULL_CONFIG)
    assert np.all(trace.source_intensities >= 0)
    assert np.all(trace.tick_intensities >= 0)


# ---------------------------------------------------------------------------
# Task trace — full file
# ---------------------------------------------------------------------------


def test_full_task_count() -> None:
    """ricc-input.csv has 306129 rows after the 5-min filter."""
    tasks = load_tasks(_FULL_CONFIG)
    assert len(tasks) == 306129


def test_full_task_first_arrival() -> None:
    """First row after 5-min filter: arrival_time=1136.0 s -> arrival_tick=227."""
    tasks = load_tasks(_FULL_CONFIG)
    assert tasks[0].arrival_tick == 227


def test_full_task_first_duration() -> None:
    """First row after 5-min filter: length=244682.0 s -> duration_ticks=48936."""
    tasks = load_tasks(_FULL_CONFIG)
    assert tasks[0].duration_ticks == 48936


def test_full_task_ids_are_unique() -> None:
    tasks = load_tasks(_FULL_CONFIG)
    ids = [t.task_id for t in tasks]
    assert len(ids) == len(set(ids))


def test_full_task_all_durations_above_threshold() -> None:
    tasks = load_tasks(_FULL_CONFIG)
    assert all(t.duration_ticks >= 60 for t in tasks)


def test_full_task_duration_class_distribution() -> None:
    """Verify all four duration classes appear in the full trace."""
    tasks = load_tasks(_FULL_CONFIG)
    classes = {t.duration_class for t in tasks}
    assert classes == {"0-2h", "2-6h", "6-12h", "12h+"}


def test_full_task_all_resource_classes_present() -> None:
    """ricc-input.csv spans all three resource classes: small, medium, large."""
    tasks = load_tasks(_FULL_CONFIG)
    classes = {t.resource_class for t in tasks}
    assert classes == {"small", "medium", "large"}


def test_full_task_queue_class_both_present() -> None:
    """With dual waiting_times both short and long queues must appear."""
    tasks = load_tasks(_FULL_CONFIG)
    classes = {t.queue_class for t in tasks}
    assert "short" in classes
    assert "long" in classes


# ---------------------------------------------------------------------------
# Cross-module compatibility
# ---------------------------------------------------------------------------


def test_trace_covers_all_task_ticks() -> None:
    """Every task must complete within the carbon trace window."""
    trace = load_carbon_trace(_FULL_CONFIG)
    tasks = load_tasks(_FULL_CONFIG)
    max_end_tick = max(t.arrival_tick + t.duration_ticks for t in tasks)
    assert max_end_tick <= len(trace.tick_intensities)


# ---------------------------------------------------------------------------
# Small fixtures — both loaders together
# ---------------------------------------------------------------------------


def test_small_fixtures_load_without_error() -> None:
    trace = load_carbon_trace(_SMALL_CONFIG)
    tasks = load_tasks(_SMALL_CONFIG)
    # Small 5-min fixture covers one hour = 12 source samples.
    assert trace.source_intensities.shape == (12,)
    assert len(tasks) == 1


def test_small_fixture_carbon_value() -> None:
    trace = load_carbon_trace(_SMALL_CONFIG)
    np.testing.assert_allclose(trace.source_intensities[0], 45.04 / 1000.0)


def test_small_fixture_task_fields() -> None:
    tasks = load_tasks(_SMALL_CONFIG)
    t = tasks[0]
    assert t.arrival_tick == 0
    assert t.duration_ticks == 1260
    assert t.cpus == 1
    assert t.queue_class == "uniform"


# ---------------------------------------------------------------------------
# Checkpoint 3 — Full baseline simulation pipeline (small fixtures)
# ---------------------------------------------------------------------------

_SUMMARY_REQUIRED_COLUMNS = {
    "policy_name",
    "tasks_executed",
    "tasks_filtered",
    "total_carbon",
    "total_cost",
    "simulation_start_tick",
    "simulation_end_tick",
    "mean_delay_ticks",
    "max_delay_ticks",
}

_DETAILS_REQUIRED_COLUMNS = {
    "task_id",
    "arrival_tick",
    "scheduled_tick",
    "actual_start_tick",
    "finish_tick",
    "duration_ticks",
    "cpus",
    "carbon_cost",
    "money_cost",
    "delay_ticks",
    "policy_name",
    "decision_reason",
    "queue_class",
}


def _small_argv(output_dir: Path) -> list[str]:
    return [
        "--carbon-trace",
        "data/small-GB-5min.csv",
        "--task-trace",
        "data/small-ricc-input.csv",
        "--policy",
        "baseline",
        "--output-dir",
        str(output_dir),
        "--waiting-times",
        "24",
        "--carbon-window-hours",
        "1",
    ]


def test_e2e_baseline_completes_without_error(tmp_path) -> None:
    """Full pipeline from CLI args to CSV output raises no exceptions."""
    main(_small_argv(tmp_path))


def test_e2e_baseline_creates_summary_csv(tmp_path) -> None:
    main(_small_argv(tmp_path))
    assert (tmp_path / "summary.csv").exists()


def test_e2e_baseline_creates_details_csv(tmp_path) -> None:
    main(_small_argv(tmp_path))
    assert (tmp_path / "details.csv").exists()


def test_e2e_baseline_summary_schema(tmp_path) -> None:
    """summary.csv must contain all required columns."""
    main(_small_argv(tmp_path))
    with open(tmp_path / "summary.csv", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = set(reader.fieldnames or [])
    assert _SUMMARY_REQUIRED_COLUMNS.issubset(fieldnames)


def test_e2e_baseline_details_schema(tmp_path) -> None:
    """details.csv must contain all required columns."""
    main(_small_argv(tmp_path))
    with open(tmp_path / "details.csv", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = set(reader.fieldnames or [])
    assert _DETAILS_REQUIRED_COLUMNS.issubset(fieldnames)


def test_e2e_baseline_summary_one_row(tmp_path) -> None:
    main(_small_argv(tmp_path))
    with open(tmp_path / "summary.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1


def test_e2e_baseline_summary_policy_name(tmp_path) -> None:
    main(_small_argv(tmp_path))
    with open(tmp_path / "summary.csv", newline="") as f:
        row = next(csv.DictReader(f))
    assert row["policy_name"] == "baseline"


def test_e2e_baseline_zero_delay_invariant(tmp_path) -> None:
    """Under BaselinePolicy every task executes at its arrival tick — delay must be 0."""
    main(_small_argv(tmp_path))
    with open(tmp_path / "details.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) >= 1, "details.csv must contain at least one task"
    for row in rows:
        assert (
            int(row["delay_ticks"]) == 0
        ), f"task {row['task_id']} had delay_ticks={row['delay_ticks']}, expected 0"


def test_e2e_baseline_details_task_count_matches_summary(tmp_path) -> None:
    """Row count in details.csv must equal tasks_executed in summary.csv."""
    main(_small_argv(tmp_path))
    with open(tmp_path / "summary.csv", newline="") as f:
        summary_row = next(csv.DictReader(f))
    with open(tmp_path / "details.csv", newline="") as f:
        detail_rows = list(csv.DictReader(f))
    assert len(detail_rows) == int(summary_row["tasks_executed"])


def test_e2e_baseline_total_carbon_matches_details_sum(tmp_path) -> None:
    """summary.total_carbon must equal the sum of carbon_cost in details.csv."""
    main(_small_argv(tmp_path))
    with open(tmp_path / "summary.csv", newline="") as f:
        summary_row = next(csv.DictReader(f))
    with open(tmp_path / "details.csv", newline="") as f:
        detail_rows = list(csv.DictReader(f))
    total = sum(float(r["carbon_cost"]) for r in detail_rows)
    assert float(summary_row["total_carbon"]) == pytest.approx(total, rel=1e-6)


def test_e2e_baseline_total_cost_matches_details_sum(tmp_path) -> None:
    """summary.total_cost must equal the sum of money_cost in details.csv."""
    main(_small_argv(tmp_path))
    with open(tmp_path / "summary.csv", newline="") as f:
        summary_row = next(csv.DictReader(f))
    with open(tmp_path / "details.csv", newline="") as f:
        detail_rows = list(csv.DictReader(f))
    total = sum(float(r["money_cost"]) for r in detail_rows)
    assert float(summary_row["total_cost"]) == pytest.approx(total, rel=1e-6)


def test_e2e_baseline_finish_tick_equals_start_plus_duration(tmp_path) -> None:
    """finish_tick must equal actual_start_tick + duration_ticks for every task."""
    main(_small_argv(tmp_path))
    with open(tmp_path / "details.csv", newline="") as f:
        for row in csv.DictReader(f):
            expected = int(row["actual_start_tick"]) + int(row["duration_ticks"])
            assert (
                int(row["finish_tick"]) == expected
            ), f"task {row['task_id']}: finish_tick mismatch"


# ---------------------------------------------------------------------------
# Checkpoint 4 — LowestIntensityPolicy end-to-end
#
# Uses a dedicated 4-hour fixture at 5-minute resolution (48 samples). The
# intensity pattern holds 400 gCO2/kWh across hours 0, 1, and 3, with a
# flat trough of 50 gCO2/kWh across the 12 samples of hour 2 — migrated
# from the retired hourly equivalent at CP6 increment #3. A single
# 30-minute task arrives at tick 0. The waiting window (2000 ticks,
# ~2h 47m) allows the policy to defer into the trough. Baseline runs the
# task at tick 0 at 400 gCO2/kWh (0.200 kgCO2); Lowest defers into hour 2
# at 50 gCO2/kWh (0.025 kgCO2) — an 8x carbon reduction that proves the
# deferral mechanism works end-to-end.
# ---------------------------------------------------------------------------

_SMALL_LOWEST_CONFIG = SimulationConfig(
    carbon_trace_path=Path("data/small-lowest-GB-5min.csv"),
    task_trace_path=Path("data/small-lowest-ricc-input.csv"),
    carbon_start_hour=0,
    carbon_window_hours=4,
    waiting_times=(2000,),
    policy_name="lowest",
    output_dir=Path("experiments/out"),
    verbose=False,
    random_seed=42,
    tick_seconds=5,
)


def _small_lowest_argv(output_dir: Path, policy: str = "lowest") -> list[str]:
    return [
        "--carbon-trace",
        "data/small-lowest-GB-5min.csv",
        "--task-trace",
        "data/small-lowest-ricc-input.csv",
        "--policy",
        policy,
        "--output-dir",
        str(output_dir),
        "--waiting-times",
        "2000",
        "--carbon-window-hours",
        "4",
    ]


def _summary_total_carbon(summary_path: Path) -> float:
    with open(summary_path, newline="") as f:
        row = next(csv.DictReader(f))
    return float(row["total_carbon"])


def test_e2e_lowest_completes_without_error(tmp_path) -> None:
    main(_small_lowest_argv(tmp_path))


def test_e2e_lowest_summary_policy_name(tmp_path) -> None:
    main(_small_lowest_argv(tmp_path))
    with open(tmp_path / "summary.csv", newline="") as f:
        row = next(csv.DictReader(f))
    assert row["policy_name"] == "lowest"


def test_e2e_lowest_total_carbon_at_most_baseline(tmp_path) -> None:
    """LowestIntensityPolicy must never produce more carbon than baseline on the same fixture."""
    baseline_dir = tmp_path / "baseline"
    lowest_dir = tmp_path / "lowest"
    baseline_dir.mkdir()
    lowest_dir.mkdir()

    main(_small_lowest_argv(baseline_dir, policy="baseline"))
    main(_small_lowest_argv(lowest_dir, policy="lowest"))

    baseline_carbon = _summary_total_carbon(baseline_dir / "summary.csv")
    lowest_carbon = _summary_total_carbon(lowest_dir / "summary.csv")

    assert lowest_carbon <= baseline_carbon + 1e-9


def test_e2e_lowest_achieves_measurable_reduction_over_baseline(tmp_path) -> None:
    """On the trough fixture Lowest must achieve a strict, sizeable reduction."""
    baseline_dir = tmp_path / "baseline"
    lowest_dir = tmp_path / "lowest"
    baseline_dir.mkdir()
    lowest_dir.mkdir()

    main(_small_lowest_argv(baseline_dir, policy="baseline"))
    main(_small_lowest_argv(lowest_dir, policy="lowest"))

    baseline_carbon = _summary_total_carbon(baseline_dir / "summary.csv")
    lowest_carbon = _summary_total_carbon(lowest_dir / "summary.csv")

    # Trough is 8x cleaner than the surrounding hours; expect at least 4x.
    assert lowest_carbon * 4 <= baseline_carbon


def test_e2e_lowest_per_task_delay_within_waiting_window(tmp_path) -> None:
    """Every task's delay_ticks must be >= 0 and <= its waiting_window_ticks."""
    main(_small_lowest_argv(tmp_path))

    tasks = load_tasks(_SMALL_LOWEST_CONFIG)
    window_by_id = {t.task_id: t.waiting_window_ticks for t in tasks}

    with open(tmp_path / "details.csv", newline="") as f:
        rows = list(csv.DictReader(f))

    assert len(rows) >= 1
    for row in rows:
        task_id = int(row["task_id"])
        delay = int(row["delay_ticks"])
        window = window_by_id[task_id]
        assert (
            0 <= delay <= window
        ), f"task {task_id}: delay_ticks={delay} outside [0, {window}]"


# ---------------------------------------------------------------------------
# Checkpoint 5 — WindowOptimalPolicy end-to-end
#
# Uses a dedicated 8-hour fixture at 5-minute resolution (96 samples)
# designed to differentiate Window from Lowest. Intensity pattern held
# flat across each hour's 12 five-minute samples (gCO2/kWh per hour):
#   h0=500, h1=10, h2=400, h3=100, h4=100, h5=400, h6=400, h7=400
#
# Migrated from the retired hourly equivalent at CP6 increment #4; the
# per-hour intensities and hand-computed totals are preserved by
# construction.
#
# A single 2-hour task arrives at tick 0. At 720 ticks/hour that's exactly
# SHORT_QUEUE_THRESHOLD (1440 ticks), so the task routes to the long queue
# and receives a 24h waiting window — plenty of room for all hourly-aligned
# Window offsets to fit within the 8-hour trace.
#
# Hand-computed expectations (kg CO2, cpus=1, duration=1440 ticks):
#   Baseline picks offset 0:     h0+h1 = 0.50 + 0.01 = 0.51
#   Lowest picks offset 720:     h1+h2 = 0.01 + 0.40 = 0.41
#     — Lowest locks onto the instantaneous-intensity trap at hour 1 but
#       the task's second hour then runs at intensity 400, swamping the
#       saving.
#   Window picks offset 2160:    h3+h4 = 0.10 + 0.10 = 0.20
#     — Window ignores the narrow trough and finds the flat 2-hour plateau,
#       which is the dissertation-relevant advantage of integrated search
#       per blueprint §6.2.3.
#
# Expected strict ordering: window (0.20) < lowest (0.41) < baseline (0.51).
# ---------------------------------------------------------------------------

_SMALL_WINDOW_CONFIG = SimulationConfig(
    carbon_trace_path=Path("data/small-window-GB-5min.csv"),
    task_trace_path=Path("data/small-window-ricc-input.csv"),
    carbon_start_hour=0,
    carbon_window_hours=8,
    # 17280 ticks = 24h * 720 ticks/h, matching the `--waiting-times 24`
    # hours→ticks conversion the CLI performs. SimulationConfig stores ticks
    # directly; the unit mismatch (config=ticks, CLI arg=hours) is a known
    # quirk of the config pipeline — see CP4 _SMALL_LOWEST_CONFIG for the
    # same pattern where the two happen to coincide numerically.
    waiting_times=(17280,),
    policy_name="window",
    output_dir=Path("experiments/out"),
    verbose=False,
    random_seed=42,
    tick_seconds=5,
)


def _small_window_argv(output_dir: Path, policy: str = "window") -> list[str]:
    return [
        "--carbon-trace",
        "data/small-window-GB-5min.csv",
        "--task-trace",
        "data/small-window-ricc-input.csv",
        "--policy",
        policy,
        "--output-dir",
        str(output_dir),
        "--waiting-times",
        "24",
        "--carbon-window-hours",
        "8",
    ]


def test_e2e_window_completes_without_error(tmp_path) -> None:
    main(_small_window_argv(tmp_path))


def test_e2e_window_summary_policy_name(tmp_path) -> None:
    main(_small_window_argv(tmp_path))
    with open(tmp_path / "summary.csv", newline="") as f:
        row = next(csv.DictReader(f))
    assert row["policy_name"] == "window"


def test_e2e_window_total_carbon_at_most_lowest_on_long_task_fixture(tmp_path) -> None:
    """Window's integrated search must not produce more carbon than Lowest's
    greedy start-tick heuristic on a fixture where Window's advantage exists."""
    lowest_dir = tmp_path / "lowest"
    window_dir = tmp_path / "window"
    lowest_dir.mkdir()
    window_dir.mkdir()

    main(_small_window_argv(lowest_dir, policy="lowest"))
    main(_small_window_argv(window_dir, policy="window"))

    lowest_carbon = _summary_total_carbon(lowest_dir / "summary.csv")
    window_carbon = _summary_total_carbon(window_dir / "summary.csv")

    assert window_carbon <= lowest_carbon + 1e-9


def test_e2e_window_beats_lowest_by_margin_on_long_task_fixture(tmp_path) -> None:
    """On a fixture designed to expose Lowest's instantaneous-intensity trap,
    Window must achieve a strict, sizeable reduction — this is the CP5
    dissertation-relevant empirical claim per blueprint §15 validation.

    Hand-computed: lowest 0.41 kg, window 0.20 kg (~51% reduction).
    Assertion tolerates future fixture tweaks but rejects any regression
    that collapses the margin to less than 25%.
    """
    lowest_dir = tmp_path / "lowest"
    window_dir = tmp_path / "window"
    lowest_dir.mkdir()
    window_dir.mkdir()

    main(_small_window_argv(lowest_dir, policy="lowest"))
    main(_small_window_argv(window_dir, policy="window"))

    lowest_carbon = _summary_total_carbon(lowest_dir / "summary.csv")
    window_carbon = _summary_total_carbon(window_dir / "summary.csv")

    # Window must beat Lowest by at least 25% on this purpose-built fixture.
    assert window_carbon <= lowest_carbon * 0.75


def test_e2e_window_per_task_delay_within_waiting_window(tmp_path) -> None:
    """Every task's delay_ticks must be >= 0 and <= its waiting_window_ticks.
    The Window policy's hourly-step search must never overshoot the window."""
    main(_small_window_argv(tmp_path))

    tasks = load_tasks(_SMALL_WINDOW_CONFIG)
    window_by_id = {t.task_id: t.waiting_window_ticks for t in tasks}

    with open(tmp_path / "details.csv", newline="") as f:
        rows = list(csv.DictReader(f))

    assert len(rows) >= 1
    for row in rows:
        task_id = int(row["task_id"])
        delay = int(row["delay_ticks"])
        window = window_by_id[task_id]
        assert (
            0 <= delay <= window
        ), f"task {task_id}: delay_ticks={delay} outside [0, {window}]"


# ---------------------------------------------------------------------------
# Checkpoint 6 — --compare mode end-to-end on the three 5-min references
# ---------------------------------------------------------------------------


def test_e2e_compare_mode_three_way_on_refreshed_references(tmp_path) -> None:
    """Invoke main() in --compare mode against the three canonical reference
    directories and assert the shape and key values of comparison.csv.

    CP6 capstone validation: exercises every module added in
    Workstream B (metrics.py, output.write_comparison_csv,
    main._run_compare, config --compare/--baseline wiring) end-to-end
    against the ricc-1week reference data. (*-full directories retired in CP9.)
    """
    main(
        [
            "--compare",
            "experiments/baseline-ricc-1week",
            "experiments/lowest-ricc-1week",
            "experiments/window-ricc-1week",
            "--output-dir",
            str(tmp_path),
        ]
    )

    with open(tmp_path / "comparison.csv", newline="") as f:
        rows = list(csv.DictReader(f))

    # Three rows (one per policy), seven columns.
    assert len(rows) == 3
    assert set(rows[0].keys()) == {
        "policy_name",
        "total_carbon",
        "pct_vs_baseline",
        "mean_delay_ticks",
        "delay_p95",
        "carbon_rank",
        "on_pareto_frontier",
    }

    by_policy = {r["policy_name"]: r for r in rows}
    assert set(by_policy) == {"baseline", "lowest", "window"}

    # Baseline's pct_vs_baseline is exactly zero (policy-equals-baseline).
    assert float(by_policy["baseline"]["pct_vs_baseline"]) == 0.0

    # Window has the minimum total_carbon across the three policies.
    totals = {name: float(r["total_carbon"]) for name, r in by_policy.items()}
    assert min(totals, key=totals.get) == "window"

    # Pareto frontier is non-empty. csv.DictWriter encodes bool as
    # "True"/"False" strings; read verbatim.
    frontier_flags = [r["on_pareto_frontier"] for r in rows]
    assert "True" in frontier_flags


# ---------------------------------------------------------------------------
# Checkpoint 7 — full chart suite on the RICC-1-week reference triple
# ---------------------------------------------------------------------------


def test_e2e_chart_suite_on_ricc_1week_reference_triple(tmp_path) -> None:
    """Run --compare on the CP7 canonical triple and assert the full chart
    suite renders: three cross-policy PNGs at the comparison output_dir and
    three per-run PNGs in each source experiment's charts/ subfolder, all
    > 1 kB and PIL-loadable.
    """
    import time

    from PIL import Image

    run_dirs = [
        Path("experiments/baseline-ricc-1week"),
        Path("experiments/lowest-ricc-1week"),
        Path("experiments/window-ricc-1week"),
    ]
    for d in run_dirs:
        charts_dir = d / "charts"
        if charts_dir.exists():
            for f in charts_dir.iterdir():
                f.unlink()
            charts_dir.rmdir()

    t0 = time.monotonic()
    main(
        [
            "--compare",
            *[str(d) for d in run_dirs],
            "--output-dir",
            str(tmp_path),
        ]
    )
    elapsed = time.monotonic() - t0
    assert elapsed < 120.0, f"chart suite took {elapsed:.1f}s (budget 120s)"

    expected_cross = [
        tmp_path / "charts" / "policy_comparison.png",
        tmp_path / "charts" / "carbon_vs_delay.png",
        tmp_path / "charts" / "savings_waterfall.png",
    ]
    expected_per_run = [
        d / "charts" / name
        for d in run_dirs
        for name in ("carbon_timeline.png", "task_trace.png", "decision_overlay.png")
    ]
    all_expected = expected_cross + expected_per_run

    for path in all_expected:
        assert path.is_file(), f"missing chart: {path}"
        assert path.stat().st_size > 1024, f"chart too small: {path}"
        with Image.open(path) as img:
            img.verify()


# ---------------------------------------------------------------------------
# CP8 --explain-task E2E across all three policies
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("policy", ["baseline", "lowest", "window"])
def test_e2e_explain_task_stdout_and_chart(policy, tmp_path, capsys) -> None:
    """Running --explain-task 0 under each policy produces stdout output and
    a chart 7 PNG under <output_dir>/charts/, and the details.csv row for
    that task has candidates_evaluated >= 1."""
    main(_small_lowest_argv(tmp_path, policy=policy) + ["--explain-task", "0"])

    out = capsys.readouterr().out
    assert "Decision explanation for task 0" in out
    assert f"policy:             {policy}" in out

    from PIL import Image

    chart = tmp_path / "charts" / "decision_explainability.png"
    assert chart.is_file() and chart.stat().st_size > 0
    with Image.open(chart) as img:
        img.verify()

    with open(tmp_path / "details.csv", newline="") as f:
        row = next(r for r in csv.DictReader(f) if int(r["task_id"]) == 0)
    assert row["decision_reason"].strip() != ""
    assert int(row["candidates_evaluated"]) >= 1
    if policy == "baseline":
        assert int(row["candidates_evaluated"]) == 1
        assert row["best_alternative_carbon"] == ""


def test_e2e_explain_task_unknown_id_exits_cleanly(tmp_path) -> None:
    with pytest.raises(SystemExit) as exc:
        main(_small_lowest_argv(tmp_path) + ["--explain-task", "999999"])
    assert exc.value.code == 2


# ---------------------------------------------------------------------------
# CP9 smoke — end-to-end sweep with reproducibility check (increment #12)
# ---------------------------------------------------------------------------


def _write_smoke_yaml(tmp_path: Path, out_dir: Path) -> Path:
    """Write cp9_smoke YAML: 2 policies × 2 windows × 1 task × 1 waiting = 4 runs."""
    data = {
        "experiment": {
            "name": "cp9_smoke",
            "description": "CP9 end-to-end reproducibility fixture",
            "random_seed": 42,
            "output_dir": str(out_dir),
            "generate_charts": False,
        },
        "carbon_trace": str(_SMOKE_CARBON.resolve()),
        "carbon_windows": [
            {"start_hour": 0, "window_hours": 1},
            {"start_hour": 1, "window_hours": 1},
        ],
        "task_traces": [
            {"path": str(_SMOKE_TASKS.resolve()), "start_tick": 0, "window_ticks": 720}
        ],
        "policies": ["baseline", "lowest"],
        "waiting_times": ["6x24"],
    }
    p = tmp_path / f"{out_dir.name}.yaml"
    p.write_text(yaml.dump(data))
    return p


def _csv_hashes(runs_dir: Path) -> dict[str, str]:
    """Return {relative_path: sha256} for every CSV under runs_dir."""
    result = {}
    for csv_path in sorted(runs_dir.rglob("*.csv")):
        rel = csv_path.relative_to(runs_dir)
        h = hashlib.sha256(csv_path.read_bytes()).hexdigest()
        result[str(rel)] = h
    return result


def test_cp9_smoke_run_count(tmp_path):
    yaml_path = _write_smoke_yaml(tmp_path, tmp_path / "out")
    result = run_experiment(yaml_path)
    assert len(result.runs) == 4  # 2 policies × 2 windows × 1 task × 1 waiting


def test_cp9_smoke_output_structure(tmp_path):
    yaml_path = _write_smoke_yaml(tmp_path, tmp_path / "out")
    result = run_experiment(yaml_path)
    out = result.output_dir
    assert (out / "metadata.yaml").exists()
    assert (out / "comparisons").is_dir()
    runs_csvs = list((out / "runs").rglob("summary.csv"))
    assert len(runs_csvs) == 4


def test_cp9_smoke_reproducibility(tmp_path):
    # Two independent runs with identical config must produce byte-identical CSVs.
    yaml1 = _write_smoke_yaml(tmp_path, tmp_path / "out1")
    yaml2 = _write_smoke_yaml(tmp_path, tmp_path / "out2")

    r1 = run_experiment(yaml1)
    r2 = run_experiment(yaml2)

    hashes1 = _csv_hashes(r1.output_dir / "runs")
    hashes2 = _csv_hashes(r2.output_dir / "runs")

    assert hashes1 == hashes2, (
        "CSV outputs differ between identical runs — "
        "check random_seed propagation or non-deterministic sorting."
    )


# ---------------------------------------------------------------------------
# CP9 canonical — RICC-1-week regression via batch driver (increment #13)
# ---------------------------------------------------------------------------

_CANONICAL_YAML = Path("tests/fixtures/cp9_canonical.yaml")

# Full-precision anchors read from experiments/{policy}-ricc-1week/summary.csv
# at implementation time (commit b3f9cd9). Do NOT round — these are the floats
# the simulator produces, not the dissertation reporting figures.
_CANONICAL_TOTALS = {
    "baseline": 92128.15864484722,
    "lowest": 81734.37057248612,
    "window": 67275.49516170833,
}


def _write_canonical_yaml(tmp_path: Path) -> Path:
    """Write canonical YAML with tmp output_dir so real experiment dirs stay intact."""
    import yaml as _yaml

    data = _yaml.safe_load(_CANONICAL_YAML.read_text())
    data["experiment"]["output_dir"] = str(tmp_path / "canonical_out")
    p = tmp_path / "cp9_canonical.yaml"
    p.write_text(_yaml.dump(data))
    return p


def test_cp9_canonical_run_count(tmp_path):
    yaml_path = _write_canonical_yaml(tmp_path)
    result = run_experiment(yaml_path)
    assert len(result.runs) == 3  # baseline + lowest + window


def test_cp9_canonical_carbon_totals(tmp_path):
    yaml_path = _write_canonical_yaml(tmp_path)
    result = run_experiment(yaml_path)
    totals = {
        summary.policy_name: summary.total_carbon for _, summary, _ in result.runs
    }
    for policy, expected in _CANONICAL_TOTALS.items():
        assert policy in totals, f"policy '{policy}' missing from results"
        assert abs(totals[policy] - expected) <= 1e-6, (
            f"{policy}: got {totals[policy]!r}, expected {expected!r}, "
            f"delta={abs(totals[policy] - expected):.2e} kgCO2"
        )


def test_cp9_canonical_preserves_existing_dirs():
    """Canonical experiment dirs must not be touched by the batch driver."""
    for policy in ("baseline", "lowest", "window"):
        ref_dir = Path(f"experiments/{policy}-ricc-1week")
        assert ref_dir.is_dir(), f"reference dir missing: {ref_dir}"
        summary = ref_dir / "summary.csv"
        assert summary.exists(), f"summary.csv missing in {ref_dir}"


# ---------------------------------------------------------------------------
# CP10 — cost differentiation end-to-end
#
# The CP9 canonical carbon anchors above are retained unchanged by CP10 —
# test_cp9_canonical_carbon_totals running green is the carbon-invariance
# proof the CP10 plan calls for.
# ---------------------------------------------------------------------------

_CP10_MIXED_TASKS = Path("tests/fixtures/cp10_mixed_types_tasks.csv")


def _cp10_mixed_argv(output_dir: Path) -> list[str]:
    return [
        "--carbon-trace",
        "data/small-GB-5min.csv",
        "--task-trace",
        str(_CP10_MIXED_TASKS),
        "--policy",
        "baseline",
        "--output-dir",
        str(output_dir),
        "--waiting-times",
        "24",
        "--carbon-window-hours",
        "1",
    ]


def test_cp10_all_reserved_matches_structural_formula(tmp_path) -> None:
    """All-RESERVED trace (instance_type column absent → default): total_cost
    equals sum of (cpus × duration_h × price_reserved) over every task."""
    main(_small_argv(tmp_path))
    with open(tmp_path / "summary.csv", newline="") as f:
        summary_row = next(csv.DictReader(f))
    with open(tmp_path / "details.csv", newline="") as f:
        detail_rows = list(csv.DictReader(f))
    expected = sum(
        int(r["cpus"])
        * (int(r["duration_ticks"]) / TICKS_PER_HOUR)
        * RESERVED_PRICE_PER_CPU_HOUR
        for r in detail_rows
    )
    assert float(summary_row["total_cost"]) == pytest.approx(expected, rel=1e-9)
    assert float(summary_row["cost_reserved"]) == pytest.approx(expected, rel=1e-9)
    assert float(summary_row["cost_on_demand"]) == 0.0
    assert float(summary_row["cost_spot"]) == 0.0


def test_cp10_all_reserved_details_tagged_reserved(tmp_path) -> None:
    """Absent instance_type column → every details row serialises 'reserved'."""
    main(_small_argv(tmp_path))
    with open(tmp_path / "details.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert rows, "details.csv must contain at least one task"
    assert all(r["instance_type"] == InstanceType.RESERVED.value for r in rows)


def test_cp10_mixed_types_per_type_totals_match_hand_computed(tmp_path) -> None:
    """Mixed-type fixture yields per-type totals matching the price formula."""
    main(_cp10_mixed_argv(tmp_path))
    with open(tmp_path / "summary.csv", newline="") as f:
        summary_row = next(csv.DictReader(f))

    # Fixture rows: (cpus, duration_s, instance_type)
    fixture = [
        (1, 600.0, InstanceType.RESERVED),
        (2, 600.0, InstanceType.ON_DEMAND),
        (4, 600.0, InstanceType.SPOT),
    ]
    per_type: dict[InstanceType, float] = {it: 0.0 for it in InstanceType}
    for cpus, dur_s, it in fixture:
        per_type[it] += cpus * (dur_s / 3600.0) * INSTANCE_TYPE_PRICES[it]

    assert float(summary_row["cost_reserved"]) == pytest.approx(
        per_type[InstanceType.RESERVED], rel=1e-9
    )
    assert float(summary_row["cost_on_demand"]) == pytest.approx(
        per_type[InstanceType.ON_DEMAND], rel=1e-9
    )
    assert float(summary_row["cost_spot"]) == pytest.approx(
        per_type[InstanceType.SPOT], rel=1e-9
    )
    assert float(summary_row["total_cost"]) == pytest.approx(
        sum(per_type.values()), rel=1e-9
    )


def test_cp10_mixed_types_details_tag_each_task(tmp_path) -> None:
    """Mixed-type fixture round-trips each task's instance_type through details.csv."""
    main(_cp10_mixed_argv(tmp_path))
    with open(tmp_path / "details.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert {r["instance_type"] for r in rows} == {it.value for it in InstanceType}


def test_cp10_mixed_types_per_type_totals_sum_to_total_cost(tmp_path) -> None:
    """Invariant: cost_reserved + cost_on_demand + cost_spot == total_cost."""
    main(_cp10_mixed_argv(tmp_path))
    with open(tmp_path / "summary.csv", newline="") as f:
        row = next(csv.DictReader(f))
    per_type_sum = (
        float(row["cost_reserved"])
        + float(row["cost_on_demand"])
        + float(row["cost_spot"])
    )
    assert float(row["total_cost"]) == pytest.approx(per_type_sum, rel=1e-9)


# ---------------------------------------------------------------------------
# CP12 — 60-cell recommendation matrix policy-ordering invariant
#
# After the sweep is executed and output CSVs are committed, each of the 15
# (profile × window) slices must satisfy window_carbon <= baseline_carbon.
# This is the only ordering guaranteed by construction: WindowOptimalPolicy
# always considers offset=0 (run at arrival, identical to Baseline) as a
# candidate, so it can never produce more carbon than Baseline.
#
# LowestIntensityPolicy is NOT guaranteed to beat Baseline: for long-duration
# tasks, deferred to a low instantaneous-intensity tick followed by many
# high-intensity ticks can produce MORE integrated carbon than running at
# arrival (instantaneous-intensity trap). Empirically, one autumn/long slice
# exhibits lowest > baseline. Similarly, window > lowest in two slices where
# Lowest's tick-resolution search finds a marginally lower instantaneous tick
# that Window's hourly-aligned search does not consider.
# ---------------------------------------------------------------------------

_CP12_COMPARISONS_DIR = Path("experiments/cp12-matrix/comparisons")


def test_cp12_matrix_sweep_produces_15_slices() -> None:
    """Sweep must emit exactly 15 comparison directories (3 profiles × 5 windows)."""
    assert (
        _CP12_COMPARISONS_DIR.is_dir()
    ), "cp12 comparisons directory missing — run the sweep first"
    slice_dirs = [d for d in _CP12_COMPARISONS_DIR.iterdir() if d.is_dir()]
    assert (
        len(slice_dirs) == 15
    ), f"expected 15 slices, got {len(slice_dirs)}: {sorted(d.name for d in slice_dirs)}"


# ---------------------------------------------------------------------------
# CP13 — Seeded preemption determinism (Inc 9)
# ---------------------------------------------------------------------------


def test_cp13_seeded_preemption_reproducible() -> None:
    """Two runs with identical seed produce byte-identical TaskResult sequences."""
    config = SimulationConfig(
        carbon_trace_path=Path("data/small-GB-5min.csv"),
        task_trace_path=Path("data/small-ricc-input.csv"),
        carbon_start_hour=0,
        carbon_window_hours=1,
        waiting_times=(4320,),
        policy_name="baseline",
        output_dir=Path("experiments/out"),
        verbose=False,
        random_seed=99,
        tick_seconds=5,
        preemption_rate_per_hour=0.05,
    )
    all_spot = InstanceMix(reserved_frac=0.0, on_demand_frac=0.0, spot_frac=1.0)
    trace = load_carbon_trace(config)
    tasks = load_tasks(config, mix=all_spot, seed=config.random_seed)
    policy = BaselinePolicy()

    _, results_a = run_simulation(config, trace, tasks, policy)
    _, results_b = run_simulation(config, trace, tasks, policy)

    assert len(results_a) == len(results_b)
    for ra, rb in zip(results_a, results_b):
        assert ra.task_id == rb.task_id
        assert ra.preempted == rb.preempted
        assert ra.completed_ticks == rb.completed_ticks
        assert ra.carbon_cost == pytest.approx(rb.carbon_cost)


def test_cp13_preemption_rate_zero_invariance_on_canonical_baseline() -> None:
    """preemption_rate_per_hour=0.0 preserves the CP9 canonical baseline total_carbon."""
    config = SimulationConfig(
        carbon_trace_path=Path("data/snapshots_2026-02-10_GB-2025-5_minute.csv"),
        task_trace_path=Path("data/ricc-input.csv"),
        carbon_start_hour=4536,
        carbon_window_hours=168,
        waiting_times=(6 * TICKS_PER_HOUR, 24 * TICKS_PER_HOUR),
        policy_name="baseline",
        output_dir=Path("experiments/out"),
        verbose=False,
        random_seed=42,
        tick_seconds=5,
        source_resolution_minutes=5,
        task_start_tick=604800,
        task_window_ticks=120960,
        preemption_rate_per_hour=0.0,
    )
    trace = load_carbon_trace(config)
    tasks = load_tasks(config)
    summary, _ = run_simulation(config, trace, tasks, POLICY_REGISTRY["baseline"]())
    assert abs(summary.total_carbon - _CANONICAL_TOTALS["baseline"]) <= 1e-6


def test_cp12_matrix_window_beats_baseline_all_slices() -> None:
    """WindowOptimalPolicy carbon <= Baseline carbon for all 15 (profile, window) slices.

    This is the dissertation's primary ordering claim: integrated-carbon search
    (Window) always achieves at least as much savings as running at arrival time
    (Baseline), because offset=0 is always in Window's candidate set.
    """
    assert (
        _CP12_COMPARISONS_DIR.is_dir()
    ), "cp12 comparisons directory missing — run the sweep first"
    slice_dirs = sorted(d for d in _CP12_COMPARISONS_DIR.iterdir() if d.is_dir())
    assert slice_dirs, "no slice directories found under comparisons/"

    failures: list[str] = []
    for slice_dir in slice_dirs:
        comparison_csv = slice_dir / "comparison.csv"
        assert comparison_csv.exists(), f"missing {comparison_csv}"

        with open(comparison_csv, newline="") as f:
            rows = {
                r["policy_name"]: float(r["total_carbon"]) for r in csv.DictReader(f)
            }

        for policy in ("baseline", "window"):
            if policy not in rows:
                failures.append(
                    f"{slice_dir.name}: policy '{policy}' missing from comparison.csv"
                )

        if len(failures) > 0:
            continue

        b, w = rows["baseline"], rows["window"]
        if w > b + 1e-9:
            failures.append(f"{slice_dir.name}: window ({w:.4f}) > baseline ({b:.4f})")

    assert not failures, "Window-beats-Baseline invariant violated:\n" + "\n".join(
        failures
    )
