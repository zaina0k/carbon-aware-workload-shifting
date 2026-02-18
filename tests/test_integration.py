"""Integration tests for the Checkpoint 2 data pipeline.

Verifies that load_carbon_trace() and load_tasks() produce correct
outputs when run against the real data files in data/. These tests
exercise the full load path from CSV on disk to typed in-memory objects,
confirming counts, known values, and cross-module compatibility.
"""

from pathlib import Path

import numpy as np
import pytest

from src.carbon_data import load_carbon_trace
from src.models import TICKS_PER_HOUR, SimulationConfig
from src.workload import load_tasks

# ---------------------------------------------------------------------------
# Shared config fixtures
# ---------------------------------------------------------------------------

_FULL_CONFIG = SimulationConfig(
    carbon_trace_path=Path("data/GB-hourly-2024.csv"),
    task_trace_path=Path("data/feed-input.csv"),
    carbon_start_index=0,
    carbon_window_hours=720,
    waiting_times=(4320, 8640),
    policy_name="baseline",
    reserved_instances=1,
    allow_spot=False,
    output_dir=Path("experiments/out"),
    verbose=False,
    random_seed=42,
    tick_seconds=5,
)

_SMALL_CONFIG = SimulationConfig(
    carbon_trace_path=Path("data/small-GB-hourly-2024.csv"),
    task_trace_path=Path("data/small-feed-input.csv"),
    carbon_start_index=0,
    carbon_window_hours=720,
    waiting_times=(4320,),
    policy_name="baseline",
    reserved_instances=1,
    allow_spot=False,
    output_dir=Path("experiments/out"),
    verbose=False,
    random_seed=42,
    tick_seconds=5,
)


# ---------------------------------------------------------------------------
# Carbon trace — full file
# ---------------------------------------------------------------------------


def test_full_carbon_trace_hourly_count() -> None:
    """GB-hourly-2024.csv covers all 8784 hours of leap year 2024."""
    trace = load_carbon_trace(_FULL_CONFIG)
    assert trace.hourly_intensities.shape == (8784,)


def test_full_carbon_trace_tick_count() -> None:
    trace = load_carbon_trace(_FULL_CONFIG)
    assert trace.tick_intensities.shape == (8784 * TICKS_PER_HOUR,)


def test_full_carbon_trace_first_value() -> None:
    """Row 0: 61.44 gCO2/kWh -> 0.06144 kgCO2/kWh."""
    trace = load_carbon_trace(_FULL_CONFIG)
    np.testing.assert_allclose(trace.hourly_intensities[0], 61.44 / 1000.0)


def test_full_carbon_trace_last_value() -> None:
    """Last row: 51.51 gCO2/kWh -> 0.05151 kgCO2/kWh."""
    trace = load_carbon_trace(_FULL_CONFIG)
    np.testing.assert_allclose(trace.hourly_intensities[-1], 51.51 / 1000.0)


def test_full_carbon_trace_tick_integral_first_hour() -> None:
    """Sum of 720 ticks for hour 0 must equal its hourly intensity."""
    trace = load_carbon_trace(_FULL_CONFIG)
    tick_sum = trace.tick_intensities[:TICKS_PER_HOUR].sum()
    np.testing.assert_allclose(tick_sum, trace.hourly_intensities[0], rtol=1e-10)


def test_full_carbon_trace_tick_integral_last_hour() -> None:
    trace = load_carbon_trace(_FULL_CONFIG)
    tick_sum = trace.tick_intensities[-TICKS_PER_HOUR:].sum()
    np.testing.assert_allclose(tick_sum, trace.hourly_intensities[-1], rtol=1e-10)


def test_full_carbon_trace_all_values_non_negative() -> None:
    trace = load_carbon_trace(_FULL_CONFIG)
    assert np.all(trace.hourly_intensities >= 0)
    assert np.all(trace.tick_intensities >= 0)


# ---------------------------------------------------------------------------
# Task trace — full file
# ---------------------------------------------------------------------------


def test_full_task_count() -> None:
    """feed-input.csv has 1000 rows; none fall below the 5-min filter."""
    tasks = load_tasks(_FULL_CONFIG)
    assert len(tasks) == 1000


def test_full_task_first_arrival() -> None:
    """First row: arrival_time=0.0 s -> arrival_tick=0."""
    tasks = load_tasks(_FULL_CONFIG)
    assert tasks[0].arrival_tick == 0


def test_full_task_first_duration() -> None:
    """First row: length=6302.0 s -> duration_ticks=1260."""
    tasks = load_tasks(_FULL_CONFIG)
    assert tasks[0].duration_ticks == 1260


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


def test_full_task_resource_class_all_small() -> None:
    """feed-input.csv CPUs range 1-4 so every task is resource class 'small'."""
    tasks = load_tasks(_FULL_CONFIG)
    assert all(t.resource_class == "small" for t in tasks)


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
    assert trace.hourly_intensities.shape == (1,)
    assert len(tasks) == 1


def test_small_fixture_carbon_value() -> None:
    trace = load_carbon_trace(_SMALL_CONFIG)
    np.testing.assert_allclose(trace.hourly_intensities[0], 61.44 / 1000.0)


def test_small_fixture_task_fields() -> None:
    tasks = load_tasks(_SMALL_CONFIG)
    t = tasks[0]
    assert t.arrival_tick == 0
    assert t.duration_ticks == 1260
    assert t.cpus == 1
    assert t.queue_class == "uniform"
