"""Tests for src/simulator.py — run_simulation() tick loop."""

from pathlib import Path

import numpy as np
import pytest

from src.models import (
    CarbonTrace,
    InstanceType,
    SimulationConfig,
    Task,
    TICKS_PER_HOUR,
)
from src.policy import BaselinePolicy
from src.simulator import run_simulation


# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------


def make_task(
    task_id: int,
    arrival_tick: int = 0,
    duration_ticks: int = 10,
    cpus: int = 1,
    instance_type: InstanceType = InstanceType.RESERVED,
) -> Task:
    return Task(
        task_id=task_id,
        arrival_tick=arrival_tick,
        duration_ticks=duration_ticks,
        cpus=cpus,
        waiting_window_ticks=1000,
        queue_class="uniform",
        duration_class="0-2h",
        resource_class="small",
        instance_type=instance_type,
    )


def make_trace(intensities: list[float]) -> CarbonTrace:
    arr = np.array(intensities, dtype=float)
    return CarbonTrace(
        name="test",
        source_intensities=arr,
        tick_intensities=arr,
        start_index=0,
        ticks_per_hour=TICKS_PER_HOUR,
    )


def make_config(policy_name: str = "baseline") -> SimulationConfig:
    return SimulationConfig(
        carbon_trace_path=Path("data/snapshots_2026-02-10_GB-2025-5_minute.csv"),
        task_trace_path=Path("data/ricc-input.csv"),
        carbon_start_hour=0,
        carbon_window_hours=720,
        waiting_times=(4320,),
        policy_name=policy_name,
        output_dir=Path("experiments/out"),
        verbose=False,
        random_seed=42,
        tick_seconds=5,
    )


# ---------------------------------------------------------------------------
# Basic return type and structure
# ---------------------------------------------------------------------------


def test_run_simulation_returns_tuple():
    trace = make_trace([0.1] * 100)
    tasks = [make_task(1, arrival_tick=0, duration_ticks=5)]
    summary, results = run_simulation(make_config(), trace, tasks, BaselinePolicy())
    assert summary is not None
    assert isinstance(results, list)


def test_run_simulation_returns_one_result_per_task():
    trace = make_trace([0.1] * 100)
    tasks = [make_task(i, arrival_tick=i * 5, duration_ticks=3) for i in range(4)]
    _, results = run_simulation(make_config(), trace, tasks, BaselinePolicy())
    assert len(results) == 4


def test_run_simulation_tasks_executed_matches_task_count():
    trace = make_trace([0.1] * 100)
    tasks = [make_task(i, arrival_tick=0, duration_ticks=5) for i in range(3)]
    summary, _ = run_simulation(make_config(), trace, tasks, BaselinePolicy())
    assert summary.tasks_executed == 3


# ---------------------------------------------------------------------------
# BaselinePolicy zero-delay invariant
# ---------------------------------------------------------------------------


def test_run_simulation_baseline_zero_delay_single_task():
    """Under BaselinePolicy, a task starts at its arrival tick."""
    trace = make_trace([0.1] * 100)
    task = make_task(1, arrival_tick=10, duration_ticks=5)
    _, results = run_simulation(make_config(), trace, [task], BaselinePolicy())
    assert results[0].actual_start_tick == 10
    assert results[0].delay_ticks == 0


def test_run_simulation_baseline_zero_delay_all_tasks():
    """All tasks start at their arrival tick under BaselinePolicy."""
    trace = make_trace([0.1] * 200)
    tasks = [make_task(i, arrival_tick=i * 10, duration_ticks=5) for i in range(5)]
    _, results = run_simulation(make_config(), trace, tasks, BaselinePolicy())
    for result in results:
        assert (
            result.delay_ticks == 0
        ), f"task {result.task_id} had delay {result.delay_ticks}"


def test_run_simulation_baseline_scheduled_tick_equals_arrival():
    trace = make_trace([0.1] * 100)
    task = make_task(1, arrival_tick=7, duration_ticks=3)
    _, results = run_simulation(make_config(), trace, [task], BaselinePolicy())
    assert results[0].scheduled_tick == 7
    assert results[0].actual_start_tick == 7


# ---------------------------------------------------------------------------
# Carbon cost correctness
# ---------------------------------------------------------------------------


def test_run_simulation_carbon_cost_matches_manual_reference():
    """Total carbon = sum(intensities[start:start+duration]) * cpus for each task."""
    intensities = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    trace = make_trace(intensities)
    # Task arrives at tick 0, duration 3, cpus 1 → carbon = (0.1+0.2+0.3)*1 = 0.6
    task = make_task(1, arrival_tick=0, duration_ticks=3, cpus=1)
    summary, results = run_simulation(make_config(), trace, [task], BaselinePolicy())
    assert results[0].carbon_cost == pytest.approx(0.6)
    assert summary.total_carbon == pytest.approx(0.6)


def test_run_simulation_total_carbon_sums_all_tasks():
    """summary.total_carbon equals sum of per-task carbon costs."""
    intensities = [0.2] * 100
    trace = make_trace(intensities)
    tasks = [
        make_task(i, arrival_tick=i * 5, duration_ticks=4, cpus=1) for i in range(3)
    ]
    summary, results = run_simulation(make_config(), trace, tasks, BaselinePolicy())
    expected = sum(r.carbon_cost for r in results)
    assert summary.total_carbon == pytest.approx(expected)


# ---------------------------------------------------------------------------
# Simulation tick bounds
# ---------------------------------------------------------------------------


def test_run_simulation_start_tick_is_first_arrival():
    trace = make_trace([0.1] * 200)
    tasks = [
        make_task(1, arrival_tick=5, duration_ticks=3),
        make_task(2, arrival_tick=20, duration_ticks=3),
    ]
    summary, _ = run_simulation(make_config(), trace, tasks, BaselinePolicy())
    assert summary.simulation_start_tick == 5


def test_run_simulation_end_tick_is_last_finish():
    """simulation_end_tick = max(actual_start_tick + duration_ticks)."""
    trace = make_trace([0.1] * 200)
    tasks = [
        make_task(1, arrival_tick=0, duration_ticks=10),
        make_task(2, arrival_tick=5, duration_ticks=3),
    ]
    summary, _ = run_simulation(make_config(), trace, tasks, BaselinePolicy())
    assert summary.simulation_end_tick == 10


# ---------------------------------------------------------------------------
# Tasks filtered
# ---------------------------------------------------------------------------


def test_run_simulation_tasks_filtered_default_zero():
    trace = make_trace([0.1] * 50)
    tasks = [make_task(1, arrival_tick=0, duration_ticks=5)]
    summary, _ = run_simulation(make_config(), trace, tasks, BaselinePolicy())
    assert summary.tasks_filtered == 0


# ---------------------------------------------------------------------------
# Task ordering — tasks arrive at different ticks
# ---------------------------------------------------------------------------


def test_run_simulation_tasks_arrive_and_execute_in_tick_order():
    """Tasks submitted at different arrival ticks are executed in order."""
    trace = make_trace([0.1] * 200)
    tasks = [
        make_task(3, arrival_tick=30, duration_ticks=5),
        make_task(1, arrival_tick=10, duration_ticks=5),
        make_task(2, arrival_tick=20, duration_ticks=5),
    ]
    # Sort tasks by arrival so simulator processes them correctly
    tasks_sorted = sorted(tasks, key=lambda t: t.arrival_tick)
    _, results = run_simulation(make_config(), trace, tasks_sorted, BaselinePolicy())
    start_ticks = [r.actual_start_tick for r in results]
    assert start_ticks == sorted(start_ticks)


# ---------------------------------------------------------------------------
# Result field completeness
# ---------------------------------------------------------------------------


def test_run_simulation_result_fields_populated():
    """Every TaskResult has non-None policy_name, queue_class, decision_reason."""
    trace = make_trace([0.1] * 100)
    tasks = [make_task(1, arrival_tick=0, duration_ticks=5)]
    _, results = run_simulation(make_config(), trace, tasks, BaselinePolicy())
    r = results[0]
    assert r.policy_name == "baseline"
    assert r.queue_class == "uniform"
    assert r.decision_reason != ""


# ---------------------------------------------------------------------------
# Spot preemption integration (Inc 4)
# ---------------------------------------------------------------------------


def make_config_with_rate(rate: float) -> SimulationConfig:
    return SimulationConfig(
        carbon_trace_path=Path("data/snapshots_2026-02-10_GB-2025-5_minute.csv"),
        task_trace_path=Path("data/ricc-input.csv"),
        carbon_start_hour=0,
        carbon_window_hours=720,
        waiting_times=(4320,),
        policy_name="baseline",
        output_dir=Path("experiments/out"),
        verbose=False,
        random_seed=42,
        tick_seconds=5,
        preemption_rate_per_hour=rate,
    )


def test_spot_task_rate_zero_not_preempted():
    trace = make_trace([0.1] * 200)
    task = make_task(
        1, arrival_tick=0, duration_ticks=50, instance_type=InstanceType.SPOT
    )
    _, results = run_simulation(
        make_config_with_rate(0.0), trace, [task], BaselinePolicy()
    )
    r = results[0]
    assert r.preempted is False
    assert r.completed_ticks == 50


def test_spot_task_high_rate_preempted_deterministic():
    """rate=1e9 always preempts at start; two runs with same seed give identical results."""
    trace = make_trace([0.1] * 200)
    task = make_task(
        1, arrival_tick=0, duration_ticks=100, instance_type=InstanceType.SPOT
    )
    config = make_config_with_rate(1e9)
    _, results_a = run_simulation(config, trace, [task], BaselinePolicy())
    _, results_b = run_simulation(config, trace, [task], BaselinePolicy())
    assert results_a[0].preempted is True
    assert results_a[0].completed_ticks < 100
    assert results_a[0].completed_ticks == results_b[0].completed_ticks


def test_reserved_task_high_rate_not_preempted():
    trace = make_trace([0.1] * 200)
    task = make_task(
        1, arrival_tick=0, duration_ticks=50, instance_type=InstanceType.RESERVED
    )
    _, results = run_simulation(
        make_config_with_rate(1e9), trace, [task], BaselinePolicy()
    )
    r = results[0]
    assert r.preempted is False
    assert r.completed_ticks == 50
