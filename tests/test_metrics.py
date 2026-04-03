"""Tests for src/metrics.py — EvaluationReport construction and derivation."""

from pathlib import Path

import pytest

from src.metrics import EvaluationReport
from src.models import SimulationConfig, SimulationSummary, TaskResult


def _make_summary() -> SimulationSummary:
    config = SimulationConfig(
        carbon_trace_path=Path("data/stub.csv"),
        task_trace_path=Path("data/stub.csv"),
        carbon_start_index=0,
        carbon_window_hours=24,
        waiting_times=(720,),
        policy_name="test_policy",
        reserved_instances=10,
        allow_spot=False,
        output_dir=Path("experiments/stub"),
        verbose=False,
        random_seed=42,
        tick_seconds=5,
    )
    return SimulationSummary(
        total_carbon=0.0,
        total_cost=0.0,
        tasks_executed=5,
        tasks_filtered=0,
        simulation_start_tick=0,
        simulation_end_tick=1000,
        mean_delay_ticks=300.0,
        max_delay_ticks=500,
        policy_name="test_policy",
        config=config,
    )


def _make_task_result(task_id: int, delay_ticks: int) -> TaskResult:
    return TaskResult(
        task_id=task_id,
        arrival_tick=0,
        scheduled_tick=delay_ticks,
        actual_start_tick=delay_ticks,
        finish_tick=delay_ticks + 100,
        duration_ticks=100,
        cpus=1,
        carbon_cost=0.0,
        money_cost=0.0,
        delay_ticks=delay_ticks,
        policy_name="test_policy",
        decision_reason="test",
        queue_class="uniform",
    )


def test_from_run_delay_percentiles_five_task_input():
    # numpy.percentile linear interpolation with N=5 delays [100,200,300,400,500]:
    #   p50 index = 4 * 0.50 = 2.0  -> 300.0
    #   p95 index = 4 * 0.95 = 3.8  -> 400 + 0.8 * (500 - 400) = 480.0
    #   p99 index = 4 * 0.99 = 3.96 -> 400 + 0.96 * (500 - 400) = 496.0
    summary = _make_summary()
    delays = [100, 200, 300, 400, 500]
    task_results = [_make_task_result(i, d) for i, d in enumerate(delays)]

    report = EvaluationReport.from_run(summary, task_results)

    assert report.delay_p50 == pytest.approx(300.0, abs=1e-9)
    assert report.delay_p95 == pytest.approx(480.0, abs=1e-9)
    assert report.delay_p99 == pytest.approx(496.0, abs=1e-9)
