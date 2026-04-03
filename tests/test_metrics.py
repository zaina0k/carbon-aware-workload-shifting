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


def _make_task_result(
    task_id: int = 0,
    delay_ticks: int = 0,
    queue_class: str = "uniform",
    decision_reason: str = "test",
    cpus: int = 1,
) -> TaskResult:
    return TaskResult(
        task_id=task_id,
        arrival_tick=0,
        scheduled_tick=delay_ticks,
        actual_start_tick=delay_ticks,
        finish_tick=delay_ticks + 100,
        duration_ticks=100,
        cpus=cpus,
        carbon_cost=0.0,
        money_cost=0.0,
        delay_ticks=delay_ticks,
        policy_name="test_policy",
        decision_reason=decision_reason,
        queue_class=queue_class,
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


def test_from_run_per_queue_class_breakdown():
    summary = _make_summary()
    task_results = [
        _make_task_result(task_id=0, queue_class="short"),
        _make_task_result(task_id=1, queue_class="short"),
        _make_task_result(task_id=2, queue_class="short"),
        _make_task_result(task_id=3, queue_class="long"),
        _make_task_result(task_id=4, queue_class="long"),
        _make_task_result(task_id=5, queue_class="uniform"),
    ]

    report = EvaluationReport.from_run(summary, task_results)

    assert report.per_queue_class == {"short": 3, "long": 2, "uniform": 1}


def test_from_run_per_decision_reason_breakdown():
    summary = _make_summary()
    task_results = [
        _make_task_result(task_id=0, decision_reason="baseline"),
        _make_task_result(task_id=1, decision_reason="baseline"),
        _make_task_result(task_id=2, decision_reason="lowest_instant"),
        _make_task_result(task_id=3, decision_reason="window_scan"),
    ]

    report = EvaluationReport.from_run(summary, task_results)

    assert report.per_decision_reason == {
        "baseline": 2,
        "lowest_instant": 1,
        "window_scan": 1,
    }


def test_from_run_per_resource_class_breakdown():
    # Bucket thresholds (mirror workload._classify_resource):
    #   small: cpus <= 4  |  medium: 5 <= cpus <= 16  |  large: cpus > 16
    summary = _make_summary()
    task_results = [
        _make_task_result(task_id=0, cpus=1),   # small
        _make_task_result(task_id=1, cpus=4),   # small (upper boundary)
        _make_task_result(task_id=2, cpus=5),   # medium (lower boundary)
        _make_task_result(task_id=3, cpus=16),  # medium (upper boundary)
        _make_task_result(task_id=4, cpus=17),  # large (lower boundary)
        _make_task_result(task_id=5, cpus=64),  # large
    ]

    report = EvaluationReport.from_run(summary, task_results)

    assert report.per_resource_class == {"small": 2, "medium": 2, "large": 2}
