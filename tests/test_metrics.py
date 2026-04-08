"""Tests for src/metrics.py — EvaluationReport construction and derivation."""

from pathlib import Path

import pytest

from src.metrics import EvaluationReport, PolicyComparison
from src.models import SimulationConfig, SimulationSummary, TaskResult
from src.output import write_comparison_csv


def _make_summary(
    policy_name: str = "test_policy",
    total_carbon: float = 0.0,
    mean_delay_ticks: float = 300.0,
) -> SimulationSummary:
    config = SimulationConfig(
        carbon_trace_path=Path("data/stub.csv"),
        task_trace_path=Path("data/stub.csv"),
        carbon_start_index=0,
        carbon_window_hours=24,
        waiting_times=(720,),
        policy_name=policy_name,
        reserved_instances=10,
        allow_spot=False,
        output_dir=Path("experiments/stub"),
        verbose=False,
        random_seed=42,
        tick_seconds=5,
    )
    return SimulationSummary(
        total_carbon=total_carbon,
        total_cost=0.0,
        tasks_executed=5,
        tasks_filtered=0,
        simulation_start_tick=0,
        simulation_end_tick=1000,
        mean_delay_ticks=mean_delay_ticks,
        max_delay_ticks=500,
        policy_name=policy_name,
        config=config,
    )


def _empty_report(
    policy_name: str,
    total_carbon: float = 0.0,
    mean_delay_ticks: float = 0.0,
) -> EvaluationReport:
    return EvaluationReport(
        summary=_make_summary(policy_name, total_carbon, mean_delay_ticks),
        delay_p50=0.0,
        delay_p95=0.0,
        delay_p99=0.0,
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


# ---------------------------------------------------------------------------
# PolicyComparison — carbon delta vs baseline
# ---------------------------------------------------------------------------


def test_carbon_delta_vs_baseline_two_policy():
    # Baseline 400 kgCO2, policy 300 kgCO2 -> abs = -100, pct = -25.0
    comparison = PolicyComparison(
        reports=[
            _empty_report("baseline", 400.0),
            _empty_report("lowest", 300.0),
        ],
        baseline_policy_name="baseline",
    )

    abs_kg, pct = comparison.carbon_delta_vs_baseline("lowest")

    assert abs_kg == pytest.approx(-100.0, abs=1e-9)
    assert pct == pytest.approx(-25.0, abs=1e-9)


def test_carbon_delta_vs_baseline_policy_equals_baseline():
    comparison = PolicyComparison(
        reports=[
            _empty_report("baseline", 400.0),
            _empty_report("lowest", 300.0),
        ],
        baseline_policy_name="baseline",
    )

    abs_kg, pct = comparison.carbon_delta_vs_baseline("baseline")

    assert abs_kg == 0.0
    assert pct == 0.0


def test_carbon_delta_vs_baseline_missing_policy_raises():
    comparison = PolicyComparison(
        reports=[
            _empty_report("baseline", 400.0),
            _empty_report("lowest", 300.0),
        ],
        baseline_policy_name="baseline",
    )

    with pytest.raises(ValueError, match="not found in comparison"):
        comparison.carbon_delta_vs_baseline("nonexistent")


# ---------------------------------------------------------------------------
# PolicyComparison — delay delta vs baseline
# ---------------------------------------------------------------------------


def test_delay_delta_vs_baseline_non_zero_baseline():
    # Baseline mean_delay=100, policy mean_delay=175 -> abs=75, pct=75.0
    comparison = PolicyComparison(
        reports=[
            _empty_report("baseline", mean_delay_ticks=100.0),
            _empty_report("window", mean_delay_ticks=175.0),
        ],
        baseline_policy_name="baseline",
    )

    abs_ticks, pct = comparison.delay_delta_vs_baseline("window")

    assert abs_ticks == pytest.approx(75.0, abs=1e-9)
    assert pct == pytest.approx(75.0, abs=1e-9)


def test_delay_delta_vs_baseline_policy_equals_baseline():
    comparison = PolicyComparison(
        reports=[
            _empty_report("baseline", mean_delay_ticks=0.0),
            _empty_report("lowest", mean_delay_ticks=3229.6),
        ],
        baseline_policy_name="baseline",
    )

    abs_ticks, pct = comparison.delay_delta_vs_baseline("baseline")

    assert abs_ticks == 0.0
    assert pct == 0.0


def test_delay_delta_vs_baseline_zero_baseline_returns_inf():
    # Baseline policy has mean_delay=0 by construction; any deferring
    # policy yields an infinite percent change against it.
    comparison = PolicyComparison(
        reports=[
            _empty_report("baseline", mean_delay_ticks=0.0),
            _empty_report("lowest", mean_delay_ticks=3229.6),
        ],
        baseline_policy_name="baseline",
    )

    abs_ticks, pct = comparison.delay_delta_vs_baseline("lowest")

    assert abs_ticks == pytest.approx(3229.6, abs=1e-9)
    assert pct == float("inf")


# ---------------------------------------------------------------------------
# PolicyComparison — ranking by carbon
# ---------------------------------------------------------------------------


def test_ranking_by_carbon_three_policy_with_tie():
    # Window (250) < Lowest_a (300) = Lowest_b (300) < Baseline (400).
    # Tie-break: insertion order — Lowest_a precedes Lowest_b in reports.
    comparison = PolicyComparison(
        reports=[
            _empty_report("baseline", total_carbon=400.0),
            _empty_report("lowest_a", total_carbon=300.0),
            _empty_report("lowest_b", total_carbon=300.0),
            _empty_report("window", total_carbon=250.0),
        ],
        baseline_policy_name="baseline",
    )

    assert comparison.ranking_by_carbon() == [
        "window",
        "lowest_a",
        "lowest_b",
        "baseline",
    ]


# ---------------------------------------------------------------------------
# PolicyComparison — Pareto frontier
# ---------------------------------------------------------------------------


def _report(policy_name: str, carbon: float, delay: float) -> EvaluationReport:
    """Shorthand for Pareto tests where only (carbon, delay) matter."""
    return _empty_report(policy_name, total_carbon=carbon, mean_delay_ticks=delay)


def test_pareto_frontier_clear_dominance():
    # A (400, 100) is dominated by B (300, 50).
    # B (300, 50) and C (200, 200) are mutually non-dominating.
    comparison = PolicyComparison(
        reports=[
            _report("A", carbon=400.0, delay=100.0),
            _report("B", carbon=300.0, delay=50.0),
            _report("C", carbon=200.0, delay=200.0),
        ],
        baseline_policy_name="A",
    )

    assert comparison.pareto_frontier() == ["B", "C"]


def test_pareto_frontier_two_policy_tie():
    # Identical (carbon, delay) -> neither strictly dominates the other;
    # both stay on the frontier.
    comparison = PolicyComparison(
        reports=[
            _report("A", carbon=300.0, delay=100.0),
            _report("B", carbon=300.0, delay=100.0),
        ],
        baseline_policy_name="A",
    )

    assert comparison.pareto_frontier() == ["A", "B"]


def test_pareto_frontier_three_policy_triangle():
    # Each dominates on one axis, loses on the other -> all survive.
    comparison = PolicyComparison(
        reports=[
            _report("A", carbon=100.0, delay=300.0),
            _report("B", carbon=200.0, delay=200.0),
            _report("C", carbon=300.0, delay=100.0),
        ],
        baseline_policy_name="A",
    )

    assert comparison.pareto_frontier() == ["A", "B", "C"]


def test_pareto_frontier_single_policy_degenerate():
    comparison = PolicyComparison(
        reports=[_report("solo", carbon=100.0, delay=50.0)],
        baseline_policy_name="solo",
    )

    assert comparison.pareto_frontier() == ["solo"]


# ---------------------------------------------------------------------------
# write_comparison_csv — header + row shape
# ---------------------------------------------------------------------------


def test_write_comparison_csv_header_and_row_count(tmp_path):
    comparison = PolicyComparison(
        reports=[
            _report("baseline", carbon=400.0, delay=0.0),
            _report("lowest", carbon=300.0, delay=200.0),
            _report("window", carbon=250.0, delay=250.0),
        ],
        baseline_policy_name="baseline",
    )

    path = write_comparison_csv(comparison, tmp_path)

    assert path == tmp_path / "comparison.csv"
    lines = path.read_text().splitlines()
    assert lines[0] == (
        "policy_name,total_carbon,pct_vs_baseline,mean_delay_ticks,"
        "delay_p95,carbon_rank,on_pareto_frontier"
    )
    assert len(lines) == 4  # header + 3 policies


# ---------------------------------------------------------------------------
# format_ranking_terminal — row count, header, alignment
# ---------------------------------------------------------------------------


def test_format_ranking_terminal_shape_and_alignment():
    comparison = PolicyComparison(
        reports=[
            _report("baseline", carbon=400.0, delay=0.0),
            _report("lowest", carbon=300.0, delay=200.0),
            _report("window", carbon=250.0, delay=250.0),
        ],
        baseline_policy_name="baseline",
    )

    out = comparison.format_ranking_terminal()
    lines = out.splitlines()

    # 1 header + 3 policy rows
    assert len(lines) == 4
    # Header carries all expected column names.
    for column in ("policy", "total_carbon", "pct_vs_baseline", "on_frontier"):
        assert column in lines[0]
    # Rows are in ascending carbon-rank order: window (250) < lowest (300) < baseline (400).
    assert lines[1].startswith("window")
    assert lines[2].startswith("lowest")
    assert lines[3].startswith("baseline")
    # Alignment: every line has the same rendered width.
    assert len({len(line) for line in lines}) == 1
