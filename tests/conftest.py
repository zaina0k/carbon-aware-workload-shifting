"""Shared pytest fixtures for visualisation and cross-module tests.

Provides small synthetic fixtures (24-hour carbon trace, 10 deterministic
tasks, a 3-policy PolicyComparison) sized to keep unit tests fast, and an
autouse fixture that forces matplotlib to 72 DPI for test runs to shrink
rendering time and on-disk artefact size. The DPI override is scoped to
the unit-test process only; end-to-end tests override it back to 300
where full-resolution rendering matters.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import numpy as np
import pytest

from src.models import (
    TICKS_PER_HOUR,
    CarbonTrace,
    SimulationConfig,
    SimulationSummary,
    TaskResult,
)
from src.metrics import EvaluationReport, PolicyComparison


@pytest.fixture(autouse=True)
def _fast_dpi() -> None:
    """Drop matplotlib DPI to 72 for unit tests and restore after.

    Visualisation unit tests render to PNG; at the production 300 DPI each
    test can take noticeable wall-clock time. 72 DPI shrinks file size and
    render time by ~17× while preserving the structural assertions (axis
    count, marker count, file validity) that unit tests actually check.
    """
    saved_figure_dpi = mpl.rcParams["figure.dpi"]
    saved_savefig_dpi = mpl.rcParams["savefig.dpi"]
    mpl.rcParams["figure.dpi"] = 72
    mpl.rcParams["savefig.dpi"] = 72
    yield
    mpl.rcParams["figure.dpi"] = saved_figure_dpi
    mpl.rcParams["savefig.dpi"] = saved_savefig_dpi


@pytest.fixture
def small_carbon_trace() -> CarbonTrace:
    """A 24-hour synthetic carbon trace at the canonical tick resolution.

    Uses a smooth sinusoid on [150, 250] gCO2/kWh converted to kgCO2/kWh.
    Source samples are spaced at 5 minutes (288 samples over 24 hours);
    tick_intensities spans 24 * 720 = 17280 ticks.
    """
    hours = 24
    samples = hours * 12
    t = np.linspace(0, 2 * np.pi, samples, endpoint=False)
    g_per_kwh = 200 + 50 * np.sin(t)
    source_intensities = g_per_kwh / 1000.0
    ticks_per_sample = TICKS_PER_HOUR // 12
    tick_intensities = np.repeat(source_intensities, ticks_per_sample) / ticks_per_sample
    return CarbonTrace(
        name="synthetic-24h",
        source_intensities=source_intensities,
        tick_intensities=tick_intensities,
        start_index=0,
        ticks_per_hour=TICKS_PER_HOUR,
    )


@pytest.fixture
def small_task_results() -> list[TaskResult]:
    """Ten deterministic TaskResults spanning the 24-hour trace."""
    results: list[TaskResult] = []
    for i in range(10):
        arrival = i * TICKS_PER_HOUR
        duration = TICKS_PER_HOUR // 2
        scheduled = arrival + (i % 3) * 60
        finish = scheduled + duration
        queue = "short" if duration < 1440 else "long"
        results.append(
            TaskResult(
                task_id=i,
                arrival_tick=arrival,
                scheduled_tick=scheduled,
                actual_start_tick=scheduled,
                finish_tick=finish,
                duration_ticks=duration,
                cpus=4 if i % 2 == 0 else 8,
                carbon_cost=0.5 + 0.1 * i,
                money_cost=0.2 + 0.05 * i,
                delay_ticks=scheduled - arrival,
                policy_name="baseline",
                decision_reason="immediate",
                queue_class=queue,
            )
        )
    return results


def _make_summary(name: str, total_carbon: float, mean_delay: float) -> SimulationSummary:
    config = SimulationConfig(
        carbon_trace_path=Path("synthetic.csv"),
        task_trace_path=Path("tasks.csv"),
        carbon_start_hour=0,
        carbon_window_hours=24,
        waiting_times=(TICKS_PER_HOUR * 6,),
        policy_name=name,
        reserved_instances=10,
        allow_spot=False,
        output_dir=Path("/tmp"),
        verbose=False,
        random_seed=0,
        tick_seconds=5,
    )
    return SimulationSummary(
        total_carbon=total_carbon,
        total_cost=total_carbon * 0.5,
        tasks_executed=10,
        tasks_filtered=0,
        simulation_start_tick=0,
        simulation_end_tick=10 * TICKS_PER_HOUR,
        mean_delay_ticks=mean_delay,
        max_delay_ticks=int(mean_delay * 2),
        policy_name=name,
        config=config,
    )


@pytest.fixture
def many_task_results() -> list[TaskResult]:
    """Sixty deterministic TaskResults spanning a week for Gantt tests.

    Sized above max_tasks=50 so truncation-banner assertions have a clear
    signal. Alternates short and long queue classes so colour-by-queue
    assertions have both categories present.
    """
    results: list[TaskResult] = []
    for i in range(60):
        arrival = i * 120
        duration = 1000 if i % 2 == 0 else 2000
        scheduled = arrival + 30 * (i % 4)
        finish = scheduled + duration
        queue = "short" if duration < 1440 else "long"
        results.append(
            TaskResult(
                task_id=i,
                arrival_tick=arrival,
                scheduled_tick=scheduled,
                actual_start_tick=scheduled,
                finish_tick=finish,
                duration_ticks=duration,
                cpus=4,
                carbon_cost=0.1 * i,
                money_cost=0.05 * i,
                delay_ticks=scheduled - arrival,
                policy_name="lowest",
                decision_reason="deferred",
                queue_class=queue,
            )
        )
    return results


@pytest.fixture
def small_policy_comparison(small_task_results: list[TaskResult]) -> PolicyComparison:
    """A three-policy PolicyComparison for chart unit tests.

    Carbon and delay values are chosen so that Baseline > Lowest > Window on
    carbon and Baseline < Lowest < Window on delay, leaving all three on
    the Pareto frontier — matching the canonical RICC-1-week triple shape.
    """
    reports = [
        EvaluationReport.from_run(
            _make_summary("baseline", total_carbon=100.0, mean_delay=0.0),
            small_task_results,
        ),
        EvaluationReport.from_run(
            _make_summary("lowest", total_carbon=85.0, mean_delay=6000.0),
            small_task_results,
        ),
        EvaluationReport.from_run(
            _make_summary("window", total_carbon=70.0, mean_delay=7000.0),
            small_task_results,
        ),
    ]
    return PolicyComparison(reports=reports, baseline_policy_name="baseline")
