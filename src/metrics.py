"""Evaluation and cross-policy comparison logic.

Computes derived metrics from simulation results, compares results
against baseline runs (percentage savings, cost differences, delay
statistics), compares across multiple policies, detects Pareto-optimal
policies, and generates summary tables and statistical comparisons.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from src.models import SimulationSummary, TaskResult


@dataclass(frozen=True)
class EvaluationReport:
    """Derived metrics for a single simulation run.

    Composes a completed SimulationSummary with per-task delay percentiles
    and categorical breakdowns computed from the task-level details. The
    logic that populates the derived fields lives in
    ``EvaluationReport.from_run()`` (added in a later increment); this
    dataclass defines the shape only.

    Summary-level quantities (``policy_name``, ``total_carbon``,
    ``mean_delay_ticks``, ...) are accessed via the ``summary`` attribute
    rather than being duplicated onto EvaluationReport itself.

    Attributes:
        summary: The SimulationSummary produced by the run being evaluated.
        delay_p50: 50th-percentile (median) task delay in ticks.
        delay_p95: 95th-percentile task delay in ticks.
        delay_p99: 99th-percentile task delay in ticks.
        per_queue_class: Task counts broken down by queue_class
            ("short" / "long" / "uniform"). Keys are absent when the run
            had zero tasks in that class.
        per_decision_reason: Task counts broken down by the
            ScheduleDecision.reason string recorded against each task.
        per_resource_class: Task counts broken down by resource_class
            ("small" / "medium" / "large"), derived from Task.cpus at
            report-construction time.
    """

    summary: SimulationSummary
    delay_p50: float
    delay_p95: float
    delay_p99: float
    per_queue_class: dict[str, int] = field(default_factory=dict)
    per_decision_reason: dict[str, int] = field(default_factory=dict)
    per_resource_class: dict[str, int] = field(default_factory=dict)

    @classmethod
    def from_run(
        cls,
        summary: SimulationSummary,
        task_results: list[TaskResult],
    ) -> EvaluationReport:
        """Build an EvaluationReport from a completed simulation run.

        This increment populates delay percentiles only; the categorical
        breakdowns (``per_queue_class`` / ``per_decision_reason`` /
        ``per_resource_class``) remain at their empty-dict defaults and
        are filled in by a later increment.

        Args:
            summary: The aggregate SimulationSummary from the run.
            task_results: The per-task TaskResult records from the run.

        Returns:
            An EvaluationReport whose summary is the passed SimulationSummary
            and whose delay_p50 / delay_p95 / delay_p99 fields are computed
            from ``task_results[*].delay_ticks`` via numpy.percentile using
            the default linear-interpolation method.
        """
        delays = np.array([tr.delay_ticks for tr in task_results])
        return cls(
            summary=summary,
            delay_p50=float(np.percentile(delays, 50)),
            delay_p95=float(np.percentile(delays, 95)),
            delay_p99=float(np.percentile(delays, 99)),
        )
