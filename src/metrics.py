"""Evaluation and cross-policy comparison logic.

Computes derived metrics from simulation results, compares results
against baseline runs (percentage savings, cost differences, delay
statistics), compares across multiple policies, detects Pareto-optimal
policies, and generates summary tables and statistical comparisons.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from src.models import SimulationSummary, TaskResult

# Resource-class bucket thresholds. These mirror workload._classify_resource;
# kept local here because TaskResult persists cpus but not resource_class, and
# a cross-module import of a private helper would couple metrics.py to
# workload.py's internal surface. Keep the two definitions in sync.
_RESOURCE_SMALL_MAX: int = 4
_RESOURCE_MEDIUM_MAX: int = 16


def _resource_class(cpus: int) -> str:
    """Classify a task's CPU count into small / medium / large buckets."""
    if cpus <= _RESOURCE_SMALL_MAX:
        return "small"
    if cpus <= _RESOURCE_MEDIUM_MAX:
        return "medium"
    return "large"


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

        Populates delay percentiles and all three categorical breakdowns
        (queue class, decision reason, resource class) from the per-task
        records.

        Args:
            summary: The aggregate SimulationSummary from the run.
            task_results: The per-task TaskResult records from the run.

        Returns:
            A fully populated EvaluationReport. Delay quantiles use
            numpy.percentile's default linear-interpolation method.
            Categorical breakdowns use collections.Counter keyed by the
            relevant TaskResult field; resource class is re-derived from
            TaskResult.cpus via _resource_class().
        """
        delays = np.array([tr.delay_ticks for tr in task_results])
        return cls(
            summary=summary,
            delay_p50=float(np.percentile(delays, 50)),
            delay_p95=float(np.percentile(delays, 95)),
            delay_p99=float(np.percentile(delays, 99)),
            per_queue_class=dict(Counter(tr.queue_class for tr in task_results)),
            per_decision_reason=dict(
                Counter(tr.decision_reason for tr in task_results)
            ),
            per_resource_class=dict(
                Counter(_resource_class(tr.cpus) for tr in task_results)
            ),
        )
