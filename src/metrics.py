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


@dataclass(frozen=True)
class PolicyComparison:
    """Cross-policy comparison over a set of EvaluationReports.

    Holds a list of per-policy EvaluationReports plus the name of the
    policy designated as the baseline, and exposes lookup methods that
    compute per-policy deltas against that baseline.

    Sign convention (``pct_vs_baseline``):
        ``pct = (policy.total_carbon - baseline.total_carbon)
                / baseline.total_carbon * 100``
        meaning reductions are **negative** (e.g. lowest = -8.4%) and
        regressions are positive. This matches the sign convention used
        in the git-history commit bodies for the 5-minute reference
        regenerations (CP6 increments #5-#7).

    Attributes:
        reports: One EvaluationReport per policy under comparison.
        baseline_policy_name: The ``summary.policy_name`` of the report
            that all deltas are measured against.
    """

    reports: list[EvaluationReport]
    baseline_policy_name: str

    def _find(self, policy_name: str) -> EvaluationReport:
        """Return the EvaluationReport for ``policy_name`` or raise."""
        for report in self.reports:
            if report.summary.policy_name == policy_name:
                return report
        raise ValueError(
            f"policy_name {policy_name!r} not found in comparison; "
            f"available: {[r.summary.policy_name for r in self.reports]}"
        )

    def carbon_delta_vs_baseline(
        self, policy_name: str
    ) -> tuple[float, float]:
        """Return the (absolute, percentage) carbon delta for a policy.

        Args:
            policy_name: The name of the policy whose delta is requested.
                If it equals ``baseline_policy_name``, returns (0.0, 0.0).

        Returns:
            A ``(abs_kg, pct)`` tuple where ``abs_kg`` is
            ``policy.total_carbon - baseline.total_carbon`` and ``pct``
            is that difference normalised by ``baseline.total_carbon``
            and scaled to percent. Reductions are negative.

        Raises:
            ValueError: If ``policy_name`` or ``baseline_policy_name`` is
                not present in ``reports``.
        """
        baseline = self._find(self.baseline_policy_name)
        policy = self._find(policy_name)
        abs_kg = policy.summary.total_carbon - baseline.summary.total_carbon
        pct = abs_kg / baseline.summary.total_carbon * 100
        return abs_kg, pct

    def delay_delta_vs_baseline(
        self, policy_name: str
    ) -> tuple[float, float]:
        """Return the (absolute, percentage) delay delta for a policy.

        Uses ``summary.mean_delay_ticks``. Same sign convention as
        ``carbon_delta_vs_baseline``: ``pct`` is positive when the policy
        incurs more delay than the baseline.

        The Baseline policy has ``mean_delay_ticks == 0`` by construction
        (it never defers a task), so the denominator is zero whenever the
        reference is the Baseline policy — which is the normal case. When
        ``abs_ticks`` is non-zero and the baseline delay is zero, ``pct``
        is returned as ``+inf`` or ``-inf`` rather than raising: percent
        change relative to zero is mathematically undefined, and
        propagating a sentinel lets downstream formatters render it as
        "n/a" or similar while the absolute-tick figure stays usable. If
        both ``abs_ticks`` and the baseline delay are zero, ``pct`` is
        0.0 (policy equals baseline).

        Args:
            policy_name: The name of the policy whose delay delta is
                requested. If it equals ``baseline_policy_name``, returns
                (0.0, 0.0).

        Returns:
            A ``(abs_ticks, pct)`` tuple.

        Raises:
            ValueError: If ``policy_name`` or ``baseline_policy_name`` is
                not present in ``reports``.
        """
        baseline = self._find(self.baseline_policy_name)
        policy = self._find(policy_name)
        abs_ticks = policy.summary.mean_delay_ticks - baseline.summary.mean_delay_ticks
        if abs_ticks == 0.0:
            return 0.0, 0.0
        if baseline.summary.mean_delay_ticks == 0.0:
            return abs_ticks, float("inf") if abs_ticks > 0 else float("-inf")
        pct = abs_ticks / baseline.summary.mean_delay_ticks * 100
        return abs_ticks, pct

    def ranking_by_carbon(self) -> list[str]:
        """Return policy names sorted ascending by total_carbon.

        Ties are broken by insertion order (Python's ``sorted`` is stable),
        meaning the report that appears earlier in ``reports`` wins.

        Returns:
            A list of ``summary.policy_name`` values, lowest-carbon first.
        """
        ordered = sorted(self.reports, key=lambda r: r.summary.total_carbon)
        return [r.summary.policy_name for r in ordered]

    def pareto_frontier(self) -> list[str]:
        """Return names of policies not dominated on (carbon, delay).

        Uses strict Pareto dominance on (total_carbon, mean_delay_ticks),
        both minimised: policy A dominates policy B iff A is no worse
        than B on both axes AND strictly better on at least one. A policy
        is on the frontier iff no other policy dominates it. Policies
        with identical (carbon, delay) therefore both remain on the
        frontier, as neither strictly dominates the other.

        The returned ordering is the insertion order of the reports list,
        making output deterministic across runs for the same input.

        Returns:
            A list of ``summary.policy_name`` values on the frontier.
        """
        frontier: list[str] = []
        for candidate in self.reports:
            c_carbon = candidate.summary.total_carbon
            c_delay = candidate.summary.mean_delay_ticks
            dominated = False
            for other in self.reports:
                if other is candidate:
                    continue
                o_carbon = other.summary.total_carbon
                o_delay = other.summary.mean_delay_ticks
                if (
                    o_carbon <= c_carbon
                    and o_delay <= c_delay
                    and (o_carbon < c_carbon or o_delay < c_delay)
                ):
                    dominated = True
                    break
            if not dominated:
                frontier.append(candidate.summary.policy_name)
        return frontier

    def to_rows(self) -> list[dict[str, object]]:
        """Return per-policy rows suitable for comparison.csv.

        One dict per report in the comparison, emitted in the insertion
        order of ``reports``. Each row carries the columns consumed by
        ``src.output.write_comparison_csv``: ``policy_name``,
        ``total_carbon``, ``pct_vs_baseline``, ``mean_delay_ticks``,
        ``delay_p95``, ``carbon_rank`` (1-indexed), and
        ``on_pareto_frontier`` (bool).

        Returns:
            A list of row dictionaries in insertion order.
        """
        rank_by_name = {
            name: idx + 1 for idx, name in enumerate(self.ranking_by_carbon())
        }
        frontier = set(self.pareto_frontier())
        rows: list[dict[str, object]] = []
        for report in self.reports:
            name = report.summary.policy_name
            _, pct = self.carbon_delta_vs_baseline(name)
            rows.append(
                {
                    "policy_name": name,
                    "total_carbon": report.summary.total_carbon,
                    "pct_vs_baseline": pct,
                    "mean_delay_ticks": report.summary.mean_delay_ticks,
                    "delay_p95": report.delay_p95,
                    "carbon_rank": rank_by_name[name],
                    "on_pareto_frontier": name in frontier,
                }
            )
        return rows

    def format_ranking_terminal(self) -> str:
        """Return a compact, aligned table suitable for terminal display.

        Rows are ordered by carbon rank (lowest total_carbon first) so that
        the best-performing policy appears at the top of the table.
        Columns: ``policy``, ``total_carbon``, ``pct_vs_baseline``,
        ``on_frontier``. The policy and on_frontier columns are left-
        aligned; the two numeric columns are right-aligned. Column widths
        are computed from the maximum of header width and data width in
        that column, and adjacent columns are separated by two spaces.

        Returns:
            A single newline-joined string. One header line followed by
            one line per policy.
        """
        rank_order = self.ranking_by_carbon()
        frontier = set(self.pareto_frontier())
        headers = ["policy", "total_carbon", "pct_vs_baseline", "on_frontier"]
        data_rows: list[list[str]] = []
        for name in rank_order:
            report = self._find(name)
            _, pct = self.carbon_delta_vs_baseline(name)
            data_rows.append(
                [
                    name,
                    f"{report.summary.total_carbon:.3f}",
                    f"{pct:+.2f}%",
                    "yes" if name in frontier else "no",
                ]
            )
        widths = [
            max(len(headers[i]), *(len(row[i]) for row in data_rows))
            for i in range(len(headers))
        ]

        def _fmt(cells: list[str]) -> str:
            return "  ".join(
                cell.ljust(widths[i]) if i in (0, 3) else cell.rjust(widths[i])
                for i, cell in enumerate(cells)
            )

        return "\n".join([_fmt(headers), *(_fmt(row) for row in data_rows)])
