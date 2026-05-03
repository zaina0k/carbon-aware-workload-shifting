"""CSV output writing for simulation results.

Writes simulation results to CSV files with consistent schemas:
summary CSV (one row per run with aggregate metrics) and details
CSV (one row per task with full execution metadata). Organises
output directories by experiment and run.
"""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path

from src.metrics import PolicyComparison
from src.models import SimulationSummary, TaskResult

_HASH_CHUNK_BYTES: int = 65536


def _sha256_file(path: Path) -> str:
    """Return the hex-encoded SHA-256 digest of a file's contents."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(_HASH_CHUNK_BYTES), b""):
            h.update(chunk)
    return h.hexdigest()


# Column order for details.csv — matches TaskResult field declaration order.
# TaskResult.preempted and .completed_ticks are intentionally excluded:
# preempted is inferable from completed_ticks < duration_ticks, and the
# schema is kept stable for backward compatibility with experiment outputs
# already on disk that pre-date the spot-preemption layer.
_DETAILS_FIELDS = [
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
    "candidates_evaluated",
    "best_alternative_carbon",
    "instance_type",
    "actual_instance_type",
    "capacity_wait_ticks",
    "waited_for_capacity",
    "triggered_on_demand_provision",
]

# Column order for summary.csv — scalar fields of SimulationSummary plus
# carbon-trace provenance (added at CP7 increment 1 so that charts requiring
# the original trace can be rendered from a persisted run).
_SUMMARY_FIELDS = [
    "policy_name",
    "tasks_executed",
    "tasks_filtered",
    "total_carbon",
    "total_cost",
    "cost_reserved",
    "cost_on_demand",
    "cost_spot",
    "simulation_start_tick",
    "simulation_end_tick",
    "mean_delay_ticks",
    "max_delay_ticks",
    "preemption_rate_per_hour",
    "carbon_trace_path",
    "carbon_trace_hash",
    "mix_name",
    "carbon_start_hour",
    "task_trace_path",
    "on_demand_provisions",
    "on_demand_decommissions",
    "on_demand_peak_instances",
    "tasks_forced_to_on_demand",
    "tasks_queued_for_capacity",
    "capacity_wait_ticks_mean",
]

# Column order for comparison.csv — one row per policy in a PolicyComparison.
_COMPARISON_FIELDS = [
    "policy_name",
    "total_carbon",
    "pct_vs_baseline",
    "mean_delay_ticks",
    "delay_p95",
    "carbon_rank",
    "on_pareto_frontier",
]


def write_summary(summary: SimulationSummary, output_dir: Path) -> Path:
    """Write aggregate simulation statistics to summary.csv.

    Creates output_dir (and any missing parents) if it does not exist.

    Args:
        summary: Simulation summary produced by AccountingEngine.finalise().
        output_dir: Directory in which to write summary.csv.

    Returns:
        Path to the written file.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "summary.csv"
    trace_path = summary.config.carbon_trace_path
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=_SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerow(
            {
                "policy_name": summary.policy_name,
                "tasks_executed": summary.tasks_executed,
                "tasks_filtered": summary.tasks_filtered,
                "total_carbon": summary.total_carbon,
                "total_cost": summary.total_cost,
                "cost_reserved": summary.cost_reserved,
                "cost_on_demand": summary.cost_on_demand,
                "cost_spot": summary.cost_spot,
                "simulation_start_tick": summary.simulation_start_tick,
                "simulation_end_tick": summary.simulation_end_tick,
                "mean_delay_ticks": summary.mean_delay_ticks,
                "max_delay_ticks": summary.max_delay_ticks,
                "preemption_rate_per_hour": summary.config.preemption_rate_per_hour,
                "carbon_trace_path": str(trace_path),
                "carbon_trace_hash": _sha256_file(trace_path),
                "mix_name": (
                    summary.config.instance_mix.name
                    if summary.config.instance_mix is not None
                    else "reserved"
                ),
                "carbon_start_hour": summary.config.carbon_start_hour,
                "task_trace_path": str(summary.config.task_trace_path),
                "on_demand_provisions": summary.on_demand_provisions,
                "on_demand_decommissions": summary.on_demand_decommissions,
                "on_demand_peak_instances": summary.on_demand_peak_instances,
                "tasks_forced_to_on_demand": summary.tasks_forced_to_on_demand,
                "tasks_queued_for_capacity": summary.tasks_queued_for_capacity,
                "capacity_wait_ticks_mean": summary.capacity_wait_ticks_mean,
            }
        )
    return path


def write_details(results: list[TaskResult], output_dir: Path) -> Path:
    """Write per-task execution records to details.csv.

    Creates output_dir (and any missing parents) if it does not exist.
    Writes a header row even when results is empty.

    Args:
        results: Per-task records produced by AccountingEngine.
        output_dir: Directory in which to write details.csv.

    Returns:
        Path to the written file.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "details.csv"
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=_DETAILS_FIELDS)
        writer.writeheader()
        for r in results:
            writer.writerow(
                {
                    "task_id": r.task_id,
                    "arrival_tick": r.arrival_tick,
                    "scheduled_tick": r.scheduled_tick,
                    "actual_start_tick": r.actual_start_tick,
                    "finish_tick": r.finish_tick,
                    "duration_ticks": r.duration_ticks,
                    "cpus": r.cpus,
                    "carbon_cost": r.carbon_cost,
                    "money_cost": r.money_cost,
                    "delay_ticks": r.delay_ticks,
                    "policy_name": r.policy_name,
                    "decision_reason": r.decision_reason,
                    "queue_class": r.queue_class,
                    "candidates_evaluated": r.candidates_evaluated,
                    "best_alternative_carbon": (
                        ""
                        if r.best_alternative_carbon is None
                        else r.best_alternative_carbon
                    ),
                    "instance_type": r.instance_type.value,
                    "actual_instance_type": r.actual_instance_type.value,
                    "capacity_wait_ticks": r.capacity_wait_ticks,
                    "waited_for_capacity": str(r.waited_for_capacity),
                    "triggered_on_demand_provision": str(
                        r.triggered_on_demand_provision
                    ),
                }
            )
    return path


def write_comparison_csv(comparison: PolicyComparison, output_dir: Path) -> Path:
    """Write a cross-policy comparison to comparison.csv.

    Creates output_dir (and any missing parents) if it does not exist.
    Row order matches the insertion order of comparison.reports;
    carbon_rank is a 1-indexed column computed from
    PolicyComparison.ranking_by_carbon().

    Args:
        comparison: The PolicyComparison to serialise.
        output_dir: Directory in which to write comparison.csv.

    Returns:
        Path to the written file.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "comparison.csv"
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=_COMPARISON_FIELDS)
        writer.writeheader()
        for row in comparison.to_rows():
            writer.writerow(row)
    return path
