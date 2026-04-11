"""CLI entry point for the carbon-aware workload scheduling simulator.

Dispatches between two modes:

- **Simulation mode** (default): parses configuration, loads carbon and
  task data, runs the scheduling policy, writes per-run results.
- **Comparison mode** (``--compare``): loads two or more existing
  experiment output directories, builds a cross-policy PolicyComparison,
  writes comparison.csv, and prints the ranking table to stdout.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.carbon_data import load_carbon_trace
from src.config import parse_args, parse_config
from src.metrics import EvaluationReport, PolicyComparison
from src.models import CarbonTrace, SimulationConfig, SimulationSummary, TaskResult
from src.output import write_comparison_csv, write_details, write_summary
from src.policy import POLICY_REGISTRY
from src.simulator import run_simulation
from src.workload import load_tasks


def _load_summary(path: Path) -> tuple[SimulationSummary, CarbonTrace]:
    """Re-construct a SimulationSummary and its CarbonTrace from a persisted run.

    Reads summary.csv and uses the persisted ``carbon_trace_path`` field
    (CP7 schema extension) to reload the original carbon trace via
    ``load_carbon_trace``. The returned SimulationConfig carries the real
    carbon_trace_path — the CP6 defaults-only stub is retired.
    """
    df = pd.read_csv(path)
    row = df.iloc[0]
    trace_path = Path(str(row["carbon_trace_path"]))
    config = SimulationConfig(
        carbon_trace_path=trace_path,
        task_trace_path=Path("unknown"),
        carbon_start_index=0,
        carbon_window_hours=720,
        waiting_times=(720,),
        policy_name=str(row["policy_name"]),
        reserved_instances=0,
        allow_spot=False,
        output_dir=path.parent,
        verbose=False,
        random_seed=0,
        tick_seconds=5,
    )
    summary = SimulationSummary(
        total_carbon=float(row["total_carbon"]),
        total_cost=float(row["total_cost"]),
        tasks_executed=int(row["tasks_executed"]),
        tasks_filtered=int(row["tasks_filtered"]),
        simulation_start_tick=int(row["simulation_start_tick"]),
        simulation_end_tick=int(row["simulation_end_tick"]),
        mean_delay_ticks=float(row["mean_delay_ticks"]),
        max_delay_ticks=int(row["max_delay_ticks"]),
        policy_name=str(row["policy_name"]),
        config=config,
    )
    trace = load_carbon_trace(config)
    return summary, trace


def _load_task_results(path: Path) -> list[TaskResult]:
    """Re-construct the TaskResult list from a persisted details.csv."""
    df = pd.read_csv(path)
    return [
        TaskResult(
            task_id=int(r["task_id"]),
            arrival_tick=int(r["arrival_tick"]),
            scheduled_tick=int(r["scheduled_tick"]),
            actual_start_tick=int(r["actual_start_tick"]),
            finish_tick=int(r["finish_tick"]),
            duration_ticks=int(r["duration_ticks"]),
            cpus=int(r["cpus"]),
            carbon_cost=float(r["carbon_cost"]),
            money_cost=float(r["money_cost"]),
            delay_ticks=int(r["delay_ticks"]),
            policy_name=str(r["policy_name"]),
            decision_reason=str(r["decision_reason"]),
            queue_class=str(r["queue_class"]),
        )
        for _, r in df.iterrows()
    ]


def _load_evaluation_report(
    experiment_dir: Path,
) -> tuple[EvaluationReport, CarbonTrace]:
    """Load an experiment directory into an EvaluationReport and CarbonTrace."""
    summary, trace = _load_summary(experiment_dir / "summary.csv")
    task_results = _load_task_results(experiment_dir / "details.csv")
    return EvaluationReport.from_run(summary, task_results), trace


def _run_compare(
    compare_dirs: list[Path],
    baseline_override: str | None,
    output_dir: Path,
) -> None:
    """Load experiment directories and produce a cross-policy comparison."""
    loaded = [_load_evaluation_report(d) for d in compare_dirs]
    reports = [report for report, _ in loaded]
    baseline_name = baseline_override or reports[0].summary.policy_name
    comparison = PolicyComparison(
        reports=reports, baseline_policy_name=baseline_name
    )
    write_comparison_csv(comparison, output_dir)
    print(comparison.format_ranking_terminal())


def main(argv: list[str] | None = None) -> None:
    """Run a single simulation or a cross-policy comparison.

    Dispatches on ``--compare``: if present, loads the listed experiment
    directories and produces comparison.csv + a ranking table. Otherwise
    runs a single simulation and writes summary/details CSVs.

    Args:
        argv: CLI argument list. Defaults to sys.argv[1:] when None.

    Raises:
        ValueError: If config.policy_name is not in POLICY_REGISTRY
            (simulation mode only).
    """
    args = parse_args(argv)

    if args.compare_dirs is not None:
        _run_compare(args.compare_dirs, args.baseline_override, args.output_dir)
        return

    config = parse_config(argv)

    if config.policy_name not in POLICY_REGISTRY:
        raise ValueError(
            f"Unknown policy: {config.policy_name!r}. "
            f"Available policies: {sorted(POLICY_REGISTRY)}"
        )

    carbon_trace = load_carbon_trace(config)
    tasks = load_tasks(config)
    policy = POLICY_REGISTRY[config.policy_name]()

    summary, results = run_simulation(config, carbon_trace, tasks, policy)

    write_summary(summary, config.output_dir)
    write_details(results, config.output_dir)


if __name__ == "__main__":
    main()
