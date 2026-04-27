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

import sys

from src.carbon_data import load_carbon_trace
from src.config import parse_args, parse_config
from src.metrics import EvaluationReport, PolicyComparison
from src.models import (
    DEFAULT_THRESHOLD_KGCO2_PER_KWH_HOURLY,
    CarbonTrace,
    SimulationConfig,
    SimulationSummary,
    TaskResult,
)
from src.output import write_comparison_csv, write_details, write_summary
from src.policy import POLICY_REGISTRY, validate_threshold_against_trace
from src.simulator import run_simulation
from src.visualisation import VisualisationEngine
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
        carbon_start_hour=0,
        carbon_window_hours=720,
        waiting_times=(720,),
        policy_name=str(row["policy_name"]),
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
    """Re-construct the TaskResult list from a persisted details.csv or details.csv.gz."""
    if not path.exists():
        gz_candidate = path.parent / (path.name + ".gz")
        if gz_candidate.exists():
            path = gz_candidate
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


def _emit_single_run_charts(
    config: SimulationConfig,
    carbon_trace: CarbonTrace,
    task_results: list[TaskResult],
) -> None:
    """Write charts 1, 2, 3 to ``<output_dir>/charts/`` for a single run.

    Chart 5 (savings waterfall) requires a baseline to compare against
    and is emitted only in ``--compare`` mode.
    """
    charts_dir = config.output_dir / "charts"
    engine = VisualisationEngine(charts_dir)
    engine.plot_carbon_timeline(
        carbon_trace, f"Carbon intensity — {config.policy_name}"
    )
    engine.plot_task_trace(task_results, title=f"Tasks — {config.policy_name}")
    engine.plot_decision_overlay(
        carbon_trace, task_results, title=f"Decisions — {config.policy_name}"
    )


def _emit_compare_charts(
    comparison: PolicyComparison,
    per_policy: dict[str, tuple[Path, CarbonTrace, list[TaskResult]]],
    output_dir: Path,
) -> None:
    """Write cross-policy charts 4, 6, and per-run charts 1, 2, 3, 5.

    Charts 4 and 6 land in ``<output_dir>/charts/``. Per-run charts go
    into each source experiment directory's ``charts/`` subfolder so
    they stay attached to the run they describe. Chart 5 is emitted
    once per run directory and draws one line per non-baseline policy
    against that run's task ordering treated as the baseline reference;
    for the actual baseline run this is equivalent to the canonical
    savings figure, and for other runs it shows the shape rebased on
    that run's arrivals.
    """
    cross_engine = VisualisationEngine(output_dir / "charts")
    cross_engine.plot_policy_comparison(comparison)
    cross_engine.plot_carbon_vs_delay(comparison)

    baseline_name = comparison.baseline_policy_name
    _, _, baseline_results = per_policy[baseline_name]
    non_baseline_results = {
        name: data[2] for name, data in per_policy.items() if name != baseline_name
    }
    if non_baseline_results:
        cross_engine.plot_savings_waterfall(baseline_results, non_baseline_results)

    for policy_name, (run_dir, trace, results) in per_policy.items():
        engine = VisualisationEngine(run_dir / "charts")
        engine.plot_carbon_timeline(trace, f"Carbon intensity — {policy_name}")
        engine.plot_task_trace(results, title=f"Tasks — {policy_name}")
        engine.plot_decision_overlay(trace, results, title=f"Decisions — {policy_name}")


def _run_compare(
    compare_dirs: list[Path],
    baseline_override: str | None,
    output_dir: Path,
    skip_charts: bool,
) -> None:
    """Load experiment directories and produce a cross-policy comparison."""
    per_policy: dict[str, tuple[Path, CarbonTrace, list[TaskResult]]] = {}
    reports: list[EvaluationReport] = []
    for run_dir in compare_dirs:
        summary, trace = _load_summary(run_dir / "summary.csv")
        task_results = _load_task_results(run_dir / "details.csv")
        reports.append(EvaluationReport.from_run(summary, task_results))
        per_policy[summary.policy_name] = (run_dir, trace, task_results)

    baseline_name = baseline_override or reports[0].summary.policy_name
    comparison = PolicyComparison(reports=reports, baseline_policy_name=baseline_name)
    write_comparison_csv(comparison, output_dir)
    print(comparison.format_ranking_terminal())

    if not skip_charts:
        _emit_compare_charts(comparison, per_policy, output_dir)


def _render_task_explanation(result: TaskResult) -> str:
    """Format a per-task decision explanation block for stdout.

    Presents the scheduling outcome for a single task in a stable
    human-readable layout. The returned string ends with a trailing newline
    so callers can print it with a plain ``print(..., end="")`` without
    double-spacing.

    Args:
        result: The TaskResult whose decision is being explained.

    Returns:
        A multi-line formatted string.
    """
    alt = result.best_alternative_carbon
    alt_line = (
        f"  best alternative:   {alt:.4f} kgCO2"
        if alt is not None
        else "  best alternative:   (none — only one candidate fit)"
    )
    lines = [
        f"Decision explanation for task {result.task_id}",
        f"  policy:             {result.policy_name}",
        f"  arrival tick:       {result.arrival_tick}",
        f"  scheduled tick:     {result.scheduled_tick}",
        f"  actual start tick:  {result.actual_start_tick}",
        f"  delay ticks:        {result.delay_ticks}",
        f"  carbon cost:        {result.carbon_cost:.4f} kgCO2",
        f"  candidates:         {result.candidates_evaluated}",
        alt_line,
        f"  reason:             {result.decision_reason}",
        "",
    ]
    return "\n".join(lines)


def _explain_task_or_exit(results: list[TaskResult], task_id: int) -> TaskResult:
    """Return the TaskResult matching ``task_id`` or exit with a clear error.

    Prints the formatted explanation to stdout as a side effect on success.
    Called from main() when --explain-task is set.

    Args:
        results: All TaskResult objects produced by the simulation run.
        task_id: The id requested via --explain-task.

    Returns:
        The matching TaskResult.

    Raises:
        SystemExit: With code 2 if no result has the requested task_id.
    """
    import sys

    for r in results:
        if r.task_id == task_id:
            print(_render_task_explanation(r), end="")
            return r
    available = sorted({r.task_id for r in results})
    hint = (
        f" (available range: {min(available)}..{max(available)})" if available else ""
    )
    print(
        f"error: --explain-task id {task_id} not found in simulation " f"results{hint}",
        file=sys.stderr,
    )
    sys.exit(2)


def _emit_explainability_chart(
    config: SimulationConfig,
    tasks: list,
    carbon_trace: CarbonTrace,
    policy: object,
    result: TaskResult,
) -> None:
    """Emit chart 7 for the task resolved by --explain-task.

    For Baseline the chart degenerates to a single bar at offset 0 (the
    only candidate). For Lowest/Window the candidates come from
    ``policy.scan_candidates(task, task.arrival_tick, carbon_trace)``.

    Args:
        config: Simulation config (supplies output_dir).
        tasks: Original Task objects from load_tasks().
        carbon_trace: Trace used for the run.
        policy: The instantiated SchedulingPolicy.
        result: The TaskResult chosen by _explain_task_or_exit.
    """
    task = next(t for t in tasks if t.task_id == result.task_id)
    if hasattr(policy, "scan_candidates"):
        candidates = policy.scan_candidates(task, task.arrival_tick, carbon_trace)
    else:
        candidates = [(0, result.carbon_cost)]

    engine = VisualisationEngine(config.output_dir / "charts")
    engine.plot_decision_explainability(result, candidates)


def _run_single_config(
    config: SimulationConfig,
    skip_charts: bool,
) -> tuple[SimulationSummary, list[TaskResult]]:
    """Execute one simulation run and write its CSV and chart outputs.

    Reusable by both the CLI single-run path and the experiment batch runner
    (increment #7). When ``config.explain_task_id`` is set, the per-task
    decision explanation is printed to stdout and chart 7 is emitted (unless
    ``skip_charts`` is True).

    Args:
        config: A fully-validated SimulationConfig for this run.
        skip_charts: When True, suppress all chart emission for this run.

    Returns:
        A ``(SimulationSummary, list[TaskResult])`` pair from run_simulation.

    Raises:
        ValueError: If ``config.policy_name`` is not in POLICY_REGISTRY.
        SystemExit: If ``explain_task_id`` is set but no matching task found.
    """
    if config.policy_name not in POLICY_REGISTRY:
        raise ValueError(
            f"Unknown policy: {config.policy_name!r}. "
            f"Available policies: {sorted(POLICY_REGISTRY)}"
        )

    carbon_trace = load_carbon_trace(config)

    if config.policy_name == "threshold":
        for warning in validate_threshold_against_trace(
            DEFAULT_THRESHOLD_KGCO2_PER_KWH_HOURLY,
            carbon_trace,
            policy_name=config.policy_name,
        ):
            print(f"warning: {warning}", file=sys.stderr)

    tasks = load_tasks(config, mix=config.instance_mix, seed=config.random_seed)
    policy = POLICY_REGISTRY[config.policy_name]()

    summary, results = run_simulation(config, carbon_trace, tasks, policy)

    write_summary(summary, config.output_dir)
    write_details(results, config.output_dir)

    if config.explain_task_id is not None:
        explained = _explain_task_or_exit(results, config.explain_task_id)
        if not skip_charts:
            _emit_explainability_chart(config, tasks, carbon_trace, policy, explained)

    if not skip_charts:
        _emit_single_run_charts(config, carbon_trace, results)

    return summary, results


def _print_run_banner(config: SimulationConfig) -> None:
    """Print the pre-run configuration banner for the CLI single-run path."""
    print(f"Carbon trace:    {config.carbon_trace_path}")
    print(f"Task trace:      {config.task_trace_path}")
    print(f"Policy:          {config.policy_name}")
    print(
        f"Carbon window:   start_hour={config.carbon_start_hour}, "
        f"window_hours={config.carbon_window_hours}"
    )
    waiting_hours = tuple(
        round(t * config.tick_seconds / 3600, 2) for t in config.waiting_times
    )
    print(f"Waiting times:   {waiting_hours} hours ({config.waiting_times} ticks)")
    print(f"Output dir:      {config.output_dir}")
    print("Running simulation...")


def _print_run_summary(
    config: SimulationConfig,
    summary: SimulationSummary,
    skip_charts: bool,
) -> None:
    """Print the post-run results banner for the CLI single-run path."""
    delay_hours = summary.mean_delay_ticks * config.tick_seconds / 3600
    max_delay_hours = summary.max_delay_ticks * config.tick_seconds / 3600
    print()
    print(f"Results — policy: {summary.policy_name}")
    print(f"  tasks executed:  {summary.tasks_executed}")
    print(f"  tasks filtered:  {summary.tasks_filtered}")
    print(f"  total carbon:    {summary.total_carbon:.4f} kgCO2")
    print(f"  total cost:      £{summary.total_cost:.4f}")
    print(
        f"  mean delay:      {summary.mean_delay_ticks:.1f} ticks "
        f"({delay_hours:.2f} h)"
    )
    print(
        f"  max delay:       {summary.max_delay_ticks} ticks "
        f"({max_delay_hours:.2f} h)"
    )
    print()
    print(f"Outputs written to {config.output_dir}/:")
    print("  summary.csv      — one-row aggregate metrics (run-level KPIs)")
    print("  details.csv      — per-task scheduling decisions and costs")
    if not skip_charts:
        print("  charts/          — carbon timeline, task trace, decision overlay")


def main(argv: list[str] | None = None) -> None:
    """Run a single simulation or a cross-policy comparison.

    Dispatches on ``--compare``: if present, loads the listed experiment
    directories and produces comparison.csv + a ranking table. Otherwise
    delegates to ``_run_single_config`` for a single simulation run.

    Args:
        argv: CLI argument list. Defaults to sys.argv[1:] when None.
    """
    args = parse_args(argv)

    if args.compare_dirs is not None:
        _run_compare(
            args.compare_dirs,
            args.baseline_override,
            args.output_dir,
            args.skip_charts,
        )
        return

    config = parse_config(argv)
    _print_run_banner(config)
    summary, _ = _run_single_config(config, skip_charts=args.skip_charts)
    _print_run_summary(config, summary, skip_charts=args.skip_charts)


if __name__ == "__main__":
    main()
