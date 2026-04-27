"""YAML-driven multi-run experiment orchestration.

Provides load_experiment_yaml() for parsing and validating an experiment
configuration file, and run_experiment() (added in later increments) for
executing the resulting sweep.
"""

from __future__ import annotations

import datetime
import hashlib
import sys
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version
from pathlib import Path

import yaml

from src.config import parse_waiting_times
from src.metrics import EvaluationReport, PolicyComparison
from src.models import (
    CarbonWindow,
    ExperimentConfig,
    ExperimentResults,
    InstanceMix,
    SimulationConfig,
    SimulationSummary,
    TaskResult,
    TaskWindow,
    TICKS_PER_HOUR,
)
from src.output import write_comparison_csv
from src.policy import POLICY_REGISTRY
from src.visualisation import VisualisationEngine


def load_experiment_yaml(path: Path) -> ExperimentConfig:
    """Parse and validate an experiment YAML file into an ExperimentConfig.

    All Path fields are resolved to absolute paths via Path.resolve() at
    load time so that downstream code never encounters relative paths.

    Args:
        path: Path to the experiment YAML file.

    Returns:
        A fully-validated ExperimentConfig.

    Raises:
        ValueError: If any required key is missing, a value has the wrong
            type, a list is empty, a policy name is unknown, or policy
            names are duplicated.
        FileNotFoundError: If the YAML file does not exist.
    """
    raw = yaml.safe_load(path.read_text())

    # --- top-level experiment block ---
    exp = _require_dict(raw, "experiment", context="top level")
    name = _require_str(exp, "name", context="experiment")
    description = _require_str(exp, "description", context="experiment")
    random_seed = _require_int(exp, "random_seed", context="experiment")
    output_dir = Path(_require_str(exp, "output_dir", context="experiment")).resolve()
    generate_charts = bool(exp.get("generate_charts", True))

    # --- carbon_trace ---
    if "carbon_trace" not in raw:
        raise ValueError("missing required key 'carbon_trace' at top level")
    carbon_trace_path = Path(str(raw["carbon_trace"])).resolve()

    # --- carbon_windows ---
    raw_windows = raw.get("carbon_windows")
    if not raw_windows:
        raise ValueError("'carbon_windows' must be a non-empty list")
    carbon_windows = tuple(
        _parse_carbon_window(i, w) for i, w in enumerate(raw_windows)
    )

    # --- task_traces ---
    raw_traces = raw.get("task_traces")
    if not raw_traces:
        raise ValueError("'task_traces' must be a non-empty list")
    task_traces = tuple(_parse_task_window(i, t) for i, t in enumerate(raw_traces))

    # --- policies ---
    raw_policies = raw.get("policies")
    if not raw_policies:
        raise ValueError("'policies' must be a non-empty list")
    policies = tuple(str(p) for p in raw_policies)
    _validate_policies(policies)

    # --- waiting_times ---
    raw_waiting = raw.get("waiting_times")
    if not raw_waiting:
        raise ValueError("'waiting_times' must be a non-empty list")
    waiting_times = tuple(str(w) for w in raw_waiting)

    # --- instance_mixes (optional) ---
    raw_mixes = raw.get("instance_mixes", []) or []
    instance_mixes: tuple[InstanceMix, ...] = tuple(
        _parse_instance_mix(i, m) for i, m in enumerate(raw_mixes)
    )

    # --- start_weeks (optional) ---
    raw_weeks = raw.get("start_weeks", []) or []
    start_weeks: tuple[int, ...] = tuple(int(w) for w in raw_weeks)

    # --- preemption_rates_per_hour (optional; defaults to [0.0]) ---
    raw_rates = raw.get("preemption_rates_per_hour")
    preemption_rates: tuple[float, ...] = (
        tuple(float(r) for r in raw_rates) if raw_rates is not None else (0.0,)
    )

    # --- capacity axes (optional; empty tuple = single transparent pass) ---
    raw_reserved = raw.get("reserved_cpu_capacities", []) or []
    reserved_cpu_capacities: tuple[int, ...] = tuple(int(v) for v in raw_reserved)

    raw_spot = raw.get("spot_cpu_capacities", []) or []
    spot_cpu_capacities: tuple[int, ...] = tuple(int(v) for v in raw_spot)

    raw_uptime = raw.get("on_demand_min_uptime_hours", []) or []
    on_demand_min_uptime_hours: tuple[float, ...] = tuple(float(v) for v in raw_uptime)

    return ExperimentConfig(
        name=name,
        description=description,
        random_seed=random_seed,
        carbon_trace_path=carbon_trace_path,
        carbon_windows=carbon_windows,
        task_traces=task_traces,
        policies=policies,
        waiting_times=waiting_times,
        output_dir=output_dir,
        generate_charts=generate_charts,
        instance_mixes=instance_mixes,
        start_weeks=start_weeks,
        preemption_rates_per_hour=preemption_rates,
        reserved_cpu_capacities=reserved_cpu_capacities,
        spot_cpu_capacities=spot_cpu_capacities,
        on_demand_min_uptime_hours=on_demand_min_uptime_hours,
    )


def run_experiment(config_path: Path) -> ExperimentResults:
    """Parse a YAML experiment file and execute all enumerated simulation runs.

    Thin entry point: parses the YAML then delegates to _run_experiment().
    Use main() for CLI invocation (supports --skip-charts override).

    Args:
        config_path: Path to the experiment YAML file.

    Returns:
        An ``ExperimentResults`` containing the SimulationConfig, SimulationSummary,
        and TaskResult tuple for every completed run.

    Raises:
        ValueError: If the YAML is invalid (propagated from load_experiment_yaml).
        FileNotFoundError: If the YAML file does not exist.
    """
    return _run_experiment(load_experiment_yaml(config_path))


def _run_experiment(cfg: ExperimentConfig) -> ExperimentResults:
    """Execute a validated ExperimentConfig end-to-end.

    Shared by run_experiment() (path-based public API) and main() (CLI entry
    point with optional generate_charts override). Writes partial metadata
    before the run loop and finalises it after.
    """
    from src.main import (
        _run_single_config,
    )  # late import avoids module-load side effects

    run_configs = _enumerate_runs(cfg)
    total_runs = len(run_configs)

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    start_time = datetime.datetime.now(datetime.timezone.utc)
    _write_metadata(cfg, start_time, end_time=None, run_count=None)

    print(f"Experiment:      {cfg.name}")
    print(f"Output dir:      {cfg.output_dir}")
    print(f"Runs to execute: {total_runs}")
    print(f"Charts:          {'enabled' if cfg.generate_charts else 'skipped'}")
    print()

    collected: list[
        tuple[SimulationConfig, SimulationSummary, tuple[TaskResult, ...]]
    ] = []
    for index, run_config in enumerate(run_configs, start=1):
        run_config.output_dir.mkdir(parents=True, exist_ok=True)
        run_start = datetime.datetime.now(datetime.timezone.utc)
        print(
            f"[{index:>3}/{total_runs}] {run_config.policy_name} "
            f"on {run_config.task_trace_path.name} "
            f"(cs={run_config.carbon_start_hour}, "
            f"w={run_config.carbon_window_hours}h)",
            flush=True,
        )
        summary, results = _run_single_config(run_config, skip_charts=True)
        elapsed = (
            datetime.datetime.now(datetime.timezone.utc) - run_start
        ).total_seconds()
        print(
            f"           -> {summary.tasks_executed} tasks, "
            f"{summary.total_carbon:.3f} kgCO2, "
            f"mean_delay={summary.mean_delay_ticks:.1f} ticks "
            f"({elapsed:.1f}s)",
            flush=True,
        )
        collected.append((run_config, summary, tuple(results)))

    experiment_results = ExperimentResults(
        name=cfg.name,
        output_dir=cfg.output_dir,
        runs=tuple(collected),
    )
    print()
    print("Aggregating per-slice comparisons...")
    _emit_comparison_csvs(cfg, experiment_results)
    _emit_slice_charts(cfg, experiment_results)

    end_time = datetime.datetime.now(datetime.timezone.utc)
    _write_metadata(cfg, start_time, end_time=end_time, run_count=len(collected))

    duration = (end_time - start_time).total_seconds()
    print()
    print(f"Experiment complete: {len(collected)} runs in {duration:.1f}s")
    print(f"Outputs written to {cfg.output_dir}/:")
    print("  metadata.yaml        — Python/package versions, input SHA-256s, timing")
    print("  runs/<cell>/         — per-cell summary.csv + details.csv")
    print("  comparisons/<slice>/ — per-slice comparison.csv (policy ranking + deltas)")
    if cfg.generate_charts:
        print("  charts/<slice>/      — policy_comparison.png + carbon_vs_delay.png")

    return experiment_results


def main(argv: list[str] | None = None) -> None:
    """CLI entry point: python -m src.experiment <config.yaml> [--skip-charts].

    Args:
        argv: Argument list (defaults to sys.argv[1:] when None).
    """
    import argparse
    import dataclasses

    parser = argparse.ArgumentParser(
        prog="python -m src.experiment",
        description="Run a YAML-driven multi-run experiment sweep.",
    )
    parser.add_argument("config_path", type=Path, help="Path to experiment YAML file.")
    parser.add_argument(
        "--skip-charts",
        action="store_true",
        help="Override generate_charts in YAML; suppress all chart output.",
    )
    args = parser.parse_args(argv)

    cfg = load_experiment_yaml(args.config_path)
    if args.skip_charts:
        cfg = dataclasses.replace(cfg, generate_charts=False)
    _run_experiment(cfg)


_TRACKED_PACKAGES: tuple[str, ...] = ("numpy", "pandas", "matplotlib", "PyYAML")


def _sha256_file(path: Path) -> str:
    """Return the hex-encoded SHA-256 digest of a file's binary contents."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_metadata(
    cfg: ExperimentConfig,
    start_time: datetime.datetime,
    end_time: datetime.datetime | None,
    run_count: int | None,
) -> None:
    """Write (or overwrite) metadata.yaml in cfg.output_dir.

    Called twice: once before the run loop (partial — no end_time or run_count)
    and once after (finalised). The two-phase write lets a long-running sweep
    leave an inspectable sidecar even if it is interrupted mid-run.

    Content fingerprints (SHA-256) protect against silent post-run content drift:
    a path is a name; a hash is identity.
    """
    vi = sys.version_info
    packages: dict[str, str] = {}
    for pkg in _TRACKED_PACKAGES:
        try:
            packages[pkg.lower()] = _pkg_version(pkg)
        except PackageNotFoundError:
            packages[pkg.lower()] = "unknown"

    task_traces_meta = [
        {
            "path": str(tw.path),
            "start_tick": tw.start_tick,
            "window_ticks": tw.window_ticks,
            "sha256": _sha256_file(tw.path),
        }
        for tw in cfg.task_traces
    ]
    carbon_windows_meta = [
        {"start_hour": cw.start_hour, "window_hours": cw.window_hours}
        for cw in cfg.carbon_windows
    ]

    metadata: dict = {
        "python_version": f"{vi.major}.{vi.minor}.{vi.micro}",
        "packages": packages,
        "carbon_trace_sha256": _sha256_file(cfg.carbon_trace_path),
        "experiment_config": {
            "name": cfg.name,
            "description": cfg.description,
            "random_seed": cfg.random_seed,
            "carbon_trace_path": str(cfg.carbon_trace_path),
            "carbon_windows": carbon_windows_meta,
            "task_traces": task_traces_meta,
            "policies": list(cfg.policies),
            "waiting_times": list(cfg.waiting_times),
            "output_dir": str(cfg.output_dir),
            "generate_charts": cfg.generate_charts,
        },
        "started_at": start_time.isoformat(),
    }

    if end_time is not None:
        metadata["ended_at"] = end_time.isoformat()
        metadata["duration_seconds"] = (end_time - start_time).total_seconds()

    if run_count is not None:
        metadata["run_count"] = run_count

    meta_path = cfg.output_dir / "metadata.yaml"
    meta_path.write_text(yaml.safe_dump(metadata, sort_keys=False, allow_unicode=True))


def _group_by_slice(
    cfg: ExperimentConfig,
    results: ExperimentResults,
) -> list[tuple[str, PolicyComparison]]:
    """Group completed runs by slice and return (slice_dir_name, PolicyComparison) pairs.

    Slice key: (task_trace_path, carbon_start_hour, carbon_window_hours, waiting_times).
    Slice dir name: per-run directory name with the leading "<policy>_" prefix stripped.
    Baseline for each PolicyComparison: cfg.policies[0] (conventionally "baseline").
    """
    slices: dict[
        tuple[Path, int, int, tuple[int, ...], str | None],
        list[tuple[SimulationConfig, SimulationSummary, tuple[TaskResult, ...]]],
    ] = {}
    for run_config, summary, task_results in results.runs:
        key: tuple[Path, int, int, tuple[int, ...], str | None] = (
            run_config.task_trace_path,
            run_config.carbon_start_hour,
            run_config.carbon_window_hours,
            run_config.waiting_times,
            run_config.instance_mix.name if run_config.instance_mix else None,
        )
        slices.setdefault(key, []).append((run_config, summary, task_results))

    grouped: list[tuple[str, PolicyComparison]] = []
    for slice_runs in slices.values():
        reports = [
            EvaluationReport.from_run(summary, list(task_results))
            for _, summary, task_results in slice_runs
        ]
        comparison = PolicyComparison(
            reports=reports,
            baseline_policy_name=cfg.policies[0],
        )
        first_config = slice_runs[0][0]
        policy_prefix = first_config.policy_name + "_"
        slice_dir_name = first_config.output_dir.name[len(policy_prefix) :]
        grouped.append((slice_dir_name, comparison))
    return grouped


def _emit_comparison_csvs(cfg: ExperimentConfig, results: ExperimentResults) -> None:
    """Write one comparison.csv per slice under <output_dir>/comparisons/."""
    for slice_dir_name, comparison in _group_by_slice(cfg, results):
        write_comparison_csv(
            comparison, cfg.output_dir / "comparisons" / slice_dir_name
        )


def _emit_slice_charts(cfg: ExperimentConfig, results: ExperimentResults) -> None:
    """Write per-slice policy_comparison.png and carbon_vs_delay.png charts.

    Gated on cfg.generate_charts. Charts land at
    <output_dir>/charts/<slice_dir_name>/. Uses the autouse DPI-72 fixture
    in tests for speed.
    """
    if not cfg.generate_charts:
        return
    for slice_dir_name, comparison in _group_by_slice(cfg, results):
        engine = VisualisationEngine(cfg.output_dir / "charts" / slice_dir_name)
        engine.plot_policy_comparison(comparison)
        engine.plot_carbon_vs_delay(comparison)


def _enumerate_runs(cfg: ExperimentConfig) -> list[SimulationConfig]:
    """Enumerate the Cartesian product of all sweep axes as SimulationConfig objects.

    Ordering: policy → task_trace → carbon_window → waiting_time → instance_mix
    → start_week. Each CarbonWindow pair is treated atomically. When
    instance_mixes is empty the mix axis contributes one None pass (backward
    compat); likewise for start_weeks.

    When start_weeks is non-empty, each week overrides the carbon_window's
    start_hour via the formula carbon_start_hour = (week - 1) * 168.

    Per-run output_dir:
        <cfg.output_dir>/runs/<policy>_<stem>_cs<hour>_w<hours>_wt<waiting>[_m<mix>][_sw<week>]/

    Args:
        cfg: A validated ExperimentConfig.

    Returns:
        A list of SimulationConfig objects, one per combination.
    """
    mixes: list[InstanceMix | None] = (
        list(cfg.instance_mixes) if cfg.instance_mixes else [None]
    )
    weeks: list[int | None] = list(cfg.start_weeks) if cfg.start_weeks else [None]
    use_rate_tag = len(cfg.preemption_rates_per_hour) > 1
    reserved_cpus: list[int] = (
        list(cfg.reserved_cpu_capacities) if cfg.reserved_cpu_capacities else [0]
    )
    spot_cpus: list[int] = (
        list(cfg.spot_cpu_capacities) if cfg.spot_cpu_capacities else [0]
    )
    uptime_hours: list[float] = (
        list(cfg.on_demand_min_uptime_hours) if cfg.on_demand_min_uptime_hours else [1.0]
    )
    use_uptime_tag = len(uptime_hours) > 1

    runs: list[SimulationConfig] = []
    for policy in cfg.policies:
        for task in cfg.task_traces:
            for window in cfg.carbon_windows:
                for waiting_str in cfg.waiting_times:
                    waiting_ticks = parse_waiting_times(waiting_str)
                    for mix in mixes:
                        for week in weeks:
                            carbon_start = (
                                (week - 1) * 168
                                if week is not None
                                else window.start_hour
                            )
                            mix_tag = f"_m{mix.name}" if mix is not None else ""
                            week_tag = f"_sw{week}" if week is not None else ""
                            for rate in cfg.preemption_rates_per_hour:
                                rate_tag = f"_pr{rate}" if use_rate_tag else ""
                                for reserved_cpu in reserved_cpus:
                                    for spot_cpu in spot_cpus:
                                        for uptime_h in uptime_hours:
                                            rc_tag = (
                                                f"_rc{reserved_cpu}"
                                                if reserved_cpu > 0
                                                else ""
                                            )
                                            sc_tag = (
                                                f"_sc{spot_cpu}"
                                                if spot_cpu > 0
                                                else ""
                                            )
                                            ut_tag = (
                                                f"_ut{uptime_h}"
                                                if use_uptime_tag
                                                else ""
                                            )
                                            dir_name = (
                                                f"{policy}_{task.path.stem}"
                                                f"_cs{carbon_start}"
                                                f"_w{window.window_hours}"
                                                f"_wt{waiting_str}"
                                                f"{mix_tag}{week_tag}"
                                                f"{rate_tag}{rc_tag}{sc_tag}{ut_tag}"
                                            )
                                            runs.append(
                                                SimulationConfig(
                                                    carbon_trace_path=cfg.carbon_trace_path,
                                                    task_trace_path=task.path,
                                                    carbon_start_hour=carbon_start,
                                                    carbon_window_hours=window.window_hours,
                                                    waiting_times=waiting_ticks,
                                                    policy_name=policy,
                                                    output_dir=cfg.output_dir
                                                    / "runs"
                                                    / dir_name,
                                                    verbose=False,
                                                    random_seed=cfg.random_seed,
                                                    tick_seconds=5,
                                                    source_resolution_minutes=5,
                                                    task_start_tick=task.start_tick,
                                                    task_window_ticks=task.window_ticks,
                                                    explain_task_id=None,
                                                    instance_mix=mix,
                                                    preemption_rate_per_hour=rate,
                                                    reserved_cpu_capacity=reserved_cpu,
                                                    spot_cpu_capacity=spot_cpu,
                                                    on_demand_min_uptime_ticks=round(
                                                        uptime_h * TICKS_PER_HOUR
                                                    ),
                                                )
                                            )
    return runs


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _require_dict(mapping: object, key: str, context: str) -> dict:
    if not isinstance(mapping, dict) or key not in mapping:
        raise ValueError(f"missing required key '{key}' at {context}")
    value = mapping[key]  # type: ignore[index]
    if not isinstance(value, dict):
        raise ValueError(
            f"'{key}' must be a mapping at {context}, got {type(value).__name__}"
        )
    return value


def _require_str(mapping: dict, key: str, context: str) -> str:
    if key not in mapping:
        raise ValueError(f"missing required key '{key}' in {context}")
    value = mapping[key]
    if not isinstance(value, str):
        raise ValueError(
            f"'{key}' must be a string in {context}, got {type(value).__name__}"
        )
    return value


def _require_int(mapping: dict, key: str, context: str) -> int:
    if key not in mapping:
        raise ValueError(f"missing required key '{key}' in {context}")
    value = mapping[key]
    if not isinstance(value, int):
        raise ValueError(
            f"'{key}' must be an integer in {context}, got {type(value).__name__}"
        )
    return value


def _parse_instance_mix(index: int, raw: object) -> InstanceMix:
    ctx = f"instance_mixes[{index}]"
    if not isinstance(raw, dict):
        raise ValueError(f"{ctx} must be a mapping, got {type(raw).__name__}")
    name = str(raw.get("name", ""))
    for key in ("reserved", "on_demand", "spot"):
        if key not in raw:
            raise ValueError(f"missing required key '{key}' in {ctx}")
    try:
        reserved = float(raw["reserved"])
        on_demand = float(raw["on_demand"])
        spot = float(raw["spot"])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid value in {ctx}: {exc}") from exc
    try:
        return InstanceMix(
            reserved_frac=reserved, on_demand_frac=on_demand, spot_frac=spot, name=name
        )
    except ValueError as exc:
        raise ValueError(f"invalid InstanceMix at {ctx}: {exc}") from exc


def _parse_carbon_window(index: int, raw: object) -> CarbonWindow:
    ctx = f"carbon_windows[{index}]"
    if not isinstance(raw, dict):
        raise ValueError(f"{ctx} must be a mapping, got {type(raw).__name__}")
    start_hour = _require_int(raw, "start_hour", ctx)
    window_hours = _require_int(raw, "window_hours", ctx)
    return CarbonWindow(start_hour=start_hour, window_hours=window_hours)


def _parse_task_window(index: int, raw: object) -> TaskWindow:
    ctx = f"task_traces[{index}]"
    if not isinstance(raw, dict):
        raise ValueError(f"{ctx} must be a mapping, got {type(raw).__name__}")
    if "path" not in raw:
        raise ValueError(f"missing required key 'path' in {ctx}")
    resolved = Path(str(raw["path"])).resolve()
    start_tick = _require_int(raw, "start_tick", ctx)
    window_ticks = _require_int(raw, "window_ticks", ctx)
    return TaskWindow(path=resolved, start_tick=start_tick, window_ticks=window_ticks)


def _validate_policies(policies: tuple[str, ...]) -> None:
    known = set(POLICY_REGISTRY.keys())
    for name in policies:
        if name not in known:
            raise ValueError(
                f"unknown policy '{name}'; known policies: {sorted(known)}"
            )
    seen: set[str] = set()
    for name in policies:
        if name in seen:
            raise ValueError(
                f"duplicate policy name '{name}' in policies list; "
                "duplicates cause slice-key collisions in run output dirs"
            )
        seen.add(name)


if __name__ == "__main__":
    main()
