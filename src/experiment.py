"""YAML-driven multi-run experiment orchestration.

Provides load_experiment_yaml() for parsing and validating an experiment
configuration file, and run_experiment() (added in later increments) for
executing the resulting sweep.
"""

from __future__ import annotations

from pathlib import Path

import yaml

from src.config import parse_waiting_times
from src.metrics import EvaluationReport, PolicyComparison
from src.models import (
    CarbonWindow,
    ExperimentConfig,
    ExperimentResults,
    SimulationConfig,
    SimulationSummary,
    TaskResult,
    TaskWindow,
)
from src.output import write_comparison_csv
from src.policy import POLICY_REGISTRY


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
    carbon_windows = tuple(_parse_carbon_window(i, w) for i, w in enumerate(raw_windows))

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
    )


def run_experiment(config_path: Path) -> ExperimentResults:
    """Parse a YAML experiment file and execute all enumerated simulation runs.

    Parses the YAML at ``config_path``, enumerates the Cartesian product of all
    sweep axes, creates per-run output directories, executes each run via
    ``_run_single_config`` (charts suppressed — per-slice charts are emitted
    later in increments #8–#10), and returns a collected ``ExperimentResults``.

    Args:
        config_path: Path to the experiment YAML file.

    Returns:
        An ``ExperimentResults`` containing the SimulationConfig, SimulationSummary,
        and TaskResult tuple for every completed run.

    Raises:
        ValueError: If the YAML is invalid (propagated from load_experiment_yaml).
        FileNotFoundError: If the YAML file does not exist.
    """
    from src.main import _run_single_config  # late import avoids module-load side effects

    cfg = load_experiment_yaml(config_path)
    run_configs = _enumerate_runs(cfg)

    collected: list[tuple[SimulationConfig, SimulationSummary, tuple[TaskResult, ...]]] = []
    for run_config in run_configs:
        run_config.output_dir.mkdir(parents=True, exist_ok=True)
        summary, results = _run_single_config(run_config, skip_charts=True)
        collected.append((run_config, summary, tuple(results)))

    experiment_results = ExperimentResults(
        name=cfg.name,
        output_dir=cfg.output_dir,
        runs=tuple(collected),
    )
    _emit_comparison_csvs(cfg, experiment_results)
    return experiment_results


def _emit_comparison_csvs(cfg: ExperimentConfig, results: ExperimentResults) -> None:
    """Group completed runs by slice and write one comparison.csv per slice.

    Slice key: (task_trace_path, carbon_start_hour, carbon_window_hours, waiting_times).
    Comparison dir: <output_dir>/comparisons/<slice_dir_name>/ where <slice_dir_name>
    is the per-run directory name with the leading "<policy>_" prefix stripped.

    The baseline policy for each PolicyComparison is cfg.policies[0], the first
    policy in the YAML (conventionally "baseline").
    """
    slices: dict[
        tuple[Path, int, int, tuple[int, ...]],
        list[tuple[SimulationConfig, SimulationSummary, tuple[TaskResult, ...]]],
    ] = {}
    for run_config, summary, task_results in results.runs:
        key: tuple[Path, int, int, tuple[int, ...]] = (
            run_config.task_trace_path,
            run_config.carbon_start_hour,
            run_config.carbon_window_hours,
            run_config.waiting_times,
        )
        slices.setdefault(key, []).append((run_config, summary, task_results))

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
        slice_dir_name = first_config.output_dir.name[len(policy_prefix):]
        write_comparison_csv(comparison, cfg.output_dir / "comparisons" / slice_dir_name)


def _enumerate_runs(cfg: ExperimentConfig) -> list[SimulationConfig]:
    """Enumerate the Cartesian product of all sweep axes as SimulationConfig objects.

    Ordering: for policy → for task_trace → for carbon_window → for waiting_time.
    Each CarbonWindow (start_hour, window_hours) pair is treated atomically —
    start_hour and window_hours are NOT crossed independently.

    Per-run output_dir:
        <cfg.output_dir>/runs/<policy>_<task_stem>_cs<hour>_w<hours>_wt<waiting>/

    Args:
        cfg: A validated ExperimentConfig.

    Returns:
        A list of SimulationConfig objects, one per combination, in deterministic
        outer-to-inner order.
    """
    runs: list[SimulationConfig] = []
    for policy in cfg.policies:
        for task in cfg.task_traces:
            for window in cfg.carbon_windows:
                for waiting_str in cfg.waiting_times:
                    waiting_ticks = parse_waiting_times(waiting_str)
                    dir_name = (
                        f"{policy}_{task.path.stem}"
                        f"_cs{window.start_hour}"
                        f"_w{window.window_hours}"
                        f"_wt{waiting_str}"
                    )
                    runs.append(SimulationConfig(
                        carbon_trace_path=cfg.carbon_trace_path,
                        task_trace_path=task.path,
                        carbon_start_hour=window.start_hour,
                        carbon_window_hours=window.window_hours,
                        waiting_times=waiting_ticks,
                        policy_name=policy,
                        reserved_instances=0,
                        allow_spot=False,
                        output_dir=cfg.output_dir / "runs" / dir_name,
                        verbose=False,
                        random_seed=cfg.random_seed,
                        tick_seconds=5,
                        source_resolution_minutes=5,
                        task_start_tick=task.start_tick,
                        task_window_ticks=task.window_ticks,
                        explain_task_id=None,
                    ))
    return runs


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _require_dict(mapping: object, key: str, context: str) -> dict:
    if not isinstance(mapping, dict) or key not in mapping:
        raise ValueError(f"missing required key '{key}' at {context}")
    value = mapping[key]  # type: ignore[index]
    if not isinstance(value, dict):
        raise ValueError(f"'{key}' must be a mapping at {context}, got {type(value).__name__}")
    return value


def _require_str(mapping: dict, key: str, context: str) -> str:
    if key not in mapping:
        raise ValueError(f"missing required key '{key}' in {context}")
    value = mapping[key]
    if not isinstance(value, str):
        raise ValueError(f"'{key}' must be a string in {context}, got {type(value).__name__}")
    return value


def _require_int(mapping: dict, key: str, context: str) -> int:
    if key not in mapping:
        raise ValueError(f"missing required key '{key}' in {context}")
    value = mapping[key]
    if not isinstance(value, int):
        raise ValueError(f"'{key}' must be an integer in {context}, got {type(value).__name__}")
    return value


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
