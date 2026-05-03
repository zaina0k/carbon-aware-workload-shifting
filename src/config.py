"""Configuration parsing and validation.

Parses CLI arguments via argparse, validates all parameters for ranges and
mutual consistency, and produces a frozen SimulationConfig dataclass consumed
by all other components.

The --waiting-times argument accepts:
  - "NxM"  dual-class: short queue = N hours, long queue = M hours
  - "N"    uniform: all tasks share a single N-hour waiting window

Values are converted from hours to ticks (multiplied by TICKS_PER_HOUR)
before being stored in SimulationConfig.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.models import TICKS_PER_HOUR, SimulationConfig


def parse_waiting_times(value: str) -> tuple[int, ...]:
    """Parse a waiting-times string into a tuple of tick counts.

    Args:
        value: Either "NxM" (dual-class, hours) or "N" (uniform, hours).

    Returns:
        Tuple of waiting window sizes in ticks.

    Raises:
        argparse.ArgumentTypeError: If the format is invalid or values are
            not positive integers.
    """
    parts = value.split("x")
    if len(parts) not in (1, 2):
        raise argparse.ArgumentTypeError(
            f"--waiting-times must be 'N' or 'NxM', got: {value!r}"
        )
    try:
        hours = [int(p) for p in parts]
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"--waiting-times values must be integers, got: {value!r}"
        )
    for h in hours:
        if h <= 0:
            raise argparse.ArgumentTypeError(
                f"--waiting-times values must be positive, got: {h}"
            )
    return tuple(h * TICKS_PER_HOUR for h in hours)


def _non_negative_int(value: str) -> int:
    """Argparse type that rejects negative integers.

    Raises:
        argparse.ArgumentTypeError: If the value is not a non-negative integer.
    """
    try:
        n = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"Expected a non-negative integer, got: {value!r}"
        )
    if n < 0:
        raise argparse.ArgumentTypeError(f"Value must be >= 0, got: {n}")
    return n


def _positive_int(value: str) -> int:
    """Argparse type that rejects non-positive integers.

    Raises:
        argparse.ArgumentTypeError: If the value is not a positive integer.
    """
    try:
        n = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"Expected a positive integer, got: {value!r}"
        )
    if n < 1:
        raise argparse.ArgumentTypeError(f"Value must be >= 1, got: {n}")
    return n


def _non_negative_float(value: str) -> float:
    """Argparse type that rejects negative floats.

    Raises:
        argparse.ArgumentTypeError: If the value is not a non-negative float.
    """
    try:
        f = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"Expected a non-negative number, got: {value!r}"
        )
    if f < 0:
        raise argparse.ArgumentTypeError(f"Value must be >= 0, got: {f}")
    return f


def _existing_path(value: str) -> Path:
    """Argparse type that validates a path exists on disk.

    Args:
        value: String path from the CLI.

    Returns:
        A Path object pointing to an existing file.

    Raises:
        argparse.ArgumentTypeError: If the path does not exist.
    """
    p = Path(value)
    if not p.exists():
        raise argparse.ArgumentTypeError(f"Path does not exist: {value!r}")
    return p


def _build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser.

    Returns:
        Configured ArgumentParser instance.
    """
    parser = argparse.ArgumentParser(
        prog="simulation",
        description="Carbon-aware workload scheduling simulation.",
    )

    # Required inputs
    parser.add_argument(
        "--carbon-trace",
        dest="carbon_trace_path",
        type=_existing_path,
        default=None,
        metavar="PATH",
        help="Path to the carbon intensity CSV file (required in simulation mode).",
    )
    parser.add_argument(
        "--task-trace",
        dest="task_trace_path",
        type=_existing_path,
        default=None,
        metavar="PATH",
        help="Path to the task trace CSV file (required in simulation mode).",
    )

    # Carbon window
    parser.add_argument(
        "--carbon-start-hour",
        dest="carbon_start_hour",
        type=int,
        default=0,
        metavar="N",
        help="Hour offset into the carbon CSV at which the window starts (default: 0).",
    )
    parser.add_argument(
        "--carbon-window-hours",
        dest="carbon_window_hours",
        type=int,
        default=0,
        metavar="N",
        help="Length of the carbon trace window in hours; 0 = full trace (default: 0).",
    )
    parser.add_argument(
        "--task-start-tick",
        dest="task_start_tick",
        type=int,
        default=0,
        metavar="N",
        help="Load only tasks with arrival_tick >= N (default: 0, no filter).",
    )
    parser.add_argument(
        "--task-window-ticks",
        dest="task_window_ticks",
        type=int,
        default=0,
        metavar="N",
        help=(
            "Load only tasks with arrival_tick < task-start-tick + N; "
            "0 = no upper limit (default: 0)."
        ),
    )

    # Waiting times
    parser.add_argument(
        "--waiting-times",
        dest="waiting_times",
        type=parse_waiting_times,
        default="6x24",
        metavar="NxM|N",
        help=(
            "Deferral windows in hours. 'NxM' = short-queue N hours, long-queue M hours. "
            "'N' = uniform queue N hours. Stored internally in ticks. (default: 6x24)"
        ),
    )

    # Policy
    parser.add_argument(
        "--policy",
        dest="policy_name",
        type=str,
        default="baseline",
        metavar="NAME",
        help="Scheduling policy name (default: baseline).",
    )

    # Output
    parser.add_argument(
        "--output-dir",
        dest="output_dir",
        type=Path,
        default=Path("."),
        metavar="PATH",
        help="Directory for result CSV output (default: current directory).",
    )

    # Runtime options
    parser.add_argument(
        "--verbose",
        dest="verbose",
        action="store_true",
        default=False,
        help="Emit per-tick progress output (default: False).",
    )
    parser.add_argument(
        "--seed",
        dest="random_seed",
        type=int,
        default=42,
        metavar="N",
        help="Random seed for reproducibility (default: 42).",
    )
    parser.add_argument(
        "--tick-seconds",
        dest="tick_seconds",
        type=int,
        default=5,
        metavar="N",
        help="Seconds per simulation tick (default: 5).",
    )

    # Comparison mode — bypasses simulation.
    parser.add_argument(
        "--compare",
        dest="compare_dirs",
        nargs="+",
        type=Path,
        default=None,
        metavar="DIR",
        help=(
            "Load experiment output directories and produce a cross-policy "
            "comparison (comparison.csv + terminal table). Bypasses "
            "simulation mode; simulation arguments are ignored when set."
        ),
    )
    parser.add_argument(
        "--skip-charts",
        dest="skip_charts",
        action="store_true",
        default=False,
        help="Skip chart emission after a run or comparison (for CI).",
    )
    parser.add_argument(
        "--explain-task",
        dest="explain_task_id",
        type=int,
        default=None,
        metavar="ID",
        help=(
            "Render a per-task decision explanation (stdout + chart 7 when "
            "charts are emitted) for the task with this id. Requires "
            "simulation mode; ignored under --compare. Id must be non-negative."
        ),
    )
    parser.add_argument(
        "--baseline",
        dest="baseline_override",
        type=str,
        default=None,
        metavar="NAME",
        help=(
            "Policy name to treat as baseline in --compare mode "
            "(default: the policy name of the first --compare directory)."
        ),
    )

    # Compute capacity — all default to 0/off for backward-compatibility
    parser.add_argument(
        "--reserved-cpu-capacity",
        dest="reserved_cpu_capacity",
        type=_non_negative_int,
        default=0,
        metavar="N",
        help="Total CPUs in the reserved pool (default: 0 = unlimited mode).",
    )
    parser.add_argument(
        "--spot-cpu-capacity",
        dest="spot_cpu_capacity",
        type=_non_negative_int,
        default=0,
        metavar="N",
        help="Total CPUs in the spot pool (default: 0).",
    )
    parser.add_argument(
        "--on-demand-cpu-per-instance",
        dest="on_demand_cpu_per_instance",
        type=_positive_int,
        default=16,
        metavar="N",
        help="CPUs per provisioned on-demand instance (default: 16).",
    )
    parser.add_argument(
        "--on-demand-min-uptime-hours",
        dest="on_demand_min_uptime_hours",
        type=_non_negative_float,
        default=1.0,
        metavar="HOURS",
        help=(
            "Minimum uptime hours before an idle on-demand instance is "
            "decommissioned (default: 1.0 h = 720 ticks)."
        ),
    )
    parser.add_argument(
        "--preemption-rate-per-hour",
        dest="preemption_rate_per_hour",
        type=_non_negative_float,
        default=0.0,
        metavar="RATE",
        help=(
            "Bernoulli-per-hour preemption rate for SPOT-allocated tasks "
            "(default: 0.0 = preemption disabled). The seeded engine is "
            "active only when this rate is positive; pair with --seed to "
            "vary the realised preemption history."
        ),
    )

    return parser


def _validate(args: argparse.Namespace) -> None:
    """Apply cross-field validation rules to parsed arguments.

    Args:
        args: Parsed namespace from argparse.

    Raises:
        SystemExit: Via parser.error() if any validation rule is violated.
    """
    errors: list[str] = []

    if args.compare_dirs is not None:
        if len(args.compare_dirs) < 2:
            errors.append("--compare requires at least 2 directories.")
        for d in args.compare_dirs:
            if not d.is_dir():
                errors.append(f"--compare directory does not exist: {d}")
    else:
        if args.carbon_trace_path is None:
            errors.append("--carbon-trace is required (or use --compare).")
        if args.task_trace_path is None:
            errors.append("--task-trace is required (or use --compare).")

        if args.carbon_window_hours < 0:
            errors.append(
                "--carbon-window-hours must be non-negative (0 = full trace)."
            )

        if args.carbon_start_hour < 0:
            errors.append("--carbon-start-hour must be non-negative.")

        if args.task_start_tick < 0:
            errors.append("--task-start-tick must be non-negative.")

        if args.task_window_ticks < 0:
            errors.append("--task-window-ticks must be non-negative.")

        if args.explain_task_id is not None and args.explain_task_id < 0:
            errors.append("--explain-task must be non-negative.")

        if args.random_seed < 0:
            errors.append("--seed must be non-negative.")

        if args.tick_seconds <= 0:
            errors.append("--tick-seconds must be positive.")

    if errors:
        print("error: " + "; ".join(errors), file=sys.stderr)
        sys.exit(2)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments into a validated raw Namespace.

    Used by the CLI entry point to dispatch between simulation mode and
    --compare mode before committing to a SimulationConfig.

    Args:
        argv: Argument list to parse. Defaults to sys.argv[1:] when None.

    Returns:
        The parsed and validated argparse Namespace.

    Raises:
        SystemExit: If argparse rejects the input or validation fails.
    """
    parser = _build_parser()
    args = parser.parse_args(argv)
    _validate(args)
    return args


def parse_config(argv: list[str] | None = None) -> SimulationConfig:
    """Parse CLI arguments and return a validated SimulationConfig.

    Simulation mode only. Raises in --compare mode — callers should use
    ``parse_args`` and dispatch at the CLI layer.

    Args:
        argv: Argument list to parse. Defaults to sys.argv[1:] when None.

    Returns:
        A frozen SimulationConfig with all fields validated and time values
        stored in ticks.

    Raises:
        SystemExit: If required arguments are missing, values are invalid, or
            file paths do not exist.
        ValueError: If invoked with --compare set.
    """
    args = parse_args(argv)
    if args.compare_dirs is not None:
        raise ValueError(
            "parse_config() does not support --compare mode; "
            "use parse_args() and dispatch at the CLI layer."
        )

    # parse_waiting_times already returns ticks; default string needs parsing
    # if argparse used the default without calling the type function.
    waiting_times = args.waiting_times
    if isinstance(waiting_times, str):
        waiting_times = parse_waiting_times(waiting_times)

    return SimulationConfig(
        carbon_trace_path=args.carbon_trace_path,
        task_trace_path=args.task_trace_path,
        carbon_start_hour=args.carbon_start_hour,
        carbon_window_hours=args.carbon_window_hours,
        waiting_times=waiting_times,
        policy_name=args.policy_name,
        output_dir=args.output_dir,
        verbose=args.verbose,
        random_seed=args.random_seed,
        tick_seconds=args.tick_seconds,
        task_start_tick=args.task_start_tick,
        task_window_ticks=args.task_window_ticks,
        explain_task_id=args.explain_task_id,
        reserved_cpu_capacity=args.reserved_cpu_capacity,
        spot_cpu_capacity=args.spot_cpu_capacity,
        on_demand_cpu_per_instance=args.on_demand_cpu_per_instance,
        on_demand_min_uptime_ticks=round(
            args.on_demand_min_uptime_hours * TICKS_PER_HOUR
        ),
        preemption_rate_per_hour=args.preemption_rate_per_hour,
    )
