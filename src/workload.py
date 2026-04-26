"""Task trace loading and classification.

Loads task trace CSV data, validates schema and value ranges,
normalises all times from seconds to ticks, filters tasks below
the minimum duration threshold, classifies tasks by duration and
resource requirements, and assigns waiting windows.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.models import (
    SHORT_QUEUE_THRESHOLD,
    TICK_SECONDS,
    TICKS_PER_HOUR,
    InstanceMix,
    InstanceType,
    SimulationConfig,
    Task,
)

# ---------------------------------------------------------------------------
# Public constants
# ---------------------------------------------------------------------------

#: Minimum task duration in ticks. Tasks shorter than this are discarded.
#: 60 ticks × 5 s/tick = 300 s = 5 minutes.
MIN_DURATION_TICKS: int = 60

#: Resource class boundaries (CPUs, inclusive upper bound for small/medium).
_RESOURCE_SMALL_MAX: int = 4
_RESOURCE_MEDIUM_MAX: int = 16

#: Duration class boundaries in ticks (inclusive upper bound for each class).
_DUR_2H: int = 2 * TICKS_PER_HOUR  # 1440
_DUR_6H: int = 6 * TICKS_PER_HOUR  # 4320
_DUR_12H: int = 12 * TICKS_PER_HOUR  # 8640

# ---------------------------------------------------------------------------
# Private helpers — I/O and validation
# ---------------------------------------------------------------------------


def _load_raw_tasks(path: Path) -> pd.DataFrame:
    """Read and validate a task trace CSV, returning normalised tick values.

    Validates that the required columns exist and contain non-negative
    numeric values, then converts arrival_time and length from seconds
    to integer ticks using TICK_SECONDS.

    Args:
        path: Path to the task trace CSV file.

    Returns:
        DataFrame with integer columns arrival_tick, duration_ticks, cpus,
        and task_id (original row index).

    Raises:
        ValueError: If the file cannot be read, a required column is missing,
            values are non-numeric, or any value is negative.
    """
    try:
        df = pd.read_csv(path)
    except Exception as exc:
        raise ValueError(f"workload: could not read '{path}': {exc}") from exc

    required = ["arrival_time", "length", "cpus"]
    for col in required:
        if col not in df.columns:
            raise ValueError(
                f"workload: required column '{col}' not found in '{path}'. "
                f"Found columns: {list(df.columns)}"
            )

    for col in required:
        series = pd.to_numeric(df[col], errors="coerce")
        n_bad = int(series.isna().sum())
        if n_bad > 0:
            raise ValueError(
                f"workload: column '{col}' contains {n_bad} non-numeric "
                f"value(s) in '{path}'."
            )
        n_neg = int((series < 0).sum())
        if n_neg > 0:
            raise ValueError(
                f"workload: column '{col}' contains {n_neg} negative "
                f"value(s) in '{path}'."
            )

    if "instance_type" in df.columns:
        raw = df["instance_type"].astype(str).str.strip().str.lower()
        valid = {it.value for it in InstanceType}
        bad_mask = ~raw.isin(valid)
        n_bad = int(bad_mask.sum())
        if n_bad > 0:
            sample = raw[bad_mask].head(3).tolist()
            raise ValueError(
                f"workload: column 'instance_type' contains {n_bad} value(s) "
                f"not in {sorted(valid)} in '{path}'. Examples: {sample}"
            )
        instance_type_col = raw
    else:
        instance_type_col = pd.Series(
            [InstanceType.RESERVED.value] * len(df), index=df.index
        )

    out = pd.DataFrame(
        {
            "task_id": df.index,
            "arrival_tick": (df["arrival_time"] / TICK_SECONDS).astype(int),
            "duration_ticks": (df["length"] / TICK_SECONDS).astype(int),
            "cpus": df["cpus"].astype(int),
            "instance_type": instance_type_col,
        }
    )
    return out


def _filter_short_tasks(df: pd.DataFrame) -> pd.DataFrame:
    """Remove tasks whose duration falls below MIN_DURATION_TICKS.

    Args:
        df: DataFrame produced by _load_raw_tasks().

    Returns:
        Filtered DataFrame with short tasks removed.
    """
    return df[df["duration_ticks"] >= MIN_DURATION_TICKS].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Private helpers — classification
# ---------------------------------------------------------------------------


def _classify_duration(duration_ticks: int) -> str:
    """Bucket a task duration into a human-readable class label.

    Boundaries (inclusive upper bound):
        "0-2h"  → duration_ticks <= 1440
        "2-6h"  → 1440 < duration_ticks <= 4320
        "6-12h" → 4320 < duration_ticks <= 8640
        "12h+"  → duration_ticks > 8640

    Args:
        duration_ticks: Task duration in simulation ticks.

    Returns:
        One of "0-2h", "2-6h", "6-12h", "12h+".
    """
    if duration_ticks <= _DUR_2H:
        return "0-2h"
    if duration_ticks <= _DUR_6H:
        return "2-6h"
    if duration_ticks <= _DUR_12H:
        return "6-12h"
    return "12h+"


def _classify_resource(cpus: int) -> str:
    """Bucket a CPU count into a resource class label.

    Uses fixed cloud instance tier conventions:
        "small"  → cpus <= 4
        "medium" → 5 <= cpus <= 16
        "large"  → cpus > 16

    Args:
        cpus: Number of CPUs the task requests.

    Returns:
        One of "small", "medium", "large".
    """
    if cpus <= _RESOURCE_SMALL_MAX:
        return "small"
    if cpus <= _RESOURCE_MEDIUM_MAX:
        return "medium"
    return "large"


# ---------------------------------------------------------------------------
# Private helper — queue and waiting window
# ---------------------------------------------------------------------------


def _assign_queue_and_window(
    duration_ticks: int, config: SimulationConfig
) -> tuple[str, int]:
    """Determine queue class and waiting window for a task.

    Uniform mode (one waiting_time): all tasks share one queue and one window.
    Dual-class mode (two waiting_times): tasks are split by duration relative
    to SHORT_QUEUE_THRESHOLD using a strict less-than comparison. A task of
    exactly SHORT_QUEUE_THRESHOLD ticks routes to the long queue, matching
    the documented MVP boundary asymmetry.

    The returned ``waiting_window_ticks`` value governs two distinct mechanisms
    simultaneously. First, it is the carbon policy's search horizon: the policy
    will not schedule the task further than ``waiting_window_ticks`` ticks past
    its arrival tick. Second, it is the capacity escalation threshold: when a
    task has been waiting for a free reserved or spot CPU slot for
    ``waiting_window_ticks`` ticks counted from its ``scheduled_tick``, the
    simulator calls ``CapacityPool.force_allocate_on_demand()`` immediately —
    the task does not wait a single additional tick. The escalation rule is
    enforced at ``src/simulator.py:174``.

    The dual-class queue therefore also functions as an SLA tier system:
    short-class tasks (small ``waiting_window_ticks``) escalate to on-demand
    sooner than long-class tasks under the same capacity pressure.

    Args:
        duration_ticks: Task duration in ticks.
        config: Simulation configuration providing waiting_times.

    Returns:
        Tuple of (queue_class, waiting_window_ticks).
    """
    if len(config.waiting_times) == 1:
        return "uniform", config.waiting_times[0]
    # Dual-class: strict < so exactly SHORT_QUEUE_THRESHOLD → long queue.
    if duration_ticks < SHORT_QUEUE_THRESHOLD:
        return "short", config.waiting_times[0]
    return "long", config.waiting_times[1]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def _apply_task_window(df: pd.DataFrame, config: SimulationConfig) -> pd.DataFrame:
    """Restrict task rows to the configured arrival-tick window and normalise.

    Applies config.task_start_tick (lower bound, inclusive) and
    config.task_window_ticks (span above the start; 0 = no upper limit).
    Either bound is a no-op when zero (the defaults), preserving existing
    behaviour when the flags are omitted.

    When task_start_tick > 0, filtered arrival_ticks are shifted down by
    task_start_tick so that tick 0 in the returned DataFrame corresponds to
    the first tick of the task window. This aligns task arrival_ticks with
    the carbon trace, whose tick_intensities always start at index 0.

    Args:
        df: DataFrame produced by _load_raw_tasks.
        config: Simulation configuration supplying the window parameters.

    Returns:
        Filtered DataFrame, reset-indexed, with arrival_ticks normalised to
        the task window start.
    """
    mask = df["arrival_tick"] >= config.task_start_tick
    if config.task_window_ticks > 0:
        mask &= df["arrival_tick"] < config.task_start_tick + config.task_window_ticks
    filtered = df[mask].reset_index(drop=True)
    if config.task_start_tick > 0:
        filtered = filtered.copy()
        filtered["arrival_tick"] = filtered["arrival_tick"] - config.task_start_tick
    return filtered


def load_tasks(
    config: SimulationConfig,
    mix: InstanceMix | None = None,
    seed: int = 0,
) -> list[Task]:
    """Load, validate, filter, and classify tasks from a task trace CSV.

    Reads the CSV at config.task_trace_path, validates schema, converts
    times from seconds to ticks, removes tasks shorter than MIN_DURATION_TICKS,
    applies the arrival-tick window from config, and constructs fully
    classified Task objects.

    When ``mix`` is provided, each surviving task's ``instance_type`` is
    overridden by drawing from ``[RESERVED, ON_DEMAND, SPOT]`` with
    probabilities from the mix using ``numpy.random.default_rng(seed)``.
    When ``mix`` is ``None``, the CSV column (or RESERVED default) is used
    unchanged.

    Args:
        config: Simulation configuration supplying the task trace path,
            waiting_times for queue/window assignment, and task windowing
            parameters (task_start_tick, task_window_ticks).
        mix: Optional instance-mix override applied after filtering.
        seed: RNG seed used when ``mix`` is provided; typically the run's
            ``SimulationConfig.random_seed``.

    Returns:
        List of Task objects in CSV row order (after filtering).

    Raises:
        ValueError: If the CSV cannot be read, required columns are missing,
            values are non-numeric, or any value is negative.
    """
    df = _load_raw_tasks(config.task_trace_path)
    df = _filter_short_tasks(df)
    df = _apply_task_window(df, config)

    if mix is not None and len(df) > 0:
        rng = np.random.default_rng(seed)
        type_values = [
            it.value
            for it in (InstanceType.RESERVED, InstanceType.ON_DEMAND, InstanceType.SPOT)
        ]
        chosen = rng.choice(
            type_values,
            size=len(df),
            p=[mix.reserved_frac, mix.on_demand_frac, mix.spot_frac],
        )
        df = df.copy()
        df["instance_type"] = chosen

    tasks: list[Task] = []
    for row in df.itertuples(index=False):
        queue_class, waiting_window_ticks = _assign_queue_and_window(
            row.duration_ticks, config
        )
        tasks.append(
            Task(
                task_id=int(row.task_id),
                arrival_tick=int(row.arrival_tick),
                duration_ticks=int(row.duration_ticks),
                cpus=int(row.cpus),
                waiting_window_ticks=waiting_window_ticks,
                queue_class=queue_class,
                duration_class=_classify_duration(row.duration_ticks),
                resource_class=_classify_resource(row.cpus),
                instance_type=InstanceType(row.instance_type),
            )
        )
    return tasks
