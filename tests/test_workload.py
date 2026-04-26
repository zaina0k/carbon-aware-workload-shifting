"""Tests for src/workload.py — loading, filtering, classification, and queue assignment."""

import textwrap
from pathlib import Path

import pytest

from src.models import (
    SHORT_QUEUE_THRESHOLD,
    TICK_SECONDS,
    TICKS_PER_HOUR,
    InstanceMix,
    InstanceType,
    SimulationConfig,
    Task,
)
from src.workload import (
    MIN_DURATION_TICKS,
    _assign_queue_and_window,
    _classify_duration,
    _classify_resource,
    _filter_short_tasks,
    _load_raw_tasks,
    load_tasks,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_VALID_CSV = textwrap.dedent(
    """\
    arrival_time,length,cpus
    0.0,6300.0,1
    100.0,300.0,2
    200.0,43200.0,4
    300.0,295.0,1
"""
)
# Row 0: 6300 s → 1260 ticks (0-2h, small, just under 5 min threshold? no, 1260 > 60)
# Row 1: 300 s → 60 ticks (exactly MIN_DURATION_TICKS — kept)
# Row 2: 43200 s → 8640 ticks (6-12h boundary, small)
# Row 3: 295 s → 59 ticks (below MIN_DURATION_TICKS — filtered out)


def _write_csv(tmp_path: Path, content: str, name: str = "tasks.csv") -> Path:
    p = tmp_path / name
    p.write_text(content)
    return p


def _make_config(
    task_path: Path,
    waiting_times: tuple[int, ...] = (4320,),
) -> SimulationConfig:
    return SimulationConfig(
        carbon_trace_path=Path("data/snapshots_2026-02-10_GB-2025-5_minute.csv"),
        task_trace_path=task_path,
        carbon_start_hour=0,
        carbon_window_hours=0,
        waiting_times=waiting_times,
        policy_name="baseline",
        output_dir=Path("experiments/out"),
        verbose=False,
        random_seed=42,
        tick_seconds=5,
    )


# ---------------------------------------------------------------------------
# _load_raw_tasks — schema validation and conversion
# ---------------------------------------------------------------------------


def test_load_raw_tasks_returns_expected_columns(tmp_path: Path) -> None:
    path = _write_csv(tmp_path, _VALID_CSV)
    df = _load_raw_tasks(path)
    assert set(df.columns) == {
        "task_id",
        "arrival_tick",
        "duration_ticks",
        "cpus",
        "instance_type",
    }


def test_load_raw_tasks_converts_seconds_to_ticks(tmp_path: Path) -> None:
    path = _write_csv(tmp_path, _VALID_CSV)
    df = _load_raw_tasks(path)
    assert df.iloc[0]["arrival_tick"] == int(0.0 / TICK_SECONDS)
    assert df.iloc[0]["duration_ticks"] == int(6300.0 / TICK_SECONDS)


def test_load_raw_tasks_preserves_row_index_as_task_id(tmp_path: Path) -> None:
    path = _write_csv(tmp_path, _VALID_CSV)
    df = _load_raw_tasks(path)
    assert list(df["task_id"]) == [0, 1, 2, 3]


def test_load_raw_tasks_missing_column_raises(tmp_path: Path) -> None:
    csv = "arrival_time,cpus\n0.0,1\n"
    path = _write_csv(tmp_path, csv)
    with pytest.raises(ValueError, match="length"):
        _load_raw_tasks(path)


def test_load_raw_tasks_missing_column_names_file(tmp_path: Path) -> None:
    csv = "arrival_time,cpus\n0.0,1\n"
    path = _write_csv(tmp_path, csv)
    with pytest.raises(ValueError, match=str(path)):
        _load_raw_tasks(path)


def test_load_raw_tasks_nonnumeric_raises(tmp_path: Path) -> None:
    csv = "arrival_time,length,cpus\n0.0,bad,1\n"
    path = _write_csv(tmp_path, csv)
    with pytest.raises(ValueError, match="non-numeric"):
        _load_raw_tasks(path)


def test_load_raw_tasks_negative_raises(tmp_path: Path) -> None:
    csv = "arrival_time,length,cpus\n-1.0,300.0,1\n"
    path = _write_csv(tmp_path, csv)
    with pytest.raises(ValueError, match="negative"):
        _load_raw_tasks(path)


def test_load_raw_tasks_file_not_found_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="could not read"):
        _load_raw_tasks(tmp_path / "missing.csv")


# ---------------------------------------------------------------------------
# _filter_short_tasks
# ---------------------------------------------------------------------------


def test_filter_removes_tasks_below_threshold(tmp_path: Path) -> None:
    path = _write_csv(tmp_path, _VALID_CSV)
    df = _load_raw_tasks(path)
    filtered = _filter_short_tasks(df)
    # Row 3 has 59 ticks → removed; rows 0-2 remain
    assert len(filtered) == 3


def test_filter_keeps_tasks_at_exactly_threshold(tmp_path: Path) -> None:
    # Row 1 has exactly 60 ticks (300 s / 5) — must be kept
    path = _write_csv(tmp_path, _VALID_CSV)
    df = _load_raw_tasks(path)
    filtered = _filter_short_tasks(df)
    assert any(
        int(r.duration_ticks) == MIN_DURATION_TICKS for r in filtered.itertuples()
    )


def test_filter_removes_only_short_tasks(tmp_path: Path) -> None:
    csv = "arrival_time,length,cpus\n0.0,290.0,1\n0.0,300.0,1\n0.0,310.0,1\n"
    path = _write_csv(tmp_path, csv)
    df = _load_raw_tasks(path)
    filtered = _filter_short_tasks(df)
    # 290 s → 58 ticks (removed); 300 s → 60 ticks (kept); 310 s → 62 ticks (kept)
    assert len(filtered) == 2


# ---------------------------------------------------------------------------
# _classify_duration — all boundaries
# ---------------------------------------------------------------------------


def test_classify_duration_zero_ticks() -> None:
    assert _classify_duration(0) == "0-2h"


def test_classify_duration_at_2h_boundary() -> None:
    assert _classify_duration(2 * TICKS_PER_HOUR) == "0-2h"


def test_classify_duration_just_over_2h() -> None:
    assert _classify_duration(2 * TICKS_PER_HOUR + 1) == "2-6h"


def test_classify_duration_at_6h_boundary() -> None:
    assert _classify_duration(6 * TICKS_PER_HOUR) == "2-6h"


def test_classify_duration_just_over_6h() -> None:
    assert _classify_duration(6 * TICKS_PER_HOUR + 1) == "6-12h"


def test_classify_duration_at_12h_boundary() -> None:
    assert _classify_duration(12 * TICKS_PER_HOUR) == "6-12h"


def test_classify_duration_just_over_12h() -> None:
    assert _classify_duration(12 * TICKS_PER_HOUR + 1) == "12h+"


def test_classify_duration_large_value() -> None:
    assert _classify_duration(100_000) == "12h+"


# ---------------------------------------------------------------------------
# _classify_resource — all boundaries
# ---------------------------------------------------------------------------


def test_classify_resource_cpus_1() -> None:
    assert _classify_resource(1) == "small"


def test_classify_resource_at_small_max() -> None:
    assert _classify_resource(4) == "small"


def test_classify_resource_at_medium_min() -> None:
    assert _classify_resource(5) == "medium"


def test_classify_resource_at_medium_max() -> None:
    assert _classify_resource(16) == "medium"


def test_classify_resource_at_large_min() -> None:
    assert _classify_resource(17) == "large"


def test_classify_resource_large_value() -> None:
    assert _classify_resource(128) == "large"


# ---------------------------------------------------------------------------
# _assign_queue_and_window — uniform and dual-class modes
# ---------------------------------------------------------------------------


def _cfg_uniform(task_path: Path) -> SimulationConfig:
    return _make_config(task_path, waiting_times=(4320,))


def _cfg_dual(task_path: Path) -> SimulationConfig:
    return _make_config(task_path, waiting_times=(4320, 8640))


def test_assign_uniform_mode_returns_uniform_class(tmp_path: Path) -> None:
    config = _cfg_uniform(tmp_path / "t.csv")
    queue_class, _ = _assign_queue_and_window(1000, config)
    assert queue_class == "uniform"


def test_assign_uniform_mode_returns_single_window(tmp_path: Path) -> None:
    config = _cfg_uniform(tmp_path / "t.csv")
    _, window = _assign_queue_and_window(1000, config)
    assert window == 4320


def test_assign_dual_short_queue_below_threshold(tmp_path: Path) -> None:
    config = _cfg_dual(tmp_path / "t.csv")
    queue_class, window = _assign_queue_and_window(SHORT_QUEUE_THRESHOLD - 1, config)
    assert queue_class == "short"
    assert window == 4320


def test_assign_dual_long_queue_at_threshold(tmp_path: Path) -> None:
    """Exactly SHORT_QUEUE_THRESHOLD ticks must route to the long queue (strict <)."""
    config = _cfg_dual(tmp_path / "t.csv")
    queue_class, window = _assign_queue_and_window(SHORT_QUEUE_THRESHOLD, config)
    assert queue_class == "long"
    assert window == 8640


def test_assign_dual_long_queue_above_threshold(tmp_path: Path) -> None:
    config = _cfg_dual(tmp_path / "t.csv")
    queue_class, window = _assign_queue_and_window(SHORT_QUEUE_THRESHOLD + 1, config)
    assert queue_class == "long"
    assert window == 8640


def test_short_class_receives_strictly_smaller_window_than_long_class(
    tmp_path: Path,
) -> None:
    """Short class gets a strictly smaller waiting_window_ticks than long class — confirms short tasks escalate to on-demand sooner under capacity pressure."""
    config = _cfg_dual(tmp_path / "t.csv")
    short_window = _assign_queue_and_window(SHORT_QUEUE_THRESHOLD - 1, config)[1]
    long_window = _assign_queue_and_window(SHORT_QUEUE_THRESHOLD, config)[1]
    assert short_window < long_window


def test_uniform_mode_window_independent_of_duration(tmp_path: Path) -> None:
    """In uniform mode every task receives the same window regardless of duration."""
    config = _cfg_uniform(tmp_path / "t.csv")
    windows = {
        _assign_queue_and_window(d, config)[1]
        for d in (100, SHORT_QUEUE_THRESHOLD, SHORT_QUEUE_THRESHOLD * 10)
    }
    assert windows == {4320}


# ---------------------------------------------------------------------------
# load_tasks — end-to-end
# ---------------------------------------------------------------------------


def test_load_tasks_returns_task_objects(tmp_path: Path) -> None:
    path = _write_csv(tmp_path, _VALID_CSV)
    tasks = load_tasks(_make_config(path))
    assert all(isinstance(t, Task) for t in tasks)


def test_load_tasks_filters_short_tasks(tmp_path: Path) -> None:
    path = _write_csv(tmp_path, _VALID_CSV)
    tasks = load_tasks(_make_config(path))
    # Row 3 (59 ticks) filtered; 3 tasks remain
    assert len(tasks) == 3


def test_load_tasks_all_fields_populated(tmp_path: Path) -> None:
    path = _write_csv(tmp_path, _VALID_CSV)
    tasks = load_tasks(_make_config(path))
    for t in tasks:
        assert t.task_id >= 0
        assert t.arrival_tick >= 0
        assert t.duration_ticks >= MIN_DURATION_TICKS
        assert t.cpus > 0
        assert t.waiting_window_ticks > 0
        assert t.queue_class in ("short", "long", "uniform")
        assert t.duration_class in ("0-2h", "2-6h", "6-12h", "12h+")
        assert t.resource_class in ("small", "medium", "large")


def test_load_tasks_small_fixture(tmp_path: Path) -> None:
    """small-ricc-input.csv has 1 row; load_tasks must return exactly 1 Task."""
    path = Path("data/small-ricc-input.csv")
    tasks = load_tasks(_make_config(path))
    assert len(tasks) == 1
    t = tasks[0]
    # arrival_time=0.0 → arrival_tick=0; length=6302.0 → duration_ticks=1260
    assert t.arrival_tick == 0
    assert t.duration_ticks == int(6302.0 / TICK_SECONDS)


# ---------------------------------------------------------------------------
# load_tasks — task windowing
# ---------------------------------------------------------------------------


def _make_windowed_config(
    task_path: Path,
    task_start_tick: int = 0,
    task_window_ticks: int = 0,
) -> SimulationConfig:
    return SimulationConfig(
        carbon_trace_path=Path("data/snapshots_2026-02-10_GB-2025-5_minute.csv"),
        task_trace_path=task_path,
        carbon_start_hour=0,
        carbon_window_hours=0,
        waiting_times=(4320,),
        policy_name="baseline",
        output_dir=Path("."),
        verbose=False,
        random_seed=0,
        tick_seconds=5,
        task_start_tick=task_start_tick,
        task_window_ticks=task_window_ticks,
    )


def test_load_tasks_default_window_loads_all(tmp_path: Path) -> None:
    """task_start_tick=0, task_window_ticks=0 (defaults) loads all tasks."""
    path = _write_csv(tmp_path, _VALID_CSV)
    # _VALID_CSV has 4 rows; row 3 (295 s → 59 ticks) is filtered by MIN_DURATION_TICKS.
    tasks = load_tasks(_make_windowed_config(path))
    assert len(tasks) == 3


def test_load_tasks_start_tick_filters_early_arrivals(tmp_path: Path) -> None:
    """task_start_tick=100 excludes tasks arriving before tick 100."""
    # First row has arrival_time=0.0 → arrival_tick=0 (excluded).
    # Second row: 100.0 s → 20 ticks (excluded, arrival_tick=20 < 100).
    # Third row: 200.0 s → 40 ticks (excluded).
    path = _write_csv(tmp_path, _VALID_CSV)
    tasks = load_tasks(_make_windowed_config(path, task_start_tick=100))
    assert len(tasks) == 0


def test_load_tasks_window_ticks_excludes_late_arrivals(tmp_path: Path) -> None:
    """task_window_ticks=25 with start=0 keeps only tasks arriving < tick 25."""
    # Row 0: arrival_tick=0 (kept); Row 1: 20 ticks (kept); Row 2: 40 ticks (excluded).
    path = _write_csv(tmp_path, _VALID_CSV)
    tasks = load_tasks(
        _make_windowed_config(path, task_start_tick=0, task_window_ticks=25)
    )
    # Row 0 (arrival=0, duration=1260 ticks ≥ 60) → kept.
    # Row 1 (arrival=20, duration=60 ticks = MIN_DURATION) → kept.
    # Row 2 (arrival=40) → excluded by window.
    # Row 3 (arrival=60, 59 ticks) → excluded by MIN_DURATION and window.
    assert len(tasks) == 2


def test_load_tasks_regression_no_flags_unchanged(tmp_path: Path) -> None:
    """Default config (no window flags) produces same result as before windowing."""
    path = _write_csv(tmp_path, _VALID_CSV)
    tasks_default = load_tasks(_make_config(path))
    tasks_windowed = load_tasks(_make_windowed_config(path))
    assert len(tasks_default) == len(tasks_windowed)
    assert all(d.task_id == w.task_id for d, w in zip(tasks_default, tasks_windowed))


def test_load_tasks_start_tick_normalises_arrival_ticks(tmp_path: Path) -> None:
    """task_start_tick > 0 shifts arrival_ticks so the window starts at tick 0."""
    # _VALID_CSV rows surviving task_start_tick=20 and MIN_DURATION_TICKS:
    #   Row 1: arrival_time=100 s → tick=20 (≥20, kept) → normalised to 0
    #   Row 2: arrival_time=200 s → tick=40 (≥20, kept) → normalised to 20
    #   Row 3: tick=60, duration=59 ticks — filtered by MIN_DURATION_TICKS
    path = _write_csv(tmp_path, _VALID_CSV)
    tasks = load_tasks(_make_windowed_config(path, task_start_tick=20))
    assert len(tasks) == 2
    assert tasks[0].arrival_tick == 0
    assert tasks[1].arrival_tick == 20


# ---------------------------------------------------------------------------
# instance_type column (CP10)
# ---------------------------------------------------------------------------


def test_load_tasks_defaults_instance_type_to_reserved_when_column_absent(
    tmp_path: Path,
) -> None:
    """A trace without instance_type column yields all-RESERVED tasks."""
    path = _write_csv(tmp_path, _VALID_CSV)
    tasks = load_tasks(_make_config(path))
    assert all(t.instance_type is InstanceType.RESERVED for t in tasks)


def test_load_tasks_reads_instance_type_column(tmp_path: Path) -> None:
    csv = textwrap.dedent(
        """\
        arrival_time,length,cpus,instance_type
        0.0,6300.0,1,reserved
        100.0,6300.0,2,on_demand
        200.0,6300.0,4,spot
    """
    )
    path = _write_csv(tmp_path, csv)
    tasks = load_tasks(_make_config(path))
    assert [t.instance_type for t in tasks] == [
        InstanceType.RESERVED,
        InstanceType.ON_DEMAND,
        InstanceType.SPOT,
    ]


def test_load_tasks_instance_type_values_are_case_and_whitespace_tolerant(
    tmp_path: Path,
) -> None:
    csv = textwrap.dedent(
        """\
        arrival_time,length,cpus,instance_type
        0.0,6300.0,1,RESERVED
        100.0,6300.0,2, On_Demand
        200.0,6300.0,4,SPOT
    """
    )
    path = _write_csv(tmp_path, csv)
    tasks = load_tasks(_make_config(path))
    assert [t.instance_type for t in tasks] == [
        InstanceType.RESERVED,
        InstanceType.ON_DEMAND,
        InstanceType.SPOT,
    ]


def test_load_tasks_rejects_unknown_instance_type(tmp_path: Path) -> None:
    csv = textwrap.dedent(
        """\
        arrival_time,length,cpus,instance_type
        0.0,6300.0,1,reserved
        100.0,6300.0,2,premium
    """
    )
    path = _write_csv(tmp_path, csv)
    with pytest.raises(ValueError, match="instance_type"):
        load_tasks(_make_config(path))


# ---------------------------------------------------------------------------
# load_tasks — instance-mix override (Inc 3)
# ---------------------------------------------------------------------------


def test_mix_override_deterministic_same_seed(tmp_path: Path) -> None:
    path = _write_csv(tmp_path, _VALID_CSV)
    mix = InstanceMix(reserved_frac=0.5, on_demand_frac=0.3, spot_frac=0.2)
    tasks_a = load_tasks(_make_config(path), mix=mix, seed=7)
    tasks_b = load_tasks(_make_config(path), mix=mix, seed=7)
    assert [t.instance_type for t in tasks_a] == [t.instance_type for t in tasks_b]


def test_mix_override_observed_fractions_within_tolerance(tmp_path: Path) -> None:
    n = 10_000
    rows = "\n".join("0.0,600.0,1" for _ in range(n))
    path = _write_csv(tmp_path, f"arrival_time,length,cpus\n{rows}\n")
    mix = InstanceMix(reserved_frac=0.6, on_demand_frac=0.3, spot_frac=0.1)
    tasks = load_tasks(_make_config(path), mix=mix, seed=42)
    assert len(tasks) == n
    n_reserved = sum(1 for t in tasks if t.instance_type is InstanceType.RESERVED)
    n_on_demand = sum(1 for t in tasks if t.instance_type is InstanceType.ON_DEMAND)
    n_spot = sum(1 for t in tasks if t.instance_type is InstanceType.SPOT)
    assert abs(n_reserved / n - 0.6) < 0.02
    assert abs(n_on_demand / n - 0.3) < 0.02
    assert abs(n_spot / n - 0.1) < 0.02


def test_mix_none_preserves_csv_instance_type_column(tmp_path: Path) -> None:
    csv = textwrap.dedent(
        """\
        arrival_time,length,cpus,instance_type
        0.0,6300.0,1,reserved
        100.0,6300.0,2,on_demand
        200.0,6300.0,4,spot
    """
    )
    path = _write_csv(tmp_path, csv)
    tasks = load_tasks(_make_config(path), mix=None, seed=0)
    assert [t.instance_type for t in tasks] == [
        InstanceType.RESERVED,
        InstanceType.ON_DEMAND,
        InstanceType.SPOT,
    ]


def test_mix_none_no_column_defaults_to_reserved(tmp_path: Path) -> None:
    path = _write_csv(tmp_path, _VALID_CSV)
    tasks = load_tasks(_make_config(path), mix=None, seed=0)
    assert all(t.instance_type is InstanceType.RESERVED for t in tasks)
