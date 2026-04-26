"""Tests for src/models.py — dataclass construction, immutability, and invariants."""

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from src.models import (
    INSTANCE_TYPE_PRICES,
    RESERVED_PRICE_PER_CPU_HOUR,
    ON_DEMAND_PRICE_PER_CPU_HOUR,
    SHORT_QUEUE_THRESHOLD,
    SPOT_DISCOUNT_FACTOR,
    TICK_SECONDS,
    TICKS_PER_HOUR,
    CarbonTrace,
    CarbonWindow,
    ExperimentConfig,
    ExperimentResults,
    InstanceMix,
    InstanceType,
    ScheduleDecision,
    SimulationConfig,
    SimulationSummary,
    Task,
    TaskResult,
    TaskWindow,
)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------


def test_tick_seconds_value():
    assert TICK_SECONDS == 5


def test_ticks_per_hour_value():
    assert TICKS_PER_HOUR == 720


def test_ticks_per_hour_consistent_with_tick_seconds():
    assert TICKS_PER_HOUR == 3600 // TICK_SECONDS


def test_short_queue_threshold_value():
    assert SHORT_QUEUE_THRESHOLD == 1440


def test_short_queue_threshold_equals_two_hours():
    assert SHORT_QUEUE_THRESHOLD == 2 * TICKS_PER_HOUR


def test_pricing_constants_positive():
    assert RESERVED_PRICE_PER_CPU_HOUR > 0
    assert ON_DEMAND_PRICE_PER_CPU_HOUR > 0
    assert SPOT_DISCOUNT_FACTOR > 0


def test_on_demand_more_expensive_than_reserved():
    assert ON_DEMAND_PRICE_PER_CPU_HOUR > RESERVED_PRICE_PER_CPU_HOUR


def test_spot_discount_factor_less_than_one():
    assert SPOT_DISCOUNT_FACTOR < 1.0


# ---------------------------------------------------------------------------
# InstanceType enum and price lookup
# ---------------------------------------------------------------------------


def test_instance_type_members():
    assert {m.name for m in InstanceType} == {"RESERVED", "ON_DEMAND", "SPOT"}


def test_instance_type_values_are_stable_strings():
    assert InstanceType.RESERVED.value == "reserved"
    assert InstanceType.ON_DEMAND.value == "on_demand"
    assert InstanceType.SPOT.value == "spot"


def test_instance_type_prices_reserved_matches_constant():
    assert INSTANCE_TYPE_PRICES[InstanceType.RESERVED] == RESERVED_PRICE_PER_CPU_HOUR


def test_instance_type_prices_on_demand_matches_constant():
    assert INSTANCE_TYPE_PRICES[InstanceType.ON_DEMAND] == ON_DEMAND_PRICE_PER_CPU_HOUR


def test_instance_type_prices_spot_applies_discount():
    expected = ON_DEMAND_PRICE_PER_CPU_HOUR * (1.0 - SPOT_DISCOUNT_FACTOR)
    assert INSTANCE_TYPE_PRICES[InstanceType.SPOT] == pytest.approx(expected)


def test_instance_type_prices_spot_cheaper_than_on_demand():
    assert (
        INSTANCE_TYPE_PRICES[InstanceType.SPOT]
        < INSTANCE_TYPE_PRICES[InstanceType.ON_DEMAND]
    )


def test_instance_type_prices_reserved_cheapest():
    reserved = INSTANCE_TYPE_PRICES[InstanceType.RESERVED]
    assert reserved < INSTANCE_TYPE_PRICES[InstanceType.ON_DEMAND]
    assert reserved < INSTANCE_TYPE_PRICES[InstanceType.SPOT]


def test_instance_type_prices_covers_every_member():
    assert set(INSTANCE_TYPE_PRICES.keys()) == set(InstanceType)


# ---------------------------------------------------------------------------
# InstanceMix
# ---------------------------------------------------------------------------


def test_instance_mix_constructs_when_fractions_sum_exactly_to_one():
    mix = InstanceMix(reserved_frac=0.5, on_demand_frac=0.3, spot_frac=0.2)
    assert mix.reserved_frac == pytest.approx(0.5)
    assert mix.on_demand_frac == pytest.approx(0.3)
    assert mix.spot_frac == pytest.approx(0.2)


def test_instance_mix_constructs_when_fractions_sum_within_tolerance():
    # 0.333333 + 0.333333 + 0.333334 = 1.000000 within 1e-6.
    mix = InstanceMix(
        reserved_frac=0.333333, on_demand_frac=0.333333, spot_frac=0.333334
    )
    assert mix.reserved_frac == pytest.approx(0.333333)
    assert mix.on_demand_frac == pytest.approx(0.333333)
    assert mix.spot_frac == pytest.approx(0.333334)


def test_instance_mix_rejects_fractions_not_summing_to_one():
    with pytest.raises(ValueError, match="sum to 1.0"):
        InstanceMix(reserved_frac=0.5, on_demand_frac=0.5, spot_frac=0.5)


def test_instance_mix_rejects_out_of_range_fractions():
    with pytest.raises(ValueError, match=r"\[0\.0, 1\.0\]"):
        InstanceMix(reserved_frac=-0.1, on_demand_frac=0.5, spot_frac=0.6)
    with pytest.raises(ValueError, match=r"\[0\.0, 1\.0\]"):
        InstanceMix(reserved_frac=1.5, on_demand_frac=-0.25, spot_frac=-0.25)


# ---------------------------------------------------------------------------
# Task
# ---------------------------------------------------------------------------


def _make_task(**overrides) -> Task:
    defaults = dict(
        task_id=1,
        arrival_tick=0,
        duration_ticks=600,
        cpus=4,
        waiting_window_ticks=4320,
        queue_class="short",
        duration_class="0-2h",
        resource_class="medium",
    )
    defaults.update(overrides)
    return Task(**defaults)


def test_task_construction():
    t = _make_task()
    assert t.task_id == 1
    assert t.arrival_tick == 0
    assert t.duration_ticks == 600
    assert t.cpus == 4
    assert t.waiting_window_ticks == 4320
    assert t.queue_class == "short"
    assert t.duration_class == "0-2h"
    assert t.resource_class == "medium"


def test_task_is_frozen():
    t = _make_task()
    with pytest.raises(dataclasses.FrozenInstanceError):
        t.task_id = 99  # type: ignore[misc]


def test_task_queue_class_values():
    for qc in ("short", "long", "uniform"):
        t = _make_task(queue_class=qc)
        assert t.queue_class == qc


def test_task_duration_class_values():
    for dc in ("0-2h", "2-6h", "6-12h", "12h+"):
        t = _make_task(duration_class=dc)
        assert t.duration_class == dc


def test_task_resource_class_values():
    for rc in ("small", "medium", "large"):
        t = _make_task(resource_class=rc)
        assert t.resource_class == rc


def test_task_instance_type_default_is_reserved():
    t = _make_task()
    assert t.instance_type is InstanceType.RESERVED


def test_task_instance_type_accepts_every_member():
    for it in InstanceType:
        t = _make_task(instance_type=it)
        assert t.instance_type is it


def test_task_zero_arrival_tick():
    t = _make_task(arrival_tick=0)
    assert t.arrival_tick == 0


def test_task_large_duration():
    t = _make_task(duration_ticks=8640, duration_class="12h+", queue_class="long")
    assert t.duration_ticks == 8640


# ---------------------------------------------------------------------------
# CarbonTrace
# ---------------------------------------------------------------------------


def _make_carbon_trace(**overrides) -> CarbonTrace:
    source = np.array([0.1, 0.2, 0.3, 0.4], dtype=float)
    # Expand: each source value replicated across `reps` ticks and divided
    # by `reps` so the sum across each block recovers the original.
    reps = 4
    tick_intensities = np.repeat(source / reps, reps)
    defaults = dict(
        name="test-trace",
        source_intensities=source,
        tick_intensities=tick_intensities,
        start_index=0,
        ticks_per_hour=reps,
    )
    defaults.update(overrides)
    return CarbonTrace(**defaults)


def test_carbon_trace_construction():
    ct = _make_carbon_trace()
    assert ct.name == "test-trace"
    assert ct.start_index == 0
    assert ct.ticks_per_hour == 4
    assert len(ct.source_intensities) == 4
    assert len(ct.tick_intensities) == 16  # 4 blocks * 4 ticks/block


def test_carbon_trace_is_not_frozen():
    # CarbonTrace is a regular (mutable) dataclass because np.ndarray is not hashable.
    ct = _make_carbon_trace()
    ct.name = "modified"
    assert ct.name == "modified"


def test_carbon_trace_subtrace_correct_slice():
    ct = _make_carbon_trace()
    sub = ct.subtrace(start_tick=0, length=4)
    np.testing.assert_array_equal(sub, ct.tick_intensities[0:4])


def test_carbon_trace_subtrace_is_view():
    ct = _make_carbon_trace()
    sub = ct.subtrace(start_tick=4, length=4)
    assert sub.base is ct.tick_intensities or np.shares_memory(sub, ct.tick_intensities)


def test_carbon_trace_subtrace_mid_window():
    ct = _make_carbon_trace()
    sub = ct.subtrace(start_tick=4, length=8)
    np.testing.assert_array_equal(sub, ct.tick_intensities[4:12])


def test_carbon_trace_intensity_at_returns_scalar():
    ct = _make_carbon_trace()
    val = ct.intensity_at(0)
    assert isinstance(val, float)


def test_carbon_trace_intensity_at_correct_value():
    ct = _make_carbon_trace()
    # First tick should be hourly[0] / ticks_per_hour = 0.1 / 4 = 0.025
    assert ct.intensity_at(0) == pytest.approx(0.025)


def test_carbon_trace_total_carbon_formula():
    ct = _make_carbon_trace()
    # total_carbon = sum(tick_intensities[0:4]) * cpus
    # = (0.1/4 * 4) * 2 = 0.1 * 2 = 0.2
    result = ct.total_carbon(start_tick=0, duration_ticks=4, cpus=2)
    assert result == pytest.approx(0.2)


def test_carbon_trace_total_carbon_single_tick():
    ct = _make_carbon_trace()
    result = ct.total_carbon(start_tick=0, duration_ticks=1, cpus=1)
    assert result == pytest.approx(ct.intensity_at(0))


def test_carbon_trace_total_carbon_multi_cpu():
    ct = _make_carbon_trace()
    result_1 = ct.total_carbon(start_tick=0, duration_ticks=4, cpus=1)
    result_4 = ct.total_carbon(start_tick=0, duration_ticks=4, cpus=4)
    assert result_4 == pytest.approx(result_1 * 4)


# ---------------------------------------------------------------------------
# ScheduleDecision
# ---------------------------------------------------------------------------


def _make_decision(**overrides) -> ScheduleDecision:
    defaults = dict(
        start_offset=0,
        estimated_carbon=0.5,
        policy_name="baseline",
        reason="immediate execution",
        candidates_evaluated=1,
        best_alternative_carbon=None,
    )
    defaults.update(overrides)
    return ScheduleDecision(**defaults)


def test_schedule_decision_construction():
    d = _make_decision()
    assert d.start_offset == 0
    assert d.estimated_carbon == pytest.approx(0.5)
    assert d.policy_name == "baseline"
    assert d.reason == "immediate execution"
    assert d.candidates_evaluated == 1
    assert d.best_alternative_carbon is None


def test_schedule_decision_is_frozen():
    d = _make_decision()
    with pytest.raises(dataclasses.FrozenInstanceError):
        d.start_offset = 10  # type: ignore[misc]


def test_schedule_decision_best_alternative_none():
    d = _make_decision(best_alternative_carbon=None)
    assert d.best_alternative_carbon is None


def test_schedule_decision_best_alternative_float():
    d = _make_decision(best_alternative_carbon=0.8)
    assert d.best_alternative_carbon == pytest.approx(0.8)


def test_schedule_decision_nonzero_offset():
    d = _make_decision(start_offset=144, candidates_evaluated=10)
    assert d.start_offset == 144
    assert d.candidates_evaluated == 10


# ---------------------------------------------------------------------------
# SimulationConfig
# ---------------------------------------------------------------------------


def _make_config(**overrides) -> SimulationConfig:
    defaults = dict(
        carbon_trace_path=Path("/data/carbon.csv"),
        task_trace_path=Path("/data/tasks.csv"),
        carbon_start_hour=0,
        carbon_window_hours=720,
        waiting_times=(4320, 17280),
        policy_name="baseline",
        output_dir=Path("/out"),
        verbose=False,
        random_seed=42,
        tick_seconds=5,
    )
    defaults.update(overrides)
    return SimulationConfig(**defaults)


def test_simulation_config_construction():
    cfg = _make_config()
    assert cfg.carbon_trace_path == Path("/data/carbon.csv")
    assert cfg.carbon_window_hours == 720
    assert cfg.waiting_times == (4320, 17280)
    assert cfg.policy_name == "baseline"
    assert cfg.random_seed == 42
    assert cfg.tick_seconds == 5


def test_simulation_config_is_frozen():
    cfg = _make_config()
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.policy_name = "lowest"  # type: ignore[misc]


def test_simulation_config_uniform_waiting_times():
    cfg = _make_config(waiting_times=(17280,))
    assert len(cfg.waiting_times) == 1


def test_simulation_config_price_defaults_match_constants():
    cfg = _make_config()
    assert cfg.price_reserved == RESERVED_PRICE_PER_CPU_HOUR
    assert cfg.price_on_demand == ON_DEMAND_PRICE_PER_CPU_HOUR
    assert cfg.price_spot == pytest.approx(
        ON_DEMAND_PRICE_PER_CPU_HOUR * (1.0 - SPOT_DISCOUNT_FACTOR)
    )


def test_simulation_config_price_defaults_match_lookup():
    from src.models import INSTANCE_TYPE_PRICES, InstanceType as IT

    cfg = _make_config()
    assert cfg.price_reserved == INSTANCE_TYPE_PRICES[IT.RESERVED]
    assert cfg.price_on_demand == INSTANCE_TYPE_PRICES[IT.ON_DEMAND]
    assert cfg.price_spot == pytest.approx(INSTANCE_TYPE_PRICES[IT.SPOT])


def test_simulation_config_price_overrides_respected():
    cfg = _make_config(price_reserved=0.01, price_on_demand=0.02, price_spot=0.005)
    assert cfg.price_reserved == 0.01
    assert cfg.price_on_demand == 0.02
    assert cfg.price_spot == 0.005


def test_simulation_config_dual_waiting_times():
    cfg = _make_config(waiting_times=(4320, 17280))
    assert len(cfg.waiting_times) == 2
    assert cfg.waiting_times[0] == 4320
    assert cfg.waiting_times[1] == 17280


def test_simulation_config_source_resolution_minutes_default():
    cfg = _make_config()
    assert cfg.source_resolution_minutes == 5


def test_simulation_config_source_resolution_minutes_explicit_five():
    cfg = _make_config(source_resolution_minutes=5)
    assert cfg.source_resolution_minutes == 5


@pytest.mark.parametrize("bad_value", [0, 1, 4, 6, 15, 30, 60])
def test_simulation_config_rejects_non_five_resolution(bad_value):
    with pytest.raises(ValueError, match="source_resolution_minutes must be 5"):
        _make_config(source_resolution_minutes=bad_value)


def test_simulation_config_preemption_rate_default_and_override():
    default_cfg = _make_config()
    assert default_cfg.preemption_rate_per_hour == 0.0
    override_cfg = _make_config(preemption_rate_per_hour=0.05)
    assert override_cfg.preemption_rate_per_hour == pytest.approx(0.05)
    with pytest.raises(ValueError, match="preemption_rate_per_hour"):
        _make_config(preemption_rate_per_hour=-0.01)


def test_simulation_config_capacity_defaults():
    cfg = _make_config()
    assert cfg.reserved_cpu_capacity == 0
    assert cfg.on_demand_cpu_per_instance == 16
    assert cfg.on_demand_min_uptime_ticks == 720
    assert cfg.spot_cpu_capacity == 0


def test_simulation_config_capacity_overrides():
    cfg = _make_config(
        reserved_cpu_capacity=64,
        on_demand_cpu_per_instance=32,
        on_demand_min_uptime_ticks=360,
        spot_cpu_capacity=16,
    )
    assert cfg.reserved_cpu_capacity == 64
    assert cfg.on_demand_cpu_per_instance == 32
    assert cfg.on_demand_min_uptime_ticks == 360
    assert cfg.spot_cpu_capacity == 16


def test_simulation_config_negative_reserved_capacity_raises():
    with pytest.raises(ValueError, match="reserved_cpu_capacity"):
        _make_config(reserved_cpu_capacity=-1)


def test_simulation_config_zero_on_demand_cpu_raises():
    with pytest.raises(ValueError, match="on_demand_cpu_per_instance"):
        _make_config(on_demand_cpu_per_instance=0)


def test_simulation_config_negative_on_demand_min_uptime_raises():
    with pytest.raises(ValueError, match="on_demand_min_uptime_ticks"):
        _make_config(on_demand_min_uptime_ticks=-1)


def test_simulation_config_negative_spot_capacity_raises():
    with pytest.raises(ValueError, match="spot_cpu_capacity"):
        _make_config(spot_cpu_capacity=-1)


# ---------------------------------------------------------------------------
# TaskResult
# ---------------------------------------------------------------------------


def _make_task_result(**overrides) -> TaskResult:
    defaults = dict(
        task_id=1,
        arrival_tick=100,
        scheduled_tick=100,
        actual_start_tick=100,
        finish_tick=700,
        duration_ticks=600,
        cpus=4,
        carbon_cost=1.23,
        money_cost=0.05,
        delay_ticks=0,
        policy_name="baseline",
        decision_reason="immediate execution",
        queue_class="short",
    )
    defaults.update(overrides)
    return TaskResult(**defaults)


def test_task_result_construction():
    r = _make_task_result()
    assert r.task_id == 1
    assert r.arrival_tick == 100
    assert r.scheduled_tick == 100
    assert r.actual_start_tick == 100
    assert r.finish_tick == 700
    assert r.duration_ticks == 600
    assert r.cpus == 4
    assert r.carbon_cost == pytest.approx(1.23)
    assert r.money_cost == pytest.approx(0.05)
    assert r.delay_ticks == 0


def test_task_result_is_frozen():
    r = _make_task_result()
    with pytest.raises(dataclasses.FrozenInstanceError):
        r.carbon_cost = 9.99  # type: ignore[misc]


def test_task_result_nonzero_delay():
    r = _make_task_result(
        scheduled_tick=244,
        actual_start_tick=244,
        finish_tick=844,
        delay_ticks=144,
    )
    assert r.delay_ticks == 144


def test_task_result_finish_tick_consistent():
    r = _make_task_result(actual_start_tick=200, duration_ticks=300, finish_tick=500)
    assert r.finish_tick == r.actual_start_tick + r.duration_ticks


def test_task_result_defaults_decision_bookkeeping():
    r = _make_task_result()
    assert r.candidates_evaluated == 1
    assert r.best_alternative_carbon is None


def test_task_result_accepts_decision_bookkeeping():
    r = _make_task_result(candidates_evaluated=17, best_alternative_carbon=2.34)
    assert r.candidates_evaluated == 17
    assert r.best_alternative_carbon == pytest.approx(2.34)


def test_task_result_bookkeeping_frozen():
    r = _make_task_result(candidates_evaluated=5, best_alternative_carbon=0.9)
    with pytest.raises(dataclasses.FrozenInstanceError):
        r.candidates_evaluated = 99  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        r.best_alternative_carbon = None  # type: ignore[misc]


def test_task_result_capacity_fields_defaults():
    r = _make_task_result()
    assert r.actual_instance_type == InstanceType.RESERVED
    assert r.capacity_wait_ticks == 0
    assert r.waited_for_capacity is False
    assert r.triggered_on_demand_provision is False


def test_task_result_capacity_fields_overrides():
    r = _make_task_result(
        actual_instance_type=InstanceType.ON_DEMAND,
        capacity_wait_ticks=12,
        waited_for_capacity=True,
        triggered_on_demand_provision=True,
    )
    assert r.actual_instance_type == InstanceType.ON_DEMAND
    assert r.capacity_wait_ticks == 12
    assert r.waited_for_capacity is True
    assert r.triggered_on_demand_provision is True


def test_task_result_legacy_constructor_unchanged():
    """TaskResult constructed without new fields gets safe defaults."""
    r = TaskResult(
        task_id=99,
        arrival_tick=0,
        scheduled_tick=0,
        actual_start_tick=0,
        finish_tick=600,
        duration_ticks=600,
        cpus=2,
        carbon_cost=0.5,
        money_cost=0.02,
        delay_ticks=0,
        policy_name="baseline",
        decision_reason="immediate",
        queue_class="short",
    )
    assert r.actual_instance_type == InstanceType.RESERVED
    assert r.capacity_wait_ticks == 0
    assert r.waited_for_capacity is False
    assert r.triggered_on_demand_provision is False


# ---------------------------------------------------------------------------
# SimulationSummary
# ---------------------------------------------------------------------------


def _make_summary(**overrides) -> SimulationSummary:
    cfg = _make_config()
    defaults = dict(
        total_carbon=42.0,
        total_cost=1.5,
        tasks_executed=100,
        tasks_filtered=5,
        simulation_start_tick=0,
        simulation_end_tick=50000,
        mean_delay_ticks=72.0,
        max_delay_ticks=720,
        policy_name="baseline",
        config=cfg,
    )
    defaults.update(overrides)
    return SimulationSummary(**defaults)


def test_simulation_summary_construction():
    s = _make_summary()
    assert s.total_carbon == pytest.approx(42.0)
    assert s.total_cost == pytest.approx(1.5)
    assert s.tasks_executed == 100
    assert s.tasks_filtered == 5
    assert s.simulation_start_tick == 0
    assert s.simulation_end_tick == 50000
    assert s.mean_delay_ticks == pytest.approx(72.0)
    assert s.max_delay_ticks == 720
    assert s.policy_name == "baseline"


def test_simulation_summary_is_frozen():
    s = _make_summary()
    with pytest.raises(dataclasses.FrozenInstanceError):
        s.total_carbon = 0.0  # type: ignore[misc]


def test_simulation_summary_config_field_is_simulation_config():
    s = _make_summary()
    assert isinstance(s.config, SimulationConfig)


def test_simulation_summary_config_field_values():
    cfg = _make_config(policy_name="lowest", random_seed=7)
    s = _make_summary(config=cfg, policy_name="lowest")
    assert s.config.policy_name == "lowest"
    assert s.config.random_seed == 7


def test_simulation_summary_zero_tasks():
    s = _make_summary(
        tasks_executed=0, tasks_filtered=0, total_carbon=0.0, total_cost=0.0
    )
    assert s.tasks_executed == 0
    assert s.total_carbon == pytest.approx(0.0)


def test_simulation_summary_capacity_fields_defaults():
    s = _make_summary()
    assert s.on_demand_provisions == 0
    assert s.on_demand_decommissions == 0
    assert s.on_demand_peak_instances == 0
    assert s.tasks_forced_to_on_demand == 0
    assert s.tasks_queued_for_capacity == 0
    assert s.capacity_wait_ticks_mean == pytest.approx(0.0)


def test_simulation_summary_capacity_fields_overrides():
    s = _make_summary(
        on_demand_provisions=5,
        on_demand_decommissions=3,
        on_demand_peak_instances=4,
        tasks_forced_to_on_demand=2,
        tasks_queued_for_capacity=10,
        capacity_wait_ticks_mean=7.5,
    )
    assert s.on_demand_provisions == 5
    assert s.on_demand_decommissions == 3
    assert s.on_demand_peak_instances == 4
    assert s.tasks_forced_to_on_demand == 2
    assert s.tasks_queued_for_capacity == 10
    assert s.capacity_wait_ticks_mean == pytest.approx(7.5)


# ---------------------------------------------------------------------------
# CarbonWindow
# ---------------------------------------------------------------------------


def test_carbon_window_construction():
    cw = CarbonWindow(start_hour=4536, window_hours=168)
    assert cw.start_hour == 4536
    assert cw.window_hours == 168


def test_carbon_window_zero_start_hour():
    cw = CarbonWindow(start_hour=0, window_hours=168)
    assert cw.start_hour == 0


def test_carbon_window_is_frozen():
    cw = CarbonWindow(start_hour=0, window_hours=168)
    with pytest.raises(dataclasses.FrozenInstanceError):
        cw.start_hour = 1  # type: ignore[misc]


def test_carbon_window_negative_start_hour_raises():
    with pytest.raises(ValueError, match="start_hour"):
        CarbonWindow(start_hour=-1, window_hours=168)


def test_carbon_window_zero_window_hours_raises():
    with pytest.raises(ValueError, match="window_hours"):
        CarbonWindow(start_hour=0, window_hours=0)


def test_carbon_window_negative_window_hours_raises():
    with pytest.raises(ValueError, match="window_hours"):
        CarbonWindow(start_hour=0, window_hours=-10)


# ---------------------------------------------------------------------------
# TaskWindow
# ---------------------------------------------------------------------------


def test_task_window_construction(tmp_path):
    p = tmp_path / "tasks.csv"
    p.write_text("id,arrival\n1,100\n")
    tw = TaskWindow(path=p, start_tick=604800, window_ticks=120960)
    assert tw.path == p
    assert tw.start_tick == 604800
    assert tw.window_ticks == 120960


def test_task_window_is_frozen(tmp_path):
    p = tmp_path / "tasks.csv"
    p.write_text("id,arrival\n1,100\n")
    tw = TaskWindow(path=p, start_tick=0, window_ticks=100)
    with pytest.raises(dataclasses.FrozenInstanceError):
        tw.start_tick = 1  # type: ignore[misc]


def test_task_window_missing_path_raises():
    with pytest.raises(ValueError, match="does not exist"):
        TaskWindow(
            path=Path("/nonexistent/path/tasks.csv"), start_tick=0, window_ticks=100
        )


def test_task_window_negative_start_tick_raises(tmp_path):
    p = tmp_path / "tasks.csv"
    p.write_text("id,arrival\n1,100\n")
    with pytest.raises(ValueError, match="start_tick"):
        TaskWindow(path=p, start_tick=-1, window_ticks=100)


def test_task_window_zero_window_ticks_raises(tmp_path):
    p = tmp_path / "tasks.csv"
    p.write_text("id,arrival\n1,100\n")
    with pytest.raises(ValueError, match="window_ticks"):
        TaskWindow(path=p, start_tick=0, window_ticks=0)


def test_task_window_negative_window_ticks_raises(tmp_path):
    p = tmp_path / "tasks.csv"
    p.write_text("id,arrival\n1,100\n")
    with pytest.raises(ValueError, match="window_ticks"):
        TaskWindow(path=p, start_tick=0, window_ticks=-5)


# ---------------------------------------------------------------------------
# ExperimentConfig
# ---------------------------------------------------------------------------


def _make_experiment_config(tmp_path, **overrides):
    task_csv = tmp_path / "tasks.csv"
    task_csv.write_text("id,arrival\n1,100\n")
    defaults = dict(
        name="test_exp",
        description="unit test experiment",
        random_seed=42,
        carbon_trace_path=Path("/data/carbon.csv"),
        carbon_windows=(CarbonWindow(start_hour=0, window_hours=168),),
        task_traces=(TaskWindow(path=task_csv, start_tick=0, window_ticks=1000),),
        policies=("baseline",),
        waiting_times=("6x24",),
        output_dir=Path("/out/test_exp"),
        generate_charts=True,
    )
    defaults.update(overrides)
    return ExperimentConfig(**defaults)


def test_experiment_config_construction(tmp_path):
    cfg = _make_experiment_config(tmp_path)
    assert cfg.name == "test_exp"
    assert cfg.random_seed == 42
    assert len(cfg.carbon_windows) == 1
    assert len(cfg.task_traces) == 1
    assert cfg.policies == ("baseline",)
    assert cfg.waiting_times == ("6x24",)
    assert cfg.generate_charts is True


def test_experiment_config_generate_charts_default(tmp_path):
    task_csv = tmp_path / "tasks.csv"
    task_csv.write_text("id,arrival\n1,100\n")
    cfg = ExperimentConfig(
        name="x",
        description="d",
        random_seed=0,
        carbon_trace_path=Path("/data/carbon.csv"),
        carbon_windows=(CarbonWindow(start_hour=0, window_hours=168),),
        task_traces=(TaskWindow(path=task_csv, start_tick=0, window_ticks=100),),
        policies=("baseline",),
        waiting_times=("6x24",),
        output_dir=Path("/out"),
    )
    assert cfg.generate_charts is True


def test_experiment_config_is_frozen(tmp_path):
    cfg = _make_experiment_config(tmp_path)
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.name = "other"  # type: ignore[misc]


def test_experiment_config_empty_carbon_windows_raises(tmp_path):
    with pytest.raises(ValueError, match="carbon_windows"):
        _make_experiment_config(tmp_path, carbon_windows=())


def test_experiment_config_empty_task_traces_raises(tmp_path):
    with pytest.raises(ValueError, match="task_traces"):
        _make_experiment_config(tmp_path, task_traces=())


def test_experiment_config_empty_policies_raises(tmp_path):
    with pytest.raises(ValueError, match="policies"):
        _make_experiment_config(tmp_path, policies=())


def test_experiment_config_empty_waiting_times_raises(tmp_path):
    with pytest.raises(ValueError, match="waiting_times"):
        _make_experiment_config(tmp_path, waiting_times=())


# ---------------------------------------------------------------------------
# ExperimentResults
# ---------------------------------------------------------------------------


def _make_experiment_results(tmp_path, **overrides):
    cfg = _make_config()
    summary = _make_summary(config=cfg)
    run_entry = (cfg, summary, (_make_task_result(),))
    defaults = dict(
        name="test_exp",
        output_dir=tmp_path,
        runs=(run_entry,),
    )
    defaults.update(overrides)
    return ExperimentResults(**defaults)


def test_experiment_results_construction(tmp_path):
    er = _make_experiment_results(tmp_path)
    assert er.name == "test_exp"
    assert er.output_dir == tmp_path
    assert len(er.runs) == 1


def test_experiment_results_is_frozen(tmp_path):
    er = _make_experiment_results(tmp_path)
    with pytest.raises(dataclasses.FrozenInstanceError):
        er.name = "other"  # type: ignore[misc]


def test_experiment_results_empty_runs_raises(tmp_path):
    with pytest.raises(ValueError, match="runs"):
        _make_experiment_results(tmp_path, runs=())


def test_experiment_results_run_tuple_structure(tmp_path):
    er = _make_experiment_results(tmp_path)
    sim_cfg, summary, task_results = er.runs[0]
    assert isinstance(sim_cfg, SimulationConfig)
    assert isinstance(summary, SimulationSummary)
    assert len(task_results) == 1
