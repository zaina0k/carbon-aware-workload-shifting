"""Tests for src/capacity.py — CapacityPool unlimited-mode invariants."""

from pathlib import Path

import pytest

from src.capacity import CapacityPool, OnDemandInstance
from src.models import InstanceType, SimulationConfig, Task


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


def _make_config(**overrides) -> SimulationConfig:
    defaults = dict(
        carbon_trace_path=Path("/data/carbon.csv"),
        task_trace_path=Path("/data/tasks.csv"),
        carbon_start_hour=0,
        carbon_window_hours=168,
        waiting_times=(4320,),
        policy_name="baseline",
        output_dir=Path("/out"),
        verbose=False,
        random_seed=42,
        tick_seconds=5,
    )
    defaults.update(overrides)
    return SimulationConfig(**defaults)


def _make_task(**overrides) -> Task:
    defaults = dict(
        task_id=1,
        arrival_tick=0,
        duration_ticks=600,
        cpus=4,
        waiting_window_ticks=4320,
        queue_class="short",
        duration_class="0-2h",
        resource_class="small",
        instance_type=InstanceType.RESERVED,
    )
    defaults.update(overrides)
    return Task(**defaults)


def _unlimited_pool() -> CapacityPool:
    return CapacityPool(_make_config(reserved_cpu_capacity=0))


# ---------------------------------------------------------------------------
# OnDemandInstance dataclass
# ---------------------------------------------------------------------------


def test_on_demand_instance_construction():
    inst = OnDemandInstance(instance_id=0, cpu_capacity=16)
    assert inst.instance_id == 0
    assert inst.cpu_capacity == 16
    assert inst.cpus_used == 0
    assert inst.last_idle_tick is None


def test_on_demand_instance_field_overrides():
    inst = OnDemandInstance(
        instance_id=3, cpu_capacity=32, cpus_used=8, last_idle_tick=500
    )
    assert inst.cpus_used == 8
    assert inst.last_idle_tick == 500


def test_on_demand_instance_is_mutable():
    inst = OnDemandInstance(instance_id=0, cpu_capacity=16)
    inst.cpus_used = 4
    assert inst.cpus_used == 4


# ---------------------------------------------------------------------------
# CapacityPool — unlimited mode (reserved_cpu_capacity == 0)
# ---------------------------------------------------------------------------


def test_unlimited_pool_try_allocate_reserved_task():
    pool = _unlimited_pool()
    task = _make_task(instance_type=InstanceType.RESERVED)
    assert pool.try_allocate(task, current_tick=0) == InstanceType.RESERVED


def test_unlimited_pool_try_allocate_spot_task():
    pool = _unlimited_pool()
    task = _make_task(instance_type=InstanceType.SPOT)
    assert pool.try_allocate(task, current_tick=0) == InstanceType.SPOT


def test_unlimited_pool_try_allocate_on_demand_task():
    pool = _unlimited_pool()
    task = _make_task(instance_type=InstanceType.ON_DEMAND)
    assert pool.try_allocate(task, current_tick=0) == InstanceType.ON_DEMAND


def test_unlimited_pool_try_allocate_never_returns_none():
    pool = _unlimited_pool()
    for itype in InstanceType:
        task = _make_task(instance_type=itype, cpus=256)
        result = pool.try_allocate(task, current_tick=999)
        assert result is not None


def test_unlimited_pool_on_demand_active_count_stays_zero():
    pool = _unlimited_pool()
    for _ in range(10):
        pool.try_allocate(_make_task(), current_tick=0)
    assert pool.on_demand_active_count == 0


def test_unlimited_pool_total_provisions_stays_zero():
    pool = _unlimited_pool()
    for _ in range(10):
        pool.try_allocate(_make_task(), current_tick=0)
    assert pool.total_provisions == 0


def test_unlimited_pool_on_demand_peak_count_stays_zero():
    pool = _unlimited_pool()
    for _ in range(10):
        pool.try_allocate(_make_task(), current_tick=0)
    assert pool.on_demand_peak_count == 0


def test_unlimited_pool_total_decommissions_stays_zero():
    pool = _unlimited_pool()
    assert pool.total_decommissions == 0


def test_unlimited_pool_release_is_noop():
    pool = _unlimited_pool()
    pool.release(InstanceType.RESERVED, cpus=4, current_tick=100)
    assert pool.on_demand_active_count == 0
    assert pool.total_provisions == 0


def test_unlimited_pool_decommission_returns_zero():
    pool = _unlimited_pool()
    assert pool.decommission_idle_on_demand(current_tick=1000) == 0


# ---------------------------------------------------------------------------
# CapacityPool — constrained mode stubs raise NotImplementedError
# ---------------------------------------------------------------------------


def test_constrained_pool_try_allocate_raises():
    pool = CapacityPool(_make_config(reserved_cpu_capacity=32))
    with pytest.raises(NotImplementedError):
        pool.try_allocate(_make_task(), current_tick=0)


def test_constrained_pool_release_raises():
    pool = CapacityPool(_make_config(reserved_cpu_capacity=32))
    with pytest.raises(NotImplementedError):
        pool.release(InstanceType.RESERVED, cpus=4, current_tick=0)


def test_constrained_pool_decommission_raises():
    pool = CapacityPool(_make_config(reserved_cpu_capacity=32))
    with pytest.raises(NotImplementedError):
        pool.decommission_idle_on_demand(current_tick=1000)


def test_force_allocate_on_demand_always_raises():
    """force_allocate_on_demand is a stub until Increment 4 in all modes."""
    for capacity in (0, 32):
        pool = CapacityPool(_make_config(reserved_cpu_capacity=capacity))
        with pytest.raises(NotImplementedError):
            pool.force_allocate_on_demand(_make_task(), current_tick=0)
