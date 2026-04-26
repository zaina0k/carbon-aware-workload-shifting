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
# CapacityPool — constrained allocation (Increment 3)
# ---------------------------------------------------------------------------


def _constrained_pool(
    reserved: int = 32,
    spot: int = 8,
    on_demand_cpu: int = 16,
    on_demand_uptime: int = 720,
) -> CapacityPool:
    return CapacityPool(
        _make_config(
            reserved_cpu_capacity=reserved,
            spot_cpu_capacity=spot,
            on_demand_cpu_per_instance=on_demand_cpu,
            on_demand_min_uptime_ticks=on_demand_uptime,
        )
    )


def test_constrained_spot_first_priority():
    pool = _constrained_pool(reserved=32, spot=8)
    task = _make_task(cpus=4)
    result = pool.try_allocate(task, current_tick=0)
    assert result == InstanceType.SPOT


def test_constrained_spot_exhausted_falls_back_to_reserved():
    pool = _constrained_pool(reserved=32, spot=8)
    # Fill the SPOT pool (8 CPUs)
    pool.try_allocate(_make_task(cpus=8), current_tick=0)
    # Next allocation should land on RESERVED
    result = pool.try_allocate(_make_task(cpus=4), current_tick=0)
    assert result == InstanceType.RESERVED


def test_constrained_no_spot_pool_uses_reserved():
    pool = _constrained_pool(reserved=32, spot=0)
    result = pool.try_allocate(_make_task(cpus=4), current_tick=0)
    assert result == InstanceType.RESERVED


def test_constrained_both_exhausted_returns_none():
    pool = _constrained_pool(reserved=8, spot=4)
    pool.try_allocate(_make_task(cpus=4), current_tick=0)   # fills spot
    pool.try_allocate(_make_task(cpus=8), current_tick=0)   # fills reserved
    result = pool.try_allocate(_make_task(cpus=1), current_tick=0)
    assert result is None


def test_constrained_release_spot_frees_slot():
    pool = _constrained_pool(reserved=32, spot=4)
    pool.try_allocate(_make_task(cpus=4), current_tick=0)  # fills spot
    pool.release(InstanceType.SPOT, cpus=4, current_tick=10)
    result = pool.try_allocate(_make_task(cpus=4), current_tick=11)
    assert result == InstanceType.SPOT


def test_constrained_release_reserved_frees_slot():
    pool = _constrained_pool(reserved=4, spot=0)
    pool.try_allocate(_make_task(cpus=4), current_tick=0)  # fills reserved
    assert pool.try_allocate(_make_task(cpus=1), current_tick=1) is None
    pool.release(InstanceType.RESERVED, cpus=4, current_tick=10)
    result = pool.try_allocate(_make_task(cpus=4), current_tick=11)
    assert result == InstanceType.RESERVED


def test_constrained_release_on_demand_updates_last_idle_tick():
    pool = _constrained_pool()
    from src.capacity import OnDemandInstance
    inst = OnDemandInstance(instance_id=0, cpu_capacity=16, cpus_used=4)
    pool._on_demand_instances.append(inst)
    pool.release(InstanceType.ON_DEMAND, cpus=4, current_tick=500)
    assert inst.cpus_used == 0
    assert inst.last_idle_tick == 500


def test_constrained_release_on_demand_partial_no_idle_tick():
    pool = _constrained_pool()
    from src.capacity import OnDemandInstance
    inst = OnDemandInstance(instance_id=0, cpu_capacity=16, cpus_used=8)
    pool._on_demand_instances.append(inst)
    pool.release(InstanceType.ON_DEMAND, cpus=4, current_tick=500)
    assert inst.cpus_used == 4
    assert inst.last_idle_tick is None


def test_constrained_zero_cpu_task_allocates_without_consuming_capacity():
    pool = _constrained_pool(reserved=4, spot=0)
    result = pool.try_allocate(_make_task(cpus=0), current_tick=0)
    assert result == InstanceType.RESERVED
    # Full 4 CPUs still available
    result2 = pool.try_allocate(_make_task(cpus=4), current_tick=0)
    assert result2 == InstanceType.RESERVED


# ---------------------------------------------------------------------------
# CapacityPool — on-demand provisioning and decommission (Increment 4)
# ---------------------------------------------------------------------------


def test_force_allocate_provisions_instance():
    pool = _constrained_pool(reserved=0, spot=0)
    pool.force_allocate_on_demand(_make_task(cpus=4), current_tick=0)
    assert pool.total_provisions == 1
    assert pool.on_demand_active_count == 1


def test_force_allocate_instance_size_max_of_task_and_default():
    pool = _constrained_pool(on_demand_cpu=16)
    pool.force_allocate_on_demand(_make_task(cpus=4), current_tick=0)
    assert pool._on_demand_instances[0].cpu_capacity == 16  # default wins

    pool2 = _constrained_pool(on_demand_cpu=16)
    pool2.force_allocate_on_demand(_make_task(cpus=32), current_tick=0)
    assert pool2._on_demand_instances[0].cpu_capacity == 32  # task wins


def test_force_allocate_peak_count_is_historical_max():
    pool = _constrained_pool()
    pool.force_allocate_on_demand(_make_task(cpus=4), current_tick=0)
    pool.force_allocate_on_demand(_make_task(cpus=4), current_tick=0)
    pool.force_allocate_on_demand(_make_task(cpus=4), current_tick=0)
    assert pool.on_demand_peak_count == 3
    # Release all — peak count must not drop
    for _ in range(3):
        pool.release(InstanceType.ON_DEMAND, cpus=4, current_tick=10)
    pool.decommission_idle_on_demand(current_tick=10 + 720)
    assert pool.on_demand_active_count == 0
    assert pool.on_demand_peak_count == 3


def test_decommission_fires_only_after_min_uptime():
    pool = _constrained_pool(on_demand_uptime=720)
    pool.force_allocate_on_demand(_make_task(cpus=4), current_tick=0)
    pool.release(InstanceType.ON_DEMAND, cpus=4, current_tick=100)
    # Before min_uptime: no decommission
    assert pool.decommission_idle_on_demand(current_tick=100 + 719) == 0
    assert pool.on_demand_active_count == 1
    # At exactly min_uptime: decommission fires
    assert pool.decommission_idle_on_demand(current_tick=100 + 720) == 1
    assert pool.on_demand_active_count == 0
    assert pool.total_decommissions == 1


def test_busy_instance_not_decommissioned_after_min_uptime():
    pool = _constrained_pool(on_demand_uptime=720)
    pool.force_allocate_on_demand(_make_task(cpus=4), current_tick=0)
    # Never released — last_idle_tick stays None
    assert pool.decommission_idle_on_demand(current_tick=9999) == 0
    assert pool.on_demand_active_count == 1


def test_decommission_returns_correct_count():
    pool = _constrained_pool(on_demand_uptime=100)
    pool.force_allocate_on_demand(_make_task(cpus=4), current_tick=0)
    pool.force_allocate_on_demand(_make_task(cpus=4), current_tick=0)
    pool.force_allocate_on_demand(_make_task(cpus=4), current_tick=0)
    # Make two idle, leave one busy
    pool.release(InstanceType.ON_DEMAND, cpus=4, current_tick=50)
    pool.release(InstanceType.ON_DEMAND, cpus=4, current_tick=50)
    count = pool.decommission_idle_on_demand(current_tick=50 + 100)
    assert count == 2
    assert pool.on_demand_active_count == 1  # busy instance remains
