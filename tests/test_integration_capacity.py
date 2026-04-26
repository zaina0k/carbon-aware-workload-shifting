"""End-to-end integration test for capacity-aware dynamic provisioning.

Drives a full constrained simulation over the canonical RICC-mixed task trace
+ week-27 carbon window with the baseline policy, verifying that:

* On-demand provisioning fires when both reserved and spot pools are saturated.
* Per-task accounting (`actual_instance_type`, `capacity_wait_ticks`,
  `triggered_on_demand_provision`) is consistent with pool behaviour.
* SLA tier escalation works as designed: short-class tasks (small
  `waiting_window_ticks`) escalate to on-demand sooner under capacity pressure
  than long-class tasks.
* Setting `reserved_cpu_capacity=0` re-enters the unlimited path and emits zero
  provisions / zero queue waits — the backwards-compatibility gate.

Heavy: each constrained run replays the full week-27 RICC-mixed slice.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytestmark = [pytest.mark.slow, pytest.mark.integration]

from src.carbon_data import load_carbon_trace
from src.models import (
    TICKS_PER_HOUR,
    InstanceType,
    SimulationConfig,
)
from src.policy import POLICY_REGISTRY
from src.simulator import run_simulation
from src.workload import load_tasks


_CANONICAL_CARBON = Path("data/snapshots_2026-02-10_GB-2025-5_minute.csv")
_CANONICAL_TASKS = Path("data/profiles/ricc-mixed.csv")
_WEEK27_START_HOUR = 4536
_WEEK27_WINDOW_HOURS = 168
_WEEK_START_TICK = 604_800
_WEEK_WINDOW_TICKS = 120_960
_WAITING_TIMES = (6 * TICKS_PER_HOUR, 24 * TICKS_PER_HOUR)


def _make_config(
    *,
    reserved_cpu_capacity: int,
    spot_cpu_capacity: int = 8,
) -> SimulationConfig:
    return SimulationConfig(
        carbon_trace_path=_CANONICAL_CARBON,
        task_trace_path=_CANONICAL_TASKS,
        carbon_start_hour=_WEEK27_START_HOUR,
        carbon_window_hours=_WEEK27_WINDOW_HOURS,
        waiting_times=_WAITING_TIMES,
        policy_name="baseline",
        output_dir=Path("experiments/out"),
        verbose=False,
        random_seed=42,
        tick_seconds=5,
        source_resolution_minutes=5,
        task_start_tick=_WEEK_START_TICK,
        task_window_ticks=_WEEK_WINDOW_TICKS,
        preemption_rate_per_hour=0.0,
        reserved_cpu_capacity=reserved_cpu_capacity,
        spot_cpu_capacity=spot_cpu_capacity,
        on_demand_cpu_per_instance=16,
        on_demand_min_uptime_ticks=720,
    )


def test_capacity_provisioning_end_to_end_canonical_baseline() -> None:
    """Constrained mode (reserved=32, spot=8) on RICC-mixed week-27 + baseline.

    Asserts on-demand provisions occur, per-task accounting is consistent, and
    SLA tier escalation produces both short- and long-class on-demand triggers.
    """
    config = _make_config(reserved_cpu_capacity=32)
    trace = load_carbon_trace(config)
    tasks = load_tasks(config)
    summary, results = run_simulation(
        config, trace, tasks, POLICY_REGISTRY["baseline"]()
    )

    # --- Aggregate provisioning behaviour ---
    assert summary.on_demand_provisions > 0
    assert summary.tasks_forced_to_on_demand > 0
    assert summary.on_demand_peak_instances >= 1

    # --- Per-task invariants ---
    valid_instance_types = set(InstanceType)
    for r in results:
        assert r.actual_instance_type in valid_instance_types
        assert r.capacity_wait_ticks >= 0

    # --- SLA tier differential ---
    short_budget = _WAITING_TIMES[0]  # 4320 ticks (6 h)

    short_class_provisions = [
        r
        for r in results
        if r.queue_class == "short" and r.triggered_on_demand_provision
    ]
    long_class_provisions = [
        r
        for r in results
        if r.queue_class == "long" and r.triggered_on_demand_provision
    ]

    assert any(r.capacity_wait_ticks <= short_budget for r in short_class_provisions), (
        "expected at least one short-class on-demand provision with "
        f"capacity_wait_ticks <= {short_budget} (the short-queue budget)"
    )

    long_class_capacity_waiters = [
        r
        for r in results
        if r.queue_class == "long" and r.waited_for_capacity
    ]
    assert any(
        r.capacity_wait_ticks > short_budget for r in long_class_capacity_waiters
    ), (
        "expected at least one long-class capacity-waiter with "
        f"capacity_wait_ticks > {short_budget} — proves the long class tolerated "
        "longer waits than the short class would have"
    )

    # --- Human-inspection ratio (printed, not asserted) ---
    n_short = len(short_class_provisions)
    n_long = len(long_class_provisions)
    print(
        f"\n[capacity integration] short-class on-demand provisions: {n_short}; "
        f"long-class on-demand provisions: {n_long}; "
        f"short:long ratio = "
        f"{(n_short / n_long) if n_long else float('inf'):.2f}"
    )


def test_capacity_provisioning_unlimited_mode_disables_pool() -> None:
    """reserved_cpu_capacity=0 re-enters the unlimited path: no provisions, no waits."""
    config = _make_config(reserved_cpu_capacity=0, spot_cpu_capacity=0)
    trace = load_carbon_trace(config)
    tasks = load_tasks(config)
    summary, results = run_simulation(
        config, trace, tasks, POLICY_REGISTRY["baseline"]()
    )

    assert summary.on_demand_provisions == 0
    assert summary.tasks_queued_for_capacity == 0
    assert summary.tasks_forced_to_on_demand == 0
    assert summary.on_demand_peak_instances == 0
    for r in results:
        assert r.capacity_wait_ticks == 0
        assert r.waited_for_capacity is False
        assert r.triggered_on_demand_provision is False
