"""Simulation engine — tick-by-tick discrete-event loop.

Drives the simulation by iterating tick-by-tick, coordinating task
arrivals, scheduling decisions, execution, and completion. Manages
the simulation clock and handles early termination when all work
is complete. Returns SimulationSummary and per-task TaskResult records.

Two execution paths share the same public entry point:

* **Unlimited** (``reserved_cpu_capacity == 0``): the pre-CP14 behaviour,
  bit-for-bit identical to earlier checkpoints. No CapacityPool is created.
* **Constrained** (``reserved_cpu_capacity > 0``): tasks compete for finite
  SPOT/RESERVED slots. Tasks that cannot immediately acquire a slot are held
  in a capacity-wait queue; tasks that exhaust their wait budget are
  force-allocated to a new on-demand instance.
"""

from __future__ import annotations

import dataclasses

from src.accounting import AccountingEngine
from src.capacity import CapacityPool
from src.models import (
    CarbonTrace,
    InstanceType,
    SimulationConfig,
    SimulationSummary,
    Task,
    TaskResult,
)
from src.policy import SchedulingPolicy
from src.scheduler import QueueEntry, Scheduler
from src.spot import SpotPreemptionEngine


def run_simulation(
    config: SimulationConfig,
    carbon_trace: CarbonTrace,
    tasks: list[Task],
    policy: SchedulingPolicy,
) -> tuple[SimulationSummary, list[TaskResult]]:
    """Execute a complete simulation run.

    Dispatches to the unlimited or constrained execution path based on
    ``config.reserved_cpu_capacity``.

    Args:
        config: Simulation configuration (pricing, policy name, etc.).
        carbon_trace: Carbon intensity trace for the simulation window.
        tasks: Task list sorted by arrival_tick ascending.
        policy: Scheduling policy to decide when each task starts.

    Returns:
        Tuple of (SimulationSummary, list[TaskResult]).
    """
    if config.reserved_cpu_capacity == 0:
        return _run_unlimited(config, carbon_trace, tasks, policy)
    return _run_constrained(config, carbon_trace, tasks, policy)


# ---------------------------------------------------------------------------
# Unlimited path — pre-CP14 behaviour, bit-for-bit identical
# ---------------------------------------------------------------------------


def _run_unlimited(
    config: SimulationConfig,
    carbon_trace: CarbonTrace,
    tasks: list[Task],
    policy: SchedulingPolicy,
) -> tuple[SimulationSummary, list[TaskResult]]:
    scheduler = Scheduler()
    engine = AccountingEngine(config=config, trace=carbon_trace)

    task_idx = 0
    n_tasks = len(tasks)
    n_ticks = len(carbon_trace.tick_intensities)

    for current_tick in range(n_ticks):
        while task_idx < n_tasks and tasks[task_idx].arrival_tick <= current_tick:
            decision = policy.schedule(tasks[task_idx], current_tick, carbon_trace)
            scheduler.submit(tasks[task_idx], decision, current_tick)
            task_idx += 1

        for entry in scheduler.release(current_tick):
            task = entry.task
            if (
                task.instance_type == InstanceType.SPOT
                and config.preemption_rate_per_hour > 0.0
            ):
                task_seed = (config.random_seed * 2654435761 + task.task_id) % 2**32
                spot_engine = SpotPreemptionEngine(
                    config.preemption_rate_per_hour, task_seed
                )
                preempt_tick = spot_engine.next_preemption_tick(
                    current_tick, current_tick + task.duration_ticks
                )
                if preempt_tick is not None:
                    engine.record(
                        entry,
                        actual_start_tick=current_tick,
                        preempted=True,
                        completed_ticks=preempt_tick - current_tick,
                    )
                else:
                    engine.record(
                        entry,
                        actual_start_tick=current_tick,
                        preempted=False,
                        completed_ticks=task.duration_ticks,
                    )
            else:
                engine.record(
                    entry,
                    actual_start_tick=current_tick,
                    completed_ticks=task.duration_ticks,
                )

        if task_idx >= n_tasks and scheduler.pending_count() == 0:
            break

    results, summary = engine.finalise()
    return summary, results


# ---------------------------------------------------------------------------
# Constrained path — capacity-aware execution with CapacityPool
# ---------------------------------------------------------------------------


def _run_constrained(
    config: SimulationConfig,
    carbon_trace: CarbonTrace,
    tasks: list[Task],
    policy: SchedulingPolicy,
) -> tuple[SimulationSummary, list[TaskResult]]:
    scheduler = Scheduler()
    engine = AccountingEngine(config=config, trace=carbon_trace)
    pool = CapacityPool(config)

    # Tasks that failed to get a capacity slot: (entry, ticks_waited_so_far)
    capacity_hold: list[tuple[QueueEntry, int]] = []
    # Tasks currently executing and holding capacity: (finish_tick, itype, cpus)
    in_flight: list[tuple[int, InstanceType, int]] = []

    task_idx = 0
    n_tasks = len(tasks)
    n_ticks = len(carbon_trace.tick_intensities)

    for current_tick in range(n_ticks):
        # 1. Release capacity from tasks that have finished.
        still_flying: list[tuple[int, InstanceType, int]] = []
        for finish_tick, alloc, cpus in in_flight:
            if finish_tick <= current_tick:
                pool.release(alloc, cpus, current_tick)
            else:
                still_flying.append((finish_tick, alloc, cpus))
        in_flight = still_flying

        # 2. Submit newly arrived tasks to the scheduler.
        while task_idx < n_tasks and tasks[task_idx].arrival_tick <= current_tick:
            decision = policy.schedule(tasks[task_idx], current_tick, carbon_trace)
            scheduler.submit(tasks[task_idx], decision, current_tick)
            task_idx += 1

        # 3. Try to allocate capacity for tasks held from previous ticks.
        next_hold: list[tuple[QueueEntry, int]] = []
        for held_entry, wait_ticks in capacity_hold:
            task = held_entry.task
            alloc = pool.try_allocate(task, current_tick)
            forced = False
            if alloc is None:
                if wait_ticks >= task.waiting_window_ticks:
                    alloc = pool.force_allocate_on_demand(task, current_tick)
                    forced = True
                else:
                    next_hold.append((held_entry, wait_ticks + 1))
                    continue
            completed, preempted = _resolve_preemption(task, alloc, current_tick, config)
            in_flight.append((current_tick + completed, alloc, task.cpus))
            engine.record(
                held_entry,
                actual_start_tick=current_tick,
                preempted=preempted,
                completed_ticks=completed,
                actual_instance_type=alloc,
                capacity_wait_ticks=wait_ticks,
                waited_for_capacity=True,
                triggered_on_demand_provision=forced,
            )
        capacity_hold = next_hold

        # 4. Process tasks newly released from the scheduler.
        for entry in scheduler.release(current_tick):
            task = entry.task
            alloc = pool.try_allocate(task, current_tick)
            forced = False
            if alloc is None:
                if task.waiting_window_ticks == 0:
                    # Zero-budget task: force immediately.
                    alloc = pool.force_allocate_on_demand(task, current_tick)
                    forced = True
                else:
                    capacity_hold.append((entry, 1))
                    continue
            completed, preempted = _resolve_preemption(task, alloc, current_tick, config)
            in_flight.append((current_tick + completed, alloc, task.cpus))
            engine.record(
                entry,
                actual_start_tick=current_tick,
                preempted=preempted,
                completed_ticks=completed,
                actual_instance_type=alloc,
                capacity_wait_ticks=0,
                waited_for_capacity=False,
                triggered_on_demand_provision=forced,
            )

        # 5. Decommission on-demand instances that have been idle long enough.
        pool.decommission_idle_on_demand(current_tick)

        # Early exit once all tasks are submitted, the scheduler and hold
        # queue are empty, and no tasks are executing.
        if (
            task_idx >= n_tasks
            and scheduler.pending_count() == 0
            and not capacity_hold
            and not in_flight
        ):
            break

    results, summary = engine.finalise()

    # Augment the frozen summary with capacity-pool statistics.
    tasks_queued = sum(1 for r in results if r.waited_for_capacity)
    tasks_forced = sum(1 for r in results if r.triggered_on_demand_provision)
    mean_wait = (
        sum(r.capacity_wait_ticks for r in results if r.waited_for_capacity)
        / tasks_queued
        if tasks_queued > 0
        else 0.0
    )
    summary = dataclasses.replace(
        summary,
        on_demand_provisions=pool.total_provisions,
        on_demand_decommissions=pool.total_decommissions,
        on_demand_peak_instances=pool.on_demand_peak_count,
        tasks_forced_to_on_demand=tasks_forced,
        tasks_queued_for_capacity=tasks_queued,
        capacity_wait_ticks_mean=mean_wait,
    )
    return summary, results


# ---------------------------------------------------------------------------
# Shared helper
# ---------------------------------------------------------------------------


def _resolve_preemption(
    task: Task,
    alloc: InstanceType,
    current_tick: int,
    config: SimulationConfig,
) -> tuple[int, bool]:
    """Return (completed_ticks, preempted) for a task starting now.

    Spot preemption is evaluated only when the task is actually running on
    a SPOT slot (alloc == SPOT) and a non-zero preemption rate is configured.
    """
    if alloc == InstanceType.SPOT and config.preemption_rate_per_hour > 0.0:
        task_seed = (config.random_seed * 2654435761 + task.task_id) % 2**32
        spot_engine = SpotPreemptionEngine(config.preemption_rate_per_hour, task_seed)
        preempt_tick = spot_engine.next_preemption_tick(
            current_tick, current_tick + task.duration_ticks
        )
        if preempt_tick is not None:
            return preempt_tick - current_tick, True
    return task.duration_ticks, False
