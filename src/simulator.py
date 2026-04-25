"""Simulation engine — tick-by-tick discrete-event loop.

Drives the simulation by iterating tick-by-tick, coordinating task
arrivals, scheduling decisions, execution, and completion. Manages
the simulation clock and handles early termination when all work
is complete. Returns SimulationSummary and per-task TaskResult records.
"""

from __future__ import annotations

from src.accounting import AccountingEngine
from src.models import (
    CarbonTrace,
    InstanceType,
    SimulationConfig,
    SimulationSummary,
    Task,
    TaskResult,
)
from src.policy import SchedulingPolicy
from src.scheduler import Scheduler
from src.spot import SpotPreemptionEngine


def run_simulation(
    config: SimulationConfig,
    carbon_trace: CarbonTrace,
    tasks: list[Task],
    policy: SchedulingPolicy,
) -> tuple[SimulationSummary, list[TaskResult]]:
    """Execute a complete simulation run.

    Iterates tick-by-tick over the carbon trace window. On each tick,
    submits any tasks that have arrived to the scheduler (via the policy),
    releases tasks that are due to execute, and records their costs.
    Terminates early once all tasks have been submitted and the queue
    is empty.

    Args:
        config: Simulation configuration (pricing, policy name, etc.).
        carbon_trace: Carbon intensity trace for the simulation window.
        tasks: Task list sorted by arrival_tick ascending.
        policy: Scheduling policy to decide when each task starts.

    Returns:
        Tuple of (SimulationSummary, list[TaskResult]).
    """
    scheduler = Scheduler()
    engine = AccountingEngine(config=config, trace=carbon_trace)

    task_idx = 0
    n_tasks = len(tasks)
    n_ticks = len(carbon_trace.tick_intensities)

    for current_tick in range(n_ticks):
        # Submit all tasks that have arrived at or before this tick.
        while task_idx < n_tasks and tasks[task_idx].arrival_tick <= current_tick:
            decision = policy.schedule(tasks[task_idx], current_tick, carbon_trace)
            scheduler.submit(tasks[task_idx], decision, current_tick)
            task_idx += 1

        # Release and account for all tasks due this tick.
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

        # Early exit once all tasks are submitted and the queue is drained.
        if task_idx >= n_tasks and scheduler.pending_count() == 0:
            break

    results, summary = engine.finalise()
    return summary, results
