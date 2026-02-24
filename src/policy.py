"""Scheduling policy interface and implementations.

Defines the abstract SchedulingPolicy base class (ABC) and all
concrete policy implementations: BaselinePolicy, LowestIntensityPolicy,
WindowOptimalPolicy, ThresholdDeferralPolicy, and HybridAdaptivePolicy.
Provides the POLICY_REGISTRY for runtime policy discovery and selection.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from src.models import CarbonTrace, ScheduleDecision, Task


class SchedulingPolicy(ABC):
    """Abstract base class for all scheduling policies.

    A policy receives a task, the current simulation tick, and the carbon
    trace, and returns a ScheduleDecision describing when to start the task
    and why.
    """

    @abstractmethod
    def schedule(
        self,
        task: Task,
        current_tick: int,
        trace: CarbonTrace,
    ) -> ScheduleDecision:
        """Decide when to schedule a task.

        Args:
            task: The task to be scheduled.
            current_tick: The tick at which the scheduling decision is made
                (typically task.arrival_tick).
            trace: The carbon intensity trace for the simulation window.

        Returns:
            A ScheduleDecision with start_offset >= 0.
        """


class BaselinePolicy(SchedulingPolicy):
    """Baseline scheduling policy: execute every task immediately on arrival.

    Always returns start_offset=0. This is the control condition against
    which all optimisation policies are compared.
    """

    def schedule(
        self,
        task: Task,
        current_tick: int,
        trace: CarbonTrace,
    ) -> ScheduleDecision:
        """Schedule task for immediate execution at current_tick.

        Args:
            task: The task to be scheduled.
            current_tick: The tick at which the decision is made.
            trace: The carbon intensity trace (used to compute estimated cost).

        Returns:
            ScheduleDecision with start_offset=0.
        """
        estimated_carbon = trace.total_carbon(current_tick, task.duration_ticks, task.cpus)
        return ScheduleDecision(
            start_offset=0,
            estimated_carbon=estimated_carbon,
            policy_name="baseline",
            reason="immediate execution — no deferral",
            candidates_evaluated=1,
            best_alternative_carbon=None,
        )


class LowestIntensityPolicy(SchedulingPolicy):
    """Defer each task to the tick within its waiting window that yields minimum carbon.

    Scans every candidate offset in [0, task.waiting_window_ticks], computes the
    total carbon cost of running the task at that offset, and selects the offset
    with the lowest carbon. Ties resolve to the earliest (lowest) offset so the
    scheduler prefers less delay when two candidates are equally clean.
    """

    def schedule(
        self,
        task: Task,
        current_tick: int,
        trace: CarbonTrace,
    ) -> ScheduleDecision:
        """Select the offset within the waiting window that minimises carbon.

        Args:
            task: The task to be scheduled.
            current_tick: The tick at which the decision is made.
            trace: The carbon intensity trace for the simulation window.

        Returns:
            ScheduleDecision whose start_offset is the lowest-carbon candidate
            within [0, task.waiting_window_ticks]. Offsets that would run past
            the end of the trace are skipped.
        """
        trace_length = len(trace.tick_intensities)
        best_offset = 0
        best_carbon: float | None = None
        second_best_carbon: float | None = None
        immediate_carbon: float | None = None
        candidates_evaluated = 0

        for offset in range(task.waiting_window_ticks + 1):
            start_tick = current_tick + offset
            if start_tick + task.duration_ticks > trace_length:
                break
            carbon = trace.total_carbon(start_tick, task.duration_ticks, task.cpus)
            candidates_evaluated += 1
            if offset == 0:
                immediate_carbon = carbon
            if best_carbon is None or carbon < best_carbon:
                second_best_carbon = best_carbon
                best_carbon = carbon
                best_offset = offset
            elif second_best_carbon is None or carbon < second_best_carbon:
                second_best_carbon = carbon

        assert best_carbon is not None
        if best_offset == 0:
            reason = (
                f"immediate execution cheapest within waiting window "
                f"(carbon={best_carbon:.4f} kgCO2, candidates={candidates_evaluated})"
            )
        else:
            assert immediate_carbon is not None
            reason = (
                f"deferred {best_offset} ticks: chosen carbon={best_carbon:.4f} kgCO2 "
                f"vs immediate={immediate_carbon:.4f} kgCO2 "
                f"(candidates={candidates_evaluated})"
            )

        return ScheduleDecision(
            start_offset=best_offset,
            estimated_carbon=best_carbon,
            policy_name="lowest",
            reason=reason,
            candidates_evaluated=candidates_evaluated,
            best_alternative_carbon=second_best_carbon,
        )


POLICY_REGISTRY: dict[str, type[SchedulingPolicy]] = {
    "baseline": BaselinePolicy,
    "lowest": LowestIntensityPolicy,
}
