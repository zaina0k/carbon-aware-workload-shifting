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


POLICY_REGISTRY: dict[str, type[SchedulingPolicy]] = {
    "baseline": BaselinePolicy,
}
