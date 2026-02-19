"""Carbon and monetary cost accounting.

Provides CarbonAccountant (pure carbon-cost computation),
CostAccountant (monetary pricing with reserved-instance and spot logic),
and AccountingEngine (coordinates both). Records per-task detail records
including decision metadata and tracks aggregate totals.
"""

from __future__ import annotations

from src.models import (
    ON_DEMAND_PRICE_PER_CPU_HOUR,
    RESERVED_PRICE_PER_CPU_HOUR,
    SPOT_DISCOUNT_FACTOR,
    TICKS_PER_HOUR,
    CarbonTrace,
    SimulationConfig,
    Task,
)


class CarbonAccountant:
    """Computes carbon cost for a single task execution.

    Stateless — delegates directly to CarbonTrace.total_carbon().
    """

    def compute(self, task: Task, actual_start_tick: int, trace: CarbonTrace) -> float:
        """Return total carbon cost for a task execution in kgCO2.

        Uses the formula: sum(tick_intensities[start:start+duration]) * cpus.

        Args:
            task: The task that executed.
            actual_start_tick: Tick at which execution actually began.
            trace: Carbon intensity trace for the simulation window.

        Returns:
            Carbon cost in kgCO2.
        """
        return trace.total_carbon(actual_start_tick, task.duration_ticks, task.cpus)


class CostAccountant:
    """Computes monetary cost for a single task execution.

    Applies reserved-instance pricing when the task's CPU count fits within
    the configured reserved capacity; otherwise uses on-demand pricing (or
    spot pricing if spot instances are permitted).

    Pricing tiers (per CPU-hour):
    - Reserved:  RESERVED_PRICE_PER_CPU_HOUR
    - On-demand: ON_DEMAND_PRICE_PER_CPU_HOUR
    - Spot:      ON_DEMAND_PRICE_PER_CPU_HOUR * (1 - SPOT_DISCOUNT_FACTOR)
    """

    def __init__(self, config: SimulationConfig) -> None:
        """Initialise with simulation configuration.

        Args:
            config: Provides reserved_instances and allow_spot settings.
        """
        self._reserved_instances = config.reserved_instances
        self._allow_spot = config.allow_spot

    def compute(self, task: Task) -> float:
        """Return monetary cost for a task execution in £.

        Args:
            task: The task that executed.

        Returns:
            Monetary cost in £.
        """
        cpu_hours = task.cpus * task.duration_ticks / TICKS_PER_HOUR
        if task.cpus <= self._reserved_instances:
            return cpu_hours * RESERVED_PRICE_PER_CPU_HOUR
        elif self._allow_spot:
            return cpu_hours * ON_DEMAND_PRICE_PER_CPU_HOUR * (1 - SPOT_DISCOUNT_FACTOR)
        else:
            return cpu_hours * ON_DEMAND_PRICE_PER_CPU_HOUR
