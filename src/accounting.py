"""Carbon and monetary cost accounting.

Provides CarbonAccountant (pure carbon-cost computation),
CostAccountant (monetary pricing with reserved-instance and spot logic),
and AccountingEngine (coordinates both). Records per-task detail records
including decision metadata and tracks aggregate totals.
"""

from __future__ import annotations

from src.scheduler import QueueEntry
from src.models import (
    ON_DEMAND_PRICE_PER_CPU_HOUR,
    RESERVED_PRICE_PER_CPU_HOUR,
    SPOT_DISCOUNT_FACTOR,
    TICKS_PER_HOUR,
    CarbonTrace,
    SimulationConfig,
    SimulationSummary,
    Task,
    TaskResult,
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


class AccountingEngine:
    """Coordinates CarbonAccountant and CostAccountant to build per-task records.

    Accumulates TaskResult objects via record() and produces a SimulationSummary
    via finalise() at the end of the simulation run.
    """

    def __init__(
        self,
        config: SimulationConfig,
        trace: CarbonTrace,
        tasks_filtered: int = 0,
    ) -> None:
        """Initialise with simulation configuration and carbon trace.

        Args:
            config: Simulation configuration (pricing, policy name, etc.).
            trace: Carbon intensity trace for cost computation.
            tasks_filtered: Number of tasks discarded before simulation.
        """
        self._carbon = CarbonAccountant()
        self._cost = CostAccountant(config)
        self._trace = trace
        self._config = config
        self._tasks_filtered = tasks_filtered
        self._results: list[TaskResult] = []

    def record(self, entry: QueueEntry, actual_start_tick: int) -> TaskResult:
        """Compute costs for one task execution and store the result.

        Args:
            entry: The QueueEntry released by the Scheduler.
            actual_start_tick: Tick at which execution actually began.

        Returns:
            The TaskResult created for this execution.
        """
        task = entry.task
        decision = entry.decision
        carbon_cost = self._carbon.compute(task, actual_start_tick, self._trace)
        money_cost = self._cost.compute(task)
        result = TaskResult(
            task_id=task.task_id,
            arrival_tick=task.arrival_tick,
            scheduled_tick=entry.scheduled_tick,
            actual_start_tick=actual_start_tick,
            finish_tick=actual_start_tick + task.duration_ticks,
            duration_ticks=task.duration_ticks,
            cpus=task.cpus,
            carbon_cost=carbon_cost,
            money_cost=money_cost,
            delay_ticks=actual_start_tick - task.arrival_tick,
            policy_name=decision.policy_name,
            decision_reason=decision.reason,
            queue_class=task.queue_class,
            candidates_evaluated=decision.candidates_evaluated,
            best_alternative_carbon=decision.best_alternative_carbon,
        )
        self._results.append(result)
        return result

    def finalise(self) -> tuple[list[TaskResult], SimulationSummary]:
        """Aggregate all recorded results into a SimulationSummary.

        Returns:
            A (results, summary) tuple where results is a copy of the
            accumulated TaskResult list and summary contains aggregate stats.
        """
        results = list(self._results)
        n = len(results)
        total_carbon = sum(r.carbon_cost for r in results)
        total_cost = sum(r.money_cost for r in results)
        delays = [r.delay_ticks for r in results]
        mean_delay: float = sum(delays) / n if n > 0 else 0.0
        max_delay: int = max(delays) if delays else 0
        simulation_start_tick = results[0].arrival_tick if results else 0
        simulation_end_tick = max(r.finish_tick for r in results) if results else 0
        summary = SimulationSummary(
            total_carbon=total_carbon,
            total_cost=total_cost,
            tasks_executed=n,
            tasks_filtered=self._tasks_filtered,
            simulation_start_tick=simulation_start_tick,
            simulation_end_tick=simulation_end_tick,
            mean_delay_ticks=mean_delay,
            max_delay_ticks=max_delay,
            policy_name=self._config.policy_name,
            config=self._config,
        )
        return results, summary
