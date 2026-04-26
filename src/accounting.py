"""Carbon and monetary cost accounting.

Provides CarbonAccountant (pure carbon-cost computation),
CostAccountant (monetary pricing with reserved-instance and spot logic),
and AccountingEngine (coordinates both). Records per-task detail records
including decision metadata and tracks aggregate totals.
"""

from __future__ import annotations

from src.scheduler import QueueEntry
from src.models import (
    TICKS_PER_HOUR,
    CarbonTrace,
    InstanceType,
    SimulationConfig,
    SimulationSummary,
    Task,
    TaskResult,
)


class CarbonAccountant:
    """Computes carbon cost for a single task execution.

    Stateless — delegates directly to CarbonTrace.total_carbon().
    """

    def compute(
        self,
        task: Task,
        actual_start_tick: int,
        trace: CarbonTrace,
        completed_ticks: int | None = None,
    ) -> float:
        """Return total carbon cost for a task execution in kgCO2.

        Uses the formula: sum(tick_intensities[start:start+ticks]) * cpus,
        where ticks is completed_ticks when provided, else task.duration_ticks.

        Args:
            task: The task that executed.
            actual_start_tick: Tick at which execution actually began.
            trace: Carbon intensity trace for the simulation window.
            completed_ticks: Ticks the task actually ran (< duration_ticks for
                preempted tasks). Defaults to task.duration_ticks when None.

        Returns:
            Carbon cost in kgCO2.
        """
        ticks = completed_ticks if completed_ticks is not None else task.duration_ticks
        return trace.total_carbon(actual_start_tick, ticks, task.cpus)


class CostAccountant:
    """Computes monetary cost for a single task execution.

    The per-CPU-hour rate is selected from SimulationConfig's per-type
    pricing fields (price_reserved / price_on_demand / price_spot)
    according to the task's instance_type.
    """

    def __init__(self, config: SimulationConfig) -> None:
        """Initialise with simulation configuration.

        Args:
            config: Provides per-type price fields consumed by compute().
        """
        self._prices: dict[InstanceType, float] = {
            InstanceType.RESERVED: config.price_reserved,
            InstanceType.ON_DEMAND: config.price_on_demand,
            InstanceType.SPOT: config.price_spot,
        }

    def compute(
        self,
        task: Task,
        completed_ticks: int | None = None,
        actual_instance_type: InstanceType | None = None,
    ) -> float:
        """Return monetary cost for a task execution in £.

        Args:
            task: The task that executed.
            completed_ticks: Ticks the task actually ran (< duration_ticks for
                preempted tasks). Defaults to task.duration_ticks when None.
            actual_instance_type: Override the pricing tier. When provided,
                this tier is used for the price lookup instead of
                task.instance_type. Used by the capacity model when a task is
                migrated to a different tier at allocation time.

        Returns:
            Monetary cost in £.
        """
        ticks = completed_ticks if completed_ticks is not None else task.duration_ticks
        cpu_hours = task.cpus * ticks / TICKS_PER_HOUR
        itype = actual_instance_type if actual_instance_type is not None else task.instance_type
        return cpu_hours * self._prices[itype]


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

    def record(
        self,
        entry: QueueEntry,
        actual_start_tick: int,
        preempted: bool = False,
        completed_ticks: int | None = None,
        actual_instance_type: InstanceType | None = None,
        capacity_wait_ticks: int = 0,
        waited_for_capacity: bool = False,
        triggered_on_demand_provision: bool = False,
    ) -> TaskResult:
        """Compute costs for one task execution and store the result.

        Args:
            entry: The QueueEntry released by the Scheduler.
            actual_start_tick: Tick at which execution actually began.
            preempted: True if the task was interrupted by spot preemption.
            completed_ticks: Ticks the task ran before finishing or being
                preempted. Defaults to task.duration_ticks when None.
            actual_instance_type: Instance tier actually used (may differ from
                task.instance_type in constrained mode). When None, falls back
                to task.instance_type for both pricing and TaskResult.
                Callers MUST NOT pass InstanceType.RESERVED unconditionally in
                unlimited mode — that would override SPOT/ON_DEMAND pricing.
            capacity_wait_ticks: Ticks the task spent queuing for a slot.
            waited_for_capacity: True if the task waited at least one tick.
            triggered_on_demand_provision: True if this task caused a new
                on-demand instance to be provisioned.

        Returns:
            The TaskResult created for this execution.
        """
        task = entry.task
        decision = entry.decision
        actual_completed = (
            completed_ticks if completed_ticks is not None else task.duration_ticks
        )
        resolved_itype = (
            actual_instance_type if actual_instance_type is not None else task.instance_type
        )
        carbon_cost = self._carbon.compute(
            task, actual_start_tick, self._trace, actual_completed
        )
        money_cost = self._cost.compute(task, actual_completed, actual_instance_type)
        result = TaskResult(
            task_id=task.task_id,
            arrival_tick=task.arrival_tick,
            scheduled_tick=entry.scheduled_tick,
            actual_start_tick=actual_start_tick,
            finish_tick=actual_start_tick + actual_completed,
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
            instance_type=task.instance_type,
            preempted=preempted,
            completed_ticks=actual_completed,
            actual_instance_type=resolved_itype,
            capacity_wait_ticks=capacity_wait_ticks,
            waited_for_capacity=waited_for_capacity,
            triggered_on_demand_provision=triggered_on_demand_provision,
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
        cost_by_type: dict[InstanceType, float] = {
            InstanceType.RESERVED: 0.0,
            InstanceType.ON_DEMAND: 0.0,
            InstanceType.SPOT: 0.0,
        }
        for r in results:
            cost_by_type[r.actual_instance_type] += r.money_cost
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
            cost_reserved=cost_by_type[InstanceType.RESERVED],
            cost_on_demand=cost_by_type[InstanceType.ON_DEMAND],
            cost_spot=cost_by_type[InstanceType.SPOT],
        )
        return results, summary
