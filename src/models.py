"""Data contracts, constants, and type definitions.

Defines all shared dataclasses (Task, CarbonTrace, ScheduleDecision,
SimulationConfig, TaskResult, SimulationSummary), time constants
(TICK_SECONDS, TICKS_PER_HOUR), queue threshold, and pricing constants
used across the simulation system.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Time constants
# ---------------------------------------------------------------------------

TICK_SECONDS: int = 5
"""Number of real seconds per simulation tick."""

TICKS_PER_HOUR: int = 720
"""Number of ticks in one hour (3600 / TICK_SECONDS)."""

# ---------------------------------------------------------------------------
# Queue threshold
# ---------------------------------------------------------------------------

SHORT_QUEUE_THRESHOLD: int = 1440
"""Task duration threshold in ticks below which a task is classified as short
queue (strictly less than 1440 ticks = 2 hours).

Known boundary behaviour (preserved from MVP): a task of exactly 2h receives
duration_class "0-2h" (inclusive) but routes to the long queue here
(exclusive). Queue assignment uses raw tick comparison, not duration_class.
"""

# ---------------------------------------------------------------------------
# Pricing constants
# ---------------------------------------------------------------------------

RESERVED_PRICE_PER_CPU_HOUR: float = 0.048
"""Reserved-instance price in £ per CPU-hour."""

ON_DEMAND_PRICE_PER_CPU_HOUR: float = 0.096
"""On-demand price in £ per CPU-hour (2× reserved)."""

SPOT_DISCOUNT_FACTOR: float = 0.40
"""Fraction by which on-demand price is reduced for spot instances."""

DEFAULT_THRESHOLD_KGCO2_PER_KWH_HOURLY: float = 0.150
"""Default carbon-intensity gate for ThresholdDeferralPolicy, expressed at
hourly scale in kgCO2/kWh.

Approximately equal to the GB 2025 annual mean intensity. The constant is
named at hourly scale to make the unit explicit at every call site;
ThresholdDeferralPolicy is responsible for any conversion to the tick-scale
intensities returned by CarbonTrace.intensity_at(). Pre-rename name was
DEFAULT_THRESHOLD_INTENSITY.
"""


class InstanceType(Enum):
    """Compute-instance pricing tier assignable per-task.

    Values are lowercase strings for stable CSV serialisation. The enum
    carries no runtime behaviour beyond identity; price lookup is delegated
    to INSTANCE_TYPE_PRICES.
    """

    RESERVED = "reserved"
    ON_DEMAND = "on_demand"
    SPOT = "spot"


INSTANCE_TYPE_PRICES: dict[InstanceType, float] = {
    InstanceType.RESERVED: RESERVED_PRICE_PER_CPU_HOUR,
    InstanceType.ON_DEMAND: ON_DEMAND_PRICE_PER_CPU_HOUR,
    InstanceType.SPOT: ON_DEMAND_PRICE_PER_CPU_HOUR * (1.0 - SPOT_DISCOUNT_FACTOR),
}
"""Per-CPU-hour £ price for each instance type. Spot is derived from on-demand."""


# ---------------------------------------------------------------------------
# Instance mix
# ---------------------------------------------------------------------------


_INSTANCE_MIX_SUM_TOLERANCE: float = 1e-6
"""Absolute tolerance applied when validating that an InstanceMix sums to 1.0."""


@dataclass(frozen=True)
class InstanceMix:
    """A run-level allocation of tasks across the three instance tiers.

    Each fraction is a value in [0.0, 1.0]; the three fractions must sum to
    1.0 within an absolute tolerance of 1e-6. The dataclass is intentionally
    a pure data contract — drawing tasks from the mix is performed elsewhere
    (Increment 3 will wire workload.load_tasks to consume it).

    Attributes:
        reserved_frac: Fraction of tasks assigned to InstanceType.RESERVED.
        on_demand_frac: Fraction of tasks assigned to InstanceType.ON_DEMAND.
        spot_frac: Fraction of tasks assigned to InstanceType.SPOT.
    """

    reserved_frac: float
    on_demand_frac: float
    spot_frac: float
    name: str = ""

    def __post_init__(self) -> None:
        out_of_range = [
            (name, value)
            for name, value in (
                ("reserved_frac", self.reserved_frac),
                ("on_demand_frac", self.on_demand_frac),
                ("spot_frac", self.spot_frac),
            )
            if not (0.0 <= value <= 1.0)
        ]
        if out_of_range:
            details = ", ".join(f"{n}={v}" for n, v in out_of_range)
            raise ValueError(
                f"InstanceMix fractions must lie in [0.0, 1.0]; got {details}"
            )
        total = self.reserved_frac + self.on_demand_frac + self.spot_frac
        if abs(total - 1.0) > _INSTANCE_MIX_SUM_TOLERANCE:
            raise ValueError(
                "InstanceMix fractions must sum to 1.0 within "
                f"{_INSTANCE_MIX_SUM_TOLERANCE}; got "
                f"reserved_frac={self.reserved_frac}, "
                f"on_demand_frac={self.on_demand_frac}, "
                f"spot_frac={self.spot_frac} (sum={total})"
            )


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Task:
    """A single compute task after normalisation and classification.

    All time fields are in ticks. Created by workload.py after loading and
    normalising a task trace CSV.

    Attributes:
        task_id: Unique integer identifier.
        arrival_tick: Tick at which the task arrives and becomes schedulable.
        duration_ticks: How long the task runs once started.
        cpus: Number of CPUs the task requires.
        waiting_window_ticks: Dual purpose. Maximum ticks the carbon policy
            may defer the task past its arrival tick, AND the capacity
            escalation threshold — once the task has waited this many ticks
            for a free reserved or spot CPU slot, the simulator forces an
            on-demand provision immediately.
        queue_class: "short", "long", or "uniform" — determined by duration
            relative to SHORT_QUEUE_THRESHOLD and the waiting_times config.
        duration_class: Bucketed duration label: "0-2h", "2-6h", "6-12h",
            or "12h+". Derived from duration_ticks using inclusive upper
            boundaries.
        resource_class: Bucketed CPU label: "small", "medium", or "large".
        instance_type: Compute pricing tier for this task. Defaults to
            InstanceType.RESERVED so every existing fixture and workload
            without an explicit instance_type column is priced at the
            reserved rate under CP10 per-type pricing.
    """

    task_id: int
    arrival_tick: int
    duration_ticks: int
    cpus: int
    waiting_window_ticks: int
    queue_class: str
    duration_class: str
    resource_class: str
    instance_type: InstanceType = InstanceType.RESERVED


@dataclass
class CarbonTrace:
    """Carbon intensity time-series for a simulation window.

    Not frozen because NumPy arrays are not hashable. Treat as effectively
    immutable after construction — do not modify fields.

    Attributes:
        name: Human-readable identifier for the trace.
        source_intensities: Raw per-sample gCO2/kWh values as loaded from
            CSV, after unit conversion to kgCO2/kWh (divided by 1000). Each
            element represents one sample at the source resolution
            (5 minutes as of CP6).
        tick_intensities: Per-tick intensities expanded from source_intensities.
            Each source value is replicated across the tick count it covers
            (60 ticks for a 5-minute sample) and divided by that count, so the
            sum of ticks within a source sample recovers the original value.
        start_index: The source-sample index within the original CSV where
            this window begins.
        ticks_per_hour: Ticks per hour (should equal TICKS_PER_HOUR = 720).
            Retained as a natural unit of time; independent of the source
            resolution.
    """

    name: str
    source_intensities: np.ndarray  # type: ignore[type-arg]  # bare ndarray; full generic params would require numpy stubs upgrade
    tick_intensities: np.ndarray  # type: ignore[type-arg]
    start_index: int
    ticks_per_hour: int

    def subtrace(self, start_tick: int, length: int) -> np.ndarray:  # type: ignore[type-arg]
        """Return a slice of tick_intensities for policy evaluation.

        Args:
            start_tick: First tick of the desired window (absolute index into
                tick_intensities).
            length: Number of ticks to return.

        Returns:
            A NumPy view of tick_intensities[start_tick : start_tick + length].
        """
        return self.tick_intensities[start_tick : start_tick + length]

    def intensity_at(self, tick: int) -> float:
        """Return the carbon intensity at a single tick.

        Args:
            tick: Absolute tick index.

        Returns:
            Carbon intensity in kgCO2/kWh at that tick.
        """
        return float(self.tick_intensities[tick])

    def total_carbon(self, start_tick: int, duration_ticks: int, cpus: int) -> float:
        """Compute total carbon cost for a task execution.

        Uses the formula: sum(tick_intensities[start:start+duration]) * cpus.

        Args:
            start_tick: Absolute tick at which the task starts.
            duration_ticks: How many ticks the task runs.
            cpus: Number of CPUs the task uses.

        Returns:
            Total carbon cost in kgCO2.
        """
        window = self.tick_intensities[start_tick : start_tick + duration_ticks]
        return float(np.sum(window) * cpus)


@dataclass(frozen=True)
class ScheduleDecision:
    """The output of a scheduling policy for a single task.

    Policies return this object from their schedule() method. It captures
    both the decision (start_offset) and the context behind it.

    Attributes:
        start_offset: Ticks to defer from current_tick before starting the
            task (0 = run immediately).
        estimated_carbon: Estimated carbon cost at decision time for the
            chosen schedule, in kgCO2.
        policy_name: Name of the policy that produced this decision.
        reason: Human-readable explanation of why this offset was chosen.
        candidates_evaluated: How many candidate offsets the policy considered.
        best_alternative_carbon: Carbon cost of the second-best candidate, or
            None if only one candidate was considered.
    """

    start_offset: int
    estimated_carbon: float
    policy_name: str
    reason: str
    candidates_evaluated: int
    best_alternative_carbon: float | None


@dataclass(frozen=True)
class SimulationConfig:
    """Validated, immutable configuration for a single simulation run.

    Produced by config.parse_config() and consumed by all other components.
    All time-based values are stored in ticks (conversion from hours happens
    in parse_config).

    Attributes:
        carbon_trace_path: Path to the carbon intensity CSV file.
        task_trace_path: Path to the task trace CSV file.
        carbon_start_hour: Hour offset into the carbon CSV at which the window
            starts (0 = first sample).
        carbon_window_hours: Length of the carbon trace window in hours.
            0 means no limit — load the full trace from carbon_start_hour.
        waiting_times: Deferral window(s) in ticks. One value → uniform queue;
            two values → (short_queue_ticks, long_queue_ticks). Converted from
            hours at parse time using TICKS_PER_HOUR.
        policy_name: Name of the scheduling policy to use.
        output_dir: Directory where result CSVs are written.
        verbose: Whether to emit per-tick progress output.
        random_seed: Seed for any non-deterministic behaviour.
        tick_seconds: Seconds per tick (default 5).
        source_resolution_minutes: Resolution of the source carbon trace in
            minutes. Only 5 is supported at present; any other value is
            rejected at construction time.
        task_start_tick: Arrival-tick offset; only tasks with
            arrival_tick >= task_start_tick are loaded (0 = no filter).
        task_window_ticks: Maximum span of task arrivals in ticks; only tasks
            with arrival_tick < task_start_tick + task_window_ticks are loaded.
            0 means no upper limit.
        explain_task_id: Task id to render a per-task decision explanation for
            (terminal output + chart 7 when charts are emitted). None disables
            the CP8 --explain-task audit renderer. Validated at CLI parse time
            for non-negativity; existence of the id is validated at render time.
        price_reserved: £/CPU-hour applied to tasks with
            instance_type == InstanceType.RESERVED. Defaults to
            RESERVED_PRICE_PER_CPU_HOUR.
        price_on_demand: £/CPU-hour applied to tasks with
            instance_type == InstanceType.ON_DEMAND. Defaults to
            ON_DEMAND_PRICE_PER_CPU_HOUR.
        price_spot: £/CPU-hour applied to tasks with
            instance_type == InstanceType.SPOT. Defaults to the on-demand
            rate discounted by SPOT_DISCOUNT_FACTOR.
        preemption_rate_per_hour: Bernoulli-per-hour rate at which SPOT-tagged
            tasks are preempted by the spot-preemption layer. Must be >= 0.0.
            Defaults to 0.0 (no preemption), which preserves pre-CP12+
            behaviour for every existing fixture and experiment. The actual
            preemption engine that consumes this rate is added in a later
            increment.
        reserved_cpu_capacity: Total CPU capacity available in the reserved
            instance pool. 0 (default) means unlimited — the simulator skips
            the capacity model entirely, preserving pre-CP14 behaviour.
        on_demand_cpu_per_instance: CPUs per on-demand instance provisioned
            when the reserved pool is exhausted. Must be >= 1. Default 16.
        on_demand_min_uptime_ticks: Minimum ticks an idle on-demand instance
            must remain running before decommission. Default 720 (1 hour).
        spot_cpu_capacity: Total CPU capacity available in the spot pool.
            0 (default) disables spot-pool capacity constraints.
    """

    carbon_trace_path: Path
    task_trace_path: Path
    carbon_start_hour: int
    carbon_window_hours: int
    waiting_times: tuple[int, ...]
    policy_name: str
    output_dir: Path
    verbose: bool
    random_seed: int
    tick_seconds: int
    source_resolution_minutes: int = 5
    task_start_tick: int = 0
    task_window_ticks: int = 0
    explain_task_id: int | None = None
    price_reserved: float = RESERVED_PRICE_PER_CPU_HOUR
    price_on_demand: float = ON_DEMAND_PRICE_PER_CPU_HOUR
    price_spot: float = ON_DEMAND_PRICE_PER_CPU_HOUR * (1.0 - SPOT_DISCOUNT_FACTOR)
    preemption_rate_per_hour: float = 0.0
    instance_mix: InstanceMix | None = None
    reserved_cpu_capacity: int = 0
    on_demand_cpu_per_instance: int = 16
    on_demand_min_uptime_ticks: int = 720
    spot_cpu_capacity: int = 0

    def __post_init__(self) -> None:
        if self.source_resolution_minutes != 5:
            raise ValueError(
                "source_resolution_minutes must be 5 "
                f"(got {self.source_resolution_minutes})"
            )
        if self.explain_task_id is not None and self.explain_task_id < 0:
            raise ValueError(
                "explain_task_id must be non-negative " f"(got {self.explain_task_id})"
            )
        if self.preemption_rate_per_hour < 0.0:
            raise ValueError(
                "preemption_rate_per_hour must be >= 0.0 "
                f"(got {self.preemption_rate_per_hour})"
            )
        if self.reserved_cpu_capacity < 0:
            raise ValueError(
                "reserved_cpu_capacity must be >= 0 "
                f"(got {self.reserved_cpu_capacity})"
            )
        if self.on_demand_cpu_per_instance < 1:
            raise ValueError(
                "on_demand_cpu_per_instance must be >= 1 "
                f"(got {self.on_demand_cpu_per_instance})"
            )
        if self.on_demand_min_uptime_ticks < 0:
            raise ValueError(
                "on_demand_min_uptime_ticks must be >= 0 "
                f"(got {self.on_demand_min_uptime_ticks})"
            )
        if self.spot_cpu_capacity < 0:
            raise ValueError(
                "spot_cpu_capacity must be >= 0 "
                f"(got {self.spot_cpu_capacity})"
            )


@dataclass(frozen=True)
class TaskResult:
    """Per-task execution record produced by the accounting engine.

    Stored as a list alongside SimulationSummary; written to details.csv.

    Attributes:
        task_id: Matches Task.task_id.
        arrival_tick: Tick at which the task arrived.
        scheduled_tick: Tick chosen by the policy (arrival_tick + start_offset).
        actual_start_tick: Tick at which execution actually began (after queue
            release). Should equal scheduled_tick in current implementation.
        finish_tick: Tick at which the task completed
            (actual_start_tick + duration_ticks).
        duration_ticks: Task runtime in ticks.
        cpus: CPUs used.
        carbon_cost: Actual carbon cost in kgCO2.
        money_cost: Actual monetary cost in £.
        delay_ticks: actual_start_tick - arrival_tick.
        policy_name: Name of the policy that scheduled this task.
        decision_reason: ScheduleDecision.reason for this task.
        queue_class: Task.queue_class ("short", "long", or "uniform").
        candidates_evaluated: Number of candidate offsets the policy considered
            when scheduling this task (mirrors ScheduleDecision.candidates_evaluated).
            Defaults to 1 so legacy call sites that predate CP8 remain valid.
        best_alternative_carbon: Carbon cost of the second-best candidate in
            kgCO2, or None if only one candidate was considered (mirrors
            ScheduleDecision.best_alternative_carbon).
        instance_type: Compute pricing tier used to produce money_cost.
            Copied from Task.instance_type at record time. Defaults to
            InstanceType.RESERVED so legacy test fixtures that predate
            CP10 remain valid.
        actual_instance_type: The instance tier actually used for this task
            under the capacity model. Equals instance_type in unlimited mode;
            may differ (e.g. ON_DEMAND when reserved pool is exhausted) in
            constrained mode. Defaults to RESERVED for backward compatibility.
        capacity_wait_ticks: Ticks spent queuing for a free capacity slot
            before the task could start. Zero in unlimited mode.
        waited_for_capacity: True if the task was held in the capacity queue
            for at least one tick before being allocated a slot.
        triggered_on_demand_provision: True if this task caused a new
            on-demand instance to be provisioned.
    """

    task_id: int
    arrival_tick: int
    scheduled_tick: int
    actual_start_tick: int
    finish_tick: int
    duration_ticks: int
    cpus: int
    carbon_cost: float
    money_cost: float
    delay_ticks: int
    policy_name: str
    decision_reason: str
    queue_class: str
    candidates_evaluated: int = 1
    best_alternative_carbon: float | None = None
    instance_type: InstanceType = InstanceType.RESERVED
    preempted: bool = False
    completed_ticks: int = 0
    actual_instance_type: InstanceType = InstanceType.RESERVED
    capacity_wait_ticks: int = 0
    waited_for_capacity: bool = False
    triggered_on_demand_provision: bool = False


@dataclass(frozen=True)
class SimulationSummary:
    """Aggregate statistics for a completed simulation run.

    Produced by AccountingEngine.finalise(); written to summary.csv.

    Attributes:
        total_carbon: Sum of carbon_cost across all executed tasks (kgCO2).
        total_cost: Sum of money_cost across all executed tasks (£).
        tasks_executed: Number of tasks that completed successfully.
        tasks_filtered: Number of tasks discarded before simulation (e.g.
            below minimum duration threshold).
        simulation_start_tick: Arrival tick of the first task.
        simulation_end_tick: finish_tick of the last task to complete.
        mean_delay_ticks: Mean of delay_ticks across all executed tasks.
        max_delay_ticks: Maximum delay_ticks across all executed tasks.
        policy_name: Name of the scheduling policy used.
        config: The SimulationConfig that produced this run.
        cost_reserved: Sum of money_cost across tasks with
            instance_type == InstanceType.RESERVED (£). Defaults to 0.0
            so legacy test fixtures constructed before CP10 remain valid.
        cost_on_demand: Sum of money_cost across tasks with
            instance_type == InstanceType.ON_DEMAND (£).
        cost_spot: Sum of money_cost across tasks with
            instance_type == InstanceType.SPOT (£).
        on_demand_provisions: Number of on-demand instances provisioned
            during this run. Zero in unlimited mode.
        on_demand_decommissions: Number of on-demand instances torn down
            after min_uptime elapsed. Zero in unlimited mode.
        on_demand_peak_instances: Historical maximum number of concurrently
            active on-demand instances. Zero in unlimited mode.
        tasks_forced_to_on_demand: Number of tasks that exhausted the
            capacity-wait budget and were force-allocated to on-demand.
        tasks_queued_for_capacity: Number of tasks that waited at least one
            tick for a capacity slot.
        capacity_wait_ticks_mean: Mean capacity_wait_ticks across all tasks
            that were queued (tasks_queued_for_capacity > 0). 0.0 otherwise.
    """

    total_carbon: float
    total_cost: float
    tasks_executed: int
    tasks_filtered: int
    simulation_start_tick: int
    simulation_end_tick: int
    mean_delay_ticks: float
    max_delay_ticks: int
    policy_name: str
    config: SimulationConfig
    cost_reserved: float = 0.0
    cost_on_demand: float = 0.0
    cost_spot: float = 0.0
    on_demand_provisions: int = 0
    on_demand_decommissions: int = 0
    on_demand_peak_instances: int = 0
    tasks_forced_to_on_demand: int = 0
    tasks_queued_for_capacity: int = 0
    capacity_wait_ticks_mean: float = 0.0


@dataclass(frozen=True)
class CarbonWindow:
    """A carbon-intensity window defined by a start offset and duration.

    Attributes:
        start_hour: Offset in hours from the start of the carbon trace.
        window_hours: Duration of the window in hours. Must be positive.
    """

    start_hour: int
    window_hours: int

    def __post_init__(self) -> None:
        if self.start_hour < 0:
            raise ValueError(f"start_hour must be non-negative, got {self.start_hour}")
        if self.window_hours <= 0:
            raise ValueError(f"window_hours must be positive, got {self.window_hours}")


@dataclass(frozen=True)
class TaskWindow:
    """A task-trace window defined by a CSV path, start tick, and duration.

    Attributes:
        path: Path to the task trace CSV file. Must exist at construction time.
        start_tick: Tick offset within the trace to begin reading.
        window_ticks: Number of ticks to include. Must be positive.
    """

    path: Path
    start_tick: int
    window_ticks: int

    def __post_init__(self) -> None:
        if not self.path.exists():
            raise ValueError(f"task trace path does not exist: {self.path}")
        if self.start_tick < 0:
            raise ValueError(f"start_tick must be non-negative, got {self.start_tick}")
        if self.window_ticks <= 0:
            raise ValueError(f"window_ticks must be positive, got {self.window_ticks}")


@dataclass(frozen=True)
class ExperimentConfig:
    """Configuration for a YAML-driven multi-run experiment sweep.

    Drives enumeration over policies × task_traces × carbon_windows ×
    waiting_times. All Path fields are expected to be resolved to absolute
    paths before construction (done by the YAML loader in experiment.py).

    Attributes:
        name: Short identifier for the experiment; used as the output
            directory name under output_dir.
        description: Human-readable description stored in metadata.yaml.
        random_seed: Global seed propagated unchanged to every per-run
            SimulationConfig.
        carbon_trace_path: Path to the carbon-intensity CSV.
        carbon_windows: Non-empty sequence of CarbonWindow entries to sweep.
        task_traces: Non-empty sequence of TaskWindow entries to sweep.
        policies: Non-empty sequence of policy names (validated against
            POLICY_REGISTRY by the YAML loader).
        waiting_times: Non-empty sequence of waiting-time strings
            (e.g. "6x24"), parsed per-run by config.parse_waiting_times.
        output_dir: Root directory under which all run outputs are written.
        generate_charts: Whether to emit per-slice comparison charts.
    """

    name: str
    description: str
    random_seed: int
    carbon_trace_path: Path
    carbon_windows: tuple[CarbonWindow, ...]
    task_traces: tuple[TaskWindow, ...]
    policies: tuple[str, ...]
    waiting_times: tuple[str, ...]
    output_dir: Path
    generate_charts: bool = True
    instance_mixes: tuple[InstanceMix, ...] = ()
    start_weeks: tuple[int, ...] = ()
    preemption_rates_per_hour: tuple[float, ...] = (0.0,)
    reserved_cpu_capacities: tuple[int, ...] = ()
    spot_cpu_capacities: tuple[int, ...] = ()
    on_demand_min_uptime_hours: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if not self.carbon_windows:
            raise ValueError("carbon_windows must not be empty")
        if not self.task_traces:
            raise ValueError("task_traces must not be empty")
        if not self.policies:
            raise ValueError("policies must not be empty")
        if not self.waiting_times:
            raise ValueError("waiting_times must not be empty")


@dataclass(frozen=True)
class ExperimentResults:
    """Collected outputs from a completed multi-run experiment sweep.

    Produced by run_experiment(); used by post-processing steps (comparison
    CSVs, charts, metadata) that run after all individual runs complete.

    Attributes:
        name: Experiment name, echoed from ExperimentConfig.
        output_dir: Root output directory, echoed from ExperimentConfig.
        runs: One entry per completed run: (SimulationConfig,
            SimulationSummary, tuple[TaskResult, ...]). Must be non-empty.
    """

    name: str
    output_dir: Path
    runs: tuple[tuple[SimulationConfig, SimulationSummary, tuple[TaskResult, ...]], ...]

    def __post_init__(self) -> None:
        if not self.runs:
            raise ValueError("runs must not be empty")
