# Carbon-Aware Workload Scheduling Simulator — Codebase Context

**Purpose of this document**: comprehensive reference for an AI agent to understand the
current implementation. It covers every module, the data contracts they share, the
simulation execution flow, and the outputs produced. Read this before asking about or
modifying any part of the codebase.

**Repository root**: `mza16/`  
**Language**: Python 3.11+  
**Test suite**: 580 tests, 98% coverage (`python -m pytest`)  
**Key data directory**: `mza16/data/`  
**Experiment outputs**: `mza16/experiments/`

---

## Table of Contents

1. [Time Model and Constants](#1-time-model-and-constants)
2. [Data Contracts (models.py)](#2-data-contracts-modelspy)
3. [Module Dependency Map](#3-module-dependency-map)
4. [Data Loading](#4-data-loading)
5. [Scheduling Policies](#5-scheduling-policies)
6. [Scheduler Queue](#6-scheduler-queue)
7. [Accounting Engine](#7-accounting-engine)
8. [Simulation Engine](#8-simulation-engine)
9. [Output Writing](#9-output-writing)
10. [Metrics](#10-metrics)
11. [Visualisation](#11-visualisation)
12. [Single-Run Pipeline (main.py)](#12-single-run-pipeline-mainpy)
13. [YAML Experiment Sweep (experiment.py)](#13-yaml-experiment-sweep-experimentpy)
14. [Post-processing Scripts](#14-post-processing-scripts)
15. [CLI Reference](#15-cli-reference)
16. [Key Data Files](#16-key-data-files)
17. [Output File Schemas](#17-output-file-schemas)
18. [Known Limitations and Deferred Items](#18-known-limitations-and-deferred-items)

---

## 1. Time Model and Constants

All times in the simulator are stored in **ticks** (not seconds or hours).

| Constant | Value | Meaning |
|---|---|---|
| `TICK_SECONDS` | 5 | Real seconds per tick |
| `TICKS_PER_HOUR` | 720 | Ticks per hour (3600 / 5) |
| `TICKS_PER_5MIN` | 60 | Ticks per 5-minute carbon-trace sample (300 / 5) |

**Derived rule**: `carbon_window_hours × TICKS_PER_HOUR` = length of the simulated window
in ticks.

The carbon trace is at 5-minute resolution. Each 5-minute source sample is expanded to
60 ticks. A 168-hour window (1 week) yields `168 × 720 = 120,960` ticks.

---

## 2. Data Contracts (models.py)

All shared data types live in `src/models.py`. They are **frozen dataclasses** (immutable
after construction) except `CarbonTrace` (contains NumPy arrays, which cannot be frozen).

### 2.1 Constants

```python
TICK_SECONDS: int = 5
TICKS_PER_HOUR: int = 720
SHORT_QUEUE_THRESHOLD: int = 1440          # 2 hours in ticks
RESERVED_PRICE_PER_CPU_HOUR: float = 0.048 # £/CPU-hour
ON_DEMAND_PRICE_PER_CPU_HOUR: float = 0.096
SPOT_DISCOUNT_FACTOR: float = 0.40
DEFAULT_THRESHOLD_INTENSITY: float = 0.150  # kgCO2/kWh (hourly scale)
```

### 2.2 InstanceType enum

```python
class InstanceType(Enum):
    RESERVED  = "reserved"
    ON_DEMAND = "on_demand"
    SPOT      = "spot"
```

CSV serialisation always uses the `.value` string (lowercase). Tasks without an
`instance_type` column default to `RESERVED`.

### 2.3 InstanceMix

```python
@dataclass(frozen=True)
class InstanceMix:
    reserved_frac:  float         # fraction of tasks to assign as RESERVED
    on_demand_frac: float         # fraction to assign as ON_DEMAND
    spot_frac:      float         # fraction to assign as SPOT
    name: str = ""                # human-readable label (used in run dir names)
    # __post_init__ validates: each frac ∈ [0.0, 1.0]; sum = 1.0 ± 1e-6
```

Used only when a YAML experiment specifies `instance_mixes`. When `None`, the CSV
`instance_type` column (or RESERVED default) is used unchanged.

### 2.4 Task

```python
@dataclass(frozen=True)
class Task:
    task_id: int
    arrival_tick: int
    duration_ticks: int
    cpus: int
    waiting_window_ticks: int     # dual purpose: (1) carbon policy search horizon
                                   # — policies will not defer this task more than
                                   # this many ticks past arrival; (2) capacity
                                   # escalation threshold — under reserved/spot
                                   # saturation, a task waiting this many ticks
                                   # for a slot triggers force_allocate_on_demand().
    queue_class: str              # "short" | "long" | "uniform"
    duration_class: str           # "0-2h" | "2-6h" | "6-12h" | "12h+"
    resource_class: str           # "small" | "medium" | "large"
    instance_type: InstanceType = InstanceType.RESERVED
```

`queue_class` is determined by `duration_ticks < SHORT_QUEUE_THRESHOLD` when
`waiting_times` has two entries (dual-class mode). With one entry: always `"uniform"`.

### 2.5 CarbonTrace

```python
@dataclass                        # NOT frozen — NumPy arrays
class CarbonTrace:
    name: str
    source_intensities: np.ndarray  # kgCO2/kWh, one value per 5-min sample
    tick_intensities: np.ndarray    # kgCO2/kWh, one value per tick (60× expanded)
    start_index: int                # sample offset within the original CSV
    ticks_per_hour: int             # always 720

    def intensity_at(self, tick: int) -> float: ...
    # Returns tick_intensities[tick]

    def total_carbon(self, start_tick: int, duration_ticks: int, cpus: int) -> float: ...
    # Returns sum(tick_intensities[start_tick : start_tick + duration_ticks]) * cpus

    def subtrace(self, start_tick: int, length: int) -> np.ndarray: ...
    # Returns tick_intensities[start_tick : start_tick + length]
```

### 2.6 ScheduleDecision

```python
@dataclass(frozen=True)
class ScheduleDecision:
    start_offset: int             # ticks to defer from current_tick (0 = immediate)
    estimated_carbon: float       # total_carbon at chosen offset (kgCO2)
    policy_name: str
    reason: str                   # human-readable explanation
    candidates_evaluated: int = 1
    best_alternative_carbon: float | None = None
```

Returned by every `policy.schedule()` call. `scheduled_tick = arrival_tick + start_offset`.

### 2.7 SimulationConfig

```python
@dataclass(frozen=True)
class SimulationConfig:
    # Required
    carbon_trace_path: Path
    task_trace_path: Path
    carbon_start_hour: int        # where in the trace to start (hours from row 0)
    carbon_window_hours: int      # 0 = load to end of trace
    waiting_times: tuple[int, ...] # one int = uniform; two ints = dual-class (in ticks)
    policy_name: str              # key into POLICY_REGISTRY
    output_dir: Path
    verbose: bool
    random_seed: int
    tick_seconds: int             # always 5

    # Optional with defaults
    source_resolution_minutes: int = 5   # only 5 is valid
    task_start_tick: int = 0             # filter: keep tasks with arrival >= this
    task_window_ticks: int = 0           # filter: 0 = no upper limit
    explain_task_id: int | None = None   # triggers --explain-task output
    price_reserved: float  = 0.048       # £/CPU-hour
    price_on_demand: float = 0.096
    price_spot: float      = 0.0576      # on_demand * (1 - 0.40)
    preemption_rate_per_hour: float = 0.0  # 0.0 = no preemption
    instance_mix: InstanceMix | None = None  # None = use CSV column or RESERVED default

    # Capacity provisioning (CP14)
    reserved_cpu_capacity: int = 0       # 0 = unlimited mode (CapacityPool bypassed)
    spot_cpu_capacity: int = 0           # CPUs in the spot pool (allocated first)
    on_demand_cpu_per_instance: int = 16 # default size of provisioned on-demand instance
    on_demand_min_uptime_ticks: int = 720  # minimum idle ticks before decommission (1 h)
```

### 2.8 TaskResult

```python
@dataclass(frozen=True)
class TaskResult:
    task_id: int
    arrival_tick: int
    scheduled_tick: int
    actual_start_tick: int
    finish_tick: int              # actual_start_tick + completed_ticks
    duration_ticks: int           # original full duration (unchanged by preemption)
    cpus: int
    carbon_cost: float            # kgCO2, computed over completed_ticks
    money_cost: float             # £, computed over completed_ticks
    delay_ticks: int              # actual_start_tick - arrival_tick
    policy_name: str
    decision_reason: str
    queue_class: str
    candidates_evaluated: int = 1
    best_alternative_carbon: float | None = None
    instance_type: InstanceType = InstanceType.RESERVED
    preempted: bool = False          # True if task was interrupted by spot preemption
    completed_ticks: int = 0         # ticks actually executed (≤ duration_ticks)

    # Capacity provisioning (CP14)
    actual_instance_type: InstanceType = InstanceType.RESERVED
    # The pool the task actually ran on. In unlimited mode == instance_type.
    # In constrained mode the pool may differ from the requested type
    # (e.g. SPOT-tagged task allocated to a free RESERVED slot).
    capacity_wait_ticks: int = 0     # ticks spent waiting for a free CPU slot
    waited_for_capacity: bool = False  # True if the task ever queued for capacity
    triggered_on_demand_provision: bool = False
    # True if the wait exceeded waiting_window_ticks and force_allocate_on_demand() fired
```

**Note**: `completed_ticks` is always set explicitly by `AccountingEngine.record()`.
The default of `0` is a frozen-dataclass limitation — it is never the operative value
in a properly-constructed `TaskResult`.

### 2.9 SimulationSummary

```python
@dataclass(frozen=True)
class SimulationSummary:
    total_carbon: float           # kgCO2, sum over all TaskResult.carbon_cost
    total_cost: float             # £, sum over all TaskResult.money_cost
    tasks_executed: int
    tasks_filtered: int
    simulation_start_tick: int
    simulation_end_tick: int      # max(finish_tick) across all results
    mean_delay_ticks: float
    max_delay_ticks: int
    policy_name: str
    config: SimulationConfig      # the config that produced this run
    cost_reserved: float = 0.0   # per-type cost breakdown
    cost_on_demand: float = 0.0
    cost_spot: float = 0.0

    # Capacity provisioning (CP14)
    on_demand_provisions: int = 0       # total force_allocate_on_demand() calls
    on_demand_decommissions: int = 0    # total decommission_idle_on_demand() removals
    on_demand_peak_instances: int = 0   # historical max concurrent on-demand instances
    tasks_forced_to_on_demand: int = 0  # tasks whose wait exceeded waiting_window_ticks
    tasks_queued_for_capacity: int = 0  # tasks that ever queued (capacity_wait_ticks > 0)
    capacity_wait_ticks_mean: float = 0.0  # mean wait across queued tasks
```

### 2.10 ExperimentConfig

```python
@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    description: str
    random_seed: int
    carbon_trace_path: Path
    carbon_windows: tuple[CarbonWindow, ...]
    task_traces: tuple[TaskWindow, ...]
    policies: tuple[str, ...]
    waiting_times: tuple[str, ...]  # e.g. ("6x24",) — parsed later to ticks
    output_dir: Path
    generate_charts: bool = True
    instance_mixes: tuple[InstanceMix, ...] = ()        # empty = no mix axis
    start_weeks: tuple[int, ...] = ()                   # empty = no season axis
    preemption_rates_per_hour: tuple[float, ...] = (0.0,)  # default = one pass, no preemption

    # Capacity provisioning sweep axes (CP14)
    reserved_cpu_capacities: tuple[int, ...] = ()       # empty = single pass at 0 (unlimited)
    spot_cpu_capacities: tuple[int, ...] = ()           # empty = single pass at 0
    on_demand_min_uptime_hours: tuple[float, ...] = ()  # empty = single pass at 1.0 h
```

`CarbonWindow(start_hour, window_hours)` and `TaskWindow(path, start_tick, window_ticks)`
are small frozen dataclasses defined in `models.py`.

---

## 3. Module Dependency Map

```
models.py               ← data contracts only; no imports from src/
    ↓
config.py               ← CLI argument parsing → SimulationConfig
carbon_data.py          ← CarbonTrace loading from CSV
workload.py             ← Task list loading from CSV
    ↓
policy.py               ← SchedulingPolicy ABC + 4 concrete implementations
spot.py                 ← SpotPreemptionEngine (used by simulator only)
capacity.py             ← CapacityPool + OnDemandInstance (used by simulator only)
scheduler.py            ← Scheduler heap queue (used by simulator only)
    ↓
accounting.py           ← CarbonAccountant + CostAccountant + AccountingEngine
    ↓
simulator.py            ← run_simulation() — _run_unlimited / _run_constrained
    ↓
metrics.py              ← EvaluationReport + PolicyComparison
visualisation.py        ← VisualisationEngine (matplotlib charts)
output.py               ← write_summary() + write_details() + write_comparison_csv()
    ↓
main.py                 ← CLI entry point (_run_single_config, _run_compare)
experiment.py           ← YAML-driven multi-run sweep (load_experiment_yaml, run_experiment)
```

---

## 4. Data Loading

### 4.1 Carbon trace — `src/carbon_data.py`

**Entry point**: `load_carbon_trace(config: SimulationConfig) -> CarbonTrace`

**Input**: `data/snapshots_2026-02-10_GB-2025-5_minute.csv`  
**Format**: columns `datetime` and `Carbon intensity gCO2eq/kWh (direct)`  
**Resolution**: 5 minutes per row — 105,120 rows for all of 2025

**Processing steps**:
1. Read CSV with pandas; validate column exists; validate all values ≥ 0
2. Divide by 1000 → convert gCO2eq/kWh to kgCO2/kWh
3. Slice to window: start at `carbon_start_hour × 12` samples; end after `carbon_window_hours × 12` samples (0 = no end)
4. Expand each 5-min sample to 60 ticks: `tick_intensity = sample_value / 60` — this
   ensures `sum(tick_intensities over 60 ticks) == source_intensity`
5. Return `CarbonTrace` with both arrays

**Key constant**: `TICKS_PER_5MIN = 60` (from `carbon_data.py`).

### 4.2 Task trace — `src/workload.py`

**Entry point**: `load_tasks(config: SimulationConfig, mix: InstanceMix | None = None, seed: int = 0) -> list[Task]`

**Input**: SWF-derived CSV with columns `arrival_time`, `length`, `cpus` (all in seconds). Optional `instance_type` column.

**Processing steps**:
1. `_load_raw_tasks(path)` — read CSV; validate schema; convert `arrival_time` and `length` from seconds to ticks by integer division by `TICK_SECONDS=5`. Builds DataFrame with `task_id`, `arrival_tick`, `duration_ticks`, `cpus`, `instance_type`.
2. `_filter_short_tasks(df)` — remove tasks with `duration_ticks < MIN_DURATION_TICKS=60` (= 5 minutes)
3. `_apply_task_window(df, config)` — filter by `[task_start_tick, task_start_tick + task_window_ticks)`. When `task_start_tick > 0`, arrival_ticks are shifted down so that tick 0 aligns with the start of the window.
4. **Instance-mix override** (if `mix is not None`): uses `numpy.random.default_rng(seed).choice([RESERVED, ON_DEMAND, SPOT], size=n, p=[reserved_frac, on_demand_frac, spot_frac])` to override each task's `instance_type`.
5. For each surviving row: assign `queue_class` and `waiting_window_ticks` via `_assign_queue_and_window`, compute `duration_class` and `resource_class`, construct `Task` object.

**Queue classification**:
- One `waiting_times` entry → all tasks: `queue_class="uniform"`, `waiting_window_ticks=waiting_times[0]`
- Two entries → tasks with `duration_ticks < SHORT_QUEUE_THRESHOLD (1440)` → `"short"` / first entry; others → `"long"` / second entry

**Dual purpose of `waiting_window_ticks`**: this single field governs both
(1) the carbon policy's deferral search horizon and (2) the capacity-pool
escalation threshold. Under capacity pressure, a task waiting this many ticks
for a free reserved or spot CPU slot triggers `force_allocate_on_demand()`.
This means the dual-class system also acts as an **SLA tier system**:
short-class tasks (small `waiting_window_ticks`) escalate to on-demand
faster than long-class tasks under identical capacity pressure. The
checkpoint-12 integration test reports a 1.25× short:long provisioning
ratio on the canonical RICC-mixed week-27 fixture as evidence of this.

**Duration classes** (inclusive upper bounds):
- `"0-2h"`: ≤ 1440 ticks, `"2-6h"`: ≤ 4320, `"6-12h"`: ≤ 8640, `"12h+"`: > 8640

**Resource classes**: `"small"` (cpus ≤ 4), `"medium"` (5–16), `"large"` (> 16)

---

## 5. Scheduling Policies

All in `src/policy.py`. All implement:

```python
class SchedulingPolicy(ABC):
    def schedule(self, task: Task, current_tick: int, trace: CarbonTrace) -> ScheduleDecision:
```

The simulation calls `policy.schedule(task, arrival_tick, trace)` exactly once per task.
The returned `ScheduleDecision.start_offset` determines `scheduled_tick = arrival_tick + start_offset`.

### 5.1 BaselinePolicy (`"baseline"`)

- Always returns `start_offset=0` (run at arrival tick, no deferral).
- `candidates_evaluated=1`, `best_alternative_carbon=None`.
- The zero-delay reference point for all comparisons.

### 5.2 LowestIntensityPolicy (`"lowest"`)

- Scans all ticks `offset ∈ [0, waiting_window_ticks]` (step 1).
- Selects the offset with the **minimum instantaneous intensity** at `intensity_at(arrival_tick + offset)`.
- Reports `estimated_carbon = total_carbon(chosen_offset, duration, cpus)` (integrated, for unit consistency with other policies, even though selection is by scalar intensity).
- **Known trap**: for long-duration tasks, a low instantaneous-intensity tick may be followed by many high-intensity ticks, making the integrated total worse than Baseline.
- `candidates_evaluated` = number of offsets scanned.

### 5.3 WindowOptimalPolicy (`"window"`)

- Scans hourly-aligned offsets `offset ∈ {0, TICKS_PER_HOUR, 2×TICKS_PER_HOUR, …, ≤ waiting_window_ticks}`.
- Selects the offset with the **minimum integrated carbon** over the task's full `duration_ticks`.
- Selection criterion and `estimated_carbon` are the same quantity.
- Strictly dominates Baseline (offset 0 is always in its candidate set).
- `candidates_evaluated` = number of hourly-aligned offsets scanned (max ~25 for a 24h window).

### 5.4 ThresholdDeferralPolicy (`"threshold"`)

```python
ThresholdDeferralPolicy(threshold: float = DEFAULT_THRESHOLD_INTENSITY)
```

- **If** `trace.intensity_at(arrival_tick) ≤ threshold`: run immediately (`start_offset=0`). Identical to Baseline.
- **Else**: delegate to `WindowOptimalPolicy.schedule(...)`. The returned `ScheduleDecision` is re-wrapped with `policy_name="threshold"`.
- Default `threshold = 0.150 kgCO2/kWh`. **Unit note**: this is in kgCO2/kWh at hourly scale, but `intensity_at()` returns per-tick values (÷720). GB 2025 tick intensities are all ≤ 2.58 × 10⁻⁴ kgCO2/kWh — all below the default threshold. The default therefore always triggers immediate execution (identical to Baseline) unless `threshold` is tuned to tick-scale values.

### 5.5 POLICY_REGISTRY

```python
POLICY_REGISTRY: dict[str, type[SchedulingPolicy]] = {
    "baseline":  BaselinePolicy,
    "lowest":    LowestIntensityPolicy,
    "window":    WindowOptimalPolicy,
    "threshold": ThresholdDeferralPolicy,
}
```

---

## 6. Scheduler Queue

`src/scheduler.py` — `Scheduler` wraps a `heapq`.

```python
class QueueEntry:
    task: Task
    scheduled_tick: int           # arrival_tick + start_offset
    insertion_order: int          # monotonically increasing, for deterministic tie-breaking
    decision: ScheduleDecision

class Scheduler:
    def submit(self, task: Task, decision: ScheduleDecision, current_tick: int) -> None:
        # scheduled_tick = current_tick + decision.start_offset
        # pushes QueueEntry onto heap keyed by (scheduled_tick, insertion_order)

    def release(self, current_tick: int) -> list[QueueEntry]:
        # pops all entries where scheduled_tick <= current_tick
        # returns them in scheduled_tick order (ties broken by insertion_order)

    def pending_count(self) -> int:
        # len of the heap
```

---

## 7. Accounting Engine

`src/accounting.py`

### CarbonAccountant

```python
class CarbonAccountant:
    def compute(self, task, actual_start_tick, trace, completed_ticks=None) -> float:
        ticks = completed_ticks if completed_ticks is not None else task.duration_ticks
        return trace.total_carbon(actual_start_tick, ticks, task.cpus)
        # = sum(tick_intensities[actual_start_tick : actual_start_tick + ticks]) * cpus
```

### CostAccountant

```python
class CostAccountant:
    # __init__ builds price table from config.price_{reserved,on_demand,spot}
    def compute(self, task, completed_ticks=None) -> float:
        ticks = completed_ticks if completed_ticks is not None else task.duration_ticks
        cpu_hours = task.cpus * ticks / TICKS_PER_HOUR
        return cpu_hours * self._prices[task.instance_type]
```

### AccountingEngine

```python
class AccountingEngine:
    def record(self, entry: QueueEntry, actual_start_tick: int,
               preempted: bool = False, completed_ticks: int | None = None,
               actual_instance_type: InstanceType | None = None,
               capacity_wait_ticks: int = 0,
               waited_for_capacity: bool = False,
               triggered_on_demand_provision: bool = False) -> TaskResult:
        actual_completed = completed_ticks if completed_ticks is not None else task.duration_ticks
        # actual_instance_type=None → fall back to task.instance_type (unlimited mode).
        # When the simulator passes a value, pricing uses that pool's rate.
        carbon_cost = CarbonAccountant.compute(task, actual_start_tick, trace, actual_completed)
        money_cost  = CostAccountant.compute(task, actual_completed,
                                             actual_instance_type=actual_instance_type)
        # constructs TaskResult with all fields set
        # finish_tick = actual_start_tick + actual_completed

    def finalise(self) -> tuple[list[TaskResult], SimulationSummary]:
        # aggregates carbon, cost, delays, per-type cost totals (using
        # r.actual_instance_type for cost_by_type), then returns
        # (results_copy, summary). Capacity-pool aggregates
        # (on_demand_provisions, on_demand_peak_instances, etc.) are patched
        # onto the returned SimulationSummary by the simulator via
        # dataclasses.replace() — accounting.py is unaware of CapacityPool.
```

**Key invariant**: `carbon_cost` and `money_cost` are both prorated over `completed_ticks`.
For non-preempted tasks `completed_ticks == duration_ticks`, so results are identical to
pre-preemption behaviour. For preempted tasks, cost is strictly less than full-duration cost.

---

## 8. Simulation Engine

`src/simulator.py` — `run_simulation()`

### Signature

```python
def run_simulation(
    config: SimulationConfig,
    carbon_trace: CarbonTrace,
    tasks: list[Task],             # sorted by arrival_tick ascending
    policy: SchedulingPolicy,
) -> tuple[SimulationSummary, list[TaskResult]]:
```

### Tick Loop

`run_simulation()` dispatches between two paths based on
`config.reserved_cpu_capacity`:

| Path | Trigger | Behaviour |
|---|---|---|
| `_run_unlimited` | `reserved_cpu_capacity == 0` | Pre-CP14 verbatim copy. No `CapacityPool` is created. `actual_instance_type = task.instance_type` is passed through to `accounting.record()`. Backwards-compatibility gate: produces byte-identical results to all prior checkpoints. |
| `_run_constrained` | `reserved_cpu_capacity > 0` | Capacity-aware loop with three additional phases per tick: try-allocate, force-allocate-on-escalation, decommission-idle. |

The two paths share no code — `_run_unlimited` is a literal copy of the
pre-CP14 loop body to guarantee zero behavioural drift.

**Constrained-mode tick phases (per tick)**:

1. **Submit** arriving tasks (identical to unlimited).
2. **Release** entries due at this tick from the scheduler (identical).
3. **Try allocate**: for each released entry, call
   `pool.try_allocate(task, current_tick)`. Returns the assigned `InstanceType`
   (SPOT first, then RESERVED) or `None` if both pools are saturated.
4. **Queue or escalate** when allocation fails:
   - Increment the per-task `capacity_wait_ticks` counter; mark
     `waited_for_capacity = True`.
   - Re-queue the entry for `current_tick + 1`.
   - When `capacity_wait_ticks >= task.waiting_window_ticks`, call
     `pool.force_allocate_on_demand(task, current_tick)` immediately — the
     task does not wait one more tick. `triggered_on_demand_provision = True`
     and the task is recorded with `actual_instance_type = ON_DEMAND`.
5. **Record** allocated tasks via `accounting.record(...)` with their
   `actual_instance_type` and capacity fields set.
6. **Release on completion / preemption**: call `pool.release(task, alloc, finish_tick)`
   for any task whose `finish_tick <= current_tick`. SPOT preemption (when
   the pool allocated SPOT) also triggers `pool.release()` at the preempt tick.
7. **Decommission**: `pool.decommission_idle_on_demand(current_tick)` tears
   down on-demand instances whose `last_idle_tick` is `>= min_uptime_ticks`
   ticks ago.

After the loop, the simulator patches capacity-pool aggregates
(`on_demand_provisions`, `on_demand_peak_instances`, `tasks_forced_to_on_demand`,
`tasks_queued_for_capacity`, `capacity_wait_ticks_mean`, `on_demand_decommissions`)
onto the `SimulationSummary` returned by `accounting.finalise()` using
`dataclasses.replace()`.

**Unlimited-mode tick loop (verbatim pre-CP14)**:

```
Initialise Scheduler, AccountingEngine

for current_tick in range(len(carbon_trace.tick_intensities)):

    # ── Submit arriving tasks ──────────────────────────────────────────
    while tasks[task_idx].arrival_tick <= current_tick:
        decision = policy.schedule(task, current_tick, carbon_trace)
        scheduler.submit(task, decision, current_tick)
        task_idx++

    # ── Release and account for due tasks ─────────────────────────────
    for entry in scheduler.release(current_tick):
        task = entry.task

        if task.instance_type == SPOT and config.preemption_rate_per_hour > 0:
            # Derive per-task seed (Knuth multiplicative hash)
            task_seed = (config.random_seed * 2654435761 + task.task_id) % 2**32
            engine = SpotPreemptionEngine(config.preemption_rate_per_hour, task_seed)
            preempt_tick = engine.next_preemption_tick(
                current_tick, current_tick + task.duration_ticks
            )
            if preempt_tick is not None:
                accounting.record(entry, current_tick,
                                  preempted=True,
                                  completed_ticks=preempt_tick - current_tick)
            else:
                accounting.record(entry, current_tick,
                                  preempted=False,
                                  completed_ticks=task.duration_ticks)
        else:
            # RESERVED, ON_DEMAND, or rate=0 → never preempted
            accounting.record(entry, current_tick,
                              completed_ticks=task.duration_ticks)

    # ── Early exit ────────────────────────────────────────────────────
    if all tasks submitted AND scheduler is empty:
        break

results, summary = accounting.finalise()
return summary, results
```

### SpotPreemptionEngine (`src/spot.py`)

```python
class SpotPreemptionEngine:
    def __init__(self, rate_per_hour: float, seed: int) -> None:
        self._p = min(rate_per_hour / TICKS_PER_HOUR, 1.0) if rate_per_hour > 0 else 0.0
        self._rng = numpy.random.default_rng(seed)

    def next_preemption_tick(self, start_tick: int, max_tick: int) -> int | None:
        # Returns None if rate=0, max_tick <= start_tick, or no preemption fires.
        # Otherwise: offset = rng.geometric(p) - 1
        #            tick = start_tick + offset
        #            return tick if tick < max_tick else None
```

**Model**: Bernoulli-per-tick with `p = rate_per_hour / 720`. Geometric inter-arrival is
mathematically equivalent to the Bernoulli process but O(1) instead of O(duration_ticks).

**Per-task seed formula**: `(run_seed × 2654435761 + task_id) % 2**32` (Knuth
multiplicative hash — stable across Python processes, unlike `hash()`).

**Rate=0 is always a no-op**: with `rate=0.0`, `_p=0.0`, and `next_preemption_tick`
always returns `None`. Pre-existing results are numerically preserved.

### CapacityPool (`src/capacity.py`)

```python
@dataclass
class OnDemandInstance:
    cpus: int
    provision_tick: int
    last_idle_tick: int | None        # None while busy; set on release

class CapacityPool:
    def __init__(self, config: SimulationConfig) -> None: ...
    def try_allocate(self, task: Task, current_tick: int) -> InstanceType | None:
        # Spot-first priority, RESERVED fallback. Returns None if both saturated.
        # Unlimited-mode invariant: when reserved_cpu_capacity == 0, always
        # returns task.instance_type and never increments any counter.
    def force_allocate_on_demand(self, task: Task, current_tick: int) -> InstanceType:
        # Provisions a new OnDemandInstance of size max(task.cpus, on_demand_cpu_per_instance).
        # Increments total_provisions and on_demand_active_count; updates peak.
        # Returns InstanceType.ON_DEMAND.
    def release(self, task: Task, alloc: InstanceType, current_tick: int) -> None:
        # Frees CPUs from the correct pool. For ON_DEMAND, sets last_idle_tick.
    def decommission_idle_on_demand(self, current_tick: int) -> int:
        # Tears down instances where (current_tick - last_idle_tick) >= min_uptime_ticks.
        # Returns the count torn down; increments total_decommissions.
```

**Unlimited-mode bypass**: `reserved_cpu_capacity == 0` → `try_allocate()`
always returns `task.instance_type` and never queues. The simulator's
`_run_unlimited` path skips all capacity-pool calls entirely.

**On-demand sizing**: `force_allocate_on_demand()` provisions
`max(task.cpus, on_demand_cpu_per_instance)` per instance, so any single task
always fits in one instance even when its CPU count exceeds the default.

---

## 9. Output Writing

`src/output.py`

### `write_summary(summary, output_dir) -> Path`

Writes `output_dir/summary.csv` — **one row per run**:

| Column | Source |
|---|---|
| `policy_name` | `summary.policy_name` |
| `tasks_executed` | `summary.tasks_executed` |
| `tasks_filtered` | `summary.tasks_filtered` |
| `total_carbon` | kgCO2 |
| `total_cost` | £ |
| `cost_reserved` / `cost_on_demand` / `cost_spot` | per-type £ totals |
| `simulation_start_tick` | first arrival tick |
| `simulation_end_tick` | max `finish_tick` |
| `mean_delay_ticks` | mean of `delay_ticks` |
| `max_delay_ticks` | max of `delay_ticks` |
| `preemption_rate_per_hour` | from `config` |
| `carbon_trace_path` | absolute path |
| `carbon_trace_hash` | SHA-256 of trace CSV |
| `mix_name` | `config.instance_mix.name` or `"reserved"` |
| `carbon_start_hour` | from `config` |
| `task_trace_path` | absolute path |
| `on_demand_provisions` | total `force_allocate_on_demand()` calls (0 in unlimited mode) |
| `on_demand_decommissions` | total `decommission_idle_on_demand()` removals |
| `on_demand_peak_instances` | historical max concurrent on-demand instances |
| `tasks_forced_to_on_demand` | tasks whose wait exceeded `waiting_window_ticks` |
| `tasks_queued_for_capacity` | tasks that ever queued for a CPU slot |
| `capacity_wait_ticks_mean` | mean wait across queued tasks |

### `write_details(results, output_dir) -> Path`

Writes `output_dir/details.csv` — **one row per task**:

`task_id`, `arrival_tick`, `scheduled_tick`, `actual_start_tick`, `finish_tick`,
`duration_ticks`, `cpus`, `carbon_cost`, `money_cost`, `delay_ticks`, `policy_name`,
`decision_reason`, `queue_class`, `candidates_evaluated`, `best_alternative_carbon`,
`instance_type`, `actual_instance_type`, `capacity_wait_ticks`, `waited_for_capacity`,
`triggered_on_demand_provision`

`actual_instance_type` is the pool the task actually ran on (may differ from
the requested `instance_type` under capacity pressure). `waited_for_capacity`
and `triggered_on_demand_provision` are written as Python-style `True`/`False`
strings.

### `write_comparison_csv(comparison, output_dir) -> Path`

Writes `output_dir/comparison.csv` — **one row per policy** in a cross-policy comparison:

`policy_name`, `total_carbon`, `pct_vs_baseline`, `mean_delay_ticks`, `delay_p95`,
`carbon_rank`, `on_pareto_frontier`

---

## 10. Metrics

`src/metrics.py`

### EvaluationReport

Wraps a `SimulationSummary` with additional derived metrics computed from `TaskResult` records:

```python
EvaluationReport.from_run(summary, task_results) -> EvaluationReport
# Computes: delay_p50, delay_p95, delay_p99
#           per_queue_class: dict[str, int]      (task counts by queue class)
#           per_decision_reason: dict[str, int]  (task counts by reason string)
#           per_resource_class: dict[str, int]   (task counts by cpu bucket)
```

### PolicyComparison

Groups multiple `EvaluationReport` objects and computes cross-policy deltas relative to
a named baseline policy:

```python
comparison = PolicyComparison(reports=[...], baseline_policy_name="baseline")
comparison.pct_vs_baseline("window")    # carbon saving % (negative = better)
comparison.ranking_by_carbon()          # policy names sorted ascending by total_carbon
comparison.pareto_frontier()            # policies on (carbon, delay) Pareto front
comparison.to_rows()                    # list of dict for CSV writing
```

---

## 11. Visualisation

`src/visualisation.py` — `VisualisationEngine`

Charts are emitted after a run. They are **never** required for correctness; all
production experiments use `--skip-charts`.

| Chart | When | Description |
|---|---|---|
| `carbon_timeline.png` | single run | Per-tick carbon intensity + task schedule overlay |
| `task_trace.png` | single run | Task arrival pattern and duration distribution |
| `decision_overlay.png` | single run | Scheduled vs arrival ticks, delay distribution |
| `policy_comparison.png` | `--compare` mode | Bar chart comparing total carbon across policies |
| `carbon_vs_delay.png` | `--compare` mode | Scatter: carbon saving% vs mean delay |
| `savings_waterfall.png` | `--compare` mode | Waterfall from baseline to each policy |
| `decision_explainability.png` | `--explain-task N` | Candidate offsets + chosen offset for task N |

---

## 12. Single-Run Pipeline (main.py)

```
main() → parse_args() → dispatch:

  ┌─ Simulation mode (default) ──────────────────────────────────────┐
  │  config = parse_config(argv)                                     │
  │  _run_single_config(config, skip_charts)                         │
  │      load_carbon_trace(config)  →  CarbonTrace                   │
  │      load_tasks(config, mix=config.instance_mix, seed=random_seed)│
  │      POLICY_REGISTRY[config.policy_name]()  →  policy            │
  │      run_simulation(config, trace, tasks, policy)                │
  │          → SimulationSummary, list[TaskResult]                    │
  │      write_summary(summary, config.output_dir)   → summary.csv   │
  │      write_details(results, config.output_dir)   → details.csv   │
  │      (optional) --explain-task → print explanation + chart 7     │
  │      (optional) emit single-run charts 1, 2, 3                   │
  └──────────────────────────────────────────────────────────────────┘

  ┌─ Comparison mode (--compare dir1 dir2 …) ────────────────────────┐
  │  For each dir: read summary.csv + details.csv                    │
  │  Build EvaluationReport per run                                  │
  │  PolicyComparison(reports, baseline_policy_name)                 │
  │  write_comparison_csv → comparison.csv                           │
  │  Print ranking table to stdout                                   │
  │  Emit cross-policy charts 4, 5, 6                                │
  └──────────────────────────────────────────────────────────────────┘
```

---

## 13. YAML Experiment Sweep (experiment.py)

### YAML Schema

```yaml
experiment:
  name: my-experiment
  description: "..."
  random_seed: 42
  output_dir: experiments/my-experiment
  generate_charts: false          # default true; set false for large sweeps

carbon_trace: data/snapshots_2026-02-10_GB-2025-5_minute.csv

carbon_windows:
  - {start_hour: 4536, window_hours: 168}    # week 27
  - {start_hour: 120,  window_hours: 168}    # winter

task_traces:
  - {path: data/profiles/ricc-mixed.csv, start_tick: 604800, window_ticks: 120960}

policies: [baseline, lowest, window, threshold]

waiting_times: ["6x24"]           # "6x24" → (4320, 17280) ticks (6h short, 24h long queue)
                                  # "24"   → (17280,) ticks (24h uniform queue)

# Optional new axes (CP13):
instance_mixes:
  - {name: reserved-only,   reserved: 1.0, on_demand: 0.0, spot: 0.0}
  - {name: mixed-10pct-spot, reserved: 0.7, on_demand: 0.2, spot: 0.1}

start_weeks: [1, 27, 40]          # ISO weeks; converted to carbon_start_hour = (week-1)*168

preemption_rates_per_hour: [0.0, 0.01, 0.05]  # default [0.0]
```

### Run Enumeration

`_enumerate_runs(cfg)` produces the Cartesian product:

```
for policy in policies:
  for task_trace in task_traces:
    for carbon_window in carbon_windows:
      for waiting_time in waiting_times:
        for instance_mix in instance_mixes (or [None]):
          for start_week in start_weeks (or [None]):
            for preemption_rate in preemption_rates_per_hour:
              → one SimulationConfig
```

If `instance_mixes` is empty, one transparent pass with `mix=None`. If `start_weeks` is
empty, `carbon_start_hour` is taken from the `carbon_window` directly. If
`preemption_rates_per_hour` has one entry (default), no `_pr{rate}` suffix is added to
run directory names.

**Run directory naming**:
```
<output_dir>/runs/<policy>_<trace_stem>_cs<carbon_start_hour>_w<window_hours>_wt<waiting>[_m<mix_name>][_sw<week>][_pr<rate>]/
```

### Execution

```
run_experiment(yaml_path):
  load_experiment_yaml(yaml_path)       → ExperimentConfig
  _enumerate_runs(cfg)                  → list[SimulationConfig]
  for each run_config:
      _run_single_config(run_config, skip_charts=True)
      → summary.csv + details.csv in run output_dir
  _emit_comparison_csvs                 → comparisons/<slice>/comparison.csv
  _emit_slice_charts (if generate_charts)
  _write_metadata                       → metadata.yaml
```

After a sweep, run `scripts/build_matrix.py` (see §14) to produce the recommendation
matrix from all per-run `summary.csv` files.

---

## 14. Post-processing Scripts

### `scripts/build_matrix.py`

**Input**: per-run `summary.csv` files under a `runs/` directory  
**Output**: `recommendation_matrix.csv`

```python
build_matrix(runs_dir: Path) -> pd.DataFrame
# Reads all runs/*/summary.csv
# Derives 'profile' from task_trace_path column (Path.stem)
# Calls build_matrix_from_summaries(df)

build_matrix_from_summaries(df: pd.DataFrame) -> pd.DataFrame
# Groups by (profile, carbon_start_hour, mix_name, preemption_rate_per_hour)
# Within each slice: computes pct_vs_baseline vs the "baseline" policy row
# Emits per-policy columns:
#   {policy}_pct_vs_baseline, {policy}_mean_delay_ticks,
#   {policy}_pct_preempted (placeholder 0.0), {policy}_total_cost_gbp
# Backward-compatible: missing mix_name defaults to "reserved"; missing rate defaults to 0.0
```

### `scripts/plot_matrix.py`

Reads `experiments/cp12-matrix/recommendation_matrix.csv` and produces 4 dissertation
figures in `docs/diagrams/dissertation/`:
- `cp12-recommendation-heatmap.png` — YlGn heatmap of carbon savings
- `cp12-carbon-delay-scatter.png` — scatter of saving% vs mean delay (hours)
- `cp12-policy-ranking-bars.png` — mean savings per season
- `cp12-threshold-sensitivity.png` — dual-axis Threshold sensitivity curve

### `scripts/plot_instance_mix.py`

**Requires pilot experiment to have been run first.**

Reads `experiments/instance-mix-pilot/recommendation_matrix.csv` and produces:
- `experiments/instance-mix-pilot/charts/ch6-instance-mix.png` — grouped bar chart
  of carbon saving% by instance mix at `preemption_rate=0.01`, with a Window sensitivity
  line overlay across three rates.

### `scripts/build_profiles.py`

Creates the three profile CSVs (`ricc-short.csv`, `ricc-long.csv`, `ricc-mixed.csv`)
from `data/ricc-input.csv` by filtering: SHORT = `run_time < 7200 s`,
LONG = `run_time ≥ 7200 s`, MIXED = full trace.

---

## 15. CLI Reference

### Single run

```bash
python -m src.main \
  --carbon-trace  data/snapshots_2026-02-10_GB-2025-5_minute.csv \
  --task-trace    data/profiles/ricc-mixed.csv \
  --policy        window \
  --output-dir    experiments/my-run \
  --waiting-times 6x24 \
  --carbon-window-hours 168 \
  --carbon-start-hour   4536 \
  [--task-start-tick   604800] \
  [--task-window-ticks 120960] \
  [--random-seed       42] \
  [--skip-charts] \
  [--explain-task 0] \
  [--reserved-cpu-capacity   N] \
  [--spot-cpu-capacity       N] \
  [--on-demand-cpu-per-instance N] \
  [--on-demand-min-uptime-hours H]
```

`--waiting-times` format: `"N"` (uniform, N hours) or `"NxM"` (dual-class, N h short / M h long).

**Capacity provisioning args** (CP14):

| Arg | Default | Notes |
|---|---|---|
| `--reserved-cpu-capacity N` | 0 | 0 = unlimited mode (`CapacityPool` bypassed). |
| `--spot-cpu-capacity N` | 0 | CPUs in the spot pool. Allocated before reserved. |
| `--on-demand-cpu-per-instance N` | 16 | Default size per provisioned on-demand instance. |
| `--on-demand-min-uptime-hours H` | 1.0 | Float hours; converted to ticks via `× TICKS_PER_HOUR`. Idle on-demand instances are decommissioned only after this duration. |

All four reject negative values at parse time via `argparse.ArgumentTypeError`.

### Comparison mode

```bash
python -m src.main \
  --compare experiments/baseline-run experiments/lowest-run experiments/window-run \
  --output-dir experiments/comparison-out
```

### YAML sweep

```bash
python -m src.experiment experiments/cp12-matrix/cp12-matrix.yaml [--skip-charts]
```

---

## 16. Key Data Files

| File | Rows | Description |
|---|---|---|
| `data/snapshots_2026-02-10_GB-2025-5_minute.csv` | 105,120 | GB 2025 carbon intensity at 5-min resolution |
| `data/ricc-input.csv` | 447,784 raw / 306,129 after filter | RICC-2010-2 HPC trace (Asia/Tokyo, May–Sep 2010) |
| `data/profiles/ricc-short.csv` | ~50k tasks | RICC tasks with `run_time < 7200 s` |
| `data/profiles/ricc-long.csv` | ~250k tasks | RICC tasks with `run_time ≥ 7200 s` |
| `data/profiles/ricc-mixed.csv` | ~306k tasks | Full RICC trace |
| `data/small-GB-5min.csv` | 12 | 1-hour carbon trace for unit tests |
| `data/small-ricc-input.csv` | 1 | 1-task trace for unit tests |
| `data/small-lowest-ricc-input.csv` | 1 | 30-min task for LowestPolicy tests |
| `data/small-window-ricc-input.csv` | 1 | 2-hour task for WindowPolicy tests |

**Canonical reference experiment** (CP9 anchor, used in regression tests):
- Carbon: week 27, `start_hour=4536`, `window_hours=168`
- Tasks: `task_start_tick=604800`, `task_window_ticks=120960` (4,995 tasks)
- Seed: 42, `waiting_times="6x24"`
- Baseline total_carbon: **92,128.15864484722 kgCO2** (locked by `test_cp9_canonical_carbon_totals`)

---

## 17. Output File Schemas

### summary.csv (one row per run)

```
policy_name, tasks_executed, tasks_filtered,
total_carbon, total_cost,
cost_reserved, cost_on_demand, cost_spot,
simulation_start_tick, simulation_end_tick,
mean_delay_ticks, max_delay_ticks,
preemption_rate_per_hour,
carbon_trace_path, carbon_trace_hash,
mix_name, carbon_start_hour, task_trace_path,
on_demand_provisions, on_demand_decommissions, on_demand_peak_instances,
tasks_forced_to_on_demand, tasks_queued_for_capacity, capacity_wait_ticks_mean
```

### details.csv (one row per task)

```
task_id, arrival_tick, scheduled_tick, actual_start_tick, finish_tick,
duration_ticks, cpus,
carbon_cost, money_cost, delay_ticks,
policy_name, decision_reason, queue_class,
candidates_evaluated, best_alternative_carbon,
instance_type, actual_instance_type,
capacity_wait_ticks, waited_for_capacity, triggered_on_demand_provision
```

### comparison.csv (one row per policy, from --compare mode)

```
policy_name, total_carbon, pct_vs_baseline, mean_delay_ticks,
delay_p95, carbon_rank, on_pareto_frontier
```

### recommendation_matrix.csv (one row per (profile, window, mix, rate) slice)

```
profile, window, start_hour, mix_name, preemption_rate_per_hour,
baseline_pct_vs_baseline, baseline_mean_delay_ticks, baseline_pct_preempted, baseline_total_cost_gbp,
lowest_pct_vs_baseline, lowest_mean_delay_ticks, lowest_pct_preempted, lowest_total_cost_gbp,
window_pct_vs_baseline, window_mean_delay_ticks, window_pct_preempted, window_total_cost_gbp,
threshold_pct_vs_baseline, threshold_mean_delay_ticks, threshold_pct_preempted, threshold_total_cost_gbp
```

`pct_vs_baseline` is negative when the policy saves carbon (e.g. Window = −27%).
`pct_preempted` is currently always `0.0` (pending `SimulationSummary` extension).

---

## 18. Known Limitations and Deferred Items

### Architectural simplifications

| Item | Detail |
|---|---|
| Perfect foresight | Policies see the full carbon trace. Real deployments would use forecast data with uncertainty. |
| Single waiting budget | `task.waiting_window_ticks` governs both carbon-policy deferral and capacity-pool escalation. In a production system these would be separate configurable parameters with potentially different values. Documented as a deliberate tractable simplification. |
| No preemption retry | Preempted SPOT tasks terminate permanently — no re-queue. |
| Threshold default unit mismatch | `DEFAULT_THRESHOLD_INTENSITY=0.150 kgCO2/kWh` (hourly scale) vs `intensity_at()` returns tick-scale values (÷720). In practice, the default always triggers immediate execution with GB 2025 data. |
| Task arrival order fixed | Tasks are replayed in CSV row order. No stochastic arrival model. |

### Technical debt

| Item | Location | Fix cost |
|---|---|---|
| `pct_preempted` always `0.0` in recommendation matrix | `scripts/build_matrix.py` | Add `tasks_preempted` field to `SimulationSummary`; ~1h |
| `TaskResult.completed_ticks` defaults to `0` | `src/models.py:420` | Frozen dataclass constraint; operative value always set by `AccountingEngine.record()` |
| `_load_summary` in `main.py` reconstructs a minimal stub `SimulationConfig` | `src/main.py:30` | Acceptable for `--compare` mode; task_trace_path is `"unknown"` |

### Pending runs

| Item | Status |
|---|---|
| Instance-mix pilot (`experiments/instance-mix-pilot/`) | YAML committed; 36-run sweep not yet executed (~6 hours wallclock) |
| Ch6 figure (`ch6-instance-mix.png`) | Blocked on pilot experiment |
