"""Tests for src/accounting.py — CarbonAccountant, CostAccountant, AccountingEngine."""

from pathlib import Path

import numpy as np
import pytest

from src.models import (
    ON_DEMAND_PRICE_PER_CPU_HOUR,
    RESERVED_PRICE_PER_CPU_HOUR,
    SPOT_DISCOUNT_FACTOR,
    TICKS_PER_HOUR,
    CarbonTrace,
    InstanceType,
    ScheduleDecision,
    SimulationConfig,
    Task,
)
from src.accounting import AccountingEngine, CarbonAccountant, CostAccountant
from src.scheduler import QueueEntry


# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------


def make_task(
    task_id: int = 1,
    arrival_tick: int = 0,
    duration_ticks: int = 720,
    cpus: int = 1,
    instance_type: InstanceType = InstanceType.RESERVED,
) -> Task:
    return Task(
        task_id=task_id,
        arrival_tick=arrival_tick,
        duration_ticks=duration_ticks,
        cpus=cpus,
        waiting_window_ticks=1000,
        queue_class="uniform",
        duration_class="0-2h",
        resource_class="small",
        instance_type=instance_type,
    )


def make_trace(intensities: list[float]) -> CarbonTrace:
    arr = np.array(intensities, dtype=float)
    return CarbonTrace(
        name="test",
        source_intensities=arr,
        tick_intensities=arr,
        start_index=0,
        ticks_per_hour=TICKS_PER_HOUR,
    )


def make_config() -> SimulationConfig:
    return SimulationConfig(
        carbon_trace_path=Path("data/snapshots_2026-02-10_GB-2025-5_minute.csv"),
        task_trace_path=Path("data/ricc-input.csv"),
        carbon_start_hour=0,
        carbon_window_hours=720,
        waiting_times=(4320,),
        policy_name="baseline",
        output_dir=Path("experiments/out"),
        verbose=False,
        random_seed=42,
        tick_seconds=5,
    )


# ---------------------------------------------------------------------------
# CarbonAccountant
# ---------------------------------------------------------------------------


def test_carbon_accountant_compute_known_values():
    """sum(intensities[start:start+duration]) * cpus."""
    trace = make_trace([0.1, 0.2, 0.3, 0.4, 0.5])
    task = make_task(duration_ticks=3, cpus=2)
    accountant = CarbonAccountant()
    result = accountant.compute(task, actual_start_tick=1, trace=trace)
    # sum([0.2, 0.3, 0.4]) * 2 = 0.9 * 2 = 1.8
    assert result == pytest.approx(1.8)


def test_carbon_accountant_compute_matches_total_carbon():
    """Result must equal trace.total_carbon() for the same arguments."""
    trace = make_trace([0.05, 0.10, 0.15, 0.20, 0.25, 0.30])
    task = make_task(duration_ticks=4, cpus=3)
    accountant = CarbonAccountant()
    result = accountant.compute(task, actual_start_tick=0, trace=trace)
    expected = trace.total_carbon(0, task.duration_ticks, task.cpus)
    assert result == pytest.approx(expected)


def test_carbon_accountant_zero_intensity():
    trace = make_trace([0.0, 0.0, 0.0])
    task = make_task(duration_ticks=3, cpus=4)
    accountant = CarbonAccountant()
    assert accountant.compute(task, actual_start_tick=0, trace=trace) == pytest.approx(
        0.0
    )


def test_carbon_accountant_scales_with_cpus():
    trace = make_trace([0.1, 0.1, 0.1, 0.1])
    task_1cpu = make_task(duration_ticks=4, cpus=1)
    task_4cpu = make_task(duration_ticks=4, cpus=4)
    accountant = CarbonAccountant()
    result_1 = accountant.compute(task_1cpu, actual_start_tick=0, trace=trace)
    result_4 = accountant.compute(task_4cpu, actual_start_tick=0, trace=trace)
    assert result_4 == pytest.approx(4 * result_1)


def test_carbon_accountant_start_tick_offsets_window():
    """actual_start_tick shifts which slice of intensities is summed."""
    trace = make_trace([1.0, 0.0, 0.0])
    task = make_task(duration_ticks=1, cpus=1)
    accountant = CarbonAccountant()
    assert accountant.compute(task, actual_start_tick=0, trace=trace) == pytest.approx(
        1.0
    )
    assert accountant.compute(task, actual_start_tick=1, trace=trace) == pytest.approx(
        0.0
    )


# ---------------------------------------------------------------------------
# CostAccountant — per-type pricing (CP10)
# ---------------------------------------------------------------------------
# Rate is selected by task.instance_type from config.price_{reserved,on_demand,
# spot}. These 9 tests refresh the anchors enumerated in the CP10 pre-increment
# audit (Appendix A) under the per-type pricing contract.


def test_cost_accountant_reserved_pricing_one_cpu_one_hour():
    """1 CPU * 720 ticks = 1 CPU-hour at reserved price."""
    config = make_config()
    task = make_task(
        duration_ticks=TICKS_PER_HOUR, cpus=1, instance_type=InstanceType.RESERVED
    )
    result = CostAccountant(config).compute(task)
    assert result == pytest.approx(RESERVED_PRICE_PER_CPU_HOUR)


def test_cost_accountant_reserved_pricing_scales_with_cpus():
    config = make_config()
    task = make_task(
        duration_ticks=TICKS_PER_HOUR, cpus=4, instance_type=InstanceType.RESERVED
    )
    result = CostAccountant(config).compute(task)
    assert result == pytest.approx(4 * RESERVED_PRICE_PER_CPU_HOUR)


def test_cost_accountant_reserved_pricing_scales_with_duration():
    config = make_config()
    task = make_task(
        duration_ticks=2 * TICKS_PER_HOUR, cpus=1, instance_type=InstanceType.RESERVED
    )
    result = CostAccountant(config).compute(task)
    assert result == pytest.approx(2 * RESERVED_PRICE_PER_CPU_HOUR)


def test_cost_accountant_on_demand_pricing():
    """Task tagged ON_DEMAND is priced at the on-demand rate regardless of CPUs."""
    config = make_config()
    task = make_task(
        duration_ticks=TICKS_PER_HOUR, cpus=2, instance_type=InstanceType.ON_DEMAND
    )
    result = CostAccountant(config).compute(task)
    assert result == pytest.approx(2 * ON_DEMAND_PRICE_PER_CPU_HOUR)


def test_cost_accountant_on_demand_pricing_one_cpu():
    config = make_config()
    task = make_task(
        duration_ticks=TICKS_PER_HOUR, cpus=1, instance_type=InstanceType.ON_DEMAND
    )
    result = CostAccountant(config).compute(task)
    assert result == pytest.approx(ON_DEMAND_PRICE_PER_CPU_HOUR)


def test_cost_accountant_spot_pricing():
    """Spot rate equals on-demand x (1 - SPOT_DISCOUNT_FACTOR)."""
    config = make_config()
    task = make_task(
        duration_ticks=TICKS_PER_HOUR, cpus=1, instance_type=InstanceType.SPOT
    )
    result = CostAccountant(config).compute(task)
    expected = ON_DEMAND_PRICE_PER_CPU_HOUR * (1 - SPOT_DISCOUNT_FACTOR)
    assert result == pytest.approx(expected)


def test_cost_accountant_spot_cheaper_than_on_demand():
    config = make_config()
    spot_task = make_task(
        duration_ticks=TICKS_PER_HOUR, cpus=1, instance_type=InstanceType.SPOT
    )
    od_task = make_task(
        duration_ticks=TICKS_PER_HOUR, cpus=1, instance_type=InstanceType.ON_DEMAND
    )
    accountant = CostAccountant(config)
    assert accountant.compute(spot_task) < accountant.compute(od_task)


def test_cost_accountant_reserved_cheaper_than_on_demand():
    config = make_config()
    res_task = make_task(
        duration_ticks=TICKS_PER_HOUR, cpus=1, instance_type=InstanceType.RESERVED
    )
    od_task = make_task(
        duration_ticks=TICKS_PER_HOUR, cpus=1, instance_type=InstanceType.ON_DEMAND
    )
    accountant = CostAccountant(config)
    assert accountant.compute(res_task) < accountant.compute(od_task)


# ---------------------------------------------------------------------------
# AccountingEngine helpers
# ---------------------------------------------------------------------------


def make_decision(
    start_offset: int = 0, policy_name: str = "baseline"
) -> ScheduleDecision:
    return ScheduleDecision(
        start_offset=start_offset,
        estimated_carbon=0.0,
        policy_name=policy_name,
        reason="test reason",
        candidates_evaluated=1,
        best_alternative_carbon=None,
    )


def make_queue_entry(
    task: Task, scheduled_tick: int, decision: ScheduleDecision | None = None
) -> QueueEntry:
    if decision is None:
        decision = make_decision()
    return QueueEntry(
        task=task, scheduled_tick=scheduled_tick, insertion_order=0, decision=decision
    )


# ---------------------------------------------------------------------------
# AccountingEngine — record()
# ---------------------------------------------------------------------------


def test_accounting_engine_record_returns_task_result_type():
    """record() returns a TaskResult instance."""
    from src.models import TaskResult

    trace = make_trace([0.1] * 10)
    config = make_config()
    engine = AccountingEngine(config=config, trace=trace)
    task = make_task(task_id=1, arrival_tick=0, duration_ticks=720, cpus=1)
    entry = make_queue_entry(task, scheduled_tick=0)
    result = engine.record(entry, actual_start_tick=0)
    assert isinstance(result, TaskResult)


def test_accounting_engine_record_task_id_and_arrival():
    trace = make_trace([0.1] * 10)
    config = make_config()
    engine = AccountingEngine(config=config, trace=trace)
    task = make_task(task_id=7, arrival_tick=50)
    entry = make_queue_entry(task, scheduled_tick=50)
    result = engine.record(entry, actual_start_tick=50)
    assert result.task_id == 7
    assert result.arrival_tick == 50


def test_accounting_engine_record_scheduled_tick_from_entry():
    trace = make_trace([0.1] * 10)
    config = make_config()
    engine = AccountingEngine(config=config, trace=trace)
    task = make_task(arrival_tick=0)
    entry = make_queue_entry(task, scheduled_tick=5)
    result = engine.record(entry, actual_start_tick=5)
    assert result.scheduled_tick == 5


def test_accounting_engine_record_finish_tick():
    """finish_tick = actual_start_tick + duration_ticks."""
    trace = make_trace([0.1] * 2000)
    config = make_config()
    engine = AccountingEngine(config=config, trace=trace)
    task = make_task(arrival_tick=10, duration_ticks=100)
    entry = make_queue_entry(task, scheduled_tick=10)
    result = engine.record(entry, actual_start_tick=10)
    assert result.finish_tick == 110


def test_accounting_engine_record_delay_ticks():
    """delay_ticks = actual_start_tick - arrival_tick."""
    trace = make_trace([0.1] * 2000)
    config = make_config()
    engine = AccountingEngine(config=config, trace=trace)
    task = make_task(arrival_tick=0, duration_ticks=60)
    entry = make_queue_entry(task, scheduled_tick=30)
    result = engine.record(entry, actual_start_tick=30)
    assert result.delay_ticks == 30


def test_accounting_engine_record_zero_delay_at_arrival():
    trace = make_trace([0.1] * 10)
    config = make_config()
    engine = AccountingEngine(config=config, trace=trace)
    task = make_task(arrival_tick=0)
    entry = make_queue_entry(task, scheduled_tick=0)
    result = engine.record(entry, actual_start_tick=0)
    assert result.delay_ticks == 0


def test_accounting_engine_record_carbon_cost_matches_accountant():
    """carbon_cost equals CarbonAccountant.compute() for same inputs."""
    intensities = [0.05, 0.10, 0.15, 0.20, 0.25] * 200
    trace = make_trace(intensities)
    config = make_config()
    engine = AccountingEngine(config=config, trace=trace)
    task = make_task(arrival_tick=0, duration_ticks=3, cpus=2)
    entry = make_queue_entry(task, scheduled_tick=1)
    result = engine.record(entry, actual_start_tick=1)
    expected = CarbonAccountant().compute(task, actual_start_tick=1, trace=trace)
    assert result.carbon_cost == pytest.approx(expected)


def test_accounting_engine_record_money_cost_matches_accountant():
    """money_cost equals CostAccountant.compute() for same inputs."""
    trace = make_trace([0.1] * 2000)
    config = make_config()
    engine = AccountingEngine(config=config, trace=trace)
    task = make_task(duration_ticks=TICKS_PER_HOUR, cpus=1)
    entry = make_queue_entry(task, scheduled_tick=0)
    result = engine.record(entry, actual_start_tick=0)
    expected = CostAccountant(config).compute(task)
    assert result.money_cost == pytest.approx(expected)


def test_accounting_engine_record_policy_name_and_reason_from_decision():
    trace = make_trace([0.1] * 10)
    config = make_config()
    engine = AccountingEngine(config=config, trace=trace)
    task = make_task()
    decision = make_decision(policy_name="baseline")
    entry = make_queue_entry(task, scheduled_tick=0, decision=decision)
    result = engine.record(entry, actual_start_tick=0)
    assert result.policy_name == "baseline"
    assert result.decision_reason == "test reason"


def test_accounting_engine_record_queue_class_from_task():
    trace = make_trace([0.1] * 10)
    config = make_config()
    engine = AccountingEngine(config=config, trace=trace)
    task = make_task()
    entry = make_queue_entry(task, scheduled_tick=0)
    result = engine.record(entry, actual_start_tick=0)
    assert result.queue_class == "uniform"


def test_accounting_engine_record_propagates_candidates_evaluated():
    trace = make_trace([0.1] * 10)
    config = make_config()
    engine = AccountingEngine(config=config, trace=trace)
    task = make_task()
    decision = ScheduleDecision(
        start_offset=0,
        estimated_carbon=0.0,
        policy_name="lowest",
        reason="test",
        candidates_evaluated=17,
        best_alternative_carbon=0.42,
    )
    entry = make_queue_entry(task, scheduled_tick=0, decision=decision)
    result = engine.record(entry, actual_start_tick=0)
    assert result.candidates_evaluated == 17
    assert result.best_alternative_carbon == pytest.approx(0.42)


def test_accounting_engine_record_propagates_best_alternative_none():
    """best_alternative_carbon=None on ScheduleDecision round-trips to TaskResult."""
    trace = make_trace([0.1] * 10)
    config = make_config()
    engine = AccountingEngine(config=config, trace=trace)
    task = make_task()
    decision = ScheduleDecision(
        start_offset=0,
        estimated_carbon=0.0,
        policy_name="baseline",
        reason="immediate",
        candidates_evaluated=1,
        best_alternative_carbon=None,
    )
    entry = make_queue_entry(task, scheduled_tick=0, decision=decision)
    result = engine.record(entry, actual_start_tick=0)
    assert result.candidates_evaluated == 1
    assert result.best_alternative_carbon is None


# ---------------------------------------------------------------------------
# AccountingEngine — finalise()
# ---------------------------------------------------------------------------


def test_accounting_engine_finalise_tasks_executed_count():
    trace = make_trace([0.1] * 2000)
    config = make_config()
    engine = AccountingEngine(config=config, trace=trace)
    for i in range(3):
        task = make_task(task_id=i, arrival_tick=0, duration_ticks=10)
        entry = make_queue_entry(task, scheduled_tick=0)
        engine.record(entry, actual_start_tick=0)
    _, summary = engine.finalise()
    assert summary.tasks_executed == 3


def test_accounting_engine_finalise_tasks_filtered():
    trace = make_trace([0.1] * 10)
    config = make_config()
    engine = AccountingEngine(config=config, trace=trace, tasks_filtered=5)
    _, summary = engine.finalise()
    assert summary.tasks_filtered == 5


def test_accounting_engine_finalise_total_carbon_is_sum():
    intensities = [0.1] * 2000
    trace = make_trace(intensities)
    config = make_config()
    engine = AccountingEngine(config=config, trace=trace)
    tasks = [
        make_task(task_id=i, arrival_tick=0, duration_ticks=4, cpus=1) for i in range(3)
    ]
    for task in tasks:
        entry = make_queue_entry(task, scheduled_tick=0)
        engine.record(entry, actual_start_tick=0)
    results, summary = engine.finalise()
    expected = sum(r.carbon_cost for r in results)
    assert summary.total_carbon == pytest.approx(expected)


def test_accounting_engine_finalise_total_cost_is_sum():
    trace = make_trace([0.1] * 2000)
    config = make_config()
    engine = AccountingEngine(config=config, trace=trace)
    tasks = [
        make_task(task_id=i, arrival_tick=0, duration_ticks=TICKS_PER_HOUR, cpus=1)
        for i in range(2)
    ]
    for task in tasks:
        entry = make_queue_entry(task, scheduled_tick=0)
        engine.record(entry, actual_start_tick=0)
    results, summary = engine.finalise()
    expected = sum(r.money_cost for r in results)
    assert summary.total_cost == pytest.approx(expected)


def test_accounting_engine_finalise_simulation_start_tick():
    """simulation_start_tick = arrival_tick of the first recorded task."""
    trace = make_trace([0.1] * 2000)
    config = make_config()
    engine = AccountingEngine(config=config, trace=trace)
    task_a = make_task(task_id=1, arrival_tick=10, duration_ticks=5)
    task_b = make_task(task_id=2, arrival_tick=20, duration_ticks=5)
    engine.record(make_queue_entry(task_a, scheduled_tick=10), actual_start_tick=10)
    engine.record(make_queue_entry(task_b, scheduled_tick=20), actual_start_tick=20)
    _, summary = engine.finalise()
    assert summary.simulation_start_tick == 10


def test_accounting_engine_finalise_simulation_end_tick():
    """simulation_end_tick = max finish_tick across all results."""
    trace = make_trace([0.1] * 2000)
    config = make_config()
    engine = AccountingEngine(config=config, trace=trace)
    task_a = make_task(task_id=1, arrival_tick=0, duration_ticks=100)
    task_b = make_task(task_id=2, arrival_tick=0, duration_ticks=50)
    engine.record(make_queue_entry(task_a, scheduled_tick=0), actual_start_tick=0)
    engine.record(make_queue_entry(task_b, scheduled_tick=0), actual_start_tick=0)
    _, summary = engine.finalise()
    assert summary.simulation_end_tick == 100


def test_accounting_engine_finalise_mean_delay():
    trace = make_trace([0.1] * 2000)
    config = make_config()
    engine = AccountingEngine(config=config, trace=trace)
    task_a = make_task(task_id=1, arrival_tick=0, duration_ticks=5)
    task_b = make_task(task_id=2, arrival_tick=0, duration_ticks=5)
    engine.record(
        make_queue_entry(task_a, scheduled_tick=10), actual_start_tick=10
    )  # delay=10
    engine.record(
        make_queue_entry(task_b, scheduled_tick=20), actual_start_tick=20
    )  # delay=20
    _, summary = engine.finalise()
    assert summary.mean_delay_ticks == pytest.approx(15.0)


def test_accounting_engine_finalise_max_delay():
    trace = make_trace([0.1] * 2000)
    config = make_config()
    engine = AccountingEngine(config=config, trace=trace)
    task_a = make_task(task_id=1, arrival_tick=0, duration_ticks=5)
    task_b = make_task(task_id=2, arrival_tick=0, duration_ticks=5)
    engine.record(make_queue_entry(task_a, scheduled_tick=10), actual_start_tick=10)
    engine.record(make_queue_entry(task_b, scheduled_tick=30), actual_start_tick=30)
    _, summary = engine.finalise()
    assert summary.max_delay_ticks == 30


def test_accounting_engine_finalise_policy_name_from_config():
    trace = make_trace([0.1] * 10)
    config = make_config()
    engine = AccountingEngine(config=config, trace=trace)
    task = make_task(arrival_tick=0, duration_ticks=5)
    engine.record(make_queue_entry(task, scheduled_tick=0), actual_start_tick=0)
    _, summary = engine.finalise()
    assert summary.policy_name == config.policy_name


def test_accounting_engine_finalise_returns_results_list():
    trace = make_trace([0.1] * 2000)
    config = make_config()
    engine = AccountingEngine(config=config, trace=trace)
    for i in range(4):
        task = make_task(task_id=i, arrival_tick=0, duration_ticks=5)
        engine.record(make_queue_entry(task, scheduled_tick=0), actual_start_tick=0)
    results, _ = engine.finalise()
    assert len(results) == 4


# ---------------------------------------------------------------------------
# instance_type propagation and per-type aggregation (CP10)
# ---------------------------------------------------------------------------


def test_accounting_engine_record_copies_instance_type():
    trace = make_trace([0.1] * 2000)
    config = make_config()
    engine = AccountingEngine(config=config, trace=trace)
    task = make_task(
        duration_ticks=TICKS_PER_HOUR, cpus=1, instance_type=InstanceType.SPOT
    )
    result = engine.record(
        make_queue_entry(task, scheduled_tick=0), actual_start_tick=0
    )
    assert result.instance_type is InstanceType.SPOT


def test_accounting_engine_finalise_per_type_cost_mixed_trace():
    """Mixed-type trace: cost_reserved / cost_on_demand / cost_spot match
    hand-computed per-type totals and sum to total_cost."""
    trace = make_trace([0.1] * 4000)
    config = make_config()
    engine = AccountingEngine(config=config, trace=trace)

    reserved_task = make_task(
        task_id=1,
        arrival_tick=0,
        duration_ticks=TICKS_PER_HOUR,
        cpus=2,
        instance_type=InstanceType.RESERVED,
    )
    od_task = make_task(
        task_id=2,
        arrival_tick=0,
        duration_ticks=2 * TICKS_PER_HOUR,
        cpus=1,
        instance_type=InstanceType.ON_DEMAND,
    )
    spot_task = make_task(
        task_id=3,
        arrival_tick=0,
        duration_ticks=TICKS_PER_HOUR,
        cpus=4,
        instance_type=InstanceType.SPOT,
    )
    for task in (reserved_task, od_task, spot_task):
        engine.record(make_queue_entry(task, scheduled_tick=0), actual_start_tick=0)

    _, summary = engine.finalise()

    expected_reserved = 2 * RESERVED_PRICE_PER_CPU_HOUR
    expected_od = 2 * ON_DEMAND_PRICE_PER_CPU_HOUR
    expected_spot = 4 * ON_DEMAND_PRICE_PER_CPU_HOUR * (1 - SPOT_DISCOUNT_FACTOR)

    assert summary.cost_reserved == pytest.approx(expected_reserved)
    assert summary.cost_on_demand == pytest.approx(expected_od)
    assert summary.cost_spot == pytest.approx(expected_spot)
    assert summary.total_cost == pytest.approx(
        expected_reserved + expected_od + expected_spot
    )


def test_accounting_engine_finalise_per_type_cost_all_reserved():
    """All-RESERVED trace: cost_reserved == total_cost, others zero."""
    trace = make_trace([0.1] * 2000)
    config = make_config()
    engine = AccountingEngine(config=config, trace=trace)
    for i in range(3):
        task = make_task(
            task_id=i,
            arrival_tick=0,
            duration_ticks=TICKS_PER_HOUR,
            cpus=1,
            instance_type=InstanceType.RESERVED,
        )
        engine.record(make_queue_entry(task, scheduled_tick=0), actual_start_tick=0)
    _, summary = engine.finalise()
    assert summary.cost_reserved == pytest.approx(summary.total_cost)
    assert summary.cost_on_demand == 0.0
    assert summary.cost_spot == 0.0


def test_accounting_engine_finalise_per_type_cost_empty_run():
    """Empty run: all per-type costs are zero and agree with total_cost."""
    trace = make_trace([0.1] * 10)
    config = make_config()
    engine = AccountingEngine(config=config, trace=trace)
    _, summary = engine.finalise()
    assert summary.cost_reserved == 0.0
    assert summary.cost_on_demand == 0.0
    assert summary.cost_spot == 0.0
    assert summary.total_cost == 0.0


# ---------------------------------------------------------------------------
# Partial-completion accounting (Inc 5)
# ---------------------------------------------------------------------------


def test_partial_completion_full_task_unchanged():
    """Non-preempted task: carbon and cost match pre-preemption formula."""
    trace = make_trace([0.1] * 2000)
    config = make_config()
    engine = AccountingEngine(config=config, trace=trace)
    task = make_task(
        duration_ticks=TICKS_PER_HOUR, cpus=1, instance_type=InstanceType.RESERVED
    )
    entry = make_queue_entry(task, scheduled_tick=0)
    result = engine.record(entry, actual_start_tick=0, preempted=False)
    assert result.carbon_cost == pytest.approx(0.1 * TICKS_PER_HOUR)
    assert result.money_cost == pytest.approx(RESERVED_PRICE_PER_CPU_HOUR)


def test_partial_completion_half_duration_half_cost():
    """Preempted at 50%: carbon and cost are each 50% of the full values."""
    trace = make_trace([0.1] * 2000)
    config = make_config()
    task = make_task(
        duration_ticks=TICKS_PER_HOUR, cpus=1, instance_type=InstanceType.RESERVED
    )
    entry = make_queue_entry(task, scheduled_tick=0)

    engine_full = AccountingEngine(config=config, trace=trace)
    full = engine_full.record(entry, actual_start_tick=0, preempted=False)

    engine_half = AccountingEngine(config=config, trace=trace)
    half = engine_half.record(
        entry, actual_start_tick=0, preempted=True, completed_ticks=TICKS_PER_HOUR // 2
    )

    assert half.carbon_cost == pytest.approx(full.carbon_cost * 0.5)
    assert half.money_cost == pytest.approx(full.money_cost * 0.5)


def test_partial_completion_zero_ticks_zero_cost():
    """Preempted at tick 0: carbon = 0, cost = 0."""
    trace = make_trace([0.1] * 2000)
    config = make_config()
    engine = AccountingEngine(config=config, trace=trace)
    task = make_task(
        duration_ticks=TICKS_PER_HOUR, cpus=2, instance_type=InstanceType.SPOT
    )
    entry = make_queue_entry(task, scheduled_tick=0)
    result = engine.record(
        entry, actual_start_tick=0, preempted=True, completed_ticks=0
    )
    assert result.carbon_cost == pytest.approx(0.0)
    assert result.money_cost == pytest.approx(0.0)


def test_partial_completion_sum_invariant():
    """sum(r.carbon_cost) == summary.total_carbon for a mixed preempted/full run."""
    trace = make_trace([0.1] * 4000)
    config = make_config()
    engine = AccountingEngine(config=config, trace=trace)

    full_task = make_task(task_id=1, duration_ticks=TICKS_PER_HOUR, cpus=1)
    preempted_task = make_task(task_id=2, duration_ticks=TICKS_PER_HOUR, cpus=2)
    engine.record(make_queue_entry(full_task, scheduled_tick=0), actual_start_tick=0)
    engine.record(
        make_queue_entry(preempted_task, scheduled_tick=0),
        actual_start_tick=0,
        preempted=True,
        completed_ticks=TICKS_PER_HOUR // 3,
    )

    results, summary = engine.finalise()
    assert summary.total_carbon == pytest.approx(sum(r.carbon_cost for r in results))


def test_partial_completion_preempted_cost_less_than_full():
    """Preempted spot task costs less than a full-duration spot task."""
    trace = make_trace([0.1] * 2000)
    config = make_config()
    task = make_task(
        duration_ticks=TICKS_PER_HOUR, cpus=1, instance_type=InstanceType.SPOT
    )
    entry = make_queue_entry(task, scheduled_tick=0)

    engine_full = AccountingEngine(config=config, trace=trace)
    full = engine_full.record(entry, actual_start_tick=0, preempted=False)

    engine_preempted = AccountingEngine(config=config, trace=trace)
    preempted = engine_preempted.record(
        entry, actual_start_tick=0, preempted=True, completed_ticks=TICKS_PER_HOUR // 4
    )

    assert preempted.money_cost < full.money_cost


# ---------------------------------------------------------------------------
# actual_instance_type pricing (Increment 5 — capacity-aware accounting)
# ---------------------------------------------------------------------------


def test_cost_accountant_actual_instance_type_overrides_task_type():
    """ON_DEMAND rate is applied when actual_instance_type=ON_DEMAND, regardless
    of task.instance_type being RESERVED."""
    config = make_config()
    accountant = CostAccountant(config)
    task = make_task(duration_ticks=TICKS_PER_HOUR, cpus=1, instance_type=InstanceType.RESERVED)
    cost_reserved = accountant.compute(task)
    cost_on_demand = accountant.compute(task, actual_instance_type=InstanceType.ON_DEMAND)
    assert cost_on_demand == pytest.approx(ON_DEMAND_PRICE_PER_CPU_HOUR)
    assert cost_reserved == pytest.approx(RESERVED_PRICE_PER_CPU_HOUR)
    assert cost_on_demand > cost_reserved


def test_cost_accountant_none_falls_back_to_task_type():
    """None actual_instance_type falls back to task.instance_type (spot)."""
    config = make_config()
    accountant = CostAccountant(config)
    task = make_task(duration_ticks=TICKS_PER_HOUR, cpus=1, instance_type=InstanceType.SPOT)
    expected = ON_DEMAND_PRICE_PER_CPU_HOUR * (1.0 - SPOT_DISCOUNT_FACTOR)
    assert accountant.compute(task, actual_instance_type=None) == pytest.approx(expected)


def test_accounting_engine_record_actual_instance_type_sets_field():
    """record() with actual_instance_type=ON_DEMAND sets TaskResult.actual_instance_type."""
    trace = make_trace([0.1] * 2000)
    config = make_config()
    engine = AccountingEngine(config=config, trace=trace)
    task = make_task(duration_ticks=TICKS_PER_HOUR, cpus=1, instance_type=InstanceType.RESERVED)
    entry = make_queue_entry(task, scheduled_tick=0)
    result = engine.record(entry, actual_start_tick=0,
                           actual_instance_type=InstanceType.ON_DEMAND)
    assert result.instance_type == InstanceType.RESERVED       # original task type preserved
    assert result.actual_instance_type == InstanceType.ON_DEMAND  # override reflected


def test_accounting_engine_record_none_actual_type_matches_task_type():
    """record() without actual_instance_type sets actual_instance_type = task.instance_type."""
    trace = make_trace([0.1] * 2000)
    config = make_config()
    engine = AccountingEngine(config=config, trace=trace)
    task = make_task(duration_ticks=TICKS_PER_HOUR, cpus=1, instance_type=InstanceType.SPOT)
    entry = make_queue_entry(task, scheduled_tick=0)
    result = engine.record(entry, actual_start_tick=0)
    assert result.actual_instance_type == InstanceType.SPOT


def test_accounting_engine_finalise_cost_on_demand_reflects_actual_type():
    """finalise() accumulates cost_on_demand using actual_instance_type,
    not instance_type — a RESERVED task force-allocated to ON_DEMAND raises
    the on-demand bucket, not the reserved bucket."""
    trace = make_trace([0.1] * 2000)
    config = make_config()
    engine = AccountingEngine(config=config, trace=trace)
    task = make_task(duration_ticks=TICKS_PER_HOUR, cpus=1, instance_type=InstanceType.RESERVED)
    entry = make_queue_entry(task, scheduled_tick=0)
    engine.record(entry, actual_start_tick=0, actual_instance_type=InstanceType.ON_DEMAND)
    _, summary = engine.finalise()
    assert summary.cost_reserved == pytest.approx(0.0)
    assert summary.cost_on_demand == pytest.approx(ON_DEMAND_PRICE_PER_CPU_HOUR)
