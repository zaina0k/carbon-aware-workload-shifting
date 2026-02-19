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
    ScheduleDecision,
    SimulationConfig,
    Task,
)
from src.accounting import CarbonAccountant, CostAccountant


# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------


def make_task(
    task_id: int = 1,
    arrival_tick: int = 0,
    duration_ticks: int = 720,
    cpus: int = 1,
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
    )


def make_trace(intensities: list[float]) -> CarbonTrace:
    arr = np.array(intensities, dtype=float)
    return CarbonTrace(
        name="test",
        hourly_intensities=arr,
        tick_intensities=arr,
        start_index=0,
        ticks_per_hour=TICKS_PER_HOUR,
    )


def make_config(reserved_instances: int = 4, allow_spot: bool = False) -> SimulationConfig:
    return SimulationConfig(
        carbon_trace_path=Path("data/GB-hourly-2024.csv"),
        task_trace_path=Path("data/feed-input.csv"),
        carbon_start_index=0,
        carbon_window_hours=720,
        waiting_times=(4320,),
        policy_name="baseline",
        reserved_instances=reserved_instances,
        allow_spot=allow_spot,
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
    assert accountant.compute(task, actual_start_tick=0, trace=trace) == pytest.approx(0.0)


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
    assert accountant.compute(task, actual_start_tick=0, trace=trace) == pytest.approx(1.0)
    assert accountant.compute(task, actual_start_tick=1, trace=trace) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# CostAccountant — reserved pricing
# ---------------------------------------------------------------------------


def test_cost_accountant_reserved_pricing_one_cpu_one_hour():
    """1 CPU * 720 ticks = 1 CPU-hour at reserved price."""
    config = make_config(reserved_instances=4, allow_spot=False)
    task = make_task(duration_ticks=TICKS_PER_HOUR, cpus=1)
    accountant = CostAccountant(config)
    result = accountant.compute(task)
    assert result == pytest.approx(RESERVED_PRICE_PER_CPU_HOUR)


def test_cost_accountant_reserved_pricing_scales_with_cpus():
    config = make_config(reserved_instances=4, allow_spot=False)
    task = make_task(duration_ticks=TICKS_PER_HOUR, cpus=4)
    accountant = CostAccountant(config)
    result = accountant.compute(task)
    assert result == pytest.approx(4 * RESERVED_PRICE_PER_CPU_HOUR)


def test_cost_accountant_reserved_pricing_scales_with_duration():
    config = make_config(reserved_instances=4, allow_spot=False)
    task = make_task(duration_ticks=2 * TICKS_PER_HOUR, cpus=1)
    accountant = CostAccountant(config)
    result = accountant.compute(task)
    assert result == pytest.approx(2 * RESERVED_PRICE_PER_CPU_HOUR)


def test_cost_accountant_reserved_at_exact_threshold():
    """task.cpus == reserved_instances should still use reserved pricing."""
    config = make_config(reserved_instances=2, allow_spot=False)
    task = make_task(duration_ticks=TICKS_PER_HOUR, cpus=2)
    accountant = CostAccountant(config)
    result = accountant.compute(task)
    assert result == pytest.approx(2 * RESERVED_PRICE_PER_CPU_HOUR)


# ---------------------------------------------------------------------------
# CostAccountant — on-demand pricing
# ---------------------------------------------------------------------------


def test_cost_accountant_on_demand_when_cpus_exceed_reserved():
    config = make_config(reserved_instances=1, allow_spot=False)
    task = make_task(duration_ticks=TICKS_PER_HOUR, cpus=2)
    accountant = CostAccountant(config)
    result = accountant.compute(task)
    assert result == pytest.approx(2 * ON_DEMAND_PRICE_PER_CPU_HOUR)


def test_cost_accountant_on_demand_when_no_reserved_instances():
    config = make_config(reserved_instances=0, allow_spot=False)
    task = make_task(duration_ticks=TICKS_PER_HOUR, cpus=1)
    accountant = CostAccountant(config)
    result = accountant.compute(task)
    assert result == pytest.approx(ON_DEMAND_PRICE_PER_CPU_HOUR)


# ---------------------------------------------------------------------------
# CostAccountant — spot pricing
# ---------------------------------------------------------------------------


def test_cost_accountant_spot_pricing_when_allowed():
    config = make_config(reserved_instances=0, allow_spot=True)
    task = make_task(duration_ticks=TICKS_PER_HOUR, cpus=1)
    accountant = CostAccountant(config)
    result = accountant.compute(task)
    expected = ON_DEMAND_PRICE_PER_CPU_HOUR * (1 - SPOT_DISCOUNT_FACTOR)
    assert result == pytest.approx(expected)


def test_cost_accountant_spot_cheaper_than_on_demand():
    config_spot = make_config(reserved_instances=0, allow_spot=True)
    config_od = make_config(reserved_instances=0, allow_spot=False)
    task = make_task(duration_ticks=TICKS_PER_HOUR, cpus=1)
    spot_cost = CostAccountant(config_spot).compute(task)
    od_cost = CostAccountant(config_od).compute(task)
    assert spot_cost < od_cost


def test_cost_accountant_reserved_cheaper_than_on_demand():
    config_res = make_config(reserved_instances=4, allow_spot=False)
    config_od = make_config(reserved_instances=0, allow_spot=False)
    task = make_task(duration_ticks=TICKS_PER_HOUR, cpus=1)
    reserved_cost = CostAccountant(config_res).compute(task)
    od_cost = CostAccountant(config_od).compute(task)
    assert reserved_cost < od_cost
