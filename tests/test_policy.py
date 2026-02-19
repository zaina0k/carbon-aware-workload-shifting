"""Tests for src/policy.py — SchedulingPolicy ABC and BaselinePolicy."""

import numpy as np
import pytest

from src.models import CarbonTrace, ScheduleDecision, Task
from src.policy import BaselinePolicy, SchedulingPolicy


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def carbon_trace() -> CarbonTrace:
    """Synthetic trace: 10 ticks at 0.1 kgCO2/kWh each."""
    intensities = np.full(10, 0.1)
    return CarbonTrace(
        name="test-trace",
        hourly_intensities=intensities,
        tick_intensities=intensities,
        start_index=0,
        ticks_per_hour=720,
    )


@pytest.fixture
def task() -> Task:
    """Synthetic task: arrives at tick 0, runs 4 ticks, uses 2 CPUs."""
    return Task(
        task_id=1,
        arrival_tick=0,
        duration_ticks=4,
        cpus=2,
        waiting_window_ticks=100,
        queue_class="uniform",
        duration_class="0-2h",
        resource_class="small",
    )


@pytest.fixture
def policy() -> BaselinePolicy:
    return BaselinePolicy()


# ---------------------------------------------------------------------------
# SchedulingPolicy ABC
# ---------------------------------------------------------------------------


def test_scheduling_policy_cannot_be_instantiated_directly():
    with pytest.raises(TypeError):
        SchedulingPolicy()  # type: ignore[abstract]


# ---------------------------------------------------------------------------
# BaselinePolicy — return type and structure
# ---------------------------------------------------------------------------


def test_baseline_returns_schedule_decision(policy, task, carbon_trace):
    decision = policy.schedule(task, current_tick=0, trace=carbon_trace)
    assert isinstance(decision, ScheduleDecision)


def test_baseline_start_offset_is_zero(policy, task, carbon_trace):
    decision = policy.schedule(task, current_tick=0, trace=carbon_trace)
    assert decision.start_offset == 0


def test_baseline_start_offset_is_zero_regardless_of_tick(policy, task, carbon_trace):
    decision = policy.schedule(task, current_tick=3, trace=carbon_trace)
    assert decision.start_offset == 0


# ---------------------------------------------------------------------------
# BaselinePolicy — field values
# ---------------------------------------------------------------------------


def test_baseline_policy_name(policy, task, carbon_trace):
    decision = policy.schedule(task, current_tick=0, trace=carbon_trace)
    assert decision.policy_name == "baseline"


def test_baseline_candidates_evaluated_is_one(policy, task, carbon_trace):
    decision = policy.schedule(task, current_tick=0, trace=carbon_trace)
    assert decision.candidates_evaluated == 1


def test_baseline_best_alternative_carbon_is_none(policy, task, carbon_trace):
    decision = policy.schedule(task, current_tick=0, trace=carbon_trace)
    assert decision.best_alternative_carbon is None


def test_baseline_reason_is_non_empty_string(policy, task, carbon_trace):
    decision = policy.schedule(task, current_tick=0, trace=carbon_trace)
    assert isinstance(decision.reason, str) and len(decision.reason) > 0


# ---------------------------------------------------------------------------
# BaselinePolicy — estimated_carbon correctness
# ---------------------------------------------------------------------------


def test_baseline_estimated_carbon_matches_total_carbon(policy, task, carbon_trace):
    current_tick = 0
    decision = policy.schedule(task, current_tick=current_tick, trace=carbon_trace)
    expected = carbon_trace.total_carbon(current_tick, task.duration_ticks, task.cpus)
    assert decision.estimated_carbon == pytest.approx(expected)


def test_baseline_estimated_carbon_uses_current_tick_not_arrival(policy, carbon_trace):
    """When current_tick differs from arrival_tick, carbon is computed from current_tick."""
    task = Task(
        task_id=2,
        arrival_tick=0,
        duration_ticks=4,
        cpus=1,
        waiting_window_ticks=100,
        queue_class="uniform",
        duration_class="0-2h",
        resource_class="small",
    )
    current_tick = 2
    decision = policy.schedule(task, current_tick=current_tick, trace=carbon_trace)
    expected = carbon_trace.total_carbon(current_tick, task.duration_ticks, task.cpus)
    assert decision.estimated_carbon == pytest.approx(expected)


# ---------------------------------------------------------------------------
# POLICY_REGISTRY
# ---------------------------------------------------------------------------


def test_policy_registry_contains_baseline():
    from src.policy import POLICY_REGISTRY
    assert "baseline" in POLICY_REGISTRY


def test_policy_registry_baseline_entry_is_baseline_policy_class():
    from src.policy import POLICY_REGISTRY
    assert POLICY_REGISTRY["baseline"] is BaselinePolicy
