"""Tests for src/policy.py — SchedulingPolicy ABC and BaselinePolicy."""

import numpy as np
import pytest

from src.models import (
    CarbonTrace,
    DEFAULT_THRESHOLD_KGCO2_PER_KWH_HOURLY,
    ScheduleDecision,
    Task,
    TICKS_PER_HOUR,
)
from src.policy import (
    BaselinePolicy,
    LowestIntensityPolicy,
    SchedulingPolicy,
    ThresholdDeferralPolicy,
    WindowOptimalPolicy,
    validate_threshold_against_trace,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def carbon_trace() -> CarbonTrace:
    """Synthetic trace: 10 ticks at 0.1 kgCO2/kWh each."""
    intensities = np.full(10, 0.1)
    return CarbonTrace(
        name="test-trace",
        source_intensities=intensities,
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


# ---------------------------------------------------------------------------
# LowestIntensityPolicy — happy path
# ---------------------------------------------------------------------------


def _make_task(
    duration_ticks: int = 2, cpus: int = 1, waiting_window_ticks: int = 5
) -> Task:
    return Task(
        task_id=1,
        arrival_tick=0,
        duration_ticks=duration_ticks,
        cpus=cpus,
        waiting_window_ticks=waiting_window_ticks,
        queue_class="uniform",
        duration_class="0-2h",
        resource_class="small",
    )


def _make_trace(tick_intensities: np.ndarray) -> CarbonTrace:
    return CarbonTrace(
        name="test-trace",
        source_intensities=tick_intensities,
        tick_intensities=tick_intensities,
        start_index=0,
        ticks_per_hour=720,
    )


def test_lowest_selects_deferred_offset_when_later_is_cheaper():
    # High intensity at start, low intensity later — deferral should win.
    intensities = np.array([1.0, 1.0, 1.0, 0.1, 0.1, 0.1, 0.1, 0.1], dtype=float)
    trace = _make_trace(intensities)
    task = _make_task(duration_ticks=2, waiting_window_ticks=5)

    decision = LowestIntensityPolicy().schedule(task, current_tick=0, trace=trace)

    assert decision.start_offset == 3
    assert decision.estimated_carbon == pytest.approx(0.2)


def test_lowest_selects_immediate_when_now_is_cheapest():
    # Low intensity at start, rising later — immediate execution should win.
    intensities = np.array([0.1, 0.1, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=float)
    trace = _make_trace(intensities)
    task = _make_task(duration_ticks=2, waiting_window_ticks=5)

    decision = LowestIntensityPolicy().schedule(task, current_tick=0, trace=trace)

    assert decision.start_offset == 0
    assert decision.estimated_carbon == pytest.approx(0.2)


def test_lowest_with_zero_waiting_window_returns_offset_zero():
    # Even if later ticks are far cheaper, a zero-window task cannot defer.
    intensities = np.array([1.0, 1.0, 0.01, 0.01, 0.01, 0.01], dtype=float)
    trace = _make_trace(intensities)
    task = _make_task(duration_ticks=2, waiting_window_ticks=0)

    decision = LowestIntensityPolicy().schedule(task, current_tick=0, trace=trace)

    assert decision.start_offset == 0
    assert decision.estimated_carbon == pytest.approx(2.0)


# ---------------------------------------------------------------------------
# LowestIntensityPolicy — edge cases
# ---------------------------------------------------------------------------


def test_lowest_skips_offsets_that_overflow_trace_end():
    # Trace length 5, task duration 2, current_tick=2, waiting_window=5:
    # only offsets 0 (start=2, end=4) and 1 (start=3, end=5) fit.
    # Offsets 2..5 would end at 6..9, beyond trace length 5 — must be skipped.
    intensities = np.array([9.0, 9.0, 1.0, 0.1, 1.0], dtype=float)
    trace = _make_trace(intensities)
    task = _make_task(duration_ticks=2, waiting_window_ticks=5)

    decision = LowestIntensityPolicy().schedule(task, current_tick=2, trace=trace)

    # Offset 0: start tick 2, intensity 1.0.
    # Offset 1: start tick 3, intensity 0.1 ← minimum instantaneous.
    # estimated_carbon reports the actual integrated cost of running at the
    # chosen offset: ticks 3..4 = 0.1 + 1.0 = 1.1.
    assert decision.start_offset == 1
    assert decision.estimated_carbon == pytest.approx(1.1)


def test_lowest_skips_all_offsets_except_zero_when_task_reaches_trace_end():
    # Trace length 4, task duration 4, current_tick=0: only offset 0 fits.
    intensities = np.array([0.5, 0.5, 0.5, 0.5], dtype=float)
    trace = _make_trace(intensities)
    task = _make_task(duration_ticks=4, waiting_window_ticks=10)

    decision = LowestIntensityPolicy().schedule(task, current_tick=0, trace=trace)

    assert decision.start_offset == 0
    assert decision.estimated_carbon == pytest.approx(2.0)


def test_lowest_tie_breaks_to_earliest_offset():
    # Flat trace: every offset yields identical carbon. Earliest must win.
    intensities = np.full(10, 0.3, dtype=float)
    trace = _make_trace(intensities)
    task = _make_task(duration_ticks=2, waiting_window_ticks=5)

    decision = LowestIntensityPolicy().schedule(task, current_tick=0, trace=trace)

    assert decision.start_offset == 0


def test_lowest_tie_between_two_equal_minima_picks_earliest():
    # Two offsets yield the same minimum carbon; earliest wins over later.
    # duration=2: offset 1 covers [0.1, 0.2] = 0.3; offset 4 covers [0.2, 0.1] = 0.3.
    intensities = np.array([9.0, 0.1, 0.2, 9.0, 0.2, 0.1, 9.0], dtype=float)
    trace = _make_trace(intensities)
    task = _make_task(duration_ticks=2, waiting_window_ticks=5)

    decision = LowestIntensityPolicy().schedule(task, current_tick=0, trace=trace)

    assert decision.start_offset == 1
    assert decision.estimated_carbon == pytest.approx(0.3)


# ---------------------------------------------------------------------------
# LowestIntensityPolicy — bookkeeping fields and reason string
# ---------------------------------------------------------------------------


def test_lowest_candidates_evaluated_matches_window_when_all_fit():
    # waiting_window=5 → offsets 0..5 = 6 candidates, all fit in a long trace.
    intensities = np.full(20, 0.3, dtype=float)
    trace = _make_trace(intensities)
    task = _make_task(duration_ticks=2, waiting_window_ticks=5)

    decision = LowestIntensityPolicy().schedule(task, current_tick=0, trace=trace)

    assert decision.candidates_evaluated == 6


def test_lowest_candidates_evaluated_excludes_overflow_offsets():
    # Trace length 5, duration 2, current_tick=2, window=5:
    # only offsets 0 and 1 fit; offsets 2..5 overflow and must not be counted.
    intensities = np.full(5, 0.3, dtype=float)
    trace = _make_trace(intensities)
    task = _make_task(duration_ticks=2, waiting_window_ticks=5)

    decision = LowestIntensityPolicy().schedule(task, current_tick=2, trace=trace)

    assert decision.candidates_evaluated == 2


def test_lowest_candidates_evaluated_is_one_when_only_offset_zero_fits():
    # Trace length 4, duration 4, current_tick=0: only offset 0 fits.
    intensities = np.full(4, 0.5, dtype=float)
    trace = _make_trace(intensities)
    task = _make_task(duration_ticks=4, waiting_window_ticks=10)

    decision = LowestIntensityPolicy().schedule(task, current_tick=0, trace=trace)

    assert decision.candidates_evaluated == 1


def test_lowest_best_alternative_carbon_is_second_lowest():
    # Instantaneous intensity at each candidate start tick:
    # Offset 0: tick 0 → 1.0
    # Offset 1: tick 1 → 1.0 (tie with 0; earliest kept)
    # Offset 2: tick 2 → 0.1       ← second-lowest instantaneous
    # Offset 3: tick 3 → 0.05      ← lowest instantaneous
    # best_alternative_carbon is the integrated cost at the offset with the
    # second-lowest intensity (offset 2): ticks 2..3 = 0.1 + 0.05 = 0.15.
    # estimated_carbon is the integrated cost at the chosen offset 3:
    # ticks 3..4 = 0.05 + 0.5 = 0.55.
    intensities = np.array([1.0, 1.0, 0.1, 0.05, 0.5, 0.5], dtype=float)
    trace = _make_trace(intensities)
    task = _make_task(duration_ticks=2, waiting_window_ticks=3)

    decision = LowestIntensityPolicy().schedule(task, current_tick=0, trace=trace)

    assert decision.start_offset == 3
    assert decision.estimated_carbon == pytest.approx(0.55)
    assert decision.best_alternative_carbon == pytest.approx(0.15)


def test_lowest_best_alternative_carbon_is_none_when_only_one_candidate():
    # Only offset 0 fits — no alternative exists.
    intensities = np.full(4, 0.5, dtype=float)
    trace = _make_trace(intensities)
    task = _make_task(duration_ticks=4, waiting_window_ticks=10)

    decision = LowestIntensityPolicy().schedule(task, current_tick=0, trace=trace)

    assert decision.best_alternative_carbon is None


def test_lowest_reason_for_immediate_mentions_candidates_and_carbon():
    # Offset 0 is cheapest.
    intensities = np.array([0.1, 0.1, 1.0, 1.0, 1.0, 1.0], dtype=float)
    trace = _make_trace(intensities)
    task = _make_task(duration_ticks=2, waiting_window_ticks=3)

    decision = LowestIntensityPolicy().schedule(task, current_tick=0, trace=trace)

    assert decision.start_offset == 0
    assert "immediate" in decision.reason.lower()
    assert "candidates=4" in decision.reason
    assert "0.2000" in decision.reason


def test_lowest_reason_for_deferred_mentions_offset_and_immediate_carbon():
    # Offset 3 is cheapest; immediate (offset 0) carbon is 2.0.
    intensities = np.array([1.0, 1.0, 1.0, 0.1, 0.1, 0.1, 0.1, 0.1], dtype=float)
    trace = _make_trace(intensities)
    task = _make_task(duration_ticks=2, waiting_window_ticks=5)

    decision = LowestIntensityPolicy().schedule(task, current_tick=0, trace=trace)

    assert decision.start_offset == 3
    assert "deferred 3 ticks" in decision.reason
    assert "0.2000" in decision.reason  # chosen carbon
    assert "immediate=2.0000" in decision.reason
    assert "candidates=6" in decision.reason


# ---------------------------------------------------------------------------
# WindowOptimalPolicy — happy path
# ---------------------------------------------------------------------------


def _make_window_trace(
    tick_intensities: np.ndarray, ticks_per_hour: int = 2
) -> CarbonTrace:
    """Build a CarbonTrace with a small ticks_per_hour so hourly offsets are
    tractable at the fixture sizes used in unit tests (the default 720 would
    collapse the search space to a single candidate for any realistic trace
    length in a test)."""
    return CarbonTrace(
        name="test-window-trace",
        source_intensities=tick_intensities,
        tick_intensities=tick_intensities,
        start_index=0,
        ticks_per_hour=ticks_per_hour,
    )


def test_window_selects_deferred_hourly_offset_when_later_is_cheaper():
    # ticks_per_hour=2; hourly-aligned offsets within waiting_window=6 are
    # {0, 2, 4, 6}. duration=2 → integrated carbon per offset:
    #   0: ticks 0..1 = 1.0+1.0 = 2.0
    #   2: ticks 2..3 = 0.5+0.5 = 1.0
    #   4: ticks 4..5 = 0.1+0.1 = 0.2   ← minimum
    #   6: ticks 6..7 = 0.5+0.5 = 1.0
    intensities = np.array([1.0, 1.0, 0.5, 0.5, 0.1, 0.1, 0.5, 0.5], dtype=float)
    trace = _make_window_trace(intensities)
    task = _make_task(duration_ticks=2, waiting_window_ticks=6)

    decision = WindowOptimalPolicy().schedule(task, current_tick=0, trace=trace)

    assert decision.start_offset == 4
    assert decision.estimated_carbon == pytest.approx(0.2)
    assert decision.policy_name == "window"


def test_window_selects_immediate_when_current_hour_is_cheapest():
    # Hourly offsets {0, 2, 4, 6}. Integrated carbon:
    #   0: 0.1+0.1 = 0.2   ← minimum
    #   2: 0.5+0.5 = 1.0
    #   4: 1.0+1.0 = 2.0
    #   6: 1.0+1.0 = 2.0
    intensities = np.array([0.1, 0.1, 0.5, 0.5, 1.0, 1.0, 1.0, 1.0], dtype=float)
    trace = _make_window_trace(intensities)
    task = _make_task(duration_ticks=2, waiting_window_ticks=6)

    decision = WindowOptimalPolicy().schedule(task, current_tick=0, trace=trace)

    assert decision.start_offset == 0
    assert decision.estimated_carbon == pytest.approx(0.2)
    assert decision.policy_name == "window"


def test_window_with_zero_waiting_window_returns_offset_zero():
    # waiting_window_ticks=0 → range(0, 1, ticks_per_hour) yields only offset 0
    # regardless of how cheap later ticks are.
    intensities = np.array([1.0, 1.0, 0.01, 0.01, 0.01, 0.01], dtype=float)
    trace = _make_window_trace(intensities)
    task = _make_task(duration_ticks=2, waiting_window_ticks=0)

    decision = WindowOptimalPolicy().schedule(task, current_tick=0, trace=trace)

    assert decision.start_offset == 0
    assert decision.estimated_carbon == pytest.approx(2.0)
    assert decision.policy_name == "window"


def test_window_skips_sub_hourly_minima_that_lowest_would_catch():
    # Deep sub-hour trough at offset 5 (single-tick spike down). Lowest
    # (instantaneous) would lock onto it; Window (hourly-step) cannot see it
    # because 5 is not divisible by ticks_per_hour=2. This is the defining
    # resolution trade-off stated in blueprint §6.2.3.
    # Hourly offsets {0, 2, 4, 6}; duration=2:
    #   0: 1.0+1.0 = 2.0
    #   2: 0.5+0.5 = 1.0   ← Window minimum
    #   4: 1.0+0.1 = 1.1
    #   6: 0.1+1.0 = 1.1
    # Lowest (instantaneous at start tick) would inspect offsets 0..6 and
    # pick the intensity=0.1 at tick 5 (offset 5) — unreachable for Window.
    intensities = np.array([1.0, 1.0, 0.5, 0.5, 1.0, 0.1, 1.0, 1.0], dtype=float)
    trace = _make_window_trace(intensities)
    task = _make_task(duration_ticks=2, waiting_window_ticks=6)

    decision = WindowOptimalPolicy().schedule(task, current_tick=0, trace=trace)

    assert decision.start_offset == 2
    assert decision.estimated_carbon == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# WindowOptimalPolicy — edge cases
# ---------------------------------------------------------------------------


def test_window_skips_hourly_offsets_that_overflow_trace_end():
    # Trace length 8, ticks_per_hour=2, duration=4, current_tick=2, window=6.
    # Hourly offsets would be {0, 2, 4, 6}:
    #   0: start=2, end=6, fits.
    #   2: start=4, end=8, fits (end == trace length is in-bounds per slicing).
    #   4: start=6, end=10, overflow — break.
    #   6: never evaluated (monotonic overflow).
    # Carbons:
    #   offset 0: ticks 2..5 = 1.0+1.0+0.1+0.1 = 2.2
    #   offset 2: ticks 4..7 = 0.1+0.1+0.5+0.5 = 1.2   ← minimum
    intensities = np.array([0.3, 0.3, 1.0, 1.0, 0.1, 0.1, 0.5, 0.5], dtype=float)
    trace = _make_window_trace(intensities)
    task = _make_task(duration_ticks=4, waiting_window_ticks=6)

    decision = WindowOptimalPolicy().schedule(task, current_tick=2, trace=trace)

    assert decision.start_offset == 2
    assert decision.estimated_carbon == pytest.approx(1.2)


def test_window_with_waiting_window_less_than_ticks_per_hour_returns_offset_zero():
    # ticks_per_hour=4, waiting_window=3. range(0, 4, 4) yields only {0} —
    # the next hourly offset (4) exceeds the inclusive upper bound (3).
    # Later ticks may be far cheaper, but Window cannot reach them at this
    # resolution within the given window.
    intensities = np.array([1.0, 1.0, 0.01, 0.01, 0.01, 0.01], dtype=float)
    trace = _make_window_trace(intensities, ticks_per_hour=4)
    task = _make_task(duration_ticks=2, waiting_window_ticks=3)

    decision = WindowOptimalPolicy().schedule(task, current_tick=0, trace=trace)

    assert decision.start_offset == 0
    assert decision.estimated_carbon == pytest.approx(2.0)


def test_window_with_waiting_window_exactly_ticks_per_hour_evaluates_two_candidates():
    # waiting_window=2 == ticks_per_hour. range(0, 3, 2) yields {0, 2} —
    # the inclusive upper bound lands exactly on the second hourly tick.
    # Confirms the off-by-one at the window boundary: a hour-2 offset IS
    # reachable with waiting_window == ticks_per_hour, not cut off.
    intensities = np.array([1.0, 1.0, 0.1, 0.1, 0.5, 0.5], dtype=float)
    trace = _make_window_trace(intensities)
    task = _make_task(duration_ticks=2, waiting_window_ticks=2)

    decision = WindowOptimalPolicy().schedule(task, current_tick=0, trace=trace)

    # offset 0: 2.0, offset 2: 0.2 → offset 2 wins.
    assert decision.start_offset == 2
    assert decision.estimated_carbon == pytest.approx(0.2)
    assert decision.candidates_evaluated == 2


def test_window_tie_breaks_to_earliest_offset():
    # Flat trace: every hourly-aligned offset yields identical integrated
    # carbon. Strict `<` comparison means the first (earliest) candidate
    # is never displaced, so offset 0 must win.
    intensities = np.full(10, 0.3, dtype=float)
    trace = _make_window_trace(intensities)
    task = _make_task(duration_ticks=2, waiting_window_ticks=6)

    decision = WindowOptimalPolicy().schedule(task, current_tick=0, trace=trace)

    assert decision.start_offset == 0


def test_window_when_only_offset_zero_fits():
    # Trace length 4, duration=4, current_tick=0, window=6, ticks_per_hour=2.
    # Offset 0: start=0, end=4, fits. Offset 2: start=2, end=6, overflows (6 > 4).
    # Only one hourly-aligned candidate; the loop breaks at offset 2.
    intensities = np.full(4, 0.5, dtype=float)
    trace = _make_window_trace(intensities)
    task = _make_task(duration_ticks=4, waiting_window_ticks=6)

    decision = WindowOptimalPolicy().schedule(task, current_tick=0, trace=trace)

    assert decision.start_offset == 0
    assert decision.estimated_carbon == pytest.approx(2.0)
    assert decision.candidates_evaluated == 1
    assert decision.best_alternative_carbon is None


# ---------------------------------------------------------------------------
# WindowOptimalPolicy — bookkeeping fields and reason string
# ---------------------------------------------------------------------------


def test_window_candidates_evaluated_matches_hourly_offsets_when_all_fit():
    # waiting_window=6, ticks_per_hour=2 → hourly offsets {0, 2, 4, 6} = 4
    # candidates. The trace is long enough that none overflow, so the count
    # must reflect the full hourly grid within the window.
    intensities = np.full(20, 0.3, dtype=float)
    trace = _make_window_trace(intensities)
    task = _make_task(duration_ticks=2, waiting_window_ticks=6)

    decision = WindowOptimalPolicy().schedule(task, current_tick=0, trace=trace)

    assert decision.candidates_evaluated == 4


def test_window_best_alternative_carbon_is_second_lowest_integrated_carbon():
    # Hourly offsets {0, 2, 4, 6} evaluate to carbons {2.0, 0.6, 0.2, 1.0}.
    # Ordered: 0.2 (offset 4) < 0.6 (offset 2) < 1.0 (offset 6) < 2.0 (offset 0).
    # best_alternative_carbon must be 0.6 — the second-lowest integrated
    # carbon — NOT the immediate (offset 0) nor a second-lowest instantaneous
    # intensity. This contrasts deliberately with LowestIntensityPolicy's
    # semantics, where best_alternative_carbon is the integrated cost at the
    # offset with the second-lowest *intensity*.
    intensities = np.array([1.0, 1.0, 0.3, 0.3, 0.1, 0.1, 0.5, 0.5], dtype=float)
    trace = _make_window_trace(intensities)
    task = _make_task(duration_ticks=2, waiting_window_ticks=6)

    decision = WindowOptimalPolicy().schedule(task, current_tick=0, trace=trace)

    assert decision.start_offset == 4
    assert decision.estimated_carbon == pytest.approx(0.2)
    assert decision.best_alternative_carbon == pytest.approx(0.6)


def test_window_reason_for_immediate_mentions_candidates_and_carbon():
    # Offset 0 is cheapest. Immediate branch must surface the integrated
    # carbon at the chosen offset, the candidates count, and the hourly-step
    # discriminator that distinguishes the reason from Lowest's.
    intensities = np.array([0.1, 0.1, 0.5, 0.5, 1.0, 1.0, 1.0, 1.0], dtype=float)
    trace = _make_window_trace(intensities)
    task = _make_task(duration_ticks=2, waiting_window_ticks=6)

    decision = WindowOptimalPolicy().schedule(task, current_tick=0, trace=trace)

    assert decision.start_offset == 0
    assert "immediate" in decision.reason.lower()
    assert "hourly-step" in decision.reason
    assert "candidates=4" in decision.reason
    assert "0.2000" in decision.reason  # integrated carbon at offset 0


def test_window_reason_for_deferred_mentions_offset_and_immediate_carbon():
    # Offset 4 is cheapest; immediate (offset 0) integrated carbon is 2.0.
    # Deferred branch must surface offset, chosen carbon, immediate carbon
    # comparator, and the hourly-step discriminator.
    intensities = np.array([1.0, 1.0, 0.5, 0.5, 0.1, 0.1, 0.5, 0.5], dtype=float)
    trace = _make_window_trace(intensities)
    task = _make_task(duration_ticks=2, waiting_window_ticks=6)

    decision = WindowOptimalPolicy().schedule(task, current_tick=0, trace=trace)

    assert decision.start_offset == 4
    assert "deferred 4 ticks" in decision.reason
    assert "0.2000" in decision.reason  # chosen carbon
    assert "immediate=2.0000" in decision.reason
    assert "hourly-step" in decision.reason
    assert "candidates=4" in decision.reason


def test_window_reason_is_distinct_from_lowest_by_hourly_step_signature():
    # The "hourly-step" substring is the defining algorithmic discriminator
    # in the reason string. Lowest's reason mentions "instantaneous intensity"
    # and omits "hourly-step"; Window's mentions "hourly-step" and omits
    # instantaneous-intensity wording. Locking this contract ensures that
    # a reviewer filtering details.csv reasons by policy-specific keyword
    # always succeeds, even if future wording tweaks rearrange other tokens.
    intensities = np.full(10, 0.3, dtype=float)
    trace = _make_window_trace(intensities)
    task = _make_task(duration_ticks=2, waiting_window_ticks=4)

    window_decision = WindowOptimalPolicy().schedule(task, current_tick=0, trace=trace)
    lowest_decision = LowestIntensityPolicy().schedule(
        task, current_tick=0, trace=trace
    )

    assert "hourly-step" in window_decision.reason
    assert "hourly-step" not in lowest_decision.reason
    assert "instantaneous intensity" in lowest_decision.reason.lower()
    assert "instantaneous intensity" not in window_decision.reason.lower()


def test_lowest_falls_back_to_offset_zero_when_task_overflows_trace():
    """LowestIntensityPolicy returns offset=0 when duration exceeds remaining trace."""
    # Trace has 5 ticks; task duration=6 — even offset=0 overflows. Policy must
    # not assert but fall back to immediate execution.
    intensities = np.array([0.5, 0.4, 0.3, 0.2, 0.1])
    trace = _make_trace(intensities)
    task = _make_task(duration_ticks=6, waiting_window_ticks=4)
    decision = LowestIntensityPolicy().schedule(task, current_tick=0, trace=trace)
    assert decision.start_offset == 0


def test_window_falls_back_to_offset_zero_when_task_overflows_trace():
    """WindowOptimalPolicy returns offset=0 when duration exceeds remaining trace."""
    intensities = np.array([0.5, 0.4, 0.3, 0.2, 0.1])
    trace = _make_trace(intensities)
    task = _make_task(duration_ticks=6, waiting_window_ticks=720)
    decision = WindowOptimalPolicy().schedule(task, current_tick=0, trace=trace)
    assert decision.start_offset == 0


# ---------------------------------------------------------------------------
# CP8 cross-policy audit invariants
# ---------------------------------------------------------------------------
# Every ScheduleDecision produced by any registered policy must satisfy:
#   - reason is a non-empty string
#   - candidates_evaluated >= 1
#   - candidates_evaluated equals the policy's search-space size when the
#     trace is long enough for every candidate offset to fit
# These three invariants underpin the CP8 --explain-task audit trail: if any
# of them breaks, the terminal renderer and chart 7 would display misleading
# or empty explanations.


@pytest.mark.parametrize(
    "policy_cls, waiting_window_ticks, expected_candidates",
    [
        # Baseline always evaluates exactly one candidate (current_tick itself).
        (BaselinePolicy, 5, 1),
        # Lowest: tick-level scan in [0, window] → window + 1 candidates.
        (LowestIntensityPolicy, 5, 6),
        # Window: hourly-aligned scan with ticks_per_hour=720 and window=1440
        # → offsets [0, 720, 1440] = 3 candidates.
        (WindowOptimalPolicy, 1440, 3),
    ],
)
def test_decision_reason_non_empty_across_policies(
    policy_cls, waiting_window_ticks, expected_candidates
):
    """Every policy must emit a non-empty decision_reason string."""
    intensities = np.full(3000, 0.1)
    trace = _make_trace(intensities)
    task = _make_task(duration_ticks=2, waiting_window_ticks=waiting_window_ticks)
    decision = policy_cls().schedule(task, current_tick=0, trace=trace)
    assert isinstance(decision.reason, str)
    assert decision.reason.strip() != ""


@pytest.mark.parametrize(
    "policy_cls, waiting_window_ticks, expected_candidates",
    [
        (BaselinePolicy, 5, 1),
        (LowestIntensityPolicy, 5, 6),
        (WindowOptimalPolicy, 1440, 3),
    ],
)
def test_candidates_evaluated_at_least_one_across_policies(
    policy_cls, waiting_window_ticks, expected_candidates
):
    """candidates_evaluated must be >= 1 for every policy."""
    intensities = np.full(3000, 0.1)
    trace = _make_trace(intensities)
    task = _make_task(duration_ticks=2, waiting_window_ticks=waiting_window_ticks)
    decision = policy_cls().schedule(task, current_tick=0, trace=trace)
    assert decision.candidates_evaluated >= 1


@pytest.mark.parametrize(
    "policy_cls, waiting_window_ticks, expected_candidates",
    [
        (BaselinePolicy, 5, 1),
        (LowestIntensityPolicy, 5, 6),
        (WindowOptimalPolicy, 1440, 3),
    ],
)
def test_candidates_evaluated_matches_search_space_size(
    policy_cls, waiting_window_ticks, expected_candidates
):
    """When no offsets overflow the trace, candidates_evaluated equals the
    policy's search-space size: 1 for Baseline, window+1 for Lowest, and
    floor(window/ticks_per_hour)+1 for Window."""
    intensities = np.full(3000, 0.1)
    trace = _make_trace(intensities)
    task = _make_task(duration_ticks=2, waiting_window_ticks=waiting_window_ticks)
    decision = policy_cls().schedule(task, current_tick=0, trace=trace)
    assert decision.candidates_evaluated == expected_candidates


# ---------------------------------------------------------------------------
# scan_candidates() — Lowest and Window
# ---------------------------------------------------------------------------


def test_lowest_scan_candidates_length_matches_schedule_candidates():
    intensities = np.full(3000, 0.1)
    trace = _make_trace(intensities)
    task = _make_task(duration_ticks=2, waiting_window_ticks=5)
    policy = LowestIntensityPolicy()
    decision = policy.schedule(task, current_tick=0, trace=trace)
    scan = policy.scan_candidates(task, current_tick=0, trace=trace)
    assert len(scan) == decision.candidates_evaluated


def test_lowest_scan_candidates_offsets_are_ascending():
    intensities = np.full(50, 0.1)
    trace = _make_trace(intensities)
    task = _make_task(duration_ticks=2, waiting_window_ticks=10)
    scan = LowestIntensityPolicy().scan_candidates(task, current_tick=0, trace=trace)
    offsets = [o for o, _ in scan]
    assert offsets == sorted(offsets)


def test_lowest_scan_candidates_carbon_matches_total_carbon():
    intensities = np.array([0.5, 0.1, 0.2, 0.4, 0.3, 0.6])
    trace = _make_trace(intensities)
    task = _make_task(duration_ticks=2, waiting_window_ticks=3, cpus=1)
    scan = LowestIntensityPolicy().scan_candidates(task, current_tick=0, trace=trace)
    for offset, carbon in scan:
        expected = trace.total_carbon(offset, task.duration_ticks, task.cpus)
        assert carbon == pytest.approx(expected)


def test_lowest_scan_candidates_skips_overflow_offsets():
    # Trace length 5, duration 2 → offsets 0..3 are valid; offset=4 overflows.
    intensities = np.array([0.5, 0.4, 0.3, 0.2, 0.1])
    trace = _make_trace(intensities)
    task = _make_task(duration_ticks=2, waiting_window_ticks=10)
    scan = LowestIntensityPolicy().scan_candidates(task, current_tick=0, trace=trace)
    assert [o for o, _ in scan] == [0, 1, 2, 3]


def test_window_scan_candidates_length_matches_schedule_candidates():
    # Window=1440, ticks_per_hour=720 → offsets [0, 720, 1440] = 3 candidates.
    intensities = np.full(3000, 0.1)
    trace = _make_trace(intensities)
    task = _make_task(duration_ticks=2, waiting_window_ticks=1440)
    policy = WindowOptimalPolicy()
    decision = policy.schedule(task, current_tick=0, trace=trace)
    scan = policy.scan_candidates(task, current_tick=0, trace=trace)
    assert len(scan) == decision.candidates_evaluated == 3


def test_window_scan_candidates_offsets_are_hourly_aligned():
    intensities = np.full(3000, 0.1)
    trace = _make_trace(intensities)
    task = _make_task(duration_ticks=2, waiting_window_ticks=2160)
    scan = WindowOptimalPolicy().scan_candidates(task, current_tick=0, trace=trace)
    for offset, _ in scan:
        assert offset % trace.ticks_per_hour == 0


def test_window_scan_candidates_argmin_matches_schedule_start_offset():
    # Cheapest hour lies at offset=720 (hour 1); schedule() must pick it and
    # scan_candidates() must agree.
    hour = [1.0] * 720
    cheap = [0.01] * 720
    intensities = np.array(hour + cheap + hour)
    trace = _make_trace(intensities)
    task = _make_task(duration_ticks=2, waiting_window_ticks=1440)
    policy = WindowOptimalPolicy()
    decision = policy.schedule(task, current_tick=0, trace=trace)
    scan = policy.scan_candidates(task, current_tick=0, trace=trace)
    argmin_offset = min(scan, key=lambda p: p[1])[0]
    assert argmin_offset == decision.start_offset == 720


# ---------------------------------------------------------------------------
# ThresholdDeferralPolicy
# ---------------------------------------------------------------------------


def _make_threshold_trace(intensities: list[float]) -> CarbonTrace:
    """Build a CarbonTrace fixture for ThresholdDeferralPolicy tests.

    Deliberate test-fixture simplification: ``tick_intensities`` is the
    source array divided by ``TICKS_PER_HOUR`` so that an hourly-scale
    threshold value can be compared against the fixture's stated source
    value at face value (i.e. ``threshold_hourly=0.15`` against a source
    of 0.10 means "0.10 ≤ 0.15" semantically). The real loader at
    ``src/carbon_data.py`` divides by ``TICKS_PER_5MIN=60`` for sum
    conservation across a 5-min sample; the test fixture trades that
    physical fidelity for test-arithmetic readability and is *only*
    appropriate for policy-logic tests, not for any test asserting on
    integrated carbon totals across a real-loader trace.
    """
    arr = np.array(intensities, dtype=float)
    return CarbonTrace(
        name="threshold-test",
        source_intensities=arr,
        tick_intensities=arr / TICKS_PER_HOUR,
        start_index=0,
        ticks_per_hour=720,
    )


def test_threshold_policy_registry_entry():
    from src.policy import POLICY_REGISTRY

    assert "threshold" in POLICY_REGISTRY
    assert POLICY_REGISTRY["threshold"] is ThresholdDeferralPolicy


def test_threshold_policy_no_arg_instantiation():
    policy = ThresholdDeferralPolicy()
    assert policy._threshold_hourly == DEFAULT_THRESHOLD_KGCO2_PER_KWH_HOURLY
    assert policy._threshold_tick == (
        DEFAULT_THRESHOLD_KGCO2_PER_KWH_HOURLY / TICKS_PER_HOUR
    )


def test_threshold_policy_returns_schedule_decision():
    trace = _make_threshold_trace([0.1] * 10)
    task = _make_task(duration_ticks=2, waiting_window_ticks=5)
    decision = ThresholdDeferralPolicy().schedule(task, current_tick=0, trace=trace)
    assert isinstance(decision, ScheduleDecision)


def test_threshold_policy_name_is_threshold():
    trace = _make_threshold_trace([0.1] * 10)
    task = _make_task(duration_ticks=2, waiting_window_ticks=5)
    decision = ThresholdDeferralPolicy().schedule(task, current_tick=0, trace=trace)
    assert decision.policy_name == "threshold"


def test_threshold_policy_immediate_when_intensity_at_or_below_threshold():
    # Intensity 0.10 ≤ threshold 0.15 → start_offset=0
    trace = _make_threshold_trace([0.10] * 10)
    task = _make_task(duration_ticks=2, waiting_window_ticks=5)
    decision = ThresholdDeferralPolicy(threshold_hourly=0.15).schedule(
        task, current_tick=0, trace=trace
    )
    assert decision.start_offset == 0


def test_threshold_policy_immediate_when_intensity_equals_threshold_exactly():
    trace = _make_threshold_trace([0.15] * 10)
    task = _make_task(duration_ticks=2, waiting_window_ticks=5)
    decision = ThresholdDeferralPolicy(threshold_hourly=0.15).schedule(
        task, current_tick=0, trace=trace
    )
    assert decision.start_offset == 0


def test_threshold_policy_defers_when_intensity_above_threshold():
    # Hour 0 is hot (0.30 > 0.15), hour 1 is cheap (0.01).
    # Waiting window spans both hours → should defer to hour 1.
    hot = [0.30] * 720
    cheap = [0.01] * 720
    trace = _make_threshold_trace(hot + cheap)
    task = _make_task(duration_ticks=2, waiting_window_ticks=720)
    decision = ThresholdDeferralPolicy(threshold_hourly=0.15).schedule(
        task, current_tick=0, trace=trace
    )
    assert decision.start_offset == 720


def test_threshold_inf_behaves_like_baseline():
    # threshold=inf → always immediate, regardless of intensity
    intensities = [0.30] * 1440
    trace = _make_threshold_trace(intensities)
    task = _make_task(duration_ticks=2, waiting_window_ticks=720)
    threshold_decision = ThresholdDeferralPolicy(threshold_hourly=float("inf")).schedule(
        task, current_tick=0, trace=trace
    )
    baseline_decision = BaselinePolicy().schedule(task, current_tick=0, trace=trace)
    assert threshold_decision.start_offset == baseline_decision.start_offset == 0
    assert threshold_decision.estimated_carbon == pytest.approx(
        baseline_decision.estimated_carbon
    )


def test_threshold_zero_defers_like_window_optimal():
    # threshold=0 → current_intensity > 0 always (unless trace is all-zero),
    # so always defers to WindowOptimalPolicy winner.
    hot = [0.30] * 720
    cheap = [0.01] * 720
    trace = _make_threshold_trace(hot + cheap)
    task = _make_task(duration_ticks=2, waiting_window_ticks=720)
    threshold_decision = ThresholdDeferralPolicy(threshold_hourly=0.0).schedule(
        task, current_tick=0, trace=trace
    )
    window_decision = WindowOptimalPolicy().schedule(task, current_tick=0, trace=trace)
    assert threshold_decision.start_offset == window_decision.start_offset
    assert threshold_decision.estimated_carbon == pytest.approx(
        window_decision.estimated_carbon
    )



# ---------------------------------------------------------------------------
# validate_threshold_against_trace -- pure-function unit tests
# ---------------------------------------------------------------------------


def _trace_with_range(min_value: float, max_value: float) -> CarbonTrace:
    """Build a CarbonTrace whose tick_intensities envelope is exactly
    [min_value, max_value]. Used by the validator tests; bypasses the
    hourly/tick conversion entirely because the validator only inspects
    ``tick_intensities``.
    """
    arr = np.array([min_value, max_value], dtype=float)
    return CarbonTrace(
        name="validator-test",
        source_intensities=arr * TICKS_PER_HOUR,
        tick_intensities=arr,
        start_index=0,
        ticks_per_hour=720,
    )


# Three trace fixtures spanning the three validator regimes.
# never-warn: broad envelope -- typical thresholds (0.05..0.5 hourly) fall inside.
# always-too-low: vanishingly narrow envelope at low intensity -- almost any
#   positive hourly threshold lands above max.
# boundary: envelope chosen so that the canonical default threshold sits
#   exactly on the max boundary (inclusivity check).


def _never_warn_trace() -> CarbonTrace:
    # tick range [1e-5, 1e-3]; threshold_hourly=0.15 -> tick=2.08e-4 -> inside.
    return _trace_with_range(1.0e-5, 1.0e-3)


def _always_too_low_trace() -> CarbonTrace:
    # tick range [1e-10, 1e-10]; any positive hourly threshold exceeds max.
    return _trace_with_range(1.0e-10, 1.0e-10)


def _boundary_trace_for_default() -> CarbonTrace:
    # max chosen so that DEFAULT_THRESHOLD_KGCO2_PER_KWH_HOURLY/TICKS_PER_HOUR
    # equals max exactly (inclusive boundary -- no warning).
    boundary_tick = DEFAULT_THRESHOLD_KGCO2_PER_KWH_HOURLY / TICKS_PER_HOUR
    return _trace_with_range(boundary_tick / 2.0, boundary_tick)


def test_validator_returns_empty_for_threshold_inside_envelope():
    trace = _never_warn_trace()
    warnings = validate_threshold_against_trace(0.15, trace)
    assert warnings == []


def test_validator_warns_when_threshold_above_tick_max():
    trace = _always_too_low_trace()
    warnings = validate_threshold_against_trace(0.15, trace)
    assert len(warnings) == 1
    msg = warnings[0]
    assert "exceeds trace" in msg
    assert "BaselinePolicy" in msg
    assert "[threshold]" in msg


def test_validator_warns_when_threshold_below_tick_min():
    # tick range comfortably above the converted threshold -- threshold/720
    # falls below min.
    trace = _trace_with_range(1.0e-2, 1.0e-1)
    # 0.001 hourly -> tick 1.39e-6 < min 1e-2 -> warns "below min".
    warnings = validate_threshold_against_trace(0.001, trace)
    assert len(warnings) == 1
    msg = warnings[0]
    assert "below trace" in msg
    assert "WindowOptimalPolicy" in msg


def test_validator_warns_on_negative_finite_threshold():
    trace = _never_warn_trace()
    warnings = validate_threshold_against_trace(-0.01, trace)
    assert len(warnings) == 1
    assert "negative" in warnings[0]
    assert "meaningless input" in warnings[0]


def test_validator_warns_on_negative_infinity():
    trace = _never_warn_trace()
    warnings = validate_threshold_against_trace(float("-inf"), trace)
    # -inf < 0 -> negative-input branch fires, no envelope check.
    assert len(warnings) == 1
    assert "negative" in warnings[0]


def test_validator_does_not_warn_on_positive_infinity():
    # inf is the always-immediate endpoint; legitimate, no warning even
    # against an "always-too-low" trace.
    trace = _always_too_low_trace()
    warnings = validate_threshold_against_trace(float("inf"), trace)
    assert warnings == []


def test_validator_does_not_warn_on_zero():
    # 0.0 is the always-defer endpoint; legitimate, no warning even when
    # the trace envelope is broad.
    trace = _never_warn_trace()
    warnings = validate_threshold_against_trace(0.0, trace)
    assert warnings == []


def test_validator_inclusive_at_upper_boundary():
    # threshold_tick == tick_max exactly -> no warning (boundary inclusive).
    trace = _boundary_trace_for_default()
    warnings = validate_threshold_against_trace(
        DEFAULT_THRESHOLD_KGCO2_PER_KWH_HOURLY, trace
    )
    assert warnings == []


def test_validator_inclusive_at_lower_boundary():
    # threshold_tick == tick_min exactly -> no warning. Construct a trace
    # where tick_min equals 0.15/720 and tick_max is well above.
    boundary_tick = DEFAULT_THRESHOLD_KGCO2_PER_KWH_HOURLY / TICKS_PER_HOUR
    trace = _trace_with_range(boundary_tick, boundary_tick * 10.0)
    warnings = validate_threshold_against_trace(
        DEFAULT_THRESHOLD_KGCO2_PER_KWH_HOURLY, trace
    )
    assert warnings == []


def test_validator_policy_name_appears_in_warning():
    trace = _always_too_low_trace()
    warnings = validate_threshold_against_trace(
        0.15, trace, policy_name="threshold-experiment-A"
    )
    assert len(warnings) == 1
    assert "[threshold-experiment-A]" in warnings[0]


def test_validator_does_not_log_or_raise():
    # Pure-function contract: returns list[str] only; never raises, never
    # mutates external state. Smoke test that hitting every branch returns
    # cleanly.
    trace = _never_warn_trace()
    for value in (-1.0, 0.0, 0.001, 0.15, 1.0, float("inf"), float("-inf")):
        result = validate_threshold_against_trace(value, trace)
        assert isinstance(result, list)
        assert all(isinstance(s, str) for s in result)
