"""Scheduling policy interface and implementations.

Defines the abstract SchedulingPolicy base class (ABC) and all
concrete policy implementations: BaselinePolicy, LowestIntensityPolicy,
WindowOptimalPolicy, ThresholdDeferralPolicy, and HybridAdaptivePolicy.
Provides the POLICY_REGISTRY for runtime policy discovery and selection.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from src.models import (
    DEFAULT_THRESHOLD_KGCO2_PER_KWH_HOURLY,
    CarbonTrace,
    ScheduleDecision,
    Task,
)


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
        estimated_carbon = trace.total_carbon(
            current_tick, task.duration_ticks, task.cpus
        )
        return ScheduleDecision(
            start_offset=0,
            estimated_carbon=estimated_carbon,
            policy_name="baseline",
            reason="immediate execution — no deferral",
            candidates_evaluated=1,
            best_alternative_carbon=None,
        )


class LowestIntensityPolicy(SchedulingPolicy):
    """Defer each task to the tick within its waiting window with the lowest
    instantaneous carbon intensity, per blueprint §6.2.2.

    Scans every candidate offset in [0, task.waiting_window_ticks] and selects
    the offset whose start-tick intensity is lowest. This is a greedy heuristic
    that optimises the starting instant, not integrated carbon over the task's
    runtime — longer tasks may therefore see degradation once execution passes
    the chosen start tick. Ties resolve to the earliest (lowest) offset. Offsets
    whose execution would run past the end of the trace are skipped.
    """

    def schedule(
        self,
        task: Task,
        current_tick: int,
        trace: CarbonTrace,
    ) -> ScheduleDecision:
        """Select the offset whose start-tick intensity is lowest.

        Args:
            task: The task to be scheduled.
            current_tick: The tick at which the decision is made.
            trace: The carbon intensity trace for the simulation window.

        Returns:
            ScheduleDecision whose start_offset is the offset in
            [0, task.waiting_window_ticks] with minimum instantaneous intensity.
            Offsets that would run past the end of the trace are skipped.
        """
        trace_length = len(trace.tick_intensities)
        best_offset = 0
        best_intensity: float | None = None
        second_best_intensity: float | None = None
        second_best_offset: int | None = None
        candidates_evaluated = 0

        for offset in range(task.waiting_window_ticks + 1):
            start_tick = current_tick + offset
            if start_tick + task.duration_ticks > trace_length:
                break
            intensity = trace.intensity_at(start_tick)
            candidates_evaluated += 1
            if best_intensity is None or intensity < best_intensity:
                if best_intensity is not None:
                    second_best_intensity = best_intensity
                    second_best_offset = best_offset
                best_intensity = intensity
                best_offset = offset
            elif second_best_intensity is None or intensity < second_best_intensity:
                second_best_intensity = intensity
                second_best_offset = offset

        if best_intensity is None:
            best_intensity = trace.intensity_at(current_tick)
            best_offset = 0

        best_carbon = trace.total_carbon(
            current_tick + best_offset, task.duration_ticks, task.cpus
        )
        immediate_carbon = trace.total_carbon(
            current_tick, task.duration_ticks, task.cpus
        )
        second_best_carbon: float | None = None
        if second_best_offset is not None:
            second_best_carbon = trace.total_carbon(
                current_tick + second_best_offset,
                task.duration_ticks,
                task.cpus,
            )

        if best_offset == 0:
            reason = (
                f"immediate execution has lowest instantaneous intensity within "
                f"waiting window (intensity={best_intensity:.4f} kgCO2/kWh, "
                f"carbon={best_carbon:.4f} kgCO2, candidates={candidates_evaluated})"
            )
        else:
            reason = (
                f"deferred {best_offset} ticks: chosen intensity="
                f"{best_intensity:.4f} kgCO2/kWh (carbon={best_carbon:.4f} kgCO2) "
                f"vs immediate={immediate_carbon:.4f} kgCO2 "
                f"(candidates={candidates_evaluated})"
            )

        return ScheduleDecision(
            start_offset=best_offset,
            estimated_carbon=best_carbon,
            policy_name="lowest",
            reason=reason,
            candidates_evaluated=candidates_evaluated,
            best_alternative_carbon=second_best_carbon,
        )

    def scan_candidates(
        self,
        task: Task,
        current_tick: int,
        trace: CarbonTrace,
    ) -> list[tuple[int, float]]:
        """Return (offset, carbon) pairs for every candidate the policy would
        have evaluated in schedule().

        Exposes the full search space so the CP8 explainability chart can
        display every alternative alongside the chosen winner. Offset ordering
        is preserved (ascending). Offsets whose task execution would overflow
        the trace end are skipped, matching schedule()'s break behaviour.

        Note: selection in schedule() is by instantaneous intensity at the
        start tick, but the returned carbon is the integrated total_carbon()
        for each candidate. This lets the chart compare every candidate on a
        unit-consistent axis; the visual gap between the instantaneous-best
        and integrated-best candidate is itself part of the CP8 story
        (blueprint §6.2.2 vs §6.2.3).

        Args:
            task: The task being scheduled.
            current_tick: The decision tick.
            trace: Carbon trace for the simulation window.

        Returns:
            List of (offset_ticks, integrated_carbon_kgCO2) pairs, one per
            evaluated candidate offset, ordered by ascending offset.
        """
        trace_length = len(trace.tick_intensities)
        candidates: list[tuple[int, float]] = []
        for offset in range(task.waiting_window_ticks + 1):
            start_tick = current_tick + offset
            if start_tick + task.duration_ticks > trace_length:
                break
            carbon = trace.total_carbon(start_tick, task.duration_ticks, task.cpus)
            candidates.append((offset, carbon))
        return candidates


class WindowOptimalPolicy(SchedulingPolicy):
    """Evaluate integrated carbon cost at hourly-aligned offsets within the
    waiting window, per blueprint §6.2.3.

    Scans offsets in range(0, task.waiting_window_ticks + 1, trace.ticks_per_hour)
    and selects the offset whose trace.total_carbon() over the task's full
    runtime is lowest. Hourly stepping trades resolution for computation: sub-hour
    local minima may be missed, but the integrated objective captures cost across
    the entire execution window rather than just the starting instant, which is
    expected to beat LowestIntensityPolicy on tasks long enough to span
    meaningful intensity variation. Ties resolve to the earliest (lowest) offset.
    Offsets whose execution would run past the end of the trace are skipped.
    """

    def schedule(
        self,
        task: Task,
        current_tick: int,
        trace: CarbonTrace,
    ) -> ScheduleDecision:
        """Select the hourly-aligned offset that minimises integrated carbon.

        Args:
            task: The task to be scheduled.
            current_tick: The tick at which the decision is made.
            trace: The carbon intensity trace for the simulation window.

        Returns:
            ScheduleDecision whose start_offset is an hourly-aligned offset in
            [0, task.waiting_window_ticks] minimising trace.total_carbon().
            Offsets that would run past the end of the trace are skipped.
        """
        trace_length = len(trace.tick_intensities)
        best_offset = 0
        best_carbon: float | None = None
        second_best_carbon: float | None = None
        candidates_evaluated = 0

        for offset in range(0, task.waiting_window_ticks + 1, trace.ticks_per_hour):
            start_tick = current_tick + offset
            if start_tick + task.duration_ticks > trace_length:
                break
            carbon = trace.total_carbon(start_tick, task.duration_ticks, task.cpus)
            candidates_evaluated += 1
            if best_carbon is None or carbon < best_carbon:
                second_best_carbon = best_carbon
                best_carbon = carbon
                best_offset = offset
            elif second_best_carbon is None or carbon < second_best_carbon:
                second_best_carbon = carbon

        if best_carbon is None:
            best_carbon = trace.total_carbon(
                current_tick, task.duration_ticks, task.cpus
            )
            best_offset = 0

        if best_offset == 0:
            reason = (
                f"immediate execution has lowest integrated carbon within "
                f"waiting window under hourly-step scan "
                f"(carbon={best_carbon:.4f} kgCO2, "
                f"candidates={candidates_evaluated})"
            )
        else:
            immediate_carbon = trace.total_carbon(
                current_tick, task.duration_ticks, task.cpus
            )
            reason = (
                f"deferred {best_offset} ticks: chosen carbon="
                f"{best_carbon:.4f} kgCO2 vs immediate="
                f"{immediate_carbon:.4f} kgCO2 under hourly-step scan "
                f"(candidates={candidates_evaluated})"
            )

        return ScheduleDecision(
            start_offset=best_offset,
            estimated_carbon=best_carbon,
            policy_name="window",
            reason=reason,
            candidates_evaluated=candidates_evaluated,
            best_alternative_carbon=second_best_carbon,
        )

    def scan_candidates(
        self,
        task: Task,
        current_tick: int,
        trace: CarbonTrace,
    ) -> list[tuple[int, float]]:
        """Return (offset, integrated_carbon) pairs for every hourly candidate
        the policy would have evaluated in schedule().

        Exposes the full search space for the CP8 explainability chart.
        Offsets step by trace.ticks_per_hour within [0, waiting_window_ticks];
        offsets whose task execution would overflow the trace end are skipped,
        matching schedule()'s break behaviour. The chosen offset from
        schedule() is guaranteed to be argmin of the returned carbons when
        the search space is non-empty.

        Args:
            task: The task being scheduled.
            current_tick: The decision tick.
            trace: Carbon trace for the simulation window.

        Returns:
            List of (offset_ticks, integrated_carbon_kgCO2) pairs, one per
            evaluated hourly-aligned candidate offset, ordered ascending.
        """
        trace_length = len(trace.tick_intensities)
        candidates: list[tuple[int, float]] = []
        for offset in range(0, task.waiting_window_ticks + 1, trace.ticks_per_hour):
            start_tick = current_tick + offset
            if start_tick + task.duration_ticks > trace_length:
                break
            carbon = trace.total_carbon(start_tick, task.duration_ticks, task.cpus)
            candidates.append((offset, carbon))
        return candidates


class ThresholdDeferralPolicy(SchedulingPolicy):
    """Gate-then-optimise scheduling policy, per blueprint §6.2.4.

    If the carbon intensity at the task's arrival tick is at or below
    ``threshold``, the task is scheduled immediately (identical to
    BaselinePolicy). If it exceeds the threshold, the policy defers to
    the hourly-aligned tick that minimises integrated carbon over the
    task's runtime within its waiting window (identical to the
    WindowOptimalPolicy scan).

    Degenerate cases (blueprint validation criteria):
    - ``threshold = float('inf')`` → always immediate → identical to Baseline
    - ``threshold = 0``            → always defers    → identical to WindowOptimal

    Args:
        threshold: Carbon intensity gate in kgCO2/kWh. Defaults to
            DEFAULT_THRESHOLD_KGCO2_PER_KWH_HOURLY (0.150 kgCO2/kWh).
    """

    def __init__(
        self, threshold: float = DEFAULT_THRESHOLD_KGCO2_PER_KWH_HOURLY
    ) -> None:
        self._threshold = threshold
        self._window = WindowOptimalPolicy()

    def schedule(
        self,
        task: Task,
        current_tick: int,
        trace: CarbonTrace,
    ) -> ScheduleDecision:
        """Schedule immediately if intensity ≤ threshold, else defer to window optimal.

        Args:
            task: The task to be scheduled.
            current_tick: The tick at which the decision is made.
            trace: The carbon intensity trace for the simulation window.

        Returns:
            ScheduleDecision with start_offset=0 when intensity is within the
            gate, or the WindowOptimalPolicy result when above it.
        """
        current_intensity = trace.intensity_at(current_tick)

        if current_intensity <= self._threshold:
            estimated_carbon = trace.total_carbon(
                current_tick, task.duration_ticks, task.cpus
            )
            return ScheduleDecision(
                start_offset=0,
                estimated_carbon=estimated_carbon,
                policy_name="threshold",
                reason=(
                    f"intensity {current_intensity:.4f} kgCO2/kWh "
                    f"\u2264 threshold {self._threshold:.4f} kgCO2/kWh "
                    f"\u2014 immediate execution"
                ),
                candidates_evaluated=1,
                best_alternative_carbon=None,
            )

        window_decision = self._window.schedule(task, current_tick, trace)
        return ScheduleDecision(
            start_offset=window_decision.start_offset,
            estimated_carbon=window_decision.estimated_carbon,
            policy_name="threshold",
            reason=(
                f"intensity {current_intensity:.4f} kgCO2/kWh "
                f"> threshold {self._threshold:.4f} kgCO2/kWh "
                f"\u2014 {window_decision.reason}"
            ),
            candidates_evaluated=window_decision.candidates_evaluated,
            best_alternative_carbon=window_decision.best_alternative_carbon,
        )


POLICY_REGISTRY: dict[str, type[SchedulingPolicy]] = {
    "baseline": BaselinePolicy,
    "lowest": LowestIntensityPolicy,
    "window": WindowOptimalPolicy,
    "threshold": ThresholdDeferralPolicy,
}
