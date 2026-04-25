"""Tests for src/spot.py — SpotPreemptionEngine seeded Bernoulli preemption."""

from __future__ import annotations

import numpy as np

from src.models import TICKS_PER_HOUR
from src.spot import SpotPreemptionEngine


class TestSpotPreemptionEngine:
    def test_rate_zero_always_returns_none(self):
        engine = SpotPreemptionEngine(rate_per_hour=0.0, seed=42)
        assert engine.next_preemption_tick(0, 1000) is None
        assert engine.next_preemption_tick(100, 500) is None
        assert engine.next_preemption_tick(0, TICKS_PER_HOUR * 24) is None

    def test_same_seed_reproducible(self):
        engine_a = SpotPreemptionEngine(rate_per_hour=0.1, seed=99)
        engine_b = SpotPreemptionEngine(rate_per_hour=0.1, seed=99)
        for start in range(0, 5000, 500):
            assert engine_a.next_preemption_tick(
                start, start + 2000
            ) == engine_b.next_preemption_tick(start, start + 2000)

    def test_different_seeds_produce_different_results(self):
        engine_a = SpotPreemptionEngine(rate_per_hour=0.1, seed=1)
        engine_b = SpotPreemptionEngine(rate_per_hour=0.1, seed=2)
        results_a = [
            engine_a.next_preemption_tick(0, TICKS_PER_HOUR * 100) for _ in range(50)
        ]
        results_b = [
            engine_b.next_preemption_tick(0, TICKS_PER_HOUR * 100) for _ in range(50)
        ]
        assert results_a != results_b

    def test_very_large_rate_preempts_at_start_tick(self):
        engine = SpotPreemptionEngine(rate_per_hour=1e9, seed=42)
        assert engine.next_preemption_tick(10, 1000) == 10
        assert engine.next_preemption_tick(0, 500) == 0

    def test_distribution_mean_within_five_percent(self):
        rate = 0.5
        expected_mean = TICKS_PER_HOUR / rate  # 1440 ticks
        max_tick = int(expected_mean * 10)
        engine = SpotPreemptionEngine(rate_per_hour=rate, seed=0)
        offsets = []
        for _ in range(10_000):
            tick = engine.next_preemption_tick(0, max_tick)
            if tick is not None:
                offsets.append(tick)
        assert abs(np.mean(offsets) - expected_mean) / expected_mean < 0.05

    def test_max_tick_not_greater_than_start_returns_none(self):
        engine = SpotPreemptionEngine(rate_per_hour=1.0, seed=42)
        assert engine.next_preemption_tick(100, 100) is None
        assert engine.next_preemption_tick(100, 50) is None
