"""Spot preemption engine for seeded Bernoulli-per-tick interruption modelling.

Exposes SpotPreemptionEngine, which wraps a single numpy default_rng and
implements a geometric inter-arrival model: each call to next_preemption_tick
draws one sample to determine the first tick in [start, max) at which a
SPOT-typed task is interrupted. The per-task seed is derived by the caller as
(run_seed * 2654435761 + task_id) % 2**32 (Knuth multiplicative hash), ensuring
reproducibility across Python processes without coupling task evaluation order.
A rate of 0.0 is a documented no-op — the engine always returns None, preserving
backward compatibility with reserved-only experiment configurations.
"""

from __future__ import annotations

import numpy as np

from src.models import TICKS_PER_HOUR


class SpotPreemptionEngine:
    """Seeded preemption oracle for a single SPOT task.

    Each instance wraps one numpy default_rng. The caller derives a
    per-task seed as ``(run_seed * 2654435761 + task_id) % 2**32``
    (Knuth multiplicative hash) so that every task's preemption history
    is reproducible independently of evaluation order and is stable
    across Python processes.
    """

    def __init__(self, rate_per_hour: float, seed: int) -> None:
        self._p = (
            min(rate_per_hour / TICKS_PER_HOUR, 1.0) if rate_per_hour > 0.0 else 0.0
        )
        self._rng = np.random.default_rng(seed)

    def next_preemption_tick(self, start_tick: int, max_tick: int) -> int | None:
        """Return the first tick in ``[start_tick, max_tick)`` where preemption fires.

        Uses a geometric inter-arrival: one Bernoulli trial per tick with
        ``p = rate_per_hour / TICKS_PER_HOUR``.  Returns ``None`` when
        ``rate_per_hour == 0``, when ``max_tick <= start_tick``, or when
        no preemption fires before ``max_tick``.
        """
        if max_tick <= start_tick or self._p == 0.0:
            return None
        offset = int(self._rng.geometric(self._p)) - 1
        tick = start_tick + offset
        return tick if tick < max_tick else None
