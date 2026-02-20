"""Dispatch queue and release logic.

Accepts tasks from the simulation loop, invokes the selected policy
to determine start offsets, converts relative offsets to absolute
scheduled ticks, holds pending tasks in a priority queue, and releases
ready tasks to the accounting engine when their scheduled time arrives.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass

from src.models import ScheduleDecision, Task


@dataclass
class QueueEntry:
    """A task held in the scheduler's priority queue.

    Attributes:
        task: The task awaiting execution.
        scheduled_tick: Absolute tick at which the task is due to start
            (arrival_tick + start_offset from the policy decision).
        insertion_order: Monotonically increasing counter used to break
            ties when two entries share the same scheduled_tick.
        decision: The ScheduleDecision that produced this entry, carried
            forward for the accounting engine.
    """

    task: Task
    scheduled_tick: int
    insertion_order: int
    decision: ScheduleDecision


class Scheduler:
    """Priority queue that holds pending tasks and releases them by tick.

    Tasks are submitted with a ScheduleDecision; the scheduler converts
    the relative start_offset to an absolute scheduled_tick and enqueues
    the task. On each tick, release() pops all entries whose scheduled_tick
    is <= current_tick, in (scheduled_tick, insertion_order) order.
    """

    def __init__(self) -> None:
        # Heap elements: (scheduled_tick, insertion_order, QueueEntry)
        self._heap: list[tuple[int, int, QueueEntry]] = []
        self._counter: int = 0

    def submit(
        self,
        task: Task,
        decision: ScheduleDecision,
        current_tick: int,
    ) -> None:
        """Enqueue a task for future release.

        Args:
            task: The task to schedule.
            decision: The policy's scheduling decision for this task.
            current_tick: The tick at which the decision is being made.
                scheduled_tick = current_tick + decision.start_offset.
        """
        scheduled_tick = current_tick + decision.start_offset
        entry = QueueEntry(
            task=task,
            scheduled_tick=scheduled_tick,
            insertion_order=self._counter,
            decision=decision,
        )
        heapq.heappush(self._heap, (scheduled_tick, self._counter, entry))
        self._counter += 1

    def release(self, current_tick: int) -> list[QueueEntry]:
        """Pop and return all entries due at or before current_tick.

        Entries are returned in (scheduled_tick, insertion_order) order —
        earliest scheduled first, ties broken by submission order.

        Args:
            current_tick: The current simulation tick.

        Returns:
            List of QueueEntry objects ready to execute, possibly empty.
        """
        released: list[QueueEntry] = []
        while self._heap and self._heap[0][0] <= current_tick:
            _, _, entry = heapq.heappop(self._heap)
            released.append(entry)
        return released

    def pending_count(self) -> int:
        """Return the number of tasks currently waiting in the queue."""
        return len(self._heap)
