"""Tests for src/scheduler.py — QueueEntry dataclass and Scheduler submit/release logic."""

from src.models import ScheduleDecision, Task
from src.scheduler import QueueEntry, Scheduler


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_task(
    task_id: int, arrival_tick: int = 0, duration_ticks: int = 60, cpus: int = 1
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


def make_decision(
    start_offset: int = 0, policy_name: str = "baseline"
) -> ScheduleDecision:
    return ScheduleDecision(
        start_offset=start_offset,
        estimated_carbon=0.5,
        policy_name=policy_name,
        reason="test decision",
        candidates_evaluated=1,
        best_alternative_carbon=None,
    )


# ---------------------------------------------------------------------------
# QueueEntry
# ---------------------------------------------------------------------------


def test_queue_entry_stores_task():
    task = make_task(1)
    entry = QueueEntry(
        task=task, scheduled_tick=5, insertion_order=0, decision=make_decision()
    )
    assert entry.task is task


def test_queue_entry_stores_scheduled_tick():
    entry = QueueEntry(
        task=make_task(1),
        scheduled_tick=42,
        insertion_order=0,
        decision=make_decision(),
    )
    assert entry.scheduled_tick == 42


def test_queue_entry_stores_insertion_order():
    entry = QueueEntry(
        task=make_task(1), scheduled_tick=0, insertion_order=7, decision=make_decision()
    )
    assert entry.insertion_order == 7


def test_queue_entry_stores_decision():
    decision = make_decision(start_offset=3)
    entry = QueueEntry(
        task=make_task(1), scheduled_tick=3, insertion_order=0, decision=decision
    )
    assert entry.decision is decision


# ---------------------------------------------------------------------------
# Scheduler — submit
# ---------------------------------------------------------------------------


def test_scheduler_starts_empty():
    scheduler = Scheduler()
    assert scheduler.pending_count() == 0


def test_scheduler_pending_count_increments_on_submit():
    scheduler = Scheduler()
    scheduler.submit(make_task(1), make_decision(start_offset=0), current_tick=0)
    assert scheduler.pending_count() == 1


def test_scheduler_pending_count_after_multiple_submits():
    scheduler = Scheduler()
    for i in range(5):
        scheduler.submit(make_task(i), make_decision(), current_tick=0)
    assert scheduler.pending_count() == 5


def test_scheduler_submit_computes_scheduled_tick_from_offset():
    """scheduled_tick = current_tick + start_offset."""
    scheduler = Scheduler()
    scheduler.submit(make_task(1), make_decision(start_offset=10), current_tick=5)
    released = scheduler.release(current_tick=15)
    assert len(released) == 1
    assert released[0].scheduled_tick == 15


# ---------------------------------------------------------------------------
# Scheduler — release
# ---------------------------------------------------------------------------


def test_release_returns_task_at_exact_scheduled_tick():
    scheduler = Scheduler()
    scheduler.submit(make_task(1), make_decision(start_offset=0), current_tick=10)
    released = scheduler.release(current_tick=10)
    assert len(released) == 1
    assert released[0].task.task_id == 1


def test_release_does_not_return_future_tasks():
    scheduler = Scheduler()
    scheduler.submit(make_task(1), make_decision(start_offset=5), current_tick=0)
    released = scheduler.release(current_tick=4)
    assert released == []


def test_release_removes_tasks_from_queue():
    scheduler = Scheduler()
    scheduler.submit(make_task(1), make_decision(start_offset=0), current_tick=0)
    scheduler.release(current_tick=0)
    assert scheduler.pending_count() == 0


def test_release_only_removes_ready_tasks():
    scheduler = Scheduler()
    scheduler.submit(make_task(1), make_decision(start_offset=0), current_tick=0)
    scheduler.submit(make_task(2), make_decision(start_offset=10), current_tick=0)
    released = scheduler.release(current_tick=0)
    assert len(released) == 1
    assert scheduler.pending_count() == 1


def test_release_at_later_tick_returns_all_due_tasks():
    scheduler = Scheduler()
    scheduler.submit(make_task(1), make_decision(start_offset=3), current_tick=0)
    scheduler.submit(make_task(2), make_decision(start_offset=5), current_tick=0)
    released = scheduler.release(current_tick=5)
    assert len(released) == 2


def test_release_returns_empty_list_when_nothing_due():
    scheduler = Scheduler()
    released = scheduler.release(current_tick=100)
    assert released == []


# ---------------------------------------------------------------------------
# Scheduler — ordering
# ---------------------------------------------------------------------------


def test_release_orders_by_scheduled_tick_ascending():
    """Tasks scheduled at earlier ticks are released first."""
    scheduler = Scheduler()
    scheduler.submit(make_task(1), make_decision(start_offset=5), current_tick=0)
    scheduler.submit(make_task(2), make_decision(start_offset=2), current_tick=0)
    scheduler.submit(make_task(3), make_decision(start_offset=8), current_tick=0)
    released = scheduler.release(current_tick=10)
    ticks = [e.scheduled_tick for e in released]
    assert ticks == sorted(ticks)


def test_release_ties_broken_by_insertion_order():
    """Tasks with identical scheduled_tick are released in submission order."""
    scheduler = Scheduler()
    scheduler.submit(make_task(1), make_decision(start_offset=0), current_tick=5)
    scheduler.submit(make_task(2), make_decision(start_offset=0), current_tick=5)
    scheduler.submit(make_task(3), make_decision(start_offset=0), current_tick=5)
    released = scheduler.release(current_tick=5)
    ids = [e.task.task_id for e in released]
    assert ids == [1, 2, 3]
