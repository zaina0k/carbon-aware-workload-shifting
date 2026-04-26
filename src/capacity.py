"""Capacity pool: three-tier compute pool with unlimited-mode bypass.

When ``reserved_cpu_capacity == 0`` (the default), the pool operates in
unlimited mode — :meth:`CapacityPool.try_allocate` always succeeds
immediately and no internal counters change. This preserves pre-CP14
simulator behaviour exactly.

When ``reserved_cpu_capacity > 0``, the pool tracks SPOT and RESERVED slot
usage, provisions on-demand instances when both are exhausted, and
decommissions idle on-demand instances after min_uptime has elapsed.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from src.models import InstanceType, SimulationConfig, Task


@dataclass
class OnDemandInstance:
    """A single on-demand compute instance managed by :class:`CapacityPool`.

    Attributes:
        instance_id: Unique sequential identifier within this pool.
        cpu_capacity: CPUs this instance was provisioned with.
        cpus_used: CPUs currently allocated to running tasks.
        last_idle_tick: Tick at which the instance became fully idle
            (``cpus_used == 0``). ``None`` if the instance is currently
            active or has never been fully idle.
    """

    instance_id: int
    cpu_capacity: int
    cpus_used: int = 0
    last_idle_tick: int | None = None


class CapacityPool:
    """Three-tier compute capacity pool (RESERVED / SPOT / ON_DEMAND).

    Manages CPU slot allocation across the three instance tiers. The
    simulator calls :meth:`try_allocate` at each task release,
    :meth:`release` on task completion or preemption, and
    :meth:`decommission_idle_on_demand` once per tick.

    **Unlimited mode** (``reserved_cpu_capacity == 0``):
    :meth:`try_allocate` returns ``task.instance_type`` immediately; no
    internal state changes. All counter properties remain ``0``. This is
    the backward-compatible default for every pre-CP14 configuration.

    **Constrained mode** (``reserved_cpu_capacity > 0``):
    implemented across Increments 3 and 4.
    """

    def __init__(self, config: SimulationConfig) -> None:
        self._unlimited: bool = config.reserved_cpu_capacity == 0
        self._reserved_cpu_capacity: int = config.reserved_cpu_capacity
        self._spot_cpu_capacity: int = config.spot_cpu_capacity
        self._on_demand_cpu_per_instance: int = config.on_demand_cpu_per_instance
        self._on_demand_min_uptime_ticks: int = config.on_demand_min_uptime_ticks
        self._reserved_cpus_used: int = 0
        self._spot_cpus_used: int = 0
        self._on_demand_instances: list[OnDemandInstance] = []
        self._next_instance_id: int = 0
        self._total_provisions: int = 0
        self._total_decommissions: int = 0
        self._on_demand_peak_count: int = 0

    # ------------------------------------------------------------------
    # Public read-only properties
    # ------------------------------------------------------------------

    @property
    def on_demand_active_count(self) -> int:
        """Number of on-demand instances currently provisioned."""
        return len(self._on_demand_instances)

    @property
    def total_provisions(self) -> int:
        """Cumulative on-demand instances provisioned since pool creation."""
        return self._total_provisions

    @property
    def total_decommissions(self) -> int:
        """Cumulative on-demand instances decommissioned since pool creation."""
        return self._total_decommissions

    @property
    def on_demand_peak_count(self) -> int:
        """Historical maximum concurrent on-demand instance count."""
        return self._on_demand_peak_count

    # ------------------------------------------------------------------
    # Allocation interface
    # ------------------------------------------------------------------

    def try_allocate(self, task: Task, current_tick: int) -> InstanceType | None:
        """Attempt to allocate capacity for *task*.

        In unlimited mode returns ``task.instance_type`` immediately.

        In constrained mode (Increment 3): SPOT pool first, RESERVED pool
        fallback; returns ``None`` if both are exhausted.

        Args:
            task: The task requesting allocation.
            current_tick: Current simulation tick (unused in unlimited mode).

        Returns:
            The :class:`~src.models.InstanceType` of the allocated slot, or
            ``None`` when no slot is available (constrained mode only).
        """
        if self._unlimited:
            return task.instance_type
        return self._try_allocate_constrained(task, current_tick)

    def release(
        self, instance_type: InstanceType, cpus: int, current_tick: int
    ) -> None:
        """Release *cpus* back to the pool on task completion or preemption.

        No-op in unlimited mode. Constrained implementation in Increment 3.

        Args:
            instance_type: The tier the task was actually running on.
            cpus: Number of CPUs to return.
            current_tick: Current tick; used to set ``last_idle_tick`` on
                on-demand instances that become fully idle.
        """
        if self._unlimited:
            return
        self._release_constrained(instance_type, cpus, current_tick)

    def force_allocate_on_demand(self, task: Task, current_tick: int) -> InstanceType:
        """Provision a new on-demand instance and allocate *task* CPUs from it.

        Called when a task has exhausted its capacity-wait budget. Always
        succeeds — provisioning is unconditional. Instance size is
        ``max(task.cpus, on_demand_cpu_per_instance)`` so any task fits in
        exactly one instance.

        Args:
            task: The task to force-allocate.
            current_tick: Current tick (unused; reserved for future logging).

        Returns:
            ``InstanceType.ON_DEMAND`` (the tier of the provisioned slot).
        """
        cpu_capacity = max(task.cpus, self._on_demand_cpu_per_instance)
        inst = OnDemandInstance(
            instance_id=self._next_instance_id,
            cpu_capacity=cpu_capacity,
            cpus_used=task.cpus,
        )
        self._next_instance_id += 1
        self._on_demand_instances.append(inst)
        self._total_provisions += 1
        self._on_demand_peak_count = max(
            self._on_demand_peak_count, len(self._on_demand_instances)
        )
        return InstanceType.ON_DEMAND

    def decommission_idle_on_demand(self, current_tick: int) -> int:
        """Tear down on-demand instances idle for >= min_uptime ticks.

        No-op in unlimited mode (returns ``0``). In constrained mode, removes
        every instance whose ``last_idle_tick`` is set and whose idle time
        meets or exceeds ``on_demand_min_uptime_ticks``.

        Args:
            current_tick: Current simulation tick.

        Returns:
            Number of instances decommissioned this tick.
        """
        if self._unlimited:
            return 0
        to_remove = [
            inst
            for inst in self._on_demand_instances
            if inst.last_idle_tick is not None
            and current_tick - inst.last_idle_tick >= self._on_demand_min_uptime_ticks
        ]
        for inst in to_remove:
            self._on_demand_instances.remove(inst)
            self._total_decommissions += 1
        return len(to_remove)

    # ------------------------------------------------------------------
    # Private constrained-mode helpers (stubs until Increments 3 / 4)
    # ------------------------------------------------------------------

    def _try_allocate_constrained(
        self, task: Task, current_tick: int
    ) -> InstanceType | None:
        # SPOT pool first (cheapest tier); skip if pool is absent
        if (
            self._spot_cpu_capacity > 0
            and self._spot_cpus_used + task.cpus <= self._spot_cpu_capacity
        ):
            self._spot_cpus_used += task.cpus
            return InstanceType.SPOT
        # RESERVED pool fallback
        if self._reserved_cpus_used + task.cpus <= self._reserved_cpu_capacity:
            self._reserved_cpus_used += task.cpus
            return InstanceType.RESERVED
        # Both pools exhausted — caller re-queues or forces on-demand
        return None

    def _release_constrained(
        self, instance_type: InstanceType, cpus: int, current_tick: int
    ) -> None:
        if instance_type == InstanceType.SPOT:
            self._spot_cpus_used = max(0, self._spot_cpus_used - cpus)
        elif instance_type == InstanceType.RESERVED:
            self._reserved_cpus_used = max(0, self._reserved_cpus_used - cpus)
        elif instance_type == InstanceType.ON_DEMAND:
            # Release from the first on-demand instance that holds these CPUs
            for inst in self._on_demand_instances:
                if inst.cpus_used >= cpus:
                    inst.cpus_used -= cpus
                    if inst.cpus_used == 0:
                        inst.last_idle_tick = current_tick
                    break
