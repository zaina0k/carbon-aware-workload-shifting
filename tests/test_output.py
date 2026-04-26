"""Tests for src/output.py — write_summary() and write_details()."""

import csv
import hashlib
from pathlib import Path

import pytest

from src.models import (
    InstanceType,
    SimulationConfig,
    SimulationSummary,
    TaskResult,
)
from src.output import write_details, write_summary


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_config(output_dir: Path = Path("experiments/out")) -> SimulationConfig:
    return SimulationConfig(
        carbon_trace_path=Path("data/snapshots_2026-02-10_GB-2025-5_minute.csv"),
        task_trace_path=Path("data/ricc-input.csv"),
        carbon_start_hour=0,
        carbon_window_hours=720,
        waiting_times=(4320,),
        policy_name="baseline",
        output_dir=output_dir,
        verbose=False,
        random_seed=42,
        tick_seconds=5,
    )


def make_summary(config: SimulationConfig | None = None) -> SimulationSummary:
    if config is None:
        config = make_config()
    return SimulationSummary(
        total_carbon=1.23,
        total_cost=0.456,
        tasks_executed=10,
        tasks_filtered=2,
        simulation_start_tick=0,
        simulation_end_tick=5000,
        mean_delay_ticks=0.0,
        max_delay_ticks=0,
        policy_name="baseline",
        config=config,
    )


def make_result(task_id: int = 1) -> TaskResult:
    return TaskResult(
        task_id=task_id,
        arrival_tick=0,
        scheduled_tick=0,
        actual_start_tick=0,
        finish_tick=720,
        duration_ticks=720,
        cpus=1,
        carbon_cost=0.5,
        money_cost=0.048,
        delay_ticks=0,
        policy_name="baseline",
        decision_reason="immediate execution — no deferral",
        queue_class="uniform",
    )


# ---------------------------------------------------------------------------
# write_summary — file creation
# ---------------------------------------------------------------------------


def test_write_summary_creates_file(tmp_path):
    summary = make_summary(make_config(tmp_path))
    path = write_summary(summary, tmp_path)
    assert path.exists()


def test_write_summary_returns_path_to_summary_csv(tmp_path):
    summary = make_summary(make_config(tmp_path))
    path = write_summary(summary, tmp_path)
    assert path.name == "summary.csv"


def test_write_summary_creates_output_dir_if_missing(tmp_path):
    nested = tmp_path / "a" / "b" / "c"
    summary = make_summary(make_config(nested))
    write_summary(summary, nested)
    assert nested.exists()


# ---------------------------------------------------------------------------
# write_summary — CSV content
# ---------------------------------------------------------------------------


def test_write_summary_has_header_row(tmp_path):
    summary = make_summary(make_config(tmp_path))
    path = write_summary(summary, tmp_path)
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        list(reader)
    assert reader.fieldnames is not None
    assert len(reader.fieldnames) > 0


def test_write_summary_has_one_data_row(tmp_path):
    summary = make_summary(make_config(tmp_path))
    path = write_summary(summary, tmp_path)
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    assert len(rows) == 1


def test_write_summary_total_carbon_value(tmp_path):
    summary = make_summary(make_config(tmp_path))
    path = write_summary(summary, tmp_path)
    with open(path, newline="") as f:
        row = next(csv.DictReader(f))
    assert float(row["total_carbon"]) == pytest.approx(1.23)


def test_write_summary_total_cost_value(tmp_path):
    summary = make_summary(make_config(tmp_path))
    path = write_summary(summary, tmp_path)
    with open(path, newline="") as f:
        row = next(csv.DictReader(f))
    assert float(row["total_cost"]) == pytest.approx(0.456)


def test_write_summary_tasks_executed_value(tmp_path):
    summary = make_summary(make_config(tmp_path))
    path = write_summary(summary, tmp_path)
    with open(path, newline="") as f:
        row = next(csv.DictReader(f))
    assert int(row["tasks_executed"]) == 10


def test_write_summary_tasks_filtered_value(tmp_path):
    summary = make_summary(make_config(tmp_path))
    path = write_summary(summary, tmp_path)
    with open(path, newline="") as f:
        row = next(csv.DictReader(f))
    assert int(row["tasks_filtered"]) == 2


def test_write_summary_policy_name_value(tmp_path):
    summary = make_summary(make_config(tmp_path))
    path = write_summary(summary, tmp_path)
    with open(path, newline="") as f:
        row = next(csv.DictReader(f))
    assert row["policy_name"] == "baseline"


def test_write_summary_records_carbon_trace_path(tmp_path):
    trace = tmp_path / "fake-trace.csv"
    trace.write_bytes(b"some,csv,bytes\n1,2,3\n")
    config = make_config(tmp_path)
    config = SimulationConfig(
        carbon_trace_path=trace,
        task_trace_path=config.task_trace_path,
        carbon_start_hour=config.carbon_start_hour,
        carbon_window_hours=config.carbon_window_hours,
        waiting_times=config.waiting_times,
        policy_name=config.policy_name,
        output_dir=config.output_dir,
        verbose=config.verbose,
        random_seed=config.random_seed,
        tick_seconds=config.tick_seconds,
    )
    path = write_summary(make_summary(config), tmp_path)
    with open(path, newline="") as f:
        row = next(csv.DictReader(f))
    assert Path(row["carbon_trace_path"]) == trace


def test_write_summary_carbon_trace_hash_matches_sha256(tmp_path):
    trace = tmp_path / "fake-trace.csv"
    payload = b"timestamp,Carbon intensity gCO2eq/kWh (direct)\n0,45.04\n"
    trace.write_bytes(payload)
    expected = hashlib.sha256(payload).hexdigest()
    config = SimulationConfig(
        carbon_trace_path=trace,
        task_trace_path=Path("data/ricc-input.csv"),
        carbon_start_hour=0,
        carbon_window_hours=720,
        waiting_times=(4320,),
        policy_name="baseline",
        output_dir=tmp_path,
        verbose=False,
        random_seed=42,
        tick_seconds=5,
    )
    path = write_summary(make_summary(config), tmp_path)
    with open(path, newline="") as f:
        row = next(csv.DictReader(f))
    assert row["carbon_trace_hash"] == expected


def test_write_summary_contains_delay_stats(tmp_path):
    summary = make_summary(make_config(tmp_path))
    path = write_summary(summary, tmp_path)
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
    assert "mean_delay_ticks" in fieldnames
    assert "max_delay_ticks" in fieldnames


# ---------------------------------------------------------------------------
# write_details — file creation
# ---------------------------------------------------------------------------


def test_write_details_creates_file(tmp_path):
    path = write_details([make_result()], tmp_path)
    assert path.exists()


def test_write_details_returns_path_to_details_csv(tmp_path):
    path = write_details([make_result()], tmp_path)
    assert path.name == "details.csv"


def test_write_details_creates_output_dir_if_missing(tmp_path):
    nested = tmp_path / "x" / "y"
    write_details([make_result()], nested)
    assert nested.exists()


# ---------------------------------------------------------------------------
# write_details — CSV content
# ---------------------------------------------------------------------------


def test_write_details_has_one_row_per_task(tmp_path):
    results = [make_result(i) for i in range(5)]
    path = write_details(results, tmp_path)
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 5


def test_write_details_task_id_column(tmp_path):
    path = write_details([make_result(task_id=42)], tmp_path)
    with open(path, newline="") as f:
        row = next(csv.DictReader(f))
    assert int(row["task_id"]) == 42


def test_write_details_carbon_cost_column(tmp_path):
    path = write_details([make_result()], tmp_path)
    with open(path, newline="") as f:
        row = next(csv.DictReader(f))
    assert float(row["carbon_cost"]) == pytest.approx(0.5)


def test_write_details_money_cost_column(tmp_path):
    path = write_details([make_result()], tmp_path)
    with open(path, newline="") as f:
        row = next(csv.DictReader(f))
    assert float(row["money_cost"]) == pytest.approx(0.048)


def test_write_details_delay_ticks_column(tmp_path):
    path = write_details([make_result()], tmp_path)
    with open(path, newline="") as f:
        row = next(csv.DictReader(f))
    assert int(row["delay_ticks"]) == 0


def test_write_details_schema_has_required_columns(tmp_path):
    required = {
        "task_id",
        "arrival_tick",
        "scheduled_tick",
        "actual_start_tick",
        "finish_tick",
        "duration_ticks",
        "cpus",
        "carbon_cost",
        "money_cost",
        "delay_ticks",
        "policy_name",
        "decision_reason",
        "queue_class",
        "candidates_evaluated",
        "best_alternative_carbon",
        "instance_type",
    }
    path = write_details([make_result()], tmp_path)
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = set(reader.fieldnames or [])
    assert required.issubset(fieldnames)


def test_write_details_candidates_evaluated_column(tmp_path):
    r = TaskResult(
        task_id=1,
        arrival_tick=0,
        scheduled_tick=0,
        actual_start_tick=0,
        finish_tick=720,
        duration_ticks=720,
        cpus=1,
        carbon_cost=0.5,
        money_cost=0.048,
        delay_ticks=0,
        policy_name="lowest",
        decision_reason="deferred",
        queue_class="uniform",
        candidates_evaluated=17,
        best_alternative_carbon=0.42,
    )
    path = write_details([r], tmp_path)
    with open(path, newline="") as f:
        row = next(csv.DictReader(f))
    assert int(row["candidates_evaluated"]) == 17
    assert float(row["best_alternative_carbon"]) == pytest.approx(0.42)


def test_write_details_best_alternative_none_round_trips_as_empty(tmp_path):
    """None on the dataclass serialises as an empty CSV cell, not 'None'."""
    r = TaskResult(
        task_id=1,
        arrival_tick=0,
        scheduled_tick=0,
        actual_start_tick=0,
        finish_tick=720,
        duration_ticks=720,
        cpus=1,
        carbon_cost=0.5,
        money_cost=0.048,
        delay_ticks=0,
        policy_name="baseline",
        decision_reason="immediate",
        queue_class="uniform",
        candidates_evaluated=1,
        best_alternative_carbon=None,
    )
    path = write_details([r], tmp_path)
    with open(path, newline="") as f:
        row = next(csv.DictReader(f))
    assert row["best_alternative_carbon"] == ""
    assert int(row["candidates_evaluated"]) == 1


def test_write_details_defaults_for_legacy_task_result(tmp_path):
    """make_result() omits the CP8 fields; they default to 1 / empty."""
    path = write_details([make_result()], tmp_path)
    with open(path, newline="") as f:
        row = next(csv.DictReader(f))
    assert int(row["candidates_evaluated"]) == 1
    assert row["best_alternative_carbon"] == ""


def test_write_details_empty_list_writes_header_only(tmp_path):
    path = write_details([], tmp_path)
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    assert len(rows) == 0
    assert reader.fieldnames is not None and len(reader.fieldnames) > 0


# ---------------------------------------------------------------------------
# CP10 — instance_type column + per-type cost breakdown
# ---------------------------------------------------------------------------


def test_write_details_instance_type_column_round_trips(tmp_path):
    """instance_type serialises as its string value, round-trippable via enum."""
    rows = []
    for it in InstanceType:
        rows.append(
            TaskResult(
                task_id=it.value.__hash__() & 0xFFFF,
                arrival_tick=0,
                scheduled_tick=0,
                actual_start_tick=0,
                finish_tick=720,
                duration_ticks=720,
                cpus=1,
                carbon_cost=0.0,
                money_cost=0.0,
                delay_ticks=0,
                policy_name="baseline",
                decision_reason="test",
                queue_class="uniform",
                candidates_evaluated=1,
                best_alternative_carbon=None,
                instance_type=it,
            )
        )
    path = write_details(rows, tmp_path)
    with open(path, newline="") as f:
        parsed = [InstanceType(r["instance_type"]) for r in csv.DictReader(f)]
    assert parsed == list(InstanceType)


def test_write_details_instance_type_defaults_for_legacy_task_result(tmp_path):
    """make_result() omits instance_type; it serialises as 'reserved'."""
    path = write_details([make_result()], tmp_path)
    with open(path, newline="") as f:
        row = next(csv.DictReader(f))
    assert row["instance_type"] == InstanceType.RESERVED.value


def test_write_summary_per_type_cost_columns_present(tmp_path):
    summary = SimulationSummary(
        total_carbon=1.0,
        total_cost=0.3,
        tasks_executed=3,
        tasks_filtered=0,
        simulation_start_tick=0,
        simulation_end_tick=100,
        mean_delay_ticks=0.0,
        max_delay_ticks=0,
        policy_name="baseline",
        config=make_config(tmp_path),
        cost_reserved=0.1,
        cost_on_demand=0.15,
        cost_spot=0.05,
    )
    path = write_summary(summary, tmp_path)
    with open(path, newline="") as f:
        row = next(csv.DictReader(f))
    assert float(row["cost_reserved"]) == pytest.approx(0.1)
    assert float(row["cost_on_demand"]) == pytest.approx(0.15)
    assert float(row["cost_spot"]) == pytest.approx(0.05)


def test_write_summary_retains_aggregate_total_cost_column(tmp_path):
    """money_cost aggregate column (total_cost) is retained alongside per-type."""
    summary = make_summary(make_config(tmp_path))
    path = write_summary(summary, tmp_path)
    with open(path, newline="") as f:
        row = next(csv.DictReader(f))
    assert "total_cost" in row
    assert float(row["total_cost"]) == pytest.approx(0.456)


# ---------------------------------------------------------------------------
# Capacity-provisioning columns — details.csv
# ---------------------------------------------------------------------------


def test_write_details_capacity_columns_present(tmp_path):
    path = write_details([make_result()], tmp_path)
    with open(path, newline="") as f:
        fieldnames = set(csv.DictReader(f).fieldnames or [])
    assert {"actual_instance_type", "capacity_wait_ticks",
            "waited_for_capacity", "triggered_on_demand_provision"}.issubset(fieldnames)


def test_write_details_actual_instance_type_emits_string(tmp_path):
    """actual_instance_type serialises as the enum .value string, not repr."""
    r = TaskResult(
        task_id=1,
        arrival_tick=0,
        scheduled_tick=0,
        actual_start_tick=0,
        finish_tick=720,
        duration_ticks=720,
        cpus=1,
        carbon_cost=0.0,
        money_cost=0.0,
        delay_ticks=0,
        policy_name="baseline",
        decision_reason="test",
        queue_class="uniform",
        actual_instance_type=InstanceType.ON_DEMAND,
    )
    path = write_details([r], tmp_path)
    with open(path, newline="") as f:
        row = next(csv.DictReader(f))
    assert row["actual_instance_type"] == InstanceType.ON_DEMAND.value
    assert row["actual_instance_type"] == "on_demand"


def test_write_details_waited_for_capacity_true_string(tmp_path):
    r = TaskResult(
        task_id=1,
        arrival_tick=0,
        scheduled_tick=0,
        actual_start_tick=0,
        finish_tick=720,
        duration_ticks=720,
        cpus=1,
        carbon_cost=0.0,
        money_cost=0.0,
        delay_ticks=0,
        policy_name="baseline",
        decision_reason="test",
        queue_class="uniform",
        waited_for_capacity=True,
        triggered_on_demand_provision=True,
    )
    path = write_details([r], tmp_path)
    with open(path, newline="") as f:
        row = next(csv.DictReader(f))
    assert row["waited_for_capacity"] == "True"
    assert row["triggered_on_demand_provision"] == "True"


def test_write_details_waited_for_capacity_false_string(tmp_path):
    path = write_details([make_result()], tmp_path)
    with open(path, newline="") as f:
        row = next(csv.DictReader(f))
    assert row["waited_for_capacity"] == "False"
    assert row["triggered_on_demand_provision"] == "False"


def test_write_details_capacity_wait_ticks_column(tmp_path):
    r = TaskResult(
        task_id=1,
        arrival_tick=0,
        scheduled_tick=0,
        actual_start_tick=0,
        finish_tick=720,
        duration_ticks=720,
        cpus=1,
        carbon_cost=0.0,
        money_cost=0.0,
        delay_ticks=0,
        policy_name="baseline",
        decision_reason="test",
        queue_class="uniform",
        capacity_wait_ticks=42,
    )
    path = write_details([r], tmp_path)
    with open(path, newline="") as f:
        row = next(csv.DictReader(f))
    assert int(row["capacity_wait_ticks"]) == 42


def test_write_details_actual_instance_type_default_is_reserved(tmp_path):
    """make_result() omits actual_instance_type; defaults to 'reserved'."""
    path = write_details([make_result()], tmp_path)
    with open(path, newline="") as f:
        row = next(csv.DictReader(f))
    assert row["actual_instance_type"] == "reserved"


# ---------------------------------------------------------------------------
# Capacity-provisioning columns — summary.csv
# ---------------------------------------------------------------------------


def test_write_summary_capacity_columns_present(tmp_path):
    summary = make_summary(make_config(tmp_path))
    path = write_summary(summary, tmp_path)
    with open(path, newline="") as f:
        fieldnames = set(csv.DictReader(f).fieldnames or [])
    assert {
        "on_demand_provisions",
        "on_demand_decommissions",
        "on_demand_peak_instances",
        "tasks_forced_to_on_demand",
        "tasks_queued_for_capacity",
        "capacity_wait_ticks_mean",
    }.issubset(fieldnames)


def test_write_summary_capacity_fields_default_to_zero(tmp_path):
    """make_summary() uses all defaults; capacity fields should be 0 / 0.0."""
    summary = make_summary(make_config(tmp_path))
    path = write_summary(summary, tmp_path)
    with open(path, newline="") as f:
        row = next(csv.DictReader(f))
    assert int(row["on_demand_provisions"]) == 0
    assert int(row["on_demand_decommissions"]) == 0
    assert int(row["on_demand_peak_instances"]) == 0
    assert int(row["tasks_forced_to_on_demand"]) == 0
    assert int(row["tasks_queued_for_capacity"]) == 0
    assert float(row["capacity_wait_ticks_mean"]) == pytest.approx(0.0)


def test_write_summary_capacity_fields_non_zero_values(tmp_path):
    import dataclasses

    summary = dataclasses.replace(
        make_summary(make_config(tmp_path)),
        on_demand_provisions=5,
        on_demand_decommissions=3,
        on_demand_peak_instances=2,
        tasks_forced_to_on_demand=7,
        tasks_queued_for_capacity=12,
        capacity_wait_ticks_mean=144.5,
    )
    path = write_summary(summary, tmp_path)
    with open(path, newline="") as f:
        row = next(csv.DictReader(f))
    assert int(row["on_demand_provisions"]) == 5
    assert int(row["on_demand_decommissions"]) == 3
    assert int(row["on_demand_peak_instances"]) == 2
    assert int(row["tasks_forced_to_on_demand"]) == 7
    assert int(row["tasks_queued_for_capacity"]) == 12
    assert float(row["capacity_wait_ticks_mean"]) == pytest.approx(144.5)
