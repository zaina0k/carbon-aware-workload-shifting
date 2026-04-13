"""Tests for src/main.py — main() CLI entry point."""

import csv
from pathlib import Path

import pytest

from src.main import main


# Small fixture paths (relative to mza16/ working directory).
_CARBON = "data/small-GB-5min.csv"
_TASKS = "data/small-feed-input.csv"


def _base_argv(output_dir: Path) -> list[str]:
    """Minimal valid argv for a baseline run against the small fixtures."""
    return [
        "--carbon-trace", _CARBON,
        "--task-trace", _TASKS,
        "--policy", "baseline",
        "--output-dir", str(output_dir),
        "--waiting-times", "24",
        "--carbon-window-hours", "1",
    ]


# ---------------------------------------------------------------------------
# Smoke test — end-to-end run completes without error
# ---------------------------------------------------------------------------


def test_main_runs_without_error(tmp_path):
    """main() completes without raising on valid small-fixture input."""
    main(_base_argv(tmp_path))


# ---------------------------------------------------------------------------
# Output files are created
# ---------------------------------------------------------------------------


def test_main_creates_summary_csv(tmp_path):
    main(_base_argv(tmp_path))
    assert (tmp_path / "summary.csv").exists()


def test_main_creates_details_csv(tmp_path):
    main(_base_argv(tmp_path))
    assert (tmp_path / "details.csv").exists()


# ---------------------------------------------------------------------------
# Summary CSV content
# ---------------------------------------------------------------------------


def test_main_summary_has_one_data_row(tmp_path):
    main(_base_argv(tmp_path))
    with open(tmp_path / "summary.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1


def test_main_summary_tasks_executed_positive(tmp_path):
    """At least one task must have executed."""
    main(_base_argv(tmp_path))
    with open(tmp_path / "summary.csv", newline="") as f:
        row = next(csv.DictReader(f))
    assert int(row["tasks_executed"]) >= 1


def test_main_summary_policy_name_is_baseline(tmp_path):
    main(_base_argv(tmp_path))
    with open(tmp_path / "summary.csv", newline="") as f:
        row = next(csv.DictReader(f))
    assert row["policy_name"] == "baseline"


# ---------------------------------------------------------------------------
# Details CSV content
# ---------------------------------------------------------------------------


def test_main_details_has_header_and_data_rows(tmp_path):
    main(_base_argv(tmp_path))
    with open(tmp_path / "details.csv", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    assert reader.fieldnames is not None
    assert len(rows) >= 1


def test_main_details_zero_delay_under_baseline(tmp_path):
    """Under BaselinePolicy all tasks have delay_ticks == 0."""
    main(_base_argv(tmp_path))
    with open(tmp_path / "details.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        assert int(row["delay_ticks"]) == 0, f"unexpected delay in row {row}"


# ---------------------------------------------------------------------------
# Unknown policy raises ValueError
# ---------------------------------------------------------------------------


def test_main_unknown_policy_raises_value_error(tmp_path):
    argv = _base_argv(tmp_path) + []
    # Replace --policy baseline with an unknown name.
    idx = argv.index("--policy") + 1
    argv[idx] = "nonexistent_policy"
    with pytest.raises(ValueError, match="nonexistent_policy"):
        main(argv)


# ---------------------------------------------------------------------------
# Chart emission
# ---------------------------------------------------------------------------


def test_main_emits_single_run_charts_by_default(tmp_path):
    main(_base_argv(tmp_path))
    charts = tmp_path / "charts"
    assert charts.is_dir()
    assert (charts / "carbon_timeline.png").is_file()
    assert (charts / "task_trace.png").is_file()
    assert (charts / "decision_overlay.png").is_file()


def test_main_skip_charts_suppresses_emission(tmp_path):
    main(_base_argv(tmp_path) + ["--skip-charts"])
    assert not (tmp_path / "charts").exists()
