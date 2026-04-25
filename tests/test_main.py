"""Tests for src/main.py — main() CLI entry point."""

import csv
from pathlib import Path

import pytest

from src.main import _render_task_explanation, _run_single_config, main
from src.models import TaskResult


# Small fixture paths (relative to mza16/ working directory).
_CARBON = "data/small-GB-5min.csv"
_TASKS = "data/small-ricc-input.csv"


def _base_argv(output_dir: Path) -> list[str]:
    """Minimal valid argv for a baseline run against the small fixtures."""
    return [
        "--carbon-trace",
        _CARBON,
        "--task-trace",
        _TASKS,
        "--policy",
        "baseline",
        "--output-dir",
        str(output_dir),
        "--waiting-times",
        "24",
        "--carbon-window-hours",
        "1",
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


# ---------------------------------------------------------------------------
# --explain-task renderer (CP8 #6)
# ---------------------------------------------------------------------------


def _make_result(task_id: int = 7, **overrides) -> TaskResult:
    defaults = dict(
        task_id=task_id,
        arrival_tick=10,
        scheduled_tick=50,
        actual_start_tick=50,
        finish_tick=650,
        duration_ticks=600,
        cpus=2,
        carbon_cost=1.2345,
        money_cost=0.0,
        delay_ticks=40,
        policy_name="lowest",
        decision_reason="deferred 40 ticks: chosen carbon=1.23",
        queue_class="uniform",
        candidates_evaluated=12,
        best_alternative_carbon=1.3456,
    )
    defaults.update(overrides)
    return TaskResult(**defaults)


def test_render_task_explanation_contains_key_fields():
    out = _render_task_explanation(_make_result())
    assert "task 7" in out
    assert "lowest" in out
    assert "1.2345" in out  # carbon cost
    assert "1.3456" in out  # best alternative
    assert "candidates" in out and "12" in out
    assert "deferred 40 ticks" in out  # reason
    assert out.endswith("\n")


def test_render_task_explanation_handles_none_alternative():
    r = _make_result(best_alternative_carbon=None, candidates_evaluated=1)
    out = _render_task_explanation(r)
    assert "only one candidate fit" in out


# ---------------------------------------------------------------------------
# --explain-task main() wiring (CP8 #9)
# ---------------------------------------------------------------------------


def test_main_explain_task_prints_to_stdout(tmp_path, capsys):
    main(_base_argv(tmp_path) + ["--policy", "lowest", "--explain-task", "0"])
    captured = capsys.readouterr().out
    assert "Decision explanation for task 0" in captured


def test_main_explain_task_emits_chart_seven(tmp_path):
    main(_base_argv(tmp_path) + ["--policy", "lowest", "--explain-task", "0"])
    assert (tmp_path / "charts" / "decision_explainability.png").is_file()


def test_main_explain_task_skip_charts_suppresses_chart(tmp_path):
    main(
        _base_argv(tmp_path)
        + ["--policy", "lowest", "--explain-task", "0", "--skip-charts"]
    )
    assert not (tmp_path / "charts").exists()


def test_main_without_explain_task_does_not_emit_chart_seven(tmp_path):
    main(_base_argv(tmp_path))
    assert not (tmp_path / "charts" / "decision_explainability.png").exists()


def test_main_without_explain_task_produces_no_explanation(tmp_path, capsys):
    main(_base_argv(tmp_path))
    out = capsys.readouterr().out
    assert "Decision explanation for task" not in out


def test_main_explain_task_unknown_id_exits(tmp_path, capsys):
    with pytest.raises(SystemExit) as exc:
        main(_base_argv(tmp_path) + ["--explain-task", "999999"])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "999999" in err and "not found" in err


def test_main_explain_task_baseline_policy_emits_single_bar(tmp_path):
    """Baseline has no scan_candidates; chart 7 must still render as one bar."""
    main(_base_argv(tmp_path) + ["--explain-task", "0"])
    assert (tmp_path / "charts" / "decision_explainability.png").is_file()


# ---------------------------------------------------------------------------
# _run_single_config — direct helper tests (increment #6)
# ---------------------------------------------------------------------------


def _make_config(output_dir: Path):
    """Build a minimal SimulationConfig pointing at the small test fixtures."""
    from src.config import parse_config

    return parse_config(
        [
            "--carbon-trace",
            _CARBON,
            "--task-trace",
            _TASKS,
            "--policy",
            "baseline",
            "--output-dir",
            str(output_dir),
            "--waiting-times",
            "24",
            "--carbon-window-hours",
            "1",
            "--skip-charts",
        ]
    )


def test_run_single_config_returns_summary_and_results(tmp_path):
    config = _make_config(tmp_path)
    summary, results = _run_single_config(config, skip_charts=True)
    from src.models import SimulationSummary, TaskResult

    assert isinstance(summary, SimulationSummary)
    assert isinstance(results, list)
    assert all(isinstance(r, TaskResult) for r in results)


def test_run_single_config_writes_csvs(tmp_path):
    config = _make_config(tmp_path)
    _run_single_config(config, skip_charts=True)
    assert (tmp_path / "summary.csv").exists()
    assert (tmp_path / "details.csv").exists()


def test_run_single_config_skip_charts_suppresses_emission(tmp_path):
    config = _make_config(tmp_path)
    _run_single_config(config, skip_charts=True)
    assert not (tmp_path / "charts").exists()


def test_run_single_config_unknown_policy_raises(tmp_path):
    from src.config import parse_config

    config = parse_config(
        [
            "--carbon-trace",
            _CARBON,
            "--task-trace",
            _TASKS,
            "--policy",
            "baseline",
            "--output-dir",
            str(tmp_path),
            "--waiting-times",
            "24",
            "--carbon-window-hours",
            "1",
        ]
    )
    import dataclasses

    config = dataclasses.replace(config, policy_name="no_such_policy")
    with pytest.raises(ValueError, match="no_such_policy"):
        _run_single_config(config, skip_charts=True)
