"""Tests for src/experiment.py — YAML parsing and validation."""

from pathlib import Path

import pytest
import yaml

from src.experiment import load_experiment_yaml


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _write_yaml(tmp_path: Path, data: dict) -> Path:
    p = tmp_path / "experiment.yaml"
    p.write_text(yaml.dump(data))
    return p


def _minimal_yaml(tmp_path: Path, **overrides) -> dict:
    """Return a minimal valid experiment dict, with task CSV written to tmp_path."""
    task_csv = tmp_path / "tasks.csv"
    task_csv.write_text("id,arrival\n1,100\n")
    data: dict = {
        "experiment": {
            "name": "test_exp",
            "description": "unit test",
            "random_seed": 42,
            "output_dir": str(tmp_path / "out"),
        },
        "carbon_trace": str(tmp_path / "carbon.csv"),
        "carbon_windows": [{"start_hour": 0, "window_hours": 168}],
        "task_traces": [{"path": str(task_csv), "start_tick": 0, "window_ticks": 1000}],
        "policies": ["baseline"],
        "waiting_times": ["6x24"],
    }
    data.update(overrides)
    return data


# ---------------------------------------------------------------------------
# Happy-path parsing
# ---------------------------------------------------------------------------


def test_load_minimal_yaml(tmp_path):
    data = _minimal_yaml(tmp_path)
    cfg = load_experiment_yaml(_write_yaml(tmp_path, data))
    assert cfg.name == "test_exp"
    assert cfg.description == "unit test"
    assert cfg.random_seed == 42
    assert cfg.generate_charts is True  # default


def test_load_yaml_generate_charts_false(tmp_path):
    data = _minimal_yaml(tmp_path)
    data["experiment"]["generate_charts"] = False
    cfg = load_experiment_yaml(_write_yaml(tmp_path, data))
    assert cfg.generate_charts is False


def test_load_yaml_carbon_windows_parsed(tmp_path):
    data = _minimal_yaml(tmp_path)
    data["carbon_windows"] = [
        {"start_hour": 4536, "window_hours": 168},
        {"start_hour": 0, "window_hours": 168},
    ]
    cfg = load_experiment_yaml(_write_yaml(tmp_path, data))
    assert len(cfg.carbon_windows) == 2
    assert cfg.carbon_windows[0].start_hour == 4536
    assert cfg.carbon_windows[1].start_hour == 0


def test_load_yaml_task_traces_parsed(tmp_path):
    task_csv = tmp_path / "tasks.csv"
    task_csv.write_text("id,arrival\n1,100\n")
    data = _minimal_yaml(tmp_path)
    data["task_traces"] = [{"path": str(task_csv), "start_tick": 100, "window_ticks": 500}]
    cfg = load_experiment_yaml(_write_yaml(tmp_path, data))
    assert len(cfg.task_traces) == 1
    assert cfg.task_traces[0].start_tick == 100
    assert cfg.task_traces[0].window_ticks == 500


def test_load_yaml_multiple_policies(tmp_path):
    data = _minimal_yaml(tmp_path)
    data["policies"] = ["baseline", "lowest", "window"]
    cfg = load_experiment_yaml(_write_yaml(tmp_path, data))
    assert cfg.policies == ("baseline", "lowest", "window")


def test_load_yaml_paths_resolved_to_absolute(tmp_path):
    data = _minimal_yaml(tmp_path)
    cfg = load_experiment_yaml(_write_yaml(tmp_path, data))
    assert cfg.carbon_trace_path.is_absolute()
    assert cfg.output_dir.is_absolute()
    assert cfg.task_traces[0].path.is_absolute()


# ---------------------------------------------------------------------------
# Missing key errors
# ---------------------------------------------------------------------------


def test_missing_experiment_block_raises(tmp_path):
    data = _minimal_yaml(tmp_path)
    del data["experiment"]
    with pytest.raises(ValueError, match="experiment"):
        load_experiment_yaml(_write_yaml(tmp_path, data))


def test_missing_name_raises(tmp_path):
    data = _minimal_yaml(tmp_path)
    del data["experiment"]["name"]
    with pytest.raises(ValueError, match="name"):
        load_experiment_yaml(_write_yaml(tmp_path, data))


def test_missing_carbon_trace_raises(tmp_path):
    data = _minimal_yaml(tmp_path)
    del data["carbon_trace"]
    with pytest.raises(ValueError, match="carbon_trace"):
        load_experiment_yaml(_write_yaml(tmp_path, data))


def test_missing_carbon_windows_raises(tmp_path):
    data = _minimal_yaml(tmp_path)
    del data["carbon_windows"]
    with pytest.raises(ValueError, match="carbon_windows"):
        load_experiment_yaml(_write_yaml(tmp_path, data))


def test_missing_task_traces_raises(tmp_path):
    data = _minimal_yaml(tmp_path)
    del data["task_traces"]
    with pytest.raises(ValueError, match="task_traces"):
        load_experiment_yaml(_write_yaml(tmp_path, data))


def test_missing_policies_raises(tmp_path):
    data = _minimal_yaml(tmp_path)
    del data["policies"]
    with pytest.raises(ValueError, match="policies"):
        load_experiment_yaml(_write_yaml(tmp_path, data))


def test_missing_waiting_times_raises(tmp_path):
    data = _minimal_yaml(tmp_path)
    del data["waiting_times"]
    with pytest.raises(ValueError, match="waiting_times"):
        load_experiment_yaml(_write_yaml(tmp_path, data))


# ---------------------------------------------------------------------------
# Wrong-type errors
# ---------------------------------------------------------------------------


def test_wrong_type_random_seed_raises(tmp_path):
    data = _minimal_yaml(tmp_path)
    data["experiment"]["random_seed"] = "not_an_int"
    with pytest.raises(ValueError, match="random_seed"):
        load_experiment_yaml(_write_yaml(tmp_path, data))


def test_wrong_type_carbon_window_start_hour_raises(tmp_path):
    data = _minimal_yaml(tmp_path)
    data["carbon_windows"] = [{"start_hour": "bad", "window_hours": 168}]
    with pytest.raises(ValueError, match="start_hour"):
        load_experiment_yaml(_write_yaml(tmp_path, data))


# ---------------------------------------------------------------------------
# Policy validation errors
# ---------------------------------------------------------------------------


def test_unknown_policy_raises(tmp_path):
    data = _minimal_yaml(tmp_path)
    data["policies"] = ["baseline", "nonexistent"]
    with pytest.raises(ValueError, match="unknown policy"):
        load_experiment_yaml(_write_yaml(tmp_path, data))


def test_duplicate_policy_raises(tmp_path):
    data = _minimal_yaml(tmp_path)
    data["policies"] = ["baseline", "lowest", "baseline"]
    with pytest.raises(ValueError, match="duplicate"):
        load_experiment_yaml(_write_yaml(tmp_path, data))
