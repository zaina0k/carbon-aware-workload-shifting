"""Tests for src/config.py — parse_config() argument parsing and validation."""

from pathlib import Path

import pytest

from src.config import parse_waiting_times, parse_config
from src.models import TICKS_PER_HOUR, SimulationConfig


# ---------------------------------------------------------------------------
# Fixtures: real paths on disk for required file arguments
# ---------------------------------------------------------------------------


@pytest.fixture()
def carbon_file(tmp_path: Path) -> Path:
    """A temporary file standing in for a carbon trace CSV."""
    f = tmp_path / "carbon.csv"
    f.write_text("carbon_intensity_avg\n100\n200\n")
    return f


@pytest.fixture()
def task_file(tmp_path: Path) -> Path:
    """A temporary file standing in for a task trace CSV."""
    f = tmp_path / "tasks.csv"
    f.write_text("task_id,arrival_time,length,cpus\n1,0,3600,4\n")
    return f


def _args(carbon_file: Path, task_file: Path, *extra: str) -> list[str]:
    """Build a minimal valid argv list."""
    return [
        "--carbon-trace",
        str(carbon_file),
        "--task-trace",
        str(task_file),
        *extra,
    ]


# ---------------------------------------------------------------------------
# parse_waiting_times unit tests
# ---------------------------------------------------------------------------


def testparse_waiting_times_uniform():
    result = parse_waiting_times("24")
    assert result == (24 * TICKS_PER_HOUR,)


def testparse_waiting_times_dual():
    result = parse_waiting_times("6x24")
    assert result == (6 * TICKS_PER_HOUR, 24 * TICKS_PER_HOUR)


def testparse_waiting_times_dual_values():
    result = parse_waiting_times("6x24")
    assert result[0] == 4320
    assert result[1] == 17280


def testparse_waiting_times_rejects_zero():
    import argparse

    with pytest.raises(argparse.ArgumentTypeError, match="positive"):
        parse_waiting_times("0x24")


def testparse_waiting_times_rejects_negative():
    import argparse

    with pytest.raises(argparse.ArgumentTypeError):
        parse_waiting_times("-6x24")


def testparse_waiting_times_rejects_non_integer():
    import argparse

    with pytest.raises(argparse.ArgumentTypeError):
        parse_waiting_times("6.5x24")


def testparse_waiting_times_rejects_three_parts():
    import argparse

    with pytest.raises(argparse.ArgumentTypeError):
        parse_waiting_times("6x12x24")


# ---------------------------------------------------------------------------
# Valid argument combinations
# ---------------------------------------------------------------------------


def test_parse_config_returns_simulation_config(carbon_file, task_file):
    cfg = parse_config(_args(carbon_file, task_file))
    assert isinstance(cfg, SimulationConfig)


def test_parse_config_paths_resolved(carbon_file, task_file):
    cfg = parse_config(_args(carbon_file, task_file))
    assert cfg.carbon_trace_path == carbon_file
    assert cfg.task_trace_path == task_file


def test_parse_config_defaults(carbon_file, task_file):
    cfg = parse_config(_args(carbon_file, task_file))
    assert cfg.carbon_start_hour == 0
    assert cfg.carbon_window_hours == 0
    assert cfg.task_start_tick == 0
    assert cfg.task_window_ticks == 0
    assert cfg.waiting_times == (6 * TICKS_PER_HOUR, 24 * TICKS_PER_HOUR)
    assert cfg.policy_name == "baseline"
    assert cfg.output_dir == Path(".")
    assert cfg.verbose is False
    assert cfg.random_seed == 42
    assert cfg.tick_seconds == 5
    assert cfg.explain_task_id is None


def test_parse_config_policy_name(carbon_file, task_file):
    cfg = parse_config(_args(carbon_file, task_file, "--policy", "lowest"))
    assert cfg.policy_name == "lowest"


def test_parse_config_carbon_window(carbon_file, task_file):
    cfg = parse_config(_args(carbon_file, task_file, "--carbon-window-hours", "360"))
    assert cfg.carbon_window_hours == 360


def test_parse_config_carbon_start_hour(carbon_file, task_file):
    cfg = parse_config(_args(carbon_file, task_file, "--carbon-start-hour", "100"))
    assert cfg.carbon_start_hour == 100


def test_parse_config_task_start_tick(carbon_file, task_file):
    cfg = parse_config(_args(carbon_file, task_file, "--task-start-tick", "500"))
    assert cfg.task_start_tick == 500


def test_parse_config_task_window_ticks(carbon_file, task_file):
    cfg = parse_config(_args(carbon_file, task_file, "--task-window-ticks", "1000"))
    assert cfg.task_window_ticks == 1000


def test_parse_config_explain_task_id_accepted(carbon_file, task_file):
    cfg = parse_config(_args(carbon_file, task_file, "--explain-task", "42"))
    assert cfg.explain_task_id == 42


def test_parse_config_explain_task_id_zero_accepted(carbon_file, task_file):
    cfg = parse_config(_args(carbon_file, task_file, "--explain-task", "0"))
    assert cfg.explain_task_id == 0


def test_parse_config_rejects_negative_explain_task_id(carbon_file, task_file, capsys):
    with pytest.raises(SystemExit):
        parse_config(_args(carbon_file, task_file, "--explain-task", "-1"))
    err = capsys.readouterr().err
    assert "--explain-task" in err


def test_parse_config_waiting_times_uniform(carbon_file, task_file):
    cfg = parse_config(_args(carbon_file, task_file, "--waiting-times", "24"))
    assert cfg.waiting_times == (24 * TICKS_PER_HOUR,)


def test_parse_config_waiting_times_dual(carbon_file, task_file):
    cfg = parse_config(_args(carbon_file, task_file, "--waiting-times", "12x48"))
    assert cfg.waiting_times == (12 * TICKS_PER_HOUR, 48 * TICKS_PER_HOUR)


def test_parse_config_verbose(carbon_file, task_file):
    cfg = parse_config(_args(carbon_file, task_file, "--verbose"))
    assert cfg.verbose is True


def test_parse_config_seed(carbon_file, task_file):
    cfg = parse_config(_args(carbon_file, task_file, "--seed", "123"))
    assert cfg.random_seed == 123


def test_parse_config_tick_seconds(carbon_file, task_file):
    cfg = parse_config(_args(carbon_file, task_file, "--tick-seconds", "10"))
    assert cfg.tick_seconds == 10


def test_parse_config_output_dir(carbon_file, task_file, tmp_path):
    cfg = parse_config(_args(carbon_file, task_file, "--output-dir", str(tmp_path)))
    assert cfg.output_dir == tmp_path


def test_parse_config_result_is_frozen(carbon_file, task_file):
    import dataclasses

    cfg = parse_config(_args(carbon_file, task_file))
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.policy_name = "hacked"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Missing required arguments
# ---------------------------------------------------------------------------


def test_missing_carbon_trace_exits(task_file):
    with pytest.raises(SystemExit):
        parse_config(["--task-trace", str(task_file)])


def test_missing_task_trace_exits(carbon_file):
    with pytest.raises(SystemExit):
        parse_config(["--carbon-trace", str(carbon_file)])


def test_missing_both_required_exits():
    with pytest.raises(SystemExit):
        parse_config([])


# ---------------------------------------------------------------------------
# Invalid argument values
# ---------------------------------------------------------------------------


def test_nonexistent_carbon_trace_exits(task_file):
    with pytest.raises(SystemExit):
        parse_config(
            ["--carbon-trace", "/no/such/file.csv", "--task-trace", str(task_file)]
        )


def test_nonexistent_task_trace_exits(carbon_file):
    with pytest.raises(SystemExit):
        parse_config(
            ["--carbon-trace", str(carbon_file), "--task-trace", "/no/such/file.csv"]
        )


def test_negative_carbon_window_exits(carbon_file, task_file):
    with pytest.raises(SystemExit):
        parse_config(_args(carbon_file, task_file, "--carbon-window-hours", "-1"))


def test_negative_carbon_start_hour_exits(carbon_file, task_file):
    with pytest.raises(SystemExit):
        parse_config(_args(carbon_file, task_file, "--carbon-start-hour", "-1"))


def test_negative_task_start_tick_exits(carbon_file, task_file):
    with pytest.raises(SystemExit):
        parse_config(_args(carbon_file, task_file, "--task-start-tick", "-1"))


def test_negative_task_window_ticks_exits(carbon_file, task_file):
    with pytest.raises(SystemExit):
        parse_config(_args(carbon_file, task_file, "--task-window-ticks", "-1"))


def test_negative_seed_exits(carbon_file, task_file):
    with pytest.raises(SystemExit):
        parse_config(_args(carbon_file, task_file, "--seed", "-1"))


def test_zero_tick_seconds_exits(carbon_file, task_file):
    with pytest.raises(SystemExit):
        parse_config(_args(carbon_file, task_file, "--tick-seconds", "0"))


def test_invalid_waiting_times_format_exits(carbon_file, task_file):
    with pytest.raises(SystemExit):
        parse_config(_args(carbon_file, task_file, "--waiting-times", "abc"))


def test_non_integer_carbon_window_exits(carbon_file, task_file):
    with pytest.raises(SystemExit):
        parse_config(
            _args(carbon_file, task_file, "--carbon-window-hours", "not_a_number")
        )


# ---------------------------------------------------------------------------
# Capacity provisioning arguments
# ---------------------------------------------------------------------------


def test_parse_config_capacity_defaults(carbon_file, task_file):
    cfg = parse_config(_args(carbon_file, task_file))
    assert cfg.reserved_cpu_capacity == 0
    assert cfg.spot_cpu_capacity == 0
    assert cfg.on_demand_cpu_per_instance == 16
    assert cfg.on_demand_min_uptime_ticks == 720  # 1.0 h × 720 ticks/h
    assert cfg.preemption_rate_per_hour == 0.0


def test_parse_config_preemption_rate_per_hour(carbon_file, task_file):
    cfg = parse_config(
        _args(carbon_file, task_file, "--preemption-rate-per-hour", "0.05")
    )
    assert cfg.preemption_rate_per_hour == 0.05


def test_parse_config_negative_preemption_rate_exits(carbon_file, task_file):
    with pytest.raises(SystemExit):
        parse_config(
            _args(carbon_file, task_file, "--preemption-rate-per-hour", "-0.01")
        )


def test_parse_config_reserved_cpu_capacity(carbon_file, task_file):
    cfg = parse_config(_args(carbon_file, task_file, "--reserved-cpu-capacity", "32"))
    assert cfg.reserved_cpu_capacity == 32


def test_parse_config_spot_cpu_capacity(carbon_file, task_file):
    cfg = parse_config(_args(carbon_file, task_file, "--spot-cpu-capacity", "8"))
    assert cfg.spot_cpu_capacity == 8


def test_parse_config_on_demand_cpu_per_instance(carbon_file, task_file):
    cfg = parse_config(
        _args(carbon_file, task_file, "--on-demand-cpu-per-instance", "32")
    )
    assert cfg.on_demand_cpu_per_instance == 32


def test_parse_config_on_demand_min_uptime_half_hour(carbon_file, task_file):
    cfg = parse_config(
        _args(carbon_file, task_file, "--on-demand-min-uptime-hours", "0.5")
    )
    assert cfg.on_demand_min_uptime_ticks == 360  # 0.5 × 720


def test_parse_config_on_demand_min_uptime_one_hour(carbon_file, task_file):
    cfg = parse_config(
        _args(carbon_file, task_file, "--on-demand-min-uptime-hours", "1.0")
    )
    assert cfg.on_demand_min_uptime_ticks == 720  # 1.0 × 720


def test_parse_config_negative_reserved_cpu_exits(carbon_file, task_file):
    with pytest.raises(SystemExit):
        parse_config(_args(carbon_file, task_file, "--reserved-cpu-capacity", "-1"))


def test_parse_config_negative_spot_cpu_exits(carbon_file, task_file):
    with pytest.raises(SystemExit):
        parse_config(_args(carbon_file, task_file, "--spot-cpu-capacity", "-1"))


def test_parse_config_negative_on_demand_cpu_exits(carbon_file, task_file):
    with pytest.raises(SystemExit):
        parse_config(
            _args(carbon_file, task_file, "--on-demand-cpu-per-instance", "-1")
        )


def test_parse_config_negative_uptime_hours_exits(carbon_file, task_file):
    with pytest.raises(SystemExit):
        parse_config(
            _args(carbon_file, task_file, "--on-demand-min-uptime-hours", "-1.0")
        )
