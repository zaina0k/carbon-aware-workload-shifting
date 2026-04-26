"""Tests for src/experiment.py — YAML parsing and validation."""

from datetime import datetime
from pathlib import Path

import pytest
import yaml

from src.experiment import _enumerate_runs, load_experiment_yaml, main, run_experiment
from src.models import (
    CarbonWindow,
    ExperimentConfig,
    ExperimentResults,
    InstanceMix,
    TaskWindow,
    TICKS_PER_HOUR,
)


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
    data["task_traces"] = [
        {"path": str(task_csv), "start_tick": 100, "window_ticks": 500}
    ]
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


# ---------------------------------------------------------------------------
# _enumerate_runs — Cartesian product enumeration
# ---------------------------------------------------------------------------


@pytest.fixture()
def enumerate_cfg(tmp_path: Path) -> ExperimentConfig:
    """ExperimentConfig with 3 policies × 2 tasks × 2 windows × 1 waiting = 12 runs."""
    carbon_csv = tmp_path / "carbon.csv"
    carbon_csv.write_text("h\n1\n")
    task_a = tmp_path / "alpha.csv"
    task_a.write_text("id\n1\n")
    task_b = tmp_path / "beta.csv"
    task_b.write_text("id\n1\n")
    return ExperimentConfig(
        name="test",
        description="",
        random_seed=7,
        carbon_trace_path=carbon_csv,
        carbon_windows=(
            CarbonWindow(start_hour=0, window_hours=168),
            CarbonWindow(start_hour=24, window_hours=48),
        ),
        task_traces=(
            TaskWindow(path=task_a, start_tick=0, window_ticks=100),
            TaskWindow(path=task_b, start_tick=10, window_ticks=200),
        ),
        policies=("baseline", "lowest", "window"),
        waiting_times=("6x24",),
        output_dir=tmp_path / "out",
        generate_charts=True,
    )


def test_enumerate_runs_count(enumerate_cfg):
    runs = _enumerate_runs(enumerate_cfg)
    assert len(runs) == 12  # 3 policies × 2 tasks × 2 windows × 1 waiting


def test_enumerate_runs_outer_ordering_by_policy(enumerate_cfg):
    runs = _enumerate_runs(enumerate_cfg)
    policies = [r.policy_name for r in runs]
    # First 4 = baseline, next 4 = lowest, last 4 = window
    assert policies[:4] == ["baseline"] * 4
    assert policies[4:8] == ["lowest"] * 4
    assert policies[8:] == ["window"] * 4


def test_enumerate_runs_second_axis_is_task(enumerate_cfg):
    runs = _enumerate_runs(enumerate_cfg)
    # Within the first policy block (runs[0..3]), task alternates alpha/beta every 2 runs
    task_paths = [r.task_trace_path.name for r in runs[:4]]
    assert task_paths == ["alpha.csv", "alpha.csv", "beta.csv", "beta.csv"]


def test_enumerate_runs_third_axis_is_window(enumerate_cfg):
    runs = _enumerate_runs(enumerate_cfg)
    # Within baseline+alpha block (runs[0..1]), windows rotate
    assert runs[0].carbon_start_hour == 0 and runs[0].carbon_window_hours == 168
    assert runs[1].carbon_start_hour == 24 and runs[1].carbon_window_hours == 48


def test_enumerate_runs_dir_names(enumerate_cfg):
    runs = _enumerate_runs(enumerate_cfg)
    root = enumerate_cfg.output_dir / "runs"
    assert runs[0].output_dir == root / "baseline_alpha_cs0_w168_wt6x24"
    assert runs[1].output_dir == root / "baseline_alpha_cs24_w48_wt6x24"
    assert runs[2].output_dir == root / "baseline_beta_cs0_w168_wt6x24"
    assert runs[4].output_dir == root / "lowest_alpha_cs0_w168_wt6x24"


def test_enumerate_runs_pair_not_product_semantics(enumerate_cfg):
    runs = _enumerate_runs(enumerate_cfg)
    dir_names = {r.output_dir.name for r in runs}
    # Atomic pairs present
    assert any("cs0_w168" in n for n in dir_names)
    assert any("cs24_w48" in n for n in dir_names)
    # Cross-product pairs absent
    assert not any("cs0_w48" in n for n in dir_names)
    assert not any("cs24_w168" in n for n in dir_names)


def test_enumerate_runs_waiting_times_stored_as_ticks(enumerate_cfg):
    runs = _enumerate_runs(enumerate_cfg)
    # "6x24" → (6*TICKS_PER_HOUR, 24*TICKS_PER_HOUR)
    expected = (6 * TICKS_PER_HOUR, 24 * TICKS_PER_HOUR)
    for run in runs:
        assert run.waiting_times == expected


def test_enumerate_runs_defaults_applied(enumerate_cfg):
    runs = _enumerate_runs(enumerate_cfg)
    for run in runs:
        assert run.verbose is False
        assert run.tick_seconds == 5
        assert run.source_resolution_minutes == 5
        assert run.explain_task_id is None


# ---------------------------------------------------------------------------
# instance_mixes + start_weeks axes (Inc 6)
# ---------------------------------------------------------------------------


def _base_cfg(tmp_path: Path, **overrides) -> ExperimentConfig:
    carbon_csv = tmp_path / "carbon.csv"
    carbon_csv.write_text("h\n1\n")
    task_csv = tmp_path / "tasks.csv"
    task_csv.write_text("id\n1\n")
    kwargs = dict(
        name="t",
        description="",
        random_seed=0,
        carbon_trace_path=carbon_csv,
        carbon_windows=(CarbonWindow(start_hour=0, window_hours=168),),
        task_traces=(TaskWindow(path=task_csv, start_tick=0, window_ticks=100),),
        policies=("baseline",),
        waiting_times=("6x24",),
        output_dir=tmp_path / "out",
    )
    kwargs.update(overrides)
    return ExperimentConfig(**kwargs)


def test_load_yaml_instance_mixes_parsed(tmp_path):
    data = _minimal_yaml(tmp_path)
    data["instance_mixes"] = [
        {"name": "reserved-only", "reserved": 1.0, "on_demand": 0.0, "spot": 0.0},
        {"name": "mixed", "reserved": 0.7, "on_demand": 0.2, "spot": 0.1},
    ]
    cfg = load_experiment_yaml(_write_yaml(tmp_path, data))
    assert len(cfg.instance_mixes) == 2
    assert cfg.instance_mixes[0].name == "reserved-only"
    assert cfg.instance_mixes[0].reserved_frac == pytest.approx(1.0)
    assert cfg.instance_mixes[1].name == "mixed"
    assert cfg.instance_mixes[1].spot_frac == pytest.approx(0.1)


def test_load_yaml_instance_mix_invalid_fractions_raises(tmp_path):
    data = _minimal_yaml(tmp_path)
    data["instance_mixes"] = [
        {"name": "bad", "reserved": 0.5, "on_demand": 0.5, "spot": 0.5},
    ]
    with pytest.raises(ValueError, match="sum"):
        load_experiment_yaml(_write_yaml(tmp_path, data))


def test_enumerate_runs_start_weeks_override_carbon_start_hour(tmp_path):
    cfg = _base_cfg(tmp_path, start_weeks=(1, 27))
    runs = _enumerate_runs(cfg)
    assert len(runs) == 2
    assert runs[0].carbon_start_hour == 0  # (1-1) * 168 = 0
    assert runs[1].carbon_start_hour == 4368  # (27-1) * 168 = 4368


def test_enumerate_runs_instance_mix_and_start_weeks_full_product(tmp_path):
    mix_a = InstanceMix(reserved_frac=1.0, on_demand_frac=0.0, spot_frac=0.0, name="r")
    mix_b = InstanceMix(reserved_frac=0.8, on_demand_frac=0.1, spot_frac=0.1, name="m")
    cfg = _base_cfg(
        tmp_path,
        policies=("baseline", "lowest"),
        instance_mixes=(mix_a, mix_b),
        start_weeks=(1, 27),
    )
    runs = _enumerate_runs(cfg)
    # 2 policies × 1 task × 1 window × 1 waiting × 2 mixes × 2 weeks = 8
    assert len(runs) == 8


def test_enumerate_runs_empty_new_axes_count_unchanged(tmp_path):
    """instance_mixes=() and start_weeks=() do not inflate run count."""
    cfg_default = _base_cfg(tmp_path, policies=("baseline", "lowest"))
    cfg_explicit = _base_cfg(
        tmp_path,
        policies=("baseline", "lowest"),
        instance_mixes=(),
        start_weeks=(),
    )
    assert len(_enumerate_runs(cfg_default)) == 2
    assert len(_enumerate_runs(cfg_explicit)) == 2


# ---------------------------------------------------------------------------
# preemption_rates_per_hour axis (Inc 7)
# ---------------------------------------------------------------------------


def test_enumerate_runs_preemption_rates_multiply_count(tmp_path):
    """preemption_rates_per_hour: [0.0, 0.01, 0.05] produces 3 × base count."""
    cfg = _base_cfg(tmp_path, preemption_rates_per_hour=(0.0, 0.01, 0.05))
    runs = _enumerate_runs(cfg)
    # base = 1 policy × 1 task × 1 window × 1 waiting = 1; × 3 rates = 3
    assert len(runs) == 3


def test_enumerate_runs_preemption_rate_propagated_to_sim_config(tmp_path):
    """Each run's preemption_rate_per_hour matches its axis value."""
    rates = (0.0, 0.01, 0.05)
    cfg = _base_cfg(tmp_path, preemption_rates_per_hour=rates)
    runs = _enumerate_runs(cfg)
    assert [r.preemption_rate_per_hour for r in runs] == list(rates)


def test_enumerate_runs_field_mapping(enumerate_cfg):
    runs = _enumerate_runs(enumerate_cfg)
    r = runs[0]  # baseline, alpha, (0, 168), 6x24
    assert r.carbon_trace_path == enumerate_cfg.carbon_trace_path
    assert r.task_trace_path.name == "alpha.csv"
    assert r.carbon_start_hour == 0
    assert r.carbon_window_hours == 168
    assert r.task_start_tick == 0
    assert r.task_window_ticks == 100


def test_enumerate_runs_seed_propagated(enumerate_cfg):
    runs = _enumerate_runs(enumerate_cfg)
    for run in runs:
        assert run.random_seed == enumerate_cfg.random_seed


# ---------------------------------------------------------------------------
# run_experiment — batch driver integration tests
# ---------------------------------------------------------------------------

_CARBON = Path("data/small-GB-5min.csv")
_TASKS = Path("data/small-ricc-input.csv")


@pytest.fixture()
def batch_yaml(tmp_path: Path) -> Path:
    """YAML for 2 policies × 2 waiting_times × 1 task × 1 window = 4 runs."""
    out = tmp_path / "batch_out"
    data = {
        "experiment": {
            "name": "batch_smoke",
            "description": "batch driver integration test",
            "random_seed": 42,
            "output_dir": str(out),
            "generate_charts": False,
        },
        "carbon_trace": str(_CARBON.resolve()),
        "carbon_windows": [{"start_hour": 0, "window_hours": 1}],
        "task_traces": [
            {"path": str(_TASKS.resolve()), "start_tick": 0, "window_ticks": 720}
        ],
        "policies": ["baseline", "lowest"],
        "waiting_times": ["24", "48"],
    }
    p = tmp_path / "batch.yaml"
    p.write_text(yaml.dump(data))
    return p


@pytest.mark.slow
@pytest.mark.integration
def test_run_experiment_returns_experiment_results(batch_yaml):
    result = run_experiment(batch_yaml)
    assert isinstance(result, ExperimentResults)


@pytest.mark.slow
@pytest.mark.integration
def test_run_experiment_run_count(batch_yaml):
    result = run_experiment(batch_yaml)
    assert len(result.runs) == 4  # 2 policies × 2 waiting_times


@pytest.mark.slow
@pytest.mark.integration
def test_run_experiment_creates_summary_csvs(batch_yaml):
    result = run_experiment(batch_yaml)
    for run_config, _, _ in result.runs:
        assert (run_config.output_dir / "summary.csv").exists()


@pytest.mark.slow
@pytest.mark.integration
def test_run_experiment_creates_details_csvs(batch_yaml):
    result = run_experiment(batch_yaml)
    for run_config, _, _ in result.runs:
        assert (run_config.output_dir / "details.csv").exists()


@pytest.mark.slow
@pytest.mark.integration
def test_run_experiment_creates_comparison_csvs(batch_yaml):
    # 1 task × 1 window × 2 waiting_times → 2 slices → 2 comparison.csv files
    result = run_experiment(batch_yaml)
    comp_dir = result.output_dir / "comparisons"
    comparison_files = list(comp_dir.rglob("comparison.csv"))
    assert len(comparison_files) == 2


@pytest.mark.slow
@pytest.mark.integration
def test_run_experiment_comparison_slice_dirs(batch_yaml):
    # Slice dir names should mirror per-run dirs minus policy prefix
    result = run_experiment(batch_yaml)
    comp_dir = result.output_dir / "comparisons"
    slice_dirs = {d.name for d in comp_dir.iterdir() if d.is_dir()}
    assert "small-ricc-input_cs0_w1_wt24" in slice_dirs
    assert "small-ricc-input_cs0_w1_wt48" in slice_dirs


@pytest.mark.slow
@pytest.mark.integration
def test_run_experiment_comparison_carbon_rank_ordered(batch_yaml):
    import csv as csv_module

    result = run_experiment(batch_yaml)
    comp_dir = result.output_dir / "comparisons"
    for csv_path in comp_dir.rglob("comparison.csv"):
        with open(csv_path) as f:
            rows = list(csv_module.DictReader(f))
        ranks = [int(r["carbon_rank"]) for r in rows]
        assert ranks == sorted(ranks), f"carbon_rank not ascending in {csv_path}"


# ---------------------------------------------------------------------------
# _write_metadata / metadata.yaml sidecar
# ---------------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.integration
def test_run_experiment_metadata_yaml_exists(batch_yaml):
    result = run_experiment(batch_yaml)
    assert (result.output_dir / "metadata.yaml").exists()


@pytest.mark.slow
@pytest.mark.integration
def test_run_experiment_metadata_required_keys(batch_yaml):
    result = run_experiment(batch_yaml)
    meta = yaml.safe_load((result.output_dir / "metadata.yaml").read_text())
    for key in (
        "python_version",
        "packages",
        "carbon_trace_sha256",
        "experiment_config",
        "started_at",
        "ended_at",
        "duration_seconds",
        "run_count",
    ):
        assert key in meta, f"missing key: {key}"


@pytest.mark.slow
@pytest.mark.integration
def test_run_experiment_metadata_sha256_matches(batch_yaml):
    import hashlib

    result = run_experiment(batch_yaml)
    meta = yaml.safe_load((result.output_dir / "metadata.yaml").read_text())
    carbon_path = Path(meta["experiment_config"]["carbon_trace_path"])
    h = hashlib.sha256()
    with open(carbon_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    assert meta["carbon_trace_sha256"] == h.hexdigest()


@pytest.mark.slow
@pytest.mark.integration
def test_run_experiment_metadata_timestamps_parse(batch_yaml):
    result = run_experiment(batch_yaml)
    meta = yaml.safe_load((result.output_dir / "metadata.yaml").read_text())
    start = datetime.fromisoformat(meta["started_at"])
    end = datetime.fromisoformat(meta["ended_at"])
    assert end >= start
    assert meta["duration_seconds"] >= 0.0


@pytest.mark.slow
@pytest.mark.integration
def test_run_experiment_metadata_package_versions(batch_yaml):
    from importlib.metadata import version as pkg_version

    result = run_experiment(batch_yaml)
    meta = yaml.safe_load((result.output_dir / "metadata.yaml").read_text())
    packages = meta["packages"]
    assert packages["numpy"] == pkg_version("numpy")
    assert packages["pandas"] == pkg_version("pandas")
    assert packages["matplotlib"] == pkg_version("matplotlib")
    assert packages["pyyaml"] == pkg_version("PyYAML")


@pytest.mark.slow
@pytest.mark.integration
def test_run_experiment_metadata_task_sha256(batch_yaml):
    import hashlib

    result = run_experiment(batch_yaml)
    meta = yaml.safe_load((result.output_dir / "metadata.yaml").read_text())
    for trace_meta in meta["experiment_config"]["task_traces"]:
        h = hashlib.sha256()
        with open(trace_meta["path"], "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        assert trace_meta["sha256"] == h.hexdigest()


# ---------------------------------------------------------------------------
# _emit_slice_charts — per-slice chart generation
# ---------------------------------------------------------------------------


@pytest.fixture()
def batch_yaml_charts(tmp_path: Path) -> Path:
    """Same as batch_yaml but with generate_charts=True."""
    out = tmp_path / "batch_charts_out"
    data = {
        "experiment": {
            "name": "batch_charts_smoke",
            "description": "chart generation integration test",
            "random_seed": 42,
            "output_dir": str(out),
            "generate_charts": True,
        },
        "carbon_trace": str(_CARBON.resolve()),
        "carbon_windows": [{"start_hour": 0, "window_hours": 1}],
        "task_traces": [
            {"path": str(_TASKS.resolve()), "start_tick": 0, "window_ticks": 720}
        ],
        "policies": ["baseline", "lowest"],
        "waiting_times": ["24", "48"],
    }
    p = tmp_path / "batch_charts.yaml"
    p.write_text(yaml.dump(data))
    return p


@pytest.mark.slow
@pytest.mark.integration
def test_run_experiment_emits_charts_when_enabled(batch_yaml_charts):
    result = run_experiment(batch_yaml_charts)
    charts_dir = result.output_dir / "charts"
    pngs = list(charts_dir.rglob("*.png"))
    # 2 slices × 2 charts each = 4 PNGs
    assert len(pngs) == 4


@pytest.mark.slow
@pytest.mark.integration
def test_run_experiment_chart_filenames(batch_yaml_charts):
    result = run_experiment(batch_yaml_charts)
    charts_dir = result.output_dir / "charts"
    for slice_dir in charts_dir.iterdir():
        assert (slice_dir / "policy_comparison.png").exists()
        assert (slice_dir / "carbon_vs_delay.png").exists()


@pytest.mark.slow
@pytest.mark.integration
def test_run_experiment_no_charts_when_disabled(batch_yaml):
    result = run_experiment(batch_yaml)
    assert not (result.output_dir / "charts").exists()


# ---------------------------------------------------------------------------
# main() — CLI entry point
# ---------------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.integration
def test_main_argparse_config_path(batch_yaml):
    # Verify main is callable and argparse resolves config_path to a Path.
    main([str(batch_yaml)])  # should not raise


@pytest.mark.slow
@pytest.mark.integration
def test_main_creates_summary_csvs(batch_yaml):
    import yaml as _yaml

    meta = _yaml.safe_load(batch_yaml.read_text())
    out_dir = Path(meta["experiment"]["output_dir"])
    main([str(batch_yaml)])
    # 4 runs → 4 summary.csv files under runs/
    csvs = list((out_dir / "runs").rglob("summary.csv"))
    assert len(csvs) == 4


@pytest.mark.slow
@pytest.mark.integration
def test_main_skip_charts_suppresses_output(batch_yaml_charts):
    import yaml as _yaml

    meta = _yaml.safe_load(batch_yaml_charts.read_text())
    out_dir = Path(meta["experiment"]["output_dir"])
    main([str(batch_yaml_charts), "--skip-charts"])
    assert not (out_dir / "charts").exists()


@pytest.mark.slow
@pytest.mark.integration
def test_main_skip_charts_default_allows_charts(batch_yaml_charts):
    import yaml as _yaml

    meta = _yaml.safe_load(batch_yaml_charts.read_text())
    out_dir = Path(meta["experiment"]["output_dir"])
    main([str(batch_yaml_charts)])
    assert (out_dir / "charts").exists()


# ---------------------------------------------------------------------------
# CP12 matrix YAML — sweep enumeration
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Capacity sweep axes (Increment 10)
# ---------------------------------------------------------------------------


def test_enumerate_runs_reserved_cpu_doubles_count(tmp_path):
    """reserved_cpu_capacities: [0, 32] doubles run count vs no capacity axis."""
    cfg_no_cap = _base_cfg(tmp_path)
    cfg_with_cap = _base_cfg(tmp_path, reserved_cpu_capacities=(0, 32))
    assert len(_enumerate_runs(cfg_with_cap)) == 2 * len(_enumerate_runs(cfg_no_cap))


def test_enumerate_runs_empty_capacity_axes_count_unchanged(tmp_path):
    """All three capacity axes as empty tuples do not inflate run count."""
    cfg_default = _base_cfg(tmp_path)
    cfg_explicit = _base_cfg(
        tmp_path,
        reserved_cpu_capacities=(),
        spot_cpu_capacities=(),
        on_demand_min_uptime_hours=(),
    )
    assert len(_enumerate_runs(cfg_default)) == len(_enumerate_runs(cfg_explicit))


def test_enumerate_runs_reserved_cpu_wired_to_sim_config(tmp_path):
    cfg = _base_cfg(tmp_path, reserved_cpu_capacities=(0, 32))
    runs = _enumerate_runs(cfg)
    assert runs[0].reserved_cpu_capacity == 0
    assert runs[1].reserved_cpu_capacity == 32


def test_enumerate_runs_spot_cpu_wired_to_sim_config(tmp_path):
    cfg = _base_cfg(tmp_path, spot_cpu_capacities=(0, 8))
    runs = _enumerate_runs(cfg)
    assert runs[0].spot_cpu_capacity == 0
    assert runs[1].spot_cpu_capacity == 8


def test_enumerate_runs_uptime_hours_converted_to_ticks(tmp_path):
    cfg = _base_cfg(
        tmp_path,
        reserved_cpu_capacities=(32,),
        on_demand_min_uptime_hours=(0.5, 1.0),
    )
    runs = _enumerate_runs(cfg)
    assert runs[0].on_demand_min_uptime_ticks == 360  # 0.5 h × 720
    assert runs[1].on_demand_min_uptime_ticks == 720  # 1.0 h × 720


def test_enumerate_runs_rc_dir_suffix(tmp_path):
    """_rc{n} suffix in dir name when reserved_cpu_capacity > 0; absent when 0."""
    cfg = _base_cfg(tmp_path, reserved_cpu_capacities=(0, 32))
    runs = _enumerate_runs(cfg)
    assert "_rc32" in runs[1].output_dir.name
    assert "_rc" not in runs[0].output_dir.name


def test_enumerate_runs_sc_dir_suffix(tmp_path):
    """_sc{n} suffix in dir name when spot_cpu_capacity > 0; absent when 0."""
    cfg = _base_cfg(tmp_path, spot_cpu_capacities=(0, 8))
    runs = _enumerate_runs(cfg)
    assert "_sc8" in runs[1].output_dir.name
    assert "_sc" not in runs[0].output_dir.name


def test_load_yaml_reserved_cpu_capacities_parsed(tmp_path):
    data = _minimal_yaml(tmp_path)
    data["reserved_cpu_capacities"] = [0, 32]
    cfg = load_experiment_yaml(_write_yaml(tmp_path, data))
    assert cfg.reserved_cpu_capacities == (0, 32)


def test_load_yaml_spot_cpu_capacities_parsed(tmp_path):
    data = _minimal_yaml(tmp_path)
    data["spot_cpu_capacities"] = [8, 16]
    cfg = load_experiment_yaml(_write_yaml(tmp_path, data))
    assert cfg.spot_cpu_capacities == (8, 16)


def test_load_yaml_on_demand_min_uptime_hours_parsed(tmp_path):
    data = _minimal_yaml(tmp_path)
    data["on_demand_min_uptime_hours"] = [0.5, 1.0, 2.0]
    cfg = load_experiment_yaml(_write_yaml(tmp_path, data))
    assert cfg.on_demand_min_uptime_hours == pytest.approx((0.5, 1.0, 2.0))


def test_load_yaml_capacity_axes_absent_produce_empty_tuples(tmp_path):
    """YAMLs without capacity axes parse to empty tuples (backward-compatible)."""
    data = _minimal_yaml(tmp_path)
    cfg = load_experiment_yaml(_write_yaml(tmp_path, data))
    assert cfg.reserved_cpu_capacities == ()
    assert cfg.spot_cpu_capacities == ()
    assert cfg.on_demand_min_uptime_hours == ()


@pytest.mark.slow
@pytest.mark.integration
def test_cp12_matrix_yaml_enumerates_60_runs():
    """cp12-matrix.yaml must expand to exactly 60 runs: 4 × 3 × 5 × 1."""
    yaml_path = Path("experiments/cp12-matrix/cp12-matrix.yaml")
    cfg = load_experiment_yaml(yaml_path)
    runs = _enumerate_runs(cfg)
    assert len(runs) == 60, (
        f"Expected 60 runs (4 policies × 3 profiles × 5 windows × 1 waiting), "
        f"got {len(runs)}"
    )
