"""Tests for src/carbon_data.py — 5-minute loading, validation, and tick expansion."""

import textwrap
from pathlib import Path

import numpy as np
import pytest

from src.carbon_data import (
    CARBON_COLUMN,
    TICKS_PER_5MIN,
    _expand_to_ticks,
    _load_raw_carbon,
    load_carbon_trace,
)
from src.models import TICKS_PER_HOUR, SimulationConfig

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_VALID_CSV = textwrap.dedent(f"""\
    Datetime (UTC),Country,Zone id,{CARBON_COLUMN},extra_col
    2025-01-01T00:00:00,GB,GB,45.04,ignored
    2025-01-01T00:05:00,GB,GB,60.00,ignored
    2025-01-01T00:10:00,GB,GB,30.00,ignored
    2025-01-01T00:15:00,GB,GB,90.00,ignored
""")

_EXPECTED_SAMPLE_KG = np.array([45.04, 60.00, 30.00, 90.00]) / 1000.0


def _write_csv(tmp_path: Path, content: str, name: str = "test_carbon.csv") -> Path:
    """Write content to a named file inside tmp_path and return the path."""
    p = tmp_path / name
    p.write_text(content)
    return p


def _make_config(carbon_path: Path, task_path: Path | None = None) -> SimulationConfig:
    """Build a minimal SimulationConfig pointing at the given carbon CSV."""
    return SimulationConfig(
        carbon_trace_path=carbon_path,
        task_trace_path=task_path or Path("data/feed-input.csv"),
        carbon_start_hour=0,
        carbon_window_hours=0,
        waiting_times=(4320,),
        policy_name="baseline",
        reserved_instances=1,
        allow_spot=False,
        output_dir=Path("experiments/out"),
        verbose=False,
        random_seed=42,
        tick_seconds=5,
    )


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------


def test_ticks_per_5min_derivation():
    """60 ticks per 5-minute sample = 300 s / 5 s per tick."""
    assert TICKS_PER_5MIN == 60
    assert TICKS_PER_5MIN * 12 == TICKS_PER_HOUR


# ---------------------------------------------------------------------------
# _load_raw_carbon — unit tests
# ---------------------------------------------------------------------------


def test_load_raw_carbon_returns_float64_array(tmp_path: Path) -> None:
    path = _write_csv(tmp_path, _VALID_CSV)
    result = _load_raw_carbon(path)
    assert isinstance(result, np.ndarray)
    assert result.dtype == np.float64


def test_load_raw_carbon_values_match_csv(tmp_path: Path) -> None:
    path = _write_csv(tmp_path, _VALID_CSV)
    result = _load_raw_carbon(path)
    np.testing.assert_array_equal(result, np.array([45.04, 60.00, 30.00, 90.00]))


def test_load_raw_carbon_missing_column_raises(tmp_path: Path) -> None:
    csv = "Datetime (UTC),wrong_col\n2025-01-01T00:00:00,50.0\n"
    path = _write_csv(tmp_path, csv)
    with pytest.raises(ValueError, match="Carbon intensity"):
        _load_raw_carbon(path)


def test_load_raw_carbon_missing_column_error_names_file(tmp_path: Path) -> None:
    csv = "Datetime (UTC),wrong_col\n2025-01-01T00:00:00,50.0\n"
    path = _write_csv(tmp_path, csv)
    with pytest.raises(ValueError, match=str(path)):
        _load_raw_carbon(path)


def test_load_raw_carbon_nonnumeric_raises(tmp_path: Path) -> None:
    csv = f"{CARBON_COLUMN}\n45.04\nnot_a_number\n30.00\n"
    path = _write_csv(tmp_path, csv)
    with pytest.raises(ValueError, match="non-numeric"):
        _load_raw_carbon(path)


def test_load_raw_carbon_negative_raises(tmp_path: Path) -> None:
    csv = f"{CARBON_COLUMN}\n45.04\n-5.0\n30.00\n"
    path = _write_csv(tmp_path, csv)
    with pytest.raises(ValueError, match="negative"):
        _load_raw_carbon(path)


def test_load_raw_carbon_file_not_found_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="could not read"):
        _load_raw_carbon(tmp_path / "nonexistent.csv")


def test_load_raw_carbon_zero_intensity_allowed(tmp_path: Path) -> None:
    """Zero is a valid carbon intensity (fully renewable period)."""
    csv = f"{CARBON_COLUMN}\n0.0\n45.04\n"
    path = _write_csv(tmp_path, csv)
    result = _load_raw_carbon(path)
    assert result[0] == 0.0


# ---------------------------------------------------------------------------
# _expand_to_ticks — unit tests
# ---------------------------------------------------------------------------


def test_expand_to_ticks_output_length() -> None:
    source = np.array([1.0, 2.0, 3.0])
    result = _expand_to_ticks(source)
    assert len(result) == 3 * TICKS_PER_5MIN


def test_expand_to_ticks_integral_preserved_per_hour() -> None:
    """Sum over 720 ticks (1 hour = 12 blocks) at sustained intensity equals
    the intensity itself — i.e. 1 CPU-hour at that intensity in kgCO2."""
    # 12 consecutive 5-minute samples all at 0.4 kgCO2/kWh; sum over one
    # hour of ticks must equal 0.4, matching the hourly loader's semantic.
    source = np.full(12, 0.4)
    result = _expand_to_ticks(source)
    np.testing.assert_allclose(result[:TICKS_PER_HOUR].sum(), 0.4)


def test_expand_to_ticks_per_block_sum_is_source_over_twelve() -> None:
    """Sum over a single 5-minute block = source value / 12 (five minutes
    of a 1 CPU-hour-per-kWh integration)."""
    source = np.array([0.6])
    result = _expand_to_ticks(source)
    np.testing.assert_allclose(result.sum(), 0.6 / 12.0)


def test_expand_to_ticks_uniform_within_block() -> None:
    """All ticks within a single 5-minute block must have identical values."""
    source = np.array([72.0])
    result = _expand_to_ticks(source)
    assert np.all(result == result[0])


def test_expand_to_ticks_zero_block() -> None:
    source = np.array([0.0, 50.0])
    result = _expand_to_ticks(source)
    assert np.all(result[:TICKS_PER_5MIN] == 0.0)


# ---------------------------------------------------------------------------
# load_carbon_trace — integration with tmp CSV
# ---------------------------------------------------------------------------


def test_load_carbon_trace_source_shape(tmp_path: Path) -> None:
    path = _write_csv(tmp_path, _VALID_CSV)
    trace = load_carbon_trace(_make_config(path))
    assert trace.source_intensities.shape == (4,)


def test_load_carbon_trace_tick_shape(tmp_path: Path) -> None:
    path = _write_csv(tmp_path, _VALID_CSV)
    trace = load_carbon_trace(_make_config(path))
    assert trace.tick_intensities.shape == (4 * TICKS_PER_5MIN,)


def test_load_carbon_trace_unit_conversion(tmp_path: Path) -> None:
    path = _write_csv(tmp_path, _VALID_CSV)
    trace = load_carbon_trace(_make_config(path))
    np.testing.assert_allclose(trace.source_intensities, _EXPECTED_SAMPLE_KG)


def test_load_carbon_trace_tick_integral_preserved_per_5min_block(tmp_path: Path) -> None:
    """Sum over a 5-min block = sample value / 12 (5 min of 1 CPU-hour-per-kWh)."""
    path = _write_csv(tmp_path, _VALID_CSV)
    trace = load_carbon_trace(_make_config(path))
    for i, expected in enumerate(_EXPECTED_SAMPLE_KG):
        tick_sum = trace.tick_intensities[i * TICKS_PER_5MIN : (i + 1) * TICKS_PER_5MIN].sum()
        np.testing.assert_allclose(tick_sum, expected / 12.0, rtol=1e-10)


def test_load_carbon_trace_total_integral_matches_source_average(tmp_path: Path) -> None:
    """Sum over all ticks = sum of per-sample kg values / 12.

    Four 5-min samples span 20 min = 1/3 hour. At 1 CPU for 1 CPU-hour-per-kWh,
    total carbon over that span equals the mean intensity × 1/3 hour =
    sum(samples) / 4 × 1/3 = sum(samples) / 12.
    """
    path = _write_csv(tmp_path, _VALID_CSV)
    trace = load_carbon_trace(_make_config(path))
    np.testing.assert_allclose(
        trace.tick_intensities.sum(),
        _EXPECTED_SAMPLE_KG.sum() / 12.0,
        rtol=1e-10,
    )


def test_load_carbon_trace_name_from_stem(tmp_path: Path) -> None:
    path = _write_csv(tmp_path, _VALID_CSV, name="my-trace.csv")
    trace = load_carbon_trace(_make_config(path))
    assert trace.name == "my-trace"


def test_load_carbon_trace_start_index_zero(tmp_path: Path) -> None:
    path = _write_csv(tmp_path, _VALID_CSV)
    trace = load_carbon_trace(_make_config(path))
    assert trace.start_index == 0


def test_load_carbon_trace_ticks_per_hour_constant(tmp_path: Path) -> None:
    path = _write_csv(tmp_path, _VALID_CSV)
    trace = load_carbon_trace(_make_config(path))
    assert trace.ticks_per_hour == TICKS_PER_HOUR


# ---------------------------------------------------------------------------
# load_carbon_trace — real small fixture
# ---------------------------------------------------------------------------


def test_load_carbon_trace_small_fixture_shape() -> None:
    """Small 5-min fixture covers one hour = 12 source samples."""
    path = Path("data/small-GB-5min.csv")
    trace = load_carbon_trace(_make_config(path))
    assert trace.source_intensities.shape == (12,)
    assert trace.tick_intensities.shape == (12 * TICKS_PER_5MIN,)


def test_load_carbon_trace_small_fixture_first_value() -> None:
    """small-GB-5min.csv row 0 is 45.04 gCO2eq/kWh → 0.04504 kgCO2/kWh."""
    path = Path("data/small-GB-5min.csv")
    trace = load_carbon_trace(_make_config(path))
    np.testing.assert_allclose(trace.source_intensities[0], 45.04 / 1000.0)


# ---------------------------------------------------------------------------
# load_carbon_trace — windowing
# ---------------------------------------------------------------------------


def test_load_carbon_trace_window_slices_samples(tmp_path: Path) -> None:
    """carbon_window_hours=0 (two 5-min samples) returns 2-sample source array."""
    # Write 4 samples (20 minutes); request a 0-hour window from row 0 ≡ all 4.
    # For an explicit window, use carbon_window_hours matching whole hours —
    # the _VALID_CSV has 4 samples which is < 1 hour, so we write a 24-sample CSV.
    csv_content = "Datetime (UTC),Country,Zone id," + CARBON_COLUMN + "\n"
    for i in range(24):
        csv_content += f"2025-01-01T{i*5:02d}:00:00,GB,GB,{float(10 + i)}\n"
    path = _write_csv(tmp_path, csv_content, "24sample.csv")
    # Request 1-hour window (12 samples at 5-min resolution).
    config = SimulationConfig(
        carbon_trace_path=path,
        task_trace_path=Path("data/feed-input.csv"),
        carbon_start_hour=0,
        carbon_window_hours=1,
        waiting_times=(720,),
        policy_name="baseline",
        reserved_instances=0,
        allow_spot=False,
        output_dir=Path("."),
        verbose=False,
        random_seed=0,
        tick_seconds=5,
    )
    trace = load_carbon_trace(config)
    assert trace.source_intensities.shape == (12,)
    assert trace.tick_intensities.shape == (12 * TICKS_PER_5MIN,)


def test_load_carbon_trace_window_start_hour_offsets_correctly(tmp_path: Path) -> None:
    """carbon_start_hour=1 skips the first 12 samples and start_index is set."""
    csv_content = "Datetime (UTC),Country,Zone id," + CARBON_COLUMN + "\n"
    for i in range(24):
        csv_content += f"2025-01-01T{i*5:02d}:00:00,GB,GB,{float(i + 1)}\n"
    path = _write_csv(tmp_path, csv_content, "24sample.csv")
    config = SimulationConfig(
        carbon_trace_path=path,
        task_trace_path=Path("data/feed-input.csv"),
        carbon_start_hour=1,
        carbon_window_hours=1,
        waiting_times=(720,),
        policy_name="baseline",
        reserved_instances=0,
        allow_spot=False,
        output_dir=Path("."),
        verbose=False,
        random_seed=0,
        tick_seconds=5,
    )
    trace = load_carbon_trace(config)
    # Samples 12–23 (values 13–24 gCO2/kWh → 0.013–0.024 kgCO2/kWh).
    assert trace.start_index == 12
    assert trace.source_intensities.shape == (12,)
    np.testing.assert_allclose(trace.source_intensities[0], 13.0 / 1000.0)


def test_load_carbon_trace_zero_window_loads_all(tmp_path: Path) -> None:
    """carbon_window_hours=0 (default) loads the entire file from start."""
    path = _write_csv(tmp_path, _VALID_CSV)
    trace = load_carbon_trace(_make_config(path))
    assert trace.source_intensities.shape == (4,)


def test_load_carbon_trace_beyond_end_raises(tmp_path: Path) -> None:
    """carbon_start_hour beyond file length raises ValueError."""
    path = _write_csv(tmp_path, _VALID_CSV)
    config = SimulationConfig(
        carbon_trace_path=path,
        task_trace_path=Path("data/feed-input.csv"),
        carbon_start_hour=100,
        carbon_window_hours=0,
        waiting_times=(720,),
        policy_name="baseline",
        reserved_instances=0,
        allow_spot=False,
        output_dir=Path("."),
        verbose=False,
        random_seed=0,
        tick_seconds=5,
    )
    with pytest.raises(ValueError, match="carbon_start_hour"):
        load_carbon_trace(config)
