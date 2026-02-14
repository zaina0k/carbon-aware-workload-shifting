"""Tests for src/carbon_data.py — loading, validation, and tick expansion."""

import textwrap
from pathlib import Path

import numpy as np
import pytest

from src.carbon_data import _expand_to_ticks, _load_raw_carbon, load_carbon_trace
from src.models import TICKS_PER_HOUR, SimulationConfig

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_VALID_CSV = textwrap.dedent("""\
    Datetime (UTC),Country,Zone name,Zone id,carbon_intensity_avg,extra_col
    2024-01-01T00:00:00,GB,Great Britain,GB,61.44,ignored
    2024-01-01T01:00:00,GB,Great Britain,GB,80.00,ignored
    2024-01-01T02:00:00,GB,Great Britain,GB,40.00,ignored
""")

_EXPECTED_HOURLY_KG = np.array([61.44, 80.00, 40.00]) / 1000.0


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
        carbon_start_index=0,
        carbon_window_hours=720,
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
    np.testing.assert_array_equal(result, np.array([61.44, 80.00, 40.00]))


def test_load_raw_carbon_missing_column_raises(tmp_path: Path) -> None:
    csv = "Datetime (UTC),wrong_col\n2024-01-01T00:00:00,50.0\n"
    path = _write_csv(tmp_path, csv)
    with pytest.raises(ValueError, match="carbon_intensity_avg"):
        _load_raw_carbon(path)


def test_load_raw_carbon_missing_column_error_names_file(tmp_path: Path) -> None:
    csv = "Datetime (UTC),wrong_col\n2024-01-01T00:00:00,50.0\n"
    path = _write_csv(tmp_path, csv)
    with pytest.raises(ValueError, match=str(path)):
        _load_raw_carbon(path)


def test_load_raw_carbon_nonnumeric_raises(tmp_path: Path) -> None:
    csv = "carbon_intensity_avg\n61.44\nnot_a_number\n40.00\n"
    path = _write_csv(tmp_path, csv)
    with pytest.raises(ValueError, match="non-numeric"):
        _load_raw_carbon(path)


def test_load_raw_carbon_negative_raises(tmp_path: Path) -> None:
    csv = "carbon_intensity_avg\n61.44\n-5.0\n40.00\n"
    path = _write_csv(tmp_path, csv)
    with pytest.raises(ValueError, match="negative"):
        _load_raw_carbon(path)


def test_load_raw_carbon_file_not_found_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="could not read"):
        _load_raw_carbon(tmp_path / "nonexistent.csv")


def test_load_raw_carbon_zero_intensity_allowed(tmp_path: Path) -> None:
    """Zero is a valid carbon intensity (fully renewable period)."""
    csv = "carbon_intensity_avg\n0.0\n61.44\n"
    path = _write_csv(tmp_path, csv)
    result = _load_raw_carbon(path)
    assert result[0] == 0.0


# ---------------------------------------------------------------------------
# _expand_to_ticks — unit tests
# ---------------------------------------------------------------------------


def test_expand_to_ticks_output_length() -> None:
    hourly = np.array([1.0, 2.0, 3.0])
    result = _expand_to_ticks(hourly)
    assert len(result) == 3 * TICKS_PER_HOUR


def test_expand_to_ticks_integral_preserved() -> None:
    """Sum of ticks for each hour must equal the original hourly value."""
    hourly = np.array([60.0, 120.0])
    result = _expand_to_ticks(hourly)
    np.testing.assert_allclose(result[:TICKS_PER_HOUR].sum(), 60.0)
    np.testing.assert_allclose(result[TICKS_PER_HOUR:].sum(), 120.0)


def test_expand_to_ticks_uniform_within_hour() -> None:
    """All ticks within a single hour must have identical values."""
    hourly = np.array([72.0])
    result = _expand_to_ticks(hourly)
    assert np.all(result == result[0])


def test_expand_to_ticks_zero_hour() -> None:
    hourly = np.array([0.0, 50.0])
    result = _expand_to_ticks(hourly)
    assert np.all(result[:TICKS_PER_HOUR] == 0.0)


# ---------------------------------------------------------------------------
# load_carbon_trace — integration with tmp CSV
# ---------------------------------------------------------------------------


def test_load_carbon_trace_hourly_shape(tmp_path: Path) -> None:
    path = _write_csv(tmp_path, _VALID_CSV)
    trace = load_carbon_trace(_make_config(path))
    assert trace.hourly_intensities.shape == (3,)


def test_load_carbon_trace_tick_shape(tmp_path: Path) -> None:
    path = _write_csv(tmp_path, _VALID_CSV)
    trace = load_carbon_trace(_make_config(path))
    assert trace.tick_intensities.shape == (3 * TICKS_PER_HOUR,)


def test_load_carbon_trace_unit_conversion(tmp_path: Path) -> None:
    path = _write_csv(tmp_path, _VALID_CSV)
    trace = load_carbon_trace(_make_config(path))
    np.testing.assert_allclose(trace.hourly_intensities, _EXPECTED_HOURLY_KG)


def test_load_carbon_trace_tick_integral_preserved(tmp_path: Path) -> None:
    path = _write_csv(tmp_path, _VALID_CSV)
    trace = load_carbon_trace(_make_config(path))
    for i, expected in enumerate(_EXPECTED_HOURLY_KG):
        tick_sum = trace.tick_intensities[i * TICKS_PER_HOUR : (i + 1) * TICKS_PER_HOUR].sum()
        np.testing.assert_allclose(tick_sum, expected, rtol=1e-10)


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
    """Load the 1-row small fixture and verify shapes."""
    path = Path("data/small-GB-hourly-2024.csv")
    trace = load_carbon_trace(_make_config(path))
    assert trace.hourly_intensities.shape == (1,)
    assert trace.tick_intensities.shape == (TICKS_PER_HOUR,)


def test_load_carbon_trace_small_fixture_value() -> None:
    """small-GB-hourly-2024.csv row 0 is 61.44 gCO2/kWh → 0.06144 kgCO2/kWh."""
    path = Path("data/small-GB-hourly-2024.csv")
    trace = load_carbon_trace(_make_config(path))
    np.testing.assert_allclose(trace.hourly_intensities[0], 61.44 / 1000.0)
