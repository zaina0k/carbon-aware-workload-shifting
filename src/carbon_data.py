"""Carbon trace loading and processing.

Loads carbon-intensity CSV data, validates schema (required columns,
numeric types, non-negative values), slices the requested time window,
and expands hourly values to per-tick resolution. Provides efficient
subtrace access for policy evaluation.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.models import TICKS_PER_HOUR, CarbonTrace, SimulationConfig


def load_carbon_trace(config: SimulationConfig) -> CarbonTrace:
    """Load, validate, and expand a carbon intensity CSV into a CarbonTrace.

    Reads the National Grid ESO hourly CSV, validates that the required
    column exists and contains non-negative numeric values, converts units
    from gCO2eq/kWh to kgCO2/kWh, and expands to per-tick resolution.

    Args:
        config: Simulation configuration supplying the path to the CSV.

    Returns:
        A CarbonTrace with hourly_intensities in kgCO2/kWh and
        tick_intensities expanded to TICKS_PER_HOUR ticks per hour.

    Raises:
        ValueError: If the file cannot be read, the required column is
            missing, values are non-numeric, or any value is negative.
    """
    raw_gco2 = _load_raw_carbon(config.carbon_trace_path)
    hourly_kg = raw_gco2 / 1000.0
    tick_intensities = _expand_to_ticks(hourly_kg)
    return CarbonTrace(
        name=config.carbon_trace_path.stem,
        hourly_intensities=hourly_kg,
        tick_intensities=tick_intensities,
        start_index=0,
        ticks_per_hour=TICKS_PER_HOUR,
    )


def _load_raw_carbon(path: Path) -> np.ndarray:
    """Read and validate a carbon intensity CSV, returning raw hourly values.

    Validates that the required column exists, contains only numeric values,
    and has no negative entries. Returns values in the original gCO2eq/kWh
    units; unit conversion is the caller's responsibility.

    Args:
        path: Path to the carbon intensity CSV file.

    Returns:
        1-D NumPy float64 array of hourly carbon intensities in gCO2eq/kWh.

    Raises:
        ValueError: If the file cannot be read, the column is missing,
            values are non-numeric, or any value is negative.
    """
    try:
        df = pd.read_csv(path)
    except Exception as exc:
        raise ValueError(
            f"carbon_data: could not read '{path}': {exc}"
        ) from exc

    column = "carbon_intensity_avg"
    if column not in df.columns:
        raise ValueError(
            f"carbon_data: required column '{column}' not found in '{path}'. "
            f"Found columns: {list(df.columns)}"
        )

    series = pd.to_numeric(df[column], errors="coerce")
    n_bad = int(series.isna().sum())
    if n_bad > 0:
        raise ValueError(
            f"carbon_data: column '{column}' contains {n_bad} non-numeric "
            f"value(s) in '{path}'."
        )

    values = series.to_numpy(dtype=np.float64)
    n_neg = int((values < 0).sum())
    if n_neg > 0:
        raise ValueError(
            f"carbon_data: column '{column}' contains {n_neg} negative "
            f"value(s) in '{path}'."
        )

    return values


def _expand_to_ticks(hourly_kg: np.ndarray) -> np.ndarray:
    """Expand hourly carbon intensities to per-tick resolution.

    Each hourly value is replicated across TICKS_PER_HOUR ticks and divided
    by TICKS_PER_HOUR so that summing over a full hour of ticks recovers the
    original hourly intensity. This preserves the integrated carbon total
    used by the accounting formulae.

    Args:
        hourly_kg: 1-D array of hourly intensities in kgCO2/kWh.

    Returns:
        1-D float64 array of length len(hourly_kg) * TICKS_PER_HOUR.
    """
    return np.repeat(hourly_kg, TICKS_PER_HOUR) / TICKS_PER_HOUR
