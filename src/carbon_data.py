"""Carbon trace loading and processing.

Loads a 5-minute-resolution carbon-intensity CSV (Electricity Maps format),
validates the required column, converts units, and expands each 5-minute
sample across its per-tick ticks so that the integrated total is preserved.

CP6 retired the earlier hourly loader in favour of 5-minute input as the
sole supported resolution; the source CSV column name follows the
Electricity Maps "direct" carbon-intensity convention.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.models import CarbonTrace, SimulationConfig, TICKS_PER_HOUR

TICKS_PER_5MIN: int = 60
"""Number of ticks covered by a single 5-minute source sample.

Derived: 5 minutes × 60 s/min ÷ TICK_SECONDS(5) = 60 ticks. Also equal to
TICKS_PER_HOUR (720) ÷ 12 samples-per-hour.
"""

CARBON_COLUMN: str = "Carbon intensity gCO₂eq/kWh (direct)"
"""Source column expected in the 5-minute carbon CSV (Electricity Maps)."""


_SAMPLES_PER_HOUR: int = 12
"""5-minute samples per hour (60 min / 5 min)."""


def load_carbon_trace(config: SimulationConfig) -> CarbonTrace:
    """Load, validate, and expand a 5-minute carbon intensity CSV into a CarbonTrace.

    Reads the Electricity Maps 5-minute CSV, validates that the required
    direct-intensity column exists and contains non-negative numeric values,
    converts units from gCO2eq/kWh to kgCO2/kWh, expands each 5-minute
    sample across TICKS_PER_5MIN ticks, and slices to the requested window.

    Windowing:
        ``config.carbon_start_hour`` sets the start of the window (in hours
        from the first CSV row). ``config.carbon_window_hours`` sets the
        length; 0 means load the entire remaining trace from that start.

    Args:
        config: Simulation configuration supplying the path, start, and
            window length.

    Returns:
        A CarbonTrace with source_intensities in kgCO2/kWh (one element per
        5-minute sample in the window) and tick_intensities expanded to
        TICKS_PER_5MIN ticks per sample.

    Raises:
        ValueError: If the file cannot be read, the required column is
            missing, values are non-numeric, any value is negative, or the
            requested start is beyond the end of the file.
    """
    raw_gco2 = _load_raw_carbon(config.carbon_trace_path)
    source_kg = raw_gco2 / 1000.0

    start_sample = config.carbon_start_hour * _SAMPLES_PER_HOUR
    if start_sample >= len(source_kg):
        raise ValueError(
            f"carbon_data: carbon_start_hour={config.carbon_start_hour} "
            f"places start_sample={start_sample} beyond end of trace "
            f"(length={len(source_kg)} samples)."
        )
    if config.carbon_window_hours > 0:
        end_sample = start_sample + config.carbon_window_hours * _SAMPLES_PER_HOUR
        source_kg = source_kg[start_sample:end_sample]
    else:
        source_kg = source_kg[start_sample:]

    tick_intensities = _expand_to_ticks(source_kg)
    return CarbonTrace(
        name=config.carbon_trace_path.stem,
        source_intensities=source_kg,
        tick_intensities=tick_intensities,
        start_index=start_sample,
        ticks_per_hour=TICKS_PER_HOUR,
    )


def _load_raw_carbon(path: Path) -> np.ndarray:
    """Read and validate a 5-minute carbon intensity CSV.

    Validates that the required column exists, contains only numeric values,
    and has no negative entries. Returns values in the original gCO2eq/kWh
    units; unit conversion is the caller's responsibility.

    Args:
        path: Path to the 5-minute carbon intensity CSV file.

    Returns:
        1-D NumPy float64 array of per-sample carbon intensities in gCO2eq/kWh.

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

    if CARBON_COLUMN not in df.columns:
        raise ValueError(
            f"carbon_data: required column '{CARBON_COLUMN}' not found in "
            f"'{path}'. Found columns: {list(df.columns)}"
        )

    series = pd.to_numeric(df[CARBON_COLUMN], errors="coerce")
    n_bad = int(series.isna().sum())
    if n_bad > 0:
        raise ValueError(
            f"carbon_data: column '{CARBON_COLUMN}' contains {n_bad} "
            f"non-numeric value(s) in '{path}'."
        )

    values = series.to_numpy(dtype=np.float64)
    n_neg = int((values < 0).sum())
    if n_neg > 0:
        raise ValueError(
            f"carbon_data: column '{CARBON_COLUMN}' contains {n_neg} "
            f"negative value(s) in '{path}'."
        )

    return values


def _expand_to_ticks(source_kg: np.ndarray) -> np.ndarray:
    """Expand 5-minute carbon intensities to per-tick resolution.

    Each 5-minute sample is replicated across TICKS_PER_5MIN ticks and the
    whole array is divided by TICKS_PER_HOUR so that a 1 CPU-hour workload
    (720 ticks) at a sustained intensity produces exactly that intensity in
    kgCO2 — the same semantic the hourly loader preserved. Under variable
    intensities, the sum over 720 ticks equals the arithmetic mean of the
    12 underlying 5-minute samples (in kgCO2/kWh), which is the physically
    correct integration of intensity over one kWh of energy.

    Args:
        source_kg: 1-D array of 5-minute carbon intensities in kgCO2/kWh.

    Returns:
        1-D float64 array of length len(source_kg) * TICKS_PER_5MIN.
    """
    return np.repeat(source_kg, TICKS_PER_5MIN) / TICKS_PER_HOUR
