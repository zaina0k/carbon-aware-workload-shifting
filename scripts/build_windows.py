"""Compute seasonal carbon-window start_hours from the GB 2025 5-minute trace.

Reads data/snapshots_2026-02-10_GB-2025-5_minute.csv, determines the trace
epoch from the first timestamp, and computes start_hour (hours from epoch)
for five canonical 7-day windows:

    week-27  — 2025-07-09 (CP7/CP9 canonical reference; expected: 4536)
    winter   — 2025-01-06 (first full week of January, Monday)
    spring   — 2025-04-07 (first full week of April, Monday)
    summer   — 2025-07-21 (mid-July, clear of week-27 window)
    autumn   — 2025-10-06 (first full week of October, Monday)

Each window is 168 hours (7 days). The script validates that every window
fits within the trace and prints a summary table with start_hours and a
ready-to-paste YAML snippet for the CP12 experiment config.

Usage:
    python scripts/build_windows.py
"""

from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# Path constants
# ---------------------------------------------------------------------------

_REPO_ROOT = Path(__file__).parent.parent
_TRACE = _REPO_ROOT / "data" / "snapshots_2026-02-10_GB-2025-5_minute.csv"
_DATETIME_COL = "Datetime (UTC)"

# ---------------------------------------------------------------------------
# Domain constants
# ---------------------------------------------------------------------------

_SAMPLES_PER_HOUR: int = 12  # 5-minute trace → 12 samples per hour
_WINDOW_HOURS: int = 168  # 7 days

# Target dates: each must be a Monday that falls cleanly on an hour boundary.
# week-27 is retained as the CP7 canonical reference (expected start_hour=4536).
_TARGETS: list[tuple[str, str]] = [
    ("week-27", "2025-07-09"),  # CP7 canonical — expected 4536
    ("winter", "2025-01-06"),  # first Monday of January
    ("spring", "2025-04-07"),  # first Monday of April
    ("summer", "2025-07-21"),  # third Monday of July (clear of week-27)
    ("autumn", "2025-10-06"),  # first Monday of October
]


def build_windows() -> dict[str, int]:
    """Compute and print canonical window start_hours from the GB 2025 trace.

    Returns:
        Mapping of window name to start_hour (hours from trace epoch).
    """
    df = pd.read_csv(_TRACE, usecols=[_DATETIME_COL])
    timestamps = pd.to_datetime(df[_DATETIME_COL], utc=True)
    epoch = timestamps.iloc[0]
    total_samples = len(timestamps)
    total_hours = total_samples // _SAMPLES_PER_HOUR

    print(f"Trace epoch  : {epoch.strftime('%Y-%m-%dT%H:%M:%S UTC')}")
    print(f"Total rows   : {total_samples:,}")
    print(f"Total hours  : {total_hours:,}  ({total_hours // 24} days)")
    print(f"Window       : {_WINDOW_HOURS} h (7 days)")
    print()

    header = f"{'Name':<12} {'Target date':<14} {'start_hour':>12} {'end_hour':>10} {'fits':>6}"
    print(header)
    print("-" * len(header))

    results: dict[str, int] = {}
    for name, date_str in _TARGETS:
        target = pd.Timestamp(date_str, tz="UTC")
        delta = target - epoch
        start_hour = int(delta.total_seconds() / 3600)
        end_hour = start_hour + _WINDOW_HOURS
        fits = "ok" if end_hour <= total_hours else "OVERFLOW"
        print(f"{name:<12} {date_str:<14} {start_hour:>12} {end_hour:>10} {fits:>6}")
        results[name] = start_hour

    week27 = results.get("week-27", -1)
    if week27 != 4536:
        print(f"\nWARNING: week-27 start_hour={week27}, expected 4536. Check epoch.")
    else:
        print(f"\nweek-27 start_hour={week27} matches CP7 canonical. OK.")

    print()
    print(
        "# YAML snippet for cp12-matrix.yaml (carbon_start_hour / carbon_window_hours):"
    )
    for name, start_hour in results.items():
        print(f"  # {name}")
        print(f"  carbon_start_hour: {start_hour}")
        print(f"  carbon_window_hours: {_WINDOW_HOURS}")
        print()

    return results


if __name__ == "__main__":
    build_windows()
