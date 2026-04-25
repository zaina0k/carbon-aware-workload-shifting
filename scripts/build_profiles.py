"""Build workload profile CSVs from the raw RICC-2010-2 task trace.

Reads data/ricc-input.csv and writes three filtered subsets to
data/profiles/:

    ricc-short.csv  — tasks whose int(length / TICK_SECONDS) < SHORT_QUEUE_THRESHOLD
    ricc-long.csv   — tasks whose int(length / TICK_SECONDS) >= SHORT_QUEUE_THRESHOLD
    ricc-mixed.csv  — all tasks (copy of ricc-input.csv)

The filter boundary mirrors the queue-class assignment in workload.py
(_assign_queue_and_window), so a SimulationConfig using ricc-short.csv
with a two-element waiting_times will see exclusively short-queue tasks,
and ricc-long.csv will see exclusively long-queue tasks.

Usage:
    python scripts/build_profiles.py
"""

from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# Path constants
# ---------------------------------------------------------------------------

_REPO_ROOT = Path(__file__).parent.parent
_INPUT = _REPO_ROOT / "data" / "ricc-input.csv"
_OUT_DIR = _REPO_ROOT / "data" / "profiles"

# ---------------------------------------------------------------------------
# Domain constants — must match src/models.py exactly
# ---------------------------------------------------------------------------

TICK_SECONDS: int = 5
SHORT_QUEUE_THRESHOLD: int = 1440  # ticks


def build_profiles() -> None:
    """Read ricc-input.csv and write the three profile CSVs."""
    _OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(_INPUT)

    duration_ticks = (df["length"] / TICK_SECONDS).astype(int)

    short_mask = duration_ticks < SHORT_QUEUE_THRESHOLD
    long_mask = ~short_mask

    short_df = df[short_mask].reset_index(drop=True)
    long_df = df[long_mask].reset_index(drop=True)
    mixed_df = df.reset_index(drop=True)

    short_df.to_csv(_OUT_DIR / "ricc-short.csv", index=False)
    long_df.to_csv(_OUT_DIR / "ricc-long.csv", index=False)
    mixed_df.to_csv(_OUT_DIR / "ricc-mixed.csv", index=False)

    print(f"ricc-short.csv : {len(short_df):>7,} rows")
    print(f"ricc-long.csv  : {len(long_df):>7,} rows")
    print(f"ricc-mixed.csv : {len(mixed_df):>7,} rows")
    print(
        f"short + long   : {len(short_df) + len(long_df):>7,} rows (should equal mixed)"
    )


if __name__ == "__main__":
    build_profiles()
