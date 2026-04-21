"""Build the recommendation matrix CSV from CP12 comparison outputs.

Reads all 15 comparison CSVs from experiments/cp12-matrix/comparisons/
and produces experiments/cp12-matrix/recommendation_matrix.csv.

Output has one row per (profile × window) combination (15 rows) and
one pair of columns per policy (carbon-saving % vs baseline, mean delay
in ticks):

    profile, window, start_hour,
    baseline_pct_vs_baseline, baseline_mean_delay_ticks,
    lowest_pct_vs_baseline,   lowest_mean_delay_ticks,
    window_pct_vs_baseline,   window_mean_delay_ticks,
    threshold_pct_vs_baseline, threshold_mean_delay_ticks

pct_vs_baseline is negative when the policy saves carbon (e.g. lowest=-11.3%).
baseline is always 0.0 / 0.0 (included for completeness).

Usage:
    python scripts/build_matrix.py
"""

from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# Path constants
# ---------------------------------------------------------------------------

_REPO_ROOT = Path(__file__).parent.parent
_COMPARISONS_DIR = _REPO_ROOT / "experiments" / "cp12-matrix" / "comparisons"
_OUTPUT = _REPO_ROOT / "experiments" / "cp12-matrix" / "recommendation_matrix.csv"

# ---------------------------------------------------------------------------
# Domain constants
# ---------------------------------------------------------------------------

_POLICIES: list[str] = ["baseline", "lowest", "window", "threshold"]

# Directory name encodes start_hour as "cs{start_hour}"; map to season label.
_WINDOW_NAMES: dict[int, str] = {
    120:  "winter",
    2304: "spring",
    4536: "week27",
    4824: "summer",
    6672: "autumn",
}


def _parse_dir_name(name: str) -> tuple[str, int]:
    """Extract (profile, start_hour) from a comparison directory name.

    Expected format: ricc-{profile}_cs{start_hour}_w168_wt6x24
    """
    parts = name.split("_")
    profile = parts[0].removeprefix("ricc-")
    start_hour = int(parts[1].removeprefix("cs"))
    return profile, start_hour


def build_matrix() -> pd.DataFrame:
    """Read comparison CSVs and return the recommendation matrix DataFrame."""
    rows: list[dict] = []

    comparison_dirs = sorted(_COMPARISONS_DIR.iterdir())
    if not comparison_dirs:
        raise FileNotFoundError(f"No comparison directories found in {_COMPARISONS_DIR}")

    for comp_dir in comparison_dirs:
        csv_path = comp_dir / "comparison.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"Missing comparison.csv in {comp_dir}")

        profile, start_hour = _parse_dir_name(comp_dir.name)
        window_name = _WINDOW_NAMES.get(start_hour, f"cs{start_hour}")

        df = pd.read_csv(csv_path).set_index("policy_name")

        row: dict = {
            "profile": profile,
            "window": window_name,
            "start_hour": start_hour,
        }
        for policy in _POLICIES:
            row[f"{policy}_pct_vs_baseline"] = df.loc[policy, "pct_vs_baseline"]
            row[f"{policy}_mean_delay_ticks"] = df.loc[policy, "mean_delay_ticks"]

        rows.append(row)

    matrix = pd.DataFrame(rows).sort_values(["profile", "start_hour"]).reset_index(drop=True)
    return matrix


def main() -> None:
    matrix = build_matrix()
    matrix.to_csv(_OUTPUT, index=False)

    print(f"Written {len(matrix)} rows to {_OUTPUT.relative_to(_REPO_ROOT)}")
    print()
    print(matrix.to_string(index=False))


if __name__ == "__main__":
    main()
