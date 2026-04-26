"""Build the recommendation matrix CSV from per-run summary outputs.

Reads all summary.csv files from an experiment's runs/ directory and produces
a recommendation_matrix.csv grouped by (profile, window, mix_name,
preemption_rate_per_hour).

Output schema (one row per slice):
    profile, window, start_hour, mix_name, preemption_rate_per_hour,
    {policy}_pct_vs_baseline, {policy}_mean_delay_ticks,
    {policy}_pct_preempted, {policy}_total_cost_gbp  — per policy

pct_vs_baseline is negative when the policy saves carbon (e.g. -11.3%).
baseline is always 0.0 / 0.0 (included for completeness).
pct_preempted is 0.0 when no preemption data is available in summary.csv.

Backward compatible: summary.csv files lacking mix_name or
preemption_rate_per_hour columns are treated as mix_name="reserved",
preemption_rate_per_hour=0.0.

Usage:
    python scripts/build_matrix.py [--runs-dir PATH] [--output PATH]
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# Domain constants
# ---------------------------------------------------------------------------

_REPO_ROOT = Path(__file__).parent.parent
_DEFAULT_RUNS_DIR = _REPO_ROOT / "experiments" / "cp12-matrix" / "runs"
_DEFAULT_OUTPUT = (
    _REPO_ROOT / "experiments" / "cp12-matrix" / "recommendation_matrix.csv"
)

_POLICIES: list[str] = ["baseline", "lowest", "window", "threshold"]
_BASELINE_POLICY = "baseline"

_WINDOW_NAMES: dict[int, str] = {
    120: "winter",
    504: "winter-wk4",
    2304: "spring",
    2520: "spring-wk16",
    4368: "week27",
    4536: "summer-wk28",
    4824: "summer",
    6552: "autumn-wk40",
    6672: "autumn",
}


# ---------------------------------------------------------------------------
# Pure computation
# ---------------------------------------------------------------------------


def build_matrix_from_summaries(df: pd.DataFrame) -> pd.DataFrame:
    """Build the recommendation matrix from a concatenated per-run summary DataFrame.

    Accepts the DataFrame produced by concatenating per-run summary.csv files.
    Missing columns mix_name, preemption_rate_per_hour, and waiting_times_str are
    filled with backward-compatible defaults.

    Args:
        df: Concatenated summary rows. Required columns: policy_name,
            profile, carbon_start_hour, total_carbon, total_cost,
            mean_delay_ticks. Optional: mix_name, preemption_rate_per_hour,
            waiting_times_str.

    Returns:
        Recommendation matrix DataFrame with one row per
        (profile, carbon_start_hour, mix_name, preemption_rate_per_hour,
        waiting_times_str) slice and per-policy columns.
    """
    df = df.copy()
    if "mix_name" not in df.columns:
        df["mix_name"] = "reserved"
    if "preemption_rate_per_hour" not in df.columns:
        df["preemption_rate_per_hour"] = 0.0
    if "waiting_times_str" not in df.columns:
        df["waiting_times_str"] = "unknown"
    for col in (
        "on_demand_provisions",
        "on_demand_peak_instances",
        "tasks_forced_to_on_demand",
    ):
        if col not in df.columns:
            df[col] = 0.0

    group_keys = [
        "profile",
        "carbon_start_hour",
        "mix_name",
        "preemption_rate_per_hour",
        "waiting_times_str",
    ]
    rows: list[dict] = []

    for (profile, start_hour, mix_name, rate, waiting_str), group in df.groupby(
        group_keys, sort=False
    ):
        baseline_rows = group[group["policy_name"] == _BASELINE_POLICY]
        baseline_carbon = (
            float(baseline_rows["total_carbon"].iloc[0])
            if len(baseline_rows) > 0
            else 1.0
        )

        window_name = _WINDOW_NAMES.get(int(start_hour), f"cs{int(start_hour)}")
        row: dict = {
            "profile": profile,
            "window": window_name,
            "start_hour": int(start_hour),
            "mix_name": mix_name,
            "preemption_rate_per_hour": float(rate),
            "waiting_times_str": waiting_str,
        }
        for policy in _POLICIES:
            policy_rows = group[group["policy_name"] == policy]
            if len(policy_rows) > 0:
                carbon = float(policy_rows["total_carbon"].iloc[0])
                pct = (
                    (carbon - baseline_carbon) / baseline_carbon * 100
                    if baseline_carbon != 0
                    else 0.0
                )
                row[f"{policy}_pct_vs_baseline"] = round(pct, 4)
                row[f"{policy}_mean_delay_ticks"] = float(
                    policy_rows["mean_delay_ticks"].iloc[0]
                )
                row[f"{policy}_pct_preempted"] = 0.0
                row[f"{policy}_total_cost_gbp"] = float(
                    policy_rows["total_cost"].iloc[0]
                )
                row[f"{policy}_on_demand_provisions"] = float(
                    policy_rows["on_demand_provisions"].iloc[0]
                )
                row[f"{policy}_on_demand_peak_instances"] = float(
                    policy_rows["on_demand_peak_instances"].iloc[0]
                )
                row[f"{policy}_tasks_forced_to_on_demand"] = float(
                    policy_rows["tasks_forced_to_on_demand"].iloc[0]
                )
            else:
                row[f"{policy}_pct_vs_baseline"] = float("nan")
                row[f"{policy}_mean_delay_ticks"] = float("nan")
                row[f"{policy}_pct_preempted"] = float("nan")
                row[f"{policy}_total_cost_gbp"] = float("nan")
                row[f"{policy}_on_demand_provisions"] = float("nan")
                row[f"{policy}_on_demand_peak_instances"] = float("nan")
                row[f"{policy}_tasks_forced_to_on_demand"] = float("nan")
        rows.append(row)

    result = pd.DataFrame(rows)
    if not result.empty:
        result = result.sort_values(
            [
                "profile",
                "mix_name",
                "preemption_rate_per_hour",
                "waiting_times_str",
                "start_hour",
            ]
        ).reset_index(drop=True)
    return result


# ---------------------------------------------------------------------------
# Disk I/O
# ---------------------------------------------------------------------------


def build_matrix(runs_dir: Path) -> pd.DataFrame:
    """Read per-run summary.csv files from runs_dir and build the matrix.

    Each subdirectory of runs_dir is treated as one simulation run. The
    profile is derived from the task_trace_path column in summary.csv
    (falls back to the run directory stem when the column is absent).

    Args:
        runs_dir: Directory containing one subdirectory per run, each with
            a summary.csv file.

    Returns:
        Recommendation matrix DataFrame.

    Raises:
        FileNotFoundError: If no summary.csv files are found.
    """
    dfs: list[pd.DataFrame] = []
    for run_dir in sorted(runs_dir.iterdir()):
        csv_path = run_dir / "summary.csv"
        if not csv_path.exists():
            continue
        run_df = pd.read_csv(csv_path)
        # Derive profile from task_trace_path if present, else from dir name.
        if "task_trace_path" in run_df.columns:
            run_df["profile"] = run_df["task_trace_path"].apply(lambda p: Path(p).stem)
        else:
            run_df["profile"] = (
                run_dir.name.split("_")[1] if "_" in run_dir.name else run_dir.name
            )
        # Derive waiting_times_str from run directory name when not in summary.csv.
        # Dir format: <policy>_<trace>_cs<h>_w<h>_wt<str>[_m<mix>][_sw<wk>][_pr<r>]
        if "waiting_times_str" not in run_df.columns:
            m = re.search(r"_wt([^_]+?)(?:_m|_sw|_pr|$)", run_dir.name)
            run_df["waiting_times_str"] = m.group(1) if m else "unknown"
        dfs.append(run_df)

    if not dfs:
        raise FileNotFoundError(f"No summary.csv files found under {runs_dir}")

    return build_matrix_from_summaries(pd.concat(dfs, ignore_index=True))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Build recommendation matrix from run summaries."
    )
    parser.add_argument("--runs-dir", type=Path, default=_DEFAULT_RUNS_DIR)
    parser.add_argument("--output", type=Path, default=_DEFAULT_OUTPUT)
    args = parser.parse_args()

    matrix = build_matrix(args.runs_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    matrix.to_csv(args.output, index=False)
    print(f"Written {len(matrix)} rows to {args.output}")
    print()
    print(matrix.to_string(index=False))


if __name__ == "__main__":
    main()
