"""Tests for scripts/build_matrix.py — recommendation matrix builder."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from scripts.build_matrix import build_matrix, build_matrix_from_summaries


def _make_summary_df(
    *,
    include_new_columns: bool = True,
    profiles: list[str] | None = None,
    start_hours: list[int] | None = None,
    mix_names: list[str] | None = None,
    rates: list[float] | None = None,
) -> pd.DataFrame:
    """Build a minimal synthetic summary DataFrame covering 4 policies for one slice."""
    profiles = profiles or ["short"]
    start_hours = start_hours or [4368]
    mix_names = mix_names or ["reserved"]
    rates = rates or [0.0]

    rows = []
    for profile in profiles:
        for start_hour in start_hours:
            for mix in mix_names:
                for rate in rates:
                    for i, policy in enumerate(
                        ["baseline", "lowest", "window", "threshold"]
                    ):
                        row: dict = {
                            "policy_name": policy,
                            "total_carbon": 1000.0 - i * 50,
                            "total_cost": 10.0 - i * 0.5,
                            "mean_delay_ticks": i * 100,
                            "carbon_start_hour": start_hour,
                            "profile": profile,
                        }
                        if include_new_columns:
                            row["mix_name"] = mix
                            row["preemption_rate_per_hour"] = rate
                        rows.append(row)
    return pd.DataFrame(rows)


class TestBuildMatrixFromSummaries:
    def test_new_format_output_has_expected_columns(self):
        df = _make_summary_df(include_new_columns=True)
        matrix = build_matrix_from_summaries(df)
        assert len(matrix) == 1  # one (profile, start_hour, mix, rate) slice

        expected_cols = [
            "profile",
            "window",
            "start_hour",
            "mix_name",
            "preemption_rate_per_hour",
        ]
        for policy in ["baseline", "lowest", "window", "threshold"]:
            expected_cols += [
                f"{policy}_pct_vs_baseline",
                f"{policy}_mean_delay_ticks",
                f"{policy}_pct_preempted",
                f"{policy}_total_cost_gbp",
            ]
        for col in expected_cols:
            assert col in matrix.columns, f"missing column: {col}"

    def test_legacy_format_defaults_mix_name_to_reserved(self):
        df = _make_summary_df(include_new_columns=False)
        matrix = build_matrix_from_summaries(df)
        assert len(matrix) == 1
        assert matrix.iloc[0]["mix_name"] == "reserved"
        assert matrix.iloc[0]["preemption_rate_per_hour"] == pytest.approx(0.0)

    def test_capacity_columns_present_in_output(self):
        df = _make_summary_df(include_new_columns=True)
        matrix = build_matrix_from_summaries(df)
        for policy in ["baseline", "lowest", "window", "threshold"]:
            assert f"{policy}_on_demand_provisions" in matrix.columns
            assert f"{policy}_on_demand_peak_instances" in matrix.columns
            assert f"{policy}_tasks_forced_to_on_demand" in matrix.columns

    def test_capacity_columns_default_to_zero_when_absent(self):
        """Legacy summary.csv lacking capacity columns produces 0.0 defaults."""
        df = _make_summary_df(include_new_columns=True)  # has mix_name etc.
        # No on_demand_* columns added — exercises the absent-column path.
        matrix = build_matrix_from_summaries(df)
        for policy in ["baseline", "lowest", "window", "threshold"]:
            assert matrix.iloc[0][f"{policy}_on_demand_provisions"] == pytest.approx(0.0)
            assert matrix.iloc[0][f"{policy}_on_demand_peak_instances"] == pytest.approx(0.0)
            assert matrix.iloc[0][f"{policy}_tasks_forced_to_on_demand"] == pytest.approx(0.0)

    def test_capacity_columns_populated_from_fixture(self):
        """Per-policy capacity columns reflect the per-row values from the input df."""
        df = _make_summary_df(include_new_columns=True)
        # Add capacity columns with distinct per-policy values.
        capacity_by_policy = {
            "baseline": (5, 2, 7),
            "lowest": (3, 1, 4),
            "window": (1, 1, 2),
            "threshold": (2, 1, 3),
        }
        df["on_demand_provisions"] = df["policy_name"].map(
            lambda p: capacity_by_policy[p][0]
        )
        df["on_demand_peak_instances"] = df["policy_name"].map(
            lambda p: capacity_by_policy[p][1]
        )
        df["tasks_forced_to_on_demand"] = df["policy_name"].map(
            lambda p: capacity_by_policy[p][2]
        )
        matrix = build_matrix_from_summaries(df)
        row = matrix.iloc[0]
        for policy, (prov, peak, forced) in capacity_by_policy.items():
            assert row[f"{policy}_on_demand_provisions"] == pytest.approx(prov)
            assert row[f"{policy}_on_demand_peak_instances"] == pytest.approx(peak)
            assert row[f"{policy}_tasks_forced_to_on_demand"] == pytest.approx(forced)


class TestBuildMatrix:
    def test_build_matrix_reads_summary_csvs(self, tmp_path: Path):
        runs_dir = tmp_path / "runs"
        for i, policy in enumerate(["baseline", "lowest", "window", "threshold"]):
            run_dir = runs_dir / f"{policy}_ricc-short_cs4368_w168_wt6x24"
            run_dir.mkdir(parents=True)
            row = {
                "policy_name": policy,
                "tasks_executed": 100,
                "tasks_filtered": 0,
                "total_carbon": 1000.0 - i * 50,
                "total_cost": 10.0 - i * 0.5,
                "cost_reserved": 10.0,
                "cost_on_demand": 0.0,
                "cost_spot": 0.0,
                "simulation_start_tick": 0,
                "simulation_end_tick": 1000,
                "mean_delay_ticks": i * 100,
                "max_delay_ticks": i * 200,
                "preemption_rate_per_hour": 0.0,
                "carbon_trace_path": "data/carbon.csv",
                "carbon_trace_hash": "abc",
                "mix_name": "reserved",
                "carbon_start_hour": 4368,
                "task_trace_path": "data/profiles/ricc-short.csv",
            }
            pd.DataFrame([row]).to_csv(run_dir / "summary.csv", index=False)

        matrix = build_matrix(runs_dir)
        assert len(matrix) == 1
        assert matrix.iloc[0]["profile"] == "ricc-short"
        assert "baseline_pct_vs_baseline" in matrix.columns
