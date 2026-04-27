"""Produce the 4 CP12 dissertation figures from sweep outputs.

Reads:
  experiments/cp12-matrix/recommendation_matrix.csv
  experiments/cp12-threshold-sensitivity/threshold_sensitivity.csv

Writes (all 300 dpi PNG):
  ../Docs/diagrams/dissertation/cp12-recommendation-heatmap.png
  ../Docs/diagrams/dissertation/cp12-carbon-delay-scatter.png
  ../Docs/diagrams/dissertation/cp12-policy-ranking-bars.png
  ../Docs/diagrams/dissertation/cp12-threshold-sensitivity.png

Usage:
    PYTHONPATH=. python scripts/plot_matrix.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Path constants
# ---------------------------------------------------------------------------

_REPO_ROOT = Path(__file__).parent.parent
_MATRIX_CSV = _REPO_ROOT / "experiments" / "cp12-matrix" / "recommendation_matrix.csv"
_SENSITIVITY_CSV = (
    _REPO_ROOT
    / "experiments"
    / "cp12-threshold-sensitivity"
    / "threshold_sensitivity.csv"
)
_OUT_DIR = _REPO_ROOT / ".." / "Docs" / "diagrams" / "dissertation"

# ---------------------------------------------------------------------------
# Style — matches VisualisationEngine in src/visualisation.py
# ---------------------------------------------------------------------------

_STYLE: dict[str, object] = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
}

_POLICY_COLORS: dict[str, str] = {
    "baseline": "#7570b3",
    "lowest": "#1b9e77",
    "window": "#d95f02",
    "threshold": "#e7298a",
}

_WINDOW_ORDER = ["winter", "spring", "summer-wk28", "summer", "autumn"]
_PROFILE_ORDER = ["ricc-short", "ricc-mixed", "ricc-long"]
_POLICY_ORDER = ["baseline", "lowest", "window", "threshold"]

_TICKS_PER_HOUR = 720


def _apply_style() -> None:
    mpl.rcParams.update(_STYLE)


# ---------------------------------------------------------------------------
# Figure 1: recommendation heatmap
# ---------------------------------------------------------------------------


def plot_recommendation_heatmap(df: pd.DataFrame, out_path: Path) -> None:
    """Heatmap of carbon-saving % for each (profile × window) × policy cell.

    Savings are negated pct_vs_baseline (positive = good). Baseline and
    threshold columns are visually distinct — both show 0% savings, which
    is itself a finding (threshold limitation documented in CP12).
    """
    _apply_style()

    # Build savings matrix: rows = (profile, window), cols = policies
    row_labels = []
    savings = {p: [] for p in _POLICY_ORDER}

    for profile in _PROFILE_ORDER:
        for window in _WINDOW_ORDER:
            sub = df[(df["profile"] == profile) & (df["window"] == window)]
            if sub.empty:
                continue
            row_labels.append(f"{profile}\n{window}")
            for policy in _POLICY_ORDER:
                val = -float(sub[f"{policy}_pct_vs_baseline"].iloc[0])
                savings[policy].append(val)

    data = np.array([savings[p] for p in _POLICY_ORDER]).T  # shape (n_rows, n_policies)
    n_rows, n_cols = data.shape

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(data, cmap="YlGn", aspect="auto", vmin=0, vmax=30)

    ax.set_xticks(range(n_cols))
    ax.set_xticklabels([p.capitalize() for p in _POLICY_ORDER], fontsize=9)
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels(row_labels, fontsize=8)

    for r in range(n_rows):
        for c in range(n_cols):
            val = data[r, c]
            text_color = "black" if val < 20 else "white"
            ax.text(
                c,
                r,
                f"{val:.1f}%",
                ha="center",
                va="center",
                fontsize=7.5,
                color=text_color,
            )

    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.04)
    cbar.set_label("Carbon saving vs baseline (%)", fontsize=9)

    ax.set_title(
        "CP12 Recommendation Matrix: Carbon Savings by Policy, Profile, and Season",
        fontsize=10,
        pad=8,
    )
    ax.set_xlabel("Scheduling policy")
    ax.set_ylabel("Workload profile / carbon window")
    ax.grid(False)

    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"  saved: {out_path.name}")


# ---------------------------------------------------------------------------
# Figure 2: carbon-vs-delay scatter
# ---------------------------------------------------------------------------


def plot_carbon_delay_scatter(df: pd.DataFrame, out_path: Path) -> None:
    """Scatter: carbon saving % (x) vs mean delay in hours (y), coloured by policy.

    Baseline omitted (always 0,0). Threshold omitted (identical to baseline
    in all cells — documented limitation). Each point is one (profile×window)
    slice for lowest and window policies.
    """
    _apply_style()

    fig, ax = plt.subplots(figsize=(6, 4.5))

    for policy in ["lowest", "window"]:
        savings = -df[f"{policy}_pct_vs_baseline"]
        delay_hours = df[f"{policy}_mean_delay_ticks"] / _TICKS_PER_HOUR
        ax.scatter(
            savings,
            delay_hours,
            color=_POLICY_COLORS[policy],
            label=policy.capitalize(),
            s=50,
            alpha=0.85,
            edgecolors="white",
            linewidths=0.4,
        )

    ax.set_xlabel("Carbon saving vs baseline (%)")
    ax.set_ylabel("Mean task delay (hours)")
    ax.set_title("Carbon Saving vs. Scheduling Delay Across All Profile×Window Slices")
    ax.legend(title="Policy")

    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"  saved: {out_path.name}")


# ---------------------------------------------------------------------------
# Figure 3: policy-ranking bars (mean savings per window, grouped by policy)
# ---------------------------------------------------------------------------


def plot_policy_ranking_bars(df: pd.DataFrame, out_path: Path) -> None:
    """Grouped bar chart: mean carbon saving per (window × policy) across profiles.

    Shows which seasonal windows offer the most savings for each policy.
    Threshold omitted (0% savings throughout — limitation noted in caption).
    """
    _apply_style()

    active_policies = ["lowest", "window"]
    windows = _WINDOW_ORDER

    # mean across 3 profiles for each (window, policy)
    means: dict[str, list[float]] = {p: [] for p in active_policies}
    for window in windows:
        sub = df[df["window"] == window]
        for policy in active_policies:
            val = -sub[f"{policy}_pct_vs_baseline"].mean()
            means[policy].append(val)

    x = np.arange(len(windows))
    width = 0.35
    offsets = [-width / 2, width / 2]

    fig, ax = plt.subplots(figsize=(7, 4))
    for i, policy in enumerate(active_policies):
        bars = ax.bar(
            x + offsets[i],
            means[policy],
            width,
            label=policy.capitalize(),
            color=_POLICY_COLORS[policy],
            alpha=0.85,
        )
        for bar, val in zip(bars, means[policy]):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.3,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([w.capitalize() for w in windows])
    ax.set_xlabel("Carbon window (season)")
    ax.set_ylabel("Mean carbon saving vs baseline (%)")
    ax.set_title(
        "Mean Carbon Savings by Season and Policy (averaged across workload profiles)"
    )
    ax.legend(title="Policy")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.15)

    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"  saved: {out_path.name}")


# ---------------------------------------------------------------------------
# Figure 4: threshold sensitivity
# ---------------------------------------------------------------------------


def plot_threshold_sensitivity(sens: pd.DataFrame, out_path: Path) -> None:
    """Dual-axis line chart: carbon saving % and mean delay vs threshold.

    x-axis: threshold in hourly-scale kgCO2/kWh (the ``threshold_value``
    column, which has been hourly-scale since the unit-fix landed in
    commit 653e3a4 / commit 3 — pre-fix CSVs read this column as
    tick-scale and additionally carried a ``threshold_hourly_equiv``
    derived column that is no longer emitted). The degenerate endpoint
    threshold=inf is filtered out via the threshold_value.notna() check
    so the finite range is not distorted.
    """
    _apply_style()

    finite = sens[sens["threshold_value"].notna()].copy()
    finite["threshold_value"] = finite["threshold_value"].astype(float)
    savings = -finite["pct_vs_baseline"]
    delay_hours = finite["mean_delay_ticks"] / _TICKS_PER_HOUR
    x = finite["threshold_value"]

    fig, ax1 = plt.subplots(figsize=(6.5, 4))

    color_savings = _POLICY_COLORS["window"]
    color_delay = _POLICY_COLORS["lowest"]

    ln1 = ax1.plot(
        x,
        savings,
        color=color_savings,
        marker="o",
        ms=5,
        label="Carbon saving (%)",
        linewidth=1.5,
    )
    ax1.set_xlabel("Threshold (kgCO2/kWh, hourly-equivalent)")
    ax1.set_ylabel("Carbon saving vs baseline (%)", color=color_savings)
    ax1.tick_params(axis="y", labelcolor=color_savings)
    ax1.set_ylim(bottom=0)

    ax2 = ax1.twinx()
    ax2.grid(False)
    ln2 = ax2.plot(
        x,
        delay_hours,
        color=color_delay,
        marker="s",
        ms=5,
        linestyle="--",
        label="Mean delay (h)",
        linewidth=1.5,
    )
    ax2.set_ylabel("Mean task delay (hours)", color=color_delay)
    ax2.tick_params(axis="y", labelcolor=color_delay)
    ax2.set_ylim(bottom=0)

    # Annotate the default threshold equivalent
    default_hourly = 0.150
    ax1.axvline(
        default_hourly,
        color="grey",
        linestyle=":",
        linewidth=1.0,
        label=f"DEFAULT_THRESHOLD ({default_hourly} kgCO2/kWh)",
    )
    ax1.text(
        default_hourly + 0.003,
        savings.max() * 0.5,
        "default\n(0.150)",
        fontsize=7.5,
        color="grey",
        va="center",
    )

    lines = ln1 + ln2
    labels = [ln.get_label() for ln in lines]
    ax1.legend(lines, labels, loc="upper right", fontsize=8)

    ax1.set_title(
        "ThresholdDeferralPolicy: Carbon Saving and Delay vs Gate Intensity\n"
        "(mixed profile, summer-wk28 window; x-axis in hourly-equivalent kgCO2/kWh)"
    )

    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"  saved: {out_path.name}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    _OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(_MATRIX_CSV)
    sens = pd.read_csv(_SENSITIVITY_CSV)

    print("Generating CP12 dissertation figures:")
    plot_recommendation_heatmap(df, _OUT_DIR / "cp12-recommendation-heatmap.png")
    plot_carbon_delay_scatter(df, _OUT_DIR / "cp12-carbon-delay-scatter.png")
    plot_policy_ranking_bars(df, _OUT_DIR / "cp12-policy-ranking-bars.png")
    plot_threshold_sensitivity(sens, _OUT_DIR / "cp12-threshold-sensitivity.png")
    print(f"\nAll 4 figures saved to {_OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
