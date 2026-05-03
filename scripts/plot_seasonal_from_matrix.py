"""Regenerate the seasonal policy-ranking bars from the CP12 matrix sweep.

This script supersedes the earlier ``plot_wave3_aligned.py`` output for the
dissertation Chapter 6 figure ``cp12-policy-ranking-bars.png``. It reads the
same matrix CSV that produces the recommendation heatmap, so the two figures
tell a consistent seasonal story (summer windows offer the largest savings
under WindowOptimal, winter and autumn the smallest).

Reads:
  experiments/cp12-matrix/recommendation_matrix.csv

Writes:
  ../dissertation/figures/cp12-policy-ranking-bars.png

Per-season values are averaged across the three workload profiles
(ricc-short, ricc-mixed, ricc-long) and any populated instance mixes within
each season. Y-axis convention: bars show carbon *saving* vs the Immediate
baseline as a positive percentage; a negative bar therefore indicates a
policy that *increases* carbon above the baseline.

Usage (from mza16/):
    python scripts/plot_seasonal_from_matrix.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).parent.parent
_MATRIX_CSV = _REPO_ROOT / "experiments" / "cp12-matrix" / "recommendation_matrix.csv"
_OUT_PATH = (
    _REPO_ROOT
    / ".."
    / "dissertation"
    / "figures"
    / "cp12-policy-ranking-bars.png"
)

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
    "lowest": "#1b9e77",
    "window": "#d95f02",
    "threshold": "#e7298a",
}

_POLICY_LABELS: dict[str, str] = {
    "lowest": "LowestSlot",
    "window": "WindowOptimal",
    "threshold": "ThresholdDeferral",
}

_SEASON_ORDER = ["winter", "spring", "summer-wk28", "summer", "autumn"]
_SEASON_LABELS = {
    "winter": "Winter",
    "spring": "Spring",
    # CSV column is "summer-wk28" (ISO calendar week 28 of 2025, start_hour=4536),
    # but the dissertation refers to this slice as "week 27" using 0-indexed
    # trace-week numbering; the canonical Wave 1/2 cell is the same slice.
    "summer-wk28": "Summer-wk27",
    "summer": "Summer",
    "autumn": "Autumn",
}
_POLICY_ORDER = ["lowest", "window", "threshold"]


def _compute_per_season_means(df: pd.DataFrame) -> pd.DataFrame:
    """Return a season × policy table of mean carbon savings (positive = saving)."""
    rows = []
    for season in _SEASON_ORDER:
        sub = df[df["window"] == season]
        if sub.empty:
            raise ValueError(f"matrix CSV missing season: {season}")
        row = {"season": season}
        for policy in _POLICY_ORDER:
            col = f"{policy}_pct_vs_baseline"
            if col not in sub.columns:
                raise ValueError(f"matrix CSV missing column: {col}")
            row[policy] = -sub[col].mean()  # negate so saving is positive
        rows.append(row)
    return pd.DataFrame(rows).set_index("season")


def main() -> None:
    mpl.rcParams.update(_STYLE)

    df = pd.read_csv(_MATRIX_CSV)

    seasons_present = sorted(df["window"].unique().tolist())
    profiles_present = sorted(df["profile"].unique().tolist())
    mixes_present = sorted(df["mix_name"].unique().tolist())
    print("Matrix CSV coverage:")
    print(f"  seasons:  {seasons_present}")
    print(f"  profiles: {profiles_present}")
    print(f"  mixes:    {mixes_present}")
    print(f"  rows:     {len(df)}")

    means = _compute_per_season_means(df)

    print("\nMean carbon saving vs baseline (%), positive = saving:")
    print(means.round(2).to_string())

    # Verify seasonal story for WindowOptimal: summer-wk28 / summer should top,
    # winter / autumn should be at the bottom.
    window_ranked = means["window"].sort_values(ascending=False)
    print("\nWindowOptimal seasons ranked best -> worst:")
    print(window_ranked.round(2).to_string())

    x = np.arange(len(_SEASON_ORDER))
    width = 0.27
    offsets = [-width, 0.0, width]

    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    for i, policy in enumerate(_POLICY_ORDER):
        values = means[policy].reindex(_SEASON_ORDER).to_numpy()
        bars = ax.bar(
            x + offsets[i],
            values,
            width,
            label=_POLICY_LABELS[policy],
            color=_POLICY_COLORS[policy],
            alpha=0.88,
        )
        for bar, v in zip(bars, values):
            if v >= 0:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    v + 0.4,
                    f"{v:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                )
            else:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    v - 0.4,
                    f"{v:.1f}%",
                    ha="center",
                    va="top",
                    fontsize=7.5,
                )

    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([_SEASON_LABELS[s] for s in _SEASON_ORDER])
    ax.set_xlabel("Carbon window (season)")
    ax.set_ylabel("Mean carbon saving vs baseline (%)")
    ax.set_title(
        "Per-Policy Carbon Saving by Season\n"
        "(CP12 matrix sweep, averaged across ricc-short / ricc-mixed / ricc-long)"
    )
    ax.legend(title="Policy", loc="upper right")
    all_values = means[_POLICY_ORDER].to_numpy()
    vmin = float(all_values.min())
    vmax = float(all_values.max())
    bottom = min(vmin * 1.10, -1.0) if vmin < 0 else 0.0
    ax.set_ylim(bottom, vmax * 1.15)

    plt.tight_layout()
    fig.savefig(_OUT_PATH)
    plt.close(fig)
    print(f"\nsaved: {_OUT_PATH.resolve()}")


if __name__ == "__main__":
    main()
