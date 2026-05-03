"""Plot full-week carbon-intensity traces for summer-wk27 and winter on shared scale.

This figure supports the Wave~3 narrative in Chapter~6: it shows that the
two seasons referenced in the seasonal policy-ranking chart differ
*structurally* in how variable the GB carbon trace is over the same
seven-day window the matrix sweep uses, not merely in their average level.

The two axes share the same vertical span (in gCO2eq/kWh), framed by the
larger of the two intra-day deltas. Each axis starts at its own day's
minimum and rises by exactly that span. Equivalent visual movement on the
left and right axes therefore corresponds to identical units of carbon
intensity, so the visible amplitude of each line reflects the day's
variability directly.

Reads:
  data/snapshots_2026-02-10_GB-2025-5_minute.csv

Writes:
  ../dissertation/figures/cp12-seasonal-variability.png

Usage (from mza16/):
    python scripts/plot_seasonal_variability.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).parent.parent
_TRACE_CSV = _REPO_ROOT / "data" / "snapshots_2026-02-10_GB-2025-5_minute.csv"
_OUT_PATH = (
    _REPO_ROOT
    / ".."
    / "dissertation"
    / "figures"
    / "cp12-seasonal-variability.png"
)

_INTENSITY_COL = "Carbon intensity gCO₂eq/kWh (direct)"
_DATETIME_COL = "Datetime (UTC)"
_SAMPLES_PER_HOUR = 12  # 5-minute resolution
_HOURS_PER_WEEK = 168  # 7 days × 24 hours, matches the matrix-sweep window

# Match the start hours used by the CP12 matrix sweep so this figure
# refers to the exact same windows discussed in Wave 3.
_WINDOWS = {
    "summer-wk27": {
        "start_hour": 4536,
        "label": "Summer (week 27, starting 2025-07-09)",
        "color": "#d62728",  # red
    },
    "winter": {
        "start_hour": 120,
        "label": "Winter (starting 2025-01-06)",
        "color": "#1f77b4",  # blue
    },
}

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


def _load_week(df: pd.DataFrame, start_hour: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (elapsed_hours, intensity_gco2_per_kwh) for the 168h slice."""
    start_row = start_hour * _SAMPLES_PER_HOUR
    end_row = start_row + _HOURS_PER_WEEK * _SAMPLES_PER_HOUR
    if end_row > len(df):
        raise ValueError(
            f"trace too short for start_hour={start_hour}: "
            f"need rows up to {end_row}, have {len(df)}"
        )
    intensity = df[_INTENSITY_COL].iloc[start_row:end_row].to_numpy()
    elapsed_hours = np.arange(intensity.size) / _SAMPLES_PER_HOUR
    return elapsed_hours, intensity


def main() -> None:
    mpl.rcParams.update(_STYLE)

    df = pd.read_csv(_TRACE_CSV)

    series: dict[str, dict[str, np.ndarray | float | str]] = {}
    for name, cfg in _WINDOWS.items():
        x, y = _load_week(df, cfg["start_hour"])  # type: ignore[arg-type]
        series[name] = {
            "x": x,
            "y": y,
            "min": float(y.min()),
            "max": float(y.max()),
            "delta": float(y.max() - y.min()),
            "label": cfg["label"],
            "color": cfg["color"],
        }

    summer = series["summer-wk27"]
    winter = series["winter"]

    print("Weekly carbon-intensity stats (gCO2eq/kWh):")
    for name, s in series.items():
        print(
            f"  {name:14s}  min={s['min']:6.1f}  max={s['max']:6.1f}  "
            f"delta={s['delta']:6.1f}"
        )

    span = max(summer["delta"], winter["delta"])
    print(f"\nShared axis span (max of the two deltas): {span:.1f} gCO2eq/kWh")
    print(f"  left  axis (summer): {summer['min']:.1f} -> {summer['min'] + span:.1f}")
    print(f"  right axis (winter): {winter['min']:.1f} -> {winter['min'] + span:.1f}")

    fig, ax_left = plt.subplots(figsize=(8.5, 4.5))
    ax_right = ax_left.twinx()
    ax_right.grid(False)  # avoid double grid

    line_summer, = ax_left.plot(
        summer["x"],
        summer["y"],
        color=summer["color"],
        linewidth=1.6,
        label=summer["label"],
    )
    line_winter, = ax_right.plot(
        winter["x"],
        winter["y"],
        color=winter["color"],
        linewidth=1.6,
        label=winter["label"],
    )

    # Extend both axes upward by the same headroom so the legend sits above
    # the line traces without overlapping. Adding the same amount to each
    # preserves the units-per-tick equivalence between the two axes.
    legend_headroom = 30.0
    ax_left.set_ylim(summer["min"], summer["min"] + span + legend_headroom)
    ax_right.set_ylim(winter["min"], winter["min"] + span + legend_headroom)

    ax_left.set_ylabel(
        "Summer carbon intensity (gCO2eq/kWh)",
        color=summer["color"],
    )
    ax_left.tick_params(axis="y", labelcolor=summer["color"])
    ax_right.set_ylabel(
        "Winter carbon intensity (gCO2eq/kWh)",
        color=winter["color"],
    )
    ax_right.tick_params(axis="y", labelcolor=winter["color"])

    ax_left.set_xlim(0, _HOURS_PER_WEEK)
    day_ticks = np.arange(0, _HOURS_PER_WEEK + 1, 24)  # 0, 24, 48, ..., 168
    ax_left.set_xticks(day_ticks)
    ax_left.set_xticklabels([f"Day {i + 1}" if i < 7 else "End"
                             for i in range(len(day_ticks))])
    # Shade alternating days for visual separation across the week
    for i in range(0, 7, 2):
        ax_left.axvspan(i * 24, (i + 1) * 24, color="0.92", zorder=0)
    ax_left.set_xlabel("Elapsed time across the week")

    ax_left.set_title(
        "Weekly Carbon Intensity: Summer (wk27) vs Winter\n"
        f"(shared {span:.0f} gCO2eq/kWh axis span — "
        f"summer Δ={summer['delta']:.0f}, "
        f"winter Δ={winter['delta']:.0f})"
    )

    ax_left.legend(
        handles=[line_summer, line_winter],
        loc="upper right",
    )

    plt.tight_layout()
    fig.savefig(_OUT_PATH)
    plt.close(fig)
    print(f"\nsaved: {_OUT_PATH.resolve()}")


if __name__ == "__main__":
    main()
