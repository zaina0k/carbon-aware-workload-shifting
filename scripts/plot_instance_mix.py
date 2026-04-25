"""Plot Chapter 6 instance-mix figure from pilot experiment outputs.

Reads recommendation_matrix.csv from the instance-mix-pilot experiment
(built via build_matrix.py after the sweep completes) and produces one
dissertation figure:

    experiments/instance-mix-pilot/charts/ch6-instance-mix.png

Chart layout:
  - Grouped stacked bars: total_carbon (kgCO2) per policy, grouped by
    instance mix, at a fixed preemption_rate_per_hour=0.01.
  - Thin sensitivity line overlay: Window policy total_carbon vs
    preemption_rate_per_hour across the three rates, for the
    mixed-10pct-spot mix (most variation expected).

Usage:
    python scripts/plot_instance_mix.py [--matrix PATH] [--output PATH]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

_REPO_ROOT = Path(__file__).parent.parent
_DEFAULT_MATRIX = (
    _REPO_ROOT / "experiments" / "instance-mix-pilot" / "recommendation_matrix.csv"
)
_DEFAULT_OUTPUT_DIR = _REPO_ROOT / "experiments" / "instance-mix-pilot" / "charts"

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_POLICIES = ["baseline", "lowest", "window", "threshold"]
_POLICY_COLORS = {
    "baseline": "#6baed6",
    "lowest": "#2171b5",
    "window": "#084594",
    "threshold": "#4daf4a",
}
_FIXED_RATE = 0.01
_SENSITIVITY_MIX = "mixed-10pct-spot"
_SENSITIVITY_POLICY = "window"


# ---------------------------------------------------------------------------
# Core plotting
# ---------------------------------------------------------------------------


def plot_instance_mix(matrix: pd.DataFrame, output_dir: Path) -> Path:
    """Produce the Ch6 instance-mix figure from a recommendation matrix DataFrame.

    Args:
        matrix: DataFrame from build_matrix_from_summaries — must contain
            mix_name, preemption_rate_per_hour, and per-policy total_cost_gbp /
            {policy}_total_cost_gbp columns.
        output_dir: Directory in which to save the PNG.

    Returns:
        Path to the written PNG.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "ch6-instance-mix.png"

    # ------------------------------------------------------------------ #
    # Panel data: stacked bars at fixed preemption rate                   #
    # ------------------------------------------------------------------ #
    bar_data = matrix[
        np.isclose(matrix["preemption_rate_per_hour"], _FIXED_RATE, atol=1e-9)
    ].copy()

    # ------------------------------------------------------------------ #
    # Panel data: sensitivity line (Window, mixed-10pct-spot, 3 rates)   #
    # ------------------------------------------------------------------ #
    if _SENSITIVITY_MIX in matrix["mix_name"].values:
        sens_data = matrix[matrix["mix_name"] == _SENSITIVITY_MIX].copy()
        sens_data = sens_data.sort_values("preemption_rate_per_hour")
        col = f"{_SENSITIVITY_POLICY}_total_cost_gbp"
        sens_rates = sens_data["preemption_rate_per_hour"].tolist()
        has_sens = col in sens_data.columns
    else:
        has_sens = False

    # ------------------------------------------------------------------ #
    # Figure layout                                                        #
    # ------------------------------------------------------------------ #
    fig, ax1 = plt.subplots(figsize=(9, 5))
    ax2 = ax1.twinx() if has_sens else None

    mixes = bar_data["mix_name"].unique().tolist() if not bar_data.empty else []
    x = np.arange(len(mixes))
    n_policies = len(_POLICIES)
    bar_width = 0.18

    for i, policy in enumerate(_POLICIES):
        col = f"{policy}_pct_vs_baseline"
        if col not in bar_data.columns or bar_data.empty:
            continue
        vals = [
            (
                float(bar_data.loc[bar_data["mix_name"] == m, col].iloc[0])
                if m in bar_data["mix_name"].values
                else float("nan")
            )
            for m in mixes
        ]
        offsets = x + (i - n_policies / 2 + 0.5) * bar_width
        ax1.bar(
            offsets,
            vals,
            bar_width,
            label=policy,
            color=_POLICY_COLORS.get(policy, "#888888"),
            alpha=0.85,
        )

    ax1.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax1.set_xlabel("Instance mix", fontsize=11)
    ax1.set_ylabel("Carbon saving vs baseline (%)", fontsize=11)
    ax1.set_xticks(x)
    ax1.set_xticklabels(mixes, rotation=15, ha="right", fontsize=9)
    ax1.legend(title="Policy", fontsize=9, loc="upper left")
    ax1.set_title(
        f"Carbon saving by instance mix (preemption rate = {_FIXED_RATE}/hr)\n"
        f"with Window policy preemption sensitivity ({_SENSITIVITY_MIX})",
        fontsize=10,
    )

    # Sensitivity line on twin axis
    if has_sens and ax2 is not None and col in sens_data.columns:
        y_sens = sens_data[col].tolist()
        ax2.plot(
            range(len(sens_rates)),
            y_sens,
            color="firebrick",
            linewidth=1.5,
            linestyle="-",
            marker="o",
            markersize=4,
            label=f"{_SENSITIVITY_POLICY} cost (right axis)",
        )
        ax2.set_ylabel(
            f"{_SENSITIVITY_POLICY} total cost (£)", fontsize=10, color="firebrick"
        )
        ax2.tick_params(axis="y", labelcolor="firebrick")
        ax2.set_xticks(range(len(sens_rates)))
        ax2.set_xticklabels([f"{r:.2f}" for r in sens_rates], fontsize=8)

    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Ch6 instance-mix figure.")
    parser.add_argument(
        "--matrix",
        type=Path,
        default=_DEFAULT_MATRIX,
        help="Path to recommendation_matrix.csv (from build_matrix.py)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=_DEFAULT_OUTPUT_DIR,
        help="Output directory for the PNG figure",
    )
    args = parser.parse_args()

    if not args.matrix.exists():
        raise FileNotFoundError(
            f"recommendation_matrix.csv not found at {args.matrix}\n"
            "Run the experiment first, then build_matrix.py."
        )

    matrix = pd.read_csv(args.matrix)
    out = plot_instance_mix(matrix, args.output)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
