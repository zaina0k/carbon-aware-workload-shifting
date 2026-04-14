"""Publication-quality chart generation using matplotlib.

Generates carbon intensity timelines, task execution traces (Gantt),
scheduling decision overlays, cross-policy comparison bar charts,
carbon savings waterfalls, delay distributions, and carbon-vs-delay
scatter plots. Applies consistent dissertation-quality styling.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from src.metrics import PolicyComparison
from src.models import TICKS_PER_HOUR, CarbonTrace, TaskResult

# ---------------------------------------------------------------------------
# Style configuration
# ---------------------------------------------------------------------------

STYLE_CONFIG: dict[str, object] = {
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
"""Matplotlib rcParams applied by VisualisationEngine at construction.

The serif font fallback list lets charts render on machines without Times New
Roman (e.g. Linux lab boxes) by falling through to DejaVu Serif, which ships
with matplotlib. Font selection is silent — matplotlib warns on stderr if no
entry is found, but rendering does not fail.
"""

# ---------------------------------------------------------------------------
# Colourblind-safe palette
#
# Policy colours are drawn from ColorBrewer's Dark2 qualitative set, which is
# safe for deuteranopia, protanopia, and tritanopia. Queue-class colours use
# three well-separated hues from Tableau 10. Both palettes are deterministic:
# policy_color / queue_class_color always return the same hex for the same
# key, and an unknown key raises KeyError rather than silently cycling.
# ---------------------------------------------------------------------------

POLICY_COLORS: dict[str, str] = {
    "baseline": "#7570b3",
    "lowest": "#1b9e77",
    "window": "#d95f02",
    "threshold": "#e7298a",
    "hybrid": "#66a61e",
}

QUEUE_CLASS_COLORS: dict[str, str] = {
    "short": "#4e79a7",
    "long": "#f28e2b",
    "uniform": "#59a14f",
}


def policy_color(policy_name: str) -> str:
    """Return the deterministic hex colour for a policy.

    Args:
        policy_name: Canonical policy name as recorded on
            ``SimulationSummary.policy_name``.

    Returns:
        A ``#rrggbb`` hex string from the colourblind-safe palette.

    Raises:
        KeyError: If ``policy_name`` is not registered in ``POLICY_COLORS``.
    """
    return POLICY_COLORS[policy_name]


def queue_class_color(queue_class: str) -> str:
    """Return the deterministic hex colour for a queue class.

    Args:
        queue_class: One of ``"short"``, ``"long"``, ``"uniform"``.

    Returns:
        A ``#rrggbb`` hex string.

    Raises:
        KeyError: If ``queue_class`` is not registered.
    """
    return QUEUE_CLASS_COLORS[queue_class]


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------


class VisualisationEngine:
    """Generates chart files under a configured output directory.

    Applies ``STYLE_CONFIG`` to matplotlib rcParams on construction and
    exposes ``_finalise()`` as the single save path used by every chart
    method added in later increments. Chart methods themselves land in
    increments 5-10; this scaffold provides only the shared plumbing.

    Attributes:
        output_dir: Directory under which chart PNGs are written. Created
            if it does not exist.
    """

    def __init__(self, output_dir: Path) -> None:
        """Construct an engine rooted at ``output_dir`` and apply rcParams.

        Args:
            output_dir: Destination directory for generated charts. Missing
                parents are created.
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        mpl.rcParams.update(STYLE_CONFIG)

    def _finalise(self, fig: plt.Figure, name: str) -> Path:
        """Save ``fig`` as ``<output_dir>/<name>.png`` and close it.

        Uses the rcParams DPI and bbox configured in ``STYLE_CONFIG``. The
        figure is closed after saving to release memory; callers should
        not reuse it.

        Args:
            fig: The matplotlib Figure to save.
            name: Filename stem without extension.

        Returns:
            The absolute path to the written PNG.
        """
        path = self.output_dir / f"{name}.png"
        fig.savefig(path)
        plt.close(fig)
        return path

    def plot_carbon_timeline(
        self,
        trace: CarbonTrace,
        title: str,
        tick_range: tuple[int, int] | None = None,
        name: str = "carbon_timeline",
    ) -> Path:
        """Render a line plot of carbon intensity over time.

        Tick intensities are converted back to per-hour gCO2/kWh for display:
        each tick stores a 1/ticks-per-sample fraction of the source sample
        (see CarbonTrace docstring), so multiplying by ``ticks_per_hour`` and
        by 1000 recovers the original gCO2/kWh reading at hourly resolution.
        The x-axis is labelled in hours from the start of the window.

        Args:
            trace: CarbonTrace to plot.
            title: Chart title shown above the axes.
            tick_range: Optional ``(start_tick, end_tick)`` window over
                ``trace.tick_intensities``; defaults to the full trace.
            name: Output filename stem (no extension).

        Returns:
            Absolute path to the written PNG.
        """
        intensities = trace.tick_intensities
        if tick_range is None:
            start, end = 0, len(intensities)
        else:
            start, end = tick_range
        window = intensities[start:end]
        hours = (np.arange(len(window)) + start) / trace.ticks_per_hour
        g_per_kwh = window * trace.ticks_per_hour * 1000.0

        fig, ax = plt.subplots(figsize=(8, 3.5))
        ax.plot(hours, g_per_kwh, color="#333333", linewidth=1.0)
        ax.set_title(title)
        ax.set_xlabel("Time (hours)")
        ax.set_ylabel("Carbon intensity (gCO2/kWh)")
        return self._finalise(fig, name)

    def plot_policy_comparison(
        self,
        comparison: PolicyComparison,
        name: str = "policy_comparison",
    ) -> Path:
        """Render side-by-side bar charts of carbon and mean delay per policy.

        Two subplots share the x-axis (policy name). The left panel shows
        total carbon in kgCO2; the right panel shows mean delay in hours
        (converted from ticks via ``TICKS_PER_HOUR``). Bars use the
        deterministic per-policy palette so colour is consistent across
        all cross-policy charts.

        Args:
            comparison: PolicyComparison whose reports drive the bars.
                Insertion order is preserved on the x-axis.
            name: Output filename stem.

        Returns:
            Absolute path to the written PNG.
        """
        policies = [r.summary.policy_name for r in comparison.reports]
        carbon = [r.summary.total_carbon for r in comparison.reports]
        delay_hours = [
            r.summary.mean_delay_ticks / TICKS_PER_HOUR
            for r in comparison.reports
        ]
        colours = [policy_color(p) for p in policies]

        fig, (ax_c, ax_d) = plt.subplots(1, 2, figsize=(9, 3.8))
        ax_c.bar(policies, carbon, color=colours)
        ax_c.set_ylabel("Total carbon (kgCO2)")
        ax_c.set_title("Total carbon by policy")

        ax_d.bar(policies, delay_hours, color=colours)
        ax_d.set_ylabel("Mean delay (hours)")
        ax_d.set_title("Mean delay by policy")

        fig.tight_layout()
        return self._finalise(fig, name)

    def plot_carbon_vs_delay(
        self,
        comparison: PolicyComparison,
        name: str = "carbon_vs_delay",
    ) -> Path:
        """Render a scatter of (mean delay, total carbon) per policy.

        Pareto-frontier policies are drawn as filled markers; dominated
        policies are drawn as hollow markers with the same edge colour.
        This lets a reader see both the trade-off surface and which
        policies are Pareto-optimal in one figure.

        Args:
            comparison: PolicyComparison whose reports are plotted.
            name: Output filename stem.

        Returns:
            Absolute path to the written PNG.
        """
        frontier = set(comparison.pareto_frontier())
        fig, ax = plt.subplots(figsize=(6, 4.5))
        for report in comparison.reports:
            policy_name = report.summary.policy_name
            x = report.summary.mean_delay_ticks / TICKS_PER_HOUR
            y = report.summary.total_carbon
            colour = policy_color(policy_name)
            if policy_name in frontier:
                ax.scatter(x, y, s=80, color=colour, edgecolor=colour, label=policy_name)
            else:
                ax.scatter(
                    x, y, s=80, facecolors="none", edgecolor=colour, label=policy_name
                )
        ax.set_xlabel("Mean delay (hours)")
        ax.set_ylabel("Total carbon (kgCO2)")
        ax.set_title("Carbon vs delay (Pareto frontier filled)")
        ax.legend(loc="best")
        fig.tight_layout()
        return self._finalise(fig, name)

    def plot_task_trace(
        self,
        task_results: list[TaskResult],
        max_tasks: int = 50,
        sort_by: str = "arrival",
        title: str = "Task execution trace",
        name: str = "task_trace",
    ) -> Path:
        """Render a horizontal Gantt chart of task wait and execution bars.

        Each task occupies one row. A light bar spans the wait period
        (arrival_tick to actual_start_tick); a solid bar spans the
        execution period (actual_start_tick to finish_tick). Both bars
        are coloured by ``queue_class`` so short and long tasks are
        visually distinct. When ``len(task_results) > max_tasks``, the
        list is truncated and the title is annotated with a banner
        showing the cut.

        Args:
            task_results: Per-task records to plot.
            max_tasks: Maximum number of tasks rendered; excess tasks are
                dropped after sorting.
            sort_by: One of ``"arrival"``, ``"duration"``, or ``"delay"``;
                controls row ordering.
            title: Title shown above the axes (banner is appended on
                truncation).
            name: Output filename stem.

        Returns:
            Absolute path to the written PNG.
        """
        key_funcs = {
            "arrival": lambda tr: tr.arrival_tick,
            "duration": lambda tr: tr.duration_ticks,
            "delay": lambda tr: tr.delay_ticks,
        }
        if sort_by not in key_funcs:
            raise ValueError(
                f"sort_by must be one of {list(key_funcs)}; got {sort_by!r}"
            )
        ordered, total, truncated = self._truncate_for_gantt(
            task_results, max_tasks, sort_by
        )

        fig, ax = plt.subplots(figsize=(9, max(3.5, 0.12 * len(ordered))))
        self._draw_gantt_bars(ax, ordered)
        ax.set_xlabel("Time (hours)")
        ax.set_ylabel("Task (sorted by " + sort_by + ")")
        if truncated:
            ax.set_title(f"{title} (showing {max_tasks} of {total})")
        else:
            ax.set_title(title)
        ax.invert_yaxis()
        fig.tight_layout()
        return self._finalise(fig, name)

    @staticmethod
    def _truncate_for_gantt(
        task_results: list[TaskResult], max_tasks: int, sort_by: str
    ) -> tuple[list[TaskResult], int, bool]:
        key_funcs = {
            "arrival": lambda tr: tr.arrival_tick,
            "duration": lambda tr: tr.duration_ticks,
            "delay": lambda tr: tr.delay_ticks,
        }
        if sort_by not in key_funcs:
            raise ValueError(
                f"sort_by must be one of {list(key_funcs)}; got {sort_by!r}"
            )
        ordered = sorted(task_results, key=key_funcs[sort_by])
        total = len(ordered)
        truncated = total > max_tasks
        if truncated:
            ordered = ordered[:max_tasks]
        return ordered, total, truncated

    @staticmethod
    def _draw_gantt_bars(ax: plt.Axes, ordered: list[TaskResult]) -> None:
        for row, tr in enumerate(ordered):
            colour = queue_class_color(tr.queue_class)
            wait_span = tr.actual_start_tick - tr.arrival_tick
            exec_span = tr.finish_tick - tr.actual_start_tick
            arrival_h = tr.arrival_tick / TICKS_PER_HOUR
            start_h = tr.actual_start_tick / TICKS_PER_HOUR
            if wait_span > 0:
                ax.barh(
                    row,
                    wait_span / TICKS_PER_HOUR,
                    left=arrival_h,
                    color=colour,
                    alpha=0.3,
                )
            ax.barh(
                row,
                exec_span / TICKS_PER_HOUR,
                left=start_h,
                color=colour,
                alpha=1.0,
            )

    def plot_decision_overlay(
        self,
        trace: CarbonTrace,
        task_results: list[TaskResult],
        max_tasks: int = 50,
        sort_by: str = "arrival",
        title: str = "Scheduling decision overlay",
        name: str = "decision_overlay",
    ) -> Path:
        """Render carbon intensity above task Gantt, sharing the x-axis.

        The top panel shows the same gCO2/kWh reconstruction used by
        ``plot_carbon_timeline``; the bottom panel is the task Gantt from
        ``plot_task_trace`` (subject to the same sort and truncation
        rules). Shared x-axis in hours lets a reader correlate scheduling
        choices with the intensity signal they were reacting to.

        Args:
            trace: CarbonTrace to plot in the top panel.
            task_results: Per-task records for the Gantt.
            max_tasks: Cap on rendered Gantt rows; truncation banner is
                appended to the overall title when exceeded.
            sort_by: Gantt row ordering; one of ``"arrival"``,
                ``"duration"``, ``"delay"``.
            title: Figure-level title (banner appended on truncation).
            name: Output filename stem.

        Returns:
            Absolute path to the written PNG.
        """
        ordered, total, truncated = self._truncate_for_gantt(
            task_results, max_tasks, sort_by
        )

        fig, (ax_top, ax_bot) = plt.subplots(
            2, 1, sharex=True, figsize=(9, max(5.0, 0.12 * len(ordered) + 2.0)),
            gridspec_kw={"height_ratios": [1, 3]},
        )
        intensities = trace.tick_intensities
        hours = np.arange(len(intensities)) / trace.ticks_per_hour
        g_per_kwh = intensities * trace.ticks_per_hour * 1000.0
        ax_top.plot(hours, g_per_kwh, color="#333333", linewidth=1.0)
        ax_top.set_ylabel("Carbon intensity (gCO2/kWh)")

        self._draw_gantt_bars(ax_bot, ordered)
        ax_bot.set_xlabel("Time (hours)")
        ax_bot.set_ylabel("Task (sorted by " + sort_by + ")")
        ax_bot.invert_yaxis()

        heading = (
            f"{title} (showing {max_tasks} of {total})" if truncated else title
        )
        fig.suptitle(heading)
        fig.tight_layout()
        return self._finalise(fig, name)

    def plot_decision_explainability(
        self,
        task_result: TaskResult,
        candidates: list[tuple[int, float]],
        name: str = "decision_explainability",
    ) -> Path:
        """Render a bar chart of candidate offsets versus integrated carbon.

        One bar per candidate offset in ``candidates``; the bar whose offset
        matches ``task_result.scheduled_tick - task_result.arrival_tick`` is
        drawn in the policy's colour and all other bars in a neutral grey so
        the chosen offset reads at a glance. A horizontal reference line marks
        the carbon cost of the chosen offset to ease comparison against the
        alternatives.

        Degenerate inputs are tolerated: a single-candidate list (Baseline)
        produces one bar which is, by definition, the chosen one. An empty
        list falls through to an empty axis — callers should not pass one,
        but the chart renders cleanly for defensive testing.

        Args:
            task_result: The TaskResult whose decision is being explained.
                ``task_result.scheduled_tick - task_result.arrival_tick``
                supplies the chosen offset; ``carbon_cost`` supplies the
                reference line value; ``policy_name`` selects the highlight
                colour via ``policy_color()``.
            candidates: ``(offset_ticks, integrated_carbon_kgCO2)`` pairs
                from ``LowestIntensityPolicy.scan_candidates()`` or
                ``WindowOptimalPolicy.scan_candidates()``. Order is
                preserved; duplicates are permitted.
            name: Output filename stem (no extension).

        Returns:
            Absolute path to the written PNG.
        """
        chosen_offset = task_result.scheduled_tick - task_result.arrival_tick
        offsets = [o for o, _ in candidates]
        carbons = [c for _, c in candidates]
        hours = [o / TICKS_PER_HOUR for o in offsets]
        neutral = "#bbbbbb"
        try:
            highlight = policy_color(task_result.policy_name)
        except KeyError:
            highlight = "#333333"
        colors = [highlight if o == chosen_offset else neutral for o in offsets]

        fig, ax = plt.subplots(figsize=(8, 4.0))
        if hours:
            bar_width = max((max(hours) - min(hours)) / max(len(hours), 1) * 0.8, 0.05)
        else:
            bar_width = 0.8
        ax.bar(hours, carbons, width=bar_width, color=colors, edgecolor="#444444")
        ax.axhline(
            task_result.carbon_cost,
            color=highlight,
            linewidth=0.8,
            linestyle="--",
            alpha=0.6,
            label=f"chosen carbon = {task_result.carbon_cost:.4f} kgCO2",
        )
        ax.set_xlabel("Candidate offset (hours from arrival)")
        ax.set_ylabel("Integrated carbon (kgCO2)")
        ax.set_title(
            f"Decision explainability — task {task_result.task_id} "
            f"({task_result.policy_name})"
        )
        if hours:
            ax.legend(loc="best")
        fig.tight_layout()
        return self._finalise(fig, name)

    def plot_savings_waterfall(
        self,
        baseline_results: list[TaskResult],
        policy_results: dict[str, list[TaskResult]],
        name: str = "savings_waterfall",
    ) -> Path:
        """Render cumulative carbon savings vs cumulative CPU-hours.

        For each non-baseline policy, plots a line whose x-coordinate is
        cumulative CPU-hours consumed by the workload (in baseline arrival
        order) and y-coordinate is cumulative
        ``(baseline_carbon - policy_carbon)`` in kgCO2. A policy that
        reduces carbon ends above zero; a policy that regresses ends
        below. The final y-value equals
        ``baseline.total_carbon - policy.total_carbon``.

        Args:
            baseline_results: TaskResults from the baseline run; defines
                the task ordering used on the x-axis.
            policy_results: Map of policy name to that policy's
                TaskResults. Each list must cover the same task_ids as
                ``baseline_results``.
            name: Output filename stem.

        Returns:
            Absolute path to the written PNG.

        Raises:
            KeyError: If a policy's TaskResult list is missing a task_id
                present in the baseline.
        """
        ordered = sorted(baseline_results, key=lambda tr: tr.arrival_tick)
        cpu_hours_step = np.array(
            [tr.cpus * tr.duration_ticks / TICKS_PER_HOUR for tr in ordered]
        )
        cumulative_cpu_hours = np.cumsum(cpu_hours_step)

        fig, ax = plt.subplots(figsize=(8, 4.5))
        for policy_name, results in policy_results.items():
            by_id = {tr.task_id: tr for tr in results}
            delta_step = np.array(
                [
                    base.carbon_cost - by_id[base.task_id].carbon_cost
                    for base in ordered
                ]
            )
            cumulative_savings = np.cumsum(delta_step)
            ax.plot(
                cumulative_cpu_hours,
                cumulative_savings,
                label=policy_name,
                color=policy_color(policy_name),
                linewidth=1.5,
            )
        ax.axhline(0.0, color="#888888", linewidth=0.7, linestyle=":")
        ax.set_xlabel("Cumulative CPU-hours")
        ax.set_ylabel("Cumulative savings (kgCO2)")
        ax.set_title("Carbon savings vs cumulative CPU-hours")
        ax.legend(loc="best")
        fig.tight_layout()
        return self._finalise(fig, name)
