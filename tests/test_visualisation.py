"""Tests for the VisualisationEngine scaffold.

Covers construction, rcParams application, palette determinism, the DPI
autouse fixture behaviour, and the _finalise save path. Chart-method
tests are added in subsequent increments (5-10).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import pytest
from PIL import Image

from src.metrics import PolicyComparison
from src.models import CarbonTrace, TaskResult
from src.visualisation import (
    POLICY_COLORS,
    QUEUE_CLASS_COLORS,
    STYLE_CONFIG,
    VisualisationEngine,
    policy_color,
    queue_class_color,
)


def test_engine_creates_output_directory(tmp_path: Path) -> None:
    target = tmp_path / "charts"
    assert not target.exists()
    engine = VisualisationEngine(target)
    assert engine.output_dir == target
    assert target.is_dir()


def test_engine_applies_style_config(tmp_path: Path) -> None:
    VisualisationEngine(tmp_path)
    assert mpl.rcParams["font.family"] == ["serif"]
    assert "Times New Roman" in mpl.rcParams["font.serif"]
    assert "DejaVu Serif" in mpl.rcParams["font.serif"]
    assert mpl.rcParams["axes.grid"] is True


def test_style_config_declares_font_fallback() -> None:
    fonts = STYLE_CONFIG["font.serif"]
    assert isinstance(fonts, list)
    assert fonts[0] == "Times New Roman"
    assert fonts[1] == "DejaVu Serif"


def test_policy_color_deterministic() -> None:
    assert policy_color("baseline") == policy_color("baseline")
    assert policy_color("baseline") != policy_color("lowest")
    for name in ("baseline", "lowest", "window", "threshold", "hybrid"):
        assert policy_color(name).startswith("#")
        assert len(policy_color(name)) == 7


def test_policy_color_unknown_raises() -> None:
    with pytest.raises(KeyError):
        policy_color("Unregistered")


def test_queue_class_color_deterministic() -> None:
    for name in ("short", "long", "uniform"):
        assert queue_class_color(name).startswith("#")
        assert len(queue_class_color(name)) == 7
    assert queue_class_color("short") != queue_class_color("long")


def test_queue_class_color_unknown_raises() -> None:
    with pytest.raises(KeyError):
        queue_class_color("medium")


def test_palettes_contain_distinct_colours() -> None:
    assert len(set(POLICY_COLORS.values())) == len(POLICY_COLORS)
    assert len(set(QUEUE_CLASS_COLORS.values())) == len(QUEUE_CLASS_COLORS)


def test_finalise_writes_png_and_closes_figure(tmp_path: Path) -> None:
    engine = VisualisationEngine(tmp_path)
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    path = engine._finalise(fig, "smoke")
    assert path == tmp_path / "smoke.png"
    assert path.is_file()
    assert path.stat().st_size > 0
    assert not plt.fignum_exists(fig.number)


def test_autouse_fixture_drops_dpi_during_tests() -> None:
    assert mpl.rcParams["figure.dpi"] == 72
    assert mpl.rcParams["savefig.dpi"] == 72


def test_plot_carbon_timeline_writes_valid_png(
    tmp_path: Path, small_carbon_trace: CarbonTrace
) -> None:
    engine = VisualisationEngine(tmp_path)
    path = engine.plot_carbon_timeline(small_carbon_trace, "Synthetic 24h")
    assert path.is_file()
    with Image.open(path) as img:
        img.verify()


def test_plot_carbon_timeline_axis_labels_include_units(
    tmp_path: Path, small_carbon_trace: CarbonTrace, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, str] = {}

    def capture(self: VisualisationEngine, fig: plt.Figure, name: str) -> Path:
        ax = fig.axes[0]
        captured["xlabel"] = ax.get_xlabel()
        captured["ylabel"] = ax.get_ylabel()
        captured["title"] = ax.get_title()
        path = self.output_dir / f"{name}.png"
        fig.savefig(path)
        plt.close(fig)
        return path

    monkeypatch.setattr(VisualisationEngine, "_finalise", capture)
    engine = VisualisationEngine(tmp_path)
    engine.plot_carbon_timeline(small_carbon_trace, "Synthetic 24h")
    assert "hours" in captured["xlabel"].lower()
    assert "gCO2/kWh" in captured["ylabel"]
    assert captured["title"] == "Synthetic 24h"


def test_plot_carbon_timeline_respects_tick_range(
    tmp_path: Path, small_carbon_trace: CarbonTrace
) -> None:
    engine = VisualisationEngine(tmp_path)
    full = engine.plot_carbon_timeline(small_carbon_trace, "full", name="full")
    ticks_per_hour = small_carbon_trace.ticks_per_hour
    windowed = engine.plot_carbon_timeline(
        small_carbon_trace,
        "windowed",
        tick_range=(0, 6 * ticks_per_hour),
        name="windowed",
    )
    assert full.is_file() and windowed.is_file()
    assert full.stat().st_size != windowed.stat().st_size


def test_plot_policy_comparison_writes_valid_png(
    tmp_path: Path, small_policy_comparison: PolicyComparison
) -> None:
    engine = VisualisationEngine(tmp_path)
    path = engine.plot_policy_comparison(small_policy_comparison)
    assert path.is_file()
    assert path.stat().st_size > 0
    with Image.open(path) as img:
        img.verify()


def test_plot_policy_comparison_bar_count(
    tmp_path: Path,
    small_policy_comparison: PolicyComparison,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    def capture(self: VisualisationEngine, fig: plt.Figure, name: str) -> Path:
        captured["axes"] = list(fig.axes)
        captured["bars_per_axis"] = [len(ax.patches) for ax in fig.axes]
        path = self.output_dir / f"{name}.png"
        fig.savefig(path)
        plt.close(fig)
        return path

    monkeypatch.setattr(VisualisationEngine, "_finalise", capture)
    engine = VisualisationEngine(tmp_path)
    engine.plot_policy_comparison(small_policy_comparison)
    assert len(captured["axes"]) == 2
    assert captured["bars_per_axis"] == [3, 3]


def test_plot_policy_comparison_uses_policy_palette(
    tmp_path: Path,
    small_policy_comparison: PolicyComparison,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.visualisation import policy_color

    captured: dict[str, list[tuple]] = {}

    def capture(self: VisualisationEngine, fig: plt.Figure, name: str) -> Path:
        captured["carbon_colors"] = [p.get_facecolor() for p in fig.axes[0].patches]
        path = self.output_dir / f"{name}.png"
        fig.savefig(path)
        plt.close(fig)
        return path

    monkeypatch.setattr(VisualisationEngine, "_finalise", capture)
    engine = VisualisationEngine(tmp_path)
    engine.plot_policy_comparison(small_policy_comparison)
    expected = [policy_color(p) for p in ("baseline", "lowest", "window")]
    got_hex = [mpl.colors.to_hex(c) for c in captured["carbon_colors"]]
    assert got_hex == expected


def _count_filled_scatter_markers(fig: plt.Figure) -> int:
    filled = 0
    for coll in fig.axes[0].collections:
        facecolors = coll.get_facecolors()
        if len(facecolors) > 0 and facecolors[0][3] > 0:
            filled += 1
    return filled


def test_plot_carbon_vs_delay_frontier_marker_count(
    tmp_path: Path,
    small_policy_comparison: PolicyComparison,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, int] = {}

    def capture(self: VisualisationEngine, fig: plt.Figure, name: str) -> Path:
        captured["filled"] = _count_filled_scatter_markers(fig)
        captured["total"] = len(fig.axes[0].collections)
        path = self.output_dir / f"{name}.png"
        fig.savefig(path)
        plt.close(fig)
        return path

    monkeypatch.setattr(VisualisationEngine, "_finalise", capture)
    engine = VisualisationEngine(tmp_path)
    engine.plot_carbon_vs_delay(small_policy_comparison)
    assert captured["total"] == 3
    assert captured["filled"] == len(small_policy_comparison.pareto_frontier())


def test_plot_carbon_vs_delay_marks_dominated_hollow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.metrics import EvaluationReport
    from src.models import SimulationConfig, SimulationSummary, TaskResult, TICKS_PER_HOUR

    def make_summary(name: str, carbon: float, delay: float) -> SimulationSummary:
        cfg = SimulationConfig(
            carbon_trace_path=Path("c.csv"),
            task_trace_path=Path("t.csv"),
            carbon_start_hour=0,
            carbon_window_hours=24,
            waiting_times=(TICKS_PER_HOUR * 6,),
            policy_name=name,
            reserved_instances=10,
            allow_spot=False,
            output_dir=Path("/tmp"),
            verbose=False,
            random_seed=0,
            tick_seconds=5,
        )
        return SimulationSummary(
            total_carbon=carbon,
            total_cost=0.0,
            tasks_executed=1,
            tasks_filtered=0,
            simulation_start_tick=0,
            simulation_end_tick=1,
            mean_delay_ticks=delay,
            max_delay_ticks=int(delay),
            policy_name=name,
            config=cfg,
        )

    dummy_tr = [
        TaskResult(
            task_id=0,
            arrival_tick=0,
            scheduled_tick=0,
            actual_start_tick=0,
            finish_tick=1,
            duration_ticks=1,
            cpus=1,
            carbon_cost=0.0,
            money_cost=0.0,
            delay_ticks=0,
            policy_name="baseline",
            decision_reason="x",
            queue_class="short",
        )
    ]
    reports = [
        EvaluationReport.from_run(make_summary("baseline", 100.0, 0.0), dummy_tr),
        EvaluationReport.from_run(make_summary("lowest", 80.0, 100.0), dummy_tr),
        EvaluationReport.from_run(make_summary("threshold", 90.0, 200.0), dummy_tr),
    ]
    comparison = PolicyComparison(reports=reports, baseline_policy_name="baseline")
    assert "threshold" not in comparison.pareto_frontier()

    captured: dict[str, int] = {}

    def capture(self: VisualisationEngine, fig: plt.Figure, name: str) -> Path:
        captured["filled"] = _count_filled_scatter_markers(fig)
        path = self.output_dir / f"{name}.png"
        fig.savefig(path)
        plt.close(fig)
        return path

    monkeypatch.setattr(VisualisationEngine, "_finalise", capture)
    engine = VisualisationEngine(tmp_path)
    engine.plot_carbon_vs_delay(comparison)
    assert captured["filled"] == 2


def test_plot_carbon_vs_delay_writes_valid_png(
    tmp_path: Path, small_policy_comparison: PolicyComparison
) -> None:
    engine = VisualisationEngine(tmp_path)
    path = engine.plot_carbon_vs_delay(small_policy_comparison)
    assert path.is_file()
    with Image.open(path) as img:
        img.verify()


def test_plot_task_trace_renders_50_tasks(
    tmp_path: Path, many_task_results
) -> None:
    engine = VisualisationEngine(tmp_path)
    subset = many_task_results[:50]
    path = engine.plot_task_trace(subset, max_tasks=50)
    assert path.is_file()
    with Image.open(path) as img:
        img.verify()


def test_plot_task_trace_banner_when_truncated(
    tmp_path: Path, many_task_results, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, str] = {}

    def capture(self: VisualisationEngine, fig: plt.Figure, name: str) -> Path:
        captured["title"] = fig.axes[0].get_title()
        path = self.output_dir / f"{name}.png"
        fig.savefig(path)
        plt.close(fig)
        return path

    monkeypatch.setattr(VisualisationEngine, "_finalise", capture)
    engine = VisualisationEngine(tmp_path)
    engine.plot_task_trace(many_task_results, max_tasks=50)
    assert "50 of 60" in captured["title"]


def test_plot_task_trace_no_banner_when_under_max(
    tmp_path: Path, many_task_results, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, str] = {}

    def capture(self: VisualisationEngine, fig: plt.Figure, name: str) -> Path:
        captured["title"] = fig.axes[0].get_title()
        path = self.output_dir / f"{name}.png"
        fig.savefig(path)
        plt.close(fig)
        return path

    monkeypatch.setattr(VisualisationEngine, "_finalise", capture)
    engine = VisualisationEngine(tmp_path)
    engine.plot_task_trace(many_task_results[:30], max_tasks=50)
    assert "of" not in captured["title"]


def test_plot_task_trace_rejects_unknown_sort_key(
    tmp_path: Path, many_task_results
) -> None:
    engine = VisualisationEngine(tmp_path)
    with pytest.raises(ValueError):
        engine.plot_task_trace(many_task_results, sort_by="carbon")


def test_plot_decision_overlay_two_axes_shared_x(
    tmp_path: Path,
    small_carbon_trace: CarbonTrace,
    many_task_results,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    def capture(self: VisualisationEngine, fig: plt.Figure, name: str) -> Path:
        axes = fig.axes
        captured["axis_count"] = len(axes)
        captured["top_ylabel"] = axes[0].get_ylabel()
        captured["bot_ylabel"] = axes[1].get_ylabel()
        captured["bot_xlabel"] = axes[1].get_xlabel()
        captured["shared_x"] = axes[0].get_shared_x_axes().joined(axes[0], axes[1])
        path = self.output_dir / f"{name}.png"
        fig.savefig(path)
        plt.close(fig)
        return path

    monkeypatch.setattr(VisualisationEngine, "_finalise", capture)
    engine = VisualisationEngine(tmp_path)
    engine.plot_decision_overlay(
        small_carbon_trace, many_task_results[:20], max_tasks=50
    )
    assert captured["axis_count"] == 2
    assert "gCO2/kWh" in captured["top_ylabel"]
    assert captured["top_ylabel"] != captured["bot_ylabel"]
    assert "hours" in captured["bot_xlabel"].lower()
    assert captured["shared_x"] is True


def test_plot_decision_overlay_writes_valid_png(
    tmp_path: Path, small_carbon_trace: CarbonTrace, many_task_results
) -> None:
    engine = VisualisationEngine(tmp_path)
    path = engine.plot_decision_overlay(
        small_carbon_trace, many_task_results[:30], max_tasks=50
    )
    assert path.is_file()
    with Image.open(path) as img:
        img.verify()


def _build_task_results(
    policy: str, carbon_per_task: list[float]
) -> list:
    from src.models import TaskResult

    out = []
    for i, c in enumerate(carbon_per_task):
        out.append(
            TaskResult(
                task_id=i,
                arrival_tick=i * 100,
                scheduled_tick=i * 100,
                actual_start_tick=i * 100,
                finish_tick=i * 100 + 1000,
                duration_ticks=1000,
                cpus=2,
                carbon_cost=c,
                money_cost=0.0,
                delay_ticks=0,
                policy_name=policy,
                decision_reason="x",
                queue_class="short",
            )
        )
    return out


def test_plot_savings_waterfall_final_y_matches_delta(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.metrics import EvaluationReport
    from src.models import (
        SimulationConfig,
        SimulationSummary,
        TICKS_PER_HOUR,
    )

    baseline = _build_task_results("baseline", [1.0, 2.0, 3.0, 4.0, 5.0])
    lowest = _build_task_results("lowest", [0.8, 1.6, 2.4, 3.2, 4.0])

    def make_summary(name: str, total: float) -> SimulationSummary:
        cfg = SimulationConfig(
            carbon_trace_path=Path("c.csv"),
            task_trace_path=Path("t.csv"),
            carbon_start_hour=0,
            carbon_window_hours=24,
            waiting_times=(TICKS_PER_HOUR * 6,),
            policy_name=name,
            reserved_instances=10,
            allow_spot=False,
            output_dir=Path("/tmp"),
            verbose=False,
            random_seed=0,
            tick_seconds=5,
        )
        return SimulationSummary(
            total_carbon=total,
            total_cost=0.0,
            tasks_executed=5,
            tasks_filtered=0,
            simulation_start_tick=0,
            simulation_end_tick=5000,
            mean_delay_ticks=0.0,
            max_delay_ticks=0,
            policy_name=name,
            config=cfg,
        )

    comparison = PolicyComparison(
        reports=[
            EvaluationReport.from_run(make_summary("baseline", 15.0), baseline),
            EvaluationReport.from_run(make_summary("lowest", 12.0), lowest),
        ],
        baseline_policy_name="baseline",
    )
    expected_savings = -comparison.carbon_delta_vs_baseline("lowest")[0]

    captured: dict[str, float] = {}

    def capture(self: VisualisationEngine, fig: plt.Figure, name: str) -> Path:
        line = fig.axes[0].lines[0]
        captured["final_y"] = float(line.get_ydata()[-1])
        captured["final_x"] = float(line.get_xdata()[-1])
        path = self.output_dir / f"{name}.png"
        fig.savefig(path)
        plt.close(fig)
        return path

    monkeypatch.setattr(VisualisationEngine, "_finalise", capture)
    engine = VisualisationEngine(tmp_path)
    engine.plot_savings_waterfall(baseline, {"lowest": lowest})
    assert abs(captured["final_y"] - expected_savings) < 1e-6
    expected_cpu_hours = sum(
        tr.cpus * tr.duration_ticks / TICKS_PER_HOUR for tr in baseline
    )
    assert abs(captured["final_x"] - expected_cpu_hours) < 1e-6


def test_plot_savings_waterfall_writes_valid_png(tmp_path: Path) -> None:
    baseline = _build_task_results("baseline", [1.0, 2.0, 3.0])
    lowest = _build_task_results("lowest", [0.5, 1.5, 2.5])
    window = _build_task_results("window", [0.3, 1.0, 2.0])
    engine = VisualisationEngine(tmp_path)
    path = engine.plot_savings_waterfall(
        baseline, {"lowest": lowest, "window": window}
    )
    assert path.is_file()
    with Image.open(path) as img:
        img.verify()


def test_plot_decision_overlay_truncation_banner(
    tmp_path: Path,
    small_carbon_trace: CarbonTrace,
    many_task_results,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, str] = {}

    def capture(self: VisualisationEngine, fig: plt.Figure, name: str) -> Path:
        captured["suptitle"] = fig._suptitle.get_text() if fig._suptitle else ""
        path = self.output_dir / f"{name}.png"
        fig.savefig(path)
        plt.close(fig)
        return path

    monkeypatch.setattr(VisualisationEngine, "_finalise", capture)
    engine = VisualisationEngine(tmp_path)
    engine.plot_decision_overlay(
        small_carbon_trace, many_task_results, max_tasks=50
    )
    assert "50 of 60" in captured["suptitle"]





# ---------------------------------------------------------------------------
# plot_decision_explainability (chart 7)
# ---------------------------------------------------------------------------


def _explain_result(task_id: int = 42, scheduled_offset: int = 720, carbon: float = 1.5, policy_name: str = "window") -> TaskResult:
    return TaskResult(
        task_id=task_id,
        arrival_tick=0,
        scheduled_tick=scheduled_offset,
        actual_start_tick=scheduled_offset,
        finish_tick=scheduled_offset + 600,
        duration_ticks=600,
        cpus=2,
        carbon_cost=carbon,
        money_cost=0.0,
        delay_ticks=scheduled_offset,
        policy_name=policy_name,
        decision_reason="test reason",
        queue_class="uniform",
        candidates_evaluated=3,
        best_alternative_carbon=1.7,
    )


def test_plot_decision_explainability_writes_valid_png(tmp_path: Path) -> None:
    engine = VisualisationEngine(tmp_path)
    candidates = [(0, 2.0), (720, 1.5), (1440, 1.8)]
    path = engine.plot_decision_explainability(_explain_result(), candidates)
    assert path.is_file() and path.stat().st_size > 0
    with Image.open(path) as img:
        img.verify()


def test_plot_decision_explainability_highlights_chosen_bar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, list] = {}

    def capture(self: VisualisationEngine, fig: plt.Figure, name: str) -> Path:
        ax = fig.axes[0]
        captured["colors"] = [bar.get_facecolor() for bar in ax.patches]
        path = self.output_dir / f"{name}.png"
        fig.savefig(path)
        plt.close(fig)
        return path

    monkeypatch.setattr(VisualisationEngine, "_finalise", capture)
    engine = VisualisationEngine(tmp_path)
    candidates = [(0, 2.0), (720, 1.5), (1440, 1.8)]
    engine.plot_decision_explainability(
        _explain_result(scheduled_offset=720, policy_name="window"),
        candidates,
    )
    colors = captured["colors"]
    assert len(colors) == 3
    assert colors[1] != colors[0]
    assert colors[0] == colors[2]


def test_plot_decision_explainability_single_candidate_degenerate(
    tmp_path: Path,
) -> None:
    """Baseline-shaped input (single candidate) still renders cleanly."""
    engine = VisualisationEngine(tmp_path)
    candidates = [(0, 0.9)]
    path = engine.plot_decision_explainability(
        _explain_result(scheduled_offset=0, policy_name="baseline", carbon=0.9),
        candidates,
    )
    with Image.open(path) as img:
        img.verify()
