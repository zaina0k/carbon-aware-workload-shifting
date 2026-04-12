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
from src.models import CarbonTrace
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
    assert policy_color("Baseline") == policy_color("Baseline")
    assert policy_color("Baseline") != policy_color("Lowest")
    for name in ("Baseline", "Lowest", "Window", "Threshold", "Hybrid"):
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
    expected = [policy_color(p) for p in ("Baseline", "Lowest", "Window")]
    got_hex = [mpl.colors.to_hex(c) for c in captured["carbon_colors"]]
    assert got_hex == expected


