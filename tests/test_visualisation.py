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
