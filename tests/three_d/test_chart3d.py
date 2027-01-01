"""Embed a 2-D chart in the 3-D scene (GRP-1: PV12).

`Scene3D.chart(figure)` pins a matplotlib figure — built through cleopatra, or any matplotlib figure — in a
corner of the render window as a `pyvista.ChartMPL`. Like the other furniture it is view state, added at most
once per plotter (no stacking on a redraw), and `chart(None)` takes it off. All headless.
"""

import numpy as np
import pytest

pv = pytest.importorskip("pyvista")

import matplotlib  # noqa: E402

matplotlib.use("Agg")

from digitalearth.base.sources import get_source  # noqa: E402
from digitalearth.three_d import Scene3D  # noqa: E402


def _relief() -> object:
    """Return a small ramped relief source.

    Returns:
        A `Source` built from a 6x6 ramp.
    """
    return get_source(np.add.outer(np.arange(6.0), np.arange(6.0)))


def _figure():
    """Build a tiny matplotlib line figure to embed.

    Returns:
        A matplotlib `Figure` with one line plotted.
    """
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(2, 2))
    ax.plot([0, 1, 2], [0, 1, 4])
    return fig


@pytest.fixture
def scene():
    """Yield an off-screen scene with relief, closed on the way out.

    Yields:
        A scene carrying a terrain so there is 3-D data beside the chart.
    """
    built = Scene3D(off_screen=True)
    built.terrain(_relief())
    yield built
    built.close()


def _chart_count(scene) -> int:
    """Return how many charts the scene's plotter holds.

    Args:
        scene: The scene whose renderer is counted.

    Returns:
        The number of charts on the renderer.
    """
    return len(list(scene.plotter.renderer._charts))


class TestChart:
    """`Scene3D.chart` embeds a 2-D matplotlib chart in a corner."""

    def test_it_returns_self(self, scene):
        """The builder returns the scene.

        Args:
            scene: The scene under test.
        """
        assert scene.chart(_figure()) is scene, "chart must return self"

    def test_it_adds_a_chart(self, scene):
        """Embedding a figure adds exactly one chart to the plotter.

        Args:
            scene: The scene under test.
        """
        scene.chart(_figure())
        assert _chart_count(scene) == 1, "no chart was embedded"

    def test_it_does_not_stack_on_redraw(self, scene):
        """A decoration redraw must not embed a second copy of the chart.

        Args:
            scene: The scene under test.

        Test scenario:
            A ChartMPL is bound to its plotter; the once-per-plotter guard keeps a redraw (here triggered by a
            second, unrelated decoration call) from adding a second chart.
        """
        scene.chart(_figure())
        scene.origin_axes()  # triggers a decoration redraw
        assert _chart_count(scene) == 1, "the chart stacked on a redraw"

    def test_off_removes_it(self, scene):
        """`chart(None)` removes the embedded chart.

        Args:
            scene: The scene under test.
        """
        scene.chart(_figure())
        scene.chart(None)
        assert _chart_count(scene) == 0, "chart(None) left the chart embedded"

    @pytest.mark.parametrize("off_between", [True, False])
    def test_another_one_takes_its_place(self, scene, off_between):
        """The new one is drawn, and not the old one as well.

        Args:
            scene: The scene under test.
            off_between: Whether the first is taken away before.
        """
        scene.chart(_figure())
        if off_between:
            scene.chart(None)
        scene.chart(_figure(), size=(0.5, 0.4))
        sizes = [chart.size for chart in scene.plotter.renderer._charts]
        assert sizes == [(0.5, 0.4)], sizes


def test_save_bundle_refuses_a_chart_and_names_the_decoration(tmp_path):
    """A chart holds a matplotlib figure, so a scene carrying one cannot bundle — and the message says so.

    Args:
        tmp_path: The pytest temporary directory.

    Test scenario:
        The chart figure is not JSON-serialisable, so `save_bundle` hits the decoration guard (a layerless scene
        so no earlier in-memory-source guard fires first) and refuses with the decoration-serialisation message.
    """
    scene = Scene3D(off_screen=True)
    scene.chart(_figure())
    bundle_path = str(tmp_path / "scene.zip")
    try:
        with pytest.raises(ValueError, match="decoration is not JSON-serialisable"):
            scene.save_bundle(bundle_path)
    finally:
        scene.close()


@pytest.mark.parametrize("opened", [False, True])
def test_the_chart_is_in_the_picture(opened):
    """In its corner, in a new window and in one that is open: the house theme's anti-aliasing used to leave it out."""
    from matplotlib.figure import Figure

    figure = Figure()
    figure.add_subplot().plot([0, 1], [0, 1], color="black", linewidth=5)
    with Scene3D(off_screen=True, window_size=(300, 200)) as scene:
        if opened:
            scene.plotter.show(auto_close=False)
        scene.chart(figure, size=(0.5, 0.5), loc=(0.5, 0.0))
        picture = scene.plotter.screenshot(None, return_img=True)
    corner = picture[100:, 150:, :3].sum(axis=2)
    assert (corner < 100).sum() > 50


def test_a_change_shows_in_the_next_picture():
    """Of a scene that has already been drawn: the chart comes, and goes."""
    from matplotlib.figure import Figure

    figure = Figure()
    figure.add_subplot().plot([0, 1], [0, 1], color="black", linewidth=5)

    def _ink(scene):
        corner = scene.screenshot()[100:, 150:, :3].astype(int).sum(axis=2)
        return int((corner < 100).sum())

    with Scene3D(off_screen=True, window_size=(300, 200)) as scene:
        blank = _ink(scene)
        scene.chart(figure, size=(0.5, 0.5), loc=(0.5, 0.0))
        assert _ink(scene) > blank + 50
        scene.chart(None)
        assert _ink(scene) == blank
