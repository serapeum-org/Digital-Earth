"""Render-quality passes for the 3-D tier — depth peeling, depth of field, stereo (GRP-1: PV2/PV9/PV10).

`Scene3D.transparency()`, `depth_of_field()` and `stereo()` toggle the matching VTK render passes. Like the
lighting passes they are drawn view state, re-applied to whichever plotter the scene is dressed with. These
cover that each builder returns the scene, that its pass toggles on and off, and that the passes follow onto a
plotter swapped in after they were set — all headless.
"""

import numpy as np
import pytest

pv = pytest.importorskip("pyvista")

from digitalearth.base.sources import get_source  # noqa: E402
from digitalearth.three_d import Scene3D  # noqa: E402


def _relief() -> object:
    """Return a small ramped relief source.

    Returns:
        A `Source` built from a 6x6 ramp.
    """
    return get_source(np.add.outer(np.arange(6.0), np.arange(6.0)))


@pytest.fixture
def scene():
    """Yield an off-screen scene with relief, closed on the way out.

    Yields:
        A scene carrying a terrain so there is something to render.
    """
    built = Scene3D(off_screen=True)
    built.terrain(_relief())
    yield built
    built.close()


class TestTransparency:
    """`Scene3D.transparency` toggles VTK's depth-peeling pass."""

    def test_it_returns_self(self, scene):
        """The builder returns the scene.

        Args:
            scene: The scene under test.
        """
        assert scene.transparency() is scene, "transparency must return self"

    def test_it_toggles_on_and_off(self, scene):
        """`transparency()` enables depth peeling and `transparency(False)` disables it.

        Args:
            scene: The scene under test.
        """
        scene.transparency()
        on = getattr(scene.plotter, "_de_depth_peeling", False)
        scene.transparency(False)
        off = getattr(scene.plotter, "_de_depth_peeling", False)
        assert (on, off) == (True, False), (on, off)


class TestDepthOfField:
    """`Scene3D.depth_of_field` toggles VTK's depth-of-field pass."""

    def test_it_returns_self(self, scene):
        """The builder returns the scene.

        Args:
            scene: The scene under test.
        """
        assert scene.depth_of_field() is scene, "depth_of_field must return self"

    def test_it_toggles_on_and_off(self, scene):
        """`depth_of_field()` enables the pass and `depth_of_field(False)` disables it.

        Args:
            scene: The scene under test.
        """
        scene.depth_of_field()
        on = getattr(scene.plotter, "_de_depth_of_field", False)
        scene.depth_of_field(False)
        off = getattr(scene.plotter, "_de_depth_of_field", False)
        assert (on, off) == (True, False), (on, off)


class TestStereo:
    """`Scene3D.stereo` toggles VTK's stereo render."""

    def test_it_returns_self(self, scene):
        """The builder returns the scene.

        Args:
            scene: The scene under test.
        """
        assert scene.stereo() is scene, "stereo must return self"

    def test_it_toggles_on_and_off(self, scene):
        """`stereo()` enables stereo render and `stereo(False)` disables it.

        Args:
            scene: The scene under test.
        """
        scene.stereo()
        on = getattr(scene.plotter, "_de_stereo", False)
        scene.stereo(False)
        off = getattr(scene.plotter, "_de_stereo", False)
        assert (on, off) == (True, False), (on, off)


class TestRenderStateIsViewState:
    """The passes persist onto a plotter swapped in after they were set."""

    def test_the_passes_reapply_to_a_swapped_plotter(self, scene):
        """Passes set before a plotter swap are re-applied to the new plotter.

        Args:
            scene: The scene under test.

        Test scenario:
            The passes are drawn view state like the sun and the camera, so swapping the window must not drop
            them — the measured failure mode for lighting (review M7), checked here for the render passes.
        """
        scene.transparency().depth_of_field()
        replacement = pv.Plotter(off_screen=True)
        try:
            scene.plotter = replacement
            peeling = getattr(replacement, "_de_depth_peeling", False)
            dof = getattr(replacement, "_de_depth_of_field", False)
            assert (peeling, dof) == (True, True), (peeling, dof)
        finally:
            replacement.close()
