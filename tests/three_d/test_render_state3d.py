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


def _changed(before, after) -> int:
    """Return how many pixels of two pictures differ visibly."""
    return int((np.abs(before.astype(int) - after.astype(int)).max(axis=-1) > 8).sum())


@pytest.fixture
def two_balls():
    """Yield a scene with the default theme: a red ball in front of a blue one, both see-through."""
    built = Scene3D(off_screen=True, window_size=(300, 200), crs=4326)
    for name, center, color in (
        ("near", (0, 0, 0), "red"),
        ("far", (3, 9, 0), "blue"),
    ):
        built.add_mesh(
            pv.Sphere(radius=5, center=center), color=color, opacity=0.6, name=name
        )
    built.view_angles(180, 12, distance=34)
    yield built
    built.close()


class TestEffectsWithTheDefaultTheme:
    """The default theme smooths by supersampling, under which VTK leaves these effects out (#902)."""

    def test_the_nearer_ball_is_drawn_over_the_farther_one(self, two_balls):
        """Without sorting the blue ball, which was added last, is the one that shows where they overlap."""
        before = two_balls.screenshot()
        after = two_balls.transparency().screenshot()
        red_wins = after[..., 0].astype(int) > after[..., 2].astype(int) + 60
        blue_won = before[..., 2].astype(int) > before[..., 0].astype(int)
        assert (red_wins & blue_won).sum() > 1000, "the far ball still covers the near"

    def test_hidden_lines_are_left_out(self):
        """A wireframe ball shows its back until they are."""
        with Scene3D(off_screen=True, window_size=(300, 200)) as scene:
            scene.add_mesh(pv.Sphere(), style="wireframe", color="black", name="ball")
            before = scene.screenshot()
            assert _changed(before, scene.hidden_line_removal().screenshot()) > 500

    def test_stereo_draws_the_eyes_apart(self):
        """Red is left on one side of a white cube and cyan on the other."""
        with Scene3D(off_screen=True, window_size=(300, 200)) as scene:
            for step in range(3):
                scene.add_mesh(pv.Cube(center=(0, 3 * step, 0)), color="white")
            scene.view_angles(200, 18, distance=5)
            picture = scene.stereo().screenshot().astype(int)
            red, green = picture[..., 0], picture[..., 1]
            assert (red > green + 60).sum() > 50, "no red fringe"
            assert (green > red + 60).sum() > 50, "no cyan fringe"

    @pytest.mark.parametrize("label_first", [True, False])
    def test_a_label_and_depth_of_field_do_not_give_a_black_picture(self, label_first):
        """A label changes the smoothing, and the first frame of the pass is black without the old one."""
        with Scene3D(off_screen=True, window_size=(300, 200), crs=4326) as scene:
            scene.add_mesh(pv.Cube(), color="tan", name="cube")
            steps = [lambda: scene.text(0, 0, "label"), scene.depth_of_field]
            for step in steps if label_first else reversed(steps):
                step()
            assert scene.screenshot().mean() > 100, "the picture is black"

    def test_depth_of_field_works_with_a_plain_theme_before_anything_is_drawn(self):
        """The pass is turned on when the window is built, so nothing was rendered yet."""
        with Scene3D(
            off_screen=True, window_size=(300, 200), theme=pv.themes.DocumentTheme()
        ) as scene:
            scene.depth_of_field()
            scene.add_mesh(pv.Cube(), color="tan", name="cube")
            assert scene.screenshot().mean() > 100, "the picture is black"

    def test_the_smoothing_is_changed_once(self, two_balls, monkeypatch):
        """Changing it again on each redraw would undo what a volume needs."""
        two_balls.transparency()
        calls = []
        monkeypatch.setattr(
            two_balls.plotter, "enable_anti_aliasing", lambda *a, **k: calls.append(a)
        )
        two_balls.stereo().hidden_line_removal()
        assert calls == [], calls
