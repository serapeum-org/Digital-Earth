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
        on = getattr(scene.plotter.renderer, "_de_depth_peeling", False)
        scene.transparency(False)
        off = getattr(scene.plotter.renderer, "_de_depth_peeling", False)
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
        on = getattr(scene.plotter.renderer, "_de_depth_of_field", False)
        scene.depth_of_field(False)
        off = getattr(scene.plotter.renderer, "_de_depth_of_field", False)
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
        on = getattr(scene.plotter.renderer, "_de_stereo", False)
        scene.stereo(False)
        off = getattr(scene.plotter.renderer, "_de_stereo", False)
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
            peeling = getattr(replacement.renderer, "_de_depth_peeling", False)
            dof = getattr(replacement.renderer, "_de_depth_of_field", False)
            assert (peeling, dof) == (True, True), (peeling, dof)
        finally:
            replacement.close()


def _changed(before, after) -> int:
    """Return how many pixels of two pictures differ visibly."""
    return int((np.abs(before.astype(int) - after.astype(int)).max(axis=-1) > 8).sum())


def _two_balls(order=("near", "far")):
    """Return a scene with the default theme: a red ball in front of a blue one, both see-through.

    Args:
        order: Which one is added first.
    """
    balls = {"near": ((0, 0, 0), "red"), "far": ((3, 9, 0), "blue")}
    built = Scene3D(off_screen=True, window_size=(300, 200), crs=4326)
    for name in order:
        center, color = balls[name]
        built.add_mesh(
            pv.Sphere(radius=5, center=center), color=color, opacity=0.6, name=name
        )
    built.view_angles(180, 12, distance=34)
    return built


@pytest.fixture
def two_balls():
    """Yield the two balls, the nearer one added first."""
    built = _two_balls()
    yield built
    built.close()


class TestEffectsWithTheDefaultTheme:
    """The default theme smooths by supersampling, under which VTK leaves these effects out (#902)."""

    def test_the_nearer_ball_is_drawn_over_the_farther_one(self):
        """Whichever was added first. Without sorting, the one added last covers the other or the two are mixed."""
        seen = {}
        for order in (("near", "far"), ("far", "near")):
            with _two_balls(order) as scene:
                shapes = []
                for hidden in order:
                    scene.set_visible(hidden, False)
                    shapes.append((scene.screenshot() < 250).any(axis=-1))
                    scene.set_visible(hidden, True)
                both = shapes[0] & shapes[1]
                before = scene.screenshot()[both].mean(axis=0)
                after = scene.transparency().screenshot()[both].mean(axis=0)
                seen[order[0]] = (before.round(), after.round())
        red, _, blue = seen["near"][1]
        assert red > blue + 40, f"(before, after) with each one first: {seen}"
        assert seen["near"][1] == pytest.approx(seen["far"][1], abs=6), seen

    @pytest.mark.parametrize("theme", [None, pv.themes.DocumentTheme()])
    @pytest.mark.parametrize("label_first", [True, False])
    def test_sorting_is_done_without_multisampling(self, theme, label_first):
        """With it, software rendering on Linux draws no see-through surface at all."""
        with Scene3D(off_screen=True, crs=4326, theme=theme) as scene:
            scene.add_mesh(pv.Sphere(), opacity=0.5, name="ball")
            steps = [lambda: scene.text(0, 0, "label"), scene.transparency]
            for step in steps if label_first else reversed(steps):
                step()
            scene.screenshot()
            assert scene.plotter.render_window.GetMultiSamples() == 0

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

    @pytest.mark.parametrize("shadows_first", [True, False])
    def test_depth_of_field_with_shadows(self, shadows_first):
        """The first picture is right already. A block that stood in the sun was black in it."""

        def picture(*effects):
            with Scene3D(off_screen=True, window_size=(120, 120)) as scene:
                scene.add_mesh(pv.Box((-3, 3, -3, 3, -1, 0)), color="white")
                scene.add_mesh(pv.Cube(center=(-1, -1, 1)), color="tan")
                scene.sun(azimuth=135, elevation=45)
                for effect in effects:
                    getattr(scene, effect)()
                first = scene.screenshot().astype(int)
                assert np.abs(first - scene.screenshot()).max() == 0
            return first

        both = ["shadows", "depth_of_field"]
        blurred = picture(*(both if shadows_first else reversed(both)))
        assert 0 < np.abs(blurred - picture("shadows")).mean() < 1

    def test_a_window_that_is_not_open_is_left_alone(self):
        """The effects are recorded for a stand-in plotter, which has none of them, and nothing is drawn in it."""

        class Window:
            """A plotter that is on the screen and refuses to draw."""

            off_screen = False

            def add_title(self, *_args, **_kwargs):
                """Take a title, which is what makes it count as a plotter."""

        with Scene3D(off_screen=True) as scene:
            scene.depth_of_field().transparency()
            scene.plotter = Window()
            assert scene._decoration["depth_of_field"]
            assert not hasattr(scene.plotter, "_de_left_ssaa")
            scene.plotter = pv.Plotter(off_screen=True)
