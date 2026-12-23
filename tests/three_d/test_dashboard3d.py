"""Tests for the served 3-D dashboard (digitalearth.three_d.ServeMixin.dashboard) — #730.

`show_trame` launches a server, so it is replaced by PyVista's own page builder on a server that never starts. The
page, the state and the change callbacks are therefore the real ones; only the browser is missing, and a control is
"moved" by writing the state variable the browser would write.
"""

import asyncio
import re
import time
from uuid import uuid4

import numpy as np
import pytest

pv = pytest.importorskip("pyvista")
pytest.importorskip("trame_vuetify")

from digitalearth.base.sources import get_source
from digitalearth.base.spec import Camera
from digitalearth.three_d import Scene3D


def _dem(scale=1.0):
    """Return a small ramped DEM source.

    Args:
        scale: Factor the elevations are multiplied by.

    Returns:
        The source a terrain layer is built from.
    """
    return get_source(np.add.outer(np.arange(4.0), np.arange(5.0)) * scale)


class _Page:
    """A dashboard page built without a browser, whose controls a test can move."""

    def __init__(self, viewer):
        """Hold the viewer the page was built for.

        Args:
            viewer: PyVista's viewer, with its layout already built.
        """
        self.viewer = viewer
        self.state = viewer.server.state
        self.html = viewer.layout.html
        self.refreshes = 0
        viewer.update = self._count

    def _count(self, **kwargs):
        """Count a refresh of the live view.

        Args:
            **kwargs: Ignored, as PyVista's own `update` ignores them.
        """
        self.refreshes += 1

    def keys(self, kind):
        """Return the state variables behind one kind of control, in page order.

        Args:
            kind: `"layer"`, `"exaggeration"` or `"time"`.

        Returns:
            The variable names bound with `v-model`.
        """
        found = re.findall(r'v-model(?:\.number)?="(digitalearth_\w+)"', self.html)
        return [key for key in found if f"_{kind}" in key]

    def move(self, key, value):
        """Set a control to a value, as the browser would, counting the refreshes that causes.

        Args:
            key: The state variable.
            value: Its new value.
        """
        self.refreshes = 0
        self.state[key] = value
        self.state.flush()


@pytest.fixture
def scene():
    """Yield an off-screen scene holding one terrain layer named `relief`."""
    built = Scene3D(off_screen=True)
    built.terrain(_dem(), name="relief")
    yield built
    built.close()


@pytest.fixture
def launched(monkeypatch):
    """Replace the trame launcher with PyVista's page builder, and return what it was asked for.

    Args:
        monkeypatch: pytest's patcher.

    Returns:
        A list each launch appends its keywords to.
    """
    import pyvista.trame.jupyter as trame_jupyter
    from trame.app import get_server

    calls = []

    def _build(plotter, mode=None, **kwargs):
        calls.append({"mode": mode, **kwargs})
        server = get_server(f"test-{uuid4().hex}", client_type="vue3")
        # A server that is already running, as `show_trame` leaves it, reports state changes when it is flushed.
        server.state.ready()
        return _Page(trame_jupyter.initialize(server, plotter, mode=mode, **kwargs))

    monkeypatch.setattr(trame_jupyter, "show_trame", _build)
    return calls


class TestLayers:
    """The `"layers"` control: one checkbox per layer."""

    def test_one_checkbox_per_layer(self, scene, launched):
        """A scene with one layer gets one checkbox, labelled with the layer's id."""
        page = scene.dashboard(controls=["layers"])
        assert len(page.keys("layer")) == 1
        assert ["relief"] in list(page.state.to_dict().values())

    def test_unticking_hides_the_layer_and_keeps_it(self, scene, launched):
        """An unticked layer is hidden, stays in the scene, and the live view is refreshed once."""
        page = scene.dashboard(controls=["layers"])
        page.move(page.keys("layer")[0], False)
        assert scene.layer_ids == ["relief"]
        assert not scene.actor_of("relief").GetVisibility()
        assert page.refreshes == 1

    def test_ticking_again_shows_it(self, scene, launched):
        """A layer that was unticked comes back when it is ticked."""
        page = scene.dashboard(controls=["layers"])
        key = page.keys("layer")[0]
        page.move(key, False)
        page.move(key, True)
        assert scene.actor_of("relief").GetVisibility()

    def test_a_hidden_layer_starts_unticked(self, scene, launched):
        """The checkbox reports what the scene shows when the page opens."""
        scene.set_visible("relief", False)
        page = scene.dashboard(controls=["layers"])
        assert page.state[page.keys("layer")[0]] is False

    def test_a_layer_removed_after_opening_is_ignored(self, scene, launched):
        """Moving the checkbox of a layer the scene no longer holds changes nothing."""
        page = scene.dashboard(controls=["layers"])
        scene.remove_layer("relief")
        page.move(page.keys("layer")[0], False)
        assert scene.layer_ids == []


class TestExaggeration:
    """The `"exaggeration"` control: a slider over the view's vertical scale."""

    def test_moving_it_sets_the_scene(self, scene, launched):
        """Moving the slider to 3 makes the scene's exaggeration 3."""
        page = scene.dashboard(controls=["exaggeration"])
        page.move(page.keys("exaggeration")[0], 3)
        assert scene.vertical_exaggeration == pytest.approx(3.0)
        assert page.refreshes == 1

    @pytest.mark.parametrize("start", [1.0, 0.0002, 8e-6, -2.0])
    def test_the_slider_is_a_factor_of_the_opening_scale(self, scene, launched, start):
        """The slider runs from a tenth to ten times the opening scale, in numbers Vuetify can round.

        Args:
            scene: The scene under test.
            launched: Replaces the launcher.
            start: The scene's exaggeration when the page opens. Vuetify rounds a slider to the decimals its step
                is written with, and a step of 8e-7 is written with none, so the scale itself cannot be the step.
        """
        scene.vertical_exaggeration = start
        page = scene.dashboard(controls=["exaggeration"])
        bounds = [
            float(re.search(rf'[:\s]{name}="([^"]+)"', page.html).group(1))
            for name in ("min", "max", "step")
        ]
        page.move(page.keys("exaggeration")[0], 3)
        assert bounds == [0.1, 10.0, 0.1]
        assert scene.vertical_exaggeration == pytest.approx(start * 3)

    def test_the_viewer_keeps_their_zoom(self, scene, launched):
        """The camera keeps its distance and direction, and rises with the point it looks at."""
        page = scene.dashboard(controls=["exaggeration"])
        camera = scene.plotter.camera
        camera.focal_point = (2.0, 1.5, 4.0)
        camera.position = (4.0, 4.5, 10.0)
        page.move(page.keys("exaggeration")[0], 3)
        assert tuple(camera.focal_point) == pytest.approx((2.0, 1.5, 12.0))
        assert tuple(camera.position) == pytest.approx((4.0, 4.5, 18.0))

    def test_a_parallel_view_keeps_its_zoom(self, scene, launched):
        """Under parallel projection the zoom is a scale rather than a distance, and that is kept too."""
        page = scene.dashboard(controls=["exaggeration"])
        camera = scene.plotter.camera
        camera.enable_parallel_projection()
        camera.parallel_scale = 0.5
        page.move(page.keys("exaggeration")[0], 3)
        assert camera.parallel_scale == pytest.approx(0.5)

    def test_the_camera_is_put_back_when_setting_the_scale_fails(self, scene):
        """An error partway through a move still leaves the camera where the viewer had it."""
        from digitalearth.three_d.app.controls import _camera_kept

        camera = scene.plotter.camera
        camera.position = (4.0, 4.5, 10.0)

        def _fail():
            with _camera_kept(camera):
                camera.position = (0.0, 0.0, 1.0)
                raise RuntimeError("render failed")

        with pytest.raises(RuntimeError, match="render failed"):
            _fail()
        assert tuple(camera.position) == pytest.approx((4.0, 4.5, 10.0))


class TestTime:
    """The `"time"` control: a slider that steps `frames` through `update`."""

    def test_the_first_frame_is_drawn_on_opening(self, scene, launched):
        """The page opens on frame 0, so the slider and the picture agree."""
        seen = []
        scene.dashboard(
            controls=["time"], frames=["a", "b"], update=lambda _, f: seen.append(f)
        )
        assert seen == ["a"]

    def test_moving_it_draws_that_frame_once(self, scene, launched):
        """Moving to index 2 calls `update(scene, "c")` exactly once."""
        seen = []
        page = scene.dashboard(
            controls=["time"],
            frames=iter("abc"),
            update=lambda drawn, frame: seen.append((drawn, frame)),
        )
        seen.clear()
        page.move(page.keys("time")[0], 2)
        assert seen == [(scene, "c")]
        assert page.refreshes == 1

    def test_a_layer_the_viewer_hid_stays_hidden(self, scene, launched):
        """A frame that redraws a layer does not bring back one the viewer unticked."""

        def _swap(drawn, scale):
            drawn.remove_layer("relief")
            drawn.terrain(_dem(scale), name="relief")

        page = scene.dashboard(
            controls=["layers", "time"], frames=[1.0, 2.0], update=_swap
        )
        page.move(page.keys("layer")[0], False)
        page.move(page.keys("time")[0], 1)
        assert not scene.actor_of("relief").GetVisibility()

    def test_a_layer_the_frame_hides_stays_hidden(self, scene, launched):
        """A layer `update` hides itself is left alone while its box is still ticked."""
        page = scene.dashboard(
            controls=["layers", "time"],
            frames=[True, False],
            update=lambda drawn, shown: drawn.set_visible("relief", shown),
        )
        page.move(page.keys("time")[0], 1)
        assert not scene.actor_of("relief").GetVisibility()

    @pytest.mark.parametrize("shown", [[True, False], [False, True]])
    def test_the_checkbox_follows_the_frame(self, scene, launched, shown):
        """After a frame changes a layer's visibility, its box agrees and one click changes it back.

        Args:
            scene: The scene under test.
            launched: Replaces the launcher.
            shown: Whether each frame shows the layer.
        """
        page = scene.dashboard(
            controls=["layers", "time"],
            frames=shown,
            update=lambda drawn, visible: drawn.set_visible("relief", visible),
        )
        box = page.keys("layer")[0]
        page.move(page.keys("time")[0], 1)
        assert page.state[box] is shown[1]
        page.move(box, not shown[1])
        assert bool(scene.actor_of("relief").GetVisibility()) is not shown[1]

    def test_a_frame_hiding_a_layer_is_not_the_viewer_hiding_it(self, scene, launched):
        """A layer one frame hides comes back when the next frame shows it."""
        page = scene.dashboard(
            controls=["layers", "time"],
            frames=[True, False, True],
            update=lambda drawn, visible: drawn.set_visible("relief", visible),
        )
        page.move(page.keys("time")[0], 1)
        page.move(page.keys("time")[0], 2)
        assert scene.actor_of("relief").GetVisibility()
        assert page.state[page.keys("layer")[0]] is True

    def test_a_frame_may_remove_a_layer(self, scene, launched):
        """The page still refreshes when a frame removes a layer that has a checkbox."""
        page = scene.dashboard(
            controls=["layers", "time"],
            frames=[False, True],
            update=lambda drawn, gone: drawn.remove_layer("relief") if gone else None,
        )
        page.move(page.keys("time")[0], 1)
        assert scene.layer_ids == []
        assert page.refreshes == 1

    def test_the_exaggeration_slider_follows_the_frame(self, scene, launched):
        """A frame that sets the exaggeration moves the slider with it."""
        page = scene.dashboard(
            controls=["exaggeration", "time"],
            frames=[2.0, 6.0],
            update=lambda drawn, scale: setattr(drawn, "vertical_exaggeration", scale),
        )
        page.move(page.keys("time")[0], 1)
        assert page.state[page.keys("exaggeration")[0]] == pytest.approx(3.0)
        assert scene.vertical_exaggeration == pytest.approx(6.0)


class TestPage:
    """What reaches the launcher, and how two pages behave together."""

    def test_the_first_click_keeps_the_zoom(self, scene, launched):
        """Moving any control for the first time leaves the camera where the viewer put it.

        PyVista's handler for its parallel-projection button sets the camera's distance, and a running server
        holds that handler back until something flushes the state: without help, the viewer's first click.
        """
        page = scene.dashboard()
        scene.plotter.camera.position = (4.0, 4.5, 10.0)
        page.move(page.keys("layer")[0], False)
        assert tuple(scene.plotter.camera.position) == pytest.approx((4.0, 4.5, 10.0))

    def test_defaults_and_keywords_reach_the_launcher(self, scene, launched):
        """The default page has layers and exaggeration, in `trame` mode, and forwards extra keywords."""
        page = scene.dashboard(collapse_menu=True)
        assert launched[0]["mode"] == "trame"
        assert launched[0]["collapse_menu"] is True
        assert len(page.keys("layer")) == 1
        assert len(page.keys("exaggeration")) == 1

    @pytest.mark.parametrize("parallel", [False, True])
    def test_the_page_opens_on_the_scene_camera(self, scene, launched, parallel):
        """A camera set in Python is the one the page opens with, and a first click leaves it alone.

        Args:
            scene: The scene under test.
            launched: Replaces the launcher.
            parallel: Whether the camera is orthographic, which PyVista's own button would otherwise undo.
        """
        scene.camera = Camera.look_at(
            (2.0, 1.5, 4.0),
            azimuth=45,
            elevation=30,
            distance=3.0,
            parallel=parallel,
            parallel_scale=0.5 if parallel else None,
        )
        page = scene.dashboard()
        page.move(page.keys("layer")[0], False)
        live = scene.plotter.camera
        assert live.distance == pytest.approx(3.0)
        assert bool(live.parallel_projection) is parallel
        assert page.state[page.viewer.PARALLEL] is parallel
        if parallel:
            assert live.parallel_scale == pytest.approx(0.5)

    def test_a_launcher_that_builds_no_page(self, scene, monkeypatch):
        """Whatever the launcher returns comes back, even when it never lays the controls out."""
        import pyvista.trame.jupyter as trame_jupyter

        monkeypatch.setattr(
            trame_jupyter, "show_trame", lambda plotter, **keywords: keywords["mode"]
        )
        assert scene.dashboard(mode="client") == "client"

    def test_two_scenes_do_not_share_controls(self, scene, launched):
        """Two dashboards use different state variables, since a notebook serves both from one server."""
        other = Scene3D(off_screen=True)
        other.terrain(_dem(), name="relief")
        first = scene.dashboard().keys("layer")
        second = other.dashboard().keys("layer")
        other.close()
        assert set(first).isdisjoint(second)


class TestRefusals:
    """What `dashboard()` refuses, before anything is launched."""

    @pytest.mark.parametrize(
        "keywords, message",
        [
            ({"controls": ["layer"]}, "did you mean 'layers'"),
            ({"controls": []}, "at least one control"),
            ({"controls": ["time"]}, "frames= and update="),
            ({"controls": ["time"], "frames": [1]}, "update="),
            ({"controls": ["time"], "frames": [], "update": print}, "at least one"),
            ({"frames": [1], "update": print}, "'time'"),
            ({"mode": "html"}, "did you mean|choose from"),
            ({"add_menu": False}, "add_menu"),
            ({"add_menu_items": print}, "add_menu_items"),
        ],
    )
    def test_bad_arguments_are_refused(self, scene, launched, keywords, message):
        """Each unusable argument raises a `ValueError` that names it, and no page opens.

        Args:
            scene: The scene under test.
            launched: Records launches; it must stay empty.
            keywords: The arguments passed.
            message: What the message must contain.
        """
        with pytest.raises(ValueError, match=message):
            scene.dashboard(**keywords)
        assert launched == []


async def _until(true, seconds=5.0):
    """Wait for something to become true.

    Args:
        true: Answers whether it is.
        seconds: How long to give it.
    """
    for _ in range(int(seconds / 0.01)):
        if true():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("it did not happen in time")


class TestPlaying:
    """The play button of the time slider and of the tour."""

    STOPS = [
        {"center": [1, 1], "distance": 9, "pitch": 0, "bearing": 0},
        {"center": [3, 3], "distance": 4, "duration": 300},
    ]

    @staticmethod
    def _play(page, kind, until, after=None):
        """Press play, wait, and press pause.

        Args:
            page: The page.
            kind: `"time"` or `"tour"`.
            until: Answers whether to press pause.
            after: Called while still playing, before pause is pressed.
        """
        playing = next(
            k for k in page.state.to_dict() if k.endswith(f"_{kind}_playing")
        )

        async def _press():
            page.move(playing, True)
            await _until(until)
            if after is not None:
                after()
            page.move(playing, False)
            await asyncio.sleep(0.05)

        asyncio.run(_press())
        return playing

    def test_it_steps_through_the_frames_and_starts_again(self, scene, launched):
        """Drawing each in turn, and none after pause."""
        drawn = []
        page = scene.dashboard(
            controls=["time"],
            frames="abc",
            update=lambda s, frame: drawn.append(frame),
            fps=100,
        )
        self._play(page, "time", lambda: len(drawn) >= 5)
        assert "".join(drawn).startswith("abcab")
        assert page.state[page.keys("time")[0]] == "abc".index(drawn[-1])

    def test_the_button_says_what_it_does(self, scene, launched):
        """To a screen reader, which cannot see the icon."""
        page = scene.dashboard(controls=["tour"], tour=self.STOPS)
        assert re.search(
            r""":aria-label="[^"]*'Pause ' : 'Play '[^"]*'tour'\"""", page.html
        )

    def test_a_chosen_speed_multiplies_the_rate(self, scene, launched):
        """Four times as fast covers a second of frames in a quarter of one."""
        times = []
        page = scene.dashboard(
            controls=["time"],
            frames=range(50),
            update=lambda s, frame: times.append(time.perf_counter()),
            fps=5,
        )
        speed = next(k for k in page.state.to_dict() if k.endswith("_time_speed"))
        page.move(speed, 4)
        self._play(page, "time", lambda: len(times) >= 6)
        steps = np.diff(times[1:])
        assert 0.04 < np.median(steps) < 0.12

    def test_it_stops_when_the_viewer_leaves(self, scene, launched):
        """A closed page has nobody to press pause."""
        drawn = []
        page = scene.dashboard(
            controls=["time"], frames="ab", update=lambda s, f: drawn.append(f), fps=100
        )
        leave = page.viewer.server.controller.on_client_exited
        playing = self._play(page, "time", lambda: len(drawn) > 3, after=leave)
        assert page.state[playing] is False

    def test_the_tour_flies_the_camera_and_sends_it_to_the_browser(
        self, scene, launched
    ):
        """Which renders with a camera of its own."""
        page = scene.dashboard(controls=["tour"], tour=self.STOPS)
        pushed = []
        page.viewer.push_camera = lambda **k: pushed.append(scene.camera.focal_point)
        page.move(page.keys("tour")[0], 3)
        assert scene.camera.focal_point[:2] == pytest.approx((3, 3))
        assert scene.camera.distance == pytest.approx(4)
        self._play(page, "tour", lambda: len(pushed) > 3)
        assert len({tuple(p) for p in pushed}) > 2

    @pytest.mark.parametrize(
        "wrong",
        [
            {"controls": ["tour"]},
            {"controls": ["layers"], "tour": STOPS},
            {"controls": ["layers"], "fps": 0},
        ],
    )
    def test_what_is_refused(self, scene, launched, wrong):
        """Before a page is opened."""
        with pytest.raises(ValueError, match="tour|frame rate"):
            scene.dashboard(**wrong)
        assert not launched


class TestOpacity:
    """The `"opacity"` control: a slider per value of a volume, and its colours."""

    def test_the_sliders_open_on_the_curve_and_reshape_it(self, scene, launched):
        """Moving one changes that value and leaves the others."""
        scene.volume(np.arange(125.0).reshape(5, 5, 5), name="v", opacity="linear")
        page = scene.dashboard(controls=["opacity"])
        keys = page.keys("opacity")[:5]
        assert [page.state[k] for k in keys] == pytest.approx(
            [0, 0.25, 0.5, 0.75, 1], abs=0.02
        )
        page.move(keys[0], 0.6)
        curve = scene.get_layer("v").symbology.props["opacity"]["curve"]
        assert tuple(curve[0]) == (0.0, 0.6)
        assert tuple(curve[4]) == (124.0, 1.0)
        assert scene.actor_of("v").mapper.lookup_table.values[0, -1] == 153
        page.move(page.keys("opacity_cmap")[0], "magma")
        assert scene.get_layer("v").symbology.props["cmap"] == "magma"

    def test_a_scene_without_a_volume_is_refused(self, scene, launched):
        """There would be nothing to change."""
        with pytest.raises(ValueError, match="needs a volume"):
            scene.dashboard(controls=["opacity"])

    def test_playing_keeps_what_the_viewer_chose(self, scene, launched):
        """A frame that draws the volume again does not undo it."""

        def _draw(drawn, frame):
            if "v" in drawn.layer_ids:
                drawn.remove_layer("v")
            drawn.volume(np.arange(125.0).reshape(5, 5, 5), name="v", opacity="linear")

        page = scene.dashboard(
            controls=["opacity", "time"], frames=[0, 1], update=_draw
        )
        for key in page.keys("opacity")[:5]:
            page.move(key, 0.0)
        page.move(page.keys("opacity_cmap")[0], "magma")
        page.move(page.keys("time")[0], 1)
        assert scene.actor_of("v").mapper.lookup_table.values[:, -1].max() == 0
        assert scene.get_layer("v").symbology.props["cmap"] == "magma"

    def test_a_frame_without_the_volume_is_shown(self, scene, launched):
        """And what was chosen is applied when the volume is back."""

        def _draw(drawn, frame):
            if "v" in drawn.layer_ids:
                drawn.remove_layer("v")
            if frame != 1:
                drawn.volume(np.arange(27.0).reshape(3, 3, 3), name="v")

        page = scene.dashboard(
            controls=["opacity", "time"], frames=[0, 1, 2], update=_draw
        )
        for key in page.keys("opacity")[:5]:
            page.move(key, 0.0)
        page.move(page.keys("time")[0], 1)
        assert "v" not in scene.layer_ids
        assert page.refreshes == 1
        page.move(page.keys("time")[0], 2)
        assert scene.actor_of("v").mapper.lookup_table.values[:, -1].max() == 0


class TestCutting:
    """The `"threshold"`, `"clip"` and `"slices"` controls, which work on one layer together."""

    @pytest.fixture
    def cube(self, scene):
        """Return the scene with a volume whose values rise from 0 to 63."""
        scene.volume(np.arange(64.0).reshape(4, 4, 4), name="v", cmap="magma")
        return scene

    @staticmethod
    def _copy(scene):
        """Return the mesh shown in place of the volume, or `None`."""
        actor = scene.plotter.actors.get("v-dashboard-cut")
        shown = actor is not None and actor.GetVisibility()
        return actor.mapper.dataset if shown else None

    def test_the_copy_is_changed_and_not_replaced(self, cube, launched):
        """A page the browser draws loses the colours of a copy that is made again."""
        page = cube.dashboard(controls=["threshold"])
        key = page.keys("threshold")[0]
        page.move(key, [10, 20])
        first = cube.plotter.actors["v-dashboard-cut"]
        table = first.mapper.lookup_table
        page.move(key, [0, 63])
        page.move(key, [30, 40])
        assert cube.plotter.actors["v-dashboard-cut"] is first
        assert first.mapper.lookup_table is table
        assert sorted(self._copy(cube).cell_data["field"]) == list(range(30, 41))

    def test_the_page_opens_on_the_whole_layer(self, cube, launched):
        """Until something is moved."""
        cube.dashboard(controls=["threshold", "clip", "slices"])
        assert self._copy(cube) is None
        assert cube.actor_of("v").GetVisibility()

    def test_a_threshold_keeps_a_range_of_values(self, cube, launched):
        """And hides the whole volume behind the rest."""
        page = cube.dashboard(controls=["threshold"])
        page.move(page.keys("threshold")[0], [10, 20])
        copy = self._copy(cube)
        assert sorted(copy.cell_data["field"]) == list(range(10, 21))
        assert not cube.actor_of("v").GetVisibility()
        assert page.refreshes == 1

    def test_going_back_shows_the_whole_layer_again(self, cube, launched):
        """As if nothing had been cut."""
        page = cube.dashboard(controls=["threshold"])
        key = page.keys("threshold")[0]
        page.move(key, [10, 20])
        page.move(key, [0, 63])
        assert self._copy(cube) is None
        assert cube.actor_of("v").GetVisibility()

    def test_clipping_and_a_threshold_together(self, cube, launched):
        """The western half, of the low values."""
        page = cube.dashboard(controls=["threshold", "clip"])
        page.move(page.keys("threshold")[0], [0, 15])
        page.move(page.keys("clip")[0], [0, 50])
        copy = self._copy(cube)
        assert copy.bounds[:2] == pytest.approx((0, 2))
        assert copy.bounds[4:] == pytest.approx((0, 1))

    def test_slices_are_switched_on(self, cube, launched):
        """Three planes, which move with their sliders."""
        page = cube.dashboard(controls=["slices"])
        shown, *places = page.keys("slices")
        page.move(shown, True)
        copy = self._copy(cube)
        assert 2 in np.round(copy.points[:, 0], 6)
        page.move(places[0], 25)
        copy = self._copy(cube)
        across = copy.points[np.isclose(copy.points[:, 0], 1)]
        assert np.ptp(across[:, 1]) == 4
        page.move(shown, False)
        assert self._copy(cube) is None

    def test_everything_cut_away(self, cube, launched):
        """Leaves nothing to see, and no error."""
        page = cube.dashboard(controls=["threshold", "clip"])
        page.move(page.keys("threshold")[0], [60, 63])
        page.move(page.keys("clip")[2], [0, 25])
        assert self._copy(cube) is None
        assert not cube.actor_of("v").GetVisibility()

    def test_unticking_the_layer_hides_its_cut_copy(self, cube, launched):
        """And ticking it shows the cut again."""
        page = cube.dashboard(controls=["layers", "threshold"])
        page.move(page.keys("threshold")[0], [10, 20])
        page.move(page.keys("layer")[1], False)
        assert self._copy(cube) is None
        page.move(page.keys("layer")[1], True)
        assert self._copy(cube) is not None
        assert not cube.actor_of("v").GetVisibility()

    def test_it_follows_new_colours_and_the_next_frame(self, scene, launched):
        """What the viewer chose stays."""

        def draw(scene, step):
            if "v" in scene.layer_ids:
                scene.remove_layer("v")
            scene.volume(np.arange(64.0).reshape(4, 4, 4) + step, name="v")

        page = scene.dashboard(
            controls=["time", "threshold", "opacity"], frames=[0, 5], update=draw
        )
        page.move(page.keys("threshold")[0], [10, 20])
        page.move(page.keys("opacity_cmap")[0], "magma")
        page.move(page.keys("time")[0], 1)
        copy = self._copy(scene)
        assert sorted(copy.cell_data["field"]) == list(range(10, 21))
        table = scene.plotter.actors["v-dashboard-cut"].mapper.lookup_table
        assert table.values[128, 0] > table.values[128, 1]

    def test_a_frame_without_the_layer(self, scene, launched):
        """Shows no cut copy, and no error."""

        def draw(scene, there):
            if "v" in scene.layer_ids:
                scene.remove_layer("v")
            if there:
                scene.volume(np.arange(64.0).reshape(4, 4, 4), name="v")

        page = scene.dashboard(
            controls=["time", "threshold"], frames=[True, False], update=draw
        )
        page.move(page.keys("threshold")[0], [10, 20])
        page.move(page.keys("time")[0], 1)
        assert self._copy(scene) is None

    def test_a_terrain_can_be_cut_too(self, scene, launched):
        """When there is no volume."""
        scene.terrain(_dem(), name="v")
        page = scene.dashboard(controls=["clip"])
        page.move(page.keys("clip")[0], [50, 100])
        assert self._copy(scene).bounds[:2] == pytest.approx((2, 4))

    def test_there_has_to_be_something_to_cut(self, scene, launched):
        """An empty scene has nothing."""
        scene.remove_layer("relief")
        with pytest.raises(ValueError, match="'clip' control needs"):
            scene.dashboard(controls=["clip"])
