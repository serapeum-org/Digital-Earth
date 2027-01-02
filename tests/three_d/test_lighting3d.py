"""Sun, shadows and ambient occlusion for the 3-D tier — rasterization-grade relief shading (#493).

`Scene3D.sun(azimuth, elevation)` places a directional light; `shadows()` and `ambient_occlusion()` toggle VTK's
shadow-map and SSAO passes. These cover that the sun direction reaches a single directional light, that the
passes toggle on and off (and persist across a decoration redraw), that lighting is re-applied to a plotter
swapped in, and the argument refusals — all headless.
"""

import gc

import geopandas as gpd
import numpy as np
import pytest
from matplotlib.figure import Figure
from shapely.geometry import LineString, Polygon, box

pv = pytest.importorskip("pyvista")

from vtkmodules.vtkRenderingOpenGL2 import vtkOpenGLActor  # noqa: E402

from digitalearth.base.sources import get_source  # noqa: E402
from digitalearth.three_d import Scene3D  # noqa: E402
from digitalearth.three_d.decoration.look import settle_shadows  # noqa: E402


def _relief() -> object:
    """Return a small ramped relief source to light.

    Returns:
        A `Source` built from a 6x6 ramp.
    """
    return get_source(np.add.outer(np.arange(6.0), np.arange(6.0)))


@pytest.fixture
def scene():
    """Yield an off-screen scene with relief, closed on the way out.

    Yields:
        A scene carrying a terrain so there is something to light.
    """
    built = Scene3D(off_screen=True)
    built.terrain(_relief())
    yield built
    built.close()


class TestSun:
    """`Scene3D.sun` lights the scene with one directional light."""

    def test_it_returns_self(self, scene):
        """The builder returns the scene.

        Args:
            scene: The scene under test.
        """
        assert scene.sun(azimuth=90.0, elevation=20.0) is scene, "sun must return self"

    def test_it_installs_exactly_one_directional_light(self, scene):
        """Setting a sun drops the default lights and leaves one directional light.

        Args:
            scene: The scene under test.
        """
        scene.sun(azimuth=90.0, elevation=20.0)
        lights = scene.plotter.renderer.lights
        assert len(lights) == 1, f"one sun, got {len(lights)} lights"
        assert not bool(lights[0].positional), "a sun is a directional light"

    def test_the_light_points_along_the_azimuth(self, scene):
        """A due-east, low sun sits to the east of the scene (positive x).

        Args:
            scene: The scene under test.

        Test scenario:
            Azimuth 90 is due east and x is east, so the light's position is east of the scene centre; a
            due-west sun (270) is to the west, which is what tells the direction apart from its mirror.
        """
        scene.sun(azimuth=90.0, elevation=10.0)
        east_x = scene.plotter.renderer.lights[0].position[0]
        scene.sun(azimuth=270.0, elevation=10.0)
        west_x = scene.plotter.renderer.lights[0].position[0]
        assert east_x > 0 > west_x, (east_x, west_x)

    def test_a_non_finite_angle_is_refused(self, scene):
        """A sun at NaN elevation cannot be placed.

        Args:
            scene: The scene under test.
        """
        nan = float("nan")
        with pytest.raises(ValueError, match="finite number"):
            scene.sun(azimuth=0.0, elevation=nan)


class TestShadowsAndAmbientOcclusion:
    """The shadow-map and SSAO passes toggle on and off."""

    def test_shadows_toggle_on_and_off(self, scene):
        """`shadows()` enables the pass and `shadows(False)` disables it.

        Args:
            scene: The scene under test.
        """
        scene.sun(azimuth=135.0, elevation=30.0).shadows()
        on = getattr(scene.plotter.renderer, "_de_shadows", False)
        scene.shadows(False)
        off = getattr(scene.plotter.renderer, "_de_shadows", False)
        assert (on, off) == (True, False), (on, off)

    def test_ambient_occlusion_toggles_on_and_off(self, scene):
        """`ambient_occlusion()` enables SSAO and `ambient_occlusion(False)` disables it.

        Args:
            scene: The scene under test.
        """
        scene.ambient_occlusion()
        on = getattr(scene.plotter.renderer, "_de_ssao", False)
        scene.ambient_occlusion(False)
        off = getattr(scene.plotter.renderer, "_de_ssao", False)
        assert (on, off) == (True, False), (on, off)

    def test_lighting_renders_headless(self, scene):
        """A sun with shadows and SSAO renders a non-blank frame off-screen.

        Args:
            scene: The scene under test.
        """
        scene.sun(azimuth=135.0, elevation=30.0).shadows().ambient_occlusion()
        frame = scene.screenshot()
        assert bool(frame.any()), "the lit scene rendered blank"


def _features(*shapes, **columns):
    """Return shapes as a layer in metres."""
    return gpd.GeoDataFrame(columns, geometry=list(shapes), crs=3857)


#: What no light falls on, each drawn in red, or in colours without any blue.
UNLIT = {
    "box": lambda s: s.bounding_box(color="red", line_width=4),
    "floor": lambda s: s.floor(color="red", pad=1),
    "extruded_polygons": lambda s: s.extruded_polygons(
        _features(box(2, 2, 9, 9), h=[3.0]), height="h", color="red"
    ),
    "buildings": lambda s: s.buildings(
        _features(Polygon([(2, 2, 2), (9, 2, 2), (9, 9, 2), (2, 9, 2)]), v=[1.0]),
        column="v",
        cmap="autumn",
        show_scalar_bar=False,
    ),
    "lines": lambda s: s.lines(
        _features(LineString([(1, 1), (10, 10)])), color="red", line_width=6
    ),
    "points": lambda s: s.add_mesh(
        pv.PolyData(np.random.default_rng(0).random((400, 3)) * 9),
        color="red",
        point_size=6,
    ),
    "mesh": lambda s: s.add_mesh(
        pv.Sphere(2, (5, 5, 3)), color="red", lighting=False, name="ball"
    ),
    "added to the plotter": lambda s: s.plotter.add_mesh(
        pv.Sphere(2, (5, 5, 3)), color="red", lighting=False
    ),
    "axes": lambda s: s.axes(color="red"),
    "axes with a grid": lambda s: s.axes(color="red", grid="back"),
    "axes with flat labels": lambda s: s.axes(color="red", use_2d=True),
}


def _cube() -> np.ndarray:
    """Return a cube of numbers with a block of ones in it."""
    cube = np.zeros((6, 8, 8))
    cube[2:4, 2:6, 2:6] = 1
    return cube


def _red_chart() -> Figure:
    """Return a chart that is mostly red."""
    figure = Figure(figsize=(2, 2))
    figure.add_subplot().axhspan(0, 1, color="red")
    return figure


#: What is drawn after everything solid, each in front of the slab.
DRAWN_LATER = {
    "extruded_polygons": lambda s: s.extruded_polygons(
        _features(box(2, 2, 9, 9), h=[3.0]), height="h", color="red", opacity=0.6
    ),
    "lines": lambda s: s.lines(
        _features(LineString([(1, 1), (10, 10)])),
        color="red",
        line_width=9,
        opacity=0.5,
    ),
    "mesh": lambda s: s.add_mesh(pv.Sphere(4, (5, 5, 3)), color="red", opacity=0.5),
    "volume": lambda s: s.volume(
        _cube(), cmap="autumn", show_scalar_bar=False, origin=(2, 2, 0)
    ),
    "chart": lambda s: s.chart(_red_chart(), size=(0.4, 0.4), loc=(0.3, 0.2)),
}


def _red(scene) -> int:
    """Return how many pixels of a scene are red or yellow."""
    picture = scene.screenshot().astype(int)
    return int((picture[..., 0] - picture[..., 2] > 60).sum())


def _blue(scene, by: int = 60) -> int:
    """Return how many pixels of a scene are bluer than red, by more than so much."""
    picture = scene.screenshot().astype(int)
    return int((picture[..., 2] - picture[..., 0] > by).sum())


def _axes_boxes(scene) -> int:
    """Return how many axes boxes there are in a scene."""
    drawn = scene.plotter.renderer.GetViewProps()
    every = [drawn.GetItemAsObject(i) for i in range(drawn.GetNumberOfItems())]
    return sum(bool(each.IsA("vtkCubeAxesActor")) for each in every)


class TestShadowsLeaveNothingOut:
    """VTK's shadow pass breaks the shader of what is not lit, which was then not drawn at all (#963)."""

    @pytest.fixture
    def ground(self):
        """Yield a white slab under a sun."""
        with Scene3D(off_screen=True, window_size=(300, 200), crs=3857) as built:
            built.add_mesh(pv.Box((0, 11, 0, 11, -3, -1)), color="white")
            built.sun(azimuth=135, elevation=45)
            yield built

    @pytest.mark.parametrize("shadows_first", [True, False])
    @pytest.mark.parametrize(
        "draw",
        [*UNLIT.values(), *DRAWN_LATER.values()],
        ids=[*UNLIT, *(f"{name} later" for name in DRAWN_LATER)],
    )
    def test_it_looks_as_it_does_without_them(self, ground, draw, shadows_first):
        """Whichever is asked for first, also after a picture was made."""
        if shadows_first:
            ground.shadows().screenshot()
        draw(ground)
        with_shadows = _red(ground.shadows())
        without = _red(ground.shadows(False))
        assert without > 200, "it is not in the picture either way"
        assert with_shadows == pytest.approx(without, rel=0.02)

    def test_the_line_of_a_mesh_that_has_faces_too(self, ground):
        """The faces are lit and the line is not, though they are one actor."""
        faces, line = pv.Box((4, 7, 4, 7, 0, 1)), pv.Line((0, 0, 4), (11, 11, 4))
        ground.add_mesh(faces, color="red", line_width=6, name="both")
        without_line = _red(ground.shadows())
        ground.add_mesh(faces.merge(line), color="red", line_width=6, name="both")
        assert _red(ground) > without_line + 150

    def test_the_picture_is_the_old_one_when_they_are_off_again(self, ground):
        """Nothing about the look of a layer is changed to have it drawn."""
        UNLIT["mesh"](ground)
        before = ground.screenshot()
        ground.shadows().screenshot()
        assert (ground.shadows(False).screenshot() == before).all()

    @pytest.mark.parametrize("theme", [None, pv.themes.DocumentTheme()])
    def test_they_can_be_turned_on_again(self, theme):
        """In the same window, and they fall where they fell. The default theme has a pass of its own."""
        with Scene3D(off_screen=True, window_size=(300, 200), theme=theme) as scene:
            scene.add_mesh(pv.Box((0, 11, 0, 11, -3, -1)), color="white")
            scene.add_mesh(pv.Cube(center=(5, 5, 3)), color="white")
            scene.sun(azimuth=135, elevation=45)
            without = scene.screenshot()
            first = scene.shadows().screenshot()
            assert (np.abs(first.astype(int) - without) > 20).any(axis=-1).sum() > 100
            assert (scene.shadows(False).screenshot() == without).all()
            assert (scene.shadows().screenshot() == first).all()

    @pytest.mark.parametrize(
        "effect", ["shadows", "ambient_occlusion", "depth_of_field"]
    )
    def test_nothing_is_left_behind_when_it_is_off(self, effect):
        """VTK complains about shadow maps and pictures that nobody released, once the scene is gone."""
        with pv.VtkErrorCatcher() as caught:
            with Scene3D(off_screen=True, window_size=(150, 100)) as scene:
                scene.add_mesh(pv.Cube())
                getattr(scene, effect)().screenshot()
                getattr(scene, effect)(False).screenshot()
            del scene
            gc.collect()
        assert caught.error_events == []

    @pytest.mark.parametrize("passes", ["none", "without shadows"])
    def test_passes_it_does_not_know_are_left_alone(self, passes):
        """Another version of PyVista may put them together in another way."""
        plotter = pv.Plotter(off_screen=True, window_size=(150, 100))
        plotter.add_mesh(pv.Cube(), color="tan")
        if passes != "none":
            plotter.enable_shadows()
            plotter.disable_shadows()
        before, held = plotter.screenshot(), plotter.renderer.GetPass()
        settle_shadows(plotter.renderer, True)
        plotter.render()
        after, still = plotter.screenshot(), plotter.renderer.GetPass()
        settle_shadows(plotter.renderer, False)
        plotter.close()
        assert still is held
        assert (after == before).all()

    def test_a_shader_is_changed_once(self, ground):
        """Changing it for each frame would build it again for each frame. One of the caller's is kept."""
        UNLIT["mesh"](ground)
        held = ground.actor_of("ball").GetShaderProperty()
        held.AddFragmentShaderReplacement("//VTK::Color::Impl", False, "", False)
        ground.shadows().screenshot()
        changed = held.GetMTime()
        ground.screenshot()
        assert held.GetNumberOfShaderReplacements() == 2
        assert held.GetMTime() == changed

    def test_nothing_is_seen_to_once_they_are_off(self, ground):
        """However often they were asked for."""
        ground.shadows().shadows()
        assert ground.plotter.renderer._de_unlit_watch is not None
        ground.shadows(False)
        assert ground.plotter.renderer._de_unlit_watch is None

    def test_no_shader_fails(self, ground):
        """VTK only writes that down, and goes on without the actor."""
        for draw in UNLIT.values():
            draw(ground)
        with pv.VtkErrorCatcher() as caught:
            ground.shadows().screenshot()
        assert caught.error_events == []


class TestTheAxesBoxHasNoPartInShadows:
    """Its lines failed in VTK's shadow pass as any line does, and are out of reach inside it (#973)."""

    @pytest.fixture
    def ground(self):
        """Yield a white slab with a block on it, under a sun."""
        with Scene3D(off_screen=True, window_size=(300, 200), crs=3857) as built:
            built.add_mesh(pv.Box((0, 11, 0, 11, -3, -1)), color="white")
            built.add_mesh(pv.Box((3, 8, 3, 8, -1, 3)), color="white")
            built.sun(azimuth=135, elevation=45)
            yield built

    @pytest.mark.parametrize(
        "look", [{}, {"grid": "back"}, {"use_2d": True}, {"use_3d_text": False}]
    )
    def test_it_throws_no_shadow_and_no_shader_fails(self, ground, look):
        """Nothing is darker with the box than without it, whatever is drawn of it."""
        without = ground.shadows().screenshot().astype(int)
        with pv.VtkErrorCatcher() as caught:
            with_it = ground.axes(color="red", **look).screenshot().astype(int)
        assert caught.error_events == []
        assert ((with_it < without - 30).all(axis=-1)).sum() == 0
        assert ((with_it != without).any(axis=-1)).sum() > 200, "it is not drawn"

    @pytest.mark.parametrize("box_first", [True, False])
    @pytest.mark.parametrize("layer", ["extruded_polygons", "mesh", "volume"])
    def test_it_hides_what_is_behind_it(self, ground, layer, box_first):
        """And shows through what is in front of it, as without shadows, whichever was there first."""
        ground.shadows()
        if box_first:
            ground.axes(color="blue", grid="back")
        DRAWN_LATER[layer](ground)
        if not box_first:
            ground.axes(color="blue", grid="back")
        with_shadows, without = _blue(ground), _blue(ground.shadows(False))
        assert without > 1000, "it is not in the picture either way"
        assert with_shadows == pytest.approx(without, rel=0.01)

    def test_depth_of_field_does_not_take_it_for_the_background(self, ground):
        """It blurs by distance, which the box had none of. What is blurred is no longer pure blue."""
        ground.axes(color="blue").depth_of_field()
        without = _blue(ground, by=200)
        assert _blue(ground.shadows(), by=200) == pytest.approx(without, rel=0.01)

    def test_the_picture_is_the_old_one_when_they_are_off_again(self, ground):
        """The scene makes the box anew for it, and the one from before is gone."""
        before = ground.axes(color="red").screenshot()
        ground.shadows().screenshot()
        assert (ground.shadows(False).screenshot() == before).all()
        assert _axes_boxes(ground) == 1

    def test_it_stays_when_there_is_nothing_else(self):
        """It is asked for before the data is there."""
        with Scene3D(off_screen=True, window_size=(150, 100)) as scene:
            scene.sun(azimuth=135, elevation=45).shadows().axes().screenshot()
            assert _axes_boxes(scene) == 1

    def test_it_can_be_taken_away_while_they_are_on(self, ground):
        """PyVista draws once more while it takes it out, which must not put it back."""
        without = ground.shadows().screenshot()
        ground.axes(color="red").screenshot()
        assert _axes_boxes(ground) == 1
        assert (ground.axes(False).screenshot() == without).all()
        assert _axes_boxes(ground) == 0

    def test_it_is_solid_again_on_a_plotter_of_the_callers_own(self):
        """There the box stays the same one. What was see-through before is left so."""
        plotter = pv.Plotter(off_screen=True, window_size=(150, 100))
        plotter.add_mesh(pv.Cube(), color="tan")
        box = plotter.show_bounds(color="red")
        own, line, label = (
            box.GetZAxesGridlinesProperty(),
            box.GetXAxesLinesProperty(),
            box.GetXAxesLabelProperty(),
        )
        own.SetOpacity(0.5)
        plotter.enable_shadows()
        settle_shadows(plotter.renderer, True)
        plotter.screenshot()
        during = [each.GetOpacity() for each in (own, line, label)]
        plotter.disable_shadows()
        settle_shadows(plotter.renderer, False)
        after = [each.GetOpacity() for each in (own, line, label)]
        hides = box.GetPropertyKeys().Has(vtkOpenGLActor.GLDepthMaskOverride())
        plotter.close()
        assert during[0] == 0.5
        assert max(during[1:]) < 1
        assert after == [0.5, 1, 1]
        assert not hides


class TestLightingIsViewState:
    """Lighting is re-applied to whichever plotter the scene is dressed with."""

    def test_the_sun_is_reapplied_to_a_swapped_plotter(self, scene):
        """A plotter handed to the scene after a sun is set still gets exactly one directional light.

        Args:
            scene: The scene under test.

        Test scenario:
            The sun is view state like the camera, so swapping the window must not drop it — the measured
            failure mode for the exaggeration and camera (review M7), checked here for lighting.
        """
        scene.sun(azimuth=45.0, elevation=25.0)
        replacement = pv.Plotter(off_screen=True)
        try:
            scene.plotter = replacement
            assert len(replacement.renderer.lights) == 1, (
                "the sun must follow onto the new plotter"
            )
        finally:
            replacement.close()
