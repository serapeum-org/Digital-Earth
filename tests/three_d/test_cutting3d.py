"""Cutting layers, moving the view and models, buttons and keys, and the opacity of a volume."""

import geopandas as gpd
import numpy as np
import pytest
from pyramids.dataset import Dataset, GeoReference
from shapely.geometry import Polygon

from digitalearth.base.opacity import OpacityCurve
from digitalearth.base.spec import FigureSpec
from digitalearth.three_d import Scene3D

pytest.importorskip("pyvista")

SIZE = (200, 160)


def _plain(epsg=32631):
    """Return a 1 km square of flat ground at 50 m."""
    return Dataset.from_array(
        np.full((21, 21), 50.0, "float32"),
        geo_ref=GeoReference(
            geo=(500_000.0, 50.0, 0.0, 5_001_050.0, 0.0, -50.0), epsg=epsg
        ),
    )


@pytest.fixture
def scene():
    """Yield a scene of flat ground, with its window open."""
    with Scene3D(off_screen=True, window_size=SIZE) as built:
        built.terrain(_plain(), name="ground", show_scalar_bar=False)
        built.plotter.show(auto_close=False)
        yield built


class TestCutting:
    """`clip_sphere()`, `clip_to()` and `slice_path()`."""

    @pytest.mark.parametrize(
        "inside, area", [(True, np.pi * 200**2), (False, 1e6 - np.pi * 200**2)]
    )
    def test_a_sphere_keeps_one_side(self, scene, inside, area):
        """And the layer itself is hidden, not removed."""
        actor = scene.clip_sphere("ground", radius=200, inside=inside)
        assert actor.mapper.dataset.area == pytest.approx(area, rel=0.03)
        assert not scene.actor_of("ground").GetVisibility()
        assert "ground" in scene.layer_ids

    def test_dragging_the_sphere_cuts_again(self, scene):
        """In place of the first cut."""
        scene.vertical_exaggeration = 4
        scene.clip_sphere("ground", radius=200, inside=True)
        widget = scene.plotter.sphere_widgets[-1]
        widget.SetCenter(500_000, 5_000_000, 200)
        widget.InvokeEvent("EndInteractionEvent")
        cut = scene.plotter.actors["ground-clip-sphere"]
        # A quarter of the circle lies over the corner of the ground, 25 m in from it.
        assert cut.mapper.dataset.area < np.pi * 200**2 / 3

    def test_a_catchment_is_cut_out_of_the_map(self, scene):
        """With its hole, from features in another CRS."""
        shape = Polygon(
            [
                (500_200, 5_000_200),
                (500_800, 5_000_200),
                (500_800, 5_000_800),
                (500_200, 5_000_800),
            ],
            [
                [
                    (500_400, 5_000_400),
                    (500_600, 5_000_400),
                    (500_600, 5_000_600),
                    (500_400, 5_000_600),
                ]
            ],
        )
        area = gpd.GeoDataFrame(geometry=[shape], crs=32631).to_crs(4326)
        kept = scene.clip_to("ground", area)
        assert kept.mapper.dataset.area == pytest.approx(600**2 - 200**2, rel=0.03)
        rest = scene.clip_to("ground", area, inside=False)
        assert rest.mapper.dataset.area == pytest.approx(
            1e6 - 600**2 + 200**2, rel=0.03
        )

    def test_two_areas_are_both_kept(self, scene):
        """A layer cut to several features keeps the ground in each."""
        squares = [
            Polygon(
                [
                    (x, 5_000_200),
                    (x + 200, 5_000_200),
                    (x + 200, 5_000_400),
                    (x, 5_000_400),
                ]
            )
            for x in (500_100, 500_600)
        ]
        kept = scene.clip_to("ground", gpd.GeoDataFrame(geometry=squares, crs=32631))
        assert kept.mapper.dataset.area == pytest.approx(2 * 200**2, rel=0.05)

    def test_a_fence_through_a_volume(self, scene):
        """Along the curve it is given."""
        scene.volume(np.random.default_rng(0).random((5, 6, 7)), name="cube")
        actor = scene.slice_path(
            "cube", initial_points=[(0, 2, 2), (3, 3, 2), (6, 2, 2)]
        )
        assert actor is not None
        assert not scene.actor_of("cube").GetVisibility()
        # It used to leave VTK unable to make another spline.
        section = scene.cross_section(np.ones((4, 5, 6)), [[0, 2], [5, 2]])
        assert section is not None


class TestTheWindow:
    """`navigation()`, `orientation_cube()`, `add_button()` and `on_key()`."""

    def test_the_mouse_can_move_the_view_three_ways(self, scene):
        """Each is another VTK style."""
        styles = []
        for name in ("terrain", "fly", "trackball"):
            assert scene.navigation(name) is scene
            styles.append(
                scene.plotter.iren.interactor.GetInteractorStyle().GetClassName()
            )
        assert "Flight" in styles[1]
        assert len(set(styles)) == 3
        with pytest.raises(ValueError, match="did you mean 'terrain'"):
            scene.navigation("terain")

    def test_a_terrain_view_keeps_its_horizon(self, scene):
        """However the mouse is dragged."""
        scene.look_at(500_500, 5_000_500, distance=2000, pitch=60, bearing=0, crs=32631)
        scene.navigation("terrain")
        mouse = scene.plotter.iren
        mouse._mouse_left_button_press(100, 80)
        mouse._mouse_move(150, 100)
        mouse._mouse_left_button_release(150, 100)
        camera = scene.camera
        away = np.subtract(camera.position, camera.focal_point)
        right = np.cross(camera.view_up, away)
        assert camera.azimuth != pytest.approx(180)
        assert right[2] == pytest.approx(0, abs=1e-6 * np.linalg.norm(right))

    def test_flying_moves_the_camera_forwards(self, scene):
        """Towards what it looks at."""
        scene.look_at(500_500, 5_000_500, distance=2000, pitch=60, bearing=0, crs=32631)
        scene.navigation("fly")
        style = scene.plotter.iren.interactor.GetInteractorStyle()
        assert style.GetMotionStepSize() == pytest.approx(scene.plotter.length / 500)

    def test_buttons_switch_and_stack(self, scene):
        """A click reaches the callback, and the next button is above."""
        told = []
        scene.add_button("a", lambda on: told.append(("a", on)))
        scene.add_button("b", lambda on: told.append(("b", on)), value=True)
        told.clear()
        scene.plotter.iren._mouse_left_button_click(20, 10 + 32 + 12)
        scene.plotter.iren._mouse_left_button_click(20, 20)
        assert told == [("b", False), ("a", True)]

    def test_a_key_calls_back(self, scene):
        """When it is pressed in the window."""
        told = []
        scene.on_key("n", lambda: told.append("n"))
        scene.plotter.iren.interactor.SetKeySym("n")
        scene.plotter.iren.interactor.KeyPressEvent()
        assert told == ["n"]

    def test_the_corner_axes_can_be_clicked(self, scene):
        """They are a widget, not a drawing."""
        assert scene.orientation_cube() is scene
        assert len(scene.plotter.camera_widgets) == 1


class TestMovingAModel:
    """`place_model()` and `move_model()`."""

    SHIFT = [[1.0, 0, 0, 100], [0, 1, 0, 0], [0, 0, 1, 7], [0, 0, 0, 1]]

    @pytest.fixture(params=["obj", "stl"])
    def model(self, request, tmp_path):
        """Return a file holding a unit cube, read as a scene or as one mesh."""
        import pyvista as pv

        file = tmp_path / f"cube.{request.param}"
        pv.Cube(center=(0.5, 0.5, 0.5)).triangulate().save(file)
        return str(file)

    def test_it_stays_where_it_is_put(self, model):
        """In the scene, and in a figure written down and drawn again."""
        with Scene3D(off_screen=True) as scene:
            scene.import_model(model, name="m")
            scene.place_model("m", self.SHIFT)
            assert scene.actor_of("m").GetBounds() == pytest.approx(
                (100, 101, 0, 1, 7, 8)
            )
            written = scene.figure_spec.to_dict()
            scene.place_model("m", None)
            assert scene.actor_of("m").GetBounds() == pytest.approx((0, 1, 0, 1, 0, 1))
        with Scene3D.from_figure(FigureSpec.from_dict(written)) as again:
            assert again.actor_of("m").GetBounds() == pytest.approx(
                (100, 101, 0, 1, 7, 8)
            )

    def test_letting_it_go_writes_down_where_it_is(self, model):
        """After the widget moved it."""
        told = []
        with Scene3D(off_screen=True) as scene:
            scene.import_model(model, name="m")
            scene.plotter.show(auto_close=False)
            scene.move_model("m", told.append)
            widget = scene._model_widgets["m"]
            widget._user_interact_callback(np.array(self.SHIFT))
            assert scene.actor_of("m").GetBounds()[0] == pytest.approx(100)
            widget._user_release_callback(np.array(self.SHIFT))
            assert np.allclose(
                scene.get_layer("m").symbology.props["transform"], self.SHIFT
            )
            assert np.allclose(told[0], self.SHIFT)

    def test_a_layer_of_the_map_cannot_be_moved(self, scene):
        """Its place comes from its data."""
        with pytest.raises(ValueError, match="comes from its data"):
            scene.move_model("ground")


class TestOpacity:
    """`volume(opacity=)` with a curve, and `restyle_volume()`."""

    #: A cube that is 1 on its left half and 9 on its right.
    HALVES = np.repeat([[[1.0, 9.0]]], 4, axis=0).repeat(4, axis=1).repeat(2, axis=2)

    def _ink(self, scene):
        """Return how much is drawn on the left and right half of the picture."""
        scene.view("top")
        seen = scene.plotter.screenshot(None, return_img=True)[..., :3].astype(int)
        drawn = seen.sum(axis=2) < 740
        middle = drawn.shape[1] // 2
        return drawn[:, :middle].sum(), drawn[:, middle:].sum()

    @pytest.mark.parametrize("live", [False, True])
    def test_a_curve_hides_the_values_it_says(self, live):
        """Given at the start, or to a volume that is already drawn."""
        curve = OpacityCurve([(4, 0), (5, 1)])
        with Scene3D(off_screen=True, window_size=SIZE) as scene:
            scene.volume(
                self.HALVES,
                name="v",
                opacity=1.0 if live else curve,
                show_scalar_bar=False,
            )
            if live:
                assert min(self._ink(scene)) > 500
                scene.restyle_volume("v", opacity=curve)
            left, right = self._ink(scene)
            # Half a cell either side of the step holds the values between the two.
            assert left <= right / 4
            assert right > 500

    def test_it_survives_being_written_down(self):
        """As numbers."""
        with Scene3D() as scene:
            scene.volume(self.HALVES, name="v", opacity=OpacityCurve([(4, 0), (5, 1)]))
            kept = scene.get_layer("v").symbology.to_dict()["props"]["opacity"]
            assert kept == {"curve": [[4.0, 0.0], [5.0, 1.0]]}

    def test_only_a_volume_has_one(self, scene):
        """Naming what the layer is."""
        with pytest.raises(ValueError, match="'terrain'"):
            scene.restyle_volume("ground", cmap="magma")


class TestCuttingAroundAHole:
    """No-data stays a hole in a cut copy."""

    @pytest.mark.parametrize("how", ["clip_to", "clip_sphere"])
    def test_no_ground_is_made_up(self, how):
        """The background shows through the middle, as it does before the cut."""
        heights = np.add.outer(np.arange(20.0), np.arange(20.0))
        heights[5:15, 5:15] = np.nan
        with Scene3D(off_screen=True, window_size=(200, 200)) as scene:
            scene.terrain(heights, name="t", show_scalar_bar=False)
            scene.plotter.set_background("magenta")
            if how == "clip_to":
                scene.clip_to("t", [(-9, -9), (99, -9), (99, 99), (-9, 99)])
            else:
                scene.clip_sphere("t", radius=90, inside=True)
                scene.plotter.clear_sphere_widgets()
            scene.view("top")
            seen = scene.screenshot()
        assert tuple(seen[100, 100, :3]) == (255, 0, 255)
        assert (seen[..., :3] != [255, 0, 255]).any(axis=2).mean() > 0.1
