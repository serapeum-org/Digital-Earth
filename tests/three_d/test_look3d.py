"""Lamps, the sky, solid text and the inset, judged by the picture they make."""

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import Point

from digitalearth.base.spec import FigureSpec
from digitalearth.three_d import Scene3D
from digitalearth.three_d.decoration.letters import solid_letters

pytest.importorskip("pyvista")

SIZE = (240, 180)


def _seen(scene):
    """Return the picture as it is now, as numbers that can be subtracted."""
    return scene.screenshot()[..., :3].astype(int)


@pytest.fixture
def floor():
    """Yield a white floor seen from above, lit only by what a test adds."""
    with Scene3D(off_screen=True, window_size=SIZE) as scene:
        scene.terrain(np.zeros((40, 40)), scalars=None, color="white", name="floor")
        scene.view("top")
        scene.plotter.set_background("black")
        # With none at all, VTK puts a light of its own at the camera.
        scene.plotter.remove_all_lights()
        scene.light((0, 0, 1e6), color="black")
        yield scene


class TestLight:
    """`light()`."""

    def test_a_spotlight_lights_what_it_points_at(self, floor):
        """And leaves the rest dark."""
        floor.light((30, 20, 15), target=(30, 20, 0), cone=20)
        seen = _seen(floor).sum(axis=2)
        middle = seen[60:120]
        assert middle[:, 140:180].max() > 300
        assert middle[:, 40:100].max() < 60

    def test_a_bulb_lights_all_round_and_can_be_taken_away(self, floor):
        """With the lamps before it."""
        assert _seen(floor).max() == 0
        floor.light((20, 20, 30))
        floor.light((10, 10, 30))
        assert (_seen(floor) > 100).mean() > 0.1
        floor.light(None)
        lamps = [lamp for lamp in floor.plotter.renderer.lights if lamp.positional]
        assert not lamps

    def test_a_lamp_rises_with_the_relief(self, floor):
        """At five times the height, it is five times as high over it."""
        floor.light((20, 20, 30))
        floor.vertical_exaggeration = 5
        lamps = [lamp for lamp in floor.plotter.renderer.lights if lamp.positional]
        assert lamps[-1].position == (20, 20, 150)

    def test_lamps_follow_the_scene_to_another_window(self, floor):
        """And survive the sun, which starts by taking every light away."""
        import pyvista as pv

        floor.light((20, 20, 30))
        floor.sun(azimuth=90, elevation=45)
        floor.plotter = pv.Plotter(off_screen=True)
        assert sum(lamp.positional for lamp in floor.plotter.renderer.lights) == 2

    @pytest.mark.parametrize(
        "asked",
        [
            {"position": (1, 2)},
            {"position": (1, 2, 3), "cone": 20},
            {"position": (1, 2, 3), "target": (0, 0, 0), "cone": 90},
            {"position": (1, 2, 3), "intensity": 0},
        ],
    )
    def test_what_is_refused(self, asked):
        """A lamp that could not shine."""
        with Scene3D() as scene, pytest.raises(ValueError, match="light"):
            scene.light(**asked)


class TestSky:
    """`environment(show=True)`."""

    #: Red overhead, blue below the horizon, a green post in the north and a white one in the east.
    PICTURE = np.zeros((90, 180, 3), "uint8")
    PICTURE[:45, :, 0] = 255
    PICTURE[45:, :, 2] = 255
    PICTURE[20:70, 80:100] = (0, 255, 0)
    PICTURE[20:70, 125:145] = 255

    #: What is seen in each direction.
    SKY = {
        (0.2, 0, 1): (255, 0, 0),
        (0.2, 0, -1): (0, 0, 255),
        (0, 1, 0): (0, 255, 0),
        (1, 0, 0): (255, 255, 255),
        (0, -1, 0.3): (255, 0, 0),
        (-1, 0, -0.3): (0, 0, 255),
    }

    def test_it_is_the_right_way_up_and_faces_north(self):
        """Overhead is the top of the image, north its middle, and east to the right of that."""
        import pyvista as pv

        with Scene3D(off_screen=True, window_size=SIZE) as scene:
            scene.add_mesh(pv.Cube(center=(500, 500, 0)))
            scene.environment(self.PICTURE, show=True)
            for target, colour in self.SKY.items():
                scene.plotter.camera_position = [(0, 0, 0), target, (0, 0, 1)]
                middle = _seen(scene)[88:92, 118:122].reshape(-1, 3).mean(axis=0)
                assert np.abs(middle - colour).max() < 60, (target, middle)

    def test_what_a_mirror_shows_agrees_with_the_sky(self):
        """A shiny ball seen from the north shows the north."""
        import pyvista as pv

        with Scene3D(off_screen=True, window_size=SIZE) as scene:
            scene.add_mesh(pv.Sphere(), pbr=True, metallic=1.0, roughness=0.05)
            scene.plotter.remove_all_lights()
            scene.environment(self.PICTURE)
            for target, colour in self.SKY.items():
                if target[2] == 0:
                    away = tuple(3 * v for v in target)
                    scene.plotter.camera_position = [away, (0, 0, 0), (0, 0, 1)]
                    middle = _seen(scene)[88:92, 118:122].reshape(-1, 3).mean(axis=0)
                    assert (middle > middle.max() * 0.7).tolist() == [
                        c > 0 for c in colour
                    ]

    def test_it_can_be_taken_away(self):
        """With the environment, or by asking for it without the sky."""
        with Scene3D(off_screen=True, window_size=SIZE) as scene:
            scene.terrain(np.zeros((4, 4)), show_scalar_bar=False)
            scene.environment(self.PICTURE, show=True)
            assert (_seen(scene)[:10] == 255).all(axis=2).mean() < 0.5
            scene.environment(self.PICTURE)
            assert (_seen(scene)[:10] == 255).all(axis=2).all()


class TestSolidText:
    """`text(solid=True)`."""

    def test_letters_stand_on_the_ground_facing_the_reader(self):
        """Someone looking north reads from west to east."""
        with Scene3D() as scene:
            scene.text(
                5, 5, "HI", solid=True, letter_height=10, depth=2, name="t", crs=None
            )
            bounds = scene.mesh_of("t").bounds
            assert bounds[4:] == pytest.approx((0, 10), abs=0.01)
            assert np.ptp(bounds[2:4]) == pytest.approx(2)
            assert sum(bounds[:2]) / 2 == pytest.approx(5, abs=0.01)

    @pytest.mark.parametrize("bearing, along", [(0, 0), (90, 1)])
    def test_they_turn_to_a_bearing_or_lie_down(self, bearing, along):
        """The text runs across the direction someone looks in."""
        with Scene3D() as scene:
            for flat in (False, True):
                scene.text(
                    0,
                    0,
                    "WIDE",
                    solid=True,
                    letter_height=1,
                    flat=flat,
                    bearing=bearing,
                    name="t",
                    crs=None,
                )
                size = np.ptp(
                    np.reshape(scene.mesh_of(scene.layer_ids[-1]).bounds, (3, 2)),
                    axis=1,
                )
                assert size.argmax() == along
                assert size[2] == pytest.approx(0.2 if flat else 1, abs=0.02)

    def test_a_letter_keeps_its_hole(self):
        """The volume of an O is less than that of a full disc of its size."""
        with Scene3D() as scene:
            scene.text(
                0, 0, "O", solid=True, letter_height=10, depth=1, name="t", crs=None
            )
            mesh = scene.mesh_of("t")
            wide, deep, tall = np.ptp(np.reshape(mesh.bounds, (3, 2)), axis=1)
            assert deep == pytest.approx(1)
            assert 0.1 < abs(mesh.volume) / (np.pi / 4 * wide * tall) < 0.6

    def test_a_formula_is_not_its_source(self):
        """Fewer signs than were typed, and one above the others."""
        with Scene3D() as scene:
            scene.text(
                0, 0, r"$x^{2}$", solid=True, letter_height=10, name="f", crs=None
            )
            scene.text(0, 0, "x", solid=True, letter_height=10, name="x", crs=None)
            assert scene.mesh_of("f").bounds[5] > scene.mesh_of("x").bounds[5] + 2
            assert scene.mesh_of("f").split_bodies().n_blocks == 2

    @pytest.mark.parametrize(
        "text, pieces",
        [
            (r"$\sqrt{x}$", 3),
            (r"$\sqrt{ab}$", 4),
            (r"$v = \sqrt{2 g h}$", 8),
            ("o8B", 3),
        ],
    )
    def test_nothing_is_missing(self, text, pieces):
        """A root sign overlaps its bar without being a hole in it (#905)."""
        assert solid_letters(text, 10, 1).split_bodies().n_blocks == pieces

    def test_on_a_globe_they_stand_outwards(self):
        """With their feet on the sphere."""
        pytest.importorskip("geovista")
        with Scene3D() as scene:
            scene.globe_points([0.0], [0.0])
            scene.text(90, 0, "I", solid=True, letter_height=0.2, offset=0, name="t")
            assert scene.mesh_of("t").bounds[2:4] == pytest.approx((1, 1.2), abs=0.01)

    def test_a_height_is_needed(self):
        """There is no telling what size would be seen."""
        with Scene3D() as scene, pytest.raises(ValueError, match="letter_height"):
            scene.text(0, 0, "x", solid=True)

    def test_it_is_drawn_again_from_the_figure(self):
        """As every layer is."""
        with Scene3D() as scene:
            scene.text(0, 0, "x", solid=True, letter_height=3, name="t")
            written = scene.figure_spec.to_dict()
        with Scene3D.from_figure(FigureSpec.from_dict(written)) as again:
            assert again.mesh_of("t").n_cells > 10


class TestInset:
    """`inset()`."""

    @pytest.fixture
    def red(self):
        """Yield a small scene with a red square, from above."""
        import pyvista as pv

        with Scene3D(off_screen=True, window_size=SIZE) as scene:
            scene.add_mesh(pv.Plane(), color="red", lighting=False)
            scene.view("top")
            yield scene

    @pytest.mark.parametrize(
        "loc, rows, columns",
        [
            ("bottom-left", slice(120, None), slice(0, 80)),
            ("top-right", slice(0, 60), slice(160, None)),
        ],
    )
    def test_it_is_drawn_in_its_corner(self, floor, red, loc, rows, columns):
        """Without taking the picture out of the other scene."""
        floor.light((20, 20, 30))
        floor.inset(red, loc=loc, size=0.3)
        seen = _seen(floor)
        is_red = (seen[..., 0] > 200) & (seen[..., 1] < 60)
        assert is_red[rows, columns].sum() == is_red.sum() > 200
        other = _seen(red)
        assert ((other[..., 0] > 200) & (other[..., 1] < 60)).sum() > 1000

    def test_it_can_turn_with_the_camera(self, floor, red):
        """Seen edge on, a square is a line."""
        floor.inset(red, size=0.4, follow=True)

        def _red():
            seen = _seen(floor)
            return ((seen[..., 0] > 200) & (seen[..., 1] < 60)).sum()

        flat = _red()
        floor.view("front")
        assert _red() < flat / 10

    def test_it_can_be_taken_away(self, floor, red):
        """And replaced by another."""
        floor.inset(red)
        floor.inset(red, loc="top-left")
        assert floor.plotter.render_window.GetRenderers().GetNumberOfItems() <= 3
        floor.inset(None)
        seen = _seen(floor)
        assert not ((seen[..., 0] > 200) & (seen[..., 1] < 60)).any()

    @pytest.mark.parametrize("asked", [{"loc": "middle"}, {"size": 1.5}])
    def test_what_is_refused(self, floor, red, asked):
        """A corner or a size there is none of."""
        with pytest.raises(ValueError, match="inset"):
            floor.inset(red, **asked)

    def test_a_picture_of_a_scene_with_a_window_has_it_too(self, red):
        """Such a picture is taken of a copy of the scene, which used to leave its furniture behind."""
        with Scene3D(off_screen=False, window_size=SIZE) as scene:
            scene.inset(red, size=0.4)
            seen = _seen(scene)
        assert ((seen[..., 0] > 200) & (seen[..., 1] < 60)).sum() > 200

    def test_the_other_scene_can_be_closed(self, red):
        """Before this one has a window: what it showed was copied."""
        with Scene3D(off_screen=True, window_size=SIZE) as scene:
            scene.inset(red, size=0.4)
            red.close()
            scene.terrain(np.zeros((9, 9)), show_scalar_bar=False)
            seen = _seen(scene)
        assert ((seen[..., 0] > 200) & (seen[..., 1] < 60)).sum() > 200

    def test_a_lamp_follows_the_crs_of_the_first_layer(self):
        """Its metres become degrees when the scene does."""
        from pyramids.dataset import Dataset, GeoReference

        dem = Dataset.from_array(
            np.ones((9, 9), "float32"),
            geo_ref=GeoReference(geo=(5.0, 0.1, 0.0, 50.0, 0.0, -0.1), epsg=4326),
        )
        with Scene3D(off_screen=True) as scene:
            assert scene.plotter is not None
            scene.light((5.5, 49.5, 11_132))
            scene.terrain(dem)
            lamps = [q for q in scene.plotter.renderer.lights if q.positional]
            assert [round(lamp.position[2], 3) for lamp in lamps] == [0.1]

    @pytest.mark.parametrize("window", ["open", "not yet"])
    def test_a_lamp_stays_where_it_is_over_a_globe(self, window):
        """In radii, although the lamp was there first."""
        with Scene3D(off_screen=True) as scene:
            if window == "open":
                assert scene.plotter is not None
            scene.light((0, 0, 3))
            scene.globe_points([0, 90], [0, 0])
            lamps = [q for q in scene.plotter.renderer.lights if q.positional]
            assert [lamp.position for lamp in lamps] == [(0, 0, 3)]

    def test_a_volume_can_be_in_the_corner_without_a_border(self):
        """It is drawn as it is in its own scene."""
        with Scene3D(off_screen=True) as cloud:
            cloud.volume(np.ones((9, 9, 9)), opacity=[0, 1, 1], cmap="Reds")
            cloud.view("isometric")
            with Scene3D(off_screen=True, window_size=SIZE) as scene:
                scene.terrain(np.zeros((9, 9)), show_scalar_bar=False)
                plain = _seen(scene)
                scene.inset(cloud, size=0.4, border=None)
                assert (np.abs(_seen(scene) - plain) > 30).any(axis=2).sum() > 100
