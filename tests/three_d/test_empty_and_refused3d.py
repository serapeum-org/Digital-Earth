"""What the 3-D verbs do with nothing to draw, and with what they cannot use."""

import logging

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import LineString, Point, Polygon

from digitalearth.base.crs import OffLimbError
from digitalearth.three_d import Scene3D
from digitalearth.three_d.render.exporters import PlotterExporter
from digitalearth.three_d.view.navigation import camera_path

pv = pytest.importorskip("pyvista")

NOWHERE = np.full((4, 4), np.nan)
CUBE = np.ones((3, 3, 3))
FLOW = np.ones((3, 3, 3, 3))
PLACE = [[0, 0]]
WELL = LineString([(0, 0, 0), (0, 0, -9)])
SQUARE = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])


def _frame(shapes=(), **columns):
    """Return features without a CRS."""
    return gpd.GeoDataFrame(columns, geometry=list(shapes))


EMPTY = {
    "contours of nothing": lambda s: s.contours(NOWHERE),
    "contours that are not crossed": lambda s: s.contours(np.eye(4), levels=[7]),
    "a flow without values": lambda s: s.flow_texture(NOWHERE, NOWHERE),
    "slices beside the cube": lambda s: s.slices(CUBE, at=[99]),
    "no paths": lambda s: s.trajectories(_frame()),
    "no trips": lambda s: s.trips(_frame(t=[]), timestamps="t"),
    "columns of no height": lambda s: s.columns(
        _frame([Point(0, 0)]), height=0, radius=1
    ),
    "no tensors": lambda s: s.tensors(np.empty((0, 3)), np.empty((0, 3, 3))),
    "symbols of no size": lambda s: s.points([[0, 0]], size_column=[0]),
    "balls of no size": lambda s: s.point_cloud([[0, 0, 0]], size_column=[np.nan]),
    "a flow from outside the field": lambda s: s.streamlines(FLOW, seeds=[[99, 0, 0]]),
    "arrows beside the field": lambda s: s.vector_slices(FLOW, axis="x", at=[99]),
    "named paths of no length": lambda s: s.trajectories(
        _frame([LineString([(0, 0, 1), (0, 0, 1)])], rock=[["sand", "clay"]]),
        values="rock",
    ),
}

REFUSED = {
    "a trajectory without its column": (
        lambda s: s.trajectories(_frame([LineString([(0, 0), (1, 1)])]), values="v"),
        KeyError,
        "'v' is not a property",
    ),
    "columns that name none": (
        lambda s: s.curtain([(0, 0)], np.ones((2, 2)), top=1),
        ValueError,
        "curtain line must be at least two points",
    ),
    "text of nothing": (
        lambda s: s.text(0, 0, " ", solid=True, letter_height=1),
        ValueError,
        "nothing to draw",
    ),
    "an inset of itself": (lambda s: s.inset(s), ValueError, "another scene"),
    "a size without a symbol": (
        lambda s: s.points(PLACE, symbol_size=3),
        ValueError,
        "needs a symbol=",
    ),
    "a symbol of size 0": (
        lambda s: s.points(PLACE, symbol="cube", symbol_size=0),
        ValueError,
        "must be above 0",
    ),
    "sizes from a column there is not": (
        lambda s: s.points(_frame([Point(0, 0)], m=[1]), size_column="n"),
        KeyError,
        "not a property",
    ),
    "another number of sizes": (
        lambda s: s.points(PLACE, size_column=[1, 2]),
        ValueError,
        "one number per point",
    ),
    "arrows of no length": (
        lambda s: s.vector_slices(FLOW, factor=0),
        ValueError,
        "factor=",
    ),
    "a flow without a northward part": (
        lambda s: s.streamlines((CUBE, None)),
        ValueError,
        "northward",
    ),
    "splats on a line": (
        lambda s: s.gaussian_splats([0, 0, 0], 1),
        ValueError,
        "centers",
    ),
    "a width per vertex for names": (
        lambda s: s.trajectories(
            _frame([WELL], rock=[["sand", "clay"]], w=[[1, 2]]),
            values="rock",
            radius="w",
        ),
        ValueError,
        "hold for a stretch",
    ),
}


class TestNothingToDraw:
    """A layer without content is skipped, or refused by a strict scene."""

    @pytest.mark.parametrize("name", EMPTY)
    def test_it_is_skipped_with_a_word(self, name, caplog):
        """And leaves no layer behind."""
        with caplog.at_level(logging.WARNING), Scene3D(off_screen=True) as scene:
            EMPTY[name](scene)
            assert scene.layer_ids == []
        assert "nothing drawn" in caplog.text

    @pytest.mark.parametrize("name", EMPTY)
    def test_a_strict_scene_refuses_it(self, name):
        """As it does every empty layer."""
        with Scene3D(off_screen=True, strict=True) as scene:
            with pytest.raises(OffLimbError):
                EMPTY[name](scene)


class TestRefused:
    """What cannot be drawn is refused before anything is added."""

    @pytest.mark.parametrize("name", REFUSED)
    def test_it_says_why(self, name):
        """In words about what was given."""
        build, error, message = REFUSED[name]
        with Scene3D(off_screen=True) as scene:
            with pytest.raises(error, match=message):
                build(scene)
            assert scene.layer_ids == []

    @pytest.mark.parametrize(
        "area, message",
        [
            ([(0, 0), (1, 1)], "at least 3 corners"),
            (gpd.GeoDataFrame(geometry=[]), "no polygon in it"),
        ],
    )
    def test_an_area_to_cut_along(self, area, message):
        """Too few corners, or none."""
        with Scene3D(off_screen=True) as scene:
            scene.terrain(np.zeros((4, 4)), name="ground")
            with pytest.raises(ValueError, match=message):
                scene.clip_to("ground", area)
            assert scene.actor_of("ground").GetVisibility()

    def test_a_surface_to_cut_along(self):
        """Points are none."""
        with Scene3D(off_screen=True) as scene:
            scene.points(np.array([[0, 0], [5, 5]]), name="spots")
            scene.volume(CUBE, name="v")
            with pytest.raises(ValueError, match="no surface to cut along"):
                scene.clip_to("v", surface="spots")

    def test_cutting_everything_away_leaves_nothing(self):
        """No copy is drawn for a layer that lies outside."""
        with Scene3D(off_screen=True) as scene:
            scene.terrain(np.zeros((4, 4)), name="ground")
            corners = [(50, 50), (60, 50), (60, 60)]
            assert scene.clip_to("ground", corners) is None

    def test_a_layer_of_points(self, tmp_path):
        """Has no profile, no place in an `.stl`, and is written whole to the others."""
        with Scene3D(off_screen=True) as scene:
            scene.points(np.array([[0, 0], [5, 0], [5, 5]]), name="spots")
            with pytest.raises(ValueError, match="no surface to read"):
                scene.profile("spots", [(0, 0), (1, 1)])
            with pytest.raises(ValueError, match="has points and no surface"):
                scene.save(tmp_path / "x.stl")
            for suffix in (".ply", ".vtp"):
                file = scene.save(tmp_path / f"x{suffix}")
                assert pv.read(file).n_points == 3

    def test_an_exporter_this_pyvista_lacks(self, tmp_path):
        """Is named, rather than failing on an attribute."""
        exporter = PlotterExporter("export_dream")
        with Scene3D(off_screen=True) as scene:
            scene.polygons(_frame([SQUARE]))
            with pytest.raises(ValueError, match="no Plotter.export_dream"):
                exporter.write(scene, tmp_path / "x.dream")


ON_A_GLOBE = {
    "cutting along an area": (
        lambda s: s.clip_to("dots", [(0, 0), (9, 0), (9, 9)]),
        "cuts a flat map",
    ),
    "a tilted view": (lambda s: s.look_at(0, 0, pitch=30), "straight above"),
    "draping": (
        lambda s: s.lines(
            gpd.GeoDataFrame(geometry=[LineString([(0, 0), (9, 9)])], crs=4326),
            drape=True,
        ),
        "needs a terrain",
    ),
}


class TestOnAGlobe:
    """What only a flat map can do."""

    @pytest.mark.parametrize("name", ON_A_GLOBE)
    def test_it_is_refused(self, name):
        """With the reason."""
        build, message = ON_A_GLOBE[name]
        with Scene3D(off_screen=True) as scene:
            scene.globe_points([0, 90], [0, 0], name="dots")
            with pytest.raises(ValueError, match=message):
                build(scene)

    def test_what_works_there(self):
        """Distances round the sphere, a part of the grid, and turning the view where it is."""
        with Scene3D(off_screen=True) as scene:
            scene.globe_points([0, 90], [0, 0], name="dots")
            assert str(scene.measure((0, 0), (90, 0))) == "10,019 km, bearing 90°"
            scene.graticule(bbox=(0, 0, 90, 60), lon_step=30, lat_step=30, name="g")
            assert scene.mesh_of("g").bounds[0] >= -1e-6
            scene.look_at(0, 0)
            flight = camera_path(scene, [{"bearing": 90, "distance": 2}, {}])
            assert flight.at(0).distance == pytest.approx(3)


class TestLookingAround:
    """A view that names only a part of what it could."""

    def test_the_rest_stays(self):
        """The ground under the new middle is 0 beside the terrain, whatever is drawn on top."""
        with Scene3D(off_screen=True) as scene:
            scene.terrain(np.full((9, 9), 5.0), name="ground")
            scene.points(np.array([[1, 1]]), name="spot")
            scene.look_at(4, 4, crs=None, distance=20)
            assert scene.camera.focal_point == pytest.approx((4, 4, 5))
            nearer = camera_path(scene, [{"distance": 30}, {"distance": 9}]).at(0)
            assert nearer.focal_point == pytest.approx((4, 4, 5))
            assert nearer.distance == pytest.approx(30)
            scene.look_at(40, 4, crs=None)
            assert scene.camera.focal_point == pytest.approx((40, 4, 0))

    @pytest.mark.parametrize("fps", [0, float("nan")])
    def test_a_film_needs_a_rate(self, fps, tmp_path):
        """Above 0, which not-a-number is not."""
        stops = [{"distance": 10}, {"distance": 20}]
        with Scene3D(off_screen=True) as scene:
            scene.terrain(np.zeros((4, 4)))
            with pytest.raises(ValueError, match="frame rate above 0"):
                scene.tour(tmp_path / "x.gif", stops, fps=fps)


def test_a_volume_keeps_its_opacity_in_new_colours():
    """Until it is given a curve, which can be pairs of numbers."""
    with Scene3D(off_screen=True) as scene:
        scene.volume(np.arange(27.0).reshape(3, 3, 3), name="v", opacity="linear")
        scene.restyle_volume("v", cmap="magma")
        rising = scene.actor_of("v").mapper.lookup_table.values[:, -1].copy()
        scene.restyle_volume("v", opacity=[(0, 1), (26, 0)])
        falling = scene.actor_of("v").mapper.lookup_table.values[:, -1].copy()
    assert falling[0] == 255
    assert falling[-1] == 0
    assert rising[0] < rising[-1]


def test_tensors_can_be_coloured_by_something_else():
    """Such as the depth they were measured at."""
    with Scene3D(off_screen=True) as scene:
        places, stress = np.eye(3) * 9, np.stack([np.eye(3)] * 3)
        scene.tensors(places, stress, values=[1, 2, 3], name="s")
        assert tuple(scene.actor_of("s").mapper.scalar_range) == (1, 3)
