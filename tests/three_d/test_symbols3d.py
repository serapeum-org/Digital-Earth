"""Points drawn as solid symbols: `symbol=`, `symbol_size=` and `size_column=`."""

import geopandas as gpd
import numpy as np
import pytest
from pyramids.dataset import Dataset, GeoReference
from shapely.geometry import Point

from digitalearth.three_d import Scene3D

pv = pytest.importorskip("pyvista")


def _quakes(crs=None, **columns):
    """Return three places 100 apart, with a magnitude and any other columns."""
    held = {"m": [1.0, 2.0, 4.0], **columns}
    return gpd.GeoDataFrame(
        held, geometry=[Point(x, 0) for x in (0, 100, 200)], crs=crs
    )


@pytest.fixture
def scene():
    """Yield an off-screen scene."""
    with Scene3D(off_screen=True, window_size=(200, 200)) as built:
        yield built


def _sizes(mesh):
    """Return the width along x of each symbol, by feature."""
    widths = {}
    for row in np.unique(mesh.cell_data["feature"]):
        kept = mesh.extract_cells(np.flatnonzero(mesh.cell_data["feature"] == row))
        widths[int(row)] = round(float(np.ptp(kept.bounds[:2])), 2)
    return widths


class TestSizeFromAColumn:
    """`size_column=`."""

    def test_a_symbol_is_as_wide_as_its_value(self, scene):
        """Times `symbol_size`."""
        scene.points(_quakes(), size_column="m", symbol="cube", symbol_size=5, name="q")
        assert _sizes(scene.mesh_of("q")) == {0: 5.0, 1: 10.0, 2: 20.0}

    def test_spheres_that_can_be_seen_unless_told_otherwise(self, scene):
        """The largest is a share of the layer's extent."""
        scene.points(_quakes(), size_column="m", name="q")
        widths = _sizes(scene.mesh_of("q"))
        assert 4 < widths[2] < 20
        assert widths[2] / widths[0] == pytest.approx(4, rel=0.02)

    def test_numbers_can_be_given_instead(self, scene):
        """For a table without columns."""
        table = np.array([[0.0, 0], [100, 0]])
        scene.points(table, size_column=[3, 6], symbol="cube", symbol_size=1, name="q")
        assert _sizes(scene.mesh_of("q")) == {0: 3.0, 1: 6.0}

    def test_what_has_no_size_is_left_out(self, scene):
        """A missing one, zero, and one below."""
        frame = _quakes(d=[np.nan, 0.0, 3.0])
        scene.points(frame, size_column="d", symbol_size=1, name="q")
        assert set(_sizes(scene.mesh_of("q"))) == {2}

    def test_a_cloud_keeps_its_heights(self, scene):
        """An earthquake is centred where it happened."""
        table = np.array([[0.0, 0, -50], [100, 0, -10]])
        scene.point_cloud(table, size_column=[10, 20], symbol_size=1, name="c")
        assert scene.mesh_of("c").bounds[4:] == pytest.approx((-55, 0), abs=0.2)

    def test_a_cloud_takes_a_column_too(self, scene):
        """And colours by another."""
        frame = gpd.GeoDataFrame(
            {"m": [10.0, 20.0], "v": [1.0, 2.0]},
            geometry=[Point(0, 0, 0), Point(100, 0, 0)],
        )
        scene.point_cloud(
            frame, size_column="m", symbol_size=1, value_column="v", name="c"
        )
        assert _sizes(scene.mesh_of("c")) == pytest.approx({0: 10, 1: 20}, rel=0.03)
        assert set(np.unique(scene.mesh_of("c")["value"])) == {1.0, 2.0}


class TestShapes:
    """`symbol=`."""

    @pytest.mark.parametrize("symbol", ["sphere", "cube", "cone", "cylinder"])
    def test_a_named_shape_stands_on_the_ground(self, scene, symbol):
        """And is as wide and as tall as asked."""
        scene.points(_quakes(), symbol=symbol, symbol_size=10, name="q")
        mesh = scene.mesh_of("q")
        assert mesh.bounds[4:] == pytest.approx((0, 10), abs=0.01)
        assert _sizes(mesh)[0] == pytest.approx(10, abs=0.2)

    def test_a_mesh_of_your_own(self, scene):
        """In its own size, around its own origin, and written down with the layer."""
        tree = pv.Cone(center=(0, 0, 6), direction=(0, 0, 1), height=8, radius=2)
        scene.points(_quakes(), symbol=tree, name="trees")
        mesh = scene.mesh_of("trees")
        assert mesh.bounds[4:] == pytest.approx((2, 10))
        assert len(np.unique(mesh["feature"])) == 3
        kept = scene.get_layer("trees").symbology.props["symbol"]
        assert set(kept) == {"points", "faces"}

    def test_a_model_file(self, scene, tmp_path):
        """By its path, twice as large."""
        file = tmp_path / "post.stl"
        pv.Cube(bounds=(-1, 1, -1, 1, 0, 6)).triangulate().save(file)
        scene.points(_quakes(), symbol=file, symbol_size=2, name="posts")
        assert scene.mesh_of("posts").bounds[4:] == pytest.approx((0, 12))

    def test_a_model_in_parts(self, scene, tmp_path):
        """As a glTF file is read."""
        file = tmp_path / "pair.vtm"
        pv.MultiBlock([pv.Cube(), pv.Cube(center=(0, 0, 3))]).save(file)
        scene.points(_quakes(), symbol=str(file), name="pairs")
        assert scene.mesh_of("pairs").bounds[4:] == pytest.approx((-0.5, 3.5))

    def test_the_colours_follow_a_column(self, scene):
        """One class per symbol."""
        frame = _quakes(kind=["oak", "elm", "oak"])
        scene.points(
            frame,
            symbol="cone",
            symbol_size=9,
            column="kind",
            scheme="categorical",
            name="t",
        )
        mesh = scene.mesh_of("t")
        by_row = {int(r): set(mesh["value"][mesh["feature"] == r]) for r in range(3)}
        assert by_row[0] == by_row[2] != by_row[1]

    def test_what_is_refused(self, scene):
        """A shape there is not."""
        quakes = _quakes()
        with pytest.raises(ValueError, match="cylinder"):
            scene.points(quakes, symbol="cylnder")


class TestOnTheGround:
    """Where symbols stand."""

    def test_on_a_terrain(self, scene):
        """Each at the height under it."""
        rows = np.tile(np.arange(20) * 10.0, (20, 1)).astype("float32")
        hill = Dataset.from_array(
            rows, geo_ref=GeoReference(geo=(-50, 20, 0, 200, 0, -20), epsg=32631)
        )
        scene.terrain(hill)
        scene.points(
            _quakes(32631), symbol="cube", symbol_size=2, drape=True, offset=0, name="q"
        )
        mesh = scene.mesh_of("q")
        feet = [
            float(mesh.extract_cells(np.flatnonzero(mesh["feature"] == r)).bounds[4])
            for r in range(3)
        ]
        assert np.diff(feet) == pytest.approx([50, 50], abs=0.1)

    def test_on_a_globe_they_stand_outwards(self, scene):
        """With their size in radii."""
        scene.globe_points([0.0], [0.0])
        frame = gpd.GeoDataFrame(geometry=[Point(90, 0)], crs=4326)
        scene.points(frame, symbol="cone", symbol_size=0.2, offset=0, name="q")
        assert scene.mesh_of("q").bounds[2:4] == pytest.approx((1.0, 1.2), abs=0.01)

    def test_sizes_are_metres_on_a_geographic_map(self, scene):
        """In both directions."""
        frame = gpd.GeoDataFrame(geometry=[Point(5, 50)], crs=4326)
        scene.points(frame, symbol="cube", symbol_size=111_320, name="q")
        bounds = scene.mesh_of("q").bounds
        assert np.ptp(bounds[:2]) == pytest.approx(1, rel=0.01)

    def test_a_plain_marker_is_drawn_as_before(self, scene):
        """A square of some pixels."""
        scene.points(_quakes(), size=9, name="q")
        assert scene.mesh_of("q").n_points == 3
