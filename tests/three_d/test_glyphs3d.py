"""Tubes, columns, ellipsoids and vector glyphs: where each stands, how big it is, and what it is coloured by."""

import geopandas as gpd
import numpy as np
import pytest
from pyramids.dataset import Dataset, GeoReference
from shapely.geometry import LineString, MultiLineString, Point

from digitalearth.three_d import Scene3D

pytest.importorskip("pyvista")

HOLE = LineString([(0, 0, 0), (0, 0, -50), (0, 0, -50), (0, 0, -120)])


def _towns(crs=32631):
    """Return three towns, one without a population."""
    return gpd.GeoDataFrame(
        {"pop": [300.0, np.nan, -90.0], "zone": ["a", "b", "a"]},
        geometry=[Point(100, 100), Point(500, 100), Point(900, 100)],
        crs=crs,
    )


class TestTrajectories:
    """`trajectories()`."""

    def test_a_borehole_carries_its_log_from_top_to_bottom(self):
        """Each vertex keeps its own reading, past a repeated vertex."""
        wells = gpd.GeoDataFrame({"g": [[20.0, 80.0, 80.0, 45.0]]}, geometry=[HOLE])
        with Scene3D() as scene:
            scene.trajectories(wells, values="g", radius=2, name="w")
            tube = scene.mesh_of("w")
            depth = np.asarray(tube.points)[:, 2]
            assert set(tube["g"][np.isclose(depth, -120)]) == {45}
            assert set(tube["g"][np.isclose(depth, 0)]) == {20}
            assert tube.bounds[:2] == pytest.approx((-2, 2), abs=0.1)

    def test_a_path_in_parts_shares_its_values_out(self):
        """In the order of its vertices."""
        broken = MultiLineString([[(0, 0, 0), (1, 0, 0)], [(5, 0, 0), (6, 0, 0)]])
        paths = gpd.GeoDataFrame({"v": [[1.0, 2.0, 3.0, 4.0]]}, geometry=[broken])
        with Scene3D() as scene:
            scene.trajectories(paths, values="v", radius=0.1, name="p")
            tube = scene.mesh_of("p")
            assert set(tube["v"][np.isclose(tube.points[:, 0], 5)]) == {3}

    def test_heights_are_metres_on_a_geographic_map(self):
        """As a terrain's are."""
        flight = LineString([(3, 50, 0), (4, 50, 11_132)])
        with Scene3D() as scene:
            scene.trajectories(
                gpd.GeoDataFrame(geometry=[flight], crs=4326), radius=1, name="f"
            )
            assert scene.mesh_of("f").bounds[5] == pytest.approx(0.1, abs=1e-3)

    def test_the_wrong_number_of_values_is_refused(self):
        """Naming both counts."""
        wells = gpd.GeoDataFrame({"g": [[1.0, 2.0]]}, geometry=[HOLE])
        with Scene3D() as scene, pytest.raises(ValueError, match="4 vertices has 2"):
            scene.trajectories(wells, values="g")


class TestColumns:
    """`columns()`."""

    def test_each_is_as_tall_as_its_value(self):
        """One without a value is left out, and a negative one hangs."""
        with Scene3D() as scene:
            scene.columns(_towns(), height="pop", radius=20, factor=2, name="c")
            mesh = scene.mesh_of("c")
            assert mesh.bounds[4:] == pytest.approx((-180, 600))
            assert not ((mesh.points[:, 0] > 200) & (mesh.points[:, 0] < 800)).any()
            assert mesh.bounds[0] == pytest.approx(80)

    def test_the_colours_belong_to_the_towns_that_are_drawn(self):
        """A town left out does not shift the others' classes."""
        with Scene3D() as scene:
            scene.columns(
                _towns(),
                height="pop",
                radius=20,
                column="zone",
                scheme="categorical",
                name="c",
            )
            assert set(np.unique(scene.mesh_of("c").cell_data["value"])) == {0}

    def test_they_stand_on_a_terrain(self):
        """From the ground up."""
        ground = Dataset.from_array(
            np.full((20, 20), 40.0, "float32"),
            geo_ref=GeoReference(geo=(0.0, 60.0, 0.0, 1200.0, 0.0, -60.0), epsg=32631),
        )
        with Scene3D() as scene:
            scene.terrain(ground)
            scene.columns(
                _towns(), height=100, radius=9, drape=True, offset=0, name="c"
            )
            assert scene.mesh_of("c").bounds[4:] == pytest.approx((40, 140))

    def test_they_point_outwards_on_a_globe(self):
        """Along the radius at each place, whatever the latitude."""
        pytest.importorskip("geovista")
        places = gpd.GeoDataFrame(geometry=[Point(0, 90), Point(90, 0)], crs=4326)
        with Scene3D() as scene:
            scene.globe_points([0.0], [0.0])
            scene.columns(places, height=0.5, radius=0.01, offset=0, name="c")
            assert scene.mesh_of("c").bounds[1::2] == pytest.approx(
                (0.01, 1.5, 1.5), abs=1e-3
            )

    def test_a_column_is_closed(self):
        """Its volume is that of the solid, so no side is missing or inside out."""
        with Scene3D() as scene:
            scene.columns(_towns().iloc[:1], height=10, radius=2, sides=4, name="c")
            assert scene.mesh_of("c").volume == pytest.approx(4 * 4 * 10)

    @pytest.mark.parametrize("wrong", [{"radius": 0}, {"radius": 1, "sides": 2}])
    def test_what_is_refused(self, wrong):
        """A column with no width or no sides."""
        towns = _towns()
        with Scene3D() as scene, pytest.raises(ValueError, match="radius above 0"):
            scene.columns(towns, height=1, **wrong)


class TestTensors:
    """`tensors()`."""

    def test_an_ellipsoid_lies_along_the_principal_directions(self):
        """A stress turned by 45 degrees reaches furthest along the diagonal."""
        turn = np.array([[1, -1, 0], [1, 1, 0], [0, 0, np.sqrt(2)]]) / np.sqrt(2)
        stress = turn @ np.diag([4.0, 1.0, 1.0]) @ turn.T
        with Scene3D() as scene:
            scene.tensors([[10, 0, 0]], [stress], factor=0.5, name="t")
            reach = scene.mesh_of("t").points - [10, 0, 0]
            furthest = reach[np.linalg.norm(reach, axis=1).argmax()]
            assert np.linalg.norm(furthest) == pytest.approx(2, rel=0.02)
            assert abs(furthest[0]) == pytest.approx(abs(furthest[1]), rel=0.2)

    def test_six_parts_are_the_same_tensor(self):
        """In the order xx, yy, zz, xy, yz, xz."""
        full = np.array([[3.0, 0.4, 0.6], [0.4, 2.0, 0.5], [0.6, 0.5, 1.0]])
        with Scene3D() as scene:
            scene.tensors([[0, 0, 0]], [full], name="a")
            scene.tensors([[0, 0, 0]], [[3, 2, 1, 0.4, 0.5, 0.6]], name="b")
            assert np.allclose(scene.mesh_of("a").points, scene.mesh_of("b").points)

    @pytest.mark.parametrize(
        "tensors, message",
        [
            ([[[1, 2, 0], [0, 1, 0], [0, 0, 1]]], "symmetric"),
            ([np.eye(3), np.eye(3)], "one tensor per"),
            ([[1, 2, 3]], r"\(N, 6\)"),
        ],
    )
    def test_what_is_refused(self, tensors, message):
        """Saying what a tensor has to be."""
        with Scene3D() as scene, pytest.raises(ValueError, match=message):
            scene.tensors([[0, 0, 0]], tensors)


class TestVectorGlyphs:
    """`vectors(glyph=)`."""

    @pytest.mark.parametrize(
        "glyph, along, across", [("cone", 2, 1), ("disc", 0, 2), ("plane", 0, 2)]
    )
    def test_the_shape_follows_the_vector(self, glyph, along, across):
        """A cone points along it, a disc and a plane face along it."""
        with Scene3D() as scene:
            scene.vectors(
                np.zeros((1, 3)), np.array([[0, 0, 2.0]]), glyph=glyph, name="v"
            )
            bounds = np.reshape(scene.mesh_of("v").bounds, (3, 2))
            assert np.ptp(bounds, axis=1) == pytest.approx(
                [across, across, along], rel=0.03, abs=1e-6
            )

    def test_an_unknown_shape_is_refused(self):
        """With the ones there are."""
        points = np.ones((1, 3))
        with Scene3D() as scene, pytest.raises(ValueError, match="'disc'"):
            scene.vectors(points, points, glyph="fish")
