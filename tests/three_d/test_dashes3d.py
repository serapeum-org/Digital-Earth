"""Dashed lines: `lines(dash=)`."""

import geopandas as gpd
import numpy as np
import pytest
from pyramids.dataset import Dataset, GeoReference
from shapely.geometry import LineString, MultiLineString

from digitalearth.base.dashes import dashed
from digitalearth.three_d import Scene3D

pytest.importorskip("pyvista")


def _road(*geometries, crs=None, **columns):
    """Return line features."""
    return gpd.GeoDataFrame(columns, geometry=list(geometries), crs=crs)


@pytest.fixture
def scene():
    """Yield an off-screen scene."""
    with Scene3D(off_screen=True) as built:
        yield built


def _lengths(mesh):
    """Return the length of each stroke."""
    return [
        round(float(mesh.extract_cells([i]).length), 3) for i in range(mesh.n_cells)
    ]


class TestDashedLines:
    """What is drawn."""

    def test_strokes_and_gaps(self, scene):
        """Of the lengths asked for, the last one cut at the end."""
        scene.lines(_road(LineString([(0, 0), (100, 0)])), dash=(30, 10), name="r")
        assert _lengths(scene.mesh_of("r")) == [30, 30, 20]

    def test_lengths_that_can_be_seen(self, scene):
        """Unless they are given."""
        scene.lines(_road(LineString([(0, 0), (900, 0)])), dash=True, name="r")
        assert 20 < scene.mesh_of("r").n_cells < 60

    def test_every_stroke_belongs_to_its_line(self, scene):
        """And has its colour."""
        road = _road(
            LineString([(0, 0), (40, 0)]),
            MultiLineString([[(0, 5), (20, 5)], [(30, 5), (50, 5)]]),
            v=[1.0, 2.0],
        )
        scene.lines(road, dash=[10], column="v", name="r")
        mesh = scene.mesh_of("r")
        assert mesh["feature"].tolist() == [0, 0, 1, 1]
        assert mesh["value"].tolist() == [1, 1, 2, 2]

    def test_on_a_terrain(self, scene):
        """The strokes follow it."""
        rows = np.tile(np.arange(20) * 10.0, (20, 1)).astype("float32")
        hill = Dataset.from_array(
            rows, geo_ref=GeoReference(geo=(0, 50, 0, 1000, 0, -50), epsg=32631)
        )
        scene.terrain(hill)
        road = _road(LineString([(100, 500), (900, 500)]), crs=32631)
        scene.lines(road, dash=(100, 50), drape=True, offset=0, name="r")
        points = scene.mesh_of("r").points
        assert np.allclose(points[:, 2], (points[:, 0] - 25) / 5, atol=0.05)
        assert _lengths(scene.mesh_of("r"))[0] == pytest.approx(100, rel=0.01)

    @pytest.mark.parametrize("globe", [True, False])
    def test_metres_on_a_geographic_map_and_a_globe(self, scene, globe):
        """Along the equator."""
        if globe:
            scene.globe_points([0.0], [0.0])
        road = _road(LineString([(0, 0), (20, 0)]), crs=4326)
        scene.lines(road, dash=(5e5, 5e5), name="r")
        drawn = _lengths(scene.mesh_of("r"))[0]
        assert drawn * (6_371_000 if globe else 111_320) == pytest.approx(5e5, rel=0.02)

    @pytest.mark.parametrize("dash", [(), (4, 0), (4, -1), 0, (np.nan, 1)])
    def test_what_is_refused(self, scene, dash):
        """A stroke or a gap without a length."""
        road = _road(LineString([(0, 0), (1, 0)]))
        with pytest.raises(ValueError, match="dash="):
            scene.lines(road, dash=dash)

    def test_no_dashes(self, scene):
        """One line."""
        scene.lines(_road(LineString([(0, 0), (9, 0)])), dash=False, name="r")
        assert scene.mesh_of("r").n_cells == 1


def test_a_line_shorter_than_a_stroke_stays_whole():
    """And one of no length has none."""
    assert len(dashed(np.array([[0.0, 0], [1, 0]]), (5, 5))) == 1
    assert dashed(np.array([[0.0, 0], [0, 0]]), (5, 5)) == []
