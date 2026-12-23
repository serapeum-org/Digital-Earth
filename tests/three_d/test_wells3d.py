"""Wells: a table of their layers as cylinders, and ones that bend as tubes."""

import geopandas as gpd
import numpy as np
import pytest
from pyramids.dataset import Dataset, GeoReference
from shapely.geometry import LineString, Point

from digitalearth.three_d import Scene3D

pytest.importorskip("pyvista")


def _hill(gap=False, epsg=32631):
    """Return a 1 km relief from 100 m in the west to 290 m in the east."""
    rows = np.tile(100 + np.arange(20) * 10.0, (20, 1)).astype("float32")
    if gap:
        rows[8:12, 8:12] = -9999
    return Dataset.from_array(
        rows,
        geo_ref=GeoReference(geo=(0, 50, 0, 1000, 0, -50), epsg=epsg),
        no_data_value=-9999,
    )


@pytest.fixture
def scene():
    """Yield an off-screen scene."""
    with Scene3D(off_screen=True, window_size=(200, 200)) as built:
        yield built


def _log(**columns):
    """Return two wells of two layers each."""
    held = {
        "top": [0.0, 20.0, 0.0, 35.0],
        "bottom": [20.0, 50.0, 35.0, 60.0],
        "rock": ["sand", "clay", "sand", "chalk"],
        **columns,
    }
    places = [Point(200, 500)] * 2 + [Point(800, 500)] * 2
    return gpd.GeoDataFrame(held, geometry=places, crs=32631)


def _spans(mesh):
    """Return the lowest and highest point of each interval."""
    return {
        int(row): tuple(
            np.round(
                mesh.extract_cells(np.flatnonzero(mesh["feature"] == row)).bounds[4:], 1
            )
        )
        for row in np.unique(mesh["feature"])
    }


class TestBoreholes:
    """`boreholes()`."""

    def test_depths_below_the_mouth_of_the_well(self, scene):
        """Whose height a column gives."""
        scene.boreholes(_log(mouth=[100.0, 100, 250, 250]), collar="mouth", name="w")
        assert _spans(scene.mesh_of("w")) == {
            0: (80, 100),
            1: (50, 80),
            2: (215, 250),
            3: (190, 215),
        }

    def test_depths_below_a_terrain(self, scene):
        """Read off the relief."""
        scene.terrain(_hill())
        scene.boreholes(_log(), drape=True, name="w")
        spans = _spans(scene.mesh_of("w"))
        assert spans[0] == pytest.approx((115, 135), abs=0.1)
        assert spans[3] == pytest.approx((195, 220), abs=0.1)

    def test_heights_as_they_are(self, scene):
        """When nothing says where the ground is."""
        frame = _log(top=[100.0, 80, 250, 215], bottom=[80.0, 50, 215, 190])
        scene.boreholes(frame, name="w")
        assert _spans(scene.mesh_of("w"))[1] == (50, 80)

    def test_a_colour_for_each_rock(self, scene):
        """The same in every well, and named in the legend."""
        scene.boreholes(_log(), column="rock", name="w")
        mesh = scene.mesh_of("w")
        colour = {
            int(r): float(mesh["value"][mesh["feature"] == r][0]) for r in range(4)
        }
        assert colour[0] == colour[2]
        assert len(set(colour.values())) == 3
        classes = scene.get_layer("w").symbology.encoding("color").scale.categories
        assert set(classes) == {"sand", "clay", "chalk"}

    def test_a_width_from_a_column(self, scene):
        """Such as a grain size."""
        scene.boreholes(_log(grain=[1.0, 2, 3, 4]), radius="grain", factor=10, name="w")
        mesh = scene.mesh_of("w")
        last = mesh.extract_cells(np.flatnonzero(mesh["feature"] == 3))
        assert np.ptp(last.bounds[:2]) == pytest.approx(80, rel=0.02)

    def test_an_interval_without_a_depth_is_left_out(self, scene):
        """The others are drawn."""
        scene.boreholes(_log(bottom=[20.0, np.nan, 0.0, 60]), name="w")
        assert set(_spans(scene.mesh_of("w"))) == {0, 3}

    def test_nothing_to_draw(self, scene):
        """Is skipped."""
        scene.boreholes(_log(bottom=[np.nan] * 4), name="w")
        assert scene.layer_ids == []

    @pytest.mark.parametrize("missing", ["top", "bottom", "collar", "radius", "column"])
    def test_a_column_that_is_not_there(self, scene, missing):
        """Is named."""
        log = _log()
        with pytest.raises(KeyError, match="nope"):
            scene.boreholes(log, **{missing: "nope"})

    @pytest.mark.parametrize("asked", [{"radius": 0}, {"factor": -1}, {"sides": 2}])
    def test_what_is_refused(self, scene, asked):
        """Before anything is drawn."""
        log = _log()
        with pytest.raises(ValueError, match="boreholes"):
            scene.boreholes(log, **asked)


class TestWellsThatBend:
    """`trajectories()` with names, and a width that follows a value."""

    WELL = LineString([(0, 0, 0), (0, 0, -50), (10, 0, -120), (40, 0, -150)])

    def test_names_along_the_path(self, scene):
        """Each holds from its vertex to the next."""
        frame = gpd.GeoDataFrame(
            {"rock": [["sand", "clay", "clay", "clay"]]}, geometry=[self.WELL]
        )
        scene.trajectories(frame, values="rock", radius=2, name="w")
        mesh = scene.mesh_of("w")
        assert len(np.unique(mesh["value"])) == 2
        sand = mesh.extract_cells(np.flatnonzero(mesh["value"] == mesh["value"][0]))
        clay = mesh.extract_cells(np.flatnonzero(mesh["value"] != mesh["value"][0]))
        assert {round(sand.bounds[4]), round(clay.bounds[5])} == {-50}

    def test_a_width_from_a_column(self, scene):
        """One number per vertex."""
        straight = LineString([(0, 0, 0), (0, 0, -50), (0, 0, -100)])
        frame = gpd.GeoDataFrame({"w": [[1.0, 1.0, 5.0]]}, geometry=[straight])
        scene.trajectories(frame, radius="w", name="w")
        points = scene.mesh_of("w").points
        ends = [
            np.abs(points[np.isclose(points[:, 2], z)][:, 0]).max() for z in (0, -100)
        ]
        assert ends == pytest.approx([1, 5], rel=0.05)

    def test_a_width_that_can_be_seen(self, scene):
        """When none is given, for names as for numbers, and a feature without a path is passed over."""
        frame = gpd.GeoDataFrame(
            {"rock": [["sand"] * 4, []]}, geometry=[self.WELL, None]
        )
        scene.trajectories(frame, values="rock", name="w")
        assert 0.5 < -scene.mesh_of("w").bounds[0] < 2
        plain = gpd.GeoDataFrame({"v": [[1.0] * 4, []]}, geometry=[self.WELL, None])
        scene.trajectories(plain, values="v", name="n")
        assert scene.mesh_of("n").n_cells > 0

    def test_another_number_of_names(self, scene):
        """Is refused."""
        frame = gpd.GeoDataFrame({"rock": [["sand", "clay"]]}, geometry=[self.WELL])
        with pytest.raises(ValueError, match="one value per vertex"):
            scene.trajectories(frame, values="rock")
