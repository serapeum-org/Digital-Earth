"""Curved grids on the globe: grids that hold one longitude and one latitude for every cell."""

import logging

import numpy as np
import pytest
from pyramids.dataset import Dataset, GeoReference
from pyramids.netcdf import NetCDF

pytest.importorskip("pyvista")
pytest.importorskip("geovista")

from digitalearth.base.crs import OffLimbError
from digitalearth.three_d import Scene3D

#: Where the cells of the test grid are: its rows and columns run across the parallels and the meridians.
COLUMN, ROW = np.meshgrid(np.arange(6.0), np.arange(5.0))
LON = 10.0 + 3.0 * COLUMN + 4.0 * ROW
LAT = 60.0 - 5.0 * ROW + 2.0 * COLUMN


def _store(field=None, lon=LON, lat=LAT):
    """Return a file of two time steps on a curved grid, whose own axes say nothing about where the cells are.

    Args:
        field: The values, by time, row and column.
        lon: The longitude of each cell.
        lat: The latitude of each cell.
    """
    place = GeoReference(geo=(0.0, 1.0, 0.0, 5.0, 0.0, -1.0), epsg=4326)
    if field is None:
        field = np.stack([COLUMN + 10 * ROW, 100 + COLUMN + 10 * ROW])
    store = NetCDF.from_array(
        field.astype("float32"), geo_ref=place, variable_name="t", no_data_value=-9999.0
    )
    for name, values in (("xc", lon), ("yc", lat)):
        store.variables.set(name, Dataset.from_array(values, geo_ref=place))
    return store.set_coords(["xc", "yc"])


def _placed(mesh):
    """Return the longitude and latitude of each point of a mesh on the globe."""
    points = np.asarray(mesh.points, dtype="float64")
    x, y, z = (points / np.linalg.norm(points, axis=1)[:, None]).T
    return np.degrees(np.arctan2(y, x)), np.degrees(np.arcsin(z))


@pytest.fixture
def scene():
    """An empty scene."""
    with Scene3D(off_screen=True) as made:
        yield made


class TestGlobe:
    """`globe()` with a curved grid."""

    @pytest.mark.parametrize("pinned", [True, False], ids=["variable", "file"])
    def test_each_cell_is_where_the_file_says(self, scene, pinned):
        """From one variable, and from the file that holds it.

        Args:
            scene: The scene.
            pinned: Whether one variable is given.
        """
        store = _store()
        scene.globe(
            store.get_variable("t") if pinned else store, coastlines=False, name="t"
        )
        lon, lat = _placed(scene.mesh_of("t"))
        np.testing.assert_allclose(lon, LON.ravel(), atol=1e-6)
        np.testing.assert_allclose(lat, LAT.ravel(), atol=1e-6)

    def test_the_band_is_the_time_step(self, scene):
        """The values are those of the step asked for, on the cells they belong to."""
        scene.globe(_store().get_variable("t"), band=2, coastlines=False, name="t")
        mesh = scene.mesh_of("t")
        np.testing.assert_allclose(
            mesh[mesh.active_scalars_name], (100 + COLUMN + 10 * ROW).ravel()
        )

    def test_missing_cells_are_left_out(self, scene):
        """The four squares around a missing value go, and the colours span the others."""
        field = np.stack([COLUMN + 10 * ROW] * 2)
        field[0, 2, 3] = -9999.0
        scene.globe(_store(field).get_variable("t"), coastlines=False, name="t")
        mesh = scene.mesh_of("t")
        assert mesh.n_cells == 5 * 4 - 4
        assert mesh.get_data_range() == (0.0, 45.0)

    def test_a_step_without_any_value_is_skipped(self, scene, caplog):
        """The other step of the same file is drawn.

        Args:
            scene: The scene.
            caplog: What was logged.
        """
        field = np.stack([np.full(ROW.shape, -9999.0), ROW])
        air = _store(field).get_variable("t")
        with caplog.at_level(logging.WARNING):
            assert scene.globe(air, coastlines=False, name="first") is None
        assert "nothing drawn" in caplog.text
        scene.globe(air, band=2, coastlines=False, name="second")
        assert scene.layer_ids == ["second"]

    def test_a_region_cuts_it(self, scene):
        """With missing cells as well, which rebuild the mesh the region is cut from."""
        field = np.stack([COLUMN + 10 * ROW] * 2)
        field[0, 4, 5] = -9999.0
        scene.globe(
            _store(field).get_variable("t"),
            region=("wedge", 0, 25),
            coastlines=False,
            name="t",
        )
        lon, _ = _placed(scene.mesh_of("t"))
        assert 0 < scene.mesh_of("t").n_cells < 19
        assert lon.max() < 30

    def test_a_regular_grid_is_drawn_as_before(self, scene):
        """One longitude per column and one latitude per row."""
        place = GeoReference(geo=(0.0, 1.0, 0.0, 5.0, 0.0, -1.0), epsg=4326)
        store = NetCDF.from_array(ROW, geo_ref=place, variable_name="t")
        scene.globe(store.get_variable("t"), coastlines=False, name="t")
        lon, lat = _placed(scene.mesh_of("t"))
        np.testing.assert_allclose(np.unique(lon.round(6)), np.arange(0.5, 6))
        np.testing.assert_allclose(np.unique(lat.round(6)), np.arange(0.5, 5))


class TestGlobeCurvilinear:
    """`globe_curvilinear()` with a variable, and with arrays that have gaps."""

    def test_a_variable_draws_the_same_as_its_arrays(self, scene):
        """The points, the squares and the values."""
        field = np.stack([COLUMN + 10 * ROW] * 2)
        field[1, 2, 3] = -9999.0
        scene.globe_curvilinear(_store(field).get_variable("t"), band=2, name="own")
        field[field == -9999.0] = np.nan
        scene.globe_curvilinear(LON, LAT, field[1], name="arrays")
        own, arrays = scene.mesh_of("own"), scene.mesh_of("arrays")
        np.testing.assert_allclose(own.points, arrays.points, atol=1e-6)
        np.testing.assert_array_equal(own.faces, arrays.faces)
        np.testing.assert_allclose(own.active_scalars, arrays.active_scalars)

    @pytest.mark.parametrize("gap", [np.nan, 9.969209968386869e36])
    def test_a_cell_without_a_place_is_left_out(self, scene, gap):
        """Files mark it with a gap or with a very large number.

        Args:
            scene: The scene.
            gap: What marks it.
        """
        lon = LON.copy()
        lon[0, 0] = gap
        scene.globe_curvilinear(lon, LAT, ROW, name="t")
        assert scene.mesh_of("t").n_cells == 5 * 4 - 1
        assert _placed(scene.mesh_of("t"))[0].min() > 10

    def test_metres_are_refused(self, scene):
        """They would be wrapped around the sphere many times over."""
        with pytest.raises(ValueError, match="longitudes and latitudes"):
            scene.globe_curvilinear(LON * 1e5, LAT * 1e5, ROW)

    def test_a_grid_without_any_value_is_skipped(self, scene, caplog):
        """With a warning, and with an error in a strict scene.

        Args:
            scene: The scene.
            caplog: What was logged.
        """
        nothing = np.full(LON.shape, np.nan)
        with caplog.at_level(logging.WARNING):
            assert scene.globe_curvilinear(LON, LAT, nothing) is None
        assert "nothing drawn" in caplog.text
        with Scene3D(off_screen=True, strict=True) as strict:
            with pytest.raises(OffLimbError):
                strict.globe_curvilinear(LON, LAT, nothing)

    @pytest.mark.parametrize("given", [(LON, LAT), (LON,)], ids=["no-field", "alone"])
    def test_arrays_are_given_together(self, scene, given):
        """Two of the three, or an array where a variable is meant.

        Args:
            scene: The scene.
            given: What is given.
        """
        with pytest.raises(ValueError, match="lon2d, lat2d and field"):
            scene.globe_curvilinear(*given)

    def test_a_regular_variable_is_refused(self, scene):
        """It names the verb that draws it."""
        place = GeoReference(geo=(0.0, 1.0, 0.0, 5.0, 0.0, -1.0), epsg=4326)
        store = NetCDF.from_array(ROW, geo_ref=place, variable_name="t")
        regular = store.get_variable("t")
        with pytest.raises(ValueError, match=r"globe\(\)"):
            scene.globe_curvilinear(regular)
