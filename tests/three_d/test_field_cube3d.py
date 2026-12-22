"""Tests for where a 3-D field lands on the map (digitalearth.three_d.builders.cubes)."""

import numpy as np
import pytest

pv = pytest.importorskip("pyvista")

from pyramids.dataset import Dataset
from pyramids.dataset.collection import DatasetCollection

from digitalearth.three_d import Scene3D
from digitalearth.three_d.builders.cubes import FieldCube

#: A north-up raster, 1000 m cells, whose top edge is at y = 5 000 000.
NORTH_UP = (500_000.0, 1000.0, 0.0, 5_000_000.0, 0.0, -1000.0)


class _Georeferenced:
    """A cube with a geotransform, whose first row holds the only high value."""

    def __init__(self, geotransform=NORTH_UP):
        """Build a (3, 4, 4) cube.

        Args:
            geotransform: The GDAL geotransform it carries.
        """
        self.values = np.zeros((3, 4, 4))
        self.values[:, 0, :] = 9.0
        self.geotransform = geotransform


@pytest.fixture
def scene():
    """Yield an off-screen scene."""
    built = Scene3D(off_screen=True)
    yield built
    built.close()


@pytest.fixture
def collection():
    """Return a real three-step collection of one raster."""
    return DatasetCollection.from_files(["examples/data/acc4000.tif"] * 3)


def _rows_above(mesh, limit):
    """Return the y of every cell or node whose value exceeds a limit.

    Args:
        mesh: The drawn grid.
        limit: The value to exceed.
    """
    values = np.asarray(mesh.active_scalars)
    at = mesh.cell_centers().points if len(values) == mesh.n_cells else mesh.points
    return set(at[values > limit][:, 1].tolist())


class TestNorthIsNorth:
    """The first row of a north-up raster is its north edge, on every verb that draws a cube."""

    def test_volume(self, scene):
        """The north row is drawn at the centre of the north cells."""
        scene.volume(_Georeferenced(), name="v")
        assert _rows_above(scene.mesh_of("v"), 8) == {4_999_500.0}

    def test_isosurface(self, scene):
        """The surface around the high row lies between the two northern rows of cell centres."""
        scene.isosurface(_Georeferenced(), isosurfaces=[5.0], name="i")
        low, high = scene.mesh_of("i").bounds[2:4]
        assert low > 4_998_500.0
        assert high < 4_999_500.0

    def test_cross_section(self, scene):
        """A transect along the north row reads the high values, and one along the south does not."""
        west, east = 500_600.0, 503_400.0
        scene.cross_section(
            _Georeferenced(), [[west, 4_999_500.0], [east, 4_999_500.0]], name="north"
        )
        scene.cross_section(
            _Georeferenced(), [[west, 4_996_500.0], [east, 4_996_500.0]], name="south"
        )
        assert scene.mesh_of("north")["field"].min() == pytest.approx(9.0)
        assert scene.mesh_of("south")["field"].max() == pytest.approx(0.0)

    def test_a_south_up_raster_is_not_flipped(self, scene):
        """With a positive row step the first row is already the south."""
        south_up = (500_000.0, 1000.0, 0.0, 4_996_000.0, 0.0, 1000.0)
        scene.volume(_Georeferenced(south_up), name="v")
        assert _rows_above(scene.mesh_of("v"), 8) == {4_996_500.0}

    def test_a_bare_array_is_drawn_as_before(self, scene):
        """An array with no georeferencing keeps row 0 at y = 0."""
        scene.volume(_Georeferenced().values, name="v")
        assert _rows_above(scene.mesh_of("v"), 8) == {0.5}


class TestCollection:
    """A pyramids `DatasetCollection` is placed by its first raster."""

    def test_it_lands_where_the_raster_does(self, scene, collection):
        """The highest cell of the volume is where the raster has it."""
        raster = Dataset.read_file("examples/data/acc4000.tif")
        x0, dx, _, y0, _, dy = raster.geotransform
        band = np.ma.masked_less(raster.io.read_array(), -1e30)
        row, column = np.unravel_index(np.argmax(band), band.shape)
        scene.volume(collection, name="v")
        mesh = scene.mesh_of("v")
        best = mesh.cell_centers().points[np.nanargmax(mesh.active_scalars)]
        assert best[0] == pytest.approx(x0 + dx * (column + 0.5))
        assert best[1] == pytest.approx(y0 + dy * (row + 0.5))
        assert scene.display_crs == 32618

    def test_missing_cells_are_not_values(self, scene, collection):
        """The no-data value does not reach the colour range."""
        scene.volume(collection, name="v")
        assert np.nanmin(scene.mesh_of("v").active_scalars) >= 0

    def test_it_is_reprojected_into_the_scene(self, collection):
        """A scene already in another CRS gets the volume in that CRS."""
        scene = Scene3D(off_screen=True, crs=4326)
        scene.volume(collection, name="v")
        west, east = scene.mesh_of("v").bounds[:2]
        scene.close()
        assert -76.0 < west < east < -75.0


class TestLevels:
    """Levels carry no unit in a geotransform, so their thickness has a default."""

    def test_a_level_is_as_thick_as_a_cell_is_wide(self):
        """A georeferenced cube is not flattened into a sheet one unit thick per level."""
        cube = FieldCube.of(_Georeferenced())
        assert cube.spacing == (1000.0, 1000.0, 1000.0)

    def test_only_the_thickness_can_be_given(self):
        """`None` in `spacing` keeps what the data says."""
        cube = FieldCube.of(_Georeferenced(), spacing=(None, None, 50.0))
        assert cube.spacing == (1000.0, 1000.0, 50.0)

    def test_an_explicit_origin_wins(self):
        """A given origin replaces the derived one and leaves the spacing derived."""
        cube = FieldCube.of(_Georeferenced(), origin=(0.0, 0.0, 0.0))
        assert cube.origin == (0.0, 0.0, 0.0)
        assert cube.spacing[0] == 1000.0

    def test_a_flat_array_is_refused(self):
        """A 2-D array is not a cube."""
        flat = np.zeros((4, 4))
        with pytest.raises(ValueError, match="3-D cube"):
            FieldCube.of(flat)
