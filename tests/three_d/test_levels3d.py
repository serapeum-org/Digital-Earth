"""Cubes whose levels are not evenly spaced: `levels=` on the verbs that draw one."""

import numpy as np
import pytest
from pyramids.dataset.collection import DatasetCollection

from digitalearth.three_d import Scene3D

pytest.importorskip("pyvista")

from digitalearth.three_d.builders.cubes import FieldCube

#: Three levels of 4 by 5 cells, each holding its own number.
CUBE = np.repeat([1.0, 2.0, 3.0], 20).reshape(3, 4, 5)
#: The boundaries of three levels that get thicker upwards.
EDGES = [0, 10, 40, 100]
#: The same boundaries over ground that rises 10 a column.
HEIGHTS = np.stack([np.tile(np.arange(5) * 10.0, (4, 1)) + edge for edge in EDGES])


class _Raster:
    """A north-up cube whose first row, the north, is told apart."""

    values = np.zeros((2, 3, 3))
    values[:, 0] = 9
    geotransform = (500_000.0, 100.0, 0.0, 5_000_000.0, 0.0, -100.0)


@pytest.fixture
def scene():
    """Yield an off-screen scene."""
    with Scene3D(off_screen=True, window_size=(200, 200)) as built:
        yield built


def _heights(mesh, value):
    """Return the lowest and highest point of a mesh's cells that hold a value."""
    kept = mesh.extract_cells(np.flatnonzero(mesh.cell_data["field"] == value))
    return kept.bounds[4:]


class TestOneHeightPerLevel:
    """`levels=` as a list."""

    def test_boundaries(self, scene):
        """One more than there are levels: each level lies between two."""
        scene.volume(CUBE, levels=EDGES, name="v")
        mesh = scene.mesh_of("v")
        assert [_heights(mesh, v) for v in (1, 2, 3)] == [(0, 10), (10, 40), (40, 100)]

    def test_middles(self, scene):
        """As many as there are levels: the boundaries are half way between them."""
        scene.volume(CUBE, levels=[5, 25, 65], name="v")
        mesh = scene.mesh_of("v")
        assert [_heights(mesh, v) for v in (1, 2, 3)] == [(-5, 15), (15, 45), (45, 85)]

    def test_depths_given_from_the_surface_down(self, scene):
        """The first level is the top one."""
        scene.volume(CUBE, levels=[0, -10, -40, -100], name="v")
        mesh = scene.mesh_of("v")
        assert [_heights(mesh, v) for v in (1, 2, 3)] == [
            (-10, 0),
            (-40, -10),
            (-100, -40),
        ]

    @pytest.mark.parametrize(
        ("draw", "low", "high"),
        [
            (lambda s: s.blocks(CUBE, levels=EDGES, name="x"), 0, 100),
            (
                lambda s: s.isosurface(CUBE, isosurfaces=[2], levels=EDGES, name="x"),
                25,
                25,
            ),
            (
                lambda s: s.cross_section(
                    CUBE, [(0, 2), (4, 2)], levels=EDGES, name="x"
                ),
                5,
                70,
            ),
            (
                lambda s: s.slices(CUBE, axis="x", count=2, levels=EDGES, name="x"),
                5,
                70,
            ),
        ],
        ids=["blocks", "isosurface", "cross_section", "slices"],
    )
    def test_every_verb_that_draws_a_cube(self, scene, draw, low, high):
        """The ones that read between values start and end at the middle of a level."""
        draw(scene)
        assert scene.mesh_of("x").bounds[4:] == pytest.approx((low, high))

    def test_they_are_metres_on_a_geographic_map(self, scene):
        """Drawn as degrees there, like the heights of a terrain."""
        scene.display_crs = 4326
        scene.volume(CUBE, levels=EDGES, name="v")
        assert scene.mesh_of("v").bounds[5] == pytest.approx(100 / 111_320, rel=0.01)

    def test_it_is_drawn_and_can_be_written_down(self, scene):
        """The levels are stored as plain numbers."""
        scene.volume(CUBE, levels=np.array(EDGES), opacity="linear", name="v")
        scene.view("front")
        assert np.ptp(scene.screenshot()[..., :3].astype(int)) > 60
        assert list(scene.get_layer("v").symbology.props["levels"]) == EDGES

    def test_a_height_said_twice_is_refused(self):
        """Once by the levels and once by the cell size."""
        with pytest.raises(ValueError, match="leave the height out"):
            FieldCube.of(CUBE, levels=EDGES, spacing=(1, 1, 50))

    def test_too_many_cells_are_made_fewer_but_no_level_is_lost(self, scene):
        """A thin level is what uneven spacing is for."""
        cube = np.repeat([1.0, 2.0, 3.0], 60 * 60).reshape(3, 60, 60)
        scene.volume(cube, levels=EDGES, big_data_threshold=2700, name="v")
        mesh = scene.mesh_of("v")
        assert mesh.n_cells <= 2700
        assert _heights(mesh, 1) == (0, 10)
        assert mesh.bounds[:4] == (0, 60, 0, 60)

    @pytest.mark.parametrize(
        ("levels", "message"),
        [
            ([0, 1], "3 levels"),
            ([0, 5, 5, 9], "rise or fall"),
            ([0, np.nan, 5, 9], "rise or fall"),
            (np.zeros((3, 9, 9)), "3 levels"),
        ],
    )
    def test_what_is_refused(self, levels, message):
        """Levels that do not fit the cube, or do not go one way."""
        with pytest.raises(ValueError, match=message):
            FieldCube.of(CUBE, levels=levels)

    def test_a_single_middle_has_no_thickness(self):
        """So its two boundaries are needed."""
        with pytest.raises(ValueError, match="boundaries"):
            FieldCube.of(CUBE[:1], levels=[5])


class TestLevelsThatFollowTheGround:
    """`levels=` as a height for every cell."""

    @pytest.mark.parametrize("verb", ["volume", "blocks"])
    def test_the_bottom_follows_the_ground(self, scene, verb):
        """And the top keeps its distance from it."""
        getattr(scene, verb)(CUBE, levels=HEIGHTS, name="v")
        mesh = scene.mesh_of("v")
        held = mesh.extract_cells(np.flatnonzero(np.isfinite(mesh.cell_data["field"])))
        west = held.extract_cells(held.cell_centers().points[:, 0] < 1).bounds
        east = held.extract_cells(held.cell_centers().points[:, 0] > 4).bounds
        assert (east[4] - west[4], east[5] - west[5]) == pytest.approx((40, 40), abs=12)

    @pytest.mark.parametrize("slope", [-300.0, 300.0])
    @pytest.mark.parametrize("falling", [False, True])
    @pytest.mark.parametrize("across", [False, True])
    def test_ground_steeper_than_the_levels_are_thick(
        self, scene, slope, falling, across
    ):
        """Whichever way it slopes, and whichever level is listed first."""
        rows, columns = np.mgrid[0:4, 0:5]
        ground = slope * (columns if across else rows)
        edges = np.array(EDGES[::-1] if falling else EDGES)
        levels = ground + edges[:, None, None]
        cube = FieldCube.of(CUBE, levels=levels)
        assert (np.diff(cube.levels, axis=0) > 0).all()
        assert cube.values[0, 0, 0] == (3 if falling else 1)
        scene.volume(CUBE, levels=levels, name="v")
        bounds = scene.mesh_of("v").bounds
        assert np.ptp(bounds[4:]) == pytest.approx(np.ptp(ground) + 100)

    def test_a_surface_through_the_middle_level_is_as_steep_as_the_ground(self, scene):
        """Where every column holds the same values."""
        scene.isosurface(CUBE, isosurfaces=[2], levels=HEIGHTS, name="i")
        points = scene.mesh_of("i").points
        assert np.allclose(points[:, 2] - 10 * points[:, 0], 25, atol=1e-3)

    def test_heights_are_turned_over_with_their_raster(self, scene):
        """Both start in the north."""
        heights = np.zeros((3, 3, 3)) + np.array([0, 50, 100])[:, None, None]
        heights[:, 0] += 500
        scene.blocks(_Raster(), levels=heights, name="b")
        top = scene.mesh_of("b").points
        assert top[top[:, 2].argmax(), 1] == 5_000_000


def test_a_collection_can_have_levels(scene):
    """A stack of rasters says nothing about its levels."""
    steps = DatasetCollection.from_files(["examples/data/acc4000.tif"] * 3)
    scene.blocks(steps, scheme=None, levels=[0, 1000, 5000, 20_000], name="b")
    assert scene.mesh_of("b").bounds[4:] == (0, 20_000)
