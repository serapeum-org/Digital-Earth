"""Flows through a cube: streamlines on the map, and arrows on slices."""

import numpy as np
import pytest

from digitalearth.three_d import Scene3D

pv = pytest.importorskip("pyvista")


class _Part:
    """One component of a flow on a north-up grid of 100 m cells, whose north row is told apart."""

    def __init__(self, value, north=None, epsg=32631):
        self.values = np.full((3, 5, 6), float(value))
        if north is not None:
            self.values[:, 0] = north
        self.geotransform = (500_000.0, 100.0, 0.0, 5_000_500.0, 0.0, -100.0)
        self.epsg = epsg


def _eastward(shape=(3, 5, 6), speed=2.0):
    """Return a `(nz, ny, nx, 3)` flow to the east."""
    field = np.zeros((*shape, 3))
    field[..., 0] = speed
    return field


@pytest.fixture
def scene():
    """Yield an off-screen scene."""
    with Scene3D(off_screen=True, window_size=(200, 200)) as built:
        yield built


class TestStreamlinesOnTheMap:
    """Where the lines are drawn."""

    def test_a_bare_field_is_drawn_in_cells(self, scene):
        """As it was."""
        scene.streamlines(_eastward(), name="s")
        assert scene.mesh_of("s").bounds[1] <= 5

    def test_a_corner_and_a_cell_size(self, scene):
        """The lines cross the field from side to side."""
        scene.streamlines(
            _eastward(), origin=(5e5, 5e6, 0), spacing=(100, 100, 50), name="s"
        )
        bounds = scene.mesh_of("s").bounds
        assert bounds[0] == pytest.approx(500_000, abs=5)
        assert bounds[1] == pytest.approx(500_500, abs=5)

    def test_levels(self, scene):
        """Unevenly spaced ones."""
        start = [[2, 2, 30]]
        scene.streamlines(_eastward(), levels=[0, 10, 60], seeds=start, name="s")
        assert scene.mesh_of("s").bounds[4:] == pytest.approx((30, 30))

    def test_components_of_a_raster(self, scene):
        """They say where they are, and the fast north is in the north."""
        flow = (_Part(1, north=9), _Part(0), None)
        scene.streamlines(
            flow, seeds=[[500_050, 5_000_450, 150], [500_050, 5_000_050, 150]], name="s"
        )
        mesh = scene.mesh_of("s")
        north = mesh.points[:, 1] > 5_000_400
        assert mesh["speed"][north].mean() == pytest.approx(9)
        assert mesh["speed"][~north].mean() == pytest.approx(1)

    def test_a_missing_cell_stops_a_line(self, scene):
        """There is no flow to follow through it."""
        field = _eastward()
        field[:, :, 3] = np.nan
        scene.streamlines(field, seeds=[[0.5, 2.2, 1.2]], name="s")
        assert scene.mesh_of("s").bounds[1] == pytest.approx(2, abs=0.2)

    def test_metres_become_degrees_at_their_latitude(self, scene):
        """North-east at 60 degrees is twice as many degrees east as north."""
        scene.display_crs = 4326
        field = np.zeros((2, 5, 5, 3))
        field[..., :2] = 1
        scene.streamlines(
            field,
            origin=(0, 58, 0),
            spacing=(1, 1, 1),
            seeds=[[0.5, 59.5, 0]],
            name="s",
        )
        x, y = scene.mesh_of("s").points[:, :2].T
        near = np.argsort(x)[:20]
        slope = np.polyfit(x[near], y[near], 1)[0]
        assert slope == pytest.approx(0.5, abs=0.02)


class TestSeeds:
    """`seeds=`."""

    def test_each_place_starts_a_line(self, scene):
        """Where it was put."""
        scene.streamlines(_eastward(), seeds=[[1, 1, 1], [1, 3, 1]], name="s")
        assert set(np.round(scene.mesh_of("s").points[:, 1], 3)) == {1.0, 3.0}

    @pytest.mark.parametrize(
        "shape",
        [
            pv.Line((1, 0.5, 1), (1, 3.5, 1), resolution=6),
            pv.Plane(
                center=(1, 2, 1), direction=(1, 0, 0), i_resolution=1, j_resolution=6
            ).rotate_x(90, point=(1, 2, 1)),
        ],
        ids=["line", "plane"],
    )
    def test_a_line_or_a_plane(self, scene, shape):
        """Any PyVista mesh, by its points."""
        scene.streamlines(_eastward(), seeds=shape, name="s")
        ys = set(np.round(scene.mesh_of("s").points[:, 1], 3))
        assert ys == set(np.round(shape.points[:, 1], 3))
        assert len(ys) > 1

    @pytest.mark.parametrize(
        ("asked", "message"),
        [
            ({"seeds": [[1, 2]]}, "seeds="),
            ({"seeds": [[1, 2, 3]], "source_radius": 2.0}, "source_radius"),
        ],
    )
    def test_what_is_refused(self, scene, asked, message):
        """Places without a height, and two ways to start at once."""
        flow = _eastward()
        with pytest.raises(ValueError, match=message):
            scene.streamlines(flow, **asked)

    def test_components_of_different_shapes(self, scene):
        """They are not one flow."""
        flow = (np.zeros((2, 3, 3)), np.zeros((2, 3, 4)), None)
        with pytest.raises(ValueError, match="same shape"):
            scene.streamlines(flow)


class TestVectorSlices:
    """`vector_slices()`."""

    def test_arrows_lie_on_the_sheets(self, scene):
        """In rows, pointing along the flow."""
        scene.vector_slices(
            _eastward((5, 11, 11)), axis="z", count=2, density=10, name="a"
        )
        mesh = scene.mesh_of("a")
        heights = np.round(mesh.points[:, 2])
        assert set(heights) == {1.0, 3.0}
        assert np.ptp(mesh.bounds[:2]) > np.ptp(mesh.bounds[2:4])

    def test_at_given_places(self, scene):
        """Across x."""
        scene.vector_slices(_eastward(), axis="x", at=[2], density=4, name="a")
        assert scene.mesh_of("a").bounds[0] == pytest.approx(2)

    def test_a_height_is_in_metres_on_a_map_in_degrees(self):
        """As the levels are (#904)."""
        with Scene3D(off_screen=True, crs=4326) as built:
            built.vector_slices(
                _eastward(), at=[1500], levels=[0, 1000, 2000], density=4, name="a"
            )
            low, high = built.mesh_of("a").bounds[4:]
            assert (low + high) / 2 * 111_320 == pytest.approx(1500, rel=1e-3)

    def test_the_longest_arrow_reaches_the_next(self, scene):
        """Unless a factor is given."""
        scene.vector_slices(_eastward((2, 11, 11)), density=5, name="a")
        scene.vector_slices(_eastward((2, 11, 11)), density=5, factor=0.25, name="b")
        lengths = [np.ptp(scene.mesh_of(n).points[:60, 0]) for n in "ab"]
        assert lengths[1] < lengths[0]

    def test_along_a_path(self, scene):
        """Standing across it."""
        scene.vector_slices(
            _eastward((4, 9, 9)), along=[(0, 4), (8, 4)], count=2, density=6, name="a"
        )
        starts = scene.mesh_of("a")["place"][:, 0]
        assert set(np.round(starts, 2)) == {2.0, 6.0}

    def test_coloured_by_speed(self, scene):
        """In the units it was given."""
        scene.vector_slices(_eastward(speed=7), name="a")
        assert np.allclose(scene.mesh_of("a")["speed"], 7)

    def test_where_nothing_flows(self, scene):
        """There is nothing to draw."""
        for verb in (scene.vector_slices, scene.streamlines):
            verb(np.full((3, 4, 4, 3), np.nan))
            verb(np.zeros((3, 4, 4, 3)))
        assert scene.layer_ids == []

    @pytest.mark.parametrize(
        ("asked", "message"),
        [
            ({"axis": "w"}, "axis"),
            ({"count": 0}, "count"),
            ({"density": 0}, "density"),
            ({"glyph": "banana"}, "glyph"),
            ({"at": [1], "along": [(0, 0), (1, 1)]}, "at="),
        ],
    )
    def test_what_is_refused(self, scene, asked, message):
        """Before anything is drawn."""
        flow = _eastward()
        with pytest.raises(ValueError, match=message):
            scene.vector_slices(flow, **asked)
