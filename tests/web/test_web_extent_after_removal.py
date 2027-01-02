"""The extent a map frames on follows the layers that are left.

The map keeps the lon/lat extent of what was added, and frames on it when the caller chose no view. That
extent was a running union: each layer widened it, and it was cleared only when the last layer went. So after
`remove_layer("far")` the map still opened on the place the removed layer had been, and `set_bounds()` framed
it.

Each layer's extent is now kept beside the union, and the union is rebuilt from the layers that are left when
one goes. The first class pins the union of maps that only add layers, which must not move.
"""

import pytest

pytest.importorskip("maplibre")

import geopandas as gpd  # noqa: E402
import numpy as np  # noqa: E402
from pyramids.dataset import Dataset, GeoReference  # noqa: E402
from pyramids.netcdf.ugrid import MeshDataset  # noqa: E402
from shapely.geometry import Point  # noqa: E402

from digitalearth.web import WebMap  # noqa: E402

#: Two points near the origin, and the box around them.
NEAR = (0.0, 0.0)
NEAR_BOX = [0.0, 0.0, 1.0, 1.0]

#: Two points in East Asia, and the box around them.
FAR = (100.0, 40.0)
FAR_BOX = [100.0, 40.0, 101.0, 41.0]


def _points(corner: tuple[float, float]) -> gpd.GeoDataFrame:
    """Return two points, one at `corner` and one a degree north-east of it.

    Args:
        corner: The longitude and latitude of the first point.

    Returns:
        A GeoDataFrame in EPSG:4326.
    """
    lon, lat = corner
    return gpd.GeoDataFrame(
        {"pop": [1.0, 2.0]},
        geometry=[Point(lon, lat), Point(lon + 1.0, lat + 1.0)],
        crs=4326,
    )


def _raster() -> Dataset:
    """Return a 2 x 2 raster over 10 to 12 E, 50 to 52 N.

    Returns:
        A one-band dataset in EPSG:4326.
    """
    return Dataset.from_array(
        arr=np.arange(4.0).reshape(2, 2),
        geo_ref=GeoReference(geo=(10.0, 1.0, 0.0, 52.0, 0.0, -1.0), epsg=4326),
        no_data_value=-9999.0,
    )


def _mesh() -> MeshDataset:
    """Return a one-triangle mesh over 20 to 21 E, 30 to 31 N.

    Returns:
        A mesh dataset in EPSG:4326.
    """
    return MeshDataset.from_arrays(
        node_x=np.array([20.0, 21.0, 21.0]),
        node_y=np.array([30.0, 30.0, 31.0]),
        face_node_connectivity=np.array([[0, 1, 2]], dtype=np.intp),
        data={"v": np.arange(1.0)},
        data_locations={"v": "face"},
        epsg=4326,
    )


def _two_layers() -> WebMap:
    """Return a map with the near points and the far points.

    Returns:
        A map whose layers are `near` and `far`.
    """
    return WebMap().points(_points(NEAR), name="near").points(_points(FAR), name="far")


class TestAMapThatOnlyAddsLayers:
    """The union of what was added is what it was."""

    def test_each_layer_widens_the_extent(self):
        """Two layers frame the box around both."""
        web_map = _two_layers()
        assert web_map._data_bounds == [0.0, 0.0, 101.0, 41.0]
        assert web_map._map_view()["bounds"] == [0.0, 0.0, 101.0, 41.0]

    def test_a_layer_with_no_extent_leaves_it_alone(self):
        """A label has no extent of its own."""
        web_map = WebMap().points(_points(NEAR), name="near").text(50.0, 50.0, "x")
        assert web_map._data_bounds == NEAR_BOX

    def test_a_layer_is_moved_by_whole_turns_to_lie_beside_the_others(self):
        """Longitudes counted from 0 to 360 and from -180 to 180 are joined where they are neighbours."""
        web_map = WebMap().points(_points((230.0, 0.0)), name="counted-on")
        web_map.points(_points((-100.0, 0.0)), name="counted-back")
        assert web_map._data_bounds == [230.0, 0.0, 261.0, 1.0]

    def test_a_hidden_layer_still_counts(self):
        """Hiding a layer does not take it out of the frame."""
        web_map = _two_layers().set_visible("far", False)
        assert web_map.set_bounds()._map_view()["bounds"] == [0.0, 0.0, 101.0, 41.0]

    def test_new_data_widens_the_extent_beside_the_old(self):
        """`set_data` takes in the new data and keeps the place the old data was."""
        web_map = WebMap().points(_points(NEAR), name="near")
        web_map.set_data("near", _points(FAR))
        assert web_map._data_bounds == [0.0, 0.0, 101.0, 41.0]

    def test_removing_the_last_layer_clears_the_extent(self):
        """With nothing on the map there is nothing to frame on."""
        web_map = WebMap().points(_points(NEAR), name="near").remove_layer("near")
        assert web_map._data_bounds is None
        with pytest.raises(ValueError, match="nothing to frame on"):
            web_map.set_bounds()


class TestAfterALayerIsRemoved:
    """The extent is the union of the layers that are left."""

    def test_the_removed_layer_no_longer_widens_the_frame(self):
        """The map opens on the layer that is left.

        Test scenario:
            Before the fix the extent stayed `[0.0, 0.0, 101.0, 41.0]` after `far` was removed, and
            `set_bounds()` framed it.
        """
        web_map = _two_layers().remove_layer("far")
        assert web_map._data_bounds == NEAR_BOX
        assert web_map._map_view()["bounds"] == NEAR_BOX
        assert web_map.set_bounds()._fit["bounds"] == NEAR_BOX

    def test_the_first_layer_can_go_too(self):
        """Which layer was added first makes no difference."""
        assert _two_layers().remove_layer("near")._data_bounds == FAR_BOX

    def test_a_layer_in_the_middle_goes_without_the_others(self):
        """The extent is rebuilt from every layer that is left, not cut back to an earlier one."""
        web_map = _two_layers().points(_points((50.0, 10.0)), name="between")
        assert web_map.remove_layer("far")._data_bounds == [0.0, 0.0, 51.0, 11.0]

    def test_nothing_is_framed_when_no_layer_that_is_left_has_an_extent(self):
        """A label alone gives the map no place to open on."""
        web_map = WebMap().points(_points(FAR), name="far").text(0.0, 0.0, "x")
        web_map.remove_layer("far")
        assert web_map._data_bounds is None
        assert web_map._map_view() is None

    def test_a_raster_and_a_mesh_are_followed_like_points(self):
        """A layer whose drawer frames it, and one whose builder does, each take their own extent along."""
        web_map = WebMap().field(_raster(), name="band").trimesh(_mesh(), name="bed")
        web_map.points(_points(NEAR), name="near")
        assert web_map._data_bounds == [0.0, 0.0, 21.0, 52.0]
        assert web_map.remove_layer("near")._data_bounds == [10.0, 30.0, 21.0, 52.0]
        assert web_map.remove_layer("band")._data_bounds == [20.0, 30.0, 21.0, 31.0]

    def test_a_layer_that_was_moved_beside_another_is_left_where_its_own_data_is(self):
        """Once the layer it was moved beside has gone, the layer frames its longitudes as they were given."""
        web_map = WebMap().points(_points((230.0, 0.0)), name="counted-on")
        web_map.points(_points((-100.0, 0.0)), name="counted-back")
        assert web_map.remove_layer("counted-on")._data_bounds == [
            -100.0,
            0.0,
            -99.0,
            1.0,
        ]

    def test_a_layer_that_notes_its_extent_once_it_is_on_the_map_is_followed_too(self):
        """A scan of splats notes where it stands after it is added, and takes that along when it goes."""
        scan = ([[0, 0, 0], [100, 50, 10]], [1, 2])
        alone = WebMap().gaussian_splats(*scan, at=(5.12, 52.09), name="scan")
        web_map = WebMap().gaussian_splats(*scan, at=(5.12, 52.09), name="scan")
        web_map.points(_points(NEAR), name="near")
        assert web_map._data_bounds[:2] == NEAR_BOX[:2]
        assert web_map.remove_layer("near")._data_bounds == alone._data_bounds
        web_map.points(_points(NEAR), name="near").remove_layer("scan")
        assert web_map._data_bounds == NEAR_BOX

    def test_a_layer_added_again_widens_the_extent_again(self):
        """Removing and adding back ends where adding once did."""
        web_map = _two_layers().remove_layer("far").points(_points(FAR), name="far")
        assert web_map._data_bounds == [0.0, 0.0, 101.0, 41.0]

    def test_a_hidden_layer_that_is_left_still_counts(self):
        """The rule for a hidden layer is the one it was."""
        web_map = _two_layers().points(_points((50.0, 10.0)), name="between")
        web_map.set_visible("far", False).remove_layer("between")
        assert web_map._data_bounds == [0.0, 0.0, 101.0, 41.0]

    def test_a_figure_drawn_over_the_layers_takes_their_extent_away(self):
        """The layers a drawn figure replaced no longer widen the frame."""
        web_map = WebMap().points(_points(NEAR), name="near")
        web_map.draw_figure(WebMap().points(_points(FAR), name="far").figure_spec)
        assert web_map.layer_ids == ["far"]
        assert web_map._data_bounds == FAR_BOX

    def test_a_refused_change_leaves_each_layers_extent_as_it_was(self):
        """New data that cannot be drawn is taken back, and a later removal frames the old data."""
        web_map = _two_layers()
        band = _raster()
        with pytest.raises(TypeError):
            web_map.set_data("near", band)
        assert web_map.remove_layer("far")._data_bounds == NEAR_BOX
