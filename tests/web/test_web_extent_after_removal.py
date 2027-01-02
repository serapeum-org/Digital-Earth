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

from dataclasses import replace  # noqa: E402

import geopandas as gpd  # noqa: E402
import numpy as np  # noqa: E402
from pyramids.dataset import Dataset, GeoReference  # noqa: E402
from pyramids.netcdf.ugrid import MeshDataset  # noqa: E402
from shapely.geometry import Point, Polygon  # noqa: E402

import digitalearth.web.render.renderer as renderer  # noqa: E402
from digitalearth.base.spec import FigureSpec, LayerSpec  # noqa: E402
from digitalearth.web import WebMap  # noqa: E402

#: Two points near the origin, and the box around them.
NEAR = (0.0, 0.0)
NEAR_BOX = [0.0, 0.0, 1.0, 1.0]

#: Two points in East Asia, and the box around them.
FAR = (100.0, 40.0)
FAR_BOX = [100.0, 40.0, 101.0, 41.0]

#: Two points between the others, and the box around them.
BETWEEN = (50.0, 10.0)
BETWEEN_BOX = [50.0, 10.0, 51.0, 11.0]

#: Two files of points.
CLOUD = "tests/data/point_cloud_28992.copc.laz"
OTHER_CLOUD = "tests/data/point_cloud_28992.laz"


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


def _cells() -> gpd.GeoDataFrame:
    """Return two H3 cells with a place, which is what their extent is taken from.

    Returns:
        A GeoDataFrame in EPSG:4326.
    """
    return _points(NEAR).assign(h3=["8928308280fffff", "89283082803ffff"])


def _building() -> gpd.GeoDataFrame:
    """Return one roof near 5 E, 52 N.

    Returns:
        A GeoDataFrame in EPSG:4326 with a 3-D triangle.
    """
    roof = Polygon([(5.0, 52.0, 3.0), (5.001, 52.0, 3.0), (5.001, 52.001, 3.0)])
    return gpd.GeoDataFrame(
        {"surface_type": ["RoofSurface"]}, geometry=[roof], crs=4326
    )


def _cloud(web_map: WebMap) -> WebMap:
    """Add the points of a file to a map.

    Args:
        web_map: The map.

    Returns:
        The map.
    """
    pytest.importorskip("pointclouds", reason="reading a point cloud's file needs it")
    return web_map.point_cloud(CLOUD, name="same")


#: A layer of every kind whose builder notes an extent and whose drawer notes none, all named `same`.
NOTED_BY_THE_BUILDER = {
    "mesh": lambda m: m.trimesh(_mesh(), name="same"),
    "buildings": lambda m: m.buildings(_building(), name="same"),
    "cells": lambda m: m.cells(_cells(), value="pop", name="same"),
    "splats": lambda m: m.gaussian_splats([[0, 0, 0]], [1], at=(5, 52), name="same"),
    "cloud": _cloud,
}

#: The properties that say where such a layer is, and another value for each. Cells are a source of the figure.
PLACED_BY = [
    ("mesh", "polygons", [[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]]),
    ("buildings", "origin", [0.0, 0.0, 0.0]),
    ("buildings", "positions", [0.0, 0.0, 3.0, 9.0, 0.0, 3.0, 9.0, 9.0, 3.0]),
    ("splats", "at", (0.0, 0.0)),
    ("cloud", "file", {"address": OTHER_CLOUD, "most": 10, "crs": None}),
]


def _with_props(web_map: WebMap, **props: object) -> FigureSpec:
    """Return a map's own figure with some properties of its layer `same` changed.

    Args:
        web_map: The map.
        **props: The properties, and their new values.

    Returns:
        The figure, over the same sources.
    """
    figure = web_map.figure_spec
    layer = figure.layers.get("same")
    changed = replace(layer, symbology=layer.symbology.with_props(**props))
    return replace(figure, layers=figure.layers.replace(changed))


def _two_layers() -> WebMap:
    """Return a map with the near points and the far points.

    Returns:
        A map whose layers are `near` and `far`.
    """
    return WebMap().points(_points(NEAR), name="near").points(_points(FAR), name="far")


def _notes_and_declines(web_map: WebMap, data: object, layer: LayerSpec) -> None:
    """Stand in for a drawer that notes where its data is and then draws nothing.

    Args:
        web_map: The map being drawn, which is told of the far box.
        data: The layer's source, which is not read.
        layer: The layer's description, which is not read.
    """
    web_map._note_lonlat_bounds(FAR_BOX)


def _notes_and_refuses(web_map: WebMap, data: object, layer: LayerSpec) -> None:
    """Stand in for a drawer that notes where its data is and then refuses the layer.

    Args:
        web_map: The map being drawn, which is told of the far box.
        data: The layer's source, which is not read.
        layer: The layer's description, which is not read.

    Raises:
        RuntimeError: always.
    """
    web_map._note_lonlat_bounds(FAR_BOX)
    raise RuntimeError("this drawer draws nothing")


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


class TestAFigureDrawnOverALayerOfTheSameId:
    """A figure replaces what the map showed, so the map frames on the figure's layers only."""

    def test_the_old_data_no_longer_widens_the_frame(self):
        """Both maps name their layer `same`, over different data.

        Test scenario:
            No layer id goes away, so the extent was left as the union of the old data and the new:
            `[0.0, 0.0, 101.0, 41.0]`, while the map drew points at 100 to 101 E only.
        """
        web_map = WebMap().points(_points(NEAR), name="same")
        other = WebMap().points(_points(FAR), name="same")
        web_map.draw_figure(other.figure_spec)
        assert web_map.layer_ids == ["same"]
        assert web_map._data_bounds == FAR_BOX

    @pytest.mark.parametrize(
        "theirs",
        [
            lambda m: m.text(50.0, 50.0, "x", name="same"),
            lambda m: m.trimesh(_mesh(), name="same"),
        ],
        ids=["label", "mesh"],
    )
    def test_a_layer_that_notes_no_place_does_not_keep_the_old_one(self, theirs):
        """The figure's `same` is drawn by a drawer that notes no extent, over points near the origin.

        Args:
            theirs: Adds the figure's `same` to a map.

        Test scenario:
            With nothing noted for the new `same`, the extent of the old points stayed filed under the id,
            and the map framed `[0.0, 0.0, 101.0, 41.0]` beside the layer that is at 100 to 101 E.
        """
        figure = theirs(WebMap().points(_points(FAR), name="far")).figure_spec
        web_map = WebMap().points(_points(NEAR), name="same").draw_figure(figure)
        assert web_map._data_bounds == FAR_BOX
        assert web_map._layer_extents == {"far": FAR_BOX}

    def test_a_layer_the_figure_leaves_as_it_is_keeps_its_place(self):
        """A mesh that is not drawn again is framed where it was, under another label too.

        Test scenario:
            Only the builder of a mesh notes its extent, so what was filed for it may go only with the mesh.
        """
        web_map = WebMap().trimesh(_mesh(), name="bed")
        figure = web_map.figure_spec
        bed = replace(figure.layers.get("bed"), label="Sea bed")
        web_map.draw_figure(replace(figure, layers=figure.layers.replace(bed)))
        assert web_map.get_layer("bed").label == "Sea bed"
        assert web_map._data_bounds == [20.0, 30.0, 21.0, 31.0]

    @pytest.mark.parametrize("kind", NOTED_BY_THE_BUILDER)
    def test_a_layer_drawn_again_from_the_same_data_keeps_its_place(self, kind):
        """A layer whose drawer notes no extent is styled otherwise through the map's own figure.

        Args:
            kind: The entry of `NOTED_BY_THE_BUILDER` that is drawn.

        Test scenario:
            `replace_layer` refuses a mesh, which is recoloured this way. Before the fix the extent was
            dropped as the layer was drawn again, so the map opened on the default view.
        """
        web_map = NOTED_BY_THE_BUILDER[kind](WebMap())
        drawn, extent = web_map._renderer.drawn["same"], web_map._data_bounds
        web_map.draw_figure(_with_props(web_map, fill_color=[255, 0, 0, 255]))
        assert web_map._renderer.drawn["same"] is not drawn, "it is drawn again"
        assert extent is not None
        assert web_map._data_bounds == extent
        assert web_map.set_bounds().viewport.bounds.as_bbox() == extent

    @pytest.mark.parametrize(("kind", "name", "value"), PLACED_BY)
    def test_a_layer_drawn_in_another_place_does_not_keep_the_old_one(
        self, kind, name, value
    ):
        """The extent goes when a property that says where the layer is has another value.

        Args:
            kind: The entry of `NOTED_BY_THE_BUILDER` that is drawn, and then moved.
            name: The property.
            value: What the figure gives it.
        """
        web_map = NOTED_BY_THE_BUILDER[kind](WebMap())
        web_map.draw_figure(_with_props(web_map, **{name: value}))
        assert web_map._layer_extents == {}
        assert web_map._data_bounds is None

    def test_cells_of_another_table_do_not_keep_the_place_of_the_old_one(self):
        """Cells are read from a source, so another map's are told by the source and not by a property."""
        web_map = NOTED_BY_THE_BUILDER["cells"](WebMap())
        web_map.draw_figure(NOTED_BY_THE_BUILDER["cells"](WebMap()).figure_spec)
        assert web_map._data_bounds is None

    def test_a_layer_keeps_its_place_when_set_data_is_undone(self):
        """A figure from before `set_data` draws the cells whose extent is filed."""
        web_map = NOTED_BY_THE_BUILDER["cells"](WebMap())
        before = web_map.figure_spec
        web_map.set_data("same", _cells().iloc[:1]).draw_figure(before)
        assert web_map._data_bounds == NEAR_BOX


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


class TestALayerThatIsNotOnTheMap:
    """What was noted for a layer that is not on the map is not counted, and is not passed on."""

    def test_a_declined_layer_leaves_no_notes_for_the_next_layer(self, monkeypatch):
        """A builder notes its data before the drawer runs, and a declined layer takes those notes along.

        Args:
            monkeypatch: Makes every drawer decline while `far` is built.

        Test scenario:
            Left behind, the notes of `far` were filed under `between`, the next layer, so the map framed
            `[50.0, 10.0, 101.0, 41.0]` once `near` was removed.
        """
        web_map = WebMap().points(_points(NEAR), name="near")
        with monkeypatch.context() as patched:
            patched.setattr(renderer, "drawer_for", lambda kind: _notes_and_declines)
            web_map.points(_points(FAR), name="far")
        assert web_map.layer_ids == ["near"], (
            f"a declined layer is not on the map, got {web_map.layer_ids}"
        )
        web_map.points(_points(BETWEEN), name="between").remove_layer("near")
        assert web_map._data_bounds == BETWEEN_BOX, (
            f"the extent should be the box around `between`, got {web_map._data_bounds}"
        )

    def test_a_refused_layer_leaves_no_notes_for_the_next_layer(self, monkeypatch):
        """A layer whose drawer raised is taken back the same way, notes included.

        Args:
            monkeypatch: Makes every drawer raise while `far` is built.

        Test scenario:
            The refusal reaches the caller, and the next layer files its own extent alone.
        """
        web_map = WebMap().points(_points(NEAR), name="near")
        far = _points(FAR)
        with monkeypatch.context() as patched:
            patched.setattr(renderer, "drawer_for", lambda kind: _notes_and_refuses)
            with pytest.raises(RuntimeError, match="this drawer draws nothing"):
                web_map.points(far, name="far")
        web_map.points(_points(BETWEEN), name="between").remove_layer("near")
        assert web_map._data_bounds == BETWEEN_BOX, (
            f"the extent should be the box around `between`, got {web_map._data_bounds}"
        )

    def test_forgetting_a_layer_takes_back_the_extent_filed_under_it(self):
        """`_forget_layer` is total: an extent filed under the id goes with everything else recorded for it.

        Test scenario:
            No builder files an extent for a layer it then forgets, so one is filed by hand. The extent of
            the layer that stays is left alone.
        """
        web_map = WebMap().points(_points(NEAR), name="near")
        web_map._layer_extents["ghost"] = list(FAR_BOX)
        web_map._forget_layer("ghost")
        assert web_map._layer_extents == {"near": NEAR_BOX}, (
            f"only the extent of `near` should be left, got {web_map._layer_extents}"
        )

    def test_notes_for_a_layer_that_is_not_on_the_map_are_dropped(self):
        """`_file_extent` files nothing under an id the layer tree does not hold, and keeps nothing back.

        Test scenario:
            The far box is noted and filed for `nobody`. It is not kept for `near`, which is built next.
        """
        web_map = WebMap()
        web_map._note_lonlat_bounds(FAR_BOX)
        web_map._file_extent("nobody")
        assert web_map._layer_extents == {}, (
            f"nothing should be filed for a layer that is not on the map, got {web_map._layer_extents}"
        )
        web_map.points(_points(NEAR), name="near")
        assert web_map._layer_extents == {"near": NEAR_BOX}, (
            f"`near` should file its own extent alone, got {web_map._layer_extents}"
        )

    def test_an_extent_filed_under_no_layer_is_not_counted(self):
        """`_layers_extent` joins the extents of the layers in the tree, and `None` stands for no extent.

        Test scenario:
            An extent filed by hand under an id the tree does not hold leaves the union at the box around
            `near`; a map with no layer has no extent at all.
        """
        web_map = WebMap().points(_points(NEAR), name="near")
        web_map._layer_extents["ghost"] = list(FAR_BOX)
        assert web_map._layers_extent() == NEAR_BOX, (
            f"only `near` is on the map, got {web_map._layers_extent()}"
        )
        assert WebMap()._layers_extent() is None, "a map with no layer has no extent"


class TestWhatADrawerNotes:
    """The renderer files a drawer's notes under the layer it drew, and under nothing else."""

    def test_a_drawn_layer_is_filed_what_its_own_drawer_noted(self):
        """What is waiting for a builder's layer is not filed under a layer that is drawn meanwhile.

        Test scenario:
            The box between the others is noted first, then `near` is drawn again. `near` keeps the box
            around its own points, and the other box is still waiting.
        """
        web_map = WebMap().points(_points(NEAR), name="near")
        web_map._note_lonlat_bounds(BETWEEN_BOX)
        drawn = web_map._renderer.draw_layer(web_map.figure_spec, "near")
        assert drawn is web_map._renderer.drawn["near"], (
            "the layer should be drawn and recorded"
        )
        assert web_map._layer_extents == {"near": NEAR_BOX}, (
            f"`near` should be filed its own extent alone, got {web_map._layer_extents}"
        )
        assert web_map._noted_extent == BETWEEN_BOX, (
            f"what the builder noted should still be waiting, got {web_map._noted_extent}"
        )

    def test_a_drawer_that_declines_files_nothing(self, monkeypatch):
        """A layer that was not drawn keeps the extent it had, and the notes waiting for a builder stay.

        Args:
            monkeypatch: Makes the drawer note the far box and then decline.

        Test scenario:
            The box between the others is noted first, as a builder does before its layer has an id. The
            drawer's own note is neither filed under `near` nor mixed into what is waiting.
        """
        web_map = WebMap().points(_points(NEAR), name="near")
        web_map._note_lonlat_bounds(BETWEEN_BOX)
        monkeypatch.setattr(renderer, "drawer_for", lambda kind: _notes_and_declines)
        drawn = web_map._renderer.draw_layer(web_map.figure_spec, "near")
        assert drawn is None, f"a declined layer draws nothing, got {drawn!r}"
        assert web_map._layer_extents == {"near": NEAR_BOX}, (
            f"the extent of `near` should be as it was, got {web_map._layer_extents}"
        )
        assert web_map._noted_extent == BETWEEN_BOX, (
            f"what the builder noted should still be waiting, got {web_map._noted_extent}"
        )

    def test_a_drawer_that_refuses_leaves_the_notes_as_they_were(self, monkeypatch):
        """A drawer that raises after noting its data does not leave the note for the next layer.

        Args:
            monkeypatch: Makes the drawer note the far box and then raise.

        Test scenario:
            What was waiting before the drawer ran is what is waiting after the refusal.
        """
        web_map = WebMap().points(_points(NEAR), name="near")
        web_map._note_lonlat_bounds(BETWEEN_BOX)
        monkeypatch.setattr(renderer, "drawer_for", lambda kind: _notes_and_refuses)
        figure = web_map.figure_spec
        draws = web_map._renderer
        with pytest.raises(RuntimeError, match="this drawer draws nothing"):
            draws.draw_layer(figure, "near")
        assert web_map._noted_extent == BETWEEN_BOX, (
            f"what the builder noted should still be waiting, got {web_map._noted_extent}"
        )
        assert web_map._layer_extents == {"near": NEAR_BOX}, (
            f"the extent of `near` should be as it was, got {web_map._layer_extents}"
        )

    def test_a_refused_figure_leaves_each_layers_extent_as_it_was(self):
        """A layer drawn again before another was refused gets back the extent of its own data.

        Test scenario:
            The figure holds `same` with the far points and a layer of a kind that is not drawn. `same` is
            drawn again from the far points, then the refusal takes the change back. Before the extents
            were put back with it, `same` kept the far box, and the map framed it after a later removal.
        """
        figure = WebMap().points(_points(FAR), name="same").figure_spec
        undrawable = replace(
            figure, layers=figure.layers.add(LayerSpec("bad", "volume"))
        )
        web_map = WebMap().points(_points(NEAR), name="same")
        with pytest.raises(KeyError, match="does not draw 'volume' layers"):
            web_map.draw_figure(undrawable)
        assert web_map._layer_extents == {"same": NEAR_BOX}, (
            f"`same` should hold the extent of its own data, got {web_map._layer_extents}"
        )
        web_map.points(_points(BETWEEN), name="between").remove_layer("between")
        assert web_map._data_bounds == NEAR_BOX, (
            f"the map should frame the data it draws, got {web_map._data_bounds}"
        )
