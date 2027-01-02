"""A builder that refuses its arguments leaves nothing on the map for the next layer.

A builder places its data, and colours it, before its layer has an id. Where the data is and the classes it was
coloured with wait on the map, and are filed under the layer once it is indexed. A builder that raised before that
left them waiting: the next layer was recorded as covering data it does not hold, and could be given a colour key
it was never classified with. The map also went on framing the place of the layer that was refused.

What was noted is now taken back when a public method of the map raises, whichever builder it is.
"""

import pytest

pytest.importorskip("maplibre")

import inspect  # noqa: E402
from collections.abc import Callable  # noqa: E402
from typing import Any  # noqa: E402

import geopandas as gpd  # noqa: E402
import numpy as np  # noqa: E402
from pyramids.dataset import Dataset, GeoReference  # noqa: E402
from pyramids.netcdf.ugrid import MeshDataset  # noqa: E402
from shapely.geometry import LineString, Point, box  # noqa: E402

import digitalearth.web.render.renderer as renderer  # noqa: E402
from digitalearth.web import WebMap  # noqa: E402

#: The box around the layer that is on the map before a builder is refused.
NEAR_BOX = [0.0, 0.0, 1.0, 1.0]

#: The box around the layer that is added after the refusal.
NEXT_BOX = [50.0, 20.0, 51.0, 21.0]


def _points(lon: float = 100.0, lat: float = 40.0) -> gpd.GeoDataFrame:
    """Return two points a degree apart, by default in East Asia, where the refused data is.

    Args:
        lon: The longitude of the first point.
        lat: The latitude of the first point.

    Returns:
        A GeoDataFrame in EPSG:4326 with a column of numbers.
    """
    return gpd.GeoDataFrame(
        {"pop": [1.0, 2.0], "cell": ["8928308280fffff", "8928308280bffff"]},
        geometry=[Point(lon, lat), Point(lon + 1.0, lat + 1.0)],
        crs=4326,
    )


def _areas() -> gpd.GeoDataFrame:
    """Return the points in East Asia as small squares."""
    frame = _points()
    return frame.set_geometry(
        [box(p.x, p.y, p.x + 0.1, p.y + 0.1) for p in frame.geometry]
    )


def _paths() -> gpd.GeoDataFrame:
    """Return the points in East Asia as the starts of short lines."""
    frame = _points()
    return frame.set_geometry(
        [LineString([(p.x, p.y), (p.x + 0.1, p.y + 0.1)]) for p in frame.geometry]
    )


def _raster() -> Dataset:
    """Return an 8 x 8 raster over 100 to 102 E, 38 to 40 N."""
    return Dataset.from_array(
        arr=np.arange(64.0).reshape(8, 8),
        geo_ref=GeoReference(geo=(100.0, 0.25, 0.0, 40.0, 0.0, -0.25), epsg=4326),
        no_data_value=-9999.0,
    )


def _mesh() -> MeshDataset:
    """Return a one-triangle mesh over 100 to 101 E, 40 to 41 N."""
    return MeshDataset.from_arrays(
        node_x=np.array([100.0, 101.0, 101.0]),
        node_y=np.array([40.0, 40.0, 41.0]),
        face_node_connectivity=np.array([[0, 1, 2]], dtype=np.intp),
        data={"v": np.arange(1.0)},
        data_locations={"v": "face"},
        epsg=4326,
    )


#: One refused call for every builder that notes where its data is before it refuses an argument.
REFUSED: dict[str, Callable[[WebMap], Any]] = {
    "points": lambda m: m.points(_points(), column="depth"),
    "lines": lambda m: m.lines(_paths(), column="depth"),
    "polygons": lambda m: m.polygons(_areas(), column="depth"),
    "choropleth": lambda m: m.choropleth(_areas(), column="depth"),
    "bivariate": lambda m: m.bivariate(_areas(), "pop", "depth"),
    "labels": lambda m: m.labels(_points(), "depth"),
    "contours": lambda m: m.contours(_raster(), cmap="no-such-map"),
    "heatmap": lambda m: m.heatmap(_points(), weight="depth"),
    "cluster": lambda m: m.cluster(_points(), color_by="depth"),
    "deck_scatter": lambda m: m.deck_scatter(_points(), fill_color=None),
    "deck_polygons": lambda m: m.deck_polygons(_areas(), fill_color=None),
    "arcs": lambda m: m.arcs(_paths(), source_color=None),
    "hexbin": lambda m: m.hexbin(_points(), weight="depth"),
    "gridbin": lambda m: m.gridbin(_points(), weight="depth"),
    "density_contours": lambda m: m.density_contours(_points(), cell_size="wide"),
    "trips": lambda m: m.trips(_paths(), timestamps="depth"),
    "cells": lambda m: m.cells(_points(), "cell", value="depth"),
    "columns": lambda m: m.columns(_points(), "depth"),
    "trimesh": lambda m: m.trimesh(_mesh(), fill_color=None),
    "dot_density": lambda m: m.dot_density(_areas(), columns="depth"),
    "feature_charts": lambda m: m.feature_charts(_points(), columns=["depth"]),
    "extrusion": lambda m: m.extrusion(_areas(), height="pop", column="depth"),
    "point_cloud": lambda m: m.point_cloud(_points(), value_column="depth"),
    "timeslider": lambda m: m.timeslider(_points(), kdim="depth"),
}

#: Refused calls that had coloured the data by `pop` before they refused another argument.
REFUSED_WHEN_COLOURED: dict[str, Callable[[WebMap], Any]] = {
    "lines": lambda m: m.lines(_paths(), column="pop", width_column="depth"),
    "columns": lambda m: m.columns(_points(), "depth", column="pop"),
    "cells": lambda m: m.cells(_points(), "cell", value="pop", height="depth"),
}


def _near() -> WebMap:
    """Return a map with one layer named `near`, over 0 to 1 E."""
    return WebMap().points(_points(0.0, 0.0), name="near")


class TestARefusedBuilderLeavesTheFrame:
    """After a builder raises, the map frames what it framed, and the next layer covers its own data."""

    @pytest.mark.parametrize("refused", REFUSED.values(), ids=REFUSED)
    def test_the_map_frames_what_it_framed(self, refused):
        """The place of the refused data is not in the frame.

        Args:
            refused: The call, which notes data in East Asia and then refuses an argument.

        Test scenario:
            Before the fix every one of these left the map framing `[0, 0, 101, 41]` or thereabouts, with
            only the layer at 0 to 1 E on it.
        """
        web_map = _near()
        with pytest.raises((KeyError, TypeError, ValueError)):
            refused(web_map)
        assert web_map.layer_ids == ["near"]
        assert web_map.set_bounds().viewport.bounds.as_bbox() == NEAR_BOX

    @pytest.mark.parametrize("refused", REFUSED.values(), ids=REFUSED)
    def test_the_next_layer_is_filed_with_its_own_extent(self, refused):
        """Nothing the refused builder noted is counted to the layer that is built after it.

        Args:
            refused: The call, which notes data in East Asia and then refuses an argument.
        """
        web_map = _near()
        with pytest.raises((KeyError, TypeError, ValueError)):
            refused(web_map)
        web_map.points(_points(50.0, 20.0), name="next").remove_layer("near")
        assert web_map._layer_extents == {"next": NEXT_BOX}
        assert web_map.set_bounds().viewport.bounds.as_bbox() == NEXT_BOX

    def test_the_first_call_on_a_map_can_be_the_refused_one(self):
        """A map that framed nothing frames nothing after the refusal."""
        web_map = WebMap()
        with pytest.raises(KeyError, match="column 'depth' not found"):
            REFUSED["points"](web_map)
        assert web_map._map_view() is None
        with pytest.raises(ValueError, match="nothing to frame on"):
            web_map.set_bounds()

    def test_a_view_widened_by_new_data_is_kept(self):
        """`set_data` widens the view beside the old data, and a later refusal does not narrow it."""
        web_map = _near().set_data("near", _points(50.0, 20.0))
        with pytest.raises(KeyError, match="column 'depth' not found"):
            REFUSED["points"](web_map)
        assert web_map.set_bounds().viewport.bounds.as_bbox() == [0.0, 0.0, 51.0, 21.0]

    def test_a_builder_written_in_a_subclass_is_covered_too(self):
        """A caller's own builder needs nothing of its own to leave the frame alone.

        Test scenario:
            The subclass adds a builder that places its data, and refuses after the place was noted.
        """

        class Checked(WebMap):
            """A map whose own builder places its data and then refuses it."""

            def gauges(self, features: gpd.GeoDataFrame) -> "Checked":
                """Place the features, and refuse them."""
                self._display_gdf(features, method="gauges")
                raise ValueError("no gauge reports a level")

        assert Checked.points is WebMap.points, (
            "an inherited builder is covered already"
        )
        web_map = Checked().points(_points(0.0, 0.0), name="near")
        far = _points()
        with pytest.raises(ValueError, match="no gauge reports a level"):
            web_map.gauges(far)
        assert web_map.set_bounds().viewport.bounds.as_bbox() == NEAR_BOX

    def test_a_call_that_is_interrupted_leaves_the_frame_too(self, monkeypatch):
        """Stopping a cell while a layer is built takes the notes back as a refusal does.

        Args:
            monkeypatch: Raises `KeyboardInterrupt` once the builder has placed its data.
        """

        def stopped(*args: object, **kwargs: object) -> None:
            """Stand in for the kernel being interrupted."""
            raise KeyboardInterrupt

        web_map, far = _near(), _points()
        monkeypatch.setattr(WebMap, "_index_layer", stopped)
        with pytest.raises(KeyboardInterrupt):
            web_map.points(far)
        assert web_map.set_bounds().viewport.bounds.as_bbox() == NEAR_BOX
        assert web_map._noted_extent is None

    def test_layers_a_refused_call_did_add_are_still_framed(self):
        """A call that added a layer before it raised leaves that layer on the map, and in the frame.

        Test scenario:
            The subclass adds a layer over the next box, places data in East Asia and raises. What is on
            the map is framed, and the data that became no layer is not.
        """

        class Halfway(WebMap):
            """A map whose own builder raises between two layers."""

            def gauges(self) -> "Halfway":
                """Add one layer, place the data of a second, and raise."""
                self.points(_points(50.0, 20.0), name="next", column="pop")
                self._display_gdf(_points(), method="gauges")
                raise RuntimeError("stopped")

        web_map = Halfway().points(_points(0.0, 0.0), name="near")
        with pytest.raises(RuntimeError, match="stopped"):
            web_map.gauges()
        assert web_map.layer_ids == ["near", "next"]
        assert web_map.set_bounds().viewport.bounds.as_bbox() == [0.0, 0.0, 51.0, 21.0]
        assert web_map.last_legend is web_map._legends["next"]


class TestARefusedBuilderLeavesTheColourKey:
    """The classes a refused builder worked out belong to no layer, and describe none."""

    @pytest.mark.parametrize(
        "refused", REFUSED_WHEN_COLOURED.values(), ids=REFUSED_WHEN_COLOURED
    )
    def test_the_next_layer_is_given_no_key(self, refused):
        """A layer added after the refusal has no key it was never classified with.

        Args:
            refused: The call, which colours its data by `pop` and then refuses another column.

        Test scenario:
            The caller's own layer names the field its colour shows and has no classes. Before the fix it
            was filed under the refused builder's, so `colorbar()` explained it with those colours.
        """
        web_map = _near()
        with pytest.raises(KeyError, match="depth"):
            refused(web_map)
        web_map.add_layer(lambda widget: None, name="own", color_field="depth")
        assert web_map._legends == {}
        with pytest.raises(
            ValueError, match="'own' was not drawn with a classification"
        ):
            web_map.colorbar("own")

    @pytest.mark.parametrize(
        "refused", REFUSED_WHEN_COLOURED.values(), ids=REFUSED_WHEN_COLOURED
    )
    def test_the_latest_classes_are_those_of_a_layer_on_the_map(self, refused):
        """`last_legend` and `last_breaks` go on describing the layer classified before the refusal.

        Args:
            refused: The call, which colours its data by `pop` and then refuses another column.
        """
        web_map = WebMap().points(_points(0.0, 0.0), name="near", column="pop")
        was = (web_map.last_legend, list(web_map.last_breaks))
        with pytest.raises(KeyError, match="depth"):
            refused(web_map)
        assert web_map.last_legend is was[0]
        assert web_map.last_breaks == was[1]

    def test_a_refusal_that_classified_nothing_changes_no_classes(self):
        """The levels of density contours are not the values of their key, and a refused call keeps both.

        Test scenario:
            The key of the contours shows even steps of the ramp. Before the fix `last_breaks` was worked out
            from it after any refusal, so the levels 2, 5 and 20 were read back as 2, 6.5, 11, 15.5 and 20.
        """
        web_map = WebMap().density_contours(_points(0.0, 0.0), levels=[2, 5, 20])
        legend = web_map.last_legend
        with pytest.raises(KeyError, match="no layer 'nope' on this map"):
            web_map.get_layer("nope")
        assert web_map.last_breaks == [2.0, 5.0, 20.0]
        assert web_map.last_legend is legend

    def test_a_refusal_that_classified_puts_the_levels_back(self):
        """The classes a refused builder worked out are replaced by the levels that are drawn."""
        web_map = WebMap().density_contours(_points(0.0, 0.0), levels=[2, 5, 20])
        legend = web_map.last_legend
        with pytest.raises(KeyError, match="depth"):
            REFUSED_WHEN_COLOURED["lines"](web_map)
        assert web_map.last_breaks == [2.0, 5.0, 20.0]
        assert web_map.last_legend is legend

    def test_a_layer_that_is_refused_as_it_is_drawn_puts_the_classes_back(
        self, monkeypatch
    ):
        """The layer classified last is described after the refusal, also when another one is on top.

        Args:
            monkeypatch: Makes the drawer raise once the layer and its classes are filed.

        Test scenario:
            The layer is taken off the map as the drawer raises, and the topmost classified layer was then
            described, which is not the one that was classified last.
        """

        def refuses(web_map: WebMap, data: object, layer: object) -> None:
            """Stand in for a drawer that cannot draw the layer."""
            raise RuntimeError("this drawer draws nothing")

        web_map = WebMap().points(_points(0.0, 0.0), name="top", column="pop")
        web_map.points(_points(0.0, 0.0), name="last", column="pop", cmap="magma")
        web_map.move_layer("last", 0)
        legend, far = web_map.last_legend, _points()
        monkeypatch.setattr(renderer, "drawer_for", lambda kind: refuses)
        with pytest.raises(RuntimeError, match="this drawer draws nothing"):
            web_map.points(far, name="far", column="pop")
        assert web_map.last_legend is legend
        assert web_map._filed_legend is legend

    def test_a_call_that_added_a_plain_layer_puts_the_levels_back(self):
        """A call may add a layer without classes, classify the next one and raise.

        Test scenario:
            The layer it added stays, and no layer has the classes it worked out after that. The levels of
            the contours are still the last classes on the map.
        """

        class Halfway(WebMap):
            """A map whose own builder raises once it has coloured its second layer."""

            def gauges(self) -> "Halfway":
                """Add one layer without classes, and have the second refused."""
                self.points(_points(50.0, 20.0), name="next")
                self._color_expr(_points()["pop"], "pop", None, 5, "viridis")
                raise RuntimeError("stopped")

        web_map = Halfway().density_contours(_points(0.0, 0.0), levels=[2, 5, 20])
        with pytest.raises(RuntimeError, match="stopped"):
            web_map.gauges()
        assert web_map.layer_ids[-1] == "next"
        assert web_map.last_breaks == [2.0, 5.0, 20.0]
        assert web_map.last_legend["column"] == "count"

    def test_the_classes_of_a_layer_the_call_added_are_described(self):
        """A call may add a layer with classes, classify the next one and raise.

        Test scenario:
            The contours the call added stay on the map, so their levels are the last classes, and not the
            ones that were worked out after them.
        """

        class Halfway(WebMap):
            """A map whose own builder raises with or without classes that belong to no layer."""

            def gauges(self, coloured: bool) -> "Halfway":
                """Add one classified layer, and have the second refused."""
                self.density_contours(_points(50.0, 20.0), levels=[2, 5, 20])
                if coloured:
                    self._color_expr(_points()["pop"], "pop", None, 5, "viridis")
                raise RuntimeError("stopped")

        web_map = Halfway().points(_points(0.0, 0.0), name="near", column="pop")
        with pytest.raises(RuntimeError, match="stopped"):
            web_map.gauges(False)
        contours = web_map._legends[web_map.layer_ids[-1]]
        assert web_map.last_legend is contours
        assert web_map.last_breaks == [2.0, 5.0, 20.0]
        with pytest.raises(RuntimeError, match="stopped"):
            web_map.gauges(True)
        assert web_map.last_legend is web_map._legends[web_map.layer_ids[-1]]

    def test_the_units_of_a_refused_raster_are_not_kept(self):
        """`last_units` is put back with the classes when a raster is refused after they were read."""
        web_map = WebMap().field(_raster(), name="rain", units="mm")
        store = "examples/data/sea_surface_temperature.zarr"
        limits = (0.0, float("nan"))
        with pytest.raises(ValueError, match="limits"):
            web_map.zarr(store, "sst", limits=limits)
        assert web_map.last_units == "mm"


class TestThePublicMethodsStayWhatTheyAre:
    """Taking the notes back changes nothing a caller, or a reader of the class, can see."""

    def test_a_builder_keeps_its_name_signature_and_docstring(self):
        """What a notebook shows for `WebMap.points?` is the builder's own."""
        from digitalearth.web.builders.vector import VectorMixin

        assert WebMap.points.__name__ == "points"
        assert WebMap.points.__doc__ == VectorMixin.points.__doc__
        assert inspect.signature(WebMap.points) == inspect.signature(VectorMixin.points)

    def test_a_refusal_reaches_the_caller_unchanged(self):
        """The error is the builder's own, and is not wrapped in another."""
        web_map = WebMap()
        with pytest.raises(KeyError) as caught:
            REFUSED["points"](web_map)
        assert caught.value.args == (
            "column 'depth' not found in the feature attributes",
        )
        assert caught.value.__cause__ is None
