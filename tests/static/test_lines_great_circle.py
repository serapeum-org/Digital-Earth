"""A `lines` layer described as following the great circle is drawn along it.

A figure can describe a line layer with the property `great_circle: True`: the source holds the caller's own
end points, and the drawer is to lay each line on the shortest path over the ground before it places it on
the map. This backend read the layer's other properties and not that one, so a figure carrying the flag was
drawn as the straight line between the end points, under a description still saying it followed the great
circle.

The first class pins the unflagged layer, which is every layer `Map.lines` itself describes. The second is
the flag.
"""

from dataclasses import replace

import matplotlib
import pytest

matplotlib.use("Agg")

import geopandas as gpd
import numpy as np
from pyramids.feature import FeatureCollection
from shapely.geometry import LineString

from digitalearth.base.spec import FigureSpec, LayerSpec, LayerTree
from digitalearth.static import Map

#: New York to Paris: far enough apart for the great circle to bow well north of both ends.
ATLANTIC = [(-74.0, 40.7), (2.3, 48.9)]

#: Tokyo to San Francisco, which is shortest across the 180th meridian.
PACIFIC = [(139.78, 35.55), (-122.38, 37.62)]

#: The northernmost of the two Atlantic end points, which a straight line between them never exceeds.
HIGHEST_END = 48.9


def _route(ends: list[tuple[float, float]]) -> FeatureCollection:
    """Return one two-point line in EPSG:4326.

    Args:
        ends: The line's two `(lon, lat)` end points.

    Returns:
        A pyramids `FeatureCollection` holding the line and one numeric column.
    """
    return FeatureCollection(
        gpd.GeoDataFrame({"v": [1.0]}, geometry=[LineString(ends)], crs=4326)
    )


def _flagged(layer: LayerSpec, flag: bool = True) -> LayerSpec:
    """Return a line layer's description with the `great_circle` property set.

    Args:
        layer: The description `Map.lines` recorded.
        flag: The value the property is given.

    Returns:
        The same layer, its properties carrying `great_circle`.
    """
    props = {**layer.symbology.props, "great_circle": flag}
    return replace(layer, symbology=replace(layer.symbology, props=props))


def _flagged_figure(first: Map, flag: bool = True) -> FigureSpec:
    """Return a map's figure with its one line layer, `route`, flagged.

    Args:
        first: A map holding a line layer named `route`.
        flag: The value the `great_circle` property is given.

    Returns:
        The figure, reading the same source as the map's own.
    """
    layers = LayerTree((_flagged(first.get_layer("route"), flag),))
    return replace(first.figure_spec, layers=layers)


def _paths(m: Map, layer_id: str = "route") -> list[np.ndarray]:
    """Return the vertex arrays of the paths one line layer drew.

    Args:
        m: The map holding the layer.
        layer_id: The line layer to read.

    Returns:
        One `(n, 2)` array of display coordinates per drawn path.
    """
    return [np.asarray(path) for path in m.artist(layer_id).get_segments()]


class TestAnUnflaggedLineIsDrawnAsGiven:
    """What `Map.lines` draws, and what a description without the flag draws, unchanged."""

    def test_the_callers_two_points_are_the_path(self):
        """A two-point line is drawn as two vertices, neither north of its ends.

        Test scenario:
            The line `Map.lines` describes carries no `great_circle` property, so nothing is inserted
            between its points.
        """
        with Map(crs=4326) as m:
            m.lines(_route(ATLANTIC), name="route")
            assert "great_circle" not in m.get_layer("route").symbology.props
            (path,) = _paths(m)
            assert len(path) == 2
            assert float(path[:, 1].max()) == pytest.approx(HIGHEST_END)

    def test_a_flag_that_is_false_changes_nothing(self):
        """`great_circle: False` is the straight line, as the property's absence is.

        Test scenario:
            A writer may record the flag either way. Only a true one asks for the geodesic.
        """
        with Map(crs=4326) as first:
            first.lines(_route(ATLANTIC), name="route")
            m = Map.from_figure(_flagged_figure(first, flag=False))
            try:
                (path,) = _paths(m)
                assert len(path) == 2
            finally:
                m.close()


class TestAFlaggedLineFollowsTheGreatCircle:
    """A description carrying `great_circle: True` is drawn along the shortest path over the ground."""

    def test_the_path_is_densified_and_bows_north(self):
        """The drawn path has the points between, and reaches latitudes neither end does.

        Test scenario:
            New York to Paris. The straight line tops out at Paris, 48.9 N; the great circle passes
            52.4 N over the Atlantic. Two vertices and a maximum of 48.9 were what was drawn.
        """
        with Map(crs=4326) as first:
            first.lines(_route(ATLANTIC), name="route")
            m = Map.from_figure(_flagged_figure(first))
            try:
                (path,) = _paths(m)
                assert len(path) > 2
                assert float(path[:, 1].max()) == pytest.approx(52.38, abs=0.01)
            finally:
                m.close()

    def test_the_ends_are_still_the_callers(self):
        """Densifying inserts points; it does not move the two the caller gave.

        Test scenario:
            The first and last vertices of the drawn path are the line's own end points.
        """
        with Map(crs=4326) as first:
            first.lines(_route(ATLANTIC), name="route")
            m = Map.from_figure(_flagged_figure(first))
            try:
                (path,) = _paths(m)
                assert tuple(path[0]) == pytest.approx(ATLANTIC[0])
                assert tuple(path[-1]) == pytest.approx(ATLANTIC[1])
            finally:
                m.close()

    def test_the_description_still_carries_the_flag(self):
        """The property survives the trip, so the figure the map reports can be drawn the same again.

        Test scenario:
            The flag is read at draw time and left in the description, where the next reader finds it.
        """
        with Map(crs=4326) as first:
            first.lines(_route(ATLANTIC), name="route")
            m = Map.from_figure(_flagged_figure(first))
            try:
                assert m.get_layer("route").symbology.props["great_circle"] is True
            finally:
                m.close()

    def test_a_line_over_the_180th_meridian_is_cut_there(self):
        """A path that is shortest across the date line is drawn in two parts, not across the map.

        Test scenario:
            Tokyo to San Francisco. Drawn as one path in longitude and latitude, the step from +180 to
            -180 would be a line across the whole world. No drawn step is that long, and the two parts
            meet the meridian from either side.
        """
        with Map(crs=4326) as first:
            first.lines(_route(PACIFIC), name="route")
            m = Map.from_figure(_flagged_figure(first))
            try:
                paths = _paths(m)
                assert len(paths) == 2
                longest_step = max(
                    float(np.abs(np.diff(path[:, 0])).max()) for path in paths
                )
                assert longest_step < 180.0
                assert sorted(float(abs(path[:, 0]).max()) for path in paths) == (
                    pytest.approx([180.0, 180.0])
                )
            finally:
                m.close()

    def test_flagging_a_drawn_layer_redraws_it_along_the_great_circle(self):
        """The flag reaches the drawer by `replace_layer` as well as by a figure read back.

        Test scenario:
            The same map, the same data: the layer is drawn straight, its description is replaced by the
            flagged one, and the path it draws afterwards is the densified one.
        """
        with Map(crs=4326) as m:
            m.lines(_route(ATLANTIC), name="route")
            m.replace_layer(_flagged(m.get_layer("route")))
            (path,) = _paths(m)
            assert len(path) > 2
            assert float(path[:, 1].max()) > HIGHEST_END
