"""GPU deck.gl data-viz on the web tier — `arcs()` and `hexbin()`.

`arcs()` draws origin→destination arcs as a deck.gl `ArcLayer` (one arc per line's endpoints); `hexbin()` bins
points into hexagons as a `HexagonLayer`, coloured by an aggregate. Both ride the existing deck overlay path, so
the tests read back the recorded deck template (`m.layers[i]`) and the row array the drawer builds.

Lives under ``tests/web/``; needs the web extra.
"""

import geopandas as gpd
import pytest
from shapely.geometry import LineString, Point

from digitalearth.web import WebMap


@pytest.fixture(autouse=True)
def _need_engine():
    """Skip the module when the web extra is absent."""
    pytest.importorskip("maplibre")


@pytest.fixture
def lines():
    """Two origin→destination lines in EPSG:4326.

    Returns:
        The GeoDataFrame.
    """
    return gpd.GeoDataFrame(
        geometry=[
            LineString([(0.0, 0.0), (1.0, 1.0)]),
            LineString([(2.0, 2.0), (3.0, 1.0)]),
        ],
        crs=4326,
    )


@pytest.fixture
def points():
    """Three weighted points in EPSG:4326.

    Returns:
        The GeoDataFrame.
    """
    return gpd.GeoDataFrame(
        {"pop": [10.0, 20.0, 30.0]},
        geometry=[Point(0.0, 0.0), Point(0.1, 0.1), Point(0.2, 0.2)],
        crs=4326,
    )


def _drawn_layer(web_map):
    """Replay the build queue and return the single deck layer dict the map drew.

    Args:
        web_map: A `WebMap` a deck layer has been built on.

    Returns:
        The deck.gl layer dict applied to the overlay.
    """
    seen = []

    class Recorder:
        """Captures the deck overlay layers, without a real widget."""

        def add_deck_layers(self, layers, tooltip=None):
            seen.extend(layers)

    for entry in web_map._queued:
        web_map._apply_layer(Recorder(), entry)
    return seen[0]


class TestArcs:
    """`arcs()` draws one deck.gl ArcLayer with a source/target row per line."""

    def test_the_kind_and_type(self, lines):
        """The layer is registered as `deck_arc` and is a deck.gl ArcLayer."""
        web_map = WebMap().arcs(lines, name="flows")
        assert web_map.get_layer("flows").kind == "deck_arc"
        assert _drawn_layer(web_map)["@@type"] == "ArcLayer"

    def test_the_row_array_carries_endpoints(self, lines):
        """Each line becomes a row with its first coord as source and last as target."""
        rows = _drawn_layer(WebMap().arcs(lines))["data"]
        assert rows[0]["source"] == [0.0, 0.0]
        assert rows[0]["target"] == [1.0, 1.0]

    def test_width_reaches_the_template(self, lines):
        """`width=` reaches the ArcLayer's getWidth."""
        assert _drawn_layer(WebMap().arcs(lines, width=6.0))["getWidth"] == 6.0


class TestHexbin:
    """`hexbin()` draws one deck.gl HexagonLayer with a position row per point."""

    def test_the_kind_and_type(self, points):
        """The layer is registered as `deck_hexbin` and is a deck.gl HexagonLayer."""
        web_map = WebMap().hexbin(points, name="density")
        assert web_map.get_layer("density").kind == "deck_hexbin"
        assert _drawn_layer(web_map)["@@type"] == "HexagonLayer"

    def test_radius_and_aggregation(self, points):
        """`radius=` and `aggregate=` reach the template."""
        layer = _drawn_layer(
            WebMap().hexbin(points, radius=500, aggregate="sum", weight="pop")
        )
        assert layer["radius"] == 500.0
        assert layer["colorAggregation"] == "SUM"

    def test_a_weight_column_is_carried_per_row(self, points):
        """With a weight column, each row carries the position and the weight value."""
        rows = _drawn_layer(WebMap().hexbin(points, weight="pop"))["data"]
        assert rows[0]["position"] == [0.0, 0.0]
        assert rows[0]["pop"] == 10.0

    def test_no_weight_omits_the_accessor(self, points):
        """With no weight, the template carries no getColorWeight (deck's count default)."""
        assert "getColorWeight" not in _drawn_layer(WebMap().hexbin(points))

    def test_count_uses_decks_default_not_an_invalid_enum(self, points):
        """The default `count` aggregation omits colorAggregation (deck counts by default) — not "COUNT",
        which is not in deck.gl's SUM/MEAN/MIN/MAX enum."""
        layer = _drawn_layer(WebMap().hexbin(points))
        assert layer.get("colorAggregation") != "COUNT"
        assert "colorAggregation" not in layer
