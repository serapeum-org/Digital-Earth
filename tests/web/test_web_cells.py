"""Grid cells drawn from their ids, columns on points, square bins, and arcs along a great circle.

The whole file `importorskip`s maplibre, so it SKIPs under `-e dev` and RUNs under `-e web`.
"""

import datetime
from decimal import Decimal

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import LineString, Point, Polygon

pytest.importorskip("maplibre", reason="the web tier needs the web environment")

from digitalearth.base.symbology import MISSING_COLOR
from digitalearth.web import WebMap
from digitalearth.web.builders.cells import CELL_SYSTEMS
from digitalearth.web.builders.deckrows import row_colors

H3 = ["8928308280fffff", "89283082803ffff", "8928308280bffff"]


def _deck(web_map):
    """Return the page's one deck.gl layer."""
    calls = web_map.render().to_dict()["calls"]
    ((layers, _),) = [args for name, args in calls if name == "addDeckOverlay"]
    return layers[0]


@pytest.fixture
def table():
    """Return three H3 cells with a count, a class and no geometry."""
    return pd.DataFrame({"h3": H3, "count": [2.0, 4.0, None], "use": ["a", "b", "a"]})


@pytest.fixture
def wells():
    """Return two points with a depth."""
    return gpd.GeoDataFrame(
        {"depth": [10.0, 30.0]}, geometry=[Point(0, 0), Point(1, 1)], crs=4326
    )


class TestRowColors:
    """A row takes the colour its legend shows for it."""

    GREY = [204, 204, 204, 255]

    @pytest.mark.parametrize(
        ("fill", "values", "colors"),
        [
            (
                {
                    "kind": "categorical",
                    "values": ["a", "b"],
                    "colors": ["#f00", "#00f"],
                },
                ["b", "a", "z", None],
                ["#00f", "#f00", None, None],
            ),
            (
                {
                    "kind": "graduated",
                    "values": [0, 10, 20],
                    "colors": ["#f00", "#00f"],
                },
                [0, 9.9, 10, 20, 99, None],
                ["#f00", "#f00", "#00f", "#00f", "#00f", None],
            ),
            (
                {
                    "kind": "continuous",
                    "values": [0, 10],
                    "colors": ["#000000", "#ff0000"],
                },
                [0, 5, 10, 99, float("nan")],
                ["#000000", "#800000", "#ff0000", "#ff0000", None],
            ),
        ],
        ids=["categorical", "graduated", "continuous"],
    )
    def test_the_colour_of_each_value(self, fill, values, colors):
        """Classes, ramps and categories, with missing and unknown values in the shared grey."""
        from matplotlib.colors import to_rgba

        expected = [
            [round(part * 255) for part in to_rgba(color or MISSING_COLOR)]
            for color in colors
        ]
        assert row_colors(fill, values) == expected


class TestCells:
    """`cells()` draws a table by its ids."""

    @pytest.mark.parametrize(
        ("system", "example", "deck_type", "accessor"),
        [
            ("h3", H3[0], "H3HexagonLayer", "getHexagon"),
            ("s2", "80858004", "S2Layer", "getS2Token"),
            ("geohash", "9q8yy", "GeohashLayer", "getGeohash"),
            ("quadkey", "0230102", "QuadkeyLayer", "getQuadkey"),
        ],
    )
    def test_each_system_uses_its_own_layer(self, system, example, deck_type, accessor):
        """The id is read by the accessor that layer has for it."""
        layer = _deck(
            WebMap().cells(pd.DataFrame({"id": [example]}), "id", system=system)
        )
        assert (layer["@@type"], layer[accessor]) == (deck_type, "@@=cell")
        assert layer["data"] == [{"cell": example}]
        assert CELL_SYSTEMS[system].checked([example], "t") == [example]

    def test_the_colour_follows_the_value_and_its_legend(self, table):
        """What is drawn and what the key says come from one classification."""
        web_map = WebMap().cells(
            table, value="count", scheme="equal_interval", k=2, name="c"
        )
        rows = _deck(web_map)["data"]
        key = web_map._legends["c"]
        drawn = ["#{:02x}{:02x}{:02x}".format(*row["fill"][:3]) for row in rows]
        assert drawn == [*key["colors"], MISSING_COLOR]
        assert "legend" in web_map.legend()._panels

    def test_a_height_raises_the_cells(self, table):
        """A missing height is sent as missing."""
        layer = _deck(WebMap().cells(table, height="count"))
        assert layer["extruded"] is True
        assert [row["height"] for row in layer["data"]] == [2.0, 4.0, None]

    def test_no_geometry_is_sent(self, table):
        """The id is the place, so a polygon beside it is only read to frame the map."""
        square = Polygon([(4, 52), (5, 52), (5, 53)])
        cells = gpd.GeoDataFrame(table, geometry=[square] * 3, crs=4326)
        web_map = WebMap().cells(cells)
        assert _deck(web_map)["data"][0] == {"cell": H3[0]}
        assert web_map._map_view() is not None

    def test_a_whole_number_index_is_written_in_hexadecimal(self):
        """H3 libraries hand out integers as often as text."""
        numbers = pd.DataFrame({"h3": [int(H3[0], 16)]})
        assert _deck(WebMap().cells(numbers))["data"] == [{"cell": H3[0]}]

    def test_a_cell_answers_a_hover(self, table):
        """It is one of the caller's rows, like any other feature."""
        web_map = WebMap().cells(table, name="c").tooltip(["h3", "use"], layer="c")
        assert _deck(web_map)["data"][1]["properties"] == {"h3": H3[1], "use": "b"}

    def test_the_figure_draws_it_again(self, table):
        """The description holds the classification, not the colours of each row."""
        web_map = WebMap().cells(
            table, value="use", scheme="categorical", height="count"
        )
        assert _deck(WebMap.from_figure(web_map.figure_spec)) == _deck(web_map)

    @pytest.mark.parametrize(
        ("frame", "kwargs", "error", "message"),
        [
            ({"h3": ["nope"]}, {}, ValueError, r"'nope' in row 0.*h3"),
            ({"h3": [H3[0], None]}, {}, ValueError, "in row 1"),
            ({"id": H3}, {}, KeyError, "h3"),
            ({"h3": H3}, {"value": "x"}, KeyError, "x"),
            ({"h3": H3}, {"height": "x"}, KeyError, "x"),
            ({"h3": H3}, {"system": "a5"}, ValueError, "geohash"),
        ],
    )
    def test_a_table_that_cannot_be_drawn_is_refused(
        self, frame, kwargs, error, message
    ):
        """deck.gl draws nothing for an id it cannot read, and says nothing."""
        web_map, table = WebMap(), pd.DataFrame(frame)
        with pytest.raises(error, match=message):
            web_map.cells(table, **kwargs)
        assert web_map.layer_ids == []


class TestHoverRows:
    """What a tooltip adds to each row has to be written into a page."""

    def test_values_json_has_no_word_for_are_written_out(self):
        """A plain table keeps its own types; dates are written as GeoJSON writes them."""
        table = pd.DataFrame(
            {
                "h3": H3[:2],
                "seen": pd.to_datetime(["2026-01-31 14:30", None]),
                "day": [datetime.date(2026, 1, 31), None],
                "share": [Decimal("0.5"), None],
                "count": np.array([3, 4], dtype="int32"),
            }
        )
        web_map = WebMap().cells(table, name="c").tooltip()
        rows = web_map.to_deck_spec()["layers"][0]["data"]
        assert rows[0]["properties"] == {
            "h3": H3[0],
            "seen": "2026-01-31T14:30:00",
            "day": "2026-01-31",
            "share": "0.5",
            "count": 3,
        }
        assert rows[1]["properties"]["seen"] is None
        assert "2026-01-31T14:30:00" in web_map.to_html()


class TestColumns:
    """`columns()` stands a bar on each point."""

    def test_the_height_reads_the_column(self, wells):
        """In metres, from the feature's own value."""
        layer = _deck(WebMap().columns(wells, "depth", radius=500))
        assert (layer["@@type"], layer["radius"]) == ("ColumnLayer", 500.0)
        assert layer["data"][1] == {"position": [1.0, 1.0], "height": 30.0}

    def test_the_channel_is_published(self, wells):
        """Another tier can read what drives the height."""
        web_map = WebMap().columns(wells, "depth", column="depth", name="c")
        symbology = web_map.get_layer("c").symbology
        assert symbology.encoding("height").field == "depth"
        assert symbology.encoding("color").field == "depth"

    def test_only_points_are_taken(self):
        """A column stands somewhere."""
        lines = gpd.GeoDataFrame(
            {"v": [1]}, geometry=[LineString([(0, 0), (1, 1)])], crs=4326
        )
        web_map = WebMap()
        with pytest.raises((TypeError, ValueError), match="columns"):
            web_map.columns(lines, "v")


class TestGridbin:
    """`gridbin()` is `hexbin()` with square cells."""

    def test_it_bins_into_squares(self, wells):
        """The weight and its aggregate are passed on as they are for hexagons."""
        web_map = WebMap().gridbin(
            wells, cell_size=500, weight="depth", aggregate="mean"
        )
        layer = _deck(web_map)
        assert (layer["@@type"], layer["cellSize"]) == ("GridLayer", 500.0)
        assert (layer["getColorWeight"], layer["colorAggregation"]) == (
            "@@=depth",
            "MEAN",
        )
        assert layer["data"][0] == {"position": [0.0, 0.0], "depth": 10.0}

    def test_a_cell_shows_its_count(self, wells):
        """A bin has no attributes of its own, whatever its shape."""
        web_map = WebMap().gridbin(wells, name="g").tooltip(layer="g")
        calls = web_map.render().to_dict()["calls"]
        assert "points.length" in calls[0][1][1]["g"], calls


class TestGreatCircle:
    """`arcs(great_circle=True)` lies on the ground."""

    def test_the_arc_is_flat_and_follows_the_globe(self):
        """Without it, the arc is sent as it always was."""
        lines = gpd.GeoDataFrame(geometry=[LineString([(0, 0), (90, 40)])], crs=4326)
        flat = _deck(WebMap().arcs(lines, great_circle=True))
        assert (flat["greatCircle"], flat["getHeight"]) == (True, 0)
        assert "greatCircle" not in _deck(WebMap().arcs(lines))


class TestTheLibraryH3Needs:
    """deck.gl asks a separate library for the shape of an H3 cell."""

    def test_a_page_of_our_own_loads_it_for_h3_only(self, table):
        """Before deck.gl, and not on a page that has no H3 cells."""
        from digitalearth.web import swipe_html

        other = pd.DataFrame({"geohash": ["9q8yy"]})
        with_h3 = swipe_html(WebMap().cells(table), WebMap())
        without = swipe_html(WebMap().cells(other, system="geohash"), WebMap())
        assert with_h3.index("h3-js") < with_h3.index("deck.gl@")
        assert "h3-js" not in without
