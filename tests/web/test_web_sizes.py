"""Point size and line width driven by a column, and the key that explains them.

`TestNumericExpression` compares the compiled MapLibre expression with `Encoding.resolve`, which is what the other tiers
draw from, and needs no engine. The rest `importorskip` maplibre.
"""

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import LineString, Point

from digitalearth.base.spec import Encoding, Scale
from digitalearth.web import WebMap
from digitalearth.web.render.paint import numeric_expression

VALUES = [0.0, 10.0, 20.0, 40.0, 100.0]


def _evaluate(expression, value):
    """Work out the part of MapLibre's expression language `numeric_expression` writes.

    Args:
        expression: The compiled `["case", is-a-number, body, missing]`.
        value: The feature's value.

    Returns:
        The number MapLibre would draw with.
    """
    _, _, body, missing = expression
    if value is None:
        return missing
    if body[0] == "step":
        size = body[2]
        for edge, next_size in zip(body[3::2], body[4::2]):
            size = next_size if value >= edge else size
        return size
    return float(np.interp(value, body[3::2], body[4::2]))


class TestNumericExpression:
    """What MapLibre is told agrees with what the channel resolves to."""

    @pytest.mark.parametrize(
        "scale",
        [
            Scale.from_limits(0.0, 100.0),
            Scale.from_values(VALUES, scheme="quantiles", k=3),
            Scale.from_values(VALUES, scheme="equal_interval", k=4),
        ],
        ids=["continuous", "quantiles", "equal_interval"],
    )
    def test_it_draws_what_the_encoding_resolves(self, scale):
        """One scale, two readings: the browser's and every other tier's."""
        encoding = Encoding.by_field("size", "v", scale=scale, output_range=(4.0, 20.0))
        expression = numeric_expression(encoding, missing=4.0)
        drawn = [_evaluate(expression, value) for value in VALUES]
        assert drawn == pytest.approx(encoding.resolve(VALUES))

    def test_a_value_outside_the_scale_is_held_at_its_end(self):
        """New data served later cannot draw a circle bigger than the range asked for."""
        scale = Scale.from_limits(0.0, 100.0)
        encoding = Encoding.by_field("size", "v", scale=scale, output_range=(4.0, 20.0))
        expression = numeric_expression(encoding, missing=4.0)
        assert _evaluate(expression, 500.0) == 20.0

    def test_a_missing_value_has_a_size_of_its_own(self):
        """An expression over null is an error in MapLibre, which would drop the feature."""
        scale = Scale.from_limits(0.0, 1.0)
        encoding = Encoding.by_field("size", "v", scale=scale, output_range=(4.0, 20.0))
        assert _evaluate(numeric_expression(encoding, missing=3.0), None) == 3.0

    def test_a_constant_is_itself(self):
        """The same function answers for both bindings."""
        assert numeric_expression(Encoding.constant("size", 6.0), missing=1.0) == 6.0


@pytest.fixture
def towns():
    """Return three points with a population, one of them unknown."""
    pytest.importorskip("maplibre", reason="the web tier needs the web environment")
    return gpd.GeoDataFrame(
        {"pop": [100.0, 300.0, None], "kind": ["a", "b", "a"], "same": [5.0, 5.0, 5.0]},
        geometry=[Point(0, 0), Point(1, 1), Point(2, 2)],
        crs=4326,
    )


@pytest.fixture
def rivers():
    """Return two lines with a discharge."""
    pytest.importorskip("maplibre", reason="the web tier needs the web environment")
    return gpd.GeoDataFrame(
        {"flow": [10.0, 50.0]},
        geometry=[LineString([(0, 0), (1, 1)]), LineString([(1, 0), (2, 1)])],
        crs=4326,
    )


def _paint(web_map, layer_id):
    """Return one layer's recorded paint."""
    return web_map.get_layer(layer_id).symbology.props["paint"]


class TestSizeByColumn:
    """`points(size_column=)`, the spelling the static tier already uses."""

    def test_the_radius_reads_the_column(self, towns):
        """The smallest value gets the low end of the range and the largest the high end."""
        web_map = WebMap().points(
            towns, size_column="pop", size_range=(4, 20), name="t"
        )
        radius = _paint(web_map, "t")["circle-radius"]
        assert [_evaluate(radius, v) for v in (100.0, 200.0, 300.0)] == [
            4.0,
            12.0,
            20.0,
        ]
        assert _evaluate(radius, None) == 4.0

    def test_the_channel_is_published(self, towns):
        """Another tier can read what drives the size, and through which scale."""
        web_map = WebMap().points(
            towns, size_column="pop", size_range=(4, 20), name="t"
        )
        encoding = web_map.get_layer("t").symbology.encoding("size")
        assert (encoding.field, encoding.output_range) == ("pop", (4.0, 20.0))
        assert encoding.scale.as_limits() == (100.0, 300.0)

    def test_colour_and_size_read_two_columns(self, towns):
        """The two channels are independent."""
        web_map = WebMap().points(
            towns, column="kind", scheme="categorical", size_column="pop", name="t"
        )
        symbology = web_map.get_layer("t").symbology
        assert symbology.encoding("color").field == "kind"
        assert symbology.encoding("size").field == "pop"

    def test_a_column_of_one_value_still_draws(self, towns):
        """There is no spread to scale over, so every point takes a size within the range."""
        web_map = WebMap().points(
            towns, size_column="same", size_range=(4, 20), name="t"
        )
        assert 4.0 <= _evaluate(_paint(web_map, "t")["circle-radius"], 5.0) <= 20.0

    def test_a_sized_layer_is_not_moved_to_the_gpu(self, towns):
        """The big-data route draws one size, so it is not taken by itself."""
        web_map = WebMap().points(
            towns, size_column="pop", big_data_threshold=1, name="t"
        )
        assert web_map.get_layer("t").kind == "points"

    def test_the_figure_draws_it_again(self, towns):
        """The expression is part of the description."""
        web_map = WebMap().points(towns, size_column="pop", name="t")
        again = WebMap.from_figure(web_map.figure_spec)
        assert _paint(again, "t") == _paint(web_map, "t")

    @pytest.mark.parametrize(
        ("kwargs", "error", "message"),
        [
            ({"size_column": "nope"}, KeyError, "nope"),
            ({"size_column": "kind"}, ValueError, "numbers.*'kind'"),
            ({"size_column": "pop", "size": 3}, ValueError, "size=.*size_column="),
            ({"size_column": "pop", "size_range": (9, 2)}, ValueError, "size_range="),
            ({"size_column": "pop", "size_range": (-1, 2)}, ValueError, "size_range="),
            ({"size_column": "pop", "size_range": 5}, ValueError, "size_range="),
            ({"size_column": "pop", "big": True}, ValueError, "big=True"),
        ],
    )
    def test_a_size_that_cannot_be_drawn_is_refused(
        self, towns, kwargs, error, message
    ):
        """The mistake is named at the call."""
        web_map = WebMap()
        with pytest.raises(error, match=message):
            web_map.points(towns, **kwargs)


class TestWidthByColumn:
    """`lines(width_column=)` is the same thing for a line."""

    def test_the_width_reads_the_column(self, rivers):
        """The range spans the column."""
        web_map = WebMap().lines(
            rivers, width_column="flow", width_range=(1, 9), name="r"
        )
        width = _paint(web_map, "r")["line-width"]
        assert [_evaluate(width, v) for v in (10.0, 30.0, 50.0)] == [1.0, 5.0, 9.0]
        assert web_map.get_layer("r").symbology.encoding("width").field == "flow"

    def test_numbers_written_as_text_are_refused(self, rivers):
        """The browser would read none of them, and draw every line at the thinnest width."""
        texts = rivers.assign(flow=rivers["flow"].astype(str))
        web_map = WebMap()
        with pytest.raises(ValueError, match="text.*'flow'|'flow'.*text"):
            web_map.lines(texts, width_column="flow")

    def test_true_and_false_are_refused(self, rivers):
        """JSON has its own words for them, which the browser does not count with."""
        flags = rivers.assign(flow=[True, False, True][: len(rivers)])
        web_map = WebMap()
        with pytest.raises(ValueError, match="'flow'.*true/false"):
            web_map.lines(flags, width_column="flow")

    @pytest.mark.parametrize("empty", [None, float("nan"), object()])
    def test_a_column_without_a_number_is_refused(self, rivers, empty):
        """There is no span to stretch the widths over."""
        blank = rivers.assign(flow=[empty] * len(rivers))
        web_map = WebMap()
        with pytest.raises(ValueError, match="'flow' has none"):
            web_map.lines(blank, width_column="flow")

    def test_a_fixed_width_beside_it_is_refused(self, rivers):
        """One of the two would be ignored."""
        web_map = WebMap()
        with pytest.raises(ValueError, match="width=.*width_column="):
            web_map.lines(rivers, width=2, width_column="flow")


class TestSizeLegend:
    """`size_legend()` draws a graded key, derived from the layer that carries it."""

    @staticmethod
    def _panel(web_map):
        """Return the size key's markup, or `None`."""
        held = web_map._panels.get("size_legend")
        return None if held is None else held[0]

    def test_three_circles_span_the_column(self, towns):
        """The smallest, the middle and the largest, drawn at the size they have on the map."""
        web_map = (
            WebMap()
            .points(towns, size_column="pop", size_range=(4, 20), name="t")
            .size_legend()
        )
        panel = self._panel(web_map)
        assert [f'r="{r}"' in panel for r in (4, 12, 20)] == [True] * 3, panel
        assert all(text in panel for text in (">pop<", "100", "200", "300")), panel

    def test_a_line_key_draws_strokes(self, rivers):
        """Width is shown as width."""
        panel = self._panel(
            WebMap()
            .lines(rivers, width_column="flow", width_range=(1, 9))
            .size_legend(title="Flow")
        )
        assert 'stroke-width="9"' in panel, panel
        assert ">Flow<" in panel, panel

    def test_it_stands_beside_the_colour_key(self, towns):
        """Two channels, two keys."""
        web_map = (
            WebMap()
            .points(towns, column="pop", size_column="pop")
            .legend()
            .size_legend()
        )
        assert {"legend", "size_legend"} <= set(web_map._panels)

    def test_it_leaves_with_its_layer_and_hides_with_it(self, towns):
        """A key for nothing on screen explains nothing."""
        web_map = WebMap().points(towns, size_column="pop", name="t").size_legend()
        assert self._panel(web_map.set_visible("t", False)) is None
        assert self._panel(web_map.set_visible("t", True)) is not None
        assert self._panel(web_map.remove_layer("t")) is None

    def test_it_can_be_taken_off(self, towns):
        """`visible=False`, as on the colour key; on a map without one it does nothing."""
        web_map = WebMap().points(towns, size_column="pop").size_legend()
        assert self._panel(web_map.size_legend(visible=False)) is None
        assert self._panel(WebMap().size_legend(visible=False)) is None

    def test_it_reaches_the_page(self, towns):
        """It is a panel like the colour key."""
        page = WebMap().points(towns, size_column="pop").size_legend().to_html()
        assert "<circle" in page or "\\u003ccircle" in page

    @pytest.mark.parametrize(
        ("kwargs", "error"),
        [
            ({"layer_id": "nope"}, KeyError),
            ({"layer_id": "flat"}, ValueError),
            ({"position": "middle"}, ValueError),
        ],
    )
    def test_a_key_for_nothing_is_refused(self, towns, kwargs, error):
        """An unknown layer, one with a single size, and a corner that does not exist."""
        web_map = WebMap().points(towns, size_column="pop").points(towns, name="flat")
        with pytest.raises(error):
            web_map.size_legend(**kwargs)

    def test_a_map_with_no_sized_layer_is_refused(self, towns):
        """There is nothing to explain."""
        web_map = WebMap().points(towns)
        with pytest.raises(ValueError, match="size_column="):
            web_map.size_legend()
