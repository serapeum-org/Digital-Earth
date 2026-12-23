"""Dots for counts, and a small chart on each feature."""

import json
import shutil
import subprocess

import numpy as np
import pytest

pytest.importorskip("maplibre", reason="the web tier needs the web environment")

import geopandas as gpd
from shapely.geometry import MultiPolygon, Point, box

from digitalearth.web import WebMap
from digitalearth.web.client.page import PageWriter
from digitalearth.web.output import htmldoc


@pytest.fixture
def areas():
    """Return three areas: two pieces, one with a gap, and one with nothing in it."""
    pieces = MultiPolygon([box(5, 52, 6, 53), box(8, 52, 8.1, 52.1)])
    return gpd.GeoDataFrame(
        {"cows": [30, 90, 0], "pigs": [10, np.nan, 0], "name": ["a", "b", "c"]},
        geometry=[pieces, box(6, 52, 7, 53), box(7, 52, 8, 53)],
        crs=4326,
    )


def _drawn(web_map):
    """Return what the map's only layer drew."""
    (drawn,) = web_map._renderer.drawn.values()
    return drawn


class TestDotDensity:
    """`dot_density()`."""

    def test_the_dots_are_a_points_layer_keyed_by_what_one_stands_for(self, areas):
        """The colours follow the columns as given, though a categorical scale sorts them."""
        m = WebMap().dot_density(
            areas, ["pigs", "cows"], per_dot=10, colors=["#ff0000", "#0000ff"]
        )
        assert m.get_layer(m.layer_ids[0]).kind == "points"
        key = m.last_legend
        assert key["column"] == "1 dot = 10"
        assert dict(zip(key["values"], key["colors"])) == {
            "cows": "#0000ff",
            "pigs": "#ff0000",
        }

    def test_a_large_step_is_written_out(self, areas):
        """A million is not `1e+06` to a reader."""
        many = areas.assign(cows=[3e7, 9e7, 0])
        m = WebMap().dot_density(many, "cows", per_dot=1e6)
        assert m.last_legend["column"] == "1 dot = 1,000,000"

    def test_one_column_may_be_named_alone(self, areas):
        """Thirty and ninety are twelve dots of ten."""
        m = WebMap().dot_density(areas, "cows", per_dot=10, name="dots")
        assert len(m.figure_spec.sources["dots"].open()) == 12

    @pytest.mark.parametrize("columns", [[], ["cows", "cows"]])
    def test_no_columns_or_one_twice_is_refused(self, areas, columns):
        """Both would draw a map that says something else than was asked."""
        m = WebMap()
        with pytest.raises(ValueError, match="different columns"):
            m.dot_density(areas, columns)

    def test_too_few_colours_are_refused(self, areas):
        """Two kinds of dots in one colour cannot be told apart."""
        m = WebMap()
        with pytest.raises(ValueError, match="1 colours for 2 columns"):
            m.dot_density(areas, ["cows", "pigs"], colors=["red"])


class TestFeatureCharts:
    """`feature_charts()`."""

    def test_each_area_with_something_gets_one_chart_inside_it(self, areas):
        """An area in two pieces gets one, and an empty area none."""
        drawn = _drawn(WebMap().feature_charts(areas, ["cows", "pigs"], size=40))
        places = drawn.source_spec.geometry
        assert len(places) == 2
        assert areas.geometry[0].contains(places.iloc[0])
        (charts,) = [image.charts for image in drawn.images]
        # Forty and ninety: the areas of the pies compare as the totals do.
        assert charts == [[26.7, [0.75, 0.25]], [40.0, [1.0, 0.0]]]

    def test_charts_of_one_size(self, areas):
        """`by_total=False` leaves the total out of it."""
        m = WebMap().feature_charts(areas, ["cows", "pigs"], size=30, by_total=False)
        assert [size for size, _ in _drawn(m).images[0].charts] == [30.0, 30.0]

    def test_bars_share_one_scale(self, areas):
        """The tallest bar on the map is ninety, so thirty is a third of it wherever it stands."""
        m = WebMap().feature_charts(areas, ["cows", "pigs"], kind="bar")
        assert [parts for _, parts in _drawn(m).images[0].charts] == [
            [0.3333, 0.1111],
            [1.0, 0.0],
        ]

    def test_the_page_is_given_the_charts_before_the_layer(self, areas):
        """And is drawn by the tier's own script, the only one that can draw them."""
        m = WebMap().feature_charts(areas, ["cows", "pigs"], name="mix")
        widget = m._build_map_widget()
        names = [name for name, _ in widget.to_dict()["calls"]]
        assert names.index("addChartImages") < names.index("addLayer")
        assert PageWriter(widget).uses_own_runtime

    def test_the_key_names_the_columns(self, areas):
        """In the order given, each in its colour."""
        m = WebMap().feature_charts(areas, ["pigs", "cows"], colors=["red", "blue"])
        m.legend(title="Animals")
        assert m.last_legend["values"] == ["pigs", "cows"]
        assert m.last_legend["colors"] == ["#ff0000", "#0000ff"]

    def test_new_data_draws_new_charts(self, areas):
        """`set_data` divides the new numbers."""
        m = WebMap().feature_charts(areas, ["cows", "pigs"], name="mix")
        m.set_data("mix", areas.assign(cows=[10, 10, 10], pigs=[10, 10, 10]))
        charts = _drawn(m).images[0].charts
        assert charts == [[40.0, [0.5, 0.5]]] * 3

    @pytest.mark.parametrize(
        ("new", "error"),
        [({"cows": [-1, 1, 1]}, ValueError), ({"cows": ["x", "y", "z"]}, ValueError)],
    )
    def test_new_data_that_cannot_be_divided_is_refused(self, areas, new, error):
        """And the charts stay as they were."""
        m = WebMap().feature_charts(areas, ["cows", "pigs"], name="mix")
        before = _drawn(m).images[0].charts
        worse = areas.assign(**new)
        with pytest.raises(error):
            m.set_data("mix", worse)
        assert _drawn(m).images[0].charts == before

    def test_new_data_without_a_column_is_refused(self, areas):
        """The columns are read by the drawing, so they are asked for by name."""
        m = WebMap().feature_charts(areas, ["cows", "pigs"], name="mix")
        less = areas.drop(columns="pigs")
        with pytest.raises(KeyError, match="pigs"):
            m.set_data("mix", less)

    @pytest.mark.parametrize(
        ("options", "error", "message"),
        [
            ({"kind": "radar"}, ValueError, "'pie', 'donut', 'bar'"),
            ({"size": 0}, ValueError, "above zero"),
            ({"columns": ["cows", "goats"]}, KeyError, "goats"),
            ({"columns": ["cows", "name"]}, ValueError, "numbers in the column 'name'"),
        ],
    )
    def test_what_cannot_be_drawn_is_refused(self, areas, options, error, message):
        """Nothing is added to the map."""
        m = WebMap()
        options = {"columns": ["cows", "pigs"], **options}
        with pytest.raises(error, match=message):
            m.feature_charts(areas, **options)
        assert m.layer_ids == []


def test_the_page_draws_every_kind_of_chart():
    """The pictures are named after the layer and their place, and a part of nothing is not drawn."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    look = {"colors": ["red", "blue"], "line": "#fff", "hole": 0.5}
    charts = [[20, [0.75, 0.25]], [10, [1, 0]]]
    script = f"""
    const drawn = [];
    const pen = new Proxy({{}}, {{
      get: (_, name) => (...args) => {{ drawn.push(name); return {{ name, args }}; }},
      set: () => true,
    }});
    globalThis.document = {{ createElement: () => ({{ getContext: () => pen }}) }};
    globalThis.DE = {{ calls: {{}} }};
    {htmldoc._asset("de_charts.js")}
    const images = [];
    const map = {{ hasImage: () => false, addImage: (name, _, options) => images.push([name, options.pixelRatio]) }};
    for (const kind of ["pie", "bar"]) {{
      DE.calls.addChartImages(map, "mix", {{ ...{json.dumps(look)}, kind }}, {json.dumps(charts)});
    }}
    const count = (name) => drawn.filter((each) => each === name).length;
    console.log(JSON.stringify([images, count("fill"), count("fillRect")]));
    """
    result = subprocess.run(
        [node, "-"], input=script, capture_output=True, encoding="utf-8", check=False
    )
    assert result.returncode == 0, result.stderr
    images, slices, bars = json.loads(result.stdout)
    assert images == [["mix-chart-0", 2], ["mix-chart-1", 2]] * 2
    # Three slices and the two holes, and three bars.
    assert (slices, bars) == (5, 3)


def test_a_chart_on_a_point_stands_on_it():
    """A point is its own inside."""
    towns = gpd.GeoDataFrame({"a": [1], "b": [2]}, geometry=[Point(5, 52)], crs=4326)
    drawn = _drawn(WebMap().feature_charts(towns, ["a", "b"]))
    assert list(drawn.source_spec.geometry) == [Point(5, 52)]
