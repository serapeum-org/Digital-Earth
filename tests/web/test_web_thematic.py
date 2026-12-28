"""Two columns in one colour, named land-cover classes, and labels that say more.

MapLibre's own expression library is not at hand, so the expressions are evaluated by a small reader below, and
`test_web_export_smoke.py` draws them in a browser. The whole file `importorskip`s maplibre, so it SKIPs under
`-e dev` and RUNs under `-e web`.
"""

import numpy as np
import pytest

pytest.importorskip("maplibre", reason="the web tier needs the web environment")

import geopandas as gpd
from pyramids.dataset import Dataset, GeoReference
from shapely.geometry import LineString, Point, box

from digitalearth.base.bivariate import MISSING_BIVARIATE_COLOR, bivariate_rgba
from digitalearth.web import DetailField, LabelPlacement, WebMap


@pytest.fixture
def towns():
    """Return polygons with two columns of numbers, one of them with a gap."""
    rng = np.random.default_rng(3)
    a, b = rng.random(30) * 100, rng.random(30) * 9
    b[4] = np.nan
    return gpd.GeoDataFrame(
        {"a": a, "b": b, "name": [f"t{i}" for i in range(30)]},
        geometry=[box(i, 0, i + 1, 1) for i in range(30)],
        crs=4326,
    )


def _color(expression, row):
    """Evaluate the few operators `bivariate` writes, for one feature."""
    if not isinstance(expression, (list, tuple)):
        return expression
    operator, *rest = expression
    if operator == "get":
        return row[rest[0]]
    if operator == "case":
        number = all(np.isfinite(row[column]) for column in ("a", "b"))
        return _color(rest[1], row) if number else rest[2]
    assert operator == "step", expression
    value, picked = _color(rest[0], row), rest[1]
    for edge, output in zip(rest[2::2], rest[3::2]):
        if value >= edge:
            picked = output
    return _color(picked, row)


def _layout(web_map):
    """Return the layout of the map's last layer as the page gets it."""
    layer = web_map._renderer.drawn[web_map.layer_ids[-1]].layer.to_dict()
    return layer["layout"]


class TestBivariate:
    """`bivariate()`."""

    def test_the_page_picks_the_colours_the_shared_classifier_does(self, towns):
        """Edges included, and a feature without one of the numbers is grey."""
        towns.loc[7, "a"] = np.nanquantile(towns["a"], 1 / 3)
        m = WebMap().bivariate(towns, "a", "b", name="t")
        paint = m.get_layer("t").symbology.props["paint"]["fill-color"]
        classes = bivariate_rgba(towns["a"], towns["b"])
        expected = [
            MISSING_BIVARIATE_COLOR if min(i, j) < 0 else classes.matrix[i][j]
            for i, j in zip(classes.classes_a, classes.classes_b)
        ]
        assert [_color(paint, row) for _, row in towns.iterrows()] == expected

    def test_whole_numbers_with_a_gap_are_numbers(self, towns):
        """As pandas reads them from a file with an empty cell."""
        whole = towns["a"].round().astype("Int64")
        whole[2] = None
        m = WebMap().bivariate(towns.assign(a=whole), "a", "b", name="t")
        lowest, *_, highest = m.get_layer("t").symbology.props["bivariate"]["edges"][0]
        assert (lowest, highest) == (whole.min(), whole.max())

    def test_new_data_is_coloured_by_the_first_datas_classes(self, towns):
        """So two results can be compared, and data without the columns or the numbers is refused."""
        m = WebMap().bivariate(towns, "a", "b", name="t")
        before = m.get_layer("t").symbology.props["paint"]
        m.set_data("t", towns.assign(a=towns["a"] * 5))
        assert m.get_layer("t").symbology.props["paint"] == before
        without, text = towns.drop(columns="b"), towns.assign(b="high")
        with pytest.raises(KeyError, match="'b'"):
            m.set_data("t", without)
        with pytest.raises(ValueError, match="needs numbers in the column 'b'"):
            m.set_data("t", text)

    @pytest.mark.parametrize(
        ("columns", "options", "error", "message"),
        [
            (("a", "gone"), {}, KeyError, "gone"),
            (("a", "name"), {}, ValueError, "numbers in the column 'name'"),
            (("a", "b"), {"n": 2}, ValueError, "2×2 matrix"),
        ],
    )
    def test_what_cannot_be_classified_is_refused(
        self, towns, columns, options, error, message
    ):
        """Before a layer is added."""
        m = WebMap()
        with pytest.raises(error, match=message):
            m.bivariate(towns, *columns, **options)
        assert m.layer_ids == []


class TestBivariateLegend:
    """`bivariate_legend()`."""

    def test_the_square_has_both_high_at_the_top_right(self, towns):
        """The first column to the right, the second upwards."""
        m = WebMap().bivariate(towns, "a", "b", name="t")
        m.bivariate_legend(title="Both", labels=("Income", "Age"), position="top-left")
        content, position = m._panels["bivariate_legend"]
        assert position == "top-left"
        assert content.count("<rect") == 9
        assert '<rect x="44" y="0" width="22" height="22" fill="#3b4994"/>' in content
        assert '<rect x="44" y="44" width="22" height="22" fill="#be64ac"/>' in content
        for text in ("Both", "Income →", "Age →"):
            assert text in content

    def test_it_leaves_and_hides_with_its_layer(self, towns):
        """And is taken off when asked."""
        m = WebMap().bivariate(towns, "a", "b", name="t").bivariate_legend()
        assert "bivariate_legend" not in m.set_visible("t", False)._panels
        assert "bivariate_legend" in m.set_visible("t", True)._panels
        assert "bivariate_legend" not in m.bivariate_legend(visible=False)._panels
        assert "bivariate_legend" not in m.bivariate_legend().remove_layer("t")._panels

    def test_the_layer_that_is_seen_is_explained(self, towns):
        """Unless another is named, whose key shows once it is seen."""
        m = WebMap().bivariate(towns, "a", "b", name="low")
        m.bivariate(towns.rename(columns={"a": "c"}), "c", "b", name="top")
        m.set_visible("top", False).bivariate_legend()
        assert "a →" in m._panels["bivariate_legend"][0]
        m.bivariate_legend("top", title="Top")
        assert "Top" not in m._panels["bivariate_legend"][0]
        assert "Top" in m.set_visible("top", True)._panels["bivariate_legend"][0]

    def test_a_square_of_the_callers_own_is_kept_with_the_figure(self, towns, tmp_path):
        """Its size, its colours and its key."""
        path = tmp_path / "towns.geojson"
        towns.to_file(path)
        m = WebMap().bivariate(str(path), "a", "b", n=2, matrix=[["#111", "#222"]] * 2)
        m.bivariate_legend(labels=("Income", "Age"))
        again = WebMap.from_figure(
            type(m.figure_spec).from_dict(m.figure_spec.to_dict())
        )
        assert m._panels["bivariate_legend"][0].count("<rect") == 4
        assert again._panels["bivariate_legend"] == m._panels["bivariate_legend"]

    def test_text_from_the_data_is_text(self, towns):
        """A column's name is not markup."""
        named = towns.rename(columns={"a": "<b>a</b>"})
        m = WebMap().bivariate(named, "<b>a</b>", "b").bivariate_legend()
        assert "&lt;b&gt;a&lt;/b&gt; →" in m._panels["bivariate_legend"][0]

    def test_there_has_to_be_something_to_explain(self, towns):
        """Unless no key is asked for."""
        m = WebMap().polygons(towns, name="plain")
        assert m.bivariate_legend(visible=False) is m
        with pytest.raises(ValueError, match="this map has none"):
            m.bivariate_legend()
        with pytest.raises(ValueError, match="'plain' is not one"):
            m.bivariate_legend("plain")
        with pytest.raises(KeyError, match="gone"):
            m.bivariate_legend("gone")
        with pytest.raises(ValueError, match="names the two columns"):
            m.bivariate_legend(labels="ab")


class TestLandCover:
    """`field(scheme="worldcover")`."""

    @pytest.fixture
    def cover(self):
        """Return a raster of WorldCover codes."""
        return Dataset.from_array(
            arr=np.array([[10, 80], [50, 10]], dtype="uint8"),
            geo_ref=GeoReference(geo=(5.0, 0.1, 0.0, 52.0, 0.0, -0.1), epsg=4326),
            no_data_value=None,
        )

    def test_the_key_names_the_classes(self, cover):
        """In the map's own colours, and a caller's names win."""
        m = WebMap().field(cover, scheme="worldcover", name="lc").legend()
        content, _ = m._panels["legend"]
        assert "Tree cover" in content
        assert "#0064c8" in content
        m.legend(labels=["Trees", "Town", "Water"])
        assert "Tree cover" not in m._panels["legend"][0]
        assert "Tree cover" in m.legend()._panels["legend"][0]

    def test_a_stored_figure_keeps_the_names(self, cover, tmp_path):
        """They are part of the layer's description."""
        path = tmp_path / "lc.tif"
        cover.io.to_file(str(path))
        m = WebMap().field(str(path), scheme="worldcover", name="lc")
        again = WebMap.from_figure(
            type(m.figure_spec).from_dict(m.figure_spec.to_dict())
        )
        assert "Built-up" in again.legend()._panels["legend"][0]


class TestLabels:
    """`labels()` with a format and a placement."""

    @pytest.fixture
    def rivers(self):
        """Return two lines with a length and a date."""
        return gpd.GeoDataFrame(
            {
                "name": ["Rhine", "Waal"],
                "km": [1230, 80],
                "seen": ["2020-01-02T10:00:00", None],
            },
            geometry=[LineString([(0, 0), (1, 1)]), LineString([(1, 0), (2, 1)])],
            crs=4326,
        )

    def test_a_plain_label_is_what_it_was(self, rivers):
        """No more on the page than was asked for."""
        layout = _layout(WebMap().labels(rivers, "name"))
        assert layout["text-field"] == ["get", "name"]
        assert not {"symbol-placement", "symbol-sort-key"} & set(layout)

    def test_labels_follow_the_line_and_the_longest_stays(self, rivers):
        """MapLibre keeps the lowest key, so the value is turned round. One without a value goes first."""
        placement = LabelPlacement(along_line=True, spacing=400, priority="km")
        layout = _layout(WebMap().labels(rivers, "name", placement=placement))
        assert (layout["symbol-placement"], layout["symbol-spacing"]) == ("line", 400)
        value = ["get", "km"]
        assert layout["symbol-sort-key"] == [
            "case",
            ["==", ["typeof", value], "number"],
            ["-", value],
            1e12,
        ]

    @pytest.mark.parametrize(
        ("field", "shown"),
        [
            (
                DetailField("km", kind="number", digits=1, suffix=" km"),
                [
                    "concat",
                    "",
                    [
                        "number-format",
                        ["get", "km"],
                        {
                            "locale": "en-US",
                            "min-fraction-digits": ["literal", 1],
                            "max-fraction-digits": ["literal", 1],
                        },
                    ],
                    " km",
                ],
            ),
            (
                DetailField("seen", kind="date"),
                ["concat", "", ["slice", ["to-string", ["get", "seen"]], 0, 10], ""],
            ),
            (DetailField("name", prefix="R. "), ["concat", "R. ", ["get", "name"], ""]),
        ],
    )
    def test_a_field_says_how_the_text_reads(self, rivers, field, shown):
        """And a feature without a value gets no label, not a bare unit."""
        text = _layout(WebMap().labels(rivers, field))["text-field"]
        assert (text[0], text[2], text[3]) == ("case", shown, "")

    def test_new_data_needs_the_columns_too(self, rivers):
        """The label's and the priority's."""
        m = WebMap().labels(
            rivers, "name", placement=LabelPlacement(priority="km"), name="l"
        )
        without = rivers.drop(columns="km")
        with pytest.raises(KeyError, match="'km'"):
            m.set_data("l", without)

    def test_what_cannot_be_written_is_refused(self, rivers):
        """By name."""
        m, link = WebMap(), DetailField("name", kind="link")
        missing = LabelPlacement(priority="depth")
        with pytest.raises(ValueError, match="cannot be a link"):
            m.labels(rivers, link)
        with pytest.raises(KeyError, match="priority='depth'"):
            m.labels(rivers, "name", placement=missing)
        with pytest.raises(ValueError, match="1 pixel or more"):
            LabelPlacement(spacing=0)
