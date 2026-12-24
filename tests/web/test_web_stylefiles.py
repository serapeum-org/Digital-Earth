"""The style of a drawn layer, written for other programs, on the web and the static tier."""

import pytest

pytest.importorskip("maplibre", reason="the web tier needs the web environment")

import geopandas as gpd
import pandas as pd
from pyramids.feature import FeatureCollection
from shapely.geometry import box

from digitalearth import LayerStyle, Map, to_backend
from digitalearth.web import WebMap


@pytest.fixture
def areas():
    """Return four areas with a number and a name."""
    return FeatureCollection(
        {"depth": [0.0, 2.0, 4.0, 9.0], "use": ["farm", "town", "farm", "park"]},
        geometry=[box(i, 50, i + 1, 51) for i in range(4)],
        crs=4326,
    )


@pytest.fixture(params=["web", "static"])
def new_map(request):
    """Return a function that makes an empty map of either tier."""
    maps = []

    def make():
        """Make one."""
        maps.append(WebMap() if request.param == "web" else Map(crs=4326))
        return maps[-1]

    yield make
    for each in maps:
        each.close()


@pytest.mark.parametrize("ending", ["sld", "qml"])
@pytest.mark.parametrize(
    "drawn",
    [
        {"column": "depth", "scheme": [0, 3, 9]},
        {"column": "use", "scheme": "categorical"},
    ],
    ids=["ranges", "names"],
)
def test_a_saved_style_draws_the_same_colours_again(
    new_map, areas, tmp_path, drawn, ending
):
    """Read back, its options give each class the colour it had."""
    first = new_map().choropleth(areas, **drawn)
    style = LayerStyle.read(first.save_style(tmp_path / f"areas.{ending}"))
    again = new_map().choropleth(areas, **style.options(areas))
    before, after = first.layer_style().classes, again.layer_style().classes
    assert len(before) == len(after) > 1
    assert [(c.color, c.value, c.low, c.high) for c in after] == [
        (c.color, c.value, c.low, c.high) for c in before
    ]


def test_a_style_moves_between_the_tiers(areas, tmp_path):
    """The file says the same whichever of them wrote it."""
    web = WebMap().choropleth(areas, column="depth", scheme=[0, 3, 9], cmap="Blues")
    style = LayerStyle.read(web.save_style(tmp_path / "areas.sld"))
    with Map(crs=4326) as static:
        static.choropleth(areas, **style.options(areas))
        colors = [each.color for each in static.layer_style().classes]
    assert colors == [each.color for each in web.layer_style().classes]


def test_a_ramp_without_steps_is_refused(new_map, areas):
    """Neither format has one for features."""
    m = new_map().choropleth(areas, column="depth")
    with pytest.raises(ValueError, match="draw the layer with scheme="):
        m.layer_style()


def test_a_layer_of_text_is_refused(new_map, areas):
    """It has no shape to colour."""
    m = new_map().labels(areas, "use", name="names")
    with pytest.raises(ValueError, match="'names'.*not drawn as points"):
        m.layer_style("names")


def test_an_empty_map_is_refused(new_map):
    """There is no layer drawn last."""
    m = new_map()
    with pytest.raises(ValueError, match="no layer to read"):
        m.layer_style()


class TestTheWebTiersLook:
    """What `layer_style` reads off MapLibre's paint."""

    def test_one_colour(self, areas):
        """An outline, an opacity and the caller's name."""
        m = WebMap().polygons(areas, color="red", opacity=0.4, name="Areas")
        style = m.layer_style()
        assert [each.color for each in style.classes] == ["#ff0000"]
        assert (style.opacity, style.outline_color) == (0.4, "#ffffff")
        assert (style.name, style.column) == ("Areas", None)

    def test_a_size_that_follows_a_column_is_left_out(self, areas, caplog):
        """The file has one size, so it gets the usual one."""
        places = areas.set_geometry(areas.representative_point())
        m = WebMap().points(places, size_column="depth", color="blue")
        assert m.layer_style().size == 10.0

    def test_a_line_has_its_width(self, areas):
        """And no outline of its own."""
        lines = areas.set_geometry(areas.boundary)
        style = WebMap().lines(lines, color="#00ff00", width=3).layer_style()
        assert (style.shape, style.width, style.outline_color) == ("line", 3.0, None)


class TestTheStaticTiersLook:
    """What `layer_style` reads off the matplotlib artist."""

    def test_outlines_only(self, areas):
        """The fill is clear, and the width is in pixels."""
        with Map(crs=4326) as m:
            m.polygons(areas, edgecolor="blue", linewidth=3)
            style = m.layer_style()
        assert (style.opacity, style.outline_color) == (0.0, "#0000ff")
        assert style.width == pytest.approx(4.0)

    def test_markers_have_a_size_and_no_outline(self, areas):
        """matplotlib's size is an area in points."""
        places = areas.set_geometry(areas.representative_point())
        with Map(crs=4326) as m:
            m.points(places, column="depth", scheme=[0, 3, 9], size=36)
            style = m.layer_style()
        assert (style.shape, style.outline_color) == ("point", None)
        assert style.size == pytest.approx(8.0)


class TestALayerFromAnotherMap:
    """What `layer_style` reads is what is drawn, not what the builder kept."""

    def test_a_stored_figure_has_its_colours(self, areas):
        """A map read back from its figure keeps no legend of its own."""
        first = WebMap().choropleth(areas, column="use", scheme="categorical", name="w")
        again = WebMap.from_figure(first.figure_spec)
        assert again.layer_style("w").classes == first.layer_style("w").classes

    def test_the_classes_of_a_static_map_are_written(self, areas):
        """They are drawn here with the limits the static map cut."""
        with Map(crs=4326) as static:
            static.choropleth(areas, column="depth", scheme=[0, 3, 9], name="w")
            style = to_backend(static.figure_spec, "web").layer_style("w")
        limits = [(each.low, each.high) for each in style.classes]
        assert (style.column, limits) == ("depth", [(0, 3), (3, 9)])

    def test_a_layer_drawn_in_one_colour_has_one(self, areas):
        """The static tier's classes of points are drawn plain here, and that is what is written."""
        places = areas.set_geometry(areas.geometry.representative_point())
        with Map(crs=4326) as static:
            static.points(places, column="depth", scheme=[0, 3, 9], name="w")
            style = to_backend(static.figure_spec, "web").layer_style("w")
        assert (style.column, len(style.classes)) == (None, 1)

    def test_a_colour_as_css_writes_it(self, areas):
        """The browser draws it, so the file has to hold it."""
        style = WebMap().polygons(areas, color="rgb(255, 0, 0)").layer_style()
        assert style.classes[0].color == "#ff0000"


@pytest.mark.parametrize("ending", ["sld", "qml"])
@pytest.mark.parametrize(
    "values",
    [
        [True, False, True, False],
        [1.0, 2.0, 1.0, 3.0],
        [7, 8, 7, 9],
        ["07", "8", "07", "9"],
        "dates",
    ],
    ids=["true or false", "decimals", "whole numbers", "codes", "dates"],
)
def test_values_of_every_kind_come_back(new_map, areas, tmp_path, values, ending):
    """Each keeps its colour through a file, on both tiers."""
    if values == "dates":
        values = pd.to_datetime(
            ["2020-01-01", "2021-06-01", "2020-01-01", "2022-01-01"]
        )
    areas["kind"] = values
    first = new_map().choropleth(areas, column="kind", scheme="categorical")
    style = LayerStyle.read(first.save_style(tmp_path / f"a.{ending}"))
    again = new_map().choropleth(areas, **style.options(areas))
    colors = [each.color for each in first.layer_style().classes]
    assert [each.color for each in again.layer_style().classes] == colors
    assert "#cccccc" not in colors


def test_true_and_false_are_written_as_such_on_both_tiers(new_map, areas, tmp_path):
    """QGIS knows the kind, and the text `False` is not it."""
    areas["wet"] = [True, False, True, False]
    m = new_map().choropleth(areas, column="wet", scheme="categorical")
    text = m.save_style(tmp_path / "a.qml").read_text(encoding="utf-8")
    assert 'value="false" type="bool"' in text


def test_two_columns_in_one_colour_are_refused(areas):
    """Neither format has a place for them, and one blue for all would be a lie."""
    areas["age"] = [4.0, 1.0, 3.0, 2.0]
    m = WebMap().bivariate(areas, "depth", "age", name="both")
    with pytest.raises(ValueError, match="'both'.*not those of one column"):
        m.layer_style()
