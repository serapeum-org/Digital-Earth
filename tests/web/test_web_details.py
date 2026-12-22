"""What a popup or tooltip shows: labels, formats, pictures and links, on MapLibre and deck.gl layers alike.

`TestDetailField` and `TestFeatureDetails` are pure values and need no engine. The rest read what a map asks the widget
for, so they `importorskip` maplibre.
"""

import datetime
import math

import geopandas as gpd
import pytest
from shapely.geometry import LineString, Point, Polygon

from digitalearth.web import DetailField, FeatureDetails, WebMap


@pytest.fixture
def cities():
    """Return two cities with a number, a date, an address and a name holding markup."""
    pytest.importorskip("maplibre", reason="the web tier needs the web environment")
    return gpd.GeoDataFrame(
        {
            "name": ["A&B", "C"],
            "pop": [1234567.0, None],
            "founded": ["1275-10-27", None],
            "site": ["https://a.example/x?y=1&z=2", "javascript:run()"],
        },
        geometry=[Point(0, 0), Point(1, 1)],
        crs=4326,
    )


def _calls(web_map, name):
    """Return the arguments of every recorded call of one name."""
    return [
        args for method, args in web_map.render().to_dict()["calls"] if method == name
    ]


def _served(web_map):
    """Return the attributes of each feature in the first source the page is given."""
    source = _calls(web_map, "addSource")[0][1]
    return [feature["properties"] for feature in source["data"]["features"]]


class TestDetailField:
    """One value, and how it reads."""

    @pytest.mark.parametrize(
        ("field", "value", "text"),
        [
            (DetailField("v"), 5, "5"),
            (DetailField("v", kind="number"), 1234567.0, "1,234,567"),
            (DetailField("v", kind="number"), 1234.5, "1,234.5"),
            (DetailField("v", kind="number", digits=2), 3, "3.00"),
            (DetailField("v", kind="number", prefix="$", suffix="m"), 7, "$7m"),
            (DetailField("v", kind="number", suffix=" m"), math.nan, ""),
            (DetailField("v", kind="number", suffix=" m"), math.inf, ""),
            (DetailField("v", suffix=" m"), None, ""),
            (DetailField("v", kind="number", suffix=" m"), "n/a", "n/a"),
            (DetailField("v", kind="number", digits=1), "7.25", "7.2"),
            (DetailField("v", kind="date"), "unknown", "unknown"),
            (DetailField("v", kind="date", prefix="on "), "", ""),
            (DetailField("v", kind="date"), "nan", ""),
            (DetailField("v", kind="link"), "http://[bad", ""),
            (DetailField("v", kind="date"), "2026-01-31", "2026-01-31"),
            (
                DetailField("v", kind="date"),
                datetime.datetime(2026, 1, 31, 14, 30),
                "2026-01-31 14:30",
            ),
            (DetailField("v", kind="link"), "https://a.example", "https://a.example"),
            (DetailField("v", kind="link"), "javascript:run()", ""),
            (
                DetailField("v", kind="image"),
                " HTTPS://a.example/b.png ",
                "HTTPS://a.example/b.png",
            ),
            (DetailField("v", kind="image"), "data:image/svg+xml,x", ""),
        ],
    )
    def test_the_text_shown(self, field, value, text):
        """Formats, blanks for missing values, and only web addresses are opened."""
        assert field.shown(value) == text

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"name": ""}, "column name"),
            ({"name": 3}, "column name"),
            ({"name": "v", "kind": "video"}, "kind must be one of"),
            ({"name": "v", "digits": 2}, "digits="),
            ({"name": "v", "kind": "number", "digits": -1}, "digits="),
        ],
    )
    def test_a_field_nothing_could_show_is_refused(self, kwargs, message):
        """The mistake is named where it is written, not when a page is opened."""
        with pytest.raises(ValueError, match=message):
            DetailField(**kwargs)


class TestFeatureDetails:
    """The template, and the values worked out for it."""

    def test_one_plain_field_is_its_bare_value(self):
        """Nothing is added to a single value nobody labelled."""
        assert FeatureDetails.of("v").template("click") == "{{ v }}"

    def test_a_label_title_and_format(self):
        """A formatted field reads a property of ours; a plain one reads its own column."""
        details = FeatureDetails.of(
            ["name", DetailField("pop", label="People <est>", kind="number")],
            title="name",
        )
        assert details.template("click") == (
            "<strong>{{ name }}</strong><br><b>name</b>: {{ name }}<br>"
            "<b>People &lt;est&gt;</b>: {{ de:click:1 }}<br>"
        )

    def test_a_link_and_an_image_vanish_without_an_address(self):
        """The element sits inside a section, which is skipped when the value is blank."""
        link = FeatureDetails.of(DetailField("url", label="Open", kind="link"))
        text = link.template("hover", prefix="properties.")
        assert text.startswith("{{#properties.de:hover:0}}<a href="), text
        assert text.endswith(">Open</a>{{/properties.de:hover:0}}<br>"), text

    def test_a_dotted_column_is_served_under_a_name_mustache_can_read(self):
        """Mustache reads `a.b` as a path, so the column would show nothing."""
        details = FeatureDetails.of("a.b")
        assert details.template("click") == "{{ de:click:0 }}"
        assert details.shown_values({"a.b": [1]}, "click") == {"de:click:0": ["1"]}

    def test_plain_fields_add_nothing(self):
        """No property is added for a column that is shown as it is."""
        assert FeatureDetails.of(["a", "b"]).shown_values({}, "click") == {}

    def test_the_round_trip_keeps_every_choice(self):
        """A figure stores the details, and only what differs from the default."""
        details = FeatureDetails.of(
            ["a", DetailField("b", kind="number", digits=1)], title="a"
        )
        stored = details.to_dict()
        assert stored["fields"] == [
            {"name": "a"},
            {"name": "b", "kind": "number", "digits": 1},
        ]
        assert FeatureDetails.from_dict(stored) == details

    def test_nothing_to_show_is_refused(self):
        """An empty box explains nothing."""
        with pytest.raises(ValueError, match="at least one field"):
            FeatureDetails.of([])


class TestOnAMapLibreLayer:
    """The formatted text is served with each feature, and the template names it."""

    FIELDS = [
        "name",
        DetailField("pop", label="People", kind="number"),
        DetailField("site", label="Site", kind="link"),
    ]

    def test_the_page_is_served_the_formatted_text(self, cities):
        """The feature keeps its own attributes and gains ours."""
        web_map = WebMap().points(cities, name="c").popup(self.FIELDS, title="name")
        first, second = _served(web_map)
        assert (first["pop"], first["de:click:1"]) == (1234567.0, "1,234,567")
        assert first["de:click:2"] == "https://a.example/x?y=1&z=2"
        assert (second["de:click:1"], second["de:click:2"]) == ("", "")
        (_, _, template) = _calls(web_map, "addPopup")[0]
        assert "<strong>{{ name }}</strong>" in template
        assert "{{ de:click:1 }}" in template

    def test_one_column_can_read_two_ways(self, cities):
        """A click and a hover on one layer keep their own formats."""
        web_map = (
            WebMap()
            .points(cities, name="c")
            .popup(DetailField("pop", kind="number", digits=1))
            .tooltip(DetailField("pop", kind="number", suffix=" people"))
        )
        first = _served(web_map)[0]
        assert first["de:click:0"] == "1,234,567.0"
        assert first["de:hover:0"] == "1,234,567 people"

    def test_showing_everything_leaves_our_own_properties_out(self, cities):
        """The added text is not one of the layer's attributes."""
        web_map = WebMap().points(cities, name="c")
        web_map.tooltip(DetailField("pop", kind="number")).popup()
        assert "de:" not in _calls(web_map, "addPopup")[0][2]

    def test_a_cluster_formats_its_loose_points(self, cities):
        """The loose points are drawn by the cluster's own layer, which is the one redrawn."""
        web_map = WebMap().cluster(cities).popup(DetailField("pop", kind="number"))
        assert _served(web_map)[0]["de:click:0"] == "1,234,567"

    @pytest.mark.parametrize("name", ["#id", "a.b", "{x}", " pad ", "&v", "!note"])
    def test_a_name_a_template_cannot_hold_is_served_under_ours(self, cities, name):
        """Inside `{{ }}` those characters are commands, and the box broke or showed the tag itself."""
        web_map = WebMap().points(cities.rename(columns={"name": name}), name="c")
        web_map.popup([name, "pop"])
        ((_, _, template),) = _calls(web_map, "addPopup")
        assert "{{ de:click:0 }}" in template
        assert _served(web_map)[0]["de:click:0"] == "A&B"

    @pytest.mark.parametrize("name", ["km/h", "flow rate", "größe", "area (km²)"])
    def test_an_ordinary_name_is_read_from_the_feature(self, cities, name):
        """Units and spaces are safe, and vector tiles have no other place to read from."""
        web_map = WebMap().points(cities.rename(columns={"name": name}), name="c")
        ((_, _, template),) = _calls(web_map.popup(name), "addPopup")
        assert template == f"{{{{ {name} }}}}"

    @pytest.mark.parametrize("second", ["name", DetailField("name", prefix="City of ")])
    def test_a_second_popup_replaces_the_first(self, cities, second):
        """One box per click: two would lie over each other, and share the text served with the feature."""
        web_map = WebMap().points(cities, name="c")
        web_map.popup(DetailField("pop", label="People", kind="number")).tooltip("name")
        web_map.popup(second)
        ((_, _, template),) = _calls(web_map, "addPopup")
        assert "People" not in template
        assert len(_calls(web_map, "addTooltip")) == 1

    def test_a_popup_comes_back_after_its_layer_was_removed(self, cities):
        """The replaced call is found by layer, so a new layer of that name starts clean."""
        web_map = WebMap().points(cities, name="c").popup("name").remove_layer("c")
        web_map.points(cities, name="c").popup("name")
        assert len(_calls(web_map, "addPopup")) == 1

    def test_a_picture_is_shown_for_a_safe_address_only(self, cities):
        """The element is there when the address is, with the label for a reader who cannot see it."""
        web_map = WebMap().points(cities, name="c")
        web_map.popup(DetailField("site", label='The "site"', kind="image"))
        ((_, _, template),) = _calls(web_map, "addPopup")
        assert '<img src="{{ de:click:0 }}" alt="The &quot;site&quot;"' in template
        shown = [feature["de:click:0"] for feature in _served(web_map)]
        assert shown == ["https://a.example/x?y=1&z=2", ""]

    def test_new_data_without_a_shown_column_is_refused(self, cities):
        """At the call that brings it, and not at the next change to the layer."""
        web_map = WebMap().points(cities, name="c")
        web_map.popup(DetailField("pop", kind="number"))
        poorer = cities.drop(columns="pop")
        with pytest.raises(KeyError, match="'c'.*'pop'"):
            web_map.set_data("c", poorer)
        assert _served(web_map.restyle("c", circle_opacity=0.5))[0]["de:click:0"]

    def test_new_data_with_the_shown_column_is_taken(self, cities):
        """Only the columns the popup reads are needed."""
        web_map = WebMap().points(cities, name="c")
        web_map.popup(DetailField("pop", kind="number"))
        assert web_map.set_data("c", cities[["pop", "geometry"]]) is web_map

    def test_a_popup_on_the_bubbles_leaves_the_loose_points_theirs(self, cities):
        """A cluster is one description and two layers a viewer can click."""
        web_map = WebMap().cluster(cities).popup(DetailField("pop", kind="number"))
        web_map.popup(layer=web_map.layer_ids[-1])
        assert len(_calls(web_map, "addPopup")) == 2
        assert _served(web_map)[0]["de:click:0"] == "1,234,567"

    def test_an_unknown_column_is_refused(self, cities):
        """A format needs the column's values, so a typo is named at the call."""
        web_map = WebMap().points(cities, name="c")
        misspelt = DetailField("pip", kind="number")
        with pytest.raises(KeyError, match="pip"):
            web_map.popup(misspelt)


@pytest.fixture
def shapes(cities):
    """Return the cities as points, lines with a time per vertex, and polygons."""
    lines = gpd.GeoDataFrame(
        {"name": ["A&B"], "pop": [1234567.0], "t": [[0.0, 1.0]]},
        geometry=[LineString([(0, 0), (1, 1)])],
        crs=4326,
    )
    boxes = gpd.GeoDataFrame(
        {"name": ["A&B"], "pop": [1234567.0]},
        geometry=[Polygon([(0, 0), (1, 0), (1, 1)])],
        crs=4326,
    )
    return {"points": cities.assign(z=1.0), "lines": lines, "boxes": boxes}


class TestOnADeckLayer:
    """A GPU layer shows the same details, through deck.gl's own tooltip."""

    DRAW = {
        "deck_scatter": lambda m, s: m.deck_scatter(s["points"], name="d"),
        "deck_polygons": lambda m, s: m.deck_polygons(s["boxes"], name="d"),
        "arcs": lambda m, s: m.arcs(s["lines"], name="d"),
        "trips": lambda m, s: m.trips(s["lines"], timestamps="t", name="d"),
        "point_cloud": lambda m, s: m.point_cloud(s["points"], z_column="z", name="d"),
        "big points": lambda m, s: m.points(s["points"], big=True, name="d"),
    }

    @staticmethod
    def _overlay(web_map):
        """Return the one deck layer and the tooltip templates the page is given."""
        ((layers, tooltips),) = _calls(web_map, "addDeckOverlay")
        return layers[0], tooltips

    @pytest.mark.parametrize("draw", DRAW.values(), ids=DRAW)
    def test_the_row_carries_what_the_template_reads(self, shapes, draw):
        """Every deck layer drawn from features answers a hover."""
        fields = ["name", DetailField("pop", kind="number")]
        web_map = draw(WebMap(), shapes).tooltip(fields, layer="d")
        layer, tooltips = self._overlay(web_map)
        assert tooltips == {
            "d": "<b>name</b>: {{ properties.name }}<br>"
            "<b>pop</b>: {{ properties.de:hover:1 }}<br>"
        }
        rows = (
            layer["data"]["features"]
            if isinstance(layer["data"], dict)
            else layer["data"]
        )
        shown = rows[0]["properties"]
        assert (shown["name"], shown["de:hover:1"]) == ("A&B", "1,234,567")
        assert layer["pickable"] is True

    def test_an_unbound_layer_is_sent_as_before(self, shapes):
        """Attributes cost page size, so rows carry them only when they are shown."""
        layer, tooltips = self._overlay(WebMap().arcs(shapes["lines"], name="d"))
        assert tooltips is None
        assert "properties" not in layer["data"][0]

    def test_a_bare_tooltip_finds_the_deck_layer(self, shapes):
        """A map holding only a GPU layer needs no `layer=`."""
        _, tooltips = self._overlay(
            WebMap().deck_scatter(shapes["points"], name="d").tooltip("name")
        )
        assert tooltips == {"d": "{{ properties.name }}"}

    def test_the_tooltip_leaves_with_its_layer(self, shapes):
        """It is part of the layer's description, not a call queued beside it."""
        web_map = (
            WebMap()
            .arcs(shapes["lines"], name="d")
            .deck_scatter(shapes["points"], name="e")
        )
        web_map.tooltip("name", layer=["d", "e"]).remove_layer("d")
        assert list(self._overlay(web_map)[1]) == ["e"]

    def test_the_tooltip_survives_a_figure(self, shapes):
        """A map drawn back from its description shows the same details."""
        web_map = WebMap().arcs(shapes["lines"], name="d").tooltip("name", layer="d")
        again = WebMap.from_figure(web_map.figure_spec)
        assert self._overlay(again)[1] == {"d": "{{ properties.name }}"}

    def test_a_click_popup_points_to_the_tooltip(self, shapes):
        """deck.gl offers a hover box only, and the refusal says what to call instead."""
        web_map = WebMap().arcs(shapes["lines"], name="d")
        with pytest.raises(ValueError, match=r"deck\.gl overlay.*tooltip\(\)"):
            web_map.popup("name", layer="d")

    def test_an_unknown_column_is_refused(self, shapes):
        """The row has no such attribute, so the box would be blank."""
        web_map = WebMap().arcs(shapes["lines"], name="d")
        with pytest.raises(KeyError, match="nome"):
            web_map.tooltip("nome", layer="d")


class TestOnAHexagon:
    """A hexagon stands for many points, so it shows its own figure and none of their attributes."""

    def test_the_count_is_shown(self, cities):
        """Without a weight, the number of points in the cell."""
        web_map = WebMap().hexbin(cities, name="h").tooltip()
        assert _calls(web_map, "addDeckOverlay")[0][1] == {
            "h": "<b>count</b>: {{ points.length }}<br>"
        }

    def test_the_aggregate_is_shown(self, cities):
        """With a weight, its aggregate as well."""
        web_map = WebMap().hexbin(
            cities.fillna({"pop": 0}), weight="pop", aggregate="sum", name="h"
        )
        template = _calls(web_map.tooltip(), "addDeckOverlay")[0][1]["h"]
        assert "<b>sum of pop</b>: {{ colorValue }}<br>" in template, template

    def test_a_column_is_refused(self, cities):
        """A cell has no single name to show."""
        web_map = WebMap().hexbin(cities, name="h")
        with pytest.raises(ValueError, match="many points"):
            web_map.tooltip("name", layer="h")


class TestADeckLayerWithoutAttributes:
    """A model or a tileset is not drawn from the caller's features."""

    def test_it_is_refused_by_name(self):
        """There is no row to read a value from."""
        pytest.importorskip("maplibre", reason="the web tier needs the web environment")
        web_map = WebMap().gltf("https://a.example/m.glb", lng=0, lat=0, name="m")
        with pytest.raises(ValueError, match="'m'.*no attributes"):
            web_map.tooltip(layer="m")
