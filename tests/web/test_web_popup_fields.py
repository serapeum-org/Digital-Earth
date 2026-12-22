"""Which fields a popup or tooltip shows, and that no data value reaches the page as markup.

The widget inserts a raw value when it is given a property name, or nothing at all, and an escaped one when it is
given a template. A value such as ``<img onerror=...>`` therefore ran its script in a saved page. Every binding goes
through a template now, so these tests read what the map asks the widget for.

The whole file ``importorskip``s maplibre, so it SKIPs under ``-e dev`` and RUNs under ``-e web``.
"""

import geopandas as gpd
import pytest
from shapely.geometry import LineString, Point

pytest.importorskip("maplibre", reason="the web tier needs the web environment")

from digitalearth.web import VectorTileSource, WebMap  # noqa: E402


@pytest.fixture
def wells():
    """Return two points carrying a number and a name."""
    return gpd.GeoDataFrame(
        {"depth": [10.0, 20.0], "name": ["a", "b"]},
        geometry=[Point(0, 0), Point(1, 1)],
        crs=4326,
    )


def _bindings(web_map, method="addPopup"):
    """Return the arguments of every popup (or tooltip) call the rendered map makes."""
    calls = web_map.render().to_dict()["calls"]
    return [tuple(args) for name, args in calls if name == method]


class TestEveryBindingIsATemplate:
    """No binding hands the widget a bare property name, which it would insert unescaped."""

    @pytest.mark.parametrize(
        ("fields", "template"),
        [
            (["depth"], "{{ depth }}"),
            ("depth", "{{ depth }}"),
            (None, "<b>depth</b>: {{ depth }}<br><b>name</b>: {{ name }}<br>"),
            ([], "<b>depth</b>: {{ depth }}<br><b>name</b>: {{ name }}<br>"),
        ],
    )
    def test_the_widget_is_given_the_template(self, wells, fields, template):
        """One field, a bare string, and no fields at all each become a template."""
        web_map = WebMap().points(wells, name="wells").popup(fields)
        assert _bindings(web_map) == [("wells", None, template)]

    def test_a_tooltip_is_bound_the_same_way(self, wells):
        """The two names share one mechanism, so both are escaped."""
        web_map = WebMap().points(wells, name="wells").tooltip()
        (binding,) = _bindings(web_map, "addTooltip")
        assert binding[2].startswith("<b>depth</b>: {{ depth }}"), binding

    def test_each_layer_lists_its_own_columns(self, wells):
        """Binding two layers at once shows each layer's own attributes."""
        other = wells.rename(columns={"depth": "level"})
        web_map = WebMap().points(wells, name="a").points(other, name="b")
        shown = {
            layer: template
            for layer, _, template in _bindings(web_map.popup(layer=["a", "b"]))
        }
        assert "level" not in shown["a"], shown
        assert "level" in shown["b"], shown


class TestClusters:
    """A clustered layer draws bubbles and loose points, which carry different attributes."""

    def test_loose_points_list_the_columns(self, wells):
        """The default target of a clustered map is the points outside any bubble."""
        (binding,) = _bindings(WebMap().cluster(wells).popup())
        assert "{{ depth }}" in binding[2], binding

    def test_a_bubble_lists_its_count(self, wells):
        """A bubble stands for many features, so only the count describes it."""
        (binding,) = _bindings(WebMap().cluster(wells).popup(layer="clusters-1"))
        assert binding[2] == "{{ point_count }}", binding


class TestALayerWhoseColumnsAreUnknown:
    """Vector tiles are read by the browser, so the map cannot list what they carry."""

    @pytest.fixture
    def tiles(self):
        """Return a map drawing one vector tile layer named ``roads``."""
        source = VectorTileSource(url="https://tiles.example.org/roads.json")
        return WebMap().vector_tiles(source, source_layer="roads", name="roads")

    def test_no_fields_is_refused_by_name(self, tiles):
        """Accepting it would insert unknown data as markup."""
        with pytest.raises(ValueError, match=r"'roads'.*fields="):
            tiles.popup()

    def test_named_fields_are_accepted(self, tiles):
        """Naming the fields is what the refusal asks for."""
        assert _bindings(tiles.popup(["name"])) == [("roads", None, "{{ name }}")]

    def test_a_refusal_binds_nothing(self, tiles, wells):
        """A list with one refused layer leaves the others unbound too."""
        tiles.points(wells, name="wells")
        with pytest.raises(ValueError, match="'roads'"):
            tiles.popup(layer=["wells", "roads"])
        assert _bindings(tiles) == []

    def test_a_layer_with_no_columns_is_refused(self):
        """Geometry alone has nothing to show, and an empty box explains nothing."""
        bare = gpd.GeoDataFrame(geometry=[Point(0, 0)], crs=4326)
        web_map = WebMap().points(bare, name="bare")
        with pytest.raises(ValueError, match="'bare'.*no attributes"):
            web_map.popup()


class TestMarkerPopups:
    """A pin marker's popup text is set as HTML by the page, so it is escaped before it is sent."""

    def test_markup_in_the_column_is_sent_as_text(self, wells):
        """The value arrives escaped, and an ordinary one arrives unchanged."""
        points = wells.assign(name=["<img src=x onerror=run()>", "plain"])
        markers = _bindings(WebMap().markers(points, popup="name"), "addMarker")
        assert [marker["popup"]["text"] for (marker,) in markers] == [
            "&lt;img src=x onerror=run()&gt;",
            "plain",
        ]


class TestDeckLayers:
    """deck.gl draws outside MapLibre's layer stack, so MapLibre's click handler never reaches it."""

    @pytest.fixture
    def tracks(self):
        """Return one two-vertex line with a time per vertex."""
        return gpd.GeoDataFrame(
            {"t": [[0.0, 1.0]], "z": [1.0]},
            geometry=[LineString([(0, 0), (1, 1)])],
            crs=4326,
        )

    @pytest.mark.parametrize("bind", ["popup", "tooltip"])
    @pytest.mark.parametrize(
        "draw",
        [
            lambda m, tracks, wells: m.arcs(tracks, name="deck"),
            lambda m, tracks, wells: m.trips(tracks, timestamps="t", name="deck"),
            lambda m, tracks, wells: m.hexbin(wells, name="deck"),
            lambda m, tracks, wells: m.point_cloud(wells, z_column="depth", name="deck"),
            lambda m, tracks, wells: m.deck_scatter(wells, name="deck"),
        ],
        ids=["arcs", "trips", "hexbin", "point_cloud", "deck_scatter"],
    )
    def test_every_deck_layer_is_refused(self, tracks, wells, draw, bind):
        """Four kinds were accepted, and then nothing was ever shown."""
        web_map = draw(WebMap(), tracks, wells)
        with pytest.raises(ValueError, match="deck.gl overlay"):
            getattr(web_map, bind)(["depth"], layer="deck")
