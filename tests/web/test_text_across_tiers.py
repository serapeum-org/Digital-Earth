"""Labels and text described by the web tier drawn on the static one, and back (#878)."""

from dataclasses import replace

import pytest

from digitalearth import Map, to_backend
from digitalearth.base.spec import LayerSpec, Symbology
from digitalearth.web import WebMap
from digitalearth.web.render.renderer import drawer_for

PLACES = "tests/data/points.geojson"
NUMBERS = [str(number) for number in range(1, 11)]


@pytest.fixture(autouse=True)
def _need_engine():
    """Skip when the web extra is absent."""
    pytest.importorskip("maplibre")


def _drawn(scene):
    """Return the MapLibre layer and the source of a one-layer web map."""
    (drawn,) = scene._renderer.drawn.values()
    return drawn.layer, drawn.source_spec


class TestTheStaticTierDrawsWebText:
    """A static map writes what the web tier described, in the size and the colours it had."""

    def test_labels_keep_their_words_size_colour_and_offset(self):
        """Ten labels, lifted by one text size."""
        web = WebMap().labels(
            PLACES, "fid", text_size=18, color="#cc0000", offset=(0, -1)
        )
        texts = to_backend(web.figure_spec, "static").ax.texts
        assert [text.get_text() for text in texts] == NUMBERS
        assert {(t.get_fontsize(), t.get_color(), t.get_position()) for t in texts} == {
            (18.0, "#cc0000", (0.0, 18.0))
        }

    def test_text_keeps_its_size_colour_and_halo(self):
        """White text on a white figure needs the halo to be read at all."""
        web = WebMap().text(5.0, 52.0, "Utrecht", text_size=20)
        (text,) = to_backend(web.figure_spec, "static").ax.texts
        assert (text.get_text(), text.get_fontsize(), text.get_color()) == (
            "Utrecht",
            20.0,
            "#ffffff",
        )
        assert text.get_position() == pytest.approx((5.0, 52.0))
        assert len(text.get_path_effects()) == 1

    @pytest.mark.parametrize(
        ("color", "expected"),
        [("rgb(255, 0, 0)", "#ff0000"), ("hsl(0, 100%, 50%)", "#ffffff")],
    )
    def test_a_colour_only_a_browser_reads(self, color, expected):
        """It is translated, or the usual one is taken: one colour is no reason to lose the map."""
        web = WebMap().text(5.0, 52.0, "Utrecht", color=color)
        web.labels(PLACES, "fid", color=color, halo_color="rgb(0, 0, 0)")
        texts = to_backend(web.figure_spec, "static").ax.texts
        assert {text.get_color() for text in texts} == {expected}

    def test_text_without_a_halo_gets_none(self):
        """A halo of zero is none, not a line of no width."""
        web = WebMap().text(5.0, 52.0, "Utrecht", halo_width=0)
        (text,) = to_backend(web.figure_spec, "static").ax.texts
        assert text.get_path_effects() == []

    def test_a_restyled_colour_travels(self):
        """`restyle` writes MapLibre's paint, which only the web tier reads."""
        web = WebMap().labels(PLACES, "fid", name="places")
        web.restyle("places", text_color="#0000ff")
        texts = to_backend(web.figure_spec, "static").ax.texts
        assert {text.get_color() for text in texts} == {"#0000ff"}

    def test_a_colour_expression_stays_behind(self):
        """Only MapLibre can read an expression, so the last plain colour travels."""
        web = WebMap().labels(PLACES, "fid", name="places", color="#00ff00")
        web.restyle("places", text_color=["get", "color"])
        assert web.get_layer("places").symbology.props["color"] == "#00ff00"


class TestTheWebTierDrawsStaticText:
    """A web map writes what the static tier described."""

    def test_labels_become_a_symbol_layer_with_the_same_look(self):
        """The column, the size, the colours and the offset arrive in MapLibre's spelling."""
        static = Map(crs=4326).labels(
            PLACES, "fid", text_size=9, color="#cc0000", offset=(0, -1.2)
        )
        layer, _ = _drawn(to_backend(static.figure_spec, "web"))
        assert layer.layout["text-field"] == ["get", "fid"]
        assert (layer.layout["text-size"], layer.layout["text-offset"]) == (
            9.0,
            [0, -1.2],
        )
        assert layer.paint["text-color"] == "#cc0000"

    def test_text_keeps_its_size_and_colour(self):
        """The static tier takes them as matplotlib's keywords, in any spelling of a colour."""
        static = Map(crs=4326).text(5.0, 52.0, "Utrecht", color="red", fontsize=20)
        layer, _ = _drawn(to_backend(static.figure_spec, "web"))
        assert (layer.paint["text-color"], layer.layout["text-size"]) == ("#ff0000", 20)

    def test_text_in_another_crs_is_placed_where_it_was(self):
        """The static tier records a place in the caller's CRS."""
        static = Map(crs=4326).text(556597.45, 6800125.45, "Utrecht", crs=3857)
        _, source = _drawn(to_backend(static.figure_spec, "web"))
        place = source["data"]["geometry"]["coordinates"]
        assert place == pytest.approx([5.0, 52.0], abs=1e-6)

    def test_a_map_coordinate_of_an_older_figure_is_read_in_that_maps_crs(self):
        """An interactive map used to record text as `x` and `y` in its own CRS."""
        static = Map(crs=3857).text(0, 0, "Utrecht", name="town")
        layer = static.get_layer("town")
        old = Symbology(props={"x": 556597.45, "y": 6800125.45, "s": "Utrecht"})
        figure = static.figure_spec
        tree = figure.layers.replace(
            LayerSpec("town", "text", label=layer.label, symbology=old)
        )
        web = to_backend(replace(figure, layers=tree), "web")
        place = _drawn(web)[1]["data"]["geometry"]["coordinates"]
        assert place == pytest.approx([5.0, 52.0], abs=1e-6)

    def test_labels_of_another_tier_without_a_column_are_refused_by_name(self):
        """There is nothing to fill in for what they should say."""
        static = Map(crs=4326).labels(PLACES, "fid", name="towns")
        figure = static.figure_spec
        less = replace(figure.layers.get("towns"), symbology=Symbology(props={}))
        figure = replace(figure, layers=figure.layers.replace(less))
        with pytest.raises(ValueError, match="layer 'towns'"):
            to_backend(figure, "web")

    def test_labels_without_a_column_are_refused_by_name(self):
        """A layer that does not say what to write cannot be drawn."""
        layer = LayerSpec("towns", "labels")
        draw = drawer_for("labels")
        web_map = WebMap()
        with pytest.raises(ValueError, match="layer 'towns'"):
            draw(web_map, None, layer)
