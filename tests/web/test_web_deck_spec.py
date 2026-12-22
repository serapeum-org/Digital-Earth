"""`WebMap.to_deck_spec()`: the map's deck.gl layers and view as one plain dict."""

import json

import pytest

pytest.importorskip("maplibre")

from loguru import logger

from digitalearth.web import WebMap


@pytest.fixture
def points():
    """Two points spanning lon 0..10, lat 40..50."""
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import Point

    return gpd.GeoDataFrame(
        {"v": [1.0, 2.0]}, geometry=[Point(0, 40), Point(10, 50)], crs=4326
    )


@pytest.fixture
def warnings_logged():
    """Collect the warnings logged while a test runs."""
    messages = []
    sink = logger.add(lambda message: messages.append(str(message)), level="WARNING")
    yield messages
    logger.remove(sink)


class TestToDeckSpec:
    """The spec carries the view, the style and every deck.gl layer, and nothing else."""

    def test_chosen_view_and_style(self, points):
        """A centre, zoom and tilt given to the map are the spec's initial view."""
        web_map = WebMap(center=(8.0, 47.0), zoom=5, pitch=30, bearing=15)
        spec = web_map.deck_scatter(points, name="pts").to_deck_spec()
        assert set(spec) == {"initialViewState", "layers", "mapStyle"}
        assert spec["initialViewState"] == {
            "longitude": 8.0,
            "latitude": 47.0,
            "zoom": 5.0,
            "pitch": 30.0,
            "bearing": 15.0,
        }
        assert "dark-matter" in spec["mapStyle"]
        assert [layer["id"] for layer in spec["layers"]] == ["pts"]

    def test_unset_view_frames_the_data(self, points):
        """With no view chosen the spec frames the data, as the map itself does."""
        view = WebMap().deck_scatter(points).to_deck_spec()["initialViewState"]
        assert view["longitude"] == pytest.approx(5.0)
        assert view["latitude"] == pytest.approx(45.2, abs=0.1)
        assert view["zoom"] == pytest.approx(4.16, abs=0.01)

    @pytest.mark.parametrize("padding", [20, {"top": 20, "bottom": 20}])
    def test_antimeridian_bounds(self, padding):
        """A box crossing the antimeridian is centred on it, not on Greenwich."""
        web_map = WebMap().set_bounds((170, -10, -170, 10), padding_px=padding)
        view = web_map.to_deck_spec()["initialViewState"]
        assert abs(view["longitude"]) == pytest.approx(180.0)
        assert view["latitude"] == pytest.approx(0.0)
        assert view["zoom"] > 3

    def test_zero_size_bounds_stop_at_the_closest_zoom(self):
        """Framing a single point gives a finite zoom."""
        view = WebMap().set_bounds((5, 5, 5, 5)).to_deck_spec()["initialViewState"]
        assert view["zoom"] == 22.0

    def test_empty_map(self):
        """A map with nothing on it opens where MapLibre would, with no layers."""
        spec = WebMap().to_deck_spec()
        assert spec["layers"] == []
        assert spec["initialViewState"] == {
            "longitude": 0.0,
            "latitude": 0.0,
            "zoom": 2.0,
        }

    def test_layers_follow_the_queue_and_are_json(self, points):
        """Described and undescribed deck.gl layers are both there, with no MapLibre anchor."""
        web_map = (
            WebMap()
            .deck_scatter(points, name="below")
            .points(points, name="styled")
            .tiles_3d("https://example.com/tileset.json")
        )
        layers = web_map.to_deck_spec()["layers"]
        assert [layer["@@type"] for layer in layers] == ["GeoJsonLayer", "Tile3DLayer"]
        assert not any("beforeId" in layer for layer in layers)
        assert json.loads(json.dumps(layers)) == layers

    def test_editing_the_spec_leaves_the_map_alone(self, points):
        """Each call returns fresh layer dicts."""
        web_map = WebMap().deck_scatter(points, name="pts")
        web_map.to_deck_spec()["layers"][0]["id"] = "changed"
        assert web_map.to_deck_spec()["layers"][0]["id"] == "pts"

    def test_maplibre_layers_are_named_in_a_warning(self, points, warnings_logged):
        """A visible MapLibre layer cannot travel, and the caller is told which."""
        web_map = WebMap().points(points, name="styled")
        web_map.points(points, name="hidden", visible=False)
        assert web_map.to_deck_spec()["layers"] == []
        assert len(warnings_logged) == 1
        assert "styled" in warnings_logged[0]
        assert "hidden" not in warnings_logged[0]

    def test_hidden_deck_layer_stays_hidden(self, points):
        """A hidden deck.gl layer travels with deck.gl's own `visible` switched off."""
        web_map = WebMap().deck_scatter(points, name="pts").set_visible("pts", False)
        assert web_map.to_deck_spec()["layers"][0]["visible"] is False

    def test_entries_with_nothing_to_carry_are_skipped(self, points, warnings_logged):
        """A globe projection and a layer nothing was drawn for add no layer and no warning."""
        web_map = WebMap().projection("globe").deck_scatter(points, name="pts")
        web_map._renderer._drawn.pop("pts")
        assert web_map.to_deck_spec()["layers"] == []
        assert warnings_logged == []

    @pytest.mark.parametrize(
        "builder", ["coastlines", "borders", "land", "ocean", "lakes"]
    )
    def test_reference_geography_is_named_in_the_warning(
        self, builder, warnings_logged
    ):
        """Natural Earth layers are reported when shown, and not when hidden."""
        getattr(WebMap(), builder)(visible=False).to_deck_spec()
        assert warnings_logged == []
        getattr(WebMap(), builder)().to_deck_spec()
        assert len(warnings_logged) == 1
        assert f"leaves out {builder}" in warnings_logged[0]

    def test_markers_are_named_but_popups_are_not(self, points, warnings_logged):
        """Markers are reported; a popup bound to a layer does not report it a second time."""
        web_map = WebMap().points(points, name="styled").popup("v").markers(points)
        web_map.to_deck_spec()
        assert "leaves out styled, markers:" in warnings_logged[0]
