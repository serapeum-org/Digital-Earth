"""Shaded relief on the web tier — `hillshade()`.

`hillshade()` draws MapLibre's native `hillshade` layer over a raster-DEM tile source: flat shaded relief that
needs no camera tilt, distinct from `terrain_tiles` which drapes the map over 3-D terrain. These tests register
the layer and replay the build queue through a recorder to read the DEM source + the `hillshade` style layer.

Lives under ``tests/web/``; needs the web extra.
"""

import pytest

from digitalearth.web import WebMap

DEM_TILES = "https://example.org/dem/{z}/{x}/{y}.png"


@pytest.fixture(autouse=True)
def _need_engine():
    """Skip the module when the web extra is absent."""
    pytest.importorskip("maplibre")


def _recorded_layer(web_map):
    """Replay the build queue and return the single style layer the map drew.

    Args:
        web_map: A `WebMap` a layer has been built on.

    Returns:
        The MapLibre layer dict passed to `add_layer`.
    """
    seen = {}

    class Recorder:
        """Captures the source + layer a drawer registers, without a real widget."""

        def add_source(self, src_id, source):
            seen["source"] = source

        def add_layer(self, layer, *args, **kwargs):
            seen["layer"] = layer

    for entry in web_map._queued:
        web_map._apply_layer(Recorder(), entry)
    return seen


class TestHillshadeIsRegistered:
    """The builder registers a `hillshade`-kind layer, addressable like any other."""

    def test_it_is_chainable_and_named(self):
        """The builder returns the map and the layer is addressable by name."""
        web_map = WebMap().hillshade(DEM_TILES, name="relief")
        assert web_map.layer_ids == ["relief"]

    def test_the_kind_is_hillshade(self):
        """The registered layer's kind is `hillshade`."""
        web_map = WebMap().hillshade(DEM_TILES, name="relief")
        assert web_map.get_layer("relief").kind == "hillshade"


class TestTheDrawnLayer:
    """The drawer emits a raster-dem source and a native `hillshade` style layer."""

    def test_the_source_is_raster_dem_reading_the_tiles(self):
        """A `RasterDEMSource` is registered, reading the DEM tile template."""
        seen = _recorded_layer(WebMap().hillshade(DEM_TILES, encoding="terrarium"))
        assert seen["source"].tiles == [DEM_TILES]

    def test_the_layer_type_and_paint(self):
        """The style layer is `hillshade` and carries the exaggeration + illumination paint props."""
        seen = _recorded_layer(
            WebMap().hillshade(DEM_TILES, exaggeration=0.8, illumination_direction=135)
        )
        layer = seen["layer"]
        assert layer["type"] == "hillshade"
        assert layer["paint"]["hillshade-exaggeration"] == 0.8
        assert layer["paint"]["hillshade-illumination-direction"] == 135
