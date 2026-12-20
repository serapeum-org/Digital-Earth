"""External image / ground overlays on the web tier — `image_overlay()`.

`image_overlay()` drapes an external georeferenced image (a scanned map, a plan) on four lon/lat corners via a
MapLibre `image` source — the external-URL counterpart of the tier's own data-URI field/composite rasters. These
tests register the overlay and replay the build queue through a recorder to read the emitted image source.

Lives under ``tests/web/``; needs the web extra.
"""

import pytest

from digitalearth.web import WebMap

IMAGE = "https://example.org/scan.png"
CORNERS = [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]]


@pytest.fixture(autouse=True)
def _need_engine():
    """Skip the module when the web extra is absent."""
    pytest.importorskip("maplibre")


def _recorded(web_map):
    """Replay the build queue and return the source + layer the overlay drew.

    Args:
        web_map: A `WebMap` an overlay has been built on.

    Returns:
        A dict with the recorded `source` and `layer`.
    """
    seen = {}

    class Recorder:
        """Captures the image source + raster layer, without a real widget."""

        def add_source(self, src_id, source):
            seen["source"] = source

        def add_layer(self, layer, *args, **kwargs):
            seen["layer"] = layer

    for entry in web_map._queued:
        web_map._apply_layer(Recorder(), entry)
    return seen


class TestImageOverlayIsRegistered:
    """The builder registers an `image_overlay`-kind layer."""

    def test_it_is_chainable_and_kind(self):
        """The builder returns the map and registers an `image_overlay` layer."""
        web_map = WebMap().image_overlay(IMAGE, CORNERS, name="scan")
        assert web_map.layer_ids == ["scan"]
        assert web_map.get_layer("scan").kind == "image_overlay"


class TestTheDrawnSource:
    """The drawer emits a MapLibre `image` source with the url + corners."""

    def test_the_source_is_an_image_on_the_corners(self):
        """The drawn source is an `image` source carrying the URL and the four corners."""
        seen = _recorded(WebMap().image_overlay(IMAGE, CORNERS))
        assert seen["source"] == {"type": "image", "url": IMAGE, "coordinates": CORNERS}

    def test_opacity_reaches_the_raster_layer(self):
        """`opacity=` reaches the raster layer's `raster-opacity` paint prop."""
        layer = _recorded(WebMap().image_overlay(IMAGE, CORNERS, opacity=0.5))["layer"]
        paint = layer["paint"] if isinstance(layer, dict) else layer.paint
        assert paint["raster-opacity"] == 0.5


class TestBadCornersAreRefused:
    """A `corners` list that is not four pairs is refused at the call."""

    def test_three_corners_raise(self):
        """Three corners raise a clear ValueError before anything is drawn."""
        web_map = WebMap()
        with pytest.raises(ValueError, match="four"):
            web_map.image_overlay(IMAGE, [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0]])

    def test_a_misshaped_corner_raises_the_same_clear_error(self):
        """Four corners where one is not a [lon, lat] pair get the same friendly error, not an unpack error."""
        web_map = WebMap()
        with pytest.raises(ValueError, match="four"):
            web_map.image_overlay(
                IMAGE, [[0.0, 1.0, 2.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]]
            )
