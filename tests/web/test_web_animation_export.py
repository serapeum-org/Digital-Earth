"""Saved-page animation — the standalone HTML carries the runtime clock and the embedded spec.

An animated map (`trips()` and/or `tour()`) is written through the tier's own `de_maplibre.js` runtime instead of
py-maplibregl's sealed `to_html`, because only our runtime hosts the `requestAnimationFrame` clock. These tests
assert the emitted HTML wires that up — the runtime, the bootstrap that starts it, the deck.gl library, and the
embedded animation spec — without a browser (the end-to-end render is the gated Playwright deck-smoke job).

Lives under ``tests/web/``; needs the web extra.
"""

import geopandas as gpd
import pytest
from shapely.geometry import LineString

from digitalearth.web import WebMap


@pytest.fixture(autouse=True)
def _need_engine():
    """Skip the module when the web extra is absent."""
    pytest.importorskip("maplibre")


@pytest.fixture
def trajectories():
    """One trajectory in EPSG:4326 with a per-vertex timestamp array."""
    return gpd.GeoDataFrame(
        {"timestamps": [[0.0, 1.0, 2.0]]},
        geometry=[LineString([(0.0, 0.0), (1.0, 1.0), (2.0, 2.0)])],
        crs=4326,
    )


KEYFRAMES = [
    {"center": (4.9, 52.4), "zoom": 6},
    {"center": (5.1, 52.1), "zoom": 9, "pitch": 45},
]


class TestAnimatedExport:
    """`to_html`/`save` route an animated map through the runtime clock and embed its spec."""

    def test_a_trips_page_embeds_the_clock_and_spec(self, trajectories):
        """A trips map's page ships the RAF clock, starts it, and carries the TripsLayer + its spec entry."""
        html = WebMap().trips(trajectories, name="j").to_html()
        assert "requestAnimationFrame" in html
        assert "DE.startAnimation" in html
        assert "TripsLayer" in html
        assert '"layerId"' in html
        assert "deck.gl@" in html  # deck.gl loaded on demand (the overlay was recorded)

    def test_a_camera_tour_page_embeds_the_keyframes(self):
        """A camera-tour map's page starts the animation and carries the keyframes."""
        html = WebMap().tour(KEYFRAMES).to_html()
        assert "DE.startAnimation" in html
        assert "keyframes" in html

    def test_a_plain_map_does_not_route_through_the_animated_runtime(self):
        """A map with no animation keeps py-maplibregl's own to_html — no startAnimation, no clock."""
        html = WebMap().basemap().to_html()
        assert "DE.startAnimation" not in html

    def test_export_fallback_honours_the_map_height(self, trajectories):
        """The inline-export fallback sizes an animated map to its configured height, not a fixed default."""
        html = (
            WebMap(height=400)
            .basemap()
            .trips(trajectories, name="j")
            ._export_fallback_html()
        )
        assert "height:400px" in html

    def test_two_animated_fallbacks_get_distinct_containers(self, trajectories):
        """Two animated maps exported on one page get unique container ids (no #642-style collision)."""
        import re

        first = WebMap().basemap().trips(trajectories, name="j")._export_fallback_html()
        second = (
            WebMap().basemap().trips(trajectories, name="j")._export_fallback_html()
        )
        ids_first = set(re.findall(r'id="(digitalearth-map-[0-9a-f]+)"', first))
        ids_second = set(re.findall(r'id="(digitalearth-map-[0-9a-f]+)"', second))
        assert ids_first and ids_second
        assert not (ids_first & ids_second)
        assert "de-map-animated" not in first  # the fixed id is replaced, not emitted

    def test_save_writes_an_animated_page(self, trajectories, tmp_path):
        """`save()` writes the animated runtime page to disk, not the plain widget export."""
        out = tmp_path / "trips.html"
        WebMap().trips(trajectories).save(str(out))
        text = out.read_text(encoding="utf-8")
        assert "DE.startAnimation" in text
        assert "requestAnimationFrame" in text
