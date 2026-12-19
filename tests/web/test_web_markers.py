"""DOM pin markers on the web tier — `markers()`.

`markers()` is a queued scene addition (like `projection`): calling it records a closure that, when the widget
is built by `render` / `to_html`, calls MapLibre's `addMarker` once per point. These tests render the map and
assert the `addMarker` calls — and their payloads — reached the widget's call queue.

Lives under ``tests/web/``, which the ``test-web`` pixi task runs in the ``web`` env.
"""

import geopandas as gpd
import pytest
from shapely.geometry import Point

from digitalearth.web import WebMap


@pytest.fixture(autouse=True)
def _need_engine():
    """Skip the module when the web extra is absent."""
    pytest.importorskip("maplibre")


@pytest.fixture
def points():
    """Two named points in EPSG:4326.

    Returns:
        The GeoDataFrame.
    """
    return gpd.GeoDataFrame(
        {"name": ["Amsterdam", "Utrecht"]},
        geometry=[Point(4.9, 52.4), Point(5.1, 52.1)],
        crs=4326,
    )


def _marker_calls(widget):
    """Return the ``addMarker`` payloads the widget recorded.

    Args:
        widget: The built MapLibre ``MapWidget``.

    Returns:
        A list of marker dicts (the single argument of each `addMarker` call).
    """
    calls = list(widget.calls) + list(getattr(widget, "_message_queue", []))
    return [
        c[1][0]
        for c in calls
        if isinstance(c, (list, tuple)) and c and c[0] == "addMarker"
    ]


class TestMarkers:
    """`markers` places one DOM marker per point, with options and popups."""

    def test_it_is_chainable(self, points):
        """The builder returns the map so it chains."""
        web_map = WebMap()
        assert web_map.markers(points) is web_map

    def test_render_adds_one_marker_per_point(self, points):
        """Two points produce two `addMarker` calls on the widget."""
        drawn = WebMap().basemap().markers(points)
        drawn.render()
        assert len(_marker_calls(drawn._widget)) == 2

    def test_a_marker_carries_its_lnglat(self, points):
        """The first marker is anchored at the first point's lon/lat."""
        drawn = WebMap().basemap().markers(points)
        drawn.render()
        assert _marker_calls(drawn._widget)[0]["lngLat"] == [4.9, 52.4]

    def test_draggable_and_popup_reach_the_marker(self, points):
        """`draggable=True` and a `popup` column land on the marker payload."""
        drawn = WebMap().basemap().markers(points, draggable=True, popup="name")
        drawn.render()
        first = _marker_calls(drawn._widget)[0]
        assert first["options"]["draggable"] is True
        assert first["popup"]["text"] == "Amsterdam"

    def test_a_non_4326_frame_is_reprojected_to_lnglat(self, points):
        """Points in another CRS are reprojected to EPSG:4326 before the marker is placed."""
        web_mercator = points.to_crs(3857)
        drawn = WebMap().basemap().markers(web_mercator)
        drawn.render()
        lng, lat = _marker_calls(drawn._widget)[0]["lngLat"]
        assert lng == pytest.approx(4.9, abs=1e-6)
        assert lat == pytest.approx(52.4, abs=1e-6)

    def test_a_missing_popup_column_is_refused(self, points):
        """A popup column absent from the frame raises a clear KeyError that lists the available columns."""
        web_map = WebMap()
        with pytest.raises(KeyError, match="available columns"):
            web_map.markers(points, popup="not_a_column")

    def test_without_markers_none_are_added(self, points):
        """A map with no markers issues no `addMarker` call."""
        drawn = WebMap().basemap()
        drawn.render()
        assert _marker_calls(drawn._widget) == []
