"""The figure's animation spec — `WebMap._animation_spec()`.

`_animation_spec()` is the one description both playback paths read: the saved page embeds it and drives it with a
`requestAnimationFrame` clock, and the live widget's Python driver pumps it. It gathers the map's `deck_trips`
layers and its camera `tour()` into a single dict (or `None` when there is nothing to animate). These tests pin
that assembly; the clock and the driver are exercised elsewhere.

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


class TestAnimationSpec:
    """`_animation_spec()` gathers trips layers and the camera tour, or returns None."""

    def test_no_animation_is_none(self):
        """A map with neither a trips layer nor a tour has no animation spec."""
        assert WebMap().basemap()._animation_spec() is None

    def test_a_trips_layer_contributes_an_entry(self, trajectories):
        """A `deck_trips` layer appears in the spec with its id and animation parameters."""
        spec = (
            WebMap()
            .trips(
                trajectories,
                name="j",
                trail_length=30.0,
                loop=False,
                duration=12.0,
                fps=24.0,
            )
            ._animation_spec()
        )
        assert spec["camera"] is None
        (entry,) = spec["trips"]
        assert entry["layerId"] == "j"
        assert entry["loop"] is False
        assert entry["duration"] == 12.0
        assert entry["fps"] == 24.0
        assert entry["trailLength"] == 30.0

    def test_default_trip_duration_and_fps_are_none(self, trajectories):
        """With no duration/fps the entry carries None (the page/driver resolve them)."""
        (entry,) = WebMap().trips(trajectories)._animation_spec()["trips"]
        assert entry["duration"] is None
        assert entry["fps"] is None
        assert entry["loop"] is True

    def test_a_tour_contributes_the_camera_block(self):
        """A recorded camera tour appears under `camera`, with its keyframes and loop flag."""
        spec = WebMap().tour(KEYFRAMES, loop=True)._animation_spec()
        assert spec["trips"] == []
        assert spec["camera"]["loop"] is True
        assert spec["camera"]["keyframes"][1]["pitch"] == 45.0

    def test_trips_and_tour_are_both_gathered(self, trajectories):
        """A map with both an animated layer and a tour reports both."""
        spec = WebMap().trips(trajectories, name="j").tour(KEYFRAMES)._animation_spec()
        assert [e["layerId"] for e in spec["trips"]] == ["j"]
        assert spec["camera"]["keyframes"][0]["center"] == [4.9, 52.4]
