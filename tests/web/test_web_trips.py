"""Animated trajectories on the web tier — `trips()`.

`trips()` draws time-stamped paths as a deck.gl `TripsLayer` (one path per line, with a per-vertex timestamp
array), riding the existing deck overlay path like `arcs()`/`hexbin()`. These tests read back the recorded deck
template (`m.layers[i]`) and the row array the drawer builds; the animation itself (the `currentTime` clock) is
exercised by the export/driver tests, not here.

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
    """Two trajectories in EPSG:4326, each with a per-vertex timestamp array.

    Returns:
        The GeoDataFrame — two three-vertex paths and a `timestamps` column.
    """
    return gpd.GeoDataFrame(
        {"timestamps": [[0.0, 1.0, 2.0], [0.0, 3.0, 6.0]]},
        geometry=[
            LineString([(0.0, 0.0), (1.0, 1.0), (2.0, 2.0)]),
            LineString([(3.0, 3.0), (4.0, 4.0), (5.0, 5.0)]),
        ],
        crs=4326,
    )


def _drawn_layer(web_map):
    """Replay the build queue and return the single deck layer dict the map drew.

    Args:
        web_map: A `WebMap` a deck layer has been built on.

    Returns:
        The deck.gl layer dict applied to the overlay.
    """
    seen = []

    class Recorder:
        """Captures the deck overlay layers, without a real widget."""

        def add_deck_layers(self, layers, tooltip=None):
            seen.extend(layers)

    for entry in web_map._queued:
        web_map._apply_layer(Recorder(), entry)
    return seen[0]


class TestTrips:
    """`trips()` draws one deck.gl TripsLayer with a path/timestamps row per trajectory."""

    def test_the_kind_and_type(self, trajectories):
        """The layer is registered as `deck_trips` and is a deck.gl TripsLayer."""
        web_map = WebMap().trips(trajectories, name="journeys")
        assert web_map.get_layer("journeys").kind == "deck_trips"
        assert _drawn_layer(web_map)["@@type"] == "TripsLayer"

    def test_the_row_array_carries_path_and_timestamps(self, trajectories):
        """Each trajectory becomes a row with its vertices as `path` and the column as `timestamps`."""
        rows = _drawn_layer(WebMap().trips(trajectories))["data"]
        assert rows[0]["path"] == [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]]
        assert rows[0]["timestamps"] == [0.0, 1.0, 2.0]

    def test_width_and_trail_length_reach_the_template(self, trajectories):
        """`width=` and `trail_length=` reach the TripsLayer's getWidth / trailLength."""
        layer = _drawn_layer(WebMap().trips(trajectories, width=6.0, trail_length=30.0))
        assert layer["getWidth"] == 6.0
        assert layer["trailLength"] == 30.0

    def test_color_reaches_getcolor(self, trajectories):
        """`color=` reaches the TripsLayer's getColor as an RGB list."""
        layer = _drawn_layer(WebMap().trips(trajectories, color=(10, 20, 30)))
        assert layer["getColor"] == [10, 20, 30]

    def test_currenttime_baseline_is_recorded(self, trajectories):
        """The template carries a `currentTime` baseline the animation clock advances."""
        assert _drawn_layer(WebMap().trips(trajectories))["currentTime"] == 0.0

    def test_a_missing_timestamps_column_raises(self, trajectories):
        """Naming a timestamps column that is not present raises a clear ValueError."""
        web_map = WebMap()
        with pytest.raises(ValueError, match="timestamps"):
            web_map.trips(trajectories, timestamps="absent")

    def test_a_path_timestamp_length_mismatch_raises(self):
        """A trajectory whose timestamp array does not match its vertex count raises ValueError.

        A drawn kind is drawn at index time, so the drawer's per-vertex check fires on the `trips()` call.
        """
        bad = gpd.GeoDataFrame(
            {"timestamps": [[0.0, 1.0]]},
            geometry=[LineString([(0.0, 0.0), (1.0, 1.0), (2.0, 2.0)])],
            crs=4326,
        )
        web_map = WebMap()
        with pytest.raises(ValueError, match="timestamp"):
            web_map.trips(bad)
