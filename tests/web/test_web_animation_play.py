"""Live-widget animation — `play()` and its frame helpers.

The saved page animates itself; the live widget has no clock we can drive, so `play()` pushes frames to it from
Python — advancing each trips layer's `currentTime` and easing the camera through the tour's keyframes. These
tests pin the pure frame maths and that `play()` pushes the expected calls to the widget (with `time.sleep`
patched out so the loop runs instantly).

Lives under ``tests/web/``; needs the web extra.
"""

import time

import geopandas as gpd
import pytest
from shapely.geometry import LineString

from digitalearth.web import WebMap
from digitalearth.web.output.export import (
    _TRIPS_LOOP_SECONDS,
    _camera_easeto_calls,
    _trip_phase,
    _trip_time_range,
)


@pytest.fixture(autouse=True)
def _need_engine():
    """Skip the module when the web extra is absent."""
    pytest.importorskip("maplibre")


@pytest.fixture
def trajectories():
    """One trajectory in EPSG:4326 with a per-vertex timestamp array spanning 0..2."""
    return gpd.GeoDataFrame(
        {"timestamps": [[0.0, 1.0, 2.0]]},
        geometry=[LineString([(0.0, 0.0), (1.0, 1.0), (2.0, 2.0)])],
        crs=4326,
    )


class TestFrameHelpers:
    """The pure frame maths `play()` is built from."""

    def test_time_range_spans_every_row(self):
        """The range is the min/max timestamp across all of a layer's rows."""
        layers = [
            {
                "id": "j",
                "data": [{"timestamps": [0.0, 5.0]}, {"timestamps": [2.0, 9.0]}],
            }
        ]
        assert _trip_time_range(layers, "j") == (0.0, 9.0)
        assert _trip_time_range(layers, "absent") is None

    def test_phase_loops_at_the_period(self):
        """A looping layer's phase wraps every loop period; half a period is phase 0.5."""
        half = int(_TRIPS_LOOP_SECONDS / 2 * 10)
        assert _trip_phase(0, 10.0, loop=True) == 0.0
        assert _trip_phase(half, 10.0, loop=True) == pytest.approx(0.5)

    def test_phase_clamps_when_not_looping(self):
        """A non-looping layer's phase rises to 1 and holds."""
        past_end = int(_TRIPS_LOOP_SECONDS * 2 * 10)
        assert _trip_phase(past_end, 10.0, loop=False) == 1.0

    def test_camera_schedule_places_each_leg(self):
        """Each keyframe after the first is scheduled at the frame its cumulative start falls on."""
        camera = {
            "keyframes": [
                {"center": [0.0, 0.0]},
                {"center": [1.0, 1.0], "duration": 1000.0},
                {"center": [2.0, 2.0], "duration": 2000.0},
            ],
            "loop": False,
        }
        schedule = _camera_easeto_calls(camera, 10.0)
        assert schedule[0][0]["center"] == [1.0, 1.0]  # first leg at frame 0
        assert schedule[10][0]["center"] == [
            2.0,
            2.0,
        ]  # next leg after 1000ms = 10 frames


class TestPlay:
    """`play()` drives the live widget, pushing frames until it has played for `seconds`."""

    def test_without_animation_it_raises(self):
        """A map with nothing to animate refuses to play."""
        web_map = WebMap().basemap()
        with pytest.raises(ValueError, match="animation"):
            web_map.play()

    def test_it_advances_currenttime_over_frames(self, monkeypatch, trajectories):
        """Each pushed frame moves the trips layer's `currentTime` forward from the baseline."""
        monkeypatch.setattr(time, "sleep", lambda _s: None)
        web_map = WebMap().trips(trajectories, name="j")
        web_map.render()
        web_map.play(seconds=1.0, fps=5.0)
        pushed = [
            call[1][0][0]["currentTime"]
            for call in web_map._widget._message_queue
            if call[0] == "addDeckOverlay"
            and call[1][0]
            and call[1][0][0].get("id") == "j"
        ]
        assert len(pushed) >= 5
        assert pushed[-1] > pushed[0]

    def test_it_renders_the_widget_when_none_exists_yet(
        self, monkeypatch, trajectories
    ):
        """Called before the map is displayed, `play()` builds the widget itself rather than failing."""
        monkeypatch.setattr(time, "sleep", lambda _s: None)
        web_map = WebMap().trips(trajectories, name="j")
        assert web_map._widget is None
        web_map.play(seconds=0.5, fps=4.0)
        assert web_map._widget is not None

    def test_it_drives_the_bare_widget_when_render_returns_a_wrapper(
        self, monkeypatch, trajectories
    ):
        """With a basemap picker, render() returns a VBox wrapper; play() must drive the bare MapWidget."""
        monkeypatch.setattr(time, "sleep", lambda _s: None)
        web_map = (
            WebMap()
            .basemap()
            .basemap_picker(["positron", "dark"])
            .trips(trajectories, name="j")
        )
        web_map.play(
            seconds=0.5, fps=2.0
        )  # must not hit the VBox (which has no to_dict/add_deck_layers)
        assert any(
            call[0] == "addDeckOverlay" for call in web_map._widget._message_queue
        )

    def test_it_pushes_a_camera_easeto(self, monkeypatch):
        """A tour map's play eases the camera, pushing at least one easeTo call."""
        monkeypatch.setattr(time, "sleep", lambda _s: None)
        web_map = WebMap().tour(
            [
                {"center": (4.9, 52.4), "zoom": 6},
                {"center": (5.1, 52.1), "zoom": 9, "duration": 1000},
            ]
        )
        web_map.render()
        web_map.play(seconds=1.0, fps=4.0)
        assert any(call[0] == "easeTo" for call in web_map._widget._message_queue)
