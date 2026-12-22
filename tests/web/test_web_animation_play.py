"""Live-widget animation — `play()` and its frame helpers.

The saved page animates itself; the live widget has no clock we can drive, so `play()` pushes frames to it from
Python — advancing each trips layer's `currentTime` and easing the camera through the tour's keyframes. These
tests pin the pure frame maths and that `play()` pushes the expected calls to the widget (with `time.sleep`
patched out so the loop runs instantly).

Lives under ``tests/web/``; needs the web extra.
"""

import time

import pytest

from digitalearth.web import WebMap
from digitalearth.web.output.export import (
    _TRIPS_LOOP_SECONDS,
    _advance_trips_frame,
    _camera_easeto_calls,
    _trip_phase,
    _trip_time_range,
)


@pytest.fixture(autouse=True)
def _need_engine():
    """Skip the module when the web extra is absent."""
    pytest.importorskip("maplibre")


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
        schedule = _camera_easeto_calls(camera, 10.0, 100)
        assert schedule[0][0]["center"] == [1.0, 1.0]  # first leg at frame 0
        assert schedule[10][0]["center"] == [
            2.0,
            2.0,
        ]  # next leg after 1000ms = 10 frames
        assert sorted(schedule) == [0, 10]  # not looping, so it stops there

    def test_camera_schedule_repeats_a_looping_tour(self):
        """A looping tour returns through keyframe 0 and starts over, as the saved page does.

        Test scenario:
            Legs of 1 s (to zoom 2) and 0.5 s (back to zoom 1) at 10 fps fill 35 frames.
        """
        keyframes = [
            {"zoom": 1.0, "duration": 500.0},
            {"zoom": 2.0, "duration": 1000.0},
        ]
        schedule = _camera_easeto_calls(
            {"keyframes": keyframes, "loop": True}, 10.0, 35
        )
        zooms = {frame: legs[0]["zoom"] for frame, legs in schedule.items()}
        assert zooms == {0: 2.0, 10: 1.0, 15: 2.0, 25: 1.0, 30: 2.0}

    def test_camera_schedule_ends_for_a_looping_tour_of_no_length(self):
        """Keyframes that all take no time play once, rather than repeating forever on one frame."""
        keyframes = [{"zoom": 1.0, "duration": 0.0}, {"zoom": 2.0, "duration": 0.0}]
        schedule = _camera_easeto_calls(
            {"keyframes": keyframes, "loop": True}, 10.0, 35
        )
        assert [leg["zoom"] for leg in schedule[0]] == [2.0, 1.0]

    def test_advance_moves_only_the_trips_layer(self):
        """Another deck layer in the same overlay is left untouched while the trips layer advances."""
        layers = [{"id": "dots"}, {"id": "j", "currentTime": 0.0}]
        trips = [{"layerId": "j", "duration": None, "loop": True}]
        _advance_trips_frame(layers, trips, {"j": (10.0, 30.0)}, 50, 10.0)
        assert layers == [{"id": "dots"}, {"id": "j", "currentTime": 20.0}]

    def test_advance_skips_a_layer_without_timestamps(self):
        """A trips layer with no known time span keeps its baseline, and the next one still advances."""
        layers = [{"id": "empty", "currentTime": 0.0}, {"id": "j", "currentTime": 0.0}]
        trips = [
            {"layerId": "empty", "duration": None, "loop": True},
            {"layerId": "j", "duration": None, "loop": True},
        ]
        ranges = {"empty": None, "j": (10.0, 30.0)}
        _advance_trips_frame(layers, trips, ranges, 50, 10.0)
        assert [layer["currentTime"] for layer in layers] == [0.0, 20.0]

    def test_advance_sweeps_a_unit_span_when_all_times_are_equal(self):
        """Identical timestamps give a zero-length span, which falls back to one time unit."""
        layers = [{"id": "j", "currentTime": 0.0}]
        trips = [{"layerId": "j", "duration": None, "loop": True}]
        _advance_trips_frame(layers, trips, {"j": (7.0, 7.0)}, 50, 10.0)
        assert layers[0]["currentTime"] == pytest.approx(7.5)


class TestPlay:
    """`play()` drives the live widget, pushing frames until it has played for `seconds`."""

    def test_without_animation_it_raises(self):
        """A map with nothing to animate refuses to play."""
        web_map = WebMap().basemap()
        with pytest.raises(ValueError, match="animation"):
            web_map.play()

    def test_it_advances_currenttime_over_frames(self, monkeypatch, trajectories):
        """Each frame updates the one overlay render() added, one step further along the time span.

        Test scenario:
            Upstream's `addDeckOverlay` adds another overlay per call, so frames must go through
            `setDeckLayers`; five frames at 5 fps over a ten-second loop of a 0-6 span step by 0.12.
        """
        monkeypatch.setattr(time, "sleep", lambda _s: None)
        web_map = WebMap().trips(trajectories, name="j")
        web_map.render()
        web_map.play(seconds=1.0, fps=5.0)
        queue = web_map._widget._message_queue
        assert [call[0] for call in queue].count("addDeckOverlay") == 1
        pushed = [
            call[1][0][0]["currentTime"] for call in queue if call[0] == "setDeckLayers"
        ]
        assert pushed == pytest.approx([0.0, 0.12, 0.24, 0.36, 0.48])

    def test_it_animates_a_map_already_on_screen(self, monkeypatch, trajectories):
        """A displayed map gets every trips frame and every leg of the looping tour.

        Test scenario:
            Once its page loads, the upstream widget empties its queue and sends each call straight to the
            browser, so nothing `play()` needs can be read back from that queue.
        """
        monkeypatch.setattr(time, "sleep", lambda _s: None)
        keyframes = [{"zoom": 3}, {"zoom": 4, "duration": 100}]
        web_map = WebMap().trips(trajectories, name="j").tour(keyframes, loop=True)
        web_map.render()
        widget = web_map._widget
        widget._rendered = True
        sent = []
        monkeypatch.setattr(widget, "send", lambda msg: sent.extend(msg["calls"]))
        web_map.play(seconds=5.0, fps=10.0)
        names = [name for name, _ in sent]
        assert (names.count("setDeckLayers"), names.count("easeTo")) == (50, 6)
        assert "addDeckOverlay" not in names

    def test_the_fastest_trips_layer_sets_the_pace(self, monkeypatch, trajectories):
        """Layers share one overlay, so the highest rate drives them all, and each frame waits its share."""
        waits = []
        monkeypatch.setattr(time, "sleep", waits.append)
        web_map = WebMap().trips(trajectories, fps=4).trips(trajectories, fps=8)
        web_map.trips(trajectories).play(seconds=1.0)
        assert waits == [1.0 / 8.0] * 8

    @pytest.mark.parametrize(
        "recorded, asked, frames",
        [(None, None, 12), (4.0, None, 4), (4.0, 6.0, 6)],
        ids=["tier-default", "from-trips", "play-wins"],
    )
    def test_the_frame_rate_falls_back_to_the_trips_layer(
        self, monkeypatch, trajectories, recorded, asked, frames
    ):
        """`play(fps=)` wins, then the rate given to `trips()`, then the tier's default of 12.

        Args:
            recorded: The `fps` given to `trips()`.
            asked: The `fps` given to `play()`.
            frames: The frames one second of playback must push.
        """
        monkeypatch.setattr(time, "sleep", lambda _s: None)
        web_map = WebMap().trips(trajectories, name="j", fps=recorded)
        web_map.play(seconds=1.0, fps=asked)
        queue = web_map._widget._message_queue
        assert [call[0] for call in queue].count("setDeckLayers") == frames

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
        )  # must not hit the VBox (which has no to_dict/set_deck_layers)
        assert any(
            call[0] == "setDeckLayers" for call in web_map._widget._message_queue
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
