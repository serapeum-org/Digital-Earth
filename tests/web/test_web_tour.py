"""Scripted camera tours on the web tier — `tour()`.

`tour()` records a sequence of camera keyframes (center / zoom / pitch / bearing, each with a duration) that a
saved page or the live widget plays as a guided fly-through. These tests cover the recording, the initial-camera
queue (the map opens at the first keyframe) and the validation; the playback clock is exercised by the
export/driver tests.

Lives under ``tests/web/``; needs the web extra for `render()`.
"""

import pytest

from digitalearth.web import WebMap


@pytest.fixture(autouse=True)
def _need_engine():
    """Skip the module when the web extra is absent."""
    pytest.importorskip("maplibre")


#: Two keyframes: a wide north-up view, then a tilted zoom-in.
KEYFRAMES = [
    {"center": (4.9, 52.4), "zoom": 6, "pitch": 0, "duration": 2000},
    {"center": (5.1, 52.1), "zoom": 9, "pitch": 45, "bearing": 20, "duration": 3000},
]


class TestTour:
    """`tour()` records the keyframes and opens the map at the first one."""

    def test_it_is_chainable_and_records_keyframes(self):
        """`tour()` returns the map and stores the normalised keyframes."""
        web_map = WebMap()
        assert web_map.tour(KEYFRAMES) is web_map
        recorded = web_map._camera_tour["keyframes"]
        assert recorded[0]["center"] == [4.9, 52.4]
        assert recorded[0]["zoom"] == 6.0
        assert recorded[1]["pitch"] == 45.0
        assert recorded[1]["bearing"] == 20.0
        assert web_map._camera_tour["loop"] is False

    def test_loop_is_recorded(self):
        """`loop=True` is carried on the recorded tour."""
        assert WebMap().tour(KEYFRAMES, loop=True)._camera_tour["loop"] is True

    def test_render_opens_at_the_first_keyframe(self):
        """On render the tour queues a `jumpTo` to the first keyframe's camera."""
        web_map = WebMap().tour(KEYFRAMES)
        web_map.render()
        calls = list(web_map._widget.calls) + list(
            getattr(web_map._widget, "_message_queue", [])
        )
        jumps = [
            c for c in calls if isinstance(c, (list, tuple)) and c and c[0] == "jumpTo"
        ]
        assert jumps, "tour did not queue an initial jumpTo"
        camera = jumps[0][1][0]
        assert camera["center"] == [4.9, 52.4]
        assert camera["zoom"] == 6.0

    def test_empty_keyframes_raise(self):
        """A tour with no keyframes raises a clear ValueError."""
        web_map = WebMap()
        with pytest.raises(ValueError, match="keyframe"):
            web_map.tour([])

    def test_a_keyframe_with_no_camera_fields_raises(self):
        """A keyframe that sets no camera field (only a duration) raises ValueError."""
        web_map = WebMap()
        with pytest.raises(ValueError, match="camera"):
            web_map.tour([{"duration": 1000}])

    def test_a_non_mapping_keyframe_raises(self):
        """A keyframe that is not a mapping of camera fields raises ValueError."""
        web_map = WebMap()
        with pytest.raises(ValueError, match="mapping"):
            web_map.tour([(4.9, 52.4)])

    def test_a_center_that_is_not_a_pair_raises(self):
        """A keyframe `center` that is not a [lon, lat] pair raises ValueError."""
        web_map = WebMap()
        with pytest.raises(ValueError, match="lon, lat"):
            web_map.tour([{"center": (1.0, 2.0, 3.0)}])
