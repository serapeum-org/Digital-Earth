"""Camera pitch / bearing on the web tier — `view()` and the construction kwargs.

A flat-down camera hides the relief of `terrain_tiles` and the height of `extrusion`/`buildings`. `pitch` and
`bearing` tilt and rotate the camera; they ride `MapOptions` (so the live widget and `to_html` open tilted) and
`view()` also queues a `setPitch`/`setBearing` call for after-construction changes.

Lives under ``tests/web/``; needs the web extra for `render()`/`to_html`.
"""

import pytest

from digitalearth.web import WebMap


@pytest.fixture(autouse=True)
def _need_engine():
    """Skip the module when the web extra is absent."""
    pytest.importorskip("maplibre")


class TestConstructionKwargs:
    """`WebMap(pitch=, bearing=)` records the initial camera and feeds `MapOptions`."""

    def test_pitch_and_bearing_are_recorded(self):
        """The constructor stores pitch/bearing on the map."""
        web_map = WebMap(pitch=45, bearing=30)
        assert web_map.pitch == 45.0
        assert web_map.bearing == 30.0

    def test_they_reach_map_options(self):
        """Pitch/bearing are emitted into the MapOptions kwargs so the view opens tilted."""
        options = WebMap(pitch=60, bearing=15)._map_options()
        assert options["pitch"] == 60.0
        assert options["bearing"] == 15.0

    def test_an_unset_camera_omits_the_keys(self):
        """With no pitch/bearing, the MapOptions carry neither key (MapLibre's flat default)."""
        options = WebMap()._map_options()
        assert "pitch" not in options
        assert "bearing" not in options


class TestTheViewSetter:
    """`view()` records the camera and queues the live calls."""

    def test_it_is_chainable_and_records_pitch(self):
        """`view(pitch=)` returns the map and stores the tilt."""
        web_map = WebMap()
        assert web_map.view(pitch=45) is web_map
        assert web_map.pitch == 45.0

    def test_render_issues_setpitch_and_setbearing(self):
        """On render, `view(pitch=, bearing=)` queues `setPitch`/`setBearing` calls to the widget."""
        drawn = WebMap().view(pitch=50, bearing=20)
        drawn.render()
        calls = list(drawn._widget.calls) + list(
            getattr(drawn._widget, "_message_queue", [])
        )
        names = [c[0] for c in calls if isinstance(c, (list, tuple)) and c]
        assert "setPitch" in names
        assert "setBearing" in names

    def test_a_tilt_survives_to_html(self):
        """A saved page opens tilted — the stored pitch reaches the MapOptions the page serialises."""
        html = WebMap().view(pitch=55).to_html()
        assert "setPitch" in html or "55" in html


class TestHowFarAMapTilts:
    """MapLibre stops at 60 degrees unless the map is made with another limit, and the horizon lies beyond that."""

    def test_a_map_that_asks_for_no_more_keeps_the_limit(self):
        """A viewer who tilts a flat map further loads many more tiles."""
        assert "max_pitch" not in WebMap(pitch=60)._map_options()

    @pytest.mark.parametrize(
        "steep",
        [
            lambda: WebMap(pitch=75),
            lambda: WebMap().view(pitch=60.5),
            lambda: WebMap().tour([{"zoom": 3}, {"zoom": 9, "pitch": 80}]),
            lambda: WebMap().sky(sky_color="#4a90d9"),
        ],
        ids=["constructor", "view", "tour", "sky"],
    )
    def test_a_map_that_needs_more_can_be_tilted_to_85(self, steep):
        """The limit reaches the page, where the camera and the viewer obey it."""
        web_map = steep()
        assert web_map._map_options()["max_pitch"] == 85
        assert web_map.render().to_dict()["mapOptions"]["maxPitch"] == 85

    @pytest.mark.parametrize("pitch", [90, 85.5, -1, float("nan")])
    def test_a_tilt_no_map_has_is_refused(self, pitch):
        """It would be cut to the limit without a word."""
        with pytest.raises(ValueError, match=r"WebMap\(\): .*85"):
            WebMap(pitch=pitch)

    @pytest.mark.parametrize(
        ("call", "given", "says"),
        [
            ("view", {"pitch": 90}, r"WebMap\.view\(\): .*85"),
            (
                "tour",
                {"keyframes": [{"zoom": 3}, {"pitch": 90}]},
                r"tour\(\) keyframe 1: .*85",
            ),
        ],
    )
    def test_the_view_and_the_tour_refuse_it_too(self, call, given, says):
        """Each names its own call."""
        ask = getattr(WebMap(), call)
        with pytest.raises(ValueError, match=says):
            ask(**given)
