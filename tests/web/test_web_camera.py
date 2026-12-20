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
