"""3-D scene lighting and sky on the web tier — set_light (WBT-2) and sky (WBT-3).

Both are queued scene calls (like `projection`): calling them records a closure that, when the widget is built
by `render` / `to_html`, invokes MapLibre's `setLight` / `setSky`. These tests render the map and assert the
matching call — with its payload — reached the widget's call queue.

Lives under ``tests/web/``, which the ``test-web`` pixi task runs in the ``web`` env.
"""

import pytest

from digitalearth.web import WebMap


@pytest.fixture(autouse=True)
def _need_engine():
    """Skip the module when the web extra is absent."""
    pytest.importorskip("maplibre")


def _calls(widget):
    """Return every ``[method, args]`` the widget recorded, from both queues.

    Args:
        widget: The built MapLibre ``MapWidget``.

    Returns:
        A list of ``[method_name, args]`` calls (`add_call` lands in `calls` or the pre-render queue).
    """
    return list(widget.calls) + list(getattr(widget, "_message_queue", []))


def _payload(widget, method):
    """Return the single-argument payload of the named call, or ``None`` if it was not issued.

    Args:
        widget: The built MapLibre ``MapWidget``.
        method: The map method name, e.g. ``"setLight"``.

    Returns:
        The first positional argument the call carried, or ``None``.
    """
    for call in _calls(widget):
        if isinstance(call, (list, tuple)) and call and call[0] == method:
            args = call[1]
            return args[0] if args else {}
    return None


class TestSetLight:
    """`set_light` queues a `setLight` with the chosen illumination."""

    def test_it_is_chainable(self):
        """The builder returns the map so it chains onto the geometry it lights."""
        web_map = WebMap()
        assert web_map.set_light(intensity=0.8) is web_map

    def test_render_issues_setlight_with_the_intensity(self):
        """Rendering runs the queued closure, which sends the light to the widget."""
        drawn = WebMap().basemap().set_light(intensity=0.8)
        drawn.render()
        payload = _payload(drawn._widget, "setLight")
        assert payload is not None
        assert payload["intensity"] == 0.8

    def test_a_given_position_reaches_the_light(self):
        """An explicit ``position`` is forwarded to the light (the non-default branch)."""
        drawn = WebMap().basemap().set_light(position=[1.2, 200, 40])
        drawn.render()
        payload = _payload(drawn._widget, "setLight")
        assert payload is not None
        assert payload["position"] == [1.2, 200, 40]

    def test_an_out_of_range_intensity_is_refused_at_the_call(self):
        """MapLibre bounds intensity to [0, 1]; a bad value is refused when `set_light` builds the Light."""
        from pydantic import ValidationError

        web_map = WebMap()
        with pytest.raises(ValidationError):
            web_map.set_light(intensity=5.0)


class TestSky:
    """`sky` queues a `setSky` sending only the arguments passed."""

    def test_it_is_chainable(self):
        """The builder returns the map so it chains onto a globe/terrain scene."""
        web_map = WebMap()
        assert web_map.sky(sky_color="#88c6fc") is web_map

    def test_render_issues_setsky_with_only_the_given_keys(self):
        """Rendering sends the sky; unset fields are omitted (MapLibre keeps its defaults)."""
        drawn = WebMap().basemap().projection("globe").sky(sky_color="#111111")
        drawn.render()
        payload = _payload(drawn._widget, "setSky")
        assert payload is not None
        assert payload.get("sky-color") == "#111111"
        assert "fog-color" not in payload

    def test_a_zero_blend_is_kept_not_dropped(self):
        """A falsy-but-valid blend of ``0.0`` is sent, not filtered out as if unset."""
        drawn = WebMap().basemap().sky(sky_horizon_blend=0.0)
        drawn.render()
        payload = _payload(drawn._widget, "setSky")
        assert payload is not None
        assert payload["sky-horizon-blend"] == 0.0
