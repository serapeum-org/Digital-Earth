"""The basemap-picker control composed with the web map (WBT-9).

The picker is an ``ipywidgets`` dropdown composed beside the map at ``render`` time (live-kernel only, like
the time slider); these tests assert the request is recorded and that the rendered composite carries a dropdown
of the offered base styles. The live ``setStyle`` switch itself is a browser action and is not exercised here.

Lives under ``tests/web/``, which the ``test-web`` pixi task runs in the ``web`` env.
"""

import pytest

from digitalearth.web import WebMap


@pytest.fixture(autouse=True)
def _need_engine():
    """Skip the module when the web extra is absent."""
    pytest.importorskip("maplibre")


def _descendants(widget):
    """Yield ``widget`` and every widget nested in its ``children`` (depth-first).

    Args:
        widget: An ``ipywidgets`` widget, possibly a container.

    Yields:
        Each widget in the tree, including the root.
    """
    yield widget
    for child in getattr(widget, "children", ()) or ():
        yield from _descendants(child)


class TestBasemapPicker:
    """`basemap_picker` records a request and renders a dropdown beside the map."""

    def test_it_records_the_requested_providers(self):
        """The chosen providers are stored as a tuple on the map."""
        drawn = WebMap().basemap().basemap_picker(["positron", "dark"])
        assert drawn._basemap_picker["providers"] == ("positron", "dark")

    def test_default_offers_three_base_styles(self):
        """With no providers the picker offers positron/dark/voyager."""
        drawn = WebMap().basemap().basemap_picker()
        assert drawn._basemap_picker["providers"] == ("positron", "dark", "voyager")

    def test_render_wraps_the_map_in_a_dropdown_of_the_providers(self):
        """The rendered composite carries one dropdown whose options are the offered styles."""
        import ipywidgets

        composite = WebMap().basemap().basemap_picker(["positron", "dark"]).render()
        dropdowns = [
            widget
            for widget in _descendants(composite)
            if isinstance(widget, ipywidgets.Dropdown)
        ]
        assert len(dropdowns) == 1
        assert list(dropdowns[0].options) == ["positron", "dark"]

    def test_without_the_picker_render_is_the_bare_widget(self):
        """A map with no picker renders no dropdown."""
        import ipywidgets

        composite = WebMap().basemap().render()
        dropdowns = [
            widget
            for widget in _descendants(composite)
            if isinstance(widget, ipywidgets.Dropdown)
        ]
        assert dropdowns == []

    def test_choosing_a_style_issues_a_live_setstyle(self):
        """Selecting a provider drives the live widget with a `setStyle` call for that base style."""
        import ipywidgets

        from digitalearth.web.core.base import _resolve_style

        drawn = WebMap().basemap().basemap_picker(["positron", "dark"])
        composite = drawn.render()
        dropdown = next(
            widget
            for widget in _descendants(composite)
            if isinstance(widget, ipywidgets.Dropdown)
        )
        dropdown.value = "dark"
        # `add_call` lands in `calls` or the pre-render `_message_queue` depending on the widget's mode; the
        # setStyle for the chosen base style must be in one of them.
        issued = list(drawn._widget.calls) + list(
            getattr(drawn._widget, "_message_queue", [])
        )
        assert ["setStyle", (_resolve_style("dark"),)] in issued
