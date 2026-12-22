"""The notebook widget: our script, py-maplibregl's recorder.

What the script does in a browser is checked by `test_web_export_smoke.py`, which stands in for a notebook. Here are the
parts Python can see: how the module is put together, what it would load, and that the recorder still works as it did.

The whole file ``importorskip``s maplibre, so it SKIPs under ``-e dev`` and RUNs under ``-e web``.
"""

import json
import shutil
import subprocess

import pytest

pytest.importorskip("maplibre", reason="the web tier needs the web environment")

from digitalearth.web import WebMap  # noqa: E402
from digitalearth.web.client.widget import map_widget_class, widget_module  # noqa: E402
from digitalearth.web.output import htmldoc  # noqa: E402


def _node(script, *flags):
    """Run ``script`` with node and return what it prints as JSON."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    result = subprocess.run(
        [node, *flags, "-"],
        input=script,
        capture_output=True,
        encoding="utf-8",
        check=False,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    return json.loads(result.stdout)


class TestTheClass:
    """Everything written against py-maplibregl's widget still holds."""

    def test_a_map_is_drawn_on_it(self):
        """And it is still a `MapWidget`, for code that asks."""
        from maplibre.ipywidget import MapWidget

        widget = WebMap().render()
        assert isinstance(widget, map_widget_class())
        assert isinstance(widget, MapWidget)

    def test_the_browser_is_given_our_script(self):
        """The notebook runs what the class carries."""
        assert WebMap().render()._esm == widget_module()
        assert ".de-live-map" in WebMap().render()._css

    def test_calls_are_held_until_the_browser_is_ready(self):
        """Then sent as one message, and as they are made from then on."""
        sent = []
        widget = WebMap().render()
        widget.send = sent.append
        widget.add_call("setZoom", 3)
        widget._rendered = True
        widget.add_call("setZoom", 4)
        assert [message["calls"] for message in sent] == [
            [["setZoom", (3,)]],
            [["setZoom", (4,)]],
        ]


class TestTheModule:
    """The text the notebook imports."""

    def test_it_is_a_module_with_a_render(self):
        """`node` parses the whole of it, and finds the entry point anywidget calls."""
        script = f"{widget_module()}\n;console.log(JSON.stringify(typeof render));"
        # A browser has these; the engine only reads them while it is being defined.
        page = "globalThis.window = globalThis; globalThis.self = globalThis; globalThis.document = undefined;\n"
        assert _node(page + script, "--input-type=module") == "function"

    def test_the_addresses_are_the_saved_pages(self):
        """One version of each library, wherever the map is drawn."""
        module = widget_module()
        for address in (
            htmldoc._DECK_JS,
            htmldoc._DRAW_JS,
            htmldoc._PMTILES_JS,
            htmldoc._H3_JS,
        ):
            assert address in module

    @pytest.mark.parametrize(
        ("calls", "options", "names"),
        [
            ([["addLayer", [{}]]], {"style": "https://a.example/style.json"}, []),
            ([["addDeckOverlay", [[]]]], {}, ["h3", "deck", "deckJson"]),
            ([["addMapboxDraw", [{}]]], {}, ["draw"]),
            (
                [["addSource", ["s", {"type": "vector", "url": "pmtiles://a"}]]],
                {},
                ["pmtiles"],
            ),
            ([["addSource", ["s", {"type": "geojson", "data": {}}]]], {}, []),
            ([], {"style": {"sources": {"s": {"url": "pmtiles://a"}}}}, ["pmtiles"]),
            (None, None, []),
        ],
    )
    def test_a_library_is_loaded_when_a_call_needs_it(self, calls, options, names):
        """An ordinary map fetches nothing but its basemap."""
        source = htmldoc._asset("de_widget.js").replace(
            "export default { render };", ""
        )
        script = f"{source}\nconsole.log(JSON.stringify(librariesFor({json.dumps(calls)}, {json.dumps(options)})));"
        assert _node(script) == names
