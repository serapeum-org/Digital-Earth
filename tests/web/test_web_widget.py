"""The notebook widget: our script, py-maplibregl's recorder.

What the script does in a browser is checked by `test_web_export_smoke.py`, which stands in for a notebook. Here are the
parts Python can see: how the module is put together, what it would load, and that the recorder still works as it did.

The whole file `importorskip`s maplibre, so it SKIPs under `-e dev` and RUNs under `-e web`.
"""

import json
import shutil
import subprocess

import pytest

pytest.importorskip("maplibre", reason="the web tier needs the web environment")

from digitalearth.web import WebMap
from digitalearth.web.client.widget import map_widget_class, widget_module
from digitalearth.web.output import htmldoc


def _node(script, *flags):
    """Run `script` with node and return what it prints as JSON."""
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
            (
                [["addSource", ["s", {"type": "raster", "url": "cog://a.tif"}]]],
                {},
                ["cog"],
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

    def test_a_selection_is_reported_under_the_name_python_reads(self):
        """The two halves share nothing but that name and its two keys."""
        source = htmldoc._asset("de_widget.js").replace(
            "export default { render };", ""
        )
        script = f"""{source}
        const heard = {{}}, held = {{}};
        const map = {{ on: (event, run) => (heard[event] = run), once: () => {{}} }};
        reportTo({{ set: (name, value) => (held[name] = value), save_changes: () => {{}} }}, map);
        heard["de.select"]({{ type: "de.select", selected: {{ wells: [2] }}, bounds: null }});
        console.log(JSON.stringify(held));"""
        reported = _node(script)
        assert reported == {"selected": {"selected": {"wells": [2]}, "bounds": None}}
        web_map = WebMap()
        assert web_map.render().has_trait(*reported)

    def test_the_reader_of_raster_files_is_registered_once(self):
        """MapLibre asks it for every `cog://` address, on however many maps."""
        source = htmldoc._asset("de_libraries.js")
        script = f"""globalThis.DE = {{}};
        const said = [];
        const LIBRARIES = {{ cog: {{ script: "cog.js" }} }};
        globalThis.maplibregl = {{ addProtocol: (name, read) => said.push([name, read]) }};
        DE.cogProtocol = "reads it";
        globalThis.document = {{
          createElement: () => ({{}}),
          head: {{ appendChild: (script) => {{ said.push(script.src); script.onload(); }} }},
        }};
        {source}
        Promise.all([loadLibraries(["cog"]), loadLibraries(["cog"])]).then(() => console.log(JSON.stringify(said)));"""
        assert _node(script) == ["cog.js", ["cog", "reads it"]]

    @pytest.mark.parametrize("theirs", [None, "theirs"])
    def test_deck_gl_leaves_the_names_of_a_page_alone(self, theirs):
        """Each script sees what the one before it left, and the page sees nothing of it (#928)."""
        script = f"""globalThis.DE = {{}};
        const said = [], theirs = {json.dumps(theirs)};
        if (theirs) globalThis.deck = globalThis.loaders = theirs;
        const LIBRARIES = {{ deck: {{ script: "deck.js" }}, deckJson: {{ script: "json.js" }} }};
        globalThis.fetch = async (address) => ({{ ok: true, text: async () => address }});
        globalThis.document = {{
          createElement: () => ({{}}),
          head: {{ appendChild: (script) => {{
            said.push([script.textContent.split("\\n")[0], globalThis.deck ?? null, globalThis.loaders ?? null]);
            globalThis.deck = (globalThis.deck || "") + "ours";
          }} }},
        }};
        {htmldoc._asset("de_libraries.js")}
        loadLibraries(["deck", "deckJson"]).then(() => console.log(JSON.stringify(
          {{ said, kept: DE.deckNames.deck, page: globalThis.deck ?? null, named: "deck" in globalThis }})));"""
        assert _node(script) == {
            "said": [["deck.js", None, None], ["json.js", "ours", None]],
            "kept": "oursours",
            "page": theirs,
            "named": theirs is not None,
        }

    @pytest.mark.parametrize(
        "answer", ["Promise.reject(new Error())", "({ ok: false })"]
    )
    def test_deck_gl_is_loaded_where_it_cannot_be_fetched(self, answer):
        """A page may allow a script from an address and not reading it."""
        script = f"""globalThis.DE = {{}};
        const said = [];
        const LIBRARIES = {{ deck: {{ script: "deck.js" }} }};
        globalThis.fetch = async () => {answer};
        globalThis.document = {{
          createElement: () => ({{}}),
          head: {{ appendChild: (script) => {{ said.push(script.src); script.onload(); }} }},
        }};
        {htmldoc._asset("de_libraries.js")}
        loadLibraries(["deck"]).then(() => console.log(JSON.stringify([said, DE.deckNames ?? null])));"""
        assert _node(script) == [["deck.js"], None]

    def test_a_page_keeps_the_engine_it_has(self):
        """Two copies of it would not recognise each other's objects. Its style is still asked for."""
        script = f"""globalThis.DE = {{}};
        const said = [];
        const LIBRARIES = {{ maplibre: {{ script: "engine.js", style: "engine.css" }} }};
        globalThis.document = {{
          createElement: () => ({{}}),
          head: {{ appendChild: (each) => {{ said.push(each.src || each.href); each.onload?.(); }} }},
        }};
        {htmldoc._asset("de_libraries.js")}
        loadLibraries(["maplibre"]).then(() => {{
          DE.libraries = {{}};
          globalThis.maplibregl = {{}};
          return loadLibraries(["maplibre"]);
        }}).then(() => console.log(JSON.stringify(said)));"""
        assert _node(script) == ["engine.css", "engine.js", "engine.css"]
