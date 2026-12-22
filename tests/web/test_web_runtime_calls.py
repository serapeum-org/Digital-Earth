"""The page runtime answers every call the widget's own script answers.

A map is recorded as a list of calls. py-maplibregl's script replays it in a notebook and in an ordinary saved page,
and `de_maplibre.js` replays it in every other page. A few calls are not methods of a MapLibre map, so each script
needs a handler of its own for them. A call only upstream handled was therefore lost, or stopped the page, as soon as
a map was animated: markers were refused, and a popup ignored its template.

The handler table is run with `node` against stand-ins for the map and the engine, so no browser is needed. The
whole file `importorskip`s maplibre, so it SKIPs under `-e dev` and RUNs under `-e web`.
"""

import json
import pathlib
import re
import shutil
import subprocess

import pytest

maplibre = pytest.importorskip(
    "maplibre", reason="the web tier needs the web environment"
)

from digitalearth.web.output import htmldoc

#: A map and an engine that record what is done to them, loaded before the runtime itself.
STAND_INS = """
const log = [];
class Popup {
  constructor(options) { this.options = options; }
  setLngLat(at) { this.at = at; return this; }
  setHTML(html) { this.html = html; return this; }
  addTo() { log.push(["popup", this.html]); return this; }
  remove() { log.push(["popup removed"]); }
}
class Marker {
  constructor(options) { this.options = options; }
  setLngLat(at) { this.at = at; return this; }
  setPopup(popup) { this.popup = popup; return this; }
  addTo() { log.push(["marker", this.at, this.options, this.popup ? this.popup.html : null]); }
}
class MapboxOverlay {
  constructor(props) { this.props = props; log.push(["overlay", Object.keys(props).sort()]); }
  setProps(props) { Object.assign(this.props, props); log.push(["overlay set", Object.keys(props).sort()]); }
}
class ScatterplotLayer { constructor(props) { Object.assign(this, props); } }
class MapboxDraw { constructor(options) { this.options = options; } add(data) { log.push(["draw add", data]); } }
globalThis.maplibregl = { Popup, Marker };
globalThis.deck = { MapboxOverlay, ScatterplotLayer };
globalThis.MapboxDraw = MapboxDraw;
globalThis.window = globalThis;
const bound = {};
const map = {
  on(event, layer, run) { bound[event + ":" + layer] = run; },
  getCanvas() { return { style: {} }; },
  getSource(id) { return id === "s" ? { setData(data) { log.push(["data", data]); } } : undefined; },
  addControl(control, position) { log.push(["control", control.constructor.name, position ?? null]); },
};
"""


def _run(script):
    """Run `script` after the stand-ins and the runtime, and return what it prints as JSON.

    Args:
        script: JavaScript that ends by calling `done(value)`.

    Returns:
        The decoded value.
    """
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    runtime = htmldoc._asset("de_maplibre.js")
    source = f"{STAND_INS}\n{runtime}\nconst done = (v) => console.log(JSON.stringify(v));\n{script}"
    result = subprocess.run(
        [node, "-"], input=source, capture_output=True, encoding="utf-8", check=False
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def _replay(*calls, then=""):
    """Replay `calls` on the stand-in map and return the log.

    Args:
        *calls: The recorded calls, as `[name, args]`.
        then: JavaScript run afterwards, such as firing a bound event.

    Returns:
        What the calls did, in order.
    """
    return _run(f"DE.replay(map, {json.dumps(calls)});\n{then}\ndone(log);")


class TestTheHandlerTable:
    """The two scripts are compared by name, so a call upstream adds shows up here."""

    def test_every_custom_call_upstream_handles_is_handled(self):
        """Each call the widget's script answers itself has a handler in the page runtime."""
        bundle = pathlib.Path(maplibre.__file__).parent / "srcjs" / "ipywidget.js"
        text = bundle.read_text(encoding="utf-8")
        table = text[text.index("{addTooltip:function") :]
        table = table[: table.index("getMapboxDraw")]
        upstream = set(re.findall(r"[{,}]((?:add|set)[A-Z]\w+)(?::function)?\(", table))
        assert {"addPopup", "addMarker", "addMapboxDraw"} <= upstream, upstream
        assert upstream - set(_run("done(Object.keys(DE.calls));")) == set()


class TestTemplates:
    """The part of mustache the runtime fills in, against the names a column can have."""

    @pytest.mark.parametrize(
        "name", ["km/h", "flow rate", "a#b", "größe", "de:click:0"]
    )
    def test_a_value_is_found_by_its_name(self, name):
        """A unit in the name is common, and showed the tag instead of the value."""
        view = json.dumps({name: "5 < 6"})
        script = f"done(DE.renderTemplate({json.dumps(f'{{{{ {name} }}}}')}, {view}));"
        assert _run(script) == "5 &lt; 6"

    def test_a_section_around_such_a_name_is_kept_or_dropped(self):
        """A link without an address leaves nothing behind."""
        template = json.dumps("{{#km/h}}<a>{{ km/h }}</a>{{/km/h}}")
        script = f"done([{{ 'km/h': 5 }}, {{}}].map((view) => DE.renderTemplate({template}, view)));"
        assert _run(script) == ["<a>5</a>", ""]


class TestPopups:
    """A binding shows its template, filled in and escaped."""

    FEATURE = {"properties": {"a": 1, "b": "<i>x</i>", "secret": 3}}

    @pytest.mark.parametrize(
        ("name", "event"), [("addPopup", "click"), ("addTooltip", "mousemove")]
    )
    def test_only_the_named_fields_are_shown(self, name, event):
        """The template decides what is shown, so an unnamed column stays out of it."""
        fire = f"bound['{event}:wells']({{lngLat: [0, 0], features: [{json.dumps(self.FEATURE)}]}});"
        log = _replay([name, ["wells", None, "{{ a }} and {{ b }}"]], then=fire)
        assert log == [["popup", "1 and &lt;i&gt;x&lt;/i&gt;"]], log

    @pytest.mark.parametrize(
        ("template", "view", "shown"),
        [
            ("{{a}}|{{ a }}", {"a": 0}, "0|0"),
            ("[{{ gone }}]", {}, "[]"),
            ("[{{ a }}]", {"a": None}, "[]"),
            ("{{ a.b }}", {"a.b": "flat"}, "flat"),
            ("{{ a.b }}", {"a": {"b": "nested"}}, "nested"),
            ('<a href="{{ u }}">', {"u": "\"x'"}, '<a href="&quot;x&#39;">'),
            ("{{#u}}<i>{{ u }}</i>{{/u}}", {"u": "x"}, "<i>x</i>"),
            ("[{{#u}}<i>{{ u }}</i>{{/u}}]", {"u": ""}, "[]"),
            (
                "[{{#p.de:hover:0}}{{ p.de:hover:0 }}{{/p.de:hover:0}}]",
                {"p": {"de:hover:0": "y"}},
                "[y]",
            ),
        ],
    )
    def test_the_template_renderer(self, template, view, shown):
        """Missing and null values are blank, a section needs one, and a quote cannot end an attribute."""
        call = f"done(DE.renderTemplate({json.dumps(template)}, {json.dumps(view)}));"
        assert _run(call) == shown


class TestTheOtherCalls:
    """Each remaining custom call does what the widget's script does with it."""

    def test_a_marker_is_placed_with_its_popup(self):
        """Markers were refused, so an animated map with one could not be opened."""
        marker = {
            "lngLat": [4.9, 52.4],
            "options": {"draggable": True},
            "popup": {"text": "Amsterdam", "options": {}},
        }
        log = _replay(["addMarker", [marker]])
        assert log == [["marker", [4.9, 52.4], {"draggable": True}, "Amsterdam"]], log

    def test_a_marker_needs_no_popup(self):
        """The popup is optional."""
        assert _replay(["addMarker", [{"lngLat": [0, 0]}]])[0][3] is None

    def test_source_data_is_replaced(self):
        """It is a method of the source, not of the map; an unknown source is ignored."""
        log = _replay(["setSourceData", ["s", {"n": 1}]], ["setSourceData", ["x", {}]])
        assert log == [["data", {"n": 1}]], log

    def test_a_deck_overlay_takes_a_tooltip_per_layer(self):
        """The template is chosen by layer id and filled from the picked row."""
        layer = {"@@type": "ScatterplotLayer", "id": "wells", "data": []}
        then = """
        const tip = map._deOverlay.props.getTooltip;
        log.length = 0;
        log.push(tip({layer: {id: "wells"}, object: {n: "<b>"}}).html);
        log.push(tip({layer: {id: "other"}, object: {n: 1}}));
        log.push(tip({layer: {id: "wells"}, object: null}));
        """
        log = _replay(
            ["addDeckOverlay", [[layer], {"wells": "Name: {{ n }}"}]], then=then
        )
        assert log == ["Name: &lt;b&gt;", None, None], log

    def test_a_draw_control_keeps_its_corner_and_shapes(self):
        """Both arguments after the options used to be dropped."""
        log = _replay(["addMapboxDraw", [{}, "top-left", {"type": "Point"}]])
        assert log == [
            ["control", "MapboxDraw", "top-left"],
            ["draw add", {"type": "Point"}],
        ]

    def test_an_unknown_call_is_refused_by_name(self):
        """A call neither the table nor the map answers stops the page and says which it was."""
        script = (
            "try { DE.replay(map, [['nope', []]]); } catch (e) { done(e.message); }"
        )
        assert "nope" in _run(script)
