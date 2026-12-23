"""The layer panel: when it is drawn, what it is given, and what it does to the map.

The script is run with `node` against a stand-in map; `test_web_export_smoke.py` uses it on a real one. The whole file
`importorskip`s maplibre, so it SKIPs under `-e dev` and RUNs under `-e web`.
"""

import json
import shutil
import subprocess

import pytest

pytest.importorskip("maplibre", reason="the web tier needs the web environment")

import geopandas as gpd
from shapely.geometry import LineString, Point

from digitalearth.web import WebMap
from digitalearth.web.client.page import OWN_CALLS
from digitalearth.web.output import htmldoc

STAND_IN = """
const log = [];
globalThis.window = globalThis;
class Element {
  constructor(tag) { this.tag = tag; this.children = []; this.heard = {}; }
  appendChild(child) { this.children.push(child); return child; }
  addEventListener(event, run) { this.heard[event] = run; }
  find(type) { return this.children.flatMap((c) => (c.type === type ? [c] : c.find ? c.find(type) : [])); }
}
globalThis.document = { createElement: (tag) => new Element(tag), createTextNode: (text) => ({ text }) };
const types = { wells: "circle", "wells-highlight": "circle", names: "symbol", heat: "heatmap", relief: "hillshade" };
const paint = { "circle-opacity": 0.8, "text-opacity": ["get", "o"], "heatmap-opacity": ["step", ["zoom"], 1, 9, 0] };
const map = {
  _deckSpecs: [{ id: "arcs", opacity: 0.5 }, { id: "bins" }],
  getLayer: (id) => types[id] && { type: types[id] },
  getPaintProperty: (id, name) => paint[name],
  setPaintProperty: (id, name, value) => log.push([id, name, value]),
  setLayoutProperty: (id, name, value) => log.push([id, value]),
  addControl(control) { this.panel = control.onAdd(this); },
};
const boxes = () => map.panel.find("checkbox");
const flip = (box) => { box.checked = !box.checked; box.heard.change(); };
"""


@pytest.fixture
def wells():
    """Return two points."""
    return gpd.GeoDataFrame(
        {"v": [1, 2]}, geometry=[Point(5, 52), Point(6, 52)], crs=4326
    )


def _panel(web_map):
    """Return the arguments of the panel the page is given, or `None`."""
    calls = dict(web_map.render().to_dict()["calls"])
    return calls.get("addLayerPanel")


def _run(rows, script):
    """Draw a panel of `rows` on the stand-in, run `script`, and return what was done to the map."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    options = {"rows": rows, "opacity": True, "theme": "default"}
    scripts = [htmldoc._asset(name) for name in htmldoc.RUNTIME_SCRIPTS]
    redraw = "DE.calls.setDeckLayers = (map, specs) => log.push(['deck', JSON.parse(JSON.stringify(specs))]);"
    draw = f"DE.calls.addLayerPanel(map, 'top-right', {json.dumps(options)});"
    parts = [STAND_IN, *scripts, redraw, draw, script]
    code = "\n".join([*parts, "console.log(JSON.stringify(log));"])
    result = subprocess.run(
        [node, "-"], input=code, capture_output=True, encoding="utf-8", check=False
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def _row(layer, *more, group=None, visible=True):
    """Return a row for a layer and what is drawn with it."""
    return {
        "label": layer,
        "layers": [layer, *more],
        "group": group,
        "visible": visible,
    }


class TestWhenItIsDrawn:
    """The page's usual switcher does for a map that asks for nothing more."""

    def test_a_plain_switcher_is_what_it_was(self, wells):
        """And its page is drawn by the script it was drawn by."""
        m = WebMap().points(wells, name="wells").layer_control()
        assert _panel(m) is None
        assert "LayerSwitcherControl" in m.to_html()

    def test_a_layer_drawn_as_several_gets_the_panel(self, wells):
        """The usual one leaves the arrowheads on the map."""
        road = gpd.GeoDataFrame(geometry=[LineString([(0, 0), (1, 1)])], crs=4326)
        m = WebMap().lines(road, arrows=True, name="road").layer_control()
        assert _panel(m)[1]["rows"][0]["layers"] == ["road", "road-arrows"]

    @pytest.mark.parametrize("ask", ["highlight", "selectable"])
    def test_an_outlined_layer_gets_it_too(self, wells, ask):
        """Its outlines are drawn in the page."""
        m = WebMap().points(wells, name="wells")
        getattr(m, ask)("wells")
        assert _panel(m.layer_control(position="top-left"))[0] == "top-left"

    def test_the_ground_is_a_row_when_it_is_asked_for(self, wells):
        """Beside the data's rows, with a slider for each."""
        m = WebMap().basemap("CartoLight").points(wells, name="wells")
        _, asked = _panel(
            m.layer_control(controls=["visibility", "basemap", "opacity"])
        )
        assert [row["layers"][0] for row in asked["rows"]] == m.layer_ids
        assert asked["opacity"] is True
        _, data = _panel(m.layer_control(controls=["visibility", "opacity"]))
        assert [row["layers"][0] for row in data["rows"]] == ["wells"]

    def test_rows_say_the_group_and_what_is_hidden(self, wells):
        """A removed layer has no row, and the panel is one of our own calls."""
        m = WebMap()
        for name in ("a", "b", "gone"):
            m.points(wells, name=name)
        m.set_visible("b", False).group("Pair", ["a", "b"]).layer_control()
        m.remove_layer("gone")
        _, options = _panel(m)
        assert [(r["label"], r["group"], r["visible"]) for r in options["rows"]] == [
            ("a", "Pair", True),
            ("b", "Pair", False),
        ]
        assert options["opacity"] is False
        assert "addLayerPanel" in OWN_CALLS


class TestGroup:
    """`group()`."""

    def test_a_layer_is_in_one_group_and_can_leave_it(self, wells):
        """The figure keeps it."""
        m = WebMap().points(wells, name="a").points(wells, name="b")
        m.group("One", ["a", "b"]).group("Two", "b").group(None, ["a"])
        assert [layer.group for layer in m.figure_spec.layers] == [None, "Two"]

    def test_a_wrong_id_regroups_nothing(self, wells):
        """And a group needs a name."""
        m = WebMap().points(wells, name="a")
        with pytest.raises(KeyError, match="nothing"):
            m.group("One", ["a", "nothing"])
        with pytest.raises(ValueError, match="needs a name"):
            m.group("  ", ["a"])
        assert m.get_layer("a").group is None


class TestTheScript:
    """`de_layers.js` itself."""

    def test_a_row_switches_all_its_layers_and_their_outlines(self):
        """Including the ones deck.gl draws."""
        logged = _run([_row("wells", "names"), _row("arcs")], "boxes().forEach(flip);")
        assert logged[:3] == [
            ["wells", "none"],
            ["wells-highlight", "none"],
            ["names", "none"],
        ]
        assert logged[3][1][0] == {"id": "arcs", "opacity": 0.5, "visible": False}

    def test_a_group_remembers_what_was_on_in_it(self):
        """Switching it off and on again does not show the member that was off."""
        rows = [_row("wells", group="G"), _row("names", group="G", visible=False)]
        logged = _run(
            rows,
            "flip(boxes()[0]); log.push(boxes().map((b) => !!b.disabled)); flip(boxes()[0]);",
        )
        assert [False, True, True] in logged
        assert logged[-3:] == [
            ["wells", "visible"],
            ["wells-highlight", "visible"],
            ["names", "none"],
        ]

    def test_a_layer_the_page_could_not_draw_is_passed_over(self):
        """Its row stays, and switching or dimming it leaves the others working."""
        logged = _run(
            [_row("gone", "names", group="G")],
            """delete map._deckSpecs; // as on a map deck.gl draws nothing on
            flip(boxes()[1]);
            const [slider] = map.panel.find("range");
            slider.value = 50; slider.heard.input();""",
        )
        assert logged[0] == ["names", "none"]
        assert {layer for layer, *_ in logged} == {"names"}
        assert ["names", "icon-opacity", 0.5] in logged, "never set means fully drawn"

    def test_a_panel_without_sliders_has_none(self):
        """They are asked for by name."""
        options = json.dumps(
            {"rows": [_row("wells")], "opacity": False, "theme": "simple"}
        )
        logged = _run(
            [],
            f"""DE.calls.addLayerPanel(map, "top-left", {options});
            log.push([map.panel.find("range").length, map.panel.className]);""",
        )
        ((sliders, classes),) = logged
        assert sliders == 0
        assert classes.endswith("de-theme-simple")

    def test_shaded_relief_has_no_slider(self):
        """There is no opacity to set, and a slider that does nothing looks broken."""
        logged = _run(
            [_row("relief"), _row("wells")],
            "log.push(map.panel.find('range').length, boxes().length);",
        )
        assert logged == [1, 2]

    def test_a_slider_dims_from_what_was_drawn(self):
        """A number and an expression are multiplied, one that follows the zoom is replaced, and all come back."""
        rows = [_row("wells"), _row("names"), _row("heat"), _row("bins")]
        logged = _run(
            rows,
            """for (const at of [50, 100]) for (const slider of map.panel.find("range")) {
              slider.value = at; slider.heard.input();
            }""",
        )
        faint, full = logged[: len(logged) // 2], logged[len(logged) // 2 :]
        assert ["wells", "circle-opacity", 0.4] in faint
        assert ["names", "text-opacity", ["*", 0.5, ["get", "o"]]] in faint
        assert ["heat", "heatmap-opacity", 0.5] in faint
        assert faint[-1][1][1] == {"id": "bins", "opacity": 0.5}
        assert ["wells", "circle-opacity", 0.8] in full
        assert ["names", "text-opacity", ["get", "o"]] in full
        assert ["heat", "heatmap-opacity", ["step", ["zoom"], 1, 9, 0]] in full
