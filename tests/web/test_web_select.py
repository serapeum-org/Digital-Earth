"""Selecting features: what is recorded, what the page's script does, and what Python gets back.

The script is run with `node` against a stand-in map; `test_web_export_smoke.py` clicks a real one. The whole file
`importorskip`s maplibre, so it SKIPs under `-e dev` and RUNs under `-e web`.
"""

import json
import shutil
import subprocess

import pytest

pytest.importorskip("maplibre", reason="the web tier needs the web environment")

import geopandas as gpd
from pyramids.feature import FeatureCollection
from shapely.geometry import Point

from digitalearth.web import WebMap
from digitalearth.web.client.page import OWN_CALLS
from digitalearth.web.output import htmldoc

#: A map with two layers, whose features under a place or in a box are whatever `under` holds.
STAND_IN = """
const log = [], heard = {}, page = {};
globalThis.window = globalThis;
let under = [];
const box = { style: {}, remove: () => log.push(["box gone"]) };
globalThis.document = {
  createElement: () => box,
  addEventListener: (event, run) => (page[event] = run),
  removeEventListener: (event) => delete page[event],
};
const map = {
  boxZoom: { disable: () => log.push(["no box zoom"]) },
  on: (event, run) => (heard[event] = run),
  fire: (event, said) => log.push([event, said]),
  getLayer: (id) => ({ type: "circle", source: id + "-src" }),
  getPaintProperty: () => 5,
  getFilter: () => undefined,
  getStyle: () => ({ layers: [{ id: "a" }, { id: "b" }] }),
  addLayer: (layer) => log.push(["layer", layer.id]),
  setFeatureState: ({ source, id }, state) => log.push(["state", source, id, Object.values(state)[0]]),
  queryRenderedFeatures: () => under.map(([layer, id]) => ({ layer: { id: layer }, id })),
  getContainer: () => ({ appendChild: () => {} }),
  getCanvasContainer: () => ({ getBoundingClientRect: () => ({ left: 100, top: 50 }) }),
  unproject: ([x, y]) => ({ lng: x / 10, lat: -y / 10 }),
};
const click = (features, keys = {}) => { under = features; heard.click({ point: {}, originalEvent: keys }); };
for (const id of ["a", "b"]) DE.calls.selectLayer(map, id, { color: "red", width: 2 });
"""


@pytest.fixture
def wells():
    """Return three wells in metres, with an index of their own."""
    return gpd.GeoDataFrame(
        {"name": ["one", "two", "three"]},
        geometry=[Point(0, 0), Point(111320, 0), Point(222640, 0)],
        crs=3857,
        index=[70, 80, 90],
    )


def _run(script):
    """Run `script` on the stand-in with the page's scripts; return what it logged after the layers were added."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    before, after = STAND_IN.split("const click", 1)
    scripts = [htmldoc._asset(name) for name in htmldoc.RUNTIME_SCRIPTS]
    code = "\n".join(
        [
            before,
            *scripts,
            "const click" + after,
            script,
            "console.log(JSON.stringify(log));",
        ]
    )
    result = subprocess.run(
        [node, "-"], input=code, capture_output=True, encoding="utf-8", check=False
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def _selections(logged):
    """Return the selection of each `de.select` event, by layer."""
    return [
        said["selected"] for event, said in (e for e in logged if e[0] == "de.select")
    ]


def _show(web_map):
    """Put a map on screen; return the function that selects on it as the browser reports it."""
    widget = web_map.render()

    def select(numbers, bounds=None):
        """Report that the features with these numbers are selected."""
        widget.selected = {"selected": numbers, "bounds": bounds}

    return select


class TestTheScript:
    """`de_select.js` itself."""

    def test_it_takes_the_drag_with_shift_once(self):
        """Whatever the number of layers, and each layer has its outlines."""
        assert _run("") == [
            ["no box zoom"],
            ["layer", "a-selected"],
            ["layer", "b-selected"],
        ]

    def test_a_click_selects_replaces_and_clears(self):
        """Across layers: the selection is what was clicked last."""
        logged = _run("click([['a', 0]]); click([['b', 4], ['a', 1]]); click([]);")
        assert _selections(logged) == [
            {"a": [0], "b": []},
            {"a": [], "b": [4]},
            {"a": [], "b": []},
        ]
        marks = [each[1:] for each in logged if each[0] == "state"]
        assert marks == [
            ["a-src", 0, True],
            ["a-src", 0, False],
            ["b-src", 4, True],
            ["b-src", 4, False],
        ]

    @pytest.mark.parametrize("key", ["shiftKey", "ctrlKey", "metaKey"])
    def test_a_key_adds_and_takes_away(self, key):
        """And a click beside every feature with the key held changes nothing."""
        held = f"{{ {key}: true }}"
        logged = _run(
            f"click([['a', 2]]); click([['a', 1]], {held}); click([], {held}); click([['a', 2]], {held});"
        )
        assert [each["a"] for each in _selections(logged)] == [[2], [1, 2], [1]]

    def test_a_key_adds_a_feature_of_another_layer(self):
        """The selection is one, over all the layers."""
        logged = _run("click([['a', 0]]); click([['b', 4]], { ctrlKey: true });")
        assert _selections(logged)[-1] == {"a": [0], "b": [4]}

    def test_a_feature_without_a_number_cannot_be_selected(self):
        """The one under it can, and on its own it is a click beside every feature."""
        logged = _run("click([['a', null], ['b', 4]]); click([['a', null]]);")
        assert _selections(logged) == [{"a": [], "b": [4]}, {"a": [], "b": []}]

    def test_a_drag_with_shift_selects_what_the_box_touches(self):
        """A feature cut by a tile's edge counts once, and the box is told in degrees, whichever way it is drawn."""
        logged = _run(
            """under = [["a", 3], ["a", 1], ["a", 3], ["b", 7]];
            heard.mousedown({ point: { x: 50, y: 40 }, preventDefault: () => log.push(["no pan"]),
                              originalEvent: { shiftKey: true, button: 0 } });
            page.mousemove({ clientX: 120, clientY: 60 });
            log.push([box.style]);
            page.mouseup({ clientX: 120, clientY: 60 });
            log.push([Object.keys(page)]);"""
        )
        assert ["no pan"] in logged
        assert ["box gone"] in logged
        assert [
            {"left": "20px", "top": "10px", "width": "30px", "height": "30px"}
        ] in logged
        ((_, said),) = [each for each in logged if each[0] == "de.select"]
        assert said == {"selected": {"a": [1, 3], "b": [7]}, "bounds": [2, -4, 5, -1]}
        assert logged[-1] == [[]], "nothing may listen to the page afterwards"

    def test_a_press_that_hardly_moves_is_a_click(self):
        """The map then reports the click, which adds to the selection."""
        logged = _run(
            """const keys = { shiftKey: true, button: 0 };
            heard.mousedown({ point: { x: 50, y: 40 }, preventDefault() {}, originalEvent: keys });
            page.mouseup({ clientX: 151, clientY: 91 });
            heard.mousedown({ originalEvent: { shiftKey: false, button: 0 } });
            heard.mousedown({ originalEvent: { shiftKey: true, button: 2 } });"""
        )
        assert _selections(logged) == []


class TestOnSelect:
    """`on_select()`."""

    def test_the_rows_are_told_when_they_change(self, wells):
        """And not when another layer's selection does."""
        told = []
        m = WebMap().points(wells, name="wells").points(wells, name="other")
        m.selectable("other").on_select(told.append, layer_id="wells")
        select = _show(m)
        select({"wells": [0, 2], "other": []})
        select({"wells": [0, 2], "other": [1]})
        select({"wells": [], "other": [1]})
        assert told == [[0, 2], []]

    def test_a_box_is_told_in_degrees_of_one_world(self, wells):
        """A map panned past the date line counts on."""
        told = []
        m = WebMap().points(wells, name="wells").on_select(told.append, kind="box")
        select = _show(m)
        select({"wells": [0]}, bounds=[359, -1, 361, 1])
        select({"wells": []})
        assert told == [(-1, -1, 1, 1)]

    def test_it_makes_the_topmost_layer_selectable(self, wells):
        """Unless one already is; and `forget_callback` stops it."""
        told = []
        m = WebMap().points(wells, name="low").points(wells, name="top")
        m.on_select(told.append)
        held = [
            bool(m.get_layer(x).symbology.props.get("selectable"))
            for x in ("low", "top")
        ]
        assert held == [False, True]
        m.forget_callback(told.append)
        _show(m)({"top": [1]})
        assert told == []

    def test_a_selectable_layer_keeps_its_outline(self, wells):
        """Listening does not restyle it."""
        m = WebMap().points(wells, name="wells").selectable("wells", color="red")
        m.on_select(print)
        assert m.get_layer("wells").symbology.props["selectable"]["color"] == "red"

    def test_what_cannot_be_listened_to_is_refused(self, wells):
        """Before the map is changed."""
        m, empty = WebMap().points(wells, name="wells"), WebMap()
        with pytest.raises(ValueError, match='"index" or "box"'):
            m.on_select(print, kind="lasso")
        with pytest.raises(TypeError, match="callable"):
            m.on_select("print")
        with pytest.raises(ValueError, match="no layer to select in"):
            empty.on_select(print)
        with pytest.raises(KeyError, match="nothing"):
            m.on_select(print, layer_id="nothing")
        assert not m.get_layer("wells").symbology.props.get("selectable")


class TestSelectedFeatures:
    """`selected_features()`."""

    def test_the_rows_come_back_as_they_were_given(self, wells):
        """With their own columns, index and CRS, not as they were placed on the map."""
        m = WebMap().points(wells, name="wells").selectable("wells")
        select = _show(m)
        assert len(m.selected_features()) == 0
        select({"wells": [0, 2]})
        chosen = m.selected_features("wells")
        assert isinstance(chosen, FeatureCollection)
        assert (list(chosen["name"]), list(chosen.index)) == (
            ["one", "three"],
            [70, 90],
        )
        assert chosen.crs == wells.crs

    def test_a_selection_is_of_the_data_it_was_made_in(self, wells):
        """The map on screen keeps showing the old data until it is displayed again."""
        m = WebMap().points(wells, name="wells").selectable("wells")
        select = _show(m)
        m.set_data("wells", wells.iloc[::-1])
        select({"wells": [0]})
        assert list(m.selected_features()["name"]) == ["one"]

    def test_a_layer_that_is_not_on_screen_yet_has_no_selection(self, wells):
        """Even when the map that is on screen has one, and also after that layer was taken off."""
        m = WebMap().points(wells, name="wells").selectable("wells")
        select = _show(m)
        select({"wells": [1]})
        m.points(wells, name="late").selectable("late")
        assert len(m.selected_features("late")) == 0
        assert list(m.selected_features("wells")["name"]) == ["two"]
        m.remove_layer("wells")
        assert len(m.selected_features()) == 0

    def test_a_layer_nobody_can_select_in_is_refused(self, wells):
        """Rather than answering that nothing is selected."""
        m = WebMap().points(wells, name="wells")
        with pytest.raises(ValueError, match=r"selectable\('wells'\) first"):
            m.selected_features("wells")
        with pytest.raises(ValueError, match="no layer to select in"):
            m.selected_features()

    def test_the_page_keeps_it(self, wells):
        """Our own script draws the page, and `color=None` takes it off."""
        m = WebMap().points(wells, name="wells").selectable("wells", width=2)
        assert "selectLayer" in OWN_CALLS
        assert (
            '"selectLayer", ["wells", {"color": "#1a73e8", "width": 2.0}]'
            in m.to_html()
        )
        assert '"selectLayer"' not in m.selectable("wells", color=None).to_html()


class TestFeaturesWithin:
    """`features_within()`."""

    SQUARE = {
        "id": "s",
        "type": "Feature",
        "properties": {},
        "geometry": {
            "type": "Polygon",
            "coordinates": [[[-0.5, -1], [1.5, -1], [1.5, 1], [-0.5, 1], [-0.5, -1]]],
        },
    }

    def test_a_drawn_shape_picks_the_rows_inside_it(self, wells):
        """The shape is in degrees and the data in metres."""
        m = WebMap().points(wells, name="wells").measure()
        widget = m.render()
        assert len(m.features_within("wells")) == 0
        widget.draw_feature_collection_all = {"features": [self.SQUARE]}
        assert list(m.features_within("wells")["name"]) == ["one", "two"]

    def test_a_shape_finds_the_points_of_a_cluster(self, wells):
        """The page holds bubbles, and the answer is rows."""
        m = WebMap().cluster(wells).measure()
        (clusters,) = m.layer_ids
        m.render().draw_feature_collection_all = {"features": [self.SQUARE]}
        assert list(m.features_within(clusters)["name"]) == ["one", "two"]

    def test_whole_leaves_out_what_sticks_out(self, wells):
        """A feature that is cut by the shape's edge is only touched."""
        areas = wells.set_geometry(wells.buffer([70_000, 10_000, 10_000]))
        m = WebMap().polygons(areas, name="areas").measure()
        m.render().draw_feature_collection_all = {"features": [self.SQUARE]}
        assert len(m.features_within("areas")) == 2
        assert list(m.features_within("areas", whole=True)["name"]) == ["two"]

    def test_a_map_that_was_never_shown_has_no_shapes(self, wells):
        """Rather than answering that nothing lies inside them."""
        m = WebMap().points(wells, name="wells").measure()
        with pytest.raises(RuntimeError):
            m.features_within("wells")

    def test_an_image_has_no_features(self, dataset):
        """And says so."""
        m = WebMap().field(dataset, name="dem")
        with pytest.raises(ValueError, match="'dem' is a 'raster'"):
            m.features_within("dem")
