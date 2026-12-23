"""Filters the viewer uses: what is recorded, what the page is given, and what the page's script then does.

The script is run with `node` against a stand-in map and page; `test_web_export_smoke.py` moves a real slider. The whole
file `importorskip`s maplibre, so it SKIPs under `-e dev` and RUNs under `-e web`.
"""

import json
import shutil
import subprocess

import pytest

pytest.importorskip("maplibre", reason="the web tier needs the web environment")

import geopandas as gpd
import pandas as pd
from shapely.geometry import Point

from digitalearth.web import WebMap
from digitalearth.web.client.page import OWN_CALLS
from digitalearth.web.interaction.filters import MOST_CHOICES, ViewerFilter
from digitalearth.web.output import htmldoc

#: Enough of a page and a map to build a control on and to move it.
STAND_IN = """
const log = [], filters = {}, timers = [];
globalThis.window = globalThis;
globalThis.setInterval = (run) => timers.push(run);
globalThis.clearInterval = (at) => { if (at) timers[at - 1] = null; };
class Element {
  constructor(tag) { this.tag = tag; this.children = []; this.heard = {}; }
  appendChild(child) { this.children.push(child); return child; }
  addEventListener(event, run) { this.heard[event] = run; }
  find(tag) { return this.children.flatMap((c) => (c.tag === tag ? [c] : c.find ? c.find(tag) : [])); }
}
globalThis.document = {
  createElement: (tag) => new Element(tag),
  createTextNode: (text) => ({ text }),
};
const map = {
  controls: [],
  addControl(control, position) { control.onAdd(this); this.controls.push([control, position]); },
  getLayer: (id) => id === "wells" || globalThis.outlined,
  getFilter: (id) => filters[id],
  setFilter: (id, filter) => log.push([id, filter]),
};
const panel = (at = 0) => map.controls[at][0].box;
const move = (element, value) => { element.value = value; element.heard.input(); };
"""


@pytest.fixture
def wells():
    """Return three wells with a number, a name and a date, one of them without values."""
    return gpd.GeoDataFrame(
        {
            "depth": [3.0, 12.5, None],
            "use": ["farm", "town", None],
            "dug": pd.to_datetime(["2001-05-01", "2003-01-31", None]),
        },
        geometry=[Point(5, 52), Point(5, 53), Point(6, 52)],
        crs=4326,
    )


@pytest.fixture
def visits():
    """Return four features over three years."""
    return gpd.GeoDataFrame(
        {"year": [2000, 2001, 2001, 2002], "n": [1.0, 2.0, 3.0, 4.0]},
        geometry=[Point(x, 0) for x in range(4)],
        crs=4326,
    )


def _controls(web_map):
    """Return the arguments of each filter control the page is given."""
    calls = web_map.render().to_dict()["calls"]
    return [list(args) for name, args in calls if name == "addFilterControl"]


def _run(script):
    """Run `script` after the stand-in and the page's scripts; return what it logged."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    parts = [STAND_IN, *(htmldoc._asset(name) for name in htmldoc.RUNTIME_SCRIPTS)]
    code = "\n".join([*parts, script, "console.log(JSON.stringify(log));"])
    result = subprocess.run(
        [node, "-"], input=code, capture_output=True, encoding="utf-8", check=False
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def _add(*specs):
    """Return the script that adds a control for each `spec` to the layer `wells`."""
    return "\n".join(
        f"DE.calls.addFilterControl(map, 'top-left', ['wells'], {json.dumps(spec)});"
        for spec in specs
    )


class TestFilterControl:
    """`filter_control()`."""

    def test_numbers_and_dates_get_a_range_and_names_get_boxes(self, wells):
        """The page is told what there is to choose, once per column."""
        m = WebMap().points(wells, name="wells")
        for column in ("depth", "use", "dug"):
            m.filter_control("wells", column)
        controls = [spec for *_, spec in _controls(m)]
        assert [spec["kind"] for spec in controls] == ["range", "choice", "range"]
        assert (controls[0]["low"], controls[0]["high"]) == (3.0, 12.5)
        assert controls[1]["choices"] == ["farm", "town"]
        assert controls[2]["stops"] == ["2001-05-01T00:00:00", "2003-01-31T00:00:00"]

    def test_a_column_has_one_control(self, wells):
        """Asking again replaces it, and `visible=False` takes it off."""
        m = WebMap().points(wells, name="wells").filter_control("wells", "depth")
        m.filter_control("wells", "depth", label="Depth (m)", position="top-right")
        ((position, layers, spec),) = _controls(m)
        assert (position, layers, spec["label"]) == (
            "top-right",
            ["wells"],
            "Depth (m)",
        )
        assert _controls(m.filter_control("wells", "depth", visible=False)) == []

    def test_every_layer_drawn_for_it_is_filtered(self, wells):
        """The arrowheads of a line go with the line."""
        lines = wells.set_geometry(wells.to_crs(3857).buffer(9).boundary.to_crs(4326))
        m = (
            WebMap()
            .lines(lines, arrows=True, name="roads")
            .filter_control("roads", "use")
        )
        ((_, layers, _),) = _controls(m)
        assert len(layers) == 2 and layers[0] == "roads", layers

    @pytest.mark.parametrize(
        ("column", "options", "error", "message"),
        [
            ("colour", {}, KeyError, "no column 'colour'.*depth"),
            ("use", {"kind": "range"}, ValueError, "neither numbers nor dates"),
            ("depth", {"kind": "slider"}, ValueError, "range.*choice"),
            ("depth", {"position": "middle"}, ValueError, "middle"),
        ],
    )
    def test_what_cannot_be_offered_is_refused(
        self, wells, column, options, error, message
    ):
        """And nothing is recorded."""
        m = WebMap().points(wells, name="wells")
        with pytest.raises(error, match=message):
            m.filter_control("wells", column, **options)
        assert _controls(m) == []

    def test_a_list_too_long_to_read_is_refused(self):
        """And so are a slider with one place, and a column without values."""
        many = pd.Series([f"name {i}" for i in range(MOST_CHOICES + 1)])
        choice, span = ViewerFilter("c", "choice"), ViewerFilter("c", "range")
        with pytest.raises(ValueError, match="41 different values"):
            choice.control(many)
        same, empty = pd.Series([4, 4]), pd.Series([None, None], dtype=object)
        with pytest.raises(ValueError, match="1 different values"):
            span.control(same)
        with pytest.raises(ValueError, match="no value to choose"):
            choice.control(empty)

    @pytest.mark.parametrize("kind", ["deck_scatter", "cluster"])
    def test_a_layer_the_page_holds_no_features_of_is_refused(self, wells, kind):
        """A cluster has no column of its own, and deck.gl layers are not MapLibre's to filter."""
        m = getattr(WebMap(), kind)(wells)
        (drawn,) = m.layer_ids
        with pytest.raises(ValueError, match="one by one"):
            m.filter_control(drawn, "depth")

    def test_a_heat_map_is_filtered_by_its_points(self, wells):
        """The page adds up the points that are left."""
        m = WebMap().heatmap(wells)
        assert len(_controls(m.filter_control(m.layer_ids[0], "depth"))) == 1

    def test_a_long_list_of_dates_is_thinned_and_keeps_its_ends(self):
        """A slider has no use for more places than it has pixels."""
        days = pd.Series(pd.date_range("2000-01-01", periods=2000))
        stops = ViewerFilter("day", "range").control(days)["stops"]
        assert len(stops) == 500
        assert (stops[0][:10], stops[-1][:10]) == ("2000-01-01", "2005-06-22")

    def test_the_figure_and_the_page_keep_it(self, wells):
        """A stored figure draws the same control, on a page our own script draws."""
        m = WebMap().points(wells, name="wells").filter_control("wells", "use")
        again = WebMap.from_figure(m.figure_spec)
        assert _controls(again) == _controls(m)
        assert "addFilterControl" in OWN_CALLS
        assert "window.DE.buildMap(" in m.to_html()

    def test_new_data_brings_new_choices(self, wells):
        """And data the control has nothing to offer from is refused, with the layer left as it was."""
        m = WebMap().points(wells, name="wells").filter_control("wells", "depth")
        m.set_data("wells", wells.assign(depth=[1, 2, 9]))
        assert _controls(m)[0][2]["high"] == 9
        same, without = wells.assign(depth=5), wells.drop(columns="depth")
        with pytest.raises(ValueError, match="'wells' has a filter control.*'depth'"):
            m.set_data("wells", same)
        with pytest.raises(KeyError, match="'depth'"):
            m.set_data("wells", without)
        assert _controls(m)[0][2]["high"] == 9


class TestTheScript:
    """`de_filters.js` itself."""

    RANGE = {
        "column": "depth",
        "kind": "range",
        "label": "depth",
        "low": 0,
        "high": 10,
        "steps": 10,
    }
    CHOICE = {
        "column": "use",
        "kind": "choice",
        "label": "use",
        "choices": ["farm", "town"],
    }

    def test_an_untouched_control_hides_nothing(self):
        """A feature without a value is there until the viewer asks for a value."""
        assert _run(_add(self.RANGE, self.CHOICE)) == [["wells", None]]

    def test_conditions_add_up_with_the_layers_own_filter(self):
        """And moving a control back takes its condition off."""
        logged = _run(
            "filters.wells = ['==', ['get', 'ok'], true];"
            + _add(self.RANGE, self.CHOICE)
            + """log.length = 0;
            const [from, to] = panel().children[0].find("input");
            const [farm] = panel().children[1].find("input");
            move(from, 4);
            farm.checked = false; farm.heard.change();
            move(from, 0);
            farm.checked = true; farm.heard.change();"""
        )
        kept = [filter for _, filter in logged]
        own = ["==", ["get", "ok"], True]
        depth, use = ["get", "depth"], ["get", "use"]
        deep = [
            "case",
            ["==", ["typeof", depth], "number"],
            ["all", [">=", depth, 4], ["<=", depth, 10]],
            False,
        ]
        town = [
            "case",
            ["==", ["typeof", use], "string"],
            ["in", use, ["literal", ["town"]]],
            False,
        ]
        assert kept == [
            ["all", own, deep],
            ["all", own, deep, town],
            ["all", own, town],
            own,
        ]

    def test_the_outlines_of_hidden_features_go_too(self):
        """A selected feature would otherwise leave its outline behind."""
        logged = _run("globalThis.outlined = true;" + _add(self.RANGE))
        assert [layer for layer, _ in logged] == [
            "wells",
            "wells-highlight",
            "wells-selected",
        ]

    def test_the_two_ends_of_a_range_do_not_cross(self):
        """The one that is pushed goes along."""
        logged = _run(
            _add(self.RANGE)
            + """const [from, to] = panel().find("input");
            move(to, 6); move(from, 8);
            log.push([from.value, to.value, panel().find("div").map((each) => each.textContent)]);"""
        )
        assert logged[-1][:2] == [8, 8]

    def test_no_box_ticked_shows_nothing(self):
        """Not everything."""
        logged = _run(
            _add(self.CHOICE)
            + "for (const box of panel().find('input')) { box.checked = false; box.heard.change(); }"
        )
        assert logged[-1] == ["wells", ["literal", False]]

    @pytest.mark.parametrize(
        ("kind", "width", "spans"),
        [
            ("window", 2, [(2000, 2000), (2000, 2001), (2001, 2002), (2000, 2000)]),
            ("window", 1, [(2000, 2000), (2001, 2001), (2002, 2002), (2000, 2000)]),
            (
                "cumulative",
                None,
                [(2000, 2000), (2000, 2001), (2000, 2002), (2000, 2000)],
            ),
        ],
    )
    def test_a_time_line_plays_round(self, kind, width, spans):
        """From its first step to its last, and on from the first."""
        spec = {
            "column": "year",
            "kind": kind,
            "label": "year",
            "stops": [2000, 2001, 2002],
            "width": width,
        }
        logged = _run(
            _add(spec)
            + """panel().find("button")[0].heard.click();
            for (let i = 0; i < 3; i++) timers[0]();
            panel().find("button")[0].heard.click();
            log.push(timers[0]);"""
        )
        assert logged.pop() is None, "the second click must stop it"
        seen = [filter[2] for _, filter in logged]
        assert [(low[2], high[2]) for _, low, high in seen] == spans


class TestTimeWindows:
    """`timeslider(mode=)`."""

    @pytest.mark.parametrize(
        ("options", "width"),
        [({"mode": "window", "width": 2}, 2), ({"mode": "cumulative"}, None)],
    )
    def test_a_series_is_one_layer_the_page_filters(self, visits, options, width):
        """However many steps it has."""
        m = WebMap().timeslider(visits, kdim="year", column="n", **options)
        assert len(m.layer_ids) == 1
        ((_, _, spec),) = _controls(m)
        assert (spec["stops"], spec["width"]) == ([2000, 2001, 2002], width)
        assert "color" in m.get_layer(m.layer_ids[0]).symbology.encodings

    def test_steps_are_what_they_were(self, visits):
        """The default still draws a layer per step."""
        assert WebMap().timeslider(visits, kdim="year").layer_ids == [
            "2000",
            "2001",
            "2002",
        ]

    @pytest.mark.parametrize(
        ("options", "message"),
        [
            ({"mode": "slide"}, "step.*window.*cumulative"),
            ({"mode": "window"}, "takes width"),
            ({"mode": "cumulative", "width": 2}, "takes width"),
            ({"mode": "window", "width": 0}, "1 or more"),
            ({"mode": "window", "width": True}, "1 or more"),
        ],
    )
    def test_a_window_that_makes_no_sense_is_refused(self, visits, options, message):
        """Before a layer is drawn."""
        m = WebMap()
        with pytest.raises(ValueError, match=message):
            m.timeslider(visits, kdim="year", **options)
        assert m.layer_ids == []

    def test_a_raster_stack_has_steps_only(self, dataset):
        """Each of its steps is an image of its own."""
        from types import SimpleNamespace

        m = WebMap()
        stack = SimpleNamespace(datasets=[dataset, dataset])
        with pytest.raises(ValueError, match="raster stack"):
            m.timeslider(stack, mode="cumulative")
