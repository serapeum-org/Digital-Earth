"""A table and charts that go with the map, and a layer that follows an address."""

import json
import shutil
import subprocess

import numpy as np
import pytest

pytest.importorskip("maplibre", reason="the web tier needs the web environment")

import geopandas as gpd
import pandas as pd
from shapely.geometry import Point, box

from digitalearth.web import WebMap
from digitalearth.web.client.page import OWN_CALLS
from digitalearth.web.interaction.linked import LinkedChart
from digitalearth.web.output import htmldoc

FEED = "https://example.org/wells.geojson"


@pytest.fixture
def wells():
    """Return three wells, one without a depth."""
    return gpd.GeoDataFrame(
        {"depth": [0.0, 10.0, np.nan], "use": ["farm", "town", "town"]},
        geometry=[Point(5, 52), Point(5, 53), Point(6, 52)],
        crs=4326,
    )


@pytest.fixture
def web_map(wells):
    """Return a map with one layer of the wells."""
    return WebMap().points(wells, name="wells")


def _calls(web_map, name):
    """Return the arguments of every call of one name the page is given."""
    calls = web_map._build_map_widget().to_dict()["calls"]
    return [list(args) for each, args in calls if each == name]


def _node(script):
    """Run `script` after the page's code for these, and return what it prints as JSON."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    source = f"globalThis.DE = {{ calls: {{}} }};\n{htmldoc._asset('de_linked.js')}\n{script}"
    result = subprocess.run(
        [node, "-"], input=source, capture_output=True, encoding="utf-8", check=False
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


class TestAttributeTable:
    """`attribute_table()`."""

    def test_it_lists_every_column_and_shares_the_selection(self, web_map):
        """A row selects its feature, so the layer becomes selectable."""
        web_map.attribute_table("wells")
        ((corner, layer_id, options),) = _calls(web_map, "addAttributeTable")
        assert (corner, layer_id) == ("bottom-left", "wells")
        assert options == {"title": "wells", "columns": ["depth", "use"], "rows": 200}
        assert len(_calls(web_map, "selectLayer")) == 1

    def test_a_selectable_layer_keeps_its_outline(self, web_map):
        """The caller chose that colour."""
        web_map.selectable("wells", color="red").attribute_table("wells", ["use"])
        ((_, outline),) = _calls(web_map, "selectLayer")
        assert outline["color"] == "red"

    def test_it_comes_after_the_selection_it_shares(self, web_map):
        """The table reads which rows are selected when it is made."""
        web_map.attribute_table("wells")
        calls = web_map._build_map_widget().to_dict()["calls"]
        names = [name for name, _ in calls]
        assert names.index("selectLayer") < names.index("addAttributeTable")

    def test_the_selection_it_shares_cannot_be_taken_from_under_it(self, web_map):
        """The rows would select in nothing."""
        web_map.attribute_table("wells")
        with pytest.raises(
            ValueError, match="attribute_table\\('wells', visible=False\\)"
        ):
            web_map.selectable("wells", color=None)
        web_map.attribute_table("wells", visible=False).selectable("wells", color=None)
        assert _calls(web_map, "selectLayer") == []

    def test_it_is_taken_off_again(self, web_map):
        """With the call every other addition is taken off with."""
        web_map.attribute_table("wells").attribute_table("wells", visible=False)
        assert _calls(web_map, "addAttributeTable") == []

    @pytest.mark.parametrize(
        ("options", "error", "message"),
        [
            ({"columns": ["age"]}, KeyError, "no column 'age'"),
            ({"rows": 0}, ValueError, "one or more"),
            ({"position": "middle"}, ValueError, "middle"),
        ],
    )
    def test_what_cannot_be_listed_is_refused(self, web_map, options, error, message):
        """The message names it."""
        with pytest.raises(error, match=message):
            web_map.attribute_table("wells", **options)

    def test_a_layer_without_rows_is_refused(self, wells):
        """A cluster on the page is several rows."""
        m = WebMap().cluster(wells)
        (layer_id,) = m.layer_ids
        with pytest.raises(ValueError, match=layer_id):
            m.attribute_table(layer_id)


class TestLinkedChart:
    """`linked_chart()`."""

    def test_the_page_is_told_what_the_bars_stand_for(self, web_map):
        """A chart of numbers and one of names, each in its corner."""
        web_map.linked_chart("wells", "depth", bins=2, title="Depth (m)")
        web_map.linked_chart("wells", "use", position="top-left")
        first, second = _calls(web_map, "addLinkedChart")
        assert first[:2] == ["bottom-right", ["wells"]]
        assert first[2]["title"] == "Depth (m)"
        assert [(b["label"], b["low"], b["high"]) for b in first[2]["bars"]] == [
            ("0 – 5", 0, 5),
            ("5 – 10", 5, 10),
        ]
        assert second[0] == "top-left"
        assert [bar["value"] for bar in second[2]["bars"]] == ["town", "farm"]

    def test_a_column_of_too_many_names_is_refused_by_the_call(self, wells):
        """The message starts with what was called."""
        many = gpd.GeoDataFrame(
            {"name": [f"n{i}" for i in range(21)]},
            geometry=[Point(5, 40 + i / 10) for i in range(21)],
            crs=4326,
        )
        m = WebMap().points(many, name="wells")
        with pytest.raises(ValueError, match=r"WebMap.linked_chart\(\): column 'name'"):
            m.linked_chart("wells", "name")

    def test_a_column_has_one_chart(self, web_map):
        """Asking again replaces it, and `visible=False` takes it off."""
        web_map.linked_chart("wells", "use").linked_chart("wells", "use", color="red")
        assert [args[2]["color"] for args in _calls(web_map, "addLinkedChart")] == [
            "red"
        ]
        web_map.linked_chart("wells", "use", visible=False)
        assert _calls(web_map, "addLinkedChart") == []

    @pytest.mark.parametrize(
        ("column", "options", "error", "message"),
        [
            ("age", {}, KeyError, "no column 'age'"),
            ("depth", {"bins": 0}, ValueError, "one or more"),
        ],
    )
    def test_what_cannot_be_counted_is_refused(
        self, web_map, column, options, error, message
    ):
        """The message names it."""
        with pytest.raises(error, match=message):
            web_map.linked_chart("wells", column, **options)

    @pytest.mark.parametrize(
        ("values", "message"),
        [
            ([f"n{i}" for i in range(21)], "21 different values"),
            ([None, None], "no value to count"),
            ([np.nan, np.inf], "no value to count"),
        ],
    )
    def test_a_column_with_too_many_names_or_none_has_no_bars(self, values, message):
        """A chart nobody can read is not drawn."""
        chart, held = LinkedChart("use"), pd.Series(values)
        with pytest.raises(ValueError, match=message):
            chart.control(held)

    @pytest.mark.parametrize(
        ("values", "labels"),
        [
            ([7, 7], ["7 – 7"]),
            ([0.001, 0.003], ["0.001 – 0.002", "0.002 – 0.003"]),
            ([0, 2_000_000], ["0 – 1,000,000", "1,000,000 – 2,000,000"]),
            ([True, False, True], ["True", "False"]),
        ],
    )
    def test_the_labels_tell_the_bars_apart(self, values, labels):
        """Whatever the size of the numbers."""
        bars = LinkedChart("n", bins=2).control(pd.Series(values))["bars"]
        assert [bar["label"] for bar in bars] == labels

    def test_new_data_has_to_have_something_to_count(self, web_map, wells):
        """`set_data` refuses what the chart would, and keeps the layer as it was."""
        web_map.linked_chart("wells", "use")
        many = gpd.GeoDataFrame(
            {"depth": range(30), "use": [f"n{i}" for i in range(30)]},
            geometry=[box(i, 0, i + 1, 1).centroid for i in range(30)],
            crs=4326,
        )
        with pytest.raises(ValueError, match="has a chart, and in the new data"):
            web_map.set_data("wells", many)
        less = wells.drop(columns="use")
        with pytest.raises(KeyError, match="use"):
            web_map.set_data("wells", less)


class TestFollow:
    """`follow()`."""

    def test_the_page_is_told_the_address_after_everything_else(self, web_map):
        """What goes with the layer is there when its first features come in."""
        web_map.follow("wells", FEED, every=5).attribute_table("wells")
        calls = web_map._build_map_widget().to_dict()["calls"]
        names = [name for name, _ in calls]
        assert names.index("addAttributeTable") < names.index("followData")
        assert _calls(web_map, "followData") == [
            ["wells-src", {"url": FEED, "every": 5.0}]
        ]

    def test_it_stops(self, web_map):
        """`None` is no address."""
        assert (
            _calls(web_map.follow("wells", FEED).follow("wells", None), "followData")
            == []
        )

    @pytest.mark.parametrize(
        ("url", "every", "message"),
        [("wells.geojson", 5, "http"), (FEED, 0.5, "one second")],
    )
    def test_what_cannot_be_followed_is_refused(self, web_map, url, every, message):
        """A page cannot read a file beside it, and should not hammer a server."""
        with pytest.raises(ValueError, match=message):
            web_map.follow("wells", url, every=every)

    def test_small_charts_are_refused(self, wells):
        """The page cannot divide them, so they would all go at the first read."""
        m = WebMap().feature_charts(wells.assign(n=1.0), ["depth", "n"], name="mix")
        with pytest.raises(ValueError, match="cannot follow 'mix'.*set_data"):
            m.follow("mix", FEED)

    def test_python_does_not_have_what_the_page_reads(self, web_map):
        """The numbers it would be told are rows of another table."""
        web_map.selectable("wells").follow("wells", FEED)
        with pytest.raises(ValueError, match="reads the features of 'wells' by itself"):
            web_map.selected_features("wells")
        with pytest.raises(ValueError, match="reads the features of 'wells' by itself"):
            web_map.on_select(print, layer_id="wells")
        with pytest.raises(ValueError, match="no layer to select in"):
            web_map.selected_features()

    def test_a_layer_of_another_engine_is_refused(self, wells):
        """deck.gl keeps its rows to itself."""
        m = WebMap().deck_scatter(wells, name="wells")
        with pytest.raises(ValueError, match="cannot follow 'wells'"):
            m.follow("wells", FEED)


def test_the_page_draws_them_with_its_own_script():
    """The other one stops at a call it does not know."""
    assert {"addAttributeTable", "addLinkedChart", "followData"} <= OWN_CALLS


class TestThePagesScript:
    """The part of `de_linked.js` that needs no map."""

    def test_a_value_is_counted_in_one_bar(self):
        """The upper end of a bar is the next one's, but for the last."""
        bars = [{"low": 0, "high": 5}, {"low": 5, "high": 10}]
        held = [{"n": value} for value in (0, 4.9, 5, 10, 11, None, "5")] + [{}]
        script = f"""
        const bars = {json.dumps(bars)};
        console.log(JSON.stringify(DE.linked.countsOf(bars, "n", {json.dumps(held)})));
        """
        assert _node(script) == [2, 2]

    def test_the_filter_asks_for_the_chosen_bars(self):
        """Numbers are asked for by range, after a look at whether there is one."""
        script = """
        const bars = [{ low: 0, high: 5 }, { low: 5, high: 10 }];
        const names = [{ value: "farm" }, { value: "town" }];
        console.log(JSON.stringify([
          DE.linked.conditionOf(bars, "n", new Set([1])),
          DE.linked.conditionOf(names, "use", new Set([0, 1])),
          DE.linked.conditionOf(bars, "n", new Set()),
        ]));
        """
        numbers, names, none = _node(script)
        value = ["get", "n"]
        chosen = ["any", ["all", [">=", value, 5], ["<=", value, 10]]]
        assert numbers == ["case", ["==", ["typeof", value], "number"], chosen, False]
        use = ["get", "use"]
        assert names == ["any", ["==", use, "farm"], ["==", use, "town"]]
        assert none is None

    @pytest.mark.parametrize(
        ("down", "expected"),
        [("false", [2, 10, "a", "b", None]), ("true", ["b", "a", 10, 2, None])],
    )
    def test_what_is_missing_is_last_whichever_way_it_is_sorted(self, down, expected):
        """And ten comes after two."""
        script = f"""
        const held = ["b", null, 10, "a", 2];
        console.log(JSON.stringify(held.sort((a, b) => DE.linked.compare(a, b, {down}))));
        """
        assert _node(script) == expected

    def test_a_read_has_an_end_and_a_picture_waits_for_the_first(self):
        """An answer that never comes would stop all the others, and a print would show the features before it."""
        script = """
        const log = [];
        AbortSignal.timeout = (wait) => { log.push(["ends after", wait]); return "signal"; };
        let answer;
        globalThis.fetch = (_, { signal }) => { log.push(signal); return new Promise((_, no) => { answer = no; }); };
        globalThis.document = { hidden: false };
        globalThis.setInterval = () => 1;
        DE.showProblem = (_, error) => log.push(error.message);
        const map = { getSource: () => ({}), getContainer: () => null, once: () => {} };
        (async () => {
          const first = DE.calls.followData(map, "s", { url: "u", every: 45 });
          log.push(map._deAwaited);
          answer(new Error("too late"));
          await first;
          log.push(map._deAwaited);
          console.log(JSON.stringify(log));
        })();
        """
        assert _node(script) == [
            ["ends after", 45000],
            "signal",
            1,
            "Live data: too late",
            0,
        ]

    def test_a_selection_ends_when_other_features_come_in(self):
        """The third feature of one answer is not the third of the next."""
        script = """
        const cleared = [];
        globalThis.fetch = async () => ({ ok: true, text: async () => '{"type":"FeatureCollection","features":[]}' });
        globalThis.document = { hidden: false };
        let tick;
        globalThis.setInterval = (run) => { tick = run; };
        const held = (source, ...chosen) => ({ source, chosen: new Set(chosen) });
        const layers = new Map([["w", held("s", 2)], ["empty", held("s")], ["other", held("t", 1)]]);
        const map = {
          getSource: () => source, getContainer: () => null, once: () => {},
          _deSelection: { layers, chooseIn: (id, ids) => cleared.push([id, ids.size]) },
        };
        const source = { setData: () => cleared.push("drawn") };
        (async () => {
          await DE.calls.followData(map, "s", { url: "u", every: 5 });
          await tick();
          console.log(JSON.stringify(cleared));
        })();
        """
        assert _node(script) == [["w", 0], "drawn"]

    def test_a_slow_answer_does_not_replace_a_newer_one(self):
        """While one is on its way no other is asked for."""
        script = """
        const log = [];
        let answer;
        globalThis.fetch = () => new Promise((resolve) => { log.push("asked"); answer = resolve; });
        globalThis.document = { hidden: false };
        let tick;
        globalThis.setInterval = (run) => { tick = run; };
        const source = { setData: (data) => log.push(data.features[0]) };
        const map = { getSource: () => source, getContainer: () => null, once: () => {} };
        const say = (n) => answer({ ok: true, text: async () => `{"type":"FeatureCollection","features":[${n}]}` });
        (async () => {
          const first = DE.calls.followData(map, "s", { url: "u", every: 1 });
          await tick();
          await tick();
          say(1);
          await first;
          const second = tick();
          say(2);
          await second;
          console.log(JSON.stringify(log));
        })();
        """
        assert _node(script) == ["asked", 1, "asked", 2]

    def test_live_features_replace_the_last_and_a_failure_does_not(self):
        """A failure is told on the map until a read goes well again."""
        script = """
        const log = [];
        const answers = [
          { ok: true, text: async () => '{"type":"FeatureCollection","features":[1]}' },
          { ok: false, status: 503 },
          { ok: true, text: async () => '{"type":"Topology"}' },
          { ok: true, text: async () => '{"type":"FeatureCollection","features":[1]}' },
          { ok: true, text: async () => '{"type":"FeatureCollection","features":[1,2]}' },
        ];
        globalThis.fetch = async () => answers.shift();
        globalThis.document = { hidden: false };
        let tick;
        globalThis.setInterval = (run, wait) => { tick = run; log.push(["every", wait]); return 7; };
        globalThis.clearInterval = (timer) => log.push(["stopped", timer]);
        DE.showProblem = (_, error) => log.push(["problem", error.message]);
        DE.clearProblem = () => log.push(["cleared"]);
        const source = { setData: (data) => log.push(["drawn", data.features.length]) };
        const map = { getSource: () => source, getContainer: () => null, once: (_, run) => (map.gone = run) };
        (async () => {
          await DE.calls.followData(map, "s", { url: "u", every: 5 });
          for (let i = 0; i < 4; i++) await tick();
          document.hidden = true;
          await tick();
          map.gone();
          console.log(JSON.stringify(log));
        })();
        """
        assert _node(script) == [
            ["every", 5000],
            ["drawn", 1],
            ["problem", "Live data: the server answered 503"],
            ["problem", "Live data: the answer is not a GeoJSON FeatureCollection"],
            ["cleared"],
            ["drawn", 2],
            ["stopped", 7],
        ]
