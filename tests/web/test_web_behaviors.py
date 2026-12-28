"""What a map does by itself under the cursor: naming the position, and outlining a feature.

The page's script is run with `node` against a stand-in map; `test_web_export_smoke.py` hovers a real one. The whole
file `importorskip`s maplibre, so it SKIPs under `-e dev` and RUNs under `-e web`.
"""

import json
import shutil
import subprocess

import pytest

pytest.importorskip("maplibre", reason="the web tier needs the web environment")

import geopandas as gpd
from shapely.geometry import LineString, Point

from digitalearth.web import WebMap
from digitalearth.web.client.page import OWN_CALLS, PageWriter
from digitalearth.web.output import htmldoc

#: A map that records what is done to it, with one layer of each type an outline exists for.
STAND_IN = """
const log = [], bound = {};
globalThis.window = globalThis;
const types = { area: "fill", river: "line", well: "circle", photo: "raster" };
const map = {
  on: (event, layer, run) => (bound[run ? event + ":" + layer : event] = run || layer),
  getLayer: (id) => types[id] && { type: types[id], source: id + "-src", minzoom: 3 },
  getPaintProperty: (id, name) => ({ "line-width": 4, "circle-radius": 7 })[name],
  getFilter: () => undefined,
  getStyle: () => ({ layers: [{ id: "area" }, { id: "river" }, { id: "well" }] }),
  addLayer: (layer, before) => log.push(["layer", layer, before ?? null]),
  addSource: (id, source) => log.push(["source", id, source]),
  setFeatureState: (feature, state) => log.push(["state", feature.id, Object.values(state)[0]]),
};
"""


@pytest.fixture
def points():
    """Return two points on the web tier's CRS."""
    return gpd.GeoDataFrame(
        {"v": [1.0, 2.0]}, geometry=[Point(0, 0), Point(1, 1)], crs=4326
    )


def _run(script):
    """Run `script` after the stand-in and both of the page's scripts; return what it logged."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    parts = [
        STAND_IN,
        *(htmldoc._asset(name) for name in htmldoc.RUNTIME_SCRIPTS),
        script,
        "console.log(JSON.stringify(log));",
    ]
    result = subprocess.run(
        [node, "-"],
        input="\n".join(parts),
        capture_output=True,
        encoding="utf-8",
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def _calls(web_map):
    """Return the calls a map records, in order."""
    return [(call[0], list(call[1])) for call in web_map.render().to_dict()["calls"]]


class TestCursorPosition:
    """`cursor_position`."""

    def test_it_is_recorded_and_called(self):
        """As furniture with its options, and as one call for the page."""
        web_map = WebMap().cursor_position(position="top-left", digits=2)
        (item,) = web_map.figure_spec.panels[0].furniture
        assert (item.kind, item.anchor, dict(item.options)) == (
            "cursor_position",
            "top-left",
            {"digits": 2},
        )
        assert ("addCursorPosition", ["top-left", {"digits": 2}]) in _calls(web_map)

    @pytest.mark.parametrize("digits", [-1, 11, 2.5, True, "3"])
    def test_digits_that_are_not_a_small_count_are_refused(self, digits):
        """They would fail in the browser, where the reader sees nothing."""
        web_map = WebMap()
        with pytest.raises(ValueError, match="digits"):
            web_map.cursor_position(digits=digits)

    def test_an_unknown_corner_is_refused(self):
        """As every control does."""
        web_map = WebMap()
        with pytest.raises(ValueError, match="position"):
            web_map.cursor_position(position="middle")


class TestHighlight:
    """`highlight`, as Python records it."""

    def test_the_outline_is_asked_for_straight_after_its_layer(self, points):
        """So it lies over that layer, and under the next one."""
        web_map = (
            WebMap()
            .points(points, name="a")
            .points(points, name="b")
            .highlight("a", color="red", width=2)
        )
        names = [
            args[0]["id"] if name == "addLayer" else name
            for name, args in _calls(web_map)
            if name in {"addLayer", "highlightLayer"}
        ]
        assert names == ["a", "highlightLayer", "b"]
        assert ("highlightLayer", ["a", {"color": "red", "width": 2.0}]) in _calls(
            web_map
        )

    def test_the_layer_itself_is_left_alone(self, points):
        """Its colours and legend still mean what they did."""
        plain = WebMap().points(points, name="a", column="v")
        lit = WebMap().points(points, name="a", column="v").highlight("a")
        paint = [
            [args[0] for name, args in _calls(m) if name == "addLayer"]
            for m in (plain, lit)
        ]
        assert paint[0] == paint[1]

    def test_no_colour_takes_it_off(self, points):
        """And the page is then the one the map had before."""
        web_map = (
            WebMap().points(points, name="a").highlight("a").highlight("a", color=None)
        )
        assert "highlightLayer" not in dict(_calls(web_map))

    def test_a_stored_figure_keeps_it(self, points):
        """It is part of the layer's description, and comes back from its stored form."""
        layer = WebMap().points(points, name="a").highlight("a").get_layer("a")
        stored = json.loads(json.dumps(layer.symbology.to_dict()))
        restored = type(layer.symbology).from_dict(stored)
        assert restored.props["highlight"]["width"] == 3.0

    def test_a_cluster_can_be_outlined(self, points):
        """Its bubbles are circles, drawn from GeoJSON the browser groups."""
        web_map = WebMap().cluster(points)
        web_map.highlight(web_map.layer_ids[-1])
        assert "highlightLayer" in dict(_calls(web_map))

    @pytest.mark.parametrize("kind", ["deck", "extruded", "image"])
    def test_a_layer_without_features_to_outline_is_refused(self, points, kind):
        """By name, at the call."""
        web_map = WebMap()
        if kind == "deck":
            web_map.deck_scatter(points, name="x")
        elif kind == "extruded":
            web_map.extrusion(
                points.set_geometry(points.to_crs(3857).buffer(1e4).to_crs(4326)),
                height="v",
            )
        else:
            web_map.graticule(name="g").text(0, 0, "here", name="x")
        layer_id = web_map.layer_ids[-1]
        with pytest.raises(ValueError, match=repr(layer_id)):
            web_map.highlight(layer_id)

    @pytest.mark.parametrize(
        ("args", "error"),
        [
            (("nope", 1), KeyError),
            (("a", 0), ValueError),
            (("a", float("inf")), ValueError),
        ],
    )
    def test_a_wrong_argument_is_refused(self, points, args, error):
        """An unknown layer, and widths nothing can be drawn with."""
        web_map = WebMap().points(points, name="a")
        layer_id, width = args
        with pytest.raises(error):
            web_map.highlight(layer_id, width=width)


class TestThePage:
    """Which script draws the page, and that it knows the calls."""

    def test_every_call_of_our_own_has_a_handler(self):
        """The list Python decides by and the script's table name the same calls."""
        (known,) = _run("log.push(Object.keys(DE.calls));")
        assert OWN_CALLS <= set(known)

    @pytest.mark.parametrize("build", ["cursor_position", "highlight"])
    def test_a_map_with_one_is_drawn_by_our_script(self, points, tmp_path, build):
        """In every way of writing a page: the other script stops at a call it does not know."""
        web_map = WebMap().points(points, name="a")
        web_map.cursor_position() if build == "cursor_position" else web_map.highlight(
            "a"
        )
        saved = web_map.save(tmp_path / "map.html").read_text("utf-8")
        for page in (saved, web_map.to_html(), web_map._export_fallback_html()):
            assert "window.DE.buildMap(" in page
            assert "pymaplibregl(data)" not in page

    def test_a_style_is_kept_whichever_script_draws(self, points):
        """`to_html(style=...)` sizes the map, and cannot close the attribute it is written in."""
        web_map = WebMap().points(points, name="a").highlight("a")
        assert 'style="height:123px;"' in web_map.to_html(style="height:123px;")
        assert "<b>" not in web_map.to_html(style='"><b>').split("<script")[0]

    def test_a_picture_is_drawn_by_the_same_choice(self, points, monkeypatch, tmp_path):
        """A map with a highlight can still be saved as an image."""
        pages = []
        monkeypatch.setattr(
            WebMap,
            "_png_via_playwright",
            staticmethod(lambda url, path: pages.append(_read(url))),
        )
        WebMap().points(points, name="a").highlight("a").save(tmp_path / "map.png")
        assert "window.DE.buildMap(" in pages[0]

    @pytest.mark.parametrize(
        ("mesh", "ours"),
        [
            ({"attributes": {"POSITION": {"value": [0, 0, 0], "size": 3}}}, True),
            ("https://example.com/house.obj", False),
        ],
    )
    def test_a_mesh_of_values_is_ours_to_draw(self, mesh, ours):
        """Only our script makes of it what deck.gl takes; one that is an address is fetched by deck.gl (#932)."""
        widget = WebMap()._build_map_widget()
        widget.add_call("addDeckOverlay", [{"id": "a"}, {"id": "b", "mesh": mesh}])
        assert PageWriter(widget).uses_own_runtime is ours

    def test_a_plain_map_is_not_ours_to_draw(self, points):
        """It keeps the page it had."""
        widget = WebMap().points(points)._build_map_widget()
        assert not PageWriter(widget).uses_own_runtime


def _read(url):
    """Return the text of a `file://` page."""
    from urllib.request import urlopen

    with urlopen(url) as page:  # a file the test itself wrote
        return page.read().decode("utf-8")


class TestTheScript:
    """`de_behaviors.js` itself."""

    @pytest.mark.parametrize(
        ("layer", "before", "type_", "paint"),
        [
            ("area", "river", "line", {"line-width": 2}),
            ("river", "well", "line", {"line-gap-width": 4}),
            ("well", None, "circle", {"circle-radius": 7, "circle-opacity": 0}),
        ],
    )
    def test_an_outline_fits_its_layer(self, layer, before, type_, paint):
        """Over the layer, under the next, and outside the feature."""
        options = json.dumps({"color": "red", "width": 2})
        ((_, drawn, under),) = _run(
            f'DE.replay(map, [["highlightLayer", ["{layer}", {options}]]]);'
        )
        assert (drawn["source"], drawn["type"], drawn["minzoom"], under) == (
            f"{layer}-src",
            type_,
            3,
            before,
        )
        assert paint.items() <= drawn["paint"].items()

    @pytest.mark.parametrize(
        ("lng", "lat", "digits", "text"),
        [
            (4.89519, 52.37022, 2, "52.37° N, 4.90° E"),
            (-0.0001, -0.0001, 1, "0.0° N, 0.0° E"),
            (-58.4, -34.6, 0, "35° S, 58° W"),
        ],
    )
    def test_the_position_names_its_side(self, lng, lat, digits, text):
        """North or south, east or west, of the number that is shown."""
        script = f"""
        globalThis.document = {{ createElement: () => ({{}}) }};
        map.addControl = (control) => {{ control.onAdd(map); log.push(control._box); }};
        DE.replay(map, [["addCursorPosition", ["top-left", {{ digits: {digits} }}]]]);
        const at = {{ lng: {lng}, lat: {lat} }};
        bound.mousemove({{ lngLat: {{ wrap: () => at }} }});
        """
        assert _run(script)[0]["textContent"] == text

    def test_one_feature_is_lit_at_a_time(self):
        """Moving within a feature does nothing, and leaving puts the last one out."""
        script = """
        DE.replay(map, [["highlightLayer", ["well", { color: "red", width: 2 }]]]);
        const over = (id) => bound["mousemove:well"]({ features: [{ id }] });
        over(0); over(0); over(5); bound["mouseleave:well"](); bound["mouseleave:well"]();
        """
        assert _run(script)[1:] == [
            ["state", 0, True],
            ["state", 0, False],
            ["state", 5, True],
            ["state", 5, False],
        ]

    def test_an_outline_is_of_the_features_that_are_shown(self):
        """A layer that is filtered would otherwise get outlines of features it does not draw."""
        ((_, drawn, _),) = _run(
            """map.getFilter = (id) => ["==", ["get", "kept"], id];
            DE.replay(map, [["highlightLayer", ["well", { color: "red", width: 2 }]]]);"""
        )
        assert drawn["filter"] == ["==", ["get", "kept"], "well"]

    def test_a_problem_is_written_on_the_map_once(self):
        """The latest one, in the same note."""
        logged = _run(
            """console.error = () => {};
            globalThis.document = { createElement: () => ({}) };
            const notes = [];
            const box = { querySelector: () => notes[0] ?? null, appendChild: (note) => notes.push(note) };
            for (const text of ["first", "second"]) DE.showProblem(box, new Error(text));
            log.push(...notes);"""
        )
        assert logged == [{"className": "de-live-problem", "textContent": "second"}]

    def test_a_layer_that_cannot_be_outlined_stops_the_call(self):
        """The page says so instead of doing nothing."""
        script = """
        try { DE.replay(map, [["highlightLayer", ["photo", {}]]]); } catch (error) { log.push(error.message); }
        """
        assert "photo" in _run(script)[0]

    def test_features_are_numbered_unless_they_have_names(self):
        """The browser finds a hovered feature by its number; a source that has its own keeps it."""
        sources = [
            {"type": "geojson"},
            {"type": "geojson", "promoteId": "k"},
            {"type": "vector"},
        ]
        calls = json.dumps(
            [["addSource", [str(i), each]] for i, each in enumerate(sources)]
        )
        assert [
            each.get("generateId") for _, _, each in _run(f"DE.replay(map, {calls});")
        ] == [True, None, None]


def test_a_line_layer_can_be_highlighted():
    """Lines are drawn by their own layer type."""
    line = gpd.GeoDataFrame(geometry=[LineString([(0, 0), (1, 1)])], crs=4326)
    assert "highlightLayer" in dict(
        _calls(WebMap().lines(line, name="l").highlight("l"))
    )
