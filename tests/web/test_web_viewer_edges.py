"""Where the viewer's tools meet data and maps that are out of the ordinary.

Packed rasters, maps that are turned, layers placed by a CRS their data does not carry, values that would end a script.
The whole file `importorskip`s maplibre, so it SKIPs under `-e dev` and RUNs under `-e web`.
"""

import json
import shutil
import subprocess

import numpy as np
import pytest

pytest.importorskip("maplibre", reason="the web tier needs the web environment")

import geopandas as gpd
import pandas as pd
from pyramids.dataset import Dataset, GeoReference
from shapely.geometry import MultiPoint, Point, box

from digitalearth.web import (
    DetailField,
    LabelPlacement,
    TileRoute,
    WebMap,
    panels,
    swipe,
    swipe_html,
)
from digitalearth.web.builders.cog import chosen_bands, names_its_colors
from digitalearth.web.builders.raster import _composite_limits, _scan_limits
from digitalearth.web.builders.vector import label_expression
from digitalearth.web.client.page import PageWriter
from digitalearth.web.interaction.filters import ViewerFilter
from digitalearth.web.output import htmldoc

PLACE = GeoReference(geo=(6.0, 0.01, 0.0, 46.0, 0.0, -0.01), epsg=4326)


def _raster(values):
    """Return bands of values as a raster, with no missing value."""
    return Dataset.from_array(arr=values, geo_ref=PLACE, no_data_value=None)


def _node(script):
    """Run a script after the page's own; return what it logged."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    scripts = [htmldoc._asset(name) for name in htmldoc.RUNTIME_SCRIPTS]
    code = "\n".join(
        [
            "globalThis.window = globalThis; const log = [];",
            *scripts,
            script,
            "console.log(JSON.stringify(log));",
        ]
    )
    result = subprocess.run(
        [node, "-"], input=code, capture_output=True, encoding="utf-8", check=False
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


class TestAValueCannotEndTheScript:
    """A saved page holds the map's state in a script."""

    HOSTILE = "</script><script>pwned()</script>"

    @pytest.mark.parametrize("own", [False, True])
    def test_neither_data_nor_a_panel_nor_a_title_can(self, own):
        """Whichever script draws the page. The value is still there, as text."""
        data = gpd.GeoDataFrame({"n": [self.HOSTILE]}, geometry=[Point(0, 0)], crs=4326)
        m = WebMap().points(data).panel(self.HOSTILE)
        if own:
            m.cursor_position()
        page = m.to_html(title="</title><script>pwned()</script>")
        assert "<script>pwned()" not in page
        assert "pwned()" in page

    def test_a_page_with_nothing_to_escape_is_the_librarys(self):
        """Byte for byte."""
        widget = WebMap()._build_map_widget()
        assert PageWriter(widget).html(title="t") == widget.to_html(title="t")


class TestPackedRasters:
    """A file that stores 0.5 as 5000, with a scale of 0.0001."""

    @pytest.fixture
    def packed(self):
        """Return three packed bands, the last with an offset."""
        raster = _raster(np.arange(192, dtype="int16").reshape(3, 8, 8) * np.int16(50))
        raster.bands.scale = [0.0001, 0.0001, 0.01]
        raster.bands.offset = [0.0, 0.0, -10.0]
        return raster

    def test_the_page_unpacks_what_it_colours(self, packed, tmp_path):
        """The limits are in what the numbers stand for."""
        route = TileRoute("cog", tmp_path / "a.tif")
        m = WebMap().field(packed, band=3, cmap="gray", vmin=0, vmax=10, tiles=route)
        colors = m._renderer.drawn[m.layer_ids[0]].source_spec["colors"]
        assert colors["unpack"] == [[0.01, -10.0]]
        painted = _node(
            f"const paint = DE.cogPainter({json.dumps(colors)});"
            "for (const stored of [1000, 1500, 2000]) {"
            "  const color = new Uint8ClampedArray(4); paint([0, 0, stored], color, {}); log.push(color[0]); }"
        )
        assert painted == [0, 128, 255]

    def test_three_bands_are_unpacked_each_by_its_own_scale(self, packed, tmp_path):
        """And bands that are not packed say nothing."""
        limits = [(0, 1), (0, 1), (0, 10)]
        route = TileRoute("cog", tmp_path / "a.tif")
        m = WebMap().rgb_composite(packed, (1, 2, 3), limits=limits, tiles=route)
        colors = m._renderer.drawn[m.layer_ids[0]].source_spec["colors"]
        painted = _node(
            f"const color = new Uint8ClampedArray(4); DE.cogPainter({json.dumps(colors)})"
            "([10000, 5000, 1500], color, {}); log.push([...color]);"
        )
        assert painted == [[255, 128, 128, 255]]
        plain = WebMap().field(
            _raster(np.eye(8)), tiles=TileRoute("cog", tmp_path / "b.tif")
        )
        held = plain._renderer.drawn[plain.layer_ids[0]].source_spec["colors"]
        assert "unpack" not in held

    @pytest.mark.parametrize("kind", ["int8", "int16", "uint16", "int32", "float32"])
    def test_the_page_is_told_what_opaque_is_in_the_file(self, kind, tmp_path):
        """A number too high would draw the file half transparent, or not at all."""
        path = tmp_path / "a.tif"
        raster = _raster(np.full((20, 20), 5, dtype=kind))
        m = WebMap().field(raster, vmin=0, vmax=9, tiles=TileRoute("cog", path))
        colors = m._renderer.drawn[m.layer_ids[0]].source_spec["colors"]
        bits = colors.get("opaque_bits", np.dtype(kind).itemsize * 8)
        assert Dataset.read_file(str(path)).io.read_array()[-1].max() == 2**bits - 1


class TestTheLimitsOfAPaddedFile:
    """A file on a grid of tiles is padded with zeros, under a band of transparency."""

    @pytest.fixture
    def padded(self, tmp_path):
        """Return a file as GDAL writes it: three bands from 2000 to 3000, without a missing value."""
        from pyramids.dataset.cog import Tiling

        heights = np.linspace(2000, 3000, 400, dtype="float32").reshape(20, 20)
        path = tmp_path / "padded.tif"
        _raster(np.stack([heights] * 3)).cog.to_cog(
            path, tiling=Tiling(scheme="GoogleMapsCompatible")
        )
        return Dataset.read_file(str(path))

    def test_the_padding_is_not_measured(self, padded):
        """It pulled the lower limit to 0, and the relief lost its colours."""
        low, high = _scan_limits(padded, 1, vmin=None, vmax=None, opaque_only=True)
        assert 1990 < low < 2050
        assert 2950 < high < 3010
        for low, high in _composite_limits(padded, (1, 2, 3), opaque_only=True):
            assert 1990 < low < high < 3010


class TestWhichBandsAreAPicture:
    """`cog(bands=None)`."""

    @pytest.mark.parametrize(
        ("count", "kind", "drawn"),
        [
            (1, "uint8", (1,)),
            (3, "uint8", (1, 2, 3)),
            (4, "uint8", (1, 2, 3)),
            (5, "uint8", (1,)),
            (3, "uint16", (1,)),
        ],
    )
    def test_three_or_four_bands_of_bytes_are(self, count, kind, drawn):
        """More of them are measurements, whatever they are stored as."""
        raster = _raster(np.zeros((count, 8, 8), dtype=kind))
        assert chosen_bands(raster, None, call="cog()") == drawn

    def test_a_file_that_does_not_name_its_colours_is_not_left_to_the_page(self):
        """The page would draw it in greys."""
        assert not names_its_colors(_raster(np.zeros((3, 8, 8), dtype="uint8")))

    def test_a_band_number_may_come_from_numpy(self):
        """And a fraction is refused as what it is."""
        raster = _raster(np.zeros((3, 8, 8), dtype="uint8"))
        assert chosen_bands(raster, np.int64(2), call="cog()") == (2,)
        assert chosen_bands(raster, np.array([3, 2, 1]), call="cog()") == (3, 2, 1)
        with pytest.raises(ValueError, match="one band, or three"):
            chosen_bands(raster, 1.5, call="cog()")


class TestLayouts:
    """Maps that share a camera."""

    @staticmethod
    def _tour():
        """Return a map that flies between two places."""
        return WebMap().tour([{"center": (0, 0)}, {"center": (9, 9)}])

    def test_the_first_map_leads_whichever_is_loaded_first(self):
        """The slow first map joins last here."""
        logged = _node(
            """const make = (name) => ({ name, on() {}, once() {}, getCenter: () => name, getZoom: () => 1,
                 getBearing: () => 0, getPitch: () => 0, getMaxPitch: () => 60,
                 jumpTo: ({ center }) => log.push([name, center]) });
            DE.calls.linkCamera(make("second"), "g", false);
            DE.calls.linkCamera(make("third"), "g", false);
            log.push("first");
            DE.calls.linkCamera(make("first"), "g", true);"""
        )
        assert logged == ["first", ["second", "first"], ["third", "first"]]

    @pytest.mark.parametrize(
        ("limits", "raised"),
        [((60, 85), [[0, 85]]), ((85, 60), [[1, 85]]), ((60, 60), [])],
    )
    def test_linked_maps_tilt_as_far_as_each_other(self, limits, raised):
        """Whichever of them can be tilted further, and before any of them is moved."""
        logged = _node(
            f"""const make = (limit, place) => ({{ on() {{}}, once() {{}}, getCenter: () => 0, getZoom: () => 1,
                 getBearing: () => 0, getPitch: () => 0, getMaxPitch: () => limit, jumpTo() {{}},
                 setMaxPitch: (to) => log.push([place, limit = to]) }});
            {list(limits)}.map(make).forEach((map, place) => DE.calls.linkCamera(map, "g", place === 0));"""
        )
        assert logged == raised

    def test_linked_maps_play_one_tour(self):
        """Two would pull the shared camera between them. Maps that are not linked play their own."""
        assert panels(self._tour(), self._tour()).to_html().count('"keyframes"') == 1
        apart = panels(self._tour(), self._tour(), link=False)
        assert apart.to_html().count('"keyframes"') == 2

    def test_a_map_keeps_what_its_layout_does_not_play(self, trajectories):
        """Its moving trips are played beside the one tour, and on a page of its own it flies again."""
        second = self._tour().trips(trajectories)
        together = panels(self._tour(), second).to_html()
        assert together.count('"keyframes"') == 1
        assert together.count('"layerId"') == 1
        assert second.to_html().count('"keyframes"') == 1

    def test_a_swipe_plays_what_its_maps_do(self):
        """As maps side by side do."""
        assert swipe(WebMap(), self._tour()).to_html().count('"keyframes"') == 1
        assert '"keyframes"' not in swipe(WebMap(), WebMap()).to_html()

    def test_the_older_way_to_write_a_swipe_plays_them_too(self):
        """One tour, because the maps share a camera."""
        page = swipe_html(self._tour(), self._tour())
        assert page.count('"keyframes"') == 1


class TestSelecting:
    """`selectable()`, `features_within()` and a dragged box."""

    def test_a_cluster_is_not_a_row(self):
        """A bubble is several of them."""
        data = gpd.GeoDataFrame(geometry=[Point(0, 0), Point(1, 1)], crs=4326)
        m = WebMap().cluster(data)
        (clusters,) = m.layer_ids
        with pytest.raises(ValueError, match="holds no whole features"):
            m.selectable(clusters)
        with pytest.raises(ValueError, match="no layer to select in"):
            m.on_select(print)

    def test_a_drawn_shape_finds_what_the_layer_placed(self):
        """The data has no CRS of its own; the layer was told it."""
        amersfoort = gpd.GeoDataFrame(
            {"n": ["here", "far"]},
            geometry=[Point(155_000, 463_000), Point(0, 300_000)],
        )
        m = WebMap().labels(amersfoort, "n", crs=28992, name="l").measure()
        shape = gpd.GeoSeries([box(5.3, 52.1, 5.5, 52.2)]).__geo_interface__[
            "features"
        ][0]
        m.render().draw_feature_collection_all = {"features": [shape]}
        assert list(m.features_within("l")["n"]) == ["here"]

    def test_a_view_answers_for_the_data_it_shows(self):
        """A map shown in two cells, with its layer replaced in between."""
        told = []
        data = gpd.GeoDataFrame(
            {"n": [1, 2]}, geometry=[Point(0, 0), Point(1, 1)], crs=4326
        )
        m = WebMap().points(data, name="w").on_select(told.append)
        earlier = m.render()
        m.remove_layer("w").points(data, name="other")
        m.render()
        earlier.selected = {"selected": {"w": [1]}, "bounds": None}
        assert told == [[1]]

    def test_the_outlines_of_a_step_go_with_it(self):
        """The time slider hides one step's layer and shows the next one's."""
        visits = gpd.GeoDataFrame(
            {"time": [1, 2]}, geometry=[Point(0, 0), Point(1, 1)], crs=4326
        )
        m = WebMap().timeslider(visits).selectable("1").highlight("1")
        m.render()
        told = []
        m._widget.set_visibility = lambda layer, shown: told.append((layer, shown))
        m._step_shower(m._widget, m._temporal)(2)
        assert told == [
            ("1", False),
            ("1-highlight", False),
            ("1-selected", False),
            ("2", True),
        ]

    def test_the_box_of_a_turned_map_is_whole(self):
        """Turned by a quarter, the corners swap their degrees."""
        logged = _node(
            """globalThis.document = { createElement: () => ({ style: {}, remove() {} }),
              addEventListener: (event, run) => (heard[event] = run), removeEventListener() {} };
            const heard = {};
            const map = { boxZoom: { disable() {} }, on: (event, run) => (heard[event] = run),
              fire: (_event, said) => log.push(said.bounds), getLayer: () => ({ type: "circle", source: "s" }),
              getPaintProperty: () => 1, getFilter() {}, getStyle: () => ({ layers: [{ id: "a" }] }), addLayer() {},
              queryRenderedFeatures: () => [], getContainer: () => ({ appendChild() {} }),
              getCanvasContainer: () => ({ getBoundingClientRect: () => ({ left: 0, top: 0 }) }),
              unproject: ([x, y]) => ({ lng: x + y, lat: x - y }) };
            DE.calls.selectLayer(map, "a", { color: "red", width: 1 });
            const keys = { shiftKey: true, button: 0 };
            heard.mousedown({ point: { x: 0, y: 0 }, originalEvent: keys, preventDefault() {} });
            heard.mouseup({ clientX: 10, clientY: 20 });"""
        )
        assert logged == [[0, -20, 30, 10]]


class TestSkewedColumns:
    """`bivariate()` of a column that is mostly one value, which the default cut makes one class of."""

    @pytest.mark.parametrize("skewed", ["a", "b", "both"])
    def test_the_expression_has_no_step_without_an_edge(self, skewed):
        """MapLibre refuses one, and the layer was then missing from the map."""
        flat, spread = [0] * 9 + [1, 2, 3], list(range(12))
        data = gpd.GeoDataFrame(
            {
                "a": flat if skewed != "b" else spread,
                "b": flat if skewed != "a" else spread,
            },
            geometry=[box(i, 0, i + 1, 1) for i in range(12)],
            crs=4326,
        )
        m = WebMap().bivariate(data, "a", "b", name="t")

        def steps(part):
            """Yield every `step` inside an expression."""
            if isinstance(part, (list, tuple)):
                if part and part[0] == "step":
                    yield part
                for each in part:
                    yield from steps(each)

        paint = m.get_layer("t").symbology.props["paint"]["fill-color"]
        assert all(len(step) >= 5 for step in steps(paint)), paint


class TestControls:
    """What a control offers, and stops doing."""

    def test_the_shape_is_not_a_column_to_choose_from(self):
        """The page could not be written with it."""
        data = gpd.GeoDataFrame(
            {"v": [1, 2]}, geometry=[Point(0, 0), Point(1, 1)], crs=4326
        )
        m = WebMap().points(data, name="p")
        with pytest.raises(KeyError, match="no column 'geometry'"):
            m.filter_control("p", "geometry")

    @pytest.mark.parametrize("asked", [5, "5"])
    def test_a_column_named_by_a_number_is_refused_by_name(self, asked):
        """The page looks a value up by text, and the table by the number."""
        data = gpd.GeoDataFrame({5: [1, 2]}, geometry=[Point(0, 0)] * 2, crs=4326)
        m = WebMap().points(data, name="p")
        with pytest.raises(KeyError, match="layer 'p' has no column"):
            m.filter_control("p", asked)

    def test_a_layer_the_page_could_not_draw_stops_nothing(self):
        """The rest of the map is drawn, without a control for what is not there."""
        logged = _node(
            """const map = { getLayer: () => undefined, addControl: () => log.push("panel") };
            DE.calls.addFilterControl(map, "top-left", ["gone"], { column: "a", kind: "choice", choices: [1] });
            log.push("next");"""
        )
        assert logged == ["next"]

    @pytest.mark.parametrize("shape", [Point(0, 0), MultiPoint([(0, 0), (1, 1)])])
    def test_labels_of_points_have_no_line_to_follow(self, shape):
        """MapLibre would draw none of them."""
        data = gpd.GeoDataFrame({"n": ["a"]}, geometry=[shape], crs=4326)
        m, along = WebMap(), LabelPlacement(along_line=True)
        with pytest.raises(ValueError, match="every feature is a point"):
            m.labels(data, "n", placement=along)

    def test_a_table_without_rows_has_no_points_to_refuse(self):
        """Such as the rivers of an area that has none."""
        none = gpd.GeoDataFrame({"n": []}, geometry=[], crs=4326)
        m = WebMap().labels(none, "n", placement=LabelPlacement(along_line=True))
        assert len(m.layer_ids) == 1

    def test_numbers_are_listed_in_their_own_order(self):
        """Not as text, where 10 comes before 2."""
        listed = ViewerFilter("c", "choice").control(pd.Series([10, 2, 1]))
        assert listed["choices"] == [1, 2, 10]

    @pytest.mark.parametrize(("kind", "advised"), [("range", True), ("window", False)])
    def test_a_refusal_advises_only_what_can_be_done(self, kind, advised):
        """A time line has no other kind to try."""
        months = pd.Series(["Jan", "Feb"])
        chosen = ViewerFilter("month", kind)
        with pytest.raises(ValueError) as refused:
            chosen.control(months)
        assert ('kind="choice"' in str(refused.value)) is advised

    def test_a_number_keeps_its_decimals_unless_told(self):
        """As it does in a popup."""
        text = label_expression(DetailField("v", kind="number"), caller="labels()")
        assert text[2][2][2]["max-fraction-digits"] == 20

    def test_no_decimals_is_not_the_same_as_none_asked_for(self):
        """MapLibre reads a bare 0 as no answer, and writes up to three decimals then."""
        whole = DetailField("v", kind="number", digits=0)
        written = label_expression(whole, caller="labels()")[2][2][2]
        assert written["min-fraction-digits"] == ["literal", 0]
        assert written["max-fraction-digits"] == ["literal", 0]

    @pytest.mark.parametrize("asked", ["FALSE", False, 0])
    def test_a_service_is_told_what_was_asked(self, asked):
        """Text that says false is not true, and `styles` may be given either way."""
        m = WebMap().wms(
            "https://ows.example/wms",
            "a",
            parameters={"transparent": asked, "styles": "dark"},
            name="w",
        )
        (template,) = m._renderer.drawn["w"].source_spec["tiles"]
        assert "transparent=FALSE" in template
        assert "styles=dark" in template

    @pytest.mark.parametrize(
        "corners", [[1, 2, 3, 4], [[0, 1], [1, 1], [1, 0], [0, float("nan")]]]
    )
    def test_corners_that_are_not_pairs_are_refused_by_name(self, corners):
        """Rather than by what Python cannot do with them, or by a map that shows nothing."""
        m = WebMap()
        with pytest.raises(ValueError, match=r"video_overlay\(corners"):
            m.video_overlay("a.mp4", corners)
