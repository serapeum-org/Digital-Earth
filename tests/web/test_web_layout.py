"""Maps side by side and one over the other: what each is told, and the page they are written to.

`test_web_export_smoke.py` moves them in a browser. The whole file `importorskip`s maplibre, so it SKIPs under `-e dev`
and RUNs under `-e web`.
"""

import json
import shutil
import subprocess

import pytest

pytest.importorskip("maplibre", reason="the web tier needs the web environment")

import geopandas as gpd
from shapely.geometry import Point

from digitalearth.web import MapLayout, TileRoute, WebMap, panels, swipe
from digitalearth.web.client.page import OWN_CALLS
from digitalearth.web.output import htmldoc


def _told(widget):
    """Return the layout calls a map's widget holds."""
    calls = widget.to_dict()["calls"]
    return [name for name, _ in calls if name in {"linkCamera", "swipeOver"}]


class TestInANotebook:
    """`render()`."""

    def test_panels_share_a_group_of_their_own(self):
        """Two layouts on one page do not move each other."""
        one, other = panels(WebMap(), WebMap()), panels(WebMap(), WebMap())
        groups = []
        for layout in (one, other):
            for widget in layout.render().children:
                assert _told(widget) == ["linkCamera"]
                groups.append(dict(widget.to_dict()["calls"])["linkCamera"][0])
        assert groups[0] == groups[1] != groups[2] == groups[3]
        assert {"linkCamera", "swipeOver"} <= OWN_CALLS

    def test_maps_that_are_not_linked_are_told_nothing(self):
        """Each moves on its own."""
        box = panels(WebMap(), WebMap(), WebMap(), cols=2, link=False).render()
        assert [_told(widget) for widget in box.children] == [[], [], []]
        assert box.layout.grid_template_columns == "repeat(2, minmax(0, 1fr))"

    def test_a_swipe_puts_both_in_one_cell(self):
        """And the second is the one that is clipped."""
        box = swipe(WebMap(), WebMap()).render()
        assert [_told(widget) for widget in box.children] == [
            ["linkCamera"],
            ["linkCamera", "swipeOver"],
        ]
        assert {widget.layout.grid_area for widget in box.children} == {"1 / 1 / 2 / 2"}

    def test_a_map_with_a_time_slider_can_be_a_panel(self):
        """The call goes to the map inside the slider's box."""
        visits = gpd.GeoDataFrame(
            {"time": [1, 2]}, geometry=[Point(0, 0), Point(1, 1)], crs=4326
        )
        timed = WebMap().timeslider(visits)
        panels(timed, WebMap()).render()
        assert _told(timed._widget) == ["linkCamera"]

    def test_a_cell_holds_the_maps_and_a_page_of_them(self, monkeypatch):
        """The page stands in where there are no widgets, and is all there is when they are switched off."""
        layout = panels(WebMap(height=300), WebMap(), WebMap(), cols=2)
        bundle = layout._repr_mimebundle_()
        data = bundle[0] if isinstance(bundle, tuple) else bundle
        assert "application/vnd.jupyter.widget-view+json" in data
        assert "height:1032px" in data["text/html"], "two rows of 500 px and their gaps"
        monkeypatch.setattr(WebMap, "_resolve_inline_mode", lambda self: "static")
        assert set(layout._repr_mimebundle_()) == {"text/html", "text/plain"}


class TestOnAPage:
    """`save()` and `to_html()`."""

    def test_every_map_is_on_the_page_and_joins_the_group(self, tmp_path):
        """In a grid, and unlinked maps join none."""
        page = panels(WebMap(), WebMap(), cols=1).save(tmp_path / "m.html", title="Two")
        text = page.read_text("utf-8")
        assert "<title>Two</title>" in text
        assert "repeat(1,minmax(0,1fr))" in text
        assert text.count("window.DE.calls.linkCamera(m,") == 2
        assert "linkCamera(m," not in panels(WebMap(), WebMap(), link=False).to_html()

    def test_a_swipe_is_the_page_save_swipe_writes(self):
        """One feature, whichever way it is asked for."""
        assert 'window.DE.swipe("de-swipe"' in swipe(WebMap(), WebMap()).to_html()

    def test_tiles_beside_the_page_are_found_from_it(self, dataset, tmp_path):
        """As when one map is saved."""
        tiles = TileRoute("xyz", tmp_path / "tiles", zooms=(9, 9))
        m = WebMap().field(dataset, tiles=tiles)
        (tmp_path / "pages").mkdir()
        page = panels(m, WebMap()).save(tmp_path / "pages" / "m.html")
        assert '"../tiles/{z}/{x}/{y}.png"' in page.read_text("utf-8")

    def test_a_page_without_a_network_holds_the_engine(self, monkeypatch):
        """Fetched when it is written."""
        from digitalearth.web.output.export import ExportMixin

        monkeypatch.setattr(
            ExportMixin, "_inline_offline_assets", staticmethod(lambda page: "inlined")
        )
        assert panels(WebMap(), WebMap()).to_html(offline=True) == "inlined"


class TestWhatIsRefused:
    """Before anything is drawn."""

    def test_one_map_is_not_a_layout(self):
        """It shows itself."""
        single = WebMap()
        with pytest.raises(ValueError, match="two or more maps; got 1"):
            panels(single)

    @pytest.mark.parametrize("cols", [0, 1.5, True])
    def test_a_row_holds_a_whole_number_of_maps(self, cols):
        """And no more than there are."""
        pair = WebMap(), WebMap()
        with pytest.raises(ValueError, match="whole number of maps"):
            panels(*pair, cols=cols)
        assert panels(*pair, cols=9).cols == 2

    def test_a_map_with_something_around_it_is_not_swiped(self):
        """The two would not lie over each other."""
        picker = WebMap().basemap_picker()
        plain = WebMap()
        with pytest.raises(ValueError, match="the after map"):
            swipe(plain, picker)

    def test_a_layout_is_a_value(self):
        """It holds the maps in the order they were given."""
        one, two = WebMap(), WebMap()
        assert isinstance(swipe(one, two), MapLayout)
        assert swipe(one, two).maps == (one, two)


def test_the_script_links_every_map_and_forgets_a_closed_one():
    """`de_layout.js` itself: one move is one move of each other map, with nothing coming back."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    stand_in = """
    globalThis.window = globalThis;
    const log = [];
    const make = (name) => {
      const heard = {};
      const map = { name, at: name, heard, on: (e, run) => (heard[e] = run), once: (e, run) => (heard[e] = run),
        getCenter: () => map.at, getZoom: () => 1, getBearing: () => 0, getPitch: () => 0,
        jumpTo: ({ center }) => { log.push([name, center]); map.at = center; heard.move?.(); } };
      return map;
    };
    """
    script = """
    const [a, b, c] = ["a", "b", "c"].map(make);
    for (const map of [a, b, c]) DE.calls.linkCamera(map, "g");
    log.push("moved"); b.at = "far"; b.heard.move();
    c.heard.remove();
    log.push("closed"); a.at = "near"; a.heard.move();
    """
    scripts = [htmldoc._asset(name) for name in htmldoc.RUNTIME_SCRIPTS]
    code = "\n".join([stand_in, *scripts, script, "console.log(JSON.stringify(log));"])
    result = subprocess.run(
        [node, "-"], input=code, capture_output=True, encoding="utf-8", check=False
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == [
        ["b", "a"],
        ["c", "a"],
        "moved",
        ["a", "far"],
        ["c", "far"],
        "closed",
        ["b", "near"],
    ]
