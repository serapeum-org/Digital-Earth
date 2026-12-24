"""A layer mixed with what lies under it."""

import json
import shutil
import subprocess

import pytest

pytest.importorskip("maplibre", reason="the web tier needs the web environment")

import geopandas as gpd
from shapely.geometry import LineString, Point, box

from digitalearth.web import WebMap
from digitalearth.web.client.page import PageWriter
from digitalearth.web.output import htmldoc


@pytest.fixture
def parks():
    """Return a map with one polygon layer."""
    areas = gpd.GeoDataFrame(geometry=[box(4, 52, 5, 53)], crs=4326)
    return WebMap().polygons(areas, name="parks")


def _blends(web_map):
    """Return the arguments of every blend the page is told of."""
    calls = web_map._build_map_widget().to_dict()["calls"]
    return [args for name, args in calls if name == "blendLayers"]


def test_the_page_is_told_how_to_mix_the_layer(parks):
    """Only the tier's own script can do it, so that is the one the page gets."""
    parks.blend("parks", "multiply")
    assert [list(args) for args in _blends(parks)] == [[["parks"], "multiply"]]
    assert PageWriter(parks._build_map_widget()).uses_own_runtime


def test_what_a_layer_draws_beside_itself_is_mixed_too():
    """A line's arrowheads belong to the line."""
    lines = gpd.GeoDataFrame(geometry=[LineString([(4, 52), (5, 53)])], crs=4326)
    m = WebMap().lines(lines, arrows=True, name="flow").blend("flow", "add")
    ((ids, _),) = _blends(m)
    assert len(ids) == 2
    assert ids[0] == "flow"


def test_normal_lays_the_layer_over_the_others_again(parks):
    """And the page needs nothing of its own for that."""
    parks.blend("parks", "screen").blend("parks", "normal")
    assert _blends(parks) == []


def test_another_mode_is_refused(parks):
    """The message lists the ones there are."""
    with pytest.raises(ValueError, match="'multiply', 'screen', 'add'"):
        parks.blend("parks", "burn")


def test_a_layer_of_another_engine_is_refused():
    """deck.gl draws this one, which the map's painter never sees."""
    wells = gpd.GeoDataFrame(geometry=[Point(4, 52)], crs=4326)
    m = WebMap().deck_scatter(wells, name="wells")
    with pytest.raises(ValueError, match="cannot mix 'wells'.*deck_scatter"):
        m.blend("wells", "multiply")


def test_the_painter_mixes_only_while_the_layer_is_drawn():
    """Another layer, the first round and the next frame are drawn as they always were."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    script = f"""
    globalThis.DE = {{ calls: {{}} }};
    {htmldoc._asset("de_blend.js")}
    const log = [];
    class Painter {{
      constructor() {{ this.context = {{ gl: {{ DST_COLOR: 1, ONE_MINUS_SRC_ALPHA: 2 }} }}; this.renderPass = "opaque";
      }} colorModeForRenderPass() {{ return {{ blendFunction: "usual", mask: "mask" }}; }}
      opaquePassEnabledForLayer() {{ return true; }}
      getDepthModeForSublayer() {{ return this.opaquePassEnabledForLayer() ? "behind" : "in front"; }}
      renderLayer(painter, source, layer) {{
        const mode = painter.colorModeForRenderPass();
        log.push([layer.id, painter.renderPass, mode.blendFunction, mode.mask, painter.opaquePassEnabledForLayer(),
          painter.getDepthModeForSublayer()]);
      }}
    }}
    const painter = new Painter();
    const map = {{ painter, triggerRepaint() {{}} }};
    DE.calls.blendLayers(map, ["parks"], "multiply");
    for (const pass of ["offscreen", "opaque", "translucent"]) {{
      painter.renderPass = pass;
      for (const id of ["parks", "roads"]) painter.renderLayer(painter, null, {{ id }});
    }}
    console.log(JSON.stringify([log, Object.keys(painter).sort()]));
    """
    result = subprocess.run(
        [node, "-"], input=script, capture_output=True, encoding="utf-8", check=False
    )
    assert result.returncode == 0, result.stderr
    log, held = json.loads(result.stdout)
    usual = ["usual", "mask", True, "behind"]
    assert log == [
        ["parks", "offscreen", *usual],
        ["roads", "offscreen", *usual],
        ["roads", "opaque", *usual],
        ["parks", "translucent", [1, 2], "mask", False, "behind"],
        ["roads", "translucent", *usual],
    ]
    assert held == ["context", "renderLayer", "renderPass"]
