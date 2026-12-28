"""One place decides which script draws a saved page, and all three ways of writing one go through it.

The whole file `importorskip`s maplibre, so it SKIPs under `-e dev` and RUNs under `-e web`.
"""

import geopandas as gpd
import pytest
from shapely.geometry import LineString, Point

pytest.importorskip("maplibre", reason="the web tier needs the web environment")

from digitalearth.web import WebMap
from digitalearth.web.client.page import PageWriter

#: What each script leaves on the page it draws.
THEIRS, OURS = "pymaplibregl(data);", "window.DE.buildMap("


@pytest.fixture
def plain():
    """Return a map that does nothing by itself."""
    points = gpd.GeoDataFrame(geometry=[Point(0, 0)], crs=4326)
    return WebMap(height=300).points(points)


@pytest.fixture
def animated():
    """Return a map that plays a trajectory."""
    track = gpd.GeoDataFrame(
        {"t": [[0.0, 1.0]]}, geometry=[LineString([(0, 0), (1, 1)])], crs=4326
    )
    return WebMap(height=300).trips(track, timestamps="t")


def _pages(web_map, folder):
    """Return the page each of the three ways of writing one produces."""
    saved = web_map.save(folder / "map.html").read_text("utf-8")
    return [saved, web_map.to_html(), web_map._export_fallback_html()]


def test_a_plain_map_keeps_the_upstream_page(plain, tmp_path):
    """As a page of its own, and unchanged apart from what the caller asked for. A cell shares its page with others."""
    saved, written, cell = _pages(plain, tmp_path)
    for page in (saved, written):
        assert THEIRS in page
        assert OURS not in page
    assert OURS in cell
    assert THEIRS not in cell
    widget = plain._build_map_widget(base_dir=".")
    assert PageWriter(widget).html(title="t") == widget.to_html(title="t")


def test_a_map_that_plays_uses_our_page(animated, tmp_path):
    """The other script never hands the map to a clock."""
    for page in _pages(animated, tmp_path):
        assert OURS in page
        assert THEIRS not in page


@pytest.mark.parametrize("kind", ["plain", "animated"])
def test_a_cell_gets_the_maps_height_and_an_id_of_its_own(request, kind):
    """Several maps in one exported notebook share a page (#642)."""
    web_map = request.getfixturevalue(kind)
    first, second = web_map._export_fallback_html(), web_map._export_fallback_html()
    assert "height:300px" in first
    assert "digitalearth-map-" in first
    assert first != second


def test_a_page_takes_the_options_of_the_script_that_draws_it(plain):
    """A style given to `to_html` still reaches the map's element."""
    assert "height:123px" in plain.to_html(style="height:123px;")
