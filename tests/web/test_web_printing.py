"""A web map on a page for print: `save_print()`."""

import sys

import pytest

pytest.importorskip("maplibre", reason="the web tier needs the web environment")

import geopandas as gpd
from PIL import Image
from shapely.geometry import box

from digitalearth.web import WebMap
from digitalearth.web.output import printing
from digitalearth.web.output.printing import PrintPage, page_picture

VIEW = {"lat": 0.0, "zoom": 5.0, "bearing": 0.0, "pitch": 0.0}


@pytest.fixture
def web_map():
    """Return a map with one layer."""
    areas = gpd.GeoDataFrame(geometry=[box(4, 52, 5, 53)], crs=4326)
    return WebMap().polygons(areas).navigation()


@pytest.fixture
def browser(monkeypatch):
    """Stand in for the browser: a picture of one colour, and what was asked for it."""
    asked = {"view": dict(VIEW)}

    def picture(html, container, pixels, dpi):
        """Remember the page and hand back a small green picture."""
        asked.update(html=html, container=container, pixels=pixels, dpi=dpi)
        return Image.new("RGB", (40, 20), "#00aa00"), asked["view"]

    monkeypatch.setattr(printing, "page_picture", picture)
    return asked


def _furniture(monkeypatch):
    """Record what is drawn around the map, in place of drawing it."""
    from cleopatra.styling import furniture

    drawn = {}
    monkeypatch.setattr(
        furniture,
        "add_scale_bar",
        lambda ax, length, spec: drawn.update(bar=(length, spec.label)),
    )
    monkeypatch.setattr(
        furniture, "add_north_arrow", lambda ax, turn, spec: drawn.update(arrow=turn)
    )
    return drawn


class TestThePage:
    """`PrintPage`: where things stand."""

    @pytest.mark.parametrize(
        ("options", "size", "map_size"),
        [
            ({}, (297, 210), (277, 190)),
            ({"landscape": False}, (210, 297), (190, 277)),
            ({"title": "a", "caption": "b"}, (297, 210), (277, 171)),
            ({"paper": (100, 80), "landscape": False}, (100, 80), (80, 60)),
        ],
    )
    def test_the_map_gets_what_the_rest_leaves(self, options, size, map_size):
        """A size of your own lies as you wrote it."""
        page = PrintPage(**options)
        assert (page.size, page.map_size) == (size, map_size)

    @pytest.mark.parametrize(
        ("options", "message"),
        [
            ({"paper": "B5"}, "got 'B5'"),
            ({"paper": (30, 200)}, "no room"),
            ({"dpi": 5000}, "50 to 1200"),
        ],
    )
    def test_a_page_no_map_fits_on_is_refused(self, options, message):
        """Before a browser is started for it."""
        with pytest.raises(ValueError, match=message):
            PrintPage(**options)


class TestThePrint:
    """`save_print()`."""

    def test_the_page_has_the_size_of_the_paper(self, web_map, browser, tmp_path):
        """And the map is drawn as large and as fine as the print needs."""
        path = web_map.save_print(tmp_path / "map.png", dpi=100, title="Areas")
        assert Image.open(path).size == (1169, 826)
        assert (browser["pixels"], browser["dpi"]) == ((1047, 673), 100)
        assert f'id="{browser["container"]}"' in browser["html"]

    @pytest.mark.parametrize("ending", ["pdf", "svg", "jpg"])
    def test_the_other_formats(self, web_map, browser, tmp_path, ending):
        """Each by its ending."""
        path = web_map.save_print(tmp_path / f"map.{ending}", paper="A5", dpi=60)
        assert path.stat().st_size > 1000

    def test_another_ending_is_refused_before_anything_is_drawn(self, web_map, browser):
        """A browser takes seconds to say the same."""
        with pytest.raises(ValueError, match=".pdf, .png"):
            web_map.save_print("map.docx")
        assert "html" not in browser

    def test_the_scale_bar_is_a_round_distance(
        self, web_map, browser, tmp_path, monkeypatch
    ):
        """At level 5 on the equator a pixel is 2446 metres, so 500 km are 204 of them."""
        drawn = _furniture(monkeypatch)
        web_map.save_print(tmp_path / "map.png", dpi=50)
        length, label = drawn["bar"]
        assert label == "500 km"
        assert length == pytest.approx(204.4, abs=0.1)

    def test_a_large_scale_is_told_in_metres(
        self, web_map, browser, tmp_path, monkeypatch
    ):
        """At level 18 the whole page is a street."""
        drawn = _furniture(monkeypatch)
        browser["view"]["zoom"] = 18
        web_map.save_print(tmp_path / "map.png", dpi=50)
        assert drawn["bar"][1] == "50 m"

    def test_the_arrow_turns_against_the_map(
        self, web_map, browser, tmp_path, monkeypatch
    ):
        """A tilted map has no one scale, so it gets no bar."""
        drawn = _furniture(monkeypatch)
        browser["view"].update(bearing=30, pitch=45)
        web_map.save_print(tmp_path / "map.png", dpi=50)
        assert drawn == {"arrow": -30}

    def test_both_can_be_left_out(self, web_map, browser, tmp_path, monkeypatch):
        """A map in a report may have its own."""
        drawn = _furniture(monkeypatch)
        web_map.save_print(
            tmp_path / "map.png", dpi=50, scale_bar=False, north_arrow=False
        )
        assert drawn == {}


def test_a_missing_browser_says_how_to_get_one(monkeypatch):
    """Playwright is not part of the extra."""
    monkeypatch.setitem(sys.modules, "playwright", None)
    monkeypatch.setitem(sys.modules, "playwright.sync_api", None)
    with pytest.raises(ImportError, match="playwright install chromium"):
        page_picture("<html/>", "print", (100, 100), 100)
