"""A web map on a page for print: `save_print()`."""

import asyncio
import io
import json
import shutil
import subprocess
import sys
import threading
import types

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
        furniture,
        "add_north_arrow",
        lambda ax, turn, spec: (
            drawn.update(arrow=turn) or types.SimpleNamespace(patches=[], texts=[])
        ),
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
            ({"paper": "A3", "dpi": 1200}, "at most 994 dpi; got 1200"),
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
        path = web_map.save_print(
            tmp_path / "map.png", dpi=100, title="Areas", caption="Made up"
        )
        assert Image.open(path).size == (1169, 826)
        assert (browser["pixels"], browser["dpi"]) == ((1047, 646), 100)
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
    monkeypatch.setitem(sys.modules, "playwright.async_api", None)
    with pytest.raises(ImportError, match="playwright install chromium"):
        page_picture("<html/>", "print", (100, 100), 100)


class _Browser:
    """A stand-in for a headless browser that hands back a picture it was given."""

    def __init__(self, view):
        """Hold what the page would say of its map."""
        self.view, self.log = view, {}

    async def __aenter__(self):
        """Start."""
        return self

    async def __aexit__(self, *_):
        """Stop."""

    @property
    def chromium(self):
        """Be the launcher too."""
        return self

    async def launch(self):
        """Be the browser."""
        return self

    async def new_page(self, **options):
        """Remember the window, and be the page."""
        self.log.update(options)
        return self

    async def goto(self, uri):
        """Remember the address."""
        self.log["uri"] = uri

    async def add_style_tag(self, content):
        """Remember what is hidden."""
        self.log["css"] = content

    def set_default_timeout(self, wait):
        """Remember the patience."""
        self.log["wait"] = wait

    async def evaluate(self, script, asked):
        """Answer for the map."""
        self.log["container"] = asked[0]
        return self.view

    def locator(self, selector):
        """Be the element."""
        self.log["selector"] = selector
        return self

    async def screenshot(self):
        """Return a picture as a file holds it."""
        held = io.BytesIO()
        Image.new("RGB", (6, 4), "#0000ff").save(held, format="PNG")
        return held.getvalue()

    async def close(self):
        """Remember it was closed."""
        self.log["closed"] = True


@pytest.fixture
def stand_in(monkeypatch):
    """Put a stand-in where Playwright would be, and return a function that makes one."""

    def install(view):
        """Install a browser whose page answers `view`."""
        browser = _Browser(view)
        module = types.ModuleType("playwright.async_api")
        module.async_playwright = lambda: browser
        monkeypatch.setitem(sys.modules, "playwright", types.ModuleType("playwright"))
        monkeypatch.setitem(sys.modules, "playwright.async_api", module)
        return browser

    return install


def test_the_browser_draws_the_map_as_fine_as_the_print(stand_in):
    """A window of the map's size, with more pixels in it."""
    browser = stand_in(VIEW)
    picture, view = page_picture("<html/>", "print", (600, 400), 288)
    assert (picture.size, view) == ((6, 4), VIEW)
    assert browser.log["viewport"] == {"width": 600, "height": 400}
    assert (browser.log["device_scale_factor"], browser.log["selector"]) == (
        3,
        "#print",
    )
    assert browser.log["closed"]


def test_a_page_without_a_map_is_told(stand_in):
    """And the browser is closed all the same."""
    browser = stand_in(None)
    with pytest.raises(RuntimeError, match="drew no map"):
        page_picture("<html/>", "print", (600, 400), 96)
    assert browser.log["closed"]


#: A map that has loaded already, and so never tells of it again. It is busy for the first `busy` times it is asked.
_LOADED_MAP = """
let asked = 0;
const map = {
  _deReady: READY,
  isStyleLoaded: () => false,
  loaded: () => ++asked > BUSY,
  areTilesLoaded: () => true,
  once: () => {},
  getContainer: () => ({ querySelector: () => null }),
  getCanvas: () => ({ width: 9 }),
  getCenter: () => ({ lat: 52 }), getZoom: () => 7, getBearing: () => 0, getPitch: () => 0,
};
globalThis.window = { DE: { maps: { print: map } } };
"""


@pytest.mark.parametrize(
    ("ready", "busy", "expected"),
    [
        (
            "true",
            "3",
            {
                "lat": 52,
                "zoom": 7,
                "bearing": 0,
                "pitch": 0,
                "whole": True,
                "drawn": 9,
                "problem": None,
            },
        ),
        (
            "true",
            "1e9",
            {
                "lat": 52,
                "zoom": 7,
                "bearing": 0,
                "pitch": 0,
                "whole": False,
                "drawn": 9,
                "problem": None,
            },
        ),
        ("false", "3", {"late": True}),
    ],
    ids=["busy for a while", "never done", "never started"],
)
def test_the_wait_for_the_map_always_ends(ready, busy, expected):
    """It asks the map again and again, because an event that has been is not told twice."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    stand_in_map = _LOADED_MAP.replace("READY", ready).replace("BUSY", busy)
    script = f"""{stand_in_map}
    ({printing._WHEN_DRAWN})(["print", 700]).then((view) => console.log(JSON.stringify(view)));
    """
    result = subprocess.run(
        [node, "-"], input=script, capture_output=True, encoding="utf-8", timeout=20
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip(), "the wait never ended"
    assert json.loads(result.stdout) == expected


def test_a_map_that_is_not_whole_is_printed_with_a_warning(stand_in):
    """A tile server that does not answer leaves a hole, and the print says so."""
    from loguru import logger

    said = []
    sink = logger.add(said.append, level="WARNING", format="{message}")
    stand_in({**VIEW, "whole": False, "drawn": 9, "problem": None})
    try:
        page_picture("<html/>", "print", (600, 400), 96)
    finally:
        logger.remove(sink)
    assert "had not arrived" in "".join(said)


def test_a_background_that_does_not_load_is_told(stand_in):
    """Nothing is drawn before it, so there is nothing to print."""
    stand_in({"late": True})
    with pytest.raises(
        RuntimeError, match="background had not loaded after 60 seconds"
    ):
        page_picture("<html/>", "print", (600, 400), 96)


def test_a_notebook_can_print(stand_in, web_map, tmp_path, monkeypatch):
    """A loop runs in every cell. On Windows it cannot start a browser, so the print has one of its own that can."""
    stand_in(VIEW)
    ran = {}

    def started():
        """Remember where Playwright is started."""
        ran.update(loop=asyncio.get_running_loop(), thread=threading.current_thread())
        return _Browser(dict(VIEW))

    monkeypatch.setattr(
        sys.modules["playwright.async_api"], "async_playwright", started
    )

    async def cell():
        """Print as a cell of a notebook does."""
        ran["cell"] = asyncio.get_running_loop()
        return web_map.save_print(tmp_path / "map.png", dpi=50)

    assert asyncio.run(cell()).exists()
    assert ran["loop"] is not ran["cell"]
    assert ran["thread"] is not threading.main_thread()
    if sys.platform == "win32":
        assert isinstance(ran["loop"], asyncio.ProactorEventLoop)


@pytest.mark.parametrize(
    ("told", "said"),
    [
        (
            {"drawn": 500},
            "drawn 500 pixels across and not 999, which is 144 to the inch",
        ),
        ({"problem": "Live data: no answer"}, "the map has a problem: Live data"),
        ({"drawn": 1000, "problem": None}, ""),
    ],
    ids=["too large", "a problem", "as asked"],
)
def test_what_a_print_lacks_is_said(stand_in, told, said):
    """The page itself does not show it."""
    from loguru import logger

    heard = []
    sink = logger.add(heard.append, level="WARNING", format="{message}")
    stand_in({**VIEW, **told})
    try:
        page_picture("<html/>", "print", (333, 200), 288)
    finally:
        logger.remove(sink)
    assert said in "".join(heard)
    assert bool(said) == bool(heard)


def test_a_large_print_is_drawn_as_large(web_map, browser, tmp_path):
    """MapLibre stops at 4096 pixels unless it is told that it may go on; A3 needs 4725."""
    web_map.save_print(tmp_path / "map.png", paper="A3", dpi=72)
    assert '"maxCanvasSize": [16384, 16384]' in browser["html"]


def test_the_arrow_is_seen_on_a_dark_map(web_map, browser, tmp_path, monkeypatch):
    """It is black, so it gets a light edge."""
    from cleopatra.styling import furniture

    held = {}
    draw = furniture.add_north_arrow

    def drawn(*args):
        """Draw it, and keep it."""
        held["arrow"] = draw(*args)
        return held["arrow"]

    monkeypatch.setattr(furniture, "add_north_arrow", drawn)
    web_map.save_print(tmp_path / "map.png", dpi=50)
    parts = [*held["arrow"].patches, *held["arrow"].texts]
    assert len(parts) > 1
    assert all(part.get_path_effects() for part in parts)
