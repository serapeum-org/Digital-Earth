"""Raster files the page reads by itself: written beside it, or already on a server.

The painting is checked by running the page's script with `node` and comparing it with what the inline route paints;
`test_web_cog_smoke.py` draws one in a browser. The whole file `importorskip`s maplibre, so it SKIPs under `-e dev` and
RUNs under `-e web`.
"""

import functools
import http.server
import io
import json
import re
import shutil
import subprocess
import threading

import numpy as np
import pytest

pytest.importorskip("maplibre", reason="the web tier needs the web environment")

from pyramids.dataset import Dataset, GeoReference
from pyramids.dataset.cog import Tiling

from digitalearth.web import TileRoute, WebMap, panels
from digitalearth.web.builders.raster import _coloured_png, _composed_rgb
from digitalearth.web.output import htmldoc
from digitalearth.web.render.paint import cog_colors

DEM = "examples/data/real_dem_mont_blanc.tif"

STAND_IN = """
const log = [], heard = {}, painters = {};
globalThis.window = globalThis;
globalThis.location = { href: "https://maps.example.org/pages/m.html" };
globalThis.MaplibreCOGProtocol = { setColorFunction: (address, paint) => (painters[address] = paint) };
const map = {
  on: (event, run) => (heard[event] = run),
  getContainer: () => "box",
  addSource: (id, source) => log.push(source),
};
"""


class _Ranges(http.server.SimpleHTTPRequestHandler):
    """A file server that sends parts of a file, which Python's own does not."""

    def log_message(self, *args):
        """Keep the test output clean."""

    def do_GET(self):
        """Answer a `Range` request with that part."""
        asked = re.match(r"bytes=(\d+)-(\d*)", self.headers.get("Range") or "")
        if asked is None:
            return super().do_GET()
        with open(self.translate_path(self.path), "rb") as file:
            whole = file.read()
        first = int(asked[1])
        last = min(int(asked[2] or len(whole)), len(whole) - 1)
        self.send_response(206)
        self.send_header("Content-Range", f"bytes {first}-{last}/{len(whole)}")
        self.send_header("Content-Length", str(last - first + 1))
        self.end_headers()
        self.wfile.write(whole[first : last + 1])
        return None


def _raster(values):
    """Return bands of values as a raster in lon/lat, with no missing value."""
    place = GeoReference(geo=(6.0, 0.01, 0.0, 46.0, 0.0, -0.01), epsg=4326)
    return Dataset.from_array(arr=values, geo_ref=place, no_data_value=None)


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    """Serve a folder of files in Web Mercator and in lon/lat; return its address."""
    folder = tmp_path_factory.mktemp("served")
    mercator = Tiling(scheme="GoogleMapsCompatible")
    dem = Dataset.read_file(DEM)
    dem.cog.to_cog(folder / "dem.tif", tiling=mercator)
    dem.cog.to_cog(folder / "lonlat.tif")
    ramp = np.arange(64 * 64, dtype="uint8").reshape(64, 64)
    picture = np.stack([ramp, ramp.T, np.full_like(ramp, 90)])
    for name, values in {"photo": picture, "bands": picture.astype("float32")}.items():
        raster = _raster(values)
        if name == "photo":
            raster.bands.band_color = {0: "red", 1: "green", 2: "blue"}
        raster.cog.to_cog(folder / f"{name}.tif", tiling=mercator)
    _raster(picture).cog.to_cog(folder / "unnamed.tif", tiling=mercator)
    packed = _raster(np.arange(64 * 64, dtype="int16").reshape(64, 64))
    packed.bands.scale, packed.bands.offset = [0.001], [-2.0]
    packed.cog.to_cog(folder / "packed.tif", tiling=mercator)
    handler = functools.partial(_Ranges, directory=str(folder))
    running = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=running.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{running.server_port}"
    running.shutdown()


def _source(web_map):
    """Return the source of the map's last layer."""
    return web_map._renderer.drawn[web_map.layer_ids[-1]].source_spec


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
    return json.loads(result.stdout.splitlines()[-1])


def _painted(colors, pixels, metadata=None):
    """Return the RGBA the page gives each pixel; `None` stands for NaN."""
    return _run(
        f"const paint = DE.cogPainter({json.dumps(colors)}), about = {json.dumps(metadata or {})};"
        f"for (const pixel of {json.dumps(pixels)}) {{ const color = new Uint8ClampedArray(4);"
        "paint(pixel.map((value) => value ?? NaN), color, about); log.push([...color]); }"
    )


class TestTheWrittenFile:
    """`TileRoute("cog", path)`."""

    def test_it_is_written_on_the_grid_the_page_draws(self, tmp_path):
        """The page places tiles and does not reproject: a file in the data's own CRS drew nothing, without an error."""
        WebMap().field(
            Dataset.read_file(DEM), tiles=TileRoute("cog", tmp_path / "d.tif")
        )
        written = Dataset.read_file(str(tmp_path / "d.tif"))
        assert (written.epsg, bool(written.cog.is_cog)) == (3857, True)

    def test_the_page_paints_a_band_as_the_inline_route_does(self, tmp_path):
        """The same value gets the same colour, below, inside and above the limits."""
        from PIL import Image

        m = WebMap().field(
            Dataset.read_file(DEM),
            cmap="terrain",
            vmin=500,
            vmax=4500,
            tiles=TileRoute("cog", tmp_path / "d.tif"),
        )
        values = [0.0, 500.0, 507.9, 2500.0, 3333.3, 4500.0, 9000.0]
        inline = _coloured_png(np.array([values]), "terrain", vmin=500, vmax=4500)
        expected = np.asarray(Image.open(io.BytesIO(inline)))[0].astype(int)
        painted = np.array(_painted(_source(m)["colors"], [[v] for v in values]))
        assert np.abs(painted - expected).max() <= 1, (painted, expected)

    @pytest.mark.parametrize("via", ["rgb_composite", "hsv_composite"])
    def test_the_page_mixes_three_bands_as_the_inline_route_does(self, via, tmp_path):
        """Each band is stretched over its own limits, then read as colour."""
        stack = np.random.default_rng(1).random((3, 8, 8)) * 100
        data = _raster(stack)
        limits = [(0, 100), (10, 60), (0, 80)]
        m = getattr(WebMap(), via)(
            data, limits=limits, tiles=TileRoute("cog", tmp_path / "c.tif")
        )
        pixels = stack.reshape(3, -1).T[:12]
        spans = np.array(limits, dtype=float)
        shares = np.clip((pixels - spans[:, 0]) / (spans[:, 1] - spans[:, 0]), 0, 1)
        expected = _composed_rgb(via, shares[None])[0] * 255
        painted = np.array(_painted(_source(m)["colors"], pixels.tolist()))
        assert np.abs(painted[:, :3] - expected).max() <= 1, (painted, expected)
        assert set(painted[:, 3]) == {255}

    def test_a_band_of_one_value_is_painted_as_the_inline_route_does(self):
        """Its limits are the same number, which is no range to divide by."""
        from PIL import Image

        colors = cog_colors({"cmap": "terrain", "vmin": 5, "vmax": 5, "band": 1})
        inline = _coloured_png(np.array([[5.0]]), "terrain", vmin=5, vmax=5)
        expected = np.asarray(Image.open(io.BytesIO(inline)))[0].tolist()
        assert _painted(colors, [[5.0]]) == expected

    def test_a_missing_value_is_transparent(self):
        """A 32-bit band holds the missing value rounded, and the file names it as text."""
        colors = {"bands": [1], "ranges": [[0, 1]], "table": [[9, 9, 9, 255]] * 4}
        rounded = float(np.float32(-3.4e38))
        painted = _painted(
            colors, [[None], [-3.4e38], [rounded], [0.5]], {"noData": -3.4e38}
        )
        assert [alpha for *_, alpha in painted] == [0, 0, 0, 255]


class TestCog:
    """`cog(url)`."""

    def test_a_single_band_is_coloured_and_keyed(self, server):
        """The key and the page share the colormap and the limits."""
        m = WebMap().cog(f"{server}/dem.tif", rescale=(300, 4800), cmap="terrain")
        source = _source(m)
        assert source["url"] == f"cog://{server}/dem.tif"
        assert source["colors"]["ranges"] == [[300.0, 4800.0]]
        encoding = m.get_layer(m.layer_ids[-1]).symbology.encodings["color"]
        assert tuple(encoding.scale.as_limits()) == (300.0, 4800.0)
        west, south, east, north = source["bounds"]
        assert west < 6.86 < east
        assert south < 45.83 < north

    def test_the_limits_are_measured_when_none_are_given(self, server):
        """From an overview, not from the whole file."""
        low, high = _source(WebMap().cog(f"{server}/dem.tif"))["colors"]["ranges"][0]
        assert 300 < low < 1000 < 4000 < high < 4900

    def test_a_picture_is_drawn_as_the_file_describes_itself(self, server):
        """Its colours, its mask and its compression are the file's own business."""
        m = WebMap().cog(f"{server}/photo.tif")
        assert "colors" not in _source(m)
        assert m.get_layer(m.layer_ids[-1]).kind == "rgb"

    def test_a_picture_that_names_no_colours_is_mixed_as_it_is(self, server):
        """Left to the page it would be grey, and stretched it would change its colours."""
        colors = _source(WebMap().cog(f"{server}/unnamed.tif"))["colors"]
        assert colors["bands"] == [1, 2, 3]
        assert colors["ranges"] == [[0.0, 255.0]] * 3

    def test_a_packed_file_is_measured_in_what_it_stands_for(self, server):
        """Its numbers run from 0 to 4095, and stand for -2 to 2.095."""
        colors = _source(WebMap().cog(f"{server}/packed.tif"))["colors"]
        ((low, high),) = colors["ranges"]
        assert -2 <= low < -1.5
        assert 1.5 < high <= 2.095
        assert colors["unpack"] == [[0.001, -2.0]]
        assert colors["opaque_bits"] == 15

    def test_three_bands_can_be_chosen_and_stretched(self, server):
        """In the caller's order, over the caller's range or one measured per band."""
        colors = _source(WebMap().cog(f"{server}/bands.tif", bands=(3, 1, 2)))["colors"]
        assert (colors["bands"], colors["recipe"]) == ([3, 1, 2], "rgb")
        fixed = WebMap().cog(f"{server}/photo.tif", bands=(3, 1, 2), rescale=(0, 100))
        assert _source(fixed)["colors"]["ranges"] == [[0.0, 100.0]] * 3

    def test_bands_of_measurements_are_not_taken_for_a_picture(self, server):
        """Three bands of floats are not red, green and blue until someone says so."""
        assert _source(WebMap().cog(f"{server}/bands.tif"))["colors"]["bands"] == [1]

    @pytest.mark.parametrize(
        ("file", "options", "message"),
        [
            ("lonlat.tif", {}, "Web Mercator.*EPSG:4326"),
            ("photo.tif", {"bands": 9}, "band 9: the file has"),
            ("photo.tif", {"bands": (1, 2)}, "one band, or three"),
            ("photo.tif", {"bands": True}, "one band, or three"),
            ("photo.tif", {"bands": ()}, "one band, or three"),
            ("photo.tif", {"bands": 0}, "band 0: the file has"),
            ("photo.tif", {"bands": (1, 2, 9)}, "band 9: the file has"),
            ("photo.tif", {"cmap": "gray"}, "single band"),
            ("dem.tif", {"rescale": (5, 5)}, "lower first"),
            ("dem.tif", {"rescale": 5}, "lower first"),
            ("dem.tif", {"rescale": (0, float("inf"))}, "two finite numbers"),
            ("dem.tif", {"rescale": (float("nan"), 1)}, "two finite numbers"),
        ],
    )
    def test_what_the_page_cannot_draw_is_refused(self, server, file, options, message):
        """In Python, because the page would draw nothing."""
        m = WebMap()
        with pytest.raises(ValueError, match=message):
            m.cog(f"{server}/{file}", **options)
        assert m.layer_ids == []

    def test_a_local_file_is_pointed_at_its_own_route(self):
        """A page cannot read a path on this computer."""
        m = WebMap()
        with pytest.raises(ValueError, match="TileRoute"):
            m.cog("C:/data/dem.tif")

    def test_the_figure_redraws_it(self, server):
        """A stored figure keeps the address and the colours, and does not read the file again."""
        m = WebMap().cog(f"{server}/dem.tif", rescale=(0, 1), name="dem")
        again = WebMap.from_figure(
            type(m.figure_spec).from_dict(m.figure_spec.to_dict())
        )
        assert _source(again) == _source(m)


class TestThePage:
    """What a page with such a layer loads and does."""

    def test_only_a_map_with_a_file_loads_the_reader(self, server, tmp_path):
        """And the address of a file on a server is kept when the page is written."""
        page = (
            WebMap().cog(f"{server}/dem.tif", rescale=(0, 1)).save(tmp_path / "m.html")
        )
        text = page.read_text("utf-8")
        assert f'src="{htmldoc._COG_JS}"' in text
        assert 'addProtocol("cog"' in text
        assert f"cog://{server}/dem.tif" in text
        assert htmldoc._COG_JS not in WebMap().to_html()

    def test_a_layout_with_a_file_in_one_map_loads_the_reader(self, tmp_path):
        """Whichever of its maps it is in."""
        route = TileRoute("cog", tmp_path / "d.tif")
        with_file = WebMap().field(Dataset.read_file(DEM), tiles=route)
        text = panels(WebMap(), with_file).save(tmp_path / "m.html").read_text("utf-8")
        assert text.count(f'src="{htmldoc._COG_JS}"') == 1
        assert '"cog://d.tif"' in text

    def test_a_signed_address_keeps_its_signature(self):
        """Also when the file is drawn a second time, under another spelling of its address."""
        address = "https://data.example.org/a/d.tif?sig=a%2Fb"
        source = json.dumps({"type": "raster", "url": f"cog://{address}"})
        drawn = _run(
            f"for (const id of ['a', 'b']) DE.calls.addSource(map, id, {source});"
        )
        assert [each["url"] for each in drawn] == [
            f"cog://{address}",
            "cog://https://data.example.org/./a/d.tif?sig=a%2Fb",
        ]

    def test_a_file_is_found_beside_a_page_inside_another(self):
        """Such a page has no address of its own."""
        (source,) = _run(
            "globalThis.location = { href: 'about:srcdoc' };"
            "globalThis.document = { baseURI: 'https://maps.example.org/nb/n.html' };"
            "DE.calls.addSource(map, 'a', { type: 'raster', url: 'cog://dem.tif' });"
        )
        assert source["url"] == "cog://https://maps.example.org/nb/dem.tif"

    @pytest.mark.parametrize(
        ("bits", "about", "corrected"),
        [
            (8, {"alphaBand": 1, "bitsPerSample": [32, 32]}, [32, 8]),
            (8, {"bitsPerSample": [32]}, [32]),
            (None, {"alphaBand": 1, "bitsPerSample": [16, 16]}, [16, 16]),
        ],
        ids=["told", "no transparency", "not told"],
    )
    def test_opaque_is_what_the_file_was_written_with(self, bits, about, corrected):
        """Put right before a tile is painted, under the signed address the file was added by."""
        colors = {"bands": [1], "ranges": [[0, 1]], "table": [], "opaque_bits": bits}
        source = {"type": "raster", "url": "cog://a/d.tif?sig=a%2Fb", "colors": colors}
        _, painted = _run(
            f"""const about = {json.dumps(about)}, tile = {{ data: "tile" }};
            Object.assign(MaplibreCOGProtocol, {{
              getCogMetadata: async (address) => (address in painters ? about : {{}}),
              cogProtocol: async (asked, stop) => (log.push([about.bitsPerSample, asked.url, stop]), tile),
            }});
            DE.calls.addSource(map, "a", {json.dumps(source)});
            const said = console.log;
            console.log = () => {{}};
            DE.cogProtocol({{ url: log[0].url + "/7/63/45" }}, "stop").then((got) => {{
              if (got === tile) said(JSON.stringify(log));
            }});"""
        )
        address = "cog://https://maps.example.org/pages/a/d.tif?sig=a%2Fb"
        assert painted == [corrected, f"{address}/7/63/45", "stop"]

    def test_a_file_drawn_twice_keeps_both_ways_of_colouring(self):
        """The library holds one per address, so the second gets another spelling of the same address."""
        source = {
            "type": "raster",
            "url": "cog://../dem.tif",
            "colors": {"bands": [1], "ranges": [[0, 1]]},
        }
        first, second, painters = _run(
            f"for (const id of ['a', 'b']) DE.calls.addSource(map, id, {json.dumps(source)});"
            "log.push(Object.keys(painters));"
        )
        assert first == {
            "type": "raster",
            "url": "cog://https://maps.example.org/dem.tif",
        }
        assert second["url"] == "cog://https://maps.example.org/./dem.tif"
        assert painters == [each["url"][len("cog://") :] for each in (first, second)]

    def test_a_file_that_cannot_be_read_is_reported_on_the_map(self):
        """And another source's trouble is not blamed on it."""
        logged = _run(
            "DE.showProblem = (box, error) => log.push([box, error.message]);"
            "DE.calls.addSource(map, 'a', { type: 'raster', url: 'cog://dem.tif' });"
            "heard.error({ sourceId: 'other' });"
            "heard.error({ sourceId: 'a', error: new Error('Request failed') });"
        )
        assert len(logged) == 2, logged
        box, message = logged[1]
        assert box == "box"
        assert message.startswith("dem.tif: Request failed."), message

    def test_a_page_opened_from_disk_names_the_file_it_cannot_read(self):
        """The browser gives no reason there, and the address has no server in it."""
        source, (_, message) = _run(
            "globalThis.location = { href: 'file:///C:/maps/m.html' };"
            "DE.showProblem = (box, error) => log.push([box, error.message]);"
            "DE.calls.addSource(map, 'a', { type: 'raster', url: 'cog://dem.tif' });"
            "heard.error({ sourceId: 'a' });"
        )
        assert source["url"] == "cog://file:///C:/maps/dem.tif"
        assert message.startswith("dem.tif: it could not be read."), message
        assert "web server" in message

    def test_packed_colours_are_not_stretched_as_if_they_were_red_green_and_blue(self):
        """A JPEG file stores brightness and two colour differences."""
        refusal = _run(
            "try { DE.cogPainter({ bands: [1], ranges: [[0, 1]] })([1], [], { photometricInterpretation: 6 }); }"
            "catch (error) { log.push(error.message); }"
        )
        assert "YCbCr" in refusal[0], refusal
