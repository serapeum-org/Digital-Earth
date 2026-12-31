"""How a map displays itself in the cell of a notebook, with nothing imported or loaded for it.

A live map is drawn by scripts in the page of the notebook, and a projection by matplotlib, as a picture. What a cell is
given decides which of the two a reader sees.
"""

import base64
import html
import io
import re
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from matplotlib.image import imread
from pyramids.dataset import Dataset, GeoReference

from digitalearth.interactive import InteractiveMap
from digitalearth.interactive.core.base import _load_engine

hv = pytest.importorskip("holoviews")
pytest.importorskip("geoviews")


@pytest.fixture(scope="module")
def world():
    """A raster of the whole world whose values grow from west to east."""
    ramp = np.tile(np.linspace(0, 1, 72, dtype="float32"), (36, 1))
    place = GeoReference(geo=(-180, 5, 0, 90, 0, -5), epsg=4326)
    return Dataset.from_array(ramp, geo_ref=place, no_data_value=-9999)


@pytest.fixture(scope="module")
def wind():
    """One component of a wind over a few degrees."""
    speed = np.linspace(5, 40, 30, dtype="float32").reshape(5, 6)
    place = GeoReference(geo=(5, 1, 0, 55, 0, -1), epsg=4326)
    return Dataset.from_array(speed, geo_ref=place, no_data_value=-9999)


def _cell(m) -> str:
    """The HTML a cell is given for a map."""
    data, _ = m._repr_mimebundle_()
    return data["text/html"]


def _picture(shown: str) -> np.ndarray:
    """The pixels of the one picture in a piece of HTML."""
    (data,) = re.findall(r"data:image/png;base64,([^\"']+)", shown)
    return imread(io.BytesIO(base64.b64decode(data)))[..., :3]


class TestAMapWithAProjection:
    """It is a picture: the live map would be a Web Mercator one."""

    @pytest.mark.parametrize("inline", [None, "static"])
    def test_a_cell_shows_the_projection(self, world, inline):
        """The corners of a world map in Robinson are empty, and the middle of its edge is not."""
        m = InteractiveMap(inline=inline).field(world).projection("Robinson")
        colour = np.ptp(_picture(_cell(m)), axis=-1) > 0.1
        rows, columns = np.nonzero(colour[:, : colour.shape[1] // 2])
        top, left = rows.min(), columns.min()
        assert not colour[top, left]
        assert colour[(top + rows.max()) // 2, left + 5]

    def test_the_picture_is_as_large_as_the_map(self, world):
        """But for the white around it, which is cut off."""
        for width, height in ((500, 300), (900, 500)):
            m = InteractiveMap(width=width, height=height).field(world)
            rows, columns, _ = _picture(_cell(m.projection("Robinson"))).shape
            assert columns == pytest.approx(width, rel=0.2)
            assert rows <= height

    def test_a_slider_is_kept(self):
        """A map with frames has one picture at a time, and the engine's widget."""
        years = hv.HoloMap({y: hv.Points([(y, y)]) for y in (1, 2)}, kdims="year")
        m = InteractiveMap().add_layer(years).projection("PlateCarree")
        assert "embed_document" in _cell(m)

    def test_a_projection_taken_back_is_live_again(self, world):
        """`projection(None)`."""
        m = InteractiveMap().field(world).projection("Robinson").projection(None)
        assert "data:image/png" not in _cell(m)
        assert "embed_document" in _cell(m)

    @pytest.mark.parametrize("backend", ["bokeh", "matplotlib"])
    def test_the_backend_of_the_session_is_kept(self, world, monkeypatch, backend):
        """Showing a map must not change what draws the rest of the notebook."""
        hv.renderer(backend)
        monkeypatch.setattr(hv.Store, "current_backend", backend)
        _cell(InteractiveMap().field(world).projection("Robinson"))
        assert hv.Store.current_backend == backend


class TestBarbs:
    """Barbs need a script of their own, so a map that has them is a page inside the cell."""

    def test_a_cell_brings_the_script_for_barbs(self, wind):
        """Without it the browser draws nothing of the map, the raster neither."""
        shown = _cell(InteractiveMap(crs=4326).field(wind).barbs(wind, wind))
        assert shown.startswith("<iframe")
        page = html.unescape(shown)
        assert page.index("/bokeh-") < page.index("geoviews.min.js")
        assert "wind_barb.WindBarb" in page

    def test_other_maps_stay_part_of_the_notebook(self, wind):
        """Only there can Python follow what the reader does."""
        assert "<iframe" not in _cell(InteractiveMap(crs=4326).field(wind))

    @pytest.mark.parametrize("asked", ["color", "barbcolor"])
    def test_barbs_are_drawn_in_the_colour_asked_for(self, wind, tmp_path, asked):
        """On the live map as in a saved image."""
        m = InteractiveMap(crs=4326)
        m.barbs(wind, wind, linewidth=3, alpha=0.95, **{asked: "red"})
        (drawn,) = hv.render(m.render(), backend="bokeh").renderers
        line = drawn.glyph.line_color, drawn.glyph.line_width, drawn.glyph.line_alpha
        assert line == ("red", 3, 0.95)
        pixels = imread(m.save(tmp_path / "barbs.png"))[..., :3]
        red = (pixels[..., 0] > 0.9) & (pixels[..., 1:].max(axis=-1) < 0.1)
        assert red.mean() > 0.005


class TestLoadingTheEngine:
    """It is loaded once, into the notebook if there is one."""

    @pytest.fixture
    def asked(self, monkeypatch):
        """What was asked of HoloViews by a session that has loaded matplotlib alone."""
        calls: list = []
        drawn_by = {"matplotlib": hv.renderer("matplotlib")}
        monkeypatch.setattr(hv.Store, "renderers", drawn_by)
        monkeypatch.setattr(hv.Store, "current_backend", "matplotlib")

        def extension(*names, **options):
            calls.append(("extension", *names, options))
            drawn_by["bokeh"] = None
            hv.Store.current_backend = "bokeh"

        monkeypatch.setattr(hv, "extension", extension)
        monkeypatch.setattr(hv, "renderer", lambda name: calls.append(("ask", name)))
        return calls

    def test_a_notebook_gets_the_scripts_once(self, monkeypatch, asked):
        """And goes on drawing with what it chose."""
        kernel = SimpleNamespace(kernel=object())
        monkeypatch.setattr("IPython.get_ipython", lambda: kernel)
        _load_engine()
        _load_engine()
        assert asked == [("extension", "bokeh", {"logo": False})]
        assert hv.Store.current_backend == "matplotlib"

    @pytest.mark.parametrize("installed", [True, False])
    def test_a_script_has_no_page_to_load_into(self, monkeypatch, asked, installed):
        """With IPython installed or not."""
        if not installed:
            monkeypatch.setitem(sys.modules, "IPython", None)
        _load_engine()
        assert asked == [("ask", "bokeh")]


class TestTheFirstOfANotebook:
    """In a kernel, one cell builds it, displays it, and has loaded nothing before."""

    MAP = """
from digitalearth.interactive import InteractiveMap
InteractiveMap().graticule()
"""
    CHART = """
from digitalearth.interactive.charts import charts
charts.donut(["a", "b"], [1, 2])
"""

    @pytest.mark.parametrize("code", [MAP, CHART], ids=["map", "chart"])
    def test_it_loads_its_scripts(self, code):
        """They were left out, and the cell was blank."""
        nbformat = pytest.importorskip("nbformat")
        nbclient = pytest.importorskip("nbclient")
        cell = nbformat.v4.new_code_cell(code)
        notebook = nbformat.v4.new_notebook(cells=[cell])
        nbclient.NotebookClient(notebook, timeout=120, kernel_name="python3").execute()
        first, *_ = re.findall(r"const js_urls = (.*?);", str(cell.outputs))
        assert "/bokeh-" in first
        assert any("text/html" in out.get("data", {}) for out in cell.outputs[-1:])
