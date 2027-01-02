"""A map with a projection is a picture on an HTML page and in a dashboard, not a live Web-Mercator one.

Only matplotlib knows a projection; the live Bokeh page would draw an ordinary Mercator map (its axes carry a
``MercatorTicker``). So :meth:`to_html`, :meth:`save` of an ``.html`` page, :meth:`dashboard` and
:meth:`layer_control` all render a projected map as an embedded picture, the same picture a notebook cell already
shows. A map without a projection keeps its live Bokeh page unchanged.
"""

import io

import numpy as np
import pytest
from pyramids.dataset import Dataset, GeoReference

from digitalearth.interactive import InteractiveMap

hv = pytest.importorskip("holoviews")
pytest.importorskip("geoviews")
pn = pytest.importorskip("panel")


@pytest.fixture(scope="module")
def world():
    """A raster of the whole world whose values grow from south to north."""
    values = np.linspace(-40, 40, 72 * 144, dtype="float32").reshape(72, 144)
    place = GeoReference(geo=(-180, 2.5, 0, 90, 0, -2.5), epsg=4326)
    return Dataset.from_array(values, geo_ref=place, no_data_value=-999)


def _panel_html(viewable) -> str:
    """The standalone HTML a Panel object saves itself as."""
    buffer = io.StringIO()
    pn.panel(viewable).save(buffer)
    return buffer.getvalue()


class TestAProjectionIsAPicture:
    """No ``MercatorTicker`` anywhere, and a picture is embedded."""

    def test_to_html_holds_the_picture(self, world):
        page = InteractiveMap().field(world).projection("Robinson").to_html()
        assert "MercatorTicker" not in page
        assert "data:image/png;base64," in page

    def test_to_html_fragment_is_the_picture(self, world):
        fragment = (
            InteractiveMap().field(world).projection("Robinson").to_html(fragment=True)
        )
        assert "MercatorTicker" not in fragment
        assert "data:image/png;base64," in fragment

    def test_saved_html_holds_the_picture(self, world, tmp_path):
        out = (
            InteractiveMap()
            .field(world)
            .projection("Robinson")
            .save(tmp_path / "map.html")
        )
        page = out.read_text(encoding="utf-8")
        assert "MercatorTicker" not in page
        assert "data:image/png;base64," in page

    def test_the_dashboard_holds_the_picture(self, world):
        app = InteractiveMap().field(world).projection("Robinson").dashboard()
        page = _panel_html(app)
        assert "MercatorTicker" not in page
        assert "data:image/png;base64," in page

    def test_layer_control_holds_the_picture(self, world):
        m = InteractiveMap().field(world).projection("Robinson")
        page = _panel_html(m.layer_control().layer_control_panel)
        assert "MercatorTicker" not in page
        assert "data:image/png;base64," in page


class TestAPlainMapStaysLive:
    """A map without a projection keeps its live Bokeh page and dashboard, as before."""

    def test_to_html_is_a_live_bokeh_page(self, world):
        page = InteractiveMap().field(world).to_html()
        assert "Bokeh" in page
        assert "data:image/png;base64," not in page

    def test_saved_html_is_a_live_bokeh_page(self, world, tmp_path):
        out = InteractiveMap().field(world).save(tmp_path / "plain.html")
        page = out.read_text(encoding="utf-8")
        assert "Bokeh" in page
        assert "data:image/png;base64," not in page

    def test_the_dashboard_is_a_live_bokeh_page(self, world):
        page = _panel_html(InteractiveMap().field(world).dashboard())
        assert "Bokeh" in page
        assert "data:image/png;base64," not in page
