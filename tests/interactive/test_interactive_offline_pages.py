"""Pages that open without the network, pieces of HTML, and layers drawn by a map or tile server."""

import re
from html.parser import HTMLParser

import pytest

hv = pytest.importorskip("holoviews")
gpd = pytest.importorskip("geopandas")

from loguru import logger  # noqa: E402
from pyramids.feature import FeatureCollection  # noqa: E402

from digitalearth.interactive import InteractiveMap  # noqa: E402


class _Fetches(HTMLParser):
    """Collect what a page asks for as it opens: its remote scripts, stylesheets and icons."""

    def __init__(self, page):
        """Read the page. What is written inside a script is not a tag, and the parser knows that."""
        super().__init__()
        self.remote = []
        self.feed(page)

    def handle_starttag(self, tag, attrs):
        """Keep the address of a script or link on another server."""
        address = dict(attrs).get("src") or dict(attrs).get("href") or ""
        if tag in ("script", "link") and address.startswith("http"):
            self.remote.append(address)


@pytest.fixture
def points():
    """A map with one point layer."""
    frame = gpd.GeoDataFrame(
        {"v": [1, 2]}, geometry=gpd.points_from_xy([0, 1], [0, 1]), crs=3857
    )
    return InteractiveMap().points(FeatureCollection(frame))


@pytest.fixture
def warnings_logged():
    """Collect what is logged as a warning."""
    messages = []
    sink = logger.add(messages.append, level="WARNING", format="{message}")
    yield messages
    logger.remove(sink)


def _tile_url(interactive_map):
    """Return the address the drawn map asks its tiles from."""
    figure = hv.render(interactive_map.render())
    return next(
        r.tile_source for r in figure.renderers if hasattr(r, "tile_source")
    ).url


class TestOffline:
    """`offline=True` puts the scripts in the page."""

    def test_nothing_is_fetched_as_the_page_opens(
        self, points, tmp_path, warnings_logged
    ):
        """The usual page points at seven scripts and two icons."""
        assert len(_Fetches(points.to_html()).remote) >= 9
        page = points.save(tmp_path / "map.html", offline=True, title="Wells")
        text = page.read_text(encoding="utf-8")
        assert _Fetches(text).remote == []
        assert '"url":"http' not in text
        assert "<title>Wells</title>" in text
        assert warnings_logged == []

    @pytest.mark.parametrize("extension", ["deckgl", "perspective"])
    def test_a_widget_loaded_elsewhere_adds_nothing(self, points, extension):
        """Panel adds its scripts to every page once a session has loaded it."""
        pytest.importorskip("panel").extension(extension)
        assert _Fetches(points.to_html(offline=True)).remote == []

    def test_a_basemap_is_named_as_what_still_needs_the_network(
        self, points, warnings_logged
    ):
        """Tiles are fetched as the map is panned, so they cannot be put in the page."""
        points.basemap(name="tiles").to_html(offline=True)
        assert "basemap tiles" in warnings_logged[0]

    def test_an_option_it_cannot_honour_is_refused(self, points, tmp_path):
        """Rather than dropped."""
        with pytest.raises(ValueError, match="dpi"):
            points.save(tmp_path / "map.html", offline=True, dpi=300)

    def test_the_usual_page_still_takes_them(self, points, tmp_path):
        """`title=` goes to HoloViews, as before."""
        page = points.save(tmp_path / "map.html", title="Wells")
        assert "<title>Wells</title>" in page.read_text(encoding="utf-8")


class TestFragment:
    """`to_html(fragment=True)` is a piece of another page."""

    def test_it_is_one_element_holding_the_page(self, points):
        """With its scripts kept apart from the page around it."""
        piece = points.to_html(fragment=True)
        assert piece.startswith("<iframe")
        assert piece.endswith("</iframe>")
        assert "allow-downloads" in piece
        assert "allowfullscreen" in piece
        assert "allow-same-origin" not in piece

    def test_the_frame_has_room_for_the_toolbar(self, points):
        """The page inside has a margin of 8 pixels on each side."""
        width = int(
            re.search(r'</?iframe[^>]*? width="(\d+)"', points.to_html(fragment=True))[
                1
            ]
        )
        assert width >= points.width + 16

    def test_a_whole_page_is_the_default(self, points):
        """As on the web tier."""
        assert "<html" in points.to_html(title="Wells")


class TestServers:
    """Layers a server draws."""

    def test_a_wms_layer_is_asked_for_by_extent(self):
        """Bokeh fills in the corners of each tile."""
        m = InteractiveMap().wms(
            "https://ows.example/wms", "roads", parameters={"time": "2024"}, alpha=0.5
        )
        url = _tile_url(m)
        assert "layers=roads" in url
        assert "time=2024" in url
        assert url.endswith("bbox={XMIN},{YMIN},{XMAX},{YMAX}")

    def test_a_cog_is_drawn_by_the_named_server(self):
        """With its bands, stretch and colours in the server's words."""
        m = InteractiveMap().cog(
            "s3://bucket/dem.tif",
            server="https://tiles.example",
            bands=1,
            rescale=(0, 900.5),
            cmap="Viridis",
        )
        url = _tile_url(m)
        assert url.startswith("https://tiles.example/cog/tiles/WebMercatorQuad/")
        for asked in ("bidx=1", "rescale=0%2C900.5", "colormap_name=viridis"):
            assert asked in url

    def test_a_stac_item_is_drawn_by_its_assets(self):
        """Three of them make a colour picture."""
        m = InteractiveMap().stac(
            "https://c.example/item.json", server="http://t", assets=["r", "g", "b"]
        )
        assert "assets=r&assets=g&assets=b" in _tile_url(m)

    def test_the_server_has_no_default(self):
        """It sees every address drawn, so the caller names it."""
        m = InteractiveMap()
        with pytest.raises(TypeError, match="server"):
            m.cog("https://x/dem.tif")

    def test_the_layer_is_described_by_its_address(self):
        """So a stored figure draws it again."""
        m = InteractiveMap().wms("https://ows.example/wms", "roads", name="roads")
        (layer,) = m.figure_spec.layers
        assert layer.symbology.props["provider"].startswith("https://ows.example/wms?")

    def test_matplotlib_routes_refuse_a_wms(self, points, tmp_path):
        """It fetches tiles by column and row, and builds a hidden layer too."""
        points.wms("https://ows.example/wms", "roads", name="roads")
        points.set_visible("roads", False)
        with pytest.raises(ValueError, match="'roads'"):
            points.save(tmp_path / "map.png")
        points.remove_layer("roads")
        assert points.save(tmp_path / "map.png").exists()

    def test_a_projection_chosen_later_refuses_it_as_well(self, points):
        """Whatever the order of the calls."""
        points.wms("https://ows.example/wms", "roads").projection("Robinson")
        with pytest.raises(ValueError, match="projection"):
            points.render()

    def test_a_key_in_the_address_stays_out_of_the_figure(self, warnings_logged):
        """The page needs it to ask for tiles; what is written down does not."""
        m = InteractiveMap().wms(
            "https://ows.example/wms?token=s3cret",
            "roads",
            parameters={"api_key": "k9"},
        )
        m.cog("https://s/x.tif?X-Amz-Signature=s3cret", server="https://t.example")
        written = str(m.figure_spec.layers.to_dict())
        assert "layers=roads" in written
        assert "s3cret" not in written
        assert "k9" not in written
        assert "token=s3cret" in _tile_url(m)
        assert len(warnings_logged) == 2

    def test_a_projected_map_refuses_a_wms_too(self):
        """Another CRS is drawn by matplotlib as well."""
        m = InteractiveMap().projection("Robinson")
        with pytest.raises(ValueError, match="projection"):
            m.wms("https://ows.example/wms", "roads")
