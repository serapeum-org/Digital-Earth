"""The addresses of a WMS and of a TiTiler server are built right, and nothing else is asked for."""

from urllib.parse import parse_qs, urlsplit

import pytest

from digitalearth.base.tile_urls import titiler_url, without_credentials, wms_url


def _query(url):
    """Return a template's query, one value per name."""
    return {key: found[0] for key, found in parse_qs(urlsplit(url).query).items()}


class TestWms:
    """`wms_url` asks for one picture per tile, in Web Mercator."""

    def test_the_request_is_complete(self):
        """Every parameter WMS 1.1.1 requires of GetMap is there."""
        asked = _query(wms_url("https://ows.example/wms", "roads"))
        assert asked["request"] == "GetMap"
        assert (asked["srs"], asked["layers"]) == ("EPSG:3857", "roads")
        assert (asked["width"], asked["height"]) == ("256", "256")
        assert asked["bbox"] == "{XMIN},{YMIN},{XMAX},{YMAX}"
        assert "&styles=&" in wms_url("https://ows.example/wms", "roads")

    @pytest.mark.parametrize("service", ["https://a.b/w?map=x.map", "https://a.b/w?"])
    def test_a_service_with_a_query_keeps_it(self, service):
        """MapServer addresses carry one; a trailing question mark is not doubled."""
        url = wms_url(service, "roads")
        assert url.count("?") == 1
        assert ("map=x.map" in url) == ("map=" in service)

    def test_several_layers_and_styles_make_one_picture(self):
        """Joined with commas, as the standard has it."""
        url = wms_url("https://a.b/w", ["land", "roads"], styles=["plain", "bold"])
        asked = _query(url)
        assert (asked["layers"], asked["styles"]) == ("land,roads", "plain,bold")

    def test_a_parameter_of_the_callers_wins(self):
        """And one the function does not know is passed on."""
        url = wms_url("https://a.b/w", "t", width=512, time="2024-01-01T00:00:00Z")
        asked = _query(url)
        assert (asked["width"], asked["time"]) == ("512", "2024-01-01T00:00:00Z")

    @pytest.mark.parametrize("url", ["ftp://a.b", "a.b/wms", None, "https://"])
    def test_what_is_no_address_is_refused(self, url):
        """The message names the argument."""
        with pytest.raises(ValueError, match="http"):
            wms_url(url, "roads")

    @pytest.mark.parametrize("layers", ["", [], ["roads", ""]])
    def test_a_missing_layer_name_is_refused(self, layers):
        """The server would answer with an error picture per tile."""
        with pytest.raises(ValueError, match="at least one layer"):
            wms_url("https://a.b/w", layers)


class TestTitiler:
    """`titiler_url` asks a tile server to draw a raster."""

    def test_the_rasters_own_address_is_encoded(self):
        """A signed address has a query of its own, which must not leak into the server's."""
        url = titiler_url("https://t.example/", "cog", "https://s/x.tif?sig=a&b=c")
        assert url.startswith(
            "https://t.example/cog/tiles/WebMercatorQuad/{Z}/{X}/{Y}.png?"
        )
        assert _query(url) == {"url": "https://s/x.tif?sig=a&b=c"}

    def test_a_list_repeats_the_name_and_none_is_left_out(self):
        """As the server reads several bands."""
        url = titiler_url(
            "http://t", "stac", "u", {"assets": ["B4", "B3"], "rescale": None}
        )
        assert "assets=B4&assets=B3" in url
        assert "rescale" not in url

    def test_an_empty_address_is_refused(self):
        """There is nothing for the server to open."""
        with pytest.raises(ValueError, match="address of the raster"):
            titiler_url("http://t", "cog", "")


class TestWithoutCredentials:
    """What lets someone in is not written down."""

    @pytest.mark.parametrize(
        "name",
        [
            "token",
            "access_token",
            "api_key",
            "apiKey",
            "key",
            "sig",
            "X-Amz-Expires",
            "Authorization",
        ],
    )
    def test_the_usual_names_are_known(self, name):
        """However a service spells it."""
        assert (
            without_credentials(f"https://a.b/w?x=1&{name}=s&y=2")
            == "https://a.b/w?x=1&y=2"
        )

    @pytest.mark.parametrize(
        "url",
        [
            "https://a.b/w",
            "https://a.b/w?layers=monkey&design=1",
            "https://a.b/{Z}/{X}/{Y}.png?v=2",
        ],
    )
    def test_everything_else_stays_as_it_was(self, url):
        """Letter by letter."""
        assert without_credentials(url) == url

    def test_a_password_before_the_host_goes(self):
        """The oldest way of all."""
        assert without_credentials("https://me:pw@a.b/w") == "https://a.b/w"
