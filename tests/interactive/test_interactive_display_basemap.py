"""A basemap on a non-Mercator display CRS warps into that CRS instead of being refused (#944).

It lives under ``tests/interactive/``, which the ``test-interactive`` pixi task runs in the ``interactive``
env, so it is collected there regardless of its name. Everything here is offline: the tile fetch
(``geoviews.util.get_tile_rgb``) is stubbed with a small EPSG:3857 ``gv.RGB`` so no network or real tiles are
needed, and the pyramids warp runs on that stub.
"""

import numpy as np
import pytest

from digitalearth.interactive import InteractiveMap
from digitalearth.interactive.view.projection import _element_extent

hv = pytest.importorskip("holoviews")
gv = pytest.importorskip("geoviews")


def _stub_mercator_rgb(monkeypatch):
    """Replace ``get_tile_rgb`` with an offline stub returning an EPSG:3857 mosaic over the requested area.

    Args:
        monkeypatch: pytest's attribute patcher.

    Returns:
        The ``calls`` dict the stub records its ``bbox``/``zoom`` into, so a test can read what it was asked for.
    """
    import geoviews.util as gvutil
    from pyramids.base.crs import reproject_coordinates

    calls: dict = {}

    def _stub(address, bbox, zoom, bbox_crs=None):
        calls["address"], calls["bbox"], calls["zoom"] = address, bbox, zoom
        xs, ys = reproject_coordinates(
            [bbox[0], bbox[2]], [bbox[1], bbox[3]], from_crs=4326, to_crs=3857
        )
        image = np.full((16, 16, 3), 180, dtype="uint8")
        return gv.RGB(image, bounds=(xs[0], ys[0], xs[1], ys[1]))

    monkeypatch.setattr(gvutil, "get_tile_rgb", _stub)
    return calls


def _basemap_element(interactive_map):
    """Return the one drawn tile/basemap element of a rendered map.

    Args:
        interactive_map: A map whose ``render`` has run.

    Returns:
        The drawn basemap element (``gv.WMTS``/``gv.Tiles``/``gv.RGB``).
    """
    drawn = [
        d.element
        for d in interactive_map._renderer.drawn.values()
        if type(d.element).__name__ in ("WMTS", "Tiles", "RGB")
    ]
    assert len(drawn) == 1, f"expected exactly one basemap element, got {drawn}"
    return drawn[0]


class TestNonMercatorDisplayBasemap:
    """``basemap``/``tiles`` on a non-3857 display CRS draw a reprojected static ``gv.RGB`` (#944)."""

    def test_mercator_map_keeps_live_wmts(self, dataset, monkeypatch):
        """On the default ``crs=3857`` the basemap is unchanged — live, pannable WMTS tiles, not an image."""
        _stub_mercator_rgb(monkeypatch)
        m = InteractiveMap(crs=3857).field(dataset).basemap("OSM")
        m.render()
        assert type(_basemap_element(m)).__name__ == "WMTS", (
            "a Web-Mercator map must still draw live WMTS tiles"
        )

    def test_non_mercator_map_draws_a_reprojected_rgb(self, dataset, monkeypatch):
        """On ``crs=4326`` the basemap is a static ``gv.RGB`` warped into the display CRS, not a refusal."""
        _stub_mercator_rgb(monkeypatch)
        m = InteractiveMap(crs=4326).field(dataset).basemap("OSM")
        m.render()
        element = _basemap_element(m)
        assert isinstance(element, gv.RGB), (
            "a non-Mercator basemap must be a static gv.RGB"
        )
        xs = element.dimension_values(0, expanded=False)
        assert float(xs.max()) < 360.0, (
            f"the basemap must be reprojected into 4326 degrees, got x up to {float(xs.max())}"
        )

    def test_the_reprojected_basemap_lands_on_the_data(self, dataset, monkeypatch):
        """The warped basemap's extent overlaps the data's — it lands on the map, not millions of metres off."""
        _stub_mercator_rgb(monkeypatch)
        m = InteractiveMap(crs=4326).field(dataset).basemap("OSM")
        m.render()
        base_element = _basemap_element(m)
        base = _element_extent(base_element)
        data = next(
            extent
            for d in m._renderer.drawn.values()
            if d.element is not base_element
            and (extent := _element_extent(d.element)) is not None
        )
        assert data is not None, "the data layer must have an extent"
        assert base is not None, "the basemap must have an extent"
        assert base[0] < data[2], "basemap must start west of the data's east edge"
        assert base[2] > data[0], "basemap must end east of the data's west edge"
        assert base[1] < data[3], "basemap must start south of the data's north edge"
        assert base[3] > data[1], "basemap must end north of the data's south edge"

    def test_raw_tiles_url_also_reprojects(self, dataset, monkeypatch):
        """``tiles(url=...)`` takes the same warp path on a non-3857 map as ``basemap``."""
        _stub_mercator_rgb(monkeypatch)
        m = InteractiveMap(crs=4326).field(dataset)
        m.tiles("https://a.tile.example/{z}/{x}/{y}.png")
        m.render()
        assert isinstance(_basemap_element(m), gv.RGB), (
            "a raw-URL basemap must also reproject on a non-Mercator display CRS"
        )

    def test_basemap_before_data_is_refused_but_after_is_drawn(
        self, dataset, monkeypatch
    ):
        """The basemap frames on the data, so it must follow a data layer on a non-3857 map (#944)."""
        _stub_mercator_rgb(monkeypatch)
        empty = InteractiveMap(crs=4326)
        with pytest.raises(ValueError, match="nothing to frame on"):
            empty.basemap("OSM")  # no data to warp onto yet
        m = (
            InteractiveMap(crs=4326).field(dataset).basemap("OSM")
        )  # data first, then the basemap
        m.render()
        assert isinstance(_basemap_element(m), gv.RGB), (
            "a basemap added after the data must draw a reprojected gv.RGB"
        )

    def test_extent_past_the_mercator_limit_is_clamped_not_refused(self, monkeypatch):
        """A framed extent reaching past the Web-Mercator latitude band still draws a basemap, clamped.

        Bokeh fetches tiles through EPSG:3857, which stops at about 85 degrees of latitude, so a global or
        high-latitude extent once made the tile fetch refuse. The extent is clamped to the Mercator band
        before the fetch, so the map gets a basemap over that band — blank beyond it — the way the static tier
        does, rather than raising.
        """
        calls = _stub_mercator_rgb(monkeypatch)
        m = (
            InteractiveMap(crs=4326)
            .set_bounds((-180.0, -89.0, 180.0, 89.0))
            .basemap("OSM")
        )
        m.render()
        assert isinstance(_basemap_element(m), gv.RGB), (
            "a clamped global extent must still draw a reprojected basemap, not raise"
        )
        south, north = calls["bbox"][1], calls["bbox"][3]
        assert -85.06 < south < -85.05, (
            f"south must clamp to the Web-Mercator band, got bbox {calls['bbox']}"
        )
        assert 85.05 < north < 85.06, (
            f"north must clamp to the Web-Mercator band, got bbox {calls['bbox']}"
        )

    def test_extent_past_the_antimeridian_is_clamped_so_the_mosaic_stays_small(
        self, monkeypatch
    ):
        """A western edge a hair past -180 degrees must not wrap and over-zoom the basemap mosaic.

        A global field whose extent runs to -180.3 degrees longitude once collapsed when its span was measured
        through EPSG:3857: the out-of-range longitude wrapped to +179.7, shrinking the world-width to a few
        hundred kilometres so the zoom jumped to a level whose mosaic is tens of thousands of pixels wide — a
        multi-gigabyte fetch the warp cannot allocate. Clamping longitude to the Web-Mercator edge keeps the
        measured span global, so the zoom stays at the world level and the mosaic stays small.
        """
        calls = _stub_mercator_rgb(monkeypatch)
        m = (
            InteractiveMap(crs=4326)
            .set_bounds((-180.3, -85.0, 173.4, 85.0))
            .basemap("OSM")
        )
        m.render()
        assert isinstance(_basemap_element(m), gv.RGB), (
            "a near-global extent past the antimeridian must still draw a reprojected basemap, not raise"
        )
        west = calls["bbox"][0]
        assert -180.001 <= west <= -179.999, (
            f"the fetch longitude must be clamped to the Web-Mercator edge, got bbox {calls['bbox']}"
        )
        assert calls["zoom"] <= 3, (
            f"a global span must stay at a low zoom, not wrap to an over-zoomed mosaic, got zoom {calls['zoom']}"
        )

    def test_wms_on_a_non_mercator_crs_is_refused_not_fetched_blindly(
        self, dataset, monkeypatch
    ):
        """A WMS (bbox-template) basemap cannot be warped onto a non-3857 CRS, so it is refused up front.

        The static reprojection path fetches through ``get_tile_rgb``, an XYZ-tile fetcher that cannot fill a
        ``{XMIN},{YMIN},{XMAX},{YMAX}`` WMS template. On a non-Mercator display CRS such a layer must raise a
        clear ``ValueError`` — the parity the projection path keeps — rather than reach the fetcher with an
        unfilled template and fail obscurely downstream.
        """
        calls = _stub_mercator_rgb(monkeypatch)
        m = InteractiveMap(crs=4326).field(dataset)
        with pytest.raises(ValueError, match="WMS layer"):
            m.wms("https://ows.example/service", "OSM-WMS")
        assert calls == {}, (
            f"a refused WMS layer must never reach the tile fetcher, but it recorded {calls}"
        )

    def test_the_reprojected_basemap_is_not_vertically_mirrored(
        self, dataset, monkeypatch
    ):
        """The warped basemap keeps north at the top — the row-flip in ``_display_tile_rgb`` is not inverted.

        ``_display_tile_rgb`` flips the mosaic rows so the array is north-up before the negative-y warp. A wrong
        flip would mirror the basemap top-for-bottom under the data, which every type/units/overlap assertion
        would still pass. Paint the stub mosaic's north edge bright and assert the bright band lands north of
        the warped image's mid-latitude.
        """
        import geoviews.util as gvutil
        from pyramids.base.crs import reproject_coordinates

        def _stub(address, bbox, zoom, bbox_crs=None):
            xs, ys = reproject_coordinates(
                [bbox[0], bbox[2]], [bbox[1], bbox[3]], from_crs=4326, to_crs=3857
            )
            image = np.full((16, 16, 3), 20, dtype="uint8")
            image[0:3] = 240  # row 0 is the north edge for bounds with north as ymax
            return gv.RGB(image, bounds=(xs[0], ys[0], xs[1], ys[1]))

        monkeypatch.setattr(gvutil, "get_tile_rgb", _stub)
        m = InteractiveMap(crs=4326).field(dataset).basemap("OSM")
        m.render()
        element = _basemap_element(m)
        ys = element.dimension_values(1, expanded=False)
        reds = np.asarray(element.dimension_values("R", flat=False))
        bright_y = ys[reds.mean(axis=1).argmax()]
        assert bright_y > float(np.median(ys)), (
            f"the bright north edge must land north of centre, but the brightest row is at y={bright_y} "
            f"(median {float(np.median(ys))}) — the warped basemap is vertically mirrored"
        )
