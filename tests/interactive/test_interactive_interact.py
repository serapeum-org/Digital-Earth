"""DI.7 + DI.8 — tap-to-inspect / hover and draw-AOI / linked selection.

Streams are driven in-process (``stream.event(...)``) — no browser/server. The tap-profile and draw
round-trips are exercised by firing the stream and asserting the callback / captured geometry. Runs in
the ``interactive`` pixi env.
"""

import pytest

from digitalearth.interactive import InteractiveMap

hv = pytest.importorskip("holoviews")
gv = pytest.importorskip("geoviews")


@pytest.fixture
def m(dataset) -> InteractiveMap:
    """A map carrying one raster layer (a tap/hover source)."""
    return InteractiveMap().field(dataset)


class TestHoverAndTap:
    """``hover`` / ``on_tap`` / ``tap_profile`` (DI.7)."""

    def test_hover_sets_custom_tooltips(self, m):
        m.hover(tooltips=[("value", "@value")])
        plot = hv.Store.lookup_options("bokeh", m.layers[-1], "plot").kwargs
        assert any(getattr(t, "tooltips", None) for t in plot.get("tools", [])), (
            "custom HoverTool missing"
        )

    def test_hover_acts_on_the_layer_just_added(self, dataset):
        """`coastlines().field(dem).hover()` configures the raster, which is drawn beneath the coastlines.

        Args:
            dataset: A small raster.

        Test scenario:
            `hover()` read `self.layers[-1]`, and `layers` follows band order, so the tooltip went to the
            coastline overlay and the raster the caller had just added kept the default readout (review H5).
        """
        interactive_map = InteractiveMap().coastlines().field(dataset)
        try:
            interactive_map.hover(tooltips=[("value", "@value")])
            image = next(e for e in interactive_map.layers if isinstance(e, hv.Image))
            plot = hv.Store.lookup_options("bokeh", image, "plot").kwargs
            tooltips = [getattr(t, "tooltips", None) for t in plot.get("tools", [])]
            assert [("value", "@value")] in tooltips, tooltips
        finally:
            interactive_map.close()

    def test_on_tap_listens_on_the_layer_just_added(self, dataset):
        """The tap stream's default source is the layer the caller just added, not the top-drawn one.

        Args:
            dataset: A small raster.
        """
        from holoviews import streams

        interactive_map = InteractiveMap().coastlines().field(dataset)
        try:
            dmap = interactive_map.on_tap(lambda x, y: hv.Points([(x, y)]))
            tap = next(s for s in dmap.streams if isinstance(s, streams.Tap))
            assert isinstance(tap.source, hv.Image), type(tap.source)
        finally:
            interactive_map.close()

    def test_hover_without_layers_raises(self):
        interactiveMap = InteractiveMap()
        with pytest.raises(ValueError, match="at least one layer"):
            interactiveMap.hover()

    def test_on_tap_returns_dynamicmap_and_fires_callback(self, m):
        seen = {}

        def _cb(x, y):
            seen["xy"] = (x, y)
            return hv.Points([(x, y)])

        dmap = m.on_tap(_cb)
        assert isinstance(dmap, hv.DynamicMap)
        from holoviews import streams

        tap = next(s for s in dmap.streams if isinstance(s, streams.Tap))
        tap.event(x=12.0, y=34.0)
        dmap[()]
        assert seen["xy"] == (
            12.0,
            34.0,
        ), "tap callback must receive the clicked coords"

    def test_on_tap_without_source_raises(self):
        interactiveMap = InteractiveMap()
        with pytest.raises(ValueError, match="needs a source layer"):
            interactiveMap.on_tap(lambda x, y: None)

    def test_tap_profile_band_zero_raises(self, m):
        """band is 1-based; band<1 must raise rather than underflow read_array (L1)."""
        from pyramids.dataset.collection import DatasetCollection

        dc = DatasetCollection.from_files(["examples/data/acc4000.tif"] * 2)
        with pytest.raises(ValueError, match="1-based"):
            m.tap_profile(dc, band=0)

    def test_tap_profile_reads_collection_at_clicked_cell(self, m, dataset):
        from pyramids.dataset.collection import DatasetCollection

        dc = DatasetCollection.from_files(["examples/data/acc4000.tif"] * 3)
        dmap = m.tap_profile(dc)
        from holoviews import streams

        tap = next(s for s in dmap.streams if isinstance(s, streams.Tap))
        # tap at the centre of the dataset's extent (display CRS)
        merc = dataset.spatial.to_crs(3857)
        xmin, ymin, xmax, ymax = merc.total_bounds
        tap.event(x=(xmin + xmax) / 2, y=(ymin + ymax) / 2)
        curve = dmap[()]
        assert isinstance(curve, hv.Curve)
        assert len(curve) == 3, "the profile must have one value per collection member"


class TestDrawAOI:
    """``draw`` / ``drawn_geometry`` / ``aoi_crop`` / ``cross_filter`` (DI.8)."""

    def test_draw_box_registers_rectangles(self, m):
        m.draw("box")
        assert isinstance(m.layers[-1], gv.Rectangles), f"got {type(m.layers[-1])}"

    @pytest.mark.parametrize(
        "kind, element",
        [
            ("poly", "Polygons"),
            ("point", "Points"),
            ("freehand", "Path"),
            ("poly-edit", "Polygons"),
            ("curve-edit", "Path"),
        ],
    )
    def test_draw_other_kinds(self, m, kind, element):
        m.draw(kind)
        assert type(m.layers[-1]).__name__ == element, f"{kind} → {type(m.layers[-1])}"

    @pytest.mark.parametrize(
        "kind, stream_name",
        [("poly-edit", "PolyEdit"), ("curve-edit", "CurveEdit")],
    )
    def test_edit_kinds_bind_the_editing_stream(self, m, kind, stream_name):
        """The two edit kinds wire a vertex-editing stream, not a draw stream (IN-8 #434).

        Args:
            m: The map fixture.
            kind: The edit draw kind under test.
            stream_name: The HoloViews stream class it must bind.
        """
        m.draw(kind)
        assert type(m._draw_stream).__name__ == stream_name, (
            f"{kind} → {type(m._draw_stream).__name__}"
        )

    def test_on_resize_binds_a_plotsize_stream(self, m):
        """`on_resize` returns a DynamicMap carrying a PlotSize stream — the resize hook (IN-8 #434).

        Args:
            m: The map fixture.
        """
        dmap = m.on_resize(lambda width, height, scale: gv.Points([]))
        assert [type(s).__name__ for s in dmap.streams] == ["PlotSize"], (
            f"expected a PlotSize stream, got {[type(s).__name__ for s in dmap.streams]}"
        )

    def test_drawn_geometry_returns_raw_data_for_non_box(self, m):
        """A non-box draw stream returns its raw column dict (not a bbox tuple)."""
        m.draw("point")
        m._draw_stream.event(data={"Longitude": [1.0], "Latitude": [2.0]})
        assert m.drawn_geometry == {"Longitude": [1.0], "Latitude": [2.0]}

    def test_unknown_draw_kind_raises(self, m):
        with pytest.raises(ValueError, match="unknown draw kind"):
            m.draw("blob")

    def test_drawn_geometry_none_before_drawing(self, m):
        m.draw("box")
        assert m.drawn_geometry is None, "nothing drawn yet → None"

    def test_drawn_geometry_none_without_any_draw_call(self, m):
        """_draw_stream is initialized in __init__ (L1), so drawn_geometry is None pre-draw()."""
        assert m._draw_stream is None, "_draw_stream must be initialized in __init__"
        assert m.drawn_geometry is None, (
            "no draw tool added yet → None (no AttributeError)"
        )

    def test_box_event_yields_display_crs_bbox(self, m):
        m.draw("box")
        m._draw_stream.event(data={"x0": [1.0], "y0": [2.0], "x1": [3.0], "y1": [4.0]})
        assert m.drawn_geometry == (
            1.0,
            2.0,
            3.0,
            4.0,
        ), f"bbox not read back: {m.drawn_geometry}"

    def test_aoi_crop_calls_pyramids_crop(self, m):
        m.draw("box")
        m._draw_stream.event(
            data={"x0": [-1e5], "y0": [-1e5], "x1": [1e5], "y1": [1e5]}
        )
        captured = {}

        class _FakeDS:
            @property
            def spatial(self):
                """Return self as the 0.83 ``ds.spatial`` accessor."""
                return self

            def crop(self, *, bbox, epsg):
                captured["bbox"] = bbox
                captured["epsg"] = epsg
                return "cropped"

        assert m.aoi_crop(_FakeDS()) == "cropped"
        assert captured["bbox"] == (-1e5, -1e5, 1e5, 1e5)
        assert captured["epsg"] == 3857

    def test_aoi_crop_without_drawing_raises(self, m):
        m.draw("box")
        object2 = object()
        with pytest.raises(ValueError, match="needs a drawn box"):
            m.aoi_crop(object2)

    def test_cross_filter_links_panels(self, m):
        from pyramids.feature import FeatureCollection

        fc = FeatureCollection.read_file("tests/data/points.geojson")
        a = InteractiveMap().points(fc).render()
        b = InteractiveMap().points(fc).render()
        linker = m.cross_filter(a, b)
        assert hasattr(linker, "selection_expr"), "link_selections instance expected"
