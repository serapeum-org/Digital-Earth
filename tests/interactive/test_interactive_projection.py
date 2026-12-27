"""DI.9 — projections beyond Web-Mercator via the matplotlib backend (projection / graticule).

Renders Orthographic/Robinson through the HoloViews matplotlib backend (no browser); asserts the
backend switch, the projection on the rendered object, the tiles-vs-projection guards, and a headless
PNG export. Runs in the ``interactive`` pixi env.
"""

import pytest

from digitalearth.interactive import InteractiveMap
from digitalearth.interactive.view.projection import _element_extent

hv = pytest.importorskip("holoviews")
gv = pytest.importorskip("geoviews")


@pytest.fixture
def m() -> InteractiveMap:
    """A fresh Web-Mercator map for each test."""
    return InteractiveMap()


def _graticule_parameters():
    """Return both 2-D tiers' `graticule` parameters, so the two signatures can be compared.

    Returns:
        `(interactive, static)`, each a mapping of parameter name to `inspect.Parameter`.
    """
    import inspect

    from digitalearth.static.builders.projection import ProjectionMixin as StaticMixin

    return (
        inspect.signature(InteractiveMap.graticule).parameters,
        inspect.signature(StaticMixin.graticule).parameters,
    )


def _set_bounds_parameters():
    """Return both 2-D tiers' `set_bounds` parameters, so the two signatures can be compared.

    Returns:
        `(interactive, static)`, each a mapping of parameter name to `inspect.Parameter`.
    """
    import inspect

    from digitalearth.static.builders.projection import ProjectionMixin as StaticMixin

    return (
        inspect.signature(InteractiveMap.set_bounds).parameters,
        inspect.signature(StaticMixin.set_bounds).parameters,
    )


class TestBothTiersSpellTheFramingArgumentTheSameWay:
    """One Core name has to take one argument, under one name, on both 2-D tiers (review H2).

    The static tier's parameter was `bbox` and this tier's was `bounds`, so `set_bounds(bounds=...)` raised
    `TypeError` there and `set_bounds(bbox=...)` raised it here — a Core name whose argument ported in
    neither direction. `tests/base/test_map_conformance.py` holds the *behaviour* of a keyword call on every
    tier; this holds the signatures against each other, the same shape as the `graticule` comparison above,
    and it needs no engine call to fail.
    """

    def test_the_rectangle_is_the_first_parameter_under_one_name(self):
        """Both tiers call it `bounds`, which is the name the Core method and `Bounds` are named for.

        Test scenario:
            Read off the signatures rather than by calling, so a rename fails here before it reaches any
            figure — and asserted against the literal rather than against the other tier, because the two
            agreeing on `bbox` would be the same defect with one name.
        """
        interactive, static = _set_bounds_parameters()
        written = (
            next(name for name in interactive if name != "self"),
            next(name for name in static if name != "self"),
        )
        assert written == ("bounds", "bounds"), written

    def test_the_two_signatures_name_the_same_parameters_in_the_same_order(self):
        """Neither tier carries an extra spelling of the rectangle, nor a differently named `padding`.

        Test scenario:
            The name check above would pass if one tier grew `bbox=` back as a second parameter beside
            `bounds`, which is the shape a deprecation would take — and nothing here is released, so there
            is nothing to deprecate. Compared as ordered tuples, so a positional call ports too.
        """
        interactive, static = _set_bounds_parameters()
        assert tuple(interactive) == tuple(static), (tuple(interactive), tuple(static))


class TestProjection:
    """``projection`` — arbitrary display projections via the matplotlib backend."""

    def test_projection_makes_rasters_gv_with_crs(self, m, dataset):
        """Under a projection, image() emits a gv.Image (crs-aware) so GeoViews can reproject it."""
        m.projection("Robinson")
        m.field(dataset)
        assert isinstance(m.layers[0], gv.Image), (
            f"expected gv.Image under a projection, got {type(m.layers[0])}"
        )

    def test_no_projection_keeps_plain_hv_image(self, m, dataset):
        m.field(dataset)
        assert isinstance(m.layers[0], hv.Image) and not isinstance(
            m.layers[0], gv.Image
        )

    def test_render_sets_projection_on_the_object(self, m, dataset):
        m.projection("Orthographic").field(dataset)
        obj = m.render()
        proj = hv.Store.lookup_options("matplotlib", obj, "plot").kwargs.get(
            "projection"
        )
        assert proj is not None, (
            "render() must pass the projection through to the mpl backend"
        )
        assert "Orthographic" in type(proj).__name__

    def test_orthographic_png_export(self, m, dataset, tmp_path):
        out = tmp_path / "globe.png"
        m.projection("Orthographic").field(dataset).save(str(out))
        assert out.exists() and out.stat().st_size > 0

    def test_projection_none_returns_to_bokeh_path(self, m, dataset):
        m.projection("Robinson")
        m.projection(None)
        m.field(dataset)
        assert isinstance(m.layers[0], hv.Image) and not isinstance(
            m.layers[0], gv.Image
        )

    def test_chains(self, m):
        assert m.projection("Robinson") is m

    def test_epsg_int_projection(self, m, dataset):
        """An EPSG int projection resolves via process_crs and renders through the mpl backend."""
        m.projection(3857).field(dataset)
        obj = m.render()
        proj = hv.Store.lookup_options("matplotlib", obj, "plot").kwargs.get(
            "projection"
        )
        assert proj is not None, "EPSG-int projection must reach the mpl backend"

    def test_cartopy_object_passes_through(self, m, dataset):
        """A pre-built cartopy projection object is used verbatim (no name resolution)."""
        import cartopy.crs as ccrs

        proj = ccrs.Mollweide()
        m.projection(proj).field(dataset)
        assert m._projection is proj, "a cartopy object must pass straight through"

    def test_unknown_projection_name_raises(self, m):
        with pytest.raises(ValueError, match="unknown projection"):
            m.projection("NotAProjection")

    def test_graticule_opts_forwarded(self, m):
        m.graticule(line_width=0.5)
        assert isinstance(m.layers[-1], gv.element.Feature)


class TestProjectionWithTiles:
    """Tiles compose with a non-Mercator projection as a static reprojected RGB (both orders)."""

    def test_projection_after_tiles_composes(self, m, dataset):
        m.field(dataset).basemap("CartoLight")
        assert m.projection("Robinson") is m

    def test_tiles_after_projection_composes(self, m, dataset):
        m.projection("Robinson").field(dataset)
        assert m.basemap("CartoLight") is m

    def test_constructor_tiles_compose_with_projection(self):
        mp = InteractiveMap(tiles="CartoLight")
        assert mp.projection("Robinson") is mp

    @staticmethod
    def _stub_rgb(monkeypatch):
        """Replace get_tile_rgb with an offline stub that records its bbox/zoom and returns a gv.RGB."""
        import geoviews as gv
        import numpy as np

        calls: dict = {}

        def _stub(tile_source, bbox, zoom, bbox_crs=None):
            calls["address"] = tile_source
            calls["bbox"], calls["zoom"] = bbox, zoom
            return gv.RGB(np.zeros((2, 2, 3)), bounds=(-1.0, -1.0, 1.0, 1.0))

        monkeypatch.setattr(gv.util, "get_tile_rgb", _stub)
        return calls

    def test_projected_basemap_draws_a_static_rgb(self, m, dataset, monkeypatch):
        import geoviews as gv

        calls = self._stub_rgb(monkeypatch)
        m.projection("Robinson").field(dataset).basemap("CartoLight")
        m.render()
        drawn = [d.element for d in m._renderer.drawn.values()]
        assert any(isinstance(e, gv.RGB) for e in drawn), (
            "projected basemap must draw a gv.RGB"
        )
        assert len(calls.get("bbox", ())) == 4, (
            "get_tile_rgb was called with a 4-tuple bbox"
        )

    @pytest.mark.parametrize(
        "provider", [None, "Esri.WorldGrayCanvas", "EsriImagery"], ids=str
    )
    def test_the_fetcher_is_given_an_address(self, m, dataset, monkeypatch, provider):
        """It fills the address in for each tile, which it cannot do with the provider object itself."""
        calls = self._stub_rgb(monkeypatch)
        m.projection("Robinson").field(dataset)
        m.basemap() if provider is None else m.basemap(provider)
        m.render()
        address = calls["address"]
        filled = address.format(x=1, y=2, z=3, X=1, Y=2, Z=3)
        assert address.startswith("https://")
        assert "{" not in filled
        assert filled != address

    def test_the_key_of_a_provider_stays_out_of_the_figure(
        self, m, dataset, monkeypatch
    ):
        """The address the fetcher gets holds the key; what the map is described by does not."""
        import json

        import xyzservices

        calls = self._stub_rgb(monkeypatch)
        keyed = xyzservices.TileProvider(
            name="Mine",
            url="https://example.com/{z}/{x}/{y}.png?key={apikey}",
            attribution="me",
            apikey="s3cr3t",
        )
        m.projection("Robinson").field(dataset).basemap(keyed)
        m.render()
        assert "s3cr3t" in calls["address"]
        layers = [
            layer.to_dict() for layer in m.figure_spec.layers if layer.kind == "basemap"
        ]
        assert layers
        assert "s3cr3t" not in json.dumps(layers, default=str)

    def test_projected_basemap_via_widget_path_is_static_rgb(
        self, m, dataset, monkeypatch
    ):
        """The dashboard/layer-control basemap path (_with_basemap) also fetches a static RGB under a
        projection, not a live WMTS."""
        import geoviews as gv

        self._stub_rgb(monkeypatch)
        m.projection("Robinson").field(dataset)
        overlay = m._with_basemap(m.render(), "CartoLight")
        tiles = [e for e in overlay if type(e).__name__ in ("WMTS", "Tiles")]
        assert not tiles, (
            "the widget basemap must not build a live WMTS under a projection"
        )
        assert any(isinstance(e, gv.RGB) for e in overlay), (
            "the widget basemap must build a static gv.RGB under a projection"
        )

    def test_projection_after_basemap_reprojects_the_frozen_tiles(
        self, m, dataset, monkeypatch
    ):
        """A basemap drawn *before* projection() is re-materialized as a static RGB at render, not left a
        frozen live WMTS cartopy cannot reproject."""
        import geoviews as gv

        self._stub_rgb(monkeypatch)
        m.basemap("CartoLight").projection("Robinson").field(dataset)
        types = [type(e).__name__ for e in m.render()]
        assert "WMTS" not in types, (
            "a basemap built before projection() must not stay a live WMTS at render"
        )
        assert any(isinstance(e, gv.RGB) for e in m.render()), (
            "it must re-materialize as a static gv.RGB once projection() is set"
        )

    def test_projected_basemap_switch_replaces_not_stacks(
        self, m, dataset, monkeypatch
    ):
        """Switching basemaps on a projected map drops the old static-RGB basemap instead of stacking a second
        one under the new."""
        self._stub_rgb(monkeypatch)
        m.projection("Robinson").field(dataset)
        first = m._with_basemap(m.render(), "CartoLight")
        second = m._with_basemap(first, "OSM")
        rgb = [e for e in second if type(e).__name__ == "RGB"]
        assert len(rgb) == 1, (
            "switching basemaps must replace the old RGB basemap, not stack a second"
        )

    def test_basemap_filter_keeps_a_data_rgb(self):
        """The switcher filter drops a tagged basemap RGB but keeps a data ``rgb()`` layer — an RGB with no
        basemap group — so a data layer is never mistaken for a basemap."""
        import geoviews as gv
        import numpy as np

        from digitalearth.interactive.app.dashboard import _is_existing_basemap
        from digitalearth.interactive.view.projection import _BASEMAP_RGB_GROUP

        data_rgb = gv.RGB(np.zeros((2, 2, 3)), bounds=(-1.0, -1.0, 1.0, 1.0))
        assert not _is_existing_basemap(data_rgb), (
            "a data rgb() layer must not be treated as a basemap"
        )
        assert _is_existing_basemap(data_rgb.relabel(group=_BASEMAP_RGB_GROUP)), (
            "the tagged static basemap RGB must be treated as a basemap"
        )

    def test_projected_basemap_applies_opts(self, m, dataset, monkeypatch):
        """A styling opt passed to a basemap under a projection is applied to the static RGB — the ``if opts``
        branch of the projected tile path (coverage)."""
        import geoviews as gv

        self._stub_rgb(monkeypatch)
        m.projection("Robinson").field(dataset).basemap("CartoLight", alpha=0.5)
        drawn = [d.element for d in m._renderer.drawn.values()]
        assert any(isinstance(e, gv.RGB) for e in drawn), (
            "a projected basemap with a styling opt still draws a gv.RGB"
        )

    def test_projection_basemap_without_data_defers_quietly(self, m, monkeypatch):
        """A live WMTS basemap with projection set but nothing to frame is left in place at render rather than
        raising — the no-frame deferral branch of _redraw_basemaps."""
        self._stub_rgb(monkeypatch)
        m.basemap("CartoLight").projection(
            "Robinson"
        )  # a WMTS, then a projection, but no data to frame
        out = m.render()
        types = (
            [type(e).__name__ for e in out]
            if hasattr(out, "__len__")
            else [type(out).__name__]
        )
        assert "WMTS" in types, (
            "with nothing to frame, the live WMTS is left untouched, not reprojected or raised"
        )

    def test_projected_basemap_without_a_frame_refuses(self, m, monkeypatch):
        self._stub_rgb(monkeypatch)
        m.projection(
            "Robinson"
        )  # no data layer, so the basemap has nothing to frame on
        with pytest.raises(ValueError, match="nothing to frame"):
            m.basemap("CartoLight")

    def test_default_tiles_stay_wmts(self, m, dataset):
        m.field(dataset).basemap("CartoLight")
        m.render()
        names = {type(d.element).__name__ for d in m._renderer.drawn.values()}
        assert "WMTS" in names or "Tiles" in names, (
            f"default basemap must stay a WMTS tile: {names}"
        )


class TestTileZoom:
    """The XYZ zoom picked from a framed Web-Mercator span."""

    def test_world_span_is_zoom_zero(self):
        from digitalearth.interactive.view.projection import (
            _WEB_MERCATOR_WORLD_M,
            _tile_zoom_for,
        )

        assert _tile_zoom_for(_WEB_MERCATOR_WORLD_M) == 0

    def test_a_smaller_span_picks_a_higher_zoom(self):
        from digitalearth.interactive.view.projection import (
            _WEB_MERCATOR_WORLD_M,
            _tile_zoom_for,
        )

        assert _tile_zoom_for(_WEB_MERCATOR_WORLD_M / 1024) == 10

    def test_a_degenerate_span_falls_back(self):
        from digitalearth.interactive.view.projection import _tile_zoom_for

        assert _tile_zoom_for(0.0) == 2


class TestGraticule:
    """``graticule`` — lon/lat grid feature."""

    def test_graticule_adds_feature(self, m):
        m.graticule()
        assert isinstance(m.layers[0], gv.element.Feature), f"got {type(m.layers[0])}"

    def test_chains(self, m):
        assert m.graticule() is m


class TestGraticuleSpacing:
    """#252 — ``graticule`` takes the same lon_step/lat_step the static tier does."""

    def test_default_is_the_thirty_degree_grid(self, m):
        """Unchanged behaviour: no arguments still draws the 30-degree Natural-Earth grid."""
        m.graticule()
        assert m.layers[-1].data.name == "graticules_30", (
            f"default spacing changed: {m.layers[-1].data.name}"
        )

    @pytest.mark.parametrize("step", [1, 5, 10, 15, 20, 30])
    def test_requested_spacing_is_honoured(self, step):
        """The requested spacing selects the matching Natural-Earth graticule layer."""
        m = InteractiveMap().graticule(lon_step=step, lat_step=step)
        assert m.layers[-1].data.name == f"graticules_{step}", (
            f"lon_step/lat_step ignored: {m.layers[-1].data.name}"
        )

    def test_a_drawn_graticule_leaves_the_next_one_free(self):
        """The first one shown reads its lines from a file, which must not decide the spacing of the second."""
        hv.render(InteractiveMap().graticule().render())
        m = InteractiveMap().graticule(spacing=15)
        assert m.layers[0].data.name == "graticules_15"
        assert hv.render(m.render()).renderers

    def test_both_tiers_take_the_same_spacing_arguments(self):
        """The three spellings of a spacing are on both tiers' signatures (#324).

        Test scenario:
            `graticule` is a TIER2 name, so wherever it exists it means one thing: `lon_step`,
            `lat_step` and `spacing` are the keywords `base/contract.py` records for it, and a caller
            moving between tiers writes the same call. This half of the old signature check is unchanged
            — it is the half that is still literally true.
        """
        interactive, static = _graticule_parameters()
        for name in ("lon_step", "lat_step", "spacing"):
            assert name in interactive, f"interactive graticule must accept {name}"
            assert name in static, f"static graticule must accept {name}"

    def test_both_tiers_draw_the_same_grid_when_no_step_is_named(self):
        """A caller who names no spacing gets the same grid on either tier.

        Test scenario:
            This used to be checked by comparing the two signatures' default *values*, which held only
            while both tiers spelled 30 degrees as a literal. The static tier now defaults its two steps
            to `None`, so it can tell a step the caller wrote from one they did not and say when
            `spacing=` has discarded one (review R2-L3). The defaults are no longer the same value; the
            grid they draw still is, and the grid is what a caller moving between tiers is promised.

            So each side is read from what that tier actually drew rather than from its signature, which
            is a stronger claim than the one it replaces: either tier moving its default fails this,
            including by resolving `None` to something other than 30.
        """
        from digitalearth.static import Map

        drawn = InteractiveMap().graticule()
        interactive_step = int(drawn.layers[-1].data.name.rsplit("_", 1)[-1])
        built = Map(crs=4326)
        try:
            built.graticule(name="grid")
            props = built.figure_spec.layers.get("grid").symbology.props
        finally:
            built.close()
        assert (props["lon_step"], props["lat_step"]) == (
            interactive_step,
            interactive_step,
        ), (props, interactive_step)

    def test_both_tiers_default_their_steps_to_a_sentinel(self):
        """Both 2-D tiers default their steps to ``None``, and to the same spacing (#336).

        Test scenario:
            The divergence this probe used to pin is closed. The static tier defaulted its steps to
            `None` so it could tell a step the caller wrote from one they did not and warn when `spacing=`
            discarded one (review R2-L3); the interactive tier kept a literal `30.0` and said nothing,
            which was the same defect one tier over (#336). It now takes the same `None` sentinel and
            makes the same report, so the two signatures match again.

            The pair is still compared exactly — the same shape as `KEYWORD_SHORTFALLS` in
            `tests/test_contract_names.py` — so this fails the moment either tier changes its mind. The
            two tiers' named defaults are held equal as well, so neither can move its spacing without the
            other and reopen the drift the named constant exists to prevent.
        """
        from digitalearth.interactive.view.projection import (
            DEFAULT_GRATICULE_STEP as INTERACTIVE_DEFAULT,
        )
        from digitalearth.static.builders.projection import (
            DEFAULT_GRATICULE_STEP as STATIC_DEFAULT,
        )

        interactive, static = _graticule_parameters()
        sentinels = {
            name: (interactive[name].default, static[name].default)
            for name in ("lon_step", "lat_step")
        }
        assert sentinels == {
            "lon_step": (None, None),
            "lat_step": (None, None),
        }, sentinels
        assert INTERACTIVE_DEFAULT == STATIC_DEFAULT, (
            INTERACTIVE_DEFAULT,
            STATIC_DEFAULT,
        )

    def test_spacing_beside_a_named_step_warns_and_wins(self):
        """``spacing=`` overrides ``lon_step``/``lat_step`` and warns that it discarded them (#336).

        Test scenario:
            A call that names all three has two of its arguments thrown away. The static tier reports
            that; the interactive tier used to discard them in silence. It now warns with the static
            tier's wording, and `spacing` still wins — the grid drawn is the one `spacing` named.
        """
        import warnings

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            m = InteractiveMap().graticule(lon_step=10, lat_step=10, spacing=30)
        discards = [
            str(w.message)
            for w in caught
            if issubclass(w.category, UserWarning) and "discarded" in str(w.message)
        ]
        assert discards, [str(w.message) for w in caught]
        assert "spacing=30" in discards[0], discards[0]
        assert "lon_step=10" in discards[0], discards[0]
        assert m.layers[-1].data.name == "graticules_30", m.layers[-1].data.name

    def test_spacing_alone_is_silent(self):
        """``spacing=`` with no step named is the ordinary square-grid call, and warns nothing (#336)."""
        import warnings

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            InteractiveMap().graticule(spacing=30)
        assert [str(w.message) for w in caught if "discarded" in str(w.message)] == []

    def test_asymmetric_spacing_raises(self, m):
        """Natural Earth ships symmetric graticules only — say so, do not ignore the request."""
        with pytest.raises(ValueError, match="symmetric"):
            m.graticule(lon_step=10, lat_step=20)

    def test_unsupported_spacing_raises(self, m):
        with pytest.raises(ValueError, match="exist only at"):
            m.graticule(lon_step=7, lat_step=7)

    def test_style_opts_still_forwarded_alongside_spacing(self, m):
        m.graticule(lon_step=10, lat_step=10, line_width=0.5)
        assert isinstance(m.layers[-1], gv.element.Feature)
        assert m.layers[-1].data.name == "graticules_10"

    def test_chains(self, m):
        assert m.graticule(lon_step=15, lat_step=15) is m


class _RangesTo:
    """An object that answers ``range`` with fixed edges, the way a caller's own element may.

    ``_element_extent`` asks the element for its range rather than reading the data behind it, so an object
    that answers ``range`` is a supported input — the docstring says so. It is also the only way to reach the
    non-finite guard: HoloViews drops an infinity out of its own elements before ``range`` ever sees it, so a
    real ``hv.Scatter`` carrying ``inf`` reports a finite range instead.
    """

    def __init__(self, edges):
        """Store the edges to report.

        Args:
            edges: The ``(xmin, ymin, xmax, ymax)`` this element should claim to cover.
        """
        self._xmin, self._ymin, self._xmax, self._ymax = edges

    def range(self, dimension):
        """Return the low/high pair for one dimension, as a HoloViews element would.

        Args:
            dimension: ``0`` for x, ``1`` for y.

        Returns:
            The ``(low, high)`` pair for that dimension.
        """
        return (self._xmin, self._xmax) if dimension == 0 else (self._ymin, self._ymax)


class TestElementExtent:
    """``_element_extent`` — the rectangle one element covers, or ``None`` when it has no frame to give."""

    def test_a_finite_element_reports_its_four_edges(self):
        """A scatter with real coordinates answers ``(xmin, ymin, xmax, ymax)``.

        Test scenario:
            Two points spanning x 0..4 and y 1..9. Every edge is a different number, so a transposed or
            reordered pair could not pass this.
        """
        extent = _element_extent(hv.Scatter([(0.0, 1.0), (4.0, 9.0)]))
        assert extent == (0.0, 1.0, 4.0, 9.0), (
            f"expected the four edges in order, got {extent}"
        )

    def test_no_element_has_no_extent(self):
        """``None`` in place of an element answers ``None`` rather than raising.

        Test scenario:
            A panel with no layer to measure passes ``None``; a frame cannot be set from it.
        """
        assert _element_extent(None) is None, (
            "None in place of an element must not be measured"
        )

    def test_an_element_built_from_no_data_has_no_extent(self):
        """An empty element ranges to ``(None, None)``, which is not a rectangle.

        Test scenario:
            ``hv.Scatter([])`` — HoloViews answers ``None`` for both ends of both dimensions, so the
            edges are present as values but name no region.
        """
        assert _element_extent(hv.Scatter([])) is None, (
            "an element built from no data must not yield a frame"
        )

    @pytest.mark.parametrize(
        "edges, which",
        [
            ((0.0, 1.0, float("inf"), 9.0), "an infinite east edge"),
            ((float("-inf"), 1.0, 4.0, 9.0), "an infinite west edge"),
            ((0.0, 1.0, 4.0, float("nan")), "a NaN north edge"),
            ((0.0, float("nan"), 4.0, 9.0), "a NaN south edge"),
        ],
    )
    def test_a_non_finite_edge_has_no_extent(self, edges, which):
        """A range that is present but not finite is refused instead of reaching the frame.

        Args:
            edges: The ``(xmin, ymin, xmax, ymax)`` the element reports.
            which: Which edge is not finite, so a failure names it.

        Test scenario:
            ``inf`` and ``nan`` both have to be refused, and on either end of either dimension: each one
            becomes an axes limit that cannot be drawn, and ``nan`` additionally compares false against
            everything, so a bounds check downstream would silently pass it.
        """
        extent = _element_extent(_RangesTo(edges))
        assert extent is None, f"{which} must not yield a frame, got {extent}"
