"""DI.1b — interactive vector builders (points / path / polygons / choropleth).

Element-type, CRS-declaration and styling assertions plus matplotlib-backend render smokes — no
browser, no network. Runs in the ``interactive`` pixi env; every test ``importorskip``s geoviews.
"""

import numpy as np
import pytest

from digitalearth.interactive import InteractiveMap

hv = pytest.importorskip("holoviews")
gv = pytest.importorskip("geoviews")


@pytest.fixture
def m() -> InteractiveMap:
    """A fresh Web-Mercator map for each test."""
    return InteractiveMap()


@pytest.fixture
def point_fc():
    """The point fixture as a pyramids FeatureCollection (EPSG:32618, numeric 'fid')."""
    from pyramids.feature import FeatureCollection

    return FeatureCollection.read_file("tests/data/points.geojson")


@pytest.fixture
def polygon_fc(point_fc):
    """A polygon FeatureCollection built by buffering the point fixture (same CRS, 'fid' column)."""
    fc = point_fc.copy()
    fc["geometry"] = fc.geometry.buffer(500.0)
    return fc


class TestPoints:
    """``points`` — point layers from a FeatureCollection."""

    def test_registers_gv_points_and_chains(self, m, point_fc):
        out = m.points(point_fc)
        assert out is m, "points() must return the map for chaining"
        assert isinstance(m.layers[0], gv.Points), (
            f"expected gv.Points, got {type(m.layers[0])}"
        )

    def test_crs_is_declared_as_display_crs(self, m, point_fc):
        """The element's crs must be the display CRS GeoViews built internally (no re-projection)."""
        m.points(point_fc)
        crs = m.layers[0].crs
        assert "3857" in str(crs) or "Mercator" in type(crs).__name__, (
            f"element CRS should declare the 3857 display CRS, got {crs!r}"
        )

    def test_coordinates_are_reprojected_via_pyramids(self, m, point_fc):
        """Geometry must be in Web-Mercator metres (pyramids to_crs), not the source UTM range."""
        m.points(point_fc)
        x_values = m.layers[0].dimension_values(0)
        expected = point_fc.to_crs(3857).geometry.x.to_numpy()
        assert np.allclose(np.sort(x_values), np.sort(expected)), (
            "point x coordinates must equal the pyramids-reprojected geometry"
        )

    def test_value_column_drives_colour_and_hover(self, m, point_fc):
        m.points(point_fc, column="fid", cmap="magma")
        element = m.layers[0]
        assert "fid" in [d.name for d in element.vdims], (
            "value column must be a vdim for hover"
        )
        style = hv.Store.lookup_options("bokeh", element, "style").kwargs
        assert style["color"] == "fid"
        assert style["cmap"] == "magma"

    def test_size_is_recorded(self, m, point_fc):
        m.points(point_fc, size=12.0)
        style = hv.Store.lookup_options("bokeh", m.layers[0], "style").kwargs
        assert style["size"] == 12.0, f"size not honoured: {style.get('size')}"

    def test_already_display_crs_passes_through(self, m, point_fc, monkeypatch):
        """Features already in 3857 must not be reprojected again (pyramids to_crs untouched)."""
        mercator = point_fc.to_crs(3857)

        def _boom(*a, **k):  # pragma: no cover - only fires on regression
            raise AssertionError(
                "to_crs must not run for features already in the display CRS"
            )

        monkeypatch.setattr(type(mercator), "to_crs", _boom)
        m.points(mercator)
        assert isinstance(m.layers[0], gv.Points)

    def test_mpl_render_smoke(self, m, point_fc, tmp_path):
        out = tmp_path / "points.png"
        m.points(point_fc, column="fid").save(str(out))
        assert out.exists() and out.stat().st_size > 0


class TestPath:
    """``path`` — line layers."""

    def test_registers_gv_path(self, m, point_fc):
        lines = point_fc.copy()
        lines["geometry"] = point_fc.geometry.shortest_line(
            point_fc.geometry.shift(1).fillna(point_fc.geometry.iloc[0])
        )
        m.lines(lines)
        assert isinstance(m.layers[0], gv.Path), (
            f"expected gv.Path, got {type(m.layers[0])}"
        )


#: Four line values whose two-class quantile cut has a hand-known break at the median of 5 and 9.
_FLOW_VALUES = (1.0, 5.0, 9.0, 13.0)

#: The three edges the two-class quantile cut of :data:`_FLOW_VALUES` produces.
_FLOW_EDGES = [1.0, 7.0, 13.0]


def _flow_lines(values):
    """Return one diagonal line per value, carrying it in a numeric ``flow`` column.

    Args:
        values: The column's values, one per line.

    Returns:
        A pyramids ``FeatureCollection`` of ``LineString`` geometries in EPSG:4326.
    """
    import geopandas as gpd
    from pyramids.feature import FeatureCollection
    from shapely.geometry import LineString

    return FeatureCollection(
        gpd.GeoDataFrame(
            {"flow": list(values)},
            geometry=[LineString([(i, 0), (i + 1, 1)]) for i in range(len(values))],
            crs=4326,
        )
    )


def _flow_polygons(values):
    """Return one unit square per value, carrying it in a numeric ``flow`` column.

    Args:
        values: The column's values, one per square.

    Returns:
        A pyramids ``FeatureCollection`` of ``Polygon`` geometries in EPSG:4326.
    """
    import geopandas as gpd
    from pyramids.feature import FeatureCollection
    from shapely.geometry import Polygon

    return FeatureCollection(
        gpd.GeoDataFrame(
            {"flow": list(values)},
            geometry=[
                Polygon([(i, 0), (i + 1, 0), (i + 1, 1), (i, 1)])
                for i in range(len(values))
            ],
            crs=4326,
        )
    )


class TestPathClassify:
    """``lines`` gained the Core colour vocabulary (#332): ``column`` / ``scheme`` / ``k`` / ``cmap``."""

    def test_a_graduated_line_layer_records_the_choropleth_edges(self, m):
        """``lines(column=, scheme=)`` cuts the column into the same edges a choropleth of them does.

        Args:
            m: The map under test.

        Test scenario:
            Four values cut into two quantile classes give the hand-known edges :data:`_FLOW_EDGES`; a
            ``choropleth`` of the same values and scheme records the identical list.
        """
        m.lines(_flow_lines(_FLOW_VALUES), column="flow", scheme="quantiles", k=2)
        through_lines = list(m.last_breaks)
        reference = InteractiveMap()
        reference.choropleth(
            _flow_polygons(_FLOW_VALUES), "flow", scheme="quantiles", k=2
        )
        through_choropleth = list(reference.last_breaks)
        reference.close()
        assert through_lines == _FLOW_EDGES, (
            f"a graduated line layer recorded {through_lines}, not {_FLOW_EDGES}"
        )
        assert through_lines == through_choropleth, (
            f"lines recorded {through_lines}, choropleth recorded {through_choropleth}"
        )

    def test_a_categorical_line_layer_records_the_distinct_values(self, m):
        """``scheme="categorical"`` records every distinct value as its own class, as choropleth does.

        Args:
            m: The map under test.

        Test scenario:
            Two distinct values give two categories; the categorical choropleth of the same values records
            the same two, since the interactive tier's categorical key is the recorded category list.
        """
        m.lines(_flow_lines((1.0, 2.0, 1.0)), column="flow", scheme="categorical")
        through_lines = list(m.last_breaks)
        reference = InteractiveMap()
        reference.choropleth(
            _flow_polygons((1.0, 2.0, 1.0)), "flow", scheme="categorical"
        )
        through_choropleth = list(reference.last_breaks)
        reference.close()
        assert through_lines == [1.0, 2.0], (
            f"a categorical line layer recorded {through_lines}, not the distinct values"
        )
        assert through_lines == through_choropleth, (
            f"lines recorded {through_lines}, choropleth recorded {through_choropleth}"
        )

    def test_a_continuous_line_column_colours_by_that_field(self, m):
        """``lines(column=)`` with no scheme colours along a ramp keyed to the column.

        Args:
            m: The map under test.
        """
        m.lines(_flow_lines((1.0, 9.0)), column="flow", cmap="plasma")
        style = hv.Store.lookup_options("bokeh", m.layers[0], "style").kwargs
        assert style["color"] == "flow", (
            f"the line colour is not the column: {style.get('color')}"
        )
        assert style["cmap"] == "plasma", (
            f"the colormap did not reach the element: {style.get('cmap')}"
        )

    def test_a_scheme_without_a_column_is_refused(self, m):
        """A ``scheme`` styles a ``column``; naming one without a column is an error, not a no-op.

        Args:
            m: The map under test.

        Test scenario:
            Silently drawing one flat colour would leave the caller believing the lines were classified.
        """
        features = _flow_lines(_FLOW_VALUES)
        with pytest.raises(ValueError, match=r"scheme= classifies column="):
            m.lines(features, scheme="quantiles")

    def test_width_and_opacity_reach_the_element(self, m):
        """``width`` is HoloViews' ``line_width`` and ``opacity`` its ``alpha`` — both the Core spelling.

        Args:
            m: The map under test.

        Test scenario:
            A bare ``width=`` must be the line's thickness, not the plot's, and ``opacity`` must arrive as
            the engine's ``alpha``.
        """
        m.lines(_flow_lines((1.0, 9.0)), width=3.0, opacity=0.4)
        style = hv.Store.lookup_options("bokeh", m.layers[0], "style").kwargs
        assert style["line_width"] == 3.0, (
            f"width did not reach line_width: {style.get('line_width')}"
        )
        assert style["alpha"] == 0.4, (
            f"opacity did not reach alpha: {style.get('alpha')}"
        )

    def test_a_flat_lines_layer_clears_stale_last_breaks(self, m):
        """A flat ``lines`` layer resets ``last_breaks``, the way ``choropleth`` does (#332 L3).

        Args:
            m: The map under test.

        Test scenario:
            ``last_breaks`` is a legacy raw-numbers accessor. A categorical fill records its categories on
            it; a following flat ``lines`` (no ``column``) left those stale categories reported, while
            ``choropleth`` clears it on its own flat/continuous path. The new ``lines`` builder must match.
        """
        m.choropleth(_flow_polygons((1.0, 2.0, 1.0)), "flow", scheme="categorical")
        assert m.last_breaks is not None, (
            "precondition: the categorical fill records breaks"
        )
        m.lines(_flow_lines((1.0, 9.0)))
        assert m.last_breaks is None, (
            f"a flat lines layer left stale breaks: {m.last_breaks}"
        )

    def test_a_continuous_lines_layer_clears_stale_last_breaks(self, m):
        """A continuous (column, no scheme) ``lines`` layer also resets ``last_breaks`` (#332 L3).

        Args:
            m: The map under test.

        Test scenario:
            The continuous ramp records no class edges, so a prior categorical fill's breaks must not keep
            reporting on ``last_breaks`` after it.
        """
        m.choropleth(_flow_polygons((1.0, 2.0, 1.0)), "flow", scheme="categorical")
        m.lines(_flow_lines((1.0, 9.0)), column="flow")
        assert m.last_breaks is None, (
            f"a continuous lines layer left stale breaks: {m.last_breaks}"
        )

    def test_a_flat_points_layer_clears_stale_last_breaks(self, m, point_fc):
        """The ``points`` sibling of the reset: a flat ``points`` layer also clears ``last_breaks`` (#332 L3).

        Args:
            m: The map under test.
            point_fc: A point FeatureCollection whose ``fid`` column is not used here (flat layer).

        Test scenario:
            ``points`` shared the ``lines`` gap — only its categorical/graduated branches touched
            ``last_breaks`` — so a flat points layer after a categorical fill reported stale categories.
        """
        m.choropleth(_flow_polygons((1.0, 2.0, 1.0)), "flow", scheme="categorical")
        m.points(point_fc)
        assert m.last_breaks is None, (
            f"a flat points layer left stale breaks: {m.last_breaks}"
        )

    def test_a_rasterized_points_layer_clears_stale_last_breaks(self, m, point_fc):
        """A density (rasterized) ``points`` layer also clears ``last_breaks`` (#332 round-2 M2).

        Args:
            m: The map under test.
            point_fc: A point FeatureCollection.

        Test scenario:
            ``points`` short-circuits to ``rasterize()`` before the classify chain, and ``rasterize`` records
            no class edges, so the reset has to sit above that early-return — otherwise a prior categorical
            call's breaks kept reporting on the density layer.
        """
        pytest.importorskip("datashader")
        m.choropleth(_flow_polygons((1.0, 2.0, 1.0)), "flow", scheme="categorical")
        m.points(point_fc, rasterize=True)
        assert m.last_breaks is None, (
            f"a rasterized points layer left stale breaks: {m.last_breaks}"
        )


class TestResampleDeclutter:
    """``resample=`` — viewport-aware vector decluttering via geoviews' resample_geometry (#709 DG-3)."""

    def test_resampled_polygons_build_a_rangexy_dynamicmap(self, m, polygon_fc):
        from holoviews.streams import RangeXY

        layer = m.polygons(polygon_fc, resample=True).layers[0]
        assert isinstance(layer, hv.DynamicMap)
        assert any(isinstance(s, RangeXY) for s in layer.streams)

    def test_resampled_lines_build_a_rangexy_dynamicmap(self, m):
        from holoviews.streams import RangeXY

        layer = m.lines(_flow_lines((1.0, 9.0)), resample=True).layers[0]
        assert isinstance(layer, hv.DynamicMap)
        assert any(isinstance(s, RangeXY) for s in layer.streams)

    def test_resample_options_round_trip_through_the_figure_spec(self, m, polygon_fc):
        m.polygons(
            polygon_fc, resample=True, resample_options={"tolerance_factor": 0.01}
        )
        props = m.figure_spec.layers.get(m.layer_ids[0]).symbology.props
        assert props["resample"] is True
        assert dict(props["resample_options"]) == {"tolerance_factor": 0.01}

    def test_unknown_resample_option_is_refused(self, m, polygon_fc):
        with pytest.raises(ValueError, match="unknown resample option"):
            m.polygons(
                polygon_fc, resample=True, resample_options={"toleranceFactor": 0.01}
            )

    def test_resample_options_without_resample_is_refused(self, m, polygon_fc):
        with pytest.raises(ValueError, match="resample=False"):
            m.polygons(polygon_fc, resample_options={"tolerance_factor": 0.01})

    def test_resample_with_rasterize_warns_and_forces_raw_glyphs(self, m, polygon_fc):
        """resample=True + rasterize=True warns and forces the raw-glyph resampled path (#709)."""
        from holoviews.streams import RangeXY

        with pytest.warns(UserWarning, match="cannot also datashade"):
            result = m.polygons(polygon_fc, resample=True, rasterize=True)
        layer = result.layers[0]
        assert isinstance(layer, hv.DynamicMap)
        assert any(isinstance(s, RangeXY) for s in layer.streams)

    def test_resample_with_big_data_threshold_warns(self, m, polygon_fc):
        """resample=True + an explicit big_data_threshold warns that datashade is dropped (#709)."""
        with pytest.warns(UserWarning, match="cannot also datashade"):
            m.polygons(polygon_fc, resample=True, big_data_threshold=1)

    def test_a_default_polygons_layer_is_not_a_dynamicmap(self, m, polygon_fc):
        assert not isinstance(m.polygons(polygon_fc).layers[0], hv.DynamicMap)

    def test_classified_resample_builds_a_rangexy_dynamicmap(self, m):
        """scheme= + resample= threads through the classified path to a resampled DynamicMap (#709, R2-M1)."""
        from holoviews.streams import RangeXY

        layer = m.polygons(
            _flow_polygons((1.0, 2.0, 1.0)),
            column="flow",
            scheme="categorical",
            resample=True,
        ).layers[0]
        assert isinstance(layer, hv.DynamicMap)
        assert any(isinstance(s, RangeXY) for s in layer.streams)

    def test_classified_resample_warns_once_not_twice(self, m):
        """scheme= + resample= + big_data_threshold= drops datashade with ONE warning, not two (R2-L1)."""
        polys = _flow_polygons((1.0, 2.0, 1.0))
        with pytest.warns(UserWarning) as records:
            m.polygons(
                polys,
                column="flow",
                scheme="categorical",
                resample=True,
                big_data_threshold=1,
            )
        rasterize_warnings = [
            r for r in records if "rasterize" in str(r.message).lower()
        ]
        assert len(rasterize_warnings) == 1, [str(r.message) for r in records]


class TestPolygonsAndChoropleth:
    """``polygons`` / ``choropleth`` — polygon layers and colour-by-attribute fills."""

    def test_registers_gv_polygons(self, m, polygon_fc):
        m.polygons(polygon_fc)
        assert isinstance(m.layers[0], gv.Polygons), f"got {type(m.layers[0])}"

    def test_outline_only_when_no_column(self, m, polygon_fc):
        m.polygons(polygon_fc)
        style = hv.Store.lookup_options("bokeh", m.layers[0], "style").kwargs
        assert style["fill_alpha"] == 0.0, "no-column polygons must draw outlines only"

    @pytest.mark.parametrize("scheme", [None, "categorical", "quantiles"])
    def test_every_choropleth_scheme_is_described_as_a_choropleth(
        self, polygon_fc, scheme
    ):
        """What a figure says a layer is must not depend on which colouring path drew it.

        Args:
            polygon_fc: Buffered points with a numeric `fid`.
            scheme: The colouring path — the continuous ramp, distinct values, or classes.

        Test scenario:
            The continuous ramp delegated to `polygons()`, which records `polygons`, so the one
            `choropleth()` call a caller makes most often was described as a plain polygon layer while the
            categorical and graduated paths said `choropleth` (review L6).
        """
        interactive_map = InteractiveMap()
        try:
            interactive_map.choropleth(polygon_fc, "fid", scheme=scheme)
            layer = interactive_map.figure_spec.layers.get(interactive_map.layer_ids[0])
            assert layer.kind == "choropleth", layer.kind
        finally:
            interactive_map.close()

    def test_polygons_with_a_column_is_still_described_as_polygons(self, polygon_fc):
        """The other half: `polygons(column=)` fills by an attribute and stays a polygon layer.

        Args:
            polygon_fc: Buffered points with a numeric `fid`.
        """
        interactive_map = InteractiveMap()
        try:
            interactive_map.polygons(polygon_fc, column="fid")
            layer = interactive_map.figure_spec.layers.get(interactive_map.layer_ids[0])
            assert layer.kind == "polygons", layer.kind
        finally:
            interactive_map.close()

    def test_choropleth_colours_by_column(self, m, polygon_fc):
        m.choropleth(polygon_fc, "fid", cmap="plasma", clim=(0.0, 10.0))
        element = m.layers[0]
        assert isinstance(element, gv.Polygons)
        assert "fid" in [d.name for d in element.vdims], (
            "choropleth column must be a vdim"
        )
        style = hv.Store.lookup_options("bokeh", element, "style").kwargs
        assert style["color"] == "fid"
        assert style["cmap"] == "plasma"
        plot = hv.Store.lookup_options("bokeh", element, "plot").kwargs
        assert plot["clim"] == (0.0, 10.0), f"clim not honoured: {plot.get('clim')}"

    def test_categories_span_a_colormap_that_lists_256_colours(self, m, polygon_fc):
        """The first class has the first colour of plasma and the last class its last.

        Args:
            m: The map.
            polygon_fc: Polygons with a number each.
        """
        m.choropleth(polygon_fc, "fid", scheme="categorical", cmap="plasma")
        style = hv.Store.lookup_options("bokeh", m.layers[0], "style").kwargs
        drawn = [style["cmap"][str(category)] for category in m.last_breaks]
        assert (drawn[0], drawn[-1]) == ("#0d0887", "#f0f921")

    def test_choropleth_categorical_scheme(self, m, polygon_fc):
        """scheme='categorical' gives one *discrete* colour per distinct value, recording the categories (DC.8).

        The colour column (``fid``, numeric) is rendered as discrete string labels with a ``{label: colour}``
        dict cmap, so Bokeh colours it categorically rather than interpolating a continuous palette (M1).
        """
        m.choropleth(polygon_fc, "fid", scheme="categorical")
        element = m.layers[0]
        assert isinstance(element, gv.Polygons)
        style = hv.Store.lookup_options("bokeh", element, "style").kwargs
        assert style["color"] == "fid"
        cmap = style["cmap"]
        assert isinstance(cmap, dict), (
            f"categorical cmap should be a label->colour dict, got {cmap!r}"
        )
        assert all(isinstance(c, str) and c.startswith("#") for c in cmap.values()), (
            f"hex colours: {cmap}"
        )
        # one discrete colour per distinct value, and the labels are the (stringified) categories
        n = len(m.last_breaks)
        assert n >= 1, "categories should be recorded"
        assert len(cmap) == n, f"expected {n} discrete colours, got {len(cmap)}"
        assert set(cmap) == {str(c) for c in m.last_breaks}, (
            "cmap keys must be the category labels"
        )
        # the rendered colour column is discrete (string), not the original numeric dtype
        assert element.dimension_values("fid").dtype.kind in ("U", "O"), (
            "colour column must be string-typed"
        )

    def test_choropleth_categorical_missing_values_get_fallback(self, m, polygon_fc):
        """A NaN/None category gets the neutral '#cccccc' fallback in the dict cmap (web parity, L1)."""
        fc = polygon_fc.copy()
        n = len(fc)
        kinds = [("a", "b")[i % 2] for i in range(n)]
        kinds[0] = None
        fc["kind"] = kinds
        m.choropleth(fc, "kind", scheme="categorical")
        cmap = hv.Store.lookup_options("bokeh", m.layers[0], "style").kwargs["cmap"]
        assert cmap.get("n/a") == "#cccccc", (
            f"missing values must map to the neutral fallback: {cmap}"
        )
        assert {"a", "b"} <= set(cmap), (
            f"real categories must still be coloured: {cmap}"
        )

    def test_choropleth_categorical_real_na_not_clobbered(self, m, polygon_fc):
        """A genuine 'n/a' category keeps its colour; missing rows use a collision-free sentinel (L3)."""
        fc = polygon_fc.copy()
        n = len(fc)
        kinds = [("n/a", "b")[i % 2] for i in range(n)]
        kinds[0] = None
        fc["kind"] = kinds
        m.choropleth(fc, "kind", scheme="categorical")
        cmap = hv.Store.lookup_options("bokeh", m.layers[0], "style").kwargs["cmap"]
        assert cmap.get("n/a") not in (None, "#cccccc"), (
            f"the real 'n/a' category must keep its colour: {cmap}"
        )
        assert cmap.get("n/a_") == "#cccccc", (
            f"missing rows must use a distinct sentinel: {cmap}"
        )

    def test_choropleth_missing_column_raises(self, m, polygon_fc):
        with pytest.raises(KeyError, match="nope"):
            m.choropleth(polygon_fc, "nope")

    def test_choropleth_mpl_render_smoke(self, m, polygon_fc, tmp_path):
        out = tmp_path / "choropleth.png"
        m.choropleth(polygon_fc, "fid").save(str(out))
        assert out.exists() and out.stat().st_size > 0


#: Each vector builder call, by the name a failure reports it under, as `(builder, geometry, kwargs)`.
_ONE_WARP_CALLS = {
    "points": ("points", "point", {}),
    "points-graduated": (
        "points",
        "point",
        {"column": "fid", "scheme": "quantiles", "k": 3},
    ),
    "points-categorical": (
        "points",
        "point",
        {"column": "fid", "scheme": "categorical"},
    ),
    "polygons": ("polygons", "polygon", {}),
    "polygons-column": ("polygons", "polygon", {"column": "fid"}),
    "choropleth": ("choropleth", "polygon", {"column": "fid"}),
    "choropleth-categorical": (
        "choropleth",
        "polygon",
        {"column": "fid", "scheme": "categorical"},
    ),
    "choropleth-graduated": (
        "choropleth",
        "polygon",
        {"column": "fid", "scheme": "quantiles", "k": 3},
    ),
}


class TestAVectorLayerIsReprojectedOnce:
    """The drawer reprojects what it draws, so the builder must not warp the same frame first."""

    @pytest.mark.parametrize("call", sorted(_ONE_WARP_CALLS))
    def test_one_builder_call_warps_its_features_once(
        self, call, point_fc, polygon_fc, monkeypatch
    ):
        """A builder that describes its layer needs the attribute values and the row count, not a warp.

        Args:
            call: Which builder call to count, a key of `_ONE_WARP_CALLS`.
            point_fc: The point fixture, in EPSG:32618 so the Web-Mercator map has to reproject it.
            polygon_fc: The same points buffered into polygons.
            monkeypatch: Used to count calls to the tier's vector reprojection.

        Test scenario:
            Since the seam, the drawer reprojects what it draws. The builders kept their own
            `_display_gdf` too — for a row count and a column's values, which a warp does not change — and
            discarded the result, so every one of these warped the frame twice (review M8).
        """
        from digitalearth.interactive.builders import vector

        warps = []
        real = vector.reproject

        def counting(dataset, crs):
            """Count the call and warp as the tier would.

            Args:
                dataset: What is being warped.
                crs: Where to.

            Returns:
                The warped dataset.
            """
            warps.append(crs)
            return real(dataset, crs)

        monkeypatch.setattr(vector, "reproject", counting)
        builder, geometry, kwargs = _ONE_WARP_CALLS[call]
        features = point_fc if geometry == "point" else polygon_fc
        interactive_map = InteractiveMap()
        try:
            getattr(interactive_map, builder)(features, **kwargs)
            assert len(interactive_map.layers) == 1, "the layer was not drawn"
            assert len(warps) == 1, f"{call} warped its features {len(warps)} times"
        finally:
            interactive_map.close()


class TestRasterVectorCompose:
    """Raster + vector layers compose into one overlay (the DI.1 headline)."""

    def test_image_plus_choropleth_overlay(self, m, dataset, polygon_fc):
        m.field(dataset).choropleth(polygon_fc, "fid")
        overlay = m.render()
        assert isinstance(overlay, hv.Overlay)
        assert len(overlay) == 2, (
            f"expected 2 layers in the overlay, got {len(overlay)}"
        )


class TestGraduatedPoints:
    """``points(scheme=...)`` classifies through the same path a classified polygon layer uses."""

    def test_a_classified_point_layer_records_its_breaks(self, m, point_fc):
        """``points(column=, scheme=)`` colours by class and records the edges on ``last_breaks``.

        Args:
            m: The map under test.
            point_fc: A point ``FeatureCollection`` fixture.

        Test scenario:
            The tier took neither ``scheme`` nor ``k`` while the web tier took both, so a classified point
            layer was impossible here and routine there. It now goes through the one classifier this tier
            uses for polygons, which is what makes the edges — and so the legend — agree between the two.
        """
        m.points(point_fc, column="fid", scheme="quantiles", k=3)
        assert m.last_breaks is not None, (
            f"a classified layer must record its edges, got {m.last_breaks!r}"
        )
        assert len(m.last_breaks) == 4, (
            f"3 classes must record 4 edges, got {m.last_breaks!r}"
        )
        assert all(isinstance(edge, float) for edge in m.last_breaks), (
            f"the edges must be plain floats for the legend to render, got {m.last_breaks!r}"
        )

    def test_no_scheme_leaves_the_points_on_a_continuous_ramp(self, m, point_fc):
        """``scheme=None`` keeps the previous behaviour: one colour dimension, no class edges.

        Args:
            m: The map under test.
            point_fc: A point ``FeatureCollection`` fixture.

        Test scenario:
            The classification is opt-in on every tier, so the default must not start binning a column that
            a caller expects to read as a continuous ramp.
        """
        m.points(point_fc, column="fid")
        assert not m.last_breaks, (
            f"an unclassified layer must record no breaks, got {m.last_breaks!r}"
        )


class TestGraduatedChoropleth:
    """#245 — graduated schemes classify here too, matching the web tier's classifier."""

    @pytest.fixture
    def m(self) -> InteractiveMap:
        return InteractiveMap()

    @pytest.fixture
    def polygon_fc(self):
        from pyramids.feature import FeatureCollection

        fc = FeatureCollection.read_file("tests/data/points.geojson").copy()
        fc["geometry"] = fc.geometry.buffer(500.0)
        return fc

    def test_quantiles_renders_instead_of_raising(self, m, polygon_fc):
        """The call that raised NotImplementedError now builds a graduated polygon layer."""
        out = m.choropleth(polygon_fc, "fid", scheme="quantiles", k=5)
        assert out is m, "choropleth() must return the map for chaining"
        assert isinstance(m.layers[0], gv.Polygons), (
            f"expected gv.Polygons, got {type(m.layers[0])}"
        )
        style = hv.Store.lookup_options("bokeh", m.layers[0], "style").kwargs
        plot = hv.Store.lookup_options("bokeh", m.layers[0], "plot").kwargs
        assert isinstance(style["cmap"], list), (
            f"a graduated layer needs a list of flat colours: {style['cmap']}"
        )
        assert len(style["cmap"]) == 5, (
            f"one flat colour per class expected: {style['cmap']}"
        )
        assert len(plot["color_levels"]) == 6, (
            f"k+1 class edges expected: {plot['color_levels']}"
        )
        assert type(hv.renderer("bokeh").get_plot(m.layers[0])).__name__.endswith(
            "PolygonPlot"
        ), "the graduated layer must build a real polygon plot"

    def test_breaks_match_the_shared_classifier(self, m, polygon_fc):
        """``last_breaks`` holds the edges cleopatra's classify returns — the web tier's contract."""
        from cleopatra.styling.styles import classify

        m.choropleth(polygon_fc, "fid", scheme="quantiles", k=5)
        edges, _ = classify(polygon_fc.to_crs(3857)["fid"].to_numpy(), "quantiles", 5)
        assert m.last_breaks == [float(edge) for edge in edges], (
            f"breaks must match the shared classifier: {m.last_breaks}"
        )

    @pytest.mark.parametrize("scheme", ["equal_interval", "fisher_jenks"])
    def test_other_schemes_classify_too(self, m, polygon_fc, scheme):
        m.choropleth(polygon_fc, "fid", scheme=scheme, k=4)
        assert m.last_breaks is not None, (
            f"{scheme} must record its class edges: {m.last_breaks}"
        )
        assert len(m.last_breaks) == 5, (
            f"{scheme} must produce k+1 edges: {m.last_breaks}"
        )

    def test_k_controls_the_class_count(self, m, polygon_fc):
        m.choropleth(polygon_fc, "fid", scheme="quantiles", k=3)
        style = hv.Store.lookup_options("bokeh", m.layers[0], "style").kwargs
        assert len(style["cmap"]) == 3, f"k=3 must give 3 colours: {style['cmap']}"
        assert len(m.last_breaks) == 4, f"k=3 must give 4 edges: {m.last_breaks}"

    def test_explicit_clim_reaches_a_graduated_layer(self, m, polygon_fc):
        """``clim=`` is forwarded on the graduated path, and a caller's own opts still win over it.

        Args:
            m: The map under test.
            polygon_fc: The buffered point fixture, classified on ``fid``.

        Test scenario:
            A caller pinning the colour limits — to hold one scale across several maps — passes ``clim``
            the same way on every path. The graduated branch builds its own style dict, so the limits
            have to be merged into it rather than dropped on the way to the classifier.
        """
        m.choropleth(polygon_fc, "fid", scheme="quantiles", k=3, clim=(0.0, 10.0))
        options = {
            **hv.Store.lookup_options("bokeh", m.layers[0], "style").kwargs,
            **hv.Store.lookup_options("bokeh", m.layers[0], "plot").kwargs,
        }
        assert options.get("clim") == (0.0, 10.0), (
            f"clim must reach the graduated layer, got {options.get('clim')!r}"
        )

    def test_unknown_scheme_errors_with_context(self, m, polygon_fc):
        """An unclassifiable request names the column, the scheme and k (web-tier parity)."""
        with pytest.raises(ValueError, match=r"cannot classify column 'fid'"):
            m.choropleth(polygon_fc, "fid", scheme="not_a_scheme")

    def test_categorical_and_continuous_are_unchanged(self, m, polygon_fc):
        """The two schemes that already worked keep their exact behaviour."""
        categorical = InteractiveMap().choropleth(
            polygon_fc, "fid", scheme="categorical"
        )
        cmap = hv.Store.lookup_options("bokeh", categorical.layers[0], "style").kwargs[
            "cmap"
        ]
        assert isinstance(cmap, dict), "categorical still maps label -> colour"
        m.choropleth(polygon_fc, "fid")
        assert m.last_breaks is None, "the continuous ramp still records no breaks"
        assert (
            hv.Store.lookup_options("bokeh", m.layers[0], "style").kwargs["cmap"]
            == "viridis"
        ), "the continuous ramp still takes the cmap name straight through"


class TestTheClassifiedPointLayerRefusesWhatItCannotHonour:
    """Round-2 review M2/M3/M4/M5 — the newly shared classification, on the tier that added it."""

    def test_a_scheme_without_a_value_column_is_refused(self, m, point_fc):
        """M2 — ``points(scheme=...)`` with nothing to classify was accepted and silently dropped.

        Args:
            m: The map under test.
            point_fc: A point ``FeatureCollection`` fixture.

        Test scenario:
            A dropped styling request, on the same branch that added ``_reject_unsupported`` specifically so
            requests are refused rather than dropped. The message has to name ``column``, because that
            is the half the caller has to add.
        """
        with pytest.raises(ValueError) as excinfo:
            m.points(point_fc, scheme="quantiles", k=2)
        message = str(excinfo.value)
        assert "column=" in message, (
            f"the message must name the half the caller has to add: {message}"
        )
        assert "scheme=" in message, (
            f"the message must name the request that was refused: {message}"
        )
        assert not m.layers, "nothing may be drawn when the request was refused"

    def test_a_categorical_scheme_colours_points_by_distinct_value(self, m, point_fc):
        """M3 — ``points(scheme="categorical")`` died in the float coercion every other tier avoids.

        Args:
            m: The map under test.
            point_fc: A point ``FeatureCollection`` fixture.

        Test scenario:
            The same defect class as the ``extruded_polygons`` crash fixed earlier: classification ran after
            a float coercion, so a label column raised "could not convert string to float". It now takes the
            same distinct-value path ``choropleth(scheme="categorical")`` takes, so both key a column alike.
        """
        fc = point_fc.copy()
        fc["label"] = [("a", "b", "c")[index % 3] for index in range(len(fc))]
        m.points(fc, column="label", scheme="categorical")
        style = m.style_of(m.layers[0])["common"]
        assert isinstance(style["cmap"], dict), (
            f"a categorical point layer maps label -> colour, got {style['cmap']!r}"
        )
        assert style["colorbar"] is False, (
            "a categorical layer is keyed by swatches, not a colorbar"
        )
        assert m.last_breaks == sorted({"a", "b", "c"}), m.last_breaks

    def test_a_categorical_point_layer_matches_the_polygon_one(self, m, point_fc):
        """M3 — the point and polygon categorical paths must agree on the colours they assign.

        Args:
            m: The map under test.
            point_fc: A point ``FeatureCollection`` fixture.

        Test scenario:
            One classifier is the point of the shared helper; two implementations would let a point layer
            and a polygon layer over the same column disagree on which colour a category gets.
        """
        fc = point_fc.copy()
        fc["label"] = [str(value % 3) for value in range(len(fc))]
        polygons = fc.copy()
        polygons["geometry"] = polygons.geometry.buffer(500.0)
        m.points(fc, column="label", scheme="categorical")
        other = InteractiveMap().choropleth(polygons, "label", scheme="categorical")
        point_cmap = m.style_of(m.layers[0])["common"]["cmap"]
        polygon_cmap = other.style_of(other.layers[0])["common"]["cmap"]
        assert point_cmap == polygon_cmap, (point_cmap, polygon_cmap)

    @pytest.mark.parametrize("builder", ["points", "choropleth"])
    def test_an_explicit_option_outranks_the_classifier_on_both_builders(
        self, m, point_fc, polygon_fc, builder
    ):
        """M4 — the shared classifier had opposite kwarg precedence on its two callers.

        Args:
            m: The map under test.
            point_fc: A point ``FeatureCollection`` fixture.
            polygon_fc: A polygon ``FeatureCollection`` fixture.
            builder: Which classified builder to exercise.

        Test scenario:
            ``points()`` let the classifier win over ``**opts`` while ``_graduated_polygons()`` let the
            caller win, so ``colorbar=False`` was honoured on a classified choropleth and ignored on a
            classified point layer. The caller's explicit value wins on both.
        """
        if builder == "points":
            m.points(point_fc, column="fid", scheme="quantiles", k=2, colorbar=False)
        else:
            m.choropleth(polygon_fc, "fid", scheme="quantiles", k=2, colorbar=False)
        style = m.style_of(m.layers[0])["common"]
        assert style["colorbar"] is False, (
            f"an explicit colorbar=False must survive classification, got {style!r}"
        )

    @pytest.mark.parametrize("colours", [["#ff0000", "#00ff00"], ["#ff0000"] * 9])
    def test_a_colour_list_that_does_not_match_the_class_count_is_refused(
        self, m, polygon_fc, colours
    ):
        """M5 — a short colour list collapsed classes onto one colour with no warning.

        Args:
            m: The map under test.
            polygon_fc: A polygon ``FeatureCollection`` fixture.
            colours: An explicit colour sequence that does not carry one colour per class.

        Test scenario:
            ``sample_cmap`` takes a sequence as given, so the class edges and the colour list could disagree
            silently — three of five classes rendering identically. One colour per class, or a colormap
            name to sample; anything else is refused by name.
        """
        with pytest.raises(ValueError) as excinfo:
            m.choropleth(polygon_fc, "fid", scheme="quantiles", k=5, cmap=colours)
        message = str(excinfo.value)
        assert "one colour per class" in message, message
        assert f"{len(colours)} colours for 5 classes" in message, message

    def test_a_colour_list_of_exactly_k_is_honoured(self, m, polygon_fc):
        """The guard must not disturb the deliberate case it protects.

        Args:
            m: The map under test.
            polygon_fc: A polygon ``FeatureCollection`` fixture.
        """
        colours = ["#ff0000", "#00ff00", "#0000ff"]
        m.choropleth(polygon_fc, "fid", scheme="quantiles", k=3, cmap=colours)
        style = m.style_of(m.layers[0])["common"]
        assert style["cmap"] == colours, style["cmap"]


class TestAnOutlineAlphaTheCallerChose:
    """The outline-only default is the builder's, so it is described only where it applies."""

    @pytest.mark.parametrize(
        "opts, expected",
        [
            pytest.param({}, {"fill_alpha": 0.0}, id="no-fill-was-asked-for"),
            pytest.param({"fill_alpha": 0.4}, {}, id="the-caller-asked-for-a-fill"),
        ],
    )
    def test_the_description_carries_the_default_only_when_it_applies(
        self, m, polygon_fc, opts, expected
    ):
        """A figure holds the resolved style; the caller's own keywords are held beside the layer.

        Args:
            m: The map under test.
            polygon_fc: Buffered points with a numeric `fid`.
            opts: The styling keywords the caller passes.
            expected: The resolved style the layer must be described with.

        Test scenario:
            The drawer merges the caller's keywords *over* the resolved style, so recording
            ``fill_alpha = 0.0`` unconditionally still draws the fill they asked for on this map — the
            check above, which reads the rendered style, cannot tell the two apart. What it changes is
            the description: a figure written from it and read back elsewhere, without the held
            keywords, then says "outlines only" for a layer the caller asked to fill.
        """
        m.polygons(polygon_fc, **opts)
        described = m.figure_spec.layers.get(
            list(m.figure_spec.layers.ids)[0]
        ).symbology.props["common"]
        assert described == expected, (
            f"polygons(**{opts}) was described with the resolved style {described}"
        )


class TestAClassifiedLayerTakesThePathEveryOtherBuilderTakes:
    """A path is the only input that yields a storable figure, so a classified layer has to take one.

    `DataRef.of` records a path as a path and anything else as an `object:` reference, and
    `FigureSpec.to_dict` refuses an `object:`-backed figure by name. So on this tier a classified layer was
    either drawable (from a `FeatureCollection`) or storable (from a path), never both: the two classifying
    helpers indexed the caller's argument rather than the frame it names, and a string answered
    `TypeError: string indices must be integers` from inside the classifier (round 2, M8). The unclassified
    branch never had the problem, because it hands the argument to the drawer and the renderer opens it.
    """

    #: The point fixture as the path a storable figure records, rather than as an opened object.
    POINTS = "tests/data/points.geojson"

    @staticmethod
    def _stored(interactive_map):
        """Return the sources a figure built from this map would be written with.

        Args:
            interactive_map: The map whose figure is written.

        Returns:
            `{layer_id: uri}` — a path for a layer a figure can carry, an `object:` reference for one it
            cannot.
        """
        figure = interactive_map.figure_spec
        return {layer_id: ref.uri for layer_id, ref in sorted(figure.sources.items())}

    @pytest.mark.parametrize("scheme", ["categorical", "quantiles"])
    def test_a_classified_choropleth_builds_from_a_path(self, m, scheme):
        """Both classifying branches of `choropleth` must read the named file, not the name.

        Args:
            m: The map under test.
            scheme: The classifying branch — distinct values, or classes.
        """
        m.choropleth(self.POINTS, "fid", scheme=scheme, k=3)
        assert self._stored(m) == {"choropleth-1": self.POINTS}, self._stored(m)

    @pytest.mark.parametrize("scheme", ["categorical", "quantiles"])
    def test_a_classified_point_layer_builds_from_a_path(self, m, scheme):
        """The sibling call site: `points` classifies through the same two helpers.

        Args:
            m: The map under test.
            scheme: The classifying branch — distinct values, or classes.

        Test scenario:
            Reported against `choropleth`, but the two helpers are shared with `points`, which fails the
            same way. Fixing only the reported builder would leave half the class.
        """
        m.points(self.POINTS, column="fid", scheme=scheme, k=3)
        assert self._stored(m) == {"points-1": self.POINTS}, self._stored(m)

    def test_the_classes_are_the_ones_the_opened_frame_yields(self, m, point_fc):
        """Opening the path must classify the file's own values, not merely stop raising.

        Args:
            m: The map under test.
            point_fc: The same features, already opened.

        Test scenario:
            A fix that classified an empty or placeholder frame would build a layer and store a path while
            colouring it by breaks that belong to nothing; the two inputs have to agree on the edges.
        """
        opened = InteractiveMap()
        try:
            opened.choropleth(point_fc, "fid", scheme="quantiles", k=3)
            expected = list(opened.last_breaks)
        finally:
            opened.close()
        m.choropleth(self.POINTS, "fid", scheme="quantiles", k=3)
        assert list(m.last_breaks) == expected, (
            f"a path classified to {m.last_breaks}, the opened frame to {expected}"
        )

    def test_a_path_the_column_is_not_in_is_still_refused(self, m):
        """Opening the frame must not swallow the refusal a wrong column earns.

        Test scenario:
            `choropleth` checks the column against `features.columns`, which a string does not have, so a
            path has always deferred that refusal to the draw. It must still arrive.
        """
        with pytest.raises(KeyError):
            m.choropleth(self.POINTS, "not_a_column", scheme="quantiles", k=3)


class TestACallersFillAlphaReachesTheDrawnElement:
    """What the engine is told, not what the figure says it was told (round 2, N9).

    `2120eb7c` replaced the only render-side assertion on a caller's `fill_alpha` with a description-side
    one. The replacement is the right check for the description — the builder's outline-only default must
    be recorded only where it applies — but it left the tier with no check that a keyword a caller passed
    ever reaches the element. That is the exact path the held-value split travels: a keyword kept beside
    the layer instead of in the description draws correctly only while the drawer still merges it back, and
    the whole suite was green with `cmap` already broken that way (round 2, H4).

    `test_outline_only_when_no_column` covers the builder's own default. These two cover the caller's.
    """

    def test_an_outline_only_layer_draws_the_fill_the_caller_asked_for(
        self, m, polygon_fc
    ):
        """`polygons()` defaults an unfilled layer to `fill_alpha = 0.0`; the caller's value must win.

        Args:
            m: The map under test.
            polygon_fc: Buffered points with a numeric `fid`.
        """
        m.polygons(polygon_fc, fill_alpha=0.4)
        style = hv.Store.lookup_options("bokeh", m.layers[0], "style").kwargs
        assert style.get("fill_alpha") == 0.4, (
            f"the caller's fill_alpha never reached the element: {style.get('fill_alpha')}"
        )

    def test_a_filled_layer_draws_the_fill_the_caller_asked_for(self, m, polygon_fc):
        """The same keyword over a resolved style, which is where precedence could swallow it.

        Args:
            m: The map under test.
            polygon_fc: Buffered points with a numeric `fid`.

        Test scenario:
            A coloured layer resolves `color`/`cmap`/`colorbar` of its own, and the caller's keywords are
            merged *over* that. A merge in the other order would draw the builder's style and drop the
            caller's, which the outline-only case above cannot tell apart — it has no resolved style.
        """
        m.polygons(polygon_fc, column="fid", fill_alpha=0.4)
        style = hv.Store.lookup_options("bokeh", m.layers[0], "style").kwargs
        assert style.get("fill_alpha") == 0.4, (
            f"the caller's fill_alpha lost to the resolved style: {style.get('fill_alpha')}"
        )


class TestSegmentsAndRectangles:
    """``segments`` / ``rectangles`` — data kinds via gv.Segments / gv.Rectangles (#677 IBT-13)."""

    @pytest.fixture
    def box_df(self):
        """Two boxes/segments as display-coordinate (x0, y0, x1, y1) corners."""
        import pandas as pd

        return pd.DataFrame(
            {"x0": [0.0, 1e6], "y0": [0.0, 1e6], "x1": [2e6, 3e6], "y1": [2e6, 3e6]}
        )

    def test_segments_kind(self, m, box_df):
        m.segments(box_df, line_width=2)
        assert isinstance(m.layers[-1], gv.Segments)

    def test_rectangles_kind(self, m, box_df):
        m.rectangles(box_df)
        assert isinstance(m.layers[-1], gv.Rectangles)

    def test_segments_custom_columns(self, m):
        import pandas as pd

        df = pd.DataFrame({"a": [0.0], "b": [0.0], "c": [1e6], "d": [1e6]})
        m.segments(df, x0="a", y0="b", x1="c", y1="d")
        assert isinstance(m.layers[-1], gv.Segments)


def _four(kind: str, values):
    """Four features in a row, as points, lines or squares, with one column `flag`."""
    import geopandas as gpd
    from shapely.geometry import LineString, Point, box

    make = {
        "points": lambda i: Point(i, 0),
        "lines": lambda i: LineString([(i, 0), (i + 1, 1)]),
    }.get(kind, lambda i: box(i, 0, i + 1, 1))
    return gpd.GeoDataFrame(
        {"flag": values}, geometry=[make(i) for i in range(4)], crs=4326
    )


class TestAColumnWithOneValueIsVisible:
    """The engine takes a lone whole number for a colour of its own, near black and see-through."""

    @pytest.mark.parametrize("kind", ["points", "lines", "polygons", "choropleth"])
    @pytest.mark.parametrize("dtype", ["int32", "uint8", "Int64", "bool"])
    def test_a_lone_value_is_drawn_through_a_colour_mapper(self, m, kind, dtype):
        """A column that holds the same number or flag in every row still has a colour per row."""
        from bokeh.models import ColorMapper

        features = _four(kind, np.ones(4)).astype({"flag": dtype})
        getattr(m, kind)(features, column="flag")
        figure = hv.render(m.render())
        assert len(list(figure.select({"type": ColorMapper}))) == 1

    def test_ground_circles_are_visible_too(self, m):
        """Points drawn at a size on the ground take another route to the same colours."""
        from bokeh.models import ColorMapper

        from digitalearth.interactive.builders.sizes import GroundRadius

        m.points(
            _four("points", np.ones(4, int)), column="flag", size=GroundRadius(1000.0)
        )
        figure = hv.render(m.render())
        assert len(list(figure.select({"type": ColorMapper}))) == 1

    def test_an_empty_column_is_still_drawn_grey(self, m):
        """A column without a single value has no range, and its features take the colour for no data."""
        from bokeh.models import ColorMapper

        m.points(_four("points", np.full(4, np.nan)), column="flag")
        (mapper,) = hv.render(m.render()).select({"type": ColorMapper})
        assert (mapper.low, mapper.high) == (None, None)

    def test_the_callers_frame_keeps_its_type(self, m):
        """The numbers are converted on a copy."""
        features = _four("points", np.ones(4, "int32"))
        m.points(features, column="flag")
        assert features["flag"].dtype == "int32"


#: Amsterdam and Los Angeles — a transatlantic route whose geodesic bows north over Greenland (#879).
_AMS = (4.76, 52.31)
_LAX = (-118.41, 33.94)

#: Tokyo and San Francisco — a route whose geodesic crosses the 180th meridian (#879).
_HND = (139.78, 35.55)
_SFO = (-122.38, 37.62)


def _route(start, end, **columns):
    """Return a one-row FeatureCollection with a LineString from ``start`` to ``end`` (EPSG:4326).

    Args:
        start: The ``(lon, lat)`` origin.
        end: The ``(lon, lat)`` destination.
        **columns: Optional attribute columns, each a one-element list; defaults to ``route=["r"]``.

    Returns:
        A pyramids ``FeatureCollection`` of one ``LineString`` in EPSG:4326.
    """
    import geopandas as gpd
    from pyramids.feature import FeatureCollection
    from shapely.geometry import LineString

    return FeatureCollection(
        gpd.GeoDataFrame(
            columns or {"route": ["r"]},
            geometry=[LineString([start, end])],
            crs=4326,
        )
    )


class TestGreatCircle:
    """``lines(great_circle=True)`` draws the shortest path over the ground, split at the antimeridian (#879)."""

    def test_amsterdam_to_los_angeles_densifies_over_greenland(self):
        """The densified transatlantic path gains vertices and reaches far north of either endpoint."""
        from digitalearth.interactive.builders.vector import _along_great_circle

        geom = _along_great_circle(_route(_AMS, _LAX)).geometry.iloc[0]
        assert geom.geom_type == "LineString"
        assert len(geom.coords) == 91, (
            "100 km geodesic densification of AMS->LAX is 91 points"
        )
        assert round(max(lat for _lon, lat in geom.coords), 2) == 64.55

    def test_tokyo_to_san_francisco_is_cut_in_two_at_the_meridian(self):
        """A route across +-180 becomes a two-part line that ends at the meridian, not one across the map."""
        from digitalearth.interactive.builders.vector import _along_great_circle

        dense = _along_great_circle(_route(_HND, _SFO))
        assert len(dense) == 1, "the split line must stay one feature"
        geom = dense.geometry.iloc[0]
        assert geom.geom_type == "MultiLineString"
        assert len(geom.geoms) == 2, "the antimeridian crossing splits it in two"
        for part in geom.geoms:
            lons = [lon for lon, _lat in part.coords]
            assert max(lons) - min(lons) < 180.0, "no part spans the whole map"
        assert max(lon for lon, _ in geom.geoms[0].coords) > 179.0
        assert min(lon for lon, _ in geom.geoms[1].coords) < -178.0

    def test_a_short_line_across_the_meridian_splits_without_crashing(self):
        """A crossing on the first segment must not build single-point parts (shapely refuses those)."""
        from digitalearth.interactive.builders.vector import _along_great_circle

        dense = _along_great_circle(_route((179.5, 10.0), (-179.9, 10.2)))
        geom = dense.geometry.iloc[0]
        assert geom.geom_type == "MultiLineString"
        assert len(geom.geoms) == 2, "the crossing splits the short line in two"
        for part in geom.geoms:
            assert len(part.coords) >= 2, (
                "each part is a drawable line, not a lone point"
            )
        assert round(max(lon for lon, _ in geom.geoms[0].coords), 1) == 180.0
        assert round(min(lon for lon, _ in geom.geoms[1].coords), 1) == -180.0

    def test_a_westbound_short_crossing_leaves_the_meridian_at_minus_180(self):
        """A crossing the other way (west over -180) exits at -180 and re-enters at +180."""
        from digitalearth.interactive.builders.vector import _along_great_circle

        geom = _along_great_circle(_route((-179.9, 10.0), (179.5, 10.2))).geometry.iloc[
            0
        ]
        assert geom.geom_type == "MultiLineString"
        assert len(geom.geoms) == 2
        assert round(min(lon for lon, _ in geom.geoms[0].coords), 1) == -180.0
        assert round(max(lon for lon, _ in geom.geoms[1].coords), 1) == 180.0

    def test_a_geographic_multipart_line_splits_only_its_crossing_part(self):
        """Each part of a multi-line is densified; only the one crossing +-180 is cut, the rest kept."""
        import geopandas as gpd
        from pyramids.feature import FeatureCollection
        from shapely.geometry import MultiLineString

        from digitalearth.interactive.builders.vector import _along_great_circle

        mls = MultiLineString(
            [[(179.0, 10.0), (-179.0, 10.5)], [(0.0, 0.0), (1.0, 1.0)]]
        )
        fc = FeatureCollection(gpd.GeoDataFrame({"r": ["m"]}, geometry=[mls], crs=4326))
        geom = _along_great_circle(fc).geometry.iloc[0]
        assert geom.geom_type == "MultiLineString"
        assert len(geom.geoms) == 3, (
            "the crossing part splits in two, the other part stays whole"
        )

    def test_a_row_without_a_geometry_is_skipped_and_the_rest_drawn(self):
        """``geodesic_segmentize`` refuses a null geometry, so the empty row is dropped and the rest densified."""
        import geopandas as gpd
        from pyramids.feature import FeatureCollection
        from shapely.geometry import LineString

        from digitalearth.interactive.builders.vector import _along_great_circle

        fc = FeatureCollection(
            gpd.GeoDataFrame(
                {"route": ["ams-lax", "missing"]},
                geometry=[LineString([_AMS, _LAX]), None],
                crs=4326,
            )
        )
        dense = _along_great_circle(fc)
        assert list(dense["route"]) == ["ams-lax"], (
            "the missing-geometry row is skipped"
        )
        assert len(dense.geometry.iloc[0].coords) == 91

    def test_a_projected_multipart_layer_is_densified_without_splitting(self):
        """A projected line cannot cross +-180, so it is densified but never cut (the Rhine, EPSG:3035)."""
        from pyramids.feature import FeatureCollection

        from digitalearth.interactive.builders.vector import _along_great_circle

        fc = FeatureCollection.read_file("examples/data/rhine_river_centerline.geojson")
        dense = _along_great_circle(fc)
        assert len(dense) == len(fc)
        assert dense.epsg == 3035

    def test_the_option_travels_in_the_figure_not_the_held_store(self, m):
        """``great_circle`` is a plain flag recorded on the layer, so a saved figure carries it."""
        m.lines(_route(_AMS, _LAX), great_circle=True)
        layer_id = m.layer_ids[0]
        props = m.figure_spec.layers.get(layer_id).symbology.props
        assert props["great_circle"] is True
        assert "great_circle" not in m._held_for(layer_id)

    def test_without_the_option_a_route_still_draws_two_points(self, m):
        """The default is unchanged: the caller's own two-point line is drawn as given."""
        m.lines(_route(_AMS, _LAX))
        geom = m.layers[0].data.geometry.iloc[0]
        assert len(geom.coords) == 2

    def test_the_drawn_line_follows_the_densified_path(self, m):
        """With the option, the drawn geometry is the 91-point geodesic densification."""
        m.lines(_route(_AMS, _LAX), great_circle=True)
        geom = m.layers[0].data.geometry.iloc[0]
        assert len(geom.coords) == 91

    def test_a_two_part_line_keeps_its_column_for_hover(self, m):
        """The split line stays one row, so its column survives for colour, hover and selection."""
        m.lines(_route(_HND, _SFO, flow=[7.0]), great_circle=True, column="flow")
        data = m.layers[0].data
        assert len(data) == 1
        assert list(data["flow"]) == [7.0]
        assert data.geometry.iloc[0].geom_type == "MultiLineString"

    def test_a_reloaded_figure_draws_the_same_densified_path(self, m):
        """Drawn from the figure alone, with nothing held, the reloaded layer densifies identically."""
        m.lines(_route(_AMS, _LAX), great_circle=True)
        figure = m.figure_spec
        reloaded = InteractiveMap()
        try:
            drawn = reloaded._renderer.draw_layer(figure, m.layer_ids[0])
            assert len(drawn.element.data.geometry.iloc[0].coords) == 91
        finally:
            reloaded.close()

    def test_the_docstring_documents_the_option(self):
        """``lines()`` documents ``great_circle`` so callers can find it."""
        assert "great_circle" in InteractiveMap.lines.__doc__
