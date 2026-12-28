"""Tests for digitalearth.interactive.charts.charts — HoloViz/Bokeh charts (DC.6).

The lazy-import contract runs without the engine; the chart builders ``importorskip`` holoviews and run in the
``interactive`` pixi env.
"""

import sys

import numpy as np
import pytest

from digitalearth.interactive.charts import charts as icharts


class TestLazyImport:
    """The module imports without holoviews; builders fail actionably without it."""

    def test_module_imports_without_engine(self):
        for name in (
            "histogram",
            "scatter",
            "bar",
            "line",
            "bar_by",
            "line_by",
            "box",
            "violin",
            "distribution",
            "bivariate",
            "area",
            "spread",
            "errorbars",
            "spikes",
            "scatter_matrix",
            "parallel_coordinates",
            "andrews_curves",
            "lag_plot",
            "sankey",
            "chord",
            "step",
            "decimate",
            "adjoined_histogram",
            "categorical_aggregate2d",
            "waterfall",
            "slope",
            "ohlc",
            "dendrogram",
            "rolling",
            "resample",
            "rolling_outlier_std",
            "heatmap",
        ):
            assert hasattr(icharts, name), f"interactive.charts.{name} should exist"

    def test_missing_engine_raises_actionable_error(self, monkeypatch):
        monkeypatch.setitem(
            sys.modules, "holoviews", None
        )  # makes `import holoviews` raise
        with pytest.raises(ImportError, match=r"digitalearth\[interactive\]"):
            icharts.histogram([1, 2, 3])

    def test_missing_hvplot_raises_actionable_error(self, monkeypatch):
        pytest.importorskip("holoviews")  # holoviews present; only hvplot is missing
        monkeypatch.setitem(sys.modules, "hvplot", None)  # makes `import hvplot` raise
        with pytest.raises(ImportError, match=r"digitalearth\[interactive\]"):
            icharts.scatter_matrix([[1, 2], [3, 4]])


class TestInteractiveCharts:
    """The chart builders return the expected HoloViews elements (engine required)."""

    @pytest.fixture(autouse=True)
    def _need_engine(self):
        pytest.importorskip("holoviews")

    @pytest.fixture
    def gdf(self):
        gpd = pytest.importorskip("geopandas")
        from shapely.geometry import Point

        return gpd.GeoDataFrame(
            {
                "cat": ["a", "a", "b"],
                "year": [2000, 2000, 2010],
                "a_val": [1.0, 2.0, 3.0],
                "b_val": [3.0, 2.0, 1.0],
            },
            geometry=[Point(i, i) for i in range(3)],
            crs=4326,
        )

    def test_histogram(self):
        import holoviews as hv

        assert isinstance(icharts.histogram([1, 1, 2, 3, 3, 3], bins=3), hv.Histogram)

    def test_histogram_by_column(self, gdf):
        import holoviews as hv

        assert isinstance(icharts.histogram(gdf, column="a_val", bins=3), hv.Histogram)

    def test_histogram_raw_array_drops_nonfinite(self):
        """A raw array with NaN/inf histograms cleanly instead of raising an opaque numpy range error (L2)."""
        import holoviews as hv

        assert isinstance(
            icharts.histogram([1.0, np.nan, 3.0, np.inf, 2.0], bins=3), hv.Histogram
        )

    def test_scatter_arrays(self):
        import holoviews as hv

        assert isinstance(icharts.scatter([1, 2, 3], [4, 5, 6]), hv.Scatter)

    def test_scatter_by_column(self, gdf):
        import holoviews as hv

        assert isinstance(icharts.scatter("a_val", "b_val", data=gdf), hv.Scatter)

    def test_bar_and_line(self):
        import holoviews as hv

        assert isinstance(icharts.bar([0, 1, 2], [3, 1, 4]), hv.Bars)
        assert isinstance(icharts.line([0, 1, 2], [0, 1, 4]), hv.Curve)

    def test_bar_by_and_line_by(self, gdf):
        import holoviews as hv

        assert isinstance(icharts.bar_by(gdf, "cat", "a_val", agg="sum"), hv.Bars)
        assert isinstance(icharts.line_by(gdf, "year", "a_val", agg="mean"), hv.Curve)

    def test_box_single_and_grouped(self, gdf):
        import holoviews as hv

        assert isinstance(icharts.box(gdf, column="a_val"), hv.BoxWhisker)
        assert isinstance(icharts.box(gdf, column="a_val", by="cat"), hv.BoxWhisker)

    def test_violin_single_and_grouped(self, gdf):
        import holoviews as hv

        assert isinstance(icharts.violin(gdf, column="a_val"), hv.Violin)
        assert isinstance(icharts.violin(gdf, column="a_val", by="cat"), hv.Violin)

    def test_distribution(self, gdf):
        import holoviews as hv

        assert isinstance(icharts.distribution(gdf, column="a_val"), hv.Distribution)

    def test_distribution_raw_array_drops_nonfinite(self):
        import holoviews as hv

        assert isinstance(
            icharts.distribution([1.0, np.nan, 3.0, 2.0]), hv.Distribution
        )

    def test_bivariate(self, gdf):
        import holoviews as hv

        assert isinstance(icharts.bivariate("a_val", "b_val", data=gdf), hv.Bivariate)

    @pytest.mark.parametrize(
        ("offset", "expected"), [(0.0, 3.0), (1000.0, 0.15)], ids=["near", "far"]
    )
    def test_bivariate_reaches_as_far_as_its_wider_column(self, offset, expected):
        """Two columns a thousand apart are not a wide spread, so the density is computed close to them."""
        import holoviews as hv

        rng = np.random.default_rng(3)
        x, y = rng.normal(0, 5, 400), rng.normal(offset, 25, 400)
        element = icharts.bivariate(x, y)
        cut = hv.Store.lookup_options("bokeh", element, "plot").kwargs["cut"]
        assert cut == pytest.approx(expected, rel=0.1)

    def test_points_without_any_spread_have_the_usual_reach(self):
        """There is no width to correct by, and missing values are not points."""
        assert icharts.density_reach([4.0, 4.0], [4.0, 4.0]) == 3.0
        assert icharts.density_reach([np.nan], [1.0]) == 3.0

    def test_bivariate_keeps_the_callers_reach(self):
        """`cut=` from the caller is passed on as it is."""
        import holoviews as hv

        element = icharts.bivariate([0.0, 1.0, 2.0], [0.0, 1.0, 0.0], cut=1.0)
        assert hv.Store.lookup_options("bokeh", element, "plot").kwargs["cut"] == 1.0

    def test_area(self):
        import holoviews as hv

        assert isinstance(icharts.area([0, 1, 2], [0, 1, 4]), hv.Area)

    def test_spread(self):
        import holoviews as hv

        assert isinstance(
            icharts.spread([0, 1, 2], [0, 1, 4], [0.1, 0.1, 0.2]), hv.Spread
        )

    def test_errorbars(self):
        import holoviews as hv

        assert isinstance(
            icharts.errorbars([0, 1, 2], [0, 1, 4], [0.1, 0.1, 0.2]), hv.ErrorBars
        )

    def test_spikes(self):
        import holoviews as hv

        assert isinstance(icharts.spikes([0.1, 0.5, 0.9]), hv.Spikes)

    def test_spikes_drops_nonfinite(self):
        """A raw array with NaN/inf yields only the finite positions, as the docstring promises."""
        sp = icharts.spikes([0.1, np.nan, 0.9, np.inf, 0.5])
        vals = sp.dimension_values(0)
        assert np.isfinite(vals).all()
        assert len(vals) == 3

    @pytest.fixture
    def frame(self):
        pd = pytest.importorskip("pandas")
        rng = np.random.default_rng(0)
        return pd.DataFrame(
            {
                "a": rng.normal(size=30),
                "b": rng.normal(size=30),
                "c": rng.normal(size=30),
                "cls": ["x"] * 15 + ["y"] * 15,
            }
        )

    def test_scatter_matrix(self, frame):
        import holoviews as hv

        assert isinstance(icharts.scatter_matrix(frame[["a", "b", "c"]]), hv.GridMatrix)
        assert isinstance(icharts.scatter_matrix(frame, c="cls"), hv.GridMatrix)

    def test_drop_geometry_keeps_plain_dataframe_geometry_column(self):
        """A plain DataFrame column literally named 'geometry' is kept; only a GeoDataFrame's active geom goes."""
        pd = pytest.importorskip("pandas")
        from digitalearth.interactive.charts.charts import _drop_geometry

        df = pd.DataFrame({"a": [1, 2], "geometry": [10, 20]})
        assert list(_drop_geometry(df).columns) == ["a", "geometry"]

    def test_scatter_matrix_drops_geometry(self, gdf):
        """A GeoDataFrame carrying its active geometry column still plots — geometry is dropped first."""
        import holoviews as hv

        with_geometry = gdf[["a_val", "b_val", "geometry"]]
        assert (
            with_geometry.geometry.name == "geometry"
        )  # the drop branch has work to do
        assert isinstance(icharts.scatter_matrix(with_geometry), hv.GridMatrix)

    def test_parallel_coordinates(self, frame):
        import holoviews as hv

        assert isinstance(icharts.parallel_coordinates(frame, "cls"), hv.Overlay)

    def test_andrews_curves(self, frame):
        import holoviews as hv

        assert isinstance(icharts.andrews_curves(frame, "cls"), hv.Overlay)

    def test_lag_plot(self, frame):
        import holoviews as hv

        assert isinstance(icharts.lag_plot(frame["a"], lag=1), hv.Scatter)

    def test_sankey(self):
        import holoviews as hv

        assert isinstance(
            icharts.sankey([("A", "X", 5), ("B", "X", 3), ("A", "Y", 2)]), hv.Sankey
        )

    def test_chord(self):
        import holoviews as hv

        assert isinstance(
            icharts.chord([("A", "B", 5), ("B", "C", 3), ("A", "C", 2)]), hv.Chord
        )

    def test_step(self):
        import holoviews as hv

        assert isinstance(icharts.step([0, 1, 2, 3], [0, 1, 0, 2]), hv.Curve)

    def test_step_rejects_invalid_where(self):
        """An invalid ``where`` is rejected at the call, not silently deferred to a broken render."""
        with pytest.raises(ValueError, match="where"):
            icharts.step([0, 1], [0, 1], where="nonsense")

    def test_decimate(self):
        import holoviews as hv

        pts = hv.Points([(float(i), float(i)) for i in range(5000)])
        assert isinstance(icharts.decimate(pts, max_samples=1000), hv.DynamicMap)

    def test_adjoined_histogram(self):
        import holoviews as hv

        adj = icharts.adjoined_histogram(icharts.scatter([1, 2, 3], [4, 5, 6]))
        assert isinstance(adj, hv.AdjointLayout)

    def test_categorical_aggregate2d(self):
        import holoviews as hv

        pd = pytest.importorskip("pandas")
        df = pd.DataFrame(
            {
                "x": ["a", "b", "a", "b"],
                "y": ["p", "p", "q", "q"],
                "z": [1.0, 2.0, 3.0, 4.0],
            }
        )
        out = icharts.categorical_aggregate2d(hv.HeatMap(df, ["x", "y"], "z"))
        assert isinstance(out, hv.Dataset)

    def test_waterfall(self):
        import holoviews as hv

        assert isinstance(
            icharts.waterfall(["a", "b", "c"], [10.0, -3.0, 5.0]), hv.Waterfall
        )

    def test_donut(self):
        import holoviews as hv

        assert isinstance(icharts.donut(["a", "b", "c"], [3.0, 5.0, 2.0]), hv.Donut)

    def test_rolling_returns_a_smoothed_curve(self):
        """rolling() smooths a curve to a shorter/equal Curve via the timeseries op (#707 DG-4)."""
        import holoviews as hv

        curve = icharts.line(list(range(20)), list(range(20)))
        out = icharts.rolling(curve, window=5)
        assert isinstance(out, hv.Curve)
        assert len(out) <= len(curve)

    def test_resample_bins_a_time_curve(self):
        """resample(rule="W") bins a daily curve into fewer weekly samples (#707 DG-4)."""
        import holoviews as hv

        pd = pytest.importorskip("pandas")
        idx = pd.date_range("2020-01-01", periods=30, freq="D")
        out = icharts.resample(hv.Curve((idx, np.arange(30.0))), rule="W")
        assert isinstance(out, hv.Curve)
        assert len(out) < 30

    def test_rolling_outlier_std_flags_a_spike(self):
        """rolling_outlier_std returns a Scatter of the points beyond sigma std devs (#707 DG-4)."""
        import holoviews as hv

        y = np.zeros(60)
        y[30] = (
            5.0  # against a flat baseline this sits >2 rolling std devs from its window mean
        )
        out = icharts.rolling_outlier_std(
            hv.Curve((np.arange(60.0), y)), window=10, sigma=2.0
        )
        assert isinstance(out, hv.Scatter)
        assert len(out) >= 1

    def test_heatmap_aggregates_duplicate_cells(self):
        """heatmap() collapses duplicate (x, y) rows to one aggregated cell value (#707 DG-7)."""
        import holoviews as hv

        pd = pytest.importorskip("pandas")
        df = pd.DataFrame(
            {"x": ["a", "a", "b"], "y": ["p", "p", "q"], "v": [1.0, 3.0, 5.0]}
        )
        hm = icharts.heatmap(df, "x", "y", "v", agg="mean")
        assert isinstance(hm, hv.HeatMap)
        frame = hm.dframe().set_index(["x", "y"])["v"]
        assert frame[("a", "p")] == 2.0
        assert frame[("b", "q")] == 5.0

    def test_heatmap_feeds_categorical_aggregate2d(self):
        """A heatmap() is the hv.HeatMap categorical_aggregate2d consumes (#707 DG-7)."""
        import holoviews as hv

        pd = pytest.importorskip("pandas")
        df = pd.DataFrame({"x": ["a", "b"], "y": ["p", "q"], "v": [1.0, 2.0]})
        out = icharts.categorical_aggregate2d(icharts.heatmap(df, "x", "y", "v"))
        assert isinstance(out, hv.Dataset)

    def test_heatmap_rejects_unknown_agg(self):
        pd = pytest.importorskip("pandas")
        df = pd.DataFrame({"x": ["a"], "y": ["p"], "v": [1.0]})
        with pytest.raises(ValueError, match="agg must be one of"):
            icharts.heatmap(df, "x", "y", "v", agg="median")

    def test_heatmap_rejects_missing_column(self):
        pd = pytest.importorskip("pandas")
        df = pd.DataFrame({"x": ["a"], "y": ["p"], "v": [1.0]})
        with pytest.raises(KeyError, match="not found"):
            icharts.heatmap(df, "x", "y", "flow")

    def test_slope(self):
        import holoviews as hv

        assert isinstance(icharts.slope(2.0, 1.0), hv.Slope)

    def test_ohlc(self):
        import holoviews as hv

        pd = pytest.importorskip("pandas")
        df = pd.DataFrame(
            {
                "open": [1.0, 2.0],
                "high": [2.0, 3.0],
                "low": [0.5, 1.5],
                "close": [1.5, 2.5],
            },
            index=pd.date_range("2020", periods=2),
        )
        assert isinstance(icharts.ohlc(df), hv.Overlay)

    def test_dendrogram(self):
        import holoviews as hv

        pd = pytest.importorskip("pandas")
        data = pd.DataFrame(
            np.random.default_rng(0).normal(size=(6, 3)), columns=["a", "b", "c"]
        )
        data["lbl"] = list("pqrstu")
        heatmap = hv.HeatMap(data.melt(id_vars="lbl"), ["variable", "lbl"], "value")
        out = icharts.dendrogram(heatmap, adjoint_dims=["lbl"], main_dim="value")
        assert isinstance(out, hv.AdjointLayout)
