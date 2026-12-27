"""Interactive (HoloViz / Bokeh) charts — the counterpart of :mod:`digitalearth.static.charts.charts` (DC.6).

``digitalearth.static.charts.charts`` renders static matplotlib charts via cleopatra; these return **HoloViews
elements** (``hv.Histogram`` / ``hv.Scatter`` / ``hv.Bars`` / ``hv.Curve``) for pan/zoom/hover charts in the interactive
tier — surfacing DC.1 (histogram), DC.3 (scatter) and DC.4 (aggregate bar/line) on the HoloViz stack. The
field-extraction and aggregation logic is shared with the static tier and lives in
:mod:`digitalearth.base.chartdata` (one source of truth, engine-neutral so neither backend owns it); only the
rendering engine differs.

Beyond those, the module exposes the chart families the interactive deps make available (#657, GRP-1):

- **statistical / distribution** — ``box``, ``violin``, ``distribution``, ``bivariate``, ``area``, ``spread``,
  ``errorbars``, ``spikes``;
- **multivariate** (``hvplot``-backed) — ``scatter_matrix``, ``parallel_coordinates``, ``andrews_curves``,
  ``lag_plot``;
- **relational / flow** — ``sankey``, ``chord``;
- **chart operations** — ``step``, ``decimate``, ``adjoined_histogram``, ``categorical_aggregate2d``,
  ``rolling``, ``resample``, ``rolling_outlier_std`` (all but ``step`` transform an element another builder
  returned, e.g. ``decimate(scatter(x, y))`` or ``rolling(line(t, y))``);
- **other** — ``waterfall``, ``slope``, ``ohlc``, ``dendrogram``, ``donut``, ``heatmap`` (the categorical-grid
  ``hv.HeatMap`` that ``categorical_aggregate2d`` / ``dendrogram`` consume — distinct from the spatial
  ``heatmap`` *map kind*).

Every builder returns a HoloViews object and forwards ``**opts``, but where ``**opts`` land differs by group:

- **element builders** (the original four plus ``box``/``violin``/``distribution``/``bivariate``/``area``/
  ``spread``/``errorbars``/``spikes``/``sankey``/``chord``/``step``/``waterfall``/``slope``/``donut``) apply
  ``**opts`` to the element via ``.opts(...)``, so styling (``color``/``width``/…) passes straight through;
- **hvplot-backed builders** (``scatter_matrix``/``parallel_coordinates``/``andrews_curves``/``lag_plot``/
  ``ohlc``) pass ``**opts`` as keyword arguments to the underlying ``hvplot`` function;
- **operation wrappers** (``decimate``/``adjoined_histogram``/``categorical_aggregate2d``/``dendrogram``/
  ``rolling``/``resample``/``rolling_outlier_std``) pass ``**opts`` as the wrapped operation's parameters, not
  element styling.

holoviews is imported lazily (the optional ``interactive`` extra): importing this module needs no engine; only
calling a chart builder does, and a missing extra raises an actionable :class:`ImportError`. The ``hvplot``-backed
builders register the ``.hvplot`` accessor the same way, via ``_require_hvplot``.
"""

from collections.abc import Mapping
from typing import Any

import numpy as np

from digitalearth.base.chartdata import (
    column_or_array,
    field_values,
    grouped_series,
)

__all__ = [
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
    "donut",
    "rolling",
    "resample",
    "rolling_outlier_std",
    "heatmap",
    "mesh_quality",
]

_INSTALL_HINT = (
    "the interactive charts need the HoloViz stack (holoviews). "
    "Install it with `pip install 'digitalearth[interactive]'` (or, in this repo, `pixi install -e interactive`)."
)


def _require_holoviews():
    """Import and return ``holoviews`` (Bokeh backend registered), raising an actionable error when absent."""
    try:
        import holoviews as hv
    except ImportError as err:
        raise ImportError(_INSTALL_HINT) from err
    if "bokeh" not in hv.Store.renderers:
        hv.renderer("bokeh")
    return hv


def _require_hvplot():
    """Import and return ``hvplot`` (pandas accessor registered), raising an actionable error when absent."""
    _require_holoviews()
    try:
        import hvplot
        import hvplot.pandas  # noqa: F401  (registers the ``.hvplot`` accessor)
    except ImportError as err:
        raise ImportError(_INSTALL_HINT) from err
    return hvplot


def _drop_geometry(data: Any) -> Any:
    """Return ``data`` without its active geometry column, so a (Geo)DataFrame plots only its data columns.

    A plain ``DataFrame`` is returned unchanged — including one with a data column literally named
    ``"geometry"``, which must NOT be dropped. Only a ``GeoDataFrame``'s *active* geometry column is removed,
    identified by its ``_geometry_column_name`` (a plain ``DataFrame`` has no such attribute, so attribute
    access on a same-named column cannot trigger a false drop). Uses the (Geo)DataFrame API only — no
    geopandas/shapely import — honouring the rule that geopandas is a return type here, not a GIS engine.
    """
    name = getattr(data, "_geometry_column_name", None)
    if name is not None and name in getattr(data, "columns", []):
        return data.drop(columns=[name])
    return data


def histogram(
    data: Any, *, column: str | None = None, bins: int = 15, **opts: Any
) -> Any:
    """Interactive histogram of a field (``hv.Histogram``) — the HoloViz DC.1 (DC.6).

    Args:
        data: A 1-D array, a pyramids ``Dataset`` (first band, nodata dropped), or a (Geo)DataFrame with
            ``column``.
        column: Attribute column to histogram when ``data`` is a (Geo)DataFrame.
        bins: Number of histogram bins.
        **opts: HoloViews options applied to the element (e.g. ``color``, ``width``, ``height``, ``alpha``).

    Returns:
        An ``hv.Histogram`` of the binned counts.

    Raises:
        ImportError: when the ``interactive`` extra is not installed.
    """
    hv = _require_holoviews()
    # field_values drops non-finite (NaN/inf) values on every path (column, Dataset band or plain array),
    # so a raw array with NaN yields a clean histogram instead of an opaque numpy range error.
    values = field_values(data, column)
    element = hv.Histogram(np.histogram(values, bins=bins))
    return element.opts(**opts) if opts else element


def scatter(x: Any, y: Any, *, data: Any = None, **opts: Any) -> Any:
    """Interactive field-vs-field scatter (``hv.Scatter``) — the HoloViz DC.3 (DC.6).

    Args:
        x: x values, or a column name of ``data``.
        y: y values (same length as ``x``), or a column name of ``data``.
        data: Optional (Geo)DataFrame; when given, ``x``/``y`` may name its columns.
        **opts: HoloViews options applied to the element (e.g. ``size``, ``color``, ``tools``).

    Returns:
        An ``hv.Scatter`` of ``y`` against ``x``.

    Raises:
        ImportError: when the ``interactive`` extra is not installed.
    """
    hv = _require_holoviews()
    xs = column_or_array(data, x)
    ys = column_or_array(data, y)
    element = hv.Scatter((xs, ys))
    return element.opts(**opts) if opts else element


def bar(x: Any, heights: Any, **opts: Any) -> Any:
    """Interactive bar chart of a single series (``hv.Bars``).

    Args:
        x: 1-D bar positions / categories.
        heights: Bar heights, the same length as ``x``.
        **opts: HoloViews options applied to the element.

    Returns:
        An ``hv.Bars`` element.

    Raises:
        ImportError: when the ``interactive`` extra is not installed.
    """
    hv = _require_holoviews()
    element = hv.Bars((list(x), np.asarray(heights)))
    return element.opts(**opts) if opts else element


def line(x: Any, y: Any, **opts: Any) -> Any:
    """Interactive x–y line series (``hv.Curve``).

    Args:
        x: 1-D x coordinates.
        y: 1-D y values, the same length as ``x``.
        **opts: HoloViews options applied to the element.

    Returns:
        An ``hv.Curve`` element.

    Raises:
        ImportError: when the ``interactive`` extra is not installed.
    """
    hv = _require_holoviews()
    element = hv.Curve((np.asarray(x), np.asarray(y)))
    return element.opts(**opts) if opts else element


def bar_by(
    data: Any, by: str, column: str | None = None, *, agg: str = "sum", **opts: Any
) -> Any:
    """Interactive bar chart of an aggregate per category (``hv.Bars``) — the HoloViz DC.4 (DC.6).

    Args:
        data: A (Geo)DataFrame.
        by: Category column to group on.
        column: Value column to aggregate; ``None`` counts rows per category.
        agg: Aggregation name (``"sum"``/``"mean"``/``"count"``/…).
        **opts: HoloViews options applied to the element.

    Returns:
        An ``hv.Bars`` of the aggregate per category.

    Raises:
        ImportError: when the ``interactive`` extra is not installed.
    """
    hv = _require_holoviews()
    keys, values = grouped_series(data, by, column, agg)
    element = hv.Bars(([str(k) for k in keys], values))
    return element.opts(**opts) if opts else element


def line_by(
    data: Any, by: str, column: str | None = None, *, agg: str = "sum", **opts: Any
) -> Any:
    """Interactive line of an aggregate per ordered/time key (``hv.Curve``) — the HoloViz DC.4 (DC.6).

    Args:
        data: A (Geo)DataFrame.
        by: Ordered/time column to group on (kept in ascending key order).
        column: Value column to aggregate; ``None`` counts rows per key.
        agg: Aggregation name (``"sum"``/``"mean"``/``"count"``/…).
        **opts: HoloViews options applied to the element.

    Returns:
        An ``hv.Curve`` of the aggregate over the sorted keys.

    Raises:
        ImportError: when the ``interactive`` extra is not installed.
    """
    hv = _require_holoviews()
    keys, values = grouped_series(data, by, column, agg)
    element = hv.Curve((keys, values))
    return element.opts(**opts) if opts else element


def box(
    data: Any, *, column: str | None = None, by: str | None = None, **opts: Any
) -> Any:
    """Interactive box-and-whisker of a field's distribution (``hv.BoxWhisker``) — #644 IBT-1.

    Args:
        data: A 1-D array, a pyramids ``Dataset`` (first band, nodata dropped), or a (Geo)DataFrame with
            ``column``.
        column: Value column when ``data`` is a (Geo)DataFrame.
        by: Category column to split the distribution on; ``None`` draws one box over all values.
        **opts: HoloViews options applied to the element.

    Returns:
        An ``hv.BoxWhisker`` — one box when ``by`` is ``None``, one per category otherwise.

    Raises:
        ImportError: when the ``interactive`` extra is not installed.
    """
    hv = _require_holoviews()
    if by is None:
        element = hv.BoxWhisker(field_values(data, column))
    else:
        element = hv.BoxWhisker(
            (list(data[by]), column_or_array(data, column)),
            by,
            column or "value",
        )
    return element.opts(**opts) if opts else element


def violin(
    data: Any, *, column: str | None = None, by: str | None = None, **opts: Any
) -> Any:
    """Interactive violin (box + kernel density) of a field (``hv.Violin``) — #644 IBT-1.

    Args:
        data: A 1-D array, a pyramids ``Dataset`` (first band, nodata dropped), or a (Geo)DataFrame with
            ``column``.
        column: Value column when ``data`` is a (Geo)DataFrame.
        by: Category column to split on; ``None`` draws one violin over all values.
        **opts: HoloViews options applied to the element.

    Returns:
        An ``hv.Violin`` — one violin when ``by`` is ``None``, one per category otherwise.

    Raises:
        ImportError: when the ``interactive`` extra is not installed.
    """
    hv = _require_holoviews()
    if by is None:
        element = hv.Violin(field_values(data, column))
    else:
        element = hv.Violin(
            (list(data[by]), column_or_array(data, column)),
            by,
            column or "value",
        )
    return element.opts(**opts) if opts else element


def distribution(data: Any, *, column: str | None = None, **opts: Any) -> Any:
    """Interactive 1-D kernel-density curve of a field (``hv.Distribution``) — #644 IBT-1.

    Distinct from the 2-D spatial ``kde`` map layer: this is the univariate density companion to
    :func:`histogram`. Non-finite values are dropped (via :func:`~digitalearth.base.chartdata.field_values`).

    Args:
        data: A 1-D array, a pyramids ``Dataset`` (first band, nodata dropped), or a (Geo)DataFrame with
            ``column``.
        column: Value column when ``data`` is a (Geo)DataFrame.
        **opts: HoloViews options applied to the element.

    Returns:
        An ``hv.Distribution`` of the field's density.

    Raises:
        ImportError: when the ``interactive`` extra is not installed.
    """
    hv = _require_holoviews()
    element = hv.Distribution(field_values(data, column))
    return element.opts(**opts) if opts else element


def density_reach(x: Any, y: Any, bandwidths: float = 3.0) -> float:
    """Return the `cut` that computes a density close around its points.

    The engine lays its grid out to `cut` bandwidths past the points, and measures the bandwidth from both columns
    put together. Two columns with values far from each other, such as the east and north of a map, then look like
    one wide spread, and only a few cells of the grid fall on the points.

    Args:
        x: The first column.
        y: The second, of the same length.
        bandwidths: How many bandwidths of the wider column to reach.

    Returns:
        The `cut`, never more than `bandwidths`.

    Examples:
        - Two columns around the same values need no correction:
            ```python
            >>> from digitalearth.interactive.charts.charts import density_reach
            >>> density_reach([0.0, 1.0, 2.0], [0.0, 1.0, 2.0])
            3.0

            ```
        - Two columns a thousand apart do:
            ```python
            >>> from digitalearth.interactive.charts.charts import density_reach
            >>> round(density_reach([0.0, 1.0, 2.0], [1000.0, 1001.0, 1002.0]), 4)
            0.0049

            ```
    """
    points = np.column_stack([np.asarray(x, "float64"), np.asarray(y, "float64")])
    points = points[np.isfinite(points).all(axis=1)]
    together = float(points.std()) if len(points) else 0.0
    if together == 0.0:
        return bandwidths
    return bandwidths * min(1.0, float(points.std(axis=0).max()) / together)


def bivariate(x: Any, y: Any, *, data: Any = None, **opts: Any) -> Any:
    """Interactive 2-D kernel-density contours of two fields (``hv.Bivariate``) — #644 IBT-1.

    Args:
        x: x values, or a column name of ``data``.
        y: y values (same length as ``x``), or a column name of ``data``.
        data: Optional (Geo)DataFrame; when given, ``x``/``y`` may name its columns.
        **opts: HoloViews options applied to the element. Without a `cut`, the grid the density is computed on is
            fitted to the points by :func:`density_reach`.

    Returns:
        An ``hv.Bivariate`` density of ``y`` against ``x``.

    Raises:
        ImportError: when the ``interactive`` extra is not installed.
    """
    hv = _require_holoviews()
    x, y = column_or_array(data, x), column_or_array(data, y)
    return hv.Bivariate((x, y)).opts(**{"cut": density_reach(x, y), **opts})


def area(x: Any, y: Any, **opts: Any) -> Any:
    """Interactive filled area under an x–y series (``hv.Area``) — #644 IBT-1.

    Args:
        x: 1-D x coordinates.
        y: 1-D y values, the same length as ``x``.
        **opts: HoloViews options applied to the element.

    Returns:
        An ``hv.Area`` element.

    Raises:
        ImportError: when the ``interactive`` extra is not installed.
    """
    hv = _require_holoviews()
    element = hv.Area((np.asarray(x), np.asarray(y)))
    return element.opts(**opts) if opts else element


def spread(x: Any, y: Any, yerr: Any, **opts: Any) -> Any:
    """Interactive shaded ±band around an x–y line (``hv.Spread``) — an uncertainty envelope (#644 IBT-1).

    Args:
        x: 1-D x coordinates.
        y: 1-D central values, the same length as ``x``.
        yerr: 1-D half-band widths, the same length as ``x``.
        **opts: HoloViews options applied to the element.

    Returns:
        An ``hv.Spread`` element.

    Raises:
        ImportError: when the ``interactive`` extra is not installed.
    """
    hv = _require_holoviews()
    element = hv.Spread((np.asarray(x), np.asarray(y), np.asarray(yerr)))
    return element.opts(**opts) if opts else element


def errorbars(x: Any, y: Any, yerr: Any, **opts: Any) -> Any:
    """Interactive error-bar whiskers on an x–y series (``hv.ErrorBars``) — #644 IBT-1.

    Args:
        x: 1-D x coordinates.
        y: 1-D central values, the same length as ``x``.
        yerr: 1-D half-whisker lengths, the same length as ``x``.
        **opts: HoloViews options applied to the element.

    Returns:
        An ``hv.ErrorBars`` element.

    Raises:
        ImportError: when the ``interactive`` extra is not installed.
    """
    hv = _require_holoviews()
    element = hv.ErrorBars((np.asarray(x), np.asarray(y), np.asarray(yerr)))
    return element.opts(**opts) if opts else element


def spikes(positions: Any, **opts: Any) -> Any:
    """Interactive 1-D event marks / rug (``hv.Spikes``) — sample positions or breakpoints (#644 IBT-1).

    Args:
        positions: 1-D positions along the axis; non-finite values are dropped.
        **opts: HoloViews options applied to the element.

    Returns:
        An ``hv.Spikes`` element.

    Raises:
        ImportError: when the ``interactive`` extra is not installed.
    """
    hv = _require_holoviews()
    element = hv.Spikes(field_values(positions))
    return element.opts(**opts) if opts else element


def scatter_matrix(data: Any, *, c: str | None = None, **opts: Any) -> Any:
    """Interactive scatter-plot matrix / SPLOM of a table's columns (``hv.GridMatrix``) — #644 IBT-2.

    Pairwise scatters off-diagonal and per-column histograms on the diagonal. A (Geo)DataFrame's geometry
    column is dropped so only the data columns are plotted; styling kwargs pass straight to ``hvplot``.

    Args:
        data: A (Geo)DataFrame (or any table hvplot accepts) of the columns to cross-plot.
        c: Optional column to colour points by.
        **opts: ``hvplot.scatter_matrix`` options (e.g. ``chart``, ``diagonal``, ``alpha``).

    Returns:
        An ``hv.GridMatrix`` of pairwise scatters.

    Raises:
        ImportError: when the ``interactive`` extra is not installed.
    """
    hvplot = _require_hvplot()
    return hvplot.scatter_matrix(_drop_geometry(data), c=c, **opts)


def parallel_coordinates(
    data: Any, class_column: str, *, cols: Any = None, **opts: Any
) -> Any:
    """Interactive parallel-coordinates plot of a table by class (``hv.Overlay``) — #644 IBT-2.

    Args:
        data: A (Geo)DataFrame (or any table hvplot accepts); its geometry column is dropped.
        class_column: Column whose values colour and label each polyline.
        cols: Optional subset/order of value columns to draw as axes; ``None`` uses all numeric columns.
        **opts: ``hvplot.parallel_coordinates`` options (e.g. ``alpha``, ``width``, ``cmap``).

    Returns:
        An ``hv.Overlay`` of one polyline per row, coloured by ``class_column``.

    Raises:
        ImportError: when the ``interactive`` extra is not installed.
    """
    hvplot = _require_hvplot()
    return hvplot.parallel_coordinates(
        _drop_geometry(data), class_column, cols=cols, **opts
    )


def andrews_curves(
    data: Any, class_column: str, *, samples: int = 200, **opts: Any
) -> Any:
    """Interactive Andrews curves of a table by class (``hv.Overlay``) — #644 IBT-2.

    Each row becomes a Fourier-series curve, so rows of the same class trace similar shapes.

    Args:
        data: A (Geo)DataFrame (or any table hvplot accepts); its geometry column is dropped.
        class_column: Column whose values colour and label each curve.
        samples: Number of points sampled along each curve.
        **opts: ``hvplot.andrews_curves`` options (e.g. ``alpha``, ``width``, ``cmap``).

    Returns:
        An ``hv.Overlay`` of one curve per row, coloured by ``class_column``.

    Raises:
        ImportError: when the ``interactive`` extra is not installed.
    """
    hvplot = _require_hvplot()
    return hvplot.andrews_curves(
        _drop_geometry(data), class_column, samples=samples, **opts
    )


def lag_plot(data: Any, *, lag: int = 1, **opts: Any) -> Any:
    """Interactive lag plot of a 1-D series against its own lag (``hv.Scatter``) — #644 IBT-2.

    Reveals autocorrelation/structure: a diagonal cloud means the series tracks itself ``lag`` steps back.

    Args:
        data: A 1-D series (a (Geo)DataFrame column or any sequence hvplot accepts).
        lag: Number of steps to shift the series against itself.
        **opts: ``hvplot.lag_plot`` options (e.g. ``size``, ``alpha``, ``width``).

    Returns:
        An ``hv.Scatter`` of ``y(t)`` against ``y(t - lag)``.

    Raises:
        ImportError: when the ``interactive`` extra is not installed.
    """
    hvplot = _require_hvplot()
    return hvplot.lag_plot(data, lag=lag, **opts)


def sankey(edges: Any, **opts: Any) -> Any:
    """Interactive Sankey flow diagram of weighted source -> target edges (``hv.Sankey``) — #644 IBT-10.

    Args:
        edges: The flow edges — a sequence of ``(source, target, value)`` tuples, or a DataFrame whose first
            three columns are source, target and value.
        **opts: HoloViews options applied to the element (e.g. ``label_position``, ``edge_color``, ``cmap``).

    Returns:
        An ``hv.Sankey`` of the weighted flows.

    Raises:
        ImportError: when the ``interactive`` extra is not installed.
    """
    hv = _require_holoviews()
    element = hv.Sankey(edges)
    return element.opts(**opts) if opts else element


def chord(edges: Any, **opts: Any) -> Any:
    """Interactive chord diagram of weighted relationships between nodes (``hv.Chord``) — #644 IBT-10.

    Args:
        edges: The relationships — a sequence of ``(source, target, value)`` tuples, or a DataFrame whose first
            three columns are source, target and value.
        **opts: HoloViews options applied to the element (e.g. ``node_color``, ``edge_color``, ``cmap``).

    Returns:
        An ``hv.Chord`` of the weighted relationships.

    Raises:
        ImportError: when the ``interactive`` extra is not installed.
    """
    hv = _require_holoviews()
    element = hv.Chord(edges)
    return element.opts(**opts) if opts else element


def step(x: Any, y: Any, *, where: str = "mid", **opts: Any) -> Any:
    """Interactive step line — a piecewise-constant x–y series (``hv.Curve``) — #644 IBT-23.

    Args:
        x: 1-D x coordinates.
        y: 1-D y values, the same length as ``x``.
        where: Where the step occurs relative to each point — ``"pre"``, ``"mid"`` or ``"post"``.
        **opts: Further HoloViews options applied to the element.

    Returns:
        An ``hv.Curve`` drawn with ``steps-<where>`` interpolation.

    Raises:
        ValueError: when ``where`` is not ``"pre"``, ``"mid"`` or ``"post"``.
        ImportError: when the ``interactive`` extra is not installed.
    """
    if where not in ("pre", "mid", "post"):
        raise ValueError(f"where must be one of 'pre', 'mid', 'post', not {where!r}")
    hv = _require_holoviews()
    element = hv.Curve((np.asarray(x), np.asarray(y)))
    return element.opts(interpolation=f"steps-{where}", **opts)


def decimate(element: Any, *, max_samples: int = 5000, **opts: Any) -> Any:
    """Decimate a dense point element for responsive pan/zoom (``hv.DynamicMap``) — #644 IBT-23.

    Wraps a scatter/points element in HoloViews' ``decimate`` operation, which re-samples down to at most
    ``max_samples`` points inside the current viewport on every zoom — so a million-point overlay stays
    interactive. Compose it over another chart, e.g. ``decimate(scatter(x, y))``.

    Args:
        element: A HoloViews point-like element (e.g. from :func:`scatter`, or ``hv.Points``).
        max_samples: Maximum number of points drawn within the viewport.
        **opts: HoloViews options applied to the decimated element.

    Returns:
        An ``hv.DynamicMap`` that re-decimates ``element`` per viewport.

    Raises:
        ImportError: when the ``interactive`` extra is not installed.
    """
    _require_holoviews()
    from holoviews.operation import decimate as _decimate

    result = _decimate(element, max_samples=max_samples)
    return result.opts(**opts) if opts else result


def adjoined_histogram(element: Any, **opts: Any) -> Any:
    """Adjoin marginal histogram(s) to a chart's axes (``hv.AdjointLayout``) — #644 IBT-23.

    Attaches a distribution of the element's values alongside the main plot (the ``element.hist()`` product),
    e.g. ``adjoined_histogram(scatter(x, y))``.

    Args:
        element: A HoloViews element to adjoin a histogram to (e.g. from :func:`scatter`).
        **opts: Options forwarded to ``element.hist`` (e.g. ``num_bins``, ``dimension``).

    Returns:
        An ``hv.AdjointLayout`` of the element with its marginal histogram.

    Raises:
        ImportError: when the ``interactive`` extra is not installed.
    """
    _require_holoviews()
    return element.hist(**opts)


def categorical_aggregate2d(element: Any, **opts: Any) -> Any:
    """Aggregate a 2-D categorical element onto a dense grid, filling gaps (``hv.Dataset``) — #644 IBT-23.

    Wraps HoloViews' ``categorical_aggregate2d`` operation: given an element with two categorical key
    dimensions and one value dimension (e.g. ``hv.HeatMap``), it returns the regular grid of aggregated
    values with missing category pairs made explicit — the tidy input a heatmap render expects.

    Args:
        element: A HoloViews element with two categorical kdims and a value vdim (e.g. ``hv.HeatMap``).
        **opts: Options forwarded to the ``categorical_aggregate2d`` operation.

    Returns:
        An ``hv.Dataset`` on the regular categorical grid.

    Raises:
        ImportError: when the ``interactive`` extra is not installed.
    """
    _require_holoviews()
    from holoviews.operation import categorical_aggregate2d as _cat_agg2d

    return _cat_agg2d(element, **opts)


def waterfall(x: Any, heights: Any, **opts: Any) -> Any:
    """Interactive waterfall chart of running cumulative contributions (``hv.Waterfall``) — #644 IBT-24.

    Each bar starts where the previous one ended, so signed contributions sum visually to a total.

    Args:
        x: 1-D bar positions / categories.
        heights: Signed contribution per category, the same length as ``x``.
        **opts: HoloViews options applied to the element.

    Returns:
        An ``hv.Waterfall`` element.

    Raises:
        ImportError: when the ``interactive`` extra is not installed.
    """
    hv = _require_holoviews()
    element = hv.Waterfall((list(x), np.asarray(heights)))
    return element.opts(**opts) if opts else element


def donut(labels: Any, values: Any, **opts: Any) -> Any:
    """Interactive donut (ring) chart of category shares (``hv.Donut``) — #689.

    Each wedge's angle is proportional to its value; the hole in the middle makes it a donut rather than a
    full pie. Use sparingly — a `bar` chart lets a reader compare category magnitudes far more precisely
    than wedge angles do.

    Args:
        labels: 1-D category labels, one per wedge.
        values: The value per category, the same length as ``labels``.
        **opts: HoloViews options applied to the element.

    Returns:
        An ``hv.Donut`` element.

    Raises:
        ImportError: when the ``interactive`` extra is not installed.
    """
    hv = _require_holoviews()
    element = hv.Donut((list(labels), np.asarray(values)))
    return element.opts(**opts) if opts else element


def slope(gradient: float, intercept: float, **opts: Any) -> Any:
    """Interactive infinite reference line from a gradient and intercept (``hv.Slope``) — #644 IBT-24.

    Draws ``y = gradient * x + intercept`` across the whole axis range — a trend/reference line to overlay on
    another chart, e.g. ``scatter(x, y) * slope(m, b)``.

    Args:
        gradient: The line's slope.
        intercept: The line's y-intercept.
        **opts: HoloViews options applied to the element (e.g. ``color``, ``line_dash``).

    Returns:
        An ``hv.Slope`` element.

    Raises:
        ImportError: when the ``interactive`` extra is not installed.
    """
    hv = _require_holoviews()
    element = hv.Slope(gradient, intercept)
    return element.opts(**opts) if opts else element


def ohlc(data: Any, **opts: Any) -> Any:
    """Interactive open-high-low-close candlestick chart (``hv.Overlay``) — #644 IBT-24.

    Args:
        data: A DataFrame with ``open``/``high``/``low``/``close`` columns (typically a datetime index).
        **opts: ``hvplot.ohlc`` options (e.g. ``pos_color``, ``neg_color``, ``bar_width``).

    Returns:
        An ``hv.Overlay`` of the candlestick segments and bars.

    Raises:
        ImportError: when the ``interactive`` extra is not installed.
    """
    _require_hvplot()  # registers the ``.hvplot`` accessor on ``data``
    return data.hvplot.ohlc(**opts)


def dendrogram(element: Any, **opts: Any) -> Any:
    """Adjoin hierarchical-clustering dendrogram(s) to a chart (``hv.AdjointLayout``) — #644 IBT-24.

    Wraps HoloViews' ``dendrogram`` operation: it clusters along the requested dimension(s) of ``element``
    (e.g. an ``hv.HeatMap``) and adjoins the resulting tree to the matching axis. Pass the operation's
    ``adjoint_dims`` and ``main_dim`` through ``**opts``.

    Args:
        element: A HoloViews element to cluster and adjoin a dendrogram to (e.g. ``hv.HeatMap``).
        **opts: Options forwarded to the ``dendrogram`` operation — notably ``adjoint_dims`` and ``main_dim``.

    Returns:
        An ``hv.AdjointLayout`` of ``element`` with its dendrogram adjoined.

    Raises:
        ImportError: when the ``interactive`` extra is not installed.
    """
    _require_holoviews()
    from holoviews.operation import dendrogram as _dendrogram

    return _dendrogram(element, **opts)


def rolling(element: Any, *, window: int = 10, center: bool = True, **opts: Any) -> Any:
    """Smooth a curve with a centred rolling-mean window (``hv.operation.timeseries.rolling``) — #707.

    Transforms an ``hv.Curve`` another builder returned, e.g. ``rolling(line(t, y), window=7)`` — the
    operation-wrapper shape :func:`decimate` uses.

    Args:
        element: A HoloViews curve-like element (e.g. from :func:`line`).
        window: Number of samples in the rolling window (the operation's ``rolling_window``).
        center: Whether the window is centred on each sample rather than trailing.
        **opts: Further ``rolling`` parameters (``min_periods``, ``window_type``, ``function``).

    Returns:
        A smoothed ``hv.Curve``.

    Raises:
        ImportError: when the ``interactive`` extra is not installed.
    """
    _require_holoviews()
    from holoviews.operation.timeseries import rolling as _rolling

    return _rolling(element, rolling_window=window, center=center, **opts)


def resample(element: Any, *, rule: str = "D", **opts: Any) -> Any:
    """Down/up-sample a time-indexed curve to a fixed frequency (``hv.operation.timeseries.resample``) — #707.

    Transforms a datetime-indexed ``hv.Curve`` another builder returned, e.g. ``resample(line(t, y), rule="W")``.

    Args:
        element: A HoloViews curve-like element with a datetime key dimension.
        rule: A pandas offset alias (``"D"``, ``"W"``, ``"ME"``, ``"h"``, …) the samples are binned to.
        **opts: Further ``resample`` parameters (``function``, ``closed``, ``label``).

    Returns:
        The resampled ``hv.Curve``.

    Raises:
        ImportError: when the ``interactive`` extra is not installed.
    """
    _require_holoviews()
    from holoviews.operation.timeseries import resample as _resample

    return _resample(element, rule=rule, **opts)


def rolling_outlier_std(
    element: Any, *, window: int = 10, sigma: float = 2.0, **opts: Any
) -> Any:
    """Flag rolling-window outliers beyond ``sigma`` std devs (``...timeseries.rolling_outlier_std``) — #707.

    Returns the subset of ``element``'s points lying more than ``sigma`` rolling standard deviations from the
    rolling mean — overlay it on the curve, e.g. ``line(t, y) * rolling_outlier_std(line(t, y))``.

    Args:
        element: A HoloViews curve-like element (e.g. from :func:`line`).
        window: Number of samples in the rolling window (the operation's ``rolling_window``).
        sigma: How many rolling standard deviations a point must exceed to be flagged.
        **opts: Further ``rolling_outlier_std`` parameters (``center``, ``min_periods``).

    Returns:
        An ``hv.Scatter`` of the flagged outlier points.

    Raises:
        ImportError: when the ``interactive`` extra is not installed.
    """
    _require_holoviews()
    from holoviews.operation.timeseries import (
        rolling_outlier_std as _rolling_outlier_std,
    )

    return _rolling_outlier_std(element, rolling_window=window, sigma=sigma, **opts)


#: agg-name -> numpy reducer, the same map ``draw_hexbin`` uses (``builders/vector.py``) so a chart and a
#: hexbin layer answer ``"mean"``/``"sum"``/``"count"``/… identically.
_HEATMAP_REDUCERS = {
    "count": np.size,
    "mean": np.mean,
    "sum": np.sum,
    "min": np.min,
    "max": np.max,
    "std": np.std,
}


def heatmap(
    data: Any, x: str, y: str, value: str, *, agg: str = "mean", **opts: Any
) -> Any:
    """Categorical heatmap of a value aggregated over two category columns (``hv.HeatMap``) — #707.

    Builds the regular category-by-category grid that :func:`categorical_aggregate2d` and :func:`dendrogram`
    consume: each ``(x, y)`` cell holds ``C`` reduced by ``agg`` over the rows that share that pair, so
    ``categorical_aggregate2d(heatmap(df, "month", "station", "flow"))`` fills the gaps and
    ``dendrogram(heatmap(...))`` clusters the rows. This is the tabular/categorical heatmap — distinct from the
    spatial density ``heatmap`` *map layer*, which lives on the map, not in this module.

    Args:
        data: A (Geo)DataFrame carrying the three columns.
        x: Column of the first (horizontal) category.
        y: Column of the second (vertical) category.
        value: Value column reduced per ``(x, y)`` cell.
        agg: Reduction over the rows in each cell — one of ``"mean"`` (default), ``"sum"``, ``"count"``,
            ``"min"``, ``"max"``, ``"std"``.
        **opts: HoloViews options applied to the element (e.g. ``cmap``, ``colorbar``, ``tools``).

    Returns:
        An ``hv.HeatMap`` with kdims ``[x, y]`` and vdim ``value``, one aggregated value per cell.

    Raises:
        ValueError: when ``agg`` is not one of the recognised reductions.
        KeyError: when ``x``, ``y`` or ``value`` is not a column of ``data``.
        ImportError: when the ``interactive`` extra is not installed.
    """
    hv = _require_holoviews()
    if agg not in _HEATMAP_REDUCERS:
        raise ValueError(f"agg must be one of {sorted(_HEATMAP_REDUCERS)}, not {agg!r}")
    missing = [
        column for column in (x, y, value) if column not in getattr(data, "columns", [])
    ]
    if missing:
        raise KeyError(f"column(s) {missing} not found in the data columns")
    grid = hv.Dataset(data, kdims=[x, y], vdims=[value]).aggregate(
        [x, y], function=_HEATMAP_REDUCERS[agg]
    )
    element = hv.HeatMap(grid)
    return element.opts(**opts) if opts else element


#: What :func:`mesh_quality` can measure, with the label its axis takes.
MESH_METRICS: Mapping[str, str] = {
    "area": "face area (squared CRS units)",
    "aspect_ratio": "aspect ratio (1 is equilateral)",
}


def mesh_quality(
    mesh: Any, *, metric: str = "area", bins: int = 15, **opts: Any
) -> Any:
    """Interactive histogram of how the size or the shape of a mesh's faces spreads.

    The measurements are pyramids'. To see *where* the bad faces are, colour the mesh by the same numbers with
    `InteractiveMap.trimesh(mesh, values=..., location="face")`.

    Args:
        mesh: A pyramids `MeshDataset` or `Mesh2d`.
        metric: `"area"`, in the squared units of the mesh's own CRS, so reproject a lon/lat mesh first for
            square metres; or `"aspect_ratio"`, which is 1 for an equilateral triangle and grows as a triangle
            gets thinner. Faces of no area have an infinite ratio and are left out.
        bins: Number of histogram bins.
        **opts: HoloViews options applied to the element (e.g. `color`, `width`, `height`).

    Returns:
        An `hv.Histogram` of the binned counts.

    Raises:
        ImportError: when the `interactive` extra is not installed.
        ValueError: when `metric` is unknown, or `"aspect_ratio"` is asked of a mesh that has a face with more
            than three nodes, which pyramids does not score.

    Examples:
        - Two right triangles of half a square unit each:
            ```python
            >>> import numpy as np                                            # doctest: +SKIP
            >>> from pyramids.netcdf.ugrid import MeshDataset                 # doctest: +SKIP
            >>> from digitalearth.interactive.charts.charts import mesh_quality      # doctest: +SKIP
            >>> mesh = MeshDataset.from_arrays(                               # doctest: +SKIP
            ...     node_x=np.array([0.0, 1.0, 1.0, 0.0]),
            ...     node_y=np.array([0.0, 0.0, 1.0, 1.0]),
            ...     face_node_connectivity=np.array([[0, 1, 2], [0, 2, 3]]),
            ... )
            >>> int(mesh_quality(mesh, bins=1).dimension_values(1).sum())     # doctest: +SKIP
            2

            ```
    """
    if metric not in MESH_METRICS:
        raise ValueError(f"metric={metric!r} is not one of {list(MESH_METRICS)}")
    faces = getattr(mesh, "mesh", mesh)
    values = faces.face_areas if metric == "area" else faces.aspect_ratios()
    element = histogram(values, bins=bins)
    return element.opts(**{"xlabel": MESH_METRICS[metric], "ylabel": "faces", **opts})
