"""charts — non-map x–y charts (line, bar, histogram) wired onto cleopatra glyphs.

These are the earthkit-plots chart primitives that are **not** maps: a line/marker series, a bar chart, and a
histogram. The rendering lives in cleopatra (``LineGlyph``, ``HistogramGlyph``); this module only adapts
numpy arrays (or a pyramids ``Dataset`` band, with nodata dropped) into the inputs those glyphs expect.
Parallel to :mod:`digitalearth.static.charts.series` (the ensemble/statistical series plots).
"""

from collections.abc import Sequence
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from cleopatra.glyphs.primitives.line_glyph import LineGlyph
from cleopatra.glyphs.primitives.scatter_glyph import ScatterGlyph
from cleopatra.glyphs.stats.histogram_glyph import HistogramGlyph
from cleopatra.glyphs.stats.pie_glyph import PieGlyph
from cleopatra.glyphs.stats.violin_glyph import ViolinGlyph
from matplotlib.axes import Axes
from matplotlib.table import Table

from digitalearth.base.arrays import finite
from digitalearth.base.chartdata import (
    as_finite_array,
    column_or_array,
    field_values,
    grouped_series,
)
from digitalearth.static.charts.figures import fig_of as _fig_of

__all__ = [
    "line",
    "bar",
    "bar_by",
    "line_by",
    "histogram",
    "scatter",
    "statistics",
    "pie",
    "band",
    "errorbar",
    "step",
    "stairs",
    "stackplot",
    "violin",
    "twin",
    "table",
    "axis_scale",
]

#: Axis scale names accepted by :func:`axis_scale` (matplotlib's non-linear scales for a data axis).
_AXIS_SCALES = ("linear", "log", "symlog", "logit")


def statistics(
    data: Any,
    *,
    column: str | None = None,
    quantiles: Sequence[float] = (0.25, 0.5, 0.75),
) -> dict:
    """Summarise a field — count/min/max/mean/std plus the requested quantiles (DC.5).

    A thin numpy reduction (not a GIS op): the input is coerced to its finite values and summarised. Accepts a
    GeoDataFrame/DataFrame with ``column``, a pyramids ``Dataset`` (first band, nodata dropped), or a plain
    array. Quantiles are returned under ``q<pct>`` keys (e.g. ``q50`` for the median); the percent is formatted
    with ``:g``, so fractional quantiles stay distinct (``q50`` vs ``q50.5``). Two quantiles that differ only
    below ~1e-6 would format to the same key and raise ``ValueError`` rather than silently overwrite.

    Args:
        data: A (Geo)DataFrame (with ``column``), a pyramids ``Dataset``, or an array-like of numbers.
        column: Attribute/column name to summarise when ``data`` is a (Geo)DataFrame.
        quantiles: Quantiles in ``[0, 1]`` to include (default the quartiles ``0.25``/``0.5``/``0.75``).

    Returns:
        dict: ``count`` (int) plus ``min``/``max``/``mean``/``std`` and one ``q<pct>`` entry per quantile,
        all floats.

    Raises:
        ValueError: if there are no finite values to summarise, or if two quantiles collide on one key.
        KeyError: if ``column`` is given but absent from ``data``.

    Examples:
        - Summarise a plain sequence (median is ``q50``):
            ```python
            >>> from digitalearth.static.charts.charts import statistics
            >>> s = statistics([1, 2, 3, 4])
            >>> (s["count"], s["min"], s["max"], s["mean"], s["q50"])
            (4, 1.0, 4.0, 2.5, 2.5)

            ```
        - Summarise a GeoDataFrame column:
            ```python
            >>> import geopandas as gpd
            >>> from shapely.geometry import Point
            >>> from digitalearth.static.charts.charts import statistics
            >>> gdf = gpd.GeoDataFrame(
            ...     {"pop": [10.0, 20.0, 30.0]},
            ...     geometry=[Point(i, i) for i in range(3)],
            ...     crs=4326,
            ... )
            >>> statistics(gdf, column="pop")["mean"]
            20.0

            ```
        - Pick custom quantiles:
            ```python
            >>> from digitalearth.static.charts.charts import statistics
            >>> sorted(statistics(range(101), quantiles=(0.1, 0.9)))
            ['count', 'max', 'mean', 'min', 'q10', 'q90', 'std']

            ```
    """
    arr = field_values(data, column)
    if arr.size == 0:
        raise ValueError("no finite values to summarise")
    summary: dict = {
        "count": int(arr.size),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "mean": float(arr.mean()),
        "std": float(arr.std()),
    }
    for q in quantiles:
        # ``:g`` keeps integer percents clean (0.25 -> "q25") while still distinguishing fractional
        # quantiles (0.5 -> "q50", 0.505 -> "q50.5"), so near-equal quantiles do not collide on one key.
        key = f"q{q * 100:g}"
        if key in summary:
            # Two quantiles that format to the same key (differing only below ~1e-6) would silently
            # overwrite each other — surface it instead.
            raise ValueError(
                f"quantiles collide on key {key!r}; use quantiles that differ by more than ~1e-6"
            )
        summary[key] = float(np.quantile(arr, q))
    return summary


def line(
    x: Any,
    y: Any,
    *,
    ax: Axes | None = None,
    label: Any = None,
    color: Any = None,
    **kwargs,
) -> Axes:
    """Draw an x–y line/marker series (cleopatra ``LineGlyph.line``); returns the Axes.

    Args:
        x: 1-D sequence of x-coordinates.
        y: y-values — 1-D for a single series, or 2-D ``(len(x), n_series)`` for several series sharing ``x``.
        ax: Existing axes to draw on; a new figure/axes is created when ``None``.
        label: Legend label(s) — a string for one series, or a list matching the columns of a 2-D ``y``.
        color: Line colour(s) passed through to the glyph.
        **kwargs: Forwarded to ``LineGlyph.line`` / ``Axes.plot`` (e.g. ``marker``, ``linestyle``, ``alpha``).

    Returns:
        The :class:`matplotlib.axes.Axes` the series was drawn on (one ``Line2D`` per series).

    Examples:
        - A single series adds one line:
            ```python
            >>> import matplotlib
            >>> matplotlib.use("Agg")
            >>> from digitalearth.static.charts.charts import line
            >>> ax = line([0, 1, 2, 3], [0, 1, 4, 9], label="y = x²")
            >>> len(ax.lines)
            1

            ```
        - A 2-D ``y`` draws one line per column (e.g. ensemble members):
            ```python
            >>> import matplotlib
            >>> matplotlib.use("Agg")
            >>> import numpy as np
            >>> from digitalearth.static.charts.charts import line
            >>> y = np.column_stack([[0, 1, 2], [0, 2, 4]])
            >>> ax = line([0, 1, 2], y)
            >>> len(ax.lines)
            2

            ```
    """
    glyph = LineGlyph(np.asarray(x), np.asarray(y), ax=ax, fig=_fig_of(ax))
    _, ax, _ = glyph.line(ax=ax, label=label, color=color, **kwargs)
    return ax


def bar(
    x: Any, heights: Any, *, ax: Axes | None = None, color: Any = None, **kwargs
) -> Axes:
    """Draw a bar chart of a single series (cleopatra ``LineGlyph.bar``); returns the Axes.

    Args:
        x: 1-D sequence of bar positions / categories.
        heights: 1-D sequence of bar heights, the same length as ``x``.
        ax: Existing axes to draw on; a new figure/axes is created when ``None``.
        color: Bar colour(s) passed through to the glyph.
        **kwargs: Forwarded to ``LineGlyph.bar`` / ``Axes.bar`` (e.g. ``width``, ``alpha``).

    Returns:
        The :class:`matplotlib.axes.Axes` the bars were drawn on (one bar per element of ``x``).

    Examples:
        - A four-category bar chart adds four bars:
            ```python
            >>> import matplotlib
            >>> matplotlib.use("Agg")
            >>> from digitalearth.static.charts.charts import bar
            >>> ax = bar([0, 1, 2, 3], [3, 1, 4, 1])
            >>> len(ax.containers[0])
            4

            ```
        - The drawn heights match the input:
            ```python
            >>> import matplotlib
            >>> matplotlib.use("Agg")
            >>> from digitalearth.static.charts.charts import bar
            >>> ax = bar([0, 1, 2], [2.0, 5.0, 3.0])
            >>> [round(float(rect.get_height()), 1) for rect in ax.containers[0]]
            [2.0, 5.0, 3.0]

            ```
    """
    glyph = LineGlyph(np.asarray(x), np.asarray(heights), ax=ax, fig=_fig_of(ax))
    _, ax, _ = glyph.bar(ax=ax, color=color, **kwargs)
    return ax


def histogram(
    values: Any,
    *,
    column: str | None = None,
    bins: int = 15,
    ax: Axes | None = None,
    **kwargs,
):
    """Draw a histogram of array, raster, or field values (cleopatra ``HistogramGlyph.histogram``).

    Args:
        values: A 1-D/2-D sequence of numbers, a pyramids ``Dataset`` (its first band is used, with nodata
            and non-finite cells dropped), or a GeoDataFrame/DataFrame when ``column`` is given (the one-call
            ``histogram(gdf, column="pop")`` field path, DC.1). A 2-D array draws one overlaid histogram per
            column. Non-finite (``NaN``/``inf``) values are dropped on the 1-D and ``column``/``Dataset``
            paths; a 2-D array keeps its shape (drop non-finite yourself before passing a 2-D array with gaps).
        column: Attribute/column name to histogram when ``values`` is a (Geo)DataFrame; its finite values are
            used.
        bins: Number of histogram bins.
        ax: Existing axes to draw on; a new figure/axes is created when ``None``.
        **kwargs: Forwarded to ``HistogramGlyph.histogram`` (e.g. ``color``, ``alpha``, ``rwidth``).

    Returns:
        ``(fig, ax, hist)`` — the figure, the axes, and the histogram info dict from cleopatra.

    Examples:
        - A histogram of 1-D values returns the figure/axes and counts that sum to the sample size:
            ```python
            >>> import matplotlib
            >>> matplotlib.use("Agg")
            >>> from digitalearth.static.charts.charts import histogram
            >>> fig, ax, hist = histogram([1, 1, 2, 3, 3, 3], bins=3)
            >>> len(ax.patches)
            3

            ```
        - A pyramids Dataset is histogrammed over its first band (nodata dropped):
            ```python
            >>> import matplotlib
            >>> matplotlib.use("Agg")
            >>> import numpy as np
            >>> from pyramids.dataset import Dataset, GeoReference
            >>> from digitalearth.static.charts.charts import histogram
            >>> arr = np.array([[1.0, 2.0], [3.0, 4.0]], dtype="float32")
            >>> ds = Dataset.from_array(
            ...     arr=arr, geo_ref=GeoReference(geo=(0.0, 1.0, 0.0, 2.0, 0.0, -1.0), epsg=4326))
            >>> fig, ax, hist = histogram(ds, bins=4)
            >>> len(ax.patches)
            4

            ```
        - A GeoDataFrame column is histogrammed in one call (DC.1):
            ```python
            >>> import matplotlib
            >>> matplotlib.use("Agg")
            >>> import geopandas as gpd
            >>> from shapely.geometry import Point
            >>> from digitalearth.static.charts.charts import histogram
            >>> gdf = gpd.GeoDataFrame(
            ...     {"pop": [1.0, 1.0, 2.0, 3.0]},
            ...     geometry=[Point(i, i) for i in range(4)],
            ...     crs=4326,
            ... )
            >>> fig, ax, hist = histogram(gdf, column="pop", bins=3)
            >>> len(ax.patches)
            3

            ```
    """
    if column is not None:
        arr = field_values(values, column)
    else:
        arr = as_finite_array(values)
        if arr.ndim == 1:
            # Drop NaN/inf on the 1-D raw path so a raw array with non-finite values histograms cleanly
            # (a 2-D array keeps its shape for the overlaid-per-column case, so it is left untouched).
            arr = finite(arr)
    glyph = HistogramGlyph(arr, ax=ax, fig=_fig_of(ax))
    return glyph.histogram(bins=bins, **kwargs)


def scatter(
    x: Any,
    y: Any,
    *,
    data: Any = None,
    color_by: Any = None,
    size_by: Any = None,
    ax: Axes | None = None,
    **kwargs,
) -> Axes:
    """Draw a field-vs-field scatter (cleopatra ``ScatterGlyph``); returns the Axes (DC.3).

    Plots ``y`` against ``x`` as a point cloud, optionally colouring points by ``color_by`` and sizing them by
    ``size_by``. With a (Geo)DataFrame ``data``, ``x``/``y``/``color_by``/``size_by`` may be column names;
    otherwise they are array-likes.

    Args:
        x: x values, or a column name of ``data``.
        y: y values (same length as ``x``), or a column name of ``data``.
        data: Optional (Geo)DataFrame; when given, the other arguments may name its columns.
        color_by: Optional values (or column name) mapped to point colour (adds a colorbar).
        size_by: Optional magnitudes (or column name) mapped to point size.
        ax: Existing axes to draw on; a new figure/axes is created when ``None``.
        **kwargs: Forwarded to ``ScatterGlyph`` (e.g. ``cmap``, ``point_size``, ``vmin``, ``vmax``, ``alpha``).

    Returns:
        The :class:`matplotlib.axes.Axes` the scatter was drawn on (one ``PathCollection``).

    Raises:
        KeyError: if a column name is given but absent from ``data``.
        ValueError: if ``x`` and ``y`` differ in shape (from ``ScatterGlyph``).

    Examples:
        - Two arrays draw one scatter collection:
            ```python
            >>> import matplotlib
            >>> matplotlib.use("Agg")
            >>> from digitalearth.static.charts.charts import scatter
            >>> ax = scatter([1, 2, 3], [4, 5, 6])
            >>> len(ax.collections)
            1

            ```
        - Field vs field from a GeoDataFrame by column name:
            ```python
            >>> import matplotlib
            >>> matplotlib.use("Agg")
            >>> import geopandas as gpd
            >>> from shapely.geometry import Point
            >>> from digitalearth.static.charts.charts import scatter
            >>> gdf = gpd.GeoDataFrame(
            ...     {"a": [1.0, 2.0, 3.0], "b": [3.0, 2.0, 1.0]},
            ...     geometry=[Point(i, i) for i in range(3)],
            ...     crs=4326,
            ... )
            >>> ax = scatter("a", "b", data=gdf)
            >>> len(ax.collections)
            1

            ```
    """
    xs = column_or_array(data, x)
    ys = column_or_array(data, y)
    values = column_or_array(data, color_by)
    sizes = column_or_array(data, size_by)
    glyph = ScatterGlyph(
        xs, ys, values=values, sizes=sizes, ax=ax, fig=_fig_of(ax), **kwargs
    )
    _, ax, _ = glyph.plot(ax=ax)
    return ax


def bar_by(
    data: Any,
    by: str,
    column: str | None = None,
    *,
    agg: str = "sum",
    ax: Axes | None = None,
    **kwargs,
) -> Axes:
    """Bar chart of an aggregate per category (DC.4).

    Groups ``data`` by the ``by`` column and draws one bar per group of ``column`` aggregated with ``agg``
    (or the row count when ``column`` is ``None``). Bars sit at integer positions labelled with the category
    names, so non-numeric categories render correctly.

    Args:
        data: A (Geo)DataFrame.
        by: Category column to group on.
        column: Value column to aggregate; ``None`` counts rows per category.
        agg: Aggregation name (``"sum"``/``"mean"``/``"count"``/``"min"``/``"max"``/``"median"``).
        ax: Existing axes to draw on; a new figure/axes is created when ``None``.
        **kwargs: Forwarded to :func:`bar` (e.g. ``color``, ``width``).

    Returns:
        The :class:`matplotlib.axes.Axes` with one bar per category, x-tick-labelled by category.

    Examples:
        - Sum a value column per category:
            ```python
            >>> import matplotlib
            >>> matplotlib.use("Agg")
            >>> import geopandas as gpd
            >>> from shapely.geometry import Point
            >>> from digitalearth.static.charts.charts import bar_by
            >>> gdf = gpd.GeoDataFrame(
            ...     {"cat": ["a", "a", "b"], "v": [1.0, 2.0, 3.0]},
            ...     geometry=[Point(i, i) for i in range(3)],
            ...     crs=4326,
            ... )
            >>> ax = bar_by(gdf, "cat", "v", agg="sum")
            >>> [float(round(rect.get_height(), 1)) for rect in ax.containers[0]]
            [3.0, 3.0]

            ```
        - Count rows per category (no value column):
            ```python
            >>> import matplotlib
            >>> matplotlib.use("Agg")
            >>> import geopandas as gpd
            >>> from shapely.geometry import Point
            >>> from digitalearth.static.charts.charts import bar_by
            >>> gdf = gpd.GeoDataFrame(
            ...     {"cat": ["a", "a", "b"]},
            ...     geometry=[Point(i, i) for i in range(3)],
            ...     crs=4326,
            ... )
            >>> ax = bar_by(gdf, "cat")
            >>> [int(rect.get_height()) for rect in ax.containers[0]]
            [2, 1]

            ```
    """
    keys, values = grouped_series(data, by, column, agg)
    ax = bar(range(len(keys)), values, ax=ax, **kwargs)
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels([str(key) for key in keys])
    return ax


def line_by(
    data: Any,
    by: str,
    column: str | None = None,
    *,
    agg: str = "sum",
    ax: Axes | None = None,
    **kwargs,
) -> Axes:
    """Line chart of an aggregate per ordered key — e.g. a value summed by year (DC.4).

    Groups ``data`` by the ``by`` column (typically a time/ordered field), aggregates ``column`` with ``agg``
    (or counts rows when ``column`` is ``None``), and draws a line over the sorted keys.

    Args:
        data: A (Geo)DataFrame.
        by: Ordered/time column to group on (kept in ascending key order).
        column: Value column to aggregate; ``None`` counts rows per key.
        agg: Aggregation name (``"sum"``/``"mean"``/``"count"``/…).
        ax: Existing axes to draw on; a new figure/axes is created when ``None``.
        **kwargs: Forwarded to :func:`line` (e.g. ``label``, ``color``, ``marker``).

    Returns:
        The :class:`matplotlib.axes.Axes` with the aggregated series as one line.

    Examples:
        - Mean of a value by year:
            ```python
            >>> import matplotlib
            >>> matplotlib.use("Agg")
            >>> import geopandas as gpd
            >>> from shapely.geometry import Point
            >>> from digitalearth.static.charts.charts import line_by
            >>> gdf = gpd.GeoDataFrame(
            ...     {"year": [2000, 2000, 2010], "v": [1.0, 3.0, 5.0]},
            ...     geometry=[Point(i, i) for i in range(3)],
            ...     crs=4326,
            ... )
            >>> ax = line_by(gdf, "year", "v", agg="mean")
            >>> len(ax.lines)
            1

            ```
    """
    keys, values = grouped_series(data, by, column, agg)
    return line(keys, values, ax=ax, **kwargs)


def pie(
    categories: Sequence,
    values: Any,
    *,
    ax: Axes | None = None,
    colors: Sequence | None = None,
    **kwargs,
) -> Axes:
    """Draw a categorical pie chart (cleopatra ``PieGlyph``); returns the Axes.

    Args:
        categories: The category labels, one per slice.
        values: The slice sizes, the same length as ``categories`` — non-negative and not all zero.
        ax: Existing axes to draw on; a new figure/axes is created when ``None``.
        colors: Per-category colours; ``None`` takes cleopatra's palette.
        **kwargs: Forwarded to ``PieGlyph.plot`` (e.g. ``title``, ``autopct``, ``add_legend``).

    Returns:
        The :class:`matplotlib.axes.Axes` the pie was drawn on (one wedge patch per category).

    Examples:
        - Two equal values give two wedges:
            ```python
            >>> import matplotlib
            >>> matplotlib.use("Agg")
            >>> from digitalearth.static.charts.charts import pie
            >>> ax = pie(["a", "b"], [1.0, 1.0])
            >>> len(ax.patches)
            2

            ```
        - The wedge sizes follow the values (equal values span half the circle each):
            ```python
            >>> import matplotlib
            >>> matplotlib.use("Agg")
            >>> from digitalearth.static.charts.charts import pie
            >>> ax = pie(["a", "b"], [1.0, 1.0])
            >>> round(float(ax.patches[0].theta2 - ax.patches[0].theta1), 1)
            180.0

            ```
    """
    glyph = PieGlyph(categories, values, colors=colors, ax=ax, fig=_fig_of(ax))
    _, ax, _ = glyph.plot(ax=ax, **kwargs)
    return ax


def band(
    x: Any,
    y: Any,
    y2: Any = 0.0,
    *,
    ax: Axes | None = None,
    color: Any = None,
    **kwargs,
) -> Axes:
    """Fill the band between an upper curve ``y`` and ``y2`` (cleopatra ``LineGlyph.fill_between``); returns the Axes.

    The envelope / quantile-spread primitive: ``y`` is the upper curve and ``y2`` the lower (a scalar baseline
    or an array matching ``x``).

    Args:
        x: 1-D sequence of x positions.
        y: 1-D upper curve, the same length as ``x``.
        y2: Lower curve — a scalar baseline (default ``0.0``) or an array matching ``x``.
        ax: Existing axes to draw on; a new figure/axes is created when ``None``.
        color: Fill colour passed through to the glyph.
        **kwargs: Forwarded to ``LineGlyph.fill_between`` / ``Axes.fill_between`` (e.g. ``alpha``, ``label``).

    Returns:
        The :class:`matplotlib.axes.Axes` the band was drawn on (one filled ``PolyCollection``).

    Examples:
        - A band between an upper curve and a scalar baseline adds one filled collection:
            ```python
            >>> import matplotlib
            >>> matplotlib.use("Agg")
            >>> from digitalearth.static.charts.charts import band
            >>> ax = band([0, 1, 2], [1.0, 3.0, 2.0], y2=0.0)
            >>> len(ax.collections)
            1

            ```
        - An array lower curve makes a varying-width envelope:
            ```python
            >>> import matplotlib
            >>> matplotlib.use("Agg")
            >>> from digitalearth.static.charts.charts import band
            >>> ax = band([0, 1, 2], [2.0, 4.0, 3.0], y2=[0.0, 1.0, 1.5])
            >>> len(ax.collections)
            1

            ```
    """
    glyph = LineGlyph(np.asarray(x), np.asarray(y), ax=ax, fig=_fig_of(ax))
    _, ax, _ = glyph.fill_between(y2=y2, ax=ax, color=color, **kwargs)
    return ax


def errorbar(
    x: Any,
    y: Any,
    *,
    yerr: Any = None,
    xerr: Any = None,
    ax: Axes | None = None,
    **kwargs,
) -> Axes:
    """Draw an x–y series with error bars (cleopatra ``LineGlyph.errorbar``); returns the Axes.

    Args:
        x: 1-D sequence of x positions.
        y: 1-D series the error bars hang from, the same length as ``x``.
        yerr: Symmetric (scalar/array) or asymmetric (``2×N``) vertical error, or ``None`` for none.
        xerr: Horizontal error, in the same shapes as ``yerr``, or ``None``.
        ax: Existing axes to draw on; a new figure/axes is created when ``None``.
        **kwargs: Forwarded to ``LineGlyph.errorbar`` / ``Axes.errorbar`` (e.g. ``fmt``, ``capsize``,
            ``color``, ``label``).

    Returns:
        The :class:`matplotlib.axes.Axes` the series was drawn on (one error-bar container).

    Examples:
        - A series with a constant vertical error adds one container:
            ```python
            >>> import matplotlib
            >>> matplotlib.use("Agg")
            >>> from digitalearth.static.charts.charts import errorbar
            >>> ax = errorbar([0, 1, 2], [1.0, 3.0, 2.0], yerr=0.5)
            >>> len(ax.containers)
            1

            ```
    """
    glyph = LineGlyph(np.asarray(x), np.asarray(y), ax=ax, fig=_fig_of(ax))
    _, ax, _ = glyph.errorbar(yerr=yerr, xerr=xerr, ax=ax, **kwargs)
    return ax


def step(
    x: Any, y: Any, *, where: str = "pre", ax: Axes | None = None, **kwargs
) -> Axes:
    """Draw a piecewise-constant step line (cleopatra ``LineGlyph.step``); returns the Axes.

    Args:
        x: 1-D sequence of x positions.
        y: 1-D series, the same length as ``x``.
        where: Where the step falls between points — ``"pre"`` (default), ``"post"`` or ``"mid"``.
        ax: Existing axes to draw on; a new figure/axes is created when ``None``.
        **kwargs: Forwarded to ``LineGlyph.step`` / ``Axes.step`` (e.g. ``color``, ``alpha``, ``label``).

    Returns:
        The :class:`matplotlib.axes.Axes` the step line was drawn on.

    Examples:
        - A four-point mid-step line adds one line:
            ```python
            >>> import matplotlib
            >>> matplotlib.use("Agg")
            >>> from digitalearth.static.charts.charts import step
            >>> ax = step([0, 1, 2, 3], [1.0, 3.0, 2.0, 4.0], where="mid")
            >>> len(ax.lines)
            1

            ```
    """
    glyph = LineGlyph(np.asarray(x), np.asarray(y), ax=ax, fig=_fig_of(ax))
    _, ax, _ = glyph.step(where=where, ax=ax, **kwargs)
    return ax


def stairs(values: Any, *, edges: Any = None, ax: Axes | None = None, **kwargs) -> Axes:
    """Draw a stair outline of ``N`` bin values (cleopatra ``LineGlyph.stairs``); returns the Axes.

    The histogram-step idiom: ``values`` are ``N`` bin heights and ``edges`` the ``N + 1`` bin boundaries.

    Args:
        values: 1-D sequence of ``N`` bin values.
        edges: The ``N + 1`` bin edges; ``None`` (default) uses unit bins ``0..N``.
        ax: Existing axes to draw on; a new figure/axes is created when ``None``.
        **kwargs: Forwarded to ``LineGlyph.stairs`` / ``Axes.stairs`` (e.g. ``fill``, ``color``, ``label``).

    Returns:
        The :class:`matplotlib.axes.Axes` the stair outline was drawn on (one ``StepPatch``).

    Examples:
        - Five bin values with explicit edges add one patch:
            ```python
            >>> import matplotlib
            >>> matplotlib.use("Agg")
            >>> from digitalearth.static.charts.charts import stairs
            >>> ax = stairs([1.0, 3.0, 2.0, 4.0, 2.0], edges=[0, 1, 2, 3, 4, 5])
            >>> len(ax.patches)
            1

            ```
    """
    values = np.asarray(values)
    glyph = LineGlyph(np.arange(values.shape[0]), values, ax=ax, fig=_fig_of(ax))
    _, ax, _ = glyph.stairs(edges=edges, ax=ax, **kwargs)
    return ax


def stackplot(
    x: Any,
    ys: Any,
    *,
    labels: Any = None,
    ax: Axes | None = None,
    **kwargs,
) -> Axes:
    """Draw a stacked area chart (cleopatra ``LineGlyph.stackplot``); returns the Axes.

    Args:
        x: 1-D sequence of x positions shared by every stacked series.
        ys: The series to stack — a list of 1-D arrays, or a 2-D array of shape ``(series, len(x))``.
        labels: One legend label per stacked series, or ``None``.
        ax: Existing axes to draw on; a new figure/axes is created when ``None``.
        **kwargs: Forwarded to ``LineGlyph.stackplot`` / ``Axes.stackplot`` (e.g. ``colors``, ``alpha``).

    Returns:
        The :class:`matplotlib.axes.Axes` the stack was drawn on (one filled collection per series).

    Examples:
        - Two series stacked over four x positions add two collections:
            ```python
            >>> import matplotlib
            >>> matplotlib.use("Agg")
            >>> from digitalearth.static.charts.charts import stackplot
            >>> ax = stackplot([0, 1, 2, 3], [[1.0, 2.0, 3.0, 4.0], [2.0, 1.0, 2.0, 1.0]])
            >>> len(ax.collections)
            2

            ```
    """
    x = np.asarray(x)
    glyph = LineGlyph(x, np.zeros(x.shape[0]), ax=ax, fig=_fig_of(ax))
    _, ax, _ = glyph.stackplot(ys=ys, labels=labels, ax=ax, **kwargs)
    return ax


def violin(
    datasets: Any, *, positions: Any = None, ax: Axes | None = None, **kwargs
) -> Axes:
    """Draw a violin plot of one or more distributions (cleopatra ``ViolinGlyph``); returns the Axes.

    Args:
        datasets: One distribution (1-D sequence) or several (a list of 1-D sequences), one violin each.
        positions: x positions for the violins, one per dataset; ``None`` places them at ``1..N``.
        ax: Existing axes to draw on; a new figure/axes is created when ``None``.
        **kwargs: Forwarded to ``ViolinGlyph.violin`` / ``Axes.violinplot`` (e.g. ``showmeans``,
            ``showmedians``, ``color``).

    Returns:
        The :class:`matplotlib.axes.Axes` the violins were drawn on.

    Examples:
        - Two distributions draw two violins (each body is its own collection):
            ```python
            >>> import matplotlib
            >>> matplotlib.use("Agg")
            >>> import numpy as np
            >>> from digitalearth.static.charts.charts import violin
            >>> rng = np.random.default_rng(0)
            >>> ax = violin([rng.normal(size=50), rng.normal(size=50) + 2], positions=[1, 2])
            >>> len(ax.collections) >= 2
            True

            ```
    """
    glyph = ViolinGlyph(datasets, ax=ax, fig=_fig_of(ax))
    _, ax, _ = glyph.violin(positions=positions, ax=ax, **kwargs)
    return ax


def twin(ax: Axes, *, axis: str = "y") -> Axes:
    """Return a twinned Axes sharing one of ``ax``'s axes, for a second series in different units.

    The dual-unit helper: the twin overlays ``ax`` at the same position but carries its own independent scale
    on the other axis, so two series in different units (mm and inches, °C and °F) share one chart.

    Args:
        ax: The axes to twin.
        axis: ``"y"`` (default) shares the x axis and gives an independent right-hand y axis
            (``Axes.twinx``); ``"x"`` shares the y axis and gives an independent top x axis (``Axes.twiny``).

    Returns:
        The twinned :class:`matplotlib.axes.Axes`, occupying the same position as ``ax``.

    Raises:
        ValueError: when ``axis`` is neither ``"x"`` nor ``"y"``.

    Examples:
        - A y-twin overlays the original axes at the same position:
            ```python
            >>> import matplotlib
            >>> matplotlib.use("Agg")
            >>> import matplotlib.pyplot as plt
            >>> from digitalearth.static.charts.charts import twin
            >>> fig, ax = plt.subplots()
            >>> right = twin(ax)
            >>> right is not ax, right.get_position().bounds == ax.get_position().bounds
            (True, True)
            >>> plt.close(fig)

            ```
        - An unknown axis is refused:
            ```python
            >>> import matplotlib
            >>> matplotlib.use("Agg")
            >>> import matplotlib.pyplot as plt
            >>> from digitalearth.static.charts.charts import twin
            >>> fig, ax = plt.subplots()
            >>> twin(ax, axis="z")
            Traceback (most recent call last):
                ...
            ValueError: twin axis must be 'x' or 'y'; got 'z'
            >>> plt.close(fig)

            ```
    """
    if axis == "y":
        return ax.twinx()
    if axis == "x":
        return ax.twiny()
    raise ValueError(f"twin axis must be 'x' or 'y'; got {axis!r}")


def table(
    cell_text: Sequence[Sequence[Any]],
    *,
    ax: Axes | None = None,
    col_labels: Sequence[str] | None = None,
    row_labels: Sequence[str] | None = None,
    loc: str = "center",
    **kwargs,
) -> Table:
    """Draw a data table on an axes (matplotlib ``Axes.table``); returns the ``Table``.

    A summary grid of values beside — or instead of — a chart. The return is the ``Table`` itself, because
    the point of the call is to style it (fonts, scale, cell colours), so it is handed back the way
    :func:`~digitalearth.static.core.scene.Scene.stamp` hands back its mark.

    Args:
        cell_text: The body rows — a sequence of rows, each a sequence of cell values; every value is
            rendered through ``str``.
        ax: Existing axes to draw on; a new figure/axes is created when ``None``. The axes frame is left as
            it is, so a table can sit beside other content — call ``ax.axis("off")`` yourself for a
            frameless table on its own axes.
        col_labels: Header labels, one per column, or ``None`` for no header row.
        row_labels: Row labels, one per body row, or ``None`` for no row header column.
        loc: Where the table sits on the axes (matplotlib's ``loc``: ``"center"``, ``"top"``, ``"bottom"``…).
        **kwargs: Forwarded to ``Axes.table`` (e.g. ``cellColours``, ``colWidths``, ``colColours``).

    Returns:
        The :class:`matplotlib.table.Table` drawn, so the caller can style or scale it.

    Examples:
        - A two-row table with a header reads back its cells:
            ```python
            >>> import matplotlib
            >>> matplotlib.use("Agg")
            >>> import matplotlib.pyplot as plt
            >>> from digitalearth.static.charts.charts import table
            >>> tbl = table([["a", 1], ["b", 2]], col_labels=["name", "n"])
            >>> tbl.get_celld()[(1, 0)].get_text().get_text()
            'a'
            >>> plt.close("all")

            ```
        - Values are stringified, so numbers and text share a column cleanly:
            ```python
            >>> import matplotlib
            >>> matplotlib.use("Agg")
            >>> import matplotlib.pyplot as plt
            >>> from digitalearth.static.charts.charts import table
            >>> tbl = table([[1.5], ["n/a"]])
            >>> tbl.get_celld()[(0, 0)].get_text().get_text()
            '1.5'
            >>> plt.close("all")

            ```
    """
    if ax is None:
        _, ax = plt.subplots()
    cells = [[str(value) for value in row] for row in cell_text]
    return ax.table(
        cellText=cells,
        colLabels=list(col_labels) if col_labels is not None else None,
        rowLabels=list(row_labels) if row_labels is not None else None,
        loc=loc,
        **kwargs,
    )


def axis_scale(
    ax: Axes,
    *,
    xscale: str | None = None,
    yscale: str | None = None,
    xincrease: bool = True,
    yincrease: bool = True,
) -> Axes:
    """Set non-linear axis scales and/or flip an axis on a chart, returning the same Axes.

    The xarray ``.plot(xscale=, yscale=, xincrease=, yincrease=)`` ergonomics for the charts in this module:
    apply it to any chart's returned Axes to switch an axis to a log/symlog scale or reverse its direction.
    Only the options you pass take effect; the rest of the axes is left untouched.

    Args:
        ax: The axes to adjust (e.g. the return of :func:`line` / :func:`bar` / :func:`scatter`).
        xscale: x-axis scale — one of ``"linear"``, ``"log"``, ``"symlog"``, ``"logit"`` — or ``None`` to leave
            it as it is.
        yscale: y-axis scale, same choices as ``xscale``, or ``None``.
        xincrease: when ``False``, invert the x axis so values **decrease** left to right.
        yincrease: when ``False``, invert the y axis so values **decrease** bottom to top.

    Returns:
        The same :class:`matplotlib.axes.Axes`, so the call chains after a chart.

    Raises:
        ValueError: if ``xscale`` or ``yscale`` is not a recognised matplotlib scale name.

    Examples:
        - A log y scale is applied and the axes handed back:
            ```python
            >>> import matplotlib
            >>> matplotlib.use("Agg")
            >>> from digitalearth.static.charts.charts import axis_scale, line
            >>> ax = line([1, 2, 3], [10, 100, 1000])
            >>> axis_scale(ax, yscale="log").get_yscale()
            'log'

            ```
        - ``xincrease=False`` reverses the x axis:
            ```python
            >>> import matplotlib
            >>> matplotlib.use("Agg")
            >>> from digitalearth.static.charts.charts import axis_scale, line
            >>> ax = line([0, 1, 2], [0, 1, 2])
            >>> lo, hi = axis_scale(ax, xincrease=False).get_xlim()
            >>> bool(lo > hi)
            True

            ```
        - An unknown scale name is refused:
            ```python
            >>> import matplotlib
            >>> matplotlib.use("Agg")
            >>> from digitalearth.static.charts.charts import axis_scale, line
            >>> axis_scale(line([1, 2], [1, 2]), xscale="bogus")
            Traceback (most recent call last):
                ...
            ValueError: unknown x axis scale 'bogus'; choose from ('linear', 'log', 'symlog', 'logit')

            ```
    """
    for name, scale in (("x", xscale), ("y", yscale)):
        if scale is None:
            continue
        if scale not in _AXIS_SCALES:
            raise ValueError(
                f"unknown {name} axis scale {scale!r}; choose from {_AXIS_SCALES}"
            )
        (ax.set_xscale if name == "x" else ax.set_yscale)(scale)
    if not xincrease and not ax.xaxis_inverted():
        ax.invert_xaxis()
    if not yincrease and not ax.yaxis_inverted():
        ax.invert_yaxis()
    return ax
