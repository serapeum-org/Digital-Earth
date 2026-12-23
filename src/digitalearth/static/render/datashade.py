"""Big-data density shading for the static tier (PAR-H3).

Above a few hundred thousand points, ``ax.scatter`` is slow, overplotted (dense blobs read as a solid patch,
hiding the density structure) and writes an enormous vector export. The fix is to **aggregate before drawing**:
bin the points into a grid the size of the image in pixels, count (or reduce a column) per bin, and draw that
one small grid as an image. Cost then scales with the pixel grid, not with the number of points.

The aggregation is `datashader`'s job — a density renderer, not a GIS or matplotlib engine, so it touches none
of the pyramids/cleopatra boundaries — and it lives **here in the static tier, not in** ``base`` (which bans
every rendering engine, datashader included, in :mod:`tests.test_base_is_engine_neutral`) and **not in cleopatra**
(whose ``SCOPE.md`` excludes datashader as a non-matplotlib engine — cleopatra#431). datashader is imported lazily
through :func:`_require_datashader`, behind the optional ``[datashade]`` extra, so the rest of the static tier
works without it; the import error names the extra, the ``_require_*`` pattern the other optional deps use.

The output is a **2-D aggregation grid**, not a pre-shaded RGBA image: a static figure then colour-maps it the
same way it colour-maps any field, so it keeps a colorbar, a ``cmap`` and a ``scale="log"`` norm — which a
flattened RGBA would throw away. The drawer that places the grid (``draw_shaded_points`` in
:mod:`digitalearth.static.builders.vector`) owns the geo-referencing; this module only turns coordinates into a
grid.

Only **point** shading lives here. Datashader's raster resampling (``Canvas.raster``) takes an ``xarray``
DataArray, and ``xarray`` is a banned pyramids competitor in this repo (``tests/test_no_competitor_imports.py``);
the static tier already decimates an oversized raster through pyramids' windowed read, so the point cloud is the
real gap. A ``shade=`` on ``field()`` is therefore left out deliberately.
"""

from typing import Any

import numpy as np

__all__ = ["DEFAULT_SHADE_HEIGHT", "DEFAULT_SHADE_WIDTH", "shade_points"]

#: Default shading canvas in pixels. A grid this size is a few hundred KB whatever the input count, and matches
#: a typical figure's pixel footprint, so the shaded image is drawn at about one aggregation bin per screen
#: pixel. A caller frames a smaller/larger canvas through the builder's ``shade=`` options.
DEFAULT_SHADE_WIDTH = 800
DEFAULT_SHADE_HEIGHT = 600

#: The value reductions a caller may name besides ``"count"``. Each maps to a datashader reduction of the same
#: name over the value column, so the set is validated here (naming the choices) rather than deep inside
#: datashader.
_VALUE_AGGS = ("mean", "sum", "min", "max", "std", "var")


def _require_datashader() -> Any:
    """Return the ``datashader`` module, or raise an error naming the extra to install.

    Returns:
        The imported ``datashader`` module (its ``Canvas`` and reductions).

    Raises:
        ImportError: when ``datashader`` is not installed, naming the ``[datashade]`` extra (the ``_require_*``
            pattern the geocode and 3-D optional-dependency guards use).
    """
    try:
        import datashader as ds
    except ImportError as error:
        raise ImportError(
            "big-data shading needs datashader, which is not installed; install the datashade extra: "
            "pip install 'digitalearth[datashade]'"
        ) from error
    # Reached only when the [datashade] extra is installed; the coverage-contributing CI envs do not install it
    # (so the import above always raises there), which is why this one line is excluded — the geocode guard's
    # `return Nominatim` is excluded for the same reason.
    return ds  # pragma: no cover


def _resolve_agg(agg: str, has_values: bool) -> None:
    """Validate a shade aggregation name, naming the choices and what each needs.

    The one rule the caller's ``agg=`` must pass, checked without importing datashader so a bad name is
    refused even where the extra is absent: ``"count"`` always works, a value reduction must be one of
    :data:`_VALUE_AGGS` and needs a value column, and anything else is unknown.

    Args:
        agg: The reduction the caller asked for.
        has_values: Whether a value column was supplied (a column to reduce).

    Raises:
        ValueError: when ``agg`` is unknown, or names a value reduction with no values to reduce.

    Examples:
        - ``"count"`` is always legal and needs no values:
            ```python
            >>> from digitalearth.static.render.datashade import _resolve_agg
            >>> _resolve_agg("count", has_values=False) is None
            True

            ```
        - a value reduction needs a column to reduce:
            ```python
            >>> from digitalearth.static.render.datashade import _resolve_agg
            >>> _resolve_agg("mean", has_values=False)
            Traceback (most recent call last):
                ...
            ValueError: shade agg 'mean' reduces a value column; give points() a column= to aggregate

            ```
        - an unknown reduction is refused, listing the valid names:
            ```python
            >>> from digitalearth.static.render.datashade import _resolve_agg
            >>> _resolve_agg("median", has_values=True)
            Traceback (most recent call last):
                ...
            ValueError: unknown shade agg 'median'; choose from 'count', 'mean', 'sum', 'min', 'max', 'std', 'var'

            ```
    """
    if agg == "count":
        return
    if agg not in _VALUE_AGGS:
        choices = ", ".join(repr(name) for name in ("count", *_VALUE_AGGS))
        raise ValueError(f"unknown shade agg {agg!r}; choose from {choices}")
    if not has_values:
        raise ValueError(
            f"shade agg {agg!r} reduces a value column; give points() a column= to aggregate"
        )


def _finalize_grid(raw: np.ndarray, *, mask_empty: bool) -> np.ndarray:
    """Turn a datashader aggregation into a drawable grid: north-up, empties blank.

    datashader aggregates with y **increasing upward**, so its array's first row is the *south* edge; the
    static tier (like pyramids) draws an image north-up with matplotlib's default ``origin="upper"``, whose
    first row is the *top*. Flipping bridges the two, so the shaded image lands the right way up. Empty bins
    then become ``NaN`` so the drawer's ``exclude_value=[nan]`` leaves them transparent rather than painting
    the colormap's zero — ``count`` returns ``0`` for an empty bin (masked here), while a value reduction
    (``mean``/``sum``/…) already returns ``NaN`` and needs no masking.

    Args:
        raw: The aggregation as a 2-D array with datashader's south-first row order.
        mask_empty: Whether a ``0`` marks an empty bin to blank — ``True`` for a ``count`` aggregation,
            ``False`` for a value reduction whose empties are already ``NaN`` (and whose real zeros must stay).

    Returns:
        A north-up ``float`` grid with empty bins as ``NaN``.

    Examples:
        - A count grid is flipped north-up and its zero bins blanked to ``NaN``:
            ```python
            >>> import numpy as np
            >>> from digitalearth.static.render.datashade import _finalize_grid
            >>> raw = np.array([[0.0, 2.0], [3.0, 0.0]])   # row 0 is the south edge
            >>> _finalize_grid(raw, mask_empty=True)
            array([[ 3., nan],
                   [nan,  2.]])

            ```
        - A value reduction keeps its real zeros and only flips:
            ```python
            >>> import numpy as np
            >>> from digitalearth.static.render.datashade import _finalize_grid
            >>> raw = np.array([[0.0, np.nan], [5.0, 1.0]])
            >>> _finalize_grid(raw, mask_empty=False)
            array([[ 5.,  1.],
                   [ 0., nan]])

            ```
    """
    grid = np.asarray(raw, dtype=float)
    grid = np.flipud(grid)
    if mask_empty:
        # Keep bins with at least one point; blank the rest. A count is a non-negative integer, so "> 0"
        # selects exactly the non-empty bins — and avoids a float `== 0.0` equality (SonarCloud S1244).
        grid = np.where(grid > 0.0, grid, np.nan)
    return grid


def shade_points(
    x: Any,
    y: Any,
    *,
    values: Any = None,
    agg: str = "count",
    width: int = DEFAULT_SHADE_WIDTH,
    height: int = DEFAULT_SHADE_HEIGHT,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
) -> np.ndarray:
    """Aggregate a point cloud into a ``(height, width)`` density/value grid with datashader.

    Args:
        x: 1-D array of point x coordinates, in the display CRS.
        y: 1-D array of point y coordinates, in the display CRS, aligned with ``x``.
        values: 1-D array of per-point values for a value reduction (``agg`` other than ``"count"``), aligned
            with ``x``/``y``; ``None`` (default) for a plain count, which ignores it.
        agg: The reduction — ``"count"`` (default), or ``"mean"``/``"sum"``/``"min"``/``"max"``/``"std"``/
            ``"var"`` of ``values``.
        width: Canvas width in pixels (grid columns). Defaults to :data:`DEFAULT_SHADE_WIDTH`.
        height: Canvas height in pixels (grid rows). Defaults to :data:`DEFAULT_SHADE_HEIGHT`.
        x_range: ``(xmin, xmax)`` the canvas spans — the same x extent the drawer places the image at.
        y_range: ``(ymin, ymax)`` the canvas spans — the same y extent the drawer places the image at.

    Returns:
        A north-up ``(height, width)`` ``float`` grid; empty bins are ``NaN``.

    Raises:
        ImportError: when ``datashader`` is not installed (see :func:`_require_datashader`).
        ValueError: when ``agg`` is not a known reduction, or names a value reduction with no ``values``.

    Examples:
        - The aggregation needs the ``[datashade]`` extra, so the call is only sketched:
            ```python
            >>> import numpy as np
            >>> from digitalearth.static.render.datashade import shade_points
            >>> x, y = np.random.default_rng(0).normal(size=(2, 1000))
            >>> grid = shade_points(                           # doctest: +SKIP
            ...     x, y, x_range=(x.min(), x.max()), y_range=(y.min(), y.max())
            ... )

            ```
    """
    _resolve_agg(agg, has_values=values is not None)
    ds = _require_datashader()  # pragma: no cover
    import pandas as pd  # pragma: no cover

    frame = pd.DataFrame(
        {"x": np.asarray(x, dtype=float), "y": np.asarray(y, dtype=float)}
    )  # pragma: no cover
    if agg == "count":  # pragma: no cover
        reduction = ds.count()
    else:  # pragma: no cover
        frame["value"] = np.asarray(values, dtype=float)
        reduction = getattr(ds, agg)("value")
    canvas = ds.Canvas(  # pragma: no cover
        plot_width=int(width), plot_height=int(height), x_range=x_range, y_range=y_range
    )
    aggregated = canvas.points(frame, "x", "y", reduction)  # pragma: no cover
    return _finalize_grid(
        aggregated.to_numpy(), mask_empty=(agg == "count")
    )  # pragma: no cover
