"""VectorMixin — vector data and vector-field renders.

Points (scatter/grid_points/grid_cells), polygon products (choropleth/shapes/voronoi/cartogram/quadtree),
unstructured triangulations (tricontour/tricontourf/tripcolor), kernel density, flow/Sankey, and the u/v
vector field (quiver/barbs/streamplot/quiverkey) — all wired onto the matching cleopatra glyphs.
"""

import logging
import os
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import wraps
from math import isfinite
from numbers import Integral
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self, cast

import numpy as np
from cleopatra.glyphs.base.glyph import ColorScaling
from cleopatra.glyphs.gridded.array_glyph import ArrayGlyph
from cleopatra.glyphs.gridded.mesh_glyph import MeshGlyph
from cleopatra.glyphs.gridded.vector_glyph import VectorGlyph
from cleopatra.glyphs.primitives.flow_glyph import FlowGlyph
from cleopatra.glyphs.primitives.polygon_glyph import PolygonGlyph
from cleopatra.glyphs.primitives.scatter_glyph import ScatterGlyph
from cleopatra.glyphs.stats.hexbin_glyph import HexbinGlyph
from cleopatra.glyphs.stats.kde_glyph import KDEGlyph
from matplotlib.collections import LineCollection, PathCollection, PolyCollection
from matplotlib.colors import (
    ListedColormap,
    Normalize,
    is_color_like,
    to_hex,
)
from matplotlib.path import Path as MplPath
from matplotlib.patheffects import withStroke
from pyramids.dataset import Dataset
from pyramids.feature import FeatureCollection
from shapely import MultiPoint, MultiPolygon, Polygon, box, voronoi_polygons
from shapely.affinity import scale as affine_scale

from digitalearth.base.areafills import AreaFill, blended, palette_record
from digitalearth.base.arrays import NAN_REDUCERS, component_bands, read_masked_band
from digitalearth.base.crs import declared_crs, reproject
from digitalearth.base.geodesic import along_great_circle
from digitalearth.base.ground import FOOTPRINT, GroundRadius, GroundSize, ground_size
from digitalearth.base.points import PointArrays
from digitalearth.base.sources import MeshSource, get_source, require_drawable
from digitalearth.base.spec import (
    DEFAULT_BAND,
    DEFAULT_CLASS_COUNT,
    DataRef,
    LayerSpec,
    Scale,
    Symbology,
)
from digitalearth.base.spec._serial import crs_to_json, thawed_value
from digitalearth.base.spec.bounds import same_crs
from digitalearth.base.stylefiles import LayerStyle, StyleClass
from digitalearth.base.symbology import (
    DEFAULT_LABEL_COLOR,
    DEFAULT_LABEL_HALO_COLOR,
    DEFAULT_LABEL_HALO_WIDTH,
    DEFAULT_LABEL_TEXT_SIZE,
    MISSING_COLOR,
    categorical_cmap_from_mapping,
    is_null,
    nulls_to_none,
    resolve_categorical_cmap,
)
from digitalearth.base.textlayers import needed_props, readable_color, text_style
from digitalearth.static.builders.base import OffLimbError
from digitalearth.static.capabilities import CAPABILITIES
from digitalearth.static.core.scene import LayerRecord, drawing_style
from digitalearth.static.legends.legend import (
    COUNT_FIELD,
    DENSITY_FIELD,
    MAGNITUDE_FIELD,
    source_field,
)
from digitalearth.static.render.compat import relocate_flat_style
from digitalearth.static.render.datashade import (
    DEFAULT_SHADE_HEIGHT,
    DEFAULT_SHADE_WIDTH,
    _resolve_agg,
    shade_points,
)
from digitalearth.static.render.renderer import DrawnLayer

#: Per-cell reducers accepted by ``Map.quadtree``'s ``agg`` — the shared NaN-aware registry plus a special
#: ``"count"`` (``len`` over the per-cell index array, ignoring the column).
logger = logging.getLogger(__name__)

_QUADTREE_AGG = {**NAN_REDUCERS, "count": len}

#: The reducer a quadtree uses when the caller names none, and the one a figure falls back to when it carries
#: no name because the caller passed a callable — which no reader but the scene that held it can resolve.
DEFAULT_QUADTREE_AGG = "mean"

#: The registered kind each u/v render draws (#303). ``quiver`` and ``barbs`` are two glyphs for one thing —
#: a vector field — while a streamplot integrates that field into flow lines, which is a different layer.
_VECTOR_KINDS = {"quiver": "vectors", "barbs": "vectors", "streamplot": "streamlines"}

#: How a point layer names itself in a refusal. The builder and the drawer that replays it speak for the
#: same public call, so they share the one spelling.
_POINTS_CALLER = "Map.points()"

#: The same, for the label layer. Its refusals come from both sides of the seam — the finite checks at the
#: call, the column and the CRS when the features are opened — and all of them name the one public method.
_LABELS_CALLER = "Map.labels()"

#: The same, for the line layer. Its ``width=`` and ``color=`` are checked at the call and its ``column=``
#: when the features are read, so builder and drawer need the one spelling between them.
_LINES_CALLER = "Map.lines()"

#: The same, for the hexbin layer: its lattice is checked at the call and its ``column=`` when the features
#: are read, and both say ``hexbin()``.
_HEXBIN_CALLER = "hexbin()"

#: How the remaining column-reading builders name themselves in a missing-column refusal. They use the same
#: ``name():`` form the other :func:`_require_column` callers already do (``hexbin()``, ``Map.lines()``,
#: ``Map.points()``), so one wrong column name reads the same whichever of these builders raised it (#379).
#: (This differs from each drawer's own geometry/empty ``ValueError``s, which use a bare ``name:`` prefix.)
_CHOROPLETH_CALLER = "choropleth()"
_POLYGONS_CALLER = "polygons()"
_VORONOI_CALLER = "voronoi()"
_CARTOGRAM_CALLER = "cartogram()"
_QUADTREE_CALLER = "quadtree()"
_SANKEY_CALLER = "sankey()"

#: Keywords :meth:`VectorMixin.labels` refuses in ``**opts``, each with what to write instead. Two of them are
#: matplotlib's own spelling of something this builder already declares, and forwarding either would have the
#: declared parameter silently win; the third is a capability this tier does not have. A keyword accepted and
#: then ignored is the defect this package has now fixed twice, so each is refused by name at the call.
#:
#: ``allow_overlap`` takes its reason from the tier's own declaration rather than restating it, so the refusal
#: a caller reads and the ``Capabilities`` entry a dispatcher reads cannot drift apart.
_LABEL_REFUSED_OPTS = {
    "allow_overlap": (
        f"label collision is not a capability of this tier: {CAPABILITIES.reason('label_collision')}"
    ),
    "fontsize": "a label's text size is text_size= here, which is the spelling every tier uses",
    "size": (
        "a label's text size is text_size=; size= is the visual size of a *marker* on every other builder, "
        "and one keyword cannot mean both"
    ),
}


def _label_offset(offset: Any) -> list[float] | None:
    """Return a label offset in the spelling a description carries, refusing one it could not.

    Args:
        offset: What the caller gave — ``None``, or a pair of numbers in ems.

    Returns:
        ``None`` unchanged, else the pair as a two-element list of floats. A **list**, because a figure is
        written to JSON and read back: a tuple returns as a list, and two symbologies that differ only in
        that stop comparing equal, which is what makes a redraw think the layer changed.

    Raises:
        ValueError: for anything that is not two finite numbers — the wrong count, a string (which is iterable
            and would otherwise be read character by character), or a bound a figure could not be written with.
    """
    if offset is None:
        return None
    if isinstance(offset, (str, bytes)):
        raise ValueError(
            f"{_LABELS_CALLER} needs offset= as two numbers in ems, (x, y); got the string {offset!r}"
        )
    try:
        pair = list(offset)
    except TypeError:
        raise ValueError(
            f"{_LABELS_CALLER} needs offset= as two numbers in ems, (x, y); got {offset!r}"
        ) from None
    if len(pair) != 2:
        raise ValueError(
            f"{_LABELS_CALLER} needs offset= as two numbers in ems, (x, y); got {len(pair)} of them "
            f"({offset!r})"
        )
    return [_as_finite(value, "offset", _LABELS_CALLER) for value in pair]


def _as_finite(value: Any, argument: str, caller: str) -> float:
    """Return a builder's numeric keyword as a plain float, refusing one a figure could not be written with.

    A label records its text size and halo width in the layer's description, and a description holding NaN or
    infinity cannot be written at all — ``FigureSpec.to_dict`` refuses the whole figure. Left to be caught
    there, the refusal names a property path long after the call, for an argument the caller wrote as
    ``text_size=``.

    Args:
        value: The keyword's value, as given.
        argument: The keyword's name, as the caller spells it.
        caller: The public call, for the message.

    Returns:
        The value as a `float`.

    Raises:
        ValueError: when `value` is NaN, infinite, or not a number at all — the conversion's own failure
            re-raised in the builder's words, since an argument named in the signature should not surface as a
            bare ``float()`` error several frames down.

    Note:
        ``digitalearth.web.core.base.as_finite`` is the same helper for the same reason. The two are not shared
        because ``base/`` has no such home yet and a tier may not import another tier; giving them one is the
        obvious follow-up, and until then this docstring is the pointer between them.
    """
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(
            f"{caller} needs {argument}= as a finite number; got {value!r}"
        ) from None
    if not isfinite(number):
        raise ValueError(
            f"{caller} needs {argument}= as a finite number; got {value!r}. A figure holding it could not be "
            "written down: JSON has no spelling for NaN or infinity"
        )
    return number


def _as_count(value: Any, argument: str, caller: str, *, minimum: int = 1) -> int:
    """Return a builder's whole-number keyword as a plain int, refusing one the engine would fail on.

    The counterpart of :func:`_as_finite` for an argument that counts things rather than measures them — a
    lattice's cells across, a floor on the points in a cell. Left unchecked these reach matplotlib's
    ``hexbin`` and come back as arithmetic: ``gridsize=0`` as ``ZeroDivisionError: float division by
    zero``, ``gridsize=None`` as ``unsupported operand type(s) for /: 'NoneType' and 'float'``,
    ``gridsize=-5`` as ``could not broadcast input array from shape (0,) into shape (4,)`` — none of which
    names the method or the argument the caller actually wrote.

    Args:
        value: The keyword's value, as given.
        argument: The keyword's name, as the caller spells it.
        caller: The public call, for the message.
        minimum: The smallest value the argument admits.

    Returns:
        The value as an `int`.

    Raises:
        ValueError: when `value` is not a whole number, or is below `minimum`. ``bool`` is excluded
            although it is an `Integral`: ``gridsize=True`` is a mistake, not a lattice one cell across.
    """
    if (
        not isinstance(value, Integral)
        or isinstance(value, bool)
        or int(value) < minimum
    ):
        raise ValueError(
            f"{caller} needs {argument}= as a whole number >= {minimum}; got {value!r}"
        )
    return int(value)


def _hexbin_lattice(gridsize: Any, min_count: Any) -> tuple[Any, int | None]:
    """Refuse a lattice ``HexbinGlyph`` could not bin onto, before the figure is touched.

    Args:
        gridsize: Hexagons across the window — one count, or an ``(nx, ny)`` pair. The pair may be a
            tuple, a list or a 1-D numpy array, which is what a caller who computed the lattice from the
            window has in hand.
        min_count: The floor on a cell's points, or ``None`` for the builder's own default.

    Returns:
        ``(gridsize, min_count)`` as whole numbers — ``gridsize`` an int for the one-count form and a
        pair of ints for the other, so the layer's description carries the shape it was given.

    Raises:
        ValueError: naming ``hexbin()`` and the argument that is wrong, with the value passed.
    """
    # A numpy array of two is the pair form as much as a tuple is; detecting the pair on tuple/list alone
    # wrapped `np.array([10, 20])` as one side and refused it with the single-count message, for a form it
    # was not using. A 0-d array is one value rather than a sequence — and iterating it raises — so it
    # stays a single side and is refused as the count it is not.
    pair_shaped = isinstance(gridsize, (tuple, list)) or (
        isinstance(gridsize, np.ndarray) and gridsize.ndim > 0
    )
    sides = list(gridsize) if pair_shaped else [gridsize]
    if len(sides) not in (1, 2):
        raise ValueError(
            "hexbin() needs gridsize= as one whole number, or a pair of them (nx, ny); "
            f"got {gridsize!r}"
        )
    counts = [_as_count(side, "gridsize", _HEXBIN_CALLER) for side in sides]
    floor = (
        None
        if min_count is None
        else _as_count(min_count, "min_count", _HEXBIN_CALLER, minimum=0)
    )
    return (counts[0] if len(counts) == 1 else tuple(counts)), floor


def _require_column(features: Any, column: str, argument: str, caller: str) -> None:
    """Refuse a column the features do not carry, naming the call and listing the ones they do.

    A column name travels from the caller to ``features[column]`` untouched, so a typo surfaces as pandas'
    own ``KeyError: 'nope'`` — the commonest column mistake getting the least helpful message, from the
    frame several layers below the method the caller actually wrote. This is the check behind every such
    read: ``labels``' text, and the numbers ``lines`` and ``hexbin`` colour and size by.

    Args:
        features: Anything carrying a ``columns`` listing — a pyramids ``FeatureCollection`` or the
            ``GeoDataFrame`` a drawer already placed.
        column: The column named by the caller.
        argument: The keyword it was named under — ``column``, ``width``, …
        caller: The public call, for the message.

    Raises:
        KeyError: naming the call, the keyword and the column, and listing the columns the features do
            have — the geometry column left out, since it is not an attribute to read values from.

    Examples:
        - A column the features carry passes silently; one they do not is named along with the keyword it
          was given under and the columns there are, with the geometry column left out of that list:
            ```python
            >>> import geopandas as gpd
            >>> from shapely.geometry import Point
            >>> from digitalearth.static.builders.vector import _require_column
            >>> wells = gpd.GeoDataFrame(
            ...     {"depth": [2.0, 4.0], "label": ["a", "b"]},
            ...     geometry=[Point(0, 0), Point(1, 1)],
            ...     crs="EPSG:4326",
            ... )
            >>> print(_require_column(wells, "depth", "column", "hexbin()"))
            None
            >>> try:
            ...     _require_column(wells, "dpeth", "column", "hexbin()")
            ... except KeyError as error:
            ...     print(error.args[0])
            hexbin(): column='dpeth' is not a property of these features; available: ['depth', 'label']

            ```
        - The keyword is the caller's own spelling, so a column ``width`` is refused as ``width=`` rather
          than as the method's first argument:
            ```python
            >>> import geopandas as gpd
            >>> from shapely.geometry import LineString
            >>> from digitalearth.static.builders.vector import _require_column
            >>> reaches = gpd.GeoDataFrame(
            ...     {"discharge": [12.0]},
            ...     geometry=[LineString([(0, 0), (1, 1)])],
            ...     crs="EPSG:4326",
            ... )
            >>> try:
            ...     _require_column(reaches, "order", "width", "Map.lines()")
            ... except KeyError as error:
            ...     print(error.args[0])
            Map.lines(): width='order' is not a property of these features; available: ['discharge']

            ```
    """
    columns = list(getattr(features, "columns", []))
    if column in columns:
        return
    geometry = getattr(getattr(features, "geometry", None), "name", "geometry")
    raise KeyError(
        f"{caller}: {argument}={column!r} is not a property of these features; available: "
        f"{sorted(name for name in columns if name != geometry)}"
    )


def _refuse_colour_norm(color: Any, caller: str, remedy: str) -> None:
    """Refuse a colour *scaling* under ``color=`` when the call has no values for it to scale (#380).

    ``color=`` given a matplotlib ``Normalize`` — or the cleopatra ``ColorScaling`` the builders' docstrings
    call its equivalent — is the colour *scaling* of the values a layer colours by, not a constant colour.
    Where a layer colours by nothing — no column, or a uniform fill — the scaling has nothing to act on and
    was silently dropped, drawing a plausible map in the default colour. Refuse it by name, the way
    :meth:`facet` refuses an inapplicable ``k`` and :meth:`hexbin` an inapplicable ``gridsize``, pointing at
    what to pass instead.

    Args:
        color: The caller's ``color=`` value; only a :class:`matplotlib.colors.Normalize` or a
            :class:`cleopatra.glyphs.base.glyph.ColorScaling` is refused here — a plain colour passes through.
        caller: The public call, for the message.
        remedy: One sentence naming what to pass instead (a column to scale, or a constant colour).

    Raises:
        ValueError: when ``color`` is a ``Normalize``/``ColorScaling`` and nothing is set to scale.
    """
    if isinstance(color, (Normalize, ColorScaling)):
        raise ValueError(
            f"{caller}: color= is a {type(color).__name__}, a colour *scaling* rather than a colour, but "
            f"this call has no values for it to scale. {remedy}"
        )


def _constant_colour(color: Any, caller: str, shape: str) -> str | None:
    """Return `color=` as one colour, or `None` when it is a scaling or was not given.

    Args:
        color: The caller's `color=` value.
        caller: The public call, for the message.
        shape: What the layer draws, for the message: `"line"` or `"point"`.

    Returns:
        The colour as a hex string with its opacity, or `"none"` as it is: in hex that is a black one can see
        through, and an opacity given beside it would bring the black out.

    Raises:
        ValueError: for text that is not a matplotlib colour. A column name is a plausible slip, since `color=` and
            `column=` sit next to each other, so the refusal says how to colour by a column.

    Examples:
        - A colour in any of matplotlib's spellings, and a scaling, which is not one:
            ```python
            >>> from matplotlib.colors import LogNorm
            >>> _constant_colour("red", "Map.points()", "point")
            '#ff0000ff'
            >>> _constant_colour((0, 0, 1, 0.5), "Map.points()", "point")
            '#0000ff80'
            >>> _constant_colour("none", "Map.points()", "point")
            'none'
            >>> _constant_colour(LogNorm(1, 10), "Map.points()", "point") is None
            True

            ```
    """
    if not isinstance(color, str) and (color is None or not is_color_like(color)):
        return None
    if isinstance(color, str) and color.lower() == "none":
        return "none"
    try:
        return to_hex(color, keep_alpha=True)
    except (ValueError, TypeError):
        raise ValueError(
            f"{caller} needs color= as one matplotlib colour for every {shape}, and "
            f"{color!r} is not one. To colour the {shape}s by a column's values instead, pass "
            f"column={color!r}"
        ) from None


def _resolve_line_colour(color: Any, column: str | None, opts: dict) -> str | None:
    """Resolve `lines`' `color=` to a constant line colour, or stash a scaling in `opts`.

    The three ways `color=` is read, lifted out of :meth:`VectorMixin.lines` so the builder stays within
    its cognitive-complexity budget: a colour *scaling* (`Normalize`/`ColorScaling`) with no `column` to
    scale is refused (#380); a matplotlib colour becomes the constant line colour (hex); anything else — a
    scaling paired with a `column`, chiefly — is left in `opts` for the glyph to apply.

    Args:
        color: The caller's `color=` value.
        column: The `column` the lines are coloured by, or `None` for a constant colour.
        opts: The glyph options, mutated in place when `color` is a scaling the glyph should apply.

    Returns:
        The constant line colour as a hex string, or `"none"` as it is; `None` when the colour is left to
        `opts`/the glyph.

    Raises:
        ValueError: if `color` is a colour *scaling* with no `column` to scale (#380), or a string that
            is not a matplotlib colour — the refusal names `column=` as the keyword that takes a column.
    """
    if column is None:
        _refuse_colour_norm(
            color,
            _LINES_CALLER,
            "Pass column= to choose the values to scale, or a matplotlib colour for one "
            "constant line colour.",
        )
    constant = _constant_colour(color, _LINES_CALLER, "line")
    if constant is None and color is not None:
        opts["color"] = color
    return constant


def _numeric_column(gdf: Any, column: str, argument: str, caller: str) -> np.ndarray:
    """Read one feature column as floats, refusing one that holds something a ramp cannot read.

    A colour ramp and a width scale both need numbers. Read untyped — ``gdf[column].to_numpy()``, which
    ``sankey`` does and ``lines`` inherited — a text column travels as ``object`` and fails several frames
    down in matplotlib as ``TypeError: ufunc 'isfinite' not supported for the input types``, naming neither
    the method, the keyword, nor the column.

    Args:
        gdf: The features, already in the display CRS.
        column: The column named by the caller.
        argument: The keyword it was named under — ``column`` or ``width``.
        caller: The public call, for the message.

    Returns:
        The column's values as a float array.

    Raises:
        KeyError: when the features carry no such column (see :func:`_require_column`). Checked first,
            because a missing column is not a dtype the conversion below could report on.
        ValueError: when the column holds values that are not numbers, naming all three.
    """
    _require_column(gdf, column, argument, caller)
    try:
        return gdf[column].to_numpy(dtype=float)
    except (TypeError, ValueError):
        raise ValueError(
            f"{caller} needs {argument}={column!r} to name a column of numbers, and it holds "
            f"{gdf[column].dtype} values that are not numbers"
        ) from None


def _polygon_kind(fill: Any) -> str:
    """Return the kind a polygon layer is recorded under, given what colours it.

    Args:
        fill: Whatever decides the polygons' colour — the column a builder was handed, the band a raster's
            cells are read from, the per-polygon values themselves. `None` means nothing colours them and
            only their outlines are drawn.

    Returns:
        `"choropleth"` when the polygons are coloured by a value, `"polygons"` when only their outlines are
        drawn. Both come out of the same :meth:`VectorMixin._polygon_layer` recipe and the same cleopatra
        glyph, so the drawing cannot tell them apart — the fill is what makes one a choropleth, which is
        why the builder answers this from its arguments rather than from what it drew.

    Examples:
        - A filled and an outline-only layer are different kinds:
            ```python
            >>> from digitalearth.static.builders.vector import _polygon_kind
            >>> _polygon_kind([1.0, 2.0]), _polygon_kind(None)
            ('choropleth', 'polygons')

            ```
    """
    return "polygons" if fill is None else "choropleth"


def _draw_missing_neutral(artist: Any) -> None:
    """Colour a classified layer's missing values neutral instead of invisible.

    cleopatra maps a missing category to ``NaN`` in the class codes, and a colormap's default "bad" colour is
    fully transparent — so a feature whose attribute is missing is drawn as *nothing*, making it
    indistinguishable from a feature that was never in the collection. The same is true of a **graduated**
    scheme, whose ``NaN`` never falls in a class either: the 3-D tier lifts it onto
    :data:`~digitalearth.base.symbology.MISSING_COLOR` (``classified_scalars``), and this does the same here,
    so one classified column reads the same way whichever tier draws it. A *continuous* ramp is left alone —
    it has no classes, and nothing on any tier repaints it.

    ``with_extremes`` returns a *new* colormap rather than mutating in place, which matters: the glyph's may be
    a colormap registered globally under a name, and setting the bad colour on that instance would leak this
    policy into every other plot in the process.

    Args:
        artist: The rendered mappable (a ``PolyCollection``) whose colormap gets the neutral "bad" colour.
    """
    artist.set_cmap(artist.get_cmap().with_extremes(bad=MISSING_COLOR))


def _categorical_fill(
    opts: dict[str, Any], values: np.ndarray | None
) -> tuple[np.ndarray | None, bool]:
    """Normalize a categorical classify request in ``opts`` (in place), returning ``(values, categorical)``.

    The shared half of the categorical colour path a polygon fill and a point scatter both take, so a
    categorical ``column`` is coloured and keyed the same way whichever draws it (#332). When ``opts`` asks
    for ``scheme="categorical"`` in any case:

    - the spelling is normalized to the exact, case-sensitive ``"categorical"`` cleopatra dispatches on — a
      case variant would set up a categorical render on one side and fall through to the continuous path on
      the other, dying inside ``np.isfinite`` on a string column;
    - the colormap is resolved to the one qualitative sentinel all tiers key off, so an explicit
      ``cmap="viridis"`` is swapped for the qualitative map here rather than being honoured on one tier and
      not another;
    - every flavour of null in ``values`` is spelled ``None`` (cleopatra's null test is ``is None`` plus a
      float-``NaN`` check, so a ``pd.NA`` from a pandas nullable dtype would otherwise become a coloured
      ``<NA>`` class and shift every other category's colour).

    A non-categorical ``opts`` is left untouched and its ``values`` returned as given — the comparison uses
    ``isinstance`` so a list/ndarray of explicit bin edges passed as ``scheme`` is never stringified into it.

    Args:
        opts: The glyph options, mutated in place when the request is categorical (``scheme`` normalized,
            ``cmap`` resolved).
        values: The per-feature values to colour by, or ``None`` when the layer colours by nothing.

    Returns:
        ``(values, categorical)`` — ``values`` with its nulls normalized when categorical, unchanged
        otherwise; ``categorical`` whether the request was for a categorical fill.
    """
    scheme = opts.get("scheme")
    categorical = isinstance(scheme, str) and scheme.lower() == "categorical"
    if not categorical:
        return values, False
    opts["scheme"] = "categorical"
    cmap = opts.get("cmap")
    if isinstance(cmap, Mapping):
        # An explicit {category: colour} mapping (PAR-A4): compile it to a ListedColormap ordered to match
        # the category codes, so a raw dict — which cleopatra cannot hash as a cmap — becomes one it draws.
        opts["cmap"] = categorical_cmap_from_mapping(values, cmap)
    else:
        opts["cmap"] = resolve_categorical_cmap(cmap)
    return (None if values is None else nulls_to_none(values)), True


def _is_categorical_scheme(scheme: Any) -> bool:
    """Return whether ``scheme`` asks for the categorical fill (case-insensitive ``"categorical"``)."""
    return isinstance(scheme, str) and scheme.lower() == "categorical"


def _is_greedy_scheme(scheme: Any) -> bool:
    """Return whether `scheme` asks for neighbours in different colours (`"greedy"`, in any case)."""
    return isinstance(scheme, str) and scheme.strip().lower() == "greedy"


def _resolve_user_defined(scheme: Any, opts: dict[str, Any]) -> Any:
    """Translate the mapclassify ``"UserDefined"`` scheme name + ``bins=`` into digitalearth's edge list (PAR-A1).

    Caller-supplied class edges already work as ``scheme=[edge, ...]`` (resolved through
    :meth:`~digitalearth.base.spec.scale.Scale.breaks_of`). This also accepts the mapclassify-familiar spelling
    ``scheme="UserDefined"`` (case- and separator-insensitive: ``"user_defined"``, ``"user-defined"``) paired
    with a ``bins=`` sequence in ``opts``, returning those bins as the edge list so both forms land on the one
    path. A ``scheme`` that is not the UserDefined name is returned unchanged.

    Args:
        scheme: The scheme the caller passed — a name, an edge list, or ``None``.
        opts: The glyph options; a ``bins`` entry is consumed (popped) when the UserDefined name is used.

    Returns:
        The edge list when ``scheme`` named UserDefined, else ``scheme`` unchanged.

    Raises:
        ValueError: when ``scheme`` names UserDefined but no ``bins=`` was given.

    Examples:
        - The named form + bins becomes the edge list; another scheme is untouched:
            ```python
            >>> from digitalearth.static.builders.vector import _resolve_user_defined
            >>> opts = {"bins": [0, 10, 20]}
            >>> _resolve_user_defined("user_defined", opts), opts
            ([0, 10, 20], {})
            >>> _resolve_user_defined("quantiles", {})
            'quantiles'

            ```
    """
    normalised = isinstance(scheme, str) and scheme.strip().lower().replace(
        "_", ""
    ).replace("-", "")
    if normalised == "userdefined":
        bins = opts.pop("bins", None)
        if bins is None:
            raise ValueError(
                "scheme='UserDefined' needs bins=[edge, ...] (the mapclassify UserDefined form); "
                "or pass the edges directly as scheme=[edge, ...]"
            )
        return list(bins)
    return scheme


def _classify_features(opts: dict[str, Any], values: Any) -> None:
    """Cut a named data-driven scheme over one value per feature, in place, so parts are not over-counted.

    A polygon or line feature is drawn one path per part, and each part is painted its feature's colour — so
    the values the glyph fills with are repeated, once per part. Classifying over those repeated values counts
    a feature of several parts several times, which skews a data-driven scheme (`quantiles`, `natural_breaks`,
    …): a country of many islands pulls the class edges toward its own value. This replaces the scheme *name*
    in `opts` with the explicit class edges `Scale.breaks_of` cuts from one value per feature, which the glyph
    then uses verbatim — the same edges the web tier classifies with, so the tiers agree (#888).

    A no-op unless `opts` holds a data-driven named scheme: a `None` scheme (continuous ramp), an explicit edge
    list, `"categorical"`, and the `"UserDefined"` name (caller-given edges) are all left untouched, because
    none of them depends on how many parts a feature has. A missing value is dropped from the cut by the
    classifier and still painted in the missing-data colour, because the repeated values the glyph fills with
    are left unchanged.

    Args:
        opts: The glyph options, mutated in place; a `scheme` entry that names a data-driven scheme is
            replaced with its class edges, and `k` (default `DEFAULT_CLASS_COUNT`) sets the class count.
        values: One value per feature (before the per-part repeat) — the column the scheme classifies.
            `None` leaves `opts` untouched.

    Examples:
        - A named scheme becomes explicit edges cut from the feature values:
            ```python
            >>> opts = {"scheme": "quantiles", "k": 2}
            >>> _classify_features(opts, [0.0, 1.0, 2.0, 3.0])
            >>> opts["scheme"]
            [0.0, 1.5, 3.0]

            ```
        - A continuous ramp, an explicit edge list and the categorical fill are left unchanged:
            ```python
            >>> opts = {"scheme": None}
            >>> _classify_features(opts, [0.0, 1.0, 2.0, 3.0])
            >>> opts["scheme"] is None
            True
            >>> opts = {"scheme": [0, 5, 10]}
            >>> _classify_features(opts, [0.0, 1.0, 2.0, 3.0])
            >>> opts["scheme"]
            [0, 5, 10]

            ```
    """
    scheme = opts.get("scheme")
    if values is None or not isinstance(scheme, str):
        return  # no scheme, a continuous ramp, or an explicit edge list — nothing to re-cut
    normalised = scheme.strip().lower().replace("_", "").replace("-", "")
    if normalised in ("categorical", "userdefined"):
        return  # categorical fill and caller-given edges do not depend on the part count
    opts["scheme"] = list(
        Scale.breaks_of(values, scheme, opts.get("k", DEFAULT_CLASS_COUNT))
    )


#: The ``points`` size-scaling options whose value is a sequence — the data-driven proportional-symbol knobs
#: forwarded to ``ScatterGlyph``. A figure carries a ``list`` but not a ``tuple`` (a tuple flattens to a list
#: through JSON, so :func:`~digitalearth.base.spec._serial.travels_in_a_figure` refuses it as class-changing),
#: so a ``size_limits=(4, 20)`` tuple was silently dropped on a round trip and the reloaded figure fell back to
#: cleopatra's default range (PAR-B1).
_SIZE_SEQUENCE_OPTS = ("size_limits", "size_legend_values")


def _travel_safe_size_opts(opts: dict[str, Any]) -> None:
    """Coerce the sequence size-scaling options to lists in place so they survive a figure round trip.

    Data-driven proportional symbol size works through ``size_column`` plus ``ScatterGlyph``'s ``size_limits``
    / ``size_scale`` / ``size_legend`` options; of these only the sequence ones fail to round-trip, because a
    ``tuple`` is not carried by a figure (:func:`~digitalearth.base.spec._serial.travels_in_a_figure`). Turning
    each into a ``list`` keeps the proportional sizing of a stored figure, and ``ScatterGlyph`` takes a list in
    place of a tuple unchanged.

    Args:
        opts: The glyph options, mutated in place.

    Examples:
        - A ``size_limits`` tuple is coerced to a list; scalar options are left alone:
            ```python
            >>> from digitalearth.static.builders.vector import _travel_safe_size_opts
            >>> opts = {"size_limits": (4, 20), "size_scale": "sqrt", "size_legend": True}
            >>> _travel_safe_size_opts(opts)
            >>> opts == {"size_limits": [4, 20], "size_scale": "sqrt", "size_legend": True}
            True

            ```
    """
    for key in _SIZE_SEQUENCE_OPTS:
        value = opts.get(key)
        if isinstance(value, tuple):
            opts[key] = list(value)


def _require_numeric_ramp(values: np.ndarray | None, column: str, caller: str) -> None:
    """Refuse a continuous or graduated colour ramp over a non-numeric column, by name (#332).

    The categorical fill colours string categories, so it reads the column untyped; every other request —
    a continuous ramp (no ``scheme``) or a graduated one (``quantiles`` and the rest) — needs numbers. A
    text column handed to one coerced to float and died inside cleopatra as ``ufunc 'isfinite' not
    supported`` / ``could not convert string to float``, naming neither the call, the keyword, nor the
    column. Called only once the request is known not to be categorical, so a categorical layer over the
    same strings is untouched. ``values`` is ``None`` when the layer colours by nothing, which this leaves
    to the callers' own no-values handling.

    Args:
        values: The per-feature values the ramp would colour by, or ``None`` when nothing colours the layer.
        column: The column they came from, for the message.
        caller: The public call, for the message.

    Raises:
        ValueError: when ``values`` is a non-numeric dtype, naming all three the way :func:`_numeric_column`
            does for the width/scale builders, and pointing at the ``scheme="categorical"`` way out.
    """
    if values is None:
        return
    dtype = np.asarray(values).dtype
    if dtype.kind in "biufc":
        return
    if dtype.kind in "Mm":
        # Dates/timedeltas: a ramp over time is a real thing, but cleopatra's numeric path cannot scale a
        # `datetime64`/`timedelta64` column, and `scheme="categorical"` — one colour per timestamp — is
        # almost never what a date ramp wants, so the remedy points at numbers rather than categories.
        raise ValueError(
            f"{caller} needs column={column!r} to name a column of numbers for a continuous or graduated "
            f"ramp, and it holds {dtype} date/time values a colour ramp cannot scale; map them to numbers "
            "first (an ordinal or epoch column)"
        )
    raise ValueError(
        f"{caller} needs column={column!r} to name a column of numbers for a continuous or graduated "
        f'ramp, and it holds {dtype} values that are not numbers; pass scheme="categorical" to colour '
        "each distinct value instead"
    )


def _shaded_points_record(
    features: Any,
    *,
    column: str | None,
    scheme: Any,
    size: float | None,
    size_column: str | None,
    cmap: Any,
    opacity: float | None,
    name: str | None,
    visible: bool,
    opts: dict[str, Any],
) -> LayerRecord:
    """Validate and describe a ``points(shade=True)`` density layer (kept out of ``points`` for simplicity).

    A density image replaces the per-point markers, so the scatter-only channels (``scheme``/``size``/
    ``size_column``) are refused by name rather than silently ignored (the package's rule everywhere); the
    aggregation name is validated here, before the drawer reaches the optional datashader import, so a bad
    reduction fails fast even without the extra; and a ``column`` with the default ``agg="count"`` is refused
    because count ignores the column and would otherwise mislabel the colorbar with it (review M1).

    Args:
        features: The point ``FeatureCollection`` or a path/URL to one.
        column: The column a value reduction aggregates, or ``None`` for a plain count.
        scheme: Must be ``None`` — a classification scheme has no markers to classify under shading.
        size: Must be ``None`` — a density image has no per-point marker size.
        size_column: Must be ``None`` — likewise.
        cmap: The colormap the density is drawn through, or ``None`` for cleopatra's default.
        opacity: Marker opacity in ``[0, 1]`` (reaches matplotlib as ``alpha``), or ``None``.
        name: The caller's layer name, or ``None`` to generate one.
        visible: Whether the layer is drawn.
        opts: The remaining keyword styling, mutated here: ``agg``/``shade_width``/``shade_height``/``scale``
            are popped into the recorded props and ``cmap``/``alpha`` folded in.

    Returns:
        The ``via="shade"`` :class:`~digitalearth.static.core.scene.LayerRecord` for ``points`` to draw.

    Raises:
        ValueError: when a per-marker channel is given, the ``agg`` is unknown or needs a column it lacks, or a
            column is paired with the default count.
    """
    for channel, given in (
        ("scheme", scheme),
        ("size", size),
        ("size_column", size_column),
    ):
        if given is not None:
            raise ValueError(
                f"{_POINTS_CALLER}: shade=True draws a density image, not markers, so {channel}= "
                "does not apply; drop it (or drop shade=)"
            )
    agg = opts.pop("agg", "count")
    _resolve_agg(agg, has_values=column is not None)
    if column is not None and agg == "count":
        raise ValueError(
            f"{_POINTS_CALLER}: shade=True with agg='count' counts points and ignores "
            f"column={column!r}; pass a value reduction (agg='mean', 'sum', 'min', 'max', 'std' or "
            "'var') to aggregate the column, or drop column="
        )
    if cmap is not None:
        opts["cmap"] = cmap
    if opacity is not None:
        opts["alpha"] = opacity
    return LayerRecord(
        "points",
        source=features,
        name=name,
        visible=visible,
        symbology=Symbology(
            props={
                "via": "shade",
                "column": column,
                "agg": agg,
                "width": int(opts.pop("shade_width", DEFAULT_SHADE_WIDTH)),
                "height": int(opts.pop("shade_height", DEFAULT_SHADE_HEIGHT)),
                "scale": opts.pop("scale", None),
            }
        ),
        opts=opts,
    )


def _skips_off_limb(builder: Callable) -> Callable:
    """Wrap a vector builder so data the display CRS cannot place skips the layer instead of raising (#257).

    The builder itself no longer reprojects: it records the layer, and the drawer that replays the record
    does the warp (in :meth:`VectorMixin._vector_input`) and the drawing. So the `OffLimbError` comes up
    out of the drawer, through :meth:`~digitalearth.static.core.scene.Scene._draw` — which has already dropped
    the layer from the description — and is answered here, one wrapper for the whole call. The raster
    builders answer the same error inline (``except OffLimbError: self._skipped_off_limb(kind)``), because
    each of them reaches its drawer at its own point in its own body.

    Args:
        builder: A vector layer method whose drawer reprojects through
            :func:`~digitalearth.base.crs.reproject`.

    Returns:
        The same method, with an off-limb reprojection turned into a skipped layer — or, under
        ``strict=True``, into an :class:`~digitalearth.base.crs.OffLimbError` naming the layer.

        **A skip hands back the map**, as the builder itself now does (ST-20): every method this wraps
        returns ``Self``, so answering a skip with ``None`` would have made a chain break on exactly the
        data that is hardest to notice — a layer the display CRS could not place. A skipped layer is read
        off the figure instead, by its absence from `Map.layer_ids` — measured, a skipped `field` leaves
        `layer_ids` empty and `Map.artist("far")` then raises
        `KeyError: "no layer 'far' on this figure; its layers are []"`. That is the public reading; the
        renderer's own `drawn` mapping says the same thing but is reached through the private
        `_renderer`, so it is not the handle to document.
    """

    @wraps(builder)
    def guarded(self: Any, *args: Any, **kwargs: Any) -> Any:
        """Run the builder, answering an off-limb reprojection with a skipped layer.

        Args:
            self: The composed ``Map`` the builder is bound to.
            *args: The builder's positional arguments.
            **kwargs: The builder's keyword arguments.

        Returns:
            Whatever the builder returns — the map, for every builder this wraps — and the map as well
            when the layer was skipped, so a chain survives an off-limb layer.

        Raises:
            OffLimbError: when the map was built with ``strict=True``.
        """
        try:
            return builder(self, *args, **kwargs)
        except OffLimbError:
            self._skipped_off_limb(builder.__name__)
            return self

    return guarded


def _point_colours(
    fc: Any, src: Any, layer: LayerSpec, opts: dict[str, Any]
) -> tuple[np.ndarray | None, str | None]:
    """Return what colours the points of a layer: a value for each, or one colour for all.

    Args:
        fc: The points, in the display CRS.
        src: The same points as a source, which knows the number the collection carries.
        layer: The layer's description.
        opts: The glyph options, changed in place: one colour under `color` moves to `flat_color`, and its own
            opacity to `alpha` unless the caller gave one. It is dropped where a column colours the points.

    Returns:
        The values and the name of the field they are of, or `None` twice where nothing varies.

    Raises:
        KeyError: when the points have no such column.
        ValueError: when a ramp is asked for over a column of text, or a scaling over no values.
    """
    constant = _constant_colour(opts.get("color"), _POINTS_CALLER, "point")
    if constant is not None:
        del opts["color"]  # the glyph reads its `color` as a scaling of the values
    column = layer.symbology.props.get("column")
    if column is not None:
        # The caller named the column to colour by, so it decides the values rather than the collection's
        # own auto-detected numeric field — the Core `column` keyword (#332).
        _require_column(fc, column, "column", _POINTS_CALLER)
        # Not coerced to float: a categorical column is nominal (strings, region codes), and float-coercing
        # it crashed `draw_scatter` with "could not convert string to float" before cleopatra ever saw it.
        # Read untyped exactly as `choropleth`/`polygons` do, so a non-numeric category classifies here too;
        # a numeric column a continuous/graduated scheme needs still arrives as numbers (#332).
        values: np.ndarray | None = np.asarray(fc[column])
        color_field: str | None = column
        # A continuous/graduated ramp needs numbers; only the categorical fill reads the strings. Refuse a
        # text column by name here rather than let it die inside cleopatra's numeric path (#332).
        if not _is_categorical_scheme(opts.get("scheme")):
            _require_numeric_ramp(values, column, _POINTS_CALLER)
    elif constant is not None:
        # One colour for every point (#951), so the collection's own numbers are not read. The glyph draws it with
        # an opacity of its own, so that of a see-through colour goes there.
        values, color_field, opts["flat_color"] = None, None, constant[:7]
        if constant[7:] not in ("", "ff"):  # "none" has no opacity
            opts.setdefault("alpha", int(constant[7:], 16) / 255)
    else:
        values = src.z.values if src.z is not None else None
        color_field = source_field(src)
        if values is None:
            # points colours by the features' own numeric value; with none, a color= Normalize has nothing
            # to scale and was silently dropped (#380). Refuse it by name rather than draw in the default
            # colour.
            _refuse_colour_norm(
                opts.get("color"),
                _POINTS_CALLER,
                "points() colours by the features' own numeric values and this collection carries none; "
                "give them a numeric column to scale, or pass a matplotlib colour for one constant marker "
                "colour.",
            )
    return values, color_field


def draw_scatter(scene: Any, data: Any, layer: LayerSpec) -> DrawnLayer:
    """Draw the point layer a described scatter asks for, through ``cleopatra.ScatterGlyph``.

    Args:
        scene: The map being drawn on.
        data: The pyramids ``FeatureCollection`` the layer draws.
        layer: The layer's description.

    Returns:
        A :class:`~digitalearth.static.render.renderer.DrawnLayer` holding the scatter ``PathCollection``.

    Raises:
        OffLimbError: when the warp places none of the geometry in the display CRS.
        ValueError: when the collection is empty.
    """
    opts = drawing_style(scene, layer)
    # empty-guard; any geometry (centroid fallback) OK
    fc = scene._vector_input(data, name="points")
    src = get_source(fc)
    values, color_field = _point_colours(fc, src, layer, opts)
    size_column = layer.symbology.props.get("size_column")
    if size_column is not None:
        _require_column(fc, size_column, "size_column", _POINTS_CALLER)
    sizes = (
        np.asarray(fc[size_column], dtype=float) if size_column is not None else None
    )
    # A categorical column is coloured and keyed exactly as `choropleth` does — through the shared
    # `_categorical_fill` (#332). `add_colorbar` then defaults to True for a categorical layer, so the glyph
    # draws its own swatch legend: that legend is what `Scene._record_class_edges` reads the layer as
    # categorical from, and so suppresses the misleading class-code edges (`[-0.5, 0.5, 1.5]`) a categorical
    # scatter used to record on `last_breaks`. A continuous or graduated scatter keeps add_colorbar False —
    # the Scene owns its aggregated colorbar.
    values, categorical = _categorical_fill(opts, values)
    opts.setdefault("add_colorbar", categorical)
    # scheme/k -> plot() classify group; the `size` channel -> the glyph's own `point_size`.
    plot_style = relocate_flat_style(opts, folds_marker_size=True)
    glyph = ScatterGlyph(
        src.x.values,
        src.y.values,
        values=values,
        sizes=sizes,
        ax=scene.ax,
        fig=scene.fig,
        **opts,
    )
    drawn = scene._render_glyph(glyph, artist="plot", **plot_style)
    # The column the values came from — the named one, or the field `get_source` auto-detected. A
    # collection with none draws uniform markers and the glyph carries no value array, so no colour
    # encoding is published for it.
    return drawn.colored_by(color_field)


#: How see-through a shape on the ground is unless the caller says, so that shapes that overlap can be told apart.
_FOOTPRINT_ALPHA = 0.5

#: The colour of markers that nothing colours, which shapes on the ground share.
_PLAIN_POINT_COLOR = "#1f77b4"


def _ground_rings(
    scene: Any, data: Any, size: GroundSize
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Return the shape around each point as a line in the display CRS.

    Args:
        scene: The map being drawn on.
        data: The points, as given.
        size: Their size on the ground.

    Returns:
        The number of the row each shape is of, and its line. A shape the display CRS cannot place whole is left out,
        and one over the edge of the world stays in one piece.
    """
    from digitalearth.static.builders.decoration import (
        _continuous_ring,
        _projected_rings,
    )

    points = FeatureCollection(reproject(data, 4326))
    (there,) = np.nonzero(~points.geometry.is_empty.to_numpy())
    if not there.size:
        return there, []
    points = FeatureCollection(points.iloc[there])
    rows, lines = size.outlines(points)
    lons = points.geometry.x.to_numpy()[rows]
    if same_crs(scene.crs, 4326):
        rings = [_continuous_ring(line, lon) for line, lon in zip(lines, lons)]
    else:
        lats = points.geometry.y.to_numpy()[rows]
        rings = _projected_rings(scene, lines, lons, lats)
    kept = [i for i, ring in enumerate(rings) if np.isfinite(ring).all()]
    return there[rows[kept]], [rings[i] for i in kept]


def draw_footprint(scene: Any, data: Any, layer: LayerSpec) -> DrawnLayer:
    """Draw points at their size on the ground: a circle, an ellipse or a rectangle around each.

    Args:
        scene: The map being drawn on.
        data: The pyramids `FeatureCollection` of points the layer draws.
        layer: The layer's description, which says how large they are.

    Returns:
        A :class:`~digitalearth.static.render.renderer.DrawnLayer` holding the `PolyCollection`.

    Raises:
        OffLimbError: when the display CRS places none of the points, or none of the shapes whole.
        KeyError: when the points have no column of the name given for the radius or the colour.
        ValueError: when the collection is empty or holds anything but points, when the column of the radius holds
            text, or when no point has a radius.
    """
    opts = drawing_style(scene, layer)
    size = ground_size(layer.symbology.props)
    fc = scene._vector_input(
        data, geom_types=("Point",), name="points", geom_label="point"
    )
    if isinstance(size, GroundRadius) and isinstance(size.metres, str):
        _numeric_column(fc, size.metres, "size", _POINTS_CALLER)
    values, color_field = _point_colours(fc, get_source(fc), layer, opts)
    opts.setdefault("alpha", _FOOTPRINT_ALPHA)
    flat = opts.pop("flat_color", _PLAIN_POINT_COLOR)
    rows, rings = _ground_rings(scene, data, size)
    if not rings:
        raise OffLimbError(f"{scene.crs!r} shows none of the points' shapes whole")
    if values is not None:
        # Over every point, as `choropleth` does: one the map does not show still counts for the classes.
        _classify_features(opts, values)
        drawn = scene._polygon_layer(rings, values[rows], **opts)
        return drawn.colored_by(color_field)
    glyph = PolygonGlyph(rings, facecolor=flat, ax=scene.ax, fig=scene.fig, **opts)
    return scene._render_glyph(glyph, artist="plot")


def draw_shaded_points(scene: Any, data: Any, layer: LayerSpec) -> DrawnLayer:
    """Draw a point layer as a big-data density image (PAR-H3), through datashader + ``ArrayGlyph``.

    The ``shade=True`` recipe for ``points``: instead of one ``ScatterGlyph`` marker per point, the points are
    aggregated into a pixel grid (:func:`~digitalearth.static.render.datashade.shade_points`) and that grid is
    drawn as an image at the point cloud's own bounds, colour-mapped like a field — so it keeps a ``cmap``, a
    colorbar and a ``scale="log"`` norm. The aggregation canvas is framed to exactly the point bounds, which
    are passed as both the datashader range and the image ``extent``, so the shaded image lands on the points.

    Args:
        scene: The map being drawn on.
        data: The pyramids ``FeatureCollection`` the layer draws.
        layer: The layer's description — ``via="shade"``, carrying the ``agg``/``width``/``height``/``scale``
            and optional ``column`` props the builder recorded.

    Returns:
        A :class:`~digitalearth.static.render.renderer.DrawnLayer` holding the image mappable.

    Raises:
        OffLimbError: when the warp places none of the geometry in the display CRS.
        KeyError: when ``column`` names no feature attribute (from :func:`_require_column`).
        ValueError: when ``column`` names a non-numeric attribute for a value reduction (a count ignores the
            column and never reaches this). An empty collection is refused earlier, by ``_vector_input``.
    """
    # Imported inside the drawer to reuse the field path's SMF-3 scale-norm helper without a module-level
    # dependency on the raster builder (which does not import this module, so this keeps the one-way edge).
    from digitalearth.static.builders.raster import _apply_scale_norm

    props = thawed_value(dict(layer.symbology.props))
    opts = drawing_style(scene, layer)
    # _vector_input refuses an empty collection ("points got an empty FeatureCollection"), so x/y are
    # non-empty here and np.nanmin/nanmax below always have a value.
    fc = scene._vector_input(data, name="points")
    src = get_source(fc)
    x = np.asarray(src.x.values, dtype=float)
    y = np.asarray(src.y.values, dtype=float)
    column = props.get("column")
    values: np.ndarray | None = None
    if column is not None:
        _require_column(fc, column, "column", _POINTS_CALLER)
        raw = np.asarray(fc[column])
        if raw.dtype.kind not in "biufc":
            # A value reduction aggregates numbers; a string column coerced to float died with a bare
            # "could not convert string to float", naming neither the call nor the column — the same gap
            # draw_scatter closes with _require_numeric_ramp (review R2-M1). count never reaches here (the
            # builder refuses column= with count), so the remedy points at agg, not scheme="categorical".
            raise ValueError(
                f"{_POINTS_CALLER}: a shade value reduction aggregates numbers, but column={column!r} holds "
                f"{raw.dtype} values that are not numbers; name a numeric column, or use the default "
                "agg='count'"
            )
        values = raw.astype(float)
    xmin, xmax = float(np.nanmin(x)), float(np.nanmax(x))
    ymin, ymax = float(np.nanmin(y)), float(np.nanmax(y))
    grid = shade_points(
        x,
        y,
        values=values,
        agg=props.get("agg", "count"),
        width=props.get("width", DEFAULT_SHADE_WIDTH),
        height=props.get("height", DEFAULT_SHADE_HEIGHT),
        x_range=(xmin, xmax),
        y_range=(ymin, ymax),
    )
    # The same SMF-3 scale= norm the field path builds, so a shaded density takes scale="log" too.
    _apply_scale_norm(opts, props)
    # cleopatra honours `extent` for imshow in bbox order [xmin, ymin, xmax, ymax] — the point bounds the
    # canvas was framed to, so the image covers exactly the aggregated data.
    plot_style = relocate_flat_style(opts)
    glyph = ArrayGlyph(
        grid,
        exclude_value=[float("nan")],
        ax=scene.ax,
        fig=scene.fig,
        extent=[xmin, ymin, xmax, ymax],
        **opts,
    )
    drawn = scene._render_glyph(glyph, kind="imshow", add_colorbar=False, **plot_style)
    # Count has no source column; a density field names the colour so the Scene's colorbar can label it.
    return drawn.colored_by(column if column is not None else COUNT_FIELD)


#: How many pixels a point is, on a screen of 96 dots per inch.
_POINT = 96 / 72

#: What a style file calls the shapes each matplotlib collection draws.
_STYLE_ARTISTS = {
    "point": PathCollection,
    "line": LineCollection,
    "polygon": PolyCollection,
}

#: The kinds a style file can describe.
_STYLED_KINDS = frozenset({"points", "lines", "polygons", "choropleth"})


def _plain_style(artist: Any, shape: str, look: dict[str, Any]) -> LayerStyle:
    """Return the style of a collection drawn in one colour.

    Args:
        artist: The matplotlib collection.
        shape: What a style file calls its features.
        look: What :func:`_artist_look` read of it.

    Returns:
        The style. Polygons without a fill take the colour of their outline, and are clear. So is a layer drawn
        without any colour.
    """
    edges, faces = artist.get_edgecolor(), artist.get_facecolor()
    drawn = edges if shape == "line" or not len(faces) else faces
    if not len(drawn) or (shape == "polygon" and not len(faces)):
        look = {**look, "opacity": 0.0}
    one = StyleClass(to_hex(drawn[0]) if len(drawn) else "#808080")
    return LayerStyle(shape, (one,), **look)


def _artist_look(artist: Any, shape: str) -> dict[str, Any]:
    """Return what every feature of a drawn collection shares, in the terms of a style file.

    Args:
        artist: The matplotlib collection.
        shape: What a style file calls its features.

    Returns:
        The opacity, the outline, the width and, for markers, the size. The figure measures in points and a style file
        in pixels.
    """
    edges, widths = artist.get_edgecolor(), artist.get_linewidths()
    alpha = artist.get_alpha()
    # A marker's edge is its own colour unless the caller gave it one.
    own = shape == "point" and np.array_equal(edges[:1], artist.get_facecolor()[:1])
    lined = shape != "line" and len(edges) > 0 and not own
    look: dict[str, Any] = {
        "opacity": 1.0 if alpha is None else float(alpha),
        "outline_color": to_hex(edges[0]) if lined else None,
        "width": float(widths[0]) * _POINT if len(widths) else 1.0,
    }
    if shape == "point":
        look["size"] = float(np.sqrt(artist.get_sizes()[0])) * _POINT
    return look


def _labelled_features(features: Any, crs: Any) -> Any:
    """Return the features with a CRS to reproject from, settling ``labels(crs=)`` against their own.

    ``crs=`` is the one Core keyword for ``labels`` whose meaning differs per tier, because what it could
    possibly name differs: the web tier places labels in EPSG:4326 and so has no use for it at all, while here
    the coordinates come out of the geometry and pyramids reprojects them from whatever the collection
    declares. So it has exactly one job — to say what a collection declaring **nothing** is measured in, which
    is the case ``to_crs`` refuses outright ("Cannot transform naive geometries"). A naive frame is an ordinary
    thing to hold: coordinates read out of a CSV, or a frame built inline.

    It is never quietly ignored. Against a collection that declares its own CRS it either agrees — the same
    system, however spelled — or it is refused, because two different answers to "where is this" cannot both
    be acted on.

    Args:
        features: The collection the labels are read from, as the layer recorded it.
        crs: What the call named, in the description's spelling, or `None`.

    Returns:
        `features` itself when it declares a CRS, and a copy carrying `crs` when it does not. ``set_crs``
        returns a new frame rather than mutating, so the caller's own object is never re-labelled underneath
        them.

    Raises:
        ValueError: when the collection declares no CRS and the call named none, or when the two name
            different systems.
    """
    own = getattr(features, "crs", None)
    if own is None:
        if crs is None:
            raise ValueError(
                f"{_LABELS_CALLER} cannot place features that declare no CRS: name the one their coordinates "
                "are measured in with crs=, or set one on the collection"
            )
        return features.set_crs(crs)
    if crs is not None and not same_crs(own, crs):
        # In the description's spelling rather than `repr`: a pyproj CRS reprs as its whole multi-line WKT
        # block, which buries the one fact the message is about.
        declared = crs_to_json(own, "the features' CRS")
        raise ValueError(
            f"{_LABELS_CALLER} was given crs={crs!r} for features that already declare a different CRS "
            f"({declared!r}); drop crs= to use theirs, or reproject the collection first"
        )
    return features


def _label_text(features: Any, column: str) -> np.ndarray:
    """Return one label string per feature, refusing a column the features do not carry.

    Args:
        features: The collection, already placed.
        column: The attribute the labels are read from.

    Returns:
        An object array of strings, index-aligned with the features so
        :meth:`~digitalearth.base.points.PointArrays.finite` can filter it alongside the coordinates. A
        **missing** value becomes the empty string, which the drawer then draws no artist for: a null is
        absent data rather than the text ``"None"``, and this is the same reading a MapLibre expression gives
        a missing property.

    Raises:
        KeyError: from :func:`_require_column`, naming the column and listing the ones the features do have
            — the message the web tier's `labels` already gives, because an expression over a column nobody
            has renders an empty map with nothing to explain it.
    """
    _require_column(features, column, "column", _LABELS_CALLER)
    return np.asarray(
        ["" if is_null(value) else str(value) for value in features[column]],
        dtype=object,
    )


def _label_style(scene: Any, layer: LayerSpec, props: dict) -> dict:
    """Return the ``Axes.annotate`` keywords one label is drawn with.

    Args:
        scene: The map being drawn on, for the caller's held keywords.
        layer: The layer's description.
        props: Its recorded properties, holding the four style values and the offset.

    Returns:
        The style, with the caller's own ``**opts`` underneath it. ``text_size`` and ``color`` are declared
        parameters, so they are *set* rather than defaulted — matplotlib's own spellings of the same two are
        refused at the call, so nothing of the caller's is overwritten here. Alignment is centred on the
        feature unless the caller says otherwise, and the halo is a ``path_effects`` stroke — matplotlib's
        equivalent of MapLibre's text halo, and the reason the two tiers can share the keyword names. A
        caller's own ``path_effects`` wins, and ``halo_width=0`` asks for none.
    """
    style = drawing_style(scene, layer)
    style.setdefault("ha", "center")
    style.setdefault("va", "center")
    style["fontsize"] = props["text_size"]
    style["color"] = readable_color(props["color"], DEFAULT_LABEL_COLOR)
    if props["halo_width"] > 0:
        edge = readable_color(props["halo_color"], DEFAULT_LABEL_HALO_COLOR)
        style.setdefault(
            "path_effects", [withStroke(linewidth=props["halo_width"], foreground=edge)]
        )
    return style


def _label_offset_points(props: dict) -> tuple[float, float]:
    """Return the recorded offset as the ``(dx, dy)`` in **points** matplotlib places text by.

    MapLibre's ``text-offset`` is in **ems** — multiples of the text size — and its y axis points *down* the
    screen, which is why ``(0, -1.2)`` lifts a label off its point there. matplotlib's ``"offset points"``
    are absolute and its y axis points up. Both differences are resolved here, so one ``offset=(0, -1.2)``
    lifts the label on either tier by the same fraction of its own size.

    Args:
        props: The layer's recorded properties, holding ``offset`` and ``text_size``.

    Returns:
        ``(dx, dy)`` in typographic points; ``(0.0, 0.0)`` when the call named no offset.
    """
    offset = props["offset"]
    if offset is None:
        return 0.0, 0.0
    size = float(props["text_size"])
    return float(offset[0]) * size, -float(offset[1]) * size


def draw_labels(scene: Any, data: Any, layer: LayerSpec) -> DrawnLayer | None:
    """Draw one text label per feature, from the column a described layer names.

    The third member of this tier's text family: :func:`~digitalearth.static.builders.decoration.draw_text` places
    one string at one coordinate and ``draw_annotate`` points at one, while this reads a string per feature out
    of an attribute. It draws through ``Axes.annotate`` rather than ``Axes.text`` because the offset is a
    text-relative one, which only ``annotate``'s ``"offset points"`` expresses.

    Unlike those two, the layer's **name is not read as a font family**. They keep that reading because the
    artist constructor they call takes ``name=`` as an alias of the family, so a builder had to decide whether
    a layer's name shadowed the font; nothing here passes a name to an artist, so there is nothing to
    reconcile and the font is chosen with ``fontname=``/``fontfamily=`` like any other style.

    Args:
        scene: The map being drawn on.
        data: The pyramids ``FeatureCollection`` the layer draws.
        layer: The layer's description.

    Returns:
        A :class:`~digitalearth.static.render.renderer.DrawnLayer` holding the ``Annotation`` of every label drawn —
        one layer however many there are, as a limb-split coastline is one layer — or ``None`` when no label
        survived: every feature on the far side of a globe, or every value in the column missing. That is a
        layer that was not drawn rather than an empty one, which is what :meth:`Scene._draw` drops again.

    Raises:
        KeyError: when the features carry no such column (see :func:`_label_text`).
        OffLimbError: when the warp places none of the geometry in the display CRS. The builder is wrapped
            with :func:`_skips_off_limb`, so a caller sees a skipped layer — or, under ``strict``, the error.
        ValueError: when the features declare no CRS and the call named none, or named a different one (see
            :func:`_labelled_features`); when the collection is empty; or when the description names no column.
    """
    props = dict(layer.symbology.props)
    needed_props(layer, props, "column")
    # Another tier names neither the CRS nor an offset, and the interactive one no style.
    props = {"crs": None, "offset": None, **props, **text_style(props)}
    placed = _labelled_features(data, props["crs"])
    features = scene._vector_input(placed, name="labels")
    points = PointArrays.from_features(features, centroids=True)
    # `finite` drops the points a clipped display CRS placed nowhere and takes the aligned text with them, so
    # a label never ends up on another feature's coordinates. It types its aligned arrays as optional — a
    # `None` in, a `None` out — and this one is never `None`, so the name it comes back under is its own.
    kept, (labelled,) = points.finite(_label_text(features, props["column"]))
    style = _label_style(scene, layer, props)
    dx, dy = _label_offset_points(props)
    drawn = [
        scene.ax.annotate(
            label,
            xy=(x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            **style,
        )
        # Spelled `is None` rather than `or`: a numpy array has no truth value, and `labelled or ()` would
        # raise about an ambiguous one instead of passing the array through.
        for x, y, label in zip(kept.x, kept.y, () if labelled is None else labelled)
        if label != ""
    ]
    return DrawnLayer(artist=drawn, artists=tuple(drawn)) if drawn else None


def draw_grid_points(scene: Any, data: Any, layer: LayerSpec) -> DrawnLayer:
    """Draw a raster's cell centres as points coloured by value (pyramids ``to_xyz`` -> ``ScatterGlyph``).

    Args:
        scene: The map being drawn on.
        data: The pyramids ``Dataset`` the layer draws.
        layer: The layer's description.

    Returns:
        A :class:`~digitalearth.static.render.renderer.DrawnLayer` holding the scatter ``PathCollection``.

    Raises:
        OffLimbError: when the data lies entirely outside what the display CRS shows.
    """
    opts = drawing_style(scene, layer)
    xyz = scene._reproject(data).io.to_xyz()
    opts.setdefault("add_colorbar", False)  # the Scene owns the aggregated colorbar
    # This folds the `size` channel onto the constructor keyword cleopatra takes.
    plot_style = relocate_flat_style(opts, folds_marker_size=True)
    glyph = ScatterGlyph(
        xyz.iloc[:, 0].to_numpy(),
        xyz.iloc[:, 1].to_numpy(),
        values=xyz.iloc[:, 2].to_numpy(),
        ax=scene.ax,
        fig=scene.fig,
        **opts,
    )
    drawn = scene._render_glyph(glyph, artist="plot", **plot_style)
    # `to_xyz` reads the first band, so that is the band the points are coloured by.
    return drawn.colored_by(source_field(data))


def draw_grid_cells(scene: Any, data: Any, layer: LayerSpec) -> DrawnLayer:
    """Draw a raster's cells as value-coloured polygons (pyramids ``to_geodataframe`` -> ``PolygonGlyph``).

    Args:
        scene: The map being drawn on.
        data: The pyramids ``Dataset`` the layer draws.
        layer: The layer's description.

    Returns:
        A :class:`~digitalearth.static.render.renderer.DrawnLayer` holding the ``PolyCollection``.

    Raises:
        OffLimbError: when the data lies entirely outside what the display CRS shows.
    """
    opts = drawing_style(scene, layer)
    ds = scene._reproject(data)
    if ds.epsg is None:
        # Work around pyramids#979: per-cell polygonisation labels the returned frame with `ds.epsg` and
        # raises on `None` (pyramids >=0.47 no longer fabricates EPSG:4326 for a CRS with no authority — e.g.
        # an orthographic globe). We read only the cell geometry, in display-CRS coordinates computed from the
        # geotransform, so the authority code is cosmetic; give the transient reprojected copy a placeholder
        # EPSG (coordinates are untouched) so the call runs. Drop this once pyramids#979 ships.
        ds.epsg = 4326
    # pyramids 0.71 replaced `get_cell_polygons()` with `to_geodataframe(geometry="polygon", values=False)`,
    # which returns the same one-polygon-per-cell footprints (no value column), as a FeatureCollection.
    polygons = [
        np.asarray(g.exterior.coords)
        for g in ds.vector.to_geodataframe(geometry="polygon", values=False).geometry
    ]
    # 1-based band, nodata -> NaN (shared helper)
    values = read_masked_band(ds, layer.symbology.props["band"]).ravel()
    # drop far-side cells on a globe
    polygons, values = scene._finite_polygons(polygons, values)
    drawn = scene._polygon_layer(polygons, values, **opts)
    return drawn.colored_by(source_field(data, layer.symbology.props["band"]))


def draw_uv_field(scene: Any, data: Any, layer: LayerSpec) -> DrawnLayer:
    """Draw the u/v field a described arrow, barb or streamline layer asks for (``cleopatra.VectorGlyph``).

    Args:
        scene: The map being drawn on.
        data: The ``(u_dataset, v_dataset)`` pair the layer draws — neither component draws the field on
            its own, which is why the pair is the layer's one source.
        layer: The layer's description.

    Returns:
        A :class:`~digitalearth.static.render.renderer.DrawnLayer` holding the vector mappable.

    Raises:
        OffLimbError: when the data lies entirely outside what the display CRS shows.
    """
    props = dict(layer.symbology.props)
    kind = props["via"]
    opts = drawing_style(scene, layer)
    u_dataset, v_dataset = data
    u_band, v_band = component_bands(props["band"])
    su = scene._prepare(u_dataset, u_band)
    sv = scene._prepare(v_dataset, v_band)
    xs, ys = su.x.values, su.y.values
    u, v = su.z.values, sv.z.values
    # streamplot (and a tidy grid generally) needs strictly increasing axes; raster y runs north->south,
    # so flip any descending axis and its data columns/rows to match.
    if xs[0] > xs[-1]:
        xs, u, v = xs[::-1], u[:, ::-1], v[:, ::-1]
    if ys[0] > ys[-1]:
        ys, u, v = ys[::-1], u[::-1, :], v[::-1, :]
    x_grid, y_grid = np.meshgrid(xs, ys)
    opts.setdefault("add_colorbar", False)  # the Scene owns the aggregated colorbar
    plot_style = relocate_flat_style(opts)
    glyph = VectorGlyph(x_grid, y_grid, u, v, ax=scene.ax, fig=scene.fig, **opts)
    drawn = scene._render_glyph(glyph, artist="plot", kind=kind, **plot_style)
    scene._last_vector = (drawn.glyph, drawn.artist, kind)  # remembered for quiverkey()
    # A u/v field has no column: the arrows are coloured by the vector's magnitude, computed from the pair.
    return drawn.colored_by(MAGNITUDE_FIELD)


def _placeable_triangles(
    triangles: np.ndarray, x: np.ndarray, y: np.ndarray
) -> np.ndarray:
    """Which triangles have all three of their nodes placeable in the display CRS.

    Scattered input can simply drop the points a projection could not place, because the triangulation is
    built afterwards. A mesh cannot: its triangles are **node indices**, so removing a node renumbers
    every triangle that referenced a later one. The nodes are therefore left as they are and the affected
    triangles are dropped instead, which keeps the indices meaning what the mesh said they meant.

    Args:
        triangles: The ``(n_triangles, 3)`` node indices.
        x: The node x coordinates in the display CRS, non-finite where a node could not be placed.
        y: The node y coordinates in the display CRS.

    Returns:
        np.ndarray: a boolean mask over the triangles, ``True`` where all three nodes are finite.

    Examples:
        - A triangle leaning on an unplaceable node is dropped, and the rest keep their node numbering:
            ```python
            >>> import numpy as np
            >>> from digitalearth.static.builders.vector import _placeable_triangles
            >>> triangles = np.array([[0, 1, 2], [1, 3, 2]])
            >>> x = np.array([0.0, 1.0, 0.5, np.inf])
            >>> _placeable_triangles(triangles, x, np.zeros(4)).tolist()
            [True, False]

            ```
        - With every node placeable the whole mesh is kept:
            ```python
            >>> import numpy as np
            >>> from digitalearth.static.builders.vector import _placeable_triangles
            >>> triangles = np.array([[0, 1, 2], [1, 3, 2]])
            >>> x = np.array([0.0, 1.0, 0.5, 1.5])
            >>> _placeable_triangles(triangles, x, np.zeros(4)).all()
            np.True_

            ```
    """
    finite = np.isfinite(x) & np.isfinite(y)
    return finite[triangles].all(axis=1)


def _compacted_nodes(triangles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return which nodes the triangles still reference, and the triangles renumbered onto them.

    Filtering triangles keeps the *indices* valid but leaves the dropped nodes in the coordinate arrays, and
    matplotlib reads the extent from **all** of them. One node at infinity then poisons the data limits: the
    surviving triangles are drawn correctly and framed in a view about a tenth of a unit wide, which reads as
    a blank figure. Compacting removes the unreferenced nodes, so the extent is computed over exactly the
    nodes that are drawn.

    The surviving indices are **returned rather than applied**, because more than the coordinates are keyed
    by node: a node-located variable is too. Compacting ``x``/``y`` while leaving such values at their
    original length pointed the renumbered indices into the wrong array, which drew the wrong colours
    without a word (round-2 H1).

    Args:
        triangles: The surviving ``(n_triangles, 3)`` node indices.

    Returns:
        tuple: the indices of the referenced nodes, in order, and the triangles renumbered onto them.

    Examples:
        - The unreferenced third node is not in the answer, and the triangle is renumbered onto the rest:
            ```python
            >>> import numpy as np
            >>> from digitalearth.static.builders.vector import _compacted_nodes
            >>> used, triangles = _compacted_nodes(np.array([[0, 1, 2]]))
            >>> used.tolist()
            [0, 1, 2]
            >>> triangles.tolist()
            [[0, 1, 2]]

            ```
        - Dropping a node in the middle shifts the ones after it, which is what every per-node array has
          to follow:
            ```python
            >>> import numpy as np
            >>> from digitalearth.static.builders.vector import _compacted_nodes
            >>> used, triangles = _compacted_nodes(np.array([[2, 3, 4]]))
            >>> used.tolist()
            [2, 3, 4]
            >>> triangles.tolist()
            [[0, 1, 2]]

            ```
    """
    used, renumbered = np.unique(triangles, return_inverse=True)
    return used, renumbered.reshape(triangles.shape)


@dataclass(frozen=True)
class _TriInput:
    """What a triangulated render draws: the coordinates, the values, and how they are connected.

    These six are born together in :meth:`VectorMixin._unstructured`, travel together into the glyph and
    die together when the layer is drawn, which is what makes them one object rather than a six-tuple
    threaded through a drawer — the house idiom ``PointArrays`` and ``BandClasses`` already follow. The
    behaviour that touches nothing else lives here with them: refusing a render the values cannot feed,
    triangulating, and reducing the values to one per face.

    Attributes:
        x: Node (or point) x coordinates in the display CRS.
        y: Node (or point) y coordinates.
        z: The values — one per node, or one per triangle when ``location`` is ``"face"``.
        field: The name the values are known by, for the layer's colour encoding.
        triangles: The connectivity, or ``None`` for scattered input that must be triangulated here.
        location: ``"node"`` or ``"face"`` — which of the two ``z`` is aligned with.
    """

    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    field: Any
    triangles: np.ndarray | None
    location: str

    def refuse_unless_drawable(self, kind: str) -> None:
        """Refuse a render these values cannot feed, before anything is placed or drawn.

        Asked first, so a face-located mesh handed to a contour render is told the truth. Checked after the
        placement instead, an off-limb mesh reached the generic off-limb warning and the caller was told
        their data was outside the view when the real answer was that contours need node values (review L5).

        Args:
            kind: The render the layer asks for.

        Raises:
            ValueError: when ``kind`` interpolates between node values and the values sit on the faces.
        """
        if kind != "tripcolor" and self.location == "face":
            raise ValueError(
                f"{kind}() interpolates between values at the nodes, but this mesh's values sit on its "
                f"faces; draw it with tripcolor(), which shades each face"
            )

    def triangulated(self, kind: str, crs: Any) -> "_TriInput":
        """Return this input with a triangulation, placed in the display CRS.

        Scattered points are Delaunay-triangulated after the ones a projection could not place are dropped.
        A mesh keeps its **own** connectivity: its nodes are indices, so the unplaceable *triangles* go and
        the nodes are then compacted, which keeps the indices valid and the extent finite.

        Args:
            kind: The render the layer asks for, named in any refusal.
            crs: The display CRS, named in any refusal.

        Returns:
            _TriInput: the same values with ``triangles`` filled in.

        Raises:
            ValueError: when fewer than three points were supplied, which no projection can fix.
            OffLimbError: when too little survives the warp to draw — too few points to triangulate, or no
                triangle keeping all three of its nodes.
        """
        from matplotlib.tri import Triangulation

        x, y, z = np.asarray(self.x), np.asarray(self.y), np.asarray(self.z)
        if self.triangles is None:
            # drop far-side points on a globe (Triangulation needs finite)
            finite = np.isfinite(x) & np.isfinite(y)
            supplied = x.size
            x, y, z = x[finite], y[finite], z[finite]
            if x.size < 3:
                if supplied < 3:
                    # Never enough points to triangulate, whatever the projection — a caller error, and
                    # the accurate complaint is the one matplotlib would give.
                    raise ValueError(
                        f"{kind}() needs at least three points to triangulate, got {supplied}"
                    )
                raise OffLimbError(
                    f"{kind}: only {x.size} of {supplied} points survive the warp into "
                    f"{crs!r}, which is too few to triangulate"
                )
            return _TriInput(x, y, z, self.field, Triangulation(x, y).triangles, "node")
        triangles = np.asarray(self.triangles)
        keep = _placeable_triangles(triangles, x, y)
        if not keep.any():
            # Logged as well as raised: `_tri` answers an OffLimbError with the scene's own generic skip
            # message, so this detail — that it was *every* triangle, and how many — would otherwise be
            # built and thrown away (round-2 N1).
            logger.warning(
                "%s: none of the mesh's %d triangles keep all three nodes in %r",
                kind,
                int(triangles.shape[0]),
                crs,
            )
            raise OffLimbError(
                f"{kind}: none of the mesh's {triangles.shape[0]} triangles keep all three nodes "
                f"in {crs!r}, so there is nothing on the view to draw"
            )
        if not keep.all():
            logger.warning(
                "%s: %d of the mesh's %d triangles fall outside %r and are not drawn",
                kind,
                int((~keep).sum()),
                int(triangles.shape[0]),
                crs,
            )
        if self.location == "face":
            # One value per triangle, so the kept triangles take their own values with them.
            z = z[keep]
        triangles = triangles[keep]
        # Compact after filtering: a dropped node left in `x`/`y` still counts towards the extent, which is
        # how a partly off-limb mesh ended up drawn outside a collapsed view.
        used, triangles = _compacted_nodes(triangles)
        x, y = x[used], y[used]
        if self.location == "node":
            # Keyed by node, so the values follow the nodes they belong to — otherwise the renumbered
            # indices read the original array and the mesh is coloured from the wrong nodes.
            z = z[used]
        return _TriInput(x, y, z, self.field, triangles, self.location)

    def face_values(self) -> np.ndarray:
        """The values as one per triangle, which is what a flat-shaded render colours.

        Returns:
            np.ndarray: ``z`` itself when it already sits on the faces, else the mean of each triangle's
            three node values.
        """
        if self.location == "face":
            return np.asarray(self.z)
        return np.asarray(self.z)[self.triangles].mean(axis=1)


def draw_tri(scene: Any, data: Any, layer: LayerSpec) -> DrawnLayer:
    """Draw the render a described unstructured layer asks for, on its own faces or on a triangulation.

    Two shapes of input reach here and they are triangulated differently:

    * **Scattered** points — a raster's cells or a point ``FeatureCollection`` — carry no connectivity, so
      a Delaunay triangulation is built over them.
    * A **UGRID mesh** carries its own ``face_node_connectivity``, already fan-cut into triangles by
      pyramids. That connectivity is used as given: re-triangulating the nodes would invent faces the mesh
      does not have and paint face-located values onto them.

    Args:
        scene: The map being drawn on.
        data: The pyramids ``Dataset`` (its cells become points), ``FeatureCollection`` or ``MeshDataset``
            the layer draws.
        layer: The layer's description, whose ``via`` names the triangulated render.

    Returns:
        A :class:`~digitalearth.static.render.renderer.DrawnLayer` holding the mappable.

    Raises:
        OffLimbError: when the data lies outside the display CRS, or when enough points were supplied but
            too few of them survive the reprojection to triangulate — a vector warp sends off-view points
            to infinity rather than raising, and losing them all means the same thing as an off-limb
            raster: nothing on the view to draw. For a mesh, when no triangle keeps all three nodes.
        ValueError: when fewer than three points were supplied in the first place, which no projection can
            fix, or when a contour render is asked for a mesh whose values sit on the faces — contours are
            interpolated between node values, which such a mesh does not have.
    """
    kind = layer.symbology.props["via"]
    opts = drawing_style(scene, layer)
    asked = scene._unstructured(
        data, band=scene._layer_keys.get(layer.id, DEFAULT_BAND)
    )
    # Before placing anything: a render the values cannot feed is a caller error, not an empty view.
    asked.refuse_unless_drawable(kind)
    drawing = asked.triangulated(kind, scene.crs)
    glyph = MeshGlyph(
        drawing.x, drawing.y, drawing.triangles, ax=scene.ax, fig=scene.fig
    )
    # cleopatra 0.11.0 exposes the tripcolor/tricontour(f) artist on glyph.im (issue #2).
    if kind == "tripcolor":
        drawn = scene._render_glyph(
            glyph, drawing.face_values(), location="face", colorbar=False, **opts
        )
    else:
        drawn = scene._render_glyph(
            glyph,
            drawing.z,
            location="node",
            filled=(kind == "tricontourf"),
            colorbar=False,
            **opts,
        )
    return drawn.colored_by(drawing.field)


def _foreign_fill(layer: LayerSpec) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return what :func:`draw_choropleth` reads, for a layer that another tier described.

    Args:
        layer: The layer.

    Returns:
        The properties this tier's own builder would have recorded for the same column and classes, and the glyph's
        keywords for the same colours. A colormap the layer does not name is this tier's own.

    Raises:
        ValueError: when the layer does not say which column colours it, naming the layer.
    """
    fill = AreaFill.of(layer)
    scheme = list(fill.scheme) if isinstance(fill.scheme, tuple) else fill.scheme
    opts: dict[str, Any] = {}
    if isinstance(fill.cmap, tuple):
        # Classes are picked at even steps of a colormap, so each gets its own colour, give or take a rounding.
        opts["cmap"] = (
            ListedColormap(fill.cmap) if scheme == "categorical" else blended(fill.cmap)
        )
    elif fill.cmap is not None:
        opts["cmap"] = fill.cmap
    if fill.limits is not None:
        opts["vmin"], opts["vmax"] = fill.limits
    if fill.opacity is not None:
        opts["alpha"] = fill.opacity
    return {"column": fill.column, "scheme": scheme, "k": 5}, opts


def draw_choropleth(scene: Any, data: Any, layer: LayerSpec) -> DrawnLayer:
    """Fill the polygons a described choropleth asks for, coloured by the column it names.

    Args:
        scene: The map being drawn on.
        data: The pyramids ``FeatureCollection`` of polygons the layer draws.
        layer: The layer's description.

    Returns:
        A :class:`~digitalearth.static.render.renderer.DrawnLayer` holding the ``PolyCollection``.

    Raises:
        OffLimbError: when the warp places none of the geometry in the display CRS.
        KeyError: when the data has no such column.
        ValueError: when the collection is empty or holds non-polygon geometry, or when the layer does not say which
            column colours it.
    """
    props = dict(layer.symbology.props)
    if "column" in props:
        opts = drawing_style(scene, layer)
        if props.get("palette") is not None:
            # A scene that does not hold the caller's colormap object still knows its name.
            opts.setdefault("cmap", props["palette"])
    else:
        props, opts = _foreign_fill(layer)
    gdf = scene._vector_input(
        data,
        geom_types=("Polygon", "MultiPolygon"),
        name="choropleth",
        geom_label="polygon",
    )
    _require_column(gdf, props["column"], "column", _CHOROPLETH_CALLER)
    # drop far-side polygons on a globe
    parts = _PolygonParts.of(gdf.geometry).placed()
    values = gdf[props["column"]].to_numpy()
    # A continuous/graduated ramp needs numbers; only the categorical fill reads the strings. Refuse a text
    # column by name, the same way `points` does, rather than crash in cleopatra's numeric path (#332).
    if not _is_categorical_scheme(props["scheme"]):
        _require_numeric_ramp(values, props["column"], _CHOROPLETH_CALLER)
    scheme = props["scheme"]
    if scheme is not None:  # None means a continuous ramp: classify nothing
        opts["scheme"], opts["k"] = scheme, props["k"]
        # Cut the classes over one value per feature, not the per-part repeat, so an area of many parts
        # counts once (#888). Uses the full feature column, as the web tier does, before the far-side drop.
        _classify_features(opts, values)
    return scene._polygon_layer(
        parts.outlines, values[parts.owners], holes=parts.holes, **opts
    )


def draw_greedy(scene: Any, data: Any, layer: LayerSpec) -> DrawnLayer:
    """Fill polygons so that neighbours differ, which is all their colours say.

    pyramids finds the neighbours and gives each area a class. The classes are drawn as categories without their
    legend, and no colour is published for the layer: a key would explain numbers that mean nothing.

    Args:
        scene: The map being drawn on.
        data: The pyramids `FeatureCollection` of polygons the layer draws.
        layer: The layer's description.

    Returns:
        A :class:`~digitalearth.static.render.renderer.DrawnLayer` holding the `PolyCollection`.

    Raises:
        OffLimbError: when the warp places none of the geometry in the display CRS.
        ValueError: when the collection is empty or holds non-polygon geometry.
    """
    gdf = scene._vector_input(
        data,
        geom_types=("Polygon", "MultiPolygon"),
        name="polygons",
        geom_label="polygon",
    )
    # Coloured as given and not as drawn: on a globe, neighbours can lie on the far side.
    areas = FeatureCollection(data)
    shaped = ~areas.geometry.is_empty.to_numpy()
    classes = np.zeros(len(areas), dtype=int)
    classes[shaped] = FeatureCollection(areas[shaped]).greedy_colors()
    parts = _PolygonParts.of(gdf.geometry).placed()
    opts = {"add_colorbar": False, **drawing_style(scene, layer)}
    palette = layer.symbology.props.get("palette")
    if palette is not None:
        # A scene that does not hold the caller's colormap object still knows its name.
        opts.setdefault("cmap", palette)
    drawn = scene._polygon_layer(
        parts.outlines,
        classes[parts.owners],
        holes=parts.holes,
        **{**opts, "scheme": "categorical"},
    )
    # Stated, so that the numbers of the classes are not taken for the edges of a scheme.
    shown = np.unique(classes[parts.owners]).tolist()
    colors = [to_hex(drawn.artist.to_rgba(code)) for code in range(len(shown))]
    # `replace` is typed as "some dataclass"; see `DrawnLayer.colored_by`.
    return cast("DrawnLayer", replace(drawn, scale=Scale.categorical(shown, colors)))


def draw_shapes(scene: Any, data: Any, layer: LayerSpec) -> DrawnLayer:
    """Draw the polygon outlines a described shapes layer asks for, without fill.

    Args:
        scene: The map being drawn on.
        data: The pyramids ``FeatureCollection`` of polygons the layer draws.
        layer: The layer's description.

    Returns:
        A :class:`~digitalearth.static.render.renderer.DrawnLayer` holding the ``PolyCollection``.

    Raises:
        OffLimbError: when the warp places none of the geometry in the display CRS.
        ValueError: when the collection is empty or holds non-polygon geometry.
    """
    gdf = scene._vector_input(
        data,
        geom_types=("Polygon", "MultiPolygon"),
        name="polygons",
        geom_label="polygon",
    )
    # drop far-side polygons on a globe
    parts = _PolygonParts.of(gdf.geometry).placed()
    return scene._polygon_layer(
        parts.outlines, holes=parts.holes, **drawing_style(scene, layer)
    )


def draw_voronoi(scene: Any, data: Any, layer: LayerSpec) -> DrawnLayer:
    """Tessellate the points a described Voronoi layer names and draw the cells.

    Args:
        scene: The map being drawn on.
        data: The pyramids ``FeatureCollection`` of points the layer draws.
        layer: The layer's description; the clip boundary, which a figure cannot carry, is held on the
            scene under the layer's id.

    Returns:
        A :class:`~digitalearth.static.render.renderer.DrawnLayer` holding the ``PolyCollection``.

    Raises:
        OffLimbError: when the warp places none of the geometry in the display CRS.
        ValueError: when the collection is empty, holds non-point geometry, or leaves no finite point.
    """
    column = layer.symbology.props["column"]
    gdf = scene._vector_input(
        data, geom_types=("Point",), name="voronoi", geom_label="point"
    )
    geom = gdf.geometry
    if column is not None:
        _require_column(gdf, column, "column", _VORONOI_CALLER)
    col_vals = gdf[column].to_numpy() if column is not None else None
    # Drop points with non-finite reprojected coords (far side of a clipped/globe CRS); ordered=True
    # then keeps cell i aligned with input point i, so values map by position.
    xs, ys, col_vals = scene._finite_point_xy(geom, col_vals)
    if xs.size == 0:
        raise ValueError("voronoi: no finite points in the display CRS")
    cells = voronoi_polygons(MultiPoint(list(zip(xs, ys))), ordered=True)
    boundary = scene._clip_geometry(scene._layer_keys.get(layer.id))
    opts = drawing_style(scene, layer)
    parts = _PolygonParts.of(_clipped(cells.geoms, boundary))
    if col_vals is not None:
        # A cell the boundary cuts into several is one value for the classes.
        _classify_features(opts, col_vals[np.unique(parts.owners)])
    # drop far-side cells on a globe
    parts = parts.placed()
    values_arr = None if col_vals is None else col_vals[parts.owners]
    return scene._polygon_layer(parts.outlines, values_arr, holes=parts.holes, **opts)


def _placed_part(area: Any) -> MultiPolygon:
    """Return the polygons of an area that have a place on the map.

    Args:
        area: A polygon or a multipolygon in the display CRS.

    Returns:
        Those the display CRS places whole. None are left of an area on the far side of a globe, and an empty shape
        keeps the areas in line with their values.

    Examples:
        - The part at infinity, which is where a globe puts what it hides, is left out:
            ```python
            >>> import numpy as np
            >>> from shapely.geometry import MultiPolygon, Polygon, box
            >>> hidden = Polygon([(np.inf, np.inf), (np.inf, 0), (0, np.inf)])
            >>> [each.bounds for each in _placed_part(MultiPolygon([hidden, box(0, 0, 2, 1)])).geoms]
            [(0.0, 0.0, 2.0, 1.0)]
            >>> _placed_part(hidden).is_empty
            True

            ```
    """
    polygons = getattr(area, "geoms", (area,))
    return MultiPolygon([each for each in polygons if np.isfinite(each.bounds).all()])


def draw_cartogram(scene: Any, data: Any, layer: LayerSpec) -> DrawnLayer:
    """Scale each polygon about its centroid by the column a described cartogram names, and draw it.

    Args:
        scene: The map being drawn on.
        data: The pyramids ``FeatureCollection`` of polygons the layer draws.
        layer: The layer's description.

    Returns:
        A :class:`~digitalearth.static.render.renderer.DrawnLayer` holding the ``PolyCollection``.

    Raises:
        OffLimbError: when the warp places none of the geometry in the display CRS.
        ValueError: when the collection is empty or holds non-polygon geometry.
    """
    props = dict(layer.symbology.props)
    opts = drawing_style(scene, layer)
    gdf = scene._vector_input(
        data,
        geom_types=("Polygon", "MultiPolygon"),
        name="cartogram",
        geom_label="polygon",
    )
    scale_values = _numeric_column(gdf, props["scale"], "scale", _CARTOGRAM_CALLER)
    factors = scene._scale_factors(scale_values, tuple(props["limits"]))
    # What a globe hides is at infinity and has no centroid to scale about, so it is left out first.
    scaled = [
        affine_scale(_placed_part(g), xfact=f, yfact=f, origin="centroid")
        for g, f in zip(gdf.geometry, factors)
    ]
    parts = _PolygonParts.of(scaled).placed()
    column = props["column"]
    if column is None:
        return scene._polygon_layer(parts.outlines, holes=parts.holes, **opts)
    _require_column(gdf, column, "column", _CARTOGRAM_CALLER)
    feature_values = gdf[column].to_numpy()
    # A scheme (passed through **opts) classifies per feature, not per part (#888); a no-op without one.
    _classify_features(opts, feature_values)
    return scene._polygon_layer(
        parts.outlines, feature_values[parts.owners], holes=parts.holes, **opts
    )


def draw_quadtree(scene: Any, data: Any, layer: LayerSpec) -> DrawnLayer:
    """Aggregate the points a described quadtree names into adaptive cells and draw them.

    Args:
        scene: The map being drawn on.
        data: The pyramids ``FeatureCollection`` of points the layer draws.
        layer: The layer's description, which names the per-cell reducer when it has a name. The clip
            boundary — a geometry, which a figure cannot carry — and a reducer the caller wrote themselves
            are held on the scene under the layer's id.

    Returns:
        A :class:`~digitalearth.static.render.renderer.DrawnLayer` holding the ``PolyCollection``.

    Raises:
        KeyError: when the description carries no ``agg`` property — a layer built by hand, or a figure
            written before the named reducer was recorded. The key is read outright rather than defaulted,
            so a description that cannot say how it aggregates is refused instead of aggregating some
            other way.
        OffLimbError: when the warp places none of the geometry in the display CRS.
        ValueError: when the collection is empty, holds non-point geometry, or leaves no finite point.
    """
    props = dict(layer.symbology.props)
    column = props["column"]
    held_agg, clip = scene._layer_keys.get(layer.id, (None, None))
    # The named reducer travels in the figure and wins: a layer built with a callable of the caller's own
    # describes no name, so a name there is one somebody wrote since. Without one the callable held beside
    # the layer is used, and a scene that holds none falls back to the default the builder documents.
    agg = props["agg"] or (DEFAULT_QUADTREE_AGG if held_agg is None else held_agg)
    gdf = scene._vector_input(
        data, geom_types=("Point",), name="quadtree", geom_label="point"
    )
    # Drop points with non-finite reprojected coords (far side of a clipped/globe CRS) before binning.
    col_vals_full = (
        _numeric_column(gdf, column, "column", _QUADTREE_CALLER)
        if column is not None
        else None
    )
    xs, ys, col_vals = scene._finite_point_xy(gdf.geometry, col_vals_full)
    if xs.size == 0:
        raise ValueError("quadtree: no finite points in the display CRS")
    agg_fn = _quadtree_reducer(agg, column, col_vals)
    cells = scene._quadtree_cells(xs, ys, agg_fn, props["nmax"], props["nmin"])
    opts = drawing_style(scene, layer)
    shapes = [box(*cell[:4]) for cell in cells]
    parts = _PolygonParts.of(_clipped(shapes, scene._clip_geometry(clip)))
    cell_values = np.array([cell[4] for cell in cells], dtype=float)
    # A cell the boundary cuts into several is one value for the classes.
    _classify_features(opts, cell_values[np.unique(parts.owners)])
    parts = parts.placed()
    drawn = scene._polygon_layer(
        parts.outlines, cell_values[parts.owners], holes=parts.holes, **opts
    )
    # Without a column the reducer counts the points in each cell, whatever `agg` names, so the cells are
    # coloured by a count rather than by any attribute (see :func:`_quadtree_reducer`).
    return drawn.colored_by(column or COUNT_FIELD)


#: The per-cell reducer ``hexbin`` aggregates a column with when none is named — cleopatra's own default.
DEFAULT_HEXBIN_REDUCE = "mean"


def draw_hexbin(scene: Any, data: Any, layer: LayerSpec) -> DrawnLayer:
    """Bin the points a described hexbin layer names onto a hexagonal lattice and draw the cells.

    The lattice is laid in the display CRS, after pyramids has reprojected the points, so the cells are
    regular hexagons on the map — not equal-area on the ground, which is a property of the projection.

    Args:
        scene: The map being drawn on.
        data: The pyramids ``FeatureCollection`` of points the layer draws.
        layer: The layer's description. A reducer the caller wrote themselves — a function, which a figure
            cannot carry — is held on the scene under the layer's id; a named one is described.

    Returns:
        A :class:`~digitalearth.static.render.renderer.DrawnLayer` holding the cells' ``PolyCollection``.

    Raises:
        OffLimbError: when the warp places none of the geometry in the display CRS.
        ValueError: when the collection is empty, holds non-point geometry, leaves no finite point, or
            names a ``column`` that does not hold numbers, which the reducer needs.
        KeyError: when ``column`` names no feature attribute — naming ``hexbin()`` and listing the columns
            the features do have (see :func:`_require_column`).
    """
    props = dict(layer.symbology.props)
    column = props.get("column")
    held_reduce = scene._layer_keys.get(layer.id)
    # As in `draw_quadtree`: a described name wins, since a layer built with a callable describes none.
    reduce = props.get("reduce") or (
        DEFAULT_HEXBIN_REDUCE if held_reduce is None else held_reduce
    )
    gdf = scene._vector_input(
        data, geom_types=("Point",), name="hexbin", geom_label="point"
    )
    values_full = (
        _numeric_column(gdf, column, "column", _HEXBIN_CALLER)
        if column is not None
        else None
    )
    # Drop points with non-finite reprojected coords (far side of a clipped/globe CRS) before binning.
    xs, ys, values = scene._finite_point_xy(gdf.geometry, values_full)
    if xs.size == 0:
        raise ValueError("hexbin: no finite points in the display CRS")
    opts = drawing_style(scene, layer)
    opts.setdefault("add_colorbar", False)  # the Scene owns the aggregated colorbar
    min_count = props.get("min_count")
    if min_count is None and column is None:
        # cleopatra's counts mode draws every lattice cell in the window, empty ones as 0, which tints the
        # whole map; a map of counts shows only the cells a point fell in.
        min_count = 1
    plot_style = relocate_flat_style(opts)  # scheme/k -> plot() classify group
    glyph = HexbinGlyph(
        xs,
        ys,
        values,
        ax=scene.ax,
        fig=scene.fig,
        gridsize=props.get("gridsize", 50),
        reduce=reduce,
        min_count=min_count,
        **opts,
    )
    drawn = scene._render_glyph(glyph, artist="plot", **plot_style)
    counted = column is None or reduce == "count"
    return drawn.colored_by(COUNT_FIELD if counted else column)


def draw_kde(scene: Any, data: Any, layer: LayerSpec) -> DrawnLayer:
    """Estimate the point density a described heatmap asks for and draw it (``cleopatra.KDEGlyph``).

    Args:
        scene: The map being drawn on.
        data: The pyramids ``FeatureCollection`` of points the layer draws.
        layer: The layer's description; the clip boundary, which a figure cannot carry, is held on the
            scene under the layer's id.

    Returns:
        A :class:`~digitalearth.static.render.renderer.DrawnLayer` holding the contour set.

    Raises:
        OffLimbError: when the warp places none of the geometry in the display CRS.
        ValueError: when the collection is empty, holds non-point geometry, or leaves no finite point.
    """
    opts = drawing_style(scene, layer)
    gdf = scene._vector_input(
        data, geom_types=("Point",), name="kde", geom_label="point"
    )
    # Drop points with non-finite reprojected coords (far side of a clipped/globe CRS) before the KDE.
    xs, ys, _ = scene._finite_point_xy(gdf.geometry)
    if xs.size == 0:
        raise ValueError("kde: no finite points in the display CRS")
    opts.setdefault("add_colorbar", False)  # the Scene owns the aggregated colorbar
    # levels/… -> plot() contour/data_style groups
    plot_style = relocate_flat_style(opts)
    glyph = KDEGlyph(
        xs,
        ys,
        clip_path=scene._clip_path(scene._layer_keys.get(layer.id)),
        ax=scene.ax,
        fig=scene.fig,
        **opts,
    )
    drawn = scene._render_glyph(glyph, artist="plot", **plot_style)
    # A KDE has no column either: the bands are the estimated density of the points themselves.
    return drawn.colored_by(DENSITY_FIELD)


def _line_parts(gdf: Any) -> tuple[list[np.ndarray], np.ndarray]:
    """Split a line GeoDataFrame into one vertex array per drawn path.

    Args:
        gdf: Line geometries, already in the display CRS.

    Returns:
        ``(paths, repeats)``: one ``(n, 2)`` array per ``LineString`` part, and how many parts each feature
        contributed — so a per-feature column is repeated onto its parts with ``numpy.repeat``.
    """
    paths: list[np.ndarray] = []
    repeats: list[int] = []
    for geometry in gdf.geometry:
        parts = (
            list(geometry.geoms)
            if geometry.geom_type == "MultiLineString"
            else [geometry]
        )
        paths.extend(np.asarray(part.coords) for part in parts)
        repeats.append(len(parts))
    return paths, np.asarray(repeats)


def draw_lines(scene: Any, data: Any, layer: LayerSpec) -> DrawnLayer | None:
    """Draw the line features a described `lines` layer asks for (`cleopatra.FlowGlyph`).

    The same glyph `sankey` draws with, held to line defaults: one width for every path unless a column
    sizes them, one colour unless a column colours them. The description's props are read with defaults,
    because a `lines` layer another tier described carries its own styling rather than these keys.

    A layer described with `great_circle: True` is laid on the shortest path over the ground before it is
    placed (:func:`~digitalearth.base.geodesic.along_great_circle`): each line gets the points between
    its own, and a path that crosses the 180th meridian is cut there into two. `Map.lines` records no
    such property, so this is read for a figure described elsewhere and drawn here, and for a description
    a caller replaced. The source keeps the caller's own end points either way; the points between are
    worked out again at every draw.

    Args:
        scene: The map being drawn on.
        data: The pyramids `FeatureCollection` of lines the layer draws.
        layer: The layer's description.

    Returns:
        A :class:`~digitalearth.static.render.renderer.DrawnLayer` holding the `LineCollection`.

    Raises:
        OffLimbError: when the warp places none of the geometry in the display CRS.
        TypeError: when `data` is not a vector layer.
        ValueError: when the collection is empty or holds non-line geometry.
        KeyError: when `column` or a column `width` names no feature attribute — naming
            `Map.lines()` and listing the columns the features do have (see :func:`_require_column`).

    Examples:
        - A described line is drawn through the points it was given, and no further north than its ends:
            ```python
            >>> import matplotlib
            >>> matplotlib.use("Agg")
            >>> from pyramids.feature import FeatureCollection
            >>> from digitalearth.base.spec import LayerSpec, Symbology
            >>> from digitalearth.static import Map
            >>> from digitalearth.static.builders.vector import draw_lines
            >>> route = {
            ...     "type": "Feature",
            ...     "geometry": {"type": "LineString", "coordinates": [[-74.0, 40.7], [2.3, 48.9]]},
            ...     "properties": {"route": "new-york-paris"},
            ... }
            >>> lines = FeatureCollection.from_features([route], crs=4326)
            >>> m = Map(crs=4326)
            >>> layer = LayerSpec("route", "lines", symbology=Symbology(props={"color": "crimson"}))
            >>> path = draw_lines(m, lines, layer).artist.get_segments()[0]
            >>> len(path), round(float(path[:, 1].max()), 1)
            (2, 48.9)
            >>> m.close()

            ```
        - The same line described with `great_circle` gets the points between, and bows north of both
            ends:
            ```python
            >>> import matplotlib
            >>> matplotlib.use("Agg")
            >>> from pyramids.feature import FeatureCollection
            >>> from digitalearth.base.spec import LayerSpec, Symbology
            >>> from digitalearth.static import Map
            >>> from digitalearth.static.builders.vector import draw_lines
            >>> route = {
            ...     "type": "Feature",
            ...     "geometry": {"type": "LineString", "coordinates": [[-74.0, 40.7], [2.3, 48.9]]},
            ...     "properties": {"route": "new-york-paris"},
            ... }
            >>> lines = FeatureCollection.from_features([route], crs=4326)
            >>> m = Map(crs=4326)
            >>> layer = LayerSpec("route", "lines", symbology=Symbology(props={"great_circle": True}))
            >>> path = draw_lines(m, lines, layer).artist.get_segments()[0]
            >>> len(path), round(float(path[:, 1].max()), 1)
            (60, 52.4)
            >>> m.close()

            ```
        - A great-circle path that crosses the 180th meridian is drawn in two parts:
            ```python
            >>> import matplotlib
            >>> matplotlib.use("Agg")
            >>> from pyramids.feature import FeatureCollection
            >>> from digitalearth.base.spec import LayerSpec, Symbology
            >>> from digitalearth.static import Map
            >>> from digitalearth.static.builders.vector import draw_lines
            >>> route = {
            ...     "type": "Feature",
            ...     "geometry": {"type": "LineString", "coordinates": [[139.78, 35.55], [-122.38, 37.62]]},
            ...     "properties": {"route": "tokyo-san-francisco"},
            ... }
            >>> lines = FeatureCollection.from_features([route], crs=4326)
            >>> m = Map(crs=4326)
            >>> layer = LayerSpec("route", "lines", symbology=Symbology(props={"great_circle": True}))
            >>> parts = draw_lines(m, lines, layer).artist.get_segments()
            >>> len(parts), sorted(round(float(abs(part[:, 0]).max()), 1) for part in parts)
            (2, [180.0, 180.0])
            >>> m.close()

            ```
        - Data that is not a vector layer is refused by name, with or without the flag:
            ```python
            >>> import matplotlib
            >>> matplotlib.use("Agg")
            >>> import numpy as np
            >>> from digitalearth.base.spec import LayerSpec, Symbology
            >>> from digitalearth.static import Map
            >>> from digitalearth.static.builders.vector import draw_lines
            >>> m = Map(crs=4326)
            >>> layer = LayerSpec("route", "lines", symbology=Symbology(props={"great_circle": True}))
            >>> draw_lines(m, np.zeros((2, 2)), layer)  # doctest: +ELLIPSIS
            Traceback (most recent call last):
                ...
            TypeError: Map.lines() cannot draw a ndarray; it takes a pyramids FeatureCollection, ...
            >>> m.close()

            ```
    """
    props = dict(layer.symbology.props)
    opts = drawing_style(scene, layer)
    if props.get("great_circle"):
        # Before the reprojection: the geodesic is worked out where the coordinates are longitudes and
        # latitudes, and the display CRS then places the densified line like any other. Data that is not a
        # vector layer is refused by name first, in the words `_vector_input` would have used for it.
        require_drawable(data, caller="Map.lines()", accepts=("vector",))
        data = along_great_circle(data)
    gdf = scene._vector_input(
        data,
        geom_types=("LineString", "MultiLineString"),
        name="lines",
        geom_label="line",
    )
    paths, repeats = _line_parts(gdf)
    column, width = props.get("column"), props.get("width")
    feature_values = (
        _numeric_column(gdf, column, "column", _LINES_CALLER)
        if column is not None
        else None
    )
    values = np.repeat(feature_values, repeats) if column is not None else None
    widths = None
    if isinstance(width, str):
        widths = np.repeat(_numeric_column(gdf, width, "width", _LINES_CALLER), repeats)
    elif width is not None:
        opts["line_width"] = float(width)
    if props.get("color") is not None:
        opts["color_1"] = props["color"]
    opts.setdefault("add_colorbar", False)  # the Scene owns the aggregated colorbar
    # Cut a scheme over one value per feature, not the per-part repeat (#888); a no-op without a scheme.
    _classify_features(opts, feature_values)
    plot_style = relocate_flat_style(opts)  # scheme/k -> plot() classify group
    glyph = FlowGlyph(
        paths, values=values, widths=widths, ax=scene.ax, fig=scene.fig, **opts
    )
    drawn: DrawnLayer | None = scene._render_glyph(glyph, artist="plot", **plot_style)
    opacity = props.get("opacity")
    if drawn is not None and opacity is not None:
        # FlowGlyph takes no opacity of its own; the collection it drew does.
        drawn.artist.set_alpha(float(opacity))
    return drawn


def draw_sankey(scene: Any, data: Any, layer: LayerSpec) -> DrawnLayer:
    """Draw the flow paths a described Sankey layer asks for (``cleopatra.FlowGlyph``).

    Args:
        scene: The map being drawn on.
        data: The pyramids ``FeatureCollection`` of lines the layer draws.
        layer: The layer's description.

    Returns:
        A :class:`~digitalearth.static.render.renderer.DrawnLayer` holding the ``LineCollection``.

    Raises:
        OffLimbError: when the warp places none of the geometry in the display CRS.
        ValueError: when the collection is empty or holds non-line geometry.
    """
    props = dict(layer.symbology.props)
    opts = drawing_style(scene, layer)
    gdf = scene._vector_input(
        data,
        geom_types=("LineString", "MultiLineString"),
        name="sankey",
        geom_label="line",
    )
    paths, rep = _line_parts(gdf)
    column, scale = props["column"], props["scale"]
    # Both colour (`column`) and width (`scale`) are numeric ramps — sankey has no scheme=/k= to classify a
    # categorical column — so read them through _numeric_column, which names the method/keyword/column when a
    # column exists but holds text (the same guard cartogram's scale and lines' column/width use).
    col_vals = (
        _numeric_column(gdf, column, "column", _SANKEY_CALLER)
        if column is not None
        else None
    )
    scale_vals = (
        _numeric_column(gdf, scale, "scale", _SANKEY_CALLER)
        if scale is not None
        else None
    )
    values = np.repeat(col_vals, rep) if col_vals is not None else None
    widths = np.repeat(scale_vals, rep) if scale_vals is not None else None
    opts.setdefault("add_colorbar", False)  # the Scene owns the aggregated colorbar
    # A scheme forced through **opts classifies per feature, not per part (#888); a no-op without one, which
    # is sankey's documented case (colour is a continuous ramp).
    _classify_features(opts, col_vals)
    plot_style = relocate_flat_style(opts)  # scheme/k -> plot() classify group
    glyph = FlowGlyph(
        paths, values=values, widths=widths, ax=scene.ax, fig=scene.fig, **opts
    )
    return scene._render_glyph(glyph, artist="plot", **plot_style)


if TYPE_CHECKING:  # pragma: no cover - resolved by the type checker, never at runtime
    from digitalearth.static.builders.base import GeoLayerBase as _MixinBase
else:  # at runtime the mixin stays a plain class, so the composed MRO is unchanged
    _MixinBase = object


def _opened_component(component: Any) -> Any:
    """Open one half of a u/v pair when the caller named it by path or URL.

    Every other data builder hands its argument straight to the figure's source table, which records a
    path as a path and opens it for the drawer. A u/v field cannot: a layer names **one** source, and a
    field is not drawable from either component alone, so the pair is recorded as one in-memory object and
    the table never sees the two paths. The components are therefore opened here, with the same resolver
    the table uses, rather than reaching the drawer as strings — which is where they met ``to_crs`` and
    raised ``AttributeError: 'str' object has no attribute 'to_crs'`` from three frames inside pyramids.

    Args:
        component: A pyramids ``Dataset``, or a path or URL to one.

    Returns:
        The dataset. A component that is already an object is handed back untouched, so nothing is
        registered for it and nothing has to be forgotten.

    Raises:
        ValueError: when `component` is an empty string, which names nothing to open.
        FileNotFoundError: when the path names nothing, which is the resolver's message naming it.
        KeyError: when no resolver is registered for the URL's scheme, which is the resolver's message
            listing the schemes there are.

    Note:
        A u/v figure is still ``object:``-backed and so cannot be written down. That needs a layer to be
        able to name two sources, which is the shared spec's to settle, not this tier's.
    """
    if isinstance(component, (str, os.PathLike)):
        return DataRef.of(component).open()
    return component


def _described_agg(agg: Any) -> tuple[Any, Any]:
    """Split a quadtree reducer into the name a description records and the callable held beside the layer.

    The sibling of :func:`~digitalearth.static.builders.raster._described_cmap`, and it exists for the same
    reason: ``agg`` decides the **values** a cell carries, so a figure that cannot say which reducer it was
    built with redraws different data rather than the same data styled differently.

    Args:
        agg: What the caller asked for — one of the registered names, or a callable of their own.

    Returns:
        ``(recorded, held)``. A name is recorded and nothing is held: it resolves to the same reducer
        wherever the figure is read. A callable resolves nowhere, so it is recorded as ``None`` and held
        beside the layer, which is what aggregates this drawing; a figure read back elsewhere then falls
        back to :data:`DEFAULT_QUADTREE_AGG`.
    """
    return (agg, None) if isinstance(agg, str) else (None, agg)


def _quadtree_reducer(agg: Any, column: str | None, col_vals: Any) -> Any:
    """Return the function that gives one quadtree cell its value.

    Args:
        agg: A named reducer, a callable, or ignored when `column` is `None`.
        column: The column being aggregated, or `None` to count points instead.
        col_vals: The per-point values, positionally aligned with the points.

    Returns:
        A callable taking a cell's point indices and returning its scalar value.

    Raises:
        ValueError: for a named reducer nobody registered, listing the ones that are.
    """
    if column is None:
        return lambda idx: float(len(idx))
    if callable(agg):
        reducer = agg
    elif agg in _QUADTREE_AGG:
        reducer = _QUADTREE_AGG[agg]
    else:
        raise ValueError(
            f"unknown agg {agg!r}; choose one of {sorted(_QUADTREE_AGG)} or a callable"
        )
    return lambda idx: float(reducer(col_vals[idx]))


@dataclass(frozen=True)
class _PolygonParts:
    """The polygons of a layer as the lines they are drawn from, and which row of the data each is of.

    A geometry gives no polygon, one or several, so what is drawn does not line up with the rows it came from. The
    three belong together: a part that is left out takes its holes and its row with it.

    Attributes:
        outlines: The outer line of each polygon, as `(N, 2)` coordinates.
        holes: What is cut out of each polygon: the lines of its holes.
        owners: The number of the row each polygon is of.
    """

    outlines: list[np.ndarray]
    holes: list[list[np.ndarray]]
    owners: np.ndarray

    @classmethod
    def of(cls, geometries: Iterable[Any]) -> Self:
        """Take geometries apart.

        Args:
            geometries: Shapely geometries in the display CRS, one per row. What has no area gives nothing: a cell
                that only touches the edge of a clip leaves a line, and one beside it leaves nothing.

        Returns:
            Their polygons.

        Examples:
            - A square with a square cut out of it, after a row without a shape:
                ```python
                >>> from shapely.geometry import Polygon, box
                >>> from digitalearth.static.builders.vector import _PolygonParts
                >>> ring = box(0, 0, 3, 3).difference(box(1, 1, 2, 2))
                >>> parts = _PolygonParts.of([Polygon(), ring])
                >>> len(parts.outlines), len(parts.holes[0]), parts.owners.tolist()
                (1, 1, [1])

                ```
        """
        found = [
            (part, row)
            for row, geometry in enumerate(geometries)
            for part in getattr(geometry, "geoms", (geometry,))
            if part.geom_type == "Polygon" and not part.is_empty
        ]
        return cls(
            [np.asarray(part.exterior.coords) for part, _ in found],
            [[np.asarray(hole.coords) for hole in part.interiors] for part, _ in found],
            np.array([row for _, row in found], dtype=int),
        )

    def placed(self) -> "_PolygonParts":
        """Leave out what the display CRS cannot place, such as the far side of a globe.

        Returns:
            The polygons whose outer line is finite throughout, each with those of its holes that are.
        """
        kept = [i for i, line in enumerate(self.outlines) if np.isfinite(line).all()]
        return _PolygonParts(
            [self.outlines[i] for i in kept],
            [[hole for hole in self.holes[i] if np.isfinite(hole).all()] for i in kept],
            self.owners[kept],
        )


def _clipped(cells: Iterable[Any], boundary: Any) -> list[Any]:
    """Return cells as far as they lie within a boundary.

    Args:
        cells: The cells, as shapely polygons.
        boundary: The clip geometry, or `None` to keep every cell whole.

    Returns:
        One geometry per cell, in their order. It is empty, a line or several polygons where the boundary makes it so.
    """
    return [cell if boundary is None else cell.intersection(boundary) for cell in cells]


def _with_holes(outline: np.ndarray, holes: Sequence[np.ndarray]) -> MplPath:
    """Return one path of a polygon and what is cut out of it.

    Args:
        outline: The outer line.
        holes: The lines of its holes.

    Returns:
        The path. Its outer line runs one way round and its holes the other, which is how matplotlib tells them apart:
        a hole that ran along with the outer line would be filled.
    """
    lines = []
    for index, line in enumerate((outline, *holes)):
        x, y = line[:, 0], line[:, 1]
        runs_left = np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y) > 0
        lines.append(line if runs_left == (index == 0) else line[::-1])
    return MplPath.make_compound_path(*(MplPath(line, closed=True) for line in lines))


def _cut_holes(
    collection: PolyCollection,
    outlines: Sequence[np.ndarray],
    holes: Sequence[Sequence[np.ndarray]],
) -> None:
    """Open the holes of the polygons a collection has drawn, whose glyph takes one line per polygon.

    Args:
        collection: What was drawn, one path per polygon.
        outlines: The outer lines it was drawn from.
        holes: The lines of what is cut out of each.
    """
    paths = [
        _with_holes(outline, cut) if cut else path
        for path, outline, cut in zip(
            collection.get_paths(), outlines, holes, strict=True
        )
    ]
    codes: list[Any] = [path.codes for path in paths]
    collection.set_verts_and_codes([path.vertices for path in paths], codes)


def _quadrants(xs: np.ndarray, ys: np.ndarray, idx: np.ndarray, box: tuple) -> list:
    """Split one quadtree cell into its four children, partitioning the points that fall in it.

    Args:
        xs: All point x-coordinates.
        ys: All point y-coordinates, aligned with `xs`.
        idx: The indices of the points inside this cell.
        box: The cell as `(xmin, ymin, xmax, ymax)`.

    Returns:
        Four `(xmin, ymin, xmax, ymax, indices)` tuples, south-west first then clockwise. A child may hold
        no points; that is the caller's cue, not an error.
    """
    xmin, ymin, xmax, ymax = box
    xmid, ymid = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
    cx, cy = xs[idx], ys[idx]
    return [
        (xmin, ymin, xmid, ymid, idx[(cx <= xmid) & (cy <= ymid)]),
        (xmid, ymin, xmax, ymid, idx[(cx > xmid) & (cy <= ymid)]),
        (xmin, ymid, xmid, ymax, idx[(cx <= xmid) & (cy > ymid)]),
        (xmid, ymid, xmax, ymax, idx[(cx > xmid) & (cy > ymid)]),
    ]


def _split_made_no_progress(quads: list, held: int) -> bool:
    """Whether splitting a cell moved nothing — every point landed in one child.

    Args:
        quads: The four children from :func:`_quadrants`.
        held: How many points the parent held.

    Returns:
        `True` when one child holds them all, which happens for coincident points and would otherwise
        recurse until the depth cap.
    """
    nonempty = [quad for quad in quads if len(quad[4]) > 0]
    return len(nonempty) == 1 and len(nonempty[0][4]) == held


class VectorMixin(_MixinBase):
    """Vector-data and vector-field renders for :class:`~digitalearth.static.map.Map`.

    A capability mixin of :class:`~digitalearth.static.map.Map`: it is only ever composed into that map class, never
    instantiated or subclassed on its own. Its methods reach the shared figure/axes, the layer registry and the
    display CRS — and the sibling mixins' methods — through ``self``, and only the composition supplies those.

    The ``if TYPE_CHECKING`` base declared above the class is what records that contract for a type checker: it
    resolves each ``self.<attr>`` against :class:`~digitalearth.static.builders.base.GeoLayerBase`, the state ``Map``
    inherits. At runtime that base is plain ``object``, so composing this mixin leaves the ``Map`` MRO exactly what
    it was before the annotation.

    Every builder here takes the caller's styling as ``**opts``/``**kwargs`` and hands it to the cleopatra
    glyph as passed. Those keywords **go two ways**
    (see :attr:`~digitalearth.static.core.scene.LayerRecord.opts`). The plain ones — a string, a boolean, a
    finite number, ``None`` — are written into the layer's description as well, so the same figure drawn on
    another scene comes back with the ``color``, ``alpha`` or ``linewidth`` the caller asked for.
    Everything else is held on the scene and nowhere else: a ``Normalize``, a per-point ``alpha`` array or
    a dash tuple is either unwritable or comes back as something matplotlib refuses, and a figure read
    elsewhere draws those with the engine's defaults. The description records the call the caller made
    besides them — the band, the column, the scheme, the recipe.

    See Also:
        digitalearth.static.map.Map: the composition that supplies the state these methods use.
        digitalearth.static.builders.base.GeoLayerBase: the typing-only base declared above the class.
    """

    def _vector_input(
        self,
        features: Any,
        *,
        geom_types: Sequence[str] | None = None,
        name: str = "layer",
        geom_label: str | None = None,
    ) -> Any:
        """Reproject a ``FeatureCollection`` to the display CRS, reject empty, and validate its geometry type.

        Consolidates the preamble shared by the validating vector **drawers** — the builders record their
        layer and this runs when it is drawn. Reprojects ``features`` to :attr:`crs`, raises on an empty
        collection, and — when ``geom_types`` is given — requires every geometry to be one of those types.

        Reprojection goes through the shared :func:`~digitalearth.base.crs.reproject` helper rather than
        calling ``to_crs`` directly: a vector warp does not raise when it places nothing, it hands back
        ``inf`` coordinates, and only that helper reads the result and reports it. Calling ``to_crs`` here
        is what kept the off-limb contract off this tier — the one tier with a clipped globe to be behind,
        and so the one where a layer really can land nowhere.

        Args:
            features: A pyramids ``FeatureCollection`` (reprojected to the display CRS).
            geom_types: Allowed shapely ``geom_type`` names (e.g. ``("Point",)``); ``None`` skips the check.
            name: The calling method's name, used in error messages.
            geom_label: Human label for the allowed geometry in the error (defaults to the joined types).

        Returns:
            The reprojected GeoDataFrame.

        Raises:
            OffLimbError: when the warp places none of the geometry in the display CRS. It travels out
                through the drawer and `Scene._draw`, which drops the layer from the description; the
                public builder is wrapped with :func:`_skips_off_limb`, so the caller sees a skipped layer
                (or, under ``strict``, the error).
            TypeError: when `features` is not a vector layer — refused by name here rather than leaking
                ``AttributeError: ... has no attribute 'to_crs'`` out of the warp below, which is the same
                defect ``Map.field`` had for a raster (#343). This runs in the drawer rather than in the
                builder, which is where every vector kind meets, so `name` is what makes the message name
                the public call the caller wrote.
            ValueError: if the collection is empty, or a geometry is not one of ``geom_types``.
        """
        require_drawable(features, caller=f"Map.{name}()", accepts=("vector",))
        gdf = reproject(features, self.crs)
        if len(gdf) == 0:
            raise ValueError(f"{name} got an empty FeatureCollection (nothing to draw)")
        if (
            geom_types is not None
            and not gdf.geometry.geom_type.isin(list(geom_types)).all()
        ):
            label = geom_label or " / ".join(geom_types)
            raise ValueError(
                f"{name} requires a FeatureCollection of {label} geometries"
            )
        return gdf

    def _polygon_layer(
        self,
        polygons: list[np.ndarray],
        values: np.ndarray | None = None,
        *,
        holes: Sequence[Sequence[np.ndarray]] | None = None,
        **opts,
    ) -> DrawnLayer:
        """Draw polygons as a value-filled (`values` given) or outline-only `PolygonGlyph` layer.

        Consolidates the fill-vs-outline branch shared by :meth:`grid_cells`, :meth:`choropleth`,
        :meth:`polygons`, :meth:`voronoi`, :meth:`cartogram` and :meth:`quadtree`. The Scene owns the
        aggregated colorbar, so the glyph's own colorbar is suppressed by default — except under
        `scheme="categorical"`, where the value key is a per-class swatch legend the glyph builds from its
        own mapping (`PolygonGlyph.category_legend`). The Scene's colorbar cannot stand in for it: a
        categorical fill feeds the mappable opaque integer class codes, so a colorbar over them would read
        `0, 1, 2 …` instead of the category labels. Passing `add_colorbar=False` suppresses that swatch
        legend — for a caller keying the map some other way, e.g. drawing one shared legend across several
        layers via :meth:`~digitalearth.static.core.scene.Scene.legend`, which derives its rows from the layer's
        own :class:`~digitalearth.base.spec.scale.Scale` — the swatches this glyph drew, read back off it by
        :func:`~digitalearth.static.legends.legend.color_encoding` — rather than being handed colours and labels.

        Args:
            polygons: Polygon rings as `(N, 2)` vertex arrays.
            values: Optional per-polygon scalar values; when `None` only the outlines are drawn.
            holes: The lines of what is cut out of each polygon; `None` when none has a hole.
            **opts: Styling kwargs forwarded to `PolygonGlyph`.

        Returns:
            What the render produced, as a :class:`~digitalearth.static.render.renderer.DrawnLayer` — the drawers
            that call this hand it straight back to the renderer, which is what records the layer.

        Raises:
            OffLimbError: when there are values to colour by and no polygon left to colour, such as when the edge of
                a globe cuts every area.
        """
        if values is not None and not len(polygons):
            raise OffLimbError(f"{self.crs!r} shows none of the areas whole")
        # Any scheme — categorical or graduated — puts a missing value outside every class, so it is the
        # classified layers (not the continuous ramp) that need the neutral "bad" colour.
        classified = opts.get("scheme") is not None
        # The categorical spelling/cmap/null normalization a point scatter shares (#332). Done before the
        # `add_colorbar` default so a categorical fill keeps the glyph's own swatch legend — the key the
        # Scene reads the layer as categorical from, and which its own colorbar cannot stand in for.
        values, categorical = _categorical_fill(opts, values)
        opts.setdefault(
            "add_colorbar", categorical
        )  # the Scene owns the colorbar; the glyph owns the legend
        # scheme/k moved onto the plot() `classify` group; pull them off the constructor kwargs.
        plot_style = relocate_flat_style(opts)
        if values is not None:
            glyph = PolygonGlyph(
                polygons, values=values, ax=self.ax, fig=self.fig, **opts
            )
            drawn = self._render_glyph(glyph, artist="plot", **plot_style)
            if classified:
                _draw_missing_neutral(drawn.artist)
        else:
            glyph = PolygonGlyph(polygons, ax=self.ax, fig=self.fig, **opts)
            drawn = self._render_glyph(
                glyph, artist="plot", outline_only=True, **plot_style
            )
        if holes and any(holes):
            _cut_holes(drawn.artist, polygons, holes)
        return drawn

    @_skips_off_limb
    def points(
        self,
        features: Any,
        *,
        column: str | None = None,
        scheme: Any | None = None,
        k: int = 5,
        cmap: Any | None = None,
        size: float | GroundSize | None = None,
        opacity: float | None = None,
        size_column: str | None = None,
        shade: bool = False,
        name: str | None = None,
        visible: bool = True,
        **opts: Any,
    ) -> Self:
        """Plot a pyramids `FeatureCollection` of points, coloured and sized by a column (`ScatterGlyph`).

        Args:
            features: A pyramids `FeatureCollection` of point geometries, or a path or URL to one;
                reprojected to the display CRS. Only a path-backed layer can be written down.
            column: The column whose values colour the points; `None` (default) colours by the
                collection's own numeric value where it carries one, and draws one flat colour otherwise.
                The Core spelling, the same one :meth:`choropleth` and the web/interactive tiers use (#332).
            scheme: How `column` is classified — `None` (default) is a continuous ramp, a named scheme
                (`"quantiles"`, `"equal_interval"`, `"fisher_jenks"`, …) cuts it into `k` classes,
                and `"categorical"` gives every distinct value its own colour. Reaches `ScatterGlyph`'s
                classify group, the same path the field and polygon builders use.
            k: Number of classes a named `scheme` is cut into; ignored when `scheme` is `None` or
                `"categorical"`.
            cmap: The colormap the points are coloured through; `None` leaves cleopatra's default.
            size: The marker's visual size, spelled the same way on every backend (#251); `None` leaves
                cleopatra's default. Reaches `ScatterGlyph` as its own `point_size`.
                A size on the ground draws a shape around each point instead of a marker, as large as it is on the
                map: :class:`~digitalearth.GroundRadius` a circle, :class:`~digitalearth.GroundEllipse` an ellipse and
                :class:`~digitalearth.GroundRectangle` a rectangle, all in metres. The shapes are coloured as markers
                are, and half see-through unless `opacity` says otherwise. One that a globe hides or cuts is left out.
            opacity: How opaque the markers are, in `[0, 1]`. The spelling
                :data:`~digitalearth.base.spec.encoding.CHANNELS` and the Core contract use (#332);
                `None` (default) sets no opacity at all, and matplotlib's own `alpha` is what it
                arrives as.
            size_column: Optional column name whose values set the per-point marker size. Pair it with
                `size_legend=True` (and optionally `size_limits` / `size_scale`) to draw a size
                legend. `None` (default) uses a single uniform marker size — set that size with
                `size` (which every backend spells the same way).
            shade: When `True`, draw a **big-data density image** instead of one marker per point: the
                points are aggregated with datashader into a pixel grid and that grid is colour-mapped like a
                field, so a million-point layer renders fast, shows its density structure instead of one
                over-plotted blob, and exports small. It keeps `cmap`, `opacity` and a colorbar, and
                takes `scale="log"` for a logarithmic density. By default it counts points per bin; pass
                `agg="mean"` (or `sum`/`min`/`max`/`std`/`var`) with a `column` to reduce that
                column instead, and `shade_width=` / `shade_height=` to size the aggregation canvas
                (default 800x600). It is refused together with the per-marker channels `scheme=` /
                `size=` / `size_column=`, which a density image has no markers to apply. Defaults to
                `False`.
            name: The caller's own name for the layer, used as its id and its label; `None`
                (default) generates one from the kind, and a name already on the figure is suffixed
                `-2`, `-3`, … (#321).
            visible: Whether the layer is drawn. `False` builds it hidden **and** describes it
                hidden, so a switcher reading the figure agrees with the axes (#327).
            **opts: Further `ScatterGlyph` styling kwargs (`size_limits`, `size_scale`,
                `size_legend`, `size_legend_values`, …). `color` is one of two things: a matplotlib colour, such
                as `"red"` or `(1, 0, 0)`, paints every point with it, also when the features carry a number; a
                `matplotlib.colors.Normalize`, such as `LogNorm`, scales the values the points are coloured by. Given
                together with `column`, a colour gives way to the column, as it does in `lines()`.
                :func:`~digitalearth.static.render.compat._fold_marker_size` is the one place that knows
                cleopatra's constructor calls the marker size `point_size`.

        Returns:
            This map (chainable). The drawn artist is reached with
            :meth:`~digitalearth.static.core.scene.Scene.artist` — `map.artist()` for the layer just
            drawn, or `map.artist(layer_id)` by name — and a layer the display CRS could not place
            drew nothing, so it is absent from the figure and refused there. See
            :meth:`~digitalearth.static.builders.raster.RasterMixin.field` for why the return value is the
            map rather than the artist (ST-20).

        Raises:
            KeyError: if `column`, `size_column` or the column of a `GroundRadius` names no feature attribute — the
                refusal names `Map.points()` and lists the columns the features do have (via :func:`_require_column`).
            ValueError: if `scheme` is given with no `column` to classify — a scheme classifies a
                column, so one with nothing to classify is refused rather than silently dropped (#331); or
                if `color` is a `matplotlib.colors.Normalize` or cleopatra `ColorScaling` but the
                features carry no numeric value for it to scale; a colour *scaling* needs values, so it is
                refused rather than dropped; or if `color` is text that is no matplotlib colour, such as the name of
                a column; or if `size` is a size on the ground and `size_column` is given as well, `features` holds
                anything but points, the column of a `GroundRadius` holds text, or no point has a positive radius.

        Examples:
            - Draw places in one colour, whatever numbers they carry:
                ```python
                >>> import matplotlib
                >>> matplotlib.use("Agg")
                >>> from matplotlib.colors import to_hex
                >>> from pyramids.feature import FeatureCollection
                >>> from digitalearth.static import Map
                >>> places = FeatureCollection.read_file("tests/data/points.geojson")
                >>> with Map(crs=places.epsg) as m:
                ...     _ = m.points(places, color="red")
                ...     {to_hex(each) for each in m.artist().get_facecolor()}
                {'#ff0000'}

                ```
            - Draw a circle of 500 km around a place next to the 180th meridian. It is 1000 km wide, in one piece:
                ```python
                >>> import matplotlib
                >>> matplotlib.use("Agg")
                >>> import geopandas as gpd
                >>> from pyramids.feature import FeatureCollection
                >>> from shapely.geometry import Point
                >>> from digitalearth import GroundRadius
                >>> from digitalearth.static import Map
                >>> sites = FeatureCollection(gpd.GeoDataFrame(geometry=[Point(179.9, 0)], crs=4326))
                >>> with Map(crs=3857) as m:
                ...     x = m.points(sites, size=GroundRadius(500_000)).artist().get_paths()[0].vertices[:, 0]
                ...     round(float(x.max() - x.min()) / 1000)
                1000

                ```

        """
        if shade:
            # A density image is validated and described in its own helper, so this builder stays a thin
            # dispatch (SonarCloud S3776 cognitive complexity).
            self._draw(
                _shaded_points_record(
                    features,
                    column=column,
                    scheme=scheme,
                    size=size,
                    size_column=size_column,
                    cmap=cmap,
                    opacity=opacity,
                    name=name,
                    visible=visible,
                    opts=opts,
                )
            )
            return self
        scheme = _resolve_user_defined(scheme, opts)
        if scheme is not None and not column:
            # A scheme classifies a column, so one with no column to classify is a dropped styling request —
            # the silent-ignore this package has removed everywhere else, and the refusal the interactive
            # tier already gives for the same call (#331, #332).
            raise ValueError(
                f"{_POINTS_CALLER}: scheme= classifies column=, which was not given; "
                "name the column to classify, or drop scheme="
            )
        if cmap is not None:
            opts["cmap"] = cmap
        if scheme is not None:
            # The classify group ScatterGlyph reads: scheme cuts the values into k classes, the same path
            # the field and polygon builders take.
            opts["scheme"], opts["k"] = scheme, k
        if size is not None and not isinstance(size, GroundSize):
            opts["size"] = size
        if opacity is not None:
            # Named `opacity` here and `alpha` where it reaches matplotlib, as on choropleth.
            opts["alpha"] = opacity
        constant = _constant_colour(opts.get("color"), _POINTS_CALLER, "point")
        if constant is not None:
            opts["color"] = constant  # as text, which a stored figure keeps
        _travel_safe_size_opts(opts)
        symbology = Symbology(
            props={"via": "scatter", "column": column, "size_column": size_column}
        )
        if isinstance(size, GroundSize):
            if size_column is not None:
                raise ValueError(
                    f"{_POINTS_CALLER}: size= is a size on the ground and size_column= sizes markers; "
                    "give one of them"
                )
            symbology = size.described(symbology)
        self._draw(
            LayerRecord(
                "points",
                source=features,
                name=name,
                visible=visible,
                symbology=symbology,
                opts=opts,
            )
        )
        return self

    def layer_style(self, layer_id: str | None = None) -> LayerStyle:
        """Return how a layer of features is drawn, in the terms other mapping programs have.

        Args:
            layer_id: The layer; `None` takes the one drawn last.

        Returns:
            Its shape, its classes and their colours, its outline, width and size.

        Raises:
            KeyError: when no layer has that id.
            ValueError: when the layer is not one of points, lines or polygons, or its colours follow a column without
                steps, or the neighbours of each area, or its points have a size on the ground, which a style file
                cannot say.

        See Also:
            save_style: writes it to a file.
        """
        from digitalearth.static.legends.legend import _legend_spec

        chosen = layer_id or (self.layer_ids[-1] if self.layer_ids else None)
        if chosen is None:
            raise ValueError("Map.layer_style() has no layer to read: draw one first")
        layer = self.get_layer(chosen)
        artist = self.artist(chosen)
        shape = next(
            (name for name, kind in _STYLE_ARTISTS.items() if isinstance(artist, kind)),
            None,
        )
        if shape is None or layer.kind not in _STYLED_KINDS:
            raise ValueError(
                f"layer {chosen!r} ({layer.kind}) is not drawn as points, lines or polygons, which is what a style "
                "file describes"
            )
        if layer.symbology.props.get("via") == FOOTPRINT:
            raise ValueError(
                f"layer {chosen!r} draws its points at their size on the ground, and a style file measures a "
                "marker in pixels"
            )
        if layer.symbology.props.get("via") == "greedy":
            raise ValueError(
                f"layer {chosen!r} colours its areas by their neighbours, and a style file describes colours by "
                "the values of a column"
            )
        look = {**_artist_look(artist, shape), "name": layer.label or chosen}
        encoding = layer.symbology.encoding("color")
        if encoding is None or encoding.field is None or encoding.scale is None:
            return _plain_style(artist, shape, look)
        key = _legend_spec(encoding.scale, artist, None)
        colors = [str(entry.color) for entry in key.entries]
        style = LayerStyle.from_scale(
            shape, encoding.field, encoding.scale, colors, **look
        )
        if not style.is_categorical:
            return style
        # The scale holds its categories as text, and a file says whether a value is text, a number, or true or false.
        table = self.figure_spec.sources[str(layer.source_id)].open()
        own = {str(value): value for value in table[encoding.field].dropna().unique()}
        classes = [
            replace(each, value=own.get(str(each.value), each.value))
            for each in style.classes
        ]
        return LayerStyle(shape, tuple(classes), column=style.column, **look)

    def save_style(
        self, path: str | os.PathLike[str], layer_id: str | None = None
    ) -> Path:
        """Write a layer's style to a file that QGIS and map servers read.

        Read one with `LayerStyle.read(path)`; its `options(table)` are the options of `choropleth()`.

        Args:
            path: Where. `.sld` is the open standard and `.qml` is QGIS's own format.
            layer_id: The layer; `None` takes the one drawn last.

        Returns:
            The path.

        Raises:
            KeyError: when no layer has that id.
            ValueError: for another ending, or for a layer whose style neither format has: see `layer_style`.

        Examples:
            - Take a map's colours to a desktop program:
                ```python
                >>> import tempfile
                >>> from pathlib import Path
                >>> import geopandas as gpd
                >>> from pyramids.feature import FeatureCollection
                >>> from shapely.geometry import box
                >>> from digitalearth import LayerStyle
                >>> from digitalearth import Map
                >>> areas = FeatureCollection(
                ...     {"use": ["farm", "town"]}, geometry=[box(4, 52, 5, 53), box(5, 52, 6, 53)], crs=4326
                ... )
                >>> m = Map(crs=4326).choropleth(areas, column="use", scheme="categorical")
                >>> with tempfile.TemporaryDirectory() as folder:
                ...     style = LayerStyle.read(m.save_style(Path(folder) / "use.sld"))
                >>> [each.value for each in style.classes]
                ['farm', 'town']
                >>> m.close()

                ```
        """
        return self.layer_style(layer_id).write(path)

    @_skips_off_limb
    def labels(
        self,
        features: Any,
        column: str,
        *,
        text_size: float = DEFAULT_LABEL_TEXT_SIZE,
        color: str = DEFAULT_LABEL_COLOR,
        halo_color: str = DEFAULT_LABEL_HALO_COLOR,
        halo_width: float = DEFAULT_LABEL_HALO_WIDTH,
        offset: Any | None = None,
        crs: Any = None,
        name: str | None = None,
        visible: bool = True,
        **opts: Any,
    ) -> Self:
        """Label every feature with the text in ``column`` — one string per feature, from an attribute.

        The static third of order 27's text layers (ST-16, #345). ``WebMap.labels`` shipped first and the
        ``labels`` kind was registered with it, so a caller could label a collection on a web map and not on a
        static one; :meth:`~digitalearth.static.builders.decoration.DecorationMixin.text` is no substitute, since
        it places **one** string at **one** coordinate.

        The keywords are ``WebMap.labels``'s wherever the two tiers can mean the same thing, which is the point
        of the Core contract — one spelling per concept:

        * ``text_size``, ``color`` — the same, with the same defaults, so one call gives one picture. It is
          ``text_size`` and never ``size``: ``size`` is the visual size of a *marker* on every other builder,
          and a keyword cannot mean both. matplotlib's own ``fontsize``/``size`` are refused here rather than
          quietly overwritten.
        * ``halo_color``, ``halo_width`` — MapLibre's text halo is matplotlib's ``path_effects`` stroke: the
          same idea, a different spelling, so the keywords carry across and this builder builds the stroke.
          ``halo_width=0`` draws no halo, and a caller's own ``path_effects=`` replaces it.
        * ``offset`` — carried, and converted. MapLibre measures it in **ems** with y pointing *down*;
          matplotlib in points with y pointing up. Both are resolved in the drawer, so ``offset=(0, -1.2)``
          lifts a label off its point by 1.2 of its own text size on either tier.
        * ``allow_overlap`` — **not** carried, and refused rather than accepted. It asks MapLibre's symbol
          layer to keep colliding labels; matplotlib has no collision index to ask, and draws every label
          wherever it lands. The tier declares that under ``label_collision`` in
          :data:`~digitalearth.static.capabilities.CAPABILITIES`, and the refusal quotes that declaration, so
          the answer a caller gets and the answer a dispatcher reads are one sentence. A crowded column is
          thinned by filtering the features before drawing them.
        * ``crs`` — the Core keyword for this name, and here it has a job the web tier has no use for: it says
          what a collection declaring **no** CRS is measured in, which is the one case pyramids cannot
          reproject. It is never ignored — against a collection with its own CRS it either agrees or is
          refused (see :func:`_labelled_features`).

        Points are labelled at the point; a line or a polygon at its centroid, which is the fallback every
        other reader of vector geometry in this package uses. A feature whose value is missing, and one on the
        far side of a globe, are simply not labelled.

        Args:
            features: A pyramids ``FeatureCollection`` (or a path or URL to one), of any geometry. Only a
                path-backed layer can be written down.
            column: The attribute the label text is read from. Checked when the features are opened, because
                a path-referenced layer has none to check at the call.
            text_size: Text size in points. Named for the text rather than ``size``, which is a marker's size
                everywhere else.
            color: Text colour.
            halo_color: Colour of the outline drawn behind the glyphs, which is what keeps a label legible
                over a raster field or a basemap.
            halo_width: Halo width in points; ``0`` draws none.
            offset: ``(x, y)`` offset in ems — multiples of ``text_size`` — with y **down**, as MapLibre
                measures it; e.g. ``(0, -1.2)`` to lift the label off its point. ``None`` centres it.
            crs: What the features' coordinates are measured in, for a collection that declares none.
                ``None`` (default) reads the collection's own.
            name: The caller's own name for the layer, used as its id and its label; ``None`` (default)
                generates one from the kind, and a name already on the figure is suffixed ``-2``, ``-3``, …
                (#321). Unlike :meth:`~digitalearth.static.builders.decoration.DecorationMixin.text`, it is
                **not** also read as a font family — see :func:`draw_labels`.
            visible: Whether the layer is drawn. ``False`` builds it hidden **and** describes it hidden, so a
                switcher reading the figure agrees with the axes (#327).
            **opts: Forwarded to ``Axes.annotate`` (``fontname``, ``fontweight``, ``rotation``, ``ha``,
                ``va``, ``zorder``, …), the plain ones described beside the layer as on every other builder.

        Returns:
            This map (chainable). The drawn artist is reached with
            :meth:`~digitalearth.static.core.scene.Scene.artist` — ``map.artist()`` for the layer just
            drawn, or ``map.artist(layer_id)`` by name — and a layer the display CRS could not place
            drew nothing, so it is absent from the figure and refused there. See
            :meth:`~digitalearth.static.builders.raster.RasterMixin.field` for why the return value is the
            map rather than the artist (ST-20).

        Raises:
            KeyError: when ``column`` is not one of the features' attributes, naming the ones that are.
            TypeError: when ``features`` is not a vector layer, naming this call and the type.
            ValueError: for a ``column`` that is not a non-empty name; for a ``text_size``, ``halo_width`` or
                ``offset`` a figure could not be written with; for a negative ``halo_width``; for one of the
                keywords in :data:`_LABEL_REFUSED_OPTS`; for an empty collection; or when the CRS question
                above cannot be answered.

        Examples:
            - Label each feature with its ``fid``, and count the annotations drawn:
                ```python
                >>> import matplotlib
                >>> matplotlib.use("Agg")
                >>> from pyramids.feature import FeatureCollection
                >>> from digitalearth.static import Map
                >>> places = FeatureCollection.read_file("tests/data/points.geojson")
                >>> with Map(crs=places.epsg) as canvas:
                ...     _ = canvas.labels(places, "fid", text_size=9.0, name="names")
                ...     len(canvas.artist("names")) == len(places)
                True

                ```

        See Also:
            digitalearth.static.builders.decoration.DecorationMixin.text: one string at one coordinate.
            digitalearth.static.builders.decoration.DecorationMixin.annotate: one string, with an arrow to a point.
        """
        # At the call as well as in the drawer, because the drawer settles the CRS question before it reaches
        # `_vector_input`'s guard — and an array would be refused for declaring no CRS rather than for being
        # an array, which is the wrong answer to the right question.
        require_drawable(features, caller=_LABELS_CALLER, accepts=("vector",))
        refused = sorted(set(opts).intersection(_LABEL_REFUSED_OPTS))
        if refused:
            reasons = "; ".join(
                f"{key}=: {_LABEL_REFUSED_OPTS[key]}" for key in refused
            )
            raise ValueError(f"{_LABELS_CALLER} does not take {refused} — {reasons}")
        if not isinstance(column, str) or not column.strip():
            raise ValueError(
                f"{_LABELS_CALLER} needs column= as the name of an attribute to read the text from; "
                f"got {column!r}"
            )
        text_size = _as_finite(text_size, "text_size", _LABELS_CALLER)
        halo_width = _as_finite(halo_width, "halo_width", _LABELS_CALLER)
        if halo_width < 0:
            raise ValueError(
                f"{_LABELS_CALLER} needs halo_width= as a width, so zero or more; got {halo_width!r}"
            )
        self._draw(
            LayerRecord(
                "labels",
                source=features,
                name=name,
                visible=visible,
                symbology=Symbology(
                    props={
                        "via": "labels",
                        "column": column,
                        "text_size": text_size,
                        "color": color,
                        "halo_color": halo_color,
                        "halo_width": halo_width,
                        # A list, not the caller's tuple: a figure is written to JSON, which has no tuple, so
                        # a described tuple comes back as a list and the two symbologies stop comparing equal
                        # (`travels_in_a_figure`).
                        "offset": _label_offset(offset),
                        # In the shared CRS spelling, as `Map.text(crs=)` records one: a caller may hand in a
                        # CRS object, which a figure written to JSON has no form for.
                        "crs": crs_to_json(crs, "Map.labels(crs=)"),
                    }
                ),
                opts=opts,
            )
        )
        return self

    def grid_points(
        self,
        dataset: Any,
        *,
        name: str | None = None,
        visible: bool = True,
        **opts: Any,
    ) -> Self:
        """Plot raster cell centres as points coloured by value (pyramids ``to_xyz`` → ``ScatterGlyph``).

        Args:
            dataset: A pyramids ``Dataset``, or a path or URL to one (reprojected to the display CRS
                first). Only a path-backed layer can be written down.
            name: The caller's own name for the layer, used as its id and its label; ``None``
                (default) generates one from the kind, and a name already on the figure is suffixed
                ``-2``, ``-3``, … (#321).
            visible: Whether the layer is drawn. ``False`` builds it hidden **and** describes it
                hidden, so a switcher reading the figure agrees with the axes (#327).
            **opts: Styling kwargs, filtered to ``ScatterGlyph``'s accepted options. ``size``
                sets the marker size — the cross-backend spelling, folded onto cleopatra's own
                ``point_size`` constructor keyword by the one place that knows about it.

        Returns:
            This map (chainable). The drawn artist is reached with
            :meth:`~digitalearth.static.core.scene.Scene.artist` — ``map.artist()`` for the layer just
            drawn, or ``map.artist(layer_id)`` by name — and a layer the display CRS could not place
            drew nothing, so it is absent from the figure and refused there. See
            :meth:`~digitalearth.static.builders.raster.RasterMixin.field` for why the return value is the
            map rather than the artist (ST-20).

        Examples:
            - Scatter the raster's valid cell centres and count the resulting layer:
                ```python
                >>> import matplotlib
                >>> matplotlib.use("Agg")
                >>> from pyramids.dataset import Dataset
                >>> from digitalearth.static import Map
                >>> ds = Dataset.read_file("examples/data/acc4000.tif")
                >>> m = Map(crs=ds.epsg)
                >>> _ = m.grid_points(ds)
                >>> len(m.layers)
                1
                >>> m.close()

                ```

        Raises:
            TypeError: when `dataset` is not a raster or a reference to one. A bare numpy array is refused
                here where :meth:`~digitalearth.static.builders.raster.RasterMixin.field` takes one: the cell
                centres come from pyramids' ``to_xyz``, which reads a geo-transform an array does not carry.
        """
        require_drawable(dataset, caller="Map.grid_points()", accepts=("raster",))
        record = LayerRecord(
            "points",
            source=dataset,
            name=name,
            visible=visible,
            symbology=Symbology(props={"via": "grid_points"}),
            opts=opts,
        )
        try:
            self._draw(record)
        except OffLimbError:
            self._skipped_off_limb("grid_points")
        return self

    def point_cloud(
        self, dataset: Any, *, name: str | None = None, visible: bool = True, **opts
    ) -> Self:
        """Alias of :meth:`grid_points` — scatter raster cell centres coloured by value.

        Args:
            dataset: A pyramids ``Dataset``, or a path or URL to one (reprojected to the display CRS
                first). Only a path-backed layer can be written down.
            name: The caller's own name for the layer, used as its id and its label; ``None``
                (default) generates one from the kind, and a name already on the figure is suffixed
                ``-2``, ``-3``, … (#321).
            visible: Whether the layer is drawn. ``False`` builds it hidden **and** describes it
                hidden, so a switcher reading the figure agrees with the drawing (#327).
            **opts: Styling kwargs, forwarded to :meth:`grid_points` unchanged.

        Returns:
            This map (chainable). The drawn artist is reached with
            :meth:`~digitalearth.static.core.scene.Scene.artist` — ``map.artist()`` for the layer just
            drawn, or ``map.artist(layer_id)`` by name — and a layer the display CRS could not place
            drew nothing, so it is absent from the figure and refused there. See
            :meth:`~digitalearth.static.builders.raster.RasterMixin.field` for why the return value is the
            map rather than the artist (ST-20).
        """
        self.grid_points(dataset, name=name, visible=visible, **opts)
        return self

    def grid_cells(
        self,
        dataset: Any,
        band: int = DEFAULT_BAND,
        *,
        name: str | None = None,
        visible: bool = True,
        **opts: Any,
    ) -> Self:
        """Draw raster cells as value-coloured polygons (pyramids ``to_geodataframe`` → ``PolygonGlyph``).

        Args:
            dataset: A pyramids ``Dataset``, or a path or URL to one (reprojected to the display CRS
                first). Only a path-backed layer can be written down.
            band: 1-based band whose values colour the cells.
            name: The caller's own name for the layer, used as its id and its label; ``None``
                (default) generates one from the kind, and a name already on the figure is suffixed
                ``-2``, ``-3``, … (#321).
            visible: Whether the layer is drawn. ``False`` builds it hidden **and** describes it
                hidden, so a switcher reading the figure agrees with the axes (#327).
            **opts: The caller's own engine keywords, handed to ``PolygonGlyph`` as passed and held beside
                the layer rather than recorded in it (see the class docstring). ``PolygonGlyph`` refuses a
                name it does not know rather than dropping it. A ``scheme`` (including
                ``scheme="categorical"``, keyed by a swatch legend) is honoured the same way :meth:`choropleth`
                describes — see ``_polygon_layer``.

        Returns:
            This map (chainable). The drawn artist is reached with
            :meth:`~digitalearth.static.core.scene.Scene.artist` — ``map.artist()`` for the layer just
            drawn, or ``map.artist(layer_id)`` by name — and a layer the display CRS could not place
            drew nothing, so it is absent from the figure and refused there. See
            :meth:`~digitalearth.static.builders.raster.RasterMixin.field` for why the return value is the
            map rather than the artist (ST-20).

        Raises:
            TypeError: when `dataset` is not a raster or a reference to one. A bare numpy array is refused
                here where :meth:`~digitalearth.static.builders.raster.RasterMixin.field` takes one: the cell
                polygons come from pyramids' ``to_geodataframe``, which reads a geo-transform an array does
                not carry.
            ValueError: from ``PolygonGlyph`` for a keyword in ``**opts`` it does not accept, naming the
                ones it does. The layer is dropped from the description again before it propagates.

        Examples:
            - Draw one polygon per raster cell and confirm the count equals rows*columns:
                ```python
                >>> import matplotlib
                >>> matplotlib.use("Agg")
                >>> from pyramids.dataset import Dataset
                >>> from digitalearth.static import Map
                >>> ds = Dataset.read_file("examples/data/acc4000.tif")
                >>> m = Map(crs=ds.epsg)
                >>> _ = m.grid_cells(ds, name="cells")
                >>> cells = m.artist("cells")
                >>> len(cells.get_paths()) == ds.rows * ds.columns
                True
                >>> m.close()

                ```
        """
        require_drawable(dataset, caller="Map.grid_cells()", accepts=("raster",))
        record = LayerRecord(
            # A raster's cells always carry their band's values, so this layer is always a choropleth —
            # `_polygon_kind` is named here for the same reason the outline builders name it: what makes a
            # polygon layer one kind or the other is whether its polygons are filled by a value.
            _polygon_kind(band),
            source=dataset,
            name=name,
            visible=visible,
            symbology=Symbology(props={"via": "grid_cells", "band": band}),
            opts=opts,
        )
        try:
            self._draw(record)
        except OffLimbError:
            self._skipped_off_limb("grid_cells")
        return self

    def _vector(
        self,
        u_dataset: Any,
        v_dataset: Any,
        *,
        kind: str,
        band: int = DEFAULT_BAND,
        name: str | None = None,
        visible: bool = True,
        **opts,
    ) -> Any:
        """Render a vector field from two rasters (u, v) on a shared grid via ``cleopatra.VectorGlyph``.

        Args:
            u_dataset: pyramids ``Dataset`` of the u (eastward) component, or a path or URL to one.
                Only a path-backed layer can be written down — and a u/v pair is not one of those yet,
                because a layer names one source and a field needs two.
            v_dataset: pyramids ``Dataset`` of the v (northward) component, or a path or URL to one.
            kind: ``"quiver"``, ``"barbs"`` or ``"streamplot"``.
            band: 1-based band index read from each dataset.
            name: The caller's own name for the layer, used as its id and its label; ``None``
                (default) generates one from the kind, and a name already on the figure is suffixed
                ``-2``, ``-3``, … (#321).
            visible: Whether the layer is drawn. ``False`` builds it hidden **and** describes it
                hidden, so a switcher reading the figure agrees with the axes (#327).
            **opts: The caller's own engine keywords, handed to ``VectorGlyph`` as passed and held beside
                the layer rather than recorded in it (see the class docstring). ``VectorGlyph`` refuses a
                name it does not know rather than dropping it.

        Returns:
            The vector mappable (registered as a Scene layer).
            ``None`` instead when the data lies entirely outside what the display CRS shows:
            an off-limb draw renders an empty frame rather than raising.

        Raises:
            TypeError: when either component is not a raster or a reference to one. A bare numpy array is
                refused here where :meth:`~digitalearth.static.builders.raster.RasterMixin.field` takes one: the
                two components are read band-by-band through the display-CRS choke point, which places them
                against each other by their geo-transforms.
            ValueError: from ``VectorGlyph`` for a keyword in ``**opts`` it does not accept, naming the
                ones it does. The layer is dropped from the description again before it propagates.
            FileNotFoundError: when a component's path names nothing, or KeyError when no resolver is
                registered for its URL scheme (and ValueError for an empty one). Those come from
                :func:`_opened_component`, which runs **before** the layer is described, so there is
                nothing to drop.
        """
        for component in (u_dataset, v_dataset):
            require_drawable(component, caller=f"Map.{kind}()", accepts=("raster",))
        record = LayerRecord(
            _VECTOR_KINDS[kind],
            # The pair is the source: a field is not drawable from either component alone. It is opened
            # here rather than left to the figure's source table, because that table names **one** source
            # per layer and so has no spelling for a pair — see `_opened_component` (round 2, L7).
            source=(_opened_component(u_dataset), _opened_component(v_dataset)),
            name=name,
            visible=visible,
            symbology=Symbology(props={"via": kind, "band": band}),
            opts=opts,
        )
        try:
            return self._draw(record)
        except OffLimbError:
            self._skipped_off_limb(kind)
            return None

    def quiver(
        self,
        u_dataset: Any,
        v_dataset: Any,
        *,
        name: str | None = None,
        visible: bool = True,
        **kwargs: Any,
    ) -> Self:
        """Draw a vector field as arrows (``VectorGlyph`` ``kind="quiver"``).

        Args:
            u_dataset: pyramids ``Dataset`` of the u (eastward) component, or a path or URL to one.
                Only a path-backed layer can be written down — and a u/v pair is not one of those yet,
                because a layer names one source and a field needs two.
            v_dataset: pyramids ``Dataset`` of the v (northward) component, or a path or URL to one.
            name: The caller's own name for the layer, used as its id and its label; ``None``
                (default) generates one from the kind, and a name already on the figure is suffixed
                ``-2``, ``-3``, … (#321).
            visible: Whether the layer is drawn. ``False`` builds it hidden **and** describes it
                hidden, so a switcher reading the figure agrees with the drawing (#327).
            **kwargs: Forwarded to :meth:`_vector` — ``band`` is the one named argument; the rest is the
                caller's own ``VectorGlyph`` styling, split between the layer's description and the scene
                (see the class docstring).

        Returns:
            This map (chainable). The drawn artist is reached with
            :meth:`~digitalearth.static.core.scene.Scene.artist` — ``map.artist()`` for the layer just
            drawn, or ``map.artist(layer_id)`` by name — and a layer the display CRS could not place
            drew nothing, so it is absent from the figure and refused there. See
            :meth:`~digitalearth.static.builders.raster.RasterMixin.field` for why the return value is the
            map rather than the artist (ST-20).

        Raises:
            ValueError: from ``VectorGlyph`` for a styling keyword it does not accept, or when a component
                is named by an empty string.
            FileNotFoundError: when a component's path names nothing.
            KeyError: when no resolver is registered for a component's URL scheme.
        """
        self._vector(
            u_dataset, v_dataset, kind="quiver", name=name, visible=visible, **kwargs
        )
        return self

    def barbs(
        self,
        u_dataset: Any,
        v_dataset: Any,
        *,
        name: str | None = None,
        visible: bool = True,
        **kwargs,
    ) -> Self:
        """Draw a vector field as wind barbs (``VectorGlyph`` ``kind="barbs"``).

        Args:
            u_dataset: pyramids ``Dataset`` of the u (eastward) component, or a path or URL to one.
                Only a path-backed layer can be written down — and a u/v pair is not one of those yet,
                because a layer names one source and a field needs two.
            v_dataset: pyramids ``Dataset`` of the v (northward) component, or a path or URL to one.
            name: The caller's own name for the layer, used as its id and its label; ``None``
                (default) generates one from the kind, and a name already on the figure is suffixed
                ``-2``, ``-3``, … (#321).
            visible: Whether the layer is drawn. ``False`` builds it hidden **and** describes it
                hidden, so a switcher reading the figure agrees with the drawing (#327).
            **kwargs: Forwarded to :meth:`_vector` — ``band`` is the one named argument; the rest is the
                caller's own ``VectorGlyph`` styling, split between the layer's description and the scene
                (see the class docstring).

        Returns:
            This map (chainable). The drawn artist is reached with
            :meth:`~digitalearth.static.core.scene.Scene.artist` — ``map.artist()`` for the layer just
            drawn, or ``map.artist(layer_id)`` by name — and a layer the display CRS could not place
            drew nothing, so it is absent from the figure and refused there. See
            :meth:`~digitalearth.static.builders.raster.RasterMixin.field` for why the return value is the
            map rather than the artist (ST-20).

        Raises:
            ValueError: from ``VectorGlyph`` for a styling keyword it does not accept, or when a component
                is named by an empty string.
            FileNotFoundError: when a component's path names nothing.
            KeyError: when no resolver is registered for a component's URL scheme.
        """
        self._vector(
            u_dataset, v_dataset, kind="barbs", name=name, visible=visible, **kwargs
        )
        return self

    def streamplot(
        self,
        u_dataset: Any,
        v_dataset: Any,
        *,
        name: str | None = None,
        visible: bool = True,
        **kwargs: Any,
    ) -> Self:
        """Draw a vector field as streamlines (``VectorGlyph`` ``kind="streamplot"``).

        Args:
            u_dataset: pyramids ``Dataset`` of the u (eastward) component, or a path or URL to one.
                Only a path-backed layer can be written down — and a u/v pair is not one of those yet,
                because a layer names one source and a field needs two.
            v_dataset: pyramids ``Dataset`` of the v (northward) component, or a path or URL to one.
            name: The caller's own name for the layer, used as its id and its label; ``None``
                (default) generates one from the kind, and a name already on the figure is suffixed
                ``-2``, ``-3``, … (#321).
            visible: Whether the layer is drawn. ``False`` builds it hidden **and** describes it
                hidden, so a switcher reading the figure agrees with the drawing (#327).
            **kwargs: Forwarded to :meth:`_vector` — ``band`` is the one named argument; the rest is the
                caller's own ``VectorGlyph`` styling, split between the layer's description and the scene
                (see the class docstring).

        Returns:
            This map (chainable). The drawn artist is reached with
            :meth:`~digitalearth.static.core.scene.Scene.artist` — ``map.artist()`` for the layer just
            drawn, or ``map.artist(layer_id)`` by name — and a layer the display CRS could not place
            drew nothing, so it is absent from the figure and refused there. See
            :meth:`~digitalearth.static.builders.raster.RasterMixin.field` for why the return value is the
            map rather than the artist (ST-20).

        Raises:
            ValueError: from ``VectorGlyph`` for a styling keyword it does not accept, or when a component
                is named by an empty string.
            FileNotFoundError: when a component's path names nothing.
            KeyError: when no resolver is registered for a component's URL scheme.
        """
        self._vector(
            u_dataset,
            v_dataset,
            kind="streamplot",
            name=name,
            visible=visible,
            **kwargs,
        )
        return self

    def quiverkey(
        self,
        value: float,
        text: str,
        *,
        x: float = 0.9,
        y: float = 0.95,
        labelpos: str = "E",
        **kwargs,
    ) -> Any:
        """Draw the labelled reference arrow for the most recent :meth:`quiver` layer.

        Places a sample arrow of known magnitude with a label (via ``Axes.quiverkey`` on the stored quiver
        artist), so readers can scale the field. Only ``quiver`` arrows carry a key; ``barbs``/``streamplot``
        do not.

        **Furniture, not a layer, and deliberately a carve-out from ST-20.** It is annotated ``-> Any``
        rather than the ``-> Self`` the chaining contract makes the default for a builder it only looks like
        — one of the two entries in :meth:`field`'s Returns census of those builder carve-outs, with
        :meth:`~digitalearth.static.builders.decoration.DecorationMixin.stock_img` the other. (Figure furniture
        such as :meth:`~digitalearth.static.core.scene.Scene.stamp` and output calls such as ``save`` likewise
        hand back their own object rather than the map, but are not builders and so are not in that census.)
        So, measured on
        a map carrying one ``quiver`` layer: the call hands back matplotlib's ``QuiverKey`` and **not** the
        map, so it does not chain; it registers **no layer**, leaving ``layer_ids`` at
        ``['vectors-1']`` either side of it; the arrow is nonetheless on the shared axes
        (``key in map.ax.get_children()``); and because there is no layer, the key is not reachable through
        :meth:`~digitalearth.static.core.scene.Scene.artist` at all —
        ``map.artist("quiverkey")`` raises ``KeyError("no layer 'quiverkey' on this figure; its layers are
        ['vectors-1']")``, while ``map.artist("vectors-1")`` still hands back the ``Quiver`` the key
        describes.

        That shape is the decision rather than an oversight: the return value *is* the point of the call
        (reposition the key, restyle it, hand it on), as it is for ``save`` and ``stock_img``; and a
        reference arrow explaining the layer beside it is not data a reader would switch off, re-colour or
        key in a legend, which is what a layer buys. ``tests/static/test_quiverkey_is_furniture.py`` pins
        both halves.

        Args:
            value: The reference magnitude the sample arrow represents (data units, e.g. ``10`` for 10 m/s).
            text: The label drawn next to the arrow (e.g. ``"10 m/s"``).
            x: Arrow x position in axes fraction (0–1). Default ``0.9``.
            y: Arrow y position in axes fraction (0–1). Default ``0.95``.
            labelpos: Side of the arrow for the label (``"N"``/``"S"``/``"E"``/``"W"``). Default ``"E"``.
            **kwargs: Forwarded to ``Axes.quiverkey`` (e.g. ``coordinates``, ``color``, ``fontproperties``).

        Returns:
            The :class:`matplotlib.quiver.QuiverKey` added to the axes.

        Raises:
            ValueError: if no :meth:`quiver` layer has been drawn yet (``barbs``/``streamplot`` have no key).
        """
        if self._last_vector is None or self._last_vector[2] != "quiver":
            raise ValueError(
                "quiverkey() needs a prior quiver(...) layer (barbs/streamplot have no key)"
            )
        _, artist, _ = self._last_vector
        return self.ax.quiverkey(artist, x, y, value, text, labelpos=labelpos, **kwargs)

    def _scattered(self, data: Any) -> tuple:
        """Return ``(x, y, z, field)`` for unstructured/point input (Dataset cells or a FeatureCollection).

        Args:
            data: A pyramids ``Dataset``, whose cells become points through ``to_xyz``, or a
                ``FeatureCollection`` of points. Either is reprojected to the display CRS first.

        Returns:
            Three parallel 1-D arrays — the x coordinates, the y coordinates and the value at each point — in
            the display CRS, and the **name** those values are known by: the raster's band or the
            collection's numeric column, as :func:`~digitalearth.static.legends.legend.source_field` spells it. The
            name is returned here rather than resolved again by the drawer because this is where the source is
            opened, and it is what the layer publishes its colour encoding with (#261, order 24).

        Raises:
            ValueError: when a ``FeatureCollection`` carries no numeric column to take the value from,
                since there is nothing to contour.
        """
        if isinstance(data, Dataset):
            xyz = self._reproject(data).io.to_xyz()
            return (
                xyz.iloc[:, 0].to_numpy(),
                xyz.iloc[:, 1].to_numpy(),
                xyz.iloc[:, 2].to_numpy(),
                source_field(data),
            )
        src = get_source(reproject(data, self.crs))
        if src.z is None:
            raise ValueError("FeatureCollection has no numeric value column to contour")
        return src.x.values, src.y.values, src.z.values, source_field(src)

    def _placed_mesh(self, data: Any) -> Any:
        """Put a UGRID mesh into the display CRS.

        A mesh is warped with ``MeshDataset.spatial.to_crs``, which (since pyramids-core 0.73.0, #1404) accepts the
        display CRS in any form ``pyproj.CRS.from_user_input`` takes — an EPSG code, a ``"+proj=..."``
        string, WKT, an ``"ESRI:..."`` code — so the display CRS is handed over as written, exactly as every
        other family does. An orthographic, Robinson or Mollweide display CRS is no longer a special case:
        the warp sends nodes beyond a globe's limb to non-finite coordinates, and the triangles leaning on
        them are then dropped downstream (:func:`_placeable_triangles`), like any other off-view geometry.

        Args:
            data: The pyramids ``MeshDataset`` to place.

        Returns:
            The mesh in the display CRS, or the mesh untouched when it declares no CRS of its own or is
            already in the display one.
        """
        # A mesh with no declared CRS cannot be warped (pyramids refuses, rightly), so it is drawn in its
        # own coordinates — the same bargain a bare numpy array gets.
        held = declared_crs(data)
        if held is None:
            return data
        if same_crs(held, self.crs):
            # Already where it belongs: no warp is required, so the round-trip through pyramids is skipped.
            # Refusing here was round-2 M3 — a mesh in '+proj=robin' drawn on a '+proj=robin' map was turned
            # away for a reprojection it never needed.
            return data
        return reproject(data, self.crs)

    def _unstructured(self, data: Any, band: int = DEFAULT_BAND) -> "_TriInput":
        """Return ``(x, y, z, field, triangles, location)`` for a triangulated render's input.

        ``triangles`` is what tells the drawer which kind of input it got. A **UGRID mesh** answers with its
        own connectivity and with where its values sit; anything scattered answers ``None``, meaning
        "triangulate these points yourself".

        Args:
            data: A pyramids ``Dataset``, ``FeatureCollection`` or ``MeshDataset``.
            band: 1-based step to draw from a mesh variable carrying a time (or layer) axis. Ignored for
                scattered input, whose value belongs to the point.

        Returns:
            _TriInput: the coordinates in the display CRS, the values, the **name** those values are known
            by, the mesh's triangles (``None`` for scattered input, which the drawer triangulates itself)
            and the location the values sit on — ``"node"`` for scattered input, whose value belongs to
            the point.

        Raises:
            ValueError: for the reasons :meth:`_scattered` and the mesh extractor give — no numeric column
                to contour, no data variables on the mesh, or a variable on a location a surface render
                cannot colour.
        """
        from pyramids.netcdf.ugrid.dataset import MeshDataset

        if isinstance(data, MeshDataset):
            src = get_source(self._placed_mesh(data), band=band)
            if not isinstance(src, MeshSource):
                # The mesh branch of the extractor answers with a MeshSource, which is what carries the
                # connectivity. Checked rather than cast: a narrowing that cannot be wrong is still worth
                # one line when being wrong would surface as a missing attribute three frames later.
                raise TypeError(
                    f"the mesh extractor answered a {type(src).__name__}, not a MeshSource"
                )
            return _TriInput(
                src.x.values,
                src.y.values,
                src.z.values,
                source_field(src),
                src.triangles,
                src.location,
            )
        x, y, z, field = self._scattered(data)
        return _TriInput(x, y, z, field, None, "node")

    def _tri(
        self,
        data: Any,
        *,
        kind: str,
        band: int = DEFAULT_BAND,
        name: str | None = None,
        visible: bool = True,
        **opts,
    ) -> Any:
        """Render unstructured data via ``cleopatra.MeshGlyph``, triangulating it if it is not a mesh.

        Args:
            data: A pyramids ``Dataset`` (its cells become points), a ``FeatureCollection``, or a
                ``MeshDataset`` — which keeps its **own** ``face_node_connectivity`` instead of being
                re-triangulated — or a path or URL to one. It is recorded as the layer's source as given,
                so only a path-backed
                layer can be written down.
            kind: The triangulated render to draw (``tricontourf`` / ``tricontour`` /
                ``tripcolor``).
            band: 1-based step to draw from a mesh variable carrying a time (or layer) axis. It reaches
                the drawer on the layer's key channel, the way a clip boundary does; scattered input has
                no step to choose.
            name: The caller's own name for the layer, used as its id and its label; ``None``
                (default) generates one from the kind, and a name already on the figure is suffixed
                ``-2``, ``-3``, … (#321).
            visible: Whether the layer is drawn. ``False`` builds it hidden **and** describes it
                hidden, so a switcher reading the figure agrees with the axes (#327).
            **opts: The caller's own engine keywords, forwarded to the glyph as passed and held beside the
                layer rather than recorded in it (see the class docstring).

        Returns:
            The mappable (registered as a Scene layer), or ``None`` when three points were supplied
            but fewer than three survive the reprojection — a vector warp sends off-view points to
            infinity rather than raising, and losing them all means the same as an off-limb raster:
            nothing on the view to draw.

        Raises:
            ValueError: when fewer than three points were supplied in the first place, which no
                projection can fix.
            AttributeError: from matplotlib for a keyword in ``**opts`` no artist property answers to —
                these renders reach the artist rather than a cleopatra option table, so an unknown name
                is refused there and by its message. The layer is dropped from the description again
                before either propagates.
        """
        # All three triangulated renders describe one thing — a mesh built from scattered points — which is
        # what the registry calls `unstructured`; the render itself is the `via` property.
        record = LayerRecord(
            "unstructured",
            source=data,
            name=name,
            visible=visible,
            # The band travels on the key channel, the way this module already hands a drawer a clip
            # boundary or a reducer: `LayerRecord` carries no data selection, and the raster path resolves
            # its own band in the builder rather than describing it.
            key=band,
            symbology=Symbology(props={"via": kind}),
            opts=opts,
        )
        try:
            return self._draw(record)
        except OffLimbError:
            self._skipped_off_limb(kind)
            return None

    def tricontourf(
        self,
        data: Any,
        *,
        band: int = DEFAULT_BAND,
        name: str | None = None,
        visible: bool = True,
        **kwargs,
    ) -> Self:
        """Filled contours of unstructured/point data (``MeshGlyph`` node data, ``filled=True``).

        Contours are interpolated **between values at the nodes**, so a UGRID mesh is drawable here only
        when its variable sits on the nodes. A face-located mesh is refused by name and pointed at
        :meth:`tripcolor`, which shades each face — averaging the faces onto the nodes to make it work
        would invent data.

        Args:
            data: A pyramids ``Dataset`` (its cells become points), a ``FeatureCollection``, or a
                node-located ``MeshDataset`` — or a path or URL to one. Only a path-backed layer can be
                written down.
            name: The caller's own name for the layer, used as its id and its label; ``None``
                (default) generates one from the kind, and a name already on the figure is suffixed
                ``-2``, ``-3``, … (#321).
            visible: Whether the layer is drawn. ``False`` builds it hidden **and** describes it
                hidden, so a switcher reading the figure agrees with the drawing (#327).
            **kwargs: The caller's own engine styling, forwarded through :meth:`_tri` to the glyph and
                held beside the layer rather than described.

        Returns:
            This map (chainable). The drawn artist is reached with
            :meth:`~digitalearth.static.core.scene.Scene.artist` — ``map.artist()`` for the layer just
            drawn, or ``map.artist(layer_id)`` by name — and a layer the display CRS could not place
            drew nothing, so it is absent from the figure and refused there. See
            :meth:`~digitalearth.static.builders.raster.RasterMixin.field` for why the return value is the
            map rather than the artist (ST-20).

        Raises:
            ValueError: when fewer than three points were supplied, a ``FeatureCollection`` carries no
                numeric column to contour, or a mesh's values sit on its faces rather than its nodes.
            AttributeError: from matplotlib for a styling keyword no artist property answers to.
        """
        self._tri(
            data, kind="tricontourf", band=band, name=name, visible=visible, **kwargs
        )
        return self

    def tricontour(
        self,
        data: Any,
        *,
        band: int = DEFAULT_BAND,
        name: str | None = None,
        visible: bool = True,
        **kwargs,
    ) -> Self:
        """Line contours of unstructured/point data (``MeshGlyph`` node data, ``filled=False``).

        Contours are interpolated **between values at the nodes**, so a UGRID mesh is drawable here only
        when its variable sits on the nodes. A face-located mesh is refused by name and pointed at
        :meth:`tripcolor`, which shades each face — averaging the faces onto the nodes to make it work
        would invent data.

        Args:
            data: A pyramids ``Dataset`` (its cells become points), a ``FeatureCollection``, or a
                node-located ``MeshDataset`` — or a path or URL to one. Only a path-backed layer can be
                written down.
            name: The caller's own name for the layer, used as its id and its label; ``None``
                (default) generates one from the kind, and a name already on the figure is suffixed
                ``-2``, ``-3``, … (#321).
            visible: Whether the layer is drawn. ``False`` builds it hidden **and** describes it
                hidden, so a switcher reading the figure agrees with the drawing (#327).
            **kwargs: The caller's own engine styling, forwarded through :meth:`_tri` to the glyph and
                held beside the layer rather than described.

        Returns:
            This map (chainable). The drawn artist is reached with
            :meth:`~digitalearth.static.core.scene.Scene.artist` — ``map.artist()`` for the layer just
            drawn, or ``map.artist(layer_id)`` by name — and a layer the display CRS could not place
            drew nothing, so it is absent from the figure and refused there. See
            :meth:`~digitalearth.static.builders.raster.RasterMixin.field` for why the return value is the
            map rather than the artist (ST-20).

        Raises:
            ValueError: when fewer than three points were supplied, a ``FeatureCollection`` carries no
                numeric column to contour, or a mesh's values sit on its faces rather than its nodes.
            AttributeError: from matplotlib for a styling keyword no artist property answers to.
        """
        self._tri(
            data, kind="tricontour", band=band, name=name, visible=visible, **kwargs
        )
        return self

    def tripcolor(
        self,
        data: Any,
        *,
        band: int = DEFAULT_BAND,
        name: str | None = None,
        visible: bool = True,
        **kwargs,
    ) -> Self:
        """Flat-shaded triangles of unstructured/point data (``MeshGlyph`` face data).

        This is the render for a **UGRID mesh**: it shades each face its own colour, so a mesh whose
        values sit on the faces is drawn as the mesh actually is. Scattered input is Delaunay-triangulated
        first and each triangle takes the mean of its three nodes.

        Args:
            data: A pyramids ``Dataset`` (its cells become points), a ``FeatureCollection``, or a
                ``MeshDataset`` (drawn on its own ``face_node_connectivity``) — or a path or URL to one.
                Only a path-backed layer can be written down.
            name: The caller's own name for the layer, used as its id and its label; ``None``
                (default) generates one from the kind, and a name already on the figure is suffixed
                ``-2``, ``-3``, … (#321).
            visible: Whether the layer is drawn. ``False`` builds it hidden **and** describes it
                hidden, so a switcher reading the figure agrees with the drawing (#327).
            **kwargs: The caller's own engine styling, forwarded through :meth:`_tri` to the glyph and
                held beside the layer rather than described.

        Returns:
            This map (chainable). The drawn artist is reached with
            :meth:`~digitalearth.static.core.scene.Scene.artist` — ``map.artist()`` for the layer just
            drawn, or ``map.artist(layer_id)`` by name — and a layer the display CRS could not place
            drew nothing, so it is absent from the figure and refused there. See
            :meth:`~digitalearth.static.builders.raster.RasterMixin.field` for why the return value is the
            map rather than the artist (ST-20).

        Raises:
            ValueError: when fewer than three points were supplied, or a ``FeatureCollection`` carries no
                numeric column to colour by. A mesh's values may sit on its faces **or** its nodes here —
                that is the difference between this render and the contour ones.
            AttributeError: from matplotlib for a styling keyword no artist property answers to.
        """
        self._tri(
            data, kind="tripcolor", band=band, name=name, visible=visible, **kwargs
        )
        return self

    @staticmethod
    def _finite_polygons(
        polygons: list[np.ndarray],
        values: np.ndarray | None = None,
    ) -> tuple:
        """Drop polygons with any non-finite vertex (and the matching values).

        On a projected/globe map the far hemisphere reprojects to non-finite coordinates; matplotlib's
        `PolyCollection` would otherwise receive `inf`/`nan` vertices and fail or draw garbage. Keeps
        only fully-finite rings, preserving order and the positional alignment between rings and `values`.

        Args:
            polygons: Polygon rings as `(N, 2)` vertex arrays; any ring with an `inf`/`nan` vertex is
                dropped.
            values: Optional per-polygon scalar values, positionally aligned with `polygons`. When given,
                the same rings are dropped from it so the two stay aligned.

        Returns:
            `(kept_polygons, kept_values)` — the surviving rings, and either the filtered `values` array
            or `None` when `values` was `None`.

        Examples:
            - A ring with an `inf` vertex is dropped along with its value:
                ```python
                >>> import numpy as np
                >>> from digitalearth.static import Map
                >>> good = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]])
                >>> bad = np.array([[0.0, 0.0], [np.inf, 0.0], [1.0, 1.0]])
                >>> kept, vals = Map._finite_polygons([good, bad, good], np.array([10.0, 20.0, 30.0]))
                >>> len(kept)
                2
                >>> vals.tolist()
                [10.0, 30.0]

                ```
            - Without values, only the finite rings come back and the second slot is `None`:
                ```python
                >>> import numpy as np
                >>> from digitalearth.static import Map
                >>> good = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]])
                >>> bad = np.array([[np.nan, 0.0], [1.0, 0.0], [1.0, 1.0]])
                >>> kept, vals = Map._finite_polygons([good, bad])
                >>> len(kept), vals
                (1, None)

                ```
        """
        keep = [i for i, p in enumerate(polygons) if np.isfinite(p).all()]
        kept = [polygons[i] for i in keep]
        return kept, None if values is None else np.asarray(values)[keep]

    @_skips_off_limb
    def choropleth(
        self,
        features: Any,
        column: str,
        *,
        scheme: Any | None = None,
        k: int = 5,
        cmap: Any | None = None,
        opacity: float | None = None,
        name: str | None = None,
        visible: bool = True,
        **opts: Any,
    ) -> Self:
        """Fill polygons coloured by a feature attribute (pyramids `FeatureCollection` → `PolygonGlyph`).

        Args:
            features: A pyramids `FeatureCollection` of polygons, or a path or URL to one
                (reprojected to the display CRS). Only a path-backed layer can be written down.
            column: Name of the column whose values colour the polygons — numeric for a continuous or
                graduated scale, or any nominal labels (strings, region codes, …) under
                `scheme="categorical"`.
            scheme: How the values are classified. `None` (default) is a **continuous** ramp; a named
                scheme (`"quantiles"`, `"fisher_jenks"`, `"equal_interval"`, …) or an explicit
                sequence of bin edges is graduated into `k` classes. An area counts once when they are cut,
                however many parts it has. `"categorical"` gives every
                distinct value its own colour (an unordered attribute such as a land-use class or region
                name — `k` does not apply, and `vmin`/`vmax`/`levels`/`color_scale` are ignored),
                keyed by a swatch legend rather than a colorbar. Spelled the same way, with the same
                default, on every backend: `scheme=None` is a continuous ramp everywhere, so the same
                call classifies identically on all four tiers. Either kind of classification leaves a
                missing value (`NaN`/`None`/`pd.NA`) outside every class, so those features are
                drawn a neutral grey — not dropped, and not painted as the lowest class. A continuous
                ramp has no classes and is left to matplotlib.
            k: Number of classes a named `scheme` is cut into (ignored when `scheme` is `None` or
                `"categorical"`).
            opacity: How opaque the fill is, in `[0, 1]`. This is the spelling `CHANNELS` (in
                `digitalearth.base.spec.encoding`) and the Core contract use, so the same channel is
                written the same way wherever it is offered (#332). Measured, `choropleth` names it on
                all three 2-D tiers — static, web and interactive; the 3-D tier names it only on
                `volume`, not on its polygon builder `extruded_polygons`.
                matplotlib's own `alpha` is what it arrives as. `None` (default) sets no opacity at
                all, which is not the same as `1.0`: measured, `opacity=None` leaves
                `artist.get_alpha()` at `None` — the colormap's own alpha channel still in force —
                while `opacity=1.0` sets it to `1.0`.
            cmap: The colormap the fill is drawn with, forwarded to `PolygonGlyph` exactly as a
                `cmap=` in `**opts` always was. Named in the signature because the Core declares it
                as a keyword of `choropleth` on every tier, and a keyword that works but is not
                written down is one a caller has to read the source to find (#324).
            name: The caller's own name for the layer, used as its id and its label; `None`
                (default) generates one from the kind, and a name already on the figure is suffixed
                `-2`, `-3`, … (#321).
            visible: Whether the layer is drawn. `False` builds it hidden **and** describes it
                hidden, so a switcher reading the figure agrees with the axes (#327).
            **opts: Styling kwargs forwarded to `PolygonGlyph`. For a categorical scheme, `cmap` should
                be a **qualitative** (`ListedColormap`) map — `"tab10"` (the default), `"Set2"`,
                `"Paired"`, … A continuous map (`"coolwarm"`, `"plasma"`) is sampled at evenly-spaced
                points so the categories stay distinct; `"viridis"` is taken for the default and gives
                `"tab10"`. The colours are identical to the web/interactive tiers either way.

        Returns:
            This map (chainable). The drawn artist is reached with
            :meth:`~digitalearth.static.core.scene.Scene.artist` — `map.artist()` for the layer just
            drawn, or `map.artist(layer_id)` by name — and a layer the display CRS could not place
            drew nothing, so it is absent from the figure and refused there. See
            :meth:`~digitalearth.static.builders.raster.RasterMixin.field` for why the return value is the
            map rather than the artist (ST-20).

        Raises:
            KeyError: if `column` names no feature attribute — the refusal names `choropleth()` and
                lists the columns the features do have (via :func:`_require_column`).

        Examples:
            - Colour buffered point features by their `fid` column and count the drawn polygons:
                ```python
                >>> import matplotlib
                >>> matplotlib.use("Agg")
                >>> from pyramids.feature import FeatureCollection
                >>> from digitalearth.static import Map
                >>> fc = FeatureCollection.read_file("tests/data/points.geojson")
                >>> fc["geometry"] = fc.geometry.buffer(500.0)
                >>> m = Map(crs=fc.epsg)
                >>> _ = m.choropleth(fc, column="fid", name="zones")
                >>> len(m.artist("zones").get_paths()) >= len(fc)
                True
                >>> m.close()

                ```
            - Colour by an unordered attribute — one colour per distinct class, keyed by a swatch legend:
                ```python
                >>> fc["zone"] = ["urban", "rural"] * (len(fc) // 2) + ["urban"] * (len(fc) % 2)
                >>> m = Map(crs=fc.epsg)
                >>> _ = m.choropleth(fc, column="zone", scheme="categorical", name="zoning")
                >>> from matplotlib.colors import BoundaryNorm
                >>> norm = m.artist("zoning").norm
                >>> isinstance(norm, BoundaryNorm)  # discrete class codes, not a continuous scale
                True
                >>> [t.get_text() for t in m.layers[-1][0].category_legend.get_texts()]
                ['rural', 'urban']
                >>> m.close()

                ```
        """
        scheme = _resolve_user_defined(scheme, opts)
        if cmap is not None:
            # Straight back into the caller's keywords: this is where `cmap=` has always travelled, so
            # naming it in the signature documents the keyword without moving it.
            opts["cmap"] = cmap
        # The channel is named `opacity` here and `alpha` where it reaches matplotlib, so it travels on
        # under the engine's own spelling — exactly where a caller's `alpha=` always went.
        if opacity is not None:
            opts["alpha"] = opacity
        self._draw(
            LayerRecord(
                # A column is required, so the polygons are always filled by a value: a choropleth.
                _polygon_kind(column),
                source=features,
                name=name,
                visible=visible,
                symbology=Symbology(
                    props={
                        "via": "choropleth",
                        "column": column,
                        "scheme": scheme,
                        "k": k,
                        # A name travels among the keywords; a colormap object is held beside the layer.
                        **({} if isinstance(cmap, str) else palette_record(cmap)),
                    }
                ),
                # The classification is folded into the glyph's keywords by the drawer, so what the figure
                # records is the call the caller made; their own engine keywords travel beside it.
                opts=opts,
            )
        )
        return self

    @_skips_off_limb
    def polygons(
        self,
        features: Any,
        *,
        column: str | None = None,
        scheme: Any | None = None,
        k: int = 5,
        cmap: Any | None = None,
        opacity: float | None = None,
        name: str | None = None,
        visible: bool = True,
        **opts: Any,
    ) -> Self:
        """Draw polygons — outlines, or a fill coloured by `column` (pyramids `FeatureCollection`).

        Without `column` this draws outlines with no fill (`PolygonGlyph` outline mode); with one it
        fills them coloured by that attribute, the same render :meth:`choropleth` draws — the Core declares
        `polygons` with the full colour vocabulary, so the two are one builder here as on the other tiers
        (#332).

        Args:
            features: A pyramids `FeatureCollection` of polygons, or a path or URL to one
                (reprojected to the display CRS). Only a path-backed layer can be written down.
            column: The column whose values fill the polygons; `None` (default) draws unfilled outlines.
                The Core spelling, the same one :meth:`choropleth` and the web/interactive tiers use.
            scheme: How `column` is classified — `None` (default) is a continuous ramp, a named scheme
                (`"quantiles"`, `"equal_interval"`, …) cuts it into `k` classes, and `"categorical"`
                gives every distinct value its own colour. `"greedy"` needs no `column`: it fills the areas so that
                no two neighbours have the same colour. The colours mean nothing else, so they have no legend.
                Neighbours are areas that touch; two that overlap, even by a sliver, do not count, and can get the
                same colour.
            k: Number of classes a named `scheme` is cut into; ignored when `scheme` is `None`,
                `"categorical"` or `"greedy"`.
            cmap: The colormap the fill is drawn with; `None` leaves cleopatra's default.
            opacity: How opaque the layer is, in `[0, 1]`. The spelling
                :data:`~digitalearth.base.spec.encoding.CHANNELS` and the Core contract use (#332);
                `None` (default) sets no opacity at all, and matplotlib's own `alpha` is what it
                arrives as.
            name: The caller's own name for the layer, used as its id and its label; `None`
                (default) generates one from the kind, and a name already on the figure is suffixed
                `-2`, `-3`, … (#321).
            visible: Whether the layer is drawn. `False` builds it hidden **and** describes it
                hidden, so a switcher reading the figure agrees with the axes (#327).
            **opts: Styling kwargs, filtered to `PolygonGlyph`'s accepted options.

        Returns:
            This map (chainable). The drawn artist is reached with
            :meth:`~digitalearth.static.core.scene.Scene.artist` — `map.artist()` for the layer just
            drawn, or `map.artist(layer_id)` by name — and a layer the display CRS could not place
            drew nothing, so it is absent from the figure and refused there. See
            :meth:`~digitalearth.static.builders.raster.RasterMixin.field` for why the return value is the
            map rather than the artist (ST-20).

        Raises:
            ValueError: if `scheme` is given with no `column` to classify — a scheme classifies a
                column, so one with nothing to classify is refused rather than silently ignored (#331); or
                if `scheme="greedy"` is given with a `column`, which it does not read; or
                if `color` is a `matplotlib.colors.Normalize` or cleopatra `ColorScaling` while
                `column` is `None` — an outline layer draws a uniform fill with no values to scale, so a
                colour *scaling* is refused; pass `column=` to colour polygons by a column.
            KeyError: if `column` names no feature attribute — the refusal names `choropleth()` and
                lists the columns the features do have (via :func:`_require_column`). A filled `polygons`
                layer draws through the `choropleth` recipe, so a non-numeric `column` on a continuous or
                graduated ramp raises `ValueError` from the same recipe, also naming `choropleth()`.

        Examples:
            - Colour nine cells so that no two that touch look the same:
                ```python
                >>> import matplotlib
                >>> matplotlib.use("Agg")
                >>> import geopandas as gpd
                >>> from pyramids.feature import FeatureCollection
                >>> from shapely.geometry import box
                >>> from digitalearth.static import Map
                >>> cells = [box(i, j, i + 1, j + 1) for j in range(3) for i in range(3)]
                >>> areas = FeatureCollection(gpd.GeoDataFrame(geometry=cells, crs=4326))
                >>> with Map(crs=4326) as m:
                ...     _ = m.polygons(areas, scheme="greedy")
                ...     m.artist().get_array().astype(int).tolist()
                [0, 1, 0, 2, 3, 2, 0, 1, 0]

                ```
        """
        greedy = _is_greedy_scheme(scheme)
        if greedy and column is not None:
            raise ValueError(
                f"{_POLYGONS_CALLER}: scheme='greedy' colours areas by their neighbours, so it takes no column="
            )
        if scheme is not None and not column and not greedy:
            # A scheme classifies a column, so one with no column to classify is a dropped styling request:
            # an outline-only `polygons` layer silently ignored it. Refuse it by name, as `points` and the
            # interactive tier do (#331, #332), rather than drawing plain outlines and saying nothing.
            raise ValueError(
                f"{_POLYGONS_CALLER}: scheme= classifies column=, which was not given; "
                "name the column to classify, or drop scheme="
            )
        if cmap is not None:
            opts["cmap"] = cmap
        if opacity is not None:
            opts["alpha"] = opacity
        if column is None and not greedy:
            _refuse_colour_norm(
                opts.get("color"),
                _POLYGONS_CALLER,
                "polygons() draws a uniform fill with no values to scale — pass column= to "
                "colour polygons by a column.",
            )
            self._draw(
                LayerRecord(
                    _polygon_kind(
                        None
                    ),  # outlines only, whatever the collection carries
                    source=features,
                    name=name,
                    visible=visible,
                    symbology=Symbology(props={"via": "shapes"}),
                    opts=opts,
                )
            )
            return self
        # A filled polygon layer is a choropleth: it records the same kind and is drawn by the same recipe, or by
        # its own where the colours come from the neighbours.
        recipe = (
            {"via": "greedy"}
            if greedy
            else {"via": "choropleth", "column": column, "scheme": scheme, "k": k}
        )
        self._draw(
            LayerRecord(
                _polygon_kind(scheme if greedy else column),
                source=features,
                name=name,
                visible=visible,
                symbology=Symbology(
                    props={
                        **recipe,
                        # A name travels among the keywords; a colormap object is held beside the layer.
                        **({} if isinstance(cmap, str) else palette_record(cmap)),
                    }
                ),
                opts=opts,
            )
        )
        return self

    def _clip_geometry(self, clip: Any) -> Any:
        """Resolve a clip boundary to a single geometry in the display CRS, or ``None``.

        Accepts a pyramids ``FeatureCollection`` / geopandas ``GeoDataFrame``/``GeoSeries`` (reprojected to the
        display CRS and unioned) or a shapely geometry (assumed already in the display CRS). ``None`` → no clip.

        Args:
            clip: A ``FeatureCollection``/``GeoDataFrame``/``GeoSeries`` (reprojected + unioned), a shapely
                geometry already in the display CRS, or ``None``.

        Returns:
            A single shapely geometry in the display CRS, or ``None`` when ``clip`` is ``None``.
        """
        if clip is None:
            return None
        if hasattr(clip, "to_crs"):  # FeatureCollection / GeoDataFrame / GeoSeries
            geoms = clip.to_crs(self.crs)
            geoms = geoms.geometry if hasattr(geoms, "geometry") else geoms
            return geoms.union_all()
        return clip  # shapely geometry, assumed already in the display CRS

    @staticmethod
    def _finite_point_xy(geom: Any, values: np.ndarray | None = None):
        """Return ``(xs, ys, values)`` for points with finite coordinates.

        Points that reproject to non-finite coordinates (the far side of a clipped/globe display CRS) are
        dropped — together with their matching ``values`` — so downstream tessellation / binning / KDE never
        receives ``inf`` / ``nan``.

        This is now a thin adapter over :class:`~digitalearth.base.points.PointArrays`, which is this helper
        lifted into `base/` so the other three tiers stop hand-rolling it. Kept as a method because the three
        call sites here want the flat ``(xs, ys, values)`` triple rather than the value object.

        Args:
            geom: A geopandas point ``GeoSeries`` (already in the display CRS).
            values: Optional per-point array aligned with ``geom``; filtered by the same finite mask.

        Returns:
            tuple: ``(xs, ys, values)`` numpy arrays of finite points; ``values`` is ``None`` when not given.
        """
        points, (filtered,) = PointArrays.of(geom.x, geom.y).finite(values)
        return points.x, points.y, filtered

    @_skips_off_limb
    def voronoi(
        self,
        features: Any,
        column: str | None = None,
        *,
        clip: Any = None,
        name: str | None = None,
        visible: bool = True,
        **opts,
    ) -> Self:
        """Voronoi diagram of a point ``FeatureCollection`` (pyramids points → cells → ``PolygonGlyph``).

        Tessellates the points into Voronoi cells (``shapely.voronoi_polygons`` with ``ordered=True``, so cell
        *i* belongs to point *i*) and renders them. With ``column`` the cells are filled and coloured by that
        point's value (like :meth:`choropleth`); without it only the cell outlines are drawn (like
        :meth:`polygons`). Points that reproject to non-finite coordinates (the far side of a clipped/globe
        display CRS), and duplicate points, produce no cell and are silently skipped.

        Args:
            features: A pyramids ``FeatureCollection`` of point geometries, or a path or URL to one
                (reprojected to the display CRS). Only a path-backed layer can be written down.
            column: Name of the numeric column whose value colours each cell, or ``None`` for outlines only.
            clip: Optional boundary the cells are clipped to — a ``FeatureCollection``/``GeoDataFrame`` (reprojected
                to the display CRS) or a shapely geometry already in the display CRS. ``None`` leaves shapely's
                default bounded cells.
            name: The caller's own name for the layer, used as its id and its label; ``None``
                (default) generates one from the kind, and a name already on the figure is suffixed
                ``-2``, ``-3``, … (#321).
            visible: Whether the layer is drawn. ``False`` builds it hidden **and** describes it
                hidden, so a switcher reading the figure agrees with the axes (#327).
            **opts: Styling kwargs forwarded to ``PolygonGlyph``. Pass ``scheme`` (e.g. ``"quantiles"`` /
                ``"fisher_jenks"``) + ``k`` to colour cells by discrete classes instead of a continuous scale,
                or ``scheme="categorical"`` for one colour per distinct value (keyed by a swatch legend the same
                way :meth:`choropleth` describes — see ``_polygon_layer``).

        Returns:
            This map (chainable). The drawn artist is reached with
            :meth:`~digitalearth.static.core.scene.Scene.artist` — ``map.artist()`` for the layer just
            drawn, or ``map.artist(layer_id)`` by name — and a layer the display CRS could not place
            drew nothing, so it is absent from the figure and refused there. See
            :meth:`~digitalearth.static.builders.raster.RasterMixin.field` for why the return value is the
            map rather than the artist (ST-20).

        Raises:
            ValueError: if ``features`` is not all single ``Point`` geometries.
            KeyError: if ``column`` names no feature attribute — the refusal names ``voronoi()`` and lists
                the columns the features do have (via :func:`_require_column`).

        Examples:
            - Tessellate the point fixture and colour the cells by ``fid``:
                ```python
                >>> import matplotlib
                >>> matplotlib.use("Agg")
                >>> from pyramids.feature import FeatureCollection
                >>> from digitalearth.static import Map
                >>> fc = FeatureCollection.read_file("tests/data/points.geojson")
                >>> m = Map(crs=fc.epsg)
                >>> _ = m.voronoi(fc, column="fid")
                >>> len(m.layers)
                1
                >>> m.close()

                ```
        """
        self._draw(
            LayerRecord(
                # With a column the cells are filled by its value, without one only their outlines are
                # drawn — the same recipe, two kinds, decided by the argument rather than by the drawing.
                _polygon_kind(column),
                source=features,
                name=name,
                visible=visible,
                symbology=Symbology(props={"via": "voronoi", "column": column}),
                opts=opts,
                # The boundary is a shapely geometry or a feature collection: a figure written to JSON has
                # no spelling for either, and two symbologies holding a GeoDataFrame cannot be compared at
                # all. It travels with the scene instead, and is forgotten with the layer.
                key=clip,
            )
        )
        return self

    @staticmethod
    def _scale_factors(values: np.ndarray, limits: tuple[float, float]) -> np.ndarray:
        """Linearly map ``values`` onto ``limits`` (a constant input maps to the midpoint factor).

        Args:
            values: Per-feature magnitudes to normalise.
            limits: ``(min, max)`` output range the smallest / largest value map to.

        Returns:
            np.ndarray: Per-feature scale factors spanning ``limits``, the same shape as ``values``.
        """
        lo, hi = limits
        vmin, vmax = np.nanmin(values), np.nanmax(values)
        if vmax > vmin:
            return lo + (values - vmin) * (hi - lo) / (vmax - vmin)
        return np.full(values.shape, (lo + hi) / 2.0)

    @_skips_off_limb
    def cartogram(
        self,
        features: Any,
        scale: str,
        column: str | None = None,
        *,
        limits: tuple[float, float] = (0.2, 1.0),
        name: str | None = None,
        visible: bool = True,
        **opts,
    ) -> Self:
        """Cartogram: scale each polygon about its centroid by a value column (pyramids → ``PolygonGlyph``).

        Each feature's geometry is affine-scaled about its own centroid by a factor derived from ``scale``
        (linearly normalised across the layer to ``limits``), distorting area to encode magnitude. With
        ``column`` the scaled polygons are filled and coloured by that column (like :meth:`choropleth`);
        without it only the outlines are drawn (like :meth:`polygons`).

        Args:
            features: A pyramids ``FeatureCollection`` of polygon geometries, or a path or URL to one
                (reprojected to the display CRS). Only a path-backed layer can be written down.
            scale: Name of the numeric column whose value sets each feature's size (normalised to ``limits``).
            column: Optional column whose value colours each scaled polygon, or ``None`` for outlines only.
            limits: ``(min, max)`` scale factors mapped to the smallest/largest ``scale`` value.
            name: The caller's own name for the layer, used as its id and its label; ``None``
                (default) generates one from the kind, and a name already on the figure is suffixed
                ``-2``, ``-3``, … (#321).
            visible: Whether the layer is drawn. ``False`` builds it hidden **and** describes it
                hidden, so a switcher reading the figure agrees with the axes (#327).
            **opts: Styling kwargs forwarded to ``PolygonGlyph``. Pass ``scheme`` (e.g. ``"quantiles"`` /
                ``"fisher_jenks"``) + ``k`` to colour by discrete classes instead of a continuous scale, or
                ``scheme="categorical"`` for one colour per distinct value (keyed by a swatch legend the same
                way :meth:`choropleth` describes — see ``_polygon_layer``).

        Returns:
            This map (chainable). The drawn artist is reached with
            :meth:`~digitalearth.static.core.scene.Scene.artist` — ``map.artist()`` for the layer just
            drawn, or ``map.artist(layer_id)`` by name — and a layer the display CRS could not place
            drew nothing, so it is absent from the figure and refused there. See
            :meth:`~digitalearth.static.builders.raster.RasterMixin.field` for why the return value is the
            map rather than the artist (ST-20).

        Raises:
            ValueError: if ``features`` contains non-polygon geometry, or if ``scale`` names a column that
                does not hold numbers (the sizing factor needs numeric values).
            KeyError: if ``scale`` or ``column`` names no feature attribute — the refusal names
                ``cartogram()`` and lists the columns the features do have (via :func:`_require_column`).

        Examples:
            - Scale buffered points by ``fid`` and colour them by the same column:
                ```python
                >>> import matplotlib
                >>> matplotlib.use("Agg")
                >>> from pyramids.feature import FeatureCollection
                >>> from digitalearth.static import Map
                >>> fc = FeatureCollection.read_file("tests/data/points.geojson")
                >>> fc["geometry"] = fc.geometry.buffer(500.0)
                >>> m = Map(crs=fc.epsg)
                >>> _ = m.cartogram(fc, scale="fid", column="fid")
                >>> len(m.layers)
                1
                >>> m.close()

                ```
        """
        self._draw(
            LayerRecord(
                # As in `voronoi`: a column fills the scaled polygons, no column leaves their outlines.
                _polygon_kind(column),
                source=features,
                name=name,
                visible=visible,
                symbology=Symbology(
                    props={
                        "via": "cartogram",
                        "scale": scale,
                        "column": column,
                        "limits": tuple(limits),
                    }
                ),
                opts=opts,
            )
        )
        return self

    @staticmethod
    def _quadtree_cells(
        xs: np.ndarray,
        ys: np.ndarray,
        agg_fn: Any,
        nmax: int,
        nmin: int,
        max_depth: int = 20,
    ) -> list[tuple[float, float, float, float, float]]:
        """Recursively split the points' bbox into quadrants until each cell holds ``<= nmax`` points.

        Returns ``(xmin, ymin, xmax, ymax, value)`` per kept cell, where ``value = agg_fn(point_indices)``.
        A cell with fewer than ``nmin`` points is dropped; splitting stops at ``max_depth`` and when a split
        makes no progress (all points fall in one child), so coincident points cannot recurse forever.

        Args:
            xs: Finite point x-coordinates.
            ys: Finite point y-coordinates, aligned with ``xs``.
            agg_fn: Callable mapping an index array of the points in a cell to that cell's scalar value.
            nmax: Maximum points in a cell before it is split.
            nmin: Cells with fewer than this many points are dropped.
            max_depth: Hard recursion-depth cap guarding against coincident points. Default 20.

        Returns:
            list[tuple]: ``(xmin, ymin, xmax, ymax, value)`` for each kept cell.
        """
        x0, x1 = float(np.min(xs)), float(np.max(xs))
        y0, y1 = float(np.min(ys)), float(np.max(ys))
        if x1 <= x0:
            x1 = x0 + 1.0
        if y1 <= y0:
            y1 = y0 + 1.0
        out: list[tuple[float, float, float, float, float]] = []
        stack = [(x0, y0, x1, y1, np.arange(len(xs)), 0)]
        while stack:
            xmin, ymin, xmax, ymax, idx, depth = stack.pop()
            n = len(idx)
            if n == 0:
                continue
            if n <= nmax or depth >= max_depth:
                if n >= nmin:
                    out.append((xmin, ymin, xmax, ymax, float(agg_fn(idx))))
                continue
            quads = _quadrants(xs, ys, idx, (xmin, ymin, xmax, ymax))
            if _split_made_no_progress(quads, n):
                # Coincident points: every child holds the whole cell, so splitting again would recurse
                # forever. The cell is kept whole instead.
                if n >= nmin:
                    out.append((xmin, ymin, xmax, ymax, float(agg_fn(idx))))
                continue
            for qx0, qy0, qx1, qy1, qidx in quads:
                stack.append((qx0, qy0, qx1, qy1, qidx, depth + 1))
        return out

    @_skips_off_limb
    def quadtree(
        self,
        features: Any,
        column: str | None = None,
        *,
        agg: Any = DEFAULT_QUADTREE_AGG,
        nmax: int = 100,
        nmin: int = 0,
        clip: Any = None,
        name: str | None = None,
        visible: bool = True,
        **opts,
    ) -> Self:
        """Quadtree choropleth: aggregate points into adaptive cells (pyramids points → ``PolygonGlyph``).

        Recursively splits the points' bounding box into quadrants until each cell holds ``<= nmax`` points,
        then colours each cell by an aggregate of ``column`` (or the point **count** when ``column`` is
        ``None``). The cells are always filled (a quadtree is a choropleth).

        Args:
            features: A pyramids ``FeatureCollection`` of point geometries, or a path or URL to one
                (reprojected to the display CRS). Only a path-backed layer can be written down.
            column: Numeric column aggregated per cell, or ``None`` to colour by point count (density).
            agg: Per-cell reducer — one of ``"mean"``/``"sum"``/``"median"``/``"min"``/``"max"``/``"std"``/
                ``"count"`` or a callable taking a 1-D array. Ignored when ``column`` is ``None`` (count).
                A **name** is recorded in the figure, because it decides which values the cells carry and
                every reader resolves it to the same reducer. A **callable** is held beside the layer like
                any other engine object, so a figure read back elsewhere aggregates by
                :data:`DEFAULT_QUADTREE_AGG` instead.
            nmax: Maximum points in a cell before it is split (smaller → finer grid).
            nmin: Cells with fewer than this many points are dropped.
            clip: Optional boundary the cells are clipped to (``FeatureCollection``/``GeoDataFrame`` reprojected,
                or a shapely geometry in the display CRS). ``None`` keeps the full rectangular cells.
            name: The caller's own name for the layer, used as its id and its label; ``None``
                (default) generates one from the kind, and a name already on the figure is suffixed
                ``-2``, ``-3``, … (#321).
            visible: Whether the layer is drawn. ``False`` builds it hidden **and** describes it
                hidden, so a switcher reading the figure agrees with the axes (#327).
            **opts: Styling kwargs forwarded to ``PolygonGlyph``. Pass ``scheme`` (e.g. ``"quantiles"`` /
                ``"fisher_jenks"``) + ``k`` to colour cells by discrete classes instead of a continuous scale,
                or ``scheme="categorical"`` for one colour per distinct value (keyed by a swatch legend the same
                way :meth:`choropleth` describes — see ``_polygon_layer``).

        Returns:
            This map (chainable). The drawn artist is reached with
            :meth:`~digitalearth.static.core.scene.Scene.artist` — ``map.artist()`` for the layer just
            drawn, or ``map.artist(layer_id)`` by name — and a layer the display CRS could not place
            drew nothing, so it is absent from the figure and refused there. See
            :meth:`~digitalearth.static.builders.raster.RasterMixin.field` for why the return value is the
            map rather than the artist (ST-20).

        Raises:
            ValueError: if ``features`` is not all single ``Point`` geometries, if ``agg`` is an unknown
                name, or if ``column`` names a column that does not hold numbers (the aggregate needs them).
            KeyError: if ``column`` names no feature attribute — the refusal names ``quadtree()`` and lists
                the columns the features do have (via :func:`_require_column`).

        Examples:
            - Aggregate the point fixture into a fine density grid:
                ```python
                >>> import matplotlib
                >>> matplotlib.use("Agg")
                >>> from pyramids.feature import FeatureCollection
                >>> from digitalearth.static import Map
                >>> fc = FeatureCollection.read_file("tests/data/points.geojson")
                >>> m = Map(crs=fc.epsg)
                >>> _ = m.quadtree(fc, nmax=1)
                >>> len(m.layers)
                1
                >>> m.close()

                ```
        """
        recorded_agg, held_agg = _described_agg(agg)
        self._draw(
            LayerRecord(
                # A quadtree is always filled — by the column's aggregate, or by the point count.
                _polygon_kind(column or "count"),
                source=features,
                name=name,
                visible=visible,
                symbology=Symbology(
                    props={
                        "via": "quadtree",
                        "column": column,
                        "agg": recorded_agg,
                        "nmax": nmax,
                        "nmin": nmin,
                    }
                ),
                opts=opts,
                # What a figure cannot carry: `clip` is a geometry (see `voronoi`), and a reducer the
                # caller wrote themselves is a function. A *named* reducer is a plain string that decides
                # which values the cells carry, so it is described rather than held (round 2, M2).
                key=(held_agg, clip),
            )
        )
        return self

    def _clip_path(self, clip: Any) -> MplPath | None:
        """Resolve a clip boundary to a matplotlib ``Path`` (data coords) for contour clipping, or ``None``.

        Reuses :meth:`_clip_geometry` to reproject/union the boundary, then makes one path of all its polygons, with
        their holes left open: contours are cut off at the shore of a lake too.

        Args:
            clip: A clip boundary accepted by :meth:`_clip_geometry`, or ``None``.

        Returns:
            matplotlib.path.Path | None: A path (in data coords) covering the boundary polygons, or ``None``
            when there is no usable boundary.
        """
        parts = _PolygonParts.of([self._clip_geometry(clip) or Polygon()])
        if not parts.outlines:
            return None
        return MplPath.make_compound_path(
            *(
                _with_holes(outline, holes)
                for outline, holes in zip(parts.outlines, parts.holes)
            )
        )

    @_skips_off_limb
    def hexbin(
        self,
        features: Any,
        column: str | None = None,
        *,
        reduce: Any = DEFAULT_HEXBIN_REDUCE,
        gridsize: Any = 50,
        min_count: int | None = None,
        name: str | None = None,
        visible: bool = True,
        **opts: Any,
    ) -> Self:
        """Aggregate points onto a hexagonal lattice and colour each cell (pyramids points → ``HexbinGlyph``).

        The discrete counterpart of :meth:`kde`: with no ``column`` each cell is coloured by how many points
        fell in it, and with one by the ``reduce`` of their values — a number read straight off the colour
        key, with none of the over-plotting a dense scatter has. The points are reprojected to the display
        CRS first and the lattice is laid there, so the cells are regular on the map rather than equal-area
        on the ground. The layer is a ``choropleth`` of the aggregate, as :meth:`quadtree`'s is.

        Args:
            features: A pyramids ``FeatureCollection`` of point geometries, or a path or URL to one
                (reprojected to the display CRS). Only a path-backed layer can be written down.
            column: Numeric column aggregated per cell, or ``None`` (default) to count the points.
            reduce: How a cell's values aggregate: ``"mean"`` (default), ``"sum"``, ``"min"``, ``"max"``,
                ``"std"``, ``"count"``, or a function of an array. A named reducer is written into the
                figure; a function is held beside the layer, and a figure read back elsewhere falls back to
                ``"mean"``. Ignored without a ``column``.
            gridsize: Hexagons across the binned window — a whole number, or an ``(nx, ny)`` pair of
                them. One cell across is the smallest lattice there is, so the counts must be positive.
            min_count: Leave out cells with fewer points than this, as a whole number of points.
                ``None`` (default) leaves out the empty cells of a count map — which cleopatra would
                otherwise draw as zeros across the whole window — and is cleopatra's own default with a
                ``column``.
            name: The caller's own name for the layer, used as its id and its label; ``None``
                (default) generates one from the kind, and a name already on the figure is suffixed
                ``-2``, ``-3``, … (#321).
            visible: Whether the layer is drawn. ``False`` builds it hidden **and** describes it
                hidden, so a switcher reading the figure agrees with the axes (#327).
            **opts: Further ``HexbinGlyph`` options and the shared styling (``cmap``, ``vmin``, ``vmax``,
                ``scheme``, ``k``, ``color_scale``, ``edge_color``, ``line_width``, ``extent``, …).

        Returns:
            This map (chainable). The drawn artist is reached with
            :meth:`~digitalearth.static.core.scene.Scene.artist` — ``map.artist()`` for the layer just
            drawn, or ``map.artist(layer_id)`` by name — and a layer the display CRS could not place
            drew nothing, so it is absent from the figure and refused there. See
            :meth:`~digitalearth.static.builders.raster.RasterMixin.field` for why the return value is the
            map rather than the artist (ST-20).

        Raises:
            ValueError: if ``features`` is empty or holds non-point geometry; if ``gridsize`` is not a
                positive whole number (or a pair of them), or ``min_count`` is not a non-negative whole
                number — both are checked in the builder, since unchecked they reach matplotlib's
                ``hexbin`` and come back as arithmetic naming neither the method nor the argument; or if
                ``column`` names a column that does not hold numbers, which the reducer needs.
            KeyError: if ``column`` names no feature attribute — the refusal names ``hexbin()``, the
                keyword and the column, and lists the columns the features do have.

        Examples:
            - Count the points per cell; three coincident points are one cell holding 3:
                ```python
                >>> import matplotlib
                >>> matplotlib.use("Agg")
                >>> import geopandas as gpd
                >>> from shapely.geometry import Point
                >>> from pyramids.feature import FeatureCollection
                >>> from digitalearth import Map
                >>> wells = FeatureCollection(gpd.GeoDataFrame(
                ...     {"depth": [2.0, 4.0, 6.0, 100.0]},
                ...     geometry=[Point(0, 0), Point(0, 0), Point(0, 0), Point(8, 8)],
                ...     crs="EPSG:4326",
                ... ))
                >>> m = Map(crs=4326)
                >>> _ = m.hexbin(wells, gridsize=4, name="counts")
                >>> sorted(m.artist("counts").get_array().tolist())
                [1.0, 3.0]
                >>> m.close()

                ```
            - Aggregate a column instead; the origin cell is the mean of 2, 4 and 6:
                ```python
                >>> import matplotlib
                >>> matplotlib.use("Agg")
                >>> import geopandas as gpd
                >>> from shapely.geometry import Point
                >>> from pyramids.feature import FeatureCollection
                >>> from digitalearth import Map
                >>> wells = FeatureCollection(gpd.GeoDataFrame(
                ...     {"depth": [2.0, 4.0, 6.0, 100.0]},
                ...     geometry=[Point(0, 0), Point(0, 0), Point(0, 0), Point(8, 8)],
                ...     crs="EPSG:4326",
                ... ))
                >>> m = Map(crs=4326)
                >>> _ = m.hexbin(wells, "depth", reduce="mean", gridsize=4, name="depths")
                >>> sorted(m.artist("depths").get_array().tolist())
                [4.0, 100.0]
                >>> m.figure_spec.layers.get(m.layer_ids[-1]).symbology.props["via"]
                'hexbin'
                >>> m.close()

                ```
            - A lattice nothing could be binned onto is refused here, naming the argument, rather than
              surfacing as matplotlib arithmetic several frames down:
                ```python
                >>> import matplotlib
                >>> matplotlib.use("Agg")
                >>> import geopandas as gpd
                >>> from shapely.geometry import Point
                >>> from pyramids.feature import FeatureCollection
                >>> from digitalearth import Map
                >>> wells = FeatureCollection(gpd.GeoDataFrame(
                ...     {"depth": [2.0, 4.0]},
                ...     geometry=[Point(0, 0), Point(8, 8)],
                ...     crs="EPSG:4326",
                ... ))
                >>> m = Map(crs=4326)
                >>> for lattice in ({"gridsize": 0}, {"gridsize": 4, "min_count": -1}):
                ...     try:
                ...         m.hexbin(wells, **lattice)
                ...     except ValueError as error:
                ...         print(error)
                hexbin() needs gridsize= as a whole number >= 1; got 0
                hexbin() needs min_count= as a whole number >= 0; got -1
                >>> m.close()

                ```
            - A ``column`` these features do not carry is named with the columns they do, and one that
              holds text is refused for what the reducer cannot do with it:
                ```python
                >>> import matplotlib
                >>> matplotlib.use("Agg")
                >>> import geopandas as gpd
                >>> from shapely.geometry import Point
                >>> from pyramids.feature import FeatureCollection
                >>> from digitalearth import Map
                >>> wells = FeatureCollection(gpd.GeoDataFrame(
                ...     {"depth": [2.0, 4.0], "site": ["north", "south"]},
                ...     geometry=[Point(0, 0), Point(8, 8)],
                ...     crs="EPSG:4326",
                ... ))
                >>> m = Map(crs=4326)
                >>> try:
                ...     m.hexbin(wells, "dpeth", gridsize=4)
                ... except KeyError as error:
                ...     print(error.args[0])
                hexbin(): column='dpeth' is not a property of these features; available: ['depth', 'site']
                >>> try:
                ...     m.hexbin(wells, "site", gridsize=4)
                ... except ValueError as error:
                ...     print(error)
                hexbin() needs column='site' to name a column of numbers, and it holds str values that are not numbers
                >>> m.close()

                ```

        See Also:
            kde: the smoothed density of the same points.
            quadtree: points aggregated into adaptive square cells.
        """
        gridsize, min_count = _hexbin_lattice(gridsize, min_count)
        held_reduce = None if isinstance(reduce, str) else reduce
        self._draw(
            LayerRecord(
                "choropleth",
                source=features,
                name=name,
                visible=visible,
                symbology=Symbology(
                    props={
                        "via": "hexbin",
                        "column": column,
                        "reduce": reduce if isinstance(reduce, str) else None,
                        "gridsize": gridsize,
                        "min_count": min_count,
                    }
                ),
                opts=opts,
                key=held_reduce,
            )
        )
        return self

    @_skips_off_limb
    def kde(
        self,
        features: Any,
        *,
        clip: Any = None,
        name: str | None = None,
        visible: bool = True,
        **opts,
    ) -> Self:
        """2-D kernel-density (isochrone) plot of a point ``FeatureCollection`` (pyramids points → ``KDEGlyph``).

        Estimates the point density on a grid and draws it as filled (``shade=True``) or line contours, coloured
        through the shared scalar-mapping pipeline. The KDE is numpy-only (cleopatra ``KDEGlyph``).

        Args:
            features: A pyramids ``FeatureCollection`` of point geometries, or a path or URL to one
                (reprojected to the display CRS). Only a path-backed layer can be written down.
            clip: Optional boundary the density is clipped to (``FeatureCollection``/``GeoDataFrame`` reprojected,
                or a shapely geometry in the display CRS). Nothing is drawn in a hole of it, such as a lake. ``None``
                draws the full grid.
            name: The caller's own name for the layer, used as its id and its label; ``None``
                (default) generates one from the kind, and a name already on the figure is suffixed
                ``-2``, ``-3``, … (#321).
            visible: Whether the layer is drawn. ``False`` builds it hidden **and** describes it
                hidden, so a switcher reading the figure agrees with the axes (#327).
            **opts: Styling kwargs forwarded to ``KDEGlyph`` (``levels``, ``shade``, ``gridsize``,
                ``bw_method``, ``cmap``, …).

        Returns:
            This map (chainable). The drawn artist is reached with
            :meth:`~digitalearth.static.core.scene.Scene.artist` — ``map.artist()`` for the layer just
            drawn, or ``map.artist(layer_id)`` by name — and a layer the display CRS could not place
            drew nothing, so it is absent from the figure and refused there. See
            :meth:`~digitalearth.static.builders.raster.RasterMixin.field` for why the return value is the
            map rather than the artist (ST-20).

        Raises:
            ValueError: if ``features`` is not all single ``Point`` geometries.

        Examples:
            - Draw a density surface for the point fixture:
                ```python
                >>> import matplotlib
                >>> matplotlib.use("Agg")
                >>> from pyramids.feature import FeatureCollection
                >>> from digitalearth.static import Map
                >>> fc = FeatureCollection.read_file("tests/data/points.geojson")
                >>> m = Map(crs=fc.epsg)
                >>> _ = m.kde(fc)
                >>> len(m.layers)
                1
                >>> m.close()

                ```
        """
        self._draw(
            LayerRecord(
                "heatmap",
                source=features,
                name=name,
                visible=visible,
                symbology=Symbology(props={"via": "kde"}),
                opts=opts,
                key=clip,  # a geometry, which a figure cannot carry — see `voronoi`
            )
        )
        return self

    @_skips_off_limb
    def lines(
        self,
        features: Any,
        *,
        column: str | None = None,
        scheme: Any | None = None,
        k: int = 5,
        cmap: Any | None = None,
        width: float | str | None = None,
        color: Any | None = None,
        opacity: float | None = None,
        name: str | None = None,
        visible: bool = True,
        **opts: Any,
    ) -> Self:
        """Draw line features — rivers, roads, tracks, reach networks (pyramids lines → ``FlowGlyph``).

        The Core contract's ``lines``, with the web tier's keywords: a constant colour, or a colour per
        feature from ``column`` (classified by ``scheme``/``k``), and a width that is either one number or a
        column. ``MultiLineString`` features draw one path per part, each carrying its feature's values.
        :meth:`sankey` draws the same geometry as a flow map, with flow defaults.

        Args:
            features: A pyramids ``FeatureCollection`` of ``LineString``/``MultiLineString`` geometries, or a
                path or URL to one (reprojected to the display CRS). Only a path-backed layer can be written
                down.
            column: Numeric column whose value colours each line; ``None`` (default) draws one colour.
            scheme: A classification scheme cutting ``column`` into ``k`` classes (``"quantiles"``,
                ``"equal_interval"``, …), for which a line counts once however many parts it has; ``None``
                (default) is a continuous ramp.
            k: Number of classes for ``scheme``.
            cmap: The colormap ``column`` is coloured through; ``None`` leaves cleopatra's default.
            width: Line width in points — a positive number — or the name of a numeric column whose values
                scale each line's width (between ``width_limits``, a ``FlowGlyph`` option). ``None``
                leaves cleopatra's width.
            color: The colour of every line when ``column`` is ``None`` — any matplotlib colour. A built
                ``ColorScaling`` or ``Normalize`` is instead the colour *scaling* of ``column``, as it is on
                every other static builder. A string that is not a colour is refused rather than passed on,
                with ``column=`` named as what takes a column's name.
            opacity: Layer opacity, 0 transparent to 1 opaque.
            name: The caller's own name for the layer, used as its id and its label; ``None``
                (default) generates one from the kind, and a name already on the figure is suffixed
                ``-2``, ``-3``, … (#321).
            visible: Whether the layer is drawn. ``False`` builds it hidden **and** describes it
                hidden, so a switcher reading the figure agrees with the axes (#327).
            **opts: Further ``FlowGlyph`` options (``width_limits``, ``width_scale``, ``draw_order``,
                ``glow``, …).

        Returns:
            This map (chainable). The drawn artist is reached with
            :meth:`~digitalearth.static.core.scene.Scene.artist` — ``map.artist()`` for the layer just
            drawn, or ``map.artist(layer_id)`` by name — and a layer the display CRS could not place
            drew nothing, so it is absent from the figure and refused there. See
            :meth:`~digitalearth.static.builders.raster.RasterMixin.field` for why the return value is the
            map rather than the artist (ST-20).

        Raises:
            ValueError: if ``features`` is empty or contains non-line geometry; if ``width`` is not a
                positive finite number (a line has no negative thickness); if ``color`` is a string that
                is not a matplotlib colour — the refusal names ``column=`` as the keyword that takes a
                column's name; if ``color`` is a ``matplotlib.colors.Normalize`` or cleopatra
                ``ColorScaling`` while ``column`` is ``None`` — a colour *scaling* has no values to act on
                without a column, so it is refused rather than dropped; or if ``column`` or a column
                ``width`` names a column that does not hold numbers, which a ramp and a width scale both need.
            KeyError: if ``column`` or a column ``width`` names no feature attribute — the refusal names
                ``Map.lines()``, the keyword and the column, and lists the columns there are.

        Examples:
            - Colour reaches by discharge, classified into three classes, with one width:
                ```python
                >>> import matplotlib
                >>> matplotlib.use("Agg")
                >>> import geopandas as gpd
                >>> from shapely.geometry import LineString
                >>> from pyramids.feature import FeatureCollection
                >>> from digitalearth import Map
                >>> reaches = FeatureCollection(gpd.GeoDataFrame(
                ...     {"discharge": [10.0, 40.0, 25.0]},
                ...     geometry=[LineString([(0, 0), (1, 1)]), LineString([(1, 1), (2, 1)]),
                ...               LineString([(2, 1), (3, 2)])],
                ...     crs="EPSG:4326",
                ... ))
                >>> with Map(crs=4326) as m:
                ...     _ = m.lines(reaches, column="discharge", scheme="equal_interval", k=3, width=2.0)
                ...     lc = m.artist()
                ...     lc.get_array().tolist(), sorted({float(w) for w in lc.get_linewidths()})
                ...     m.figure_spec.layers.get(m.layer_ids[-1]).kind
                ([10.0, 40.0, 25.0], [2.0])
                'lines'

                ```
            - One colour, widths scaled by a column:
                ```python
                >>> import matplotlib
                >>> matplotlib.use("Agg")
                >>> import geopandas as gpd
                >>> from shapely.geometry import LineString
                >>> from pyramids.feature import FeatureCollection
                >>> from digitalearth import Map
                >>> roads = FeatureCollection(gpd.GeoDataFrame(
                ...     {"lanes": [1, 4]},
                ...     geometry=[LineString([(0, 0), (1, 0)]), LineString([(0, 1), (1, 1)])],
                ...     crs="EPSG:4326",
                ... ))
                >>> with Map(crs=4326) as m:
                ...     _ = m.lines(roads, width="lanes", color="dimgray")
                ...     widths = m.artist().get_linewidths()
                >>> bool(widths[1] > widths[0])
                True

                ```
            - A width a line cannot have, a column name under ``color=``, and a text column under
              ``column=`` are each refused by name — and the colour refusal points at the keyword that does
              take a column's name:
                ```python
                >>> import matplotlib
                >>> matplotlib.use("Agg")
                >>> import geopandas as gpd
                >>> from shapely.geometry import LineString
                >>> from pyramids.feature import FeatureCollection
                >>> from digitalearth import Map
                >>> roads = FeatureCollection(gpd.GeoDataFrame(
                ...     {"name": ["a", "b"], "lanes": [1.0, 4.0]},
                ...     geometry=[LineString([(0, 0), (1, 0)]), LineString([(0, 1), (1, 1)])],
                ...     crs="EPSG:4326",
                ... ))
                >>> m = Map(crs=4326)
                >>> for wrong in ({"width": -2.0}, {"color": "lanes"}, {"column": "name"}):
                ...     try:
                ...         m.lines(roads, **wrong)
                ...     except ValueError as error:
                ...         print(str(error)[:63])
                Map.lines() needs width= as a positive number of points, or the
                Map.lines() needs color= as one matplotlib colour for every lin
                Map.lines() needs column='name' to name a column of numbers, an
                >>> m.close()

                ```
            - A column name these features do not carry is named under the keyword it was given under,
              with the columns they do carry listed:
                ```python
                >>> import matplotlib
                >>> matplotlib.use("Agg")
                >>> import geopandas as gpd
                >>> from shapely.geometry import LineString
                >>> from pyramids.feature import FeatureCollection
                >>> from digitalearth import Map
                >>> roads = FeatureCollection(gpd.GeoDataFrame(
                ...     {"name": ["a", "b"], "lanes": [1.0, 4.0]},
                ...     geometry=[LineString([(0, 0), (1, 0)]), LineString([(0, 1), (1, 1)])],
                ...     crs="EPSG:4326",
                ... ))
                >>> m = Map(crs=4326)
                >>> for wrong in ({"column": "flow"}, {"width": "order"}):
                ...     try:
                ...         m.lines(roads, **wrong)
                ...     except KeyError as error:
                ...         print(error.args[0])
                Map.lines(): column='flow' is not a property of these features; available: ['lanes', 'name']
                Map.lines(): width='order' is not a property of these features; available: ['lanes', 'name']
                >>> m.close()

                ```

        See Also:
            sankey: the same geometry drawn as a flow map.
        """
        if width is not None and not isinstance(width, str):
            # A scalar width reached the collection exactly as written, negatives included
            # (`get_linewidths() == [-2.0]`), and zero drew lines of no width at all (review L4).
            if _as_finite(width, "width", _LINES_CALLER) <= 0.0:
                raise ValueError(
                    f"{_LINES_CALLER} needs width= as a positive number of points, or the name of a "
                    f"column to scale the widths by; got {width!r}"
                )
        line_color = _resolve_line_colour(color, column, opts)
        if cmap is not None:
            opts["cmap"] = cmap
        if scheme is not None:
            opts["scheme"] = scheme
            opts["k"] = k
        self._draw(
            LayerRecord(
                "lines",
                source=features,
                name=name,
                visible=visible,
                symbology=Symbology(
                    props={
                        "via": "lines",
                        "column": column,
                        "width": width,
                        "color": line_color,
                        "opacity": None if opacity is None else float(opacity),
                    }
                ),
                opts=opts,
            )
        )
        return self

    @_skips_off_limb
    def sankey(
        self,
        features: Any,
        column: str | None = None,
        scale: str | None = None,
        *,
        name: str | None = None,
        visible: bool = True,
        **opts,
    ) -> Self:
        """Spatial flow / Sankey map of a line ``FeatureCollection`` (pyramids lines → ``FlowGlyph``).

        Draws each line as a path whose **colour** encodes ``column`` and whose **width** encodes ``scale``
        (each optional). MultiLineStrings contribute one path per part.

        Args:
            features: A pyramids ``FeatureCollection`` of ``LineString``/``MultiLineString`` geometries,
                or a path or URL to one (reprojected to the display CRS). Only a path-backed layer can be written down.
            column: Numeric column whose value colours each path, or ``None`` for a single colour.
            scale: Numeric column whose value sets each path's line width, or ``None`` for a uniform width.
            name: The caller's own name for the layer, used as its id and its label; ``None``
                (default) generates one from the kind, and a name already on the figure is suffixed
                ``-2``, ``-3``, … (#321).
            visible: Whether the layer is drawn. ``False`` builds it hidden **and** describes it
                hidden, so a switcher reading the figure agrees with the axes (#327).
            **opts: Styling kwargs forwarded to ``FlowGlyph`` (``width_limits``, ``width_scale``, ``cmap``,
                ``size_legend``, …).

        Returns:
            This map (chainable). The drawn artist is reached with
            :meth:`~digitalearth.static.core.scene.Scene.artist` — ``map.artist()`` for the layer just
            drawn, or ``map.artist(layer_id)`` by name — and a layer the display CRS could not place
            drew nothing, so it is absent from the figure and refused there. See
            :meth:`~digitalearth.static.builders.raster.RasterMixin.field` for why the return value is the
            map rather than the artist (ST-20).

        Raises:
            ValueError: if ``features`` contains non-line geometry; if ``column`` or ``scale`` names a column
                that does not hold numbers (both are numeric ramps); or if ``color`` is a
                ``matplotlib.colors.Normalize`` or cleopatra ``ColorScaling`` while ``column`` is ``None`` —
                a colour *scaling* has no values to act on without a column, so it is refused rather than
                dropped.
            KeyError: if ``column`` or ``scale`` names no feature attribute — the refusal names ``sankey()``
                and lists the columns the features do have (via :func:`_require_column`).

        See Also:
            lines: the same geometry as a plain line layer, with line defaults and the Core keywords.

        Examples:
            - Draw flow lines coloured and width-scaled by columns:
                ```python
                >>> import matplotlib
                >>> matplotlib.use("Agg")
                >>> import geopandas as gpd
                >>> from shapely.geometry import LineString
                >>> from pyramids.feature import FeatureCollection
                >>> from digitalearth.static import Map
                >>> gdf = gpd.GeoDataFrame(
                ...     {"flow": [1.0, 2.0]},
                ...     geometry=[LineString([(0, 0), (1, 1)]), LineString([(0, 1), (1, 2)])],
                ...     crs="EPSG:4326",
                ... )
                >>> m = Map(crs=4326)
                >>> _ = m.sankey(FeatureCollection(gdf), column="flow", scale="flow")
                >>> len(m.layers)
                1
                >>> m.close()

                ```
        """
        if column is None:
            _refuse_colour_norm(
                opts.get("color"),
                _SANKEY_CALLER,
                "Pass column= to choose the values to scale.",
            )
        self._draw(
            LayerRecord(
                "flow",
                source=features,
                name=name,
                visible=visible,
                symbology=Symbology(
                    props={
                        "via": "sankey",
                        "column": column,
                        "scale": scale,
                    }
                ),
                opts=opts,
            )
        )
        return self
