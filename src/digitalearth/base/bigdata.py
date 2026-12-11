"""The big-data cutoff shared by every rendering backend.

Above some feature count a vector builder stops emitting one glyph per row and routes the layer to a
density/GPU renderer instead — Datashader on the interactive tier, a deck.gl layer on the web tier. *Where*
that happens is one agreed number and one agreed rule, so both live here: the cutoff is pure data (an ``int``,
no renderer needed to produce it), and the rule that rejects a nonsensical one is a plain guard over that
``int``.

Before this, ``50_000`` was written out in :mod:`digitalearth.interactive.core.base` and :mod:`digitalearth.web.core.base`
— two literals free to drift — and only the web tier refused a negative override, so the same bad call was an
error on one backend and silently routed everything on the other.
"""

from typing import Any

__all__ = [
    "DEFAULT_BIG_DATA_THRESHOLD",
    "POLYGON_VERTEX_BUDGET",
    "polygon_vertex_count",
    "refuse_complex_polygons",
    "validate_big_data_threshold",
]

#: Row/face/feature count above which a vector builder auto-routes to its tier's big-data renderer, unless the
#: map or the call overrides it. Every tier reads this one number, so a layer of a given size takes the same
#: route whichever backend draws it; each tier exposes it as a ``big_data_threshold`` attribute plus a per-call
#: override of the same name.
DEFAULT_BIG_DATA_THRESHOLD: int = 50_000


def validate_big_data_threshold(threshold: Any, *, caller: str) -> int:
    """Return ``threshold`` as an ``int``, refusing anything that is not a whole, non-negative row count.

    The one rule every tier applies to a per-call ``big_data_threshold=``. A cutoff below zero routes *every*
    layer — an empty one included — to the big-data renderer, which is never what the caller meant; it is far
    more likely a sentinel (``-1``) borrowed from an API where negative means "unlimited". Answering that the
    same way on every backend is the point of sharing the check.

    A cutoff is a count of rows, so a value that is not one is refused rather than coerced into one. ``int()``
    alone truncated: ``1.9`` became ``1`` and cut over one row *earlier* than the caller asked, silently
    (review L6). It also let every other bad value surface as a bare ``ValueError`` from ``int`` — ``"abc"``,
    ``nan``, ``inf``, ``None`` — with no mention of the parameter or the call. Both now report the same way,
    naming the keyword and the call. An integral ``float`` (``1000.0``) still passes: it *is* a whole count.
    ``True``/``False`` do not — a boolean is a flag, not a row count, and ``int(True)`` silently meant ``1``.

    Args:
        threshold: The cutoff as the caller wrote it, already known not to be ``None``.
        caller: The builder or map method the keyword was written on, named in the error so the message
            points at the call rather than at this helper.

    Returns:
        The validated cutoff.

    Raises:
        ValueError: when ``threshold`` is negative, or when it is not a whole number of rows — a fraction,
            a boolean, a non-finite float, or anything that is not a number at all.

    Examples:
        - A legal cutoff comes back as an ``int``, zero included (it routes everything non-empty):
            ```python
            >>> from digitalearth.base.bigdata import validate_big_data_threshold
            >>> validate_big_data_threshold(1000, caller="WebMap.points()")
            1000
            >>> validate_big_data_threshold(0, caller="WebMap.points()")
            0

            ```
        - A whole count written as a float is the same count, so it passes:
            ```python
            >>> from digitalearth.base.bigdata import validate_big_data_threshold
            >>> validate_big_data_threshold(1000.0, caller="WebMap.points()")
            1000

            ```
        - A negative one is refused, and the message names the call:
            ```python
            >>> from digitalearth.base.bigdata import validate_big_data_threshold
            >>> validate_big_data_threshold(-1, caller="InteractiveMap.points()")
            Traceback (most recent call last):
                ...
            ValueError: InteractiveMap.points(): big_data_threshold must not be negative; got -1

            ```
        - A fraction is refused instead of being truncated to the row before it:
            ```python
            >>> from digitalearth.base.bigdata import validate_big_data_threshold
            >>> validate_big_data_threshold(1.9, caller="InteractiveMap.points()")
            Traceback (most recent call last):
                ...
            ValueError: InteractiveMap.points(): big_data_threshold must be a whole number of rows; got 1.9

            ```
    """
    if isinstance(threshold, bool):
        raise ValueError(
            f"{caller}: big_data_threshold must be a whole number of rows; got {threshold!r}"
        )
    try:
        value = int(threshold)
        whole = value == threshold
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(
            f"{caller}: big_data_threshold must be a whole number of rows; got {threshold!r}"
        ) from error
    if not whole:
        raise ValueError(
            f"{caller}: big_data_threshold must be a whole number of rows; got {threshold!r}"
        )
    if value < 0:
        raise ValueError(
            f"{caller}: big_data_threshold must not be negative; got {threshold!r}"
        )
    return value


#: Total polygon vertices (summed across every ring of every part) above which the 3-D and interactive tiers
#: refuse a polygon layer rather than hang on it. Both triangulate every part in Python with no reduction for
#: complex multi-part geometry, so an admin-boundary-scale layer — tens of thousands of island/exclave parts,
#: one-to-two million vertices — never returns (#625). Set to the 3-D cell budget
#: (``DEFAULT_CELL_BUDGET`` = 500,000): a ~455K-vertex layer draws in seconds, a 1.7M-vertex layer hangs.
POLYGON_VERTEX_BUDGET: int = 500_000


def polygon_vertex_count(geoms: Any) -> int:
    """Return the total vertex count across every ring of every part of an iterable of polygons.

    Duck-typed on the public ``geom_type`` / ``geoms`` / ``exterior`` / ``interiors`` / ``coords``
    attributes, so the base layer imports neither shapely nor geopandas (it stays engine- and
    GIS-engine-neutral). A ``Polygon`` is one part; a ``MultiPolygon`` is one part per member; each part
    contributes its exterior ring plus one ring per hole. A geometry that is neither a ``Polygon`` nor a
    ``MultiPolygon`` contributes nothing and is skipped, so this shared, engine-neutral helper does not mask a
    wrong-type geometry with an ``AttributeError`` on a missing ``exterior``; each tier's own drawer handles
    such a geometry afterwards (the 3-D tier's ``_polygon_parts`` raises a descriptive ``TypeError``; the
    interactive tier passes it to GeoViews). ``len`` on a coordinate sequence is O(1), so the whole count is
    O(parts) — cheap enough to run before every polygon draw.

    Args:
        geoms: An iterable of shapely ``Polygon``/``MultiPolygon`` geometries (e.g. a GeoSeries), read only
            through the public attributes above.

    Returns:
        The summed vertex count.

    Examples:
        - A square ring (5 coords) plus a two-part multipolygon (5 + 4) sums to 14:
            ```python
            >>> from digitalearth.base.bigdata import polygon_vertex_count
            >>> class _Ring:
            ...     def __init__(self, n):
            ...         self.coords = range(n)
            >>> class _Poly:
            ...     geom_type = "Polygon"
            ...     def __init__(self, ext, holes=()):
            ...         self.exterior = _Ring(ext)
            ...         self.interiors = [_Ring(h) for h in holes]
            >>> class _Multi:
            ...     geom_type = "MultiPolygon"
            ...     def __init__(self, parts):
            ...         self.geoms = parts
            >>> polygon_vertex_count([_Poly(5), _Multi([_Poly(5), _Poly(4)])])
            14

            ```
    """
    total = 0
    for geom in geoms:
        if geom.geom_type not in ("Polygon", "MultiPolygon"):
            # A non-polygon here is a misuse of a polygon method; skip it so the drawer's own
            # ``_polygon_parts`` raises its descriptive wrong-type ``TypeError`` rather than this
            # helper masking it with an ``AttributeError`` on the missing ``exterior`` (#625 review L1).
            continue
        parts = geom.geoms if geom.geom_type == "MultiPolygon" else (geom,)
        for part in parts:
            total += len(part.exterior.coords)
            total += sum(len(ring.coords) for ring in part.interiors)
    return total


def refuse_complex_polygons(
    geoms: Any, *, caller: str, budget: int | None = None
) -> None:
    """Refuse a polygon layer too complex to draw without hanging, before any triangulation runs (#625).

    The 3-D and interactive tiers both build a polygon fill by triangulating **every part in Python** — the
    3-D tier caps each part with VTK's contour triangulator and combines the parts into one UnstructuredGrid,
    the interactive tier hands every ring to GeoViews — with no reduction for complex multi-part geometry. On
    an admin-boundary-scale layer (tens of thousands of island/exclave parts, one-to-two million vertices)
    that work does not return in any reasonable time, and with no feedback. Counting the vertices first is
    O(parts) and lets the tier fail fast with a remedy instead, the way the raster extrusion path already
    reports an oversized grid. The ``static`` and ``web`` tiers draw the same data without this cost, so they
    do not call this.

    Args:
        geoms: The layer's polygon geometries (a GeoSeries / iterable), passed to
            :func:`polygon_vertex_count`.
        caller: The tier method the layer was drawn through, named in the error.
        budget: The vertex ceiling; ``None`` (default) uses :data:`POLYGON_VERTEX_BUDGET`. Read at call time,
            so a test (or a caller) can lower it without rebinding anything.

    Raises:
        ValueError: when the layer's total vertex count exceeds the budget.

    Examples:
        - Under the budget it passes silently (returns ``None``):
            ```python
            >>> from digitalearth.base.bigdata import refuse_complex_polygons
            >>> class _P:
            ...     geom_type = "Polygon"
            ...     exterior = type("R", (), {"coords": range(4)})()
            ...     interiors = ()
            >>> refuse_complex_polygons([_P()], caller="Scene3D.polygons()", budget=10) is None
            True

            ```
        - Over the budget it refuses, naming the call, the count and the budget:
            ```python
            >>> try:
            ...     refuse_complex_polygons([_P()], caller="Scene3D.polygons()", budget=3)
            ... except ValueError as error:
            ...     print(str(error)[:62])
            Scene3D.polygons(): 4 polygon vertices exceed the complexity b

            ```
    """
    ceiling = POLYGON_VERTEX_BUDGET if budget is None else budget
    total = polygon_vertex_count(geoms)
    if total > ceiling:
        raise ValueError(
            f"{caller}: {total:,} polygon vertices exceed the complexity budget of {ceiling:,}; this tier "
            f"triangulates every polygon part in Python with no reduction for complex multi-part geometry, "
            f"so it would hang. Simplify the geometry upstream in pyramids before plotting, or draw it on "
            f"the static or web backend, which handle this scale."
        )
