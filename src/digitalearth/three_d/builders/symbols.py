"""Points drawn as solid shapes: which shape, how big each one is, and where they stand.

A marker is some pixels wide wherever it is. A symbol has a size on the map, so it can show a magnitude, and grows as
the reader comes closer. `points()` stands one on the ground at each place, and `point_cloud()` centres one on each
point.
"""

import math
import os
from difflib import get_close_matches
from typing import Any

import numpy as np

from digitalearth.base.guards import above_zero
from digitalearth.three_d.builders.bigdata import _report_reduction
from digitalearth.three_d.builders.glyphs import _upright, add_stamped, stamped
from digitalearth.three_d.core.placement import SpherePlacement, vertical_unit_scale

__all__ = ["SHAPES", "asked_symbols", "draw_symbols", "sizes_for", "symbol_props"]

#: The shapes known by name, each 1 across and 1 high.
SHAPES = ("sphere", "cube", "cone", "cylinder")
#: How big the largest symbol is when no size is given, as a share of the layer's extent.
_LARGEST = 0.05
#: How many sides a sphere has, and how many when there are too many spheres for that.
_ROUND, _ROUGH = 20, 8


def symbol_props(
    symbol: Any, symbol_size: float | None, size_column: Any
) -> dict[str, Any]:
    """Return the properties that record a layer's symbols, or nothing for a layer of plain markers.

    Args:
        symbol: One of :data:`SHAPES`, the path of a model file, a PyVista mesh, or `None`.
        symbol_size: How big a symbol is, or how much bigger than its value.
        size_column: The column its size comes from, one number per point, or `None`.

    Returns:
        The properties to store on the layer. A mesh is stored as its points and triangles, so the layer can be written
        down.

    Raises:
        ValueError: for a name that is no shape and no file, or a size that is not above 0.

    Examples:
        - A size from a column is drawn as spheres unless a shape is named:
            ```python
            >>> from digitalearth.three_d.builders.symbols import symbol_props
            >>> symbol_props(None, None, "magnitude")
            {'symbol': 'sphere', 'size_column': 'magnitude'}
            >>> symbol_props(None, None, None)
            {}

            ```
    """
    if symbol is None and size_column is None:
        if symbol_size is not None:
            raise ValueError(
                "symbol_size= needs a symbol= or a size_column=; markers take size=, in pixels"
            )
        return {}
    if symbol_size is not None and not above_zero(symbol_size):
        raise ValueError(f"symbol_size= must be above 0, got {symbol_size!r}")
    asked: dict[str, Any] = {"symbol": _written("sphere" if symbol is None else symbol)}
    if symbol_size is not None:
        asked["symbol_size"] = float(symbol_size)
    if size_column is not None:
        asked["size_column"] = (
            size_column
            if isinstance(size_column, str)
            else np.asarray(size_column, dtype="float64").tolist()
        )
    return asked


def asked_symbols(props: dict[str, Any]) -> dict[str, Any]:
    """Take out of a layer's properties what :func:`symbol_props` stored there.

    Args:
        props: The layer's drawing properties, which keep the rest.

    Returns:
        What was stored, empty for a layer of plain markers.
    """
    return {
        key: props.pop(key)
        for key in ("symbol", "symbol_size", "size_column")
        if key in props
    }


def _written(symbol: Any) -> Any:
    """Return a symbol as a layer stores it: a name, a path, or a mesh as its points and triangles.

    Args:
        symbol: What the caller gave.
    """
    if hasattr(symbol, "extract_surface"):
        surface = symbol.extract_surface(algorithm="dataset_surface").triangulate()
        return {
            "points": np.asarray(surface.points, dtype="float64").tolist(),
            "faces": surface.regular_faces.tolist(),
        }
    name = os.fspath(symbol)
    if name in SHAPES or os.path.splitext(name)[1]:
        return name
    close = get_close_matches(name, SHAPES, n=1)
    hint = f"; did you mean {close[0]!r}?" if close else ""
    raise ValueError(
        f"symbol= is one of {SHAPES}, the path of a model file or a PyVista mesh, got {name!r}{hint}"
    )


def _shape(symbol: Any, count: int, budget: int) -> Any:
    """Return the mesh a stored symbol stands for, standing on the origin when it is a named shape.

    Args:
        symbol: The symbol, as :func:`_written` returns it.
        count: How many of them there will be.
        budget: The most cells they may have together.
    """
    import pyvista as pv

    up = {"center": (0, 0, 0.5), "direction": (0, 0, 1), "height": 1.0, "radius": 0.5}
    if not isinstance(symbol, str):
        shape = pv.PolyData.from_regular_faces(
            np.asarray(symbol["points"], dtype="float64"), np.asarray(symbol["faces"])
        )
    elif symbol == "sphere":
        sides = _ROUND if count * 2 * _ROUND * (_ROUND - 2) <= budget else _ROUGH
        shape = pv.Sphere(
            radius=0.5, center=(0, 0, 0.5), theta_resolution=sides, phi_resolution=sides
        )
    elif symbol == "cube":
        shape = pv.Cube(center=(0, 0, 0.5))
    elif symbol == "cone":
        shape = pv.Cone(**up, resolution=24)
    elif symbol == "cylinder":
        shape = pv.Cylinder(**up, resolution=24)
    else:
        shape = pv.read(symbol)
        if isinstance(shape, pv.MultiBlock):
            shape = shape.combine()
    shape = shape.extract_surface(algorithm="dataset_surface").triangulate()
    shape.clear_data()
    return shape


def sizes_for(placed: Any, size_column: Any, count: int) -> np.ndarray:
    """Return how big each point's symbol is, before `symbol_size`.

    Args:
        placed: The layer's points.
        size_column: The column holding the sizes, one number per point, or `None` for the same size everywhere.
        count: How many points there are.

    Raises:
        KeyError: when the points have no such column.
        ValueError: when there is another number of sizes than points.
    """
    if size_column is None:
        return np.ones(count)
    if isinstance(size_column, str):
        columns = list(getattr(placed, "columns", ()))
        if size_column not in columns:
            raise KeyError(
                f"size_column={size_column!r} is not a property of the features; they have {sorted(map(str, columns))}"
            )
        return np.asarray(
            placed[size_column].to_numpy(dtype="float64", na_value=np.nan)
        )
    sizes = np.asarray(size_column, dtype="float64")
    if sizes.shape != (count,):
        raise ValueError(
            f"size_column= needs one number per point; got {sizes.size} for {count} points"
        )
    return sizes


def draw_symbols(
    scene: Any,
    asked: dict[str, Any],
    places: np.ndarray,
    sizes: np.ndarray,
    *,
    up: np.ndarray | None = None,
    placement: Any = None,
    style: dict[str, Any] | None = None,
    budget: int,
    **props: Any,
) -> tuple[Any, Any] | None:
    """Put a shape at every place and add them to the scene as one mesh.

    Args:
        scene: The scene being drawn into.
        asked: What :func:`symbol_props` stored.
        places: The `(N, 3)` places, not a number where a point has nowhere to stand.
        sizes: What :func:`sizes_for` returned.
        up: Which way each symbol stands, or `None` to centre them on their places.
        placement: What placed the points, which says whether a size is in metres or in radii of a globe.
        style: What colours them, as :func:`~digitalearth.three_d.core.base.classified_scalars` returns it, or `None`.
        budget: The most cells to draw. Spheres are drawn with fewer sides to stay under it, and if that is not enough
            the points are thinned evenly, as markers are.
        **props: Forwarded to :meth:`pyvista.Plotter.add_mesh`.

    Returns:
        The `(mesh, actor)` pair, or `None` when no point has a place and a size.
    """
    standing = np.isfinite(places).all(axis=1) & np.isfinite(sizes) & (sizes > 0)
    if not standing.any():
        return None
    rows = np.flatnonzero(standing)
    shape = _shape(asked["symbol"], len(rows), budget)
    most = max(budget // max(shape.n_cells, 1), 1)
    if len(rows) > most:
        kept = rows[:: math.ceil(len(rows) / most)]
        _report_reduction(
            "symbols", len(rows), len(kept), most, "an even stride", unit="points"
        )
        rows = kept
    places, wide, size = places[rows], sizes[rows], asked.get("symbol_size")
    if size is not None or (
        "size_column" not in asked and asked["symbol"] not in SHAPES
    ):
        metres = (
            1.0
            if isinstance(placement, SpherePlacement)
            else vertical_unit_scale(scene.display_crs)
        )
        wide = wide * (1.0 if size is None else size) * metres
    else:
        extent = float(np.linalg.norm(np.ptp(places, axis=0)))
        largest = float(np.ptp(shape.points, axis=0).max())
        wide = wide / wide.max() * ((extent or 1.0) * _LARGEST / largest)
    if up is None:
        frames = np.eye(3)[None] * wide[:, None, None]
        shape = shape.translate(-np.array(shape.center))
    else:
        frames = _upright(up[rows]) * wide[:, None, None]
    mesh = stamped(shape, places, frames)
    style = {} if style is None else dict(style)
    scalars = style.pop("scalars", None)
    return add_stamped(scene, mesh, rows, scalars, style, props)
