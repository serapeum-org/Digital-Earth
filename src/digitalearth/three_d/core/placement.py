"""Placement — where a map layer's vertices go in the 3-D scene.

A builder works in map coordinates: x, y and sometimes a height. What those mean in the window depends on the scene.
On a flat map they are the window's own axes. On a globe they are a longitude and a latitude on a sphere. Draped on a
terrain they are a spot whose height has to be looked up. Each case is one class here with the same three methods, so
a drawer hands over its geometry and never asks which kind of scene it is in.

`offset` lifts a layer off whatever it lies on. A placement takes it in the scene's own units; the caller gives metres,
or radii on a globe, where 0.05 floats a layer five per cent of the way out.
"""

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

from digitalearth.base.crs import is_geographic

if TYPE_CHECKING:  # pragma: no cover - resolved by the type checker, never at runtime
    import pyvista as pv

__all__ = [
    "DrapePlacement",
    "FlatPlacement",
    "Placement",
    "SpherePlacement",
    "placement_props",
    "vertical_unit_scale",
]

logger = logging.getLogger(__name__)

#: The longest step along a line on the globe, in degrees, before a vertex is added so it follows the curve.
_LINE_DEGREES = 1.0
#: The longest edge of a filled triangle on the globe, in degrees. The middle of such an edge dips 0.0006 radii below
#: the sphere, which `_GLOBE_LIFT` more than covers; a finer edge costs millions of triangles for the oceans.
_FILL_DEGREES = 4.0
#: How far each layer sits above the one drawn before it by default: in radii on a globe, and as a share of the relief
#: on a terrain. Layers at one height would flicker into each other.
_GLOBE_LIFT = 0.001
_DRAPE_LIFT = 0.01
#: The most triangles a draped fill is cut into. Beyond it the triangles are larger than the terrain's own cells.
_DRAPE_TRIANGLES = 200_000


#: Mean metres per degree of latitude (WGS84) — used to bring a geographic DEM's metre-valued
#: elevation into the same (degree) units as its lon/lat coordinates, so the surface isn't a needle.
_METRES_PER_DEGREE = 111_320.0


def vertical_unit_scale(crs: Any) -> float:
    """Return the factor that converts metre-valued elevation into the horizontal coordinate units.

    For a **projected** CRS the horizontal coordinates are already metres, so elevation needs no rescaling
    (``1.0``). For a **geographic** CRS the coordinates are degrees while elevation is metres — left unscaled the
    surface is ~100 000× taller than it is wide (an invisible vertical needle), so elevation is divided by the
    mean metres-per-degree (:data:`_METRES_PER_DEGREE`). CRS interpretation goes through pyramids (the GIS engine,
    via :func:`~digitalearth.base.crs.is_geographic`, which reads every spelling the ``Source``
    contract allows); an unknown/unparseable CRS falls back to ``1.0``
    (treat as already-consistent units).

    This is a **unit conversion**, not vertical exaggeration: it is baked into the mesh because it is a property
    of that layer's CRS, whereas exaggeration is a property of the view
    (:attr:`~digitalearth.three_d.core.base.Scene3DBase.vertical_exaggeration`).

    Args:
        crs: The :class:`~digitalearth.base.sources.Source` CRS — an EPSG int, an ``"EPSG:<code>"``
            string, or a proj4/WKT definition.

    Returns:
        float: ``1 / _METRES_PER_DEGREE`` for a geographic CRS, else ``1.0``.
    """
    return 1.0 / _METRES_PER_DEGREE if is_geographic(crs) else 1.0


def placement_props(drape: bool | str, offset: float | None) -> dict[str, Any]:
    """Return the properties that record where a layer lies, leaving out the ones that were not asked for.

    Args:
        drape: Whether the layer follows a terrain, or the id of the layer it follows.
        offset: How far above its ground the layer is drawn.

    Returns:
        The properties to store on the layer.

    Examples:
        - A layer that asks for nothing stores nothing:
            ```python
            >>> from digitalearth.three_d.core.placement import placement_props
            >>> placement_props(False, None)
            {}
            >>> placement_props(True, 20.0)
            {'drape': True, 'offset': 20.0}

            ```
    """
    asked: dict[str, Any] = {}
    if drape:
        asked["drape"] = drape
    if offset is not None:
        asked["offset"] = float(offset)
    return asked


def _with_height(coordinates: np.ndarray) -> np.ndarray:
    """Return `(N, 3)` coordinates, giving height 0 to any that have none.

    Args:
        coordinates: `(N, 2)` or `(N, 3)` vertices.
    """
    points = np.array(coordinates, dtype="float64")
    if points.shape[1] == 2:
        points = np.column_stack([points, np.zeros(len(points))])
    return points


def _densified(points: np.ndarray, step: float) -> np.ndarray:
    """Return a path with vertices added so none of its horizontal steps is longer than `step`.

    Args:
        points: The path's `(N, 3)` vertices.
        step: The longest step to leave.
    """
    if len(points) < 2:
        return points
    length = np.hypot(*np.diff(points[:, :2], axis=0).T)
    pieces = np.maximum(np.ceil(length / step), 1).astype(int)
    parts = [
        np.linspace(a, b, n, endpoint=False)
        for a, b, n in zip(points[:-1], points[1:], pieces, strict=True)
    ]
    return np.vstack([*parts, points[-1:]])


def _triangles(mesh: Any, longest: float) -> "pv.PolyData":
    """Return a flat fill as triangles with no edge longer than `longest`, keeping each cell's value.

    Args:
        mesh: The flat fill.
        longest: The longest edge to leave.
    """
    surface = mesh.extract_surface(algorithm="dataset_surface").triangulate()
    # The filter also has a largest area, 1.0 unless it is told otherwise, which on a map in metres is far too fine.
    cut = surface.subdivide_adaptive(max_edge_len=longest, max_tri_area=longest**2)
    for name in ("vtkOriginalCellIds", "vtkOriginalPointIds"):
        cut.cell_data.pop(name, None)
        cut.point_data.pop(name, None)
    return cut


class Placement(Protocol):
    """Turns map coordinates into scene coordinates."""

    def points(self, coordinates: np.ndarray, height: float = 0.0) -> np.ndarray:
        """Return one scene position per vertex, as NaN where there is nothing to stand on.

        Args:
            coordinates: `(N, 2)` or `(N, 3)` vertices.
            height: Extra height above whatever the layer lies on.
        """

    def line(self, coordinates: np.ndarray, height: float = 0.0) -> list[np.ndarray]:
        """Return the scene positions of one path, in as many parts as it has to be broken into.

        Args:
            coordinates: The path's `(N, 2)` or `(N, 3)` vertices.
            height: Extra height above whatever the layer lies on.
        """

    def fill(self, mesh: Any) -> Any:
        """Return a flat fill moved into the scene, with its values.

        Args:
            mesh: The fill, triangulated at height 0.
        """


@dataclass(frozen=True)
class FlatPlacement:
    """Coordinates as they are, on a flat map.

    Attributes:
        offset: How far to lift the layer.

    Examples:
        - A line keeps the heights it was given:
            ```python
            >>> import numpy as np
            >>> from digitalearth.three_d.core.placement import FlatPlacement
            >>> FlatPlacement(offset=1.0).line(np.array([[0.0, 0.0, 5.0], [1.0, 0.0, 7.0]]))[0][:, 2].tolist()
            [6.0, 8.0]

            ```
    """

    offset: float = 0.0

    def points(self, coordinates: np.ndarray, height: float = 0.0) -> np.ndarray:
        """Return the vertices, lifted by the offset and `height`.

        Args:
            coordinates: `(N, 2)` or `(N, 3)` vertices.
            height: Extra height.
        """
        placed = _with_height(coordinates)
        placed[:, 2] += self.offset + height
        return placed

    def line(self, coordinates: np.ndarray, height: float = 0.0) -> list[np.ndarray]:
        """Return the path as one part.

        Args:
            coordinates: The path's vertices.
            height: Extra height.
        """
        return [self.points(coordinates, height)]

    def fill(self, mesh: Any) -> Any:
        """Return the fill, lifted by the offset.

        Args:
            mesh: The flat fill.
        """
        return mesh.translate((0.0, 0.0, self.offset)) if self.offset else mesh


@dataclass(frozen=True)
class SpherePlacement:
    """Longitude and latitude on a globe of radius 1.

    A vertex's own height is ignored: it is in metres, and a mountain is a thousandth of the radius.

    Attributes:
        offset: How far above the surface to draw, in radii. `None` is a small lift that grows with `level`.
        level: Which layer this is, counting from 1. A later layer is drawn over an earlier one.

    Examples:
        - The equator at longitude 0 is on the x axis:
            ```python
            >>> import numpy as np
            >>> from digitalearth.three_d.core.placement import SpherePlacement
            >>> SpherePlacement(offset=0.5).points(np.array([[0.0, 0.0]])).round(3).tolist()
            [[1.5, 0.0, 0.0]]

            ```
    """

    offset: float | None = None
    level: int = 1

    def points(self, coordinates: np.ndarray, height: float = 0.0) -> np.ndarray:
        """Return each vertex on the sphere.

        Args:
            coordinates: Longitude and latitude, and an ignored height.
            height: Extra height, in radii.
        """
        from geovista.common import to_cartesian

        vertices = np.asarray(coordinates)
        above = (
            self.level * _GLOBE_LIFT if self.offset is None else self.offset
        ) + height
        return np.asarray(
            to_cartesian(vertices[:, 0], vertices[:, 1], radius=1.0 + above)
        )

    def line(self, coordinates: np.ndarray, height: float = 0.0) -> list[np.ndarray]:
        """Return the path with enough vertices to follow the curve.

        Args:
            coordinates: The path's vertices.
            height: Extra height, in radii.
        """
        path = _densified(_with_height(coordinates), _LINE_DEGREES)
        return [self.points(path, height)]

    def fill(self, mesh: Any) -> Any:
        """Return the fill bent onto the sphere.

        Args:
            mesh: The flat fill, in degrees.
        """
        bent = _triangles(mesh, _FILL_DEGREES)
        bent.points = self.points(np.asarray(bent.points))
        return bent


@dataclass(frozen=True)
class DrapePlacement:
    """Heights read from a surface already drawn in the scene.

    The drawn surface is used rather than the elevation raster behind it, because the two differ: a terrain is
    reprojected, may be thinned, joins its cells with straight edges, and on a geographic map has its metres scaled to
    degrees. Reading the drawn one is what puts a road on the hill the reader sees.

    Attributes:
        ground: The surface flattened to height 0, with its heights as the `height` array.
        step: The size of one of its cells.
        offset: How far above the surface to draw.
    """

    ground: Any
    step: float
    offset: float

    @classmethod
    def on(
        cls, surface: Any, offset: float | None = None, level: int = 1
    ) -> "DrapePlacement":
        """Prepare a drawn surface to be draped on.

        Args:
            surface: The drawn mesh.
            offset: How far above it to draw. `None` is one hundredth of its relief for each `level`, enough to stay in
                front of it.
            level: Which layer this is, counting from 1. A later layer is drawn over an earlier one.

        Returns:
            The placement.

        Examples:
            - A point takes the height of the slope under it, and one off the edge has none:
                ```python
                >>> import numpy as np
                >>> import pyvista as pv
                >>> from digitalearth.three_d.core.placement import DrapePlacement
                >>> x, y = np.meshgrid([0.0, 1.0, 2.0], [0.0, 1.0, 2.0])
                >>> slope = DrapePlacement.on(pv.StructuredGrid(x, y, x * 10), offset=0.0)
                >>> slope.points(np.array([[0.5, 1.0], [9.0, 9.0]]))[:, 2].round(3).tolist()
                [5.0, nan]

                ```
        """
        ground = surface.extract_surface(algorithm="dataset_surface").copy()
        # No-data points are hidden rather than left out, at a height that is made up.
        hidden = ground.point_data.get("vtkGhostType")
        if hidden is not None and np.any(hidden):
            faces = ground.triangulate().regular_faces
            whole = ~np.asarray(hidden, dtype=bool)[faces].any(axis=1)
            ground = type(ground).from_regular_faces(ground.points, faces[whole])
        ground.clear_data()
        heights = np.array(ground.points[:, 2], dtype="float64")
        ground.point_data["height"] = heights
        ground.points[:, 2] = 0.0
        low, high = surface.bounds[4:6]
        lift = (high - low) * _DRAPE_LIFT * level if offset is None else float(offset)
        return cls(ground, float(np.sqrt(ground.area / max(ground.n_cells, 1))), lift)

    def points(self, coordinates: np.ndarray, height: float = 0.0) -> np.ndarray:
        """Return each vertex on the surface, with a NaN height where the surface does not reach.

        Args:
            coordinates: The vertices, whose own heights are replaced.
            height: Extra height.
        """
        import pyvista as pv

        placed = _with_height(coordinates)
        placed[:, 2] = 0.0
        found = pv.PolyData(placed).sample(self.ground)
        under = np.asarray(found["height"], dtype="float64")
        reached = np.asarray(found["vtkValidPointMask"], dtype=bool)
        placed[:, 2] = np.where(reached, under + self.offset + height, np.nan)
        return placed

    def line(self, coordinates: np.ndarray, height: float = 0.0) -> list[np.ndarray]:
        """Return the path following the surface, broken where the surface does not reach.

        Args:
            coordinates: The path's vertices.
            height: Extra height.
        """
        placed = self.points(_densified(_with_height(coordinates), self.step), height)
        reached = np.isfinite(placed[:, 2])
        breaks = np.flatnonzero(np.diff(reached)) + 1
        return [
            part
            for part in np.split(placed, breaks)
            if len(part) > 1 and np.isfinite(part[0, 2])
        ]

    def fill(self, mesh: Any) -> Any:
        """Return the fill lying on the surface, without the parts the surface does not reach.

        Args:
            mesh: The flat fill.
        """
        finest = 2 * self.step
        affordable = float(np.sqrt(4 * mesh.area / _DRAPE_TRIANGLES))
        if affordable > finest:
            logger.warning(
                "a draped fill is drawn in triangles %.3g across, coarser than the terrain's %.3g cells, so it may "
                "cut through sharp relief; pass offset= to lift it",
                affordable,
                self.step,
            )
        draped = _triangles(mesh, max(finest, affordable))
        draped.points = self.points(np.asarray(draped.points))
        missing = ~np.isfinite(draped.points[:, 2])
        if missing.any():
            draped.points[missing, 2] = 0.0
            faces = draped.regular_faces
            draped = draped.extract_cells(~missing[faces].any(axis=1)).extract_surface(
                algorithm="dataset_surface"
            )
        return draped
