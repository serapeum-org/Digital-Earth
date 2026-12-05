"""Triangulate a planar polygon — with its holes — into an explicit mesh, shared by the 3-D and web tiers.

City-model boundary surfaces arrive as planar polygons that may carry interior rings: an LoD3 façade's window
and door openings reach the ``FeatureCollection`` as polygon holes (``pyramids-citymodels`` builds
``Polygon(exterior, holes)``). Both renderers used to read the **exterior ring only** and triangulated it
independently — the 3-D tier as a PyVista polygon cell run through VTK's triangle filter, the web tier as a
fan from the first vertex — so **neither carved the holes** and a glazed wall rendered solid.

Triangulation is how a surface is drawn at all: a GPU fills only triangles, so every rendered face is chopped
into them. Doing it *around* the holes (instead of over them) is what carves an opening. This is a rendering
concern, not a GIS one — there is no CRS, no I/O, no geospatial math here; pyramids has already handed over a
planar ring in a known frame — so it lives in Digital-Earth, in engine-neutral ``base/`` (no renderer import)
so both tiers share one implementation.

A surface is planar but lives in 3-D, so a naïve XY triangulation collapses a vertical wall (every vertex shares
one Y). The ring is therefore projected into its own plane (a Newell normal + an orthonormal in-plane basis),
triangulated there by **ear clipping** — holes are merged into the exterior by zero-width bridges first — and the
triangles are reported as indices into the original 3-D vertices, so the caller keeps the exact coordinates and
only gains the connectivity. The implementation is pure ``numpy``: no triangulation dependency
(``mapbox_earcut`` / ``triangle`` / ``scipy``) and no ``shapely`` reach-around.

**Coordinate precision.** The geometry predicates work in ``float64``, so a surface whose features are extremely
small *relative to* the coordinate magnitude can lose a triangle to rounding — concretely, sub-metre features in
raw geographic degrees (coordinates ~52°, features in the 5th decimal). City models are normally in a projected
CRS in metres, where a building's features are large relative to the coordinates and this does not arise; keep
geographic models at building scale, or project them, for an exact carve.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

__all__ = ["triangulate_surface"]

#: Geometry tolerance for the in-plane predicates (side-of-line, point-in-triangle, segment crossing), absolute
#: and in the surface's own coordinate units. See the module docstring for the one precision caveat it carries:
#: a feature extremely small relative to the coordinate magnitude (sub-metre in raw geographic degrees).
_EPS = 1e-9


def _plane_basis(ring: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(origin, u, v)`` — an orthonormal basis of the plane through a planar ring.

    The normal is computed by Newell's method, which averages over every edge and so stays stable when one edge
    is near-degenerate (a single cross-product of the first three vertices does not).

    Args:
        ring: ``(N, 3)`` exterior-ring coordinates defining the plane.

    Returns:
        ``(origin, u, v)``: a point on the plane and two orthonormal in-plane axes.

    Raises:
        ValueError: if the ring is collinear/degenerate and defines no plane.
    """
    normal = np.zeros(3)
    n = len(ring)
    for i in range(n):
        cur, nxt = ring[i], ring[(i + 1) % n]
        normal[0] += (cur[1] - nxt[1]) * (cur[2] + nxt[2])
        normal[1] += (cur[2] - nxt[2]) * (cur[0] + nxt[0])
        normal[2] += (cur[0] - nxt[0]) * (cur[1] + nxt[1])
    length = float(np.linalg.norm(normal))
    if (
        length < 1e-12
    ):  # effectively zero: a collinear ring, whose Newell normal vanishes
        raise ValueError(
            "a collinear (degenerate) ring defines no plane and cannot be triangulated"
        )
    normal /= length
    reference = (
        np.array([1.0, 0.0, 0.0]) if abs(normal[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    )
    u = np.cross(reference, normal)
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    return ring[0].astype("float64"), u, v


def _signed_area(loop: np.ndarray) -> float:
    """Return the signed area of a 2-D ring (positive when counter-clockwise)."""
    x, y = loop[:, 0], loop[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _side(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    """Twice the signed area of triangle ``a, b, p`` — > 0 when ``p`` is left of the directed edge ``a→b``."""
    return float((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]))


def _in_triangle(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> bool:
    """Whether ``p`` lies inside or on triangle ``a, b, c`` — but not coincident with one of its corners."""
    for corner in (a, b, c):
        if float(np.sum((p - corner) ** 2)) < _EPS * _EPS:
            return False
    d1, d2, d3 = _side(p, a, b), _side(p, b, c), _side(p, c, a)
    has_neg = (d1 < -_EPS) or (d2 < -_EPS) or (d3 < -_EPS)
    has_pos = (d1 > _EPS) or (d2 > _EPS) or (d3 > _EPS)
    return not (has_neg and has_pos)


def _segments_cross(
    p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, p4: np.ndarray
) -> bool:
    """Whether open segments ``p1→p2`` and ``p3→p4`` properly cross (shared/touching endpoints do not count).

    A proper crossing needs each segment's endpoints to lie on strictly opposite sides of the other segment. A
    zero (an endpoint lying on the other line, as when two segments share a vertex) is therefore not a crossing.
    """

    def _opposite(a: float, b: float) -> bool:
        return (a > _EPS and b < -_EPS) or (a < -_EPS and b > _EPS)

    d1, d2 = _side(p3, p1, p2), _side(p4, p1, p2)
    d3, d4 = _side(p1, p3, p4), _side(p2, p3, p4)
    return _opposite(d1, d2) and _opposite(d3, d4)


def _point_in_rings(p: np.ndarray, rings: list[np.ndarray]) -> bool:
    """Even-odd ray cast: whether ``p`` is inside the polygon defined by ``rings`` (exterior + holes)."""
    inside = False
    for ring in rings:
        n = len(ring)
        for i in range(n):
            a, b = ring[i], ring[(i + 1) % n]
            if (a[1] > p[1]) != (b[1] > p[1]):
                x_cross = a[0] + (p[1] - a[1]) / (b[1] - a[1]) * (b[0] - a[0])
                if p[0] < x_cross:
                    inside = not inside
    return inside


def _bridge_is_clear(
    h: int, o: int, all_rings: list[np.ndarray], xy: np.ndarray
) -> bool:
    """Whether the segment from hole vertex ``h`` to outer vertex ``o`` is a valid bridge.

    Valid means its midpoint lies in the material (inside the holed polygon) and it crosses no ring edge.
    """
    if not _point_in_rings((xy[h] + xy[o]) * 0.5, all_rings):
        return False
    for ring in all_rings:
        n = len(ring)
        for k in range(n):
            if _segments_cross(xy[h], xy[o], ring[k], ring[(k + 1) % n]):
                return False
    return True


def _best_bridge(
    hole_idx: list[int], outer: list[int], all_rings: list[np.ndarray], xy: np.ndarray
) -> tuple[int, int] | None:
    """Return ``(hi, oi)`` of the shortest valid bridge between ``hole_idx`` and ``outer``, or ``None``."""
    best: tuple[float, int, int] | None = None
    for hi, h in enumerate(hole_idx):
        for oi, o in enumerate(outer):
            if not _bridge_is_clear(h, o, all_rings, xy):
                continue
            dist = float(np.sum((xy[h] - xy[o]) ** 2))
            if best is None or dist < best[0]:
                best = (dist, hi, oi)
    return None if best is None else (best[1], best[2])


def _bridge_holes(
    exterior: list[int], holes: list[list[int]], xy: np.ndarray
) -> list[int]:
    """Merge every hole into the exterior loop via a zero-width bridge, returning one CCW simple loop of indices.

    A bridge is the shortest segment from a hole vertex to an outer vertex that crosses no ring edge and whose
    midpoint is inside the material — a valid diagonal. The hole is then spliced into the outer loop along it.

    Args:
        exterior: exterior-ring vertex indices, counter-clockwise.
        holes: each hole's vertex indices.
        xy: ``(V, 2)`` in-plane coordinates indexed by those vertex indices.

    Returns:
        One counter-clockwise loop of vertex indices with every hole bridged in (bridge endpoints repeated).
    """
    outer = list(exterior)
    all_rings = [xy[exterior]] + [xy[h] for h in holes]
    # Rightmost holes first: a bridge to the outer boundary is least likely to be blocked by another hole.
    ordered = sorted(holes, key=lambda h: max(xy[v][0] for v in h), reverse=True)
    for hole in ordered:
        hole_idx = list(hole)
        if (
            _signed_area(xy[hole_idx]) > 0
        ):  # a hole is traversed clockwise relative to the CCW exterior
            hole_idx.reverse()
        bridge = _best_bridge(hole_idx, outer, all_rings, xy)
        if bridge is None:
            continue  # no valid bridge (malformed input) — leave this hole uncarved rather than corrupt the loop
        hi, oi = bridge
        rotated = hole_idx[hi:] + hole_idx[:hi] + [hole_idx[hi]]
        outer = outer[: oi + 1] + rotated + [outer[oi]] + outer[oi + 1 :]
    return outer


def _ear_clip(loop: list[int], xy: np.ndarray) -> list[tuple[int, int, int]]:
    """Ear-clip one simple CCW loop of vertex indices into triangles (indices into ``xy``)."""
    loop = list(loop)
    if _signed_area(xy[loop]) < 0:
        loop.reverse()
    triangles: list[tuple[int, int, int]] = []
    guard = 0
    while len(loop) > 3 and guard < 100000:
        guard += 1
        n = len(loop)
        clipped = False
        for i in range(n):
            iprev, icur, inext = loop[(i - 1) % n], loop[i], loop[(i + 1) % n]
            a, b, c = xy[iprev], xy[icur], xy[inext]
            if _side(c, a, b) <= _EPS:  # reflex or collinear at icur — not a convex ear
                continue
            if any(
                j not in (iprev, icur, inext) and _in_triangle(xy[j], a, b, c)
                for j in loop
            ):
                continue
            triangles.append((iprev, icur, inext))
            del loop[i]
            clipped = True
            break
        if not clipped:  # numerical dead-end: clip one vertex to guarantee progress (a thin/zero-area triangle)
            triangles.append((loop[0], loop[1], loop[2]))
            del loop[1]
    if len(loop) == 3:
        triangles.append((loop[0], loop[1], loop[2]))
    return triangles


def _strip_closing_vertex(ring: np.ndarray) -> np.ndarray:
    """Drop a repeated closing vertex so a ring is an open vertex list."""
    if len(ring) > 1 and np.allclose(ring[0], ring[-1]):
        return ring[:-1]
    return ring


def triangulate_surface(
    exterior: ArrayLike,
    holes: Sequence[ArrayLike] = (),
) -> tuple[np.ndarray, np.ndarray]:
    """Triangulate one planar 3-D polygon, carving its holes, into vertices and triangle indices.

    The exterior and every hole are projected into the surface's own plane, the holes are bridged into the
    exterior, and the resulting simple polygon is ear-clipped. Ear clipping introduces no new vertices, so every
    returned triangle indexes one of the input vertices and the caller keeps the exact 3-D coordinates.

    Args:
        exterior: ``(N, 3)`` exterior-ring coordinates; a repeated closing vertex is tolerated and dropped.
        holes: zero or more ``(M, 3)`` interior rings (openings) to carve out.

    Returns:
        ``(vertices, triangles)``: ``vertices`` is ``(V, 3) float64`` — the exterior vertices followed by each
        hole's — and ``triangles`` is ``(T, 3) int64`` indices into ``vertices``. ``triangles`` is empty
        ``(0, 3)`` when fewer than three exterior vertices remain.

    Raises:
        ValueError: if the exterior ring is collinear and defines no plane.

    Examples:
        A square wall (in the vertical ``y=0`` plane, so it would collapse in XY) triangulates into two
        triangles over its four vertices:

        >>> verts, tris = triangulate_surface([(0, 0, 0), (2, 0, 0), (2, 0, 2), (0, 0, 2)])
        >>> verts.shape, tris.shape
        ((4, 3), (2, 3))

        A window hole adds its four vertices and is carved out rather than filled:

        >>> verts, tris = triangulate_surface(
        ...     [(0, 0, 0), (4, 0, 0), (4, 0, 3), (0, 0, 3)],
        ...     [[(1, 0, 1), (3, 0, 1), (3, 0, 2), (1, 0, 2)]],
        ... )
        >>> len(verts)
        8
    """
    exterior_arr = _strip_closing_vertex(np.asarray(exterior, dtype="float64")[:, :3])
    hole_arrs = [
        _strip_closing_vertex(np.asarray(h, dtype="float64")[:, :3]) for h in holes
    ]
    hole_arrs = [h for h in hole_arrs if len(h) >= 3]
    if len(exterior_arr) < 3:
        return exterior_arr.reshape(-1, 3), np.empty((0, 3), dtype="int64")

    vertices = (
        np.vstack([exterior_arr, *hole_arrs]) if hole_arrs else exterior_arr.copy()
    )
    origin, u, v = _plane_basis(exterior_arr)
    delta = vertices - origin
    xy = np.column_stack([delta @ u, delta @ v])

    exterior_idx = list(range(len(exterior_arr)))
    holes_idx: list[list[int]] = []
    start = len(exterior_arr)
    for hole in hole_arrs:
        holes_idx.append(list(range(start, start + len(hole))))
        start += len(hole)

    loop = _bridge_holes(exterior_idx, holes_idx, xy) if holes_idx else exterior_idx
    triangles = _ear_clip(loop, xy)
    return vertices, np.asarray(triangles, dtype="int64").reshape(-1, 3)
