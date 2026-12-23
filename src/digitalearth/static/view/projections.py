"""Named map projections + projected-frame geometry for the globe/projection tier.

This module is the digitalearth side of the projected-maps plan (tasks DC.1–DC.3). It provides:

- **named projections** (`orthographic`, `robinson`, `mollweide`, `polar_north`/`polar_south`, `web_mercator`)
  resolving to a CRS spec that pyramids' ``to_crs`` / ``reproject_coordinates`` accept;
- :func:`projection_frame` — the projection's **boundary** polygon + projected limits;
- :func:`graticule` — projected lon/lat **grid polylines**.

The boundary/graticule geometry is assembled here from pyramids' existing coordinate transform
(``pyramids.base.crs.reproject_coordinates``, which accepts arbitrary CRS) plus numpy — no shapely in
digitalearth, no new pyramids code. cleopatra then *draws* this geometry via ``apply_projection_frame``.
"""

from collections.abc import Callable
from typing import Any

import numpy as np
from pyramids.base.crs import reproject_coordinates

from digitalearth.base.arrays import ring_runs

__all__ = [
    "PROJECTIONS",
    "get",
    "projection_frame",
    "graticule",
    "densify_lonlat",
    "close_visible_runs",
    "orthographic",
    "robinson",
    "mollweide",
    "polar_north",
    "polar_south",
    "web_mercator",
    "geostationary",
    "nearside_perspective",
    "utm",
    "stereographic",
    "albers_equal_area",
    "lambert_conformal",
    "sinusoidal",
    "equal_earth",
    "true_north_rotation",
]

#: Nominal geostationary satellite height above the ellipsoid, metres (≈ the GOES/Meteosat orbit).
_GEO_HEIGHT_M = 35785831.0


# ---------------------------------------------------------------- named projections


def web_mercator() -> int:
    """Web Mercator (EPSG:3857) — the slippy-map default."""
    return 3857


def polar_north() -> int:
    """NSIDC Sea Ice Polar Stereographic North (EPSG:3413)."""
    return 3413


def polar_south() -> int:
    """Antarctic Polar Stereographic (EPSG:3031)."""
    return 3031


def orthographic(lon: float = 0.0, lat: float = 0.0) -> str:
    """Orthographic 'globe' centred on ``(lon, lat)`` — a proj4 string (no EPSG code)."""
    return f"+proj=ortho +lat_0={lat} +lon_0={lon} +datum=WGS84 +units=m +no_defs"


def robinson(lon: float = 0.0) -> str:
    """Robinson world projection centred on ``lon`` — a proj4 string."""
    return f"+proj=robin +lon_0={lon} +datum=WGS84 +units=m +no_defs"


def mollweide(lon: float = 0.0) -> str:
    """Mollweide equal-area world projection centred on ``lon`` — a proj4 string."""
    return f"+proj=moll +lon_0={lon} +datum=WGS84 +units=m +no_defs"


def geostationary(
    lon: float = 0.0, height: float = _GEO_HEIGHT_M, sweep: str = "y"
) -> str:
    """Geostationary satellite view — a proj4 string for a sub-point at ``lon``.

    Args:
        lon: Sub-satellite longitude (the orbital slot), degrees.
        height: Satellite height above the ellipsoid, metres (defaults to the nominal GEO orbit).
        sweep: Scan-sweep axis, ``"y"`` (GOES/Meteosat) or ``"x"``.
    """
    return (
        f"+proj=geos +h={height:.0f} +lon_0={lon} +sweep={sweep} "
        "+datum=WGS84 +units=m +no_defs"
    )


def nearside_perspective(
    lon: float = 0.0, lat: float = 0.0, height: float = _GEO_HEIGHT_M
) -> str:
    """Near-sided perspective ('view from height ``height``') centred on ``(lon, lat)`` — a proj4 string."""
    return (
        f"+proj=nsper +h={height:.0f} +lat_0={lat} +lon_0={lon} "
        "+datum=WGS84 +units=m +no_defs"
    )


def utm(zone: int, south: bool = False) -> int:
    """Universal Transverse Mercator (WGS84) — the EPSG code for ``zone`` (1–60).

    Args:
        zone: UTM zone number, 1–60.
        south: ``True`` for the southern-hemisphere band (327zz), else the northern band (326zz).

    Returns:
        The EPSG integer code, e.g. ``32631`` for zone 31 north.

    Raises:
        ValueError: if ``zone`` is not in 1–60.
    """
    if not 1 <= int(zone) <= 60:
        raise ValueError(f"UTM zone must be in 1..60, got {zone!r}")
    return (32700 if south else 32600) + int(zone)


def stereographic(lon: float = 0.0, lat: float = 0.0) -> str:
    """Stereographic projection centred on ``(lon, lat)`` — a proj4 string."""
    return f"+proj=stere +lat_0={lat} +lon_0={lon} +datum=WGS84 +units=m +no_defs"


def albers_equal_area(
    lat_1: float = 20.0, lat_2: float = 50.0, lat_0: float = 0.0, lon_0: float = 0.0
) -> str:
    """Albers equal-area conic between standard parallels ``lat_1``/``lat_2`` — a proj4 string."""
    return (
        f"+proj=aea +lat_1={lat_1} +lat_2={lat_2} +lat_0={lat_0} +lon_0={lon_0} "
        "+datum=WGS84 +units=m +no_defs"
    )


def lambert_conformal(
    lat_1: float = 33.0, lat_2: float = 45.0, lat_0: float = 0.0, lon_0: float = 0.0
) -> str:
    """Lambert conformal conic between standard parallels ``lat_1``/``lat_2`` — a proj4 string."""
    return (
        f"+proj=lcc +lat_1={lat_1} +lat_2={lat_2} +lat_0={lat_0} +lon_0={lon_0} "
        "+datum=WGS84 +units=m +no_defs"
    )


def sinusoidal(lon: float = 0.0) -> str:
    """Sinusoidal equal-area world projection centred on ``lon`` — a proj4 string."""
    return f"+proj=sinu +lon_0={lon} +datum=WGS84 +units=m +no_defs"


def equal_earth(lon: float = 0.0) -> str:
    """Equal Earth equal-area world projection centred on ``lon`` — a proj4 string."""
    return f"+proj=eqearth +lon_0={lon} +datum=WGS84 +units=m +no_defs"


#: Registry of projection-name → factory. ``get(name, **kw)`` resolves a CRS spec.
PROJECTIONS: dict[str, Callable[..., Any]] = {
    "web_mercator": web_mercator,
    "polar_north": polar_north,
    "polar_south": polar_south,
    "orthographic": orthographic,
    "robinson": robinson,
    "mollweide": mollweide,
    "geostationary": geostationary,
    "nearside_perspective": nearside_perspective,
    "utm": utm,
    "stereographic": stereographic,
    "albers_equal_area": albers_equal_area,
    "lambert_conformal": lambert_conformal,
    "sinusoidal": sinusoidal,
    "equal_earth": equal_earth,
}


def get(name: str, **kwargs) -> Any:
    """Resolve a registered projection name to a CRS spec.

    Args:
        name: A key of :data:`PROJECTIONS` (case-insensitive), e.g. ``"orthographic"``.
        **kwargs: Forwarded to the factory (e.g. ``lon``/``lat`` for ``orthographic``).

    Returns:
        The CRS spec (an EPSG int or a proj4 string) for pyramids ``to_crs``.

    Raises:
        KeyError: if ``name`` is not registered.

    Examples:
        - Resolve an EPSG-coded projection:
            ```python
            >>> from digitalearth.static.view import projections
            >>> projections.get("web_mercator")
            3857

            ```
        - Resolve a parametrised proj4 projection:
            ```python
            >>> from digitalearth.static.view import projections
            >>> projections.get("orthographic", lon=-9, lat=39)
            '+proj=ortho +lat_0=39 +lon_0=-9 +datum=WGS84 +units=m +no_defs'

            ```
    """
    key = name.strip().lower()
    if key not in PROJECTIONS:
        raise KeyError(f"unknown projection {name!r}; known: {sorted(PROJECTIONS)}")
    return PROJECTIONS[key](**kwargs)


# ---------------------------------------------------------------- grid convergence (true north)


def true_north_rotation(
    crs: Any, cx: float, cy: float, *, step_deg: float = 0.1
) -> float:
    """Grid convergence at ``(cx, cy)`` — degrees clockwise from grid-up to **true** north (PAR-F1).

    A north arrow points to grid north (straight up) unless told otherwise, but on most projections grid
    north and true north diverge away from the central meridian — the *grid convergence*. This computes it at
    a projected point so a north arrow can be rotated to true north automatically: the point is converted to
    lon/lat, a short meridian step is taken either side of it (a central difference, so the projection's
    curvature cancels), both ends are reprojected, and the angle of that north-pointing segment from vertical
    is the convergence. cleopatra owns no CRS, so this lives here and the value is passed to its north arrow.

    Args:
        crs: The display CRS the point is in (EPSG int or proj string) — anything pyramids reprojects.
        cx: The point's x coordinate in ``crs`` (typically the frame centre).
        cy: The point's y coordinate in ``crs``.
        step_deg: Half the meridian step, degrees; the default is ample and robust away from the poles.

    Returns:
        The convergence in degrees clockwise from up, rounded to 0.01°, so a conformal cylindrical CRS whose
        meridians are exactly vertical (Web Mercator) reads ``0.0`` rather than float noise. ``0.0`` when the
        point or its reprojection is non-finite (off the projection's domain).

    Examples:
        - Web Mercator's meridians are vertical, so the convergence is zero everywhere:
            ```python
            >>> from digitalearth.static.view.projections import true_north_rotation
            >>> true_north_rotation(3857, 1.0e6, 6.0e6)
            0.0

            ```
        - A Lambert conformal conic off its central meridian has a real, non-zero convergence:
            ```python
            >>> from digitalearth.static.view.projections import lambert_conformal, true_north_rotation
            >>> crs = lambert_conformal(lat_1=33, lat_2=45, lon_0=-100)
            >>> abs(true_north_rotation(crs, -8.0e5, 5.0e6)) > 1.0
            True

            ```
    """
    lon, lat = reproject_coordinates([cx], [cy], from_crs=crs, to_crs=4326)
    lon0, lat0 = float(lon[0]), float(lat[0])
    if not (np.isfinite(lon0) and np.isfinite(lat0)):
        return 0.0
    north = min(lat0 + step_deg, 90.0 - 1e-6)
    south = max(lat0 - step_deg, -90.0 + 1e-6)
    (nx, sx), (ny, sy) = reproject_coordinates(
        [lon0, lon0], [north, south], from_crs=4326, to_crs=crs
    )
    dx, dy = float(nx) - float(sx), float(ny) - float(sy)
    if not (np.isfinite(dx) and np.isfinite(dy)):
        return 0.0
    # A degenerate zero-length segment needs no special case: numpy.arctan2(0.0, 0.0) is 0.0, which rounds to
    # the same 0.0 this returns — so there is no float-equality guard to trip over (SonarCloud S1244).
    return round(float(np.degrees(np.arctan2(dx, dy))), 2) + 0.0


# ---------------------------------------------------------------- geometry helpers


def _drop_interior_points(pts: np.ndarray) -> np.ndarray:
    """Drop the points that lie strictly inside the polygon of the eight extreme points.

    The Akl-Toussaint heuristic: a point inside the polygon spanned by the points extreme along the axes and
    the diagonals (min/max of x, y, x+y and x-y) cannot be a convex-hull vertex, so removing it leaves the
    hull unchanged while sparing the monotone chain the bulk of a filled point cloud (review #381). Eight
    directions rather than four because the four axis extremes alone span only an inscribed diamond that
    covers about half a filled rectangle; adding the diagonals makes an octagon that discards far more of a
    projected sphere's filled interior. The test is one vectorised cross-product per polygon edge: a point
    strictly inside a convex polygon has the same sign against every edge, whichever way it winds, so the
    mask is winding-agnostic and a point *on* an edge (cross of zero) is kept, never dropped.

    Args:
        pts: An ``(N, 2)`` array of unique points.

    Returns:
        The points that are not strictly interior — the hull vertices and whatever boundary points share
        their band. Returns ``pts`` unchanged when there are too few to be worth filtering, or when the
        extremes collapse to fewer than three distinct points (a degenerate, near-collinear cloud the polygon
        cannot bound).

    Examples:
        - A filled grid's interior is discarded, leaving far fewer points for the hull to walk:
            ```python
            >>> import numpy as np
            >>> from digitalearth.static.view.projections import _drop_interior_points
            >>> grid = np.stack(np.meshgrid(np.arange(10.0), np.arange(10.0)), -1).reshape(-1, 2)
            >>> bool(len(_drop_interior_points(grid)) < len(grid))
            True

            ```
        - A cloud below the size guard is returned unchanged — filtering a handful of points saves nothing:
            ```python
            >>> import numpy as np
            >>> from digitalearth.static.view.projections import _drop_interior_points
            >>> small = np.array([[0.0, 0.0], [2.0, 0.0], [1.0, 1.0]])
            >>> len(_drop_interior_points(small))
            3

            ```
    """
    if len(pts) < 32:
        return pts
    x, y = pts[:, 0], pts[:, 1]
    diag1, diag2 = x + y, x - y
    extremes = pts[
        [
            x.argmin(),
            x.argmax(),
            y.argmin(),
            y.argmax(),
            diag1.argmin(),
            diag1.argmax(),
            diag2.argmin(),
            diag2.argmax(),
        ]
    ]
    poly = np.unique(extremes, axis=0)
    if len(poly) < 3:
        return pts
    centre = poly.mean(axis=0)
    poly = poly[np.argsort(np.arctan2(poly[:, 1] - centre[1], poly[:, 0] - centre[0]))]
    nxt = np.roll(poly, -1, axis=0)
    edge = nxt - poly
    # Cross of each edge with the vector to every point: shape (edges, N).
    crosses = np.stack(
        [
            edge[k, 0] * (pts[:, 1] - poly[k, 1])
            - edge[k, 1] * (pts[:, 0] - poly[k, 0])
            for k in range(len(poly))
        ]
    )
    inside = (crosses > 0).all(axis=0) | (crosses < 0).all(axis=0)
    return pts[~inside]


def _convex_hull(points: np.ndarray) -> np.ndarray:
    """Return the convex-hull ring (closed) of 2-D ``points`` via Andrew's monotone chain (pure numpy).

    Fewer than three (unique) points cannot form a polygon, so the degenerate input is returned closed as-is:
    one point repeats to a 2-vertex ring, an empty input stays empty.

    Args:
        points: An ``(N, 2)`` array of 2-D points (duplicates are collapsed before hulling).

    Returns:
        The closed hull ring as an ``(M, 2)`` array whose first vertex repeats at the end; an empty
        ``(0, 2)`` array when ``points`` is empty.

    Examples:
        - The hull of a filled square is its four corners, closed back to the start:
            ```python
            >>> import numpy as np
            >>> from digitalearth.static.view.projections import _convex_hull
            >>> sq = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.5, 0.5]])
            >>> ring = _convex_hull(sq)
            >>> bool(np.allclose(ring[0], ring[-1]))
            True
            >>> len(ring)
            5

            ```
        - A single point is returned as a closed degenerate ring (itself, repeated):
            ```python
            >>> import numpy as np
            >>> from digitalearth.static.view.projections import _convex_hull
            >>> _convex_hull(np.array([[2.0, 3.0]])).tolist()
            [[2.0, 3.0], [2.0, 3.0]]

            ```
    """
    pts = np.unique(points, axis=0)
    if len(pts) < 3:
        return np.vstack([pts, pts[:1]]) if len(pts) else pts
    # Discard the points no hull vertex can be among before the Python chain walks them: a global
    # projection samples a filled region (720x360 ~ 259k points), yet its hull is the thin boundary band,
    # and the monotone chain below cost ~1.8s walking all of them in Python (review #381). The
    # Akl-Toussaint heuristic keeps only the points outside the octagon of the eight extreme points (the
    # axes and the two diagonals) — every interior point is provably not a hull vertex — which is an exact
    # reduction done in vectorised numpy, leaving the chain a few thousand boundary points instead of a
    # quarter-million.
    pts = _drop_interior_points(pts)
    pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]

    def cross2d(o, a, b):
        """2-D cross product (b - o) x (a - o); >0 = left turn (numpy.cross on 2-D is deprecated)."""
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    def half(chain_pts):
        hull: list[np.ndarray] = []
        for p in chain_pts:
            while len(hull) >= 2 and cross2d(hull[-2], hull[-1], p) <= 0:
                hull.pop()
            hull.append(p)
        return hull[:-1]

    lower = half(pts)
    upper = half(pts[::-1])
    ring = np.array(lower + upper)
    return np.vstack([ring, ring[:1]])


def _split_finite(x: np.ndarray, y: np.ndarray) -> list[np.ndarray]:
    """Split parallel x/y into contiguous finite-run polylines (drops off-domain / antimeridian gaps).

    A line crossing the projection limb (or the antimeridian) reprojects to runs of finite points separated
    by ``inf``/``nan``; this keeps each finite run as its own polyline so nothing wraps across the figure.
    Single-point runs are discarded — a polyline needs at least two vertices to draw.

    Args:
        x: X coordinates of the polyline, in order; non-finite entries mark the breaks.
        y: Y coordinates, parallel to ``x`` (the same index is a break if either ``x`` or ``y`` is
            non-finite).

    Returns:
        A list of ``(M, 2)`` arrays, one per contiguous finite run of length ≥ 2 (empty list if none).

    Examples:
        - A gap (``nan``) splits one line into two separate finite polylines:
            ```python
            >>> import numpy as np
            >>> from digitalearth.static.view.projections import _split_finite
            >>> x = np.array([0.0, 1.0, np.nan, 3.0, 4.0])
            >>> y = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
            >>> segs = _split_finite(x, y)
            >>> [seg.tolist() for seg in segs]
            [[[0.0, 0.0], [1.0, 1.0]], [[3.0, 3.0], [4.0, 4.0]]]

            ```
        - An isolated finite point (length-1 run) is dropped:
            ```python
            >>> import numpy as np
            >>> from digitalearth.static.view.projections import _split_finite
            >>> x = np.array([np.inf, 5.0, np.inf])
            >>> y = np.array([0.0, 5.0, 0.0])
            >>> _split_finite(x, y)
            []

            ```
    """
    finite = np.isfinite(x) & np.isfinite(y)
    out: list[np.ndarray] = []
    run: list[tuple[float, float]] = []
    for xi, yi, ok in zip(x, y, finite):
        if ok:
            run.append((xi, yi))
        elif run:
            out.append(np.asarray(run))
            run = []
    if run:
        out.append(np.asarray(run))
    return [r for r in out if len(r) > 1]


def densify_lonlat(xy: np.ndarray, step_deg: float = 1.0) -> np.ndarray:
    """Insert intermediate lon/lat vertices so each segment spans at most ``step_deg`` degrees.

    A straight lon/lat edge curves under most projections, and a coarse edge crossing the projection limb
    gives a ragged finite/non-finite transition. Densifying first makes the reprojected outline smooth and
    the limb crossing sharp, so :func:`close_visible_runs` re-closes it cleanly.

    Args:
        xy: An ``(N, 2)`` array of ``(lon, lat)`` vertices (e.g. a polygon's exterior ring).
        step_deg: Maximum spacing between consecutive output vertices, in degrees.

    Returns:
        An ``(M, 2)`` array with ``M >= N`` vertices; the original vertices are preserved in order.

    Examples:
        - A single 3-degree edge is split so no sub-segment exceeds the 1-degree step:
            ```python
            >>> import numpy as np
            >>> from digitalearth.static.view.projections import densify_lonlat
            >>> out = densify_lonlat(np.array([[0.0, 0.0], [3.0, 0.0]]), step_deg=1.0)
            >>> out[:, 0].tolist()
            [0.0, 1.0, 2.0, 3.0]

            ```
    """
    xy = np.asarray(xy, dtype=float)
    if len(xy) < 2:
        return xy
    out: list[np.ndarray] = []
    for a, b in zip(xy[:-1], xy[1:]):
        seg = max(int(np.ceil(np.hypot(*(b - a)) / max(step_deg, 1e-9))), 1)
        ts = np.linspace(0.0, 1.0, seg, endpoint=False)
        out.append(a + np.outer(ts, b - a))
    out.append(xy[-1:])
    return np.vstack(out)


def _nearest_boundary_index(boundary_open: np.ndarray, pt: np.ndarray) -> int:
    """Index of the boundary vertex nearest ``pt`` (in projected coordinates)."""
    return int(
        np.argmin(np.hypot(boundary_open[:, 0] - pt[0], boundary_open[:, 1] - pt[1]))
    )


def _boundary_arc(boundary_open: np.ndarray, i: int, j: int) -> np.ndarray:
    """Return the **shorter** cyclic arc of boundary vertices from index ``i`` to ``j`` (inclusive)."""
    n = len(boundary_open)
    fwd, bwd = (j - i) % n, (i - j) % n
    if fwd <= bwd:
        idx = [(i + k) % n for k in range(fwd + 1)]
    else:
        idx = [(i - k) % n for k in range(bwd + 1)]
    return boundary_open[idx]


def close_visible_runs(
    x: np.ndarray, y: np.ndarray, boundary: np.ndarray
) -> list[np.ndarray]:
    """Turn a reprojected polygon ring into finite, closed, limb-clipped fill rings.

    The far hemisphere of a global polygon reprojects to ``inf``/``nan``; the visible part is one or more
    finite runs. They are found with :func:`~digitalearth.base.arrays.ring_runs`, which treats the ring as the
    loop it is: a visible stretch crossing the ring's seam stays one run instead of being cut in two there,
    which is what used to add a spur from the ring's first vertex to the limb. A fully-finite ring is simply
    closed. A ring that crosses the
    projection limb has each visible run re-closed along the **shorter** ``boundary`` arc between the run's
    endpoints (the limb maps to the boundary). The shorter-arc rule is exact when the visible span is under
    half the limb (most continents in a hemisphere view); a span over half the limb may mis-close — a known
    v1 limit, and the caller's boundary clip keeps every result inside the disc regardless.

    Args:
        x: Projected x coordinates of the densified ring (non-finite on the far side).
        y: Projected y coordinates, parallel to ``x``.
        boundary: The closed convex boundary ring ``(B, 2)`` from :func:`projection_frame` (first vertex
            repeated at the end).

    Returns:
        A list of closed, fully-finite ``(M, 2)`` fill rings (empty when the polygon is entirely far-side).

    Examples:
        - A fully-visible ring is returned closed, unchanged in shape:
            ```python
            >>> import numpy as np
            >>> from digitalearth.static.view.projections import close_visible_runs, projection_frame
            >>> boundary, _, _ = projection_frame(3857, n=180)
            >>> x = np.array([0.0, 1.0, 1.0, 0.0])
            >>> y = np.array([0.0, 0.0, 1.0, 1.0])
            >>> rings = close_visible_runs(x, y, boundary)
            >>> len(rings)
            1
            >>> bool(np.allclose(rings[0][0], rings[0][-1]))
            True

            ```
        - A ring that starts on the visible side and runs off the limb re-closes as one piece:
            ```python
            >>> import numpy as np
            >>> from pyramids.base.crs import reproject_coordinates
            >>> from digitalearth.static.view.projections import (
            ...     close_visible_runs, orthographic, projection_frame,
            ... )
            >>> crs = orthographic(0, 0)
            >>> boundary, _, _ = projection_frame(crs, n=180)
            >>> lons = np.linspace(60, 120, 20)
            >>> ring = np.vstack([
            ...     np.column_stack([lons, np.full(20, -30.0)]),
            ...     np.column_stack([lons[::-1], np.full(20, 30.0)]),
            ... ])
            >>> x, y = reproject_coordinates(
            ...     ring[:, 0].tolist(), ring[:, 1].tolist(), from_crs=4326, to_crs=crs
            ... )
            >>> len(close_visible_runs(np.asarray(x, float), np.asarray(y, float), boundary))
            1

            ```
        - A ring wholly on the far side has nothing to fill:
            ```python
            >>> import numpy as np
            >>> from digitalearth.static.view.projections import (
            ...     close_visible_runs, orthographic, projection_frame,
            ... )
            >>> boundary, _, _ = projection_frame(orthographic(0, 0), n=90)
            >>> close_visible_runs(np.full(4, np.inf), np.full(4, np.inf), boundary)
            []

            ```
    """
    points = np.column_stack([np.asarray(x, dtype=float), np.asarray(y, dtype=float)])
    seen = np.isfinite(points).all(axis=1)
    if len(points) > 1 and seen[0] and np.array_equal(points[0], points[-1]):
        # a closed ring repeats its first vertex; the repeat would sit inside the run crossing the seam
        points, seen = points[:-1], seen[:-1]
    fully = bool(seen.all())
    boundary_open = np.asarray(boundary)[:-1]
    out: list[np.ndarray] = []
    for index in ring_runs(seen):
        if index.size < 2:
            continue  # a lone visible vertex encloses nothing
        run = points[index]
        if fully:
            ring = np.vstack([run, run[:1]])
        else:
            arc = _boundary_arc(
                boundary_open,
                _nearest_boundary_index(boundary_open, run[-1]),
                _nearest_boundary_index(boundary_open, run[0]),
            )
            ring = np.vstack([run, arc, run[:1]])
        out.append(ring)
    return out


def projection_frame(
    crs: Any, n: int = 720
) -> tuple[np.ndarray, tuple[float, float], tuple[float, float]]:
    """Return the boundary polygon and projected limits of a CRS's valid domain.

    Samples the whole sphere on a lon/lat grid, projects it via pyramids, keeps the finite points, and takes
    their convex hull — a circle for orthographic, a rounded rectangle for Robinson/Mollweide, a rectangle
    for cylindrical CRSs.

    Args:
        crs: Target CRS (EPSG int or proj4 string) — anything pyramids ``reproject_coordinates`` accepts.
        n: Longitude sample count (latitude uses ``n // 2``); higher = smoother boundary.

    Returns:
        ``(boundary_xy, (xmin, xmax), (ymin, ymax))`` — an ``(N, 2)`` closed ring + projected limits.

    Raises:
        ValueError: if every sphere sample projects to a non-finite coordinate, so the CRS has no finite
            projected domain (rather than letting ``min()``/``max()`` fail on an empty array).

    Examples:
        - The Web-Mercator domain is a rectangle whose limits are symmetric about 0:
            ```python
            >>> from digitalearth.static.view import projections
            >>> ring, xlim, ylim = projections.projection_frame(3857, n=180)
            >>> ring.shape[1]
            2
            >>> bool(xlim[0] < 0 < xlim[1])
            True

            ```
    """
    lon = np.linspace(-180, 180, n)
    lat = np.linspace(-90, 90, max(n // 2, 2))
    grid_lon, grid_lat = np.meshgrid(lon, lat)
    # `precision=None` skips pyramids' per-coordinate `round(value, 6)` — a Python list comprehension over
    # every sampled point (518k `round` calls at n=720), pure overhead for a hull whose vertices need no
    # six-decimal tidying (review #381). The unrounded coordinates give the same boundary.
    px, py = reproject_coordinates(
        grid_lon.ravel().tolist(),
        grid_lat.ravel().tolist(),
        from_crs=4326,
        to_crs=crs,
        precision=None,
    )
    px, py = np.asarray(px, dtype=float), np.asarray(py, dtype=float)
    mask = np.isfinite(px) & np.isfinite(py)
    if not mask.any():
        raise ValueError(f"CRS {crs!r} has no finite projected domain over the sphere")
    pts = np.column_stack([px[mask], py[mask]])
    ring = _convex_hull(pts)
    return (
        ring,
        (float(pts[:, 0].min()), float(pts[:, 0].max())),
        (float(pts[:, 1].min()), float(pts[:, 1].max())),
    )


def graticule(
    crs: Any,
    lon_step: float = 30.0,
    lat_step: float = 30.0,
    dens: int = 200,
    window: tuple[float, float, float, float] | None = None,
) -> list[np.ndarray]:
    """Return projected lon/lat grid polylines (meridians + parallels) for a CRS.

    Each meridian/parallel is densified in lon/lat, projected via pyramids, and split at non-finite points
    (the projection limb / antimeridian) so nothing wraps across the figure.

    The meridian/parallel positions are the same world-phase ticks whatever the view — a multiple of the step
    from the datelines/poles — so framing never shifts a line, only which lines are cut. With a ``window`` only
    the lines the view holds (plus one step of margin on each side, so an edge line is not clipped off) are
    generated: a fine step on a small region draws a handful of lines rather than a world's worth. Each line is
    still densified across its full span in the other axis — matplotlib clips it to the axes — so a reframe
    re-cuts to the new view by regenerating with its window, and an unframed/global view (``window=None``)
    draws the whole world exactly as before.

    Args:
        crs: Target CRS (EPSG int or proj4 string).
        lon_step: Spacing between meridians, degrees.
        lat_step: Spacing between parallels, degrees.
        dens: Points per line before splitting (higher = smoother curves).
        window: ``(lon_min, lat_min, lon_max, lat_max)`` in degrees to clip generation to, or ``None``
            (default) for the whole world.

    Returns:
        A list of ``(M, 2)`` projected polylines.

    Examples:
        - A Web-Mercator graticule yields several straight grid lines:
            ```python
            >>> from digitalearth.static.view import projections
            >>> lines = projections.graticule(3857, lon_step=60, lat_step=30)
            >>> len(lines) > 0
            True
            >>> lines[0].shape[1]
            2

            ```
        - A window clips generation to the lines the view holds, so a 2° region draws only a few:
            ```python
            >>> from digitalearth.static.view import projections
            >>> few = projections.graticule(4326, lon_step=1, lat_step=1, window=(4.0, 50.0, 6.0, 52.0))
            >>> world = projections.graticule(4326, lon_step=1, lat_step=1)
            >>> len(few) < len(world)
            True

            ```
    """
    if window is None:
        lon_min, lat_min, lon_max, lat_max = -180.0, -90.0, 180.0, 90.0
    else:
        lon_min, lat_min, lon_max, lat_max = window
    lines: list[np.ndarray] = []
    for lon in np.arange(-180, 180 + lon_step, lon_step):
        if not (lon_min - lon_step <= lon <= lon_max + lon_step):
            continue
        lat = np.linspace(-89.5, 89.5, dens)
        x, y = reproject_coordinates(
            np.full_like(lat, lon).tolist(), lat.tolist(), from_crs=4326, to_crs=crs
        )
        lines += _split_finite(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
    for lat in np.arange(-90 + lat_step, 90, lat_step):
        if not (lat_min - lat_step <= lat <= lat_max + lat_step):
            continue
        lon = np.linspace(-180, 180, dens)
        x, y = reproject_coordinates(
            lon.tolist(), np.full_like(lon, lat).tolist(), from_crs=4326, to_crs=crs
        )
        lines += _split_finite(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
    return lines
