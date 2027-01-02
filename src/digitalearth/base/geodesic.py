"""Lines laid on the shortest path over the ground, and cut where that path crosses the 180th meridian.

A line between two far places is the caller's own two points. Drawn as given it is straight on the map, which
is not the way over the ground. `along_great_circle` inserts the points between, so that any backend draws the
path over the ground from the line it was handed. The geodesy is pyramids'
(`FeatureCollection.geodesic_segmentize`); what is here is the cut at the 180th meridian, which a flat map
needs and pyramids leaves to the caller.
"""

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover - resolved by the type checker, never at runtime
    from pyramids.feature import FeatureCollection

__all__ = ["along_great_circle"]

#: The ground gap, in metres, between the points inserted along a great-circle line. At 100 km the drawn line
#: stays within ~0.4 km of the true path on a transatlantic route while adding few points (#879).
_GREAT_CIRCLE_STEP_M = 100_000

#: Two neighbouring longitudes further apart than this many degrees are a jump across the 180th meridian, not a
#: real step, so the line is cut between them rather than drawn across the whole map (#879).
_ANTIMERIDIAN_JUMP_DEG = 180.0


def along_great_circle(features: Any) -> "FeatureCollection":
    """Densify line features along the geodesic, split where they cross the 180th meridian.

    Each straight segment becomes the shortest path over the ground, by delegating the geodesy to pyramids'
    `FeatureCollection.geodesic_segmentize`. `geodesic_segmentize` leaves the 180th-meridian split to the
    caller (a planar map would otherwise join the two longitudes either side of it with a line across the whole
    world), so each densified path is cut there into a `MultiLineString` that stays **one row**: its columns
    still describe the whole line. `geodesic_segmentize` also refuses a null geometry, so a row without a
    geometry is dropped and the rest densified.

    Args:
        features: A pyramids `FeatureCollection` (or a GeoDataFrame) of line geometries.

    Returns:
        A pyramids `FeatureCollection`, the rows with a geometry densified along the geodesic (and cut at the
        180th meridian when their longitudes cross it), the empty-geometry rows dropped.

    Examples:
        - A line from Tokyo to San Francisco crosses the 180th meridian, so it comes back in two parts that are
          still one row:
            ```python
            >>> from pyramids.feature import FeatureCollection
            >>> from digitalearth.base.geodesic import along_great_circle
            >>> route = {
            ...     "type": "Feature",
            ...     "geometry": {
            ...         "type": "LineString",
            ...         "coordinates": [[139.78, 35.55], [-122.38, 37.62]],
            ...     },
            ...     "properties": {"route": "hnd-sfo"},
            ... }
            >>> dense = along_great_circle(FeatureCollection.from_features([route], crs=4326))
            >>> len(dense), dense.geometry.iloc[0].geom_type, len(dense.geometry.iloc[0].geoms)
            (1, 'MultiLineString', 2)

            ```
    """
    from pyramids.feature import FeatureCollection

    fc = (
        features
        if isinstance(features, FeatureCollection)
        else FeatureCollection(features)
    )
    # `geodesic_segmentize` refuses a null or empty geometry; drop those rows so the rest still densify.
    present = fc[fc.geometry.notna() & ~fc.geometry.is_empty]
    dense = FeatureCollection(present).geodesic_segmentize(_GREAT_CIRCLE_STEP_M)
    if not getattr(dense.crs, "is_geographic", False):
        # Only longitudes in degrees cross the 180th meridian; a projected line cannot, and testing its metre
        # steps against 180 would cut it at every vertex.
        return dense
    geometry = dense.geometry
    dense[geometry.name] = [
        _split_at_antimeridian(geom, dense.crs, FeatureCollection) for geom in geometry
    ]
    return dense


def _split_at_antimeridian(geom: Any, crs: Any, fc_type: Any) -> Any:
    """Cut one densified line where its longitudes jump the 180th meridian, else return it unchanged.

    Args:
        geom: A densified `LineString` or `MultiLineString` in geographic degrees.
        crs: The collection's CRS, attached to any rebuilt geometry.
        fc_type: The `FeatureCollection` class, used to build the split geometry through pyramids, so this
            module imports no geometry library of its own.

    Returns:
        `geom` when it never crosses the meridian, or a `MultiLineString` of the parts it was cut into.
    """
    parts: list[list[Any]] = []
    for line in _line_coordinates(geom):
        parts.extend(_cut_longitude_jumps(line))
    parts = [run for run in parts if len(run) >= 2]
    if len(parts) <= 1:
        return geom
    feature = {
        "type": "Feature",
        "geometry": {
            "type": "MultiLineString",
            "coordinates": [[list(point) for point in part] for part in parts],
        },
        "properties": {},
    }
    return fc_type.from_features([feature], crs=crs).geometry.iloc[0]


def _line_coordinates(geom: Any) -> list[list[Any]]:
    """Return the coordinate sequence of each line in `geom` (one for a `LineString`, many for a multi)."""
    if geom.geom_type == "MultiLineString":
        return [list(part.coords) for part in geom.geoms]
    return [list(geom.coords)]


def _cut_longitude_jumps(coordinates: list[Any]) -> list[list[Any]]:
    """Split one coordinate sequence into runs, breaking where two neighbours jump the 180th meridian.

    Args:
        coordinates: The `(lon, lat)` vertices of one densified line, in degrees.

    Each break carries the meridian point (`+-180` at the latitude the segment crosses it) into both runs,
    so the two parts meet at the meridian and neither is left a lone, undrawable vertex -- the case when the
    crossing falls on the first or last segment (a one-point line is refused when the geometry is built).

    Returns:
        One or more coordinate runs; a single run when the line never crosses the meridian.
    """
    runs = [[coordinates[0]]]
    for previous, current in zip(coordinates, coordinates[1:]):
        if abs(current[0] - previous[0]) > _ANTIMERIDIAN_JUMP_DEG:
            exit_lon = 180.0 if previous[0] > current[0] else -180.0
            latitude = _meridian_latitude(previous, current, exit_lon)
            runs[-1].append((exit_lon, latitude))
            runs.append([(-exit_lon, latitude), current])
        else:
            runs[-1].append(current)
    return runs


def _meridian_latitude(previous: Any, current: Any, exit_lon: float) -> float:
    """Return the latitude at which the segment `previous` -> `current` crosses `exit_lon` (`+-180`).

    Args:
        previous: The `(lon, lat)` vertex before the meridian jump.
        current: The `(lon, lat)` vertex after it, on the far side of `+-180`.
        exit_lon: The meridian the segment leaves through, `180.0` eastbound or `-180.0` westbound.

    Returns:
        The crossing latitude, linearly interpolated along the segment after unwrapping `current` so the
        two longitudes are continuous across the meridian.
    """
    unwrapped = current[0] + 360.0 if previous[0] > current[0] else current[0] - 360.0
    fraction = (exit_lon - previous[0]) / (unwrapped - previous[0])
    return float(previous[1] + fraction * (current[1] - previous[1]))
