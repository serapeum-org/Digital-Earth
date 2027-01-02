"""Lines laid on the shortest path over the ground, and cut where that path crosses the 180th meridian.

A line between two far places is the caller's own two points. Drawn as given it is straight on the map, which
is not the way over the ground. `along_great_circle` inserts the points between, so that any backend draws the
path over the ground from the line it was handed. The geodesy is pyramids'
(`FeatureCollection.geodesic_segmentize`); what is here is the cut at the 180th meridian, which a flat map
needs and pyramids leaves to the caller.
"""

from typing import TYPE_CHECKING, Any

import numpy as np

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
    still describe the whole line. `geodesic_segmentize` also refuses a null or an empty geometry, so a row
    with either is dropped and the rest densified.

    Args:
        features: A pyramids `FeatureCollection` (or a GeoDataFrame) of line geometries. It is read, not
            changed: the dense lines are written to the collection that is returned.

    Returns:
        A pyramids `FeatureCollection` of the rows that hold a line, each densified along the geodesic and cut
        where it crosses the 180th meridian. A row that was cut holds a `MultiLineString`; the other rows keep
        the type they had. Every row keeps its index and its columns. The collection is in the CRS of
        `features`, with one exception: when `features` is projected and at least one of its lines is cut,
        every row comes back in longitude and latitude (EPSG:4326), the rows that were not cut included.

    Raises:
        pyramids.errors.InvalidGeometryError: when a row holds a geometry that is not a line, such as a
            point or a polygon.
        pyramids.errors.CRSError: when `features` has no CRS, so nothing says what its coordinates measure.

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
        - A line from Amsterdam to Los Angeles stays on one side of the meridian, so it stays one line. It
          gains the points in between, and the path bows north of both its ends:
            ```python
            >>> from pyramids.feature import FeatureCollection
            >>> from digitalearth.base.geodesic import along_great_circle
            >>> route = {
            ...     "type": "Feature",
            ...     "geometry": {
            ...         "type": "LineString",
            ...         "coordinates": [[4.76, 52.31], [-118.41, 33.94]],
            ...     },
            ...     "properties": {"route": "ams-lax"},
            ... }
            >>> dense = along_great_circle(FeatureCollection.from_features([route], crs=4326))
            >>> path = dense.geometry.iloc[0]
            >>> len(path.coords), round(max(lat for _lon, lat in path.coords), 2)
            (91, 64.55)

            ```
        - Two lines stored in a projected CRS, of which one crosses the meridian. That one is cut, and both
          come back in longitude and latitude, because a collection has one CRS:
            ```python
            >>> from pyramids.feature import FeatureCollection
            >>> from digitalearth.base.geodesic import along_great_circle
            >>> ends = {
            ...     "ams-lax": [[4.76, 52.31], [-118.41, 33.94]],
            ...     "hnd-sfo": [[139.78, 35.55], [-122.38, 37.62]],
            ... }
            >>> routes = [
            ...     {
            ...         "type": "Feature",
            ...         "geometry": {"type": "LineString", "coordinates": line},
            ...         "properties": {"route": name},
            ...     }
            ...     for name, line in ends.items()
            ... ]
            >>> stored = FeatureCollection.from_features(routes, crs=4326).to_crs(3857)
            >>> dense = along_great_circle(stored)
            >>> stored.epsg, dense.epsg
            (3857, 4326)
            >>> [(name, line.geom_type) for name, line in zip(dense["route"], dense.geometry)]
            [('ams-lax', 'LineString'), ('hnd-sfo', 'MultiLineString')]

            ```
        - A projected line that stays on one side of the meridian keeps its own CRS:
            ```python
            >>> from pyramids.feature import FeatureCollection
            >>> from digitalearth.base.geodesic import along_great_circle
            >>> route = {
            ...     "type": "Feature",
            ...     "geometry": {
            ...         "type": "LineString",
            ...         "coordinates": [[4.76, 52.31], [-118.41, 33.94]],
            ...     },
            ...     "properties": {"route": "ams-lax"},
            ... }
            >>> stored = FeatureCollection.from_features([route], crs=4326).to_crs(3857)
            >>> dense = along_great_circle(stored)
            >>> dense.epsg, len(dense.geometry.iloc[0].coords)
            (3857, 91)

            ```
        - A row without a geometry is dropped, and the rows that have one keep their columns:
            ```python
            >>> from pyramids.feature import FeatureCollection
            >>> from digitalearth.base.geodesic import along_great_circle
            >>> route = {
            ...     "type": "Feature",
            ...     "geometry": {
            ...         "type": "LineString",
            ...         "coordinates": [[4.76, 52.31], [-118.41, 33.94]],
            ...     },
            ...     "properties": {"route": "ams-lax"},
            ... }
            >>> unknown = {"type": "Feature", "geometry": None, "properties": {"route": "unknown"}}
            >>> dense = along_great_circle(FeatureCollection.from_features([route, unknown], crs=4326))
            >>> list(dense["route"])
            ['ams-lax']

            ```
        - A geometry that is not a line is refused by pyramids, in its own words:
            ```python
            >>> from pyramids.feature import FeatureCollection
            >>> from digitalearth.base.geodesic import along_great_circle
            >>> place = {
            ...     "type": "Feature",
            ...     "geometry": {"type": "Point", "coordinates": [4.76, 52.31]},
            ...     "properties": {},
            ... }
            >>> along_great_circle(FeatureCollection.from_features([place], crs=4326))  # doctest: +ELLIPSIS
            Traceback (most recent call last):
                ...
            pyramids...InvalidGeometryError: geodesic_segmentize accepts only line geometries ...

            ```

    See Also:
        pyramids.feature.FeatureCollection.geodesic_segmentize: The densification this delegates to, which
            leaves the cut at the 180th meridian to its caller.
    """
    from pyramids.feature import FeatureCollection

    fc = (
        features
        if isinstance(features, FeatureCollection)
        else FeatureCollection(features)
    )
    # `geodesic_segmentize` refuses a null or empty geometry; drop those rows so the rest still densify. Each
    # geometry is asked itself, because asking the column makes geopandas warn about its own `notna()`.
    present = np.array(
        [geom is not None and not geom.is_empty for geom in fc.geometry], dtype=bool
    )
    dense = FeatureCollection(fc[present]).geodesic_segmentize(_GREAT_CIRCLE_STEP_M)
    # The meridian is looked for in degrees: a step in metres says nothing about it, and a projected path that
    # crosses it jumps from one edge of its map to the other all the same.
    lonlat = dense if dense.crs.is_geographic else dense.to_crs(4326)
    lines = list(lonlat.geometry)
    cut = [
        _split_at_antimeridian(geom, lonlat.crs, FeatureCollection) for geom in lines
    ]
    if all(after is before for after, before in zip(cut, lines)):
        return dense
    lonlat[lonlat.geometry.name] = cut
    return lonlat


def _split_at_antimeridian(geom: Any, crs: Any, fc_type: Any) -> Any:
    """Cut one densified line where its longitudes jump the 180th meridian, else return it unchanged.

    Args:
        geom: A densified `LineString` or `MultiLineString` in geographic degrees.
        crs: The collection's CRS, attached to any rebuilt geometry.
        fc_type: The `FeatureCollection` class, used to build the split geometry through pyramids, so this
            module imports no geometry library of its own.

    Returns:
        `geom` when it never crosses the meridian, or a `MultiLineString` of the parts it was cut into.

    Examples:
        - A line whose two ends lie either side of the meridian comes back in two parts that meet on it:
            ```python
            >>> from pyramids.feature import FeatureCollection
            >>> from digitalearth.base.geodesic import _split_at_antimeridian
            >>> line = {
            ...     "type": "Feature",
            ...     "geometry": {"type": "LineString", "coordinates": [[179.0, 10.0], [-179.0, 12.0]]},
            ...     "properties": {},
            ... }
            >>> fc = FeatureCollection.from_features([line], crs=4326)
            >>> parts = _split_at_antimeridian(fc.geometry.iloc[0], fc.crs, FeatureCollection)
            >>> [list(part.coords) for part in parts.geoms]
            [[(179.0, 10.0), (180.0, 11.0)], [(-180.0, 11.0), (-179.0, 12.0)]]

            ```
        - A line that stays on one side of the meridian is handed back as it was:
            ```python
            >>> from pyramids.feature import FeatureCollection
            >>> from digitalearth.base.geodesic import _split_at_antimeridian
            >>> line = {
            ...     "type": "Feature",
            ...     "geometry": {"type": "LineString", "coordinates": [[4.0, 52.0], [5.0, 53.0]]},
            ...     "properties": {},
            ... }
            >>> fc = FeatureCollection.from_features([line], crs=4326)
            >>> whole = _split_at_antimeridian(fc.geometry.iloc[0], fc.crs, FeatureCollection)
            >>> whole.geom_type, list(whole.coords)
            ('LineString', [(4.0, 52.0), (5.0, 53.0)])

            ```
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
    """Return the coordinate sequence of each line in `geom` (one for a `LineString`, many for a multi).

    Args:
        geom: A `LineString` or a `MultiLineString`.

    Returns:
        One list of `(x, y)` vertices per line, in the order the geometry holds them: a single list for a
        `LineString`, one per part for a `MultiLineString`.

    Examples:
        - A line in two parts gives one list per part:
            ```python
            >>> from pyramids.feature import FeatureCollection
            >>> from digitalearth.base.geodesic import _line_coordinates
            >>> lines = {
            ...     "type": "Feature",
            ...     "geometry": {
            ...         "type": "MultiLineString",
            ...         "coordinates": [[[0.0, 0.0], [1.0, 1.0]], [[2.0, 2.0], [3.0, 3.0]]],
            ...     },
            ...     "properties": {},
            ... }
            >>> geom = FeatureCollection.from_features([lines], crs=4326).geometry.iloc[0]
            >>> _line_coordinates(geom)
            [[(0.0, 0.0), (1.0, 1.0)], [(2.0, 2.0), (3.0, 3.0)]]

            ```
        - A single line gives a list of one, so a caller loops over either the same way:
            ```python
            >>> from pyramids.feature import FeatureCollection
            >>> from digitalearth.base.geodesic import _line_coordinates
            >>> line = {
            ...     "type": "Feature",
            ...     "geometry": {"type": "LineString", "coordinates": [[4.0, 52.0], [5.0, 53.0]]},
            ...     "properties": {},
            ... }
            >>> geom = FeatureCollection.from_features([line], crs=4326).geometry.iloc[0]
            >>> _line_coordinates(geom)
            [[(4.0, 52.0), (5.0, 53.0)]]

            ```
    """
    if geom.geom_type == "MultiLineString":
        return [list(part.coords) for part in geom.geoms]
    return [list(geom.coords)]


def _cut_longitude_jumps(coordinates: list[Any]) -> list[list[Any]]:
    """Split one coordinate sequence into runs, breaking where two neighbours jump the 180th meridian.

    Each break carries the meridian point (`+-180` at the latitude the segment crosses it) into both runs,
    so the two parts meet at the meridian and neither is left a lone, undrawable vertex -- the case when the
    crossing falls on the first or last segment (a one-point line is refused when the geometry is built).

    Args:
        coordinates: The `(lon, lat)` vertices of one densified line, in degrees. Two neighbours are a jump
            when their longitudes are more than 180 degrees apart; a step of exactly 180 is not one.

    Returns:
        One or more coordinate runs; a single run when the line never crosses the meridian.

    Examples:
        - A line that stays on one side of the meridian is one run:
            ```python
            >>> from digitalearth.base.geodesic import _cut_longitude_jumps
            >>> _cut_longitude_jumps([(170.0, 0.0), (175.0, 1.0), (179.0, 2.0)])
            [[(170.0, 0.0), (175.0, 1.0), (179.0, 2.0)]]

            ```
        - A step across the meridian ends one run at `180` and starts the next at `-180`, both at the
          latitude the step crosses it:
            ```python
            >>> from digitalearth.base.geodesic import _cut_longitude_jumps
            >>> _cut_longitude_jumps([(179.0, 10.0), (-179.0, 12.0)])
            [[(179.0, 10.0), (180.0, 11.0)], [(-180.0, 11.0), (-179.0, 12.0)]]

            ```
        - A line that crosses and comes back is cut twice, and the run in the middle starts and ends on the
          meridian:
            ```python
            >>> from digitalearth.base.geodesic import _cut_longitude_jumps
            >>> runs = _cut_longitude_jumps([(179.0, 0.0), (-179.0, 2.0), (179.0, 4.0)])
            >>> len(runs), runs[1]
            (3, [(-180.0, 1.0), (-179.0, 2.0), (-180.0, 3.0)])

            ```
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

    Examples:
        - Eastbound from longitude `179` to `-179` the meridian is halfway along, so the crossing is halfway
          between the two latitudes:
            ```python
            >>> from digitalearth.base.geodesic import _meridian_latitude
            >>> _meridian_latitude((179.0, 10.0), (-179.0, 12.0), 180.0)
            11.0

            ```
        - Westbound, a segment that starts half a degree short of the meridian and ends a degree and a half
          past it crosses a quarter of the way along:
            ```python
            >>> from digitalearth.base.geodesic import _meridian_latitude
            >>> _meridian_latitude((-179.5, 4.0), (178.5, 0.0), -180.0)
            3.0

            ```
    """
    unwrapped = current[0] + 360.0 if previous[0] > current[0] else current[0] - 360.0
    fraction = (exit_lon - previous[0]) / (unwrapped - previous[0])
    return float(previous[1] + fraction * (current[1] - previous[1]))
