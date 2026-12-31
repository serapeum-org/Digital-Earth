"""Step motion — the speed and heading of each step of a track, from its positions and times.

A position file often holds only an id, a time and a place, so a reader who wants to colour a track by its speed
or point its arrow along its heading has to work both out. The ground distance and the forward bearing between
two points are pyramids' job, not a renderer's: `FeatureCollection.geodesic_distance` measures the distance along
the ellipsoid and `FeatureCollection.geodesic_azimuth` the initial compass bearing of the same geodesic. This
module is the thin arithmetic that joins them into a velocity — distance over time for the speed, the bearing for
the heading — so every backend can measure a track the same way.

It lives in `base/` because it reaches no renderer: it takes two point collections and a time step and hands back
two plain arrays. The caller (a backend's tracks builder) builds the collections and decides what to do with the
numbers; the geodesy is pyramids', untouched.
"""

from typing import Any

import numpy as np

__all__ = ["SPEED_UNITS", "step_motion"]

#: Each speed unit, mapped to the length unit `geodesic_distance` measures in and the number of seconds in that
#: unit's time: `"km/h"` is kilometres over hours, so `km` and 3600 s; `"m/s"` is metres over seconds, so `m` and
#: 1 s. A speed is `distance * seconds_per_time / seconds`.
SPEED_UNITS: dict[str, tuple[str, float]] = {
    "m/s": ("m", 1.0),
    "km/h": ("km", 3600.0),
    "mph": ("mi", 3600.0),
    "kn": ("nmi", 3600.0),
}


def step_motion(
    start: Any, end: Any, seconds: Any, *, unit: str
) -> tuple[np.ndarray, np.ndarray]:
    """Speed and heading of each step, from pyramids' `geodesic_distance` and `geodesic_azimuth`.

    A step runs from a position in `start` to the position in the same row of `end`. Its speed is the ground
    distance between the two, over the time the step took; its heading is the forward bearing of the geodesic,
    in degrees clockwise from north.

    Args:
        start: The positions each step starts at, as a point `FeatureCollection` (anything exposing pyramids'
            `geodesic_distance`/`geodesic_azimuth`). It must carry a CRS with a geographic counterpart; a
            projected collection is measured on its own datum's ellipsoid.
        end: The positions each step ends at, one per row of `start`, in the same CRS.
        seconds: How long each step took, in seconds, one per row. A value of zero or less — two positions at
            the same time — yields `nan`, not an infinite speed.
        unit: The speed unit: one of `SPEED_UNITS` (`"m/s"`, `"km/h"`, `"mph"` or `"kn"`).

    Returns:
        A pair of `float64` arrays, `(speed, heading)`, one value per step. `speed` is `nan` where the time step
        is not positive; `heading` is `nan` for a step between two coincident points (a stop), which
        `geodesic_azimuth` reports rather than a misleading bearing.

    Raises:
        ValueError: when `unit` is not one of `SPEED_UNITS`.

    Examples:
        - The first two sides of a one-degree square, an hour apart — east then north:
            ```python
            >>> import geopandas as gpd
            >>> from pyramids.feature import FeatureCollection
            >>> from digitalearth.base.motion import step_motion
            >>> start = FeatureCollection(
            ...     gpd.GeoDataFrame(geometry=gpd.points_from_xy([0.0, 1.0], [0.0, 0.0]), crs=4326)
            ... )
            >>> end = FeatureCollection(
            ...     gpd.GeoDataFrame(geometry=gpd.points_from_xy([1.0, 1.0], [0.0, 1.0]), crs=4326)
            ... )
            >>> speed, heading = step_motion(start, end, [3600.0, 3600.0], unit="km/h")
            >>> [round(float(v), 1) for v in speed]
            [111.3, 110.6]
            >>> [round(float(v), 1) for v in heading]
            [90.0, 0.0]

            ```
    """
    try:
        distance_unit, seconds_per_time = SPEED_UNITS[unit]
    except KeyError:
        raise ValueError(
            f"step_motion(): unknown speed unit {unit!r}; expected one of {sorted(SPEED_UNITS)}"
        ) from None
    distance = np.asarray(
        start.geodesic_distance(end, unit=distance_unit), dtype="float64"
    )
    heading = np.asarray(start.geodesic_azimuth(end), dtype="float64")
    seconds = np.asarray(seconds, dtype="float64")
    with np.errstate(divide="ignore", invalid="ignore"):
        speed = np.where(seconds > 0.0, distance * seconds_per_time / seconds, np.nan)
    return speed, heading
