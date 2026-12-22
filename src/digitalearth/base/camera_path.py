"""CameraPath — a flight through a sequence of viewpoints.

A camera is taken apart into the point it looks at, how far away it is, and three angles: the compass direction it
stands in, its height above the horizon and its roll. Each is carried from one viewpoint to the next on its own, so
the horizon stays level and the camera swings round a mountain instead of cutting through it.
"""

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace

import numpy as np

from digitalearth.base.spec import Camera

__all__ = ["CameraPath", "orientation", "oriented"]

#: Up to this height above or below the horizon, in degrees, "up" on the screen can simply be the vertical.
_STEEP = 89.9


def orientation(camera: Camera) -> tuple[float, float, float]:
    """Return where a camera stands as seen from the point it looks at, in degrees.

    Args:
        camera: The camera.

    Returns:
        Its azimuth, clockwise from north; its elevation above the horizontal; and its roll, clockwise.

    Examples:
        - Looking straight down with east at the top of the picture is standing to the west, at the zenith:
            ```python
            >>> from digitalearth.base.camera_path import orientation
            >>> from digitalearth.base.spec import Camera
            >>> [round(v, 6) for v in orientation(Camera(position=(0, 0, 5), view_up=(1, 0, 0)))]
            [270.0, 90.0, 0.0]

            ```
    """
    away = np.subtract(camera.position, camera.focal_point)
    away = away / np.linalg.norm(away)
    level = math.hypot(away[0], away[1])
    elevation = math.degrees(math.atan2(away[2], level))
    # From straight above or below, the top of the picture is all that says which way the camera faces.
    facing = (
        away[:2] if level > 1e-9 else -np.sign(away[2]) * np.array(camera.view_up[:2])
    )
    azimuth = math.degrees(math.atan2(facing[0], facing[1])) % 360.0
    up, right = _screen(azimuth, elevation)
    roll = math.degrees(
        math.atan2(np.dot(camera.view_up, right), np.dot(camera.view_up, up))
    )
    return azimuth, elevation, roll


def _screen(azimuth: float, elevation: float) -> tuple[np.ndarray, np.ndarray]:
    """Return the directions up and right on the screen of a level camera.

    Args:
        azimuth: Where it stands, clockwise from north, in degrees.
        elevation: How high it stands, in degrees.
    """
    turn, lift = math.radians(azimuth), math.radians(elevation)
    up = np.array(
        [
            -math.sin(lift) * math.sin(turn),
            -math.sin(lift) * math.cos(turn),
            math.cos(lift),
        ]
    )
    return up, np.array([-math.cos(turn), math.sin(turn), 0.0])


def _three(values: Iterable[float]) -> tuple[float, float, float]:
    """Return three numbers as the plain floats a camera holds.

    Args:
        values: The numbers.
    """
    x, y, z = (float(v) for v in values)
    return x, y, z


def oriented(
    camera: Camera,
    focal_point: Sequence[float],
    distance: float,
    azimuth: float,
    elevation: float,
    roll: float = 0.0,
) -> Camera:
    """Return a camera moved to look at a point from a direction, keeping its lens.

    Args:
        camera: The camera to move, whose projection is kept.
        focal_point: What to look at.
        distance: How far away to stand.
        azimuth: Where to stand, clockwise from north, in degrees.
        elevation: How high above the horizontal, in degrees.
        roll: How far to tilt the head, clockwise, in degrees.

    Returns:
        The moved camera.

    Examples:
        - Ten units south of the origin, on the ground:
            ```python
            >>> from digitalearth.base.camera_path import oriented
            >>> from digitalearth.base.spec import Camera
            >>> moved = oriented(Camera(position=(1, 1, 1)), (0, 0, 0), 10, azimuth=180, elevation=0)
            >>> [round(v, 6) + 0.0 for v in moved.position], [round(v, 6) + 0.0 for v in moved.view_up]
            ([0.0, -10.0, 0.0], [0.0, 0.0, 1.0])

            ```
    """
    turn, lift, tilt = (math.radians(v) for v in (azimuth, elevation, roll))
    away = np.array(
        [
            math.cos(lift) * math.sin(turn),
            math.cos(lift) * math.cos(turn),
            math.sin(lift),
        ]
    )
    up, right = _screen(azimuth, elevation)
    view_up = math.cos(tilt) * up + math.sin(tilt) * right
    if abs(tilt) < 1e-9 and abs(elevation) < _STEEP:
        # Level cameras hold the vertical itself, which is what a view is turned about when it is dragged.
        view_up = np.array([0.0, 0.0, 1.0])
    return replace(
        camera,
        position=_three(np.asarray(focal_point) + distance * away),
        focal_point=_three(focal_point),
        view_up=_three(view_up),
    )


@dataclass(frozen=True)
class CameraPath:
    """A flight through viewpoints, each reached at its own time.

    Attributes:
        cameras: The viewpoints, in order.
        times: When each is reached, in seconds from the start. The first is 0.

    Examples:
        - Half way through a quarter turn the camera is half way round, at the same distance:
            ```python
            >>> from digitalearth.base.camera_path import CameraPath
            >>> from digitalearth.base.spec import Camera
            >>> south, east = (
            ...     Camera.look_at((0, 0, 0), azimuth=a, elevation=0, distance=10) for a in (180, 90)
            ... )
            >>> path = CameraPath.through([south, east], [2.0])
            >>> middle = path.at(1.0)
            >>> round(middle.azimuth), round(middle.distance, 6), path.duration
            (135, 10.0, 2.0)

            ```
    """

    cameras: tuple[Camera, ...]
    times: tuple[float, ...]

    @classmethod
    def through(
        cls, cameras: Sequence[Camera], legs: Sequence[float], *, loop: bool = False
    ) -> "CameraPath":
        """Build a path from its viewpoints and how long it takes to reach each from the one before.

        Args:
            cameras: The viewpoints, at least two.
            legs: The seconds each leg takes, one fewer than there are viewpoints; with `loop`, one more leg leads
                from the last back to the first.
            loop: Whether to end where it began.

        Returns:
            The path.

        Raises:
            ValueError: for fewer than two viewpoints, the wrong number of legs, or a leg that takes no time.
        """
        stops = [*cameras, cameras[0]] if loop and cameras else list(cameras)
        if len(cameras) < 2 or len(legs) != len(stops) - 1:
            raise ValueError(
                f"a camera path needs at least 2 viewpoints and one leg between each, got {len(cameras)} viewpoints "
                f"and {len(legs)} legs"
            )
        if not all(math.isfinite(leg) and leg > 0 for leg in legs):
            raise ValueError(f"each leg of a camera path takes some time, got {legs}")
        return cls(tuple(stops), (0.0, *(float(t) for t in np.cumsum(legs))))

    @property
    def duration(self) -> float:
        """How long the flight takes, in seconds."""
        return self.times[-1]

    def at(self, seconds: float) -> Camera:
        """Return the camera at one moment, slowing down towards each viewpoint and away from it.

        Args:
            seconds: Time since the start. Before the start and after the end it is the first or last viewpoint.
        """
        leg = min(
            max(int(np.searchsorted(self.times, seconds, side="right")) - 1, 0),
            len(self.cameras) - 2,
        )
        start, end = self.times[leg], self.times[leg + 1]
        share = min(max((seconds - start) / (end - start), 0.0), 1.0)
        eased = share * share * (3.0 - 2.0 * share)
        here, there = self.cameras[leg], self.cameras[leg + 1]
        if eased in (0.0, 1.0):
            return there if eased else here

        def between(a: float, b: float) -> float:
            return a + (b - a) * eased

        def turned(a: float, b: float) -> float:
            return a + ((b - a + 180.0) % 360.0 - 180.0) * eased

        (az0, el0, roll0), (az1, el1, roll1) = orientation(here), orientation(there)
        moved = oriented(
            here,
            [
                between(a, b)
                for a, b in zip(here.focal_point, there.focal_point, strict=True)
            ],
            # Zooming from far to near covers the same factor each second, which looks steady.
            math.exp(between(math.log(here.distance), math.log(there.distance))),
            turned(az0, az1),
            between(el0, el1),
            turned(roll0, roll1),
        )
        return replace(moved, view_angle=between(here.view_angle, there.view_angle))
