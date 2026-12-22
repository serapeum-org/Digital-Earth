"""Measurement — how far apart two places are, over the ground and through the air."""

import math
from dataclasses import dataclass

__all__ = ["Measurement"]


@dataclass(frozen=True)
class Measurement:
    """The distance between two places, in metres of ground.

    Attributes:
        start: The first place, as `(x, y, height)` in the CRS it was measured in.
        end: The second.
        distance: Along the ground as a map shows it, without the climb, in metres.
        rise: How much higher the second place is, in metres.
        bearing: The compass direction to set out in, in degrees.

    Examples:
        - A 300 m walk that climbs 400 m:
            ```python
            >>> from digitalearth.base.measure import Measurement
            >>> climb = Measurement((0, 0, 0), (0, 300, 400), distance=300.0, rise=400.0, bearing=0.0)
            >>> climb.slope_distance, round(climb.slope, 1)
            (500.0, 53.1)
            >>> print(climb)
            300 m, 400 m up, 500 m direct, bearing 0°

            ```
    """

    start: tuple[float, float, float]
    end: tuple[float, float, float]
    distance: float
    rise: float
    bearing: float

    @property
    def slope_distance(self) -> float:
        """The straight line between the places, climb included, in metres."""
        return math.hypot(self.distance, self.rise)

    @property
    def slope(self) -> float:
        """How steep that line is, in degrees above the horizontal."""
        return math.degrees(math.atan2(self.rise, self.distance))

    def __str__(self) -> str:
        """Say it in words, in metres or kilometres."""
        said = [_length(self.distance)]
        if round(self.rise, 1):
            way = "up" if self.rise > 0 else "down"
            said += [
                f"{_length(abs(self.rise))} {way}",
                f"{_length(self.slope_distance)} direct",
            ]
        return ", ".join([*said, f"bearing {round(self.bearing) % 360}°"])


def _length(metres: float) -> str:
    """Return a length in the unit a map would use for it.

    Args:
        metres: The length.
    """
    if metres >= 1e6:
        return f"{metres / 1000:,.0f} km"
    near = float(f"{metres:.3g}")
    return f"{metres / 1000:.4g} km" if near >= 1000 else f"{near:g} m"
