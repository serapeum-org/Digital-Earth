"""OpacityCurve — how see-through each value of a volume is."""

import math
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

__all__ = ["OpacityCurve"]


@dataclass(frozen=True)
class OpacityCurve:
    """Opacities at some values of a field, with straight lines between them.

    Attributes:
        points: `(value, opacity)` pairs in rising order of value, each opacity from 0 (invisible) to 1 (solid).
            Below the first value and above the last the end opacities hold.

    Raises:
        ValueError: for no points, values out of order, or an opacity outside 0 to 1.

    Examples:
        - Hide everything below 5 and fade in up to 10:
            ```python
            >>> from digitalearth.base.opacity import OpacityCurve
            >>> cloud = OpacityCurve([(5, 0), (10, 0.8)])
            >>> [round(float(v), 2) for v in cloud.at([0, 5, 7.5, 10, 20])]
            [0.0, 0.0, 0.4, 0.8, 0.8]

            ```
    """

    points: tuple[tuple[float, float], ...]

    def __post_init__(self) -> None:
        """Hold the points as plain numbers, and refuse ones that describe no curve."""
        points = tuple((float(v), float(o)) for v, o in self.points)
        object.__setattr__(self, "points", points)
        values = [value for value, _ in points]
        if not points or not all(map(math.isfinite, values)):
            raise ValueError(f"an opacity curve needs finite values, got {points}")
        if values != sorted(set(values)):
            raise ValueError(f"an opacity curve's values must rise, got {values}")
        if not all(0.0 <= opacity <= 1.0 for _, opacity in points):
            raise ValueError(f"an opacity is from 0 to 1, got {points}")

    def at(self, values: Iterable[float]) -> np.ndarray:
        """Return the opacity of some values.

        Args:
            values: The values.
        """
        known, opacities = zip(*self.points, strict=True)
        return np.asarray(
            np.interp(np.asarray(list(values), dtype="float64"), known, opacities)
        )
