"""Profile — the values of a surface along a line, against the distance walked."""

from dataclasses import dataclass

import numpy as np

__all__ = ["Profile"]


@dataclass(frozen=True, eq=False)
class Profile:
    """The values met along a line.

    Attributes:
        distance: How far along the line each value is, in metres of ground.
        values: The values, NaN where there are none.
        points: Where each was read, as `(N, 2)` coordinates in the CRS of what was read.
        name: What was read, for a title.

    Examples:
        - Up 30 m, down 10 and up 5 again:
            ```python
            >>> import numpy as np
            >>> from digitalearth.base.profile import Profile
            >>> walk = Profile(np.arange(4) * 50.0, np.array([0.0, 30, 20, 25]), np.zeros((4, 2)), "hill")
            >>> walk.length, walk.climb, walk.descent
            (150.0, 35.0, 10.0)

            ```
    """

    distance: np.ndarray
    values: np.ndarray
    points: np.ndarray
    name: str = ""

    @property
    def length(self) -> float:
        """How long the line is, in metres."""
        return float(self.distance[-1])

    @property
    def climb(self) -> float:
        """Every step up, added together."""
        return float(np.nansum(np.clip(np.diff(self.values), 0, None)))

    @property
    def descent(self) -> float:
        """Every step down, added together."""
        return float(np.nansum(np.clip(-np.diff(self.values), 0, None)))
