"""MapPath — a line on the map, measured by how much of it has been travelled."""

from typing import Any

import numpy as np

__all__ = ["MapPath"]


class MapPath:
    """A line on the map, measured by the share of its length travelled.

    Args:
        coordinates: The path's `(N, 2)` corners.

    Examples:
        - Half way along an L is its corner:
            ```python
            >>> from digitalearth.base.map_path import MapPath
            >>> path = MapPath([(0, 0), (4, 0), (4, 4)])
            >>> path.at([0.25, 0.5]).tolist()
            [[2.0, 0.0], [4.0, 0.0]]

            ```
    """

    def __init__(self, coordinates: Any) -> None:
        """Measure the path."""
        self.corners = np.asarray(coordinates, dtype="float64")[:, :2]
        steps = np.hypot(*np.diff(self.corners, axis=0).T)
        length = np.concatenate([[0.0], np.cumsum(steps)])
        #: The share of the length at which each corner lies.
        self.fractions = length / (length[-1] or 1.0)

    def at(self, fractions: Any) -> np.ndarray:
        """Return the `(M, 2)` positions at some shares of the length.

        Args:
            fractions: The shares, from 0 to 1.
        """
        return np.column_stack(
            [np.interp(fractions, self.fractions, axis) for axis in self.corners.T]
        )

    def across(self, fraction: float) -> tuple[np.ndarray, np.ndarray]:
        """Return the vertical plane standing across the path at one place, as its normal and a point on it.

        Args:
            fraction: The share of the length travelled.
        """
        near = self.at([max(fraction - 1e-6, 0.0), min(fraction + 1e-6, 1.0)])
        heading = near[1] - near[0]
        normal = np.append(heading / (np.hypot(*heading) or 1.0), 0.0)
        return normal, np.append(self.at([fraction])[0], 0.0)
