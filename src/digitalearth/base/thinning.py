"""Choose which labels to draw where not all of them fit: the most important one in each part of the view."""

from typing import Any

import numpy as np

__all__ = ["thin_labels"]


def thin_labels(
    x: Any,
    y: Any,
    priority: Any,
    *,
    view: tuple[tuple[float, float], tuple[float, float]],
    cells: tuple[int, int],
) -> np.ndarray:
    """Keep one point per cell of a grid laid over the view, the one with the highest priority.

    Args:
        x: The points' x coordinates.
        y: Their y coordinates.
        priority: How important each is; larger is kept first. A missing one comes last.
        view: `((x0, x1), (y0, y1))`, what is in sight.
        cells: How many labels fit beside each other and above each other.

    Returns:
        The positions of the points to keep, the most important first. Points out of sight are not among them.

    Examples:
        - Two towns share a cell, and the larger one is kept:
            ```python
            >>> from digitalearth.base.thinning import thin_labels
            >>> view = ((0.0, 10.0), (0.0, 10.0))
            >>> thin_labels([1, 2, 9], [1, 2, 9], [500, 9000, 10], view=view, cells=(2, 2)).tolist()
            [1, 2]

            ```
    """
    x, y = np.asarray(x, dtype="float64"), np.asarray(y, dtype="float64")
    weight = np.asarray(priority, dtype="float64")
    weight = np.where(np.isnan(weight), -np.inf, weight)
    (x0, x1), (y0, y1) = (sorted(ends) for ends in view)
    seen = np.flatnonzero((x >= x0) & (x <= x1) & (y >= y0) & (y <= y1))
    order = seen[np.argsort(-weight[seen], kind="stable")]
    across, up = max(int(cells[0]), 1), max(int(cells[1]), 1)
    column = np.minimum((x[order] - x0) / max(x1 - x0, 1e-300) * across, across - 1)
    row = np.minimum((y[order] - y0) / max(y1 - y0, 1e-300) * up, up - 1)
    # The first of each cell is the most important, because the points come in that order.
    _, first = np.unique(column.astype(int) * up + row.astype(int), return_index=True)
    return np.asarray(order[np.sort(first)])
