"""Cutting a line into strokes and gaps, for a renderer that has no dashed lines of its own."""

from collections.abc import Sequence

import numpy as np

__all__ = ["dashed"]


def dashed(path: np.ndarray, pattern: Sequence[float] | np.ndarray) -> list[np.ndarray]:
    """Return the strokes of a line drawn dashed.

    The pattern runs on through the line's corners, and a stroke that goes round one keeps it.

    Args:
        path: The line's `(N, 2)` or `(N, 3)` vertices.
        pattern: The lengths of the strokes and gaps in turn, starting with a stroke, in the units of the path.

    Returns:
        The vertices of each stroke.

    Examples:
        - Strokes of 2 and gaps of 1 along a line of 6:
            ```python
            >>> import numpy as np
            >>> from digitalearth.base.dashes import dashed
            >>> [stroke[:, 0].tolist() for stroke in dashed(np.array([[0.0, 0], [6, 0]]), (2, 1))]
            [[0.0, 2.0], [3.0, 5.0]]

            ```
        - A stroke goes round the corner it meets:
            ```python
            >>> import numpy as np
            >>> from digitalearth.base.dashes import dashed
            >>> dashed(np.array([[0.0, 0], [2, 0], [2, 2]]), (3, 1))[0].tolist()
            [[0.0, 0.0], [2.0, 0.0], [2.0, 1.0]]

            ```
    """
    points = np.asarray(path, dtype="float64")
    walked = np.concatenate(
        [[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    )
    length = float(walked[-1])
    lengths = np.asarray(pattern, dtype="float64")
    if len(lengths) % 2:
        lengths = np.tile(lengths, 2)
    repeats = int(np.ceil(length / lengths.sum()))
    ends = np.cumsum(np.tile(lengths, max(repeats, 1)))
    starts = np.concatenate([[0.0], ends[:-1]])
    begins, finishes = starts[::2], np.minimum(ends[::2], length)
    drawn = finishes > begins
    begins, finishes = begins[drawn], finishes[drawn]
    # The ends of every stroke and the corners it goes round, in order, found for all of them at once.
    first = np.searchsorted(walked, begins, side="right")
    last = np.maximum(np.searchsorted(walked, finishes, side="left"), first)
    counts = last - first + 2
    at = np.empty(counts.sum())
    stops = np.cumsum(counts)
    corners = np.ones(len(at), dtype=bool)
    corners[stops - counts] = corners[stops - 1] = False
    at[stops - counts], at[stops - 1] = begins, finishes
    skipped = np.repeat(first - (stops - counts) - 1, counts)
    at[corners] = walked[(np.arange(len(at)) + skipped)[corners]]
    placed = np.column_stack([np.interp(at, walked, axis) for axis in points.T])
    return np.split(placed, stops[:-1]) if len(stops) else []
