"""Putting two arrays of the same shape into one, so that they can be compared in a single picture."""

import numpy as np

__all__ = ["COMPARISONS", "compared"]

#: The ways two arrays can be put together.
COMPARISONS = ("checkerboard", "blend", "difference")


def compared(
    first: np.ndarray,
    second: np.ndarray,
    mode: str = "checkerboard",
    *,
    share: float = 0.5,
    tiles: int = 4,
) -> np.ndarray:
    """Return two arrays as one.

    Args:
        first: The first array, of any number of axes.
        second: The second, of the same shape.
        mode: `"checkerboard"` shows them in turns, tile by tile; `"blend"` mixes them; `"difference"` is the second
            less the first.
        share: How much of a blend is the second, from 0 to 1.
        tiles: How many tiles a checkerboard has along each axis, at most one for each value there.

    Returns:
        The array. A value that is missing in either is missing in a blend and in a difference.

    Raises:
        ValueError: for another mode, arrays of different shapes, a `share` outside 0 to 1, or fewer than 1 tile.

    Examples:
        - Two rows in turns, and what lies between them:
            ```python
            >>> import numpy as np
            >>> from digitalearth.base.compare import compared
            >>> low, high = np.zeros(4), np.ones(4)
            >>> compared(low, high, tiles=2).tolist()
            [0.0, 0.0, 1.0, 1.0]
            >>> compared(low, high, "blend", share=0.25).tolist()
            [0.25, 0.25, 0.25, 0.25]

            ```
    """
    if mode not in COMPARISONS:
        raise ValueError(f"mode= is one of {COMPARISONS}, got {mode!r}")
    if first.shape != second.shape:
        raise ValueError(
            f"only arrays of the same shape can be compared, got {first.shape} and {second.shape}"
        )
    if not 0 <= share <= 1:
        raise ValueError(f"share= is from 0 to 1, got {share!r}")
    if tiles < 1:
        raise ValueError(f"tiles= is at least 1, got {tiles!r}")
    if mode == "blend":
        return np.asarray(first * (1 - share) + second * share)
    if mode == "difference":
        return np.asarray(second - first)
    turn = np.zeros(first.shape, dtype=int)
    for axis, count in enumerate(first.shape):
        # More tiles than cells would pass over cells, and could land on one array's turn every time.
        tile = np.arange(count) * min(tiles, count) // count
        turn += tile.reshape([-1 if i == axis else 1 for i in range(first.ndim)])
    return np.where(turn % 2, second, first)
