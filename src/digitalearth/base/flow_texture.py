"""Flow texture — a grey streaky image whose grain runs along a flow, by line integral convolution.

Every pixel is the average of some random noise along the streamline through it. Pixels on one streamline share most of
that noise and come out alike, and neighbours across the flow do not, so the direction shows everywhere at once, with
no arrows to place.
"""

import numpy as np

__all__ = ["flow_texture"]


def flow_texture(
    u: np.ndarray, v: np.ndarray, *, detail: int = 1, length: int = 24, seed: int = 0
) -> np.ndarray:
    """Return the texture of a flow.

    Args:
        u: The `(rows, columns)` part of the flow to the right. NaN where there is none.
        v: The part upwards, towards row 0.
        detail: How many pixels to make of each cell, each way.
        length: How many pixels a streak reaches each way.
        seed: What the noise starts from. The same seed gives the same texture.

    Returns:
        A `(rows * detail, columns * detail)` image from 0 to 1 with a mean of about a half, NaN where the flow is.

    Raises:
        ValueError: when the parts differ in shape or are not 2-D.

    Examples:
        - In a flow to the right, a pixel is much like the next one along and not like the one below:
            ```python
            >>> import numpy as np
            >>> from digitalearth.base.flow_texture import flow_texture
            >>> image = flow_texture(np.ones((40, 40)), np.zeros((40, 40)))
            >>> along, across = np.abs(np.diff(image, axis=1)).mean(), np.abs(np.diff(image, axis=0)).mean()
            >>> bool(along * 3 < across)
            True

            ```
    """
    u, v = np.asarray(u, dtype="float64"), np.asarray(v, dtype="float64")
    if u.ndim != 2 or u.shape != v.shape:
        raise ValueError(
            f"a flow has two 2-D parts of one shape, got {u.shape} and {v.shape}"
        )
    speed = np.hypot(u, v)
    missing = ~np.isfinite(speed)
    with np.errstate(invalid="ignore", divide="ignore"):
        across = np.where(missing | (speed == 0), 0.0, u / speed)
        down = np.where(missing | (speed == 0), 0.0, -v / speed)
    rows, columns = u.shape[0] * detail, u.shape[1] * detail
    noise = np.random.default_rng(seed).random((rows, columns)).ravel()
    row0, column0 = np.mgrid[0:rows, 0:columns].reshape(2, -1).astype("float64")
    total, count = noise.copy(), np.ones(rows * columns)
    for way in (1.0, -1.0):
        row, column = row0.copy(), column0.copy()
        alive = np.ones(rows * columns, dtype=bool)
        for _ in range(length):
            cell = (
                (row // detail).astype(int).clip(0, u.shape[0] - 1),
                (column // detail).astype(int).clip(0, u.shape[1] - 1),
            )
            alive &= ~missing[cell]
            row += way * down[cell]
            column += way * across[cell]
            at = np.rint(row).astype(int), np.rint(column).astype(int)
            alive &= (at[0] >= 0) & (at[0] < rows) & (at[1] >= 0) & (at[1] < columns)
            total[alive] += noise[(at[0] * columns + at[1])[alive]]
            count[alive] += 1
    image = (total / count).reshape(rows, columns)
    image[np.repeat(np.repeat(missing, detail, axis=0), detail, axis=1)] = np.nan
    # Averaging has pulled every pixel towards the middle; this spreads them out over the whole range again.
    middle, spread = np.nanmean(image), np.nanstd(image)
    return np.clip(0.5 + (image - middle) / (6 * spread or 1.0), 0.0, 1.0)
