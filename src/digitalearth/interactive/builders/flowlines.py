"""Follow a flow through its grid: the lines a drop of water would leave, and which way it went.

Bokeh has no stream lines. matplotlib works them out while it draws, so they are taken from a figure nobody sees, and
drawn as ordinary paths on either engine.
"""

import numpy as np

__all__ = ["arrow_heads", "flow_lines"]

#: The integrator spreads the lines over 30 cells times the density each way, and needs two.
_LOWEST_DENSITY = 0.07
#: How long the barbs of an arrow head are, as a share of the wider side of the grid.
_BARB = 0.012
#: How far they are turned back from the direction of the flow.
_BARB_ANGLE = np.deg2rad(150)


def flow_lines(
    x: np.ndarray, y: np.ndarray, u: np.ndarray, v: np.ndarray, density: float
) -> list[np.ndarray]:
    """Return the lines along which a flow runs.

    Args:
        x: The centres of the columns, evenly spaced.
        y: The centres of the rows, evenly spaced.
        u: The part of the flow along `x`, one row per value of `y`; NaN where there is none.
        v: The part along `y`.
        density: How close together the lines are. `1.0` fills the grid; half of it leaves twice the space, down to
            a line or two for the whole grid.

    Returns:
        The corners of each line, downstream last. A line stops at a cell without a value and at the edge.

    Raises:
        ValueError: when the grid has a single row or column, or is not evenly spaced.

    Examples:
        - A flow to the east runs along the rows, from the first column to the last:
            ```python
            >>> import numpy as np
            >>> from digitalearth.interactive.builders.flowlines import flow_lines
            >>> x, y = np.arange(5.0), np.arange(5.0)
            >>> lines = flow_lines(x, y, np.ones((5, 5)), np.zeros((5, 5)), density=0.2)
            >>> [float(corner) for corner in lines[0][[0, -1], 0].round(1)]
            [0.0, 4.0]

            ```
    """
    from matplotlib.figure import Figure

    if min(len(x), len(y)) < 2:
        raise ValueError(
            f"streamlines() needs at least two rows and two columns; the grid has {len(y)} by {len(x)}"
        )
    # The rows of a raster run from north to south, and the integrator counts upwards.
    if x[0] > x[-1]:
        x, u, v = x[::-1], u[:, ::-1], v[:, ::-1]
    if y[0] > y[-1]:
        y, u, v = y[::-1], u[::-1], v[::-1]
    if not (np.isfinite(u) & np.isfinite(v)).any():
        return []
    hidden = Figure().add_subplot()
    drawn = hidden.streamplot(x, y, u, v, density=max(density, _LOWEST_DENSITY))
    # The integrator starts and ends a line on the same corner twice.
    lines = [
        line[np.r_[True, np.diff(line, axis=0).any(axis=1)]]
        for line in map(np.asarray, drawn.lines.get_segments())
    ]
    return [line for line in lines if len(line) > 1]


def arrow_heads(lines: list[np.ndarray]) -> list[np.ndarray]:
    """Return an open arrow head halfway along each line, pointing downstream.

    Args:
        lines: The lines, downstream last.

    Returns:
        Three corners for each: the end of one barb, the tip, and the end of the other.

    Examples:
        - The tip lies in the direction of the flow:
            ```python
            >>> import numpy as np
            >>> from digitalearth.interactive.builders.flowlines import arrow_heads
            >>> (head,) = arrow_heads([np.array([[0.0, 0.0], [5.0, 0.0], [10.0, 0.0]])])
            >>> bool(head[1, 0] > head[0, 0]), head.shape
            (True, (3, 2))

            ```
    """
    if not lines:
        return []
    size = _BARB * float(np.ptp(np.concatenate(lines), axis=0).max())
    heads = []
    for line in lines:
        steps = np.diff(line, axis=0)
        travelled = np.hypot(*steps.T).cumsum()
        half = int(np.searchsorted(travelled, travelled[-1] / 2))
        towards = np.arctan2(steps[half, 1], steps[half, 0])
        tip = line[half + 1]
        turns = towards + np.array([_BARB_ANGLE, -_BARB_ANGLE])
        barbs = tip + size * np.column_stack([np.cos(turns), np.sin(turns)])
        heads.append(np.stack([barbs[0], tip, barbs[1]]))
    return heads
