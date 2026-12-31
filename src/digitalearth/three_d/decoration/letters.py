"""Solid letters — a line of text, or a formula, as a mesh that stands in the scene."""

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:  # pragma: no cover - resolved by the type checker, never at runtime
    import pyvista as pv

__all__ = ["solid_letters"]


def solid_letters(text: str, height: float, depth: float) -> "pv.PolyData":
    """Return text as solid letters: along x, up y, facing z, with the middle of its foot at the origin.

    Args:
        text: The text. Between dollar signs it is a formula, as matplotlib writes them.
        height: How tall a capital letter is.
        depth: How thick the letters are.

    Returns:
        The letters.

    Raises:
        ValueError: when the text draws nothing.

    Examples:
        - An `I` is as tall as it was asked to be:
            ```python
            >>> from digitalearth.three_d.decoration.letters import solid_letters
            >>> letter = solid_letters("I", height=10, depth=2)
            >>> [round(float(v), 3) for v in letter.bounds[2:]]
            [0.0, 10.0, 0.0, 2.0]

            ```
    """
    import pyvista as pv
    from matplotlib.path import Path
    from matplotlib.textpath import TextPath

    from digitalearth.three_d.builders.vector import _extrude_polygon

    if not text.strip():
        raise ValueError(f"there is nothing to draw in the text {text!r}")
    capital = TextPath((0, 0), "H", size=100).get_extents().height
    outline = TextPath((0, 0), text, size=100 * height / capital)
    loops = (np.asarray(loop, dtype="float64") for loop in outline.to_polygons())
    rings = [ring for ring in loops if len(ring) > 3]
    # A ring inside an odd number of others is a hole, as in an "o"; inside an even number it is a letter again. All of
    # it has to be inside: a root sign only overlaps the bar above it (#905).
    within = np.array(
        [
            [
                i != j and bool(Path(outer).contains_points(ring).all())
                for j, outer in enumerate(rings)
            ]
            for i, ring in enumerate(rings)
        ]
    )
    nested = within.sum(axis=1)
    letters = []
    for index, ring in enumerate(rings):
        if nested[index] % 2:
            continue
        holes = [
            rings[k][:-1]
            for k in np.flatnonzero(within[:, index])
            if nested[k] == nested[index] + 1
        ]
        letters.append(_extrude_polygon(ring[:-1], holes, depth))
    solid = (
        pv.MultiBlock(letters).combine().extract_surface(algorithm="dataset_surface")
    )
    solid.clear_data()
    left, right = solid.bounds[:2]
    return solid.translate((-(left + right) / 2, 0.0, 0.0))
