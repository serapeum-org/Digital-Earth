"""What a cloud of Gaussian splats is made of, checked once for every tier that draws one.

A capture of a building or a landscape can be kept as a cloud of soft coloured blobs, each with a size, a direction and
an opacity, instead of a surface. This turns what a caller gives into arrays of one row per splat. It draws nothing.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = ["Splats"]


@dataclass(frozen=True)
class Splats:
    """A cloud of splats, one row of each array per splat.

    Attributes:
        places: The `(N, 3)` centres.
        sizes: The `(N, 3)` standard deviations along each one's own axes.
        rotations: The `(N, 4)` quaternions `(w, x, y, z)`, of length 1.
        colours: The `(N, 4)` red, green, blue and opacity, as bytes.
    """

    places: np.ndarray
    sizes: np.ndarray
    rotations: np.ndarray
    colours: np.ndarray

    @classmethod
    def read(
        cls,
        centers: Any,
        scales: Any,
        *,
        rotations: Any = None,
        colors: Any = None,
        opacities: Any = None,
        transform: Any = None,
    ) -> "Splats":
        """Read what a caller gives as splats.

        Args:
            centers: The `(N, 3)` places.
            scales: How large each is: `(N, 3)` standard deviations along its own axes, one number per splat, or one for
                all of them.
            rotations: Which way each is turned, as `(N, 4)` quaternions `(w, x, y, z)`. `None` turns none.
            colors: Their `(N, 3)` colours, from 0 to 1, or as whole numbers up to 255. `None` is white.
            opacities: How solid each is in its middle, from 0 to 1; one number per splat, or one for all. `None` is 1.
            transform: The 4 by 4 matrix to move, turn and scale them with, the same in every direction.

        Returns:
            The splats.

        Raises:
            ValueError: for numbers that do not fit the splats or are out of range, or a matrix that does more than
                move, turn and scale.

        Examples:
            - One size for both, and a colour in whole numbers:
                ```python
                >>> from digitalearth.base.splats import Splats
                >>> scan = Splats.read([[0, 0, 0], [5, 0, 0]], 0.5, colors=[255, 128, 0], opacities=[1, 0.5])
                >>> scan.sizes.tolist()
                [[0.5, 0.5, 0.5], [0.5, 0.5, 0.5]]
                >>> scan.colours.tolist()
                [[255, 128, 0, 255], [255, 128, 0, 128]]

                ```
        """
        places = np.asarray(centers, dtype="float64")
        if places.ndim != 2 or places.shape[1] != 3:
            raise ValueError(
                f"gaussian_splats(centers) are (N, 3) places, got shape {places.shape}"
            )
        count = len(places)
        size = _per_splat("scales", scales, count, 3)
        turns = _per_splat(
            "rotations", (1.0, 0, 0, 0) if rotations is None else rotations, count, 4
        )
        length = np.linalg.norm(turns, axis=1, keepdims=True)
        if (size <= 0).any():
            raise ValueError("gaussian_splats(scales=) must be above 0")
        if (length == 0).any():
            raise ValueError(
                "gaussian_splats(rotations=) holds a quaternion of length 0"
            )
        solid = _per_splat(
            "opacities", 1.0 if opacities is None else opacities, count, 1
        )
        if ((solid < 0) | (solid > 1)).any():
            raise ValueError("gaussian_splats(opacities=) are from 0 to 1")
        paint = np.asarray((1.0, 1.0, 1.0) if colors is None else colors)
        # Bytes are bytes. Other whole numbers are too, unless they are all 0 and 1, which is how plain colours are
        # written.
        whole = paint.dtype == np.uint8 or (
            paint.dtype.kind in "iu" and paint.size > 0 and paint.max() > 1
        )
        paint = _per_splat("colors", paint, count, 3)
        shown = np.hstack([paint if whole else paint * 255, solid * 255])
        turns = turns / length
        if transform is not None:
            places, size, turns = _moved(places, size, turns, transform)
        return cls(
            places,
            size,
            turns,
            np.clip(np.nan_to_num(shown), 0, 255).round().astype("uint8"),
        )

    def known(self) -> "Splats":
        """Return the splats whose every number is known.

        Returns:
            The splats without those that stand nowhere or have no size or direction.
        """
        held = (self.places, self.sizes, self.rotations)
        kept = np.all([np.isfinite(each).all(axis=1) for each in held], axis=0)
        return Splats(*(each[kept] for each in (*held, self.colours)))


def _per_splat(name: str, given: Any, count: int, width: int) -> np.ndarray:
    """Return a setting as one row per splat.

    Args:
        name: The keyword it came from, for the refusal.
        given: One number, one row, or one of either per splat.
        count: How many splats there are.
        width: How many numbers a row has.

    Raises:
        ValueError: when it is none of these.
    """
    held = np.asarray(given, dtype="float64")
    if held.shape in ((), (count,)) and name not in ("rotations", "colors"):
        held = held.reshape(-1, 1)
    if held.shape in ((1,), (width,)):
        held = held[None]
    if (
        held.ndim != 2
        or held.shape[0] not in (1, count)
        or held.shape[1] not in (1, width)
    ):
        raise ValueError(
            f"gaussian_splats({name}=) needs {width} number{'s' * (width > 1)} for each of the {count} splats, got "
            f"shape {np.shape(given)}"
        )
    return np.array(np.broadcast_to(held, (count, width)))


def _moved(
    places: np.ndarray, size: np.ndarray, turns: np.ndarray, transform: Any
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return splats moved, turned and scaled by a matrix.

    Args:
        places: Their centres.
        size: Their sizes.
        turns: Their rotations, of length 1.
        transform: The 4 by 4 matrix.

    Raises:
        ValueError: when the matrix is not one, or mirrors or stretches.
    """
    matrix = np.asarray(transform, dtype="float64")
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError(
            f"gaussian_splats(transform=) is a 4 by 4 matrix of numbers, got shape {matrix.shape}"
        )
    volume = float(np.linalg.det(matrix[:3, :3]))
    grown = np.cbrt(volume)
    turn = matrix[:3, :3] / (grown or 1.0)
    if volume <= 0 or not np.allclose(turn @ turn.T, np.eye(3), atol=1e-6):
        raise ValueError(
            "gaussian_splats(transform=) may move, turn and scale the splats, the same in every direction, and this "
            "matrix mirrors or stretches them"
        )
    return (
        places @ matrix[:3, :3].T + matrix[:3, 3],
        size * grown,
        _turned(_quaternion(turn), turns),
    )


def _quaternion(turn: np.ndarray) -> np.ndarray:
    """Return a rotation matrix as a quaternion `(w, x, y, z)`.

    Args:
        turn: The 3 by 3 matrix.
    """
    (a, b, c), (d, e, f), (g, h, i) = turn
    # Four ways to work it out, one from each number of the answer. The one that starts from the largest never divides
    # by a number near zero.
    ways = np.array(
        [
            [1 + a + e + i, h - f, c - g, d - b],
            [h - f, 1 + a - e - i, b + d, c + g],
            [c - g, b + d, 1 - a + e - i, f + h],
            [d - b, c + g, f + h, 1 - a - e + i],
        ]
    )
    best = ways[int(np.argmax(np.diag(ways)))]
    return np.asarray(best / np.linalg.norm(best))


def _turned(first: np.ndarray, then: np.ndarray) -> np.ndarray:
    """Return quaternions turned by another one.

    Args:
        first: The `(4,)` rotation applied last, to all of them.
        then: The `(N, 4)` rotations.
    """
    w, v = first[0], first[1:]
    scalar = w * then[:, 0] - then[:, 1:] @ v
    vector = w * then[:, 1:] + then[:, :1] * v + np.cross(v, then[:, 1:])
    return np.column_stack([scalar, vector])
