"""What a cloud of Gaussian splats is read from."""

import numpy as np
import pytest

from digitalearth.base.splats import Splats


def _matrix(turn):
    """Return a quaternion `(w, x, y, z)` as a rotation matrix."""
    w, x, y, z = turn
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


@pytest.mark.parametrize(
    "turn",
    [(1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1), (0.5, 0.5, -0.5, 0.5)],
)
def test_a_matrix_moves_turns_and_scales(turn):
    """Half turns are where one way of reading a matrix as a rotation divides by zero."""
    matrix = np.eye(4)
    matrix[:3, :3] = 2 * _matrix(turn)
    matrix[:3, 3] = (10, 20, 30)
    scan = Splats.read([[1, 2, 3]], 0.5, transform=matrix)
    assert scan.places[0] == pytest.approx(matrix[:3, :3] @ (1, 2, 3) + (10, 20, 30))
    assert scan.sizes[0] == pytest.approx([1, 1, 1])
    assert _matrix(scan.rotations[0]) == pytest.approx(_matrix(turn))


def test_a_splat_with_an_unknown_number_is_left_out():
    """It stands nowhere, or has no size."""
    scan = Splats.read([[0, 0, 0], [np.nan, 0, 0], [1, 1, 1]], [1, 1, np.nan])
    assert scan.known().places.tolist() == [[0, 0, 0]]
    assert len(scan.known().colours) == 1


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"centers": [0, 0, 0]}, "places, got shape"),
        ({"scales": 0}, "must be above 0"),
        ({"scales": [1, 2]}, "3 numbers for each of the 1 splats"),
        ({"rotations": [0, 0, 0, 0]}, "quaternion of length 0"),
        ({"opacities": 1.5}, "from 0 to 1"),
        ({"transform": np.eye(3)}, "4 by 4"),
        ({"transform": np.diag([1, 1, -1, 1])}, "mirrors or stretches"),
        ({"transform": np.diag([1, 1, 2, 1])}, "mirrors or stretches"),
    ],
)
def test_numbers_that_make_no_splats_are_refused(options, message):
    """The message says which, whichever tier asked."""
    held = {"centers": [[0, 0, 0]], "scales": 1, **options}
    with pytest.raises(ValueError, match=message):
        Splats.read(**held)


@pytest.mark.parametrize(
    ("colors", "expected"),
    [([1, 0, 0], 255), ([1.0, 0.0, 0.0], 255), ([200, 0, 0], 200)],
)
def test_colours_are_shares_or_bytes(colors, expected):
    """Whole numbers that are all 0 and 1 are shares, which is how plain colours are written."""
    assert Splats.read([[0, 0, 0]], 1, colors=colors).colours[0, 0] == expected
