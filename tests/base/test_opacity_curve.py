"""OpacityCurve — a curve that means something, or a refusal."""

import pytest

from digitalearth.base.opacity import OpacityCurve


def test_it_holds_plain_numbers():
    """However they were given, so two curves of the same points are one curve."""
    assert OpacityCurve([[1, 0], [2, 1]]) == OpacityCurve(((1.0, 0.0), (2.0, 1.0)))


@pytest.mark.parametrize(
    "points, message",
    [
        ([], "finite"),
        ([(float("nan"), 0)], "finite"),
        ([(2, 0), (1, 1)], "rise"),
        ([(1, 0), (1, 1)], "rise"),
        ([(1, 1.5)], "0 to 1"),
    ],
)
def test_what_is_refused(points, message):
    """No points, a jump, or more than solid."""
    with pytest.raises(ValueError, match=message):
        OpacityCurve(points)
