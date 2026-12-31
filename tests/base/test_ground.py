"""The sizes on the ground that `points(size=...)` takes."""

import numpy as np
import pytest

from digitalearth.base.ground import (
    GroundEllipse,
    GroundRadius,
    GroundRectangle,
    ground_size,
)
from digitalearth.base.spec import Symbology


@pytest.mark.parametrize("wrong", [0, -5, np.nan, np.inf, True, "", None])
def test_a_radius_that_is_none_is_refused(wrong):
    """The same as for a side, except that text is the name of a column."""
    with pytest.raises(ValueError, match="positive number of metres or a column name"):
        GroundRadius(wrong)


@pytest.mark.parametrize("wrong", [0, -5, np.nan, np.inf, True, "500", None])
@pytest.mark.parametrize("kind", [GroundEllipse, GroundRectangle])
def test_a_length_that_is_none_is_refused(kind, wrong):
    """Zero, negative, missing, endless, a boolean and text, for either side."""
    for sides in ((wrong, 1.0), (1.0, wrong)):
        with pytest.raises(ValueError, match="positive number of metres"):
            kind(*sides)


@pytest.mark.parametrize("wrong", [np.nan, np.inf, "north", None])
@pytest.mark.parametrize("kind", [GroundEllipse, GroundRectangle])
def test_a_bearing_that_is_none_is_refused(kind, wrong):
    """It has to be a number of degrees."""
    with pytest.raises(ValueError, match="bearing"):
        kind(2.0, 1.0, bearing=wrong)


@pytest.mark.parametrize(
    "size",
    [
        GroundRadius(500),
        GroundRadius("metres"),
        GroundEllipse(3.0, 2.0, 45.0),
        GroundRectangle(3.0, 2.0),
    ],
    ids=str,
)
def test_a_size_is_read_back_from_a_description(size):
    """What it adds to a layer is enough to know it again."""
    described = size.described(Symbology(props={"via": "scatter", "column": "v"}))
    assert described.props["via"] == "footprint"
    assert described.props["column"] == "v"
    assert ground_size(described.props) == size


def test_a_description_without_one_is_refused():
    """Rather than drawn with a size nobody asked for."""
    with pytest.raises(ValueError, match="does not say how large"):
        ground_size({"via": "footprint"})
