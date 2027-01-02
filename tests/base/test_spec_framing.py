"""`Bounds.framing`: the rectangle a caller asked a map to show, in the CRS the map draws in."""

import numpy as np
import pytest

from digitalearth.base.spec import Bounds


class TestFourEdges:
    """Edges as `(west, south, east, north)`, which are in the CRS of the map."""

    @pytest.mark.parametrize(
        "edges",
        [
            [0.0, 1.0, 2.0, 3.0],
            (0, 1, 2, 3),
            np.array([0.0, 1.0, 2.0, 3.0]),
            ["0", "1", "2", "3"],
        ],
    )
    def test_any_sequence_of_four_numbers_is_read(self, edges):
        """The edges are read as numbers and carry the CRS given.

        Args:
            edges: The four edges.
        """
        assert Bounds.framing(edges, 3857) == Bounds(0.0, 1.0, 2.0, 3.0, crs=3857)

    def test_the_padding_is_a_share_of_the_span(self):
        """A tenth of a span of ten on each side."""
        framed = Bounds.framing([0.0, 0.0, 10.0, 20.0], 3857, padding=0.1)
        assert framed.as_bbox() == [-1.0, -2.0, 11.0, 22.0]

    @pytest.mark.parametrize("edges", [[0.0, 1.0, 2.0], [0.0, 1.0, 2.0, 3.0, 4.0]])
    def test_another_number_of_edges_is_refused(self, edges):
        """Four edges make a rectangle.

        Args:
            edges: Too few or too many.
        """
        with pytest.raises(ValueError, match="needs exactly 4 values"):
            Bounds.framing(edges, 3857)

    def test_edges_the_wrong_way_round_are_refused(self):
        """A rectangle cannot hold which way an axis runs, so a caller who allows that orders them first."""
        with pytest.raises(ValueError, match="Bounds needs xmin <= xmax"):
            Bounds.framing([10.0, 0.0, 0.0, 10.0], 3857)


class TestARectangle:
    """A `Bounds` knows its own CRS."""

    def test_it_is_converted_to_the_crs_of_the_map(self):
        """One degree of longitude at the equator, in Web Mercator metres."""
        framed = Bounds.framing(Bounds(0.0, 0.0, 1.0, 1.0, crs=4326), 3857)
        assert framed.crs == 3857
        assert framed.xmax == pytest.approx(111319.49, abs=0.01)

    def test_it_is_padded_after_the_conversion(self):
        """The padding is a share of the span on the map, not of the one in degrees."""
        box = Bounds(0.0, 40.0, 1.0, 60.0, crs=4326)
        expected = box.to_crs(3857).padded(0.5)
        assert Bounds.framing(box, 3857, padding=0.5) == expected

    def test_the_same_rectangle_comes_back_when_there_is_nothing_to_do(self):
        """No conversion and no padding make no copy."""
        box = Bounds(0.0, 0.0, 1.0, 1.0, crs=3857)
        assert Bounds.framing(box, 3857) is box


class TestThePadding:
    """It is checked for both spellings of the rectangle."""

    @pytest.mark.parametrize("padding", [float("nan"), float("inf"), -0.6])
    @pytest.mark.parametrize(
        "asked", [[0.0, 0.0, 1.0, 1.0], Bounds(0.0, 0.0, 1.0, 1.0, crs=3857)]
    )
    def test_a_padding_that_makes_no_rectangle_is_refused(self, asked, padding):
        """It names the padding, not an edge the caller never wrote.

        Args:
            asked: The rectangle, as edges or as a `Bounds`.
            padding: The padding.
        """
        with pytest.raises(ValueError, match=r"padded\("):
            Bounds.framing(asked, 3857, padding=padding)
