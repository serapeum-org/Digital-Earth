"""The most important label of each part of the view is kept."""

import numpy as np

from digitalearth.base.thinning import thin_labels

VIEW = ((0.0, 10.0), (0.0, 10.0))


class TestThinLabels:
    """`thin_labels` chooses by priority and place."""

    def test_the_most_important_of_a_cell_stays(self):
        """And the most important of all comes first."""
        kept = thin_labels([1, 2, 9], [1, 2, 9], [1, 5, 3], view=VIEW, cells=(2, 2))
        assert kept.tolist() == [1, 2]

    def test_what_is_out_of_sight_takes_no_place(self):
        """However important."""
        kept = thin_labels([1, 50], [1, 1], [1, 99], view=VIEW, cells=(1, 1))
        assert kept.tolist() == [0]

    def test_a_missing_priority_comes_last(self):
        """It is drawn only where nothing else is."""
        kept = thin_labels(
            [1, 1, 9], [1, 1, 9], [np.nan, 0, np.nan], view=VIEW, cells=(2, 2)
        )
        assert kept.tolist() == [1, 2]

    def test_a_point_on_the_far_edge_and_a_view_turned_round(self):
        """The last cell holds its own border."""
        kept = thin_labels([10], [10], [1], view=((10, 0), (10, 0)), cells=(3, 3))
        assert kept.tolist() == [0]

    def test_a_view_without_a_size_keeps_one(self):
        """A layer of a single place."""
        kept = thin_labels([1, 1], [1, 1], [1, 2], view=((1, 1), (1, 1)), cells=(3, 3))
        assert kept.tolist() == [1]
