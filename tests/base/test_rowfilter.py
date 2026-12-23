"""A filter keeps the same rows as the expression it writes says it does."""

from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from digitalearth.base.rowfilter import (
    AllOf,
    CategoryFilter,
    RangeFilter,
    TextFilter,
    filter_from_expression,
)


@pytest.fixture
def wells():
    """Four rows, the last one empty."""
    return pd.DataFrame(
        {
            "depth": [5.0, 10.0, 20.0, None],
            "kind": ["oil", "gas", "oil", None],
            "name": ["Alpha", "beta", "ALPHABET", None],
            "seen": pd.to_datetime(["2024-01-01", "2024-06-01", "2025-01-01", None]),
        }
    )


FILTERS = {
    "both bounds": (RangeFilter("depth", 5, 10), [True, True, False, False]),
    "lower": (RangeFilter("depth", low=10), [False, True, True, False]),
    "upper": (RangeFilter("depth", high=5), [True, False, False, False]),
    "dates": (
        RangeFilter("seen", datetime(2024, 2, 1), datetime(2025, 1, 1)),
        [False, True, True, False],
    ),
    "category": (CategoryFilter("kind", ("oil",)), [True, False, True, False]),
    "text": (TextFilter("name", "alpha"), [True, False, True, False]),
    "several": (
        AllOf((CategoryFilter("kind", ("oil",)), RangeFilter("depth", low=10))),
        [False, False, True, False],
    ),
    "none": (AllOf(()), [True, True, True, True]),
}


class TestRows:
    """Which rows stay."""

    @pytest.mark.parametrize("name", FILTERS)
    def test_the_rows_that_match_stay(self, wells, name):
        """A missing value matches nothing."""
        rows, kept = FILTERS[name]
        assert rows.mask(wells).tolist() == kept

    @pytest.mark.parametrize("name", FILTERS)
    def test_the_expression_says_the_same(self, wells, name):
        """Written, read back and applied."""
        rows, kept = FILTERS[name]
        assert filter_from_expression(rows.to_expression()).mask(wells).tolist() == kept

    @pytest.mark.parametrize("bound", ["2024-02-01", "2024-02-01T00:00:00+00:00"])
    def test_a_date_is_compared_in_the_columns_zone(self, wells, bound):
        """With one, without one, and whichever the bound has."""
        assert RangeFilter("seen", bound).mask(wells).tolist()[:3] == [
            False,
            True,
            True,
        ]
        wells["seen"] = wells["seen"].dt.tz_localize("Europe/Amsterdam")
        assert RangeFilter("seen", bound).mask(wells).tolist()[:3] == [
            False,
            True,
            True,
        ]

    def test_a_date_can_be_one_of_a_list(self, wells):
        """Also as the text a figure stores."""
        rows = CategoryFilter("seen", (datetime(2024, 6, 1),))
        assert rows.mask(wells).tolist() == [False, True, False, False]
        again = filter_from_expression(rows.to_expression())
        assert again.mask(wells).tolist() == [False, True, False, False]


class TestTheExpression:
    """The form a figure stores and the web backend reads."""

    def test_it_is_what_maplibre_reads(self):
        """A date is ISO text, a NumPy number a number."""
        assert RangeFilter("d", np.float64(2.0)).to_expression() == [
            ">=",
            ["get", "d"],
            2.0,
        ]
        assert (
            RangeFilter("d", datetime(2024, 1, 2)).to_expression()[2]
            == "2024-01-02T00:00:00"
        )
        assert CategoryFilter("k", ("a",)).to_expression() == [
            "in",
            ["get", "k"],
            ["literal", ["a"]],
        ]

    def test_an_equality_is_read(self, wells):
        """The commonest filter written by hand."""
        rows = filter_from_expression(("==", ("get", "kind"), "gas"))
        assert rows.mask(wells).tolist() == [False, True, False, False]

    @pytest.mark.parametrize(
        "expression",
        [
            "depth > 5",
            [],
            [">", ["get", "depth"], 5],
            ["has", "depth"],
            7,
            ["in", ["get", "kind"], 5],
        ],
    )
    def test_what_it_cannot_read_is_refused(self, expression):
        """Never ignored: the layer would show rows its figure says are not there."""
        with pytest.raises(ValueError, match="cannot read the filter"):
            filter_from_expression(expression)


class TestRefusals:
    """What is not a filter."""

    def test_a_range_needs_a_bound(self):
        """Without one it keeps everything."""
        with pytest.raises(ValueError, match="low="):
            RangeFilter("depth")

    def test_a_missing_column_is_named(self, wells):
        """With the ones there are."""
        rows = RangeFilter("deep", 1)
        with pytest.raises(KeyError, match="depth"):
            rows.mask(wells)
