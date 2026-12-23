"""Which rows of a table stay: by range, by category, by text, or by several of these at once.

A layer's description already carries a filter, written as a small JSON expression the web backend hands to MapLibre
as it is. The classes here write that same expression and answer it for a table in Python, so one filter means one
thing whichever backend draws the layer.
"""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any

import numpy as np

__all__ = [
    "AllOf",
    "CategoryFilter",
    "RangeFilter",
    "RowFilter",
    "TextFilter",
    "filter_from_expression",
]


def _column(frame: Any, name: str) -> Any:
    """Return a table's column, naming the ones there are when it has no such one."""
    if name not in frame.columns:
        raise KeyError(
            f"no column {name!r} to filter by; there are {list(frame.columns)}"
        )
    return frame[name]


def _plain(value: Any) -> Any:
    """Return a bound or a category as JSON writes it: a date as its ISO text, a NumPy number as a number."""
    if isinstance(value, np.generic):
        value = value.item()
    return value.isoformat() if isinstance(value, date) else value


class RowFilter(ABC):
    """One condition on a table's rows."""

    @abstractmethod
    def mask(self, frame: Any) -> np.ndarray:
        """Return which rows stay.

        Args:
            frame: A pandas or GeoPandas table.

        Returns:
            One boolean per row. A row whose value is missing never stays.

        Raises:
            KeyError: when the table has no such column.
        """

    @abstractmethod
    def to_expression(self) -> list[Any]:
        """Return the condition as the JSON expression a layer's description carries."""


@dataclass(frozen=True)
class RangeFilter(RowFilter):
    """Keep the rows whose number or date lies between two bounds, both included.

    Attributes:
        column: The column.
        low: The lower bound, or `None` for no lower bound.
        high: The upper bound, or `None` for no upper bound.

    Raises:
        ValueError: when neither bound is given.

    Examples:
        - The rows of 2 and more:
            ```python
            >>> import pandas as pd
            >>> from digitalearth.base.rowfilter import RangeFilter
            >>> RangeFilter("depth", low=2).mask(pd.DataFrame({"depth": [1, 2, 3, None]})).tolist()
            [False, True, True, False]

            ```
    """

    column: str
    low: Any = None
    high: Any = None

    def __post_init__(self) -> None:
        """Refuse a range with no bound, which would keep every row and look as if it filtered."""
        if self.low is None and self.high is None:
            raise ValueError(f"a range on {self.column!r} needs low=, high= or both")

    def mask(self, frame: Any) -> np.ndarray:
        """See :meth:`RowFilter.mask`."""
        values = _column(frame, self.column)
        low, high = self.low, self.high
        if values.dtype.kind == "M":
            import pandas as pd

            zone = values.dt.tz
            low, high = (
                None if bound is None else _in_zone(pd.Timestamp(bound), zone)
                for bound in (low, high)
            )
        keep = values.notna()
        if low is not None:
            keep &= values >= low
        if high is not None:
            keep &= values <= high
        return np.asarray(keep, dtype=bool)

    def to_expression(self) -> list[Any]:
        """See :meth:`RowFilter.to_expression`."""
        read = ["get", self.column]
        bounds = [(">=", self.low), ("<=", self.high)]
        parts = [
            [sign, read, _plain(bound)] for sign, bound in bounds if bound is not None
        ]
        return parts[0] if len(parts) == 1 else ["all", *parts]


def _in_zone(moment: Any, zone: Any) -> Any:
    """Return a timestamp that can be compared with a column in `zone`, or with one in no zone."""
    if zone is None:
        return moment.tz_localize(None)
    return (
        moment.tz_localize(zone) if moment.tzinfo is None else moment.tz_convert(zone)
    )


@dataclass(frozen=True)
class CategoryFilter(RowFilter):
    """Keep the rows whose value is one of a list.

    Attributes:
        column: The column.
        values: The values that stay.

    Examples:
        - Two of three kinds:
            ```python
            >>> import pandas as pd
            >>> from digitalearth.base.rowfilter import CategoryFilter
            >>> CategoryFilter("kind", ("a", "c")).mask(pd.DataFrame({"kind": ["a", "b", "c"]})).tolist()
            [True, False, True]

            ```
    """

    column: str
    values: tuple[Any, ...]

    def mask(self, frame: Any) -> np.ndarray:
        """See :meth:`RowFilter.mask`."""
        values = _column(frame, self.column)
        listed = list(self.values)
        if values.dtype.kind == "M":
            import pandas as pd

            # Read back from a figure they are text, which no date equals.
            zone = values.dt.tz
            listed = [_in_zone(pd.Timestamp(value), zone) for value in listed]
        return np.asarray(values.isin(listed) & values.notna(), dtype=bool)

    def to_expression(self) -> list[Any]:
        """See :meth:`RowFilter.to_expression`."""
        listed = [_plain(value) for value in self.values]
        return ["in", ["get", self.column], ["literal", listed]]


@dataclass(frozen=True)
class TextFilter(RowFilter):
    """Keep the rows whose text contains some letters, in capitals or not.

    Attributes:
        column: The column.
        text: The letters to look for. Empty text is found everywhere.

    Examples:
        - A name typed without its capital:
            ```python
            >>> import pandas as pd
            >>> from digitalearth.base.rowfilter import TextFilter
            >>> TextFilter("name", "rot").mask(pd.DataFrame({"name": ["Rotterdam", "Utrecht", None]})).tolist()
            [True, False, False]

            ```
    """

    column: str
    text: str

    def mask(self, frame: Any) -> np.ndarray:
        """See :meth:`RowFilter.mask`."""
        values = _column(frame, self.column)
        found = (
            values.astype(str).str.lower().str.contains(self.text.lower(), regex=False)
        )
        return np.asarray(found & values.notna(), dtype=bool)

    def to_expression(self) -> list[Any]:
        """See :meth:`RowFilter.to_expression`."""
        read = ["downcase", ["to-string", ["get", self.column]]]
        return ["in", self.text.lower(), read]


@dataclass(frozen=True)
class AllOf(RowFilter):
    """Keep the rows every one of several conditions keeps.

    Attributes:
        parts: The conditions. None at all keeps every row.
    """

    parts: tuple[RowFilter, ...]

    def mask(self, frame: Any) -> np.ndarray:
        """See :meth:`RowFilter.mask`."""
        keep = np.ones(len(frame), dtype=bool)
        for part in self.parts:
            keep &= part.mask(frame)
        return keep

    def to_expression(self) -> list[Any]:
        """See :meth:`RowFilter.to_expression`."""
        return ["all", *(part.to_expression() for part in self.parts)]


def _is_get(part: Any) -> bool:
    """Whether a part of an expression reads one column."""
    return isinstance(part, Sequence) and len(part) == 2 and part[0] == "get"


def filter_from_expression(expression: Any) -> RowFilter:
    """Return the filter a layer's description carries.

    Args:
        expression: A JSON expression, as :meth:`RowFilter.to_expression` writes it. `==` is read as well.

    Returns:
        The filter.

    Raises:
        ValueError: for an expression that says something else. It is refused rather than ignored, because a layer
            drawn without its filter shows rows its figure says are not there.

    Examples:
        - Written and read back:
            ```python
            >>> from digitalearth.base.rowfilter import RangeFilter, filter_from_expression
            >>> filter_from_expression(RangeFilter("depth", 2, 5).to_expression())
            AllOf(parts=(RangeFilter(column='depth', low=2, high=None), RangeFilter(column='depth', low=None, high=5)))

            ```
    """
    if (
        isinstance(expression, Sequence)
        and not isinstance(expression, str)
        and expression
    ):
        verb, *rest = expression
        if verb == "all":
            return AllOf(tuple(filter_from_expression(part) for part in rest))
        if len(rest) == 2:
            first, second = rest
            if verb in (">=", "<=", "==") and _is_get(first):
                if verb == "==":
                    return CategoryFilter(first[1], (second,))
                low, high = (second, None) if verb == ">=" else (None, second)
                return RangeFilter(first[1], low, high)
            if verb == "in" and _is_get(first) and second[0] == "literal":
                return CategoryFilter(first[1], tuple(second[1]))
            if verb == "in" and isinstance(first, str) and second[0] == "downcase":
                return TextFilter(second[1][1][1], first)
    raise ValueError(
        f"cannot read the filter {expression!r}; this backend reads all, >=, <=, ==, in a list of values, and "
        "text contained in a column"
    )
