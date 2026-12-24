"""Filters the viewer uses, on a map in a notebook and on a saved page.

A filter is a description on the layer it filters: the column, and how the viewer chooses. The page does the filtering,
so it needs no Python behind it. What the controls offer is read from the data the layer is drawn from, each time the
map is built, so new data brings new limits.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any, ClassVar, Self

__all__ = ["FILTER_KINDS", "ViewerFilter", "drawn_filters"]

#: How a viewer may choose: two ends of a range, some of the values, the last few steps of a time line, or every step up
#: to a moment on it.
FILTER_KINDS = ("range", "choice", "window", "cumulative")

#: The most values offered as boxes to tick. A longer list is not read, and is better searched than scrolled.
MOST_CHOICES = 40

#: The most places the sliders of a range of dates stop at. A time line stops at every step.
_MOST_STOPS = 500


@dataclass(frozen=True)
class ViewerFilter:
    """One column a viewer filters a layer by.

    Attributes:
        column: The column.
        kind: One of :data:`FILTER_KINDS`.
        label: The heading over the control; `None` shows the column's name.
        position: The corner the control sits in.
        width: For `"window"`, how many steps are shown at once.

    Examples:
        - What the page is given for a column of numbers:
            ```python
            >>> import pandas as pd
            >>> from digitalearth.web.interaction.filters import ViewerFilter
            >>> ViewerFilter("depth", "range").control(pd.Series([3, 12, 7]))
            {'column': 'depth', 'kind': 'range', 'label': 'depth', 'low': 3, 'high': 12, 'steps': 9}

            ```
        - And for a column of names:
            ```python
            >>> import pandas as pd
            >>> from digitalearth.web.interaction.filters import ViewerFilter
            >>> ViewerFilter("use", "choice").control(pd.Series(["forest", "urban", "forest", None]))["choices"]
            ['forest', 'urban']

            ```
    """

    #: What a message calls it.
    named: ClassVar[str] = "a filter control"

    column: str
    kind: str
    label: str | None = None
    position: str = "top-left"
    width: int | None = None

    def record(self) -> dict[str, Any]:
        """Return the filter as the plain values a figure is written with.

        Returns:
            The attributes by name.
        """
        return {each.name: getattr(self, each.name) for each in fields(self)}

    @classmethod
    def for_values(cls, column: str, values: Any, **options: Any) -> Self:
        """Pick how a column is chosen from by what it holds.

        Args:
            column: The column.
            values: Its values, as a pandas Series.
            **options: The other attributes.

        Returns:
            A range for numbers and dates, and boxes to tick for everything else.
        """
        from pandas.api.types import is_bool_dtype, is_numeric_dtype

        held = _encoded(values)
        ordered = _are_dates(held) or (
            is_numeric_dtype(held.dtype) and not is_bool_dtype(held.dtype)
        )
        return cls(column, "range" if ordered else "choice", **options)

    def control(self, values: Any) -> dict[str, Any]:
        """Work out what the page's control offers.

        Args:
            values: The column's values, as a pandas Series.

        Returns:
            The column, the kind and the heading, with the choices, the steps of a time line, or the ends of a range.

        Raises:
            ValueError: when the column holds nothing this kind of control can offer: no value or more than
                :data:`MOST_CHOICES` for a choice, and for the rest fewer than two finite values, or values that are
                neither numbers nor dates.
        """
        held = _encoded(values).dropna()
        offered = _plain(held.unique())
        shared = {
            "column": self.column,
            "kind": self.kind,
            "label": self.label or self.column,
        }
        if self.kind == "choice":
            return {**shared, "choices": self._choices(offered)}
        numbers = all(
            isinstance(value, (int, float)) and not isinstance(value, bool)
            for value in offered
        )
        if not numbers and not _are_dates(held):
            instead = '; use kind="choice"' if self.kind == "range" else ""
            raise ValueError(
                f"column {self.column!r} holds neither numbers nor dates, so it has no order to slide along{instead}"
            )
        stops = sorted(offered)
        if numbers:
            stops = [value for value in stops if math.isfinite(value)]
        if len(stops) < 2:
            raise ValueError(
                f"column {self.column!r} holds {len(stops)} different values, and a slider needs two or more"
            )
        if self.kind in {"window", "cumulative"}:
            return {**shared, "stops": stops, "width": self.width}
        if not numbers:
            return {**shared, "stops": _thinned(stops)}
        return {**shared, **_span(stops)}

    def _choices(self, offered: list[Any]) -> list[Any]:
        """Order the values a viewer ticks.

        Args:
            offered: The column's different values.

        Returns:
            Numbers in their own order, anything else as text.

        Raises:
            ValueError: when there are none, or more than :data:`MOST_CHOICES`.
        """
        if len(offered) > MOST_CHOICES:
            raise ValueError(
                f"column {self.column!r} has {len(offered)} different values, and a list of boxes to tick stops "
                f"being readable after {MOST_CHOICES}. Filter by a column with fewer, or by a range of numbers or dates"
            )
        if not offered:
            raise ValueError(f"column {self.column!r} holds no value to choose")
        numeric = all(isinstance(value, (int, float)) for value in offered)
        return sorted(offered, key=None if numeric else str)


def drawn_filters(props: Mapping[str, Any]) -> tuple[ViewerFilter, ...]:
    """Read back the filters a layer's description records.

    Args:
        props: The layer's recorded props.

    Returns:
        The filters, in the order they were added.
    """
    return tuple(ViewerFilter(**held) for held in props.get("viewer_filters") or ())


def _encoded(values: Any) -> Any:
    """Return values as the page receives them: dates as ISO text.

    Args:
        values: A pandas Series.

    Returns:
        The Series, encoded when it holds dates.
    """
    from digitalearth.web.core.base import _date_encoded

    encoded = _date_encoded(values)
    return values if encoded is None else encoded


def _are_dates(values: Any) -> bool:
    """Whether every value is text that starts with a date, as ISO writes one. Such text sorts in time.

    Args:
        values: A pandas Series.

    Returns:
        `False` too when there is no value at all.
    """
    held = values.dropna()
    return (
        len(held) > 0
        and all(isinstance(value, str) for value in held)
        and bool(held.astype(str).str.match(r"\d{4}-\d{2}(-\d{2}|$)").all())
    )


def _plain(values: Any) -> list[Any]:
    """Return values as Python's own types, which is what a page is written with.

    Args:
        values: An array of unique values.

    Returns:
        The values.
    """
    return [value.item() if hasattr(value, "item") else value for value in values]


def _span(stops: list[Any]) -> dict[str, Any]:
    """Return the ends of a range of numbers, and how many steps a slider takes between them.

    Args:
        stops: The sorted numbers.

    Returns:
        The ends, with a step per whole number when they are whole and near each other, and 200 steps otherwise.
    """
    low, high = stops[0], stops[-1]
    whole = all(float(value).is_integer() for value in stops)
    steps = int(high - low) if whole and high - low <= 200 else 200
    return {"low": low, "high": high, "steps": steps}


def _thinned(stops: list[Any]) -> list[Any]:
    """Return at most :data:`_MOST_STOPS` of the values, evenly, always with both ends.

    Args:
        stops: The sorted values.

    Returns:
        The values to stop at.
    """
    if len(stops) <= _MOST_STOPS:
        return stops
    last = len(stops) - 1
    places = {round(i * last / (_MOST_STOPS - 1)) for i in range(_MOST_STOPS)}
    return [stops[place] for place in sorted(places)]
