"""Charts that count a layer's features beside the map, and filter it when a bar is clicked.

A chart is a description on the layer it counts. The page counts what the map shows, so it needs no Python behind it.
What its bars stand for is read from the data the layer is drawn from, each time the map is built.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any, ClassVar

import numpy as np

__all__ = ["LinkedChart", "drawn_charts"]

#: The most different names a chart has bars for.
MOST_BARS = 20


@dataclass(frozen=True)
class LinkedChart:
    """One column a layer's features are counted by.

    Attributes:
        column: The column.
        bins: How many bars a column of numbers is divided over.
        title: The heading; `None` shows the column's name.
        color: The bars' colour, as CSS writes it.
        position: The corner the chart sits in.

    Examples:
        - Numbers are counted by range:
            ```python
            >>> import pandas as pd
            >>> from digitalearth.web.interaction.linked import LinkedChart
            >>> bars = LinkedChart("depth", bins=2).control(pd.Series([0, 4, 10]))["bars"]
            >>> [(bar["low"], bar["high"]) for bar in bars]
            [(0.0, 5.0), (5.0, 10.0)]

            ```
        - And names one by one, the most common first:
            ```python
            >>> import pandas as pd
            >>> from digitalearth.web.interaction.linked import LinkedChart
            >>> bars = LinkedChart("use").control(pd.Series(["farm", "town", "town"]))["bars"]
            >>> [bar["value"] for bar in bars]
            ['town', 'farm']

            ```
    """

    #: What a message calls it.
    named: ClassVar[str] = "a chart"

    column: str
    bins: int = 10
    title: str | None = None
    color: str = "#1a73e8"
    position: str = "bottom-right"

    def record(self) -> dict[str, Any]:
        """Return the chart as the plain values a figure is written with.

        Returns:
            The attributes by name.
        """
        return {each.name: getattr(self, each.name) for each in fields(self)}

    def control(self, values: Any) -> dict[str, Any]:
        """Work out the bars of the page's chart.

        Args:
            values: The column's values, as a pandas Series.

        Returns:
            The heading, the column, the colour, and the bars: each with its label and either the `value` it counts or
            the `low` and `high` of its range.

        Raises:
            ValueError: when the column holds no value, or more than :data:`MOST_BARS` different ones that are not
                numbers.
        """
        from pandas.api.types import is_bool_dtype, is_numeric_dtype

        held = values.dropna()
        if is_numeric_dtype(held.dtype) and not is_bool_dtype(held.dtype):
            numbers = np.asarray(held, dtype=float)
            bars = self._ranges(numbers[np.isfinite(numbers)])
        else:
            bars = self._names(held)
        if not bars:
            raise ValueError(f"column {self.column!r} holds no value to count")
        return {
            "title": self.title or self.column,
            "column": self.column,
            "color": self.color,
            "bars": bars,
        }

    def _ranges(self, numbers: np.ndarray) -> list[dict[str, Any]]:
        """Divide numbers over bars of one width.

        Args:
            numbers: The finite numbers.

        Returns:
            The bars, from low to high. One when all numbers are the same.
        """
        if not len(numbers):
            return []
        low, high = float(numbers.min()), float(numbers.max())
        edges = np.linspace(low, high, self.bins + 1) if high > low else [low, high]
        # As many decimals as it takes to tell one edge from the next.
        step = (high - low) / self.bins
        digits = max(0, 1 - math.floor(math.log10(step))) if step > 0 else 3
        names = [f"{round(float(edge), digits):,.12g}" for edge in edges]
        return [
            {"label": f"{a} – {b}", "low": float(start), "high": float(end)}
            for a, b, start, end in zip(names, names[1:], edges, edges[1:])
        ]

    def _names(self, held: Any) -> list[dict[str, Any]]:
        """Give each different value a bar.

        Args:
            held: The values, as a pandas Series without missing ones.

        Returns:
            The bars, the most common value first.

        Raises:
            ValueError: when there are more than :data:`MOST_BARS`.
        """
        from digitalearth.web.interaction.filters import _encoded, _plain

        counted = _encoded(held).value_counts()
        if len(counted) > MOST_BARS:
            raise ValueError(
                f"column {self.column!r} has {len(counted)} different values, and a chart has bars for {MOST_BARS}. "
                "Count by a column with fewer, or by one of numbers"
            )
        return [
            {"label": str(value), "value": value}
            for value in _plain(counted[counted > 0].index)
        ]


def drawn_charts(props: Mapping[str, Any]) -> tuple[LinkedChart, ...]:
    """Read back the charts a layer's description records.

    Args:
        props: The layer's recorded props.

    Returns:
        The charts, in the order they were added.
    """
    return tuple(LinkedChart(**held) for held in props.get("linked_charts") or ())
