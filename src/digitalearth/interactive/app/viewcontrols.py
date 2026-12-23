"""The widgets a dashboard can show, each a class that builds itself and says what its value means.

`dashboard(widgets=[...])` takes these beside the three it knows by name. A new kind of widget is a new class here, and
nothing else has to change.
"""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from digitalearth.base.rowfilter import CategoryFilter, RangeFilter, TextFilter
from digitalearth.base.spec import Scale
from digitalearth.interactive.app.viewstate import ColourChange, RowChange, ViewState
from digitalearth.interactive.builders.colour import ColourRequest

__all__ = [
    "CategoryControl",
    "ColumnControl",
    "RangeControl",
    "SearchControl",
    "ViewControl",
]


class ViewControl(ABC):
    """One widget, and what its value does to the view."""

    @property
    @abstractmethod
    def key(self) -> str:
        """What tells this widget from the others on the same dashboard."""

    @abstractmethod
    def build(self, pn: Any, scene: Any) -> Any:
        """Return the Panel widget, with its choices read off the map's data.

        Args:
            pn: The imported panel module.
            scene: The map.

        Returns:
            The widget.
        """

    @abstractmethod
    def contribute(self, state: ViewState, value: Any) -> ViewState:
        """Return a view with this widget's value in it.

        Args:
            state: The view so far.
            value: What the widget holds. A value that chooses nothing leaves the view as it is.

        Returns:
            The view.
        """

    def bound(self, widget: Any) -> Any:
        """Return what of the widget the view follows; its value, unless a class says otherwise."""
        return widget


@dataclass(frozen=True)
class NamedControl(ViewControl):
    """One of the three widgets a dashboard knows by name: `"cmap"`, `"alpha"` and `"basemap"`.

    Attributes:
        name: Which.
    """

    name: str

    @property
    def key(self) -> str:
        """See :attr:`ViewControl.key`."""
        return self.name

    def build(self, pn: Any, scene: Any) -> Any:
        """See :meth:`ViewControl.build`."""
        return scene._dashboard_widget_builders(pn)[self.name]()

    def contribute(self, state: ViewState, value: Any) -> ViewState:
        """See :meth:`ViewControl.contribute`."""
        if value is None or value == "":
            return state
        if self.name == "basemap":
            return replace(state, basemap=value)
        return state.with_override(self.name, value)


@dataclass(frozen=True)
class _LayerControl(ViewControl):
    """A widget about one column of one layer.

    Attributes:
        layer: The layer's id, from `layer_ids`.
        column: The column.
        label: What the widget is called; the column's name when it is not given.
    """

    layer: str
    column: str
    label: str | None = None

    @property
    def key(self) -> str:
        """See :attr:`ViewControl.key`."""
        return f"{type(self).__name__}_{self.layer}_{self.column}"

    @property
    def title(self) -> str:
        """What the widget is called."""
        return self.label or self.column

    def _values(self, scene: Any) -> Any:
        """Return the column's values that are not missing."""
        return _column_of(scene, self.layer, self.column).dropna()


def _column_of(scene: Any, layer: str, column: str) -> Any:
    """Return a column of a layer's table, refusing a layer that has no table."""
    data = scene._layer_data(layer)
    # A raster has `columns` too: how many there are.
    if not hasattr(data, "iloc"):
        raise ValueError(
            f"layer {layer!r} draws no table, so it has no column {column!r} to choose by"
        )
    if column not in data.columns:
        raise KeyError(
            f"layer {layer!r} has no column {column!r}; it has {list(data.columns)}"
        )
    return data[column]


@dataclass(frozen=True)
class RangeControl(_LayerControl):
    """A slider with two ends that shows the rows whose number or date lies between them.

    Examples:
        - The deep wells of a map, dates work the same way:
            ```python
            >>> from digitalearth.interactive import InteractiveMap, RangeControl  # doctest: +SKIP
            >>> m = InteractiveMap().points(wells, name="wells")             # doctest: +SKIP
            >>> app = m.dashboard(widgets=[RangeControl("wells", "depth")])  # doctest: +SKIP

            ```
    """

    def build(self, pn: Any, scene: Any) -> Any:
        """See :meth:`ViewControl.build`."""
        values = self._values(scene)
        if values.empty:
            raise ValueError(f"column {self.column!r} of {self.layer!r} holds no value")
        low, high = values.min(), values.max()
        if values.dtype.kind == "M":
            # Its slider works in whole seconds, which must not cut off the first or the last moment.
            low, high = low.floor("s").to_pydatetime(), high.ceil("s").to_pydatetime()
            slider = pn.widgets.DatetimeRangeSlider
        elif values.dtype.kind in "iu":
            low, high, slider = int(low), int(high), pn.widgets.IntRangeSlider
        elif values.dtype.kind == "f":
            low, high, slider = float(low), float(high), pn.widgets.RangeSlider
        else:
            raise ValueError(
                f"column {self.column!r} of {self.layer!r} holds neither numbers nor dates; use "
                "CategoryControl or SearchControl"
            )
        if low == high:
            return pn.widgets.StaticText(name=self.title, value=str(low))
        return slider(name=self.title, start=low, end=high, value=(low, high))

    def bound(self, widget: Any) -> Any:
        """Follow the slider when it is let go, not at every pixel it is dragged over.

        With both ends at their stops it chooses nothing, so the rows that have no value are shown as well.
        """
        import param

        if not hasattr(widget, "value_throttled"):
            return widget
        whole = (widget.start, widget.end)
        return param.bind(
            lambda chosen: None if chosen is None or tuple(chosen) == whole else chosen,
            widget.param.value_throttled,
        )

    def contribute(self, state: ViewState, value: Any) -> ViewState:
        """See :meth:`ViewControl.contribute`."""
        if not isinstance(value, (tuple, list)):
            return state
        return state.with_change(
            RowChange(self.layer, RangeFilter(self.column, *value))
        )


@dataclass(frozen=True)
class CategoryControl(_LayerControl):
    """A list of a column's values; the rows with the ticked ones are shown, or all when none is ticked."""

    def build(self, pn: Any, scene: Any) -> Any:
        """See :meth:`ViewControl.build`."""
        options = sorted(self._values(scene).unique().tolist(), key=str)
        return pn.widgets.MultiChoice(name=self.title, options=options)

    def contribute(self, state: ViewState, value: Any) -> ViewState:
        """See :meth:`ViewControl.contribute`."""
        if not value:
            return state
        return state.with_change(
            RowChange(self.layer, CategoryFilter(self.column, tuple(value)))
        )


@dataclass(frozen=True)
class SearchControl(_LayerControl):
    """A text box; the rows whose text contains what is typed are shown, in capitals or not."""

    def build(self, pn: Any, scene: Any) -> Any:
        """See :meth:`ViewControl.build`."""
        self._values(scene)  # called for its refusal of a layer without the column
        return pn.widgets.TextInput(
            name=self.title, placeholder=f"Search {self.column}"
        )

    def contribute(self, state: ViewState, value: Any) -> ViewState:
        """See :meth:`ViewControl.contribute`."""
        text = (value or "").strip()
        if not text:
            return state
        return state.with_change(RowChange(self.layer, TextFilter(self.column, text)))


@dataclass(frozen=True)
class ColumnControl(ViewControl):
    """A list of columns; the layer is coloured by the chosen one.

    Attributes:
        layer: The layer's id, from `layer_ids`.
        columns: The columns to choose from. The layer's own comes first when it is among them.
        label: What the widget is called.
        shared: Whether one colour scale spans all the columns, so that a colour means the same value whichever is
            shown. `False` measures each column by itself. A colour per category is always per column.

    Examples:
        - The same towns by two censuses, on one scale:
            ```python
            >>> from digitalearth.interactive import ColumnControl, InteractiveMap  # doctest: +SKIP
            >>> m = InteractiveMap().points(towns, column="pop_2010", name="towns")  # doctest: +SKIP
            >>> app = m.dashboard(                                           # doctest: +SKIP
            ...     widgets=[ColumnControl("towns", ("pop_2010", "pop_2020"))]
            ... )

            ```
    """

    layer: str
    columns: tuple[str, ...]
    label: str = "Colour by"
    shared: bool = True

    def __post_init__(self) -> None:
        """Keep the columns hashable, and refuse a list with nothing to choose from."""
        if isinstance(self.columns, str) or not self.columns:
            raise ValueError(
                f"ColumnControl needs a list of columns; got {self.columns!r}"
            )
        object.__setattr__(self, "columns", tuple(self.columns))

    @property
    def key(self) -> str:
        """See :attr:`ViewControl.key`."""
        return f"ColumnControl_{self.layer}"

    def build(self, pn: Any, scene: Any) -> Any:
        """See :meth:`ViewControl.build`. Each choice carries how its column becomes colour."""
        symbology = scene.get_layer(self.layer).symbology
        if symbology.props.get("via") not in ("geometry", "footprint", "tracks"):
            raise ValueError(
                f"layer {self.layer!r} is not coloured by a column; use ColumnControl on points(), lines(), "
                "polygons(), choropleth() or tracks()"
            )
        asked = ColourRequest.of(symbology)
        tables = {name: _column_of(scene, self.layer, name) for name in self.columns}
        words = [n for n, held in tables.items() if held.dtype.kind not in "iufb"]
        if words and not asked.is_categorical:
            raise ValueError(
                f"column {words[0]!r} of {self.layer!r} holds no numbers, and the layer is coloured by a ramp or by "
                'classes; draw it with scheme="categorical" to choose among such columns'
            )
        together = self._shared_scale(asked, tables.values()) if self.shared else asked
        options = {name: replace(together, column=name) for name in self.columns}
        chosen = options.get(str(asked.column), options[self.columns[0]])
        return pn.widgets.Select(name=self.label, options=options, value=chosen)

    @staticmethod
    def _shared_scale(asked: ColourRequest, columns: Any) -> ColourRequest:
        """Return the request with limits, or class edges, measured over every column at once."""
        if asked.is_categorical:
            return asked
        numbers = np.concatenate([np.asarray(c, dtype="float64") for c in columns])
        numbers = numbers[np.isfinite(numbers)]
        if asked.scheme is None:
            limits = asked.clim or (float(numbers.min()), float(numbers.max()))
            return replace(asked, clim=tuple(limits))
        edges = Scale.breaks_of(numbers, _thawed(asked.scheme), asked.k)
        return replace(asked, scheme=tuple(float(edge) for edge in edges))

    def contribute(self, state: ViewState, value: Any) -> ViewState:
        """See :meth:`ViewControl.contribute`."""
        if value is None:
            return state
        return state.with_change(ColourChange(self.layer, value))


def _thawed(scheme: Any) -> Any:
    """Return class edges as the list the classifier takes; a scheme's name as it is."""
    return (
        list(scheme)
        if isinstance(scheme, Sequence) and not isinstance(scheme, str)
        else scheme
    )
