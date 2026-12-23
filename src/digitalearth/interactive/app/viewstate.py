"""What a viewer has chosen, apart from the map it was chosen on.

A dashboard's widgets never change the map. Each one adds what it stands for to a :class:`ViewState`, and the map draws
that state: its own layers, with the changed ones drawn again beside them. Two people looking at one served map can
therefore filter it differently.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from typing import Any

from digitalearth.base.rowfilter import AllOf, RowFilter, filter_from_expression
from digitalearth.base.spec import Encoding, LayerSpec
from digitalearth.interactive.builders.colour import ColourRequest

__all__ = ["ColourChange", "LayerChange", "RowChange", "ViewState"]

#: The options that colour a layer, which a change of column takes over from the caller's own.
_COLOUR_OPTIONS = frozenset({"color", "cmap", "clim", "color_levels", "colorbar"})


class LayerChange(ABC):
    """One difference between a layer as the map describes it and as a viewer sees it.

    Attributes:
        layer: The layer's id.
    """

    layer: str

    @abstractmethod
    def apply(self, spec: LayerSpec, data: Any) -> LayerSpec:
        """Return the layer's description with the change in it.

        Args:
            spec: The description so far.
            data: The layer's opened table, for a change that has to read it.

        Returns:
            The changed description. The one given is left as it is.
        """


@dataclass(frozen=True)
class RowChange(LayerChange):
    """Show only some of a layer's rows.

    Attributes:
        layer: The layer's id.
        rows: Which rows stay, on top of the filter the layer may have already.
    """

    layer: str
    rows: RowFilter

    def apply(self, spec: LayerSpec, data: Any) -> LayerSpec:
        """See :meth:`LayerChange.apply`."""
        rows = self.rows
        if spec.filter is not None:
            rows = AllOf((filter_from_expression(spec.filter), rows))
        return replace(spec, filter=rows.to_expression())


@dataclass(frozen=True)
class ColourChange(LayerChange):
    """Colour a layer by another column.

    Attributes:
        layer: The layer's id.
        request: The column, and how it becomes colour.
    """

    layer: str
    request: ColourRequest

    def apply(self, spec: LayerSpec, data: Any) -> LayerSpec:
        """See :meth:`LayerChange.apply`."""
        plan = self.request.plan(data)
        props = dict(spec.symbology.props)
        if props.get("via") == "tracks":
            return self._on_tracks(spec, props)
        kept = {
            bucket: {
                key: value
                for key, value in dict(props.get(bucket) or {}).items()
                if key not in _COLOUR_OPTIONS
            }
            for bucket in ("common", "opts")
        }
        styling = dict(plan.styling)
        if self.request.clim is not None and self.request.scheme is None:
            styling["clim"] = list(self.request.clim)
        others = [
            name for name in props.get("vdims") or [] if name != _coloured_by(spec)
        ]
        props.update(
            common={**kept["common"], **styling},
            opts=kept["opts"],
            labels=dict(plan.labels) if plan.labels else None,
            vdims=[self.request.column, *others],
        )
        props.pop("palette", None)
        encodings = dict(spec.symbology.encodings)
        if plan.encoding is not None:
            encodings["color"] = plan.encoding
        return replace(
            spec, symbology=replace(spec.symbology, encodings=encodings, props=props)
        )

    def _on_tracks(self, spec: LayerSpec, props: dict[str, Any]) -> LayerSpec:
        """Return a track layer's description with its steps coloured by the column."""
        column = str(self.request.column)
        opts = {
            key: value
            for key, value in dict(props.get("opts") or {}).items()
            if key not in _COLOUR_OPTIONS
        }
        if self.request.clim is not None:
            opts["clim"] = list(self.request.clim)
        props.update(color=column, opts=opts)
        encodings = {
            **spec.symbology.encodings,
            "color": Encoding.by_field("color", column),
        }
        return replace(
            spec, symbology=replace(spec.symbology, encodings=encodings, props=props)
        )


def _coloured_by(spec: LayerSpec) -> str | None:
    """Return the column a layer is coloured by, if any."""
    encoding = spec.symbology.encodings.get("color")
    return None if encoding is None else encoding.field


@dataclass(frozen=True)
class ViewState:
    """Everything a viewer has chosen. It is hashable, so a view drawn once can be found again.

    Attributes:
        overrides: Style laid over every colour-mapped layer: `cmap`, `alpha`.
        basemap: The basemap put under the map, or `None` for the map's own.
        changes: What differs in single layers, in the order it was chosen.

    Examples:
        - Each choice gives a new state, and the one before is unchanged:
            ```python
            >>> from digitalearth.interactive.app.viewstate import ViewState
            >>> start = ViewState()
            >>> start.with_override("alpha", 0.5).overrides, start.overrides
            ((('alpha', 0.5),), ())

            ```
    """

    overrides: tuple[tuple[str, Any], ...] = ()
    basemap: str | None = None
    changes: tuple[LayerChange, ...] = ()

    def with_override(self, name: str, value: Any) -> "ViewState":
        """Return this state with a style laid over every colour-mapped layer."""
        return ViewState((*self.overrides, (name, value)), self.basemap, self.changes)

    def with_basemap(self, name: str) -> "ViewState":
        """Return this state over another basemap."""
        return ViewState(self.overrides, name, self.changes)

    def with_change(self, change: LayerChange) -> "ViewState":
        """Return this state with one more layer changed."""
        return ViewState(self.overrides, self.basemap, (*self.changes, change))

    def of_layer(self, layer_id: str) -> tuple[LayerChange, ...]:
        """Return what differs in one layer."""
        return tuple(change for change in self.changes if change.layer == layer_id)
