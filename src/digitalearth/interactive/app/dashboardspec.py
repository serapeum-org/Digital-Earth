"""A whole dashboard in one file: the map, the widgets beside it and how they are laid out."""

import json
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

from digitalearth.base.spec import FigureSpec
from digitalearth.interactive.app import viewcontrols
from digitalearth.interactive.app.viewcontrols import ViewControl

__all__ = ["DashboardSpec"]

#: The controls a file may name. Looked up here and nowhere else, so a file cannot name any other class.
_CONTROLS: dict[str, Any] = {
    name: getattr(viewcontrols, name)
    for name in viewcontrols.__all__
    if name != "ViewControl"
}


def _written(widget: Any) -> Any:
    """Return a widget as JSON holds it: a name, or a control with its fields."""
    if not isinstance(widget, ViewControl):
        return widget
    kind = type(widget).__name__
    if kind not in _CONTROLS:
        raise ValueError(f"a {kind} is not one of the controls a file can hold")
    held = {item.name: getattr(widget, item.name) for item in fields(widget)}  # type: ignore[arg-type]
    listed = {
        name: list(value) if isinstance(value, tuple) else value
        for name, value in held.items()
    }
    return {"control": kind, **{k: v for k, v in listed.items() if v is not None}}


def _read(widget: Any) -> Any:
    """Return a widget from what JSON holds."""
    if isinstance(widget, str):
        return widget
    held = dict(widget)
    kind = held.pop("control", None)
    if kind not in _CONTROLS:
        raise ValueError(f"control={kind!r} is not one of {sorted(_CONTROLS)}")
    return _CONTROLS[kind](**held)


@dataclass(frozen=True)
class DashboardSpec:
    """Everything needed to build a dashboard again.

    Attributes:
        figure: The map. Its layers must draw files or addresses: data held only in memory cannot be written down.
        widgets: What `dashboard(widgets=...)` takes: names, and controls.
        title: The dashboard's title.
        sidebar: Whether the widgets stand beside the map rather than above it.
        template: The Panel template, or `None` for the plain layout.

    Examples:
        - Write a dashboard, and build it again elsewhere:
            ```python
            >>> from digitalearth.interactive import DashboardSpec, InteractiveMap, RangeControl  # doctest: +SKIP
            >>> m = InteractiveMap().points("wells.geojson", name="wells")   # doctest: +SKIP
            >>> spec = DashboardSpec(m.figure_spec, (RangeControl("wells", "depth"),), title="Wells")  # doctest: +SKIP
            >>> _ = spec.write("wells.dashboard.json")                       # doctest: +SKIP
            >>> app = DashboardSpec.read("wells.dashboard.json").build()     # doctest: +SKIP

            ```
    """

    figure: FigureSpec
    widgets: tuple[Any, ...] = ("cmap", "alpha")
    title: str = ""
    sidebar: bool = True
    template: str | None = None

    def __post_init__(self) -> None:
        """Keep the widgets as a tuple, so two equal dashboards compare equal."""
        object.__setattr__(self, "widgets", tuple(self.widgets))

    def to_dict(self) -> dict[str, Any]:
        """Return the dashboard as plain values.

        Raises:
            ValueError: when a layer draws data held only in memory, or a control is of a class of your own.
        """
        return {
            "figure": self.figure.to_dict(),
            "widgets": [_written(widget) for widget in self.widgets],
            "title": self.title,
            "sidebar": self.sidebar,
            "template": self.template,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DashboardSpec":
        """Return the dashboard :meth:`to_dict` wrote.

        Args:
            data: The plain values.

        Raises:
            ValueError: for a key or a control it does not know.
        """
        known = {item.name for item in fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(f"a dashboard has no {unknown}; it has {sorted(known)}")
        held = {**data, "figure": FigureSpec.from_dict(data["figure"])}
        if "widgets" in held:
            held["widgets"] = tuple(_read(widget) for widget in held["widgets"])
        return cls(**held)

    def write(self, path: str | Path) -> Path:
        """Write the dashboard to a JSON file and return its path."""
        file = Path(path)
        file.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return file

    @classmethod
    def read(cls, path: str | Path) -> "DashboardSpec":
        """Return the dashboard a file holds. It opens no data: :meth:`build` does."""
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def build(self, **scene: Any) -> Any:
        """Draw the map and build the dashboard.

        Args:
            **scene: What the `InteractiveMap` is made with, such as `width=`.

        Returns:
            The Panel object `dashboard()` returns.
        """
        from digitalearth.interactive.map import InteractiveMap

        return InteractiveMap.from_figure(self.figure, **scene).dashboard(
            widgets=self.widgets,
            title=self.title,
            sidebar=self.sidebar,
            template=self.template,
        )
