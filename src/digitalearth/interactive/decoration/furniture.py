"""Draw a panel's furniture on a Bokeh figure: what is fixed to the frame rather than to the ground.

The shared :class:`~digitalearth.base.spec.furniture.Furniture` says which item sits in which corner; the classes
here say how Bokeh draws one. They run from a HoloViews hook, once per drawn figure, so an item reaches a saved
page, a served app and a dashboard the same way.
"""

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Mapping
from typing import Any

from digitalearth.base.crs import is_geographic, is_web_mercator
from digitalearth.base.spec import Furniture

#: The unit systems a scale bar is written in, as the web tier names them, and how many metres its base unit is.
SCALE_BAR_UNITS: Mapping[str, float] = {
    "metric": 1.0,
    "imperial": 0.3048,
    "nautical": 1852.0,
}

#: Keeps a hidden range measuring ground distance as the viewer pans and zooms. Web Mercator stretches a distance
#: by `cosh(y / R)`, which is one over the cosine of the latitude, so the middle of the view decides the factor.
_TRACK_GROUND = """
const middle = (y.start + y.end) / 2
const ground = per_unit * (mercator ? 1 / Math.cosh(middle / 6378137) : 1)
measured.setv({start: x.start * ground, end: x.end * ground})
"""


def metres_per_unit(crs: Any) -> float:
    """Return how many metres one unit of a projected CRS is.

    Args:
        crs: The CRS, in any form pyramids takes.

    Returns:
        The factor: 1.0 for a CRS in metres.

    Raises:
        ValueError: when the CRS is in degrees, where no single number answers.

    Examples:
        - Web Mercator is in metres, a New York state plane in US feet:
            ```python
            >>> from digitalearth.interactive.decoration.furniture import metres_per_unit
            >>> metres_per_unit(3857), round(metres_per_unit(2263), 4)
            (1.0, 0.3048)

            ```
    """
    from pyramids.base.crs import crs_from_user_input

    if is_geographic(crs):
        raise ValueError(
            f"scale_bar() needs a map drawn in metres or feet, and crs={crs!r} is in degrees, where a distance "
            "has no single length; use a projected crs, such as the default 3857"
        )
    return float(crs_from_user_input(crs).axis_info[0].unit_conversion_factor)


class FurnitureDrawer(ABC):
    """How one kind of furniture is drawn on a Bokeh figure."""

    @abstractmethod
    def draw(self, figure: Any, item: Furniture, crs: Any) -> None:
        """Add the item to a figure that does not have it yet.

        Args:
            figure: The Bokeh figure.
            item: The item's description.
            crs: The CRS the figure's axes are in.
        """

    def add(self, figure: Any, item: Furniture, crs: Any) -> None:
        """Draw the item once: a dashboard draws the same figure again whenever a widget moves.

        Args:
            figure: The Bokeh figure.
            item: The item's description.
            crs: The CRS the figure's axes are in.
        """
        tag = f"furniture:{item.kind}"
        if tag not in figure.tags:
            self.draw(figure, item, crs)
            figure.tags = [*figure.tags, tag]


class ScaleBarDrawer(FurnitureDrawer):
    """A bar that measures the ground at the middle of the view, not the axis."""

    def draw(self, figure: Any, item: Furniture, crs: Any) -> None:
        """Add the bar and keep it right as the view moves; the arithmetic runs in the page, without a server."""
        from bokeh.models import CustomJS, Range1d, ScaleBar

        unit = item.options.get("unit", "metric")
        dimensional, base_unit = _dimensional(unit)
        measured = Range1d(0, 1)
        track = CustomJS(
            args={
                "x": figure.x_range,
                "y": figure.y_range,
                "measured": measured,
                "per_unit": metres_per_unit(crs) / SCALE_BAR_UNITS[unit],
                "mercator": is_web_mercator(crs),
            },
            code=_TRACK_GROUND,
        )
        for axis in (figure.x_range, figure.y_range):
            axis.js_on_change("start", track)
            axis.js_on_change("end", track)
        self._measure_now(figure, measured, track)
        figure.add_layout(
            ScaleBar(
                range=measured,
                unit=base_unit,
                dimensional=dimensional,
                location=str(item.anchor).replace("-", "_"),
                background_fill_alpha=0.7,
            )
        )

    @staticmethod
    def _measure_now(figure: Any, measured: Any, track: Any) -> None:
        """Set the first range here, so the bar is right before the viewer touches the map."""
        from math import cosh

        x, y = figure.x_range, figure.y_range
        ground = track.args["per_unit"]
        if track.args["mercator"]:
            ground /= cosh((y.start + y.end) / 2 / 6378137)
        measured.update(start=x.start * ground, end=x.end * ground)


class FullscreenDrawer(FurnitureDrawer):
    """The toolbar button that fills the screen with the map."""

    def draw(self, figure: Any, item: Furniture, crs: Any) -> None:
        """Add the button, unless a layer's own `tools=` already did."""
        from bokeh.models import FullscreenTool

        if not any(isinstance(tool, FullscreenTool) for tool in figure.toolbar.tools):
            figure.add_tools(FullscreenTool())


#: The furniture this tier draws. A kind that is not here is kept on the figure and left undrawn, as a page
#: control read from another tier's figure is.
DRAWERS: Mapping[str, FurnitureDrawer] = {
    "scale_bar": ScaleBarDrawer(),
    "fullscreen": FullscreenDrawer(),
}


def _dimensional(unit: str) -> tuple[Any, str]:
    """Return Bokeh's unit system for a scale bar, and the unit its range is measured in."""
    from bokeh.models.annotations.dimensional import (
        ImperialLength,
        MetricLength,
    )

    if unit == "metric":
        return MetricLength(), "m"
    if unit == "imperial":
        return ImperialLength(include=["ft", "mi"]), "ft"
    # Nautical miles through the imperial class: Bokeh's page script does not know the general
    # `CustomDimensional`, and a page holding one stays blank.
    return ImperialLength(
        basis={"nmi": (1, "nmi", "nautical mile")},
        ticks=[
            0.01,
            0.02,
            0.05,
            0.1,
            0.2,
            0.5,
            1,
            2,
            5,
            10,
            20,
            50,
            100,
            200,
            500,
            1000,
        ],
    ), "nmi"


def furniture_hook(items: Iterable[Furniture], crs: Any) -> Callable[[Any, Any], None]:
    """Return the HoloViews hook that draws these items on the Bokeh figure.

    Args:
        items: The items to draw. One this tier has no drawer for is skipped.
        crs: The map's display CRS.

    Returns:
        A hook, as `.opts(hooks=[...])` takes.
    """
    drawable = [item for item in items if item.kind in DRAWERS]

    def draw(plot: Any, _element: Any) -> None:
        """Add each item to the figure HoloViews has just built or updated."""
        # GeoViews draws points, lines and polygons on a Web Mercator axis whatever CRS they are handed over in; a
        # raster alone keeps the map's own.
        drawn_in = 3857 if getattr(plot, "geographic", False) else crs
        for item in drawable:
            DRAWERS[item.kind].add(plot.state, item, drawn_in)

    return draw
