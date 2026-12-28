"""What the page tells Python, and who is told.

A map is drawn on a new widget every time it is rendered, so a callback cannot belong to a widget: running the cell
again would lose it. :class:`MapEvents` belongs to the map. It holds the callbacks and listens to each widget the map is
drawn on.
"""

from collections.abc import Callable, Mapping
from functools import partial
from typing import Any

from loguru import logger

from digitalearth.base.spec import Bounds, Viewport

__all__ = [
    "MapEvents",
    "box_from_state",
    "past_the_date_line",
    "view_from_state",
    "whole_turns",
]

#: The CRS the browser reports positions in.
_BROWSER_CRS = 4326


def whole_turns(longitude: float) -> float:
    """Return how far a longitude is past the one world it names, in degrees.

    A map that shows the world more than once counts on past the date line, so the place at 174 W is 186 in the copy to
    the east.

    Args:
        longitude: The longitude the browser reports.

    Returns:
        A multiple of 360 to take off. Zero from -180 to 180, both ends included.

    Examples:
        - The same place, one copy to the east:
            ```python
            >>> from digitalearth.web.interaction.events import whole_turns
            >>> 186.0 - whole_turns(186.0)
            -174.0
            >>> whole_turns(180.0)
            0.0

            ```
    """
    if -180 <= longitude <= 180:
        return 0.0
    return 360.0 * ((longitude + 180) // 360)


def past_the_date_line(bounds: Bounds) -> bool:
    """Return whether a box in degrees reaches past 180 degrees east or west.

    Args:
        bounds: The box.

    Returns:
        `True` when it does, so that it is no rectangle on the one world.

    Examples:
        - Two views of Fiji, of which one has the date line in it:
            ```python
            >>> from digitalearth.base.spec import Bounds
            >>> from digitalearth.web.interaction.events import past_the_date_line
            >>> past_the_date_line(Bounds(177, -19, 179, -17, crs=4326))
            False
            >>> past_the_date_line(Bounds(179, -19, 181, -17, crs=4326))
            True

            ```
    """
    west, _, east, _ = bounds.as_bbox()
    return west < -180 or east > 180


def box_from_state(state: Mapping[str, Any] | None) -> Bounds | None:
    """Read the box the browser reports, also when the date line runs through it.

    Args:
        state: The widget's `view_state`: its center and its bounds as MapLibre writes them.

    Returns:
        The box in EPSG:4326, counted from the world its center is on, so that a side can lie past 180 degrees. `None`
        when none was reported, or it goes round the world.

    Examples:
        - A view of two degrees at each side of the date line:
            ```python
            >>> from digitalearth.web.interaction.events import box_from_state
            >>> corners = {"_sw": {"lng": 178.0, "lat": -20.0}, "_ne": {"lng": 182.0, "lat": -15.0}}
            >>> box_from_state({"center": {"lng": 180.0, "lat": -17.5}, "bounds": corners}).as_bbox()
            [178.0, -20.0, 182.0, -15.0]

            ```
    """
    center = (state or {}).get("center")
    corners = (state or {}).get("bounds") or {}
    if not center or "_sw" not in corners or "_ne" not in corners:
        return None
    south_west, north_east = corners["_sw"], corners["_ne"]
    turns = whole_turns(center["lng"])
    west, east = south_west["lng"] - turns, north_east["lng"] - turns
    if not 0 < east - west <= 360:
        return None
    return Bounds(west, south_west["lat"], east, north_east["lat"], crs=_BROWSER_CRS)


def view_from_state(state: Mapping[str, Any] | None) -> Viewport | None:
    """Read the view the browser reports as the value the rest of the package uses.

    Args:
        state: The widget's `view_state`: its center, zoom and bounds as MapLibre writes them.

    Returns:
        The view in EPSG:4326, or `None` when the map has not been on screen. The bounds are left out when they are
        not a rectangle on one world, which is what a map zoomed out past a full turn reports.
    """
    center = (state or {}).get("center")
    if not state or not center:
        return None
    turns = whole_turns(center["lng"])
    bounds = box_from_state(state)
    if bounds is not None and past_the_date_line(bounds):
        bounds = None
    return Viewport(
        _BROWSER_CRS,
        bounds=bounds,
        center=(center["lng"] - turns, center["lat"]),
        zoom=state.get("zoom"),
    )


class MapEvents:
    """The callbacks of one map, by the event they wait for.

    Examples:
        - A callback is told until it is taken off:
            ```python
            >>> from digitalearth.web.interaction.events import MapEvents
            >>> events, seen = MapEvents(), []
            >>> events.subscribe("click", lambda lon, lat: seen.append((lon, lat)))
            >>> events.emit("click", 4.9, 52.4)
            >>> seen
            [(4.9, 52.4)]

            ```
    """

    def __init__(self) -> None:
        """Start with nobody listening."""
        self._callbacks: dict[str, list[Callable[..., Any]]] = {}

    def subscribe(self, event: str, callback: Callable[..., Any]) -> None:
        """Tell a callback about every event of one kind from now on.

        Args:
            event: The kind of event.
            callback: What to call. Subscribing it twice tells it once.

        Raises:
            TypeError: when `callback` cannot be called.
        """
        if not callable(callback):
            raise TypeError(
                f"a map callback must be callable; got {type(callback).__name__}"
            )
        listening = self._callbacks.setdefault(event, [])
        if callback not in listening:
            listening.append(callback)

    def unsubscribe(self, callback: Callable[..., Any]) -> bool:
        """Stop telling a callback about anything.

        Args:
            callback: The callback, as it was subscribed.

        Returns:
            Whether it had been listening.
        """
        listening = [held for held in self._callbacks.values() if callback in held]
        for held in listening:
            held.remove(callback)
        return bool(listening)

    def emit(self, event: str, *details: Any) -> None:
        """Tell everyone who waits for an event that it happened.

        An error in one callback is logged and the others are still told. It would otherwise vanish: a notebook runs
        this outside any cell, so there is nowhere for it to be shown.

        Args:
            event: The kind of event.
            *details: What each callback is called with.
        """
        for callback in tuple(self._callbacks.get(event, ())):
            try:
                callback(*details)
            except Exception:
                logger.exception(f"a map {event!r} callback failed")

    def bind(
        self, widget: Any, rows: Callable[[str, list[int]], list[int]] | None = None
    ) -> None:
        """Listen to one widget the map is drawn on.

        Args:
            widget: The widget, whose `clicked`, `view_state` and `selected` the browser writes.
            rows: Turns a layer and the numbers its features have on the page into rows of the caller's data. `None`
                passes the numbers on.
        """
        widget.observe(self._clicked, names="clicked")
        widget.observe(self._moved, names="view_state")
        if widget.has_trait("selected"):
            widget.observe(partial(self._selected, rows), names="selected")

    def _selected(
        self,
        rows: Callable[[str, list[int]], list[int]] | None,
        change: Mapping[str, Any],
    ) -> None:
        """Pass on a new selection, to those who asked about a layer in which it changed.

        Args:
            rows: As :meth:`bind` was given it.
            change: The widget's change, whose new value holds the numbers by layer and the box, if one was dragged.
        """
        before = (change.get("old") or {}).get("selected") or {}
        for layer_id, numbers in (change["new"].get("selected") or {}).items():
            if numbers != before.get(layer_id, []):
                self.emit(
                    f"select:{layer_id}", rows(layer_id, numbers) if rows else numbers
                )
        box = change["new"].get("bounds")
        if box:
            west, south, east, north = box
            turns = whole_turns(west)
            self.emit("box", (west - turns, south, east - turns, north))

    def _clicked(self, change: Mapping[str, Any]) -> None:
        """Pass on a click.

        Args:
            change: The widget's change, whose new value is the position.
        """
        position = change["new"]
        if position:
            lon = position["lng"]
            self.emit("click", lon - whole_turns(lon), position["lat"])

    def _moved(self, change: Mapping[str, Any]) -> None:
        """Pass on a new view.

        Args:
            change: The widget's change, whose new value is the reported view.
        """
        view = view_from_state(change["new"])
        if view is not None:
            self.emit("view", view)
