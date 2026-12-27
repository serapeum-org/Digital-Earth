"""Carry a layer's style over to matplotlib, which draws a map under a projection and one saved as an image.

A layer is styled for the live map, in Bokeh's words. matplotlib has other words for some of them, measures a marker by
its area instead of its width, and has no counterpart for a few. HoloViews keeps the two sets apart, so what was asked
for one of them never reached the other, and a projected map came out in the engine's own colours.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from digitalearth.interactive.render.style_fold import allowed_options

__all__ = ["CarriedStyle", "drawn_by_matplotlib"]

#: What only a live figure has: its size in pixels, its tools, and how a glyph looks while it is picked. Asking for one
#: of these says nothing about a picture, so it is dropped without a word.
_LIVE_ONLY = frozenset(
    {
        "active_tools",
        "default_tools",
        "height",
        "hooks",
        "level",
        "max_height",
        "max_width",
        "min_height",
        "min_width",
        "projection",
        "responsive",
        "show_bounds",
        "sizing_mode",
        "toolbar",
        "tools",
        "width",
    }
)
#: The same for whole families of options.
_LIVE_FAMILIES = ("hover_", "muted", "nonselection_", "selection_")

#: The names matplotlib has for the markers and the dashes Bokeh knows by a word.
_MARKERS = {
    "circle": "o",
    "cross": "+",
    "diamond": "D",
    "inverted_triangle": "v",
    "square": "s",
    "star": "*",
    "triangle": "^",
    "x": "x",
}
_DASHES = {"dotdash": "dashdot"}


def _area(width: Any) -> Any:
    """Return the area of a marker from its width, given as a number or as the column that holds it."""
    import holoviews as hv

    return (hv.dim(width) if isinstance(width, str) else width) ** 2


def _dash(pattern: Any) -> Any:
    """Return a dash pattern as matplotlib writes it: a word, or the lengths after an offset."""
    if isinstance(pattern, (list, tuple)):
        return (0, tuple(pattern))
    return _DASHES.get(pattern, pattern)


def _points(size: Any) -> Any:
    """Return a font size such as `"10pt"` as a number."""
    text = str(size).removesuffix("pt")
    return float(text) if text.replace(".", "", 1).isdigit() else size


def _as_it_is(value: Any) -> Any:
    """Return a value both engines read alike."""
    return value


#: Bokeh's name for an option, the names matplotlib may have for it, and what becomes of the value. The first name the
#: element takes is used.
_COUNTERPARTS: Mapping[str, tuple[tuple[str, ...], Callable[[Any], Any]]] = {
    "size": (("s",), _area),
    "node_size": (("node_size",), _area),
    "marker": (("marker",), lambda name: _MARKERS.get(name, name)),
    "node_marker": (("node_marker",), lambda name: _MARKERS.get(name, name)),
    "line_width": (("linewidth", "linewidths"), _as_it_is),
    "line_color": (("edgecolor", "edgecolors", "color"), _as_it_is),
    "line_dash": (("linestyle",), _dash),
    "fill_color": (("facecolor", "facecolors"), _as_it_is),
    "edge_line_width": (("edge_linewidth",), _as_it_is),
    "edge_line_color": (("edge_color",), _as_it_is),
    "node_fill_color": (("node_facecolors",), _as_it_is),
    "node_line_color": (("node_edgecolors",), _as_it_is),
    "text_color": (("color",), _as_it_is),
    "text_alpha": (("alpha",), _as_it_is),
    "text_font": (("family",), _as_it_is),
    "text_font_size": (("size", "fontsize"), _points),
    "text_align": (("horizontalalignment",), _as_it_is),
    "text_baseline": (
        ("verticalalignment",),
        lambda line: "center" if line == "middle" else line,
    ),
    "angle": (("rotation",), _as_it_is),
}


@dataclass(frozen=True)
class CarriedStyle:
    """One element's style in matplotlib's words.

    Attributes:
        options: What to draw the element with.
        lost: The options that have no counterpart, by the name they were given.
    """

    options: Mapping[str, Any] = field(default_factory=dict)
    lost: tuple[str, ...] = ()

    @classmethod
    def of(cls, element: Any) -> "CarriedStyle":
        """Translate the options set on an element for the live map.

        Args:
            element: A HoloViews or GeoViews element.

        Returns:
            Its style, without what only a live figure has. The defaults of the engine are not part of it.

        Examples:
            - A marker is measured by its area, and has no tooltip:
                ```python
                >>> import holoviews as hv
                >>> from digitalearth.interactive.render.matplotlib_style import CarriedStyle
                >>> _ = hv.renderer("bokeh")
                >>> dots = hv.Points([(0, 0)]).opts(color="red", size=4, tools=["hover"], backend="bokeh")
                >>> dict(CarriedStyle.of(dots).options)
                {'color': 'red', 's': 16}

                ```
        """
        import holoviews as hv

        asked: dict[str, Any] = {}
        for group in ("style", "plot"):
            given = hv.Store.lookup_options("bokeh", element, group, defaults=False)
            asked.update(given.kwargs)
        try:
            groups = allowed_options(type(element).__name__, "matplotlib")
        except KeyError:
            groups = {}  # an element only the live map has
        known: frozenset[str] = frozenset().union(*groups.values())
        options: dict[str, Any] = {}
        lost = []
        for name, value in asked.items():
            if name in _LIVE_ONLY or name.startswith(_LIVE_FAMILIES):
                continue
            carried = _carry(name, value, known)
            if carried:
                options.update(carried)
            else:
                lost.append(name)
        for hook in asked.get("hooks") or []:
            # A hook that stands for options of the caller's says so; what it draws is Bokeh's.
            lost.extend(getattr(hook, "options", ()))
        return cls(options, tuple(lost))


def _carry(name: str, value: Any, known: frozenset[str]) -> dict[str, Any]:
    """Translate one option.

    Args:
        name: Its name on the live map.
        value: Its value.
        known: The options matplotlib takes for the element.

    Returns:
        What to set instead, or an empty dict for an option without a counterpart.
    """
    if name == "visible" and not value and name not in known:
        return {"alpha": 0.0} if "alpha" in known else {}
    if name in ("fill_alpha", "line_alpha"):
        # matplotlib fades a whole shape at once. Bokeh's way of drawing an outline alone does carry over.
        if name == "fill_alpha" and value == 0 and "facecolor" in known:
            return {"facecolor": "none"}
        return {"alpha": value} if "alpha" in known else {}
    if name == "legend_opts":
        return {name: {key: value[key] for key in ("title",) if key in value}}
    names, translate = _COUNTERPARTS.get(name, ((name,), _as_it_is))
    return next(({other: translate(value)} for other in names if other in known), {})


def drawn_by_matplotlib(obj: Any) -> Any:
    """Return a composed figure with every layer's style carried over to matplotlib.

    What has no counterpart is named in the log, once for each option.

    Args:
        obj: The figure, styled for the live map.

    Returns:
        The same figure of restyled copies, so that the map keeps its own layers as they are. An option set for
        matplotlib on a caller's own element is kept.
    """
    import holoviews as hv
    from loguru import logger

    said: set[str] = set()

    def restyle(element: Any) -> Any:
        """Return a copy of one element in matplotlib's words."""
        carried = CarriedStyle.of(element)
        lost = sorted(set(carried.lost) - said)
        if lost:
            # Here rather than at the end: a layer that draws itself anew is only read when a frame is drawn.
            said.update(lost)
            logger.warning(
                f"left out {lost}: matplotlib draws this map, and has no such option"
            )
        own: dict[str, Any] = {}
        for group in ("style", "plot"):
            given = hv.Store.lookup_options(
                "matplotlib", element, group, defaults=False
            )
            own.update(given.kwargs)
        options = {**carried.options, **own}
        if not options:
            return element
        return element.opts(clone=True, backend="matplotlib", **options)

    hv.renderer("matplotlib")
    return obj.map(restyle, [hv.Element])
