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

#: What a translation answers for a value matplotlib has nothing like.
_NOTHING = object()

#: Options both engines know by name and fill with settings of their own.
_OTHER_SETTINGS = frozenset({"backend_opts", "gridstyle", "legend_opts"})

#: The colour both engines draw a shape in when nobody asked for one.
_PLAIN = "#30a2da"

#: The markers and dashes Bokeh knows by a word, as matplotlib writes them.
_MARKERS: Mapping[str, Any] = {
    "asterisk": (6, 2, 0),
    "circle": "o",
    "cross": "+",
    "dash": "_",
    "diamond": "D",
    "dot": ".",
    "hex": "H",
    "inverted_triangle": "v",
    "plus": "P",
    "square": "s",
    "star": "*",
    "triangle": "^",
    "y": "1",
}
_DASHES = {"dotdash": "dashdot"}


def _as_it_is(value: Any) -> Any:
    """Return a value both engines read alike."""
    return value


def _area(width: Any) -> Any:
    """Return the area of a marker from its width, given as a number or as the column that holds it."""
    import holoviews as hv

    return (hv.dim(width) if isinstance(width, str) else width) ** 2


def _marker(name: Any) -> Any:
    """Return a marker by the name matplotlib has for it."""
    from matplotlib.markers import MarkerStyle

    translated = _MARKERS.get(name, name)
    known = isinstance(translated, tuple) or translated in MarkerStyle.markers
    return translated if known else _NOTHING


def _dash(pattern: Any) -> Any:
    """Return a dash pattern as matplotlib writes it: a word, or the lengths after an offset."""
    if isinstance(pattern, str):
        word = _DASHES.get(pattern, pattern)
        if word in ("solid", "dashed", "dotted", "dashdot"):
            return word
        lengths = pattern.split()
        if not lengths or not all(length.isdigit() for length in lengths):
            return _NOTHING
        pattern = [float(length) for length in lengths]
    return (0, tuple(pattern))


def _points(size: Any) -> Any:
    """Return a font size such as `"10pt"` as a number, or each of several."""
    if isinstance(size, Mapping):
        return {part: _points(one) for part, one in size.items()}
    text = str(size).removesuffix("pt")
    return float(text) if text.replace(".", "", 1).isdigit() else size


def _colour(value: Any) -> Any:
    """Return a colour matplotlib can read. Bokeh reads the ones of a style sheet as well."""
    from matplotlib.colors import is_color_like

    if not isinstance(value, str) or is_color_like(value):
        return value
    kind, _, numbers = value.removesuffix(")").partition("(")
    parts = [part for part in numbers.replace(",", " ").split() if part != "/"]
    if kind not in ("rgb", "rgba") or len(parts) not in (3, 4):
        return _NOTHING
    try:
        red, green, blue, *alpha = (float(part) for part in parts)
    except ValueError:
        return _NOTHING
    return (red / 255, green / 255, blue / 255, *alpha)


def _ticks(settings: Any) -> Any:
    """Return where a colour bar is ticked, from the settings of Bokeh's bar when they say nothing else."""
    ticker = settings.get("ticker") if set(settings) == {"ticker"} else None
    ticks = getattr(ticker, "ticks", None)
    return _NOTHING if ticks is None else [float(tick) for tick in ticks]


#: Bokeh's name for an option, the names matplotlib may have for it, and what becomes of the value. The first name the
#: element takes is used.
_COUNTERPARTS: Mapping[str, tuple[tuple[str, ...], Callable[[Any], Any]]] = {
    "size": (("s",), _area),
    "node_size": (("node_size",), _area),
    "marker": (("marker",), _marker),
    "node_marker": (("node_marker",), _marker),
    "color": (("color",), _colour),
    "bgcolor": (("bgcolor",), _colour),
    "fontsize": (("fontsize",), _points),
    "colorbar_opts": (("cbar_ticks",), _ticks),
    "line_width": (("linewidth", "linewidths"), _as_it_is),
    "line_color": (("edgecolor", "edgecolors", "color"), _colour),
    "line_alpha": (("alpha",), _as_it_is),
    "line_dash": (("linestyle",), _dash),
    "fill_color": (("facecolor", "facecolors"), _colour),
    "fill_alpha": (("alpha",), _as_it_is),
    "edge_color": (("edge_color",), _colour),
    "edge_line_width": (("edge_linewidth",), _as_it_is),
    "edge_line_color": (("edge_color",), _colour),
    "edge_line_alpha": (("edge_alpha",), _as_it_is),
    "node_color": (("node_color",), _colour),
    "node_fill_color": (("node_facecolors",), _colour),
    "node_fill_alpha": (("node_alpha",), _as_it_is),
    "node_line_color": (("node_edgecolors",), _colour),
    "text_color": (("color",), _colour),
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
        columns = {dimension.name for dimension in element.dimensions()}
        options = _fill_and_outline(type(element).__name__, asked, columns)
        settled = _FILL_AND_OUTLINE if options else frozenset()
        lost = []
        for name, value in asked.items():
            if name in _LIVE_ONLY or name.startswith(_LIVE_FAMILIES):
                continue
            carried = _carry(name, value, known, columns)
            if not carried:
                lost.append(name)
            elif name not in settled:
                options.update(carried)
        for hook in asked.get("hooks") or []:
            # A hook that stands for options of the caller's says so; what it draws is Bokeh's.
            lost.extend(getattr(hook, "options", ()))
        return cls(options, tuple(lost))


#: What :func:`_fill_and_outline` answers for all at once.
_FILL_AND_OUTLINE = frozenset(
    {"alpha", "cmap", "color", "fill_alpha", "fill_color", "line_alpha", "line_color"}
)


def _fill_and_outline(
    kind: str, asked: Mapping[str, Any], columns: set[str]
) -> dict[str, Any]:
    """Return the colours of a shape whose fill and outline are not equally opaque.

    matplotlib's `alpha` fades both, so the opacity of each goes into its colour.

    Args:
        kind: What the element is called.
        asked: The style of the live map.
        columns: The columns of the element, which a colour may name.

    Returns:
        The options, or an empty dict for an element without an area, or with one opacity for all of it.
    """
    from matplotlib.colors import to_rgba

    if kind not in ("Points", "Polygons", "Rectangles"):
        return {}
    if not {"fill_alpha", "line_alpha"} & set(asked):
        return {}
    whole = asked.get("alpha", 1.0)
    fill, line = asked.get("fill_alpha", whole), asked.get("line_alpha", whole)
    colour = _colour(asked.get("fill_color", asked.get("color", _PLAIN)))
    outline = _colour(asked.get("line_color", colour if kind == "Points" else "black"))
    if not all(isinstance(share, (int, float)) for share in (fill, line)):
        return {}
    many = "s" if kind == "Points" else ""
    options: dict[str, Any] = {}
    if isinstance(outline, str) and outline in columns:
        options[f"edgecolor{many}"] = outline
    elif outline is not _NOTHING:
        options[f"edgecolor{many}"] = to_rgba(outline, line)
    if isinstance(asked.get("color"), str) and asked["color"] in columns:
        options["color"] = asked["color"]
        options["cmap"] = _faded(asked.get("cmap", "viridis"), fill)
    elif colour is not _NOTHING:
        options[f"facecolor{many}"] = to_rgba(colour, fill)
    return options


def _faded(cmap: Any, share: float) -> Any:
    """Return a colormap whose colours are `share` opaque, in the form it was given in.

    Args:
        cmap: Its name, a list of colours, or a colour for each category.
        share: The opacity, from 0 to 1.

    Returns:
        A list of colours, or a colour for each category.
    """
    from matplotlib.colors import to_rgba

    from digitalearth.base.symbology import sample_cmap

    if isinstance(cmap, Mapping):
        return {category: to_rgba(color, share) for category, color in cmap.items()}
    colors = cmap if isinstance(cmap, (list, tuple)) else sample_cmap(cmap, 256)
    return [to_rgba(color, share) for color in colors]


def _carry(
    name: str, value: Any, known: frozenset[str], columns: set[str]
) -> dict[str, Any]:
    """Translate one option.

    Args:
        name: Its name on the live map.
        value: Its value.
        known: The options matplotlib takes for the element.
        columns: The columns of the element, which a value may name.

    Returns:
        What to set instead, or an empty dict for an option without a counterpart.
    """
    if name == "visible" and not value and name not in known:
        return {"alpha": 0.0} if "alpha" in known else {}
    if name in _OTHER_SETTINGS or type(value).__module__.startswith("bokeh."):
        return {}
    names, translate = _COUNTERPARTS.get(name, ((name,), _as_it_is))
    if isinstance(value, str) and value in columns and translate is _colour:
        translate = _as_it_is
    translated = translate(value)
    if translated is _NOTHING:
        return {}
    return next(({other: translated} for other in names if other in known), {})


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

    from digitalearth.interactive.builders.raster import class_picture

    said: set[str] = set()

    def restyle(element: Any) -> Any:
        """Return a copy of one element in matplotlib's words."""
        if isinstance(element, hv.ImageStack):
            element = class_picture(element)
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
