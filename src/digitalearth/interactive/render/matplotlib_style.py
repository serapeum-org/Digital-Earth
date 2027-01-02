"""Carry a layer's style over to matplotlib, which draws a map under a projection and one saved as an image.

A layer is styled for the live map, in Bokeh's words. matplotlib has other words for some of them, measures a marker by
its area instead of its width, and has no counterpart for a few. HoloViews keeps the two sets apart, so what was asked
for one of them never reached the other, and a projected map came out in the engine's own colours.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from digitalearth.interactive.render.style_fold import allowed_options

__all__ = ["CarriedStyle", "ClassNames", "Paint", "drawn_by_matplotlib"]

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

    if value == "transparent":
        return (0.0, 0.0, 0.0, 0.0)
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
class Paint:
    """The colours of the shapes of a layer, given to them once they are drawn.

    matplotlib has one opacity for the fill and the outline of a shape, and HoloViews decides by itself which column
    colours an area. So both colours are settled on the drawn shapes.

    Attributes:
        fill: The colour of the fill. `None` keeps the one each shape was drawn in, such as that of its value.
        outline: The colour of the outline. `None` takes that of the fill.
        fill_alpha: How opaque the fill is.
        outline_alpha: How opaque the outline is.
    """

    fill: Any = None
    outline: Any = None
    fill_alpha: float = 1.0
    outline_alpha: float = 1.0

    @classmethod
    def of(cls, kind: str, asked: Mapping[str, Any], columns: set[str]) -> Any:
        """Read the colours of an element's shapes off its style.

        Args:
            kind: What the element is called.
            asked: The style of the live map.
            columns: The columns of the element, which a colour may name.

        Returns:
            The paint, or `None` for an element without an area, or one whose colours matplotlib draws as they are.
        """
        area = kind in ("Polygons", "Rectangles")
        needed = {"alpha", "fill_alpha", "fill_color", "line_alpha", "line_color"}
        if area:
            needed |= {"color", "visible"}
        if not (area or kind == "Points") or not needed & set(asked):
            return None
        whole = asked.get("alpha", 1.0) if asked.get("visible", True) else 0.0
        shares = asked.get("fill_alpha", whole), asked.get("line_alpha", whole)
        fill = asked.get("fill_color", asked.get("color"))
        outline = asked.get("line_color", "black" if area else None)
        flat = [
            None if isinstance(colour, str) and colour in columns else _colour(colour)
            for colour in (fill, outline)
        ]
        flat = [None if colour is _NOTHING else colour for colour in flat]
        told = all(isinstance(colour, (str, tuple, type(None))) for colour in flat)
        if not told or not all(isinstance(share, (int, float)) for share in shares):
            return None  # an opacity or a colour for each shape
        if not asked.get("visible", True):
            shares = 0.0, 0.0
        return cls(flat[0], flat[1], *shares)

    def apply(self, artist: Any) -> None:
        """Colour drawn shapes.

        Args:
            artist: The collection matplotlib drew for the layer. The colour bar beside it is drawn by now.
        """
        from matplotlib.colors import to_rgba

        values = artist.get_array()
        drawn = artist.get_facecolor() if values is None else artist.to_rgba(values)
        own = np.array(drawn if np.size(drawn) else to_rgba(_PLAIN), ndmin=2)
        fill = own if self.fill is None else np.array(to_rgba(self.fill), ndmin=2)
        line = (
            fill if self.outline is None else np.array(to_rgba(self.outline), ndmin=2)
        )
        faded = [1.0, 1.0, 1.0, self.fill_alpha], [1.0, 1.0, 1.0, self.outline_alpha]
        artist.set_array(None)  # else the colours of the values come back
        artist.set_facecolor(fill * faded[0])
        artist.set_edgecolor(line * faded[1])


@dataclass(frozen=True)
class ClassNames:
    """The names and the colours of a class raster, on the image that is drawn of it.

    Attributes:
        names: The classes.
        colors: The colour of each.
    """

    names: tuple[str, ...]
    colors: tuple[Any, ...]

    def __call__(self, plot: Any, element: Any) -> None:
        """Do nothing: as a HoloViews hook it only travels with the image, for the figure to be named by."""


@dataclass(frozen=True)
class CarriedStyle:
    """One element's style in matplotlib's words.

    Attributes:
        options: What to draw the element with.
        lost: The options that have no counterpart, by the name they were given.
        paint: The colours to give its shapes once they are drawn, if they need any.
    """

    options: Mapping[str, Any] = field(default_factory=dict)
    lost: tuple[str, ...] = ()
    paint: Paint | None = None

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
        kind = type(element).__name__
        asked = _set_on(element, "bokeh")
        known = _known(kind, "matplotlib")
        columns = {dimension.name for dimension in element.dimensions()}
        paint = Paint.of(kind, asked, columns)
        settled = _PAINTED if paint is not None else frozenset()
        if kind in ("Image", "QuadMesh"):
            asked = _with_faded_colours(asked)
        options: dict[str, Any] = {}
        lost = []
        for name, value in asked.items():
            if name in settled or name in _LIVE_ONLY:
                continue
            if name.startswith(_LIVE_FAMILIES):
                continue
            carried = _carry(name, value, known, columns)
            options.update(carried)
            if not carried:
                lost.append(name)
        for hook in asked.get("hooks") or []:
            # A hook that stands for options of the caller's says so; what it draws is Bokeh's.
            lost.extend(getattr(hook, "options", ()))
        return cls(options, tuple(lost), paint)


#: What a :class:`Paint` answers for. `color` is not among them: it may name the column a colour bar explains.
_PAINTED = frozenset(
    {"alpha", "fill_alpha", "fill_color", "line_alpha", "line_color", "visible"}
)


def _set_on(element: Any, backend: str) -> dict[str, Any]:
    """Return the options set on an element for one backend, without the defaults of the engine."""
    import holoviews as hv

    options: dict[str, Any] = {}
    for group in ("style", "plot"):
        given = hv.Store.lookup_options(backend, element, group, defaults=False)
        options.update(given.kwargs)
    return options


def _known(kind: str, backend: str) -> frozenset[str]:
    """Return every option a backend takes for a kind of element, none for one it does not have."""
    try:
        groups = allowed_options(kind, backend)
    except KeyError:
        return frozenset()
    return frozenset().union(*groups.values())


def _with_faded_colours(asked: Mapping[str, Any]) -> dict[str, Any]:
    """Return the style of a raster with its opacity in its colours.

    A cell that crosses the edge of the world is stretched over all of it, and masked. An `alpha` for the whole raster
    makes it opaque again, and it covers the map.

    Args:
        asked: The style of the live map.

    Returns:
        The style without an `alpha`, unless it is not a number or there is no colormap to put it into.
    """
    from holoviews.plotting.util import process_cmap
    from matplotlib.colors import to_rgba

    share, cmap = asked.get("alpha"), asked.get("cmap")
    if not isinstance(share, (int, float)) or (share < 1 and cmap is None):
        return dict(asked)
    style = {name: value for name, value in asked.items() if name != "alpha"}
    if share < 1:
        colors = process_cmap(cmap, None if isinstance(cmap, (list, tuple)) else 256)
        style["cmap"] = [to_rgba(color, share) for color in colors]
    return style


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


def _class_picture(stack: Any) -> tuple[Any, tuple[str, ...]]:
    """Return a stack of classes as the one image it stands for.

    matplotlib would mix the classes in colours of its own, and has no legend for them.

    Args:
        stack: The `hv.ImageStack` of a live map.

    Returns:
        An `hv.RGB` in the colours of the classes, which carries their names and the style of the stack, and the options
        an image does not take. The stack itself when its colours are not given one by one.
    """
    import holoviews as hv

    from digitalearth.interactive.builders.raster import blended

    asked = _set_on(stack, "bokeh")
    colors = asked.pop("cmap", None)
    names = [dimension.name for dimension in stack.vdims]
    if not isinstance(colors, (list, tuple)) or len(colors) != len(names):
        return stack, ()
    levels = [stack.dimension_values(name, flat=False) for name in names]
    edges = [stack.dimension_values(axis, expanded=False) for axis in (0, 1)]
    image = hv.RGB(
        (*edges, *blended(levels, colors)),
        kdims=stack.kdims,
        vdims=["R", "G", "B", "A"],
    )
    taken = _known("RGB", "bokeh")
    kept = {name: value for name, value in asked.items() if name in taken}
    named = ClassNames(tuple(names), tuple(colors))
    image = image.opts(**kept, backend="bokeh") if kept else image
    return image.opts(hooks=[named], backend="matplotlib"), tuple(set(asked) - taken)


class _Finish:
    """What is done on a figure once all of its layers and colour bars are drawn, as a HoloViews hook of the whole."""

    def __init__(self) -> None:
        """Start with nothing to do."""
        self._painted: list[tuple[Paint, Any]] = []
        self._classes: dict[ClassNames, str | None] = {}

    def paint(self, paint: Paint) -> Any:
        """Return the hook of a layer that has its shapes coloured at the end."""
        return lambda plot, _element: self._painted.append((paint, plot))

    def name(self, classes: ClassNames, title: str | None) -> None:
        """Have the classes of a raster named in the legend."""
        self._classes[classes] = title

    def __call__(self, plot: Any, _element: Any) -> None:
        """Colour the shapes, name the classes and settle the title."""
        for paint, layer in self._painted:
            paint.apply(layer.handles["artist"])
        self._painted.clear()
        axes = plot.handles["axis"]
        if self._classes:
            self._draw_legend(axes)
        if hasattr(axes, "projection"):
            # Left to itself, a title moves above the degree labels, which on some projections are nowhere. A saved
            # image is then cropped to the colour bar. The titles at the sides move too, even when they are empty.
            size = axes.title.get_fontsize()
            axes.set_title(axes.get_title(), y=1.0, fontsize=size)
            for side in ("left", "right"):
                axes.set_title(axes.get_title(side), loc=side, y=1.0)

    def _draw_legend(self, axes: Any) -> None:
        """Draw one legend of the classes and of what the legends on the map had."""
        from matplotlib.legend import Legend
        from matplotlib.patches import Patch

        handles: list[Any] = []
        labels: list[str] = []
        titles = [title for title in self._classes.values() if title]
        # HoloViews lists the legend of a layer twice, as the legend of the axes and as one more artist on them.
        for drawn in dict.fromkeys(axes.findobj(Legend)):
            handles.extend(drawn.legend_handles)
            labels.extend(text.get_text() for text in drawn.get_texts())
            drawn.remove()
        for classes in self._classes:
            for name, color in zip(classes.names, classes.colors, strict=True):
                handles.append(Patch(facecolor=color, edgecolor="black"))
                labels.append(name)
        title = titles[0] if titles else None
        axes.legend(handles, labels, title=title, loc="upper right")


class _Restyler:
    """Makes the copies of a figure's elements that matplotlib draws, and has it finished when they are drawn."""

    def __init__(self, finish: _Finish) -> None:
        """Start with nothing said.

        Args:
            finish: What is done on the figure at the end.
        """
        self._finish = finish
        self._said: set[str] = set()

    def restyle(self, element: Any) -> Any:
        """Return a copy of one element in matplotlib's words."""
        import holoviews as hv

        left_out: tuple[str, ...] = ()
        if isinstance(element, hv.ImageStack):
            element, left_out = _class_picture(element)
        carried = CarriedStyle.of(element)
        own = _set_on(element, "matplotlib")
        options = {**self._framing(element), **carried.options, **own}
        hooks = list(own.get("hooks") or [])
        lost = {*left_out, *carried.lost} - self._name_classes(element, hooks)
        self._tell(lost)
        if carried.paint is not None:
            hooks.append(self._finish.paint(carried.paint))
        if hooks:
            options["hooks"] = hooks
        return element.opts(clone=True, backend="matplotlib", **options)

    @staticmethod
    def _framing(element: Any) -> dict[str, Any]:
        """Return the option that has a map reach as far as a raster on it.

        GeoViews frames a map on its shapes alone when it has any, and would cut the raster to them.
        """
        import holoviews as hv

        from digitalearth.interactive.view.projection import _BASEMAP_RGB_GROUP

        raster = isinstance(element, (hv.Image, hv.QuadMesh, hv.RGB))
        framed = raster and element.group != _BASEMAP_RGB_GROUP
        return {"apply_ranges": True} if framed else {}

    def _name_classes(self, element: Any, hooks: list[Any]) -> set[str]:
        """Have the classes of a class raster named in the legend of the figure.

        Args:
            element: The layer.
            hooks: Its hooks for matplotlib, one of which says which classes it shows.

        Returns:
            The options this answers for, so that they are not reported as left out.
        """
        named = [hook for hook in hooks if isinstance(hook, ClassNames)]
        if not named:
            return set()
        asked = _set_on(element, "bokeh")
        if asked.get("show_legend") and asked.get("visible", True):
            title = (asked.get("legend_opts") or {}).get("title")
            self._finish.name(named[0], title)
        return {"legend_opts", "legend_position"}

    def _tell(self, lost: set[str]) -> None:
        """Name in the log what is left out, each option once.

        Not at the end: a layer that draws itself anew is only read when a frame of it is drawn.
        """
        from loguru import logger

        new = sorted(lost - self._said)
        if new:
            self._said.update(new)
            logger.warning(
                f"left out {new}: matplotlib draws this map, and has no such option"
            )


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

    hv.renderer("matplotlib")
    if isinstance(obj, (hv.DynamicMap, hv.HoloMap)):
        return obj.apply(drawn_by_matplotlib)
    finish = _Finish()
    drawn = obj.map(_Restyler(finish).restyle, [hv.Element])
    hooks = _set_on(drawn, "matplotlib").get("hooks") or []
    return drawn.opts(clone=True, backend="matplotlib", hooks=[*hooks, finish])
