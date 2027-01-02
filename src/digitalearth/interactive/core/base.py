"""InteractiveMapBase — the core HoloViz plumbing the interactive capability mixins build on.

``InteractiveMapBase`` owns the layer registry — what the map draws, described as layers, sources and a view
(``figure_spec``), and the HoloViews elements those descriptions were drawn into, in draw order — the display-CRS
reproject-through-pyramids plumbing, and the render/save/show lifecycle. Capability mixins (raster, vector,
big-data, temporal, decoration, interaction, projection, animation, dashboard) live in sibling modules and add
``field()`` / ``points()`` / … builder methods that call ``self.add_layer(...)``; the public
:class:`digitalearth.interactive.map.InteractiveMap` composes the base with those mixins — exactly mirroring the
2-D ``Map(GeoLayerBase, RasterMixin, …)`` and 3-D ``Scene3D(Scene3DBase, TerrainMixin, …)`` patterns.

HoloViz is a **renderer, not a GIS engine**: elements are built from pyramids-sourced numpy / GeoDataFrames
(never xarray/rasterio/cartopy — see the tier's HARD RULE, enforced by ``tests/test_no_competitor_imports.py``).
All CRS/reproject work happens upstream in pyramids (``Dataset.spatial.to_crs``) *before* an element is built, so the
elements are already in the display CRS (default EPSG:3857 — the only CRS Bokeh tiles render).

Unlike the 3-D tier, the engine import is **lazy**: ``import digitalearth.interactive`` works without the
``interactive`` extra installed; only calling a builder/render method raises an actionable ``ImportError``.
"""

import html
import re
from collections.abc import Callable, Mapping
from copy import copy
from dataclasses import dataclass
from dataclasses import replace as replace_fields
from functools import reduce, wraps
from operator import mul
from pathlib import Path
from typing import Any, Self

from loguru import logger

from digitalearth.base.bigdata import (
    DEFAULT_BIG_DATA_THRESHOLD,
    validate_big_data_threshold,
)
from digitalearth.base.crs import OffLimbError, is_geographic, is_web_mercator
from digitalearth.base.custom import MissingObject, custom_kind
from digitalearth.base.display import (
    auto_cmap,
    needs_reproject,
    to_display_source,
)
from digitalearth.base.registry import (
    OBJECT_SCHEME,
    forget_namespace,
    forget_object,
    kind_info,
    object_namespace,
)
from digitalearth.base.rowfilter import RowFilter, filter_from_expression
from digitalearth.base.sources import get_source
from digitalearth.base.sources.source import Source
from digitalearth.base.spec import (
    DEFAULT_BAND,
    DataRef,
    Encoding,
    FigureSpec,
    Furniture,
    LayerSpec,
    LayerTree,
    PanelSpec,
    Symbology,
    Viewport,
    free_layer_id,
)
from digitalearth.base.spec._serial import thawed_value, travels_in_a_figure
from digitalearth.base.spec.bounds import same_crs
from digitalearth.base.spec.layer import layer_name
from digitalearth.base.symbology import cmap_name
from digitalearth.interactive.capabilities import CAPABILITIES

# `DEFAULT_BIG_DATA_THRESHOLD` is imported above rather than declared here: the row/face count above which a
# vector builder auto-routes to its tier's big-data renderer (#250) lives in `digitalearth.base.bigdata`, so
# this tier and the web tier cut over at the same size. One number for the whole tier either way: the map
# carries it as an attribute, and every big-data builder takes a per-call override of the same name, so a map
# configured once keeps the setting for every later layer. It stays importable from this module because that
# is where this tier's callers and tests already reach for it.

#: The id of the one panel this tier draws into. A map is a single view; the constant is named so a
#: reader of `figure_spec` sees the same panel id every tier writes.
PANEL_ID: str = "main"

#: Extra pixels added to the inline ``<iframe>``'s height over the map's own (#644), so the Bokeh toolbar and
#: axis labels around the ``height``-px plot frame are not clipped by the iframe's fixed box.
_IFRAME_TOOLBAR_HEADROOM: int = 60

#: Where a script or a link starts in a page.
_HEAD_TAG = re.compile(r"<(script|link)\b", re.IGNORECASE)

#: Pixels the frame gets beside the map: the page's own margin, which otherwise cuts the toolbar off.
_IFRAME_SIDE_HEADROOM = 24

#: Dots per inch of the picture a notebook shows of a map with a projection.
_PICTURE_DPI = 110

#: The file suffixes matplotlib writes as vector art. `save()` refuses them, because this tier declares
#: `export_vector` absent and the static tier declares it as its own alone — and HoloViews' matplotlib
#: fallback, which the raster suffixes ride, would otherwise write all three (review L3). `.eps` and `.ps`
#: are not here: HoloViews' matplotlib renderer refuses those itself, naming the formats it takes.
VECTOR_SUFFIXES: frozenset = frozenset({".svg", ".pdf", ".pgf"})

#: The pip extra / pixi env that provides the HoloViz engine, quoted in the lazy-import error.
_INSTALL_HINT = (
    "the interactive tier needs the HoloViz stack (geoviews/holoviews/datashader/panel). "
    "Install it with `pip install 'digitalearth[interactive]'` "
    "(or, in this repo, `pixi install -e interactive`)."
)


def _new_renderer(interactive_map: Any) -> Any:
    """Return the renderer a map draws through.

    Imported here rather than at module scope: :mod:`digitalearth.interactive.render.renderer` resolves its
    drawers from the builder modules, and every one of those imports this module, so a top-level import
    would close a cycle.

    Args:
        interactive_map: The map the renderer serves.

    Returns:
        A :class:`~digitalearth.interactive.render.renderer.Renderer` bound to it.
    """
    from digitalearth.interactive.render.renderer import Renderer

    return Renderer(interactive_map)


def _load_engine() -> None:
    """Load what draws an interactive map or chart, and into the notebook too when there is one.

    Asking HoloViews for its Bokeh renderer is enough outside a notebook. Inside one it marks the cell as one that has
    the scripts, without loading them, and the first map of the notebook stays blank. So there its extension is loaded,
    once for each session.
    """
    import holoviews as hv

    if "bokeh" in hv.Store.renderers:
        return
    try:
        from IPython import get_ipython
    except ImportError:
        notebook = False
    else:
        notebook = hasattr(get_ipython(), "kernel")
    if not notebook:
        hv.renderer("bokeh")
        return
    chosen = hv.Store.current_backend
    chosen = chosen if chosen in hv.Store.renderers else "bokeh"
    hv.extension("bokeh", logo=False)
    hv.Store.set_current_backend(chosen)


def _require_holoviz() -> tuple:
    """Import and return ``(geoviews, holoviews)``, raising an actionable error when absent.

    The single lazy-import choke point every engine-touching method calls first, so that
    ``import digitalearth.interactive`` itself never needs the optional ``interactive`` extra.

    Returns:
        tuple: the imported ``(geoviews, holoviews)`` modules.

    Raises:
        ImportError: when the HoloViz stack is not installed, with the install command in the message.
    """
    try:
        import geoviews as gv
        import holoviews as hv
    except ImportError as err:
        raise ImportError(_INSTALL_HINT) from err
    _load_engine()  # which also makes the options of backend="bokeh" known
    return gv, hv


def _is_hover(tool: Any) -> bool:
    """Whether a Bokeh tool, given by name or as an object, is the hover tool.

    Args:
        tool: A tool as HoloViews' `tools=` takes it.

    Returns:
        `True` for `"hover"` and for a `HoverTool`.
    """
    return tool == "hover" or type(tool).__name__ == "HoverTool"


def joined_tools(default: Any, asked: Any) -> list:
    """Return the tools a layer is drawn with: the builder's own and the caller's.

    Args:
        default: The tools the builder gives every layer of its kind.
        asked: The tools the caller passed, by name or as Bokeh tool objects; a string is one tool.

    Returns:
        Both, without repeats, the builder's first. A hover tool of the caller's replaces the builder's,
        because two of them would show two tooltips.

    Examples:
        - A tool the caller names joins the default:
            ```python
            >>> from digitalearth.interactive.core.base import joined_tools
            >>> joined_tools(["hover"], ["tap"])
            ['hover', 'tap']

            ```
        - Naming the default again does not repeat it:
            ```python
            >>> from digitalearth.interactive.core.base import joined_tools
            >>> joined_tools(["hover"], ["hover", "tap"])
            ['hover', 'tap']

            ```
    """
    asked = [asked] if isinstance(asked, str) else list(asked or ())
    if any(_is_hover(tool) for tool in asked):
        default = [tool for tool in default or () if not _is_hover(tool)]
    return list(dict.fromkeys([*(default or ()), *asked]))


def _epsg_of(crs: Any) -> int | None:
    """Return the EPSG code a GeoViews element's ``crs`` resolves to, or ``None`` when it does not (IN-16).

    A GeoViews element carries a cartopy projection. The clear-cut case — a projection that *is* a known
    EPSG code — resolves through its ``to_epsg()``; a bare ``PlateCarree`` or a custom projection resolves to
    no code, and the guard that reads this stays silent for it rather than guess a mismatch (pyproj is a
    forbidden GIS competitor here — :mod:`tests.test_no_competitor_imports` — so there is deliberately no
    deeper resolver). GeoViews' own ``find_crs`` still refuses a genuinely incompatible overlay at render
    time, so the unresolved case loses nothing but the early, clearer message.

    Args:
        crs: A cartopy CRS read off an element's ``crs`` attribute.

    Returns:
        The EPSG integer, or ``None`` when the CRS resolves to none.
    """
    to_epsg = getattr(crs, "to_epsg", None)
    if not callable(to_epsg):
        return None
    try:
        code = to_epsg()
    except (
        Exception
    ):  # pragma: no cover - a CRS whose to_epsg raises is treated as unresolved
        return None
    return int(code) if code else None


def _masked_to_nan(values: Any) -> Any:
    """Return ``values`` as a float array with masked/nodata cells as ``NaN``.

    HoloViews/Bokeh render ``NaN`` cells transparent, which is the tier's NoData contract
    (pyramids hands rasters over as masked arrays).

    Args:
        values: A numpy (possibly masked) array.

    Returns:
        numpy.ndarray: a plain float array, masked entries filled with ``NaN``.
    """
    import numpy as np

    if np.ma.isMaskedArray(values):
        return values.astype(float).filled(np.nan)
    return np.asarray(values)


def _overlaid(element: Any) -> Any:
    """Return one element as an overlay of itself, which carries map-wide options without touching its own."""
    _, hv = _require_holoviz()
    return element if isinstance(element, hv.Overlay) else hv.Overlay([element])


#: Edges no coordinate of a projected CRS reaches, in the order west, east, south, north.
_ANYWHERE = (-1e9, 1e9, -1e9, 1e9)


def free_axes(columns: Any, wanted: tuple[str, str] = ("x", "y")) -> list[str]:
    """Return names for the two axes of an element that no column of its table has.

    The engine takes a column with the name of an axis for the coordinates.

    Args:
        columns: The columns of the table.
        wanted: The names to use when they are free.

    Returns:
        The names, with an underscore for each time they were taken.

    Examples:
        - A table that already has an `x`:
            ```python
            >>> from digitalearth.interactive.core.base import free_axes
            >>> free_axes(["id", "x"])
            ['x_', 'y']

            ```
    """
    names = []
    for name in wanted:
        while name in columns:
            name += "_"
        names.append(name)
    return names


def _show_axes(plot: Any, _element: Any) -> None:
    """Show the axes and the outline of a drawn map, as a HoloViews hook.

    GeoViews hides both on a map in a projected CRS other than Web Mercator.
    """
    figure = plot.state
    figure.outline_line_alpha = 1.0
    for axis in (*figure.xaxis, *figure.yaxis):
        axis.visible = True


def _without_remote(page: str) -> str:
    """Return a page without the scripts and links that point at another server.

    A script is stepped over whole, so that nothing *inside* one is taken for a tag: Bokeh's and deck.gl's own code
    hold both words in their messages.

    Args:
        page: The HTML.

    Returns:
        The page with every other tag as it was.
    """
    # Only the letters of ASCII, so that each stays at its place.
    lower = page.translate({code: code + 32 for code in range(65, 91)})
    kept, at = [], 0
    while (tag := _HEAD_TAG.search(page, at)) is not None:
        end = page.index(">", tag.end()) + 1
        attributes = page[tag.end() : end]
        if tag[1].lower() == "script":
            end = page.index(">", lower.index("</script", end)) + 1
        kept.append(page[at : tag.start()])
        if not re.search(r"\b(?:src|href)=[\"']https?://", attributes):
            kept.append(page[tag.start() : end])
        at = end
    return "".join([*kept, page[at:]])


def _without_panel_style(found: re.Match) -> str:
    """Return a style sheet of Panel's as an empty one, and any other address as it is."""
    return '"url":"data:text/css,"' if ".css" in found[0] else found[0]


def _skips_off_limb(builder: Callable) -> Callable:
    """Wrap a layer builder so data the display CRS cannot place skips the layer instead of raising (#257).

    The cross-tier rule: a layer whose data lands nowhere in the display CRS is **skipped with a warning
    naming the layer**, and the rest of the map still renders — unless the map was built with
    ``strict=True``, in which case the :class:`~digitalearth.base.crs.OffLimbError` propagates. The guard
    sits on the builder rather than on the reprojection choke point so the log line can name the public
    method the caller actually invoked.

    Args:
        builder: A ``-> Self`` builder method whose body may reproject through pyramids.

    Returns:
        The same method, with an off-limb reprojection turned into a skipped layer.
    """

    @wraps(builder)
    def guarded(self: Any, *args: Any, **kwargs: Any) -> Any:
        """Run the builder, answering an off-limb reprojection with a skipped layer.

        Args:
            self: The composed map the builder is bound to.
            *args: The builder's positional arguments.
            **kwargs: The builder's keyword arguments.

        Returns:
            Whatever the builder returns, or the map itself when the layer was skipped.
        """
        try:
            return builder(self, *args, **kwargs)
        except OffLimbError as error:
            return self._skip_off_limb(builder.__name__, error)

    return guarded


#: Sentinel + capture slot for the Bokeh renderer's original theme (IN-18 / M1). The renderer theme is
#: process-global `hv.Store` state, not per-figure, so a themeless map restores this captured default rather
#: than leaving another map's theme in force. Captured once, the first time any map applies a theme.
_THEME_UNSET = object()
_ORIGINAL_BOKEH_THEME: Any = _THEME_UNSET


#: The property every builder records its resolved style under, and every drawer reads it back from.
STYLE_KEY = "common"


#: The property every builder records the caller's own `**opts` under, and every drawer merges back over
#: its resolved style. Named for the same reason :data:`STYLE_KEY` is: two dozen builders write it.
OPTS_KEY = "opts"


def _pair_spelling(value: Any) -> Any:
    """Return the JSON-safe list spelling of a held two-item pair, or `None` for anything else.

    A caller's `**opts` pair — colour limits as `clim=(0, 50)`, an `xlim`/`ylim` — is a **tuple**, which
    :func:`~digitalearth.base.spec._serial.travels_in_a_figure` refuses, so :func:`describe` holds it beside
    the layer; without a spelling it then drops out of every saved figure while the list form of the same
    pair travelled (review R2-M13). Handed to `describe` as the `spelling`, the list form is written into the
    figure the way a colormap's registered name is, so the figure round-trips the pair while the held tuple
    still reaches the engine unchanged (`held_props` merges the held half over the described one). This
    generalises to the raw opts bag what the named builder parameters already do for their own pair (#332).

    Only a pair whose **list** form itself travels earns a spelling, so the #322 guard survives: a nested
    pair like a dash pattern `(0, (5, 5))` would JSON-re-type to `[0, [5, 5]]`, a value the engine refuses,
    so it does not travel as a list and is left to `describe` to hold with no spelling (out of the figure
    rather than written down broken). A `list` already travels as itself and needs no spelling, so only a
    `tuple` is considered here.

    Args:
        value: One keyword's value from the opts bag.

    Returns:
        A two-item list for a held, travelling tuple pair; `None` otherwise.
    """
    if isinstance(value, tuple) and len(value) == 2:
        as_list = list(value)
        if travels_in_a_figure(as_list):
            return as_list
    return None


def describe_opts(held: dict[str, Any], opts: Mapping[str, Any]) -> dict[str, Any]:
    """Describe a builder's `**opts` bag, keeping what a figure can carry and holding the rest.

    The bag that goes round the rule. :func:`describe` asks
    :func:`~digitalearth.base.spec._serial.travels_in_a_figure` per value — but every builder used to record
    its `**opts` wholesale into `held`, untested. So which of the caller's keywords a figure kept was decided
    by which ones the builder happened to name in its signature: `field(opacity=0.25)` survived because
    `opacity` is a parameter, and `quadmesh(alpha=0.25)` did not, although both are plain floats and both are
    channels the shared vocabulary declares. A figure read back elsewhere then drew the engine's defaults
    where the caller's styling had been, silently (review M3).

    The split is now per value, by the rule every tier shares, exactly as everywhere else on this tier. A
    colormap object is spelled by its registered name where it has one, as :func:`describe_style` spells
    the builders' own; anything that cannot travel is described as not given and handed to the drawer
    through the map, which is what keeps a figure writable and key-free.

    A held keyword is left **out** of the bag rather than recorded as `None`, which is where this differs
    from :func:`describe_style`. A style dict is read by a drawer, which knows a `None` means "not given";
    this bag is the caller's raw keywords and is splatted straight into `element.opts(**opts)`, where a
    `None` is a value the engine is handed — `hooks=None` is not the same as passing no `hooks` at all. So
    a keyword that cannot travel simply is not in the figure, and a reader without the held object draws
    the layer without it, which is what such a reader could do anyway.

    Args:
        held: The values being held beside this layer; the half that cannot travel is added to it, under the
            same key the description writes, because that is the key :func:`held_props` merges back.
        opts: The caller's raw keywords.

    Returns:
        The keywords to record in `Symbology.props` under :data:`OPTS_KEY`.
    """
    bucket: dict[str, Any] = {}
    described: dict[str, Any] = {}
    for key, value in dict(opts or {}).items():
        # A pair-valued opt (`clim`, the removed spelling of `limits`, is the sharp case) is a tuple the
        # shared rule refuses, so `describe` holds it and it drops out of a saved figure. Record its list
        # form as the JSON spelling — the way a colormap records its name — so the held tuple still reaches
        # the engine unchanged while the figure carries the pair and round-trips it (#332, R2-M13).
        spelling = cmap_name(value) if key == "cmap" else _pair_spelling(value)
        recorded = describe(bucket, key, value, spelling)
        # `key not in bucket` is how a described value is told from a held one, rather than by testing the
        # result: a caller who wrote `cmap=None` passed a value that travels, and it is recorded as given.
        if key not in bucket or recorded is not None:
            described[key] = recorded
    if bucket:
        # Only when something really has to be held: an empty bag beside every layer would say a layer
        # carries engine values when it carries none.
        held[OPTS_KEY] = bucket
    return described


def style_value(
    held: dict[str, Any], name: str, value: Any, spelling: Any = None
) -> Any:
    """Describe one value that belongs inside a layer's recorded style.

    The sibling of :func:`describe` for a property written inside the `common` dict rather than beside it.
    Which one a builder wants is decided by where it records the value, because that is where its drawer
    reads it back: a value held at the top level while the drawer reads `props["common"]` is held and never
    used, and the engine quietly draws its own default instead (round 2, H4).

    Args:
        held: The values held beside this layer.
        name: The property's name, under which the drawer reads it back.
        value: The caller's value.
        spelling: What to describe a held value as — a colormap's registered name, say.

    Returns:
        The value to record inside the style.
    """
    return describe(held.setdefault(STYLE_KEY, {}), name, value, spelling)


def describe_style(held: dict[str, Any], style: dict[str, Any]) -> dict[str, Any]:
    """Describe a whole resolved style dict, spelling a colormap by its name.

    The builders that name each property one by one pass `cmap_name(cmap)` to :func:`describe`, so a
    colormap object is described as `"magma"`. The ones that hand over a resolved style dict in one go had
    no such spelling, so the same colormap described as nothing — the layer still drew, because the object
    is held beside it, but a figure written out lost the colormap for those kinds and kept it for the
    others. Going through one helper is what keeps the two from disagreeing again.

    Args:
        held: The values being held beside this layer; anything
            :func:`~digitalearth.base.spec._serial.travels_in_a_figure` refuses is added to it — which is
            narrower than "has no JSON form", because a tuple has one and is still held (#322).
        style: The resolved style, as the builder computed it.

    Returns:
        The style to record in `Symbology.props`, with each value described.
    """
    # Held under the same key the description writes, because that is the key the drawers read: a style
    # value kept at the top level of `held` was merged back at the top level of `props`, while every drawer
    # builds its style from `props["common"]`. So the caller's colormap was held and never used, and the
    # engine drew its own default (round 2, H4).
    bucket = held.setdefault(STYLE_KEY, {})
    return {
        key: describe(bucket, key, value, cmap_name(value) if key == "cmap" else None)
        for key, value in style.items()
    }


def describe(held: dict[str, Any], name: str, value: Any, spelling: Any = None) -> Any:
    """Record a builder argument if a figure can travel with it; otherwise hold it beside the layer.

    The tier's answer to engine values in a description (review R-C1/R-H2/R-H3/R-M9): a figure is written to JSON
    and read back, so it carries only what comes back unchanged. Anything else — a colormap object, an
    `xyzservices.TileProvider` (whose fields include an API key), a Datashader reduction, a timestamp, a
    tuple, an array — is handed to the drawer through the map instead, keyed by layer id, and the
    description keeps the JSON-safe rendering of it that `spelling` gives, or nothing.

    The rule is :func:`~digitalearth.base.spec._serial.travels_in_a_figure`, the one this tier and the
    static one both ask of a caller's keywords (#322). This tier used to ask its own `is_json_value`, which
    stopped at what the writer accepts and so described a tuple: a caller's `line_dash=(0, (5, 5))` was
    written down and read back as `[0, [5, 5]]`, which matplotlib refuses. The shared rule is narrower than
    the writer for exactly that reason and no wider — a **list** of plain values comes back as itself, so a
    palette and a classifier's edges travel and a figure reloaded elsewhere keeps its colours (#330). See
    its docstring for the round trip behind it.

    Args:
        held: The values being held beside this layer; a value that cannot travel is added to it.
        name: The property's name, under which the drawer reads it back.
        value: The caller's value.
        spelling: What to describe a held value as — a registered colormap's name, a timestamp's ISO
            string. `None` describes it as not given, which is what a reader with no held value draws by.

    Returns:
        The value to record in `Symbology.props`.
    """
    if travels_in_a_figure(value):
        return value
    held[name] = value
    return spelling


#: Stands for a property a description does not have, which differs from one it has as `None`.
_NOT_DESCRIBED: Any = object()


def _described_as(props: Mapping[str, Any], name: str) -> tuple[Any, ...]:
    """Return what a description says of one property, in each of the three places it may say it.

    Args:
        props: The properties a layer's symbology records.
        name: The property, such as `"cmap"`.

    Returns:
        The value recorded beside the style, the one in the style (:data:`STYLE_KEY`) and the one among the
        caller's own keywords (:data:`OPTS_KEY`), each :data:`_NOT_DESCRIBED` where there is none.

    Examples:
        - A colormap described in two places:
            ```python
            >>> from digitalearth.interactive.core.base import _described_as
            >>> props = {"cmap": None, "common": {"cmap": "magma"}, "opts": {}}
            >>> _described_as(props, "cmap")[:2]
            (None, 'magma')

            ```
        - Not described is not the same as described as `None`:
            ```python
            >>> from digitalearth.interactive.core.base import _described_as
            >>> _described_as({"cmap": None}, "cmap") == _described_as({}, "cmap")
            False

            ```
    """
    places = (props, props.get(STYLE_KEY) or {}, props.get(OPTS_KEY) or {})
    return tuple(place.get(name, _NOT_DESCRIBED) for place in places)


@dataclass(frozen=True)
class HeldValues:
    """The engine values held beside one layer, and the description they were held beside.

    A figure cannot carry a colormap object, a tuple or a callable, so the map keeps it here and lays it over
    the description when the layer is drawn (:func:`held_props`). It stands for what the description says of
    that property: a registered name, a list, or nothing at all. So it is laid over a description that still
    says the same, and not over one that gives the property another value.

    Attributes:
        values: The values, as :func:`describe`, :func:`describe_style` and :func:`describe_opts` file them:
            by property name, and nested under :data:`STYLE_KEY` and :data:`OPTS_KEY`.
        described: The properties the layer was described with when the values were held.

    Examples:
        - A colormap object is described as `None`. It is used until the description names another one, and
          again when the first description comes back:
            ```python
            >>> from digitalearth.interactive.core.base import HeldValues
            >>> held = HeldValues({"cmap": "<my ramp>"}, {"cmap": None, "alpha": 1.0})
            >>> held.under({"cmap": None, "alpha": 0.5})
            {'cmap': '<my ramp>'}
            >>> held.under({"cmap": "magma", "alpha": 1.0})
            {}

            ```
        - Each property is judged by itself, and wherever the new value is written. Here the caller's limits
          are replaced and the caller's hooks are not:
            ```python
            >>> from digitalearth.interactive.core.base import HeldValues
            >>> held = HeldValues({"opts": {"clim": (0, 5), "hooks": ["<a hook>"]}}, {"opts": {}})
            >>> held.under({"common": {"clim": [0, 9]}, "opts": {}})
            {'opts': {'hooks': ['<a hook>']}}

            ```
    """

    values: Mapping[str, Any]
    described: Mapping[str, Any]

    def under(self, props: Mapping[str, Any]) -> dict[str, Any]:
        """Return the values a description leaves standing.

        Args:
            props: The properties the layer is described with now.

        Returns:
            The values whose property `props` describes as it was described when they were held, nested as
            they were filed.

        Examples:
            - Tuples are held, and described as lists. The same list leaves the tuple standing, and another
              one does not:
                ```python
                >>> from digitalearth.interactive.core.base import HeldValues
                >>> held = HeldValues({"opts": {"clim": (0, 5)}}, {"opts": {"clim": [0, 5]}})
                >>> held.under({"opts": {"clim": [0, 5]}, "alpha": 0.5})
                {'opts': {'clim': (0, 5)}}
                >>> held.under({"opts": {"clim": [0, 9]}})
                {'opts': {}}

                ```
            - A description without the property does not leave its value standing either:
                ```python
                >>> from digitalearth.interactive.core.base import HeldValues
                >>> HeldValues({"cmap": "<my ramp>"}, {"cmap": None}).under({"alpha": 0.5})
                {}

                ```
        """
        standing: dict[str, Any] = {}
        for key, value in self.values.items():
            if key in (STYLE_KEY, OPTS_KEY):
                standing[key] = {
                    name: each
                    for name, each in value.items()
                    if self._still_described(name, props)
                }
            elif self._still_described(key, props):
                standing[key] = value
        return standing

    def _still_described(self, name: str, props: Mapping[str, Any]) -> bool:
        """Whether a description says of one property what it said when the values were held.

        Args:
            name: The property.
            props: The properties the layer is described with now.

        Returns:
            `True` when it is described alike in every place (:func:`_described_as`).
        """
        return _described_as(props, name) == _described_as(self.described, name)


def _drawn_without_data(layer: LayerSpec) -> dict[str, Any]:
    """Return what a layer that reads no data says it draws.

    Args:
        layer: The layer's description.

    Returns:
        Its properties without the two that say how it is drawn, :data:`STYLE_KEY` and :data:`OPTS_KEY`.

    Examples:
        - Of a label, the text and its place, and not its colour:
            ```python
            >>> from digitalearth.interactive import InteractiveMap
            >>> from digitalearth.interactive.core.base import _drawn_without_data
            >>> m = InteractiveMap(crs=4326).text(4.9, 52.4, "Delft", name="city", text_color="red")
            >>> drawn = _drawn_without_data(m.get_layer("city"))
            >>> drawn["s"], drawn["lon"], drawn["lat"], "opts" in drawn
            ('Delft', 4.9, 52.4, False)

            ```
    """
    props = layer.symbology.props
    return {
        key: value for key, value in props.items() if key not in (STYLE_KEY, OPTS_KEY)
    }


def held_props(interactive_map: Any, layer: Any) -> dict[str, Any]:
    """Return a layer's recorded properties with the values held beside it merged back in.

    What every drawer reads instead of `layer.symbology.props`: the description carries the half that
    travels, the map carries what :func:`describe` kept out of it, and a drawer wants both. A
    figure loaded from disk — or drawn on another map — has nothing held, so the drawer sees the
    description alone and draws the layer with what it can. A held value whose property `layer` describes
    otherwise than it did is left out (:meth:`HeldValues.under`).

    This is also **the tier's one read boundary**, so it is where the described half is thawed. A spec
    freezes every list to a tuple so it still hashes, and HoloViews reads the two spellings as two
    different requests — a tuple of dimensions is a `(name, label)` pair, and `color_levels` is a
    `ClassSelector` of `(int, list, range)` that refuses a tuple outright. Each drawer used to thaw the
    keys it happened to know about (`vdims` here, `cmap`/`color_levels` in the vector drawer, `levels` in
    the contour one), so a newly described list reached the engine as a tuple until someone added it to a
    list of names. Thawing once covers every key, present and future.

    Only the described half is thawed. A **tuple** is exactly what the shared rule refuses to describe, so
    a genuine tuple is always in the held half — a caller's `line_dash=(0, (5, 5))`, a `clim` pair —
    and that half is merged on afterwards, untouched, as the caller's own object.

    Args:
        interactive_map: The map being drawn, which holds the engine values.
        layer: The layer's description, as the map reports it or as a viewer's choice changes it.

    Returns:
        The merged properties, the described half thawed. A held value replaces the described one under the
        same key, **except** where both are mappings: those are merged one level deep, described first, so
        a held style value joins the ones the builder described rather than replacing the whole dict they
        sit in. Nesting deeper than one level is not merged — the inner mapping is taken from the held side
        whole.

    Examples:
        - A hook is held, and joins the colour the figure describes:
            ```python
            >>> from digitalearth.interactive import InteractiveMap
            >>> from digitalearth.interactive.core.base import held_props
            >>> m = InteractiveMap(crs=4326)
            >>> m = m.text(4.9, 52.4, "Delft", name="city", text_color="red", hooks=[print])
            >>> layer = m.get_layer("city")
            >>> dict(layer.symbology.props["opts"])
            {'text_color': 'red'}
            >>> held_props(m, layer)["opts"]
            {'text_color': 'red', 'hooks': [<built-in function print>]}

            ```
        - On another map nothing is held, so the description is all there is:
            ```python
            >>> from digitalearth.interactive import InteractiveMap
            >>> from digitalearth.interactive.core.base import held_props
            >>> m = InteractiveMap(crs=4326).text(4.9, 52.4, "Delft", name="city", hooks=[print])
            >>> held_props(InteractiveMap(crs=4326), m.get_layer("city"))["opts"]
            {}

            ```
    """
    props = thawed_value(dict(layer.symbology.props))
    held = interactive_map._held_for(layer.id, layer.symbology.props)
    for key, value in held.items():
        described = props.get(key)
        if isinstance(value, Mapping) and isinstance(described, Mapping):
            # One level deep, so a held style value joins the described ones under the same key rather
            # than replacing the whole dict the builder recorded.
            merged = dict(described)
            merged.update(value)
            props[key] = merged
        else:
            props[key] = value
    return props


class InteractiveMapBase:
    """Core host: ordered HoloViews-element registry + display CRS + render/save lifecycle.

    Args:
        crs: Display CRS as an EPSG integer. Default ``3857`` (Web Mercator — the only CRS Bokeh
            tile basemaps render); use ``4326`` for a non-tiled Plate-Carrée map.
        width: Frame width in pixels for the rendered Bokeh plot.
        height: Frame height in pixels for the rendered Bokeh plot.
        tiles: Optional tile-provider name drawn beneath the data layers (resolved by the
            decoration mixin at render time), or ``None`` for no basemap.
        title: Plot title.
        strict: How a layer whose data the display CRS cannot place is answered (#257). ``False``
            (default) skips that layer with a warning and carries on; ``True`` re-raises the
            :class:`~digitalearth.base.crs.OffLimbError` instead.
        big_data_threshold: Row/face count above which a vector builder auto-routes through Datashader
            (#250). Set once here and every later layer on this map honours it; each builder also takes
            a per-call ``big_data_threshold=`` override.

    Attributes:
        layers: The HoloViews/GeoViews elements this map overlays, in **draw** order rather than call
            order: each is placed where its layer's band puts it, so a basemap added last still sits
            under the data and a graticule added first still sits over it. This is a view of what is
            drawn, not the map's state — the map is described by :attr:`figure_spec`, and its layers are
            addressed by id through :attr:`layer_ids`. It is kept because it is the shape this tier's
            callers and its own tests have always read.

    Examples:
        - Construct and inspect the display configuration (needs no HoloViz engine):
            ```python
            >>> from digitalearth.interactive.core.base import InteractiveMapBase
            >>> m = InteractiveMapBase(crs=4326, width=800, height=400, title="rain")
            >>> m.crs
            4326
            >>> (m.width, m.height, m.title)
            (800, 400, 'rain')
            >>> m.layers
            []

            ```
        - Defaults target the Web-Mercator tile contract:
            ```python
            >>> from digitalearth.interactive.core.base import InteractiveMapBase
            >>> m = InteractiveMapBase()
            >>> m.crs
            3857
            >>> m._tiles_provider is None  # no basemap requested at construction
            True

            ```
        - Off-limb data is skipped by default, and the big-data cutoff is a plain attribute:
            ```python
            >>> from digitalearth.interactive.core.base import InteractiveMapBase
            >>> m = InteractiveMapBase()
            >>> m.strict
            False
            >>> m.big_data_threshold
            50000
            >>> m.big_data_threshold = 1_000  # every later layer honours it
            >>> m.big_data_threshold
            1000

            ```

    See Also:
        digitalearth.interactive.map.InteractiveMap: the public composition of this base
            with the capability mixins.
    """

    def __init__(
        self,
        *,
        crs: int = 3857,
        width: int = 700,
        height: int = 500,
        tiles: str | None = None,
        title: str = "",
        strict: bool = False,
        big_data_threshold: int = DEFAULT_BIG_DATA_THRESHOLD,
        inline: str | None = None,
    ):
        """Set up an empty map: display CRS, Bokeh frame, and the two tier-wide policies.

        Nothing here touches HoloViz — construction is deliberately engine-free, so a map can be
        built (and its configuration read back) without the ``interactive`` extra installed; the
        lazy import fires on the first builder/render call instead.

        Both policy arguments are stored as **plain public attributes**, so a map configured once
        keeps the setting for every later layer, and either can be changed after construction.

        Args:
            crs: Display CRS as an EPSG integer. Default ``3857`` (Web Mercator — the only CRS
                Bokeh tile basemaps render); ``4326`` gives a non-tiled Plate-Carrée map.
            width: Frame width in pixels for the rendered Bokeh plot.
            height: Frame height in pixels for the rendered Bokeh plot.
            tiles: Tile-provider name drawn beneath the data layers, applied once at render time,
                or ``None`` for no basemap. Stored privately because the public ``tiles`` name is
                the decoration mixin's builder method.
            title: Plot title, applied to every styled element's Bokeh frame.
            strict: How a layer whose data the display CRS cannot place is answered (#257).
                ``False`` (default) skips that layer with a warning; ``True`` re-raises the
                :class:`~digitalearth.base.crs.OffLimbError`.
            big_data_threshold: Row/face count above which a vector builder auto-routes through
                Datashader (#250). Every big-data builder takes a per-call override of the same
                name that falls back to this value.
            inline: Per-instance inline-display mode (#634), mirroring the web tier's ``inline=`` (#583):
                ``"static"`` renders the inline cell as a whole HTML page (the path :meth:`save`
                uses) so a saved/exported notebook renders without a live kernel; ``"widget"``/``"auto"``
                keep the live-widget path. ``None`` (default) follows the ``interactive.inline`` package
                option. Consulted by :meth:`_resolve_inline_mode` at repr time.
        """
        self.crs = crs
        self.width = width
        self.height = height
        # Off-limb policy (#257): skip-and-warn by default, raise under strict.
        self.strict = strict
        # Big-data cutoff (#250): the map-wide default every builder's per-call override falls back to.
        self.big_data_threshold = big_data_threshold
        # A per-instance `interactive.inline` override (#634): "widget"/"static"/"auto" set for this map
        # only, or None to follow the package option. Consulted by `_resolve_inline_mode` at repr time.
        if inline is not None:
            # Reuse the option's own validator so the accepted vocabulary has one source (mirrors web L2).
            from digitalearth.base.options import _valid_interactive_inline

            if not _valid_interactive_inline(inline):
                raise ValueError(
                    f"inline must be 'widget', 'static', 'auto' or None; got {inline!r}"
                )
        self._inline = inline
        # Stored privately: the public name `tiles` is the DecorationMixin builder method.
        self._tiles_provider = tiles
        self.title = title
        # Display projection for the matplotlib-backend path (DI.9); None = Bokeh Web-Mercator.
        self._projection: Any = None
        # A Bokeh theme applied to every render of this map (IN-18); None = Bokeh's default. A built-in
        # name or a `bokeh.themes.Theme`, set through `theme()` and applied in `render()`/`_reconcile_view`.
        self._theme: Any = None
        # Draw-tool streams (DI.8 / IN-11). `draw()` appends each tool's stream here, so a map can carry
        # several at once; `_draw_stream` stays the most recent for the `drawn_geometry` single-tool read.
        self._draw_streams: list[Any] = []
        self._draw_stream: Any = None
        # Live-layer streams (IN-17), by layer id: a HoloViews Pipe or Buffer whose `.send()` pushes new
        # data into a `live()` layer so only the changed glyphs redraw. Empty until a live layer is added;
        # let go on `close()` with the rest of the engine state.
        self._live_streams: dict[str, Any] = {}
        # Two-way table<->map links (IN-5), one per `attribute_table(linked=True)`: each entry is the
        # `(Tabulator, Selection1D)` pair whose selections mirror each other, kept alive here so neither the
        # widget's param watcher nor the stream's subscriber is garbage-collected while the map lives.
        self._table_links: list[tuple[Any, Any]] = []
        # Periodic session callbacks registered by `serve(periodic=...)` (IN-10): kept here so the handle
        # `pn.state.add_periodic_callback` returns is not garbage-collected while the served map lives.
        self._session_callbacks: list[Any] = []
        # Bumped by every structural mutation (add/remove/reorder/visibility/replace) so the dashboard
        # render memo keys off it: a changed figure re-keys rather than serving a stale composition.
        self._figure_generation: int = 0
        # Layers drawn for what a dashboard's viewers chose, by what was chosen. The map does not own them.
        self._variants: dict[tuple, Any] = {}
        # `(data, mesh source)` while a `trimesh()` call is drawing: the builder builds the mesh to
        # count its faces and hands it to the drawer rather than have it built twice. None outside that call.
        self._built_mesh: tuple | None = None
        # `(data, band, source)` while a `quadmesh()` call is drawing: the builder reads the display source to
        # count its cells for the auto-rasterize decision and hands it to the drawer rather than warp twice
        # (DG-5). None outside that call.
        self._built_quadmesh: tuple | None = None
        # Class breaks / categories from the most recent choropleth, for building a legend out-of-band
        # (web-tier parity). None until a categorical choropleth runs; the continuous ramp resets it to None.
        # When the layer they were drawn with is taken away, `_follow_what_is_left` moves it on.
        self.last_breaks: list[Any] | None = None
        # The breaks each classified layer put in `last_breaks`, by layer id, in the order they were drawn.
        self._layer_breaks: dict[str, list[Any]] = {}
        self.layers: list[Any] = []
        # Style record written by `_styled`, keyed by `id()` of the element it returned (the object the
        # builders register, so the key stays alive for as long as the layer does). Read back through the
        # public `style_of` / `layer_styles` accessors — the tier owns its styling state instead of
        # delegating it to HoloViews' global option Store.
        self._styles: dict[int, dict] = {}
        # What the map draws, as data. `self.layers` holds the built HoloViews elements — the drawing —
        # and this holds the description each was built from, which is what a figure can be written to and
        # read back from (#300).
        self._layer_tree = LayerTree()
        # Created once and kept: what it holds is what a converted kind composes into, so a layer drawn
        # when its builder ran is still there at render time.
        self._renderer = _new_renderer(self)
        self._sources: dict[str, DataRef] = {}
        self._objects_ns: str = object_namespace()
        #: The highest number issued for each generated-id prefix, so an unnamed layer is numbered
        #: within its kind rather than within the figure (review R2-M10).
        self._id_counters: dict[str, int] = {}
        self._issued_ids: set = set()
        # A keyed basemap's credential, by the id of the layer that needs it. Deliberately not in the
        # symbology: a figure is written to JSON and read back, and a key written into one leaks with it.
        self._layer_keys: dict[str, Any] = {}
        # The engine values a layer's drawer needs that a description cannot carry, by layer id: the
        # caller's raw HoloViews keywords, a colormap object, a tile provider, a Datashader reduction
        # (review R-C1/R-H2/R-H3/R-M9). Held here for the same reason the credentials are — a figure written to
        # JSON holds plain values — and let go with the layer and on `close()`. Each is kept with the
        # description it was held beside, which is what says whether it still stands.
        self._layer_held: dict[str, HeldValues] = {}
        # What is fixed to the frame rather than drawn in map coordinates: the scale bar, the fullscreen button.
        self._furniture: list[Furniture] = []
        # Furniture that needs something a figure must not hold, such as a key, by its kind.
        self._furniture_hooks: dict[str, Any] = {}
        # The drawn data of the layers a viewer can select from, by layer id.
        self._drawn_rows: dict[str, Any] = {}
        # The layer the caller added last — what `colorbar`, `legend`, `hover` and `on_tap` act on by
        # default. Tracked by id because `layers` is in draw order, so its last entry is whatever sits in the
        # highest band, not the layer the caller just added (review H5). The web tier's `_last_layer_id`.
        self._last_layer_id: str | None = None

    @property
    def _frame(self) -> dict[str, Any]:
        """The Bokeh options every layer of this map is drawn with: its width, its height and its title.

        Returns:
            dict: The options. An empty title is left out.
        """
        frame = {"width": self.width, "height": self.height}
        return {**frame, "title": self.title} if self.title else frame

    def _raster_element(
        self, x: Any, y: Any, arr: Any, name: str, bounds: Any = None
    ) -> Any:
        """Build the raster element: plain ``hv.Image`` (Bokeh path) or ``gv.Image`` under a projection.

        With no display projection set the element is a plain ``hv.Image`` already in the display CRS
        (the interactive Bokeh path — option A, no re-projection). When a non-Mercator projection is
        active (DI.9), it is a ``gv.Image`` carrying ``crs=self.crs`` so GeoViews' matplotlib backend
        reprojects the display-CRS coordinates to the target projection at render time.

        Args:
            x: 1-D x / longitude cell-centre coordinates (display CRS).
            y: 1-D y / latitude cell-centre coordinates (display CRS).
            arr: 2-D value array (masked nodata already filled with ``NaN``).
            name: Value-dimension name.
            bounds: The rectangle the cells cover, as ``(west, south, east, north)``, when the reader knows
                it. Given, the element is built from the array and placed on it; left out, HoloViews derives
                the placement from the axes — which it cannot do for an axis of one cell, because one sample
                has no spacing (it returns `nan` bounds and then raises on the next frame).

        Returns:
            An ``hv.Image`` or ``gv.Image`` element.
        """
        # The axes are the better answer wherever they have one: they carry the grid's *direction*, which
        # `SourceView._axes` derives from the geotransform's step signs, and `hv.Image(arr, bounds=...)`
        # assumes row 0 is north and column 0 is west. Placing every read by its bounds mirrored a south-up
        # or east-left raster, silently, because a flipped raster draws perfectly happily (review H4).
        # Bounds are the fallback for the one case the axes cannot answer: a single cell has no spacing.
        degenerate = len(getattr(x, "ravel", lambda: x)()) < 2 or (
            len(getattr(y, "ravel", lambda: y)()) < 2
        )
        use_bounds = bounds is not None and degenerate
        data = arr if use_bounds else (x, y, arr)
        placement = {"bounds": tuple(bounds)} if use_bounds else {}
        return self._placed("Image", data, vdims=[name], **placement)

    def _placed(self, kind: str, data: Any, **options: Any) -> Any:
        """Build an element from coordinates that are already in the map's CRS.

        Args:
            kind: The name of the element, which HoloViews and GeoViews share.
            data: The coordinates and the values.
            **options: What else the element is built with. Its axes are `x` and `y` unless they are named here.

        Returns:
            The plain element, drawn where its numbers say. Under a projection, the one that says which CRS the
            numbers are in, so that it is drawn where they belong.
        """
        gv, hv = _require_holoviz()
        options = {"kdims": ["x", "y"], **options}
        if self._projection is None:
            return getattr(hv, kind)(data, **options)
        crs = gv.util.process_crs(self.crs)
        return getattr(gv, kind)(data, crs=crs, **options)

    @property
    def _draws_in_place(self) -> bool:
        """Whether a coordinate in the map's CRS is drawn where its number says, whatever element it is in.

        Not under a projection, which moves it, and not in Web Mercator, where the engine has to know the CRS to
        label the axes in degrees.
        """
        return self._projection is None and not is_web_mercator(self.crs)

    def _shapes(self) -> tuple[Any, dict[str, Any]]:
        """Return the module to take a shape from, whose coordinates are the map's, and what to build it with.

        Returns:
            HoloViews and nothing more where a coordinate is drawn in place. Else GeoViews, which has the same
            shapes, with the `crs=` they take: it converts them, and cuts off what lies outside the area their CRS
            was made for.
        """
        gv, hv = _require_holoviz()
        if self._draws_in_place:
            return hv, {}
        return gv, {"crs": gv.util.process_crs(self.crs)}

    def _warped(self, image: Any) -> Any:
        """Lay a colour image out for the map's projection.

        Left to itself, the engine warps it over the whole world, and a small image is a few pixels of that.

        Args:
            image: An `RGB` in the map's CRS, or a `DynamicMap` of them.

        Returns:
            The image in the coordinates of the projection, see-through where it covers nothing. On the live map,
            `image` itself.
        """
        if self._projection is None:
            return image
        import numpy as np

        gv, hv = _require_holoviz()
        from geoviews.operation import project_image

        if isinstance(image, hv.DynamicMap):
            return image.apply(self._warped)
        channels = [
            image.dimension_values(channel, flat=False) for channel in image.vdims
        ]
        channels = [
            channel / 255 if channel.dtype == np.uint8 else channel.astype("float64")
            for channel in channels
        ]
        missing = np.isnan(channels).any(axis=0)
        cover = channels[3] if len(channels) == 4 else np.ones(missing.shape)
        solid = [np.where(missing, 0.0, channel) for channel in (*channels[:3], cover)]
        names = ["R", "G", "B", "A"]
        around = image.range(0), image.range(1)
        corners = (around[0][0], around[1][0], around[0][1], around[1][1])
        crs = gv.util.process_crs(self.crs)
        if not np.isfinite(
            gv.util.project_extents(corners, crs, self._projection)
        ).all():
            logger.warning(
                "an image lies outside what the projection shows, and is left out"
            )
            x, y = self._projection.x_limits, self._projection.y_limits
            blank = [np.zeros((2, 2))] * 4
            nothing = gv.RGB((x, y, *blank), vdims=names, crs=self._projection)
            # It covers the whole projection, and must not widen a map of other layers to that.
            hv.renderer("matplotlib")
            return nothing.opts(apply_ranges=False, backend="matplotlib")
        edges = [image.dimension_values(axis, expanded=False) for axis in (0, 1)]
        warped = project_image(
            self._placed("RGB", (*edges, *solid), vdims=names),
            projection=self._projection,
        )
        filled = [
            np.ma.filled(warped.dimension_values(channel, flat=False), 0.0)
            for channel in warped.vdims
        ]
        edges = [warped.dimension_values(axis, expanded=False) for axis in (0, 1)]
        return gv.RGB(
            (*edges, *filled),
            kdims=["x", "y"],
            vdims=names,
            crs=self._projection,
        )

    def _layer_id(self, prefix: str, name: Any = None) -> str:
        """Return a unique layer id: the caller's name when they gave one, else a generated one.

        Args:
            prefix: What a generated id counts — the kind, usually.
            name: The caller's own name for the layer, used as its id when it is free. Normalised by
                :func:`~digitalearth.base.spec.layer.layer_name`, so surrounding whitespace is dropped and a
                blank name means no name (review R2-H4).

        Returns:
            The id. A caller's name that is already taken (:meth:`_id_is_taken`) is suffixed `-2`, `-3`, …
            by :func:`~digitalearth.base.spec.layer.free_layer_id` — the rule all four tiers share (#321) —
            because two layers sharing an id makes the second unaddressable. An unnamed layer is numbered
            **within its kind**, so two kinds interleaved give `points-1`, `text-1`, `points-2`,
            `text-2` (review R2-M10).

        Raises:
            TypeError: if `name` is neither a string nor `None`.

        Examples:
            - Unnamed layers are numbered within their kind:
                ```python
                >>> from digitalearth.interactive import InteractiveMap
                >>> m = InteractiveMap()
                >>> m._layer_id("points"), m._layer_id("points"), m._layer_id("text")
                ('points-1', 'points-2', 'text-1')

                ```
            - A name is used as given, less its surrounding whitespace, and suffixed when a layer on the map
              already holds it:
                ```python
                >>> from digitalearth.interactive import InteractiveMap
                >>> m = InteractiveMap().add_layer("mine", name="obs")
                >>> m._layer_id("points", name=" wells "), m._layer_id("points", name="obs")
                ('wells', 'obs-2')

                ```
            - A name that is not text is refused:
                ```python
                >>> from digitalearth.interactive import InteractiveMap
                >>> InteractiveMap()._layer_id("points", name=3)
                Traceback (most recent call last):
                    ...
                TypeError: a layer name must be a string; got int (3)

                ```
        """
        asked = layer_name(name)
        if asked is not None:
            candidate = free_layer_id(asked, self._id_is_taken)
        else:
            candidate = self._generated_id(prefix)
        self._issued_ids.add(candidate)
        return candidate

    def _id_is_taken(self, candidate: str) -> bool:
        """Whether a new layer may not be given this id.

        Two records answer, because neither knows everything. `_issued_ids` holds what this map's own
        builders minted, including an id minted for a layer that is still being described. The layer tree
        holds what the figure draws, and that includes layers no builder here minted: a figure drawn in
        through :meth:`draw_figure` installs its layers whole, under the ids they already carry. Asking only
        the first let a builder on a replayed map mint `points-1` a second time, which the tree then
        refused.

        The key of a source counts too. A builder files its layer's data under the layer's id, so a new
        layer named after a source some other layer reads (:meth:`_sources_of`) would file its own data
        over it. On a map that built its own layers every source key is a layer id already, so this asks
        nothing the tree did not answer.

        Args:
            candidate: The id a new layer would take.

        Returns:
            `True` when the id was issued by this map, is held by a layer on the figure, or is the key one
            of the figure's sources is filed under.

        Examples:
            - The id of a layer on the map is taken, and one that nothing holds is free:
                ```python
                >>> from digitalearth.interactive import InteractiveMap
                >>> m = InteractiveMap().add_layer("mine", name="obs")
                >>> m._id_is_taken("obs"), m._id_is_taken("wells")
                (True, False)

                ```
            - A layer drawn in from another map's figure was minted by no builder here. Its id is taken all
              the same, so the next label steps over it:
                ```python
                >>> from digitalearth.interactive import InteractiveMap
                >>> first = InteractiveMap(crs=4326).text(4.9, 52.4, "Amsterdam")
                >>> second = InteractiveMap.from_figure(first.figure_spec)
                >>> second._id_is_taken("text-1")
                True
                >>> second.text(5.1, 52.1, "Utrecht").layer_ids
                ['text-1', 'text-2']

                ```
        """
        return (
            candidate in self._issued_ids
            or candidate in self._layer_tree
            or candidate in self._sources
        )

    def _generated_id(self, prefix: str) -> str:
        """Return the next generated id for one kind, stepping over any a caller already holds.

        One counter per prefix, not one per map (review R2-M10). A single map-wide counter numbered the
        *figure*: `points, text, points, text` came back as `points-1, text-2, points-3, text-4`, which
        reads as if two layers had gone missing — and disagreed with the 3-D tier, which has always counted
        within the kind, and with what this tier's own :attr:`layer_ids` docstring claimed (review R2-L2).

        Args:
            prefix: What the id counts — the kind, with any engine namespace already removed.

        Returns:
            `f"{prefix}-{n}"` with the lowest `n` above the counter that is not taken
            (:meth:`_id_is_taken`). The counter stays where the search ended, so the next layer of the same
            kind does not re-walk the ids it stepped over.

        Examples:
            - Each kind counts for itself:
                ```python
                >>> from digitalearth.interactive import InteractiveMap
                >>> m = InteractiveMap()
                >>> m._generated_id("points"), m._generated_id("text"), m._generated_id("points")
                ('points-1', 'text-1', 'points-2')

                ```
            - A caller's name that looks generated is stepped over:
                ```python
                >>> from digitalearth.interactive import InteractiveMap
                >>> m = InteractiveMap().add_layer("mine", name="holoviews-1")
                >>> m._generated_id("holoviews")
                'holoviews-2'

                ```
        """
        number = self._id_counters.get(prefix, 0)
        while True:
            number += 1
            candidate = f"{prefix}-{number}"
            if not self._id_is_taken(candidate):
                self._id_counters[prefix] = number
                return candidate

    def _index_layer(
        self,
        layer_id: str,
        label: str | None,
        *,
        kind: str,
        visible: bool = True,
        band: str | None = None,
        source: Any = None,
        symbology: Any = None,
    ) -> None:
        """Record a layer so the figure describes it rather than only holding its element.

        Args:
            layer_id: The layer's id, as `layer_ids` reports it.
            label: What a layer switcher should call it; `None` — or a name that is nothing but
                whitespace — falls back to the id. Normalised with
                :func:`~digitalearth.base.spec.layer.layer_name`, so it agrees with the id it came from.
            kind: The registered, engine-neutral kind — `"raster"`, `"points"`, `"choropleth"` — not the
                HoloViews element type, which cannot tell a choropleth from a plain polygon draw.
            visible: Whether the layer was built visible.
            band: Where it is drawn, when its kind does not say — what a caller's own object needs, since
                `custom:holoviews` names the engine rather than what it draws.
            source: What the layer draws, recorded under its id. `None` for a layer drawn from no data.
            symbology: How it looks, as values rather than as the applied HoloViews options.
        """
        if source is not None:
            self._sources[layer_id] = DataRef.of(
                source, name=f"{self._objects_ns}:{layer_id}"
            )
        # Imported here, not at module scope: `digitalearth.interactive.render.style_fold` is reached through the
        # package, whose `__init__` builds the map this module defines.
        from digitalearth.interactive.render.style_fold import portable_encodings

        recorded = Symbology() if symbology is None else symbology
        # The same style said twice: the resolved HoloViews options stay exactly where every drawer reads
        # them, and the declared channels they drive are recorded beside them so another tier can read the
        # layer's style at all (#328). Laid *over* the derived half, so an encoding a builder wrote itself
        # outranks anything lifted here.
        recorded = recorded.merged_over(
            Symbology(encodings=portable_encodings(recorded))
        )
        self._layer_tree = self._layer_tree.add(
            LayerSpec(
                layer_id,
                kind,
                source_id=layer_id if source is not None else None,
                symbology=recorded,
                # Normalised like the id it falls back to: the two come from one `name=`, and a label
                # that kept padding the id had dropped was the same invisible difference in the other
                # field — two layers a switcher captions identically (review R2-H4).
                label=layer_name(label) or layer_id,
                visible=bool(visible),
                band=band,
            )
        )

    @property
    def layer_ids(self) -> list[str]:
        """The ids of the layers this map draws, in draw order, bottom first.

        Returns:
            One id per described layer. A layer the caller named carries that name, with surrounding
            whitespace removed; an unnamed one gets a generated id counting the layers of its kind —
            ``points, text, points, text`` is ``points-1, points-2, text-1, text-2``, listed in draw order.
            It counted the *map* until review R2-M10, while this sentence already said otherwise
            (review R2-L2).

        Examples:
            - A named layer keeps its name; an unnamed one is numbered after what it is:
                ```python
                >>> from digitalearth.interactive import InteractiveMap
                >>> InteractiveMap().add_layer("dem", name="elevation").add_layer("obs").layer_ids
                ['elevation', 'holoviews-1']

                ```
            - Draw order, not call order: a layer in the reference band added second is listed first,
              because that is where it is drawn:
                ```python
                >>> from digitalearth.interactive import InteractiveMap
                >>> m = InteractiveMap().add_layer("obs", name="obs")
                >>> m.add_layer("grid", name="grid", band="reference").layer_ids
                ['grid', 'obs']

                ```
            - A map that has drawn nothing has no ids:
                ```python
                >>> from digitalearth.interactive import InteractiveMap
                >>> InteractiveMap().layer_ids
                []

                ```
        """
        return list(self._layer_tree.ids)

    @property
    def figure_spec(self) -> FigureSpec:
        """What the map draws, as data: its layers, their sources and the view.

        Returns:
            A :class:`~digitalearth.base.spec.FigureSpec` with one panel, `"main"`, whose layers are the
            tree in draw order and whose sources are what each builder was given.

            It carries only the half of the styling that travels
            (:func:`~digitalearth.base.spec._serial.travels_in_a_figure`). A colormap object, a Datashader
            reduction, a tile provider, a timestamp, a tuple such as a dash pattern and an array are held
            beside the layer instead (:func:`describe`), so a figure read back elsewhere draws each layer
            with what the description alone can say. A `list` or `dict` of plain values is not one of
            those — it comes back from JSON as itself, so it is described (#330).

            A map built from a GeoDataFrame or a dataset already in memory can be handed straight to a
            renderer, but not written: `to_dict()` refuses an `object:` source, since a reference into this
            process's memory would be unreadable everywhere else. Give a builder a path or a URL to get a
            figure that can be stored.

        Examples:
            - The panel names the layers it draws, and each layer says what it is:
                ```python
                >>> from digitalearth.interactive import InteractiveMap
                >>> figure = InteractiveMap().add_layer("dem", name="elevation").figure_spec
                >>> figure.panels[0].id, figure.panels[0].layers
                ('main', ('elevation',))
                >>> figure.layers.get("elevation").kind
                'custom:holoviews'

                ```
            - A builder describes its layer by the engine-neutral kind and the recipe it drew by, and
              files what it drew as the layer's source:
                ```python
                >>> import geopandas as gpd                                       # doctest: +SKIP
                >>> from shapely.geometry import Point                            # doctest: +SKIP
                >>> from digitalearth.interactive import InteractiveMap           # doctest: +SKIP
                >>> gdf = gpd.GeoDataFrame(geometry=[Point(4.9, 52.4)], crs=4326) # doctest: +SKIP
                >>> figure = InteractiveMap().points(gdf).figure_spec             # doctest: +SKIP
                >>> layer = figure.layers.get("points-1")                         # doctest: +SKIP
                >>> layer.kind, layer.symbology.props["via"], layer.source_id     # doctest: +SKIP
                ('points', 'geometry', 'points-1')

                ```
        """
        return self._figure_with(self._layer_tree)

    def _figure_with(self, tree: LayerTree) -> FigureSpec:
        """Return the figure this map would report if its layers were `tree`.

        The panel is **derived** rather than maintained beside the tree: this tier composes one overlay, so
        its one panel shows every layer, and a figure whose panel named a layer the tree does not hold is
        refused by `FigureSpec` — correctly. Writing the derivation once is what lets :meth:`_change` take a
        tree and keep the panel in step with it.

        Args:
            tree: The layers the figure describes.

        Returns:
            The figure, with the sources those layers need (:meth:`_sources_of`).

        Examples:
            - The figure of a tree with one layer fewer does not name that layer, and the map itself is not
              changed:
                ```python
                >>> from digitalearth.interactive import InteractiveMap
                >>> m = InteractiveMap().add_layer("a", name="first").add_layer("b", name="second")
                >>> figure = m._figure_with(m._layer_tree.remove("first"))
                >>> figure.panels[0].layers, m.layer_ids
                (('second',), ['first', 'second'])

                ```
            - The sources follow the layers: without the one layer that has data, the figure carries none:
                ```python
                >>> from pyramids.feature import FeatureCollection
                >>> from digitalearth.interactive import InteractiveMap
                >>> well = {
                ...     "type": "Feature",
                ...     "geometry": {"type": "Point", "coordinates": [4.9, 52.4]},
                ...     "properties": {},
                ... }
                >>> wells = FeatureCollection.from_features([well], crs=4326)
                >>> m = InteractiveMap(crs=4326).points(wells, name="wells")
                >>> m = m.text(4.9, 52.4, "Amsterdam", name="label")
                >>> sorted(m._figure_with(m._layer_tree).sources)
                ['wells']
                >>> sorted(m._figure_with(m._layer_tree.remove("wells")).sources)
                []

                ```
        """
        panel = PanelSpec(
            PANEL_ID,
            self.viewport,
            layers=tuple(tree.ids),
            furniture=tuple(self._furniture),
        )
        return FigureSpec(
            panels=(panel,),
            layers=tree,
            sources=self._sources_of(tree),
        )

    def _sources_of(self, tree: LayerTree) -> dict[str, DataRef]:
        """Return the sources this map holds that a figure of these layers carries.

        A source is carried for either of two reasons. It is filed under the id of a layer in the tree,
        which is where every builder on this tier files the data of the layer it draws. Or a layer in the
        tree **reads** it, as its data or as its elevation, under whatever key the figure that brought it
        chose. The second is what a figure drawn in from elsewhere may need: two layers reading one
        source, or a layer reading a source named after the dataset rather than after the layer. Keeping
        only the first dropped such a source, and `FigureSpec` then refused the layer for naming a source
        that was not in the figure.

        Args:
            tree: The layers the figure describes.

        Returns:
            The entries of `_sources` keyed by a layer id of `tree` or named by one of its layers as
            `source_id`, or as a `z_source` that is a source and not another layer. In the order they are
            held.

        Examples:
            - On a map that built its own layers, each layer with data has one source, under its own id. A
              label has none:
                ```python
                >>> from pyramids.feature import FeatureCollection
                >>> from digitalearth.interactive import InteractiveMap
                >>> well = {
                ...     "type": "Feature",
                ...     "geometry": {"type": "Point", "coordinates": [4.9, 52.4]},
                ...     "properties": {},
                ... }
                >>> wells = FeatureCollection.from_features([well], crs=4326)
                >>> m = InteractiveMap(crs=4326).points(wells, name="wells")
                >>> m = m.text(4.9, 52.4, "Amsterdam", name="label")
                >>> list(m._sources_of(m._layer_tree))
                ['wells']

                ```
            - A source is carried while a layer reads it, whatever key it is filed under. Two layers that
              read the source `wells`, neither of them called that, bring it with them:
                ```python
                >>> from dataclasses import replace
                >>> from pyramids.feature import FeatureCollection
                >>> from digitalearth.base.spec import LayerTree
                >>> from digitalearth.interactive import InteractiveMap
                >>> well = {
                ...     "type": "Feature",
                ...     "geometry": {"type": "Point", "coordinates": [4.9, 52.4]},
                ...     "properties": {},
                ... }
                >>> wells = FeatureCollection.from_features([well], crs=4326)
                >>> m = InteractiveMap(crs=4326).points(wells, name="wells")
                >>> layer = m.get_layer("wells")
                >>> tree = LayerTree().add(replace(layer, id="north")).add(replace(layer, id="south"))
                >>> tree.ids, list(m._sources_of(tree))
                (('north', 'south'), ['wells'])

                ```
            - A tree without layers carries nothing:
                ```python
                >>> from digitalearth.base.spec import LayerTree
                >>> from digitalearth.interactive import InteractiveMap
                >>> InteractiveMap()._sources_of(LayerTree())
                {}

                ```
        """
        wanted: set[str | None] = set(tree.ids)
        for layer in tree:
            wanted.add(layer.source_id)
            if layer.z_layer is None:
                wanted.add(layer.z_source)
        return {key: ref for key, ref in self._sources.items() if key in wanted}

    def _change(self, figure: FigureSpec, *, before: FigureSpec | None = None) -> None:
        """Move the map to another figure: reconcile the drawing, then install the description.

        The one path every layer-management method goes through, and the 3-D scene's `_change` in this tier's
        terms. Two things happen in an order that matters.

        **The renderer draws the difference first**, and the description is installed only if it did. A
        figure that cannot be drawn — a kind this tier has no drawer for — was installed first on the 3-D
        tier and left in place when `apply` raised, so `layer_ids` and `figure_spec` advertised a layer that
        was never drawn and could not be (review H7). Nothing is rolled back here because
        :meth:`~digitalearth.interactive.render.renderer.Renderer.apply` rolls its own record back before it
        re-raises, and :attr:`layers` is not touched until it has returned.

        **`apply` moves the overlay with it.** :attr:`layers` is what `render()` composes, and only the
        builders used to write it — so `Renderer.apply` reached the renderer's record and nothing a viewer
        would see (review M1). It re-arranges that list now, which is what makes a change through this path
        a change to the picture rather than to a record beside it.

        Args:
            figure: The figure the map should draw. Its panel is ignored — :meth:`_figure_with` derives one
                from the tree — so a caller may hand in a tree wrapped by either.
            before: The figure the map shows now, for a caller that has already replaced `_sources` and so
                read it first: :meth:`draw_figure` is the one. `None` (the default) reads
                :attr:`figure_spec`, which is right whenever the sources are still the ones the layers on
                the map were drawn from.

        Raises:
            CapabilityError: when the change would have to build a layer of a kind this tier keeps rather
                than draws (:data:`~digitalearth.interactive.render.renderer.KEPT_KINDS`).
            KeyError: when a layer names a kind this tier does not draw.

        Examples:
            - Moving the map to a figure with one layer fewer takes that layer off the picture as well as
              out of the description:
                ```python
                >>> from digitalearth.interactive import InteractiveMap
                >>> m = InteractiveMap().add_layer("a", name="first").add_layer("b", name="second")
                >>> m._change(m._figure_with(m._layer_tree.remove("first")))
                >>> m.layer_ids, len(m.layers)
                (['second'], 1)

                ```
            - A figure that cannot be drawn is refused, and the map goes on describing what it showed:
                ```python
                >>> from digitalearth.interactive import InteractiveMap
                >>> m = InteractiveMap().add_layer("a", name="first")
                >>> other = InteractiveMap().add_layer("b", name="second")
                >>> m._change(other.figure_spec)  # doctest: +ELLIPSIS
                Traceback (most recent call last):
                    ...
                digitalearth.base.capabilities.CapabilityError: ...keeps 'custom:holoviews' layers...
                >>> m.layer_ids
                ['first']

                ```
        """
        candidate = self._figure_with(figure.layers)
        self._renderer.apply(self.figure_spec if before is None else before, candidate)
        self._layer_tree = candidate.layers
        # remove/reorder/visibility/replace funnel through here, so this is the one place the dashboard render
        # memo's generation key is bumped — a changed figure re-keys the memo rather than serving a stale
        # composition. Bumped only after `apply` succeeds. An *add* does not reach here (the builder path
        # inserts into `layers` directly), but the memo key also carries each layer's id, so a new layer
        # re-keys the memo regardless.
        self._figure_generation += 1
        # The reference goes out of this map's figure and the object stays registered: a `figure_spec`
        # captured before the change still names it, and `close()` is where a map lets its data go — the
        # policy the static and web tiers settled on for the same reason. By the same rule the figure is
        # described with, so a source a layer still reads is not pruned for being filed under a key that is
        # not a layer id.
        self._sources = self._sources_of(candidate.layers)
        kept = set(candidate.layers.ids)
        # Reconcile the per-layer side tables to the surviving ids, here — the one path every tree mutation
        # shares — so a layer dropped by `draw_figure`/`replace_layer` cannot leave a stale credential, held
        # value or live stream behind (review round-2 M1). Done after `apply`, which reads the held/keys of
        # the layers it draws, and so that a change it refuses leaves them as they were.
        self._layer_keys = {
            key: value for key, value in self._layer_keys.items() if key in kept
        }
        self._layer_held = {
            key: value for key, value in self._layer_held.items() if key in kept
        }
        # A live layer is an object of the caller's own, which no drawer can build again. So a layer of that
        # name which a drawer did build is another one, and pushing to it would reach nothing on the map.
        live = custom_kind("holoviews")
        self._live_streams = {
            key: value
            for key, value in self._live_streams.items()
            if key in kept and candidate.layers.get(key).kind == live
        }
        self._follow_what_is_left()

    def _follow_what_is_left(self) -> None:
        """Move what stands for "the last one" off a layer that is no longer on the map.

        Two things name a layer that way. The layer added last is what :meth:`hover`, :meth:`on_tap`,
        :meth:`probe` and :meth:`popup` act on when no layer is named. :attr:`last_breaks` gives the class
        edges of the layer classified last. Both move only when the layer they stand for has gone: the first
        to the layer drawn on top, and the second to the layer classified before. On a map with nothing left
        both are `None`, so those methods refuse in their own words.

        Examples:
            - The layer added last is removed, and the one drawn on top of those left takes over:
                ```python
                >>> from digitalearth.interactive import InteractiveMap
                >>> m = InteractiveMap().add_layer("a", name="first").add_layer("b", name="second")
                >>> m._last_layer_id, m.remove_layer("second")._last_layer_id
                ('second', 'first')

                ```
            - With no layer left, a method that needs one says so:
                ```python
                >>> from digitalearth.interactive import InteractiveMap
                >>> m = InteractiveMap().add_layer("a", name="only").remove_layer("only")
                >>> m.on_tap(print)
                Traceback (most recent call last):
                    ...
                ValueError: on_tap() needs a source layer — add a builder call or pass source=

                ```
        """
        ids = self._layer_tree.ids
        if self._last_layer_id is not None and self._last_layer_id not in ids:
            self._last_layer_id = ids[-1] if ids else None
        self._layer_breaks = {
            key: value for key, value in self._layer_breaks.items() if key in ids
        }
        if self._unfiled_breaks() is not None:
            left = list(self._layer_breaks.values())
            self.last_breaks = left[-1] if left else None

    def _unfiled_breaks(self) -> list[Any] | None:
        """Return what :attr:`last_breaks` holds when it belongs to no layer on the map, else `None`.

        Asked by identity, because two layers classified alike have equal breaks and are two layers.

        Returns:
            The breaks, while the layer a builder has just classified is not on the map yet, and after the
            layer they belong to has gone. `None` when a layer on the map has them, or there are none.

        Examples:
            - The breaks of a classified layer belong to it once it is on the map, and equal ones do not:
                ```python
                >>> from digitalearth.interactive import InteractiveMap
                >>> m = InteractiveMap()
                >>> m.last_breaks = [0.0, 5.0, 9.0]  # as a builder does before it adds its layer
                >>> m._unfiled_breaks()
                [0.0, 5.0, 9.0]
                >>> m = m.add_layer("classified", name="c")
                >>> m._unfiled_breaks() is None
                True
                >>> m.last_breaks = [0.0, 5.0, 9.0]
                >>> m._unfiled_breaks()
                [0.0, 5.0, 9.0]

                ```
        """
        for filed in self._layer_breaks.values():
            if filed is self.last_breaks:
                return None
        return self.last_breaks

    def draw_figure(self, figure: FigureSpec) -> Self:
        """Draw a figure into this map, bringing it from whatever it showed before.

        This tier's counterpart of the 3-D scene's `draw_figure`, with the same plumbing difference the
        static tier has: :meth:`_change` derives a candidate's sources from `self._sources` (filtered to the
        tree), not from the incoming figure, so the figure's own sources are installed here first — otherwise
        :meth:`~digitalearth.interactive.render.renderer.Renderer.apply` would have nothing to open.

        A layer the map and the figure both hold is still this map's own, so it is drawn with what its builder
        was given and no figure can carry, such as a colormap object, wherever the figure describes that
        property as the map does. A layer of the figure that only has the name of one on the map is drawn from
        its description alone, as it would be on an empty map, and what was held for the old one is let go.
        :meth:`_keeps` tells the two apart, and says when it cannot.

        Args:
            figure: The figure to draw. Its panel's :class:`~digitalearth.base.spec.Viewport` set the display
                CRS at construction; here its layers are drawn in order and its title and any `set_bounds`
                framing reapplied. An `object:` (in-memory) source is replayed in process, so the scene that
                registered it must stay alive until this returns; a path or URL source has no such constraint.

        Returns:
            This map (chainable). A figure that is refused leaves the map showing, and describing, what it
            did before the call.

        Raises:
            CapabilityError: when a layer is of a kind this tier keeps rather than draws.
            KeyError: when a layer names a kind this tier does not draw.
            ValueError: when the figure is framed on a region that this map's CRS cannot show.

        Examples:
            - A figure drawn into an empty map reads back as the figure that described it:
                ```python
                >>> from digitalearth.interactive import InteractiveMap
                >>> first = InteractiveMap(crs=4326).text(4.9, 52.4, "Amsterdam", name="city")
                >>> second = InteractiveMap(crs=4326).draw_figure(first.figure_spec)
                >>> second.layer_ids
                ['city']
                >>> second.figure_spec.to_dict() == first.figure_spec.to_dict()
                True

                ```
            - A map that already shows something is brought to the figure: its own layers go, and the
              figure's layers come with their data:
                ```python
                >>> from pyramids.feature import FeatureCollection
                >>> from digitalearth.interactive import InteractiveMap
                >>> well = {
                ...     "type": "Feature",
                ...     "geometry": {"type": "Point", "coordinates": [4.9, 52.4]},
                ...     "properties": {},
                ... }
                >>> wells = FeatureCollection.from_features([well], crs=4326)
                >>> source = InteractiveMap(crs=4326).points(wells, name="wells")
                >>> m = InteractiveMap(crs=4326).text(4.9, 52.4, "Amsterdam", name="city")
                >>> m.draw_figure(source.figure_spec).layer_ids
                ['wells']
                >>> sorted(m.figure_spec.sources), len(m.layers)
                (['wells'], 1)

                ```
            - The map's own label, edited in its figure, keeps the hook its builder was given. A label of
              another map has the same generated id and does not get it:
                ```python
                >>> from dataclasses import replace
                >>> from digitalearth.interactive import InteractiveMap
                >>> m = InteractiveMap(crs=4326).text(4.9, 52.4, "Delft", hooks=[print])
                >>> figure, label = m.figure_spec, m.get_layer("text-1")
                >>> props = {**label.symbology.props, "opts": {"text_color": "red"}}
                >>> label = replace(label, symbology=replace(label.symbology, props=props))
                >>> _ = m.draw_figure(replace(figure, layers=figure.layers.replace(label)))
                >>> m._held_for("text-1")
                {'opts': {'hooks': [<built-in function print>]}}
                >>> other = InteractiveMap(crs=4326).text(4.5, 52.2, "Leiden")
                >>> m.draw_figure(other.figure_spec)._held_for("text-1")
                {}

                ```
            - A figure holding a caller's own object cannot be drawn from its description. It is refused,
              and the map still shows what it did:
                ```python
                >>> from digitalearth.interactive import InteractiveMap
                >>> kept = InteractiveMap().add_layer("a caller's own object", name="obs").figure_spec
                >>> m = InteractiveMap().text(0.0, 0.0, "a", name="note")
                >>> m.draw_figure(kept)  # doctest: +ELLIPSIS
                Traceback (most recent call last):
                    ...
                digitalearth.base.capabilities.CapabilityError: ...keeps 'custom:holoviews' layers...
                >>> m.layer_ids
                ['note']

                ```

        See Also:
            from_figure: Builds the map as well, in the CRS the figure's viewport carries.
            figure_spec: The description this draws.
        """
        # Translate any recipe recorded by another tier to this tier's own before drawing, so a figure that
        # crossed from the web or static tier draws here instead of being refused for an unknown `via`. A
        # same-tier figure passes through unchanged.
        from digitalearth.base.areafills import filled_polygons
        from digitalearth.interactive.render.renderer import retarget_via

        figure = retarget_via(filled_polygons(figure, own="common"))
        # Any `set_bounds` framing the viewport carries: a map framed on a subregion would otherwise replay fit
        # to the full data extent. Reprojected here, before anything is drawn, because a region this map's CRS
        # cannot show is a refusal; a figure another tier described may carry one in any CRS.
        bounds = getattr(figure.panels[0].view, "bounds", None)
        if bounds is not None:
            bounds = bounds.to_crs(self.crs)
        # Read before the sources are replaced. The figure the map shows now is what the renderer reconciles
        # from, so it has to name the data the layers on the map were drawn from. Read afterwards, a layer
        # of this map's own named a source the incoming figure does not hold and the read itself raised; a
        # layer both figures hold named the incoming data on both sides, so it compared equal and was left
        # showing the old data.
        shown = self.figure_spec
        staying = {
            layer_id
            for layer_id in shown.layers.ids
            if self._keeps(shown, figure, layer_id)
        }
        own = (self._sources, self._furniture)
        beside = (self._layer_held, self._layer_keys, self._layer_breaks)
        self._sources = dict(figure.sources)
        self._furniture = list(figure.panels[0].furniture)
        # Before the change, because a drawer reads the first two. New tables rather than these with entries
        # taken out, so that a refusal can put these back.
        held, keys, breaks = beside
        self._layer_held = {key: held[key] for key in held if key in staying}
        self._layer_keys = {key: keys[key] for key in keys if key in staying}
        self._layer_breaks = {key: breaks[key] for key in breaks if key in staying}
        try:
            self._change(figure, before=shown)
        except BaseException:
            # The description was not installed, so the sources and the furniture go back with it: left
            # replaced, the map's own layers read sources that are gone and the map can no longer describe
            # itself. What was held beside its layers goes back for the same reason.
            self._sources, self._furniture = own
            self._layer_held, self._layer_keys, self._layer_breaks = beside
            raise
        # This tier's figure_spec does not carry a title, so a same-tier round trip has nothing to restore;
        # a title carried across from a tier whose figure records one is set best-effort. `self.title` is the
        # plain attribute `render()` reads.
        title = figure.title or figure.panels[0].title
        if title:
            self.title = title
        if bounds is not None:
            self.set_bounds(bounds)
        return self

    def _keeps(self, shown: FigureSpec, figure: FigureSpec, layer_id: str) -> bool:
        """Whether a layer on the map is still there in a figure, edited or not, or has given up its name.

        Generated ids make the second usual: the first raster of any map is `raster-1`. A layer that only has
        the name must not be drawn with what the old one held, so the two are told apart by what they draw.

        - A layer that reads data this map registered, under whichever of its sources, is the map's own. No
          other map registers under this map's namespace.
        - A layer that reads anything else, such as a file, is the same one when its kind and its source are.
        - A layer that reads no data, such as a label or a basemap, is the same one when its kind is and it
          describes the same thing to draw: everything but its style and the caller's own keywords.

        Two cases cannot be told apart, because nothing in a description separates them. A layer of another
        map that reads the same file as the same kind is taken for this map's own, edited. A label whose text
        or place was edited in a figure, or a layer pointed at another file there, is taken for another layer;
        :meth:`replace_layer` says it is the same one.

        Args:
            shown: The figure on the map.
            figure: The figure it is brought to.
            layer_id: The layer, which `shown` holds.

        Returns:
            `True` for the same layer. `False` for another one of that name, and when `figure` has none.

        Examples:
            - A label in another colour is the same label, and one that says something else is not:
                ```python
                >>> from digitalearth.interactive import InteractiveMap
                >>> def label(text, **style):
                ...     return InteractiveMap(crs=4326).text(4.9, 52.4, text, **style).figure_spec
                >>> m = InteractiveMap()
                >>> m._keeps(label("Delft"), label("Delft", text_color="red"), "text-1")
                True
                >>> m._keeps(label("Delft"), label("Leiden"), "text-1")
                False

                ```
            - Two maps number their layers alike, and each registers its own data:
                ```python
                >>> from pyramids.feature import FeatureCollection
                >>> from digitalearth.interactive import InteractiveMap
                >>> well = {
                ...     "type": "Feature",
                ...     "geometry": {"type": "Point", "coordinates": [4.9, 52.4]},
                ...     "properties": {},
                ... }
                >>> wells = FeatureCollection.from_features([well], crs=4326)
                >>> mine = InteractiveMap(crs=4326).points(wells)
                >>> theirs = InteractiveMap(crs=4326).points(wells)
                >>> mine.layer_ids == theirs.layer_ids
                True
                >>> shown = mine.figure_spec
                >>> mine._keeps(shown, shown, "points-1")
                True
                >>> mine._keeps(shown, theirs.figure_spec, "points-1")
                False

                ```
        """
        if layer_id not in figure.layers:
            return False
        was, now = shown.layers.get(layer_id), figure.layers.get(layer_id)
        if now.source_id is None or was.source_id is None:
            return (was.kind, was.source_id, _drawn_without_data(was)) == (
                now.kind,
                now.source_id,
                _drawn_without_data(now),
            )
        source = figure.sources[now.source_id]
        if source.uri.startswith(f"{OBJECT_SCHEME}:{self._objects_ns}:"):
            return True
        return was.kind == now.kind and shown.sources.get(was.source_id) == source

    @classmethod
    def from_figure(cls, figure: FigureSpec, **scene_kwargs: Any) -> Self:
        """Build a map and draw a figure into it — the round trip the description seam exists for.

        A map describes itself with :attr:`figure_spec`, the description survives ``to_dict()``/``from_dict()``,
        and this draws it again. :func:`digitalearth.api.to_backend` dispatches here for
        ``backend="interactive"``.

        Args:
            figure: The figure to draw.
            **scene_kwargs: Passed to the constructor — ``width``, ``height``, ``tiles``, ``strict``; a ``crs``
                here overrides the one the figure's viewport carries.

        Returns:
            The map, with every layer drawn.

        Examples:
            A round trip is exercised in ``tests/`` under the ``interactive`` environment (the builders this
            replays need the HoloViz stack, so no doctest runs it here).
        """
        view = figure.panels[0].view
        kwargs: dict[str, Any] = {}
        crs = getattr(view, "crs", None)
        if crs is not None:
            kwargs["crs"] = crs
        scene = cls(**{**kwargs, **scene_kwargs})
        scene.draw_figure(figure)
        return scene

    @classmethod
    def from_share_url(cls, url: str, **scene_kwargs: Any) -> Self:
        """Rebuild a map from a URL produced by ``share_url`` (IN-14).

        The decode half of :meth:`~digitalearth.interactive.app.dashboard.DashboardMixin.share_url`: it reads the
        ``?state=`` blob, decodes the figure and draws it through :meth:`from_figure`. A figure that carried
        only path/URL sources reconstructs fully; one whose sources were in-memory could not be encoded in
        the first place, so there is no half-open case here.

        Args:
            url: A URL (or bare query string) carrying a ``state=`` parameter ``share_url`` wrote.
            **scene_kwargs: Passed to the constructor, overriding what the figure's viewport carries.

        Returns:
            The map, with every layer drawn.

        Raises:
            ValueError: when the URL carries no ``state=`` parameter.

        Examples:
            - A map encoded with ``share_url`` is rebuilt from the link, display CRS and all (needs no
              engine for a sourceless map):
                ```python
                >>> from digitalearth.interactive import InteractiveMap
                >>> url = InteractiveMap(crs=4326).share_url()
                >>> InteractiveMap.from_share_url(url).crs
                4326

                ```
            - A URL with no ``state=`` is refused rather than silently returning an empty map:
                ```python
                >>> from digitalearth.interactive import InteractiveMap
                >>> InteractiveMap.from_share_url("https://host/app?tab=1")  # doctest: +ELLIPSIS
                Traceback (most recent call last):
                    ...
                ValueError: no shareable state in ...

                ```
        """
        import base64
        import json
        from urllib.parse import parse_qs, urlparse

        query = urlparse(url).query or url.lstrip("?")
        values = parse_qs(query).get("state")
        if not values:
            raise ValueError(
                f"no shareable state in {url!r}; expected a ?state= parameter from share_url()"
            )
        state = json.loads(base64.urlsafe_b64decode(values[0].encode("ascii")))
        return cls.from_figure(FigureSpec.from_dict(state), **scene_kwargs)

    def get_layer(self, layer_id: str) -> LayerSpec:
        """Return the description of one layer, by id.

        Args:
            layer_id: The layer to look up.

        Returns:
            Its :class:`~digitalearth.base.spec.LayerSpec` — kind, source, symbology, band and visibility.

        Raises:
            KeyError: if no layer has that id, naming the ids that do.

        Examples:
            - What a builder recorded, read back by id:
                ```python
                >>> from digitalearth.interactive import InteractiveMap
                >>> InteractiveMap().add_layer("mine", name="obs").get_layer("obs").kind
                'custom:holoviews'

                ```
        """
        self._require_layer(layer_id)
        return self._layer_tree.get(layer_id)

    def remove_layer(self, layer_id: str) -> Self:
        """Take a layer off the map, by id.

        Args:
            layer_id: The layer to remove.

        Returns:
            This map (chainable).

        Raises:
            KeyError: if no layer has that id, naming the ids that do — a silent no-op here would look
                exactly like a layer that refused to go away.

        Note:
            The **id** goes back to the pool, so a name removed and asked for again is handed back
            unsuffixed: an id is reserved exactly while the layer is on the map, which is the lifetime all
            four tiers share (:func:`~digitalearth.base.spec.layer.free_layer_id`).

            The in-memory **data** is not forgotten. A `figure_spec` captured before the removal still names
            it, and drawing that figure again needs it; :meth:`close` is where this map lets its data go.

        Examples:
            - A layer added and then removed leaves nothing behind:
                ```python
                >>> from digitalearth.interactive import InteractiveMap
                >>> m = InteractiveMap().add_layer("mine", name="obs")
                >>> m.remove_layer("obs").layer_ids
                []
                >>> m.layers
                []

                ```
        """
        self._require_layer(layer_id)
        self._change(self._figure_with(self._layer_tree.remove(layer_id)))
        # What the map kept beside the layer went with the change; only the id is given back here.
        self._issued_ids.discard(layer_id)
        return self

    def set_visible(self, layer_id: str, visible: bool = True) -> Self:
        """Show or hide a layer, by id.

        The layer stays on the map and in its description — which is what lets it be switched back on, and
        what tells a saved figure that the layer is there but not drawn.

        Args:
            layer_id: The layer to toggle.
            visible: Whether it is drawn.

        Returns:
            This map (chainable).

        Raises:
            KeyError: if no layer has that id, naming the ids that do.

        Warns:
            UserWarning: when the element has no keyword to say it with — a basemap, a `dynamic=True` layer
                whose `DynamicMap` has produced no frame yet, or an object handed to :meth:`add_layer` that
                HoloViews has no option tree for at all. The layer stays drawn and the warning says so
                (:func:`~digitalearth.interactive.render.renderer._show`).

        Note:
            Every layer is hidden **on its element**: Bokeh takes `visible=False` and draws nothing for it,
            while the overlay `render()` composes is unchanged. That includes a layer of the caller's own.
            The tier holds no *description* to rebuild such an element from — which is why
            `custom:holoviews` is named in the renderer contract's `UNDRAWN_KINDS` — but it does hold the
            object, and hiding it is the same `.opts()` call. It used to be described hidden and nothing
            more, so a caller was told the layer was hidden while `render()` went on drawing it, without
            even the warning above (review H8).

        Examples:
            - A hidden layer is still described, and comes back on:
                ```python
                >>> import warnings
                >>> from digitalearth.interactive import InteractiveMap
                >>> m = InteractiveMap().add_layer("mine", name="obs")
                >>> with warnings.catch_warnings():  # a str has no `visible` option, so this warns
                ...     warnings.simplefilter("ignore", UserWarning)
                ...     m.set_visible("obs", False).figure_spec.layers.is_visible("obs")
                False
                >>> with warnings.catch_warnings():
                ...     warnings.simplefilter("ignore", UserWarning)
                ...     m.set_visible("obs").figure_spec.layers.is_visible("obs")
                True

                ```
        """
        self._require_layer(layer_id)
        self._change(
            self._figure_with(self._layer_tree.set_visible(layer_id, bool(visible)))
        )
        return self

    def move_layer(self, layer_id: str, index: int) -> Self:
        """Move a layer in draw order, by id.

        Args:
            layer_id: The layer to move.
            index: Its position afterwards, counted as a list index is — `0` is the bottom, `-1` the top. A
                layer moves within its band: reordering the data layers is what a layer switcher does, and
                dragging the basemap over them is not.

        Returns:
            This map (chainable).

        Raises:
            KeyError: if no layer has that id.
            IndexError: if the position is outside the map, or outside the layer's band.

        Note:
            This reaches the picture: `render()` overlays :attr:`layers` bottom first, and :meth:`_change`
            rebuilds that list in the new order.

        Examples:
            - Two layers, reordered by id:
                ```python
                >>> from digitalearth.interactive import InteractiveMap
                >>> m = InteractiveMap().add_layer("under", name="under")
                >>> m = m.add_layer("over", name="over")
                >>> m.move_layer("over", 0).layer_ids
                ['over', 'under']
                >>> m.layers
                ['over', 'under']

                ```
        """
        # Asked here rather than left to `LayerTree.move`, so an unknown id is refused in the same words as
        # every other layer-management call on this tier: the tree names itself, the facade names the map.
        self._require_layer(layer_id)
        self._change(self._figure_with(self._layer_tree.move(layer_id, index)))
        return self

    def filter(self, layer_id: str, expression: Any) -> Self:
        """Show only some rows of a vector layer, by id.

        The filter is part of the layer's description, written as the web tier writes it, so it survives storing
        the figure and drawing it on another tier.

        Args:
            layer_id: The layer to filter.
            expression: A filter from :mod:`digitalearth.base.rowfilter`, such as `RangeFilter("depth", low=10)`; the
                JSON expression one writes, such as `[">=", ["get", "depth"], 10]`; or `None` to show every row.

        Returns:
            This map (chainable).

        Raises:
            CapabilityError: when the layer draws a raster, which has no rows.
            KeyError: when no layer has that id, or its table has no such column.
            ValueError: when the expression is one this tier cannot read. The map is left as it was.

        Examples:
            - Only the deep wells:
                ```python
                >>> from digitalearth.base.rowfilter import RangeFilter       # doctest: +SKIP
                >>> from digitalearth.interactive import InteractiveMap       # doctest: +SKIP
                >>> m = InteractiveMap().points(wells, name="wells")          # doctest: +SKIP
                >>> _ = m.filter("wells", RangeFilter("depth", low=100))      # doctest: +SKIP
                >>> m.get_layer("wells").filter                               # doctest: +SKIP
                ('>=', ('get', 'depth'), 100)

                ```
        """
        self._require_layer(layer_id)
        if isinstance(expression, RowFilter):
            expression = expression.to_expression()
        elif expression is not None:
            filter_from_expression(expression)  # called for its refusal
        layer = replace_fields(self.get_layer(layer_id), filter=expression)
        self._change(self._figure_with(self._layer_tree.replace(layer)))
        return self

    def _layer_data(self, layer_id: str) -> Any:
        """Return the opened source a layer draws, or `None` for a layer drawn from none.

        Args:
            layer_id: The layer's id.

        Raises:
            KeyError: when no layer has that id.
        """
        self._require_layer(layer_id)
        return self._renderer._source_object(self.figure_spec, self.get_layer(layer_id))

    def replace_layer(self, layer: LayerSpec) -> Self:
        """Swap a layer's description for another, keeping its id and its place in draw order.

        This is how a layer is restyled or re-pointed after it has been drawn: the drawer builds the element
        again from the new description, since a HoloViews element carries the options it was built with.

        What the builder was given and a description cannot carry — a colormap object, a tuple, a callable — is
        still drawn with, for each property the replacement describes as it was described before. A property
        given another value is drawn with that value. The object is kept, so the first description brings it
        back (:class:`HeldValues`).

        **A layer of the caller's own is the exception**, because there is no description to build it from. A
        replacement that changes only what the figure *says* about such a layer — its label, its band,
        whether it is drawn — is honoured, and one that changes what the element *is* is refused: its kind,
        its source, its slice, its symbology, its filter or its group. Hand the new object to
        :meth:`add_layer` instead (:data:`~digitalearth.interactive.render.renderer.KEPT_KINDS`).

        Args:
            layer: The new description. Its id names the layer it replaces.

        Returns:
            This map (chainable).

        Raises:
            CapabilityError: if the replacement names a kind this tier does not draw, naming the kind and the
                backend that has no drawer for it. Raised off the declaration, before a description is built
                or the engine is touched. It subclasses `ValueError`, so a caller catching that catches this.
                Also for a layer this tier *keeps* rather than draws, as above — refused before the first
                layer is drawn, so a refused replacement leaves the map exactly as it was.
            KeyError: if no layer has that id, naming the ids that do.
            ValueError: if `layer` is not a `LayerSpec`, or if it draws from data and names no `source_id`:
                the drawers read the source out of the figure, and a missing one reaches the drawer as
                `None` and fails somewhere it cannot explain.

        Examples:
            - A layer re-described keeps its id and its place:
                ```python
                >>> from dataclasses import replace
                >>> from digitalearth.interactive import InteractiveMap
                >>> m = InteractiveMap().add_layer("mine", name="obs")
                >>> _ = m.replace_layer(replace(m.get_layer("obs"), label="Observations"))
                >>> m.get_layer("obs").label
                'Observations'

                ```
            - A dash pattern is a tuple, which is held beside the layer. The replacement names another one,
              and the line is drawn with that:
                ```python
                >>> from dataclasses import replace
                >>> from pyramids.feature import FeatureCollection
                >>> from digitalearth.interactive import InteractiveMap
                >>> road = {
                ...     "type": "Feature",
                ...     "geometry": {"type": "LineString", "coordinates": [[4.9, 52.4], [5.1, 52.1]]},
                ...     "properties": {},
                ... }
                >>> roads = FeatureCollection.from_features([road], crs=4326)
                >>> m = InteractiveMap(crs=4326).lines(roads, name="road", line_dash=(4, 2, 1))
                >>> m.style_of(0)["common"]["line_dash"]
                (4, 2, 1)
                >>> layer = m.get_layer("road")
                >>> props = {**layer.symbology.props, "opts": {"line_dash": "dotted"}}
                >>> new = replace(layer, symbology=replace(layer.symbology, props=props))
                >>> m.replace_layer(new).style_of(0)["common"]["line_dash"]
                'dotted'
                >>> m.replace_layer(layer).style_of(0)["common"]["line_dash"]
                (4, 2, 1)

                ```
        """
        # By type before by id: `getattr(layer, "id", None)` made the id lookup fail first, so a caller who
        # passed the id where the description belongs was answered "no layer None on this map" — an id they
        # never wrote, about an argument that was not a description at all (review M9, the static tier's L1).
        if not isinstance(layer, LayerSpec):
            raise ValueError(
                f"{type(self).__name__}.replace_layer needs a LayerSpec — the new description, not an id; "
                f"got {type(layer).__name__}"
            )
        self._require_layer(layer.id)
        # The first production caller of `Capabilities.require` (D-10). A replacement is the one
        # layer-management call that can name a **new kind**, so it is the one that can ask this tier for
        # something it does not have — and refusing here, off the declaration, refuses before a description
        # is built or the engine is touched. Without it the refusal came from the drawer table, part-way
        # through a reconcile, and said nothing about what the tier declares.
        CAPABILITIES.require(layer.kind, caller="InteractiveMap.replace_layer")
        if layer.source_id is None and kind_info(layer.kind).takes != "none":
            raise ValueError(
                f"layer {layer.id!r} is a {layer.kind!r} layer, which draws from data, so its replacement "
                f"needs a source_id; got None"
            )
        self._change(self._figure_with(self._layer_tree.replace(layer)))
        return self

    def _replace_holding(self, layer: LayerSpec, **keywords: Any) -> Self:
        """Replace a layer's description, and hold some of the caller's keywords beside the new one.

        For a change that adds to a keyword a figure cannot carry, as :meth:`selectable` adds its tools to
        the caller's own tool objects. :meth:`replace_layer` alone would let go of those objects, because the
        new description gives the keyword another value.

        Args:
            layer: The new description, as :meth:`replace_layer` takes it.
            **keywords: The engine keywords to draw it with in place of what it describes, by name.

        Returns:
            This map (chainable). When the replacement is refused, what the map held is put back.

        Raises:
            CapabilityError: as :meth:`replace_layer` raises it.
            KeyError: as :meth:`replace_layer` raises it.
            ValueError: as :meth:`replace_layer` raises it, and for a keyword the engine refuses.

        Examples:
            - One hook becomes two, which no figure can say:
                ```python
                >>> from digitalearth.interactive import InteractiveMap
                >>> m = InteractiveMap(crs=4326).text(4.9, 52.4, "Delft", name="city", hooks=[print])
                >>> _ = m._replace_holding(m.get_layer("city"), hooks=[print, repr])
                >>> m._held_for("city")
                {'opts': {'hooks': [<built-in function print>, <built-in function repr>]}}

                ```
        """
        before = self._layer_held
        held = self._held_for(layer.id)
        held[OPTS_KEY] = {**held.get(OPTS_KEY, {}), **keywords}
        self._layer_held = {
            **before,
            layer.id: HeldValues(held, layer.symbology.props),
        }
        try:
            return self.replace_layer(layer)
        except BaseException:
            self._layer_held = before
            raise

    def _require_layer(self, layer_id: Any) -> None:
        """Refuse an id this map does not draw, naming the ids it does.

        Written once because five public methods ask the same question, and a refusal that named neither the
        id nor the alternatives is the one a caller cannot act on.

        Args:
            layer_id: The id the caller passed.

        Raises:
            KeyError: when no layer has that id.
        """
        if layer_id not in self._layer_tree:
            raise KeyError(
                f"no layer {layer_id!r} on this map; its layers are {self.layer_ids}"
            )

    @property
    def viewport(self) -> Viewport:
        """Where the map is looking, as a value.

        Returns:
            A :class:`~digitalearth.base.spec.Viewport` in the CRS this tier places data in. It carries no
            centre, zoom or bounds: a Bokeh figure is framed by what the viewer pans and zooms to rather
            than by a region set before it is drawn, which is what
            :data:`~digitalearth.interactive.capabilities.CAPABILITIES` records under `absent["domain"]`.

        Examples:
            - The view reports the CRS the map places data in, Web Mercator by default:
                ```python
                >>> from digitalearth.interactive import InteractiveMap
                >>> view = InteractiveMap().viewport
                >>> view.crs, view.center, view.zoom
                (3857, None, None)

                ```
            - A map built in another display CRS says so:
                ```python
                >>> from digitalearth.interactive import InteractiveMap
                >>> InteractiveMap(crs=4326).viewport.crs
                4326

                ```
        """
        return Viewport(crs=self.crs)

    def add_layer(
        self,
        layer: Any,
        *,
        kind: str | None = None,
        name: str | None = None,
        visible: bool = True,
        band: str | None = None,
        source: Any = None,
        symbology: Any = None,
        key: Any = None,
        held: Mapping[str, Any] | None = None,
        color_field: str | None = None,
    ) -> Self:
        """Register a HoloViews/GeoViews element as a map layer and return ``self`` (chainable).

        The low-level entry point the capability mixins build on — every builder method ends here.

        A builder of a drawn kind passes ``layer=None`` and a ``symbology``: the layer is described first
        and its drawer builds the element from that description, which is what "render from the description"
        means here.

        An object you build yourself is a **custom layer**: what a figure keeps is its description — an id, the
        kind `custom:holoviews`, a label, a band and whether it is visible — and never the object, which has no
        description to write. The object stays with the scene that was handed it, so a figure saved and loaded
        again names the layer but cannot rebuild it, and another backend cannot draw it at all
        (:mod:`digitalearth.base.custom` says which case a reader is in).

        Args:
            layer: Any HoloViews/GeoViews element (or overlay-able object), or ``None`` for a layer of a
                kind this tier draws — that one is built by its drawer from ``symbology``.
            kind: The registered, engine-neutral kind the layer is — ``"raster"``, ``"points"``, … A kind
                listed in :data:`~digitalearth.interactive.render.renderer.DRAWN_KINDS` is drawn from its
                description; ``None`` makes it a custom layer (``custom:holoviews``).
            name: The caller's own name for the layer, used as its id when it is free and as its label.
            visible: Whether the layer is described as visible — and, for a kind this tier draws, applied:
                the drawer is asked for it and the element is hidden when the tree says the layer is not
                drawn (its own flag, and its group's).
            band: The draw-order band, for a kind that does not imply one — what a custom layer needs,
                since the engine name says nothing about what it draws.
            source: What the layer draws, recorded under its id; ``None`` for a layer drawn from no data.
            symbology: How it looks, as values — the description its drawer reads.
            key: A credential the layer's drawer needs, held on the map rather than in ``symbology`` so a
                figure written to JSON carries no API key. ``None`` for every layer that needs none.
            held: The engine values this layer's drawer needs that a description cannot carry — a colormap
                object, a tile provider, and the half of the caller's own keywords JSON cannot spell (the
                rest is described, since M3). A value the drawer reads by name is filed by that name; the
                keyword and style buckets are filed *nested*, under their own keys, and
                :func:`held_props` merges each into the described mapping of the same name. Held on the
                map for the same reason ``key`` is; see :func:`describe`. ``None`` for a layer whose
                description says everything about it.
            color_field: The name of the value a **custom** layer's colour encodes. A hand-built element
                publishes no colour encoding of its own, so without this the layer has no colour key and
                :meth:`colorbar`/:meth:`legend` refuse it (#349). Naming it publishes
                ``Encoding.by_field("color", color_field)`` for the layer; it fills only the custom case,
                since a drawn kind brings its own ``symbology``. ``None`` (default) leaves the layer keyless.

        Returns:
            The same map instance, so builder calls chain: ``m.field(dem).basemap().coastlines()``. A drawer
            that declined to draw the layer leaves the map as it was — the description, the registered
            source, the held key and the id are all let go again, so nothing names a layer that was never
            drawn.

        Raises:
            KeyError: when ``kind`` is one this tier draws but ``symbology`` records no ``via`` it has a
                recipe for — a builder routed to a kind without saying how it drew it. The refusal names
                the recipes that kind is drawn by.
            Exception: whatever the layer's drawer raises — an
                :class:`~digitalearth.base.crs.OffLimbError` from a warp that places nothing, a ``KeyError``
                for a column the data does not have — re-raised after the layer is let go exactly as a
                declined one is.

        Examples:
            - Two layers of one band register in call order and return the map for chaining (any object
              can stand in for a HoloViews element here — the registry does not inspect it):
                ```python
                >>> from digitalearth.interactive import InteractiveMap
                >>> m = InteractiveMap()
                >>> m.add_layer("raster-layer").add_layer("vector-layer") is m
                True
                >>> m.layers
                ['raster-layer', 'vector-layer']

                ```
            - A ``band`` decides where the element lands, not the order it was added in: a reference layer
              registered second is drawn beneath the data layer registered first:
                ```python
                >>> from digitalearth.interactive import InteractiveMap
                >>> m = InteractiveMap().add_layer("observations")
                >>> m = m.add_layer("grid", name="grid", band="reference")
                >>> m.layers
                ['grid', 'observations']
                >>> m.layer_ids
                ['grid', 'holoviews-1']

                ```
            - With the engine installed, real elements register the same way:
                ```python
                >>> import holoviews as hv                       # doctest: +SKIP
                >>> m = InteractiveMap()                         # doctest: +SKIP
                >>> m.add_layer(hv.Points([(0, 0)])).layers    # doctest: +SKIP
                [:Points   [x,y]]

                ```
        """
        # A builder that says what it drew is described; one that does not is a caller's own object,
        # which has no description to write beyond the fact that it exists
        # (:mod:`digitalearth.base.custom`).
        from digitalearth.interactive.render.renderer import DRAWN_KINDS

        self._guard_element_crs(layer, caller="add_layer")
        resolved = kind or custom_kind("holoviews")
        layer_id = self._layer_id(resolved.split(":")[-1], name)
        # A custom layer publishes no colour encoding of its own, so `color_field` is the caller's one way to
        # say what it varies by — recorded as the colour encoding a key hangs on, exactly as a builder's is,
        # under the same `via="custom"` marker the static and web tiers set (#349). `custom:holoviews` is a
        # KEPT kind (drawn by being held, never from a recipe), so the marker is descriptive and never reaches
        # the via-dispatch in `renderer.make_draw`. A drawn kind carries its own `symbology`, so the two
        # cannot both be given.
        if color_field is not None:
            if symbology is not None or resolved in DRAWN_KINDS:
                raise ValueError(
                    "add_layer(color_field=...) names the colour field of a custom layer, so it takes no "
                    "kind= and no symbology=; a drawn kind carries its own colour"
                )
            symbology = Symbology(
                props={"via": "custom"},
                encodings={"color": Encoding.by_field("color", color_field)},
            )
        # Everything from here to the draw is undone together if any of it raises. The layer is described
        # before its drawer runs, so a drawer that refuses — an off-limb warp, `strict=True`, a column that
        # is not there — would otherwise leave the figure naming a layer nothing drew, its data registered
        # for the life of the process, and every later layer inserted at an index counted past the ghost.
        try:
            if key is not None:
                self._layer_keys[layer_id] = key
            self._index_layer(
                layer_id,
                name,
                kind=resolved,
                visible=visible,
                band=band,
                source=source,
                symbology=symbology,
            )
            if held:
                recorded = self._layer_tree.get(layer_id).symbology.props
                self._layer_held[layer_id] = HeldValues(dict(held), recorded)
            if resolved in DRAWN_KINDS:
                # The element is built from the description rather than handed in: the builder passed `None`
                # and its drawer makes the real one, which is what "render from the description" means.
                drawn = self._renderer.draw_layer(self.figure_spec, layer_id)
                if drawn is None:
                    self._forget_layer(layer_id)
                    return self
                layer = drawn.element
        except BaseException:
            self._forget_layer(layer_id)
            raise
        # Placed where the description puts it, not where the call happened to arrive. The tree orders by
        # draw-order band, so a basemap added last still goes under the data and a graticule added first
        # still goes over it — and the list `_compose` overlays cannot disagree with the figure the map
        # reports, which is what it did when a builder had to remember to insert at the front itself.
        self.layers.insert(self._layer_tree.ids.index(layer_id), layer)
        self._note_last_layer(layer_id)
        breaks = self._unfiled_breaks()
        if breaks is not None:
            self._layer_breaks[layer_id] = breaks
        return self

    def _note_last_layer(self, layer_id: str) -> None:
        """Make a just-added layer the one the toggles act on, unless it is an underlay added over data.

        A basemap, land or ocean is drawn beneath the data and carries no colorbar, legend or hover of its
        own, so `field(dem).basemap().colorbar(False)` means the raster. Before the layer tree, an underlay was
        inserted at the front of `layers` and so never became the layer these acted on; the web tier's
        `_last_layer_id` likewise counts data layers only. An underlay still takes the slot while nothing
        above the underlay band has been added, so a map of tiles alone can be configured at all.

        Args:
            layer_id: The layer just added.
        """
        held = self._last_layer_id
        if (
            held is not None
            and held in self._layer_tree
            and self._band_of(layer_id) == "underlay"
            and self._band_of(held) != "underlay"
        ):
            return
        self._last_layer_id = layer_id

    def _band_of(self, layer_id: str) -> str:
        """Return the draw-order band one of the map's layers sits in.

        Args:
            layer_id: A layer the tree holds.

        Returns:
            The band, as the renderer places it: the layer's own when it declared one, else its kind's.
        """
        band: str = self._renderer.band_for(self._layer_tree.get(layer_id))
        return band

    def _last_layer_index(self, method: str) -> int:
        """Return where in :attr:`layers` the layer the caller added last is drawn.

        Args:
            method: The public method asking, named in the refusal.

        Returns:
            The index of that layer's element. `layers` is kept in the tree's order — each element is
            inserted at its layer's tree index — so the tree index is the element's index too.

        Raises:
            ValueError: when the map has no layer yet.
        """
        if self._last_layer_id is None:
            raise ValueError(
                f"{method}() needs at least one layer — add a builder call first"
            )
        return self._layer_tree.ids.index(self._last_layer_id)

    def _kept_element(self, layer_id: str) -> Any:
        """Return the object this map overlays for one layer, for a layer no drawer produced.

        The renderer's record holds what its drawers built; a caller's own element is not in it, so this is
        the only place such an object can be found. Looked up the way :meth:`_last_layer_index` looks its
        own up — :attr:`layers` is kept in the tree's order, each element inserted at its layer's tree
        index, so the tree index is the element's index.

        Args:
            layer_id: The layer to look up.

        Returns:
            The element, or `None` for a layer this map overlays nothing for. The length check is what makes
            the index honest: writing an option onto the wrong layer's element would be worse than the
            no-op this tier did before (review H8), and the two lists agreeing is the invariant rather than
            something callers may rely on here.
        """
        ids = self._layer_tree.ids
        if layer_id not in ids or len(self.layers) != len(ids):
            return None
        return self.layers[ids.index(layer_id)]

    def _forget_layer(self, layer_id: str) -> None:
        """Drop a layer that was described but never drawn, and everything it registered.

        What :meth:`add_layer` calls for a layer its drawer declined or refused. Taking the entry out of the tree is
        not enough on its own: the source sits in the process-global object table, which holds a strong
        reference for the life of the process, and `figure_spec.sources` is filtered to the tree's layers, so
        nothing a caller reads would show it was still there. The id goes back to the pool too, so a caller
        who names a layer, watches it decline, and names it again gets the name they asked for; and a
        credential held for a layer nothing draws is a secret held for nothing.

        Only an object this map registered is taken out of that table. :meth:`_index_layer` registers an
        in-memory object under the map's namespace and the layer's id, and that registration is the only
        one this may undo. The reference a source holds is not always that one: a caller may hand a builder
        a `DataRef` they registered themselves, and a figure drawn in from another map brings that map's
        references with it. Forgetting whatever the reference named unregistered those too, under a caller
        who was still drawing the object elsewhere and under a map that was still showing it.

        The pointer :meth:`_note_last_layer` keeps goes too, when it named this layer. It is resolved by
        looking the id up in the tree, so leaving it behind made the next :meth:`colorbar` or
        :meth:`legend` answer `ValueError: tuple.index(x): x not in tuple` where those methods document a
        refusal naming themselves (review N8). It moves to the layer still drawn last rather than being
        cleared, because a map with layers left has a layer to toggle; only a map left with none refuses.
        The class edges its builder put in :attr:`last_breaks` go in the same way
        (:meth:`_follow_what_is_left`).

        Args:
            layer_id: The layer to forget. A layer the tree no longer holds is ignored, so a caller can
                forget one whose description was never finished.

        Examples:
            - Forgetting a layer whose data this map registered lets that data go, so a reference captured
              before no longer opens:
                ```python
                >>> from pyramids.feature import FeatureCollection
                >>> from digitalearth.interactive import InteractiveMap
                >>> well = {
                ...     "type": "Feature",
                ...     "geometry": {"type": "Point", "coordinates": [4.9, 52.4]},
                ...     "properties": {},
                ... }
                >>> wells = FeatureCollection.from_features([well], crs=4326)
                >>> m = InteractiveMap(crs=4326).points(wells, name="wells")
                >>> ref = m.figure_spec.sources["wells"]
                >>> m._forget_layer("wells")
                >>> m.layer_ids
                []
                >>> ref.open()  # doctest: +ELLIPSIS
                Traceback (most recent call last):
                    ...
                KeyError: "no object is registered as '...:wells'. ..."

                ```
            - A layer that a figure brought from another map is forgotten here, and its data stays with the
              map that registered it:
                ```python
                >>> from pyramids.feature import FeatureCollection
                >>> from digitalearth.interactive import InteractiveMap
                >>> well = {
                ...     "type": "Feature",
                ...     "geometry": {"type": "Point", "coordinates": [4.9, 52.4]},
                ...     "properties": {},
                ... }
                >>> wells = FeatureCollection.from_features([well], crs=4326)
                >>> first = InteractiveMap(crs=4326).points(wells, name="wells")
                >>> second = InteractiveMap.from_figure(first.figure_spec)
                >>> second._forget_layer("wells")
                >>> second.layer_ids, len(first.figure_spec.sources["wells"].open())
                ([], 1)

                ```
            - The name goes back to the pool, so it can be asked for again and comes back unsuffixed:
                ```python
                >>> from digitalearth.interactive import InteractiveMap
                >>> m = InteractiveMap().add_layer("mine", name="obs")
                >>> m._forget_layer("obs")
                >>> m.add_layer("mine again", name="obs").layer_ids
                ['obs']

                ```
        """
        if layer_id in self._layer_tree:
            self._layer_tree = self._layer_tree.remove(layer_id)
        self._issued_ids.discard(layer_id)
        ref = self._sources.pop(layer_id, None)
        own = f"{OBJECT_SCHEME}:{self._objects_ns}:{layer_id}"
        if ref is not None and ref.uri == own:
            forget_object(ref.uri)
        self._layer_keys.pop(layer_id, None)
        self._layer_held.pop(layer_id, None)
        self._live_streams.pop(layer_id, None)
        self._follow_what_is_left()

    def _held_for(
        self, layer_id: str, props: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        """Return the engine values one layer is drawn with.

        Args:
            layer_id: The layer being drawn.
            props: The properties it is described with. `None` reads them off the layer on the map.

        Returns:
            Those of the values its builder handed over that the description leaves standing
            (:meth:`HeldValues.under`), or an empty dict — which is what a figure read from disk, or drawn
            on another map, gives every layer.

        Examples:
            - What a label holds, as the map describes it and under a description with other hooks:
                ```python
                >>> from digitalearth.interactive import InteractiveMap
                >>> m = InteractiveMap(crs=4326).text(4.9, 52.4, "Delft", name="city", hooks=[print])
                >>> m._held_for("city")
                {'opts': {'hooks': [<built-in function print>]}}
                >>> m._held_for("city", {"opts": {"hooks": []}})
                {'opts': {}}

                ```
            - A layer whose description says everything holds nothing:
                ```python
                >>> from digitalearth.interactive import InteractiveMap
                >>> InteractiveMap().add_layer("mine", name="obs")._held_for("obs")
                {}

                ```
        """
        held = self._layer_held.get(layer_id)
        if held is None:
            return {}
        if props is None:
            props = self._layer_tree.get(layer_id).symbology.props
        return held.under(props)

    def _key_for(self, layer: LayerSpec) -> Any:
        """Return the credential a tile layer is drawn with.

        Args:
            layer: The layer's description.

        Returns:
            The key its builder was given, or `None` when there was none, and when the description names
            another provider by now: a key for one service is not sent to another. That includes another
            style of the same service, which has to be added with its key.

        Examples:
            - The key is used for the provider it was given for:
                ```python
                >>> from dataclasses import replace
                >>> from digitalearth.interactive import InteractiveMap
                >>> m = InteractiveMap().basemap("HERE.exploreDay", name="tiles", api_key="my-key")
                >>> layer = m.get_layer("tiles")
                >>> m._key_for(layer)
                'my-key'
                >>> props = {**layer.symbology.props, "provider": "MapTiler.Streets"}
                >>> other = replace(layer, symbology=replace(layer.symbology, props=props))
                >>> m._key_for(other) is None
                True

                ```
        """
        held = self._layer_held.get(layer.id)
        if held is not None and "provider" not in held.under(layer.symbology.props):
            return None
        return self._layer_keys.get(layer.id)

    def _guard_element_crs(self, element: Any, *, caller: str) -> None:
        """Refuse an element handed in directly whose CRS is not this map's display CRS (IN-16).

        The tier pre-reprojects every builder input through pyramids, so a layer built here is always in the
        display CRS. An element a caller builds and hands to :meth:`add_layer` (or to ``rasterize`` /
        ``datashade``) is not covered by that, and a GeoViews element silently drawn in the wrong CRS
        mis-registers with the rest of the map rather than failing — the mis-overlay GeoViews' own ``find_crs``
        calls worse than a crash. Both CRSs are named in the refusal when the mismatch resolves to EPSG codes;
        when it cannot (:func:`_epsg_of` returns ``None``), GeoViews still refuses a genuinely incompatible
        overlay at render time.

        **When it fires depends on the path.** :meth:`add_layer` calls this before it registers the element,
        so a bad-CRS custom layer is refused at the builder call. ``rasterize`` / ``datashade`` take the
        element as their ``source=`` and defer drawing to their drawer, so the guard runs there — at
        ``render``/compose time — not at the builder call. Either way the layer is refused rather than drawn
        misaligned; only the moment differs.

        Args:
            element: The object a caller handed in. ``None`` (a builder's drawn kind) and a plain HoloViews
                element (no ``crs`` — already in display coordinates by contract) are both left alone.
            caller: The public method quoted in the refusal.

        Raises:
            ValueError: when the element carries a CRS that resolves to a different EPSG code than the
                display CRS.
        """
        crs = getattr(element, "crs", None)
        if crs is None:
            return
        code = _epsg_of(crs)
        if code is not None and not same_crs(code, self.crs):
            raise ValueError(
                f"{caller}() was handed an element in EPSG:{code}, but this map's display CRS is "
                f"EPSG:{self.crs}; it would mis-register with the other layers. Reproject the data through "
                f"pyramids to the display CRS before building the element, or build the map with "
                f"InteractiveMap(crs={code})."
            )

    def _needs_reproject(self, data: Any) -> bool:
        """Whether `data` must be reprojected (via pyramids) to the display CRS.

        Args:
            data: A pyramids object exposing `.crs` and/or `.epsg` (`Dataset`/`FeatureCollection`).

        Returns:
            `False` when the data's CRS and the display CRS name the same reference system, however either
            is spelled; `True` otherwise.

        Note:
            This is a thin alias for :func:`digitalearth.base.display.needs_reproject`, kept because tier code
            and tests call it. :meth:`_to_display_source` calls the shared function **directly**, so overriding
            this method no longer changes what *that* method reprojects. The tier's other callers — `rgb`,
            `large_image`, `_display_gdf` and `tap_profile` — still consult it, so an override now applies to
            them and not to `_to_display_source`. Nothing in-tree overrides it.
        """
        return needs_reproject(data, self.crs)

    def _to_display_source(self, data: Any, *, band: int = DEFAULT_BAND) -> Source:
        """Reproject ``data`` to the display CRS through pyramids and wrap it as a :class:`Source`.

        The single display-CRS choke point every raster/vector builder calls (settling the tier's
        projection decision, option A: **pre-reproject in pyramids** — no cartopy anywhere). Inputs already
        in the display CRS pass through untouched; everything else goes through ``data.to_crs(self.crs)``
        (pyramids' warp for rasters, pyramids' ``FeatureCollection`` reprojection for vectors).

        Args:
            data: A pyramids ``Dataset`` / ``FeatureCollection`` (anything ``get_source`` accepts).
                Bare numpy arrays / ``Source`` objects pass straight through to extraction.
            band: 1-based band to extract for raster inputs.

        Returns:
            Source: the display-CRS view (``z``/``x``/``y``/``crs``/``metadata``).
        """
        return to_display_source(data, self.crs, band=band)

    def _skip_off_limb(self, layer: str, error: OffLimbError) -> Self:
        """Answer a layer that could not be drawn: skip it with a warning, or raise under ``strict``.

        The default is a **warning**, not a debug line: unlike the static tier there is no clipped globe
        here — the display CRS is Web Mercator or another unclipped projection — so a warp that places
        *none* of the data almost always means the source's CRS or geo-transform is wrong, and the only
        other symptom would be a layer that silently never appears.

        **Two causes arrive here, and the warning names the one it met** (review R2-L9). Since #325,
        :class:`~digitalearth.base.custom.MissingObject` is an `OffLimbError`, so `_skips_off_limb` catches
        a custom layer whose engine object is not in this process as well as a warp that placed nothing.
        Catching both is right — either way the layer has nothing to draw, which is the leniency
        :mod:`digitalearth.base.custom` prescribes — but the message was written for one of them and stated
        it as a fact, so a figure read back without its holoviews object was reported as
        ``none of the data could be placed in crs=3857``. That sends a caller to check a projection that is
        fine. The two are already distinguishable by type, so the cause is asked rather than assumed.

        Args:
            layer: The public builder that drew nothing, named in the log line.
            error: The error the builder raised — a `MissingObject` for an engine object this process does
                not hold, any other `OffLimbError` for a warp that placed none of the data. Its own message
                is quoted in the warning, and for a missing object that is the only place the layer id and
                the engine appear.

        Returns:
            The same map instance, so the skipped call still chains.

        Raises:
            OffLimbError: when the map was built with ``strict=True`` — the error itself, so a caller
                catching `MissingObject` still catches that.
        """
        if self.strict:
            raise error
        cause = (
            "the object this layer draws is not in this process"
            if isinstance(error, MissingObject)
            else f"none of the data could be placed in crs={self.crs!r}"
        )
        logger.warning(
            f"{layer}: {cause}, so the layer was skipped ({error}). "
            "Build the map with InteractiveMap(strict=True) to raise instead."
        )
        return self

    def _resolve_big_data_threshold(
        self,
        big_data_threshold: int | None = None,
        *,
        caller: str,
    ) -> int:
        """Resolve a builder's big-data cutoff: per-call value, else the map's attribute (#250).

        A per-call cutoff is checked by :func:`~digitalearth.base.bigdata.validate_big_data_threshold`, the
        shared guard the web tier applies too — so a negative cutoff is refused identically on both rather
        than raising on one tier and routing every layer, empty ones included, on the other.

        Args:
            big_data_threshold: The per-call override, or ``None`` to use the map's attribute.
            caller: The builder the keyword was written on, named in the error.

        Returns:
            The row/face count above which the calling builder routes through Datashader.

        Raises:
            ValueError: when the per-call cutoff is negative.
        """
        if big_data_threshold is None:
            return int(self.big_data_threshold)
        return validate_big_data_threshold(big_data_threshold, caller=caller)

    def _auto_style(self, source: Source) -> dict[str, Any]:
        """Return the :func:`~digitalearth.base.autostyle.auto_style` record for ``source``.

        The tier's single autostyle lookup — the same variable→style table (incl. the ECMWF-Magics match)
        the static ``Map`` consults, so a recognised field is coloured, contoured and labelled the same way
        on every tier. Imported lazily so importing the tier never pulls the style library in.

        Args:
            source: The display-CRS source whose variable drives the lookup.

        Returns:
            dict: the style record — always a ``cmap``, plus ``levels`` / ``units`` for a recognised field.
        """
        from digitalearth.base.autostyle import auto_style

        return auto_style(source)

    def _auto_levels(self, source: Source, levels: Any) -> Any:
        """Resolve contour levels: the caller's ``levels`` if given, else the autostyle levels (#230).

        Args:
            source: The display-CRS source whose variable drives the lookup.
            levels: The caller-supplied level count / edges, or ``None`` to auto-resolve.

        Returns:
            The levels to contour with, or ``None`` when the variable is unrecognised (the caller then
            applies its own fallback).
        """
        if levels is not None:
            return levels
        return self._auto_style(source).get("levels")

    def _auto_clabel(self, source: Source, clabel: str | None) -> str | None:
        """Resolve the colorbar label: the caller's ``clabel`` if given, else the autostyle units (#230).

        Never guesses: an unrecognised variable carries no units, and the colorbar is then left unlabelled
        exactly as before.

        Args:
            source: The display-CRS source whose variable drives the lookup.
            clabel: The caller-supplied colorbar label, or ``None`` to auto-resolve.

        Returns:
            The colorbar label, or ``None`` when neither the caller nor the style library supplies one.
        """
        if clabel is not None:
            return clabel
        return self._auto_style(source).get("units")

    def _auto_cmap(self, source: Source, cmap: str | None) -> str:
        """Resolve a colormap: the caller's ``cmap`` if given, else the autostyle default (DI.12).

        Defers to :func:`digitalearth.base.autostyle.auto_style` (the same variable→style lookup the static
        ``Map`` uses, incl. the ECMWF-Magics match) so a variable looks the same across tiers; falls
        back to ``"viridis"`` for an unrecognised field.

        Goes through :meth:`_auto_style`, like :meth:`_auto_levels` and :meth:`_auto_clabel`, so the three
        readers see one lookup and a subclass overriding it changes all three together.

        Args:
            source: The display-CRS source whose variable drives the lookup.
            cmap: The caller-supplied colormap, or ``None`` to auto-resolve.

        Returns:
            The colormap name to use.
        """
        return auto_cmap(source, cmap, lookup=self._auto_style)

    def _auto_cmap_for_band(self, dataset: Any, band: int, cmap: str | None) -> str:
        """Resolve a colormap from a raster band's **name**, without reading the band (#249).

        The windowed reader (:meth:`~digitalearth.interactive.builders.raster.RasterMixin.large_image`) must not
        materialise the array just to style it, so the autostyle lookup is fed a metadata-only
        :class:`Source`: :func:`~digitalearth.base.autostyle.auto_style` reads the variable name (and CF
        attributes), never the values, so a 1×1 placeholder array is enough to drive it.

        Args:
            dataset: A pyramids ``Dataset`` whose ``band_names`` name the variable.
            band: The 1-based band being rendered.
            cmap: The caller-supplied colormap, or ``None`` to auto-resolve.

        Returns:
            The colormap name to use.
        """
        if cmap is not None:
            return cmap
        import numpy as np

        names = list(getattr(dataset, "band_names", None) or [])
        variable = names[band - 1] if 1 <= band <= len(names) else ""
        placeholder = get_source(
            np.zeros((1, 1)), metadata={"variable": variable or ""}
        )
        return self._auto_cmap(placeholder, None)

    @staticmethod
    def _vdim_name(source: Source) -> str:
        """Return the value-dimension name for ``source`` (variable → z name → ``"value"``).

        The single naming recipe the raster/temporal builders share, so the value dimension is
        labelled consistently across ``field`` / ``quadmesh`` / ``timecube`` frames.

        Args:
            source: The display-CRS :class:`Source` whose value dimension is being named.

        Returns:
            The value-dimension name.
        """
        return source.metadata("variable", None) or source.z.name or "value"

    def _styled(
        self,
        element: Any,
        common: dict | None = None,
        bokeh: dict | None = None,
        owner: Any = None,
        element_name: str | None = None,
    ) -> Any:
        """Apply backend-agnostic style opts plus Bokeh-only frame opts to ``element``.

        Backend-agnostic options (``cmap``/``clim``/``alpha``/…) apply to whichever backend renders;
        the Bokeh-only frame (``width``/``height``/``tools``/``title``) is recorded for the Bokeh
        backend specifically, so the matplotlib save path ignores it instead of erroring.

        The applied options are also **recorded on the map**, keyed by the returned element, so a caller can
        read a layer's styling back through :meth:`style_of` / :attr:`layer_styles` instead of reaching into
        HoloViews' global option ``Store`` (which is where ``.opts()`` alone would leave them).

        Args:
            element: The HoloViews/GeoViews element to style.
            common: Backend-agnostic options; ``None``-valued entries are dropped.
            bokeh: Extra Bokeh-only options merged over the default frame.
            owner: The registered layer this element is a *frame* of, for a dynamic layer whose frames are
                drawn one per viewport. `None` for an element that is itself the layer.
            element_name: The HoloViews type name to validate ``**opts`` against (IN-13). A builder whose
                styled element is a lazy ``DynamicMap`` (the default-dynamic Datashader path) passes its known
                target — ``"RGB"`` / ``"Image"`` — because the wrapper's own type carries no options and its
                ``.type`` is ``None`` until a frame draws. ``None`` (default) derives it from ``element``.

        Returns:
            The styled element.
        """
        _require_holoviz()  # called for its actionable ImportError; no module name is needed here
        style = self._style_record(common, bokeh)
        # Validate the raw `**opts` surface against what this element actually takes, so a misspelt keyword is
        # refused with a did-you-mean rather than splatted unchecked into `.opts()` (IN-13 #437). The builder
        # may hand us the target name when the styled element is a lazy wrapper (a `DynamicMap` whose `.type`
        # is not yet resolved); otherwise we read it off the element, unwrapping a HoloMap/DynamicMap through
        # its resolved `.type` when it has one.
        from digitalearth.interactive.render.style_fold import validate_opts

        resolved_name = element_name or type(element).__name__
        if element_name is None and resolved_name in ("DynamicMap", "HoloMap"):
            target = getattr(element, "type", None)
            if target is not None:
                resolved_name = target.__name__
        validate_opts(style["common"], resolved_name)
        validate_opts(style["bokeh"], resolved_name)
        if style["common"]:
            element = element.opts(**style["common"])
        element = element.opts(backend="bokeh", **style["bokeh"])
        self._record_style(element, style, owner)
        return element

    def _style_record(
        self, common: dict | None = None, bokeh: dict | None = None
    ) -> dict:
        """Return the style :meth:`_styled` applies for these options, without an element to apply it to.

        Split out so a layer can file its style before it has drawn anything: a dynamic layer's frames are
        drawn lazily, and drawing one only to read its style back cost a full window read per layer.

        Args:
            common: Backend-agnostic options; ``None``-valued entries are dropped. `tools` is the exception:
                only Bokeh has them, so a caller's `tools` are joined with the builder's in the Bokeh half.
            bokeh: Extra Bokeh-only options merged over the default frame.

        Returns:
            dict: ``{"common": {...}, "bokeh": {...}}`` — the shape :meth:`style_of` reads back.
        """
        kept = {
            key: value for key, value in (common or {}).items() if value is not None
        }
        if isinstance(kept.get("clim"), list):
            # A figure stores the pair as a list; HoloViews takes a tuple and nothing else.
            kept["clim"] = tuple(kept["clim"])
        frame: dict = {**self._frame, **(bokeh or {})}
        asked = kept.pop("tools", None)
        if asked is not None:
            frame["tools"] = joined_tools(frame.get("tools"), asked)
        return {"common": kept, "bokeh": frame}

    def _record_style(self, element: Any, style: dict, owner: Any = None) -> None:
        """File the style of a just-drawn element, and of the layer it is a frame of.

        A dynamic layer is registered as a `DynamicMap` and redrawn as a fresh element per frame, so the
        style recorded against the frame answered for nothing a caller holds: `style_of` on a
        `large_image(dynamic=True)` layer read empty, and the dashboard's widgets — which look the style up
        to merge over it — passed such a layer by (review M17). The style is filed against the registered
        layer as well, when the frame says which one it belongs to.

        It has to *say*. Reading `self.layers[-1]` instead was a guess, and a wrong one: every builder
        styles its element before registering it, so while a builder styles, the last registered layer is
        still the **previous** one — a static layer drawn after a dynamic one overwrote the dynamic layer's
        style, and with it the widget values merged over it (review H3).

        The table is then trimmed to the registered layers plus this element. Every frame is a new object
        under a new `id()`, so the old keying grew one dead entry per pan — sixteen after fifteen of them —
        keyed by the id of a collected object, which another object may later be handed (review M18).

        Args:
            element: The element that was styled.
            style: What was applied to it.
            owner: The registered layer `element` is a frame of, or `None` when it is the layer itself.
        """
        self._styles[id(element)] = style
        if owner is not None:
            self._styles[id(owner)] = style
        live = {id(layer) for layer in self.layers} | {id(element)}
        if owner is not None:
            live.add(id(owner))
        self._styles = {key: held for key, held in self._styles.items() if key in live}

    def style_of(self, layer: Any) -> dict:
        """Return the style options :meth:`_styled` applied to ``layer``.

        The public read-back for the tier's styling: ``.opts()`` writes into HoloViews' global option
        ``Store`` and returns nothing a caller can inspect, so every builder's styling is recorded here as
        it is applied. The result is the *requested* styling, which is what a dashboard override has to be
        merged over; the resolved, HoloViews-side view of the same values stays available through
        ``holoviews.Store.lookup_options(backend, element, group)``.

        Args:
            layer: A registered layer — either the element itself, or its integer index in
                :attr:`layers` (negative indices count from the end).

        Returns:
            dict: ``{"common": {...}, "bokeh": {...}}`` — the backend-agnostic options and the Bokeh-only
            frame. Both are empty for a layer that never went through :meth:`_styled` (a tile basemap, a
            Natural-Earth feature, a raw element passed to :meth:`add_layer`).

        Raises:
            IndexError: when ``layer`` is an integer outside the registered layer range.

        Examples:
            - A builder's styling is readable straight off the map:
                ```python
                >>> from pyramids.dataset import Dataset                        # doctest: +SKIP
                >>> from digitalearth.interactive import InteractiveMap         # doctest: +SKIP
                >>> dem = Dataset.read_file("examples/data/acc4000.tif")        # doctest: +SKIP
                >>> m = InteractiveMap().field(dem, cmap="magma", opacity=0.5)    # doctest: +SKIP
                >>> m.style_of(0)["common"]["cmap"]                             # doctest: +SKIP
                'magma'

                ```
        """
        element = self.layers[layer] if isinstance(layer, int) else layer
        recorded = self._styles.get(id(element))
        if recorded is None:
            return {"common": {}, "bokeh": {}}
        return {"common": dict(recorded["common"]), "bokeh": dict(recorded["bokeh"])}

    @property
    def layer_styles(self) -> list[dict]:
        """The recorded style of every registered layer, in draw order.

        The whole-map view of :meth:`style_of`: one entry per layer, positionally aligned with
        :attr:`layers`, so the styling a builder *requested* can be read back off the map
        instead of being looked up in HoloViews' global option ``Store``. This is what the
        dashboard's widget overrides are merged over.

        Returns:
            list: one ``{"common": {...}, "bokeh": {...}}`` dict per entry of :attr:`layers`, as
            :meth:`style_of` returns it.

        Examples:
            - There is exactly one entry per layer, and a layer that never went through the styling
              path records nothing (the registry does not inspect what it is handed):
                ```python
                >>> from digitalearth.interactive import InteractiveMap
                >>> m = InteractiveMap().add_layer("raster-layer").add_layer("vector-layer")
                >>> len(m.layer_styles) == len(m.layers)
                True
                >>> m.layer_styles
                [{'common': {}, 'bokeh': {}}, {'common': {}, 'bokeh': {}}]

                ```
            - An empty map has no styles to report:
                ```python
                >>> from digitalearth.interactive import InteractiveMap
                >>> InteractiveMap().layer_styles
                []

                ```
            - With the engine installed, each builder's requested options show up in draw order:
                ```python
                >>> from pyramids.dataset import Dataset                       # doctest: +SKIP
                >>> from digitalearth.interactive import InteractiveMap        # doctest: +SKIP
                >>> dem = Dataset.read_file("examples/data/acc4000.tif")       # doctest: +SKIP
                >>> m = InteractiveMap().field(dem, cmap="magma", opacity=0.5)   # doctest: +SKIP
                >>> [style["common"]["cmap"] for style in m.layer_styles]      # doctest: +SKIP
                ['magma']

                ```

        See Also:
            style_of: the same record for one layer, by element or by index.
        """
        return [self.style_of(layer) for layer in self.layers]

    def _require_web_mercator(self, method: str) -> None:
        """Raise when a Web-Mercator-only decoration is requested on a non-3857 map.

        Bokeh tile basemaps (and GeoViews' Bokeh feature rendering) are EPSG:3857-only; on any
        other display CRS they would silently misalign with the pre-reprojected data layers, so
        the tier fails loudly instead.

        Args:
            method: The calling method's name (quoted in the error).

        Raises:
            ValueError: when ``self.crs`` is not ``3857``.
        """
        if not same_crs(self.crs, 3857):
            raise ValueError(
                f"{method}() needs the Web-Mercator display CRS (crs=3857) — Bokeh renders tiles/"
                f"features in EPSG:3857 only, and this map uses crs={self.crs!r}. Either build the "
                "map with InteractiveMap(crs=3857) (the default) or drop the decoration."
            )

    def _compose(self, layers: Any) -> Any:
        """Overlay layers in draw order.

        The one place the tier turns a sequence of elements into one figure, so a caller that renders a subset
        — the layer switcher, a dashboard widget restyling each layer on its own (#300) — composes exactly as
        `render` does rather than growing a second reduce beside it.

        Args:
            layers: The elements to overlay, bottom first.

        Returns:
            An empty `hv.Overlay` for none, the element itself for one, and their product otherwise.
        """
        _, hv = _require_holoviz()
        drawn = list(layers)
        if not drawn:
            return hv.Overlay([])
        if len(drawn) == 1:
            return drawn[0]
        return reduce(mul, drawn)

    #: The Bokeh built-in theme names :meth:`theme` accepts, besides a ``bokeh.themes.Theme`` instance. Held
    #: as a constant so the refusal can list them without importing bokeh until a theme is actually asked for.
    _BUILTIN_THEMES: tuple[str, ...] = (
        "caliber",
        "carbon",
        "contrast",
        "dark_minimal",
        "light_minimal",
        "night_sky",
    )

    def theme(self, theme: Any) -> Self:
        """Set the Bokeh theme every render of this map draws under (IN-18).

        A dark-mode map used to be expressible only by threading ``bgcolor`` through ``**opts`` at every
        builder call; this records one theme on the map instead, applied to the Bokeh renderer whenever the
        map composes (:meth:`render`, the dashboard widgets, :meth:`save`). It is a builder, so it chains with
        the rest.

        Args:
            theme: A Bokeh built-in theme name — one of :data:`_BUILTIN_THEMES` (``"dark_minimal"``,
                ``"night_sky"``, …) — or a ``bokeh.themes.Theme`` instance built from a YAML/JSON file or a
                dict. ``None`` clears the theme back to Bokeh's default.

        Returns:
            The same map instance, so builder calls chain.

        Raises:
            ValueError: for a string that is not one of the built-in theme names.

        Examples:
            - A built-in dark theme, set once and kept for every render:
                ```python
                >>> from digitalearth.interactive import InteractiveMap
                >>> InteractiveMap().theme("dark_minimal")._theme
                'dark_minimal'

                ```
            - An unknown name is refused, with the built-ins named:
                ```python
                >>> from digitalearth.interactive import InteractiveMap
                >>> InteractiveMap().theme("darkmode")  # doctest: +ELLIPSIS
                Traceback (most recent call last):
                    ...
                ValueError: unknown Bokeh theme 'darkmode'; choose one of [...] or pass a bokeh.themes.Theme

                ```
        """
        if isinstance(theme, str) and theme not in self._BUILTIN_THEMES:
            raise ValueError(
                f"unknown Bokeh theme {theme!r}; choose one of {list(self._BUILTIN_THEMES)} or pass a "
                f"bokeh.themes.Theme"
            )
        self._theme = theme
        return self

    def _apply_theme(self) -> None:
        """Apply this map's theme to the Bokeh renderer, so the next composition draws under it (IN-18).

        HoloViews holds the theme on its Bokeh renderer rather than on the element, so the theme is set there
        each time the map composes. The renderer's original theme is captured once — the first time any map
        applies one, before it is ever overwritten — and a map with ``_theme is None`` **restores** that
        captured default rather than leaving the renderer as the last themed map left it (M1). So
        ``theme(None)`` genuinely clears, and a themeless map does not inherit another map's theme; the cost
        is one idempotent write per render, which the global, process-wide ``hv.Store`` renderer theme makes
        unavoidable — it is not per-figure state.
        """
        _require_holoviz()  # registers the bokeh renderer and gives the actionable error when absent
        import holoviews as hv

        global _ORIGINAL_BOKEH_THEME
        renderer = hv.Store.renderers["bokeh"]
        if _ORIGINAL_BOKEH_THEME is _THEME_UNSET:
            # Capture whatever was in force before this process first set a theme through us — Bokeh's own
            # default in the usual case — so a None-themed map can put it back.
            _ORIGINAL_BOKEH_THEME = renderer.theme
        renderer.theme = (
            self._theme if self._theme is not None else _ORIGINAL_BOKEH_THEME
        )

    def render(self) -> Any:
        """Compose the registered layers into one HoloViews object (overlaid with ``*``).

        Returns:
            The single element when one layer is registered, an ``hv.Overlay`` of all layers in draw
            order otherwise (an empty map renders as a blank ``hv.Overlay``). The overlay's order is the
            order :attr:`figure_spec` describes, because each element was placed where its layer's band
            put it rather than where the builder call happened to arrive.

        Raises:
            ImportError: when the ``interactive`` extra is not installed.

        Examples:
            - Two registered layers compose into an overlay in draw order (needs the engine):
                ```python
                >>> import holoviews as hv                                   # doctest: +SKIP
                >>> from digitalearth.interactive import InteractiveMap      # doctest: +SKIP
                >>> m = InteractiveMap()                                     # doctest: +SKIP
                >>> _ = m.add_layer(hv.Points([(0, 0)]))                   # doctest: +SKIP
                >>> _ = m.add_layer(hv.Points([(1, 1)]))                   # doctest: +SKIP
                >>> overlay = m.render()                                     # doctest: +SKIP
                >>> len(overlay)                                             # doctest: +SKIP
                2

                ```
            - An empty map renders as a blank overlay rather than raising:
                ```python
                >>> from digitalearth.interactive import InteractiveMap      # doctest: +SKIP
                >>> len(InteractiveMap().render())                           # doctest: +SKIP
                0

                ```
        """
        self._flush_deferred_tiles()
        self._redraw_basemaps()
        self._apply_theme()
        return self._furnished(self._projected(self._compose(self.layers)))

    # Note: the dashboard's widget paths call `_flush_deferred_tiles`, `_compose` and `_projected`
    # themselves rather than this method, because they compose from a *restyled* or *chosen* subset of the
    # layers rather than from all of them. A subclass overriding `render` to change how the figure is put
    # together should override `_compose`, which both routes share (review N10).

    def _flush_deferred_tiles(self) -> None:
        """Draw a basemap that was asked for before there was a figure to draw it on.

        `InteractiveMap(tiles=...)` records the provider and defers it, because the tile layer has to sit
        under layers that do not exist yet. This is where it is applied, once, and it has to run before the
        layers are read — it adds one.
        """
        if self._tiles_provider is not None and hasattr(self, "basemap"):
            provider, self._tiles_provider = self._tiles_provider, None  # apply once
            # The constructor's `tiles=` takes whatever the two methods take between them (#268), so it is
            # routed the same way they split it: a raw URL template to `tiles`, anything else to `basemap`.
            if isinstance(provider, str) and "://" in provider:
                self.tiles(provider)
            else:
                self.basemap(provider)

    def _redraw_basemaps(self) -> None:
        """Re-materialize a tile basemap whose drawn form no longer matches the projection.

        Builders draw eagerly, so a basemap added before :meth:`projection` froze a live Bokeh ``WMTS`` that
        cartopy cannot reproject (and clearing a projection must restore the ``WMTS``). This re-runs the
        basemap's drawer — which re-picks the static ``gv.RGB`` vs ``WMTS`` branch on ``_projection`` — but only
        for a basemap whose current element disagrees with ``_projection``, so an already-correct basemap is
        never re-fetched on a repeat render. A basemap with nothing to frame on yet is left untouched; the next
        render re-tries once a data layer gives it a frame. Runs from :meth:`render`, where the full layer set
        and the frame both exist, so it fixes every builder order, not just projection-first.
        """
        projected = self._projection is not None
        if projected:
            # Before the loop, which takes a refusal to mean that there is nothing to frame on yet.
            self._refuse_bbox_tiles("projection()")
        tree = self._layer_tree
        layers = self.figure_spec.layers
        for layer_id in tree.ids:
            spec = layers.get(layer_id)
            if spec is None or getattr(spec, "kind", None) != "basemap":
                continue
            idx = tree.ids.index(layer_id)
            is_static = type(self.layers[idx]).__name__ == "RGB"
            if is_static == projected:  # already matches the projection state
                continue
            try:
                drawn = self._renderer.draw_layer(self.figure_spec, layer_id)
            except ValueError:
                continue  # nothing to frame on yet — a later render re-tries once data gives a frame
            if drawn is not None:
                self.layers[idx] = drawn.element

    def _record_furniture(self, item: Furniture) -> Self:
        """Put an item on the panel, replacing one of the same kind: a map has one scale bar, not two.

        Args:
            item: The item.

        Returns:
            The same map instance.
        """
        self._furniture = [held for held in self._furniture if held.kind != item.kind]
        self._furniture.append(item)
        # A dashboard keeps the figures it has composed; this one has to be composed again.
        self._figure_generation += 1
        return self

    def _say_left_out(self, why: str) -> None:
        """Log which furniture a figure is drawn without.

        Args:
            why: What draws it instead of Bokeh.
        """
        from loguru import logger

        logger.warning(f"left out {[item.kind for item in self._furniture]}: {why}")

    def _has_size_key(self) -> bool:
        """Whether a layer sizes its markers by a column and wants a key for it."""
        for layer in self._layer_tree:
            size = layer.symbology.encodings.get("size")
            if size is not None and size.field is not None:
                if layer.symbology.props.get("size_key", True):
                    return True
        return False

    def _furnished(self, obj: Any, *also: Any) -> Any:
        """Return `obj` with the panel's furniture drawn on it.

        The last step of every route that composes a figure, after a basemap has been put under it: that takes
        the overlay apart, and with it what was set on the whole.

        Args:
            obj: The composed figure.
            *also: More hooks to run on the whole figure.

        Returns:
            `obj` unchanged when the panel has no furniture and no layer needs a key of sizes, or when a
            :meth:`projection` hands the map to matplotlib, which cannot draw a Bokeh control; the log then names
            what is left out. One element on its own is put in an overlay first: the furniture is drawn by a hook,
            and setting it on the element would replace the caller's own.
        """
        sized = self._has_size_key()
        if not self._furniture and not also and not sized:
            return obj
        if self._projection is not None:
            if self._furniture:
                self._say_left_out("a map with a projection() is drawn by matplotlib")
            return obj
        _, hv = _require_holoviz()
        from digitalearth.interactive.builders.sizes import draw_size_keys
        from digitalearth.interactive.decoration.furniture import furniture_hook

        if isinstance(obj, (hv.DynamicMap, hv.HoloMap)):
            if obj.type is not hv.Overlay:
                obj = obj.apply(_overlaid)
        elif not isinstance(obj, hv.Overlay):
            obj = _overlaid(obj)
        hooks = [
            *self._axis_hooks,
            *([draw_size_keys] if sized else []),
            furniture_hook(self._furniture, self.crs),
            *self._furniture_hooks.values(),
            *also,
        ]
        return obj.opts(hooks=hooks, backend="bokeh")

    def _projected(self, obj: Any) -> Any:
        """Return `obj` drawn in the map's projection, when one was asked for.

        Args:
            obj: The composed figure.

        Returns:
            The same figure carrying the projection, with each layer's style in the words of matplotlib, which
            draws it. Without a projection, the figure in the map's own CRS.
        """
        _require_holoviz()
        if self._projection is None:
            return self._in_own_crs(obj)
        from digitalearth.interactive.render.matplotlib_style import drawn_by_matplotlib

        return drawn_by_matplotlib(obj).opts(
            projection=self._projection, backend="matplotlib"
        )

    def _in_own_crs(self, obj: Any) -> Any:
        """Return `obj` with every layer drawn in the map's CRS.

        A raster is drawn where its numbers say. The layers that know their CRS are not: the engine converts them to
        Web Mercator unless it is told otherwise, and the two then share axes a million units apart.

        Args:
            obj: A composed figure of the live map, or a frame of one.

        Returns:
            `obj` unchanged in Web Mercator, or when no layer in it has a CRS.
        """
        if is_web_mercator(self.crs):
            return obj
        gv, hv = _require_holoviz()
        if isinstance(obj, (hv.DynamicMap, hv.HoloMap)):
            return obj.apply(self._in_own_crs)
        if not isinstance(obj, hv.Overlay) and getattr(obj, "crs", None) is None:
            return obj
        crs = gv.util.process_crs(self.crs)
        if not is_geographic(self.crs):
            # The engine cuts lines and polygons off at the edge of the area a CRS was made for, such as one zone of
            # UTM. The coordinates are in the CRS already, and hold outside it as well.
            crs = copy(crs)
            crs.bounds = _ANYWHERE
        options: dict[str, Any] = {"projection": crs, "show_bounds": False}
        if self._axis_hooks:
            own = hv.Store.lookup_options("bokeh", obj, "plot").kwargs.get("hooks")
            kept = [hook for hook in own or [] if hook not in self._axis_hooks]
            options["hooks"] = [*kept, *self._axis_hooks]
        # A copy: a layer alone on the map may be the caller's own element, and on another map too.
        return obj.opts(clone=True, backend="bokeh", **options)

    @property
    def _axis_hooks(self) -> list[Any]:
        """The hook that shows the axes, for a CRS the engine hides them in: neither degrees nor Web Mercator."""
        known = is_web_mercator(self.crs) or is_geographic(self.crs)
        return [] if known else [_show_axes]

    def to_html(
        self, *, title: str | None = None, offline: bool = False, fragment: bool = False
    ) -> str:
        """Return the map as an HTML page, or as a piece of HTML to paste into another page.

        Args:
            title: The page's title. `None` leaves HoloViews' own.
            offline: Put the scripts inside the page, about 3 MB, so it opens without the network. A basemap still
                needs it, and so does a formula in a title or a label; the log says so when the map has tiles.
            fragment: Return an `<iframe>` holding the whole page instead of the page itself. Its scripts and styles
                stay apart from the page it is pasted into, so several maps can share one page. A map with a
                projection returns the `<img>` of its picture directly instead, which needs no iframe isolation.

        Returns:
            The HTML.

        Raises:
            ImportError: when the `interactive` extra is not installed.

        Examples:
            - A report assembled from two maps:
                ```python
                >>> from digitalearth.interactive import InteractiveMap       # doctest: +SKIP
                >>> first = InteractiveMap().points(fc).to_html(fragment=True)  # doctest: +SKIP
                >>> first.startswith("<iframe")                               # doctest: +SKIP
                True

                ```

        See Also:
            save: write the page to a file.
        """
        _, hv = _require_holoviz()
        obj = self.render()
        if self._projection is not None:
            # Only matplotlib knows the projection; the live Bokeh page would be an ordinary Mercator map. The
            # same picture the notebook cell shows (:meth:`_as_picture`) becomes the page, or the fragment itself
            # — a picture carries its own pixels, so it needs no scripts and no iframe to isolate them.
            return self._picture_page(obj, hv, title=title, fragment=fragment)
        page = self._static_inline_html(obj, hv, title=title, offline=offline)
        if not fragment:
            return page
        return self._as_inline_iframe(page, pasted=True)

    def _refuse_bbox_tiles(
        self,
        what: str,
        *,
        reason: str = "draws the map with matplotlib",
        remedy: str = "save an .html page, or remove the layer first",
    ) -> None:
        """Refuse a WMS layer on a path that fetches tiles by column and row only.

        A WMS layer's ``provider`` is a ``{XMIN},{YMIN},{XMAX},{YMAX}`` bbox template; the static tile fetch
        (`geoviews.util.get_tile_rgb`) is XYZ-only and cannot fill it. Both the matplotlib draw (a
        `projection` or a raster `save`) and the non-Mercator basemap warp take that fetch, so each refuses a
        WMS layer up front rather than reaching the fetcher with an unfilled template. The default `reason`
        and `remedy` describe the matplotlib draw; the warp path overrides them.

        Args:
            what: What the caller asked for, for the message.
            reason: Why the caller cannot fetch a WMS layer, as the middle of the message.
            remedy: What the caller can do instead, as the end of the message.

        Raises:
            ValueError: when a layer is a WMS. A hidden one too: the fetch is attempted all the same.
        """
        for layer in self._layer_tree:
            address = layer.symbology.props.get("provider")
            if isinstance(address, str) and "{XMIN}" in address:
                raise ValueError(
                    f"{what} {reason}, which cannot fetch the WMS layer {layer.id!r}; {remedy}"
                )

    def save(self, path: Any, *, offline: bool = False, **kwargs: Any) -> Path:
        """Save the composed map — interactive HTML (Bokeh) or a raster via the matplotlib backend.

        Args:
            path: Output file (`str` or `pathlib.Path`). `*.html` writes one interactive Bokeh page that
                holds the map's data but loads its scripts from the network, so it needs a connection to
                open; `.png` and the other raster suffixes render through HoloViews' matplotlib backend
                (headless, no browser/selenium needed). A vector suffix is refused — see below.
            offline: For an `.html` page, put the scripts inside it so it opens without the network; see
                :meth:`to_html`.
            **kwargs: Forwarded to :func:`holoviews.save` (e.g. ``fmt``, ``dpi``).

        Returns:
            pathlib.Path: the file written — every tier's ``save`` returns a ``Path`` (#248), so the
            result can be opened, moved or asserted on without re-wrapping it.

        Raises:
            ImportError: when the ``interactive`` extra is not installed.
            ValueError: for a vector suffix (``.svg``/``.pdf``/``.pgf``). This tier declares
                ``export_vector`` absent, because its figure is a Bokeh canvas and a vector export is the
                static tier's — and the static tier declares that capability as its own alone. The
                matplotlib fallback the raster suffixes use would write those three too, so a caller asking
                for one got a file the declaration says the tier cannot produce, drawn by a renderer that
                is not this tier's (review L3). Build the same map with ``digitalearth.Map`` for a vector
                file.

        Examples:
            - The suffix picks the backend — ``.html`` is interactive Bokeh, ``.png`` renders
              headless through matplotlib (needs the engine):
                ```python
                >>> import holoviews as hv                                   # doctest: +SKIP
                >>> from digitalearth.interactive import InteractiveMap      # doctest: +SKIP
                >>> m = InteractiveMap().add_layer(hv.Points([(0, 0)]))    # doctest: +SKIP
                >>> m.save("map.html").name                                  # doctest: +SKIP
                'map.html'
                >>> m.save("map.png").suffix                                 # doctest: +SKIP
                '.png'

                ```
            - A vector file is the static tier's, and the refusal says so rather than writing one (it
              needs no engine: nothing is rendered for a call that cannot be honoured):
                ```python
                >>> from digitalearth.interactive import InteractiveMap
                >>> InteractiveMap().save("map.svg")           # doctest: +ELLIPSIS
                Traceback (most recent call last):
                    ...
                ValueError: InteractiveMap.save('map.svg') cannot write a vector file: ...

                ```
        """
        suffix = Path(str(path)).suffix.lower()
        if suffix in VECTOR_SUFFIXES:
            # Refused before the figure is rendered, so nothing is drawn and nothing is written for a call
            # that cannot be honoured. The reason is read from the declaration rather than repeated, so the
            # two cannot say different things (review L3).
            raise ValueError(
                f"InteractiveMap.save({str(path)!r}) cannot write a vector file: the interactive tier "
                f"declares export_vector absent - {CAPABILITIES.reason('export_vector')}. Build the map "
                f"with digitalearth.Map for {suffix}, or save .png or .html here."
            )
        _, hv = _require_holoviz()
        page = suffix == ".html"
        if page and offline:
            return self._save_html_page(path, kwargs, offline=True)
        if page and self._projection is not None:
            return self._save_html_page(path, kwargs, offline=False)
        if not page:
            self._refuse_bbox_tiles(f"save({Path(path).name!r})")
        obj = self.render()
        if not page and self._furniture and self._projection is None:
            self._say_left_out(
                f"{Path(path).name} is drawn by matplotlib; save .html to keep them"
            )
        if not page and self._projection is None:
            from digitalearth.interactive.render.matplotlib_style import (
                drawn_by_matplotlib,
            )

            obj = self._web_mercator_axes(drawn_by_matplotlib(obj))
        if suffix not in (".html", ".gif", ".mp4", ".webm"):
            # The drawn figure rather than what it is drawn from: HoloViews takes a layer that draws itself anew for a
            # page with controls, and asks for a browser to photograph it.
            obj = hv.renderer("matplotlib").get_plot(obj)
        hv.save(obj, path, backend="bokeh" if page else "matplotlib", **kwargs)
        return Path(path)

    def _save_html_page(self, path: Any, kwargs: dict, *, offline: bool) -> Path:
        """Write an ``.html`` page that :meth:`to_html` produces, for the two cases that bypass the Bokeh save.

        An ``offline`` page embeds its scripts; a projected map (``offline=False`` here, reached only when a
        projection is set) is the matplotlib picture, the same answer the cell and :meth:`to_html` give. Both
        take ``title=`` and nothing else — the Bokeh-specific ``fmt``/``dpi`` have nothing to act on, so a
        leftover keyword is refused rather than ignored.

        Args:
            path: The output ``.html`` path.
            kwargs: The forwarded keywords; only ``title`` is honoured, any other is an error.
            offline: Embed the scripts for an offline page; ``False`` writes the projected picture page.

        Returns:
            pathlib.Path: the file written.

        Raises:
            ValueError: when a keyword other than ``title`` is given.
        """
        title = kwargs.pop("title", None)
        if kwargs:
            how = (
                "save(offline=True)"
                if offline
                else "save() of a map with a projection()"
            )
            raise ValueError(
                f"{how} takes title= and nothing else; got {sorted(kwargs)}"
            )
        Path(path).write_text(
            self.to_html(title=title, offline=offline), encoding="utf-8"
        )
        return Path(path)

    def _web_mercator_axes(self, obj: Any) -> Any:
        """State the map's Web-Mercator projection on an image that mixes a metre raster with a geographic layer.

        A Web-Mercator map states no projection of its own — EPSG:3857 is Bokeh's default — so :meth:`save`
        draws the image on plain matplotlib axes. That is right for a raster and for shapes, which are all in
        the map's metres, but the Natural-Earth reference layers (``coastlines``, ``graticule``, ``features``)
        are cut in lon/lat whatever the display CRS is. On plain axes the degree layers and the metre raster
        share one coordinate space a million units apart, so the axes autorange to the degrees and push the
        raster off the frame (blank), or — when the two ranges do not even overlap — matplotlib raises on the
        empty intersection (``'vertices' must be 2D with shape (N, 2)``; #937). Naming the map's Web-Mercator
        projection builds a cartopy axis in metres, so GeoViews reprojects the geographic layers onto the
        raster rather than drawing them beside it — the same answer the explicit :meth:`projection` path gives.

        Args:
            obj: The composed figure, already restyled for matplotlib.

        Returns:
            ``obj`` carrying the Web-Mercator projection when the map is Web-Mercator and a layer sits in
            another CRS; ``obj`` unchanged otherwise, so a raster-only or all-metre save keeps its plain axes.
        """
        if not is_web_mercator(self.crs):
            return obj
        gv, _ = _require_holoviz()
        map_crs = gv.util.process_crs(self.crs)
        foreign = any(
            getattr(element, "crs", None) is not None
            and getattr(element, "crs", None) != map_crs
            for element in self.layers
        )
        return obj.opts(projection=map_crs, backend="matplotlib") if foreign else obj

    def show(self) -> Any:
        """Render the map and display it inline when IPython is available.

        Returns:
            The composed HoloViews object (which a notebook front-end renders richly).

        Raises:
            ImportError: when the ``interactive`` extra is not installed.
        """
        obj = self.render()
        try:
            from IPython.display import display

            display(obj)
        except (
            ImportError
        ):  # plain-script use: returning the object is all there is to show
            pass
        return obj

    def close(self) -> None:
        """Let go of the in-memory data this map registered.

        The object registry is process-global and holds strong references, so a session that builds maps
        keeps every dataset they drew until something says otherwise. This is the caller saying so. Closing
        twice is harmless, and a map that registered nothing has nothing to forget.

        An `object:` source in a `figure_spec` captured from this map cannot be opened afterwards — which is
        what "closed" means for a figure whose data lived only in this process. Save the data and reference
        it by path to keep such a figure readable.

        The credentials held for keyed basemaps go too, and with them the engine values held beside each
        layer: they are kept off the figure so it can be written down without them, and a closed map has
        nothing left to draw with them.

        What does **not** go is the figure: the layer tree, the elements already built and the pointer the
        toggles follow all survive, so a closed map still renders, saves and can have its colorbar or
        legend switched. Closing lets go of the *data*, not of the picture — a `colorbar()` after `close()`
        acts on a layer that is still there, which is why the pointer is not cleared here as it is in
        :meth:`_forget_layer` (review N8). Only a layer that was forgotten takes the pointer with it.

        Examples:
            - A map that drew nothing closes quietly, with no engine installed:
                ```python
                >>> from digitalearth.interactive import InteractiveMap
                >>> InteractiveMap().close()

                ```

        See Also:
            __exit__: calls this on the way out of a ``with`` block.
        """
        forget_namespace(self._objects_ns)
        self._layer_keys.clear()
        self._layer_held.clear()
        self._live_streams.clear()
        # Release the two registries the capability rows added (review L1): a `pn.state` periodic callback
        # (IN-10) keeps the event loop pinning the whole map after close unless it is stopped, and a linked
        # attribute table (IN-5) holds the map through its Selection1D subscriber. Stop each periodic
        # callback best-effort — a handle registered off-server may never have started — then drop both.
        for callback in self._session_callbacks:
            stop = getattr(callback, "stop", None)
            if callable(stop):
                try:
                    stop()
                except (
                    ValueError,
                    RuntimeError,
                ):  # already stopped / no running loop to detach from
                    pass
        self._session_callbacks.clear()
        self._table_links.clear()

    def __enter__(self) -> Self:
        """Enter the runtime context, returning the map.

        Returns:
            The same map, so ``with InteractiveMap() as m:`` binds this object and :meth:`close` runs on
            the way out.
        """
        return self

    def __exit__(self, *exc: Any) -> None:
        """Let the map's in-memory data go on the way out of a ``with`` block.

        Args:
            *exc: The exception triple, ignored — closing is unconditional, as it is for a file.
        """
        self.close()

    def _repr_mimebundle_(self, **kwargs: Any) -> Any:
        """Display the map in the cell of a notebook.

        There are three ways, and none needs anything imported or loaded first:

        - A map with a :meth:`~digitalearth.interactive.view.projection.ProjectionMixin.projection` is a picture, as
          large as the map. Only matplotlib knows the projection, and the live map would be a Web Mercator one.
        - A map with wind barbs, and any map in the `"static"` inline mode, is a page of its own inside the cell, with
          the scripts it needs (see :meth:`_as_inline_iframe`). It does not call back into Python.
        - Any other map is part of the notebook, which has its scripts loaded (see :func:`_load_engine`).

        An empty map is answered by its own `not self.layers` precondition rather than by catching the engine's
        `SkipRendering`: that signal also fires for a non-empty map the engine cannot draw, and such a failure must be
        seen, not vanish into a blank cell.

        Args:
            **kwargs: The Jupyter display protocol's `include`/`exclude` mime-type hints. IPython filters by them after
                the call, so they are accepted to match the protocol but not read here.

        Returns:
            A `(data, metadata)` mimebundle whose `data` carries the map as `text/html`, or an empty dict when the
            `interactive` extra is missing or the map has no layers, so that a cell shows nothing instead of raising.
        """
        try:
            import holoviews as hv
            from holoviews.core.options import Store
        except ImportError:
            return {}
        # Drawing changes the backend of the whole session. A display must not: the rest of the notebook would be drawn
        # by another one from here on.
        previous_backend = Store.current_backend
        try:
            obj = self.render()
            if not self.layers:
                return {}
            if self._projection is not None:
                return self._as_picture(obj, hv)
            hv.extension("bokeh", logo=False)
            if self._resolve_inline_mode() == "static" or self._has_barbs():
                page = self._static_inline_html(obj, hv)
                return {"text/html": self._as_inline_iframe(page)}, {}
            return hv.renderer("bokeh").components(obj)
        except ImportError:
            return {}
        finally:
            Store.current_backend = previous_backend

    def _has_barbs(self) -> bool:
        """Whether a layer is drawn by the script for wind barbs, which a notebook may not have loaded."""
        return any(type(layer).__name__ == "WindBarbs" for layer in self.layers)

    def _as_picture(self, obj: Any, hv: Any) -> Any:
        """Draw a map with a projection for a notebook.

        Args:
            obj: The composed figure.
            hv: The imported `holoviews` module.

        Returns:
            The mimebundle of a picture as large as the map. One with a slider beside it for a map that has frames.
        """
        renderer = hv.renderer("matplotlib").instance(dpi=_PICTURE_DPI)
        size = self.width / _PICTURE_DPI, self.height / _PICTURE_DPI
        sized = obj.opts(clone=True, fig_inches=size, backend="matplotlib")
        return renderer.components(sized)

    def _picture_page(  # pragma: no cover - body runs after _as_picture clears coverage's C-level trace
        self, obj: Any, hv: Any, *, title: str | None = None, fragment: bool = False
    ) -> str:
        """Draw a map with a projection as HTML, for a page or to paste into one.

        Reuses :meth:`_as_picture` so the page carries the very picture a notebook cell shows: an ``<img>``
        of a matplotlib render in the map's projection, as large as the map. A picture needs no scripts, so
        the fragment is the ``<img>`` on its own — not an ``<iframe>``, which only exists to isolate a live
        map's scripts.

        Args:
            obj: The composed figure from :meth:`render`.
            hv: The imported ``holoviews`` module (the caller's single import, reused).
            title: The page's ``<title>``; ``None`` leaves it off. Ignored for a fragment, which has no head.
            fragment: Return the ``<img>`` on its own instead of a whole page.

        Returns:
            The ``<img>`` fragment, or a standalone HTML page holding it.
        """
        data, _ = self._as_picture(obj, hv)
        picture = data["text/html"]
        if fragment:
            return picture
        head = f"<title>{html.escape(title)}</title>\n" if title else ""
        return (
            '<!DOCTYPE html>\n<html>\n<head>\n<meta charset="utf-8">\n'
            f"{head}</head>\n<body>\n{picture}\n</body>\n</html>\n"
        )

    def _resolve_inline_mode(self) -> str:
        """Resolve this map's inline mode to ``"widget"`` or ``"static"`` for the repr (#634).

        A per-instance ``inline=`` override (``self._inline``) wins when set; otherwise the
        ``interactive.inline`` package option is read. Only ``"static"`` switches to the whole-page HTML
        render — ``"widget"`` and ``"auto"`` both keep today's live-widget path, because this tier has no
        broken-stack detector (unlike the web tier's doctor) and #634 changes only the opt-in ``"static"``
        choice, never the default.

        Returns:
            ``"static"`` when the resolved mode is ``"static"``, else ``"widget"``.
        """
        from digitalearth.base.options import get_option

        mode = (
            self._inline
            if self._inline is not None
            else get_option("interactive.inline")
        )
        return "static" if mode == "static" else "widget"

    def _static_inline_html(
        self, obj: Any, hv: Any, *, title: str | None = None, offline: bool = False
    ) -> str:
        """Render ``obj`` to a whole HTML page, the same way :meth:`save` writes an ``.html`` file.

        Routes the rendered HoloViews object through :func:`holoviews.save` (``fmt="html"``, the Bokeh
        backend, its default ``resources="cdn"``) into an in-memory buffer, so the returned string is the
        standalone page — BokehJS referenced from the CDN — that a saved/exported notebook cell can render with
        no live kernel. This is the static-inline counterpart of ``save(path.html)``; it carries a real
        ``cdn.bokeh.org`` reference, unlike the live path's comm-handshake ``components()`` payload (#634).

        Args:
            obj: The composed HoloViews object from :meth:`render`.
            hv: The imported ``holoviews`` module (passed in so the caller's single import is reused).
            title: The page's title, or `None` for HoloViews' own.
            offline: Put the scripts inside the page instead of pointing at them.

        Returns:
            The complete standalone HTML document as a string.
        """
        import io

        buffer = io.StringIO()
        resources = "inline" if offline else "cdn"
        hv.save(
            obj, buffer, fmt="html", backend="bokeh", title=title, resources=resources
        )
        page = buffer.getvalue()
        if not offline:
            return page
        # By what is drawn: Bokeh keeps a hidden tile layer, and a projected map has its tiles in the page already.
        if any(type(layer).__name__ in ("WMTS", "Tiles") for layer in self.layers):
            from loguru import logger

            logger.warning(
                "offline=True puts the scripts in the page, but its basemap tiles still come from the network"
            )
        # What is still remote is not the map's: the page's icons, and a script for each Panel widget this session
        # has loaded that Panel ships no local copy of. A browser would ask for them as the page opens.
        page = _without_remote(page)
        # Panel's own style sheets for widgets, which a map does not have, are named inside the figure's data.
        return re.sub(
            r'"url":"https://cdn\.holoviz\.org/[^"]*"', _without_panel_style, page
        )

    def _as_inline_iframe(self, document: str, *, pasted: bool = False) -> str:
        """Wrap a standalone HTML ``document`` in an ``<iframe srcdoc>`` so a notebook runs its scripts (#644).

        A notebook frontend inserts a cell's ``text/html`` output into the page via innerHTML, and a
        ``<script>`` inserted that way never executes (an HTML-spec rule, not a sanitizer setting). Returning
        the full :meth:`_static_inline_html` page verbatim therefore rendered a blank cell even though the
        markup and BokehJS ``<script>`` tags were all present. An ``<iframe>`` whose ``srcdoc`` attribute holds
        the HTML-escaped document is parsed by the browser as the iframe's *own* top-level document, so its
        scripts run normally — the established pattern for embedding a standalone JS visualisation in a
        notebook. The frame is sandboxed to ``allow-scripts`` alone — the same token ``ops/browser.py`` uses
        for the identical standalone backend pages, which run (and reach their own iframe DOM) without
        ``allow-same-origin``; adding it would let the framed document remove its own sandbox. The frame is
        sized to the map's own width/height, with headroom for the Bokeh toolbar.

        Args:
            document: The complete standalone HTML page from :meth:`_static_inline_html`.
            pasted: Whether the frame goes into a page of the caller's own rather than a notebook's cell. Its
                toolbar may then save a picture and fill the screen.

        Returns:
            An ``<iframe srcdoc="…">`` element carrying the escaped document, as the ``text/html`` payload.
        """
        import html

        srcdoc = html.escape(document, quote=True)
        allowed = 'sandbox="allow-scripts"'
        if pasted:
            allowed = 'sandbox="allow-scripts allow-downloads" allowfullscreen'
        return (
            f'<iframe srcdoc="{srcdoc}" '
            f'width="{self.width + _IFRAME_SIDE_HEADROOM}" height="{self.height + _IFRAME_TOOLBAR_HEADROOM}" '
            f'style="border:none;" {allowed} '
            'loading="lazy"></iframe>'
        )
