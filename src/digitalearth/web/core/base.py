"""WebMapBase — the core MapLibre + deck.gl plumbing the web capability mixins build on.

``WebMapBase`` owns the layer registry (in add order), the display-CRS reproject-through-pyramids
plumbing, and the render/save/show lifecycle around the ``maplibre`` (py-maplibregl) anywidget. Capability
mixins (raster, vector, big-data, 3-D, temporal, decoration, export) live in sibling modules and add
``field()`` / ``choropleth()`` / … builder methods that call ``self.add_layer(...)``; the public
:class:`digitalearth.web.map.WebMap` composes the base with those mixins — mirroring the 2-D
``Map(GeoLayerBase, RasterMixin, …)``, the 3-D ``Scene3D(Scene3DBase, …)`` and the interactive
``InteractiveMap(InteractiveMapBase, …)`` patterns exactly.

MapLibre + deck.gl are a **renderer, not a GIS engine**: every layer is built from pyramids-sourced numpy /
GeoDataFrames (never xarray/rasterio/cartopy — see the tier's HARD RULE, enforced by
``tests/test_no_competitor_imports.py``). All CRS/reproject work happens upstream in pyramids
(``Dataset.spatial.to_crs``), and MapLibre and tile basemaps render in EPSG:3857 / lon-lat (EPSG:4326) only. A
builder places its data before it describes the layer, so the first draw is handed a frame already in the
display CRS; a layer drawn *back* from a description has nothing placed for it, so its drawer places it
then (:func:`placed_features`). Either way the warp happens once, and in pyramids.

The engine import is **lazy**: ``import digitalearth.web`` works without the ``web`` extra installed; only
calling a builder/render method raises an actionable ``ImportError`` (``pip install 'digitalearth[web]'``).
"""

import copy
import inspect
import math
import os
import pathlib
import uuid
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from dataclasses import replace as replace_fields
from functools import partial, wraps
from typing import Any, Self

from loguru import logger
from pyramids.base.crs import reproject_coordinates

from digitalearth.base.ask import UNSET, Unset
from digitalearth.base.bigdata import (
    DEFAULT_BIG_DATA_THRESHOLD as _SHARED_BIG_DATA_THRESHOLD,
)
from digitalearth.base.crs import OffLimbError, reproject
from digitalearth.base.custom import custom_kind
from digitalearth.base.display import (
    auto_cmap,
    needs_reproject,
    to_display_source,
)
from digitalearth.base.engines import supports
from digitalearth.base.guards import reject_raster, require_vector
from digitalearth.base.registry import (
    KIND_BANDS,
    band_of,
    forget_namespace,
    forget_object,
    kind_info,
    object_namespace,
)
from digitalearth.base.sources.source import Source
from digitalearth.base.spec import (
    DEFAULT_BAND,
    Bounds,
    DataRef,
    Encoding,
    FigureSpec,
    Furniture,
    LegendSpec,
    PanelSpec,
    Symbology,
    Viewport,
)
from digitalearth.base.spec.bounds import same_crs
from digitalearth.base.spec.layer import (
    LayerSpec,
    LayerTree,
    free_layer_id,
    layer_name,
)
from digitalearth.base.symbology import sample_cmap
from digitalearth.web.capabilities import CAPABILITIES
from digitalearth.web.client.page import PageWriter
from digitalearth.web.client.widget import map_widget_class
from digitalearth.web.interaction.events import MapEvents
from digitalearth.web.interaction.filters import drawn_filters
from digitalearth.web.interaction.linked import drawn_charts

#: The document title an exported page gets when the caller names none. Shared by every export entry
#: point, so a page, a PNG snapshot and an animation frame are titled alike.
DEFAULT_TITLE = "Digital-Earth map"

#: The constructor's zoom when the caller expresses no preference. A value comparison cannot distinguish an
#: explicit ``zoom=2`` from the default, and passing it is a choice — which is why the signature's default is
#: :data:`~digitalearth.base.ask.UNSET`, the same "not passed" the style keywords carry (#334).
_DEFAULT_ZOOM = 2

#: The world's width in pixels at zoom 0, for MapLibre and deck.gl alike.
_TILE_PIXELS = 512

#: The constructor's widget height in pixels when the caller names none, reused as the export-fallback map
#: height so the inline map matches the live widget's footprint (the two cannot drift apart).
_DEFAULT_HEIGHT = 500

#: The mime type of the static export fallback the repr injects, named once so the repr's negotiate/guard/assign
#: steps cannot drift apart.
_HTML_MIME = "text/html"

#: The pip extra / pixi env that provides the MapLibre + deck.gl engine, quoted in the lazy-import error.
_INSTALL_HINT = (
    "the web tier needs MapLibre GL JS + deck.gl (maplibre). "
    "Install it with `pip install 'digitalearth[web]'` "
    "(or, in this repo, `pixi install -e web`)."
)

#: Short style aliases → CartoCDN basemap slugs. A bare name resolves to the CartoCDN style URL; a full URL
#: (or a MapLibre style ``dict``) is passed through untouched. CartoCDN basemaps need no API token.
_STYLE_ALIASES = {
    "dark": "dark-matter",
    "light": "positron",
    "positron": "positron",
    "voyager": "voyager",
}

#: The only display CRS that places inline data correctly (see :meth:`WebMapBase._validate_display_crs`),
#: with the spellings a caller may write it as.
DISPLAY_CRS = 4326
_DISPLAY_CRS_SPELLINGS = frozenset(
    {4326, "4326", "EPSG:4326", "epsg:4326", "Epsg:4326"}
)

#: The feature count above which a vector builder auto-routes to a GPU deck.gl layer, unless the map or
#: the call overrides it (see :attr:`WebMapBase.big_data_threshold`).
#: Re-exported from :mod:`digitalearth.base.bigdata` so the tiers cannot drift apart on the number.
DEFAULT_BIG_DATA_THRESHOLD = _SHARED_BIG_DATA_THRESHOLD


def _patch_maplibre_html_encoding() -> None:
    """Shim ``maplibre``'s internal-file reader to UTF-8 (works around a Windows cp1252 crash).

    Upstream bug (py-maplibregl 0.3.6): ``maplibre._utils.read_internal_file`` opens its bundled JS with a
    bare ``open()``, so on Windows (cp1252 default) ``to_html``/``save`` crash with a ``UnicodeDecodeError``
    reading the widget JS. We rebind the reader to read UTF-8 across **every** already-imported ``maplibre``
    submodule that still references the original (not just ``_utils``/``map``) — some import it by name — so no
    stale bare-``open`` reader survives; modules imported *after* the patch pick up the shim from the patched
    ``_utils`` automatically. This lives entirely in *our* code (maplibre is never edited); the matching *write*
    bug is sidestepped by :meth:`WebMapBase.save` writing the HTML itself.

    This is a **permanent, self-gating** shim (kept in-house by design, not pending an upstream fix): it only
    patches on a platform whose default encoding actually fails to read the bundled JS, is applied once
    (idempotent), and is a no-op everywhere else.
    """
    import sys

    import maplibre._utils as _utils
    from maplibre._utils import get_internal_file_path

    original = _utils.read_internal_file
    if getattr(original, "_digitalearth_utf8", False):
        return

    # Self-gating: if the platform default encoding already reads the bundled JS (non-Windows, or once
    # upstream specifies utf-8), the shim is unnecessary — don't monkeypatch the dependency at all.
    try:
        with open(get_internal_file_path("srcjs", "pywidget.js")) as handle:
            handle.read()
        return
    except UnicodeDecodeError:
        pass  # the cp1252-on-Windows bug — install the shim below
    except OSError:
        pass  # could not probe (file moved/renamed) — patch defensively

    def read_internal_file(*args: Any, **kwargs: Any) -> str:
        with open(get_internal_file_path(*args, **kwargs), encoding="utf-8") as handle:
            return handle.read()

    read_internal_file._digitalearth_utf8 = True  # type: ignore[attr-defined]
    # Patch the canonical module first, then rebind every maplibre submodule that imported the reader by
    # name and still holds the original (e.g. `maplibre.map`) so no un-shimmed reference is left behind.
    _utils.read_internal_file = read_internal_file
    for name, module in sys.modules.items():
        if (
            name.startswith("maplibre")
            and getattr(module, "read_internal_file", None) is original
        ):
            module.read_internal_file = read_internal_file


def _require_maplibre() -> tuple:
    """Import and return `(MapOptions, <the widget class>)`, raising an actionable error when absent.

    The single lazy-import choke point every engine-touching method calls first, so that
    ``import digitalearth.web`` itself never needs the optional ``web`` extra. Also silences ``maplibre``'s
    optional-``shiny`` warning and applies the UTF-8 HTML shim (:func:`_patch_maplibre_html_encoding`).

    Returns:
        tuple: `(maplibre.MapOptions, LiveMap)` — the widget is the tier's own subclass of py-maplibregl's
            (:func:`~digitalearth.web.client.widget.map_widget_class`).

    Raises:
        ImportError: when the ``web`` extra is not installed, with the install command in the message.
    """
    try:
        import logging

        # maplibre logs a warning at import when the optional `shiny` binding is absent; quiet it.
        logging.getLogger("maplibre").setLevel(logging.ERROR)
        from maplibre import MapOptions

        widget_class = map_widget_class()
    except ImportError as err:
        raise ImportError(_INSTALL_HINT) from err
    _patch_maplibre_html_encoding()
    return MapOptions, widget_class


#: What the other tiers call the paint MapLibre writes a text with.
_TEXT_PAINT = {
    "text-color": "color",
    "text-halo-color": "halo_color",
    "text-halo-width": "halo_width",
}


def _portable_text_paint(kind: str, paint: Mapping[str, Any]) -> dict[str, Any]:
    """Return a text's paint under the names every tier reads, so a restyled one keeps its look on another tier.

    Args:
        kind: The layer's kind.
        paint: Its paint, in MapLibre's spelling.

    Returns:
        The colours and the halo of a `text` or `labels` layer. Empty for any other kind; a value that is an expression
        is left out, since only MapLibre can read one.
    """
    if kind not in ("text", "labels"):
        return {}
    return {
        name: paint[key]
        for key, name in _TEXT_PAINT.items()
        if isinstance(paint.get(key), (str, int, float))
    }


#: How far MapLibre tilts a map that names no limit of its own, in degrees.
_USUAL_MAX_PITCH = 60

#: How far it can be tilted at all.
MAX_PITCH = 85


def checked_pitch(pitch: Any, call: str) -> float:
    """Return a camera's tilt as a number of degrees, refusing one no map can have.

    Args:
        pitch: The tilt, from 0 (straight down) to :data:`MAX_PITCH`.
        call: What was called, for the message.

    Returns:
        The tilt.

    Raises:
        ValueError: when it is not a number from 0 to :data:`MAX_PITCH`. The map would be drawn at its limit instead,
            without a word.

    Examples:
        - A tilt that shows the horizon:
            ```python
            >>> from digitalearth.web.core.base import checked_pitch
            >>> checked_pitch(75, "WebMap()")
            75.0

            ```
        - No map is seen from the side:
            ```python
            >>> from digitalearth.web.core.base import checked_pitch
            >>> checked_pitch(90, "WebMap()")
            Traceback (most recent call last):
                ...
            ValueError: WebMap(): pitch goes from 0 (straight down) to 85 degrees; got 90

            ```
    """
    if not 0 <= float(pitch) <= MAX_PITCH:
        raise ValueError(
            f"{call}: pitch goes from 0 (straight down) to {MAX_PITCH} degrees; got {pitch}"
        )
    return float(pitch)


def _is_missing(value: Any) -> bool:
    """Whether ``value`` is a null marker, tolerating values ``pandas.isna`` refuses to judge.

    Args:
        value: One cell of a GeoDataFrame column.

    Returns:
        ``True`` only for a scalar null. A container is a value in its own right — ``pandas.isna``
        judges it element-wise, so a one-element array holding ``NaN`` would otherwise be replaced
        wholesale by ``None``.
    """
    import numpy as np
    import pandas as pd

    if isinstance(value, (np.ndarray, list, tuple, dict, set)):
        return False
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _is_date_like(value: Any) -> bool:
    """Whether ``value`` is one of the types GeoJSON cannot represent and :func:`_iso` therefore encodes.

    Args:
        value: One cell of a GeoDataFrame column.

    Returns:
        ``True`` for a date, time, duration or period in any of its stdlib, numpy or pandas spellings.
    """
    import datetime as dt

    import numpy as np
    import pandas as pd

    # datetime and Timestamp subclass date; Timedelta subclasses timedelta; time is separate.
    return isinstance(
        value,
        (dt.date, dt.time, dt.timedelta, np.datetime64, np.timedelta64, pd.Period),
    )


def _iso(value: Any) -> Any:
    """Return one value as JSON can write it: dates as ISO text and arrays as lists.

    Args:
        value: One cell of a GeoDataFrame column.

    Returns:
        `None` for a missing value, ISO-8601 text for a date-like one, a list of such values for an array, and
        `value` itself for anything else — which is what lets a mixed column keep its other entries.
    """
    import datetime as dt

    import numpy as np
    import pandas as pd

    if _is_missing(value):
        return None
    if isinstance(value, np.ndarray):
        # `tolist` gives plain numbers, but turns a time in nanoseconds into a bare count of them.
        return [
            _iso(each)
            for each in (value if value.dtype.kind in "mM" else value.tolist())
        ]
    if isinstance(value, (dt.timedelta, np.timedelta64)):
        # Neither a plain datetime.timedelta nor a numpy scalar has isoformat(); pandas' wrapper has.
        return pd.Timedelta(value).isoformat()
    if isinstance(value, np.datetime64):
        return pd.Timestamp(value).isoformat()
    if isinstance(value, (dt.date, dt.time)):
        return value.isoformat()
    if isinstance(value, pd.Period):
        return str(value)
    return value


def _iso_series(series: Any) -> Any:
    """Encode a series with dates or arrays as ``object`` dtype, with missing values as real ``None``.

    Built element-wise into an explicit ``object`` Series rather than via ``.map`` / ``.where``: pandas 3
    infers a ``str`` dtype for those, whose missing marker is a float ``nan``, and ``json.dumps`` writes
    that as the invalid JSON literal ``NaN`` instead of ``null``.

    Args:
        series: The column to encode.

    Returns:
        An ``object``-dtype Series carrying the same index.
    """
    import pandas as pd

    return pd.Series(
        [_iso(value) for value in series], index=series.index, dtype=object
    )


def _date_encoded(series: Any) -> Any:
    """Return ``series`` with its dates and arrays as JSON can write them, or ``None`` when it needs no change.

    Args:
        series: One column of the frame about to be serialised.

    Returns:
        The encoded Series, or ``None`` to leave the column exactly as it is.
    """
    import numpy as np
    import pandas as pd
    from pandas.api.types import is_datetime64_any_dtype, is_timedelta64_dtype

    dtype = series.dtype
    if isinstance(dtype, pd.CategoricalDtype):
        # A categorical wraps its real dtype in `.categories`; a repeated timestamp column is routinely
        # stored this way, and it matched none of the checks below.
        dtype = dtype.categories.dtype
    if (
        is_datetime64_any_dtype(dtype)
        or is_timedelta64_dtype(dtype)
        or isinstance(dtype, pd.PeriodDtype)
    ):
        return _iso_series(series)
    if series.dtype == object and any(
        isinstance(value, np.ndarray) or _is_date_like(value) for value in series
    ):
        # Scans for *any* date-like value rather than sampling the first non-null one: a column of
        # ["n/a", date(...)] is just as unserialisable as one in the other order, and sampling made the
        # outcome depend on row order. The scan stops at the first hit.
        return _iso_series(series)
    return None


@dataclass(frozen=True)
class _Described:
    """A queue entry standing for a layer the renderer draws from its description.

    The queue is what orders layers into their bands — `_queue_in_band` inserts by the kind's band, and
    `remove_layer` gives the slot back. A converted layer keeps a place in it so that ordering keeps
    working unchanged; what the place holds is a *reference* to the description rather than a closure over
    a compiled MapLibre layer, which is the whole point of the seam.

    Attributes:
        layer_id: The layer this stands for.
    """

    layer_id: str

    @property
    def _digitalearth_layer_id(self) -> str:
        """The id `remove_layer` matches queue entries on.

        Returns:
            The layer's id, so a described layer is removed by the same path as a queued closure.
        """
        return self.layer_id


@dataclass(frozen=True)
class _DeckOverlay:
    """A queue entry standing for the deck.gl overlay the page composes.

    deck.gl owns **one** overlay per page: the widget's ``add_deck_layers`` sends ``addDeckOverlay``, and a
    second call replaces the first rather than adding to it. So the deck layers are collected over the whole
    queue and handed over together, and this marker is the slot the collection reads
    :attr:`WebMapBase._deck_layers` — the layers the builders that record no description accumulate — at.

    It is a queue entry rather than the closure it replaced because a closure could only call the widget,
    and calling it once per builder is exactly what would drop every overlay but the last.

    One overlay does **not** mean one z-position: the widget builds it interleaved, so each layer in it is
    inserted into MapLibre's own layer stack and carries the style layer it draws beneath as ``beforeId``
    (:func:`_anchored`). Without that every deck layer drew above every style layer, whatever the queue
    said, because the overlay is handed over after the whole queue (review H6).

    The layers gathered *here* are the exception: this marker is one slot standing for all of them, so it
    describes none of them and they carry no ``beforeId`` at all — deck.gl's own "above every style layer",
    which is where these builders have always drawn (review R2-H5). Only a deck layer with a queue slot of
    its own — one the renderer drew from a `LayerSpec` — is ordered against the style layers.

    Since #396 the only builder that still accumulates here is `tiles_3d`: `deck_scatter`, `deck_polygons`
    and the big-data routes of `points`/`polygons` each record a `LayerSpec` now (kinds `deck_scatter` /
    `deck_polygons`, drawn by :func:`~digitalearth.web.builders.bigdata.draw_deck_geojson`), so they own queue slots
    and are ordered like `point_cloud`/`model`. `tiles_3d` streams its tileset from a URL rather than a
    feature frame this tier can serve, so it has no description to rebuild from and stays here.
    """


def _layer_id_of(layer: Any) -> str | None:
    """Return the id one MapLibre layer carries, in whichever shape it was built.

    Args:
        layer: A `maplibre` ``Layer``, a plain MapLibre spec dict, or anything else a caller queued.

    Returns:
        The id, or `None` for an entry that names no layer — a callable ``apply(widget)`` wiring its own
        layers is the shape that does, and a deck layer beneath it therefore cannot be ordered against it.
    """
    value = layer.get("id") if isinstance(layer, dict) else getattr(layer, "id", None)
    return str(value) if value is not None else None


#: The viewport, in pixels, :meth:`WebMapBase.to_deck_spec` fits an extent into. MapLibre fits against the real
#: container, but a deck.gl spec carries a zoom and not a box. This is the default size of Panel's deck.gl pane,
#: so a larger one still shows the whole extent.
_DECK_VIEWPORT: tuple[int, int] = (600, 400)

#: The closest zoom a fitted view may ask for, which is MapLibre's own default `maxZoom`.
_MAX_FIT_ZOOM = 22.0

#: The latitude Web Mercator stops at; beyond it the projection runs off to infinity.
_MERCATOR_MAX_LAT = 85.051129


def _beside(west: float, east: float, others: Sequence[float]) -> tuple[float, float]:
    """Move an extent by whole turns to where the other layers lie, when it or theirs crosses the date line.

    Args:
        west: The western edge, in degrees.
        east: The eastern edge.
        others: The extent of the other layers: west, south, east and north.

    Returns:
        The two edges. An extent from 230 to 290 is the one from -130 to -70, and joined as it is, the two would span
        the world.
    """
    if min(west, others[0]) >= -180 and max(east, others[2]) <= 180:
        return west, east
    turned = 360 * round((others[0] + others[2] - west - east) / 720)
    return west + turned, east + turned


def _fitted_view(bounds: Any, padding: Any) -> dict[str, float]:
    """Return the deck.gl view that frames `bounds` in :data:`_DECK_VIEWPORT`.

    Args:
        bounds: `(west, south, east, north)` in lon/lat. `west > east` crosses the antimeridian.
        padding: Pixels to leave free, as `fitBounds` takes them: one number for every edge, or a mapping
            of `top`/`bottom`/`left`/`right`.

    Returns:
        The `longitude`, `latitude` and `zoom` to open at. Unequal edges shrink the box but do not shift
        its centre.
    """
    west, south, east, north = bounds
    if west > east:
        east += 360.0

    def mercator(lat: float) -> float:
        """Return the latitude's Web Mercator northing, as a fraction of the world's height."""
        clipped = math.radians(max(-_MERCATOR_MAX_LAT, min(_MERCATOR_MAX_LAT, lat)))
        return math.asinh(math.tan(clipped)) / (2 * math.pi)

    low, high = mercator(south), mercator(north)
    if isinstance(padding, dict):
        across = padding.get("left", 0) + padding.get("right", 0)
        down = padding.get("top", 0) + padding.get("bottom", 0)
    else:
        across = down = 2 * padding
    zooms = [
        math.log2(max(size - free, 1) / (_TILE_PIXELS * span))
        for size, free, span in (
            (_DECK_VIEWPORT[0], across, (east - west) / 360.0),
            (_DECK_VIEWPORT[1], down, high - low),
        )
        if span > 0
    ]
    middle = (low + high) / 2 * 2 * math.pi
    return {
        "longitude": ((west + east) / 2 + 180.0) % 360.0 - 180.0,
        "latitude": math.degrees(math.atan(math.sinh(middle))),
        "zoom": max(0.0, min([_MAX_FIT_ZOOM, *zooms])),
    }


def _anchored(layer: Any, anchor: str | None) -> Any:
    """Return one deck.gl JSON layer carrying the MapLibre style layer it draws beneath.

    Args:
        layer: The deck.gl JSON layer, as its drawer built it.
        anchor: The id of the style layer it must draw beneath, or `None` to leave it on top of the stack —
            which is where deck.gl puts a layer naming no ``beforeId``.

    Returns:
        The layer itself when there is nothing above it, or a copy carrying ``beforeId``. A copy, because
        the original is what the renderer holds as *drawn*: where a layer sits on one page is a fact about
        that page's stack, not part of the description a saved figure travels with.
    """
    if anchor is None or not isinstance(layer, dict):
        return layer
    return {**layer, "beforeId": anchor}


def draw_custom(web_map: Any, _data: Any, layer: LayerSpec) -> Any:
    """Hand back the caller's own MapLibre layer, or the callable that adds it.

    A custom layer has no description to rebuild from — that is what `custom:<engine>` means — so the
    object the caller handed in is held by the map and looked up here. A figure loaded from a dict names
    the layer but holds no object, and `held_object` refuses it by name rather than drawing something else.

    Args:
        web_map: The map being drawn.
        _data: Unused — a custom layer's data is inside the caller's own object.
        layer: The layer's description.

    Returns:
        A :class:`~digitalearth.web.render.renderer.DrawnLayer` carrying the object, or `None` when this process
        does not hold it. It carries no source of its own: a caller's layer names sources the caller wired
        up, so there is nothing here to add beside it.

    Raises:
        OffLimbError: when the map is `strict` and this process does not hold the named object — the same
            answer every other unplaceable layer on this tier gets, so one ``except`` clause covers them.
    """
    from digitalearth.base.custom import MissingObject, held_object
    from digitalearth.web.render.renderer import CALL_ROUTE, STYLE_ROUTE, DrawnLayer

    try:
        obj = held_object(
            layer.id,
            layer.kind,
            web_map._custom,
            engine="maplibre",
            backend="web",
        )
    except MissingObject as error:
        # Contract C7, stated once in `digitalearth.base.contract_clauses.CLAUSES` (#326). This site does not
        # restate it; it records only which half of it a missing object is, and that this tier answers the way
        # the other three do.
        #
        # A missing object is a *layer with nothing to draw* — a fact about the data, not about the call —
        # so it is skipped with a warning here and raised under `strict`. A *kind this tier does not draw at
        # all* (`mesh`, `vectors`) is C7's other half and never reaches a drawer: `drawer_for` refuses it by
        # name in every mode (#320).
        web_map._skipped(layer.id, str(error))
        return None
    route = CALL_ROUTE if callable(obj) else STYLE_ROUTE
    return DrawnLayer(source_id=None, source_spec=None, layer=obj, route=route)


def _new_renderer(web_map: Any) -> Any:
    """Return the renderer a map draws through.

    Imported here rather than at module scope: :mod:`digitalearth.web.render.renderer` resolves its drawers from
    the builder modules, and every one of those imports this module, so a top-level import would close a
    cycle.

    Args:
        web_map: The map the renderer serves.

    Returns:
        A :class:`~digitalearth.web.render.renderer.Renderer` bound to it.
    """
    from digitalearth.web.render.renderer import Renderer

    return Renderer(web_map)


def _require_layer_api() -> tuple:
    """Import and return ``(Layer, LayerType)``, raising the actionable error when the engine is absent.

    The builder choke point: every raster/vector/decoration builder calls this first, so a builder invoked
    without the ``web`` extra raises the same actionable ``ImportError`` as :func:`_require_maplibre`.

    Returns:
        tuple: ``(maplibre.Layer, maplibre.LayerType)``.

    Raises:
        ImportError: when the ``web`` extra is not installed.
    """
    _require_maplibre()  # friendly error + UTF-8 shim
    from maplibre import Layer, LayerType

    return Layer, LayerType


def _layer_is_visible(layer: Any) -> bool:
    """Return whether a caller's own MapLibre layer was built visible.

    MapLibre decides a layer's visibility from ``layout.visibility``, and an absent property means visible —
    which is why no builder writes one for a layer it shows. :meth:`WebMapBase.add_layer` recorded every
    caller's layer as visible whatever the object said, so a layer built hidden was described visible and a
    later ``set_visible(..., True)`` "restored" it to a state it had never been in (review L10).

    Args:
        layer: Whatever was handed to `add_layer` — a ``maplibre`` ``Layer``, a spec dict, or a callable
            ``apply(widget)``, which has no visibility of its own.

    Returns:
        `False` only when the object says ``visibility`` is ``"none"``; `True` otherwise, which is
        MapLibre's own default and the only honest answer for an object that says nothing.
    """
    layout = getattr(layer, "layout", None)
    if layout is None and isinstance(layer, dict):
        layout = layer.get("layout")
    if not isinstance(layout, dict):
        return True
    return layout.get("visibility") != "none"


def as_finite(value: Any, argument: str, caller: str) -> float:
    """Return a builder's numeric keyword as a plain float, refusing one a figure cannot be written with.

    JSON has no spelling for NaN or infinity, so a description holding one cannot be written at all:
    `to_dict` refuses the whole figure. Left to be caught there, the refusal named a MapLibre paint key
    (`Symbology.props['paint']['circle-radius']`) long after the call, for an argument the caller wrote as
    `size=`. `rgb_composite(limits=)` was normalised for exactly this reason; every other numeric keyword
    this tier records was not (review L1). Refusing at the call names what the caller wrote.

    Args:
        value: The keyword's value, as given.
        argument: The keyword's name, as the caller spells it.
        caller: The builder's name, for the message.

    Returns:
        The value as a `float`.

    Raises:
        ValueError: when `value` is NaN or infinite, or is not a number at all — the conversion's own
            failure is re-raised in the builder's words, since an argument named in the signature should
            not surface as a bare `float()` error several frames down.
    """
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(
            f"{caller} needs {argument}= as a finite number; got {value!r}"
        ) from None
    if not math.isfinite(number):
        raise ValueError(
            f"{caller} needs {argument}= as a finite number; got {value!r}. A figure holding it could not "
            f"be written down: JSON has no spelling for NaN or infinity"
        )
    return number


#: The kinds drawn from the cells of a raster, which a table cannot stand in for.
_RASTER_KINDS = frozenset({"raster", "rgb"})

#: How `blend` can mix a layer with what is under it; the page's `de_blend.js` has the factors of each.
_BLEND_MODES = ("normal", "multiply", "screen", "add")

#: The kinds whose builders take points only.
_POINT_KINDS = frozenset(
    {
        "heatmap",
        "clusters",
        "deck_hexbin",
        "deck_grid",
        "deck_contours",
        "deck_columns",
    }
)


def placed_features(web_map: Any, data: Any, layer: LayerSpec) -> Any:
    """Return a vector drawer's source placed in the display CRS, ready to serve as GeoJSON.

    Every vector drawer hands its source straight to MapLibre, which reads coordinates as lon/lat and
    reprojects nothing. While a layer recorded the warped frame the builder already held, that was safe by
    construction. Since a layer records the caller's own **path** instead — the one reference a figure can
    be written down with (review H1) — a layer drawn back from its description arrives in whatever CRS the
    file is stored in, and placing it is the drawer's job.

    Args:
        web_map: The map being drawn, whose `crs` the geometry is placed in. `None` leaves `data` alone,
            for a drawer exercised without a map.
        data: The layer's source as the renderer handed it over — already placed on the builder's own
            first draw, freshly opened from the figure's reference on any later one.
        layer: The layer's description, whose kind names the caller in a refusal or a skip warning.

    Returns:
        The frame in the display CRS. One already in it is handed back as it is, so the builder's own
        draw neither warps nor copies anything twice.

    Raises:
        OffLimbError: when the warp places none of the geometry and the map is `strict`.
        TypeError: when the reference opened to something that is not a vector layer — a raster path
            recorded as a vector layer's source.
    """
    if web_map is None:
        return data
    frame = web_map._display_gdf(data, method=layer.kind)
    # A popup or tooltip that formats a value reads the text from the feature, so it is served with it.
    from digitalearth.web.decoration.details import with_shown_values

    return with_shown_values(frame, layer)


def _resolve_style(style: Any) -> Any:
    """Resolve a basemap ``style`` to a MapLibre style URL/spec.

    A short alias (``"dark"``/``"light"``/``"positron"``/``"voyager"``) becomes its CartoCDN style URL, and an
    ``"openfreemap:<name>"`` alias (``liberty``/``bright``/``positron``) becomes the keyless OpenFreeMap style
    URL; a full ``http(s)`` URL, a ``*.json`` path, or a non-string MapLibre style ``dict`` passes through.

    Args:
        style: A short alias, a style URL/path, or a MapLibre style ``dict``.

    Returns:
        The resolved style URL (``str``) or the original non-string spec.
    """
    if not isinstance(style, str):
        return style
    if style.startswith("http") or style.endswith(".json"):
        return style
    lowered = style.lower()
    if lowered.startswith("openfreemap:"):
        return f"https://tiles.openfreemap.org/styles/{lowered.split(':', 1)[1]}"
    slug = _STYLE_ALIASES.get(lowered, style)
    return f"https://basemaps.cartocdn.com/gl/{slug}-gl-style/style.json"


#: The id of the one panel a web map draws into. A map is a single view of a single set of layers, so the
#: figure it writes has exactly one panel; the name is fixed so a stored figure reads the same way every
#: time.
PANEL_ID: str = "main"


#: The properties a builder records the colours of a ramp under, besides its paint. The scale of a layer coloured by
#: category holds its colours itself.
_COLOUR_PROPS = ("cmap", "cluster_color", "fill")


def _coloured_by(layer: LayerSpec) -> tuple:
    """Return what the colour key of a layer is built from, to tell whether a key still explains it.

    Args:
        layer: The layer's description.

    Returns:
        The field and the scale its colour follows, and the colours it is drawn in. Two descriptions that give the
        same answer are explained by one key, whatever else differs between them, such as the opacity.

    Examples:
        - The opacity does not change what a key says, and the colormap does:
            ```python
            >>> import geopandas as gpd
            >>> from shapely.geometry import Point
            >>> from digitalearth.web import WebMap
            >>> from digitalearth.web.core.base import _coloured_by
            >>> wells = gpd.GeoDataFrame({"depth": [1.0, 2.0]}, geometry=[Point(0, 0), Point(1, 1)], crs=4326)
            >>> m = WebMap().points(wells, name="wells", column="depth")
            >>> faint = WebMap().points(wells, name="wells", column="depth", opacity=0.2)
            >>> _coloured_by(m.get_layer("wells")) == _coloured_by(faint.get_layer("wells"))
            True
            >>> other = WebMap().points(wells, name="wells", column="depth", cmap="magma")
            >>> _coloured_by(m.get_layer("wells")) == _coloured_by(other.get_layer("wells"))
            False

            ```
        - A label has no colour that follows a field:
            ```python
            >>> from digitalearth.web import WebMap
            >>> from digitalearth.web.core.base import _coloured_by
            >>> _coloured_by(WebMap().text(4.9, 52.4, "Amsterdam", name="ams").get_layer("ams"))[0] is None
            True

            ```

    See Also:
        digitalearth.web.core.base.WebMapBase._match_keys: takes the key off a layer for which this answers otherwise.
    """
    from digitalearth.web.render.renderer import PAINT_CHANNELS

    color = layer.symbology.encoding("color")
    props = layer.symbology.props
    paint = props.get("paint") or {}
    return (
        None if color is None else (color.field, color.scale),
        tuple(props.get(name) for name in _COLOUR_PROPS),
        {
            key: value
            for key, value in paint.items()
            if PAINT_CHANNELS.get(key) == "color"
        },
    )


#: The properties that say what a layer draws, or where it stands, when its source does not: a set of vector tiles,
#: the triangles of a mesh, a building model, a point cloud read from its file, and the place of a scan.
_DATA_PROPS = (
    "source",
    "source_layer",
    "polygons",
    "positions",
    "origin",
    "file",
    "at",
)


def _data_of(figure: FigureSpec, layer_id: str) -> tuple:
    """Return what a layer of a figure draws, to tell whether two figures draw the same under one id.

    Args:
        figure: The figure.
        layer_id: The id of one of its layers.

    Returns:
        The reference behind the layer's source, `None` for a layer without one, followed by the properties that
        hold its data. The style and the kind of a layer are no part of it. A label, a graticule or an image overlay
        names no data here, so two of them always give the same answer.

    Examples:
        - A path names the same data on every map, in any colour:
            ```python
            >>> from digitalearth.web import WebMap
            >>> from digitalearth.web.core.base import _data_of
            >>> mine = WebMap().points("tests/data/points.geojson", name="wells")
            >>> theirs = WebMap().points("tests/data/points.geojson", name="wells", color="red")
            >>> _data_of(mine.figure_spec, "wells") == _data_of(theirs.figure_spec, "wells")
            True
            >>> _data_of(mine.figure_spec, "wells")[0].uri
            'tests/data/points.geojson'

            ```
        - Two sets of vector tiles are told apart, though neither is a source of its figure:
            ```python
            >>> from digitalearth.web import VectorTileSource, WebMap
            >>> from digitalearth.web.core.base import _data_of
            >>> tiles = VectorTileSource(tiles="https://example.org/{z}/{x}/{y}.pbf")
            >>> mine = WebMap().vector_tiles(tiles, source_layer="roads", name="lines")
            >>> theirs = WebMap().vector_tiles(tiles, source_layer="rivers", name="lines")
            >>> _data_of(mine.figure_spec, "lines") == _data_of(theirs.figure_spec, "lines")
            False

            ```

    See Also:
        digitalearth.web.core.base.WebMapBase._given_other_data: asks this of each layer a change keeps.
    """
    layer = figure.layers.get(layer_id)
    props = layer.symbology.props
    return (
        None if layer.source_id is None else figure.sources[layer.source_id],
        *(props.get(name) for name in _DATA_PROPS),
    )


def _takes_back_its_notes(method: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap a public method of a map, so that a call that raises takes back what it noted for a layer.

    A builder places its data and colours it before its layer has an id. Where the data is, and the classes it was
    coloured with, wait on the map until `WebMapBase._index_layer` files them under the layer. A builder that raised
    before that left them waiting, and they were filed under the next layer.

    `last_legend` and `last_breaks` are put back as they were before the call. A call that left a classified layer on
    the map before it raised is the exception: the classes of that layer are then the last ones.

    Args:
        method: The method, as the class defines it.

    Returns:
        The same method, with its name, signature and docstring. An error reaches the caller as it was raised.

    Examples:
        - A builder that is refused leaves the map framing what it framed:
            ```python
            >>> import geopandas as gpd
            >>> from shapely.geometry import Point
            >>> from digitalearth.web import WebMap
            >>> near = gpd.GeoDataFrame(geometry=[Point(0, 0), Point(1, 1)], crs=4326)
            >>> far = gpd.GeoDataFrame(geometry=[Point(100, 40), Point(101, 41)], crs=4326)
            >>> m = WebMap().points(near, name="near")
            >>> m.points(far, column="depth")
            Traceback (most recent call last):
                ...
            KeyError: "column 'depth' not found in the feature attributes"
            >>> m.set_bounds().viewport.bounds.as_bbox()
            [0.0, 0.0, 1.0, 1.0]

            ```
        - The classes it had worked out go too, and the ones of the layer on the map are described again:
            ```python
            >>> import geopandas as gpd
            >>> from shapely.geometry import LineString
            >>> from digitalearth.web import WebMap
            >>> roads = gpd.GeoDataFrame({"lanes": [1.0, 2.0], "cars": [10.0, 90.0]}, crs=4326,
            ...                          geometry=[LineString([(0, 0), (1, 1)]), LineString([(1, 1), (2, 0)])])
            >>> m = WebMap().lines(roads, column="lanes")
            >>> m.lines(roads, column="cars", width_column="depth")
            Traceback (most recent call last):
                ...
            KeyError: "column 'depth' not found in the feature attributes"
            >>> m.last_legend["column"], m.last_breaks[-1]
            ('lanes', 2.0)

            ```
        - The levels of density contours are kept, though their key shows even steps of the ramp:
            ```python
            >>> import geopandas as gpd
            >>> from shapely.geometry import Point
            >>> from digitalearth.web import WebMap
            >>> wells = gpd.GeoDataFrame(geometry=[Point(0, 0), Point(1, 1)], crs=4326)
            >>> m = WebMap().density_contours(wells, levels=[2, 5, 20], name="density")
            >>> m.get_layer("nope")
            Traceback (most recent call last):
                ...
            KeyError: "no layer 'nope' on this map; added layers are ['density']"
            >>> m.last_breaks, m.last_legend["values"]
            ([2.0, 5.0, 20.0], [2.0, 6.5, 11.0, 15.5, 20.0])

            ```

    See Also:
        digitalearth.web.core.base.WebMapBase.__init_subclass__: wraps every public method of a map with this.
    """

    @wraps(method)
    def guarded(self: Any, *args: Any, **kwargs: Any) -> Any:
        """Run the method, and take back what it noted when it raises.

        Args:
            self: The map.
            *args: The method's positional arguments.
            **kwargs: The method's keyword arguments.

        Returns:
            Whatever the method returns.
        """
        extent, waiting = self._data_bounds, self._noted_extent
        units, layer_ids = self.last_units, self.layer_ids
        legend, breaks = self.last_legend, self.last_breaks
        filed = self._filed_legend
        try:
            return method(self, *args, **kwargs)
        except BaseException:
            self._noted_extent = waiting
            if self.layer_ids == layer_ids:
                self._data_bounds, self.last_units = extent, units
            else:
                # The call put a layer on the map before it raised. That layer is drawn, so it is framed.
                self._data_bounds = self._layers_extent()
            if self.layer_ids == layer_ids or self._filed_legend is filed:
                # The call classified no layer that it left on the map. The breaks are put back as they were, and not
                # worked out from the key again: the two differ for density contours.
                self.last_legend, self.last_breaks = legend, breaks
                self._filed_legend = filed
            elif self.last_legend is not self._filed_legend:
                # Classes that were filed under no layer describe nothing on the map.
                self._describe_latest(self._filed_legend)
            raise

    vars(guarded)["_digitalearth_guarded"] = True
    return guarded


class WebMapBase:
    """Core host: ordered layer registry + display CRS + render/save lifecycle over the MapLibre widget.

    Args:
        center: Optional ``(lon, lat)`` map centre, in the display CRS' lon/lat. ``None`` lets MapLibre pick.
        zoom: Initial zoom level.
        style: Basemap style — a short alias (``"dark"``/``"light"``/``"voyager"``), a style URL, or a
            MapLibre style ``dict`` (see :func:`_resolve_style`).
        crs: The EPSG the data is normalised to before it is handed to MapLibre. **EPSG:4326 is the only
            accepted value** and anything else raises: MapLibre ingests GeoJSON and image-source
            coordinates as lon/lat (WGS84) degrees and renders Web Mercator itself, so data normalised to
            any other CRS is handed to the engine as if its metres were degrees and lands somewhere near
            null island. ``"EPSG:4326"`` and ``"4326"`` are accepted spellings and normalise to the int.
        height: Widget height in pixels (``None`` keeps the MapLibre default).
        strict: How a layer that cannot be placed is reported. ``False`` (the default) skips it with a
            warning naming the layer and why, so one unplaceable layer does not lose the rest of the map;
            ``True`` raises instead — always an :class:`~digitalearth.base.crs.OffLimbError`, the same type
            the static, interactive and 3-D tiers raise, so one ``except`` clause covers a pipeline that
            must not ship a silently incomplete map whichever backend drew it.
        inline: A per-instance ``web.inline`` override for this map's inline rendering (#583):
            ``"widget"``/``"static"``/``"auto"`` set for this map alone, or ``None`` (the default) to follow
            the ``web.inline`` package option. ``quickmap(backend="web", inline=…)`` forwards its keyword here,
            so a seam-only caller can force the widget-free static render without importing digitalearth.
        pitch: How far the map opens tilted, from `0` (straight down) to `85` degrees. The horizon comes into view
            beyond `60`.
        bearing: How far it opens turned, in degrees clockwise from north.

    Raises:
        ValueError: when ``crs`` is not EPSG:4326 (see :meth:`_validate_display_crs`), or ``pitch`` is not from 0 to
            85.

    Attributes:
        layers: What the map draws, in **draw order** — a **derived view**, not the map's state. Draw
            order is the layer tree's, not the order the builders were called in: a graticule sits in the
            reference band and is listed before the data whenever it was added. A layer drawn from its
            description resolves to the ``maplibre`` ``Layer`` the renderer built for it; one still drawn
            the old way is the callable ``apply(widget)`` or ``Layer``/spec that was queued. The map
            itself is described by :attr:`figure_spec` and addressed by id through :attr:`layer_ids`.

    Examples:
        - Construct and inspect the display configuration (needs no engine):
            ```python
            >>> from digitalearth.web.core.base import WebMapBase
            >>> m = WebMapBase(center=(8.0, 47.0), zoom=5, style="light", crs=4326, height=400)
            >>> (m.center, m.zoom, m.style, m.crs, m.height)
            ((8.0, 47.0), 5, 'light', 4326, 400)
            >>> m.layers
            []

            ```
        - Data defaults to lon/lat (what MapLibre ingests):
            ```python
            >>> from digitalearth.web.core.base import WebMapBase
            >>> m = WebMapBase()
            >>> (m.crs, m.zoom)
            (4326, 2)

            ```
        - Any other display CRS is refused rather than mis-placing the data:
            ```python
            >>> from digitalearth.web.core.base import WebMapBase
            >>> try:
            ...     WebMapBase(crs=3857)
            ... except ValueError as err:
            ...     print(str(err).split(";")[0])
            the web tier renders in EPSG:4326 only, but crs=3857 was given

            ```

    See Also:
        digitalearth.web.map.WebMap: the public composition of this base with the capability mixins.
    """

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Have every public method of a map take back what it noted when it raises.

        Done here, where a map is composed, rather than on each builder: the builders are spread over the mixins,
        and one added later is covered without a line of its own. So is one that a caller writes in a subclass.

        Args:
            **kwargs: Passed on to the next class.

        Examples:
            - A builder written in a subclass is covered too:
                ```python
                >>> import geopandas as gpd
                >>> from shapely.geometry import Point
                >>> from digitalearth.web import WebMap
                >>> class GaugeMap(WebMap):
                ...     def gauges(self, features):
                ...         self._display_gdf(features, method="gauges")
                ...         raise ValueError("no gauge reports a level")
                >>> m = GaugeMap()
                >>> m.gauges(gpd.GeoDataFrame(geometry=[Point(100, 40), Point(101, 41)], crs=4326))
                Traceback (most recent call last):
                    ...
                ValueError: no gauge reports a level
                >>> print(m._data_bounds)
                None

                ```
            - A method keeps what a reader of the class sees of it:
                ```python
                >>> from digitalearth.web import WebMap
                >>> WebMap.points.__name__, WebMap.points.__qualname__
                ('points', 'VectorMixin.points')

                ```

        See Also:
            digitalearth.web.core.base._takes_back_its_notes: what each method is wrapped with.
        """
        super().__init_subclass__(**kwargs)
        for name in dir(cls):
            method = inspect.getattr_static(cls, name)
            if (
                not name.startswith("_")
                and inspect.isfunction(method)
                and "_digitalearth_guarded" not in vars(method)
            ):
                setattr(cls, name, _takes_back_its_notes(method))

    def __init__(
        self,
        *,
        center: Any | None = None,
        zoom: Any = UNSET,
        style: Any = "dark",
        crs: Any = DISPLAY_CRS,
        height: int | None = _DEFAULT_HEIGHT,
        strict: bool = False,
        inline: str | None = None,
        pitch: float | None = None,
        bearing: float | None = None,
    ):
        """Record the display configuration and open the empty layer / decoration registries.

        Every argument is described on the class itself, which is where a reader of the public
        :class:`~digitalearth.web.map.WebMap` meets them; this only validates the display CRS
        and opens the state the builders fill in. Nothing is drawn and nothing is imported from
        MapLibre here — the widget is built on demand by :meth:`render` / :meth:`save` — so a
        map can be composed, and its configuration read back, in an environment with no engine
        installed. It is also why the view is tracked as *whether* one was asked for rather than
        by its value alone: an explicit ``zoom=2`` equals the default, and only the sentinel
        tells the two apart when :meth:`_map_view` decides whether to frame on the data instead.
        That is the same question every style keyword on this tier now asks, so it is the same
        sentinel — :data:`~digitalearth.base.ask.UNSET` — rather than a second one spelled here.

        Raises:
            ValueError: when ``crs`` is not EPSG:4326 — see :meth:`_validate_display_crs` for
                why a display CRS MapLibre would read as degrees is refused, not mis-placed. Also when ``pitch`` is
                not from 0 to 85.
        """
        self.center = center
        #: Whether the caller named a view of their own. Tracked from the sentinel rather than the value,
        #: because an explicit ``zoom=2`` is a choice and equals the default.
        self._view_chosen = center is not None or not isinstance(zoom, Unset)
        self.zoom = _DEFAULT_ZOOM if isinstance(zoom, Unset) else zoom
        self.style = style
        #: Initial camera tilt (degrees from straight down) and rotation (degrees from north). ``None`` leaves
        #: MapLibre's default (0 / 0, straight down and north-up). What makes a 3-D scene read as 3-D in a saved
        #: page: carried into ``MapOptions`` so the live widget and ``to_html`` both open tilted.
        self.pitch = pitch if pitch is None else checked_pitch(pitch, "WebMap()")
        self.bearing = bearing
        #: Whether :meth:`~digitalearth.web.builders.threed.ThreeDMixin.sky` was called: the horizon it colours is
        #: beyond the tilt a map stops at unless it is made with another limit.
        self._has_sky = False
        #: A scripted camera fly-through recorded by
        #: :meth:`~digitalearth.web.builders.threed.ThreeDMixin.tour`, or ``None``. A side channel
        #: of the figure (not the view) because a tour is a sequence, not one camera: the export embeds it so the
        #: saved page plays it, and the live driver reads it to pump the widget. ``{"keyframes": [...], "loop": …}``.
        self._camera_tour: dict | None = None
        self.crs = self._validate_display_crs(crs)
        self.height = height
        #: Whether an unplaceable layer raises (``True``) or is skipped with a warning (``False``).
        self.strict = bool(strict)
        #: A per-instance ``web.inline`` override (#583): ``"widget"``/``"static"``/``"auto"`` set for this map
        #: only, or ``None`` to follow the package option. Consulted by :meth:`_resolve_inline_mode` at repr.
        if inline is not None:
            # Reuse the option's own validator so the accepted vocabulary has one source (review L2).
            from digitalearth.base.options import _valid_web_inline

            if not _valid_web_inline(inline):
                raise ValueError(
                    f"inline must be 'widget', 'static', 'auto' or None; got {inline!r}"
                )
        self._inline = inline
        self._queued: list[Any] = []
        # Created once and kept: what it holds is what `layers` reports and what `_build_map_widget`
        # adds, so a layer drawn when its builder ran is still there at render time.
        self._renderer = _new_renderer(self)
        #: The highest number issued for each generated-id prefix, so an unnamed layer is numbered
        #: within its kind rather than within the figure (see :meth:`_uid`; review R2-M10).
        self._id_counters: dict[str, int] = {}
        #: Every id this map has minted, named or generated. Both allocators reserve from it, so a caller
        #: name shaped like a generated id (``"circle-5"``) cannot later be handed out a second time.
        self._issued_ids: set = set()
        #: Id of the most recently added data layer — the default target for ``popup``/``tooltip``.
        self._last_layer_id: str | None = None
        #: Every data layer added, in draw order — bottom first, as a :class:`~digitalearth.base.spec.layer.LayerTree`
        #: lists them — so a graticule, which joins the reference band beneath the data, sits beneath data added
        #: before it here too. The id addresses the layer in MapLibre; the label is what a layer switcher shows a
        #: viewer. Controls and basemaps are not in here — they are not things a viewer turns on and off.
        self._layer_tree: LayerTree = LayerTree()
        #: Class breaks from the most recent layer that published a colour scale, for an out-of-band legend:
        #: a classified ``choropleth``/``points``, **or a raster band's ramp** — a band gained a colour
        #: encoding of its own with order 24, and :meth:`~digitalearth.web.builders.raster.RasterMixin._band_colour`
        #: writes both accessors like any classifying builder, so a ``field()`` drawn over a choropleth is
        #: what these answer for (review L3).
        #: The same classification :attr:`last_legend` holds, stripped of the key's furniture:
        #: `last_legend["values"]`, except for `density_contours`, whose breaks are the levels it draws while
        #: its key shows even steps of the ramp between them. Over a column of
        #: `[0, 5, 2, 4]`, all three literals below are reproducible as written — a graduated layer's
        #: edges at `k=3` (`[0.0, 1.6666666666666667, 3.3333333333333335, 5.0]` for
        #: `equal_interval`; a quantile cut of the same column gives `[0.0, 2.0, 4.0, 5.0]`), a
        #: continuous layer's ramp stops (`[0.0, 1.25, 2.5, 3.75, 5.0]`) and a **categorical** layer's
        #: category values as they come (`['a', 'b', 'c', 'd']` — strings, not numbers). The graduated one
        #: used to read `[0.0, 1.67, 3.33, 5.0]`, which no cut of any column reproduces (review L5) —
        #: rounded edges beside two exact ones, which reads as measured and is not.
        #: The two are written together and promoted together (:meth:`_forget_legend`), so they
        #: never answer for different layers.
        #:
        #: Annotated ``List[Any]`` for that third shape, and not as a widening of convenience: it was
        #: ``List[float]`` while a categorical layer had been putting strings in it since the classification
        #: existed, so the annotation named a type this attribute does not hold. `Any` is the honest answer
        #: — the element type is the classified column's, which the tier does not constrain — where
        #: ``List[float]`` was a claim a caller could have written code against.
        self.last_breaks: list[Any] | None = None
        #: Everything :meth:`~digitalearth.web.legends.legend.LegendMixin.legend` needs to draw a key for
        #: the most recent classification: its ``kind`` (``"categorical"``/``"graduated"``/``"continuous"``),
        #: the ``column`` it read, the class ``values`` and the ``colors`` actually rendered. Set alongside
        #: :attr:`last_breaks`, which stays the bare-``values`` accessor it has always been.
        self.last_legend: dict | None = None
        #: The classification each layer was drawn with, keyed by layer id, so a colour key asked for by id
        #: describes *that* layer. `last_legend` alone answers only "the most recent one", which made
        #: `colorbar("A")` draw layer B's ramp under A's label (review H4).
        #:
        #: This is the key's **content** — the swatches and the colours they were drawn with — which is the
        #: half a :class:`~digitalearth.base.spec.encoding.Guide` deliberately does not hold (see its class
        #: docstring: "nothing here holds entries or colours"). Whether a key is drawn at all, what it is
        #: called and which corner it sits in moved onto the layer's ``color`` encoding with order 24; the
        #: rows stay here, computed from the data by the builder that drew them.
        self._legends: dict[str, dict] = {}
        #: The legend dict most recently filed above. A classifying builder always writes a *fresh* dict, so
        #: identity is what tells a new classification from the one still sitting in `last_legend` when an
        #: unclassified layer is indexed after it.
        self._filed_legend: dict | None = None
        #: The key each layer had when it was first drawn in other colours, by layer id, after what it explains (see
        #: :func:`_coloured_by`). It is on the map again whenever the layer is in those colours.
        self._keys_aside: dict[str, tuple[tuple, dict]] = {}
        #: Accumulated deck.gl JSON layers, applied in one ``add_deck_layers`` call at render (DW.3).
        self._deck_layers: list[dict] | None = None
        #: Feature count above which ``points``/``polygons`` auto-route to a GPU layer (logged, never
        #: silent). Set it once and every subsequent layer on this map honours it; a single builder call
        #: can override it with its own ``big_data_threshold=`` without changing the map's setting.
        self.big_data_threshold = DEFAULT_BIG_DATA_THRESHOLD
        #: What the most recently drawn raster's values are measured in, or ``None``: the caller's
        #: ``field(units=)`` / ``contours(units=)`` when they named one, else the
        #: :func:`~digitalearth.base.autostyle.auto_style` hint. Carried so a key built from that raster's
        #: values can say what they are measured in (see :meth:`_auto_units`).
        self.last_units: str | None = None
        #: Lon/lat extent of everything added so far, unioned as layers arrive (see :meth:`_note_bounds`).
        #: Used to frame the map when the caller gave neither ``center`` nor ``zoom``.
        self._data_bounds: list[float] | None = None
        #: The lon/lat extent each layer noted, by layer id, in the order the layers were added. The extent above
        #: is their union, and is rebuilt from these when a layer goes, so that it follows the layers that are left.
        self._layer_extents: dict[str, list[float]] = {}
        #: What has been noted and is not yet filed under a layer: a builder notes its data before its layer has
        #: an id.
        self._noted_extent: list[float] | None = None
        #: An explicit :meth:`set_bounds` request, which always wins over the accumulated extent.
        self._fit: dict | None = None
        #: The projection MapLibre draws in, as `projection()` sets it; recorded so the view can say so.
        self._projection: str = "mercator"
        #: Where each layer's data came from, keyed by layer id — the figure's sources (#296).
        self._sources: dict[str, DataRef] = {}
        #: This map's prefix in the process-global object registry. Every map restarts its layer numbering,
        #: so without one two maps in a session both wrote `circle-2` and the second won (review H2).
        self._objects_ns: str = object_namespace()
        #: How many times `set_data` has replaced a source. It names each in-memory replacement, because a figure tells
        #: two sources apart by their references alone.
        self._data_revision = 0
        #: The layer `set_data` is drawing from new data, while it does.
        self._replacing: str | None = None
        #: The data `set_data` took from a layer and the data it gave it, by layer id. A figure from before the call
        #: names other data than the map draws, and still draws the map's own layer.
        self._own_data: dict[str, set[DataRef]] = {}
        #: The controls the map draws, as furniture on its panel (#292).
        self._furniture: list[Furniture] = []
        #: The panel's title, as `set_title()` set it.
        self._title: str | None = None
        #: How many layers sit in the basemap band, so :meth:`add_reference` can insert just above them.
        self._underlay_count = 0
        #: How many sit in the reference band, so two of them keep the order they were added in.
        self._reference_count = 0
        #: The engine objects a caller handed to :meth:`add_layer`, keyed by layer id. Held here rather than
        #: in the tree, which describes layers and stores no objects (see :mod:`digitalearth.base.custom`).
        self._custom: dict[str, Any] = {}
        #: How many sit in the overlay band — text and labels, drawn above the data — so :meth:`add_layer` can
        #: insert beneath them instead of appending on top.
        self._overlay_count = 0
        #: The floating panels — legend and title — as ``{kind: (content, position)}``. Held as state so
        #: calling either twice replaces it rather than stacking two identical boxes in one corner.
        self._panels: dict = {}
        #: The caller's ``layer_control`` request, resolved against the live layers when the widget is
        #: built. Held as state rather than appended to :attr:`layers` so that removing a layer cannot
        #: strand a dead row in a saved page, and so an export can leave the control out entirely.
        self._switcher: dict | None = None
        #: Time-slider config set by ``timeslider`` (``None`` = no temporal control); read by ``render``.
        #: Both modes build one layer per step and swap their visibility: ``"vector"`` and ``"raster"``
        #: each carry ``layer_ids`` (one per step) plus ``kdim`` and ``times``. ``mode`` is kept because
        #: only ``"raster"`` is renderable to animation frames (``_temporal_frames``).
        self._temporal: dict | None = None
        #: The basemap-picker request (WBT-9), set by
        #: :meth:`~digitalearth.web.decoration.decoration.DecorationMixin.basemap_picker`: ``providers`` and
        #: ``position``. ``None`` when no picker was added. Live-kernel only — the dropdown drives the live
        #: widget through ``add_call("setStyle", ...)`` and does not survive ``to_html``.
        self._basemap_picker: dict | None = None
        #: The bare ``MapWidget`` :meth:`render` built last — the one on screen after ``show()`` or a notebook
        #: repr — kept so :meth:`~digitalearth.web.decoration.decoration.DecorationMixin.drawn_features` can read what the
        #: user drew on it. ``None`` until the map is first rendered; :meth:`save` builds its own and leaves this.
        self._widget: Any = None
        #: Who is told when the viewer clicks or moves the map. Held here and not on a widget, because every
        #: `render` draws on a new one.
        self._events = MapEvents()
        #: The files that are read by the part in view, open, by what they were opened with.
        self._in_view: dict[tuple, Any] = {}
        #: The data of each selectable layer as the last widget shows it, so a selection names the rows it was made in.
        self._on_screen: dict[str, tuple[DataRef, Any]] = {}

    @staticmethod
    def _validate_display_crs(crs: Any) -> int:
        """Return ``crs`` normalised to ``4326``, raising for any other display CRS.

        The tier's display CRS is *declared*, not assumed. MapLibre places a GeoJSON source and an image
        source by lon/lat degrees, so data normalised to anything else is read as degrees anyway: a
        Web-Mercator frame whose easting is 500 000 m is drawn 500 000 degrees east, which MapLibre wraps
        to somewhere meaningless rather than reporting. Refusing the value is the only way a caller finds
        out, so a non-4326 ``crs`` is an error here instead of a wrong map later.

        Args:
            crs: The display CRS as the caller wrote it — ``4326``, ``"EPSG:4326"`` or ``"4326"``.

        Returns:
            ``4326``, whatever spelling arrived, so the reproject helpers can compare it as an int.

        Raises:
            ValueError: for any other CRS, naming what was passed and what to do instead.
        """
        if crs in _DISPLAY_CRS_SPELLINGS:
            return DISPLAY_CRS
        raise ValueError(
            f"the web tier renders in EPSG:{DISPLAY_CRS} only, but crs={crs!r} was given; MapLibre "
            f"places GeoJSON and image sources by lon/lat degrees, so data in another CRS would be "
            f"drawn in the wrong place. Leave crs at its default and let the tier reproject through "
            f"pyramids, or use the static tier, which renders any projection."
        )

    def _skipped(self, layer: str, reason: str, error: Exception | None = None) -> None:
        """Skip a layer that cannot be placed — warn and carry on, or re-raise under ``strict``.

        The tier's one answer to "there is nothing renderable here": data behind the limb of the display
        CRS, corners that will not express as lon/lat, a contour trace that found no level. One
        unplaceable layer used to lose the whole map, which is the wrong default for a builder chain that
        may have a dozen layers in it — but a pipeline that must not publish a half-drawn map sets
        ``strict=True`` on the map and gets the exception back.

        Args:
            layer: The public builder that drew nothing, named in the log line.
            reason: Why it drew nothing, in the same line.
            error: The exception behind it, re-raised verbatim under ``strict``; ``None`` raises an
                :class:`~digitalearth.base.crs.OffLimbError` carrying ``reason``.

        Raises:
            Exception: ``error`` when the map is ``strict`` and one was given, else an
                :class:`~digitalearth.base.crs.OffLimbError` built from ``reason``. The reasons this tier
                skips for without an exception behind them — corners that will not express as lon/lat, a
                contour trace with no level in range, a time step that cannot be placed — are the same
                "there is nothing renderable here" the other three tiers signal with ``OffLimbError``, so
                they raise it too: ``except OffLimbError`` around a strict map catches every tier's answer,
                which is the whole point of a shared policy. Note it derives from ``RuntimeError``, so an
                ``except ValueError`` written against the old behaviour no longer catches these.
        """
        if self.strict:
            raise error if error is not None else OffLimbError(f"{layer}: {reason}")
        logger.warning("{}: {} — the layer was skipped", layer, reason)

    def _display_source_or_skip(
        self, data: Any, *, layer: str, band: int = DEFAULT_BAND
    ) -> Source | None:
        """Return :meth:`_to_display_source`'s result, or ``None`` when the data cannot be placed.

        Args:
            data: A pyramids ``Dataset`` / ``Source`` / array, as :meth:`_to_display_source` takes it.
            layer: The calling builder's name, quoted in the warning.
            band: 1-based band to extract.

        Returns:
            The display-CRS :class:`Source`, or ``None`` when the warp placed none of the data and the
            map is not ``strict``.

        Raises:
            OffLimbError: when the data lies outside the display CRS and the map is ``strict``.
            FileNotFoundError: when the input is a path that names nothing, and KeyError when no
                resolver is registered for its URL scheme. Only ``OffLimbError`` is turned into a skip
                here; a reference that cannot be opened is the caller's mistake and is raised.
        """
        try:
            return self._to_display_source(data, band=band)
        except OffLimbError as error:
            self._skipped(layer, str(error), error)
            return None

    def _display_raster_or_skip(self, dataset: Any, *, layer: str) -> Any | None:
        """Return :meth:`_to_display_raster`'s result, or ``None`` when the data cannot be placed.

        Args:
            dataset: A pyramids ``Dataset``, or a path / URL naming one, which :meth:`_to_display_raster`
                opens through :meth:`_opened` first.
            layer: The calling builder's name, quoted in the warning.

        Returns:
            The dataset in the display CRS, or ``None`` when it is off-limb and the map is not ``strict``.

        Raises:
            OffLimbError: when the data lies outside the display CRS and the map is ``strict``.
            FileNotFoundError: when the input is a path that names nothing, and KeyError when no
                resolver is registered for its URL scheme. Only ``OffLimbError`` is turned into a skip
                here; a reference that cannot be opened is the caller's mistake and is raised.
        """
        try:
            return self._to_display_raster(dataset)
        except OffLimbError as error:
            self._skipped(layer, str(error), error)
            return None

    def _noted(self, gdf: Any) -> Any:
        """Record a display-CRS frame's extent, then return the frame unchanged.

        Wraps the returns of :meth:`_display_gdf` so every vector builder contributes to the map's framing
        without knowing that it does.

        Args:
            gdf: A GeoDataFrame already in the display CRS.

        Returns:
            The same object, so this can wrap a return expression.
        """
        self._note_bounds(getattr(gdf, "total_bounds", None))
        return gdf

    def _note_lonlat_bounds(self, bounds: Any) -> None:
        """Union an extent that is already lon/lat into the running data extent.

        Args:
            bounds: ``(west, south, east, north)`` in degrees.
        """
        self._note_bounds(bounds, already_lonlat=True)

    def _note_bounds(self, bounds: Any, *, already_lonlat: bool = False) -> None:
        """Union a layer's lon/lat extent into the running data extent.

        Called by the builders' shared choke points — :meth:`_display_gdf` for vector data and
        `field` for rasters — so a new builder inherits framing without doing anything. Layers around the date line
        can count their longitudes from either side of it, and are joined where they lie next to each other.

        The extent is kept for the layer being built as well, until :meth:`_file_extent` files it under the
        layer's id. That is what lets the union be rebuilt without a layer once it is removed.

        Args:
            bounds: `(west, south, east, north)` in the **display CRS**, which is converted to lon/lat
                here when that is not already what it is — `fitBounds` takes degrees, and `WebMap(crs=)`
                is a supported public setting. `None` is ignored, as is a non-finite value: an empty
                frame reports `inf` bounds, and one unusable layer must not decide where the map looks.
            already_lonlat: Set by callers that hold degrees already — the raster builders, whose corners
                have to be lon/lat anyway because that is how MapLibre places an image source.

        Examples:
            - The first extent is taken as it is, and the next one widens it:
                ```python
                >>> from digitalearth.web import WebMap
                >>> m = WebMap()
                >>> m._note_bounds((3.0, 50.0, 7.0, 54.0))
                >>> m._note_bounds((6.0, 49.0, 9.0, 52.0))
                >>> m._data_bounds
                [3.0, 49.0, 9.0, 54.0]

                ```
            - Longitudes counted from 0 to 360 are joined beside ones counted from -180 to 180:
                ```python
                >>> from digitalearth.web import WebMap
                >>> m = WebMap()
                >>> m._note_bounds((230.0, 0.0, 231.0, 1.0))
                >>> m._note_bounds((-100.0, 0.0, -99.0, 1.0))
                >>> m._data_bounds
                [230.0, 0.0, 261.0, 1.0]

                ```
            - An extent with an edge that is not finite is ignored:
                ```python
                >>> from digitalearth.web import WebMap
                >>> m = WebMap()
                >>> m._note_bounds((float("inf"), 0.0, 1.0, 1.0))
                >>> print(m._data_bounds)
                None

                ```

        See Also:
            digitalearth.web.core.base.WebMapBase._file_extent: files what was noted under a layer's id.
        """
        if bounds is None:
            return
        try:
            west, south, east, north = (float(value) for value in bounds)
        except (TypeError, ValueError):
            return
        if not all(math.isfinite(value) for value in (west, south, east, north)):
            return
        if not already_lonlat:
            converted = self._as_lonlat(west, south, east, north)
            if converted is None:
                return
            west, south, east, north = converted
        extent = (west, south, east, north)
        self._data_bounds = self._joined(self._data_bounds, extent)
        # Kept for the layer being built as well, so the union can be rebuilt without it once it is removed.
        self._noted_extent = self._joined(self._noted_extent, extent)

    @staticmethod
    def _joined(
        current: Sequence[float] | None, extent: Sequence[float]
    ) -> list[float]:
        """Return the union of two lon/lat extents, joined where they lie next to each other.

        Args:
            current: The extent so far, or `None` when there is none.
            extent: The extent to add: west, south, east and north.

        Returns:
            The box around both, as a new list. An extent on the other side of the date line is moved by
            whole turns to lie beside `current` first (see :func:`_beside`).

        Examples:
            - With nothing so far, the extent is the union:
                ```python
                >>> from digitalearth.web import WebMap
                >>> WebMap._joined(None, (3.0, 50.0, 7.0, 54.0))
                [3.0, 50.0, 7.0, 54.0]

                ```
            - Two extents give the box around both:
                ```python
                >>> from digitalearth.web import WebMap
                >>> WebMap._joined([0.0, 0.0, 1.0, 1.0], (100.0, 40.0, 101.0, 41.0))
                [0.0, 0.0, 101.0, 41.0]

                ```
            - An extent counted from -180 to 180 is moved a whole turn to lie beside one counted from 0 to 360:
                ```python
                >>> from digitalearth.web import WebMap
                >>> WebMap._joined([230.0, 0.0, 231.0, 1.0], (-100.0, 0.0, -99.0, 1.0))
                [230.0, 0.0, 261.0, 1.0]

                ```
        """
        west, south, east, north = extent
        if current is None:
            return [west, south, east, north]
        west, east = _beside(west, east, current)
        return [
            min(current[0], west),
            min(current[1], south),
            max(current[2], east),
            max(current[3], north),
        ]

    def _file_extent(self, layer_id: str) -> None:
        """File what was noted for a layer under its id, beside what its drawer noted.

        A builder places its data, and notes its extent, before the layer has an id. What was noted is filed
        once the layer is on the map, which is what lets :meth:`remove_layer` rebuild the extent without it.

        Args:
            layer_id: The layer the notes belong to. Notes for a layer that is not on the map are dropped.

        Examples:
            - What was noted is filed under the layer, and nothing is left waiting:
                ```python
                >>> from digitalearth.web import WebMap
                >>> m = WebMap().text(4.9, 52.4, "Amsterdam", name="amsterdam")
                >>> m._note_bounds((4.0, 52.0, 5.0, 53.0))
                >>> m._file_extent("amsterdam")
                >>> m._layer_extents
                {'amsterdam': [4.0, 52.0, 5.0, 53.0]}
                >>> print(m._noted_extent)
                None

                ```
            - Notes for an id the map does not hold are dropped:
                ```python
                >>> from digitalearth.web import WebMap
                >>> m = WebMap()
                >>> m._note_bounds((4.0, 52.0, 5.0, 53.0))
                >>> m._file_extent("nobody")
                >>> m._layer_extents
                {}

                ```

        See Also:
            digitalearth.web.core.base.WebMapBase._layers_extent: joins what was filed for the layers on the map.
        """
        noted, self._noted_extent = self._noted_extent, None
        if noted is None or layer_id not in self._layer_tree:
            return
        drawn = self._layer_extents.get(layer_id)
        self._layer_extents[layer_id] = (
            noted if drawn is None else self._joined(noted, drawn)
        )

    def _layers_extent(self) -> list[float] | None:
        """Return the lon/lat extent of the layers on the map.

        Returns:
            The union of what each layer noted, in the order the layers were added; `None` when no layer
            noted an extent. A hidden layer counts, as it does while layers are only added.

        Examples:
            - The extent follows the layers that are on the map:
                ```python
                >>> import geopandas as gpd
                >>> from shapely.geometry import Point
                >>> from digitalearth.web import WebMap
                >>> near = gpd.GeoDataFrame(geometry=[Point(0, 0), Point(1, 1)], crs=4326)
                >>> far = gpd.GeoDataFrame(geometry=[Point(100, 40), Point(101, 41)], crs=4326)
                >>> m = WebMap().points(near, name="near").points(far, name="far")
                >>> m._layers_extent()
                [0.0, 0.0, 101.0, 41.0]
                >>> m.remove_layer("far")._layers_extent()
                [0.0, 0.0, 1.0, 1.0]

                ```
            - A label notes no extent, so a map of labels has none:
                ```python
                >>> from digitalearth.web import WebMap
                >>> print(WebMap().text(4.9, 52.4, "Amsterdam")._layers_extent())
                None

                ```
        """
        union: list[float] | None = None
        for layer_id, extent in self._layer_extents.items():
            if layer_id in self._layer_tree:
                union = self._joined(union, extent)
        return union

    def _as_lonlat(
        self, west: float, south: float, east: float, north: float
    ) -> tuple | None:
        """Convert a display-CRS extent to the lon/lat degrees ``fitBounds`` expects.

        Args:
            west: Western edge in the display CRS.
            south: Southern edge.
            east: Eastern edge.
            north: Northern edge.

        Returns:
            The extent in lon/lat, or ``None`` when it cannot be converted — an unknown extent must not
            frame the map on the wrong place, and silently feeding metres to ``fitBounds`` did exactly
            that.
        """
        if self.crs is None or same_crs(self.crs, 4326):
            return west, south, east, north
        try:
            xs, ys = reproject_coordinates(
                [west, east], [south, north], from_crs=self.crs, to_crs=4326
            )
        except (ValueError, RuntimeError):
            return None
        values = (float(xs[0]), float(ys[0]), float(xs[1]), float(ys[1]))
        return values if all(math.isfinite(v) for v in values) else None

    def set_bounds(
        self,
        bounds: Any | None = None,
        *,
        padding: float = 0.0,
        padding_px: Any = 20,
        animate: bool = False,
    ) -> Self:
        """Frame the map on `bounds`, or on everything added so far.

        Without this the view comes only from the `center`/`zoom` given to the constructor, so a map of
        one country opened on the whole world unless the caller worked out a centre themselves.

        Args:
            bounds: `(west, south, east, north)` in lon/lat. `None` uses the extent of the data added
                so far, which is what most callers want and is applied automatically anyway (see
                :meth:`_map_view`). A `west` greater than `east` is a box across the 180th meridian:
                `(170, -20, -170, 20)` runs from 170 E over the meridian to 170 W. :attr:`viewport` records
                it with the eastern edge counted past 180 degrees, as `(170, -20, 190, 20)`.
            padding: Breathing room around the extent, **as a fraction of its own span** — `0.05` leaves a
                5% margin, exactly as it does on the 2-D tiers, so a call ports between tiers unchanged
                (#340). It grows the framed rectangle itself, through the shared
                :meth:`~digitalearth.base.spec.Bounds.padded`, before the view is fitted. `0.0` (default)
                leaves the extent as given. Was a number of screen pixels until #340; that control kept its
                own honest name, `padding_px`.
            padding_px: MapLibre's own viewport padding passed to `fitBounds` — a number of pixels, or its
                per-edge mapping (`{"top": 40, "bottom": 10, ...}`). This is the pixel breathing room the
                engine leaves inside the viewport, which has no fraction-of-span equivalent, so it keeps a
                name of its own rather than overloading `padding`.
            animate: Whether the browser eases into the new view rather than jumping.

        Returns:
            The same map instance, so builder calls chain.

        Raises:
            ValueError: when `bounds` is `None` and nothing with an extent has been added yet — there
                is nothing to frame on, and silently doing nothing would look like the call was ignored; or
                when `padding` is a fraction that would invert the rectangle (below `-0.5`), refused by
                :meth:`~digitalearth.base.spec.Bounds.padded`. A **non-zero** `padding` also routes the
                bounds through :class:`~digitalearth.base.spec.Bounds`, which refuses a non-finite edge or an
                inverted (`west > east`) box — so an antimeridian-crossing frame must be requested with the
                default `padding=0.0` (`padding_px` still applies to it). At the default `padding` the box
                is refused when an edge is not finite, when `south` is above `north`, or when `west` is more
                than 360 degrees past `east`. A refused call leaves the frame the map had.

        Examples:
            - Frame on an explicit box, and read the frame back:
                ```python
                >>> from digitalearth.web import WebMap
                >>> m = WebMap().basemap().set_bounds((4.0, 51.0, 7.0, 54.0))
                >>> m.viewport.bounds.as_bbox()
                [4.0, 51.0, 7.0, 54.0]

                ```
            - Leave a margin of a tenth of the span on every side:
                ```python
                >>> from digitalearth.web import WebMap
                >>> m = WebMap().set_bounds((0.0, 0.0, 10.0, 10.0), padding=0.1)
                >>> m.viewport.bounds.as_bbox()
                [-1.0, -1.0, 11.0, 11.0]

                ```
            - A west greater than east frames a box across the 180th meridian:
                ```python
                >>> from digitalearth.web import WebMap
                >>> m = WebMap().set_bounds((170, -20, -170, 20))
                >>> m.viewport.bounds.as_bbox()
                [170.0, -20.0, 190.0, 20.0]

                ```
            - A box with south above north is refused, and the frame the map had stays:
                ```python
                >>> from digitalearth.web import WebMap
                >>> m = WebMap().set_bounds((4.0, 51.0, 7.0, 54.0))
                >>> m.set_bounds((0.0, 10.0, 5.0, -10.0))  # doctest: +ELLIPSIS
                Traceback (most recent call last):
                    ...
                ValueError: set_bounds(bounds=...) takes (west, south, east, north), with south below north; ...
                >>> m.viewport.bounds.as_bbox()
                [4.0, 51.0, 7.0, 54.0]

                ```

        See Also:
            digitalearth.web.core.base.WebMapBase.viewport: reads the frame back as a value.
        """
        if bounds is None:
            if self._data_bounds is None:
                raise ValueError(
                    "set_bounds() has nothing to frame on: no layer with an extent has been added yet. "
                    "Add the data first, or pass bounds=(west, south, east, north)."
                )
            bounds = list(self._data_bounds)
        values = [float(value) for value in bounds]
        if len(values) != 4:
            raise ValueError(
                f"set_bounds(bounds=...) takes (west, south, east, north); got {len(values)} values"
            )
        west, south, east, north = values
        # `padding` is a fraction of the framed span — the one meaning it carries on every tier (#340) — grown
        # here through the shared `Bounds.padded`, but only when asked for. At the default 0.0 the bounds pass
        # straight to `fitBounds` as they did before #340, so an antimeridian-crossing box (west > east) —
        # which only this tier accepts — still frames; a non-zero fraction routes through `Bounds`, whose
        # constructor requires west <= east and finite edges. MapLibre's own per-edge pixel padding is a
        # different quantity with no fraction equivalent, so it keeps its own name and is what reaches
        # `fitBounds`.
        if padding:
            box = Bounds(west, south, east, north, 4326).padded(float(padding))
            west, south, east, north = box.xmin, box.ymin, box.xmax, box.ymax
        else:
            # Nothing has looked at the four numbers on this path, and `viewport` describes what is stored
            # here. Stored unchecked, a box it cannot describe made `figure_spec` raise from then on, and
            # with it `set_visible` and every builder called afterwards.
            self._check_frame(west, south, east, north)
        self._fit = {
            "bounds": [west, south, east, north],
            # Not int(): MapLibre also accepts {top, bottom, left, right}, and casting turns that into a
            # TypeError about int() rather than about the argument.
            "padding": padding_px if isinstance(padding_px, dict) else int(padding_px),
            "animate": bool(animate),
        }
        return self

    @staticmethod
    def _check_frame(west: float, south: float, east: float, north: float) -> None:
        """Refuse a box that :attr:`viewport` could not describe.

        Args:
            west: The western edge, in degrees.
            south: The southern edge.
            east: The eastern edge. Less than `west` for a box across the 180th meridian.
            north: The northern edge.

        Raises:
            ValueError: when an edge is not finite, when `south` is above `north`, or when `west` is more than
                360 degrees past `east`, which no box across the meridian is.

        Examples:
            - A box across the 180th meridian passes, and nothing comes back:
                ```python
                >>> from digitalearth.web import WebMap
                >>> WebMap._check_frame(170.0, -20.0, -170.0, 20.0)

                ```
            - An edge that is not finite is refused:
                ```python
                >>> from digitalearth.web import WebMap
                >>> WebMap._check_frame(float("nan"), 0.0, 1.0, 1.0)
                Traceback (most recent call last):
                    ...
                ValueError: set_bounds(bounds=...) takes four finite numbers; got [nan, 0.0, 1.0, 1.0]

                ```
            - A west more than a whole turn past east is refused:
                ```python
                >>> from digitalearth.web import WebMap
                >>> WebMap._check_frame(500.0, 0.0, 10.0, 5.0)  # doctest: +ELLIPSIS
                Traceback (most recent call last):
                    ...
                ValueError: set_bounds(bounds=...) reads a west greater than east as a box across the 180th ...

                ```
        """
        box = [west, south, east, north]
        if not all(math.isfinite(edge) for edge in box):
            raise ValueError(
                f"set_bounds(bounds=...) takes four finite numbers; got {box}"
            )
        if south > north:
            raise ValueError(
                f"set_bounds(bounds=...) takes (west, south, east, north), with south below north; got "
                f"south={south}, north={north}"
            )
        if west - east > 360.0:
            raise ValueError(
                f"set_bounds(bounds=...) reads a west greater than east as a box across the 180th meridian, "
                f"so the two can be at most 360 degrees apart; got west={west}, east={east}"
            )

    def _frame_bounds(self, box: Sequence[float]) -> Bounds:
        """Return a fitted box as the `Bounds` a viewport records.

        Args:
            box: `(west, south, east, north)` in lon/lat, as :meth:`set_bounds` stored it.

        Returns:
            The box in the display CRS. One across the 180th meridian has its eastern edge counted past 180
            degrees, so that west is below east: `(170, -20, -170, 20)` is `(170, -20, 190, 20)`. That is how
            the running data extent already holds layers that lie around the date line.

        Examples:
            - An ordered box is recorded as it was given:
                ```python
                >>> from digitalearth.web import WebMap
                >>> WebMap()._frame_bounds((3.0, 50.0, 7.0, 54.0)).as_bbox()
                [3.0, 50.0, 7.0, 54.0]

                ```
            - A box across the 180th meridian has its eastern edge counted on:
                ```python
                >>> from digitalearth.web import WebMap
                >>> frame = WebMap()._frame_bounds((170.0, -20.0, -170.0, 20.0))
                >>> frame.xmin, frame.xmax, frame.crs
                (170.0, 190.0, 4326)

                ```
        """
        west, south, east, north = box
        if west > east:
            east += 360.0
        return Bounds(west, south, east, north, crs=self.crs)

    def _switcher_request(self) -> dict | None:
        """Return the layer switcher to add to the widget being built, or ``None`` for no switcher.

        Resolved here rather than when ``layer_control()`` was called, because the set of layers can change
        afterwards: a row naming a removed layer survives into the saved page, where clicking it logs an
        error and toggles nothing.

        Returns:
            The control's ``layer_ids``, ``theme`` and ``position``, or ``None``.
        """
        request = self._switcher
        if request is None:
            request = self._temporal_switcher()
        if request is None:
            return None
        live = [i for i in request["layer_ids"] if i in set(self.layer_ids)]
        if len(live) < request.get("minimum", 1):
            return None
        return {**request, "layer_ids": live}

    def _layer_panel(self, switcher: dict) -> tuple[str, dict] | None:
        """Return the tier's own layer panel, for a switcher that asks for what py-maplibregl's does not do.

        That one toggles one page layer per row. It has no opacity sliders and no groups, and it leaves the counts of a
        cluster or the arrowheads of a line on the map.

        Args:
            switcher: The request, as :meth:`_switcher_request` resolved it.

        Returns:
            The position and the panel's options, or ``None`` when py-maplibregl's switcher does all that is asked.
        """
        rows: list[dict[str, Any]] = []
        for layer_id in switcher["layer_ids"]:
            layer = self._layer_tree.get(layer_id)
            drawn = self._renderer.drawn.get(layer_id)
            rows.append(
                {
                    "label": layer.label or layer_id,
                    "layers": [
                        layer_id,
                        *(extra.id for extra in getattr(drawn, "extra_layers", ())),
                    ],
                    "group": layer.group,
                    "visible": self._layer_tree.is_visible(layer_id),
                }
            )
        opacity = "opacity" in switcher.get("controls", ())
        outlined = any(
            self._layer_tree.get(row["layers"][0]).symbology.props.get(what)
            for row in rows
            for what in ("highlight", "selectable")
        )
        plain = all(len(row["layers"]) == 1 and not row["group"] for row in rows)
        if plain and not opacity and not outlined:
            return None
        return switcher["position"], {
            "rows": rows,
            "opacity": opacity,
            "theme": switcher["theme"],
        }

    def _temporal_switcher(self) -> dict | None:
        """Return the automatic step picker for a temporal map, if this map is one.

        Overridden in :mod:`digitalearth.web.temporal.temporal`; the base map has no time dimension.

        Returns:
            ``None``.
        """
        return None

    def _map_view(self) -> dict | None:
        """Return the framing to apply to the built widget, or ``None`` to leave the view alone.

        An explicit :meth:`set_bounds` always wins. Otherwise the accumulated data extent is used, but only
        when the caller expressed no view of their own — passing ``center`` or a non-default ``zoom`` is
        taken as "I have chosen the view", and it is not overridden.

        Returns:
            The ``fit_bounds`` keyword arguments MapLibre takes, or ``None``.
        """
        if self._fit is not None:
            return self._fit
        bounds = self._data_bounds
        if bounds is not None and bounds[0] == bounds[2] and bounds[1] == bounds[3]:
            return None  # a single point is not an extent; framing on it means maximum zoom
        if self._view_chosen or self._data_bounds is None:
            return None
        return {"bounds": list(self._data_bounds), "padding": 20, "animate": False}

    @property
    def layer_ids(self) -> list[str]:
        """The MapLibre ids of the data layers added so far, in draw order.

        The registry used to be write-only: builders minted ids internally and nothing surfaced them, so a
        caller could not address a layer afterwards to hide, remove or switch it.

        Returns:
            The layer ids, bottom first, as a new list: the order they were added in, except that a graticule,
            which is drawn in the reference band beneath the data, is listed before every layer that is not a
            graticule, whenever it was added. A layer the caller named carries that name as its id; an unnamed one
            gets a generated id. A generated id counts the layers of its kind: a layer no longer takes a
            second number for the MapLibre source beside it, because that source is named after the layer
            (#296) rather than allocated next to it.

        Examples:
            - Named and unnamed layers, in the order they were added:
                ```python
                >>> from digitalearth.web import WebMap
                >>> m = WebMap().text(4.9, 52.4, "Amsterdam", name="amsterdam").text(2.35, 48.86, "Paris")
                >>> m.layer_ids
                ['amsterdam', 'text-1']

                ```
            - A graticule added last is listed first, because it is drawn beneath the data:
                ```python
                >>> from digitalearth.web import WebMap
                >>> WebMap().text(4.9, 52.4, "Amsterdam", name="amsterdam").graticule().layer_ids
                ['Graticule', 'amsterdam']

                ```
            - A map with no data layers has no ids:
                ```python
                >>> from digitalearth.web import WebMap
                >>> WebMap().layer_ids
                []

                ```
        """
        return list(self._layer_tree.ids)

    @property
    def layers(self) -> list[Any]:
        """What the map draws, in draw order — the view this tier has always exposed.

        Returns:
            One entry per drawn layer: the MapLibre ``Layer`` for a layer the renderer built from its
            description, and the queued ``apply(widget)`` callable or spec for one still drawn the old way.

        Note:
            This is a **compatibility view** of what is drawn, not the map's state. The map is described by
            :attr:`figure_spec`, and layers are addressed by id through :attr:`layer_ids`,
            :meth:`get_layer` and :meth:`remove_layer`; a viewer shows and hides them with the switcher
            :meth:`~digitalearth.web.decoration.decoration.DecorationMixin.layer_control` adds. It is kept because it is
            the shape callers and this tier's own tests have always read — the same reason the 3-D tier kept
            its `(mesh, actor)` pairs after its seam.

        Examples:
            - A layer the renderer drew is reported as the MapLibre layer itself, under the id it was
              given:
                ```python
                >>> from digitalearth.web import WebMap
                >>> m = WebMap().text(4.9, 52.4, "Amsterdam", name="amsterdam")
                >>> [drawn.id for drawn in m.layers]
                ['amsterdam']

                ```
            - Draw order, not call order: a graticule added last is still drawn beneath the data it
              references, and this reports it first:
                ```python
                >>> from digitalearth.web import WebMap
                >>> m = WebMap().text(2.35, 48.86, "Paris", name="paris").graticule(spacing=30)
                >>> [drawn.id for drawn in m.layers]
                ['Graticule', 'paris']

                ```
        """
        drawn = self._renderer.drawn
        resolved = []
        for entry in self._queued:
            if isinstance(entry, _Described):
                built = drawn.get(entry.layer_id)
                if built is not None:
                    resolved.append(built.layer)
                continue
            resolved.append(entry)
        return resolved

    @property
    def figure_spec(self) -> FigureSpec:
        """What the map draws, as data: its layers, their sources, the view, and the panel's furniture.

        Returns:
            A :class:`~digitalearth.base.spec.FigureSpec` with one panel, `"main"`. Its layers are the tree in
            draw order, its sources are what each builder was given, and its view is a
            :class:`~digitalearth.base.spec.Viewport` in EPSG:4326 — the CRS the tier places data in — carrying
            the centre, zoom and fitted bounds the map was asked for. The panel also holds the title and the
            furniture: the navigation, scale-bar, fullscreen, measure, layer-switcher and time-slider controls,
            each under the name #292 registers it with.

            A map built from a GeoDataFrame or a dataset already in memory can be handed straight to
            :class:`~digitalearth.web.render.renderer.Renderer`, but not written: `to_dict()` refuses an `object:`
            source, since a reference into this process's memory would be unreadable everywhere else. Give a
            builder a path or a URL to get a figure that can be stored.

        Examples:
            - A map describes what it drew, and where it is looking:
                ```python
                >>> import geopandas as gpd
                >>> from shapely.geometry import Point
                >>> from digitalearth.web import WebMap
                >>> points = gpd.GeoDataFrame(geometry=[Point(4.9, 52.4)], crs=4326)
                >>> figure = WebMap(center=(4.9, 52.4), zoom=7).points(points, name="obs").figure_spec
                >>> figure.layers.get("obs").kind, figure.panels[0].view.zoom
                ('points', 7.0)

                ```
            - Controls are the panel's furniture, not layers:
                ```python
                >>> from digitalearth.web import WebMap
                >>> panel = WebMap().navigation().scale_bar().figure_spec.panels[0]
                >>> sorted(item.kind for item in panel.furniture)
                ['navigation', 'scale_bar']

                ```
        """
        return self._figure_with(self._layer_tree)

    def _figure_with(self, tree: LayerTree) -> FigureSpec:
        """Return the figure this map would report if its layers were `tree`.

        The panel is **derived** rather than maintained beside the tree: this tier draws one map, so its one
        panel shows every layer, and a figure whose panel named a layer the tree does not hold is refused by
        `FigureSpec` — correctly. Writing the derivation once is what lets :meth:`_change` take a tree and
        keep the panel, the title and the furniture in step with it.

        Args:
            tree: The layers the figure describes.

        Returns:
            The figure, with the sources those layers read and no others (see :meth:`_sources_of`).

        Examples:
            - The figure of the map without one of its layers, with the map itself left alone:
                ```python
                >>> from digitalearth.web import WebMap
                >>> m = WebMap().text(4.9, 52.4, "Amsterdam", name="amsterdam").text(2.35, 48.86, "Paris", name="paris")
                >>> list(m._figure_with(m._layer_tree.remove("paris")).layers.ids)
                ['amsterdam']
                >>> m.layer_ids
                ['amsterdam', 'paris']

                ```
        """
        panel = PanelSpec(
            PANEL_ID,
            self.viewport,
            layers=tuple(tree.ids),
            title=self._title,
            furniture=tuple(self._furniture),
        )
        return FigureSpec(panels=(panel,), layers=tree, sources=self._sources_of(tree))

    def _sources_of(self, tree: LayerTree) -> dict[str, DataRef]:
        """Return the sources this map holds for the layers of a tree.

        A builder files a layer's data under the layer's own id, so for a map the builders made the sources
        are the ones keyed by a layer id. A figure may file them under any key: two layers may read one
        source, and a layer may take its elevation from a source of its own. Kept by layer id alone, such a
        source was dropped, and the figure was refused because its layer named a source it did not hold.

        Args:
            tree: The layers to keep sources for.

        Returns:
            The sources keyed by a layer's id, and the ones a layer names as its data or its elevation. An
            elevation taken from another layer (`z_source="layer:<id>"`) names no source.

        Examples:
            - A map the builders made keeps one source for each layer drawn from data:
                ```python
                >>> import geopandas as gpd
                >>> from shapely.geometry import Point
                >>> from digitalearth.web import WebMap
                >>> wells = gpd.GeoDataFrame(geometry=[Point(4.9, 52.4)], crs=4326)
                >>> m = WebMap().points(wells, name="wells").text(4.9, 52.4, "Amsterdam", name="label")
                >>> sorted(m._sources_of(m._layer_tree))
                ['wells']
                >>> sorted(m._sources_of(m._layer_tree.remove("wells")))
                []

                ```
            - A source two layers read is kept while either of them is in the tree:
                ```python
                >>> from dataclasses import replace
                >>> import geopandas as gpd
                >>> from shapely.geometry import Point
                >>> from digitalearth.base.spec import DataRef
                >>> from digitalearth.web import WebMap
                >>> wells = gpd.GeoDataFrame(geometry=[Point(4.9, 52.4)], crs=4326)
                >>> figure = WebMap().points(wells, name="a").points(wells, name="b").figure_spec
                >>> layers = figure.layers
                >>> for layer in figure.layers:
                ...     layers = layers.replace(replace(layer, source_id="wells"))
                >>> m = WebMap.from_figure(replace(figure, layers=layers, sources={"wells": DataRef.of(wells)}))
                >>> sorted(m._sources_of(m._layer_tree.remove("a")))
                ['wells']
                >>> sorted(m._sources_of(m._layer_tree.remove("a").remove("b")))
                []

                ```
        """
        wanted: set[str | None] = set(tree.ids)
        for layer in tree:
            wanted.add(layer.source_id)
            if layer.z_layer is None:
                wanted.add(layer.z_source)
        return {key: ref for key, ref in self._sources.items() if key in wanted}

    def _change(
        self,
        figure: FigureSpec,
        *,
        before: FigureSpec | None = None,
        must_draw: str | None = None,
    ) -> None:
        """Move the map to another figure: reconcile what is drawn, then install the description.

        The one path every layer-management method goes through, and the 3-D scene's `_change` in this tier's
        terms. The order is the point: the renderer reconciles first — its record **and** the queue the
        widget is built from — and the description is installed only if it did. A figure that cannot be drawn
        was installed first on the 3-D tier and left in place when `apply` raised, so `layer_ids` and
        `figure_spec` advertised a layer that was never drawn and could not be (review H7). Nothing is rolled
        back here because :meth:`~digitalearth.web.render.renderer.Renderer.apply` puts its record and the queue back
        before it re-raises.

        A figure that holds fewer layers than the map takes the others away, with what the map keeps for them by
        their ids, and the extent the map frames on is rebuilt from the layers that are left (see :meth:`_let_go_of`).
        The sources are cut back to the ones those layers read (see :meth:`_sources_of`). A layer that is coloured
        otherwise loses the key it had, which explained the old colours, until it has those colours again (see
        :meth:`_match_keys`), and one that is given the data of another layer loses the popup that was made for its own
        (see :meth:`_given_other_data`).

        Args:
            figure: The figure the map should draw. Its panel is ignored — :meth:`_figure_with` derives one
                from the tree — so a caller may hand in a tree wrapped by either.
            before: The figure to compare with, which decides the layers that are drawn again. `None` reads the one
                drawn now off the map, which is right unless the caller has already changed what a source id refers to,
                or wants a layer drawn again whose description is the same.
            must_draw: A layer the change is for, which may not be skipped.

        Raises:
            LayerSkippedError: when `must_draw` was skipped, because nothing of its data can be placed.
            KeyError: when a layer names a kind this tier does not draw.
            ValueError: when a layer's description does not carry what its drawer needs.
            OffLimbError: when the map is `strict` and a layer cannot be placed.

        Examples:
            - Move the map to a figure without one of its layers:
                ```python
                >>> from digitalearth.web import WebMap
                >>> m = WebMap().text(4.9, 52.4, "Amsterdam", name="amsterdam").text(2.35, 48.86, "Paris", name="paris")
                >>> m._change(m._figure_with(m._layer_tree.remove("paris")))
                >>> m.layer_ids, len(m.layers)
                (['amsterdam'], 1)

                ```
            - The extent follows the layers the figure kept:
                ```python
                >>> import geopandas as gpd
                >>> from shapely.geometry import Point
                >>> from digitalearth.web import WebMap
                >>> near = gpd.GeoDataFrame(geometry=[Point(0, 0), Point(1, 1)], crs=4326)
                >>> far = gpd.GeoDataFrame(geometry=[Point(100, 40), Point(101, 41)], crs=4326)
                >>> m = WebMap().points(near, name="near").points(far, name="far")
                >>> m._change(m._figure_with(m._layer_tree.remove("far")))
                >>> m._data_bounds
                [0.0, 0.0, 1.0, 1.0]

                ```
        """
        candidate = self._figure_with(figure.layers)
        drawn = self.figure_spec if before is None else before
        keys = dict(self._legends)
        # Before the layers are drawn, because a raster's drawer files a key only for a layer that has none.
        back = self._match_keys(drawn, candidate)
        given = self._given_other_data(drawn, candidate)
        try:
            self._renderer.apply(drawn, candidate, must_draw=must_draw)
        except BaseException:
            self._legends = keys
            raise
        dropped = set(self._layer_tree.ids) - set(candidate.layers.ids)
        self._layer_tree = candidate.layers
        self._let_go_of(dropped, given)
        if back and self.last_legend is None:
            self._describe_latest(self._legends[back[-1]])
        # The reference goes out of this map's figure and the object stays registered: a `figure_spec`
        # captured before the change still names it, and `close()` is where a map lets its data go — which is
        # what :meth:`remove_layer` already does for the same reason (review M6).
        self._sources = self._sources_of(candidate.layers)
        # A colour key is derived from the guides the live layers carry, so every change to those layers can
        # change it: `set_visible` hides the layer a key describes, `move_layer` changes which guided layer is
        # topmost, and `replace_layer` can take a guide off or put one on. Rebuilt here rather than in each of
        # the three, because this is the one path all of them go through.
        from digitalearth.web.decoration.decoration import refresh_keys

        refresh_keys(self)

    def _match_keys(self, drawn: FigureSpec, figure: FigureSpec) -> list[str]:
        """Take the key off each layer that a figure colours otherwise, and put back one that explains its colours.

        A builder works a key out from the data as it classifies it, and the description of a layer does not hold it.
        So the first key a layer had is kept aside, and is put back when the layer has the colours it explains.

        Args:
            drawn: The figure the map draws now.
            figure: The figure it is about to draw.

        Returns:
            The ids of the layers whose key was put back, in draw order.

        Examples:
            - Points painted red have no key, and have it again in the colours they had:
                ```python
                >>> import geopandas as gpd
                >>> from shapely.geometry import Point
                >>> from digitalearth.web import WebMap
                >>> wells = gpd.GeoDataFrame({"depth": [1.0, 2.0]}, geometry=[Point(0, 0), Point(1, 1)], crs=4326)
                >>> m = WebMap().points(wells, name="wells", column="depth").legend()
                >>> first = m.get_layer("wells")
                >>> _ = m.restyle("wells", circle_color="red")
                >>> sorted(m._panels), m.last_legend
                ([], None)
                >>> _ = m.replace_layer(first)
                >>> sorted(m._panels), m.last_legend["column"]
                (['legend'], 'depth')

                ```

        See Also:
            digitalearth.web.core.base._coloured_by: what a key explains.
        """
        back = []
        for layer in figure.layers:
            if layer.id not in drawn.layers:
                continue
            was, now = _coloured_by(drawn.layers.get(layer.id)), _coloured_by(layer)
            if was == now:
                continue
            key = self._legends.pop(layer.id, None)
            if key is not None:
                self._keys_aside.setdefault(layer.id, (was, key))
            explained, kept = self._keys_aside.get(layer.id, (None, {}))
            if explained == now:
                self._legends[layer.id] = kept
                back.append(layer.id)
        return back

    def _given_other_data(self, drawn: FigureSpec, figure: FigureSpec) -> set[str]:
        """Return the ids under which a figure draws the data of another layer.

        A layer of another map can have the id of one of this map's, and usually does when the ids are generated. It
        is told by what it draws (:func:`_data_of`). Data `set_data` gave a layer is the layer's own, before and after
        the call. Another map's layer over the same file is taken for this map's.

        Args:
            drawn: The figure the map draws now.
            figure: The figure it is about to draw.

        Returns:
            The ids both figures hold, for which the second draws other data than the map's own layer has drawn.

        Examples:
            - A layer of another map is not this map's, also when it is styled alike, and its own in red is:
                ```python
                >>> import geopandas as gpd
                >>> from shapely.geometry import Point
                >>> from digitalearth.web import WebMap
                >>> wells = gpd.GeoDataFrame(geometry=[Point(0, 0), Point(1, 1)], crs=4326)
                >>> gauges = gpd.GeoDataFrame(geometry=[Point(2, 2)], crs=4326)
                >>> m = WebMap().points(wells)
                >>> drawn = m.figure_spec
                >>> m._given_other_data(drawn, WebMap().points(gauges).figure_spec)
                {'circle-1'}
                >>> m._given_other_data(drawn, m.restyle("circle-1", circle_color="red").figure_spec)
                set()

                ```
            - A figure from before `set_data` draws the map's own layer:
                ```python
                >>> import geopandas as gpd
                >>> from shapely.geometry import Point
                >>> from digitalearth.web import WebMap
                >>> monday = gpd.GeoDataFrame(geometry=[Point(0, 0)], crs=4326)
                >>> tuesday = gpd.GeoDataFrame(geometry=[Point(1, 1)], crs=4326)
                >>> m = WebMap().points(monday, name="obs")
                >>> before = m.figure_spec
                >>> m._given_other_data(m.set_data("obs", tuesday).figure_spec, before)
                set()

                ```
        """
        if self._replacing is not None:
            return set()
        given = set()
        for layer_id in set(drawn.layers.ids) & set(figure.layers.ids):
            was, now = _data_of(drawn, layer_id), _data_of(figure, layer_id)
            own = self._own_data.get(layer_id, set())
            if was != now and not {was[0], now[0]} <= own:
                given.add(layer_id)
        return given

    def _let_go_of(self, gone: set[str], given: Collection[str] = ()) -> None:
        """Let go of what the map keeps by the ids of layers that have left the tree, or draw other data.

        The map keeps some things beside the layers: the classes a colour key is drawn from, a layer's extent, its
        popup, its step in a time slider, and which layer `popup()` binds to when none is named. Called by the two
        paths that take a layer off the map, :meth:`remove_layer` and :meth:`_change`, once the tree holds the layers
        that are left.

        Args:
            gone: The ids of the layers that left. May be empty: a layer that is drawn again in other colours has a
                new key, and the most recent classification is then looked for again.
            given: The ids that now draw the data of another layer. A popup or tooltip goes with the data it was made
                for, whose columns it names, so those bound to these layers go too.

        Examples:
            - The layer that `popup()` binds to moves to one that is on the map:
                ```python
                >>> import geopandas as gpd
                >>> from shapely.geometry import Point
                >>> from digitalearth.web import WebMap
                >>> wells = gpd.GeoDataFrame({"depth": [1.0, 2.0]}, geometry=[Point(0, 0), Point(1, 1)], crs=4326)
                >>> m = WebMap().points(wells, name="wells").points(wells, name="deep", column="depth")
                >>> m._last_layer_id, m.last_legend["column"]
                ('deep', 'depth')
                >>> _ = m.draw_figure(WebMap().points(wells, name="wells").figure_spec)
                >>> m._last_layer_id, m.last_legend
                ('wells', None)

                ```
            - The time slider of a series goes once its steps have gone:
                ```python
                >>> import geopandas as gpd
                >>> from shapely.geometry import Point
                >>> from digitalearth.web import WebMap
                >>> quakes = gpd.GeoDataFrame({"year": [2000, 2010]}, geometry=[Point(0, 0), Point(1, 1)], crs=4326)
                >>> m = WebMap().timeslider(quakes, kdim="year")
                >>> m._temporal_times()
                [2000, 2010]
                >>> m.draw_figure(WebMap().text(4.9, 52.4, "Amsterdam").figure_spec)._temporal_times()
                []

                ```
            - A popup stays while its own layer is drawn, and goes when another map's takes the id:
                ```python
                >>> import geopandas as gpd
                >>> from shapely.geometry import Point
                >>> from digitalearth.web import WebMap
                >>> wells = gpd.GeoDataFrame({"depth": [1.0, 2.0]}, geometry=[Point(0, 0), Point(1, 1)], crs=4326)
                >>> gauges = gpd.GeoDataFrame({"flow": [5.0]}, geometry=[Point(2, 2)], crs=4326)
                >>> m = WebMap().points(wells).popup("depth")
                >>> def popups():
                ...     return [arguments[0] for name, arguments in m.render()._message_queue if name == "addPopup"]
                >>> _ = m.draw_figure(m.figure_spec)
                >>> popups()
                ['circle-1']
                >>> _ = m.draw_figure(WebMap().points(gauges).figure_spec)
                >>> m.layer_ids, popups()
                (['circle-1'], [])

                ```

        See Also:
            digitalearth.web.core.base.WebMapBase.remove_layer: takes one layer off the map.
            digitalearth.web.core.base.WebMapBase.draw_figure: takes away the layers the figure does not hold.
        """
        from digitalearth.web.render.renderer import derived_ids

        for layer_id in gone:
            self._layer_extents.pop(layer_id, None)
            self._legends.pop(layer_id, None)
            self._keys_aside.pop(layer_id, None)
            self._own_data.pop(layer_id, None)
            self._forget_temporal_step(layer_id)
        if gone:
            self._data_bounds = self._layers_extent()
        self._find_latest_key()
        # A popup may be bound to a layer that a drawer added under an id of its own, as a cluster's loose points are.
        drawn = {
            drawn_id: layer.id
            for layer in self._layer_tree
            for drawn_id in (layer.id, *derived_ids(layer.kind, layer.id))
        }
        kept = {drawn_id for drawn_id, owner in drawn.items() if owner not in given}
        self._queued = [
            entry
            for entry in self._queued
            if getattr(entry, "_digitalearth_binding", None) is None
            or entry._digitalearth_binding[0] in kept
        ]
        if self._last_layer_id is not None and self._last_layer_id not in drawn:
            remaining = self.layer_ids
            self._last_layer_id = remaining[-1] if remaining else None

    def draw_figure(self, figure: FigureSpec) -> Self:
        """Draw a figure into this map, bringing it from whatever it showed before.

        This tier's counterpart of the 3-D scene's `draw_figure`. Unlike the static and interactive tiers,
        this tier's figure_spec **does** carry the panel's title and furniture (:meth:`_figure_with` reads
        `self._title`/`self._furniture`), so those are restored here alongside the sources before
        :meth:`_change` runs — otherwise a web→web round trip would drop the title and the scale bar. As on the
        other 2-D tiers, `_change` derives sources from `self._sources`, so the figure's own sources are
        installed first or :meth:`~digitalearth.web.render.renderer.Renderer.apply` would have nothing to open.

        A map that already draws layers is brought to the figure: a layer the figure does not hold goes, and one
        both hold under the same id is drawn again from the figure's data. What the map kept for a layer that goes
        — its popup, its colour key, its step in a time slider — goes with it, as with :meth:`remove_layer`, and a
        layer drawn in other colours loses the key of the old ones until it has them again. A popup or tooltip also
        goes when the figure draws other data under its layer's id, and stays when the layer is the map's own. A
        figure that cannot be drawn leaves the map as it was, with the layers, sources, title and controls it
        described before the call.

        The map frames on the figure's layers. A mesh, cells, a building model, splats and a point cloud read from its
        file are framed where they were when the figure draws the same data in another style. Under an id that had
        other data they are not in the frame, as in a new map made from the figure.

        Args:
            figure: The figure to draw. Its panel's :class:`~digitalearth.base.spec.Viewport` set the display
                CRS, centre and zoom at construction; here its layers, title, furniture and the view's
                framing (fitted bounds and globe projection) are drawn. An `object:` (in-memory) source is
                replayed in process, so the scene that registered it must stay alive until this returns; a
                path or URL source has no such constraint.

        Returns:
            This map (chainable).

        Raises:
            KeyError: when a layer names a kind this tier does not draw.
            ValueError: when another tier described a choropleth without the column that colours it, or its data has
                no such column; or when the view's fitted bounds cannot be expressed in lon/lat, which is refused
                before anything is drawn.
            OffLimbError: when the map is `strict` and a layer cannot be placed.

        Examples:
            - An empty map takes the figure's layers and its title:
                ```python
                >>> from digitalearth.web import WebMap
                >>> cities = WebMap().text(4.9, 52.4, "Amsterdam", name="amsterdam").set_title("Cities")
                >>> m = WebMap().draw_figure(cities.figure_spec)
                >>> m.layer_ids, m.figure_spec.panels[0].title
                (['amsterdam'], 'Cities')

                ```
            - A map that already draws a layer is brought to the figure:
                ```python
                >>> from digitalearth.web import WebMap
                >>> figure = WebMap().text(2.35, 48.86, "Paris", name="paris").figure_spec
                >>> m = WebMap().text(4.9, 52.4, "Amsterdam", name="amsterdam").draw_figure(figure)
                >>> m.layer_ids
                ['paris']

                ```
            - A figure with a layer this tier does not draw is refused, and the map keeps what it drew:
                ```python
                >>> from dataclasses import replace
                >>> from digitalearth.base.spec import LayerSpec
                >>> from digitalearth.web import WebMap
                >>> figure = WebMap().text(2.35, 48.86, "Paris", name="paris").figure_spec
                >>> undrawable = replace(figure, layers=figure.layers.add(LayerSpec("cube", "volume")))
                >>> m = WebMap().text(4.9, 52.4, "Amsterdam", name="amsterdam")
                >>> m.draw_figure(undrawable)  # doctest: +ELLIPSIS
                Traceback (most recent call last):
                    ...
                KeyError: "the web tier does not draw 'volume' layers; it draws [...
                >>> m.layer_ids
                ['amsterdam']

                ```
            - A raster drawn under the name of another is explained by its own range:
                ```python
                >>> import numpy as np
                >>> from pyramids.dataset import Dataset, GeoReference
                >>> from digitalearth.web import WebMap
                >>> place = GeoReference(geo=(4.0, 1.0, 0.0, 53.0, 0.0, -1.0), epsg=4326)
                >>> low = Dataset.from_array(arr=np.array([[0.0, 1.0], [2.0, 3.0]]), geo_ref=place)
                >>> high = Dataset.from_array(arr=np.array([[0.0, 100.0], [200.0, 300.0]]), geo_ref=place)
                >>> m = WebMap().field(low, name="rain").colorbar()
                >>> m.last_breaks[-1]
                3.0
                >>> m.draw_figure(WebMap().field(high, name="rain").colorbar().figure_spec).last_breaks[-1]
                300.0

                ```
            - A mesh is recoloured through the map's own figure, and is framed where it was:
                ```python
                >>> from dataclasses import replace
                >>> import numpy as np
                >>> from pyramids.netcdf.ugrid import MeshDataset
                >>> from digitalearth.web import WebMap
                >>> mesh = MeshDataset.from_arrays(
                ...     node_x=np.array([20.0, 21.0, 21.0]), node_y=np.array([30.0, 30.0, 31.0]),
                ...     face_node_connectivity=np.array([[0, 1, 2]], dtype=np.intp),
                ...     data={"depth": np.array([4.0])}, data_locations={"depth": "face"}, epsg=4326,
                ... )
                >>> m = WebMap().trimesh(mesh, name="bed")
                >>> figure, bed = m.figure_spec, m.get_layer("bed")
                >>> red = replace(bed, symbology=bed.symbology.with_props(fill_color=[255, 0, 0, 255]))
                >>> m = m.draw_figure(replace(figure, layers=figure.layers.replace(red)))
                >>> m.get_layer("bed").symbology.props["fill_color"], m.set_bounds().viewport.bounds.as_bbox()
                ((255, 0, 0, 255), [20.0, 30.0, 21.0, 31.0])

                ```

        See Also:
            digitalearth.web.core.base.WebMapBase.from_figure: builds a new map from a figure.
            digitalearth.web.core.base.WebMapBase.figure_spec: the figure a map describes itself with.
        """
        # Fill the resolved style this tier's drawers require but a figure another tier described does not
        # carry (a raster's cmap/vmin/vmax/opacity, a vector's maplibre_type/paint), so a foreign figure draws
        # here instead of being refused at `required_props`. A same-tier figure already records them all, so
        # this is a no-op for it.
        from digitalearth.base.areafills import filled_polygons
        from digitalearth.web.render.renderer import hydrate_foreign_props

        figure = self._fill_foreign_areas(
            hydrate_foreign_props(filled_polygons(figure, own="paint"))
        )
        panel = figure.panels[0]
        view = panel.view
        bounds = getattr(view, "bounds", None)
        # This tier's `set_bounds` takes lon/lat degrees and does not reproject, but a figure another tier
        # described frames in its own (often projected) CRS — so reproject to this tier's CRS first, or a
        # non-4326 source's metres would be applied as degrees and misframe the map silently. Worked out before
        # anything is drawn, so a frame that cannot be expressed here is refused with the map as it was.
        frame = None if bounds is None else bounds.to_crs(self.crs).as_bbox()
        # What the map draws now, read while its sources are still its own. Read after the figure's sources
        # replaced them, a layer this map already had named a source that was gone, so the read itself raised,
        # and a layer both held under one id was compared with its own new data and never drawn again.
        before = self.figure_spec
        held = (self._sources, self._title, self._furniture, self._data_bounds)
        extents = dict(self._layer_extents)
        self._sources = dict(figure.sources)
        self._title = panel.title
        self._furniture = list(panel.furniture)
        try:
            self._change(figure, before=before)
        except BaseException:
            # The renderer has put its record and the queue back; the description goes back with them.
            self._sources, self._title, self._furniture, self._data_bounds = held
            raise
        # The figure replaced what the map showed, so the map frames on the figure's layers alone. A layer
        # drawn again under the id it had drops no layer, and its old data stayed in the frame. Some drawers, a
        # label's and a mesh's among them, note no extent, and what is filed is then that of the old data. It is
        # still right for a layer that draws the same data in another style.
        for layer_id in self._given_other_data(before, self.figure_spec):
            if self._layer_extents.get(layer_id) is extents.get(layer_id):
                self._layer_extents.pop(layer_id, None)
        self._data_bounds = self._layers_extent()
        # The view's framing is not a layer, so `_change` does not carry it: restore the projection and any
        # fitted bounds from the panel's viewport, or a `set_bounds`/globe map loses its framing on a round
        # trip (the constructor takes neither `bounds` nor a projection). Centre/zoom came in via `from_figure`.
        if getattr(view, "globe", False):
            self.projection("globe")
        if frame is not None:
            self.set_bounds(frame)
        return self

    @classmethod
    def from_figure(cls, figure: FigureSpec, **scene_kwargs: Any) -> Self:
        """Build a map and draw a figure into it — the round trip the description seam exists for.

        A map describes itself with :attr:`figure_spec`, the description survives ``to_dict()``/``from_dict()``,
        and this draws it again. :func:`digitalearth.api.to_backend` dispatches here for ``backend="web"``.

        Args:
            figure: The figure to draw.
            **scene_kwargs: Passed to the constructor — ``style``, ``height``, ``strict``, and ``crs`` for the
                rare caller who overrides it; ``center`` or ``zoom`` here override the figure's viewport.

        Returns:
            The map, with every layer drawn.

        Examples:
            A round trip is exercised in ``tests/`` under the ``web`` environment (the builders this replays
            need MapLibre, so no doctest runs it here).
        """
        view = figure.panels[0].view
        # The display CRS is **not** taken from the figure: this tier renders in EPSG:4326 only and reprojects
        # every layer through pyramids itself, so a figure another tier described in its own projected CRS
        # (32618, 3857, …) draws here correctly without carrying that CRS across — which `WebMap(crs=)` would
        # otherwise refuse. Only the pan-and-zoom view the figure holds is carried.
        kwargs: dict[str, Any] = {}
        center = getattr(view, "center", None)
        if center is not None:
            kwargs["center"] = center
        zoom = getattr(view, "zoom", None)
        if zoom is not None:
            kwargs["zoom"] = zoom
        scene = cls(**{**kwargs, **scene_kwargs})
        scene.draw_figure(figure)
        return scene

    def _require_layer(self, layer_id: Any) -> None:
        """Refuse an id this map does not draw, naming the ids it does.

        Written once because five public methods ask the same question, and a refusal that named neither the
        id nor the alternatives is the one a caller cannot act on. The wording is the one
        :meth:`remove_layer`'s and :meth:`get_layer`'s doctests pin, so a caller reading for the ids that
        *are* there reads the same sentence whichever method refused.

        Args:
            layer_id: The id the caller passed.

        Raises:
            KeyError: when no layer has that id.
        """
        present = self.layer_ids
        if layer_id not in present:
            raise KeyError(
                f"no layer {layer_id!r} on this map; added layers are {present}"
            )

    def set_visible(self, layer_id: str, visible: bool = True) -> Self:
        """Show or hide a layer, by id.

        The layer stays on the map and in its description — which is what lets a viewer switch it back on
        from the layer control, and what tells a saved page that the layer is there but not drawn.

        Args:
            layer_id: The layer to toggle.
            visible: Whether it is drawn.

        Returns:
            This map (chainable).

        Raises:
            KeyError: if no layer has that id, naming the ids that do.

        Note:
            A description can draw more than one MapLibre layer — a graticule's lines and its degree labels,
            a cluster's bubbles, counts and loose points. They are one layer to a viewer, so they are shown
            and hidden together (review M4).

        Examples:
            - A hidden layer is still described, and comes back on:
                ```python
                >>> from digitalearth.web import WebMap
                >>> m = WebMap().text(4.9, 52.4, "Amsterdam", name="ams")
                >>> m.set_visible("ams", False).figure_spec.layers.is_visible("ams")
                False
                >>> m._renderer.is_visible("ams")
                False
                >>> m.set_visible("ams")._renderer.is_visible("ams")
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
            KeyError: if no layer has that id, naming the ids that do — the same sentence its four sibling
                calls answer with, since a caller who named a layer that is not there made one mistake.
            IndexError: if the position is outside the map, or outside the layer's band.

        Note:
            This reaches the page: the widget is built by replaying the queue in order, and the reconcile
            re-arranges the queue (:meth:`~digitalearth.web.render.renderer.Renderer._arrange`) — so what MapLibre
            adds last, and therefore draws on top, follows.

            A deck.gl layer (`point_cloud`, `model`, `deck_scatter`, `deck_polygons`, and the big-data routes
            of `points`/`polygons` — see :attr:`~digitalearth.web.render.renderer.DrawnLayer.route`) is not a
            MapLibre style layer, and the page composes all of them into **one** overlay handed over after
            the whole queue. A **described** one reaches the page all the same: the overlay is interleaved,
            so it names the style layer it draws beneath and deck.gl inserts it there.

            Two kinds of layer cannot be ordered at all. A layer a caller wired themselves through
            :meth:`add_layer`/:meth:`add_underlay` with a callable is added inside that callable under ids
            this map never sees, so a deck layer is placed relative to the nearest style layer it *can*
            name. And `tiles_3d` — the one deck builder still recording no description, its tileset streaming
            from a URL rather than a feature frame this tier can serve — mints no layer id, so there is
            nothing here to address it by; it shares one slot in the queue and draws above every style layer,
            whenever it was called (review R2-H5). `deck_scatter`, `deck_polygons` and the big-data routes
            joined the tree in #396, so they are ordered like `point_cloud`/`model`.

        Examples:
            - Two labels, reordered by id:
                ```python
                >>> from digitalearth.web import WebMap
                >>> m = WebMap().text(4.9, 52.4, "Amsterdam", name="ams")
                >>> m = m.text(2.35, 48.86, "Paris", name="par")
                >>> m.move_layer("par", 0).layer_ids
                ['par', 'ams']
                >>> [drawn.id for drawn in m.layers]
                ['par', 'ams']

                ```
        """
        # The same question its four siblings ask, in the same words: without it this one method answered out
        # of `LayerTree.move` — "no layer 'nope' in this tree; layers are [...]" — about a tree the caller
        # never handled, and named neither the map nor the ids that are on it (review R2-N6).
        self._require_layer(layer_id)
        self._change(self._figure_with(self._layer_tree.move(layer_id, index)))
        return self

    def replace_layer(self, layer: LayerSpec) -> Self:
        """Swap a layer's description for another, keeping its id and its place in draw order.

        This is how a layer is restyled or re-pointed after it has been drawn: MapLibre bakes the paint into
        the layer object the page adds, so the renderer builds it again from the new description rather than
        setting a property on what is there.

        Args:
            layer: The new description. Its id names the layer it replaces.

        Returns:
            This map (chainable).

        Raises:
            CapabilityError: if the replacement names a kind this tier does not draw, naming the kind and the
                backend that has no drawer for it. Raised off the declaration, before a description is built
                or the widget is touched. It subclasses `ValueError`, so a caller catching that catches this.
            KeyError: if no layer has that id, naming the ids that do.
            ValueError: if `layer` is not a `LayerSpec`, or if it draws from data and names no `source_id`:
                the drawers read the source out of the figure, and a missing one reaches the drawer as
                `None` and fails somewhere it cannot explain. A layer this tier draws from its description
                alone — `terrain`, and a raster or composite whose pixels are a tile pyramid or a COG beside
                the page — needs no `source_id` and is not asked for one.

        Examples:
            - A label re-described keeps its id and its place:
                ```python
                >>> from dataclasses import replace
                >>> from digitalearth.web import WebMap
                >>> m = WebMap().text(4.9, 52.4, "Amsterdam", name="ams")
                >>> _ = m.replace_layer(replace(m.get_layer("ams"), label="Capital"))
                >>> m.get_layer("ams").label
                'Capital'

                ```

        Note:
            **The classification goes with the classes, and so does the key.** A replacement whose `color`
            channel is constant or absent leaves the layer with nothing to label, so the classification
            filed for it is dropped — as it is when the layer itself goes (:meth:`remove_layer`) — and the
            :class:`~digitalearth.base.spec.encoding.Guide` comes off the replacement with it. A key asked
            for by name is then refused with the same message an unclassified layer gets, rather than with
            the lower-level "nothing drives the 'color' channel" the stale entry used to let a caller reach.
            A replacement in other colours loses the old key as well; a raster is given one for the new colours.
            The old key is back once the layer is given the old colours again.

            A replacement that names the source of another layer is drawn without the popup or tooltip that was
            asked for on the old data. Ask for it again to have it on the new data.

            Both halves matter because a **constant** `Encoding` may carry a guide. Left there, the layer
            went on saying its colour was explained by a key nothing can draw — the panel is derived from
            the keyable layers and correctly drew none — so a `FigureSpec` written out claimed a key the
            picture did not have (review L4).
        """
        # By type before by id: `getattr(layer, "id", None)` made the id lookup fail first, so a caller who
        # passed the id where the description belongs was answered "no layer None on this map" — an id they
        # never wrote, about an argument that was not a description at all. The static tier settled this shape
        # in round 1; the four tiers gave four classes for one bad argument (review R2-M9).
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
        CAPABILITIES.require(layer.kind, caller="WebMap.replace_layer")
        # Imported here, not at module scope: the renderer resolves its drawers from the builder modules, and
        # every one of those imports this module, so a top-level import would close a cycle.
        from digitalearth.web.render.renderer import draws_from_description

        # `draws_from_description` is the tier's own answer to "does this layer's drawer read a figure
        # source?", which is the question this guard means to ask; the registry answers a different one —
        # what the kind *is* across all four tiers. This tier's terrain draws from a tile-URL template its
        # description carries, and so does a raster or a composite whose pixels were written beside the page
        # (review R2-M13), so demanding a `source_id` for either would refuse every replacement of a layer
        # that never had one.
        if (
            layer.source_id is None
            and kind_info(layer.kind).takes != "none"
            and not draws_from_description(layer)
        ):
            raise ValueError(
                f"layer {layer.id!r} is a {layer.kind!r} layer, which draws from data, so its replacement "
                f"needs a source_id; got None"
            )
        # The classification goes with the classes, and **so does the key**. `_legends` is the dict beside
        # the tree that order 24 exists to stop trusting, and this was the one layer-management call that
        # never told it anything: a layer restyled to a flat colour stayed filed as classified, so
        # `legend(layer_id=...)` got past `_legend_of` on the strength of the stale entry and failed a level
        # down in `Symbology.with_guide` with the base-level "nothing drives the 'color' channel" instead of
        # this tier's own refusal (review L8).
        #
        # The `Guide` had to follow for the same reason one step out: a *constant* `Encoding` may carry one,
        # so a hand-built replacement came through with `Guide(show=True)` on a channel nothing varies —
        # the panel correctly drew nothing for it (a constant colour is not keyable) and the record
        # correctly claimed a key, which is a `FigureSpec` describing a key nothing can draw (review L4).
        # Taken off *before* the replacement lands, because it is part of the description being landed;
        # `with_guide(None)` is a no-op on a channel nothing drives, so this never refuses. The
        # classification is dropped after, because `_change` can still refuse the replacement.
        flat = layer.symbology.encoding("color")
        unkeyable = flat is None or flat.is_constant
        if unkeyable:
            layer = replace_fields(layer, symbology=layer.symbology.with_guide(None))
        self._change(self._figure_with(self._layer_tree.replace(layer)))
        if unkeyable:
            self._forget_legend(layer.id)
        return self

    @property
    def viewport(self) -> Viewport:
        """Where the map is looking, as a value.

        Returns:
            A :class:`~digitalearth.base.spec.Viewport` in the CRS the tier places data in (EPSG:4326, which
            is what `WebMap(crs=)` accepts), carrying the `center` and `zoom` the map was built with and the
            bounds an explicit :meth:`set_bounds` asked for. The projection MapLibre draws in is a property of
            the style rather than of the data, which is why it is not this CRS.

        Examples:
            - What a map was built to look at is readable as a value:
                ```python
                >>> from digitalearth.web import WebMap
                >>> view = WebMap(center=(4.9, 52.4), zoom=7).viewport
                >>> view.center, view.zoom, view.crs
                ((4.9, 52.4), 7.0, 4326)

                ```
            - A region asked for with `set_bounds` frames the view:
                ```python
                >>> from digitalearth.web import WebMap
                >>> WebMap().set_bounds([3.0, 50.0, 7.0, 54.0]).viewport.bounds.as_bbox()
                [3.0, 50.0, 7.0, 54.0]

                ```
            - A box across the 180th meridian is recorded with its eastern edge counted past 180 degrees:
                ```python
                >>> from digitalearth.web import WebMap
                >>> WebMap().set_bounds((170, -20, -170, 20)).viewport.bounds.as_bbox()
                [170.0, -20.0, 190.0, 20.0]

                ```
        """
        fitted = self._fit if isinstance(self._fit, dict) else {}
        box = fitted.get("bounds")
        bounds = self._frame_bounds(box) if box is not None else None
        return Viewport(
            self.crs,
            bounds=bounds,
            globe=self._projection == "globe",
            center=tuple(self.center) if self.center is not None else None,
            zoom=float(self.zoom) if self.zoom is not None else None,
        )

    def _as_display_point(self, x: float, y: float, crs: Any) -> tuple:
        """Return one coordinate pair in the CRS this tier places data in.

        Args:
            x: The x coordinate, in `crs`.
            y: The y coordinate, in `crs`.
            crs: What they are measured in.

        Returns:
            `(lon, lat)` in the display CRS. A point already in it is returned unchanged, so the common call
            costs nothing; anything else goes through pyramids, as every other placement in this tier does.

        Raises:
            ValueError: when the point cannot be expressed in the display CRS.
        """
        if crs is None or same_crs(crs, self.crs):
            return x, y
        # A point is a rectangle with no width: `Bounds.to_crs` is the tier's own reprojection, through
        # pyramids, and using it keeps geopandas out of this module (the import guard, and the rule that
        # pyramids owns every CRS operation).
        moved = Bounds(x, y, x, y, crs=crs).to_crs(self.crs)
        return float(moved.xmin), float(moved.ymin)

    def _record_furniture(
        self, kind: str, *, anchor: Any = None, **options: Any
    ) -> None:
        """Record a control the map draws, as furniture on its panel (#292).

        Calling a control builder twice records one item: MapLibre would add a second control in the same
        corner, which is a caller repeating themselves rather than asking for two.

        Args:
            kind: The registered furniture name — `"navigation"`, `"scale_bar"`, ….
            anchor: The corner it sits in; `None` takes the registered default.
            **options: What the control was built with, for a renderer that draws it from the description.
        """
        item = Furniture(kind, anchor=anchor, options=options)
        self._furniture = [held for held in self._furniture if held.kind != kind]
        self._furniture.append(item)

    def _forget_furniture(self, kind: str) -> None:
        """Forget a control the map no longer draws.

        Args:
            kind: The registered furniture name.
        """
        self._furniture = [held for held in self._furniture if held.kind != kind]

    def _record_tooltip(
        self, layer_id: str, fields: Any, *, trigger: str, explicit: bool = False
    ) -> None:
        """Record what a popup or tooltip shows, as a channel on the layer it is bound to (#292).

        Per-layer interaction is an encoding, not a separate object: put it on the layer and it travels with
        it, so removing the layer removes what pops up over it — which is what left a page emitting
        `addPopup` for a layer that was no longer there.

        A MapLibre layer is not always a described one. A cluster draws three — the bubbles, their counts
        and the loose points — under one tree entry; a graticule draws its labels beside its lines; a basemap
        is a layer the tier never indexes. A popup over any of those is a real popup, so it is drawn and
        simply not described: the alternative was a `KeyError` that broke `cluster(...).popup(...)`
        outright (review H3).

        A *named* layer is different. `popup(fields, layer="typoed")` is a caller naming something, and
        skipping the description for it accepted the typo in silence while still queueing the closure — so
        the saved page called `map.on('click', 'typoed', ...)` and failed in a browser console instead
        (review H7). An id the caller wrote is checked; an id the tier chose is not.

        Args:
            layer_id: The layer the popup or tooltip is bound to.
            fields: The field names shown; `None`, like an empty list, means every field, which is what the
                builders already mean by it.
            trigger: `"click"` for a popup, `"hover"` for a tooltip.
            explicit: Whether the caller named the layer, rather than it defaulting to the last one drawn.

        Raises:
            KeyError: when the caller named a layer this map has not drawn.
        """
        if layer_id not in self._layer_tree.ids:
            if explicit:
                raise KeyError(
                    f"no layer {layer_id!r} on this map; its layers are {self.layer_ids}"
                )
            return
        held = self._layer_tree.get(layer_id)
        shown = () if fields is None else tuple(fields)
        # A click popup and a hover tooltip are two interactions, and a layer may carry both. Writing one
        # `tooltip` encoding meant the second call replaced the first: `popup(["v"]).tooltip(["w"])` drew
        # both and described only the hover, losing the popup's own fields (review M10). What each trigger
        # shows is kept beside the channel; the channel itself carries the hover's fields where there is
        # one, since that is the reading a renderer with a single hover slot needs.
        bound = {
            **dict(held.symbology.props.get("interactions", {})),
            trigger: list(shown),
        }
        primary = "hover" if "hover" in bound else trigger
        symbology = Symbology(
            encodings={
                **dict(held.symbology.encodings),
                "tooltip": Encoding.constant("tooltip", tuple(bound[primary])),
            },
            props={**dict(held.symbology.props), "interactions": bound},
        ).with_props(tooltip_trigger=primary)
        self._layer_tree = self._layer_tree.replace(
            replace_fields(held, symbology=symbology)
        )

    def _forget_slider_frame(self, layer_id: str) -> None:
        """Drop a removed layer from the time slider, and the slider itself when a series no longer remains.

        Args:
            layer_id: The layer being removed.

        Note:
            A slider that still named a removed layer stepped onto a layer that was not there — the page
            kept a control that did nothing, which is the dangling reference this seam is meant to end. The
            ``< 2`` rule mirrors :meth:`_forget_temporal_step`, which nulls ``_temporal`` once fewer than two
            step layers remain: the two cleanup seams agree, so a one-step remnant never leaves a one-row
            picker behind for a map that reports no series.
        """
        slider = next(
            (item for item in self._furniture if item.kind == "time_slider"), None
        )
        if slider is None:
            return
        named = tuple(slider.options.get("layers", ()))
        if layer_id not in named:
            return
        kept = [held for held in named if held != layer_id]
        # One step is not a series — once removing this layer leaves fewer than two, forget the control
        # rather than re-recording a one-row picker that `_temporal_switcher` (and `_forget_temporal_step`,
        # which nulls `_temporal` on the same boundary) would both treat as no series at all.
        if len(kept) < 2:
            self._forget_furniture("time_slider")
            return
        # The frame at the same position goes with the layer. Dropping the layer alone left a slider with
        # more stops than layers — three frames for two layers — so a renderer drawing the control from the
        # description stepped onto a frame that names nothing (review M9).
        frames = tuple(slider.options.get("frames", ()))
        self._record_furniture(
            "time_slider",
            anchor=slider.anchor,
            **{
                **dict(slider.options),
                "layers": tuple(kept),
                **(
                    {
                        "frames": tuple(
                            f for f, held in zip(frames, named) if held != layer_id
                        )
                    }
                    if len(frames) == len(named)
                    else {}
                ),
            },
        )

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
        placed: Any = None,
    ) -> bool:
        """Record a data layer so it can be addressed later.

        Args:
            layer_id: The MapLibre layer id.
            label: What a layer switcher should call it; `None` — or a name that is nothing but
                whitespace — falls back to the id. Normalised with
                :func:`~digitalearth.base.spec.layer.layer_name`, so it agrees with the id it came from.
            kind: What sort of layer it is — a registered, engine-neutral kind such as `"raster"`,
                `"choropleth"` or `"points"` (:func:`~digitalearth.base.registry.kinds`), not the MapLibre layer
                type — so the tree describes the layer rather than only naming it.
            visible: Whether the layer was built visible. A builder that takes `visible=` passes it on, so the
                tree says what the MapLibre layout says; a builder without one builds visible, except
                :meth:`add_layer`, which reads the flag off the caller's own object — a layer handed in with
                `layout={"visibility": "none"}` is registered hidden (review L10). It is recorded by
                truthiness, as the builders decide the layout by it: `visible=0` draws a hidden layer and
                records one.
            band: Where the layer is drawn, when its kind does not say — what a caller's own object needs,
                since `custom:maplibre` names the engine rather than what it draws. `None` takes the kind's band.
            source: What the layer draws, recorded in the figure's sources under the layer's id — a path, a
                URL, or the object itself. `None` for a layer drawn from no data, such as a graticule.
            symbology: How the layer looks, as values rather than as the compiled engine expression. `None`
                records an empty symbology.
            placed: `source` as the builder already holds it in the display CRS, handed to the first draw so
                the drawer does not warp the same data again (review M8). What the figure records is still
                `source`, the caller's own data, so a redraw from the figure places it for itself. `None` has
                the first draw open `source` too.

        Returns:
            `True` when the layer is registered. `False` when its drawer declined to draw it — an
            unplaceable raster, an empty collection — in which case nothing is left behind and the caller
            must not treat it as the map's last layer.

        Note:
            The tree places the layer in the band its kind declares, so nothing here computes a position.
            For a kind in :data:`~digitalearth.web.render.renderer.DRAWN_KINDS` this then **draws it too**, from
            the description just recorded, and queues a reference to it in that same band — the builder has
            nothing left to queue. A kind the renderer does not own yet is still drawn by its builder, which
            queues the MapLibre closure itself — with :meth:`_queue` or one of the band registrations — into
            the same band. Either way the tree's order stays the order the map draws in.

            What the builder noted of the layer's extent before it had an id is filed under the id last, once
            the layer is on the map (:meth:`_file_extent`). A layer that was declined or refused files nothing.

        Raises:
            KeyError: when `kind` is not a registered layer kind — a builder passing a name the registry cannot
                look up, which no caller input reaches.
            ValueError: when `LayerSpec` refuses the id (an empty string) or the kind, or when the id is already in
                the tree. A builder reaches none of these: its `name=` becomes the id with surrounding
                whitespace removed (review R2-H4), and `_layer_id` generates an id for a blank name and
                suffixes a repeated one.
                Also when a drawn kind's `symbology` carries none of the props its drawer reads, which a
                description built by hand can miss.
            OffLimbError: when the map is `strict` and the drawer found nothing it could place. Without
                `strict` the layer is skipped with a warning and `False` comes back instead.
            Exception: whatever else a drawer raises, after the layer has been forgotten again (see
                :meth:`_forget_layer`) — a figure must not name a layer that was not drawn, and that is as
                true of a refusal as it is of a skip.
        """
        kind_info(kind)
        # Whatever this builder classified belongs to the layer it is indexing. Captured here because this
        # is the one place every builder passes its own id, right after drawing. By identity, so the
        # classification of an earlier layer is not filed again under a later unclassified one.
        if self.last_legend is not None and self.last_legend is not self._filed_legend:
            self._legends[layer_id] = self.last_legend
            self._filed_legend = self.last_legend
        if source is not None:
            # Namespaced per map: every `WebMap` restarts its layer numbering, so two maps in one session
            # both minted `circle-2` and the second registration replaced the first — map A's stored figure
            # then described map B's data (review H2).
            self._sources[layer_id] = DataRef.of(
                source, name=f"{self._objects_ns}:{layer_id}"
            )
        # Imported here, not at module scope: `digitalearth.web.render.renderer` is reached through the package,
        # whose `__init__` builds the map this module defines.
        from digitalearth.web.render.renderer import DRAWN_KINDS, portable_encodings

        recorded = Symbology() if symbology is None else symbology
        # The same style said twice: MapLibre's `paint` stays exactly as the builder wrote it, because that
        # is what the drawer rebuilds the layer from, and the declared channels it drives are recorded
        # beside it so another tier can read the layer's style at all (#328). Laid *over* the derived half,
        # so an encoding a builder wrote itself — `popup()`'s `tooltip` — outranks anything lifted here.
        #
        # The lift needs nothing from here beyond the description: which values were *asked* for is
        # recorded by the builder that wrote them (#334), so the `kind` this method used to thread through
        # — the key the tables of measured defaults were looked up by — is no longer part of the question.
        recorded = recorded.merged_over(
            Symbology(encodings=portable_encodings(recorded))
        )
        self._layer_tree = self._layer_tree.add(
            # By truthiness, as every builder decides the MapLibre layout: `LayerSpec` takes only a real boolean,
            # and handing it `visible=0` turned a call that built a hidden layer into a ValueError.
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
        # Drawn as it is recorded, for the kinds the renderer owns: what it holds is what `layers` reports
        # and what the widget is built from, so a description and its drawing cannot drift apart.
        if kind in DRAWN_KINDS:
            try:
                drawn = self._renderer.draw_layer(
                    self.figure_spec, layer_id, opened=placed
                )
            except BaseException:
                # A refusal — `strict`, a description its drawer cannot read — is the same drift as a
                # decline, and takes the record back the same way before it reaches the caller.
                self._forget_layer(layer_id)
                raise
            if drawn is None:
                # The drawer declined — an unplaceable raster, an empty collection — and has said why.
                # A described layer nothing draws is exactly the drift this seam removes, so the record
                # goes with the drawing: the caller sees a map that never registered it.
                self._forget_layer(layer_id)
                return False
            # In the layer's *own* band when it declares one — what a caller's `custom:maplibre` object
            # needs, since the engine name says nothing about what it draws — else the kind's.
            self._queue_in_band(_Described(layer_id), band or band_of(kind))
        self._file_extent(layer_id)
        return True

    def _forget_layer(self, layer_id: str) -> None:
        """Take back everything :meth:`_index_layer` recorded for a layer its drawer did not draw.

        What `_index_layer` calls when a drawer declines or raises. Dropping the tree entry and the source
        reference alone left the rest behind (review M6): the object stayed in the process-global registry
        for the life of the process, and the id stayed issued, so a caller who retried the same `name=` got
        `dem-2` — which a layer switcher shows the viewer. The classification the builder filed under the
        id goes too, since a later layer may now be given the same id. This is what the static tier's
        `Scene._forget_layer` does for the same two paths.

        What the builder noted of the layer's extent goes as well, with anything filed under the id: left
        waiting, the notes were filed under the next layer the map built, which then framed a place it does
        not draw.

        Unlike :meth:`remove_layer`, the registered object *is* forgotten here: a layer that was never
        drawn was never in a figure this map reported, so no captured `figure_spec` can name it.

        Args:
            layer_id: The layer to forget. Parts it never recorded are skipped, so this is total: any id
                may be passed, and an id nothing recorded takes nothing back.

        Note:
            Both of `_index_layer`'s calls sit after the tree add, so today no caller in `src/` reaches the
            skip below (review N4). It is kept because it is what makes the rollback safe to write as one
            call that need not know how far the body it is undoing got — the alternative, removing from the
            tree unconditionally, turns a cleanup into a `KeyError` that hides whatever made the build
            stop. `tests/web/test_web_base.py` pins that, since `src/` cannot.

        Examples:
            - An id nothing recorded takes nothing back:
                ```python
                >>> from digitalearth.web import WebMap
                >>> m = WebMap().text(4.9, 52.4, "Amsterdam", name="amsterdam")
                >>> m._forget_layer("never-added")
                >>> m.layer_ids
                ['amsterdam']

                ```
            - What was noted for the layer is not left waiting for the next one:
                ```python
                >>> from digitalearth.web import WebMap
                >>> m = WebMap()
                >>> m._note_bounds((4.0, 52.0, 5.0, 53.0))
                >>> m._forget_layer("never-added")
                >>> print(m._noted_extent)
                None

                ```
        """
        from digitalearth.web.render.renderer import derived_ids

        derived: tuple = ()
        if layer_id in self._layer_tree.ids:
            derived = derived_ids(self._layer_tree.get(layer_id).kind, layer_id)
            self._layer_tree = self._layer_tree.remove(layer_id)
        self._sources.pop(layer_id, None)
        # What its builder or its drawer noted of its extent is not filed under a layer that is not on the map.
        self._layer_extents.pop(layer_id, None)
        self._noted_extent = None
        # The key `_index_layer` registered under, rather than whatever reference the builder was given:
        # a path, or a `DataRef` the caller registered themselves, is not this map's to forget.
        forget_object(f"{self._objects_ns}:{layer_id}")
        self._custom.pop(layer_id, None)
        # The ids its drawer would have derived were reserved with it (review M5), and go back with it.
        self._issued_ids.difference_update(
            {layer_id, *derived} - set(self._layer_tree.ids)
        )
        self._forget_legend(layer_id)

    def _forget_legend(self, layer_id: str) -> None:
        """Drop the classification filed under a layer, and stop describing it as the most recent one.

        Args:
            layer_id: The layer whose key goes.

        Note:
            When the dropped key was `last_legend`, the most recent surviving layer's key takes its place,
            or none. `_filed_legend` follows it: it is how `_index_layer` tells a fresh classification from
            the one already filed, and left pointing at the dropped key, the next *unclassified* layer was
            filed under the survivor's key and drew a colour key it was never classified with.
            :attr:`last_breaks` follows it too, and is read off the key that takes over: the key's values.

            Both are still load-bearing after order 24, for narrower jobs than before. The promotion no
            longer decides what is **drawn** — :func:`~digitalearth.web.decoration.decoration.refresh_legend_panel`
            derives that from the guides the live layers carry — but :attr:`last_legend` is a public
            accessor, and one left describing a removed layer is the wrong answer to a question a caller is
            invited to ask. And `_filed_legend` still guards the filing itself: a description handed in
            through :meth:`add_layer` may carry a field-driven `color` encoding of its own without any
            fresh classification behind it, and without the marker whatever `last_legend` happened to hold
            would be filed under it (pinned by `tests/web/test_web_seam.py`).
        """
        self._legends.pop(layer_id, None)
        self._find_latest_key()

    def _find_latest_key(self) -> None:
        """Describe a classification that is on the map as the most recent one, when the one described is not.

        The most recent surviving classification takes its place, or none. Left alone, `last_legend` went on
        describing a layer that was gone, or the colours a layer was drawn in before (review M5). A map that
        describes none is left so: a figure drawn into an empty map files keys for its rasters, and classifies
        nothing.

        Examples:
            - With the layer described gone, the topmost classified layer that is left is described:
                ```python
                >>> import geopandas as gpd
                >>> from shapely.geometry import Point
                >>> from digitalearth.web import WebMap
                >>> wells = gpd.GeoDataFrame({"depth": [1.0, 2.0], "flow": [5.0, 9.0]}, crs=4326,
                ...                          geometry=[Point(0, 0), Point(1, 1)])
                >>> m = WebMap().points(wells, name="a", column="depth").points(wells, name="b", column="flow")
                >>> del m._legends["b"]
                >>> m._find_latest_key()
                >>> m.last_legend["column"], m.last_breaks
                ('depth', [1.0, 1.25, 1.5, 1.75, 2.0])

                ```
        """
        if self.last_legend is None:
            return
        surviving = [
            self._legends[held] for held in self.layer_ids if held in self._legends
        ]
        if not any(key is self.last_legend for key in surviving):
            self._describe_latest(surviving[-1] if surviving else None)

    def _describe_latest(self, key: dict | None) -> None:
        """Make a filed classification the one :attr:`last_legend` and :attr:`last_breaks` describe.

        The two are one classification read two ways, so they are only ever moved together (review L7). The filing
        marker moves with them, or the next unclassified layer is filed under this key.

        The breaks are read off the key. That gives what the builder set for every layer but those of
        `density_contours`, whose breaks are the levels it draws and whose key shows even steps of the ramp between
        them. So a call that is refused puts the breaks back itself, and does not ask for them here.

        Args:
            key: The classification, as it is filed under a layer; `None` when no layer on the map has one.

        Examples:
            - The breaks are the values of the classification that is described:
                ```python
                >>> from digitalearth.web import WebMap
                >>> m = WebMap()
                >>> m._describe_latest({"kind": "graduated", "column": "pop", "values": [0.0, 2.0, 5.0], "colors": []})
                >>> m.last_legend["column"], m.last_breaks
                ('pop', [0.0, 2.0, 5.0])
                >>> m._describe_latest(None)
                >>> print(m.last_breaks)
                None

                ```
        """
        self.last_legend = self._filed_legend = key
        self.last_breaks = None if key is None else list(key["values"])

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
                >>> import geopandas as gpd
                >>> from shapely.geometry import Point
                >>> from digitalearth.web import WebMap
                >>> points = gpd.GeoDataFrame(geometry=[Point(4.9, 52.4)], crs=4326)
                >>> WebMap().points(points, name="obs").get_layer("obs").kind
                'points'

                ```
        """
        self._require_layer(layer_id)
        return self._layer_tree.get(layer_id)

    def restyle(self, layer_id: str, **paint: Any) -> Self:
        """Re-colour or re-size a drawn layer in place, by id (WBT-1).

        The named MapLibre paint properties are merged onto the layer's recorded style and the figure is
        redrawn, so the change round-trips to a saved page exactly as a hidden layer does — this tier redraws
        from the description rather than mutating the live widget. Only the properties named change; the rest
        of the layer's paint is kept. Keyword names use `_` where MapLibre uses `-` (`circle_opacity` →
        `circle-opacity`), the same spelling the builders translate from.

        A layer painted in other colours than its colour key explains is shown without the key, and with it again once
        it has those colours back.

        Args:
            layer_id: The layer to re-style.
            **paint: MapLibre paint properties to set — e.g. `circle_opacity=0.5`, `fill_color="#f00"`.
                Each replaces that one property; the others on the layer are untouched.

        Returns:
            This map (chainable).

        Raises:
            KeyError: if no layer has that id, naming the ids that do.

        Examples:
            - Recolour a point layer; the new paint is on its description and the rest is kept:
                ```python
                >>> import geopandas as gpd
                >>> from shapely.geometry import Point
                >>> from digitalearth.web import WebMap
                >>> pts = gpd.GeoDataFrame(geometry=[Point(4.9, 52.4)], crs=4326)
                >>> m = WebMap().points(pts, name="obs").restyle("obs", circle_opacity=0.25)
                >>> m.get_layer("obs").symbology.props["paint"]["circle-opacity"]
                0.25

                ```
        """
        self._require_layer(layer_id)
        layer = self.get_layer(layer_id)
        merged_paint = dict(layer.symbology.props.get("paint") or {})
        merged_paint.update(
            {key.replace("_", "-"): value for key, value in paint.items()}
        )
        restyled = replace_fields(
            layer,
            symbology=layer.symbology.with_props(
                paint=merged_paint, **_portable_text_paint(layer.kind, merged_paint)
            ),
        )
        self._change(self._figure_with(self._layer_tree.replace(restyled)))
        return self

    def filter(self, layer_id: str, expression: Any) -> Self:
        """Filter a drawn layer's features by a MapLibre expression, by id (WBT-1).

        The expression is recorded on the layer and the figure redrawn, so it reaches the live widget and a
        saved page alike. It is **applied by the vector drawers** — ``points`` / ``lines`` / ``polygons`` /
        ``choropleth`` / ``labels`` / the contour kinds, and MVT ``vector_tiles`` — which pass it to the
        MapLibre layer. The other kinds (``heatmap``, ``clusters``, the deck overlays, ``extrusion``, ``mesh``)
        record it but do not draw it, so a filter on one of those is a no-op today. Pass a MapLibre JSON
        expression — ``["==", ["get", "class"], "road"]`` — stored as nested tuples and written back as a list
        by ``to_dict``; ``None`` clears the filter.

        Args:
            layer_id: The layer to filter.
            expression: A MapLibre filter expression as a list (the only form MapLibre reads), or ``None`` to
                clear it. A SQL-like string — the form the static / interactive tiers accept — is refused
                here, because MapLibre cannot read it.

        Returns:
            This map (chainable).

        Raises:
            KeyError: if no layer has that id, naming the ids that do.
            ValueError: if `expression` is neither ``None`` nor a list/tuple — refused at the call rather than
                deferred to an opaque engine error when the figure is drawn.

        Examples:
            - A filter is recorded on the layer (stored as nested tuples):
                ```python
                >>> import geopandas as gpd
                >>> from shapely.geometry import Point
                >>> from digitalearth.web import WebMap
                >>> pts = gpd.GeoDataFrame({"k": ["a"]}, geometry=[Point(4.9, 52.4)], crs=4326)
                >>> m = WebMap().points(pts, name="obs").filter("obs", ["==", ["get", "k"], "a"])
                >>> m.get_layer("obs").filter
                ('==', ('get', 'k'), 'a')

                ```
        """
        self._require_layer(layer_id)
        if expression is not None and not isinstance(expression, (list, tuple)):
            raise ValueError(
                f"filter() takes a MapLibre JSON expression (a list), e.g. ['==', ['get', 'class'], 'road'], "
                f"or None to clear it; got {type(expression).__name__}. A SQL-like string filter is a static / "
                f"interactive-tier form MapLibre cannot read."
            )
        layer = self.get_layer(layer_id)
        filtered = replace_fields(layer, filter=expression)
        self._change(self._figure_with(self._layer_tree.replace(filtered)))
        return self

    def zoom_range(
        self,
        layer_id: str,
        lowest: float | None = None,
        highest: float | None = None,
    ) -> Self:
        """Show a drawn layer only between two zoom levels, by id.

        Detail that is noise on a wide view and useful close up — labels, small streams — stays out of the way until
        the viewer zooms in.

        Args:
            layer_id: The layer to limit.
            lowest: The first zoom level that shows it; `None` leaves this end open.
            highest: The zoom level it disappears at; `None` leaves this end open.

        Returns:
            This map (chainable).

        Raises:
            KeyError: if no layer has that id, naming the ids that do.
            ValueError: if the levels are not between 0 and 24 with `lowest` below `highest`, or if the layer is not
                one MapLibre draws — a deck.gl layer, terrain, or a caller's own function.

        Examples:
            - Points that appear from zoom 8, and never disappear again:
                ```python
                >>> import geopandas as gpd
                >>> from shapely.geometry import Point
                >>> from digitalearth.web import WebMap
                >>> wells = gpd.GeoDataFrame(geometry=[Point(4.9, 52.4)], crs=4326)
                >>> m = WebMap().points(wells, name="wells").zoom_range("wells", 8)
                >>> m.get_layer("wells").symbology.props["zooms"]
                (8.0, None)

                ```
        """
        self._require_layer(layer_id)
        call = "WebMap.zoom_range()"
        low = None if lowest is None else as_finite(lowest, "lowest", call)
        high = None if highest is None else as_finite(highest, "highest", call)
        start, end = 0.0 if low is None else low, 24.0 if high is None else high
        if not 0 <= start < end <= 24:
            raise ValueError(
                f"{call} needs 0 <= lowest < highest <= 24; got lowest={lowest!r}, highest={highest!r}"
            )
        self._require_style_layer(layer_id, f"{call} cannot limit")
        layer = self.get_layer(layer_id)
        zooms = None if low is None and high is None else (low, high)
        limited = replace_fields(
            layer, symbology=layer.symbology.with_props(zooms=zooms)
        )
        self._change(self._figure_with(self._layer_tree.replace(limited)))
        return self

    def blend(self, layer_id: str, mode: str) -> Self:
        """Mix a drawn layer with what lies under it, instead of laying it over, by id.

        `"multiply"` over a hillshade keeps both the relief and the colours, where an opacity would wash both out.

        Args:
            layer_id: The layer to mix.
            mode: `"multiply"` darkens: white leaves what is under it as it is. `"screen"` lightens: black does.
                `"add"` adds the light of both, for glowing points or lights at night. `"normal"` lays the layer over
                the others again.

        Returns:
            This map (chainable).

        Raises:
            KeyError: if no layer has that id, naming the ids that do.
            ValueError: for another mode, or if the layer is not one MapLibre draws — a deck.gl layer, terrain, or a
                caller's own function.

        Note:
            A layer is mixed with the layers under it and with the basemap. On a map with nothing there, `"multiply"`
            draws nothing. A figure drawn on another tier lays the layer over the others.

        Examples:
            - The mode is recorded on the layer:
                ```python
                >>> import geopandas as gpd
                >>> from shapely.geometry import box
                >>> from digitalearth.web import WebMap
                >>> parks = gpd.GeoDataFrame(geometry=[box(4, 52, 5, 53)], crs=4326)
                >>> m = WebMap().polygons(parks, name="parks").blend("parks", "multiply")
                >>> m.get_layer("parks").symbology.props["blend"]
                'multiply'

                ```
        """
        call = "WebMap.blend()"
        if mode not in _BLEND_MODES:
            raise ValueError(
                f"{call}: mode= is one of {list(_BLEND_MODES)}; got {mode!r}"
            )
        self._require_layer(layer_id)
        self._require_style_layer(layer_id, f"{call} cannot mix")
        layer = self.get_layer(layer_id)
        mixed = replace_fields(
            layer,
            symbology=layer.symbology.with_props(
                blend=None if mode == "normal" else mode
            ),
        )
        self._change(self._figure_with(self._layer_tree.replace(mixed)))
        return self

    def _require_style_layer(self, layer_id: str, refusal: str) -> None:
        """Refuse a layer that MapLibre does not draw with layers of its own.

        Args:
            layer_id: The layer.
            refusal: How the message starts: the public method, and what it cannot do.

        Raises:
            ValueError: naming the layer and its kind.
        """
        from digitalearth.web.render.renderer import STYLE_ROUTE

        drawn = self._renderer.drawn.get(layer_id)
        if drawn is not None and drawn.route != STYLE_ROUTE:
            raise ValueError(
                f"{refusal} {layer_id!r}: a {self.get_layer(layer_id).kind!r} layer is not drawn by MapLibre's own "
                f"layers (deck.gl, terrain, or a caller's function)"
            )

    def set_data(self, layer_id: str, data: Any) -> Self:
        """Replace the data a drawn layer reads, by id.

        The layer keeps its id, kind and style, and is drawn again from the new data. A path or a URL is recorded as
        itself. A table or raster in memory can be written into a page, and a figure that names one cannot be stored,
        as with the data a layer was first given.

        The colour and size scales stay those of the first data, so two results can be compared on one key. A code that
        a categorical raster did not have is drawn in the colour of missing data. A composite has no key, and is
        stretched to the new raster unless it was given `limits`. The cells of `hexbin` and `gridbin` have none either,
        and deck.gl colours them over the range of the new data.

        The view widens to take in the new data beside the old, unless `set_bounds` or the map's `center` or `zoom` has
        fixed it. Cells drawn from their ids do not widen it. A path given again is read again, so a file that was
        rewritten is drawn as it is now.

        Display the map again to see the change: a map already on screen does not follow it. Tables that were
        replaced are held until :meth:`close`, because an earlier figure may still name them.

        Args:
            layer_id: The layer whose data to replace.
            data: What the layer's builder accepts: a pyramids `FeatureCollection` or `Dataset`, a GeoDataFrame, or a
                path or URL to one. A `contours` layer holds the lines it traced, so it takes lines and not a raster.

        Returns:
            This map (chainable).

        Raises:
            KeyError: if no layer has that id, naming the ids that do; or if the data lacks a column that the layer is
                drawn from, or that a deck.gl tooltip, or a popup or tooltip with a formatted value, shows.
            ValueError: if the layer draws from no data source (a graticule, a tile basemap, a `field` written out as
                tiles), so there is no source to replace. Also if a raster is too large to write into the page or
                holds no value to draw, or if a column that has to hold numbers does not.
            TypeError: if the data is a raster and the layer draws features, or the other way round, or if a heat map,
                a cluster, bins or columns are given shapes other than points.
            FileNotFoundError: if a path names no file. Data that is refused leaves the layer as it was. So does a
                raster that cannot be placed, which is warned about, or raised when the map is `strict`.

        Examples:
            - The layer draws the new features under the same id:
                ```python
                >>> import geopandas as gpd
                >>> from shapely.geometry import Point
                >>> from digitalearth.web import WebMap
                >>> monday = gpd.GeoDataFrame(geometry=[Point(0, 0)], crs=4326)
                >>> tuesday = gpd.GeoDataFrame(geometry=[Point(1, 1), Point(2, 2)], crs=4326)
                >>> m = WebMap().points(monday, name="obs").set_data("obs", tuesday)
                >>> m.layer_ids, len(m.figure_spec.sources["obs"].open())
                (['obs'], 2)

                ```
            - A layer that draws from no data has none to replace:
                ```python
                >>> from digitalearth.web import WebMap
                >>> WebMap().graticule(name="grid").set_data("grid", "roads.geojson")
                Traceback (most recent call last):
                    ...
                ValueError: layer 'grid' draws from no data source, so there is nothing to replace...

                ```

        See Also:
            restyle: changes how the layer is drawn and keeps its data.
        """
        self._require_layer(layer_id)
        layer = self.get_layer(layer_id)
        if layer.source_id is None:
            raise ValueError(
                f"layer {layer_id!r} draws from no data source, so there is nothing to replace; set_data "
                f"applies to a data layer such as points / polygons / field"
            )
        from digitalearth.web.render.renderer import LayerSkippedError

        self._require_drawable(layer, data)
        self._data_revision += 1
        name = f"{self._objects_ns}:{layer.source_id}:{self._data_revision}"
        held, view = self._sources[layer.source_id], self._data_bounds
        try:
            self._draw_from(layer, DataRef.of(data, name=name))
        except BaseException as refusal:
            self._sources[layer.source_id], self._data_bounds = held, view
            forget_object(name)
            if not isinstance(refusal, LayerSkippedError):
                raise
            # Nothing of the data can be placed. The drawer has warned about it, as it does for a builder.
        return self

    def _draw_from(self, layer: LayerSpec, reference: DataRef) -> None:
        """Point a layer's source at other data, and draw it again.

        Both the old reference and the new one are the layer's own from then on, so a figure from before the call is
        known to draw this map's layer (see :meth:`_given_other_data`).

        Args:
            layer: The layer, which draws from a source.
            reference: The data to read.

        Raises:
            LayerSkippedError: when nothing of the data can be placed. What was drawn is still drawn.
            ValueError: when a raster is too large to write into the page.
        """
        source_id = str(layer.source_id)
        figure = self.figure_spec
        # A layer is drawn again when its source changed, and the same path is the same reference whatever its file
        # holds by now. So the figure it is compared with names something else.
        sources = {**figure.sources, source_id: DataRef("object:replaced")}
        self._sources[source_id] = reference
        self._replacing = layer.id
        try:
            self._change(
                self._figure_with(self._layer_tree),
                before=replace_fields(figure, sources=sources),
                must_draw=layer.id,
            )
        finally:
            self._replacing = None
        own = self._own_data.setdefault(layer.id, set())
        own.update((figure.sources[source_id], reference))

    def _require_drawable(self, layer: LayerSpec, data: Any) -> None:
        """Refuse new data of the wrong kind, shape or size for the layer, or without a column it reads.

        A drawer does not ask what its builder has settled, so data like this was drawn wrongly, or failed with an error
        that names neither the layer nor what is the matter.

        Args:
            layer: The layer's description.
            data: The new data, or a path or URL to it, which is opened here to be looked at.

        Raises:
            KeyError: when a table lacks a column the layer is drawn from, or one its recorded popup or tooltip shows.
            TypeError: when the data is a table and the layer draws a raster, or when a layer of a kind in
                `_POINT_KINDS` is given other shapes.
            ValueError: when a column that drives a size, a width, a colour ramp or a weight does not hold numbers, or
                one the viewer filters by holds nothing to choose from.
            FileNotFoundError: when a path names no file.
        """
        from digitalearth.web.builders.bigdata import BigDataMixin
        from digitalearth.web.render.paint import require_numbers

        call = "WebMap.set_data()"
        # A reference is opened. Any other object is used as it is: registered here, nothing would let go of it.
        named = isinstance(data, (str, os.PathLike, DataRef))
        held = DataRef.of(data).open() if named else data
        labels = getattr(held, "columns", None)
        columns = None
        # A raster has `columns` too: how many there are.
        if labels is not None and not isinstance(labels, int):
            columns = [str(label) for label in labels]
        if layer.kind in _RASTER_KINDS:
            if columns is not None:
                raise TypeError(
                    f"{call}: layer {layer.id!r} draws a raster; got {type(held).__name__}"
                )
        elif columns is not None:
            self._require_read_columns(layer, columns)
            if layer.kind in _POINT_KINDS and hasattr(held, "geometry"):
                BigDataMixin._require_points(held, "WebMap.set_data")
            require_numbers(layer, held, caller=call)
            props = layer.symbology.props
            for chosen in (*drawn_filters(props), *drawn_charts(props)):
                try:
                    chosen.control(held[chosen.column])
                except ValueError as refusal:
                    raise ValueError(
                        f"{call}: layer {layer.id!r} has {chosen.named}, and in the new data {refusal}"
                    ) from None

    def _require_read_columns(self, layer: LayerSpec, columns: list[str]) -> None:
        """Refuse a table without a column the layer is drawn from, or one its recorded popup or tooltip shows.

        The first are those `columns_read` names. A MapLibre popup or tooltip is recorded only when it formats a value.
        A column that the data drawn now lacks too is not asked for: a caller's own expression may get a property that
        is only sometimes there.

        Args:
            layer: The layer's description.
            columns: The table's columns.

        Raises:
            KeyError: when a column is missing, naming the layer and the column.
        """
        from digitalearth.web.decoration.decoration import column_names
        from digitalearth.web.decoration.details import recorded_details
        from digitalearth.web.render.paint import columns_read

        shown = [n for d in recorded_details(layer).values() for n in d.names]
        missing = [n for n in (*columns_read(layer), *shown) if n not in columns]
        if missing and layer.id in self._renderer.drawn:
            before = column_names(self._renderer.drawn[layer.id].source_spec)
            missing = [name for name in missing if before is None or name in before]
        if missing:
            raise KeyError(
                f"WebMap.set_data(): layer {layer.id!r} reads the column {missing[0]!r}, and the new data has no such "
                f"column; it has {columns}"
            )

    def colorbar(
        self,
        layer_id: str | None = None,
        *,
        label: str | None = None,
        visible: bool = True,
    ) -> Self:
        """Show the continuous colour key of a layer.

        The contract's name for a colour key (#299, #261). On this tier the key is drawn by :meth:`legend`,
        which records a :class:`~digitalearth.base.spec.encoding.Guide` on the layer's ``color`` encoding and
        derives the panel from it; a continuous ramp is that panel with the ramp's ends labelled, which is why
        this is a thin call onto it rather than a second mechanism. So a colorbar here is the same
        guide-on-an-encoding the other three tiers record — one mechanism, four backends (order 24).

        Args:
            layer_id: Which layer's key to show — the classification *that* layer was drawn with. `None`
                takes the topmost **visible** layer that published a colour scale (a classified
                ``choropleth``/``points``, or a raster band's ramp), and under ``visible=False`` the layer
                whose key is drawn, as :meth:`~digitalearth.web.legends.legend.LegendMixin.legend`
                resolves it.
            label: What to call the key — the variable and its units, usually. Recorded as the guide's
                ``title``.
            visible: `False` draws no key, so a caller passing a flag through does not have to branch.

        Returns:
            This map (chainable).

        Raises:
            KeyError: if `layer_id` names no layer on this map.
            ValueError: when the named layer carries no classification to describe, or — for `None` — when
                no layer on the map does, as :meth:`legend` raises.

        Examples:
            - A classified layer's key, titled:
                ```python
                >>> import geopandas as gpd
                >>> from shapely.geometry import Polygon
                >>> from digitalearth.web import WebMap
                >>> squares = gpd.GeoDataFrame(
                ...     {"pop": [1, 9]},
                ...     geometry=[
                ...         Polygon([(0, 0), (1, 0), (1, 1), (0, 1)]),
                ...         Polygon([(2, 0), (3, 0), (3, 1), (2, 1)]),
                ...     ],
                ...     crs=4326,
                ... )
                >>> m = WebMap().choropleth(squares, column="pop", name="area")
                >>> sorted(m.colorbar("area", label="People")._panels)
                ['legend']

                ```
            - `visible=False` asks for no key at all, and draws none:
                ```python
                >>> from digitalearth.web import WebMap
                >>> WebMap().colorbar(visible=False)._panels
                {}

                ```
        """
        # Through the shared body rather than through `legend()` itself, so this spelling is the one a
        # refusal names: "nothing to describe" is the one refusal both public names can reach, and it used
        # to send a `colorbar()` caller off to fix a `legend()` call they never wrote. Everything else is
        # unchanged — one mechanism, two names (order 24).
        return self._record_key(
            layer_id, title=label, labels=None, visible=visible, caller="colorbar()"
        )

    def _legend_of(self, layer_id: str) -> dict:
        """Return the classification one layer was drawn with.

        Args:
            layer_id: The layer whose classes are wanted.

        Returns:
            What the builder recorded for it. Reading `last_legend` instead described the most recently
            classified layer under the caller's chosen label — a wrong map that looks right (review H4).

        Raises:
            KeyError: when no layer on this map has that id.
            ValueError: when the layer carries no classification to describe.
        """
        self.get_layer(layer_id)  # refuses an id nobody drew, by name
        keyed = self._legends.get(layer_id)
        if keyed is None:
            raise ValueError(
                f"layer {layer_id!r} was not drawn with a classification, so it has no colour key to show; "
                f"the layers that were are {sorted(self._legends)}"
            )
        return keyed

    def remove_layer(self, layer_id: str) -> Self:
        """Drop a previously added layer from the map.

        Building a `WebMap` was one-way: a mistake meant starting over, which in a notebook — where these
        maps are built — is the normal workflow.

        Args:
            layer_id: An id from :attr:`layer_ids`.

        Returns:
            The same map instance, so builder calls chain.

        Note:
            **The colour key goes with the layer.** A key is asked for by hanging a
            :class:`~digitalearth.base.spec.encoding.Guide` on the layer's own `color` encoding
            (:meth:`~digitalearth.web.legends.legend.LegendMixin.legend`), so removing the layer removes the
            guide, and the panel — derived from the guides the live layers carry — is rebuilt without it. A
            surviving layer that carries its own guide then shows its own key. Nothing has to be rebuilt by
            hand, and no key describes a layer that is gone.

            The **data extent** follows the layers that are left: it is rebuilt from what each of them noted,
            so a map that frames on its data no longer opens on the place a removed layer was. A hidden layer
            still counts, and a layer that never noted an extent, such as a label, adds nothing. A frame asked
            for with :meth:`set_bounds` is the caller's own and stays.
            :attr:`last_legend` and :attr:`last_breaks` are "most recent" accessors — that is what they
            are for — but they no longer decide what is drawn: both are handed to the most recent
            *surviving* classification here, **together**, so neither describes a removed layer and the two
            cannot answer for different layers (review L7); the key is drawn from the guides regardless.

            The **id** is not one of those either: it goes back to the pool, so a name removed and asked for
            again is handed back unsuffixed. That is the lifetime all four tiers share —
            :func:`~digitalearth.base.spec.layer.free_layer_id` states it.

        Raises:
            KeyError: when no such layer was added, listing the ids that were — a silent no-op here would
                look exactly like a layer that refused to go away.

        Examples:
            - Remove one layer; the map is returned, so calls chain:
                ```python
                >>> from digitalearth.web import WebMap
                >>> m = WebMap().text(4.9, 52.4, "Amsterdam", name="amsterdam").text(2.35, 48.86, "Paris", name="paris")
                >>> m.remove_layer("amsterdam") is m, m.layer_ids, len(m.layers)
                (True, ['paris'], 1)

                ```
            - An id that was never added is refused, naming the ids that were:
                ```python
                >>> from digitalearth.web import WebMap
                >>> WebMap().text(4.9, 52.4, "Amsterdam", name="amsterdam").remove_layer("paris")
                Traceback (most recent call last):
                    ...
                KeyError: "no layer 'paris' on this map; added layers are ['amsterdam']"

                ```
            - The map frames the layers that are left:
                ```python
                >>> import geopandas as gpd
                >>> from shapely.geometry import Point
                >>> from digitalearth.web import WebMap
                >>> near = gpd.GeoDataFrame(geometry=[Point(0, 0), Point(1, 1)], crs=4326)
                >>> far = gpd.GeoDataFrame(geometry=[Point(100, 40), Point(101, 41)], crs=4326)
                >>> m = WebMap().points(near, name="near").points(far, name="far")
                >>> m.remove_layer("far").set_bounds().viewport.bounds.as_bbox()
                [0.0, 0.0, 1.0, 1.0]

                ```
        """
        from digitalearth.web.render.renderer import derived_ids

        self._require_layer(layer_id)
        # The id is free again the moment it addresses nothing — the lifetime
        # :func:`~digitalearth.base.spec.layer.free_layer_id` states, and the one the 3-D tier already had
        # by reading its ids off the live tree. This tier reserved a removed layer's id for the life of the
        # map, so `remove_layer("wells")` followed by a new `wells` drew `wells-2` with nothing called
        # `wells` on the map — and on this tier the id is the caption the layer switcher shows (review
        # R2-M9). The ids its drawer derived were reserved with it, so they go back with it too.
        freed = (layer_id, *derived_ids(self._layer_tree.get(layer_id).kind, layer_id))
        # Read above but given back below, because the removal can still be refused: `LayerTree.remove` turns
        # down a layer another one takes its elevation from. Freeing the ids first left the pool one id short
        # of a tree that still held the layer, so the next builder call under that name died inside
        # `LayerTree.add` — "already in the tree" — instead of being suffixed the way every other tier
        # suffixes it (review R2-M8). The other three tiers evaluate the tree change inside the `_change(...)`
        # argument, which is what keeps the question in one place there.
        self._layer_tree = self._layer_tree.remove(layer_id)
        # An id another layer holds is not this one's to give back: a line drawn without arrowheads never took theirs.
        self._issued_ids.difference_update(set(freed) - set(self._layer_tree.ids))
        # A caller's own object is matched by identity: a `maplibre` `Layer` is a model that refuses the marker
        # attribute the builders' closures carry, so there is nothing on it to compare by id.
        held = self._custom.pop(layer_id, None)
        # The reference goes out of *this* map's figure, and the object stays registered: a `FigureSpec`
        # captured before the removal still names it, and forgetting here made every such figure dangle
        # (review M6). `close()` is where a map lets its data go, which is the caller saying they are
        # finished with every figure it produced. A source another layer still reads stays: a figure may
        # file one source for two layers, or under a key that is no layer's id.
        self._sources = self._sources_of(self._layer_tree)
        self._forget_slider_frame(layer_id)

        def _is_layer(layer: Any) -> bool:
            """Whether a queued layer is the one being removed.

            Args:
                layer: The queued closure or object.

            Returns:
                `True` for the builder closure that carries this id, or for the caller's own held object.
            """
            if getattr(layer, "_digitalearth_layer_id", None) == layer_id:
                return True
            return held is not None and layer is held

        # The reference band is addressed by a count, so a layer removed from it gives its slot back. Otherwise the
        # next `add_reference` inserts one place too high — above data it belongs beneath.
        self._reference_count -= sum(
            1
            for layer in self._queued[
                self._underlay_count : self._underlay_count + self._reference_count
            ]
            if _is_layer(layer)
        )
        self._underlay_count -= sum(
            1 for layer in self._queued[: self._underlay_count] if _is_layer(layer)
        )
        # The overlay band is counted from the top, for the same reason: remove a label and the next data layer
        # would otherwise be queued one place too low, beneath a label that is no longer there.
        self._overlay_count -= sum(
            1
            for layer in self._queued[len(self._queued) - self._overlay_count :]
            if _is_layer(layer)
        )
        self._queued = [layer for layer in self._queued if not _is_layer(layer)]
        # The renderer keeps its own record of what it drew, and nothing else clears it: `_reconcile` only
        # removes ids that `diff` reports, and a layer removed here is in neither figure it compares. Left
        # alone, the MapLibre source and layer objects of every removed layer are held for the map's life.
        self._renderer.remove(layer_id)
        # The extent the map frames on is the union of the layers that are left. Kept as a running union that
        # only grew, it went on spanning a removed layer until the last layer went, so the map still opened
        # on a place it no longer drew.
        self._let_go_of({layer_id})
        # The guide went with the layer's description, so the key is rebuilt from what is left. This is the
        # one layer-management method that does not go through `_change` — the tree is written above, in a
        # sequence that also frees ids and unqueues closures — so it asks for the rebuild itself.
        from digitalearth.web.decoration.decoration import refresh_keys

        refresh_keys(self)
        return self

    def _forget_temporal_step(self, layer_id: str) -> None:
        """Drop ``layer_id`` from the time-slider config, and the config itself once a series is gone.

        Without this the slider keeps pointing at a layer that is no longer on the map, and the next
        ``render``/``save`` fails inside a helper the caller never invoked.

        Args:
            layer_id: The layer just removed.
        """
        config = self._temporal
        if not config or layer_id not in (config.get("layer_ids") or []):
            return
        index = list(config["layer_ids"]).index(layer_id)
        config["layer_ids"] = [i for i in config["layer_ids"] if i != layer_id]
        times = list(config.get("times") or [])
        if index < len(times):
            config["times"] = times[:index] + times[index + 1 :]
        if len(config["layer_ids"]) < 2:
            self._temporal = None  # one step is not a series

    def _layer_id(
        self, prefix: str, name: Any = None, *, kind: str | None = None
    ) -> str:
        """Return the id a new layer should take, preferring the caller's own name.

        py-maplibregl's ``LayerSwitcherControl`` has no label channel: its JS captions each row with
        ``textContent = layerId`` and reads that same string back to toggle the layer. The id *is* what a
        viewer reads, so a layer the caller named must carry that name as its id — otherwise the switch in
        a saved page lists ``raster-4`` and ``circle-6``.

        Args:
            prefix: The kind tag used when there is no name (``"circle"``, ``"raster"``, …).
            name: The caller's name for the layer, if any. Normalised by
                :func:`~digitalearth.base.spec.layer.layer_name`, so surrounding whitespace is dropped and a
                blank name means no name. This tier was the one that *kept* the padding — it drew
                ``name="roads "`` as a layer whose switcher row reads ``roads``, where the other three
                crashed on it — so a script moved between tiers got a different id either way (review R2-H4).
            kind: The layer's kind, when its drawer adds MapLibre layers under ids derived from this one
                (:data:`~digitalearth.web.render.renderer.DERIVED_SUFFIXES`). Those ids are reserved with it, and a
                candidate one of whose derived ids is taken is passed over like a taken id (review M5).

        Returns:
            The name (suffixed ``-2``, ``-3``, … if that name, or an id derived from it, is already on the
            map — through :func:`~digitalearth.base.spec.layer.free_layer_id`, the rule all four tiers
            share), or a generated ``"<prefix>-<n>"`` when unnamed.

        Raises:
            TypeError: if `name` is neither a string nor `None`.
        """
        asked = layer_name(name)
        if asked is None:
            return self._uid(prefix, kind=kind)
        # `_reserve` claims the id when it takes it, so "is this one taken?" is its negation — which is why
        # the shared rule asks a predicate rather than reading a set: this tier has derived ids to claim
        # with the one the caller named, and the other three do not.
        return free_layer_id(
            asked, lambda candidate: not self._reserve(candidate, kind)
        )

    def _uid(self, prefix: str, *, kind: str | None = None) -> str:
        """Return a per-map-unique id like ``"fill-3"`` for a MapLibre source/layer.

        One counter per prefix, not one per map (review R2-M10). A single map-wide counter numbered the
        *figure*, so ``points, text, points, text`` came back as ``circle-1, symbol-2, circle-3, symbol-4``
        — gaps that read as missing layers, and a different answer from the 3-D tier, which has always
        counted within the kind.

        Args:
            prefix: A short kind tag (``"fill"``, ``"circle"``, ``"raster"``, …).
            kind: The layer's kind, when its drawer derives further MapLibre ids from this one; they are
                reserved with it, as :meth:`_layer_id` does.

        Returns:
            ``f"{prefix}-{n}"`` with the lowest ``n`` this prefix has not issued, so two builders never
            collide on a MapLibre source/layer id.
        """
        number = self._id_counters.get(prefix, 0)
        while True:
            number += 1
            # A caller name can look exactly like a generated id, and two layers sharing a MapLibre id makes
            # addLayer drop the second one with only a console error.
            if self._reserve(f"{prefix}-{number}", kind):
                self._id_counters[prefix] = number
                return f"{prefix}-{number}"

    def _reserve(self, candidate: str, kind: str | None) -> bool:
        """Reserve an id and every id its drawer derives from it, when none of them is taken.

        Args:
            candidate: The id to reserve.
            kind: The layer's kind, which says which ids are derived from `candidate`; `None` for none.

        Returns:
            `True` when all of them were free and are now issued; `False`, reserving nothing, otherwise.

        Note:
            An id is taken when this map issued it **or a layer in the tree holds it**. A layer that a figure brought
            (:meth:`draw_figure`, :meth:`from_figure`) is in the tree under the id the figure gives it, and was never
            issued here. Asked of the issued ids alone, the next unnamed layer of that kind took the same id: its data
            was filed over the replayed layer's source, and then the tree refused the layer.

            The id itself is also taken when it is the key of a source the map holds. A layer's data is filed under
            its id, and a figure may file a source under a key that is no layer's id, so a new layer given that
            key as its id would replace the data another layer reads.

        Examples:
            - A free id is reserved once, and is taken from then on:
                ```python
                >>> from digitalearth.web import WebMap
                >>> m = WebMap()
                >>> m._reserve("wells", "points"), m._reserve("wells", "points")
                (True, False)

                ```
            - The ids a drawer derives from the id are reserved with it:
                ```python
                >>> from digitalearth.web import WebMap
                >>> m = WebMap()
                >>> m._reserve("grid", "graticule"), sorted(m._issued_ids)
                (True, ['grid', 'grid-label'])

                ```
            - An id a replayed layer holds is taken, though this map never issued it:
                ```python
                >>> from digitalearth.web import WebMap
                >>> figure = WebMap().text(4.9, 52.4, "Amsterdam", name="amsterdam").figure_spec
                >>> m = WebMap.from_figure(figure)
                >>> sorted(m._issued_ids), m._reserve("amsterdam", None)
                ([], False)

                ```
        """
        from digitalearth.web.render.renderer import derived_ids

        wanted = (candidate, *(derived_ids(kind, candidate) if kind else ()))
        if candidate in self._sources or any(
            layer_id in self._issued_ids or layer_id in self._layer_tree
            for layer_id in wanted
        ):
            return False
        self._issued_ids.update(wanted)
        return True

    def add_layer(
        self,
        layer: Any,
        *,
        name: str | None = None,
        band: str = "data",
        color_field: str | None = None,
    ) -> Self:
        """Register a layer **you built yourself** and return ``self`` (chainable).

        This is where a caller's own MapLibre layer or ``apply(widget)`` callable joins the map. It is recorded
        in the layer tree as a custom layer — kind ``custom:maplibre`` — so it can be addressed like any other:
        `layer_ids` lists it and :meth:`remove_layer` takes it off. What is kept in the figure is the
        *description* (id, kind, label, band, visibility) — and the visibility is read off the object the
        caller handed in, so a MapLibre layer built with ``layout={"visibility": "none"}`` is registered
        hidden and describes itself as it was built (review L10); the object itself is held by this map and is never
        written to a figure, because a MapLibre layer has no description to write. A figure loaded from a dict
        therefore names the layer but cannot rebuild it (see :mod:`digitalearth.base.custom`).

        The package's own builders do not come through here — they describe what they draw and queue it in the
        band their kind declares.

        Args:
            layer: A ``maplibre`` ``Layer``/spec, or a callable ``apply(widget)``.
            name: The id to address it by. Left out, a MapLibre layer's own ``id`` is used, and anything else
                gets a generated one; a name already on the map is suffixed, as every builder's ``name=`` is.
            band: Where it is drawn — ``"underlay"``, ``"reference"``, ``"data"`` (the default) or
                ``"overlay"``. A caller's object can draw anything, so only the caller can say whether it is
                ground cover or a label.
            color_field: The name of the value the layer's colour encodes. A hand-built MapLibre layer
                publishes no classification of its own, so without this the layer has no colour key and
                :meth:`colorbar`/:meth:`legend` refuse it — the one case the builders cover and the escape
                hatch did not (#349). Naming it publishes ``Encoding.by_field("color", color_field)`` for the
                layer. ``None`` (default) leaves the layer keyless, as before.

        Returns:
            This map, so builder calls chain: ``m.field(dem).basemap()``.

        Raises:
            ValueError: if `band` is not one of the four bands; if the object carries an id another layer
                on this map already uses, since MapLibre drops the second layer with that id; if `name=`
                names something other than the id the object carries, which the page would never add; or
                if this exact object is already on the map, which is one layer, not two.

        Examples:
            - A layer you built is addressable, and can be taken off again (any object stands in for a layer
              here — the queue does not inspect it):
                ```python
                >>> from digitalearth.web import WebMap
                >>> m = WebMap().add_layer("wells-layer", name="wells")
                >>> m.layer_ids
                ['wells']
                >>> m.remove_layer("wells").layer_ids
                []

                ```
            - Registration keeps the drawing order, and returns the map for chaining:
                ```python
                >>> from digitalearth.web import WebMap
                >>> m = WebMap()
                >>> m.add_layer("raster-layer").add_layer("vector-layer") is m
                True
                >>> m.layers
                ['raster-layer', 'vector-layer']

                ```
        """
        if band not in KIND_BANDS:
            raise ValueError(
                f"add_layer band must be one of {list(KIND_BANDS)}; got {band!r}"
            )
        # By identity, and only where identity means anything: CPython interns equal strings and small
        # integers, so two independent stand-ins compared as one object and the second was refused as a
        # duplicate (review M7). A caller's real layer object is not one of these.
        already = (
            None
            if isinstance(layer, (str, bytes, int, float, bool, tuple, frozenset))
            else next(
                (
                    held
                    for held, obj in self._custom.items()
                    # An object whose layer a figure took away is still held, for a figure that names it.
                    if obj is layer and held in self._layer_tree
                ),
                None,
            )
        )
        if already is not None:
            # One object is one layer on the page. Registering it twice gave two tree entries the queue
            # could not tell apart — removing either removed both — and, since the allocated id is written
            # onto the object, the first entry named an id the object no longer carried (review M13).
            raise ValueError(
                f"this layer is already on the map as {already!r}; add a second one to draw it twice, or "
                f"remove_layer({already!r}) first"
            )
        # An object that carries an id is drawn under *that* id: it is what `addLayer` sends, so it is what
        # `layer_ids`, `get_layer`, `layer_control` and `popup(layer=...)` have to name (review H5). The
        # allocator's suffixing would break that, and rewriting the object's id instead reached across to
        # every other map already holding it (review H6) — so a collision is refused, by name, rather than
        # papered over. An object with no id of its own is numbered as before.
        own = getattr(layer, "id", None)
        if own is None:
            layer_id = self._layer_id("custom", name)
        else:
            layer_id = str(own)
            if name is not None and str(name) != layer_id:
                raise ValueError(
                    f"add_layer draws this layer under the id it carries, {layer_id!r}, so name={name!r} "
                    f"would name something the page never adds; drop name=, or build the layer with that id"
                )
            # The ids the drawn layers' own extra layers carry count too — a graticule's labels, a
            # cluster's counts — since the widget adds those beside the layer under their own ids (M5).
            in_use = [
                *self.layer_ids,
                *(
                    extra.id
                    for built in self._renderer.drawn.values()
                    for extra in built.extra_layers
                ),
            ]
            if layer_id in in_use:
                raise ValueError(
                    f"layer id {layer_id!r} is already on this map; MapLibre drops the second layer with "
                    f"that id, so build this one with a free id (the ids in use are {in_use})"
                )
            # Reserved like an allocated id, so a later `name=` — or an id a later drawer derives — steps
            # around it rather than drawing a second layer under it.
            self._issued_ids.add(layer_id)
        # A custom layer publishes no colour encoding of its own, so `color_field` is the caller's one way to
        # say what it varies by — recorded as the colour encoding a key hangs on, exactly as a builder's is
        # (#349).
        symbology = None
        if color_field is not None:
            symbology = Symbology(
                props={"via": "custom"},
                encodings={"color": Encoding.by_field("color", color_field)},
            )
        # Held before the description is recorded: `draw_custom` reads the object from here, so it has
        # to be in place by the time `_index_layer` draws.
        self._custom[layer_id] = layer
        self._index_layer(
            layer_id,
            name,
            kind=custom_kind("maplibre"),
            band=band,
            visible=_layer_is_visible(layer),
            symbology=symbology,
        )
        return self

    def _queue(self, layer: Any) -> Self:
        """Queue a drawn layer among the data, without recording it, and return ``self``.

        What the package's own builders use: they have already described the layer with :meth:`_index_layer`,
        so queueing it again through :meth:`add_layer` would record it twice — once as what it draws and once
        as a caller's own object.

        A layer is queued on top of the data, but beneath the overlay band: text added before a raster is still
        drawn over it, which is what the tree says and what a reader expects of a place name.

        Args:
            layer: A queue entry standing for a drawn description, a callable ``apply(widget)``, or a
                ``maplibre`` ``Layer``/spec.

        Returns:
            This map (chainable).
        """
        self._queued.insert(len(self._queued) - self._overlay_count, layer)
        return self

    def _queue_in_band(self, layer: Any, band: str) -> Self:
        """Queue a drawn layer in one band, and return ``self``.

        Args:
            layer: A queue entry standing for a drawn description, a callable ``apply(widget)``, or a
                ``maplibre`` ``Layer``/spec.
            band: One of :data:`~digitalearth.base.registry.KIND_BANDS`.

        Returns:
            This map (chainable).
        """
        if band == "overlay":
            return self.add_overlay(layer)
        if band == "reference":
            return self.add_reference(layer)
        if band == "underlay":
            return self.add_underlay(layer)
        return self._queue(layer)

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
            this method no longer changes what *that* method reprojects; the tier's other callers still consult
            it. Nothing in-tree overrides it.
        """
        return needs_reproject(data, self.crs)

    @staticmethod
    def _opened(data: Any) -> Any:
        """Open what a builder was handed, when it names data rather than being the data.

        A path or a URL is the only input a figure can be written down with: a pyramids object does not
        know where it came from, so the only honest reference to one is ``object:``, which resolves in the
        process that made it and nowhere else. The static and interactive tiers take a path because their
        builders never touch the argument — it goes straight into ``DataRef.of`` and the renderer opens it
        at draw time. This tier's builders read the data *before* they record it (to warp it, to resolve a
        colormap from its variable, to frame the map on its extent), so the reference is opened here, at
        the three display choke points, and the builder still records the caller's own path (review H1).

        Args:
            data: Whatever the caller passed — a path, a URL, a :class:`~digitalearth.base.spec.DataRef`,
                or the data itself.

        Returns:
            The opened data for a reference; `data` itself for anything else, which is what a drawer
            re-entering a choke point with an already-opened source hands over.

        Raises:
            FileNotFoundError: when the path names nothing, which is the resolver's message naming it.
            KeyError: when no resolver is registered for the URL's scheme.
        """
        if isinstance(data, (str, os.PathLike, DataRef)):
            return DataRef.of(data).open()
        return data

    def _to_display_source(self, data: Any, *, band: int = DEFAULT_BAND) -> Source:
        """Reproject ``data`` to the display CRS through pyramids and wrap it as a :class:`Source`.

        The single display-CRS choke point every raster/vector builder calls (settling the tier's
        projection decision, option A: **pre-reproject in pyramids** — no cartopy anywhere). Inputs already
        in the display CRS pass through untouched; everything else goes through ``data.to_crs(self.crs)``
        (pyramids' warp for rasters, ``FeatureCollection`` reprojection for vectors). MapLibre renders only
        EPSG:3857 / 4326, so ``crs`` should be one of those.

        Args:
            data: A pyramids ``Dataset`` / ``FeatureCollection`` (anything ``get_source`` accepts), or a
                path / URL / :class:`~digitalearth.base.spec.DataRef` naming one, which :meth:`_opened`
                reads first. Bare numpy arrays / :class:`Source` objects pass straight through to
                extraction.
            band: 1-based band to extract for raster inputs.

        Returns:
            Source: the display-CRS view (``z``/``x``/``y``/``crs``/``metadata``).

        Raises:
            FileNotFoundError: when ``data`` is a path that names nothing.
            KeyError: when no resolver is registered for ``data``'s URL scheme.
        """
        return to_display_source(self._opened(data), self.crs, band=band)

    def _to_display_raster(self, dataset: Any) -> Any:
        """Return ``dataset`` in the display CRS, reprojected through pyramids when it is not already.

        ``_to_display_source`` gives one band; a composite needs the dataset itself so ``get_stack`` can
        read three from it.

        Args:
            dataset: A pyramids ``Dataset``, or a path / URL naming one (see :meth:`_opened`).

        Returns:
            The dataset in the display CRS.

        Raises:
            FileNotFoundError: when ``dataset`` is a path that names nothing.
            KeyError: when no resolver is registered for ``dataset``'s URL scheme.
            OffLimbError: when the dataset cannot be warped into the display CRS.
        """
        dataset = self._opened(dataset)
        if supports(dataset, "to_crs") and self._needs_reproject(dataset):
            # Through the tier's own helper, so a dataset that cannot be warped into the display CRS
            # raises the OffLimbError every other builder raises rather than GDAL's raw RuntimeError.
            return reproject(dataset, self.crs)
        return dataset

    @staticmethod
    def _reject_raster(data: Any, method: str) -> None:
        """Raise ``TypeError`` when ``data`` is a pyramids raster, leaving anything else alone.

        For the builders that legitimately accept something other than a vector layer — ``point_cloud``
        takes a raw sequence of ``xyz`` triples — where :meth:`_require_vector` would be too strict. A
        raster is recognised by reporting ``columns`` as an ``int`` (the grid width in cells); a table
        reports an ``Index`` of names and a bare sequence has no ``columns`` at all.

        Args:
            data: The caller's input.
            method: The calling builder name (quoted in the error).

        Raises:
            TypeError: when ``data`` is a pyramids raster.
        """
        reject_raster(data, method, single="field", stack="timeslider")

    @staticmethod
    def _require_vector(features: Any, method: str) -> None:
        """Raise ``TypeError`` unless ``features`` is a vector layer.

        The tier's single input guard, called from :meth:`_display_gdf` so every vector builder rejects a
        raster the same way. Without it a pyramids raster reaches whichever expression the builder happens
        to run first and fails obscurely there — a ``Dataset`` reports ``columns`` as an ``int`` (the grid
        width in cells), so an attribute-membership test raises ``TypeError: argument of type 'int' is not
        iterable``, while other builders raise ``has no len()``, an ``AttributeError``, or nothing at all.

        Args:
            features: The caller's input, expected to be a pyramids ``FeatureCollection`` / GeoDataFrame.
            method: The calling builder name (quoted in the error).

        Raises:
            TypeError: when ``features`` exposes no ``geometry``. A table that has columns but no *active*
                geometry (``set_geometry`` never called) gets its own message naming ``set_geometry``,
                rather than being misreported as a raster.

        Examples:
            - A vector-like input passes the guard silently (the check returns nothing):
                ```python
                >>> from digitalearth.web import WebMap
                >>> layer = type("Layer", (), {"geometry": ()})()
                >>> print(WebMap._require_vector(layer, "points"))
                None

                ```
            - A raster is turned away, and the message names the type that arrived:
                ```python
                >>> from digitalearth.web import WebMap
                >>> try:
                ...     WebMap._require_vector(42, "points")
                ... except TypeError as err:
                ...     print(str(err).split("(")[0])
                points

                ```
            - The message routes the caller to the raster builders in this same tier:
                ```python
                >>> from digitalearth.web import WebMap
                >>> try:
                ...     WebMap._require_vector(42, "points")
                ... except TypeError as err:
                ...     print("field" in str(err), "DatasetCollection" in str(err))
                True True

                ```

        See Also:
            digitalearth.web.builders.bigdata.BigDataMixin._require_points: the narrower geometry-kind guard that
                runs after this one for the heatmap/cluster builders.
        """
        require_vector(features, method, single="field", stack="timeslider")

    @staticmethod
    def _json_safe(gdf: Any) -> Any:
        """Return ``gdf`` with date-like columns encoded as ISO-8601 text.

        MapLibre ingests a GeoDataFrame by serialising it to GeoJSON with ``json.dumps``, and GeoJSON has
        no date type — so a ``Timestamp`` column raises ``TypeError: Object of type Timestamp is not JSON
        serializable`` and takes the whole map with it. A timestamp is the norm for the data this tier
        renders (alerts, detections, observations), and ``timeslider`` is hit hardest since the ``kdim`` it
        scrubs is usually the column that breaks the serialisation — so the coercion happens here rather
        than being left to the caller.

        ISO-8601 is the encoding because it is what GeoJSON consumers expect, it still sorts
        lexicographically — which is what keeps :meth:`~digitalearth.web.temporal.temporal.TemporalMixin.timeslider`
        ordering its steps correctly — and MapLibre expressions can compare the strings directly. Missing
        values become ``None`` (GeoJSON ``null``) rather than the string ``"NaT"``, which would otherwise
        surface in a popup as though it were a real value.

        Everything GeoJSON cannot represent is covered, because each of these reaches ``json.dumps`` and
        fails there:

        - ``datetime64``, tz-naive or tz-aware;
        - ``timedelta64``, as an ISO-8601 duration (``P1DT0H0M0S``);
        - ``period``, as its own string form (``2026-01``);
        - ``category``, whose real dtype is unwrapped from ``.categories`` first — a repeated timestamp
          column is routinely stored this way and matches none of the checks above;
        - an ``object`` column holding any of those, plus ``datetime.time``, ``numpy.datetime64`` and
          ``numpy.timedelta64``, none of which the dtype checks can see. An object column is encoded when
          **any** of its values is date-like, not just its first — the two orderings of
          ``["n/a", date(...)]`` are equally unserialisable.

        A mixed column keeps its non-date values as they are, so one GeoJSON property can hold both text
        and an ISO string. That is deliberate: stringifying the rest would destroy the types of numbers
        that serialise perfectly well, and a column mixing dates with other values is already outside what
        a MapLibre expression can compare meaningfully.

        Two caveats on ordering, both mattering only when ``timeslider`` steps through the column:

        - ISO *timestamps* sort chronologically only while the UTC offset is constant. A tz-aware column
          spanning a DST change encodes offsets that differ, and lexicographic order then diverges from
          chronological order — convert such a column to UTC first.
        - ISO *durations* do not sort lexicographically at all: ``P10DT0H0M0S`` precedes ``P1DT0H0M0S``
          as text. A ``timedelta64`` column is fine as a rendered attribute, but is not a usable
          ``kdim``.

        Colouring by an encoded column needs ``scheme="categorical"``: the graduated schemes parse the
        property as a float and cannot read ISO text. (Colouring by a date column never worked — before
        this encoding it failed later, in ``json.dumps``.)

        Args:
            gdf: The display-CRS GeoDataFrame about to be handed to ``add_source``.

        Returns:
            The same object when it holds no date-like column, else a copy with those columns converted.
            The input is never mutated — it is the caller's frame.

        Examples:
            - A datetime column becomes ISO-8601 text, which ``json`` can serialise:
                ```python
                >>> import geopandas as gpd, pandas as pd
                >>> from shapely.geometry import Point
                >>> from digitalearth.web import WebMap
                >>> gdf = gpd.GeoDataFrame(
                ...     {"when": pd.to_datetime(["2026-01-01 06:00", "2026-02-01 18:30"])},
                ...     geometry=[Point(0, 0), Point(1, 1)], crs=4326,
                ... )
                >>> list(WebMap._json_safe(gdf)["when"])
                ['2026-01-01T06:00:00', '2026-02-01T18:30:00']

                ```
            - A missing timestamp becomes ``None``, so it reaches the map as JSON ``null`` rather than
              the text ``"NaT"``:
                ```python
                >>> import json
                >>> import geopandas as gpd, pandas as pd
                >>> from shapely.geometry import Point
                >>> from digitalearth.web import WebMap
                >>> gdf = gpd.GeoDataFrame(
                ...     {"when": pd.to_datetime(["2026-01-01", "2026-02-01"])},
                ...     geometry=[Point(0, 0), Point(1, 1)], crs=4326,
                ... )
                >>> gdf.loc[1, "when"] = pd.NaT
                >>> json.dumps(WebMap._json_safe(gdf).drop(columns="geometry").to_dict(orient="records"))
                '[{"when": "2026-01-01T00:00:00"}, {"when": null}]'

                ```
            - A frame with nothing date-like is handed back untouched, with no copy taken:
                ```python
                >>> import geopandas as gpd
                >>> from shapely.geometry import Point
                >>> from digitalearth.web import WebMap
                >>> gdf = gpd.GeoDataFrame(
                ...     {"n": [1, 2]}, geometry=[Point(0, 0), Point(1, 1)], crs=4326
                ... )
                >>> WebMap._json_safe(gdf) is gdf
                True

                ```

        See Also:
            digitalearth.web.core.base.WebMapBase._display_gdf: the choke point that applies this to every
                vector builder's input.
        """
        import pandas as pd

        columns = getattr(gdf, "columns", None)
        if (
            columns is None
        ):  # a GeoSeries satisfies the vector guard but has no columns to encode
            return gdf
        geometry_name = getattr(getattr(gdf, "geometry", None), "name", None)
        changed = {}
        for name in columns:
            if name == geometry_name:
                continue
            series = gdf[name]
            if not isinstance(series, pd.Series):
                # A duplicate column label selects a DataFrame; leave it for geopandas to complain about
                # rather than failing here on an attribute the caller never sees.
                continue
            encoded = _date_encoded(series)
            if encoded is not None:
                changed[name] = encoded
        if not changed:
            return gdf
        out = gdf.copy()
        for name, series in changed.items():
            out[name] = series
        return out

    def _display_gdf(self, features: Any, *, method: str, crs: Any = None) -> Any:
        """Reproject a vector input to the display CRS (lon/lat) and return a GeoDataFrame.

        The single vector choke point the point/line/polygon builders call, and so the place the tier
        rejects non-vector input (:meth:`_require_vector`) before any reprojection is paid for, and the
        place date-like columns are made JSON-safe (:meth:`_json_safe`) before the frame reaches
        ``add_source``. A pyramids ``FeatureCollection`` *is* a ``geopandas`` GeoDataFrame (the form
        ``maplibre.Map.add_source`` accepts
        for vector data), so it is reprojected through pyramids when needed and returned as-is; a bare
        GeoDataFrame in another CRS is reprojected the same way. No shapely/geopandas-as-engine import —
        pyramids owns the reprojection and the GeoDataFrame type. Both reprojections go through
        :meth:`_placed`, so a warp that can place none of the geometry reaches the tier's off-limb policy
        instead of quietly producing a frame of ``inf`` coordinates.

        Args:
            features: A pyramids ``FeatureCollection`` or a GeoDataFrame, or a path / URL naming one,
                which :meth:`_opened` reads first — the only input the layer can then be written down
                with (review H1).
            method: The calling builder's name, quoted in the guard's error message. Required, so a
                new builder cannot silently inherit a generic label.
            crs: The CRS to interpret ``features`` as when the frame carries none of its own — stamped
                onto it (a reinterpretation, not a warp) so the reprojection below places it, rather than
                taking an unlabelled frame as already lon/lat. ``None`` (the default) leaves a
                self-describing frame alone, and never overrides a CRS the frame already carries.

        Returns:
            A GeoDataFrame in the display CRS (EPSG:4326 by default), with date-like columns ISO-encoded,
            ready for ``add_source``.

        Raises:
            TypeError: when ``features`` is not a vector layer.
            OffLimbError: when the warp places none of the geometry and the map is ``strict``.
            FileNotFoundError: when ``features`` is a path that names nothing, and KeyError when no
                resolver is registered for its URL scheme — both from :meth:`_opened`, which runs first.

        See Also:
            digitalearth.web.core.base.WebMapBase._require_vector: the input guard applied first.
            digitalearth.web.core.base.WebMapBase._placed: the reprojection, and the off-limb report.
            digitalearth.web.core.base.WebMapBase._json_safe: the date encoding applied to the result.
        """
        features = self._opened(features)
        self._require_vector(features, method)
        if hasattr(features, "epsg") and hasattr(
            features, "to_crs"
        ):  # pyramids FeatureCollection (a GeoDataFrame)
            # Honour `crs=` here too: a FeatureCollection can carry no CRS (`epsg is None`), and without the
            # stamp `_needs_reproject` would warp it unlabelled — the mis-placement `crs=` exists to prevent.
            if crs is not None and getattr(features, "crs", None) is None:
                features = features.set_crs(crs)
            if self._needs_reproject(features):
                features = self._placed(features, method=method)
            return self._noted(self._json_safe(features))
        own_crs = getattr(features, "crs", None)
        # A caller can declare the CRS of a frame that carries none (`crs=`): stamp it (a reinterpretation,
        # not a warp) so the reprojection below places it, rather than taking an unlabelled frame as already
        # lon/lat. A frame that already carries a CRS is self-describing, so `crs=` does not override it.
        if own_crs is None and crs is not None:
            features = features.set_crs(crs)
            own_crs = crs
        # A bare GeoDataFrame in another CRS. Compared by meaning, not by EPSG code: a projection with no
        # authority code has none, and was drawn as if its metres were degrees.
        if own_crs is not None and not same_crs(own_crs, self.crs):
            return self._noted(self._json_safe(self._placed(features, method=method)))
        return self._noted(self._json_safe(features))

    def _placed(self, features: Any, *, method: str) -> Any:
        """Warp ``features`` to the display CRS, reporting a warp that placed none of the geometry.

        The vector half of the tier's off-limb policy. A vector warp does not raise when it can place
        nothing — it hands back ``inf`` coordinates and says nothing — so the reprojection goes through
        the shared :func:`~digitalearth.base.crs.reproject`, which reads the result and reports it, rather
        than through ``to_crs`` directly. Calling ``to_crs`` here is what kept this tier (and the static
        one) outside a contract the module docstring of ``base/crs.py`` says covers every backend.

        Args:
            features: A pyramids ``FeatureCollection`` or a GeoDataFrame, in any CRS.
            method: The calling builder's name, quoted in the warning.

        Returns:
            The display-CRS frame. When the warp placed nothing and the map is not ``strict`` the warning
            is logged and the frame is handed back as the warp produced it — the layer draws nothing
            either way, and the builders read values off the frame the geometry came with.

        Raises:
            OffLimbError: when the warp placed none of the geometry and the map is ``strict``.
        """
        try:
            return reproject(features, self.crs)
        except OffLimbError as error:
            self._skipped(method, str(error), error)  # raises under strict
            return features.to_crs(self.crs)

    def add_reference(self, layer: Any) -> Self:
        """Register ``layer`` above the basemaps but below the data, and return ``self``.

        A graticule or a coastline is reference geography: drawn over the ground so it is visible, under
        the data so it does not obscure it. Neither end of the list expresses that — ``add_underlay``
        puts it beneath the opaque basemap tiles, where it cannot be seen at all.

        Args:
            layer: A queue entry standing for a drawn description, a callable ``apply(widget)``, or a
                ``maplibre`` ``Layer``/spec.

        Returns:
            This map (chainable).
        """
        self._queued.insert(self._underlay_count + self._reference_count, layer)
        self._reference_count += 1
        return self

    def add_overlay(self, layer: Any) -> Self:
        """Register ``layer`` **above the data** (drawn last) and return ``self``.

        Text and labels call this: a place name is drawn over the field it names, and stays over it when a
        raster is added afterwards. The mirror of :meth:`add_underlay`, and the reason :meth:`add_layer` inserts
        beneath this band rather than appending.

        Args:
            layer: A queue entry standing for a drawn description, a callable ``apply(widget)``, or a
                ``maplibre`` ``Layer``/spec.

        Returns:
            This map (chainable).

        Examples:
            - What joins the overlay band stays above what is added afterwards (any object stands in for a
              layer here — the queue does not inspect it):
                ```python
                >>> from digitalearth.web import WebMap
                >>> WebMap().add_overlay("label").add_layer("raster-layer").layers
                ['raster-layer', 'label']

                ```
            - Two overlays keep the order they arrived in:
                ```python
                >>> from digitalearth.web import WebMap
                >>> WebMap().add_overlay("towns").add_overlay("cities").layers
                ['towns', 'cities']

                ```
        """
        self._queued.append(layer)
        self._overlay_count += 1
        return self

    def add_underlay(self, layer: Any) -> Self:
        """Register ``layer`` at the **bottom** of the stack (drawn first) and return ``self``.

        Basemaps/tiles call this so they sit beneath the data layers regardless of when they are added —
        the mirror of :meth:`add_layer`, which appends on top.

        Within the band it appends, like every other band: a second basemap is drawn **over** the first, as
        `LayerTree.add` files it. It inserted at the very front instead, so two basemaps were described one
        way round and drawn the other — invisible while a basemap recorded no description, and a plain
        disagreement between `layer_ids` and the page once one did.

        Args:
            layer: A queue entry standing for a drawn description, a callable ``apply(widget)``, or a
                ``maplibre`` ``Layer``/spec.

        Returns:
            This map (chainable).
        """
        self._queued.insert(self._underlay_count, layer)
        self._underlay_count += 1
        return self

    @staticmethod
    def _style_for(source: Any) -> dict[str, Any]:
        """Return the autostyle parameters for ``source`` (``cmap``, and sometimes ``levels``/``units``).

        The tier's single entry into :func:`digitalearth.base.autostyle.auto_style` — the same
        variable→style lookup the static and interactive tiers use, ECMWF-Magics match included — so one
        variable is drawn the same way whichever tier renders it. The three readers below take one key
        each; going through here means they all see one lookup's answer.

        Args:
            source: The display-CRS :class:`Source` whose variable drives the lookup.

        Returns:
            The style dict; always carries ``cmap``, and carries ``levels``/``units`` for a recognised
            operational field.
        """
        from digitalearth.base.autostyle import auto_style

        return auto_style(source)

    def _auto_cmap(self, source: Any, cmap: str | None) -> str:
        """Resolve a colormap name: the caller's ``cmap`` if given, else the autostyle default.

        Mirrors the interactive tier's ``_auto_cmap`` so a variable looks the same across tiers (the same
        ``digitalearth.base.autostyle`` variable→style lookup, incl. the ECMWF-Magics match); falls back to
        ``"viridis"`` for an unrecognised field — which is also what the autostyle library's ``default``
        group carries, so the `DEFAULT_CMAP` fallback in :func:`~digitalearth.base.display.auto_cmap` only
        covers a lookup that answered with no colormap at all.

        Goes through :meth:`_style_for`, which its docstring names as the tier's single entry into the
        style table — so this, :meth:`_auto_levels` and :meth:`_auto_units` see one lookup's answer.

        Args:
            source: The display-CRS :class:`Source` whose variable drives the lookup.
            cmap: The caller-supplied colormap, or ``None`` to auto-resolve.

        Returns:
            The colormap the layer should record. A name for every resolved case; the caller's own
            argument back when they gave one, which since ``field(cmap=)`` was widened may be a
            ``matplotlib.colors.Colormap`` rather than a name — it colours this render (the raster path
            reads it through :func:`~digitalearth.base.symbology.as_colormap`) but resolves nowhere else,
            so a figure carrying it is read elsewhere with no colormap it can look up.
        """
        return auto_cmap(source, cmap, lookup=self._style_for)

    def _auto_levels(self, source: Any, levels: Any | None) -> Any | None:
        """Resolve contour levels: the caller's ``levels`` if given, else the autostyle ones.

        A recognised operational field (mean sea-level pressure, 2-m temperature, …) carries the contour
        levels its community draws it with, and until now the tier read only ``cmap`` from the same
        lookup and made the caller supply them again.

        Args:
            source: The display-CRS :class:`Source` whose variable drives the lookup.
            levels: The caller-supplied levels, or ``None`` to auto-resolve.

        Returns:
            The levels to contour at, or ``None`` when the caller gave none and the variable is not one
            the library knows — a guessed set of levels would be worse than asking for them.
        """
        if levels is not None:
            return levels
        resolved = self._style_for(source).get("levels")
        return list(resolved) if resolved else None

    def _auto_units(self, source: Any, units: str | None) -> str | None:
        """Resolve the units a key labels values with: the caller's if given, else the autostyle hint.

        The same three-way contract as :meth:`_auto_cmap` and :meth:`_auto_levels`, and like theirs the
        caller's half is a real public argument — ``field(units=)`` and ``contours(units=)``. The
        library's hint is canonical rather than measured (it says ``"hPa"`` for mean sea-level pressure),
        so a band that is genuinely in something else needs a way to say so that does not also throw away
        the column name ``legend()`` derives; that is what the argument is for (review L3).

        Args:
            source: The display-CRS :class:`Source` whose variable drives the lookup.
            units: The caller-supplied units, or ``None`` to auto-resolve.

        Returns:
            The units string, or ``None`` when neither the caller nor the library names one — the label
            is then built exactly as it was before, never with a guessed unit.
        """
        if units is not None:
            return units
        resolved = self._style_for(source).get("units")
        return str(resolved) if resolved else None

    @staticmethod
    def _legend_dict(legend: LegendSpec, column: str, values: Any = None) -> dict:
        """Return the ``last_legend`` shape this tier has always stored, derived from a `LegendSpec`.

        The dict is unchanged — it is public-ish, asserted by tests, and read by the legend control — but it
        is *derived* from the spec rather than assembled a fourth time (DE-19).

        Lives here, beside :attr:`last_legend` itself, rather than on the vector mixin that first needed it:
        the raster builder files the same dict for a band's ramp, and a builder reaching across into another
        backend mixin for the shape of this tier's own state is how one shape becomes two.

        Args:
            legend: The spec the colours and labels come from.
            column: The column — or, for a raster, the band — the layer was coloured by.
            values: Override for the ``values`` list, where the stored shape carries the class *edges*
                rather than one value per entry.

        Returns:
            The legend dict, with ``kind``/``column``/``values``/``colors`` exactly as before.
        """
        payload = legend.to_dict()
        return {
            "kind": payload["kind"],
            "column": column,
            "values": payload["values"] if values is None else values,
            "colors": payload["colors"],
        }

    @staticmethod
    def _cmap_hex(cmap: str, n: int) -> list[str]:
        """Sample ``cmap`` at ``n`` evenly spaced stops and return hex colour strings.

        Delegates to :func:`~digitalearth.base.symbology.sample_cmap`, the one sampler every tier uses, so a
        graduated web layer and the same layer on another backend cannot land on different colours. Kept as a
        method because the vector builders call it through ``self``.

        Args:
            cmap: A matplotlib colormap name.
            n: Number of colours to sample (>= 1).

        Returns:
            A list of ``n`` ``#rrggbb`` hex strings spanning the colormap.
        """
        return sample_cmap(cmap, n)

    def _map_options(self) -> dict:
        """Build the ``MapOptions`` kwargs from the display config (drops an unset ``center``).

        Returns:
            The ``zoom`` and the resolved ``style``, plus ``center`` only when one was given — MapLibre
            frames an unset centre itself, and passing ``None`` would pin it to null island instead. A map with a
            sky, or that tilts further than MapLibre lets one by itself, says how far it may; a flat map does not,
            because a viewer who tilts it that far loads many more tiles.
        """
        options: dict = {"zoom": self.zoom, "style": _resolve_style(self.style)}
        if self.center is not None:
            options["center"] = self.center
        if self.pitch is not None:
            options["pitch"] = float(self.pitch)
        if self.bearing is not None:
            options["bearing"] = float(self.bearing)
        keyframes = (self._camera_tour or {}).get("keyframes", ())
        tilts = [self.pitch or 0, *(frame.get("pitch", 0) for frame in keyframes)]
        if self._has_sky or max(tilts) > _USUAL_MAX_PITCH:
            options["max_pitch"] = MAX_PITCH
        return options

    def _animation_spec(self) -> dict | None:
        """Assemble the figure's animation: its `deck_trips` layers and its camera tour, or ``None``.

        The one spec both playback paths read — the saved page embeds it and drives it with a
        ``requestAnimationFrame`` clock, and the live widget's Python frame driver pumps it through the widget.
        Each `deck_trips` layer contributes its id, loop/duration/fps and trail length (the page resolves a
        ``None`` duration from the trajectories' own time span); the camera tour, when one was recorded by
        :meth:`~digitalearth.web.builders.threed.ThreeDMixin.tour`, contributes its keyframes and loop flag.

        Returns:
            ``{"trips": [ {layerId, loop, duration, fps, trailLength}, … ], "camera": {keyframes, loop} | None}``,
            or ``None`` when the map has neither an animated-trajectory layer nor a camera tour — the signal to
            embed no animation at all.
        """
        trips: list[dict] = []
        for layer_id in self.layer_ids:
            layer = self.get_layer(layer_id)
            if layer.kind != "deck_trips":
                continue
            props = dict(layer.symbology.props)
            animation = dict(props.get("animation") or {})
            template = dict(props.get("deck") or {})
            trips.append(
                {
                    "layerId": layer_id,
                    "loop": bool(animation.get("loop", True)),
                    "duration": animation.get("duration"),
                    "fps": animation.get("fps"),
                    "trailLength": float(template.get("trailLength", 0.0)),
                }
            )
        camera = None
        if self._camera_tour is not None:
            camera = {
                "keyframes": [dict(frame) for frame in self._camera_tour["keyframes"]],
                "loop": bool(self._camera_tour["loop"]),
            }
        if not trips and camera is None:
            return None
        return {"trips": trips, "camera": camera}

    def _page_writer(self, widget: Any) -> PageWriter:
        """Return the writer that turns a built map into a standalone page.

        Args:
            widget: The built map widget.

        Returns:
            The writer, told what this map does by itself on the page.
        """
        return PageWriter(widget, animation=self._animation_spec())

    def _apply_layer(
        self,
        widget: Any,
        layer: Any,
        deck: list[Any] | None = None,
        anchor: str | None = None,
    ) -> None:
        """Apply one queued ``layer`` onto the MapLibre ``widget``.

        Four shapes reach here, in the order the queue holds them. A described layer is looked up in the
        renderer, and what it drew is applied by the route its drawer built for
        (:attr:`~digitalearth.web.render.renderer.DrawnLayer.route`): a style layer is added source-first, then the
        layer, then whatever extra layers the same description owns (a graticule's degree labels, a cluster's
        counts and loose points); terrain adds its DEM source and turns terrain on; and a deck.gl layer joins
        the one overlay the page composes. A description nothing was drawn for adds nothing, which is how a
        declined layer stays off the page. A :class:`_DeckOverlay` marker is where the deck layers the
        undescribed builders accumulated join that same overlay. A callable layer is a mixin-supplied
        ``apply(widget)`` that wires its own source(s) + layer(s), and anything else is handed straight to
        the widget's ``add_layer``.

        Args:
            widget: The MapLibre ``MapWidget`` being assembled.
            layer: A queue entry standing for a drawn description, a callable ``apply(widget)``, or a
                ``maplibre`` ``Layer``/spec.
            deck: The list the page's deck.gl layers are collected into, which
                :meth:`_build_map_widget` hands over in one call afterwards. ``None`` — a caller replaying
                the queue one entry at a time, as the renderer contract's adapter does — applies each deck
                layer on its own instead, which draws the same layers but would drop all but the last if a
                page were really built that way.
            anchor: The MapLibre style layer a deck layer queued here draws beneath, as
                :meth:`_deck_anchors` reads it off the queue. ``None`` leaves it on top, which is where
                deck.gl puts a layer naming no ``beforeId``; it is also what a single-entry replay passes,
                having no queue to read a position out of, and what the shared :class:`_DeckOverlay` slot
                always reads, one slot being unable to place several layers (review R2-H5).
        """
        if isinstance(layer, _Described):
            built = self._renderer.drawn.get(layer.layer_id)
            if built is None:
                return
            self._apply_drawn(widget, built, deck, anchor)
            self._apply_behaviours(widget, built, self._layer_tree.get(layer.layer_id))
        elif isinstance(layer, _DeckOverlay):
            self._collect_deck(widget, list(self._deck_layers or ()), deck, anchor)
        elif callable(layer):
            layer(widget)
        else:
            widget.add_layer(layer)

    @staticmethod
    def _apply_behaviours(widget: Any, built: Any, described: LayerSpec) -> None:
        """Tell the page what a layer does while someone looks at it, straight after the layer itself.

        Args:
            widget: The MapLibre ``MapWidget`` being assembled.
            built: The :class:`~digitalearth.web.render.renderer.DrawnLayer` that was added.
            described: The layer's description, which records the zoom levels it is seen at, its outlines and its
                filters.
        """
        zooms = described.symbology.props.get("zooms")
        if zooms is not None:
            from digitalearth.web.render.renderer import zoom_limits

            for limits in zoom_limits(built, zooms):
                widget.add_call("setLayerZoomRange", *limits)
        mode = described.symbology.props.get("blend")
        if mode is not None:
            ids = [each.id for each in (built.layer, *built.extra_layers)]
            widget.add_call("blendLayers", ids, mode)
        outline = described.symbology.props.get("highlight")
        if outline:
            # Straight after the layer, so the outline lies over it and under whatever is drawn next.
            widget.add_call("highlightLayer", described.id, dict(outline))
        picked = described.symbology.props.get("selectable")
        if picked:
            widget.add_call("selectLayer", described.id, dict(picked))
        for charted in drawn_charts(described.symbology.props):
            widget.add_call(
                "addLinkedChart",
                charted.position,
                [each.id for each in (built.layer, *built.extra_layers)],
                charted.control(built.source_spec[charted.column]),
            )
        listed = described.symbology.props.get("table")
        if listed:
            options = dict(listed)
            corner = options.pop("position")
            options["columns"] = list(options["columns"])
            widget.add_call("addAttributeTable", corner, described.id, options)
        followed = described.symbology.props.get("follow")
        if followed:
            # Last, so that what goes with the layer is there when its first features come in.
            widget.add_call("followData", built.source_id, dict(followed))
        for chosen in drawn_filters(described.symbology.props):
            widget.add_call(
                "addFilterControl",
                chosen.position,
                [each.id for each in (built.layer, *built.extra_layers)],
                chosen.control(built.source_spec[chosen.column]),
            )

    def _apply_drawn(
        self,
        widget: Any,
        built: Any,
        deck: list[Any] | None,
        anchor: str | None = None,
    ) -> None:
        """Apply what one drawer produced, by the route it built for.

        Args:
            widget: The MapLibre ``MapWidget`` being assembled.
            built: The :class:`~digitalearth.web.render.renderer.DrawnLayer` the renderer holds for the layer.
            deck: The list deck.gl layers are collected into, or ``None`` to apply each on its own.
            anchor: The style layer a deck-routed drawing draws beneath, or ``None`` for the top of the
                stack. Read by the deck route alone: a style layer is placed by when it is added.
        """
        from digitalearth.web.render.renderer import (
            CALL_ROUTE,
            DECK_ROUTE,
            TERRAIN_ROUTE,
            shown,
        )

        if built.route == CALL_ROUTE:
            built.layer(widget)
            return
        if built.route == DECK_ROUTE:
            self._collect_deck(widget, [built.layer], deck, anchor)
            return
        if built.source_id is not None:
            widget.add_source(built.source_id, self._rebased_source_spec(built))
        if built.route == TERRAIN_ROUTE:
            # Terrain is not a style layer: MapLibre takes the source and a `setTerrain` call. Hiding it
            # therefore means not making that call at all, which leaves the map flat rather than half-draped.
            if shown(built):
                widget.set_terrain(built.layer["source"], built.layer["exaggeration"])
            return
        for image in built.images:
            widget.add_call(image.method, *image.call())
        widget.add_layer(built.layer)
        for extra in built.extra_layers:
            widget.add_layer(extra)

    def _rebased_source_spec(self, built: Any) -> Any:
        """``built.source_spec``, with a tiled source's reference rebased onto the page's directory (#628, #631).

        A tiled source records its reference relative to where the pyramid was written, which an inline cell and
        a page saved into that directory resolve as-is. When :meth:`save` is writing the page into a *different*
        directory, it sets ``self._tile_base_dir``; the destination is recovered from the recorded reference
        and re-expressed relative to that directory, so the saved page still points at the pyramid. Two tiled
        source shapes are rebased: the raster ``TileRoute`` route's ``dict`` spec (an xyz ``tiles`` list or a
        ``cog://`` ``url``), and terrain's :class:`~maplibre.sources.RasterDEMSource` object (its own xyz
        ``tiles`` list, #631). Every other source, and every build with no ``base_dir``, is returned untouched.
        The recorded spec is never mutated — a copy is returned — so the next build re-reads the original.

        Args:
            built: The :class:`~digitalearth.web.render.renderer.DrawnLayer` about to be added to the widget.

        Returns:
            The source spec to hand MapLibre: the original when nothing to rebase, else a patched copy.
        """
        base_dir = getattr(self, "_tile_base_dir", None)
        if base_dir is None:
            return built.source_spec
        spec = built.source_spec
        if isinstance(spec, dict):
            return self._rebased_dict_spec(spec, base_dir)
        # Terrain's raster-dem source is a RasterDEMSource object, not a dict — an xyz `.tiles` list, no key.
        return self._rebased_dem_spec(spec, base_dir)

    def _rebased_dict_spec(self, spec: dict, base_dir: str) -> Any:
        """Rebase the raster ``TileRoute`` dict spec (an xyz ``tiles`` list or a ``cog://`` ``url``).

        Args:
            spec: A MapLibre source spec as a ``dict``.
            base_dir: The directory the page is written into, or opens from.

        Returns:
            A patched copy with its reference rebased, or the original dict when there is nothing to rebase.
        """
        if spec.get("type") != "raster":
            return spec
        if isinstance(spec.get("tiles"), list) and spec["tiles"]:
            route, key, reference = "xyz", "tiles", str(spec["tiles"][0])
        elif isinstance(spec.get("url"), str):
            route, key, reference = "cog", "url", spec["url"]
        else:
            return spec
        rebased = self._rebased_reference(route, reference, base_dir)
        if rebased is None:
            return spec
        patched = dict(spec)
        patched[key] = [rebased] if route == "xyz" else rebased
        return patched

    def _rebased_dem_spec(self, spec: Any, base_dir: str) -> Any:
        """Rebase terrain's :class:`~maplibre.sources.RasterDEMSource` object (its own xyz ``tiles`` list, #631).

        Args:
            spec: The source object; only one carrying a non-empty ``tiles`` list is rebased.
            base_dir: The directory the page is written into, or opens from.

        Returns:
            A deep-copied object with its ``tiles`` rebased, or the original when there is nothing to rebase.
        """
        tiles = getattr(spec, "tiles", None)
        if not (isinstance(tiles, list) and tiles):
            return spec
        rebased = self._rebased_reference("xyz", str(tiles[0]), base_dir)
        if rebased is None:
            return spec
        patched = copy.deepcopy(spec)
        patched.tiles = [rebased]
        return patched

    @staticmethod
    def _rebased_reference(route: str, reference: str, base_dir: str) -> str | None:
        """A tiled reference re-expressed relative to `base_dir`, or `None` to leave it exactly as given.

        `None` means the reference is not a local pyramid to rebase: a remote xyz URL (a `tiles(url)` /
        `basemap(...)` basemap, or the default terrain template — told apart by its URL scheme), a reference
        that does not round-trip back to a directory, or a page and pyramid on different Windows drives.

        Args:
            route: `"xyz"` (a `/{z}/{x}/{y}.png` template) or `"cog"` (a `cog://` reference).
            reference: The reference recorded in the source spec.
            base_dir: The directory the page is written into, or opens from.

        Returns:
            The rebased reference, or `None` when it must be left unchanged.
        """
        from digitalearth.web.builders.raster import _tile_directory, _tile_reference

        directory = _tile_directory(route, reference)
        if directory is None or "://" in directory:
            # A remote address has the same shape as a local one; a local path never carries a URL scheme, so a
            # reference with one is remote and must be left as given (review H1).
            return None
        try:
            relative = os.path.relpath(
                os.path.abspath(directory), os.path.abspath(base_dir)
            )
        except ValueError:
            return None  # a different drive on Windows — no relative path exists
        return _tile_reference(route, pathlib.PurePath(relative).as_posix())

    @staticmethod
    def _collect_deck(
        widget: Any,
        layers: list[Any],
        deck: list[Any] | None,
        anchor: str | None = None,
    ) -> None:
        """Add deck.gl layers to the page's one overlay, or apply them on their own.

        Args:
            widget: The MapLibre ``MapWidget`` being assembled.
            layers: The deck.gl JSON layers to add, in draw order.
            deck: The list to collect them into, or ``None`` to hand them to the widget directly.
            anchor: The MapLibre style layer they draw beneath, written into each of them as ``beforeId``
                (:func:`_anchored`), or ``None`` to leave them on top of the stack.
        """
        placed = [_anchored(layer, anchor) for layer in layers]
        if deck is not None:
            deck.extend(placed)
        elif placed:
            widget.add_deck_layers(placed)

    def _deck_tooltips(self, deck: list[Any]) -> dict[str, str] | None:
        """Return the tooltip template of each deck.gl layer that has one.

        Read off the descriptions, so a tooltip comes and goes with its layer.

        Args:
            deck: The deck.gl JSON layers of the page's overlay.

        Returns:
            One template per layer id, or `None` when no layer shows anything on hover.
        """
        from digitalearth.web.builders.deckrows import deck_tooltip

        ids = [item.get("id") for item in deck if isinstance(item, dict)]
        found = {
            layer_id: template
            for layer_id in ids
            if layer_id in self._layer_tree.ids
            and (template := deck_tooltip(self._layer_tree.get(layer_id))) is not None
        }
        return found or None

    def _deck_anchors(self) -> list[str | None]:
        """Return, per queue entry, the MapLibre style layer a deck layer queued there draws beneath.

        The overlay is handed to the widget after the whole queue, so a deck layer's slot in the queue says
        nothing on its own: without this every deck layer drew above every style layer, and a `move_layer`
        that crossed the two came out of the build byte-identical (review H6). deck.gl's overlay is
        interleaved, so the position is expressed as the layer the deck layer must be inserted *before* —
        which is the next style layer the queue adds after it, or nothing when it is already on top.

        Returns:
            One entry per queued entry, in the queue's own order: the id of the nearest style layer the
            queue adds after it, or `None`. Only a deck-bearing entry that **owns** its slot reads its own;
            the rest are placed by when they are applied.

        Note:
            An anchor describes a queue *slot*, so the one entry that is not a slot of its own reads `None`:
            the :class:`_DeckOverlay` marker stands for every layer the builders that record no description
            accumulated, however many there are and wherever they were called. Anchoring them off it gave
            them all the first builder's position — drawn beneath the next style layer the queue adds, where
            they had always drawn above every style layer — and, recording no `LayerSpec`, they are not in
            `layer_ids` for :meth:`move_layer` to put back (review R2-H5). Without an anchor they stay where
            deck.gl puts a layer naming no ``beforeId``: on top. Ordering them would mean giving each its own
            queue slot, which is not what one shared marker can say.
        """
        anchors: list[str | None] = [None] * len(self._queued)
        above: str | None = None
        for index in range(len(self._queued) - 1, -1, -1):
            entry = self._queued[index]
            if not isinstance(entry, _DeckOverlay):
                anchors[index] = above
            added = self._style_layer_added_by(entry)
            if added is not None:
                above = added
        return anchors

    def _style_layer_added_by(self, entry: Any) -> str | None:
        """Return the id of the first MapLibre style layer one queue entry adds, if it adds one.

        Args:
            entry: A queue entry — a described layer's marker, the deck overlay marker, a callable
                ``apply(widget)``, or a caller's own ``Layer``/spec.

        Returns:
            The style layer's id, or `None` for an entry MapLibre's layer stack cannot be addressed
            through: a deck or terrain drawing (neither is a style layer), a description nothing was drawn
            for, and a callable, whose own layers are wired inside it under ids nothing here knows. A deck
            layer therefore anchors to the next style layer it *can* name, and a caller who wires their own
            layers orders them themselves.
        """
        from digitalearth.web.render.renderer import STYLE_ROUTE

        if isinstance(entry, _Described):
            built = self._renderer.drawn.get(entry.layer_id)
            if built is None or built.route != STYLE_ROUTE:
                return None
            return _layer_id_of(built.layer)
        if isinstance(entry, _DeckOverlay) or callable(entry):
            return None
        return _layer_id_of(entry)

    def _build_map_widget(
        self,
        *,
        with_controls: bool = True,
        base_dir: str | None = None,
        live: bool = True,
    ) -> Any:
        """Build the bare MapLibre ``MapWidget`` with every registered layer applied (no temporal wrap).

        The single map-construction path shared by :meth:`render` (which may wrap it in a time-slider) and
        :meth:`save` (which serialises just the map). An empty map is returned when no layers are registered.

        Args:
            with_controls: Whether to add the controls this map adds for itself — today the time-step
                picker. A rendered image wants the map alone: a GIF frame or a PNG snapshot with a
                switcher panel burned into the pixels is not the artifact the caller asked for.
            base_dir: The directory the page is being written into, when it differs from where a tiled raster
                wrote its pyramid. A tiled layer then addresses its tiles relative to this directory (#628);
                ``None`` (an inline cell, or a page saved into the tiles' own directory) keeps the recorded
                reference. Held on ``self`` only for the duration of the build, for the tiled-raster drawer.
            live: Whether to build a widget. `False` builds py-maplibregl's plain map, which records the same calls,
                for a page to be written from. A widget tells the notebook of itself the moment it is made, and an
                exported notebook keeps what it told, unseen and about 2 MB at a time.

        Returns:
            The configured ``maplibre.ipywidget.MapWidget``, or a ``maplibre.Map`` when it is not `live`.

        Raises:
            ImportError: when the ``web`` extra is not installed.
        """
        map_options_cls, map_widget_cls = _require_maplibre()
        options = map_options_cls(**self._map_options())
        if live:
            sized = {} if self.height is None else {"height": int(self.height)}
            widget = map_widget_cls(map_options=options, **sized)
        else:
            from maplibre import Map as PlainMap

            widget = PlainMap(options)
        #: Read by the tiled-raster drawer to re-express its tile reference for a page saved elsewhere (#628);
        #: set only for this build and cleared below so a later inline render is unaffected.
        self._tile_base_dir = base_dir
        try:
            return self._apply_and_decorate(widget, with_controls)
        finally:
            self._tile_base_dir = None

    def _apply_and_decorate(self, widget: Any, with_controls: bool) -> Any:
        """Apply every queued layer to ``widget`` and add this map's controls, returning it (DW.1).

        Split from :meth:`_build_map_widget` so the latter can hold the tiled-raster ``base_dir`` on ``self``
        across exactly this work and clear it afterwards (#628), keeping that bookkeeping out of the body.

        Args:
            widget: The freshly constructed ``MapWidget``.
            with_controls: Whether to add the controls this map adds for itself (the time-step picker).

        Returns:
            The configured ``widget``.
        """
        # One list for the page's deck.gl layers, filled in queue order and handed over below in a single
        # call: ``add_deck_layers`` sends ``addDeckOverlay``, which **replaces** the overlay rather than
        # adding to it, so a call per builder would leave only the last builder's layers on the page. One
        # call is not one z-position, though: the overlay is interleaved, and each layer carries the style
        # layer it draws beneath, which `_deck_anchors` reads off the queue before the build walks it.
        deck: list[Any] = []
        for layer, anchor in zip(self._queued, self._deck_anchors()):
            self._apply_layer(widget, layer, deck, anchor)
        if deck:
            from digitalearth.web.builders.flow import FLOW_ROUND_KEY

            widget.add_deck_layers(deck, tooltip=self._deck_tooltips(deck))
            for flow in deck:
                if FLOW_ROUND_KEY in flow:
                    widget.add_call(
                        "playFlow", flow["id"], {"duration": flow[FLOW_ROUND_KEY]}
                    )
        if self._panels:
            from maplibre.controls import InfoBoxControl

            # Imported here, not at module scope: decoration imports base, so the other direction has to
            # wait until it is needed.
            from digitalearth.web.decoration.decoration import _PANEL_CSS

            for content, position in self._panels.values():
                widget.add_control(
                    InfoBoxControl(
                        content=content, css_text=_PANEL_CSS, position=position
                    ),
                    position,
                )
        switcher = self._switcher_request() if with_controls else None
        panel = None if switcher is None else self._layer_panel(switcher)
        if panel is not None:
            widget.add_call("addLayerPanel", *panel)
        elif switcher is not None:
            from maplibre.controls import LayerSwitcherControl

            widget.add_control(
                LayerSwitcherControl(
                    layer_ids=switcher["layer_ids"], theme=switcher["theme"]
                ),
                switcher["position"],
            )
        view = self._map_view()
        if view is not None:
            widget.fit_bounds(
                view["bounds"], padding=view["padding"], animate=view["animate"]
            )
        return widget

    def to_deck_spec(self) -> dict[str, Any]:
        """Return the map's deck.gl layers and view as one deck.gl JSON spec.

        For showing the map's deck.gl layers in another deck.gl host, such as the pane
        :meth:`~digitalearth.interactive.app.dashboard.DashboardMixin.deckgl_pane` puts in a dashboard.

        Only deck.gl layers travel. MapLibre draws the others (points, fills, rasters, terrain, markers,
        coastlines, …) and a deck.gl spec has nowhere to put them, so each visible one is named in a logged
        warning, and a map made only of those gives an empty `layers` list. Controls, panels, popups, sky and
        light, a globe projection and animations stay behind too, without a warning: a `trips` layer is held at
        time 0, before its trails show.

        Returns:
            A dict with three keys. `initialViewState` is the centre and zoom the map was given, or else a view
            framing its data in 600 by 400 pixels, so a smaller host may crop the edges. `layers` holds the deck.gl
            layers, bottom first; the layer dicts are copies, while their `data` is shared with the map. A large
            table, which goes to this map's own page as numbers, is written out for the other host. `mapStyle` is the
            basemap style, a URL or a style `dict`.

        Examples:
            - The view and style of a map with no deck.gl layers yet:
                ```python
                >>> from digitalearth.web import WebMap
                >>> spec = WebMap(center=(8.0, 47.0), zoom=5).to_deck_spec()
                >>> spec["initialViewState"]
                {'longitude': 8.0, 'latitude': 47.0, 'zoom': 5.0}
                >>> spec["layers"]
                []

                ```
            - A map that chose no view opens on the box it was framed on:
                ```python
                >>> from digitalearth.web import WebMap
                >>> view = WebMap().set_bounds((0, -10, 20, 10)).to_deck_spec()["initialViewState"]
                >>> view["longitude"], round(view["latitude"], 6), round(view["zoom"], 2)
                (10.0, 0.0, 3.65)

                ```

        See Also:
            render: the whole map, MapLibre layers included.
        """
        layers: list[dict] = []
        left_out: list[str] = []
        for entry in self._queued:
            carried, dropped = self._deck_spec_entry(entry)
            layers.extend(carried)
            left_out.extend(dropped)
        if left_out:
            logger.warning(
                f"to_deck_spec() leaves out {', '.join(left_out)}: MapLibre draws these, not deck.gl"
            )
        return {
            "initialViewState": self._deck_view(),
            "layers": layers,
            "mapStyle": _resolve_style(self.style),
        }

    def _deck_spec_entry(self, entry: Any) -> tuple[list[dict], list[str]]:
        """Say what one queue entry gives :meth:`to_deck_spec`.

        Args:
            entry: A queue entry, as :meth:`_apply_layer` takes it.

        Returns:
            Copies of the deck.gl layers the entry adds, and the names of the visible layers it adds that only
            MapLibre can draw. Both are empty for an entry that draws nothing.
        """
        from digitalearth.web.builders.columns import plain_layer
        from digitalearth.web.render.renderer import DECK_ROUTE, shown

        if isinstance(entry, _DeckOverlay):
            return [dict(layer) for layer in self._deck_layers or ()], []
        if not isinstance(entry, _Described):
            # Markers and reference geography queue a callable that says what it draws; a control, a popup
            # binding or a camera setting says nothing, because it is no layer.
            drawn = getattr(entry, "_digitalearth_draws", None)
            return [], [] if drawn is None else [drawn]
        built = self._renderer.drawn.get(entry.layer_id)
        if built is None:
            return [], []
        if built.route == DECK_ROUTE:
            return [plain_layer(built.layer)], []
        return [], [entry.layer_id] if shown(built) else []

    def _deck_view(self) -> dict[str, float]:
        """Return the deck.gl `initialViewState` this map opens at.

        Returns:
            The `longitude`, `latitude` and `zoom`, fitted to the data when the map would be, plus
            `pitch` and `bearing` when the map was given them.
        """
        options = self._map_options()
        framing = self._map_view()
        if framing is not None:
            view = _fitted_view(framing["bounds"], framing["padding"])
        else:
            longitude, latitude = options.get("center", (0.0, 0.0))
            view = {
                "longitude": float(longitude),
                "latitude": float(latitude),
                "zoom": float(options["zoom"]),
            }
        view.update(
            {key: options[key] for key in ("pitch", "bearing") if key in options}
        )
        return view

    def render(self) -> Any:
        """Build and return the configured map widget (an empty map if no layers are registered).

        When a time-slider has been added (:meth:`~digitalearth.web.temporal.temporal.TemporalMixin.timeslider`), the
        map is wrapped in a slider composite so a notebook front-end renders both together; otherwise the bare
        MapLibre ``MapWidget`` is returned. Either way the bare widget is remembered, so
        :meth:`~digitalearth.web.decoration.decoration.DecorationMixin.drawn_features` reads the one last put on screen.

        The inline page opens from the working directory, so a tiled-raster (``TileRoute``) reference is expressed
        relative to it rather than as an absolute machine path — consistent with :meth:`to_html`.

        Returns:
            The ``maplibre.ipywidget.MapWidget``, or an ``ipywidgets`` container (slider + map) when temporal.

        Raises:
            ImportError: when the ``web`` extra is not installed.
        """
        # The inline notebook page (and the static-HTML _repr_mimebundle_ built from it) opens from the working
        # directory, so a tiled reference is expressed relative to it — not as an absolute path (#628, review M1).
        widget = self._build_map_widget(base_dir=".")
        self._widget = widget
        self._on_screen = self._selectable_rows()
        # Each widget keeps the tables it was built from: a map may be on screen twice, before and after a change.
        self._events.bind(widget, partial(self._rows_on_screen, self._on_screen))
        result: Any = widget
        wrap = getattr(self, "_wrap_temporal", None)
        if wrap is not None and self._temporal is not None:
            result = wrap(widget)
        # WBT-9: a basemap picker wraps the result (outermost) and drives the bare widget held above.
        pick = getattr(self, "_wrap_basemap_picker", None)
        if pick is not None and self._basemap_picker is not None:
            result = pick(result)
        return result

    def save(
        self,
        path: str,
        *,
        fmt: str | None = None,
        title: str = DEFAULT_TITLE,
        offline: bool = False,
        **kwargs: Any,
    ) -> pathlib.Path:
        """Save the map — a standalone HTML page or a PNG snapshot — and return its path (DW.6).

        The output kind is ``fmt`` if given, else inferred from the suffix: ``.png`` renders a snapshot,
        ``.gif`` or ``.mp4`` runs the animation export
        (:meth:`~digitalearth.web.output.export.ExportMixin.save_animation`, which needs a temporal map and a headless
        browser), anything else writes the HTML page.
        HTML is serialised via ``MapWidget.to_html`` and written as UTF-8 ourselves — sidestepping maplibre's
        cp1252-on-Windows writer bug (see :func:`_patch_maplibre_html_encoding`). By default the page embeds
        the map state and widget JS but references ``maplibre-gl`` from a CDN; ``offline=True`` inlines the
        engine JS/CSS for a fully self-contained page (best-effort, needs network at save time). PNG export is
        delegated to the export mixin and needs a headless browser.

        Args:
            path: Output file (``*.html`` or ``*.png``).
            fmt: Force the format (``"html"`` / ``"png"`` / ``"gif"`` / ``"mp4"``); ``None`` infers it from ``path``.
            title: HTML document title.
            offline: When True (HTML only), inline the ``maplibre-gl`` JS/CSS so the page opens offline.
            **kwargs: Forwarded to ``MapWidget.to_html`` (HTML) or the PNG renderer.

        Returns:
            The :class:`pathlib.Path` written — the same type every tier's ``save`` returns, so a caller
            can go straight on to ``.stat()``/``.read_text()`` without re-wrapping a string.

        Raises:
            ImportError: when the ``web`` extra is not installed (or, for PNG, no headless browser is present).
            ValueError: propagated from :meth:`~digitalearth.web.output.export.ExportMixin.save_animation` for a
                ``.gif`` or ``.mp4`` destination on a map that carries no renderable time series.

        Examples:
            - Write a standalone page and carry straight on from the path that comes back, instead
              of rebuilding the filename (needs the ``web`` extra, hence skipped here):
                ```python
                >>> import pathlib, tempfile                         # doctest: +SKIP
                >>> from digitalearth.web import WebMap              # doctest: +SKIP
                >>> out = pathlib.Path(tempfile.mkdtemp()) / "m.html"  # doctest: +SKIP
                >>> written = WebMap(center=(8.0, 47.0)).save(out)   # doctest: +SKIP
                >>> written == out, written.stat().st_size > 0       # doctest: +SKIP
                (True, True)

                ```
            - ``title`` reaches the document itself, so a saved map is recognisable in a browser
              tab rather than opening as one more "Digital-Earth map":
                ```python
                >>> from digitalearth.web import WebMap              # doctest: +SKIP
                >>> page = WebMap().save("rain.html", title="Rain")  # doctest: +SKIP
                >>> "<title>Rain</title>" in page.read_text("utf-8")  # doctest: +SKIP
                True

                ```
            - The suffix, not a flag, picks the branch: ``.gif`` hands the call to
              :meth:`~digitalearth.web.output.export.ExportMixin.save_animation` (as does ``.mp4``), which says so
              when the map has nothing to animate. That dispatch needs no engine, so it runs here:
                ```python
                >>> from digitalearth.web import WebMap
                >>> try:
                ...     WebMap().save("frames.gif")
                ... except ValueError as error:
                ...     print(str(error).split(";")[0])
                save_animation() needs a raster time series with at least two steps

                ```

        See Also:
            digitalearth.web.output.export.ExportMixin.save_animation: the ``.gif``/``.mp4`` branch.
            render: the in-notebook counterpart — the same widget, without writing a file.
        """
        suffix = pathlib.Path(str(path)).suffix.lower().lstrip(".")
        kind = (fmt or (suffix if suffix in {"png", "gif", "mp4"} else "html")).lower()
        if kind in {"gif", "mp4"}:
            # The contract's name: calling the alias told a caller who wrote `save()` to write
            # `save_animation()`, from a line inside the library (review M14). `save_animation`
            # reads the suffix to pick the encoder, so `.gif` and `.mp4` both land here.
            return self.save_animation(path, title=title, **kwargs)
        if kind == "png":
            return self._render_png(path, title=title, **kwargs)
        out = pathlib.Path(path)
        # A tiled raster addresses its tiles relative to the page, so the build is told where the page lands —
        # a page saved into another directory than the one the pyramid was written in still points at it (#628).
        widget = self._build_map_widget(base_dir=str(out.parent), live=False)
        html = self._page_writer(widget).html(title=title, **kwargs)
        if offline:
            html = self._inline_offline_assets(html)
        out.write_text(html, encoding="utf-8")
        return out

    def show(self) -> Any:
        """Render the map and display it inline when IPython is available.

        Returns:
            The MapLibre widget (which a notebook front-end renders richly).

        Raises:
            ImportError: when the ``web`` extra is not installed.
        """
        widget = self.render()
        try:
            from IPython.display import display

            display(widget)
        except (
            ImportError
        ):  # plain-script use: returning the widget is all there is to show
            pass
        return widget

    def close(self) -> None:
        """Let go of the in-memory data this map registered.

        The object registry is process-global and holds strong references, so a session that builds maps
        keeps every dataset they drew until something says otherwise. This is the caller saying so. Closing
        twice is harmless, and a map that registered nothing has nothing to forget.

        An `object:` source in a `figure_spec` captured from this map cannot be opened afterwards — which is
        what "closed" means for a figure whose data lived only in this process. Save the data and reference
        it by path to keep such a figure readable (review M2).

        Examples:
            - A closed map's in-memory source no longer resolves:
                ```python
                >>> import geopandas as gpd                                    # doctest: +SKIP
                >>> from shapely.geometry import Point                         # doctest: +SKIP
                >>> from digitalearth.web import WebMap                        # doctest: +SKIP
                >>> pts = gpd.GeoDataFrame(                                    # doctest: +SKIP
                ...     {"v": [1]}, geometry=[Point(0, 0)], crs=4326
                ... )
                >>> m = WebMap().points(pts)                                   # doctest: +SKIP
                >>> m.close()                                                  # doctest: +SKIP

                ```

        See Also:
            __exit__: calls this on the way out of a ``with`` block.
        """
        forget_namespace(self._objects_ns)
        self._in_view.clear()

    def __enter__(self) -> Self:
        """Enter the runtime context, returning the map.

        Returns:
            The same map, so ``with WebMap() as m:`` binds this object and :meth:`close` runs on the way out.
        """
        return self

    def __exit__(self, *exc: Any) -> None:
        """Let the map's in-memory data go on the way out of a ``with`` block.

        Args:
            *exc: The exception triple, ignored — closing is unconditional, as it is for a file.
        """
        self.close()

    def _repr_mimebundle_(self, include: Any = None, exclude: Any = None) -> Any:
        """Render the map inline in a notebook, honouring the ``web.inline`` option (#559, #575).

        The ``web.inline`` option (via :func:`~digitalearth.web.doctor.inline_mode`) chooses what the bundle
        leads with. In ``"widget"`` mode it carries the MapLibre widget's own
        ``application/vnd.jupyter.widget-view+json`` — the live, interactive map a front-end with the widget
        manager renders (Jupyter ranks the widget-view above ``text/html``, so it wins there) — and a preflight
        warning fires when the widget stack looks broken. In ``"static"`` mode the widget-view is dropped so a
        front-end with no working widget manager renders the map instead of "model not found". The default
        ``"auto"`` picks ``"static"`` only when the stack is detectably broken, else ``"widget"``.

        Either way a self-contained ``text/html`` map — the standalone page, its element named for this cell — is
        embedded (honouring ``include``/``exclude``), so the map still renders in a notebook
        saved/exported without live widget state (``nbconvert --execute``, ``mkdocs-jupyter`` with
        ``execute: false``) and so ``"static"`` mode has a map to show. If that export is unavailable in static
        mode, the live widget-view is restored as a last resort so the cell is never emptier than widget mode.

        Args:
            include: The mime types Jupyter asks for, passed through untouched.
            exclude: The mime types Jupyter asks to be left out, passed through untouched.

        Returns:
            The mimebundle for the resolved mode (the widget-view and/or the ``text/html`` map, plus a
            ``text/plain`` stand-in), or an empty dict when the engine is missing (so a bare repr in a notebook
            degrades gracefully instead of raising).
        """
        # web.inline (#575) decides whether to serve the live widget or the map as a page.
        if self._resolve_inline_mode() == "static":
            return self._static_mimebundle(include, exclude)
        try:
            widget = self.render()
        except ImportError:
            return {}
        # Only here: a page renders whatever state the widget stack is in, and a warning would contradict it (M1).
        self._preflight_warn()
        data, metadata, was_tuple = self._widget_mimebundle(widget, include, exclude)
        self._add_page(data, include, exclude)
        return (data, metadata) if was_tuple else data

    def _static_mimebundle(self, include: Any, exclude: Any) -> Any:
        """Return the map as a page, with no live widget made for it (#575).

        Args:
            include: The mime types Jupyter asked for.
            exclude: The mime types Jupyter asked to leave out.

        Returns:
            The page and a ``text/plain`` stand-in, as far as they were asked for. When there is no page — it was not
            asked for, or could not be written — the live widget is shown after all, so the cell is never emptier than
            it is with one. An empty dict when the engine is missing.
        """
        data: dict = {}
        if self._wants_mime("text/plain", include, exclude):
            data["text/plain"] = "<WebMap: static inline map>"
        self._add_page(data, include, exclude)
        if _HTML_MIME in data:
            return data
        try:
            shown, metadata, was_tuple = self._widget_mimebundle(
                self.render(), include, exclude
            )
        except ImportError:
            return {}
        if not shown:
            return data
        logger.warning(
            "WebMap static inline map unavailable; falling back to the live widget-view"
        )
        shown = {**shown, **data}
        return (shown, metadata) if was_tuple else shown

    def _add_page(self, data: dict, include: Any, exclude: Any) -> None:
        """Add the map as a page to a mimebundle that has none, when Jupyter takes one.

        Args:
            data: The mimebundle, which is changed in place.
            include: The mime types Jupyter asked for.
            exclude: The mime types Jupyter asked to leave out.
        """
        if _HTML_MIME in data or not self._wants_mime(_HTML_MIME, include, exclude):
            return
        try:
            data[_HTML_MIME] = self._export_fallback_html()
        except Exception as error:
            # A page that cannot be written is invisible beside a live widget and would surface only as a blank
            # export (#559). Warned of, not raised: a repr may not fail.
            logger.warning("WebMap HTML export fallback failed: {}", error)

    def _widget_mimebundle(
        self, widget: Any, include: Any, exclude: Any
    ) -> tuple[dict, Any, bool]:
        """Return the live widget's mimebundle as a ``(data, metadata, was_tuple)`` triple.

        The MapLibre widget (an ipywidgets widget) may return either a bare ``{mime: data}`` dict or the
        ``(data, metadata)`` 2-tuple form; both are valid Jupyter protocol shapes. This normalises them so the
        caller round-trips whichever the widget used, and degrades a malformed hook to an empty bundle.

        Args:
            widget: The rendered MapLibre widget whose ``_repr_mimebundle_`` is consulted.
            include: The mime types Jupyter asked for, passed through to the widget untouched.
            exclude: The mime types Jupyter asked to leave out, passed through to the widget untouched.

        Returns:
            ``(data, metadata, was_tuple)``: the widget's ``{mime: data}`` dict (a fresh copy), its metadata or
            ``None``, and whether the widget returned the 2-tuple form; ``({}, None, False)`` for a missing or
            malformed hook.
        """
        hook = getattr(widget, "_repr_mimebundle_", None)
        # The Jupyter protocol passes include/exclude as keywords; the maplibre widget (ipywidgets) only
        # accepts them that way, so never call this hook positionally.
        bundle = hook(include=include, exclude=exclude) if hook is not None else {}
        # Accept exactly the two valid shapes and keep whichever the widget used; anything else degrades to {}.
        if (
            isinstance(bundle, tuple)
            and len(bundle) == 2
            and isinstance(bundle[0], dict)
        ):
            return dict(bundle[0]), bundle[1], True
        if isinstance(bundle, dict):
            return dict(bundle), None, False
        return {}, None, False

    def _resolve_inline_mode(self) -> str:
        """Resolve this map's inline mode to ``"widget"`` or ``"static"`` for the repr (#575, #583).

        A per-instance ``inline=`` override (``self._inline``) is resolved when set; otherwise the ``web.inline``
        package option is read. Degrades to ``"widget"`` (today's live-widget behaviour) if the doctor check
        raises — a diagnostic may never break the repr.

        Returns:
            ``"widget"`` or ``"static"``.
        """
        try:
            from digitalearth.web.doctor import inline_mode

            return inline_mode(self._inline)
        except Exception as error:
            logger.debug("web-doctor inline-mode check failed: {}", error)
            return "widget"

    def _preflight_warn(self) -> None:
        """Emit the once-per-process broken-stack warning before serving the live widget (#576).

        Called only in ``"widget"`` mode — static renders the map inline regardless, so the "may not render
        inline" warning would contradict it (review M1). Fully guarded: a diagnostic may never raise out of the
        repr.
        """
        try:
            from digitalearth.web.doctor import _warn_once

            _warn_once()
        except Exception as error:
            logger.debug("web-doctor preflight check failed: {}", error)

    @staticmethod
    def _wants_mime(mime: str, include: Any, exclude: Any) -> bool:
        """Whether ``mime`` survives Jupyter's ``include``/``exclude`` negotiation (both optional and advisory).

        Args:
            mime: The mime type the repr is about to add.
            include: The mime types Jupyter asked for, or ``None``/empty for "no restriction".
            exclude: The mime types Jupyter asked to leave out, or ``None``/empty for "exclude nothing".

        Returns:
            ``False`` when ``exclude`` names ``mime`` or a non-empty ``include`` omits it; ``True`` otherwise.
        """
        if exclude and mime in exclude:
            return False
        if include and mime not in include:
            return False
        return True

    def _export_fallback_html(self) -> str:
        """Return the standalone map as a directly-injected HTML document for the notebook-export fallback (#642).

        The map is written into the cell itself, at its configured height (``_DEFAULT_HEIGHT`` when unset). #559
        wrapped a page of its own in an ``<iframe srcdoc>``, but MapLibre never finishes loading a remote basemap
        style inside an ``about:srcdoc`` document — ``style.json`` and the sprite load, then the style stalls before
        glyphs/tiles with no error — so the inline map never initialized (#642).

        Several maps then share one page, so each gets an element of its own, and they share one copy of the
        libraries (:meth:`~digitalearth.web.output.htmldoc.HtmlDocument.render_cell`). Those come from a CDN, so the
        map is independent of the kernel and of widget state but not of the network. A temporal map is rendered as a
        single frame, since an interactive time-slider cannot survive a kernel-less export.

        Returns:
            The map's markup and script.

        Raises:
            ImportError: when the ``web`` extra is not installed.
        """
        height = int(self.height) if self.height is not None else _DEFAULT_HEIGHT
        unique = f"digitalearth-map-{uuid.uuid4().hex[:12]}"
        drawn = self._build_map_widget(base_dir=".", live=False)
        return self._page_writer(drawn).cell(height=height, container_id=unique)
