"""Draw a :class:`~digitalearth.base.spec.FigureSpec` onto a MapLibre widget (#296, the web seam).

The tier used to keep two parallel structures. Each builder wrote a *description* into the layer tree with
``_index_layer`` and, separately, queued a *drawing* — a closure holding the compiled MapLibre source and
layer it had just built. ``figure_spec`` read the first, ``_build_map_widget`` replayed the second, and
nothing held them to each other: a layer could be described one way and drawn another, and the only symptom
was a map that disagreed with what it said it showed.

This module is the other half. A builder now records what it drew — kind, source, visibility and
**symbology as values** — and the drawer here rebuilds the MapLibre source and layer from that description.
The description becomes the single source of truth, which is what makes `to_dict`/`from_dict` round-trip a
real figure rather than a label for one.

**Which figures can be written, and which only drawn.** `to_dict` refuses an `object:` source, so a map whose
builders were handed a GeoDataFrame or a dataset in memory describes itself and draws from that description,
but cannot be stored; give a builder a path or a URL for a figure that survives leaving the process.

**Every kind the tier declares is drawn from its description.** A basemap, terrain, a point cloud and a glTF
model were the last four to be drawn straight onto the widget by a closure their builder queued, which is
what made them the four kinds layer management could not address at all. They are described now, and say how
the widget takes them through :attr:`DrawnLayer.route` — see `DRAWN_KINDS`' own note below.

**This tier rebuilds rather than mutates.** PyVista hands out a live plotter whose actors are mutated in
place, so :mod:`digitalearth.three_d.render.renderer` reconciles a diff against it. MapLibre's widget is built
fresh on every ``render()``, from the map's queue, so there is no long-lived engine object to reconcile
against: :meth:`Renderer.apply` reconciles the renderer's own *record* of what is drawn —
:attr:`Renderer.drawn` — and the contract it signs is the one the shared renderer conformance suite states
for all four tiers.

**`apply` reaches what the page is built from.** It was record-only for a time: it changed neither what
`WebMap` queues — which is what the widget is built from — nor what `figure_spec` reports, so a layer it
added was in the record and never reached the widget, and one it removed left the record and stayed on the
page. :meth:`Renderer._arrange` brings the queue to the applied figure's layers, in its draw order, band by
band; and :meth:`~digitalearth.web.core.base.WebMapBase._change` — the path `set_visible`, `move_layer` and
`replace_layer` take — installs the description once this has returned, so a figure `apply` refuses is never
one the map describes. What `_arrange` does **not** move is a queue entry no layer id addresses: the one deck
overlay marker, and whatever a caller queued through `add_layer` as a callable, keep their slots.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any

from digitalearth.base.ask import asked_style
from digitalearth.base.registry import band_of
from digitalearth.base.spec import Encoding, FigureSpec, LayerSpec, Symbology
from digitalearth.base.spec._serial import thawed_value
from digitalearth.base.spec.style import asked_constants
from digitalearth.base.textlayers import drawn_style, text_place, text_style
from digitalearth.web.capabilities import CAPABILITIES
from digitalearth.web.render.images import PageImages

#: A drawing the widget takes as a MapLibre style layer: ``add_source``, then ``add_layer``. Every kind but
#: those below, which MapLibre does not draw as style layers at all.
STYLE_ROUTE = "style"

#: A drawing the widget takes by turning terrain on: the DEM source, then ``set_terrain``. MapLibre reads
#: terrain from a ``raster-dem`` source and nothing else, so there is no style layer to add for it.
TERRAIN_ROUTE = "terrain"

#: A drawing the widget takes as one of the deck.gl JSON layers it composes into a single overlay. deck.gl
#: owns one overlay per page — a second ``addDeckOverlay`` call replaces the first — so these are collected
#: over the queue and handed over together (see `WebMapBase._build_map_widget`).
#:
#: One overlay is not one z-position: the widget builds it **interleaved**, so every layer in it is inserted
#: into MapLibre's own layer stack, and each carries the style layer it draws beneath as ``beforeId``
#: (`WebMapBase._deck_anchors`). Without that the overlay — handed over after the whole queue — drew above
#: every style layer whatever the description said, and a `move_layer` across the two changed nothing on the
#: page (review H6).
DECK_ROUTE = "deck"

#: A drawing that is a caller's own `apply(widget)` function, handed to `WebMap.add_layer`. It is run on the
#: widget and wires its own sources and layers; the function itself never reaches the page.
CALL_ROUTE = "call"


class LayerSkippedError(Exception):
    """A layer a change was made for was skipped, because nothing of its data can be placed."""


@dataclass(frozen=True)
class DrawnLayer:
    """What one drawer produced: a MapLibre source and the layer(s) reading it.

    Every drawer answers in this shape so the widget builder can add whatever came back without knowing
    which drawer made it — the equivalent of the `(mesh, actor)` pair the 3-D tier's drawers return.

    Attributes:
        source_id: The MapLibre source id, or `None` for a layer that adds no source of its own.
        source_spec: The source, in whatever shape the widget's `add_source` takes it: a MapLibre spec dict
            for an image, a text anchor or a graticule; the display-CRS GeoDataFrame itself (a pyramids
            `FeatureCollection` is one) for the vector kinds, which the widget serialises to GeoJSON; or a
            `maplibre` `GeoJSONSource` for a cluster, which needs its clustering options. `None` alongside a
            `None` id.
        layer: The layer that carries the layer's own id — the one a switcher toggles and `remove_layer`
            addresses.
        extra_layers: Further layers drawn from the same source and owned by the same description, such as
            a graticule's degree labels. They follow `layer` and are removed with it.
        images: Pixels the layers refer to by name — an arrowhead, a pattern's tile. The page is given them before
            the layers.
        route: How the widget takes this drawing. :data:`STYLE_ROUTE` — the default, and what every MapLibre
            style layer answers with — means `add_source` then `add_layer`. :data:`CALL_ROUTE`'s `layer` is a
            caller's function, which is run on the widget. The other two are the kinds
            MapLibre does not draw as style layers at all: :data:`TERRAIN_ROUTE` adds the DEM source and
            turns terrain on with ``set_terrain``, and :data:`DECK_ROUTE`'s `layer` is a deck.gl JSON layer
            that the page composes into its one deck overlay — interleaved, and carrying the style layer it
            draws beneath, so its described position still reaches the page. A drawer says which route it
            built for, so the widget builder still adds whatever came back without knowing which drawer made
            it.

    Examples:
        - A graticule is one description drawing two MapLibre layers off one source — the lines, and the
          degree labels that follow them:
            ```python
            >>> from digitalearth.web import WebMap
            >>> drawn = WebMap().graticule(spacing=30)._renderer.drawn["Graticule"]
            >>> drawn.source_id, drawn.layer.id
            ('Graticule-src', 'Graticule')
            >>> [extra.id for extra in drawn.extra_layers]
            ['Graticule-label']

            ```
        - An annotation draws one layer and nothing follows it, so `extra_layers` is empty:
            ```python
            >>> from digitalearth.web import WebMap
            >>> m = WebMap().text(4.9, 52.4, "Amsterdam", name="amsterdam")
            >>> m._renderer.drawn["amsterdam"].extra_layers
            ()

            ```
    """

    source_id: str | None
    source_spec: Any
    layer: Any
    extra_layers: tuple[Any, ...] = field(default=())
    route: str = STYLE_ROUTE
    images: tuple[PageImages, ...] = field(default=())


#: The layer kinds this tier draws **from its description**. Names only, so what is drawable can be asked —
#: by a caller, and by the tier's own capability test — without importing every builder module behind them.
#: `drawer_for` resolves them to functions and is checked against this tuple, which keeps the two from
#: drifting.
#:
#: Every kind a builder records is here: the seam is closed (#296), and contours — the last kinds still
#: replayed from the queue — joined when they started recording under their own kind (review L3). A kind here
#: is built by its drawer and must not also be queued by its builder.
#:
#: **This is now every kind the tier declares.** A basemap, terrain, a point cloud and a glTF model were the
#: four that queued a closure and recorded no layer, which left them unaddressable by the layer management
#: order 23 added — `set_visible`, `move_layer` and `replace_layer` address a layer by its id, and these had
#: none. They are not MapLibre style layers, so each says how the widget takes it through
#: :attr:`DrawnLayer.route`: a basemap is a raster style layer after all, terrain turns terrain on, and the
#: two deck.gl kinds are composed into the page's one deck overlay.
#:
#: `deck_scatter` and `deck_polygons` joined the same way in #396: the big-data GPU routes used to accumulate
#: into one shared overlay slot with no layer recorded — so, like the four above before them, they could not
#: be addressed by id. They are described now, on the deck route, and `tiles_3d` is the one deck builder still
#: off the tree (its tileset streams from a URL rather than a feature frame this tier can serve).
DRAWN_KINDS: tuple[str, ...] = (
    "graticule",
    "nightshade",
    "text",
    "raster",
    "rgb",
    "hillshade",
    "image_overlay",
    "video_overlay",
    "points",
    "lines",
    "polygons",
    "choropleth",
    "bivariate_choropleth",
    "feature_charts",
    "gaussian_splats",
    "labels",
    "contours",
    "filled_contours",
    "vector_tiles",
    "heatmap",
    "clusters",
    "deck_scatter",
    "deck_polygons",
    "deck_arc",
    "deck_hexbin",
    "deck_grid",
    "deck_contours",
    "deck_cells",
    "deck_columns",
    "deck_trips",
    "streamlines",
    "extrusion",
    # Semantic 3-D city-model surfaces as a deck.gl SimpleMeshLayer built from the mesh its builder recorded
    # (CM-6) — the web sibling of the 3-D tier's `buildings`.
    "buildings",
    "basemap",
    "terrain",
    "point_cloud",
    "model",
    # A UGRID mesh's triangulated faces, drawn as a deck.gl PolygonLayer from the triangle rings its builder
    # reprojected and recorded (#547) — the web sibling of the static tripcolor / interactive trimesh renders.
    "mesh",
    "custom:maplibre",
)


#: Kinds this tier draws from their description alone, although the registry says they take data.
#:
#: The registry names what a kind *is* across all four tiers: `terrain` takes a raster because the 3-D tier
#: renders a surface from heights held in memory. MapLibre reads terrain from a **tile pyramid** and nothing
#: else, so `WebMap.terrain_tiles` encodes a DEM to tiles when it is given one and the layer then draws from
#: the tile-URL template its description carries. There is no figure source for a replacement to name, which
#: is why :func:`draws_from_description` — the question
#: :meth:`~digitalearth.web.core.base.WebMapBase.replace_layer` actually asks — starts here.
DESCRIPTION_ONLY_KINDS: frozenset[str] = frozenset({"terrain"})


#: The prop a layer whose pixels were written beside the page records the template under. A kind is not the
#: unit here: `raster` and `rgb` reach MapLibre either inline, as an image encoded from the band, or as a
#: reference to a pyramid/COG the builder wrote — and only the second draws from its description alone.
_TILED_PROP = "tiles"


def draws_from_description(layer: LayerSpec) -> bool:
    """Whether this tier draws `layer` without reading any source out of the figure.

    Args:
        layer: The layer's description.

    Returns:
        `True` when its drawer builds the layer from the description and nothing else — a `terrain` layer,
        whose heights are a tile pyramid rather than data (:data:`DESCRIPTION_ONLY_KINDS`), and a `raster` or
        `rgb` layer whose pixels were written beside the page and are addressed by ``tiles_url``. `False` for
        every layer whose drawer opens the figure's source, which is what has to name a `source_id`.

    Note:
        Asked of the layer, not of its kind, because the tiled routes are a *route* through two kinds that
        otherwise draw from data. Recording the caller's raster as the source of a layer nothing reads it for
        made the figure unwritable whenever that raster was an in-memory object (review R2-M13); recording
        none of it then needed this question to be asked per layer, or every tiled raster would have been
        refused as a replacement for itself.

    Examples:
        - A tiled raster carries its own pixels' address, so it needs no source:
            ```python
            >>> from digitalearth.base.spec import LayerSpec, Symbology
            >>> from digitalearth.web.render.renderer import draws_from_description
            >>> tiled = Symbology(props={"tiles": "xyz", "tiles_url": "acc/{z}/{x}/{y}.png"})
            >>> draws_from_description(LayerSpec("acc", "raster", symbology=tiled))
            True

            ```
        - An inline one is encoded from the band, which the drawer has to be handed:
            ```python
            >>> from digitalearth.base.spec import LayerSpec
            >>> from digitalearth.web.render.renderer import draws_from_description
            >>> draws_from_description(LayerSpec("acc", "raster", source_id="acc"))
            False

            ```
    """
    if layer.kind in DESCRIPTION_ONLY_KINDS:
        return True
    props = layer.symbology.props
    # A store or a file is read by its address, in the parts a viewer looks at.
    return any(props.get(key) is not None for key in (_TILED_PROP, "store", "file"))


#: The MapLibre layer ids a kind's drawer adds beside the layer's own, as suffixes of that id — a graticule's
#: degree labels, a cluster's counts and its loose points. MapLibre keeps one layer per id and drops the rest
#: with only a console error, so these ids are as taken as the layer's own: the map reserves them when it
#: allocates the id (review M5), and the drawers read their names from here rather than spelling them again.
DERIVED_SUFFIXES: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "graticule": ("-label",),
        "clusters": ("-count", "-unclustered"),
        "lines": ("-arrows",),
    }
)


def derived_ids(kind: str, layer_id: str) -> tuple[str, ...]:
    """Return the ids of the extra MapLibre layers a kind's drawer adds for one layer.

    Args:
        kind: The layer's kind.
        layer_id: The layer's own id.

    Returns:
        One id per extra layer, in the order the drawer adds them; empty for a kind that draws one layer.

    Examples:
        - A graticule labels its lines in a second layer, named after the first:
            ```python
            >>> from digitalearth.web.render.renderer import derived_ids
            >>> derived_ids("graticule", "grid")
            ('grid-label',)
            >>> derived_ids("points", "wells")
            ()

            ```
    """
    return tuple(f"{layer_id}{suffix}" for suffix in DERIVED_SUFFIXES.get(kind, ()))


#: Which declared visual channel each MapLibre paint property drives.
#:
#: The tier records a layer's style as MapLibre's own ``paint`` dict, because that is what
#: :func:`draw_vector` and its siblings rebuild the layer from and the rebuild must stay exact. That dict is
#: unreadable anywhere else, though: nothing but MapLibre knows that ``circle-radius`` is the marker size a
#: caller wrote as ``size=``. This table is that translation, and :func:`portable_encodings` applies it so a
#: layer says what it draws in :data:`~digitalearth.base.spec.encoding.CHANNELS` as well as in MapLibre's
#: spelling (#328).
#:
#: **What is deliberately absent.** ``fill-outline-color`` and ``text-halo-*`` drive no declared channel —
#: there is no stroke or halo channel — and ``text-size`` is the label size the tier renamed *away* from
#: ``size`` precisely because a glyph's size and a label's are not one thing. ``heatmap-radius`` is a kernel
#: width rather than a marker's size. Each would be over-claiming, so each is left to ``paint``, where it
#: already reads correctly.
#:
#: **``raster-opacity`` is here for a paint dict this tier's own builders never write.** ``field`` and
#: ``rgb_composite`` record ``props["opacity"]`` flat and their drawers compile the MapLibre property at draw
#: time, so the row matched nothing a builder produced and ``field(opacity=0.5)`` published no channel at all
#: (review R2-M12). The flat recording is read by :data:`FLAT_CHANNELS` now; the row stays because a
#: description written by hand — or a caller's own MapLibre layer — may carry the property itself, and when
#: it does this is still the channel it drives.
PAINT_CHANNELS: Mapping[str, str] = MappingProxyType(
    {
        "circle-color": "color",
        "circle-opacity": "opacity",
        "circle-radius": "size",
        "fill-color": "color",
        "fill-extrusion-color": "color",
        "fill-extrusion-height": "height",
        "fill-extrusion-opacity": "opacity",
        "fill-opacity": "opacity",
        "heatmap-opacity": "opacity",
        "line-color": "color",
        "line-opacity": "opacity",
        "line-width": "width",
        "raster-opacity": "opacity",
        "text-color": "color",
    }
)


#: Which flat property each of this tier's non-paint builders records a channel under.
#:
#: The raster builders compile their style at draw time rather than into a MapLibre ``paint`` dict — ``field``
#: and ``rgb_composite`` record ``props["opacity"]`` flat, and :func:`~digitalearth.web.builders.raster.draw_field`
#: turns it into ``raster-opacity`` — and ``graticule`` records the same way. So the ``raster-opacity`` row of
#: :data:`PAINT_CHANNELS` translated a key no builder ever writes, and an unambiguous ``field(opacity=0.5)``
#: published nothing at all while that row made the gap look covered (review R2-M12). This is the second
#: place a channel can be recorded, and it is read alongside the paint dict.
#:
#: Deliberately one row. ``text``'s ``color``, ``cluster``'s ``color``/``radius`` and ``labels``' halo are
#: each a *second* colour or width on a layer that already has one, so lifting them under the layer's own
#: ``color``/``size`` channel would say the layer is painted something it is not.
FLAT_CHANNELS: Mapping[str, str] = MappingProxyType({"opacity": "opacity"})


def portable_encodings(symbology: Symbology) -> dict[str, Encoding]:
    """Return the declared channels a web layer's recorded style says the **caller** asked for.

    Additive by construction: it reads what the builders already record and writes nothing back, so every
    drawer keeps rebuilding its layer from the paint dict it was given and the engine-exact redraw is
    untouched. What it produces is the *second* reading of the same style — the one another tier, and
    `to_backend()`, can act on.

    Both places this tier records style are read: MapLibre's ``paint`` dict (:data:`PAINT_CHANNELS`) and the
    flat properties the raster, graticule and basemap builders compile at draw time
    (:data:`FLAT_CHANNELS`) — and in both, only the keys the builder recorded the caller as having **named**
    (:func:`~digitalearth.base.ask.asked_style`). The paint dict is the *resolved* style: a builder writes
    ``circle-radius`` whether or not ``size=`` was passed, so reading it alone made an unstyled
    ``points(features)`` claim ``{'color': '#3388ff', 'opacity': 0.9, 'size': 5.0}`` as the caller's own
    style, against the interactive tier's ``{'size': 6.0}`` for the same call — two tiers publishing two sets
    of defaults into the one field `to_backend()` (order 33) will read as intent (review R-H2).

    **The record replaced a subtraction, and that is what changed.** Until #334 this filtered the resolved
    style against tables of measured defaults (``UNASKED_PAINT``/``UNASKED_PROPS``), keyed by the layer's
    kind. It worked in one direction only: a caller who asked for exactly their own builder's default —
    ``points(size=5.0)`` — was indistinguishable from one who asked for nothing, so that channel published
    nothing and a figure carried elsewhere was drawn at *that* tier's default; a kind with no row published
    its whole style, which is how a bare ``basemap()`` came to publish ``{'opacity': 1.0}``; and no row was
    tied to the default it mirrored. The record is exact in both directions, and it is **fail-closed** where
    a missing row was fail-open: a description that records no ask publishes no channel.

    Args:
        symbology: The layer's recorded style, as the builder wrote it — the resolved values, and the record
            of which keys the caller named.

    Returns:
        Channel name -> a **constant** :class:`~digitalearth.base.spec.encoding.Encoding`. A paint property
        MapLibre compiled into a data-driven expression carries a list rather than a value, so nothing is
        lifted from it here: inventing a constant from an expression would describe the layer wrongly.

        For a **colour** that is what the builder already published, which is what changed with order 24. A
        classified fill does not go unclaimed any more: `_color_expr` hands its
        :class:`~digitalearth.base.spec.scale.Scale` back to the builder, and the builder records
        ``Encoding.by_field("color", column, scale=scale)`` on the layer's symbology itself — the honest
        portable reading of a data-driven fill, and what a
        :class:`~digitalearth.base.spec.encoding.Guide` is hung on so a colour key belongs to its layer
        (DE-48). Recorded rather than lifted because a `Scale` is not something ``props`` can carry, and
        because :meth:`~digitalearth.base.spec.style.Symbology.merged_over` lays the recorded style *over*
        this one — so the two never compete for the channel.

        **A cluster's stepped ``circle-radius`` is still left alone, and the old reasoning is why.** It steps
        on ``point_count``, which MapLibre computes on the source and which is in no column of the caller's
        data, so there is no field an ``Encoding`` could name and no `Scale` the builder holds. The ``size``
        channel of a clustered layer is therefore genuinely unpublished, not merely unlifted.

    Examples:
        - A point layer publishes the channels its caller asked for, and only those:
            ```python
            >>> from digitalearth.base.spec import Symbology
            >>> from digitalearth.web.render.renderer import portable_encodings
            >>> paint = {"circle-radius": 7.0, "circle-opacity": 0.5, "circle-color": "#f00"}
            >>> asked = ["circle-radius", "circle-opacity", "circle-color"]
            >>> lifted = portable_encodings(Symbology(props={"paint": paint, "asked": asked}))
            >>> sorted(lifted), lifted["size"].resolve()
            (['color', 'opacity', 'size'], 7.0)

            ```
        - The same paint as `points()` writes it when nobody styled the layer publishes nothing at all,
          because nothing is recorded as asked for:
            ```python
            >>> from digitalearth.base.spec import Symbology
            >>> from digitalearth.web.render.renderer import portable_encodings
            >>> unstyled = {"circle-radius": 5.0, "circle-opacity": 0.9, "circle-color": "#3388ff"}
            >>> sorted(portable_encodings(Symbology(props={"paint": unstyled})))
            []

            ```
        - And a caller who asks for exactly that same default publishes it, which is the whole of what #334
          closed — no reading of the resolved style alone could tell these two apart:
            ```python
            >>> from digitalearth.base.spec import Symbology
            >>> from digitalearth.web.render.renderer import portable_encodings
            >>> paint = {"circle-radius": 5.0, "circle-opacity": 0.9, "circle-color": "#3388ff"}
            >>> lifted = portable_encodings(
            ...     Symbology(props={"paint": paint, "asked": ["circle-radius"]})
            ... )
            >>> sorted(lifted), lifted["size"].resolve()
            (['size'], 5.0)

            ```
        - A raster records its opacity flat rather than in a paint dict, and it is read there too:
            ```python
            >>> from digitalearth.base.spec import Symbology
            >>> from digitalearth.web.render.renderer import portable_encodings
            >>> field = {"cmap": "viridis", "vmin": 0.0, "vmax": 1.0, "opacity": 0.5, "band": 1}
            >>> recorded = Symbology(props=dict(field, asked=["opacity"]))
            >>> portable_encodings(recorded)["opacity"].resolve()
            0.5

            ```
        - A classified fill is an expression, so *this* function claims nothing from it — the builder
          recorded the channel itself, and what it recorded is not a constant:
            ```python
            >>> from digitalearth.base.spec import Symbology
            >>> from digitalearth.web.render.renderer import portable_encodings
            >>> expression = ("step", ("get", "pop"), "#440154", 5.0, "#fde725")
            >>> painted = Symbology(props={"paint": {"fill-color": expression}, "asked": ["fill-color"]})
            >>> sorted(portable_encodings(painted))
            []

            ```
        - And what the builder recorded survives the merge, because the recorded style is laid over the
          lifted one — so the layer's colour is the field it varies with, not a colour invented from the
          expression:
            ```python
            >>> from digitalearth.base.spec import Encoding, Scale, Symbology
            >>> from digitalearth.web.render.renderer import portable_encodings
            >>> recorded = Symbology(
            ...     encodings={"color": Encoding.by_field("color", "pop", scale=Scale.from_limits(1, 9))},
            ...     props={"paint": {"fill-color": ("step", ("get", "pop"))}, "asked": ["fill-color"]},
            ... )
            >>> merged = recorded.merged_over(Symbology(encodings=portable_encodings(recorded)))
            >>> merged.encoding("color").field, merged.encoding("color").is_constant
            ('pop', False)

            ```
    """
    props = dict(symbology.props)
    asked = asked_style(props)
    lifted = asked_constants(props, FLAT_CHANNELS, asked)
    paint = props.get("paint")
    if isinstance(paint, dict):
        lifted.update(asked_constants(paint, PAINT_CHANNELS, asked))
    return lifted


def _show(drawn: DrawnLayer, visible: bool) -> None:
    """Set `layout.visibility` on every MapLibre layer one drawing holds.

    Args:
        drawn: What a drawer produced — its own layer and the extra layers the same description owns.
        visible: Whether they are drawn.

    Note:
        A caller's own layer may be a plain MapLibre spec dict rather than a `Layer`, so both shapes are
        set; a callable ``apply(widget)`` wires its own layers, has no layout to reach, and is left alone.
        The layout is replaced rather than edited in place, so a recorded mapping is never written through.

        A deck.gl layer is the one drawing with no MapLibre `layout` at all — it is deck's own JSON, read by
        deck and not by MapLibre — and it carries its own ``visible`` property instead. Writing a `layout`
        into it would put a key deck.gl does not read into the page and leave the layer drawn.
    """
    if drawn.route == DECK_ROUTE:
        drawn.layer["visible"] = bool(visible)
        return
    value = "visible" if visible else "none"
    for layer in (drawn.layer, *drawn.extra_layers):
        if isinstance(layer, dict):
            layer["layout"] = {**(layer.get("layout") or {}), "visibility": value}
        elif layer is not None and hasattr(layer, "layout"):
            layer.layout = {**(layer.layout or {}), "visibility": value}


def zoom_limits(drawn: DrawnLayer, zooms: Any) -> list[tuple[str, float, float]]:
    """Return the zoom levels every MapLibre layer of one drawing is shown between.

    They are for the page to set, and are not written into the layers: a layer a caller handed to `add_layer` is theirs,
    and py-maplibregl's own holds whole levels only.

    Args:
        drawn: What a drawer produced — its own layer and the extra layers the same description owns.
        zooms: `(lowest, highest)`, either of them `None` to leave that end as the layer has it.

    Returns:
        `(layer id, lowest, highest)` for each layer.
    """
    lowest, highest = zooms
    limits = []
    for layer in (drawn.layer, *drawn.extra_layers):
        spec = layer if isinstance(layer, dict) else layer.to_dict()
        low = spec.get("minzoom", 0) if lowest is None else lowest
        high = spec.get("maxzoom", 24) if highest is None else highest
        limits.append((spec["id"], low, high))
    return limits


def _layout_of(layer: Any) -> Mapping[str, Any]:
    """Return the MapLibre `layout` one drawn layer carries, in whichever shape it was built.

    Args:
        layer: A `Layer`, a plain MapLibre spec dict, or a callable that wires its own layers.

    Returns:
        The layout, or an empty mapping for a layer that has none to read.
    """
    layout = (
        layer.get("layout")
        if isinstance(layer, dict)
        else getattr(layer, "layout", None)
    )
    return layout or {}


def shown(drawn: DrawnLayer) -> bool:
    """Whether every MapLibre layer one drawing holds is currently drawn.

    Public because the widget builder asks it too: a terrain drawing is hidden by **not making** the
    ``setTerrain`` call, which is a decision at application time rather than a property on a layer object
    (:meth:`~digitalearth.web.core.base.WebMapBase._apply_drawn`).

    Args:
        drawn: What a drawer produced — its own layer and the extra layers the same description owns.

    Returns:
        `False` as soon as one of them carries ``layout.visibility == "none"``, or — for a deck.gl layer,
        whose visibility is deck's own ``visible`` property rather than a MapLibre layout — when that
        property is off. A layer with neither to read (a callable ``apply(widget)`` wiring its own layers)
        cannot be hidden, so it is never reported hidden, which is the carve-out :func:`_show` also makes.
    """
    if drawn.route == DECK_ROUTE:
        return bool(drawn.layer.get("visible", True))
    return all(
        _layout_of(layer).get("visibility") != "none"
        for layer in (drawn.layer, *drawn.extra_layers)
        if layer is not None
    )


def _relaid(segment: Any, wanted: Any, marker: type) -> list:
    """Return one band of the queue with its described markers replaced by `wanted`, in order.

    Everything that is not a marker keeps its place, because a closure is not addressed by a layer id and a
    reorder has nothing to say about where it goes. The markers are laid into the slots markers already
    occupied; when there are fewer markers than slots the extra slots close up, and when there are more the
    remainder is appended — which is where :meth:`~digitalearth.web.core.base.WebMapBase._queue_in_band` puts a
    layer a builder has just drawn.

    Args:
        segment: The band's queue entries, in order.
        wanted: The markers the band should hold afterwards, in draw order.
        marker: The described-layer marker class, passed in because it belongs to the module that defines the
            queue rather than to this one.

    Returns:
        The band's new entries.

    Examples:
        - A closure keeps its place while the markers around it are reordered:
            ```python
            >>> from dataclasses import dataclass
            >>> from digitalearth.web.render.renderer import _relaid
            >>> @dataclass
            ... class Mark:
            ...     layer_id: str
            >>> _relaid([Mark("a"), "tiles", Mark("b")], [Mark("b"), Mark("a")], Mark)
            [Mark(layer_id='b'), 'tiles', Mark(layer_id='a')]

            ```
        - A layer the tree no longer holds gives its slot up:
            ```python
            >>> from dataclasses import dataclass
            >>> from digitalearth.web.render.renderer import _relaid
            >>> @dataclass
            ... class Mark:
            ...     layer_id: str
            >>> _relaid([Mark("a"), Mark("b")], [Mark("b")], Mark)
            [Mark(layer_id='b')]

            ```
    """
    remaining = list(wanted)
    relaid = []
    for entry in segment:
        if not isinstance(entry, marker):
            relaid.append(entry)
        elif remaining:
            relaid.append(remaining.pop(0))
    relaid.extend(remaining)
    return relaid


def _custom_drawer() -> Any:
    """Return the drawer for a caller's own MapLibre layer.

    Resolved through a function so the drawer table stays a table of names: `draw_custom` lives beside the
    map that holds the objects, in :mod:`digitalearth.web.core.base`, rather than in a builder module.

    Returns:
        The drawer.
    """
    from digitalearth.web.core.base import draw_custom

    return draw_custom


def drawer_for(kind: str) -> Any:
    """Return the function that draws one kind of layer in this tier.

    Args:
        kind: A registered layer kind.

    Returns:
        A callable ``draw(web_map, data, layer) -> DrawnLayer | None``, where `data` is the layer's
        opened source (or `None` for a layer drawn from no source, such as a graticule) and `layer` is its
        `LayerSpec`. `None` comes back for a layer the drawer declined to draw — the same shape the 3-D
        tier's drawers answer in, so the two renderers stay readable against each other.

    Raises:
        KeyError: when this tier does not draw `kind`, naming the kinds it does and, when the tier
            declared one, the reason it does not draw this one; or when the drawer table and `DRAWN_KINDS`
            disagree, which is a defect in this module rather than in the caller.

    Examples:
        - Kinds that differ only in what they mean share the drawer that draws them, because on this tier
          they are one GeoJSON source and one typed layer:
            ```python
            >>> from digitalearth.web.render.renderer import drawer_for
            >>> drawer_for("points").__name__, drawer_for("polygons").__name__
            ('draw_vector', 'draw_vector')
            >>> drawer_for("raster").__name__
            'draw_field'

            ```
        - A kind this tier deliberately does not have is refused with the reason it declared, so the
          caller is told what to do instead rather than only that the kind is missing:
            ```python
            >>> from digitalearth.web.render.renderer import drawer_for
            >>> drawer_for("vectors")  # doctest: +ELLIPSIS
            Traceback (most recent call last):
                ...
            KeyError: "the web tier does not draw 'vectors' layers ...

            ```
        - A kind the tier neither draws nor decided against carries no reason, because it declared none:
            ```python
            >>> from digitalearth.web.render.renderer import drawer_for
            >>> drawer_for("volume")  # doctest: +ELLIPSIS
            Traceback (most recent call last):
                ...
            KeyError: "the web tier does not draw 'volume' layers; it draws [...]"

            ```
    """
    # Before the imports: the point of naming the kinds separately is that what is drawable can be asked
    # without loading every builder behind them.
    if kind not in DRAWN_KINDS:
        # The reason is the tier's own, read from the declaration rather than written again here: a kind
        # this tier decided against — a mesh, a u/v field — says why in `absent`, and a caller who reaches
        # the refusal needs that sentence more than the list of kinds (#294).
        reason = CAPABILITIES.reason(kind)
        raise KeyError(
            f"the web tier does not draw {kind!r} layers"
            + (f" — {reason}" if reason else "")
            + f"; it draws {sorted(DRAWN_KINDS)}"
        )
    # Imported here rather than at module level: every builder module imports the map, so a module-level
    # import would close a cycle, and a map that draws nothing should not pay for loading all of them.
    from digitalearth.web.builders import (
        bigdata,
        cells,
        flow,
        mesh,
        raster,
        splats,
        symbols,
        threed,
        vector,
    )
    from digitalearth.web.decoration import decoration

    drawers = {
        "graticule": decoration.draw_graticule,
        "nightshade": decoration.draw_nightshade,
        "text": decoration.draw_text,
        "raster": raster.draw_field,
        "rgb": raster.draw_rgb_composite,
        # Shaded relief: a `raster-dem` source and a native `hillshade` style layer, flat (no camera tilt),
        # unlike `terrain`'s drape.
        "hillshade": raster.draw_hillshade,
        # An external georeferenced image draped on four corners — the `image` source the field/composite
        # rasters use, for a URL the caller supplies.
        "image_overlay": raster.draw_image_overlay,
        "video_overlay": raster.draw_video_overlay,
        "points": vector.draw_vector,
        "lines": vector.draw_vector,
        "polygons": vector.draw_vector,
        "choropleth": vector.draw_vector,
        "bivariate_choropleth": vector.draw_vector,
        "feature_charts": symbols.draw_feature_charts,
        "gaussian_splats": splats.draw_gaussian_splats,
        "labels": vector.draw_vector,
        # A traced contour is a GeoJSON source and one line or fill layer, recorded with its paint like
        # the vector kinds above, so the same drawer rebuilds it.
        "contours": vector.draw_vector,
        "filled_contours": vector.draw_vector,
        # An MVT tile set: a `vector` source and one typed style layer, built from its description like a
        # basemap, since the source is the tile URL rather than a feature collection in the figure.
        "vector_tiles": vector.draw_vector_tiles,
        "heatmap": bigdata.draw_heatmap,
        "clusters": bigdata.draw_clusters,
        # The big-data GPU routes, described since #396: one drawer for both, since both are a deck.gl
        # GeoJsonLayer rebuilt from the template their builder recorded (the way `draw_vector` serves the
        # vector kinds).
        "deck_scatter": bigdata.draw_deck_geojson,
        "deck_polygons": bigdata.draw_deck_geojson,
        # Origin→destination arcs and hexagon binning — deck.gl ArcLayer / HexagonLayer rebuilt from a row
        # array their builder's template addresses with `@@=` accessors (not GeoJSON like the pair above).
        "deck_arc": bigdata.draw_deck_arc,
        "deck_hexbin": bigdata.draw_deck_aggregate,
        "deck_grid": bigdata.draw_deck_aggregate,
        "deck_contours": bigdata.draw_deck_aggregate,
        "deck_cells": cells.draw_deck_cells,
        "deck_columns": cells.draw_deck_columns,
        # Time-stamped trajectories as a deck.gl TripsLayer, rebuilt from a row array (one path + timestamps per
        # line) the builder's template addresses with `@@=` accessors — animated by the page's currentTime clock.
        "deck_trips": bigdata.draw_deck_trips,
        # Paths traced through a u/v field, played by a clock of the page's own.
        "streamlines": flow.draw_streamlines,
        "extrusion": threed.draw_extruded_polygons,
        "buildings": threed.draw_buildings,
        # The four that used to queue their own closure and record nothing. Each draws through a route of
        # its own because none of them is an ordinary MapLibre style layer — bar the basemap, which is one.
        "basemap": decoration.draw_tiles,
        "terrain": threed.draw_terrain,
        "point_cloud": threed.draw_point_cloud,
        "model": threed.draw_model,
        # A UGRID mesh's faces as a deck.gl PolygonLayer, rebuilt from the triangle rings its builder recorded.
        "mesh": mesh.draw_trimesh,
        "custom:maplibre": _custom_drawer(),
    }
    # The two lists are one list said twice, and drift either way is a defect: a kind in `drawers` and not
    # in `DRAWN_KINDS` would be refused with a message that is false, and one in `DRAWN_KINDS` with no
    # drawer would raise a bare `KeyError` where the message belongs.
    if set(drawers) != set(DRAWN_KINDS):
        raise KeyError(
            f"the web tier's drawer table and DRAWN_KINDS disagree: "
            f"{sorted(set(drawers).symmetric_difference(DRAWN_KINDS))}"
        )
    return drawers[kind]


def required_props(layer: LayerSpec, *names: str) -> dict:
    """Return a layer's symbology props, checking the ones its drawer needs are present.

    A `LayerSpec` can reach a drawer without them: built by hand, or loaded from a figure an older version
    wrote before this tier recorded what it draws. The dict lookup would then raise a bare `KeyError` naming
    a MapLibre key, far from the layer that is actually malformed.

    Args:
        layer: The layer being drawn.
        *names: The props its drawer reads.

    Returns:
        The props, as a plain dict of the shapes MapLibre's JSON takes: every sequence a list and every
        mapping a fresh plain dict, however nested. A description freezes its sequences to tuples so it can
        be compared and hashed; handed to MapLibre as they are, those tuples reached the drawn layers, and
        `WebMap.layers[i].paint["circle-color"]` read `('interpolate', ('linear',), ...)` where it had read
        a list (review L5). Thawed here, once, so no drawer can forget to — and the recorded mappings are
        copied rather than handed out, so a drawer never writes through to the description.

    Raises:
        ValueError: naming the layer, its kind and what is missing.

    Examples:
        - The props a drawer asked for come back as a plain dict it can read:
            ```python
            >>> from digitalearth.base.spec import LayerSpec, Symbology
            >>> from digitalearth.web.render.renderer import required_props
            >>> wells = LayerSpec(
            ...     "wells",
            ...     "points",
            ...     symbology=Symbology(
            ...         props={"maplibre_type": "circle", "paint": {"circle-color": "#cc4444"}}
            ...     ),
            ... )
            >>> required_props(wells, "maplibre_type", "paint")["paint"]
            {'circle-color': '#cc4444'}

            ```
        - A description carrying none of them is refused by layer, not by MapLibre key:
            ```python
            >>> from digitalearth.base.spec import LayerSpec
            >>> from digitalearth.web.render.renderer import required_props
            >>> try:
            ...     required_props(LayerSpec("wells", "points"), "paint")
            ... except ValueError as error:
            ...     print(str(error).split(".")[0])
            layer 'wells' (points) cannot be drawn by the web tier: its symbology records none of ['paint']

            ```
    """
    props: dict = thawed_value(dict(layer.symbology.props))
    missing = [name for name in names if name not in props]
    if missing:
        raise ValueError(
            f"layer {layer.id!r} ({layer.kind}) cannot be drawn by the web tier: its symbology records "
            f"none of {missing}. A layer is drawn from what its builder recorded, so a description built "
            f"by hand — or loaded from a figure written before this tier recorded its styling — has to "
            f"carry them."
        )
    return props


#: The style props each kind's web drawer requires but a figure another tier described does not carry. These
#: are filled *under* a layer's own props (which always win) only when absent, so a same-tier figure — whose
#: builder recorded them all — is untouched, while a foreign one draws here with this tier's defaults (U-6
#: cross-tier). ``vmin``/``vmax`` ``None`` auto-scale from the data; the MapLibre type and a plain colour match
#: the layer's kind.
_FOREIGN_RASTER_DEFAULTS: Mapping[str, Any] = MappingProxyType(
    {"cmap": "viridis", "vmin": None, "vmax": None, "opacity": 1.0}
)
_FOREIGN_VECTOR_DEFAULTS: Mapping[str, Mapping[str, Any]] = MappingProxyType(
    {
        "points": {
            "maplibre_type": "circle",
            "paint": {"circle-color": "#3388ff", "circle-radius": 5},
        },
        "lines": {
            "maplibre_type": "line",
            "paint": {"line-color": "#3388ff", "line-width": 2},
        },
        "polygons": {
            "maplibre_type": "fill",
            "paint": {"fill-color": "#3388ff", "fill-opacity": 0.5},
        },
    }
)


def _foreign_defaults(kind: str) -> Mapping[str, Any]:
    """Return this tier's fill-in style props for a foreign layer of ``kind`` (empty for a kind with none)."""
    if kind == "raster":
        return _FOREIGN_RASTER_DEFAULTS
    return _FOREIGN_VECTOR_DEFAULTS.get(kind, {})


def _foreign_text(
    layer: LayerSpec, props: Mapping[str, Any], figure: FigureSpec
) -> Mapping[str, Any]:
    """Return what this tier's drawer needs of a `text` or a `labels` layer that another tier described.

    Args:
        layer: The layer.
        props: Its recorded properties.
        figure: The figure it is in, whose view says what an interactive map's older figures measure a place in.

    Returns:
        The properties to fill in; empty when the layer is one of this tier's, or says too little to be drawn.
    """
    if layer.kind == "text":
        place = {}
        if props.get("lon") is None and props.get("x") is not None:
            lon, lat, crs = text_place(layer, props, drawn_in=figure.panels[0].view.crs)
            place = {"lon": lon, "lat": lat, "crs": crs}
        return {**text_style({**drawn_style(props), **props}), **place}
    if "paint" in props or props.get("column") is None:
        return {}
    look = text_style(props)
    layout = {
        "text-field": ["get", props["column"]],
        "text-size": look["text_size"],
        "text-allow-overlap": False,
    }
    if props.get("offset") is not None:
        layout["text-offset"] = list(props["offset"])
    return {
        "maplibre_type": "symbol",
        "layout": layout,
        "paint": {
            "text-color": look["color"],
            "text-halo-color": look["halo_color"],
            "text-halo-width": look["halo_width"],
        },
    }


def hydrate_foreign_props(figure: FigureSpec) -> FigureSpec:
    """Fill the per-layer style props this tier's drawers require but a foreign figure does not carry.

    A figure another tier described carries each layer's kind, source and portable encoding, but not the web
    tier's resolved style (``cmap``/``vmin``/``vmax``/``opacity`` for a raster, ``maplibre_type``/``paint`` for
    a vector), so its drawer would refuse it at :func:`required_props`. This fills those from the tier's own
    defaults for any layer missing them, so a foreign figure draws here (U-6 cross-tier). A same-tier figure
    already records them, so each ``missing`` set is empty and the figure is returned unchanged.

    A ``choropleth`` is left as it is: its paint is worked out from the data, which
    :meth:`~digitalearth.web.core.base.WebMapBase.draw_figure` has done next.

    Args:
        figure: The figure about to be drawn on this tier.

    Returns:
        The figure with each foreign layer's missing web props filled; the same object when nothing was
        missing.
    """
    tree = figure.layers
    changed = False
    for layer in figure.layers:
        current = dict(layer.symbology.props)
        if layer.kind in ("text", "labels"):
            defaults = _foreign_text(layer, current, figure)
        else:
            defaults = _foreign_defaults(layer.kind)
        if not defaults:
            continue
        # Fill a key that is absent, or one recorded as ``None`` whose default is a real value: another tier's
        # raster records ``cmap=None`` when it chose none (auto), which this tier cannot colour with, so that
        # ``None`` is treated as "not carried". A default that is itself ``None`` (``vmin``/``vmax``) does not
        # overwrite a present ``None`` — the drawer auto-scales from it — so a figure is never re-hydrated.
        fill = {
            name: value
            for name, value in defaults.items()
            if name not in current or (value is not None and current[name] is None)
        }
        if not fill:
            continue
        symbology = replace(layer.symbology, props={**current, **fill})
        tree = tree.replace(replace(layer, symbology=symbology))
        changed = True
    return replace(figure, layers=tree) if changed else figure


class Renderer:
    """Draws a figure's layers onto a MapLibre widget, and reconciles one figure with another.

    Attributes:
        drawn: Layer id to the MapLibre objects drawn for it, in draw order.

    Examples:
        - A map's renderer holds what it drew, keyed by the same ids
          :attr:`~digitalearth.web.core.base.WebMapBase.layer_ids` lists:
            ```python
            >>> from digitalearth.web import WebMap
            >>> m = WebMap().text(4.9, 52.4, "Amsterdam", name="amsterdam")
            >>> sorted(m._renderer.drawn)
            ['amsterdam']
            >>> m._renderer.drawn["amsterdam"].source_id
            'amsterdam-src'

            ```
        - What it holds is in the order the layers were drawn, which is the order the widget adds them:
            ```python
            >>> from digitalearth.web import WebMap
            >>> m = WebMap().text(4.9, 52.4, "Amsterdam", name="ams").text(2.35, 48.86, "Paris", name="par")
            >>> list(m._renderer.drawn)
            ['ams', 'par']

            ```
    """

    def __init__(self, web_map: Any) -> None:
        """Bind the renderer to the map whose widget it draws on.

        Args:
            web_map: The `WebMap` this renderer serves. Held rather than passed per call, because a drawer
                reads the map's own helpers — the id allocator, the skip log, the lon/lat framing.
        """
        self._map = web_map
        self._drawn: dict = {}

    @property
    def drawn(self) -> Mapping[str, Any]:
        """What has been drawn, by layer id.

        Returns:
            Layer id to the `DrawnLayer` its drawer produced — the source, the layer, and whatever extra
            layers the same description owns — in the order the layers were drawn. A copy, so writing to it
            does not change what the map draws.
        """
        return dict(self._drawn)

    def draw_layer(
        self, figure: FigureSpec, layer_id: str, *, opened: Any = None
    ) -> Any:
        """Draw one of a figure's layers and record what it produced.

        Args:
            figure: The figure holding the layer and its source.
            layer_id: Which layer to draw.
            opened: The layer's source as the builder that recorded it already holds it — placed in the
                display CRS — so the first draw does not read and warp the same data a second time (review
                M8). The figure still records the caller's own data; a drawer places whatever it is given,
                and placing data already in the display CRS costs nothing, so both paths draw one image.
                `None` opens the recorded source, which is how every redraw from a figure reaches it.

        Returns:
            The `DrawnLayer` the drawer produced, or `None` for a layer it declined to draw — an
            unplaceable raster, a custom object this process does not hold. A declined layer is not
            recorded in :attr:`drawn`.

            A layer the figure describes as not drawn is drawn **hidden** rather than skipped, so it is in
            :attr:`drawn` and :meth:`set_visible` can bring it back. "Not drawn" is the tree's answer, not
            the layer's own flag: a layer switched on inside a group that is hidden is hidden too (review
            M4).

        Raises:
            KeyError: when no layer has that id, or the tier has no drawer for its kind.
            ValueError: when the layer's description does not carry the props its drawer reads (see
                :func:`required_props`).
            OffLimbError: when the map is `strict` and the drawer found nothing it could place; a map that
                is not `strict` gets `None` back and a warning instead.

        Note:
            What the drawer notes of the layer's extent is filed under the layer's id on the map, which
            rebuilds the extent it frames on from these when a layer goes. It is filed only for a layer that
            was drawn, and apart from what a builder noted before the drawer ran: those notes are still
            waiting for the builder's own layer afterwards, whether the drawer drew, declined or raised.

        Examples:
            - Draw a layer again from the map's own figure, and read what the drawer produced:
                ```python
                >>> import geopandas as gpd
                >>> from shapely.geometry import Point
                >>> from digitalearth.web import WebMap
                >>> wells = gpd.GeoDataFrame(geometry=[Point(4.9, 52.4), Point(5.9, 53.4)], crs=4326)
                >>> m = WebMap().points(wells, name="wells")
                >>> drawn = m._renderer.draw_layer(m.figure_spec, "wells")
                >>> drawn.source_id, drawn.layer.id, len(drawn.source_spec)
                ('wells-src', 'wells', 2)

                ```
            - The extent the drawer noted is filed under the layer:
                ```python
                >>> import geopandas as gpd
                >>> from shapely.geometry import Point
                >>> from digitalearth.web import WebMap
                >>> wells = gpd.GeoDataFrame(geometry=[Point(4.9, 52.4), Point(5.9, 53.4)], crs=4326)
                >>> m = WebMap().points(wells, name="wells")
                >>> m._renderer.draw_layer(m.figure_spec, "wells").layer.id
                'wells'
                >>> m._layer_extents
                {'wells': [4.9, 52.4, 5.9, 53.4]}

                ```
            - An id the figure does not hold is refused, naming the layers it does:
                ```python
                >>> from digitalearth.web import WebMap
                >>> m = WebMap().text(4.9, 52.4, "Amsterdam", name="amsterdam")
                >>> m._renderer.draw_layer(m.figure_spec, "paris")
                Traceback (most recent call last):
                    ...
                KeyError: "no layer 'paris' in this tree; layers are ['amsterdam']"

                ```
        """
        layer = figure.layers.get(layer_id)
        data = self._source_object(figure, layer) if opened is None else opened
        # What the drawer notes of the layer's extent is kept apart from what a builder noted before it, and
        # is filed under the layer only when the layer was drawn: the map rebuilds the extent it frames on
        # from these when a layer goes.
        web_map = self._map
        pending, web_map._noted_extent = web_map._noted_extent, None
        try:
            drawn = drawer_for(layer.kind)(web_map, data, layer)
            noted = web_map._noted_extent
        finally:
            web_map._noted_extent = pending
        if drawn is None:
            return None
        if noted is not None:
            web_map._layer_extents[layer_id] = noted
        if not figure.layers.is_visible(layer_id):
            # Applied here rather than trusted to each drawer: the text, heatmap, cluster and extrusion
            # drawers built their layers visible whatever the description said, because their builders
            # never ask for a hidden one — but a figure read back, or reconciled by `apply`, can (M4).
            #
            # Asked of the tree rather than of `layer.visible`: the tree's answer is the layer's own flag
            # *and* its group not being hidden, and a layer hidden by its group — a switcher's whole
            # "Observations" row turned off — drew visible here while the static and 3-D tiers drew it
            # hidden. Three tiers, three answers to one question (review M4).
            _show(drawn, False)
        self._drawn[layer_id] = drawn
        return drawn

    @staticmethod
    def _source_object(figure: FigureSpec, layer: LayerSpec) -> Any:
        """Return the object a layer draws, or `None` when it draws from no source.

        Args:
            figure: The figure holding the sources.
            layer: The layer being drawn.

        Returns:
            The opened source — a pyramids dataset, a GeoDataFrame, an array — or `None` for a layer drawn
            from nothing, such as a graticule.
        """
        if layer.source_id is None:
            return None
        return figure.sources[layer.source_id].open()

    def apply(
        self, before: FigureSpec, after: FigureSpec, *, must_draw: str | None = None
    ) -> None:
        """Bring what the page is built from one figure to another, or leave it as it was.

        **It reaches the queue, since order 23.** The widget is built by replaying `WebMap._queued`, and only
        the builders and `remove_layer` wrote that list: `apply` reconciled :attr:`drawn` and nothing a viewer
        would see, so a layer it added was never queued and never appeared, and one it removed stayed on the
        page (review M1). :meth:`_arrange` brings the queue to `after`'s layers, in `after`'s draw order, so a
        removed layer leaves the page, an added one enters it, and a moved one changes what MapLibre draws on
        top.

        The figure the map *reports* is still the map's own:
        :meth:`~digitalearth.web.core.base.WebMapBase._change` installs that once this has returned, so a figure
        this refuses is never one the map describes.

        Reconciling is not atomic — the layers are drawn one after another — so anything that stops it
        partway has already drawn the ones before it. Everything drawn in the attempt is therefore rolled
        back before it is re-raised: a figure this declines leaves the record **and the queue** as it found
        them, which is the contract the shared renderer conformance suite states for all four tiers.
        "Anything" is meant — the rollback catches `BaseException`, so a `KeyboardInterrupt`
        mid-reconcile puts both back exactly as an error does (review N2). The extent each layer noted goes
        back with them: a layer drawn again before another was refused is filed the extent of the data it
        still draws.

        Args:
            before: The figure the record currently holds.
            after: The figure it should hold.
            must_draw: A layer the change is for. Its drawer may skip data it cannot place, with a warning; the
                record then goes back to what it was, instead of losing the layer.

        Raises:
            LayerSkippedError: when `must_draw` was skipped. The record is rolled back first, as for the others.
            KeyError: when a layer names a kind this tier does not draw. The record is rolled back first, as
                it is for the two below.
            ValueError: when a layer's description does not carry what its drawer needs.
            OffLimbError: when the map is `strict` and a layer cannot be placed.

        Note:
            Unlike the 3-D tier, no engine object is mutated in place: MapLibre's widget is rebuilt on every
            render, from the queue. The failure modes the record must still avoid are the 3-D tier's, which is
            why the order below matches that tier's — removals first, then data changes, then styling, then
            additions.

        Examples:
            - Bring the record and the page to a figure without one of the layers:
                ```python
                >>> from digitalearth.web import WebMap
                >>> m = WebMap().text(4.9, 52.4, "Amsterdam", name="amsterdam").text(2.35, 48.86, "Paris", name="paris")
                >>> m._renderer.apply(m.figure_spec, m._figure_with(m._layer_tree.remove("paris")))
                >>> sorted(m._renderer.drawn), len(m.layers)
                (['amsterdam'], 1)

                ```
            - A figure with a layer this tier does not draw is refused, and the record is left as it was:
                ```python
                >>> from dataclasses import replace
                >>> from digitalearth.base.spec import LayerSpec
                >>> from digitalearth.web import WebMap
                >>> m = WebMap().text(4.9, 52.4, "Amsterdam", name="amsterdam")
                >>> before = m.figure_spec
                >>> after = replace(before, layers=before.layers.add(LayerSpec("cube", "volume")))
                >>> m._renderer.apply(before, after)  # doctest: +ELLIPSIS
                Traceback (most recent call last):
                    ...
                KeyError: "the web tier does not draw 'volume' layers; it draws [...
                >>> sorted(m._renderer.drawn), len(m.layers)
                (['amsterdam'], 1)

                ```
            - A layer drawn again before the refusal gets back the extent of the data it still draws:
                ```python
                >>> from dataclasses import replace
                >>> import geopandas as gpd
                >>> from shapely.geometry import Point
                >>> from digitalearth.base.spec import LayerSpec
                >>> from digitalearth.web import WebMap
                >>> near = gpd.GeoDataFrame(geometry=[Point(0, 0), Point(1, 1)], crs=4326)
                >>> far = gpd.GeoDataFrame(geometry=[Point(100, 40), Point(101, 41)], crs=4326)
                >>> m = WebMap().points(near, name="same")
                >>> figure = WebMap().points(far, name="same").figure_spec
                >>> after = replace(figure, layers=figure.layers.add(LayerSpec("cube", "volume")))
                >>> m._renderer.apply(m.figure_spec, after)  # doctest: +ELLIPSIS
                Traceback (most recent call last):
                    ...
                KeyError: "the web tier does not draw 'volume' layers; it draws [...
                >>> m._layer_extents
                {'same': [0.0, 0.0, 1.0, 1.0]}

                ```

        See Also:
            digitalearth.web.core.base.WebMapBase._change: installs the description once this has returned.
        """
        # `apply` is not atomic: it draws layer by layer, so a refusal on the third layer has already
        # drawn the first two. Rolling back only the caller's description would leave this record holding
        # layers no figure owns — the same defect the 3-D tier fixed in its own `_change`, found here by
        # the shared conformance contract (#305).
        held = dict(self._drawn)
        queued = list(self._map._queued)
        bands = self._band_counts()
        extents = dict(self._map._layer_extents)
        try:
            self._reconcile(before, after)
            if must_draw is not None and must_draw not in self._drawn:
                raise LayerSkippedError(must_draw)
            # Inside the `try`, so the queue's restore below is a live path rather than a comment about one:
            # the arrangement writes the list and the three counts in two steps, and anything that stops it
            # between them would leave a count addressing a slot the list no longer has.
            self._arrange(after)
        except BaseException:
            # `BaseException`, the same class the static tier catches: what the record must survive is a
            # change stopping part-way, and a `KeyboardInterrupt` stops it exactly as an error does. Three
            # tiers signing one contract with two answers to "what is a refusal" is the drift (review N2).
            self._drawn = held
            self._map._queued[:] = queued
            self._set_band_counts(bands)
            # The extent each layer noted goes back with what was drawn for it.
            self._map._layer_extents = extents
            raise

    def _band_counts(self) -> tuple[int, int, int]:
        """Return how many queue entries the map counts in each end-addressed band.

        The queue is addressed by counts rather than by markers: the underlay and reference bands are counted
        from the front and the overlay band from the back, and everything between is data. So a rollback has
        to put the counts back with the list, or the next layer is queued into the wrong band.

        Returns:
            The underlay, reference and overlay counts.
        """
        return (
            self._map._underlay_count,
            self._map._reference_count,
            self._map._overlay_count,
        )

    def _set_band_counts(self, counts: tuple[int, int, int]) -> None:
        """Set the map's band counts.

        Args:
            counts: The underlay, reference and overlay counts, as :meth:`_band_counts` reads them.
        """
        (
            self._map._underlay_count,
            self._map._reference_count,
            self._map._overlay_count,
        ) = counts

    def _arrange(self, after: FigureSpec) -> None:
        """Bring the queue the widget is built from to `after`'s layers, in `after`'s draw order.

        The queue holds two sorts of entry. A **described** layer is a marker naming a layer this renderer
        drew, which `WebMap.layers` and `_build_map_widget` resolve through :attr:`drawn`; anything else is a
        closure or a caller's own object, queued by a builder the seam has not converted (the kinds named in
        the renderer contract's `UNDRAWN_KINDS`) or handed in through `add_layer`. Only the described markers
        are this method's to move: a closure is not addressed by a layer id, so a reorder has nothing to say
        about where it goes.

        Band by band, because the queue is addressed by counts from its two ends (see :meth:`_band_counts`)
        and the tree already files a layer into the band its kind declares. Within a band the described
        markers are re-laid into the slots they already occupied, in the tree's order; a layer the tree no
        longer holds gives its slot up, and a new one is appended at the end of its band — which is where
        `WebMap._queue_in_band` puts a layer a builder has just drawn.

        Args:
            after: The figure the map now draws.
        """
        # Imported here, not at module scope: `digitalearth.web.core.base` imports this module (deferred, for the
        # same reason), and the marker is that module's own queue vocabulary.
        from digitalearth.web.core.base import _Described

        queued = self._map._queued
        underlay, reference, overlay = self._band_counts()
        data_end = len(queued) - overlay
        segments = {
            "underlay": queued[:underlay],
            "reference": queued[underlay : underlay + reference],
            "data": queued[underlay + reference : data_end],
            "overlay": queued[data_end:],
        }
        markers = {
            entry.layer_id: entry for entry in queued if isinstance(entry, _Described)
        }
        arranged: dict[str, list] = {}
        for band, segment in segments.items():
            wanted = [
                layer_id
                for layer_id in after.layers.ids
                if layer_id in self._drawn
                and self.band_for(after.layers.get(layer_id)) == band
            ]
            arranged[band] = _relaid(
                segment,
                [markers.get(layer_id) or _Described(layer_id) for layer_id in wanted],
                _Described,
            )
        queued[:] = [
            entry
            for band in ("underlay", "reference", "data", "overlay")
            for entry in arranged[band]
        ]
        self._set_band_counts(
            (
                len(arranged["underlay"]),
                len(arranged["reference"]),
                len(arranged["overlay"]),
            )
        )

    def _reconcile(self, before: FigureSpec, after: FigureSpec) -> None:
        """Draw the difference between two figures, layer by layer.

        Args:
            before: The figure the map currently draws.
            after: The figure it should draw.

        Raises:
            KeyError: when a layer names a kind this tier does not draw.
            ValueError: when a layer's description does not carry what its drawer needs.
            OffLimbError: when the map is `strict` and a layer cannot be placed. Nothing is rolled back
                here — :meth:`apply` is what holds the record together across a refusal.
        """
        change = before.diff(after)
        for layer_id in change.removed:
            self.remove(layer_id)
        # A rebuilt layer is one whose *data* changed — its kind, source, slice, or the reference behind its
        # source id — and every one of those means a new MapLibre source. Only a restyle is worth asking
        # about, because `diff` groups a change of `label` with a change of colour and one of those never
        # reaches the engine.
        for layer_id in change.rebuilt:
            self.remove(layer_id)
            self.draw_layer(after, layer_id)
        for layer_id in change.restyled:
            if not self._reaches_maplibre(before, after, layer_id):
                continue
            self.remove(layer_id)
            self.draw_layer(after, layer_id)
        for layer_id in change.added:
            self.draw_layer(after, layer_id)
        for layer_id in change.shown:
            self.set_visible(layer_id, True)
        for layer_id in change.hidden:
            self.set_visible(layer_id, False)

    @staticmethod
    def _reaches_maplibre(before: FigureSpec, after: FigureSpec, layer_id: str) -> bool:
        """Whether a restyle changes anything MapLibre draws.

        `diff` groups a change to `label` — what a layer switcher calls the layer — with a change to its
        colour, because both are "the description changed". Only one of them reaches the engine.

        Args:
            before: The figure drawn now.
            after: The figure to draw.
            layer_id: The layer whose restyle is in question.

        Returns:
            `True` when the layer's symbology, filter or group differs — the parts a drawer reads — and for
            a layer either figure does not hold, which is a question about the layer rather than its style.
            `False` for a change to `label` alone.
        """
        try:
            was = before.layers.get(layer_id)
            now = after.layers.get(layer_id)
        except KeyError:
            # `restyled` only ever names ids both figures hold, so neither lookup raises on the path that
            # calls this. Guarding both rather than the first is what makes that true of a direct call too,
            # and the answer for a layer that is not in both is to draw it.
            return True
        return (was.symbology, was.filter, was.group) != (
            now.symbology,
            now.filter,
            now.group,
        )

    def remove(self, layer_id: str) -> None:
        """Forget what was drawn for a layer.

        Args:
            layer_id: The layer to remove. An id nothing was drawn for is ignored, so a caller can remove
                a layer the tier declined to draw.
        """
        self._drawn.pop(layer_id, None)

    def set_visible(self, layer_id: str, visible: bool) -> None:
        """Record a visibility change for a layer already drawn — every MapLibre layer it drew.

        A description can draw more than one MapLibre layer: a graticule's lines and its degree labels, a
        cluster's bubbles, counts and loose points. They are one layer to a viewer, so they are shown and
        hidden together. Setting only the first left a hidden graticule's labels floating over the map
        (review M4).

        Args:
            layer_id: The layer to show or hide. One nothing was drawn for is ignored.
            visible: Whether it should be drawn.
        """
        drawn = self._drawn.get(layer_id)
        if drawn is not None:
            _show(drawn, visible)

    def is_visible(self, layer_id: str) -> bool:
        """Whether every MapLibre layer drawn for a layer is currently drawn.

        The read-back of :meth:`set_visible`. Every tier's renderer answers this, in its own terms, so the
        question "is this layer drawn hidden?" can be asked of any of them — which is what the shared
        renderer conformance suite does (review M4).

        Args:
            layer_id: The layer to ask about.

        Returns:
            `True` when none of the MapLibre layers the description owns is switched off. A graticule's
            lines and its degree labels are one layer to a viewer, so both have to be on for the answer to
            be `True`.

        Raises:
            KeyError: when nothing was drawn for `layer_id`, naming it. A layer the widget does not hold
                has no visibility to report, and :attr:`drawn` is what says which those are.
        """
        drawn = self._drawn.get(layer_id)
        if drawn is None:
            raise KeyError(
                f"nothing is drawn for layer {layer_id!r}, so it has no visibility to report; the web "
                f"tier holds {sorted(self._drawn)}"
            )
        return shown(drawn)

    def band_for(self, layer: LayerSpec) -> str:
        """Return the draw-order band a layer belongs to.

        Args:
            layer: The layer being placed.

        Returns:
            The layer's own band when it declares one — what a caller's `custom:maplibre` object needs,
            since the engine name says nothing about what it draws — else its kind's band.
        """
        return layer.band or band_of(layer.kind)
