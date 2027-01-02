"""DecorationMixin — tiles & cartographic features for :class:`~digitalearth.interactive.map.InteractiveMap`.

Owns ``tiles`` / ``features`` + the six named Natural-Earth layers (``coastlines`` / ``borders`` /
``land`` / ``ocean`` / ``lakes`` / ``rivers`` — the canonical cross-tier surface, #253), the admin-1
``states`` overlay, the ``reference_line`` / ``reference_band`` annotations and the ``nightshade`` /
``tissot`` solar overlays (#677), the ``legend``/``colorbar`` colour keys (DI.1c) and the ``text`` /
``labels`` annotations (DI.5); the full provider catalog + custom WMTS lands in DI.10.

``legend`` and ``colorbar`` are **guides on a layer's colour encoding** since order 24 (#261), not ``show=``
toggles on whichever layer was added last: each records a
:class:`~digitalearth.base.spec.encoding.Guide` through
:meth:`~digitalearth.base.spec.style.Symbology.with_guide` and then applies the HoloViews options from that
record, so a key moves with its layer, goes away with it, and is carried by the figure. A layer whose colour
varies with nothing — a flat fill, a basemap, a coastline — carries no colour encoding and is refused a key
rather than given an empty one.

Natural-Earth features (``gv.feature``) are Web-Mercator-only in Bokeh, so ``coastlines`` / ``features``
guard on the default ``crs=3857`` display CRS (``_require_web_mercator``) — on any other CRS they would
silently misalign with the pre-reprojected data layers. Tile basemaps (``gv.tile_sources``) are no longer
refused off Web Mercator: on a non-Mercator display CRS ``tiles`` / ``basemap`` fetch one static RGB mosaic
and warp it into that CRS (#944). Constructing these elements touches no network; tiles/coastline geometry
is fetched by the renderer at display time.
"""

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any, Self

from loguru import logger

# DEFAULT_BASEMAP_PROVIDER is the shared cross-tier default (#247): one constant in base/, read by this
# tier and the web tier, so neither spells "CartoLight" for itself.
from digitalearth.base.basemaps import (
    DEFAULT_BASEMAP_PROVIDER,
    KeyedTileSource,
    is_keyed_basemap,
    warn_of_a_missing_carto_key,
)
from digitalearth.base.spec import Furniture, LayerSpec, Symbology
from digitalearth.base.spec._serial import crs_to_json
from digitalearth.base.spec.bounds import same_crs
from digitalearth.base.textlayers import needed_props, text_place
from digitalearth.base.thinning import thin_labels
from digitalearth.base.tile_urls import titiler_url, without_credentials, wms_url
from digitalearth.interactive.core.base import (
    _require_holoviz,
    _skips_off_limb,
    describe_opts,
    held_props,
)

# #268: `tiles()` once took a provider name, a keyed preset and a raw XYZ URL through one `provider=`. That
# collision is now split — `basemap(provider=...)` takes a name or keyed preset and `tiles(url=...)` takes a
# raw URL, each refusing the other's input — so a name and a URL no longer arrive through one argument.

if TYPE_CHECKING:  # pragma: no cover - resolved by the type checker, never at runtime
    from digitalearth.interactive.core.base import InteractiveMapBase as _MixinBase
else:  # at runtime the mixin stays a plain class, so the composed MRO is unchanged
    _MixinBase = object


def _titiler_style(
    rescale: tuple[float, float] | None, cmap: str | None
) -> dict[str, Any]:
    """Return a stretch and a colormap in the words a TiTiler server reads."""
    return {
        "rescale": None if rescale is None else f"{rescale[0]:g},{rescale[1]:g}",
        "colormap_name": None if cmap is None else cmap.lower(),
    }


def _attribution_hook(attribution: str) -> Callable[[Any, Any], None]:
    """Build a Bokeh plot hook that writes ``attribution`` onto the rendered tile source.

    The element's ``label`` is not an attribution slot — it is the element's display name, which Bokeh
    renders as the **plot title**. That is wrong twice over: on a bare tile map it silently replaces the
    caller's title (and changes the ``(group, label)`` key that ``.opts``/``.select`` match on), and the
    moment the tiles are overlaid with data the title comes from the overlay instead, so the attribution
    is displayed nowhere at all — which is the only way these tiles are ever actually used.

    Args:
        attribution: The text the licence requires the map to display.

    Returns:
        A hook that assigns the attribution to every tile source in the rendered figure, leaving the
        title untouched.
    """

    def hook(plot: Any, element: Any) -> None:
        """Assign the attribution to the Bokeh tile renderers of one rendered plot.

        Args:
            plot: The Bokeh plot HoloViews is building.
            element: The element being rendered; unused, but part of the hook signature.
        """
        for renderer in plot.handles["plot"].renderers:
            tile_source = getattr(renderer, "tile_source", None)
            if tile_source is not None:
                tile_source.attribution = attribution

    return hook


def _coverage_hook(bounds: tuple) -> Callable[[Any, Any], None]:
    """Build a Bokeh plot hook declaring a keyed provider's coverage as the pannable range (#233).

    A keyed service that covers only part of the world (NICFI's tropics band, say) serves 404s outside it.
    MapLibre takes that coverage as the source's ``bounds``; Bokeh's tile source has no such slot — its
    engine-level equivalent is the plot range's ``bounds``, which is what stops a viewer panning off the
    covered area into blank tiles. This is a **declaration**, not validation: nothing is refused here, and
    a pannable map is never rejected for opening outside the coverage (that guard belongs to the static
    tier, which renders one fixed extent).

    Args:
        bounds: ``(x0, y0, x1, y1)`` in the **display** CRS — the lon/lat coverage already reprojected.

    Returns:
        A hook that assigns the covered range to the rendered figure's x and y ranges.
    """

    def hook(plot: Any, element: Any) -> None:
        """Assign the covered extent to one rendered plot's axis ranges.

        Args:
            plot: The Bokeh plot HoloViews is building.
            element: The element being rendered; unused, but part of the hook signature.
        """
        x0, y0, x1, y1 = bounds
        figure = plot.handles["plot"]
        figure.x_range.bounds = (x0, x1)
        figure.y_range.bounds = (y0, y1)

    return hook


def _upper_placeholders(url: str) -> str:
    """Return ``url`` with ``{z}``/``{x}``/``{y}`` upper-cased, the spelling GeoViews' ``WMTS`` expects.

    This lives in the interactive backend rather than in :mod:`digitalearth.base.basemaps` because the
    casing is Bokeh's convention, not a property of the tile service — the web and static tiers use the
    lower-case template unchanged.

    Args:
        url: A tile URL template using the lower-case placeholders.

    Returns:
        The same string with every occurrence of the exact tokens ``{z}``, ``{x}`` and ``{y}`` upper-cased
        — wherever they appear, including a second copy inside the query string. Nothing else is touched,
        and no other placeholder is: a ``{mosaic}`` or ``{api_key}`` still reads as it did. Substitution
        happens before this, so a value that itself contained one of the three tokens would be rewritten
        too; :meth:`~digitalearth.base.basemaps.KeyedTileSource.tile_url` is what keeps such values out.
    """
    for lower, upper in (("{z}", "{Z}"), ("{x}", "{X}"), ("{y}", "{Y}")):
        url = url.replace(lower, upper)
    return url


def _provider_description(provider: Any) -> str | None:
    """Return a tile provider in a spelling a figure can be written with, carrying no credential.

    A provider name is already one. An `xyzservices.TileProvider` is a `dict` whose fields include the
    service's API key, so the object itself is never written down: its `url` **template** is, which still
    names the service and which `_build_tiles` draws through the raw-URL path. A provider whose own fields
    appear verbatim in that template — one built with the key substituted in — is described as nothing,
    and a reader without the held object draws the tier's default basemap.

    Args:
        provider: The caller's `provider` argument.

    Returns:
        The name, the URL template, or `None`.
    """
    if isinstance(provider, str):
        return without_credentials(provider)
    # Every string field but the four public ones is treated as a credential: `apikey`, `accessToken`,
    # whatever a service calls it. What is written must not depend on knowing each service's spelling.
    public = {"url", "name", "attribution", "html_attribution"}
    secrets = [
        value
        for key, value in dict(provider).items()
        if key not in public and isinstance(value, str) and value
    ]
    for spelling in (getattr(provider, "url", None), getattr(provider, "name", None)):
        if isinstance(spelling, str) and not any(
            secret in spelling for secret in secrets
        ):
            return spelling
    return None


#: What `xyzservices` writes into a field the caller has to fill in — `'<insert your apiKey here>'`. It is
#: the catalog's own marker for a credential, and `TileProvider.requires_token` reads it the same way.
TOKEN_PLACEHOLDER = "<insert your"  # nosec B105 (xyzservices credential placeholder, not a secret)


def _token_fields(provider: Any) -> list:
    """Return the field names a provider needs a credential in before its URL can be built.

    Args:
        provider: An `xyzservices.TileProvider`.

    Returns:
        The names, in catalog order — usually one (`apiKey`, `accessToken`, `apikey`), and empty for a
        service that needs none.
    """
    return [
        field
        for field, value in dict(provider).items()
        if isinstance(value, str) and TOKEN_PLACEHOLDER in value
    ]


def _catalogued_tiles(name: str, api_key: Any, *, known: Any) -> Any:
    """Resolve a provider name GeoViews' own catalog does not carry, through the `xyzservices` catalog.

    The second half of :func:`_provider_description`: that one decides what a figure may write a provider
    down as, and this one reads it back. A provider whose `url` repeats one of its own field values —
    Esri's polar maps (`variant="Arctic_Imagery"`), HERE's styles (`variant="explore.day"`) — is described
    by **name**, because the guard cannot tell such a template from one a key was substituted into. Only
    32 of the 880 catalogued services are in GeoViews' catalog, and it spells them without the dot, so
    those figures named a provider nothing here could resolve (review M9). The guard itself is unchanged:
    it leaks no credential across the catalog, and what was wrong was the resolution, not the writing.

    Args:
        name: The provider name a description carries, as `xyzservices` spells it.
        api_key: The credential held for this layer, or `None`.
        known: The GeoViews catalog, named in the refusal when nothing resolves the name — a caller
            reading it wants the names this tier offers, not all 880.

    Returns:
        The tile element. A keyed service is built from its filled-in template and carries its attribution
        as a plot hook, as a keyed preset does; a keyless one is handed over as the provider object, which
        is how GeoViews reads its attribution for itself.

    Raises:
        ValueError: when neither catalog knows the name — a typo must stay a refusal rather than become a
            blank basemap.
        ImportError: when the service needs a credential and none is held, matching the answer a keyed
            preset and the Stadia catalog entry already give.
    """
    import xyzservices.providers as xyz

    gv, _ = _require_holoviz()
    try:
        provider = xyz.query_name(name)
    except ValueError:
        # `xyzservices`' own message names its 880 services; this one names the catalog a caller chooses
        # from, which is the answer the tier has always given for an unknown name.
        raise ValueError(
            f"unknown tile provider {name!r} — choose one of: {', '.join(sorted(known))}"
        ) from None
    secrets = _token_fields(provider)
    if not secrets:
        return gv.WMTS(provider)
    if api_key is None:
        raise ImportError(
            f"tile provider {name!r} needs an api_key ({', '.join(secrets)}); pass "
            "tiles(provider, api_key=...)"
        )
    # Built rather than handed over, because the credential has to reach the template; the attribution
    # GeoViews would have read off the object is re-attached the way a keyed preset's is.
    url = provider.build_url(**dict.fromkeys(secrets, api_key))
    return gv.WMTS(_upper_placeholders(url)).opts(
        hooks=[_attribution_hook(provider.attribution)]
    )


def draw_tiles(interactive_map: Any, _data: Any, layer: LayerSpec) -> Any:
    """Build the tile basemap a description asks for.

    Args:
        interactive_map: The map being drawn.
        _data: Unused — tiles are fetched from a provider, not from a caller's source.
        layer: The layer's description.

    Returns:
        A :class:`~digitalearth.interactive.render.renderer.DrawnLayer`.

    Raises:
        ValueError: when the recorded provider names no tile service :meth:`DecorationMixin._build_tiles`
            knows, or carries preset keywords a non-keyed provider takes none of.
        ImportError: when the recorded provider needs a credential and the map holds none for this layer.
    """
    from digitalearth.interactive.render.renderer import DrawnLayer

    _require_holoviz()
    props = held_props(interactive_map, layer)
    element = interactive_map._build_tiles(
        # `None` is a figure whose provider had no JSON spelling and whose reader holds no object: the
        # shared default basemap is what such a layer draws.
        props.get("provider") or DEFAULT_BASEMAP_PROVIDER,
        # The credential is the map's, not the figure's: a description that carried it would write it
        # out with the figure.
        interactive_map._key_for(layer),
        **dict(props.get("preset") or {}),
    )
    opts = dict(props.get("opts") or {})
    if getattr(interactive_map, "_projection", None) is not None:
        interactive_map._refuse_bbox_tiles("projection()")
        # Under a non-Mercator projection the live Bokeh WMTS cannot reproject, so fetch one static RGB
        # mosaic for the framed extent; cartopy reprojects it with the rest of the matplotlib figure.
        # ``level`` is a Bokeh tile option with no matplotlib meaning, so it is not applied here.
        element = interactive_map._static_tile_rgb(element)
        if opts:
            element = element.opts(**opts)
        return DrawnLayer(element=element, style=opts)
    if not same_crs(interactive_map.crs, 3857):
        # Bokeh renders live WMTS tiles in EPSG:3857 only, so on any other display CRS fetch one static RGB
        # mosaic and warp it into that CRS (#944) — the same answer the 3-D tier gives its draped tiles
        # (#610) — so the basemap lands on the data instead of being refused. ``level`` is a live-tile
        # option with no meaning for a static image, so it is not applied.
        # The static fetch is XYZ-only, so a WMS (bbox-template) layer cannot take this path — refuse it up
        # front with a clear message, the parity the projection branch above keeps, rather than let its
        # unfilled ``{XMIN}`` template reach the fetcher and fail obscurely.
        interactive_map._refuse_bbox_tiles(
            "a non-Mercator display CRS",
            reason="fetches the basemap as a static image",
            remedy="use the Web-Mercator display CRS (crs=3857) to keep live tiles, or remove the layer first",
        )
        element = interactive_map._display_tile_rgb(element)
        if opts:
            element = element.opts(**opts)
        return DrawnLayer(element=element, style=opts)
    if opts:
        element = element.opts(**opts)
    element = element.opts(level=props["level"])
    return DrawnLayer(element=element, style=opts)


def draw_natural_earth(interactive_map: Any, _data: Any, layer: LayerSpec) -> Any:
    """Build one piece of Natural-Earth reference geography at the described resolution.

    Args:
        interactive_map: The map being drawn, whose held values carry the half of the caller's own
            keywords a description cannot spell; the plain half is read off the description itself.
        _data: Unused — reference geography is cut from Natural Earth, not from a caller's source.
        layer: The layer's description.

    Returns:
        A :class:`~digitalearth.interactive.render.renderer.DrawnLayer`.
    """
    from digitalearth.interactive.render.renderer import DrawnLayer

    gv, _ = _require_holoviz()
    props = held_props(interactive_map, layer)
    # clone: .opts() would otherwise restyle the shared gv.feature singleton
    element = (
        getattr(gv.feature, props["feature"]).clone().opts(scale=props["resolution"])
    )
    opts = dict(props.get("opts") or {})
    if opts:
        element = element.opts(**opts)
    return DrawnLayer(element=element, style=opts)


def draw_labels(interactive_map: Any, data: Any, layer: LayerSpec) -> Any:
    """Build the per-feature text labels a description asks for.

    Args:
        interactive_map: The map being drawn.
        data: The layer's source — the features whose column is drawn.
        layer: The layer's description.

    Returns:
        A :class:`~digitalearth.interactive.render.renderer.DrawnLayer`.

    Raises:
        KeyError: when the recorded column is absent from the reprojected frame. The builder refuses a
            column it can see is missing, but a features object that exposes no ``columns`` — a pyramids
            ``FeatureCollection`` rather than a GeoDataFrame — is only read here.
        ValueError: when the description names no column.
    """
    from digitalearth.interactive.render.renderer import DrawnLayer

    _require_holoviz()
    props = held_props(interactive_map, layer)
    needed_props(layer, props, "column")
    column = props["column"]
    gdf = interactive_map._display_gdf(data, method="labels")
    if props.get("priority"):
        return _draw_thinned(interactive_map, gdf, props)
    # Build from explicit display-CRS x/y/text columns rather than handing GeoViews the
    # geometry-bearing GeoDataFrame: gv.Labels mis-projects a GeoDataFrame's point geometry at
    # render time (a boolean-mask length mismatch). The geometry is already in the display CRS
    # (reprojected by _display_gdf), so its x/y are the label anchors directly.
    shapes, where = interactive_map._shapes()
    element = shapes.Labels(
        (gdf.geometry.x.to_numpy(), gdf.geometry.y.to_numpy(), gdf[column].to_numpy()),
        kdims=["x", "y"],
        vdims=[column],
        **where,
    )
    opts = dict(props.get("opts") or {})
    if opts:
        element = element.opts(**opts)
    return DrawnLayer(element=element, style=opts)


def _draw_thinned(interactive_map: Any, gdf: Any, props: dict[str, Any]) -> Any:
    """Build labels of which only the ones that fit the view are drawn, chosen again as it changes.

    Args:
        interactive_map: The map being drawn.
        gdf: The labelled points, in the display CRS.
        props: The layer's properties.

    Returns:
        A :class:`~digitalearth.interactive.render.renderer.DrawnLayer` holding a `DynamicMap`.
    """
    from holoviews.streams import RangeXY

    from digitalearth.interactive.render.renderer import DrawnLayer

    _, hv = _require_holoviz()
    column, priority = props["column"], props["priority"]
    x, y = gdf.geometry.x.to_numpy(), gdf.geometry.y.to_numpy()
    text = gdf[column].astype(str).to_numpy()
    opts = dict(props.get("opts") or {})
    longest = max((len(word) for word in text), default=1)
    # About seven pixels a letter and thirty a line, with some room between.
    cells = (
        max(int(interactive_map.width / (longest * 7 + 20)), 1),
        max(int(interactive_map.height / 30), 1),
    )
    everything = (
        (float(x.min()), float(x.max())),
        (float(y.min()), float(y.max())),
    )

    def labels(x_range: Any, y_range: Any) -> Any:
        """Draw the most important labels of the view."""
        view = (x_range or everything[0], y_range or everything[1])
        kept = thin_labels(x, y, gdf[priority], view=view, cells=cells)
        shapes, where = interactive_map._shapes()
        element = shapes.Labels(
            (x[kept], y[kept], text[kept]), kdims=["x", "y"], vdims=[column], **where
        )
        return element.opts(**opts) if opts else element

    return DrawnLayer(element=hv.DynamicMap(labels, streams=[RangeXY()]), style=opts)


def draw_text(interactive_map: Any, _data: Any, layer: LayerSpec) -> Any:
    """Build the GeoViews text element for a described annotation.

    Args:
        interactive_map: The map being drawn.
        _data: Unused — an annotation has no source.
        layer: The layer's description.

    Returns:
        A :class:`~digitalearth.interactive.render.renderer.DrawnLayer`.

    Raises:
        ValueError: when the description does not say what to write, or where.
    """
    from digitalearth.interactive.render.renderer import DrawnLayer

    _require_holoviz()
    props = held_props(interactive_map, layer)
    needed_props(layer, props, "s")
    (x,), (y,) = interactive_map._to_display_xy(
        *text_place(layer, props, drawn_in=interactive_map.crs)
    )
    shapes, where = interactive_map._shapes()
    element = shapes.Text(float(x), float(y), props["s"], **where)
    opts = dict(props.get("opts") or {})
    if opts:
        element = element.opts(**opts)
    return DrawnLayer(element=element, style=opts)


def draw_coastlines(interactive_map: Any, _data: Any, layer: LayerSpec) -> Any:
    """Build the GeoViews coastline feature at the described resolution.

    Args:
        interactive_map: The map being drawn, whose held values carry the half of the caller's own
            keywords a description cannot spell; the plain half is read off the description itself.
        _data: Unused — reference geography is cut from Natural Earth, not from a caller's source.
        layer: The layer's description.

    Returns:
        A :class:`~digitalearth.interactive.render.renderer.DrawnLayer`.
    """
    from digitalearth.interactive.render.renderer import DrawnLayer

    gv, _ = _require_holoviz()
    props = held_props(interactive_map, layer)
    # clone: .opts() would otherwise restyle the shared gv.feature.coastline singleton
    element = gv.feature.coastline.clone().opts(scale=props["resolution"])
    opts = dict(props.get("opts") or {})
    if opts:
        element = element.opts(**opts)
    return DrawnLayer(element=element, style=opts)


def draw_reference(interactive_map: Any, _data: Any, layer: LayerSpec) -> Any:
    """Build a reference line or shaded band annotation — #677 IBT-12.

    Reads the recorded ``mode`` (``"line"``/``"band"``) and ``axis`` (``"x"``/``"y"``): a ``y``-axis line is an
    ``hv.HLine`` and a ``y``-axis band an ``hv.HSpan`` (both span the x range at a constant y), while an ``x``-axis
    line/band are the transposed ``hv.VLine``/``hv.VSpan``. Values are in the map's display coordinates.

    Args:
        interactive_map: The map being drawn.
        _data: Unused — a reference annotation carries its position in its description, not a caller's source.
        layer: The layer's description.

    Returns:
        A :class:`~digitalearth.interactive.render.renderer.DrawnLayer`.
    """
    from digitalearth.interactive.render.renderer import DrawnLayer

    _, hv = _require_holoviz()
    props = held_props(interactive_map, layer)
    axis = props["axis"]
    if props["mode"] == "band":
        low, high = props["low"], props["high"]
        element = hv.HSpan(low, high) if axis == "y" else hv.VSpan(low, high)
    else:
        value = props["value"]
        element = hv.HLine(value) if axis == "y" else hv.VLine(value)
    opts = dict(props.get("opts") or {})
    if opts:
        element = element.opts(**opts)
    return DrawnLayer(element=element, style=opts)


def draw_nightshade(interactive_map: Any, _data: Any, layer: LayerSpec) -> Any:
    """Build the day/night terminator's night-side polygon for one instant — #677 IBT-14.

    The terminator geometry is cleopatra's (``cleopatra.basemap.solar.night_polygon``) — reused as a
    computation, not a renderer — and drawn here as a lon/lat ``gv.Polygons`` that GeoViews reprojects to the
    Web-Mercator display. The instant is read back from the recorded ISO-8601 string.

    Args:
        interactive_map: The map being drawn.
        _data: Unused — the night polygon is computed from the recorded instant, not a caller's source.
        layer: The layer's description.

    Returns:
        A :class:`~digitalearth.interactive.render.renderer.DrawnLayer`.
    """
    from datetime import datetime

    import numpy as np
    from cleopatra.basemap import solar

    from digitalearth.interactive.render.renderer import DrawnLayer

    gv, _ = _require_holoviz()
    props = held_props(interactive_map, layer)
    when = datetime.fromisoformat(props["when"])
    polygons = solar.night_polygon(when, refraction=props["refraction"], n=props["n"])
    element = gv.Polygons(
        [np.asarray(poly) for poly in polygons], crs=gv.util.process_crs(4326)
    )
    opts = dict(props.get("opts") or {})
    if opts:
        element = element.opts(**opts)
    return DrawnLayer(element=element, style=opts)


def draw_tissot(interactive_map: Any, _data: Any, layer: LayerSpec) -> Any:
    """Build Tissot's indicatrices — equal-ground-radius circles at given points — #677 IBT-14.

    The circle geometry is cleopatra's (``cleopatra.basemap.solar.tissot_circles``), drawn as a lon/lat
    ``gv.Polygons`` GeoViews reprojects to the display; their distortion on the map reveals the projection's.

    Args:
        interactive_map: The map being drawn.
        _data: Unused — the circles are computed from the recorded centres and radius.
        layer: The layer's description.

    Returns:
        A :class:`~digitalearth.interactive.render.renderer.DrawnLayer`.
    """
    import numpy as np
    from cleopatra.basemap import solar

    from digitalearth.interactive.render.renderer import DrawnLayer

    gv, _ = _require_holoviz()
    props = held_props(interactive_map, layer)
    circles = solar.tissot_circles(
        props["lons"], props["lats"], props["radius_m"], n=props["n"]
    )
    element = gv.Polygons(
        [np.asarray(circle) for circle in circles], crs=gv.util.process_crs(4326)
    )
    opts = dict(props.get("opts") or {})
    if opts:
        element = element.opts(**opts)
    return DrawnLayer(element=element, style=opts)


class DecorationMixin(_MixinBase):
    """Decoration builders (DI.1c): tile basemaps, Natural-Earth features, legend/colorbar toggles.

    A capability mixin of :class:`~digitalearth.interactive.map.InteractiveMap`: it is only ever composed into that
    map class, never instantiated or subclassed on its own. Its methods reach the element registry, the display CRS
    and the render/save lifecycle — and the sibling mixins' methods — through ``self``, and only the composition
    supplies those.

    The ``if TYPE_CHECKING`` base declared above the class is what records that contract for a type checker: it
    resolves each ``self.<attr>`` against :class:`~digitalearth.interactive.core.base.InteractiveMapBase`, the state
    ``InteractiveMap`` inherits. At runtime that base is plain ``object``, so composing this mixin leaves the
    ``InteractiveMap`` MRO exactly what it was before the annotation.

    See Also:
        digitalearth.interactive.map.InteractiveMap: the composition that supplies the state these methods use.
        digitalearth.interactive.core.base.InteractiveMapBase: the typing-only base declared above the class.
    """

    def scale_bar(self, *, position: str = "bottom-left", unit: str = "metric") -> Self:
        """Add a scale bar that measures the ground, not the axis.

        Web Mercator stretches distances away from the equator: at 60° north, one kilometre on the axis is half a
        kilometre on the ground. The bar is corrected for the latitude at the middle of the view, and corrected
        again in the page as the map is panned, so it needs no server. On a map tall enough to span many degrees
        it is right for the middle only.

        Args:
            position: The corner: `"top-left"`, `"top-right"`, `"bottom-left"` or `"bottom-right"`.
            unit: `"metric"`, `"imperial"` or `"nautical"`.

        Returns:
            The same map instance, so builder calls chain. A second call replaces the first bar.

        Raises:
            ValueError: for an unknown `position` or `unit`, or when the map is drawn in degrees, where a
                distance has no single length.

        Note:
            It is drawn by Bokeh, so a `.png`, which matplotlib writes, leaves it out and says so.

        Examples:
            - The bar is recorded on the map's panel, so it survives saving the figure:
                ```python
                >>> from digitalearth.interactive import InteractiveMap
                >>> m = InteractiveMap().scale_bar(unit="nautical")
                >>> [(item.kind, item.anchor) for item in m.figure_spec.panels[0].furniture]
                [('scale_bar', 'bottom-left')]

                ```
        """
        from digitalearth.interactive.decoration.furniture import (
            SCALE_BAR_UNITS,
            metres_per_unit,
        )

        if unit not in SCALE_BAR_UNITS:
            raise ValueError(f"unit={unit!r} is not one of {list(SCALE_BAR_UNITS)}")
        metres_per_unit(self.crs)  # called for its refusal of a map in degrees
        return self._record_furniture(
            Furniture("scale_bar", anchor=position, options={"unit": unit})
        )

    def fullscreen(self) -> Self:
        """Add a toolbar button that fills the screen with the map.

        Returns:
            The same map instance, so builder calls chain.

        Examples:
            - The button is recorded on the map's panel:
                ```python
                >>> from digitalearth.interactive import InteractiveMap
                >>> m = InteractiveMap().fullscreen()
                >>> [item.kind for item in m.figure_spec.panels[0].furniture]
                ['fullscreen']

                ```
        """
        return self._record_furniture(Furniture("fullscreen"))

    def basemap(
        self,
        provider: Any = DEFAULT_BASEMAP_PROVIDER,
        *,
        level: str = "underlay",
        api_key: Any = None,
        preset: dict | None = None,
        name: str | None = None,
        visible: bool = True,
        **opts: Any,
    ) -> Self:
        """Draw a named basemap beneath the data layers — a provider name or keyed preset (#268).

        A keyed preset's coverage is **not** checked here, unlike the static tier. A Bokeh plot is pannable
        and zoomable, so there is no one extent to check against — refusing a NICFI basemap because the
        opening view sits outside the tropics would block a map the viewer can pan into. The static tier
        renders one fixed extent, where an out-of-coverage basemap is a dead end, which is where the guard
        lives.

        Args:
            provider: A ``geoviews.tile_sources`` provider name (``"OSM"``/``"EsriImagery"``/…), defaulting to the
                shared :data:`~digitalearth.base.basemaps.DEFAULT_BASEMAP_PROVIDER` every tier reads; a **keyed**
                preset name such as ``"Planet.NICFI"`` (see :mod:`digitalearth.base.basemaps`), whose
                credential is read from the environment; or an ``xyzservices.TileProvider``. A raw XYZ/WMTS
                URL template is **not** a provider — pass it to :meth:`tiles` instead (#268). A name GeoViews
                does not hold falls back to the `xyzservices` catalog, which is why :meth:`list_tile_providers`
                lists fewer names than this accepts — 32 against 880, measured.
            level: ``"underlay"`` (default) keeps tiles behind the data layers; ``"overlay"`` puts
                them on top (rare — e.g. a labels overlay).
            api_key: Credential for a keyed provider. For a keyed **preset** (``"Planet.NICFI"``) it is the
                service's API key and ``None`` reads the preset's environment variable, as it does for CARTO's rasters
                (``"CartoLight"``, `CARTO_API_KEY`), which are a watermark without one; for a provider in
                GeoViews' own catalog that needs one (Stadia) it is only checked for presence, while one
                resolved from the `xyzservices` catalog has it substituted into the URL template, under
                whichever field that provider declares.
            preset: A keyed preset's own keywords, e.g. ``{"date": "2024-01", "flavour": "visual"}``. A
                dict rather than ``**kwargs`` so it cannot collide with a HoloViews style option.
            name: The caller's own name for the layer, used as its id and its label; ``None``
                (default) generates one from the kind, and a name already on the map is suffixed
                ``-2``, ``-3``, … (#321).
            visible: Whether the layer is drawn. ``False`` builds it hidden **and** describes it
                hidden — before, the flag fell through ``**opts`` to HoloViews, which hid the
                element while the figure went on calling it visible (#327).
            **opts: Extra HoloViews style options applied to the tile element.

        Returns:
            The same map instance, so builder calls chain — the tile layer is drawn *beneath* the data,
            because the basemap band puts it there, whenever in the chain it was added. On the default
            ``crs=3857`` the basemap is live, pannable WMTS tiles; on any other display CRS it is drawn once
            as a **static** image warped into that CRS (#944) — it lands on the data but does not re-tile as
            the viewer zooms, the same trade-off a non-Mercator :meth:`projection` makes.

        Examples:
            - Put a street map beneath a raster:
                ```python
                >>> from pyramids.dataset import Dataset                        # doctest: +SKIP
                >>> from digitalearth.interactive import InteractiveMap         # doctest: +SKIP
                >>> dem = Dataset.read_file("examples/data/acc4000.tif")        # doctest: +SKIP
                >>> m = InteractiveMap().field(dem).basemap("OSM")              # doctest: +SKIP
                >>> type(m.layers[0]).__name__                                  # doctest: +SKIP
                'WMTS'

                ```
            - Use a keyed preset, whose credential comes from the environment:
                ```python
                >>> from digitalearth.interactive import InteractiveMap        # doctest: +SKIP
                >>> m = InteractiveMap().basemap(                              # doctest: +SKIP
                ...     "Planet.NICFI", preset={"date": "2024-01", "flavour": "visual"}
                ... )

                ```
            - Use a custom XYZ URL template:
                ```python
                >>> from digitalearth.interactive import InteractiveMap         # doctest: +SKIP
                >>> url = "https://a.tile.example/{Z}/{X}/{Y}.png"              # doctest: +SKIP
                >>> InteractiveMap().tiles(url).layers[0]                       # doctest: +SKIP

                ```

        Raises:
            ValueError: when ``provider`` is a raw URL template (pass it to :meth:`tiles`), or when a provider
                name is unknown. A non-Mercator display CRS is **not** refused — the basemap is fetched as a
                static reprojected ``gv.RGB`` warped into the display CRS instead (#944), as it already is
                under a non-Mercator :meth:`projection`.
            ImportError: when a keyed provider is requested without an ``api_key``.
        """
        if isinstance(provider, str) and "://" in provider:
            raise ValueError(
                f"basemap(provider=...) takes a provider name or keyed preset, not a URL template; use "
                f"tiles(url=...) for a raw XYZ/WMTS URL (got {provider!r})"
            )
        return self._draw_basemap(
            provider,
            level=level,
            api_key=api_key,
            preset=preset,
            name=name,
            visible=visible,
            caller="basemap",
            **opts,
        )

    def tiles(
        self,
        url: str,
        *,
        level: str = "underlay",
        name: str | None = None,
        visible: bool = True,
        **opts: Any,
    ) -> Self:
        """Draw raster tiles from a raw XYZ/WMTS URL template beneath the data layers (#268).

        The URL-only half of the basemap entry points: a literal ``{Z}/{X}/{Y}`` (or ``{z}/{x}/{y}``) tile
        template, drawn as a ``gv.WMTS``. For a named provider or a keyed preset use :meth:`basemap` instead —
        the two no longer share one overloaded parameter.

        Args:
            url: A raw XYZ/WMTS URL template, e.g. ``"https://a.tile.example/{Z}/{X}/{Y}.png"``.
            level: ``"underlay"`` (default) keeps the tiles behind the data; ``"overlay"`` puts them on top.
            name: The caller's own name for the layer, used as its id and label; ``None`` generates one.
            visible: Whether the layer is drawn. ``False`` builds it hidden and describes it hidden.
            **opts: Extra HoloViews style options applied to the tile element.

        Returns:
            The same map instance, so builder calls chain. On the default ``crs=3857`` the tiles are live and
            pannable; on any other display CRS they are drawn once as a static image warped into that CRS
            (#944), the same trade-off a non-Mercator :meth:`projection` makes.

        Raises:
            ValueError: when ``url`` is not a URL template (use :meth:`basemap` for a named provider or keyed
                preset). A non-Mercator display CRS is **not** refused — the tiles are fetched as a static
                reprojected ``gv.RGB`` warped into the display CRS instead (#944), as under a non-Mercator
                :meth:`projection`.

        Examples:
            - Draw a custom XYZ URL template:
                ```python
                >>> from digitalearth.interactive import InteractiveMap        # doctest: +SKIP
                >>> url = "https://a.tile.example/{Z}/{X}/{Y}.png"             # doctest: +SKIP
                >>> InteractiveMap().tiles(url).layers[0]                      # doctest: +SKIP

                ```
        """
        if not (isinstance(url, str) and "://" in url):
            raise ValueError(
                "tiles(url=...) takes a raw XYZ/WMTS URL template such as "
                f"'https://.../{{Z}}/{{X}}/{{Y}}.png'; use basemap(provider=...) for a named provider or "
                f"keyed preset (got {url!r})"
            )
        return self._draw_basemap(
            url,
            level=level,
            api_key=None,
            preset=None,
            name=name,
            visible=visible,
            caller="tiles",
            **opts,
        )

    def wms(
        self,
        url: str,
        layers: Any,
        *,
        styles: Any = "",
        image_format: str = "image/png",
        parameters: Mapping[str, Any] | None = None,
        level: str = "underlay",
        name: str | None = None,
        visible: bool = True,
        **opts: Any,
    ) -> Self:
        """Draw a layer of a Web Map Service, a picture per tile, beneath or over the data.

        Args:
            url: The service's address, such as `"https://ows.terrestris.de/osm/service"`.
            layers: The layer's name on the server, or a list to draw as one picture.
            styles: A style per layer; empty takes the server's own.
            image_format: The picture format asked for. A PNG has no background, so the data shows through.
            parameters: Anything else the server reads, such as `{"time": "2024-01-01"}`.
            level: `"underlay"` (default) keeps it behind the data; `"overlay"` puts it on top.
            name: The caller's own name for the layer, used as its id and label; `None` generates one.
            visible: Whether the layer is drawn.
            **opts: Extra HoloViews style options, such as `alpha`.

        Returns:
            The same map instance, so builder calls chain.

        Raises:
            ValueError: when `url` is not an http(s) address, no layer is named, or the map is not drawn in Web
                Mercator.

        Note:
            The viewer's browser asks the server for each tile, so the page needs the network. matplotlib cannot
            draw this layer, so a map that has one is saved as `.html`, not `.png`.

        Examples:
            - The layer is described by its address, so a stored figure draws it again:
                ```python
                >>> from digitalearth.interactive import InteractiveMap           # doctest: +SKIP
                >>> m = InteractiveMap().wms("https://ows.terrestris.de/osm/service", "OSM-WMS")  # doctest: +SKIP
                >>> m.layer_ids                                                   # doctest: +SKIP
                ['basemap-1']

                ```
        """
        address = wms_url(
            url,
            layers,
            styles=styles,
            image_format=image_format,
            **dict(parameters or {}),
        )
        return self.tiles(address, level=level, name=name, visible=visible, **opts)

    def cog(
        self,
        url: str,
        *,
        server: str,
        bands: Any = None,
        rescale: tuple[float, float] | None = None,
        cmap: str | None = None,
        parameters: Mapping[str, Any] | None = None,
        level: str = "underlay",
        name: str | None = None,
        visible: bool = True,
        **opts: Any,
    ) -> Self:
        """Draw a Cloud Optimized GeoTIFF through a TiTiler tile server, without reading it here.

        For a raster too large to read, or one only the server can reach. To read it yourself, open it with
        pyramids and pass it to :meth:`field` or :meth:`large_image`.

        Args:
            url: The file's address, as the *server* reaches it.
            server: The address of a TiTiler server. There is no default: the server sees every address you draw,
                so which one to trust is your choice.
            bands: The 1-based band, or three for red, green and blue. `None` leaves it to the server.
            rescale: The two values stretched over the colours.
            cmap: The colormap's name on the server, for a single band.
            parameters: Anything else the server reads, such as `{"expression": "(b4-b3)/(b4+b3)"}`.
            level: `"underlay"` (default) keeps it behind the data; `"overlay"` puts it on top.
            name: The caller's own name for the layer, used as its id and label; `None` generates one.
            visible: Whether the layer is drawn.
            **opts: Extra HoloViews style options, such as `alpha`.

        Returns:
            The same map instance, so builder calls chain.

        Raises:
            ValueError: when `server` is not an http(s) address, or the map is not drawn in Web Mercator.

        See Also:
            stac: the same for an item of a STAC catalogue.
        """
        asked = {
            "bidx": bands,
            **_titiler_style(rescale, cmap),
            **dict(parameters or {}),
        }
        address = titiler_url(server, "cog", url, asked)
        return self.tiles(address, level=level, name=name, visible=visible, **opts)

    def stac(
        self,
        url: str,
        *,
        server: str,
        assets: Any,
        rescale: tuple[float, float] | None = None,
        cmap: str | None = None,
        parameters: Mapping[str, Any] | None = None,
        level: str = "underlay",
        name: str | None = None,
        visible: bool = True,
        **opts: Any,
    ) -> Self:
        """Draw the assets of a STAC item through a TiTiler tile server.

        Args:
            url: The address of the item's JSON, as the *server* reaches it.
            server: The address of a TiTiler server; see :meth:`cog`.
            assets: The asset's name, or three for red, green and blue.
            rescale: The two values stretched over the colours.
            cmap: The colormap's name on the server, for a single asset.
            parameters: Anything else the server reads.
            level: `"underlay"` (default) keeps it behind the data; `"overlay"` puts it on top.
            name: The caller's own name for the layer, used as its id and label; `None` generates one.
            visible: Whether the layer is drawn.
            **opts: Extra HoloViews style options, such as `alpha`.

        Returns:
            The same map instance, so builder calls chain.

        Raises:
            ValueError: when `server` is not an http(s) address, or the map is not drawn in Web Mercator.
        """
        asked = {
            "assets": assets,
            **_titiler_style(rescale, cmap),
            **dict(parameters or {}),
        }
        address = titiler_url(server, "stac", url, asked)
        return self.tiles(address, level=level, name=name, visible=visible, **opts)

    def _draw_basemap(
        self,
        provider: Any,
        *,
        level: str,
        api_key: Any,
        preset: dict | None,
        name: str | None,
        visible: bool,
        caller: str,
        **opts: Any,
    ) -> Self:
        """Record and draw a basemap/tiles layer — the shared body of :meth:`basemap` and :meth:`tiles`.

        Args:
            provider: A provider name / keyed preset / ``xyzservices.TileProvider`` (from :meth:`basemap`), or
                a raw URL template (from :meth:`tiles`). The drawer's ``_build_tiles`` resolves it either way.
            level: ``"underlay"`` or ``"overlay"`` — where the layer sits relative to the data.
            api_key: Credential for a keyed provider/preset, or ``None``.
            preset: A keyed preset's own keywords, or ``None``.
            name: The caller's name for the layer, or ``None``.
            visible: Whether the layer is drawn.
            caller: The public method asking, named in the refusals.
            **opts: Extra HoloViews style options applied to the tile element.

        Returns:
            The same map instance (chainable). On a non-3857 display CRS the layer draws as a static
            reprojected image rather than live tiles (#944); see :meth:`basemap`.
        """
        _require_holoviz()
        # A non-3857 display CRS is no longer refused: live Bokeh tiles are Web-Mercator-only, but the drawer
        # fetches a static RGB mosaic and warps it into the display CRS (#944), as it already does for a
        # non-Mercator projection(). The Natural-Earth features and the other Bokeh-only decorations still
        # guard on crs=3857 — this reprojection is wired for basemap/tiles alone.
        # An explicit basemap()/tiles() call supersedes any provider passed to the constructor, so render()'s
        # one-shot hook does not also prepend a second basemap (L2).
        self._tiles_provider = None
        warn_of_a_missing_carto_key(
            provider, api_key, call=f"InteractiveMap.{caller}()"
        )
        described = _provider_description(provider)
        if isinstance(provider, str) and described != provider:
            logger.warning(
                f"{caller}(): the address holds a key or a signature, which is kept out of the figure; a stored "
                "figure draws this layer without it. A page saved now still has it, so do not publish that page"
            )
        # A provider object is an `xyzservices.TileProvider`: a `dict` subclass whose fields include the
        # service's API key, so freezing it into the description wrote the key into every saved figure
        # (review R-C1) and thawed it back as a plain dict the engine cannot draw from (review R-H2). It is
        # held beside the layer, and described by its key-free URL template.
        held: dict = {"provider": provider}
        described_opts = describe_opts(held, opts)
        return self.add_layer(
            None,
            name=name,
            visible=visible,
            kind="basemap",
            # `level="overlay"` asks for a basemap drawn *over* the data — a labels-and-roads layer on top
            # of imagery, say — so it declares the band that overrides its kind's.
            band="overlay" if level == "overlay" else None,
            key=api_key,
            held=held,
            symbology=Symbology(
                props={
                    "via": "tiles",
                    "provider": described,
                    "level": level,
                    "preset": dict(preset or {}),
                    "opts": described_opts,
                }
            ),
        )

    def _build_tiles(self, provider: Any, api_key: Any, **preset: Any) -> Any:
        """Resolve ``provider`` to a ``gv.WMTS``/``gv.Tiles`` element (name, URL, or xyzservices).

        A name is looked up in GeoViews' own catalog first and in the wider ``xyzservices`` one after it,
        so every name a figure can be **described** by is a name that can be **drawn** — which is what a
        provider written down as its name needs (review M9; see :func:`_catalogued_tiles`).

        Args:
            provider: A ``geoviews.tile_sources`` name, any ``xyzservices`` provider name
                (``"Esri.ArcticImagery"``), a keyed preset name, a raw ``{Z}/{X}/{Y}`` URL, or an
                ``xyzservices.TileProvider``.
            api_key: Credential for a keyed provider or preset.
            **preset: A keyed preset's own keywords, e.g. ``date`` / ``flavour``.

        Returns:
            The tile element (a fresh clone for catalog names — the shared instance is never mutated).

        Raises:
            ValueError: for a provider name neither catalog knows, or when preset keywords are passed with
                a provider that is not a keyed preset.
            ImportError: when a keyed provider needs an ``api_key`` that was not supplied.
        """
        gv, _ = _require_holoviz()
        keyed = None
        if not preset or is_keyed_basemap(provider):
            # `resolve` ignores a preset given to a CARTO raster, which the refusal below has to see.
            keyed = KeyedTileSource.resolve(provider, api_key=api_key, preset=preset)
        if keyed is not None:
            # A keyed source resolves to a URL with the credential already substituted; GeoViews wants the
            # tile placeholders upper-cased.
            # NICFI is non-commercial-only, so the attribution is a licence obligation the other two
            # tiers already carry. Bokeh's slot for it is the tile source's own `attribution`, which is
            # what its attribution control renders; reaching it needs a plot hook.
            hooks = [_attribution_hook(keyed.attribution)]
            covered = self._display_bounds(keyed.bounds)
            if (
                covered is not None
            ):  # declare a partial-coverage service to the engine (#233)
                logger.info(
                    f"tiles({provider!r}): the provider covers {keyed.bounds} (lon/lat) only, so that "
                    "box is declared as the map's pannable range — data outside it will be framed by "
                    "the limit rather than by the data"
                )
                hooks.append(_coverage_hook(covered))
            return gv.WMTS(_upper_placeholders(keyed.tile_url(api_key))).opts(
                hooks=hooks
            )
        if preset:
            raise ValueError(
                f"tiles({provider!r}) takes no preset keywords; {sorted(preset)} apply only to a keyed "
                f"preset such as 'Planet.NICFI'"
            )
        if isinstance(provider, str) and "://" in provider:  # raw XYZ/WMTS URL template
            return gv.WMTS(provider)
        if isinstance(provider, str):
            sources = gv.tile_sources.tile_sources
            if provider not in sources:
                # Not in GeoViews' own catalog, which spells `Esri.ArcticImagery` as `EsriArcticImagery`
                # and carries 32 of the 880 services `xyzservices` does. A figure describes a provider by
                # name whenever its URL is one the credential guard refuses, so a name this tier cannot
                # resolve is a figure that writes cleanly and then raises when it is drawn back (review M9).
                return _catalogued_tiles(provider, api_key, known=sources)
            if "stadia" in provider.lower() and api_key is None:
                raise ImportError(
                    f"tile provider {provider!r} needs an api_key (Stadia/Stamen require a key for "
                    "non-local use); pass tiles(provider, api_key=...)"
                )
            return sources[provider].clone()
        return gv.WMTS(
            provider
        )  # an xyzservices.TileProvider (or any gv.WMTS-accepted object)

    def _display_bounds(self, bounds: tuple | None) -> tuple | None:
        """Reproject a keyed provider's lon/lat coverage into the display CRS (#233).

        Args:
            bounds: ``(west, south, east, north)`` in lon/lat, or ``None`` for a global service.

        Returns:
            ``(x0, y0, x1, y1)`` in the display CRS, or ``None`` when the service declares no coverage —
            a global service needs no declaration, so nothing is forwarded for it.
        """
        if not bounds:
            return None
        west, south, east, north = bounds
        (x0, x1), (y0, y1) = self._to_display_xy([west, east], [south, north], 4326)
        return (x0, y0, x1, y1)

    def list_tile_providers(self) -> list:
        """Return the sorted catalog of named ``geoviews.tile_sources`` providers.

        Returns:
            GeoViews' own catalog — 32 names, measured against the installed version. It is a *subset* of
            what :meth:`tiles` accepts, not the whole of it: a name GeoViews does not hold falls back to
            the `xyzservices` catalog, which carries 880. The narrower list is deliberate — a caller
            reading it wants the names this tier offers rather than every service in the world — so read
            it as "the catalogued names", not as "the accepted names".
        """
        gv, _ = _require_holoviz()
        return sorted(gv.tile_sources.tile_sources)

    def coastlines(
        self,
        resolution: str = "110m",
        *,
        name: str | None = None,
        visible: bool = True,
        **opts: Any,
    ) -> Self:
        """Add the Natural-Earth coastline on top of the data layers.

        Args:
            resolution: Natural-Earth scale — ``"110m"`` (default), ``"50m"`` or ``"10m"``.
            name: The caller's own name for the layer, used as its id and its label; ``None``
                (default) generates one from the kind, and a name already on the map is suffixed
                ``-2``, ``-3``, … (#321).
            visible: Whether the layer is drawn. ``False`` builds it hidden **and** describes it
                hidden — before, the flag fell through ``**opts`` to HoloViews, which hid the
                element while the figure went on calling it visible (#327).
            **opts: Extra HoloViews style options applied to the feature element.

        Returns:
            The same map instance, so builder calls chain.

        Examples:
            - Add a medium-resolution coastline on top of the data:
                ```python
                >>> from digitalearth.interactive import InteractiveMap         # doctest: +SKIP
                >>> m = InteractiveMap().coastlines(resolution="50m")           # doctest: +SKIP
                >>> len(m.layers)                                               # doctest: +SKIP
                1

                ```

        Raises:
            ValueError: when the display CRS is not Web Mercator.
        """
        _require_holoviz()
        # Refused here, because the message names the builder the caller called.
        self._require_web_mercator("coastlines")
        held: dict = {}
        described_opts = describe_opts(held, opts)
        return self.add_layer(
            None,
            name=name,
            visible=visible,
            kind="coastlines",
            held=held,
            symbology=Symbology(
                props={
                    "via": "coastlines",
                    "resolution": resolution,
                    "opts": described_opts,
                }
            ),
        )

    def features(
        self,
        *,
        land: bool = False,
        ocean: bool = False,
        borders: bool = False,
        rivers: bool = False,
        lakes: bool = False,
        states: bool = False,
        resolution: str = "110m",
        name: str | None = None,
        visible: bool = True,
        **opts: Any,
    ) -> Self:
        """Add Natural-Earth context layers (land/ocean/lakes beneath the data, borders/rivers on top).

        The flag-per-layer form, kept as the way to request several layers in one call. The six named
        methods (:meth:`coastlines`, :meth:`borders`, :meth:`land`, :meth:`ocean`, :meth:`lakes`,
        :meth:`rivers`) are the canonical cross-tier surface (#253) and delegate here.

        Args:
            land: Draw the land polygons (underlay).
            ocean: Draw the ocean polygons (underlay).
            borders: Draw country borders (overlay).
            rivers: Draw river centerlines (overlay).
            lakes: Draw lake polygons (underlay — the band the registry files ``lakes`` under, which is
                where :meth:`lakes` draws them: beneath the data, with land and ocean).
            states: Draw Natural-Earth admin-1 state/province borders (overlay).
            resolution: Natural-Earth scale — ``"110m"`` (default), ``"50m"`` or ``"10m"``.
            name: The caller's own name for the layer, used as its id and its label; ``None``
                (default) generates one from each feature's kind. This call draws **one layer per
                requested feature**, so a single name is shared by all of them and the second and later
                take ``-2``, ``-3``, … — which is what :meth:`land`, :meth:`ocean` and their four
                siblings avoid, each asking for one feature and so taking the name exactly (#321).
            visible: Whether the requested features are drawn. ``False`` builds them hidden **and**
                describes them hidden — before, the flag fell through ``**opts`` to HoloViews, which hid
                the elements while the figure went on calling them visible (#327).
            **opts: Extra HoloViews style options applied to every requested feature element.

        Returns:
            The same map instance, so builder calls chain.

        Examples:
            - Underlay land and overlay country borders around a raster:
                ```python
                >>> from pyramids.dataset import Dataset                        # doctest: +SKIP
                >>> from digitalearth.interactive import InteractiveMap         # doctest: +SKIP
                >>> dem = Dataset.read_file("examples/data/acc4000.tif")        # doctest: +SKIP
                >>> m = InteractiveMap().field(dem).features(land=True, borders=True)  # doctest: +SKIP
                >>> len(m.layers)                                               # doctest: +SKIP
                3

                ```

        Raises:
            ValueError: when the display CRS is not Web Mercator.
        """
        _require_holoviz()
        self._require_web_mercator("features")
        held: dict = {}
        described_opts = describe_opts(held, opts)
        # `feature`, not `name`: `name` is the caller's own name for the layer, and this loop's variable
        # is the piece of reference geography — two different words that were spelled the same (#321).
        for feature, requested in (
            ("land", land),
            ("ocean", ocean),
            ("borders", borders),
            ("states", states),
            ("rivers", rivers),
            ("lakes", lakes),
        ):
            if requested:
                # Each is its own kind, so a figure says which piece of reference geography it drew —
                # and the registry, not this loop, decides where each is drawn.
                self.add_layer(
                    None,
                    name=name,
                    visible=visible,
                    kind=feature,
                    held=held,
                    symbology=Symbology(
                        props={
                            "via": "natural_earth",
                            "feature": feature,
                            "resolution": resolution,
                            "opts": described_opts,
                        }
                    ),
                )
        return self

    def borders(
        self,
        resolution: str = "110m",
        *,
        name: str | None = None,
        visible: bool = True,
        **opts: Any,
    ) -> Self:
        """Overlay Natural-Earth country borders (one of the six named feature layers, #253).

        Args:
            resolution: Natural-Earth scale — ``"110m"`` (default), ``"50m"`` or ``"10m"``.
            name: The caller's own name for the layer, used as its id and its label; ``None``
                (default) generates one from the kind, and a name already on the figure is suffixed
                ``-2``, ``-3``, … (#321).
            visible: Whether the layer is drawn. ``False`` builds it hidden **and** describes it
                hidden, so a switcher reading the figure agrees with the drawing (#327).
            **opts: Extra HoloViews style options applied to the feature element.

        Returns:
            The same map instance, so builder calls chain.

        Raises:
            ValueError: when the display CRS is not Web Mercator.

        Examples:
            - Name the layer instead of spelling out a ``features`` flag:
                ```python
                >>> from digitalearth.interactive import InteractiveMap        # doctest: +SKIP
                >>> len(InteractiveMap().borders().layers)                     # doctest: +SKIP
                1

                ```
        """
        return self.features(
            borders=True, resolution=resolution, name=name, visible=visible, **opts
        )

    def states(
        self,
        resolution: str = "110m",
        *,
        name: str | None = None,
        visible: bool = True,
        **opts: Any,
    ) -> Self:
        """Overlay Natural-Earth admin-1 state / province borders (``gv.feature.states``) — #677 IBT-6.

        The sub-national counterpart of :meth:`borders` (country borders), drawn in the same overlay band.

        Args:
            resolution: Natural-Earth scale — ``"110m"`` (default), ``"50m"`` or ``"10m"``.
            name: The caller's own name for the layer, used as its id and its label; ``None``
                (default) generates one from the kind, and a name already on the figure is suffixed
                ``-2``, ``-3``, … (#321).
            visible: Whether the layer is drawn. ``False`` builds it hidden **and** describes it
                hidden, so a switcher reading the figure agrees with the drawing (#327).
            **opts: Extra HoloViews style options applied to the feature element.

        Returns:
            The same map instance, so builder calls chain.

        Raises:
            ValueError: when the display CRS is not Web Mercator.
        """
        return self.features(
            states=True, resolution=resolution, name=name, visible=visible, **opts
        )

    def reference_line(
        self,
        value: float,
        *,
        axis: str = "y",
        name: str | None = None,
        visible: bool = True,
        **opts: Any,
    ) -> Self:
        """Overlay a horizontal or vertical reference line (``hv.HLine``/``hv.VLine``) — #677 IBT-12.

        Args:
            value: The constant the line is drawn at, in the map's display coordinates (Web-Mercator metres).
            axis: ``"y"`` (default) draws a horizontal line at ``value`` (``hv.HLine``); ``"x"`` draws a
                vertical line at ``value`` (``hv.VLine``).
            name: The caller's own name for the layer; ``None`` generates one from the kind (a repeat is
                suffixed ``-2``, ``-3``, …).
            visible: Whether the layer is drawn.
            **opts: HoloViews style options applied to the element (e.g. ``color``, ``line_dash``).

        Returns:
            The same map instance, so builder calls chain.

        Raises:
            ValueError: when ``axis`` is not ``"x"`` or ``"y"``.
        """
        _require_holoviz()
        if axis not in ("x", "y"):
            raise ValueError(f"axis must be 'x' or 'y', not {axis!r}")
        held: dict = {}
        described_opts = describe_opts(held, opts)
        return self.add_layer(
            None,
            name=name,
            visible=visible,
            kind="reference",
            held=held,
            symbology=Symbology(
                props={
                    "via": "reference",
                    "mode": "line",
                    "axis": axis,
                    "value": value,
                    "opts": described_opts,
                }
            ),
        )

    def reference_band(
        self,
        low: float,
        high: float,
        *,
        axis: str = "y",
        name: str | None = None,
        visible: bool = True,
        **opts: Any,
    ) -> Self:
        """Overlay a shaded reference band between two constants (``hv.HSpan``/``hv.VSpan``) — #677 IBT-12.

        Args:
            low: The band's lower bound, in the map's display coordinates (Web-Mercator metres).
            high: The band's upper bound, same coordinates.
            axis: ``"y"`` (default) shades a horizontal band between ``low`` and ``high`` (``hv.HSpan``);
                ``"x"`` shades a vertical band (``hv.VSpan``).
            name: The caller's own name for the layer; ``None`` generates one from the kind.
            visible: Whether the layer is drawn.
            **opts: HoloViews style options applied to the element (e.g. ``color``, ``alpha``).

        Returns:
            The same map instance, so builder calls chain.

        Raises:
            ValueError: when ``axis`` is not ``"x"`` or ``"y"``.
        """
        _require_holoviz()
        if axis not in ("x", "y"):
            raise ValueError(f"axis must be 'x' or 'y', not {axis!r}")
        held: dict = {}
        described_opts = describe_opts(held, opts)
        return self.add_layer(
            None,
            name=name,
            visible=visible,
            kind="reference",
            held=held,
            symbology=Symbology(
                props={
                    "via": "reference",
                    "mode": "band",
                    "axis": axis,
                    "low": low,
                    "high": high,
                    "opts": described_opts,
                }
            ),
        )

    def nightshade(
        self,
        when: Any,
        *,
        refraction: float = -0.83,
        n: int = 720,
        name: str | None = None,
        visible: bool = True,
        **opts: Any,
    ) -> Self:
        """Overlay the day/night terminator's night side at one instant (``gv.Polygons``) — #677 IBT-14.

        The terminator geometry is computed by cleopatra (``cleopatra.basemap.solar.night_polygon``) and drawn
        as a lon/lat polygon GeoViews reprojects to the Web-Mercator display.

        Args:
            when: A timezone-aware :class:`~datetime.datetime` — the instant the terminator is drawn for.
            refraction: Solar-altitude offset (degrees) defining the terminator; the default ``-0.83``
                matches the apparent sunset/sunrise horizon.
            n: Number of points sampled along the terminator (its resolution), matching the static tier.
            name: The caller's own name for the layer; ``None`` generates one from the kind.
            visible: Whether the layer is drawn.
            **opts: HoloViews style options applied to the element (e.g. ``fill_alpha``, ``fill_color``).

        Returns:
            The same map instance, so builder calls chain.
        """
        _require_holoviz()
        held: dict = {}
        described_opts = describe_opts(held, opts)
        return self.add_layer(
            None,
            name=name,
            visible=visible,
            kind="nightshade",
            held=held,
            symbology=Symbology(
                props={
                    "via": "solar",
                    "when": when.isoformat(),
                    "refraction": refraction,
                    "n": n,
                    "opts": described_opts,
                }
            ),
        )

    def tissot(
        self,
        lons: Any,
        lats: Any,
        radius_m: float,
        *,
        n: int = 64,
        name: str | None = None,
        visible: bool = True,
        **opts: Any,
    ) -> Self:
        """Overlay Tissot's indicatrices — equal-ground-radius circles (``gv.Polygons``) — #677 IBT-14.

        Each circle has the same radius on the ground (``radius_m``); their varying shape on the map reveals
        the projection's distortion. The circle geometry is cleopatra's
        (``cleopatra.basemap.solar.tissot_circles``), drawn as lon/lat polygons GeoViews reprojects.

        Args:
            lons: Circle-centre longitudes (degrees).
            lats: Circle-centre latitudes (degrees), the same length as ``lons``.
            radius_m: Each circle's ground radius, in metres.
            n: Number of points sampled around each circle (matches the static tier and cleopatra).
            name: The caller's own name for the layer; ``None`` generates one from the kind.
            visible: Whether the layer is drawn.
            **opts: HoloViews style options applied to the element (e.g. ``fill_alpha``, ``line_color``).

        Returns:
            The same map instance, so builder calls chain.
        """
        _require_holoviz()
        held: dict = {}
        described_opts = describe_opts(held, opts)
        return self.add_layer(
            None,
            name=name,
            visible=visible,
            kind="tissot",
            held=held,
            symbology=Symbology(
                props={
                    "via": "solar",
                    "lons": list(lons),
                    "lats": list(lats),
                    "radius_m": radius_m,
                    "n": n,
                    "opts": described_opts,
                }
            ),
        )

    def land(
        self,
        resolution: str = "110m",
        *,
        name: str | None = None,
        visible: bool = True,
        **opts: Any,
    ) -> Self:
        """Fill Natural-Earth land polygons beneath the data (one of the six named layers, #253).

        Args:
            resolution: Natural-Earth scale — ``"110m"`` (default), ``"50m"`` or ``"10m"``.
            name: The caller's own name for the layer, used as its id and its label; ``None``
                (default) generates one from the kind, and a name already on the figure is suffixed
                ``-2``, ``-3``, … (#321).
            visible: Whether the layer is drawn. ``False`` builds it hidden **and** describes it
                hidden, so a switcher reading the figure agrees with the drawing (#327).
            **opts: Extra HoloViews style options applied to the feature element.

        Returns:
            The same map instance, so builder calls chain.

        Raises:
            ValueError: when the display CRS is not Web Mercator.

        Examples:
            - Name the layer instead of spelling out a ``features`` flag:
                ```python
                >>> from digitalearth.interactive import InteractiveMap        # doctest: +SKIP
                >>> len(InteractiveMap().land().layers)                        # doctest: +SKIP
                1

                ```
            - Land is an **underlay**: its band draws it beneath the data, so a data layer added before
              it still ends up drawn on top:
                ```python
                >>> from pyramids.dataset import Dataset                       # doctest: +SKIP
                >>> from digitalearth.interactive import InteractiveMap        # doctest: +SKIP
                >>> dem = Dataset.read_file("examples/data/acc4000.tif")       # doctest: +SKIP
                >>> m = InteractiveMap().field(dem).land()                     # doctest: +SKIP
                >>> [layer.group for layer in m.layers]                        # doctest: +SKIP
                ['Land', 'Image']

                ```
            - A finer Natural-Earth scale is one argument, and style options ride along:
                ```python
                >>> from digitalearth.interactive import InteractiveMap        # doctest: +SKIP
                >>> m = InteractiveMap().land(resolution="50m", alpha=0.3)     # doctest: +SKIP
                >>> len(m.layers)                                              # doctest: +SKIP
                1

                ```
        """
        return self.features(
            land=True, resolution=resolution, name=name, visible=visible, **opts
        )

    def ocean(
        self,
        resolution: str = "110m",
        *,
        name: str | None = None,
        visible: bool = True,
        **opts: Any,
    ) -> Self:
        """Fill Natural-Earth ocean polygons beneath the data (one of the six named layers, #253).

        Args:
            resolution: Natural-Earth scale — ``"110m"`` (default), ``"50m"`` or ``"10m"``.
            name: The caller's own name for the layer, used as its id and its label; ``None``
                (default) generates one from the kind, and a name already on the figure is suffixed
                ``-2``, ``-3``, … (#321).
            visible: Whether the layer is drawn. ``False`` builds it hidden **and** describes it
                hidden, so a switcher reading the figure agrees with the drawing (#327).
            **opts: Extra HoloViews style options applied to the feature element.

        Returns:
            The same map instance, so builder calls chain.

        Raises:
            ValueError: when the display CRS is not Web Mercator.

        Examples:
            - Name the layer instead of spelling out a ``features`` flag:
                ```python
                >>> from digitalearth.interactive import InteractiveMap        # doctest: +SKIP
                >>> len(InteractiveMap().ocean().layers)                       # doctest: +SKIP
                1

                ```
            - Ocean is an **underlay** too, so it sits beneath data added before it — a background
              for a land-only raster rather than a mask over it:
                ```python
                >>> from pyramids.dataset import Dataset                       # doctest: +SKIP
                >>> from digitalearth.interactive import InteractiveMap        # doctest: +SKIP
                >>> dem = Dataset.read_file("examples/data/acc4000.tif")       # doctest: +SKIP
                >>> m = InteractiveMap().field(dem).ocean()                    # doctest: +SKIP
                >>> [layer.group for layer in m.layers]                        # doctest: +SKIP
                ['Ocean', 'Image']

                ```
            - The two underlays compose, in the order they were asked for, both beneath the data:
                ```python
                >>> from digitalearth.interactive import InteractiveMap        # doctest: +SKIP
                >>> m = InteractiveMap().ocean().land()                        # doctest: +SKIP
                >>> [layer.group for layer in m.layers]                        # doctest: +SKIP
                ['Ocean', 'Land']

                ```
        """
        return self.features(
            ocean=True, resolution=resolution, name=name, visible=visible, **opts
        )

    def lakes(
        self,
        resolution: str = "110m",
        *,
        name: str | None = None,
        visible: bool = True,
        **opts: Any,
    ) -> Self:
        """Fill Natural-Earth lake polygons beneath the data (one of the six named layers, #253).

        Args:
            resolution: Natural-Earth scale — ``"110m"`` (default), ``"50m"`` or ``"10m"``.
            name: The caller's own name for the layer, used as its id and its label; ``None``
                (default) generates one from the kind, and a name already on the figure is suffixed
                ``-2``, ``-3``, … (#321).
            visible: Whether the layer is drawn. ``False`` builds it hidden **and** describes it
                hidden, so a switcher reading the figure agrees with the drawing (#327).
            **opts: Extra HoloViews style options applied to the feature element.

        Returns:
            The same map instance, so builder calls chain.

        Raises:
            ValueError: when the display CRS is not Web Mercator.

        Examples:
            - Name the layer instead of spelling out a ``features`` flag:
                ```python
                >>> from digitalearth.interactive import InteractiveMap        # doctest: +SKIP
                >>> len(InteractiveMap().lakes().layers)                       # doctest: +SKIP
                1

                ```
            - Lakes are an **underlay**, like land and ocean: the registry files all three as ground
              cover, so a lake polygon is drawn beneath a data layer added before it rather than over it.
              Inland water that must read on top of an opaque raster is :meth:`rivers` — the line
              geography is the half of the pair drawn above the data:
                ```python
                >>> from pyramids.dataset import Dataset                       # doctest: +SKIP
                >>> from digitalearth.interactive import InteractiveMap        # doctest: +SKIP
                >>> dem = Dataset.read_file("examples/data/acc4000.tif")       # doctest: +SKIP
                >>> m = InteractiveMap().field(dem).lakes()                    # doctest: +SKIP
                >>> [layer.group for layer in m.layers]                        # doctest: +SKIP
                ['Lakes', 'Image']

                ```
            - Chain the named layers to build the hydrography context in one line:
                ```python
                >>> from digitalearth.interactive import InteractiveMap        # doctest: +SKIP
                >>> len(InteractiveMap().lakes().rivers().coastlines().layers)  # doctest: +SKIP
                3

                ```
        """
        return self.features(
            lakes=True, resolution=resolution, name=name, visible=visible, **opts
        )

    def rivers(
        self,
        resolution: str = "110m",
        *,
        name: str | None = None,
        visible: bool = True,
        **opts: Any,
    ) -> Self:
        """Overlay Natural-Earth river centerlines (one of the six named layers, #253).

        Args:
            resolution: Natural-Earth scale — ``"110m"`` (default), ``"50m"`` or ``"10m"``.
            name: The caller's own name for the layer, used as its id and its label; ``None``
                (default) generates one from the kind, and a name already on the figure is suffixed
                ``-2``, ``-3``, … (#321).
            visible: Whether the layer is drawn. ``False`` builds it hidden **and** describes it
                hidden, so a switcher reading the figure agrees with the drawing (#327).
            **opts: Extra HoloViews style options applied to the feature element.

        Returns:
            The same map instance, so builder calls chain.

        Raises:
            ValueError: when the display CRS is not Web Mercator.

        Examples:
            - Name the layer instead of spelling out a ``features`` flag:
                ```python
                >>> from digitalearth.interactive import InteractiveMap        # doctest: +SKIP
                >>> len(InteractiveMap().rivers().layers)                      # doctest: +SKIP
                1

                ```
            - Rivers are an **overlay**: their band draws them over the data, so the centerlines are drawn
              over the raster they describe:
                ```python
                >>> from pyramids.dataset import Dataset                       # doctest: +SKIP
                >>> from digitalearth.interactive import InteractiveMap        # doctest: +SKIP
                >>> dem = Dataset.read_file("examples/data/acc4000.tif")       # doctest: +SKIP
                >>> m = InteractiveMap().field(dem).rivers(resolution="50m")   # doctest: +SKIP
                >>> [layer.group for layer in m.layers]                        # doctest: +SKIP
                ['Image', 'Rivers']

                ```
            - Style options reach the element, so the centerlines can be toned down:
                ```python
                >>> from digitalearth.interactive import InteractiveMap        # doctest: +SKIP
                >>> m = InteractiveMap().rivers(line_width=0.5, alpha=0.6)     # doctest: +SKIP
                >>> len(m.layers)                                              # doctest: +SKIP
                1

                ```
        """
        return self.features(
            rivers=True, resolution=resolution, name=name, visible=visible, **opts
        )

    def _to_display_xy(self, lon: Any, lat: Any, crs: Any) -> tuple:
        """Reproject ``(lon, lat)`` from ``crs`` to the display CRS via pyramids.

        Uses ``pyramids.feature.geometry.reproject_coordinates`` (pyramids owns the pyproj call —
        this package never imports pyproj/cartopy). A no-op when ``crs`` already equals the display
        CRS.

        Args:
            lon: X / longitude in ``crs`` (scalar or 1-D).
            lat: Y / latitude in ``crs`` (scalar or 1-D).
            crs: The CRS of ``lon``/``lat`` (EPSG int / string).

        Returns:
            ``(x, y)`` lists in the display CRS.
        """
        import numpy as np

        xs = np.atleast_1d(lon).astype(float).tolist()
        ys = np.atleast_1d(lat).astype(float).tolist()
        if same_crs(crs, self.crs):
            return xs, ys
        from pyramids.feature.geometry import reproject_coordinates

        return reproject_coordinates(xs, ys, from_crs=crs, to_crs=self.crs)

    def text(
        self,
        lon: Any,
        lat: Any,
        s: str,
        *,
        crs: Any = 4326,
        name: str | None = None,
        visible: bool = True,
        **opts: Any,
    ) -> Self:
        """Add a single text annotation at ``(lon, lat)`` (reprojected to the display CRS).

        Args:
            lon: X / longitude of the label anchor, in ``crs``.
            lat: Y / latitude of the label anchor, in ``crs``.
            s: The text to draw.
            crs: CRS of ``lon``/``lat`` (default EPSG:4326); reprojected to the display CRS via
                pyramids.
            name: The caller's own name for the layer, used as its id and its label; ``None``
                (default) generates one from the kind, and a name already on the map is suffixed
                ``-2``, ``-3``, … (#321).
            visible: Whether the layer is drawn. ``False`` builds it hidden **and** describes it
                hidden — before, the flag fell through ``**opts`` to HoloViews, which hid the
                element while the figure went on calling it visible (#327).
            **opts: Extra HoloViews style options applied to the element.

        Returns:
            The same map instance, so builder calls chain.
        """
        _require_holoviz()
        held: dict = {}
        described_opts = describe_opts(held, opts)
        return self.add_layer(
            None,
            name=name,
            visible=visible,
            kind="text",
            held=held,
            symbology=Symbology(
                props={
                    "via": "text",
                    "lon": float(lon),
                    "lat": float(lat),
                    "s": s,
                    "crs": crs_to_json(crs, "InteractiveMap.text(crs=)"),
                    "opts": described_opts,
                }
            ),
        )

    @_skips_off_limb
    def labels(
        self,
        features: Any,
        column: str,
        *,
        priority: str | None = None,
        crs: Any = 4326,
        name: str | None = None,
        visible: bool = True,
        **opts: Any,
    ) -> Self:
        """Add per-feature text labels from a point ``FeatureCollection`` column.

        Args:
            features: A pyramids ``FeatureCollection`` of point geometries; reprojected to the
                display CRS through pyramids when needed.
            column: The attribute column whose values are drawn as labels.
            priority: A numeric column, such as the population. Where labels would cover each other, the ones with
                the highest number are drawn, and others appear as the viewer zooms in. That needs a live kernel or
                a served app; a saved page keeps the choice for the whole layer. `None` draws every label.
            crs: Unused when ``features`` carries its own CRS (kept for signature symmetry with
                :meth:`text`); reprojection goes through ``FeatureCollection.to_crs``.
            name: The caller's own name for the layer, used as its id and its label; ``None``
                (default) generates one from the kind, and a name already on the map is suffixed
                ``-2``, ``-3``, … (#321).
            visible: Whether the layer is drawn. ``False`` builds it hidden **and** describes it
                hidden — before, the flag fell through ``**opts`` to HoloViews, which hid the
                element while the figure went on calling it visible (#327).
            **opts: Extra HoloViews style options applied to the element.

        Returns:
            The same map instance, so builder calls chain.

        Raises:
            KeyError: when ``column`` is not a column of ``features``.
        """
        _require_holoviz()
        # Refused here, because the message names the column the caller asked for.
        if column not in getattr(features, "columns", [column]):
            raise KeyError(
                f"labels column {column!r} not found in the feature attributes"
            )
        if priority and priority not in getattr(features, "columns", [priority]):
            raise KeyError(
                f"labels priority column {priority!r} not found in the feature attributes"
            )
        held: dict = {}
        described_opts = describe_opts(held, opts)
        return self.add_layer(
            None,
            name=name,
            visible=visible,
            kind="labels",
            source=features,
            held=held,
            symbology=Symbology(
                props={
                    "via": "labels",
                    "column": column,
                    "priority": priority,
                    "opts": described_opts,
                }
            ),
        )
