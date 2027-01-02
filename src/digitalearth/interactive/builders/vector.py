"""VectorMixin — vector builders for :class:`~digitalearth.interactive.map.InteractiveMap`.

Owns ``points`` / ``lines`` / ``polygons`` / ``choropleth`` (DI.1b) and the u/v vector fields
``vectorfield`` / ``streamlines`` / ``barbs`` (DI.5, recipe I6), the densities (DI.6) and graphs (DI.15).

Vector layers come straight from the GeoDataFrame pyramids hands over (``FeatureCollection`` *is a*
GeoDataFrame) — GeoViews reads the geometry column natively, so **no shapely/geopandas import** is ever
needed here. The data CRS is declared via ``gv.util.process_crs(self.crs)``: GeoViews builds the cartopy
CRS object *internally* (the hvPlot pattern), keeping cartopy out of this package (DX.3). Reprojection to
the display CRS happens upstream in pyramids (``FeatureCollection.to_crs``) before the element is built.

`barbs` takes its options in matplotlib's words, on the live map as in a saved image. A notebook shows a map with barbs
in a frame of its own, because the browser needs one more script for them.
"""

import os
import warnings
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from typing import TYPE_CHECKING, Any, Self

from digitalearth.base.areafills import AreaFill, blended
from digitalearth.base.arrays import component_bands
from digitalearth.base.ask import UNSET, Ask, Maybe, asked_record
from digitalearth.base.bigdata import refuse_complex_polygons
from digitalearth.base.crs import reproject
from digitalearth.base.geodesic import along_great_circle
from digitalearth.base.guards import reject_raster, require_vector
from digitalearth.base.spec import (
    DEFAULT_BAND,
    Encoding,
    LayerSpec,
    Symbology,
)
from digitalearth.base.symbology import cmap_name, described_cmap, sample_cmap
from digitalearth.interactive.builders.colour import (
    ColourRequest,
    _as_labels,
    _classifiable,
    whole_range,
    with_decimal_colours,
)
from digitalearth.interactive.builders.flowlines import arrow_heads, flow_lines
from digitalearth.interactive.builders.in_view import GeometryInView
from digitalearth.interactive.builders.sizes import (
    PIXELS,
    GroundRadius,
    SizeBy,
    refuse_other_shapes,
    size_channel,
    size_options,
    sized_frame,
)
from digitalearth.interactive.charts.charts import density_reach
from digitalearth.interactive.core.base import (
    _masked_to_nan,
    _require_holoviz,
    _skips_off_limb,
    describe,
    describe_opts,
    describe_style,
    free_axes,
    held_props,
    style_value,
)
from digitalearth.interactive.render.style_fold import limits_scale

if TYPE_CHECKING:  # pragma: no cover - resolved by the type checker, never at runtime
    from digitalearth.interactive.core.base import InteractiveMapBase as _MixinBase
else:  # at runtime the mixin stays a plain class, so the composed MRO is unchanged
    _MixinBase = object


#: How a point layer names itself in a refusal. The big-data threshold's resolution and the refusal of an
#: unclassifiable `scheme=` speak for the same public call, so they share the one spelling — as
#: `Map.points()` does on the static tier.
#: What an unstyled marker is drawn at on this tier. The value left `points`' signature with #334 — a style
#: keyword's default is now :data:`~digitalearth.base.ask.UNSET`, so the builder can tell an ask from its own
#: default — and this is where it lives instead, cited by name from the docstring that used to show it.
POINT_SIZE = 6.0

_POINTS_CALLER = "InteractiveMap.points()"

_LINES_CALLER = "InteractiveMap.lines()"


def apply_opacity(opacity: float | None, opts: dict) -> None:
    """Write the Core ``opacity`` into ``opts`` under the spelling the engine reads.

    ``opacity`` is what :data:`~digitalearth.base.spec.encoding.CHANNELS` and the Core contract call it, and
    what the web and 3-D tiers take; HoloViews reads ``alpha`` (#332). One place decides that mapping, so no
    builder holds it.

    Args:
        opacity: What the caller passed; ``None`` means "not passed", which is **not** the same as ``1.0``:
            it leaves the engine's own default in force, and leaves a colormap's alpha channel alone.
        opts: The caller's remaining engine keywords, mutated in place.
    """
    if opacity is not None:
        opts["alpha"] = opacity


#: What a caller may set of a :class:`~digitalearth.interactive.builders.in_view.GeometryInView`.
_RESAMPLE_OPTIONS = (
    "tolerance_factor",
    "display_threshold",
    "preserve_topology",
    "zoom_levels",
)


def _resample_props(resample: bool, options: dict | None) -> dict:
    """Return the spec props a layer simplified to the view records, or `{}` when off.

    Args:
        resample: Whether the layer re-simplifies its geometry to the viewport on pan/zoom.
        options: Overrides for :data:`_RESAMPLE_OPTIONS`; `None` keeps its defaults.

    Returns:
        `{}` when `resample` is false, else `{"resample": True, "resample_options": {...}}` holding only
        recognised keys — all JSON scalars, so the layer round-trips through `Symbology.to_dict`.

    Raises:
        ValueError: when `options` names a key outside :data:`_RESAMPLE_OPTIONS`, or `options` is given
            while `resample` is false (a dropped request, refused rather than silently ignored).
    """
    if not resample:
        if options:
            raise ValueError(
                "resample_options= was given but resample=False; set resample=True or drop the options"
            )
        return {}
    options = dict(options or {})
    unknown = sorted(set(options) - set(_RESAMPLE_OPTIONS))
    if unknown:
        raise ValueError(
            f"unknown resample option(s) {unknown}; choose from {list(_RESAMPLE_OPTIONS)}"
        )
    return {"resample": True, "resample_options": options}


def _vector_symbology(
    hv_type: str,
    vdims: Any,
    common: dict,
    labels: Mapping[str, Any] | None = None,
    opts: dict | None = None,
    asked: tuple[str, ...] = (),
    color: Encoding | None = None,
    resample: dict | None = None,
    palette: Any = None,
    great_circle: bool = False,
) -> Symbology:
    """Return the description a vector layer is drawn from.

    Args:
        hv_type: The HoloViews element type the layer is built as — `"Points"`, `"Path"`, `"Polygons"`.
            Recorded under `via` as `"geometry"`: these five draw a frame of geometry, which is what tells
            them apart from the aggregating builders that draw the same kinds.
        vdims: The value dimensions the element carries, or `None`.
        common: The resolved style options, as values — the builder's own half, already described.
        labels: For a layer coloured by category, the column drawn as labels and the label missing rows
            take — what :func:`_as_labels` needs. `None` for every other layer, which draws its column as
            it is.
        opts: The caller's own keywords, already through :func:`describe_opts` — the half a figure can
            carry. The drawer merges these over `common`, which is the precedence the builder applied.
        asked: The style keywords this layer's caller actually named among the builder's *own* parameters,
            in this tier's spelling. A keyword the caller wrote in `**opts` needs no record — that bucket is
            the caller's by construction — but a parameter resolves its default before anything is recorded,
            so the ask has to be recorded to survive (#334). Empty records no key at all, so an unstyled
            layer's description is exactly what it was.
        color: What the layer's colour varies with, as an
            :class:`~digitalearth.base.spec.encoding.Encoding` bound to the column — with the `Scale` it was
            classified through, where there was one. `None` for a layer drawn in one flat colour, which
            publishes no colour encoding at all and so refuses a colour key rather than drawing an empty box
            (order 24). This is a *binding*, not style the builder resolved: it says what the layer **is**,
            which is why an unstyled classified layer still carries it while publishing no constant.
        palette: The colormap a classified layer was asked for (:func:`_palette`).
        great_circle: Whether :func:`draw_vector` lays the line on the geodesic at draw time (#879). Recorded
            only when `True`, so an ordinary layer's description is exactly what it was.

    Returns:
        The symbology. Written by a helper rather than inline at five call sites, so the five kinds cannot
        drift in what they record.
    """
    return Symbology(
        encodings={} if color is None else {"color": color},
        props={
            "via": "geometry",
            "hv_type": hv_type,
            "vdims": list(vdims) if vdims else None,
            "common": dict(common),
            "labels": dict(labels) if labels else None,
            "opts": dict(opts or {}),
            **asked_record(asked),
            **(resample or {}),
            **({"palette": palette} if palette is not None else {}),
            **({"great_circle": True} if great_circle else {}),
        },
    )


def _palette(scheme: Any, cmap: Any) -> Any:
    """Return the colormap a classified layer was asked for, as a figure can hold it, or `None`.

    The layer is styled with one colour a class, which does not say what they were taken from; a dashboard that cuts
    another column into other classes has to know.
    """
    return None if scheme is None else described_cmap(cmap)


#: The HoloViews element each vector kind is built as, so a figure another tier described — which carries the
#: kind but not this tier's ``hv_type`` — can be drawn here. The builders record ``hv_type`` directly; this is
#: the inverse, keyed by the shared kind vocabulary, used only when the prop is absent (cross-tier replay).
_HV_TYPE_FOR_KIND = {
    "points": "Points",
    "lines": "Path",
    "polygons": "Polygons",
    "choropleth": "Polygons",
}


def _foreign_fill(layer: LayerSpec, gdf: Any) -> dict[str, Any]:
    """Return what :func:`draw_vector` reads of a choropleth, for one that another tier described.

    Args:
        layer: The layer.
        gdf: Its table.

    Returns:
        The properties this tier's own builder would have recorded for the same column, classes and colours. Nothing for
        a layer of another kind, or one this tier described.

    Raises:
        ValueError: when the layer does not say which column colours it, or its data has no such column.
    """
    if layer.kind != "choropleth" or "common" in layer.symbology.props:
        return {}
    fill = AreaFill.of(layer)
    fill.values(layer, gdf)
    cmap = fill.cmap or "viridis"
    if fill.scheme is None and isinstance(cmap, tuple):
        # The browser draws each colour of a list as a flat band, and the other tiers blend them.
        cmap = tuple(sample_cmap(blended(cmap), 256))
    plan = ColourRequest(fill.column, fill.scheme, cmap=cmap, clim=fill.limits).plan(
        gdf
    )
    opts: dict[str, Any] = {} if fill.limits is None else {"clim": fill.limits}
    apply_opacity(fill.opacity, opts)
    return {
        "vdims": [fill.column],
        "common": plan.styling,
        "labels": plan.labels,
        "opts": opts,
    }


def draw_vector(interactive_map: Any, data: Any, layer: LayerSpec) -> Any:
    """Build the HoloViews element for any of the kinds that share the vector shape.

    Points, lines, polygons and both choropleth paths are one GeoDataFrame turned into one typed element
    and styled, differing only in the type, the value dimensions and the resolved style — which is why they
    share a drawer as well as a registration funnel.

    Args:
        interactive_map: The map being drawn.
        data: The layer's source — the feature collection it draws.
        layer: The layer's description.

    Returns:
        A :class:`~digitalearth.interactive.render.renderer.DrawnLayer`.

    Raises:
        ValueError: when another tier described a choropleth without the column that colours it, or its data has no
            such column.

    Examples:
        - A line layer is drawn from the caller's own two points:
            ```python
            >>> from pyramids.feature import FeatureCollection
            >>> from digitalearth.interactive import InteractiveMap
            >>> from digitalearth.interactive.builders.vector import draw_vector
            >>> route = {
            ...     "type": "Feature",
            ...     "geometry": {
            ...         "type": "LineString",
            ...         "coordinates": [[4.76, 52.31], [-118.41, 33.94]],
            ...     },
            ...     "properties": {"route": "ams-lax"},
            ... }
            >>> routes = FeatureCollection.from_features([route], crs=4326)
            >>> m = InteractiveMap(crs=4326).lines(routes, name="route")
            >>> drawn = draw_vector(m, routes, m.get_layer("route"))
            >>> len(drawn.element.data.geometry.iloc[0].coords)
            2

            ```
        - A layer described with `great_circle` is laid on the shortest path over the ground when it is
          drawn, so the element holds the dense line while the figure keeps the two points it was given:
            ```python
            >>> from pyramids.feature import FeatureCollection
            >>> from digitalearth.interactive import InteractiveMap
            >>> from digitalearth.interactive.builders.vector import draw_vector
            >>> route = {
            ...     "type": "Feature",
            ...     "geometry": {
            ...         "type": "LineString",
            ...         "coordinates": [[4.76, 52.31], [-118.41, 33.94]],
            ...     },
            ...     "properties": {"route": "ams-lax"},
            ... }
            >>> routes = FeatureCollection.from_features([route], crs=4326)
            >>> m = InteractiveMap(crs=4326).lines(routes, great_circle=True, name="route")
            >>> drawn = draw_vector(m, routes, m.get_layer("route"))
            >>> len(drawn.element.data.geometry.iloc[0].coords)
            91
            >>> len(m.figure_spec.sources["route"].open().geometry.iloc[0].coords)
            2

            ```

    See Also:
        digitalearth.base.geodesic.along_great_circle: Densifies a `great_circle` layer's lines before they
            are reprojected, and cuts them where they cross the 180th meridian.
    """
    from digitalearth.interactive.app.selection import own_columns_only
    from digitalearth.interactive.render.renderer import DrawnLayer

    props = held_props(interactive_map, layer)
    if props.get("great_circle"):
        # `lines(great_circle=True)` kept the caller's straight line and only recorded the flag; lay it on the
        # geodesic now, before the reproject, so a saved figure stays small and redraws identically (#879).
        data = along_great_circle(data)
    gdf = interactive_map._display_gdf(data, method=layer.kind)
    props = {**props, **_foreign_fill(layer, gdf)}
    hv_type = props.get("hv_type") or _HV_TYPE_FOR_KIND[layer.kind]
    # The size is read before the relabelling below, which turns a column into text.
    gdf, size = sized_frame(gdf, size_channel(layer, hv_type))
    labels = props.get("labels")
    if labels:
        gdf = _as_labels(gdf, labels["column"], labels["missing"])
    # A same-tier figure carries `hv_type`; a figure another tier described carries only the kind, so the
    # element type is derived from it (:data:`_HV_TYPE_FOR_KIND`). The builder's resolved style is likewise
    # absent and falls back to the tier defaults below (`common`/`opts` are `.get`).
    if hv_type == "Polygons":
        # Refuse a layer too complex for GeoViews to tessellate without hanging, before the element is built
        # (#625). Only polygon layers pay the per-part cost; points/lines do not, so the guard is keyed on
        # the element type.
        refuse_complex_polygons(gdf.geometry, caller=f"InteractiveMap.{layer.kind}()")
    # Already a list: `held_props` thaws the described half once, for every key, so this drawer no longer names
    # the ones HoloViews refuses as a tuple (`vdims`, `cmap`, `color_levels`).
    popup = props.get("popup")
    vdims = _carried(props.get("vdims"), gdf, popup, size)
    # The builder's own resolved style, then the caller's raw keywords over it — the precedence the
    # builder applied before the two were split (the description carries the first, the map the second).
    common = dict(props.get("common") or {})
    common.update(dict(props.get("opts") or {}))
    gdf = with_decimal_colours(gdf, common)
    element = interactive_map._vector_element(hv_type, gdf, vdims=vdims)
    bokeh: dict[str, Any] = {"tools": ["hover"], **own_columns_only(element, common)}
    if size is not None:
        bokeh.update(size_options(common, size, key=props.get("size_key", True)))
    added = _added_hooks(interactive_map, layer, hv_type, gdf.columns, common)
    if added:
        own = bokeh.get("hooks") or common.pop("hooks", None) or []
        bokeh["hooks"] = [*own, *added]
    if props.get("resample"):
        if not element.vdims:
            # A tooltip without a column has nothing to say, and the engine cannot redraw one.
            bokeh["tools"] = []
        view = GeometryInView(gdf, **dict(props.get("resample_options") or {}))
        element = _in_view(
            view, partial(interactive_map._vector_element, hv_type, vdims=vdims)
        )
        common.update(whole_range(gdf, common))
    element = interactive_map._styled(element, common=common or None, bokeh=bokeh)
    return DrawnLayer(element=element, style=common)


def _added_hooks(
    interactive_map: Any,
    layer: LayerSpec,
    hv_type: str,
    columns: Any,
    common: dict[str, Any],
) -> list[Any]:
    """Return the hooks for what a layer asks for and the engine has no option for.

    Args:
        interactive_map: The map being drawn.
        layer: The layer's description.
        hv_type: What it is drawn as.
        columns: The columns of its table.
        common: Its style. The hatching is taken out of it.

    Returns:
        One hook each for a selection, a popup and a hatching.
    """
    from digitalearth.interactive.app.selection import (
        SOURCE_ROW,
        popup_hook,
        rows_hook,
    )

    hooks = []
    if SOURCE_ROW in columns:
        hooks.append(rows_hook(interactive_map._drawn_rows, layer.id))
    popup = held_props(interactive_map, layer).get("popup")
    if popup:
        hooks.append(popup_hook(popup))
    hatch = {name: common.pop(name) for name in HATCH_OPTIONS if name in common}
    if hatch:
        hooks.append(hatch_hook(hatch, hv_type))
    return hooks


def _in_view(view: GeometryInView, build: Callable[[Any], Any]) -> Any:
    """Return a layer that draws what the viewer looks at, each time the view moves.

    Args:
        view: The rows and how detailed each view of them is.
        build: Makes the element of some of the rows.

    Returns:
        A `DynamicMap` that follows the view.
    """
    _, hv = _require_holoviz()

    def frame(x_range: Any, y_range: Any) -> Any:
        """Draw the rows in one view."""
        return build(view.at(x_range, y_range))

    return hv.DynamicMap(frame, streams=[hv.streams.RangeXY()])


#: The hatching a polygon layer takes among its style options. Bokeh draws it, and HoloViews has no option for it.
HATCH_OPTIONS = (
    "hatch_pattern",
    "hatch_color",
    "hatch_alpha",
    "hatch_scale",
    "hatch_weight",
)


def _carried(
    vdims: Any, gdf: Any, popup: list[str] | None, size: Encoding | None
) -> list[str] | None:
    """Return the columns a layer's element carries.

    Args:
        vdims: The ones its builder named, or `None` for every column there is.
        gdf: The layer's table.
        popup: The columns its popup shows.
        size: What sizes its markers.

    Returns:
        The named columns with the ones the popup, the size and the selection read; `None` stays `None`.
    """
    from digitalearth.interactive.app.selection import SOURCE_ROW

    if not vdims:
        return None
    sized = [] if size is None else [str(size.field), PIXELS]
    rows = [SOURCE_ROW] if SOURCE_ROW in gdf.columns else []
    return list(dict.fromkeys([*vdims, *(popup or []), *rows, *sized]))


def hatch_hook(options: Mapping[str, Any], hv_type: str) -> Any:
    """Return the HoloViews hook that hatches a layer's polygons.

    Args:
        options: Some of :data:`HATCH_OPTIONS`.
        hv_type: What the layer is drawn as.

    Returns:
        A hook, as `.opts(hooks=[...])` takes.

    Raises:
        ValueError: when the layer has no area to hatch.
    """
    if hv_type != "Polygons":
        raise ValueError(
            f"{sorted(options)} fills an area; {hv_type.lower()} have none"
        )

    def draw(plot: Any, _element: Any) -> None:
        """Set the hatching on the glyph, and on the fainter one Bokeh draws beside a selection."""
        steps = plot.handles["glyph_renderer"]
        for glyph in (steps.glyph, steps.nonselection_glyph):
            if hasattr(glyph, "hatch_pattern"):
                glyph.update(**options)

    # What the hook stands for, so that a map drawn without hooks can say what it leaves out.
    draw.options = tuple(options)  # type: ignore[attr-defined]
    return draw


def draw_box_coords(interactive_map: Any, data: Any, layer: LayerSpec) -> Any:
    """Build a ``segments`` or ``rectangles`` layer from explicit ``(x0, y0, x1, y1)`` columns — #677 IBT-13.

    Unlike the geometry kinds, these read four display-coordinate columns straight off the source frame (no
    reprojection — the coordinates are already in the map's display CRS) and hand them to ``gv.Segments`` /
    ``gv.Rectangles`` as the four-tuple those elements take. The element type is chosen by the layer's kind.

    Args:
        interactive_map: The map being drawn.
        data: The source frame carrying the four coordinate columns named in the description.
        layer: The layer's description.

    Returns:
        A :class:`~digitalearth.interactive.render.renderer.DrawnLayer`.
    """
    from digitalearth.interactive.render.renderer import DrawnLayer

    shapes, where = interactive_map._shapes()
    props = held_props(interactive_map, layer)
    x0, y0, x1, y1 = props["columns"]
    coords = (
        data[x0].to_numpy(),
        data[y0].to_numpy(),
        data[x1].to_numpy(),
        data[y1].to_numpy(),
    )
    kind = shapes.Segments if layer.kind == "segments" else shapes.Rectangles
    element = kind(coords, **where)
    opts = dict(props.get("opts") or {})
    if opts:
        element = element.opts(**opts)
    return DrawnLayer(element=element, style=opts)


#: The reducers `hexbin` colours a hexagon by, each with the name of the numpy function it is. HoloViews' hex
#: aggregation takes the reducer as a numpy callable rather than as a string, and counts through `np.size`,
#: which it recognises by identity.
_HEXBIN_REDUCERS = {
    "count": "size",
    "mean": "mean",
    "sum": "sum",
    "min": "min",
    "max": "max",
    "std": "std",
}


def _hexbin_reducer(aggregator: Any) -> Any:
    """Return the numpy function `hexbin` reduces a value column by under one name.

    The builder calls this for its refusal and the drawer for its answer, so the two cannot disagree about
    which names are known. A name that is not in the table used to fall back to the mean in the drawer, with
    nothing said: `aggregator="median"` drew the mean of each hexagon.

    Args:
        aggregator: The name asked for.

    Returns:
        The numpy function of that name, `np.size` for `"count"`.

    Raises:
        ValueError: when `aggregator` is not one of :data:`_HEXBIN_REDUCERS`, listing the names that are.

    Examples:
        - A known name gives the numpy function of that name, which reduces the values of one hexagon:
            ```python
            >>> from digitalearth.interactive.builders.vector import _hexbin_reducer
            >>> reduce = _hexbin_reducer("max")
            >>> float(reduce([2.0, 60.0, 4.0]))
            60.0

            ```
        - `"count"` is numpy's `size`, which is how the engine recognises a count:
            ```python
            >>> from digitalearth.interactive.builders.vector import _hexbin_reducer
            >>> count = _hexbin_reducer("count")
            >>> count.__name__, int(count([2.0, 60.0, 4.0]))
            ('size', 3)

            ```
        - A name that is not in the table is refused, with the names that are:
            ```python
            >>> from digitalearth.interactive.builders.vector import _hexbin_reducer
            >>> _hexbin_reducer("median")  # doctest: +ELLIPSIS
            Traceback (most recent call last):
                ...
            ValueError: hexbin() got an unknown aggregator 'median'; choose from ['count', 'mean', ...]

            ```
    """
    import numpy as np

    if not isinstance(aggregator, str) or aggregator not in _HEXBIN_REDUCERS:
        raise ValueError(
            f"hexbin() got an unknown aggregator {aggregator!r}; choose from {list(_HEXBIN_REDUCERS)}"
        )
    return getattr(np, _HEXBIN_REDUCERS[aggregator])


def draw_hexbin(interactive_map: Any, data: Any, layer: LayerSpec) -> Any:
    """Bin a layer's points into hexagons and colour them by the described reduction.

    Args:
        interactive_map: The map being drawn.
        data: The layer's source — the points to bin.
        layer: The layer's description.

    Returns:
        A :class:`~digitalearth.interactive.render.renderer.DrawnLayer`.

    Raises:
        KeyError: when the recorded `column` is absent from the reprojected frame — the value column a
            hex is coloured by is only read here, so a name that matches nothing is refused here.
        ValueError: when the layer has a value column and records an aggregator that is not one of
            :data:`_HEXBIN_REDUCERS`.

    Examples:
        - A layer with a value column is reduced by the function its description names, and the column
          becomes the value the hexagons carry:
            ```python
            >>> import holoviews as hv
            >>> from pyramids.feature import FeatureCollection
            >>> from digitalearth.interactive import InteractiveMap
            >>> from digitalearth.interactive.builders.vector import draw_hexbin
            >>> wells = FeatureCollection.from_features(
            ...     [
            ...         {
            ...             "type": "Feature",
            ...             "geometry": {"type": "Point", "coordinates": [lon, 52.0]},
            ...             "properties": {"depth": depth},
            ...         }
            ...         for lon, depth in [(4.0, 2.0), (4.0, 60.0), (5.0, 9.0)]
            ...     ],
            ...     crs=4326,
            ... )
            >>> m = InteractiveMap(crs=4326).hexbin(wells, column="depth", aggregator="sum", name="deep")
            >>> drawn = draw_hexbin(m, wells, m.get_layer("deep"))
            >>> [dim.name for dim in drawn.element.vdims], drawn.style
            (['depth'], {'cmap': 'viridis', 'colorbar': True})
            >>> hv.Store.lookup_options("bokeh", drawn.element, "plot").kwargs["aggregator"].__name__
            'sum'

            ```
        - Without a column there is nothing to reduce, so the points of each hexagon are counted:
            ```python
            >>> import holoviews as hv
            >>> from pyramids.feature import FeatureCollection
            >>> from digitalearth.interactive import InteractiveMap
            >>> from digitalearth.interactive.builders.vector import draw_hexbin
            >>> wells = FeatureCollection.from_features(
            ...     [
            ...         {
            ...             "type": "Feature",
            ...             "geometry": {"type": "Point", "coordinates": [lon, 52.0]},
            ...             "properties": {"depth": depth},
            ...         }
            ...         for lon, depth in [(4.0, 2.0), (4.0, 60.0), (5.0, 9.0)]
            ...     ],
            ...     crs=4326,
            ... )
            >>> m = InteractiveMap(crs=4326).hexbin(wells, name="count")
            >>> drawn = draw_hexbin(m, wells, m.get_layer("count"))
            >>> drawn.element.vdims
            []
            >>> hv.Store.lookup_options("bokeh", drawn.element, "plot").kwargs["aggregator"].__name__
            'size'

            ```
    """
    import numpy as np

    from digitalearth.interactive.render.renderer import DrawnLayer

    props = held_props(interactive_map, layer)
    gdf = interactive_map._display_gdf(data, method="hexbin")
    # Build from explicit display-CRS x/y(/value) arrays, not the geometry GeoDataFrame: GeoViews
    # mis-projects a GeoDataFrame's point geometry at bokeh render time. HoloViews' hex aggregation
    # also needs the reducer as a numpy callable (np.size = count), not a string.
    x = gdf.geometry.x.to_numpy()
    y = gdf.geometry.y.to_numpy()
    # GeoViews lays its hexagons out in Web Mercator whatever CRS the figure is drawn in. The points are already in
    # the map's, so on any other map the plain element bins them where they are.
    shapes, where = interactive_map._shapes()
    make = partial(shapes.HexTiles, kdims=["x", "y"], **where)
    column = props.get("column")
    if column:
        reducer = _hexbin_reducer(props.get("aggregator", "mean"))
        element = make((x, y, gdf[column].to_numpy()), vdims=[column])
    else:  # no value column -> count points per hex (np.size), no value dimension
        reducer = np.size
        element = make((x, y))
    common = {
        "cmap": props.get("cmap"),
        "colorbar": True,
        **dict(props.get("opts") or {}),
    }
    element = interactive_map._styled(
        element,
        common=common,
        bokeh={
            "gridsize": props.get("gridsize"),
            "aggregator": reducer,
            "tools": ["hover"],
        },
    )
    return DrawnLayer(element=element, style=common)


def draw_kde(interactive_map: Any, data: Any, layer: LayerSpec) -> Any:
    """Estimate the density of a layer's points as a bivariate surface.

    Args:
        interactive_map: The map being drawn.
        data: The layer's source — the points whose density is drawn.
        layer: The layer's description.

    Returns:
        A :class:`~digitalearth.interactive.render.renderer.DrawnLayer`.
    """
    from digitalearth.interactive.render.renderer import DrawnLayer

    _, hv = _require_holoviz()
    props = held_props(interactive_map, layer)
    gdf = interactive_map._display_gdf(data, method="kde")
    x, y = gdf.geometry.x.to_numpy(), gdf.geometry.y.to_numpy()
    element = hv.Bivariate((x, y))
    common = {
        "cmap": props.get("cmap"),
        "cut": density_reach(x, y),
        **dict(props.get("opts") or {}),
    }
    filled = props.get("filled")
    bokeh = {"filled": filled, "colorbar": True}
    if interactive_map._projection is not None:
        # The engine traces the shapes while it draws, and has no way to say which CRS they are in.
        from holoviews.operation.stats import bivariate_kde

        asked = {
            name: common.pop(name)
            for name in ("cut", "bandwidth", "levels")
            if name in common
        }
        shapes = bivariate_kde(element, contours=True, filled=filled, **asked)
        kind = "Polygons" if filled else "Contours"
        element = interactive_map._placed(kind, shapes.data, vdims=shapes.vdims)
        common["color"] = shapes.vdims[0].name
        bokeh = {"colorbar": True}
    element = interactive_map._styled(element, common=common, bokeh=bokeh)
    return DrawnLayer(element=element, style=common)


def _refuse_density(density: float) -> None:
    """Refuse a density that is not a share of the whole.

    Args:
        density: What the caller asked for.

    Raises:
        ValueError: when it is not in `(0, 1]`.
    """
    if not 0.0 < density <= 1.0:
        raise ValueError(f"density must be in (0, 1], got {density!r}")


#: The options of `barbs()`, which are matplotlib's, by the name the live map has for them. Of two that mean the same,
#: the later one is taken.
_LIVE_BARBS: Mapping[str, str] = {
    "alpha": "line_alpha",
    "cmap": "cmap",
    "color": "line_color",
    "barbcolor": "line_color",
    "linewidth": "line_width",
    "visible": "visible",
}


def draw_uv_field(interactive_map: Any, data: Any, layer: LayerSpec) -> Any:
    """Build the arrow, barb or streamline field a described u/v layer asks for.

    The three share this drawer because they share their data, one u/v grid. Arrows and barbs are drawn at some of
    its cells, by a glyph of GeoViews'; streamlines are followed through all of them and drawn as paths.

    Args:
        interactive_map: The map being drawn.
        data: The layer's source — the `(u, v)` pair it draws.
        layer: The layer's description.

    Returns:
        A :class:`~digitalearth.interactive.render.renderer.DrawnLayer`.

    Raises:
        ValueError: when the recorded `density` is not in `(0, 1]`.
    """
    from digitalearth.interactive.render.renderer import DrawnLayer

    gv, _ = _require_holoviz()
    props = held_props(interactive_map, layer)
    via = props.get("via")
    u, v = data
    band, density = props.get("band"), float(props.get("density", 1.0))
    shapes, where = interactive_map._shapes()
    opts = dict(props.get("opts") or {})
    if via == "streamlines":
        _refuse_density(density)
        # The whole grid, whatever the spacing of the lines: a flow is followed from cell to cell.
        x, y, east, north = interactive_map._uv_arrays(u, v, band=band, density=1.0)
        lines = flow_lines(x, y, east, north, density)
        corners = [*lines, *arrow_heads(lines)]
        element = shapes.Path(corners, kdims=["x", "y"], **where)
        element = interactive_map._styled(element, common=opts or None)
        return DrawnLayer(element=element, style=opts)
    arrays = interactive_map._uv_arrays(u, v, band=band, density=density)
    if via == "barbs":  # which only GeoViews has
        crs = gv.util.process_crs(interactive_map.crs)
        element = gv.WindBarbs.from_uv(arrays, crs=crs)
    else:
        element = shapes.VectorField.from_uv(arrays, **where)
    if via == "vectorfield":
        common: dict = dict(opts)
        if props.get("color_by") == "magnitude":
            common.update(
                {"color": "Magnitude", "cmap": props.get("cmap"), "colorbar": True}
            )
        element = interactive_map._styled(
            element, common=common, bokeh={"tools": ["hover"]}
        )
        return DrawnLayer(element=element, style=common)
    if opts:
        element = element.opts(backend="matplotlib", **opts)
        live = {name: opts[own] for own, name in _LIVE_BARBS.items() if own in opts}
        element = element.opts(backend="bokeh", **live) if live else element
    return DrawnLayer(element=element, style=opts)


def _graph_element(interactive_map: Any, nodes: Any, edges: Any, props: dict) -> Any:
    """Build the graph a described graph layer asks for.

    Args:
        interactive_map: The map being drawn.
        nodes: The node table — point geometries carrying the ids the edges name.
        edges: The edge table, or an iterable of `(source, target[, weight])` rows.
        props: The layer's recorded properties.

    Returns:
        The `Graph`.
    """
    import numpy as np
    import pandas as pd

    shapes, where = interactive_map._shapes()
    weight = props.get("weight")
    node_id = props.get("node_id")
    gdf = interactive_map._display_gdf(nodes, method="graph")
    ids = (
        gdf[node_id].to_numpy()
        if node_id in getattr(gdf, "columns", [])
        else np.arange(len(gdf))
    )
    placed = shapes.Nodes(
        (gdf.geometry.x.to_numpy(), gdf.geometry.y.to_numpy(), ids), **where
    )
    # Normalise edges to a DataFrame with named columns - a 3-tuple (src, dst, weight) list with
    # vdims trips gv.Graph's source/target merge, so build the frame explicitly.
    edge_df = edges if isinstance(edges, pd.DataFrame) else pd.DataFrame(list(edges))
    ncols = edge_df.shape[1]
    names = ["source", "target"] + ([weight] if weight and ncols > 2 else [])
    edge_df = edge_df.iloc[:, : len(names)]
    edge_df.columns = names
    vdims = [weight] if (weight and weight in edge_df.columns) else []
    if (
        weight and not vdims
    ):  # weight requested but the edges carry no weight column - say so
        from loguru import logger

        logger.info(
            f"graph: weight={weight!r} requested but the edges have no weight column "
            "(2-tuple edges) - drawing unweighted; pass (src, dst, weight) tuples to weight them"
        )
    return shapes.Graph((edge_df, placed), vdims=vdims, **where)


def draw_graph(interactive_map: Any, data: Any, layer: LayerSpec) -> Any:
    """Build the graph layer a description asks for, bundled or as drawn edges.

    Args:
        interactive_map: The map being drawn.
        data: The layer's source — the ``(nodes, edges)`` pair it draws.
        layer: The layer's description.

    Returns:
        A :class:`~digitalearth.interactive.render.renderer.DrawnLayer`.
    """
    from digitalearth.interactive.render.renderer import DrawnLayer

    props = held_props(interactive_map, layer)
    nodes, edges = data
    graph = _graph_element(interactive_map, nodes, edges, props)
    opts = dict(props.get("opts") or {})
    if props.get("bundle"):
        # Datashade the straight edge paths into a density image (the cheap path; the heavy
        # hammer_bundle is intentionally avoided - see the plan's DI.15 note).
        from holoviews.operation.datashader import datashade

        return DrawnLayer(
            element=interactive_map._styled(
                datashade(graph.edgepaths), common=opts or None
            ),
            style=opts,
        )
    weight = props.get("weight")
    common: dict = dict(opts)
    if weight:
        common.update(
            {"edge_color": weight, "edge_cmap": props.get("cmap"), "colorbar": True}
        )
    element = interactive_map._styled(
        graph, common=common or None, bokeh={"tools": ["hover"]}
    )
    return DrawnLayer(element=element, style=common)


class VectorMixin(_MixinBase):
    """Vector builders (DI.1b): point, line and polygon layers with hover tooltips.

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

    @staticmethod
    def _require_vector(features: Any, method: str) -> None:
        """Reject non-vector input before a builder touches it — this tier's share of the #175 guard.

        Delegates to the engine-neutral :func:`~digitalearth.base.guards.require_vector`, naming this tier's
        own raster entry points (``field`` for a single raster, ``timecube`` for a stack) so a ``Dataset``
        handed to a vector builder is turned away with that route rather than failing obscurely downstream
        (``object of type 'Dataset' has no len()`` and the like, #152). A path/URL is *not* rejected here: it
        is opened and validated when the drawer reads it, so the path a figure records stays a legal input.

        Args:
            features: The caller's input, expected to be a vector layer (or a path/URL to one).
            method: The calling builder's name, quoted in the error.

        Raises:
            TypeError: when ``features`` is a loaded raster, or a table whose geometry was never activated.
        """
        if isinstance(features, (str, os.PathLike)):
            return
        require_vector(features, method, single="field", stack="timecube")

    @staticmethod
    def _reject_raster(data: Any, method: str) -> None:
        """Reject a raster while allowing the non-vector inputs a builder legitimately takes.

        The narrower half of the #175 guard, for :meth:`trimesh` — which accepts a point collection *or* a
        UGRID mesh that exposes ``node_x``/``node_y`` rather than ``geometry``, so :meth:`_require_vector`
        would be too strict. Delegates to :func:`~digitalearth.base.guards.reject_raster` with this tier's
        raster entry points. A path/URL is left for the drawer to open, as in :meth:`_require_vector`.

        Args:
            data: The caller's input.
            method: The calling builder's name, quoted in the error.

        Raises:
            TypeError: when ``data`` is a loaded raster.
        """
        if isinstance(data, (str, os.PathLike)):
            return
        reject_raster(data, method, single="field", stack="timecube")

    def _display_gdf(self, features: Any, *, method: str) -> Any:
        """Reproject ``features`` to the display CRS through pyramids and return the GeoDataFrame.

        Args:
            features: A pyramids `FeatureCollection` or a plain `GeoDataFrame`, in any CRS. A plain frame that
                declares no CRS cannot be placed, so it is taken to be in the display CRS and a warning is
                logged. A `FeatureCollection` that declares none is refused by the reprojection.
            method: The calling builder's name, quoted in :meth:`_require_vector`'s error. The drawers that
                reach this choke point pass the layer's kind, so a raster that was never build-guarded
                (``lines``/``hexbin``/``kde``/``graph`` record their source and open it here) is still turned
                away naming the builder that was called.

        Reprojection goes through the shared :func:`~digitalearth.base.crs.reproject` helper rather than
        calling ``to_crs`` directly, so a warp that places none of the geometry is reported as an
        ``OffLimbError`` here exactly as it is for a raster — which is what lets one skip-and-warn policy
        (#257) cover both halves of the tier.

        Returns:
            The display-CRS GeoDataFrame (read-only from here on — geometry is never rebuilt).

        Raises:
            TypeError: when ``features`` is a raster (or a geometry-less table) — the #175 guard, applied
                before the reprojection so a raster cannot reach ``to_crs``.
        """
        self._require_vector(features, method)
        # Only pyramids' `FeatureCollection` carries `epsg`. Reprojecting on that attribute instead of on the CRS
        # drew every plain lon/lat `GeoDataFrame` as if its degrees were metres (#739).
        plain = not hasattr(features, "epsg")
        if plain and getattr(features, "crs", None) is None:
            from loguru import logger

            logger.warning(
                f"{method}: the GeoDataFrame declares no CRS, so its coordinates are taken to be in the "
                f"map's own CRS, {self.crs}; call set_crs() on it if they are not"
            )
            return features
        if self._needs_reproject(features):
            if plain:
                from pyramids.feature import FeatureCollection

                features = FeatureCollection(features)
            features = reproject(features, self.crs)
        return features

    def _vector_element(self, kind: str, gdf: Any, vdims: list | None = None) -> Any:
        """Build an element of `kind` from a display-CRS GeoDataFrame.

        In Web Mercator and under a projection it is GeoViews' and declares its CRS via `gv.util.process_crs`:
        GeoViews builds the cartopy CRS internally, so this package never imports cartopy. On any other map it is
        the plain element, drawn where its coordinates say. The `datatype` is pinned to the geodataframe
        interface: pyramids' `FeatureCollection` is a GeoDataFrame *subclass*, which HoloViews' narwhals interface
        otherwise claims first and mis-reads the attribute columns as key dimensions.

        Args:
            kind: One of `"Points"` / `"Path"` / `"Polygons"` / `"Contours"`.
            gdf: The display-CRS GeoDataFrame.
            vdims: Optional value dimensions (attribute columns) carried for colour/hover; `None`
                lets the element infer them from the non-geometry columns.

        Returns:
            The element.
        """
        # geodataframe first so the GeoPandas interface wins at construction; the rest keep
        # render-time clones (projection produces dict/array data) dispatchable.
        datatype = ["geodataframe", "multitabular", "dictionary", "dataframe", "array"]
        kwargs: dict = {"datatype": datatype}
        if vdims:
            kwargs["vdims"] = vdims
        shapes, where = self._shapes()
        wanted = ("x", "y") if self._draws_in_place else ("Longitude", "Latitude")
        axes = free_axes(gdf.columns, wanted)
        return getattr(shapes, kind)(gdf, kdims=axes, **kwargs, **where)

    @_skips_off_limb
    def points(
        self,
        features: Any,
        *,
        column: str | None = None,
        scheme: Any | None = None,
        k: int = 5,
        size: Maybe[float | str | SizeBy | GroundRadius] = UNSET,
        cmap: str = "viridis",
        opacity: float | None = None,
        rasterize: Any = "auto",
        big_data_threshold: int | None = None,
        name: str | None = None,
        visible: bool = True,
        **opts: Any,
    ) -> Self:
        """Add a point layer, optionally coloured by an attribute column.

        Args:
            features: A pyramids `FeatureCollection` of point geometries; reprojected to the
                display CRS through pyramids when needed. A path or URL naming one is taken too, and is
                the only input a figure carrying this layer can be written down with.
            column: The column colouring the points (also shown on hover). The Core spelling, and the one
                `polygons` and `choropleth` on this tier already used; `value_column` was a second
                name for one concept (#332) and is gone.
            opacity: How opaque the layer is, in `[0, 1]`. The spelling
                :data:`~digitalearth.base.spec.encoding.CHANNELS` and the Core contract use, and the one the
                web and 3-D tiers take, so the same channel is written the same way on every tier (#332).
                HoloViews reads it as `alpha`, which :func:`apply_opacity` is the one place to know.
                `None` (default) hands the engine no opacity at all, which is not `1.0`: it leaves a
                colormap's own alpha channel in force.
            scheme: Optional classification scheme for `column` — `None` (the default) is a
                continuous ramp, a named `cleopatra.styling.styles.classify` scheme
                (`"quantiles"`, `"equal_interval"`, `"fisher_jenks"`, …) cuts it into `k`
                classes, and `"categorical"` gives every distinct value its own colour (the same
                unordered-attribute colouring :meth:`choropleth` does, so a point layer and a polygon
                layer key one column the same way). Spelled and computed the same way on every tier that
                classifies. It styles `column`, so naming a scheme without one is refused rather
                than ignored.
            k: Number of classes a named `scheme` is cut into; ignored when `scheme` is `None` or
                `"categorical"`.
            size: Marker size in screen pixels — the one thing a number ever means here, on any tier (#251).
                :class:`~digitalearth.interactive.SizeBy` sizes each marker by a column, with a key beside the
                map, and a column name alone is short for it. :class:`~digitalearth.interactive.GroundRadius`
                draws circles of that radius on the ground instead of markers.
            cmap: Colormap used when `column` is given.
            rasterize: `"auto"` (default) routes through Datashader above
                `big_data_threshold` rows — logged, never silent; `True`/`False` force it.
            big_data_threshold: Row count above which `"auto"` switches to Datashader; `None`
                (default) uses the map's `big_data_threshold` attribute (#250). Counted off `features`
                as given, so a path is measured as a string rather than as rows — see the note below.
            name: The caller's own name for the layer, used as its id and its label; `None`
                (default) generates one from the kind, and a name already on the map is suffixed
                `-2`, `-3`, … (#321).
            visible: Whether the layer is drawn. `False` builds it hidden **and** describes it
                hidden — before, the flag fell through `**opts` to HoloViews, which hid the
                element while the figure went on calling it visible (#327).
            **opts: Extra HoloViews style options applied to the element. Anything written here **wins**
                over the option a `scheme` derived — the same precedence :meth:`choropleth` applies — so
                `colorbar=False` drops the colorbar on a classified point layer just as it does on a
                classified polygon one.

        Note:
            `rasterize="auto"` counts the **rows**, whether `features` is a loaded collection or a path.
            A path used to be measured as a string — a layer named by a 25-character path was reported as
            *25* features when the file held 10, so a ten-row layer routed through Datashader on the strength
            of its filename (#316). pyramids now answers the count without reading the geometry
            (`FeatureCollection.feature_count`, serapeum-org/pyramids#1200, shipped in 0.65.0), so naming a
            file still costs no open and the two spellings of one input agree. The routing log line names the
            number the decision used, so a surprising one is visible rather than silent.

        Examples:
            - Colour gauging stations by an attribute column:
                ```python
                >>> from pyramids.feature import FeatureCollection              # doctest: +SKIP
                >>> from digitalearth.interactive import InteractiveMap         # doctest: +SKIP
                >>> fc = FeatureCollection.read_file("tests/data/points.geojson")  # doctest: +SKIP
                >>> m = InteractiveMap().points(fc, column="fid")         # doctest: +SKIP
                >>> [d.name for d in m.layers[0].vdims]                         # doctest: +SKIP
                ['fid']

                ```

        Returns:
            The same map instance, so builder calls chain.

        Raises:
            ValueError: if `scheme` is given without a `column` to classify, or when the
                column cannot be classified (unknown scheme, no spread, `k < 1`, or an explicit
                colour list shorter than the class count); or when `size` is a `GroundEllipse` or a `GroundRectangle`,
                which only the static map draws; or when no point has a positive radius for a `GroundRadius`.
        """
        from digitalearth.interactive.builders.bigdata import (
            _feature_count,
            _route_through_rasterize,
        )

        self._require_vector(features, "points")
        apply_opacity(opacity, opts)
        if scheme is not None and not column:
            # A scheme with nothing to classify used to draw plain points and say nothing — a dropped
            # styling request, which is exactly what this tier stopped doing elsewhere (review M2).
            raise ValueError(
                f"{_POINTS_CALLER}: scheme= classifies column=, which was not given; "
                "name the column to classify, or drop scheme="
            )
        threshold = self._resolve_big_data_threshold(
            big_data_threshold, caller=_POINTS_CALLER
        )
        # Nothing here is reprojected: the drawer warps what it draws, and what the description needs — the
        # row count and a column's values — is the same before a warp as after it. Warping here as well did
        # the work twice and threw one result away (review M8). A frame the display CRS cannot place is
        # still refused, by the drawer, and `_skips_off_limb` answers it as before.
        # Counted through `_feature_count`, not `len()`: `features` may be a path, and `len()` of a path is
        # its character count, so the threshold used to be compared against the filename (#316). pyramids reads
        # the count without the geometry, so naming a file still costs no open.
        # Clear any breaks a prior categorical call recorded, as `choropleth` does — above the rasterize
        # early-return as well, so a density layer (which records no class edges) does not keep reporting a
        # prior categorical call's breaks on the legacy `last_breaks` accessor (#332 L3, round-2 M2). Only the
        # categorical and graduated branches below record one; every other path leaves it cleared.
        self.last_breaks = None
        if rasterize is True or (
            rasterize == "auto"
            and _route_through_rasterize("points", _feature_count(features), threshold)
        ):
            aggregator = "mean" if column else "count"
            return self.rasterize(
                features, aggregator=aggregator, column=column, cmap=cmap, **opts
            )
        plan = ColourRequest(column, scheme, k, cmap, opts.get("clim")).plan(features)
        self.last_breaks = plan.breaks
        # The caller's `**opts` are split per value: `describe_opts` writes the JSON-safe half into the
        # description and puts the rest in `held` (review M3). Either way the drawer merges them over
        # this, which keeps the precedence: an explicit style the caller wrote outranks the one
        # classification derived, so one scheme cannot mean two things (review M4).
        held: dict[str, Any] = {}
        described_opts = describe_opts(held, opts)
        # Resolved here rather than at the top of the method, so the aggregating route above — which forwards
        # `**opts` to `rasterize` and never draws a marker — is reached with the keyword untouched.
        ask = Ask()
        refuse_other_shapes(size)
        if isinstance(size, str):
            size = SizeBy(size)
        common: dict = dict(plan.styling)
        if not isinstance(size, (SizeBy, GroundRadius)):
            common = {"size": ask("size", size, POINT_SIZE), **plan.styling}
        symbology = _vector_symbology(
            "Points",
            [column] if column else None,
            describe_style(held, common),
            plan.labels,
            described_opts,
            tuple(ask.named),
            plan.encoding,
            palette=_palette(scheme, cmap),
        )
        if isinstance(size, (SizeBy, GroundRadius)):
            symbology = size.described(symbology, _classifiable(features))
        return self.add_layer(
            None,
            name=name,
            visible=visible,
            kind="points",
            source=features,
            held=held,
            symbology=symbology,
        )

    @_skips_off_limb
    def lines(
        self,
        features: Any,
        *,
        column: str | None = None,
        scheme: Any | None = None,
        k: int = 5,
        cmap: str = "viridis",
        width: float | None = None,
        opacity: float | None = None,
        great_circle: bool = False,
        resample: bool = False,
        resample_options: dict | None = None,
        name: str | None = None,
        visible: bool = True,
        **opts: Any,
    ) -> Self:
        """Add a line layer (LineString / MultiLineString features), optionally coloured by a column.

        Args:
            features: A pyramids `FeatureCollection` of line geometries; reprojected through
                pyramids when needed.
            column: The column colouring the lines (also shown on hover); `None` (default) draws one
                flat colour. The Core spelling, the same one :meth:`points` and :meth:`polygons` use on
                this tier (#332).
            scheme: Optional classification of `column` — `None` (the default) is a continuous ramp, a
                named `cleopatra.styling.styles.classify` scheme (`"quantiles"`, `"equal_interval"`,
                `"fisher_jenks"`, …) cuts it into `k` classes, and `"categorical"` gives every
                distinct value its own colour. It styles `column`, so naming a scheme without one is
                refused rather than ignored.
            k: Number of classes a named `scheme` is cut into; ignored when `scheme` is `None` or
                `"categorical"`.
            cmap: Colormap used when `column` is given.
            width: Line width in screen pixels; `None` (default) leaves HoloViews' own. HoloViews reads
                it as `line_width`, so a bare number is the line's thickness rather than the plot's.
            great_circle: Draw each line along the shortest path over the ground (the geodesic) rather than
                as a straight segment between its ends — a flight route or satellite link then curves north
                the way it does on the globe, reaching latitudes above either endpoint. `False` (default)
                draws the caller's own vertices. The densification happens when the layer is drawn, so the
                saved figure keeps the original two-point line and only records the flag; a route crossing
                the 180th meridian is drawn in two parts that end at the meridian, staying one feature so
                hover, selection and `column=` still work. The web backend's :meth:`arcs` uses the same name
                for the same thing (#879).
            opacity: How opaque the layer is, in `[0, 1]`. The spelling
                :data:`~digitalearth.base.spec.encoding.CHANNELS` and the Core contract use (#332);
                HoloViews reads it as `alpha` through :func:`apply_opacity`. `None` (default) hands the
                engine no opacity at all.
            resample: Draw only the lines in view, without the corners too close together to see, and again
                each time the viewer moves. They stay **vector** geometry, so hover/selection survive (unlike
                datashade, which rasterizes to pixels). `False` (default) draws the full geometry. Following
                the viewer needs a **live server**; a static page keeps the picture of the whole.
            resample_options: What to change about it, ignored (and refused) unless `resample=True`:
                `tolerance_factor` (0.002), how far a line may move, as a share of the size of the view;
                `display_threshold` (0.0001), the share of the view a shape has to cover to be drawn;
                `preserve_topology` (`False`); `zoom_levels` (20), how often the view can be halved
                before the lines get no more detail.
            name: The caller's own name for the layer, used as its id and its label; `None`
                (default) generates one from the kind, and a name already on the map is suffixed
                `-2`, `-3`, … (#321).
            visible: Whether the layer is drawn. `False` builds it hidden **and** describes it
                hidden — before, the flag fell through `**opts` to HoloViews, which hid the
                element while the figure went on calling it visible (#327).
            **opts: Extra HoloViews style options applied to the element. Anything written here **wins**
                over the option a `scheme` derived, the same precedence :meth:`points` applies. A
                continuous ramp (a `column` with no `scheme`) reads `clim=(lo, hi)` from here to pin
                its colour range — the spelling :meth:`choropleth` forwards it under on this tier; without
                one HoloViews measures the range from the data.

        Examples:
            - Draw river reaches as an interactive line layer:
                ```python
                >>> from pyramids.feature import FeatureCollection              # doctest: +SKIP
                >>> from digitalearth.interactive import InteractiveMap         # doctest: +SKIP
                >>> reaches = FeatureCollection.read_file("reaches.geojson")    # doctest: +SKIP
                >>> InteractiveMap().lines(reaches).save("reaches.html").name    # doctest: +SKIP
                'reaches.html'

                ```

        Returns:
            The same map instance, so builder calls chain.

        Raises:
            ValueError: if `scheme` is given without a `column` to classify, or when the column
                cannot be classified (unknown scheme, no spread, `k < 1`, or an explicit colour list
                shorter than the class count).
        """
        apply_opacity(opacity, opts)
        if width is not None:
            # HoloViews reads a line's thickness as `line_width`; a bare `width=` is the plot's width.
            opts["line_width"] = width
        if scheme is not None and not column:
            raise ValueError(
                f"{_LINES_CALLER}: scheme= classifies column=, which was not given; "
                "name the column to classify, or drop scheme="
            )
        plan = ColourRequest(column, scheme, k, cmap, opts.get("clim")).plan(features)
        # Also when there are none: a flat layer must not keep reporting an earlier layer's breaks (#332 L3).
        self.last_breaks = plan.breaks
        held: dict[str, Any] = {}
        described_opts = describe_opts(held, opts)
        return self.add_layer(
            None,
            name=name,
            visible=visible,
            kind="lines",
            source=features,
            held=held,
            symbology=_vector_symbology(
                "Path",
                [column] if column else None,
                describe_style(held, dict(plan.styling)),
                plan.labels,
                described_opts,
                (),
                plan.encoding,
                palette=_palette(scheme, cmap),
                resample=_resample_props(resample, resample_options),
                great_circle=great_circle,
            ),
        )

    def segments(
        self,
        data: Any,
        *,
        x0: str = "x0",
        y0: str = "y0",
        x1: str = "x1",
        y1: str = "y1",
        name: str | None = None,
        visible: bool = True,
        **opts: Any,
    ) -> Self:
        """Draw line segments from explicit ``(x0, y0, x1, y1)`` columns (``gv.Segments``) — #677 IBT-13.

        Each row is one segment from ``(x0, y0)`` to ``(x1, y1)`` in the map's display coordinates
        (Web-Mercator metres) — e.g. origin-destination flows or connectors.

        Args:
            data: A frame with the four coordinate columns.
            x0: Column of each segment's start x (default ``"x0"``).
            y0: Column of each segment's start y (default ``"y0"``).
            x1: Column of each segment's end x (default ``"x1"``).
            y1: Column of each segment's end y (default ``"y1"``).
            name: The caller's own name for the layer; ``None`` generates one from the kind.
            visible: Whether the layer is drawn.
            **opts: HoloViews style options applied to the element (e.g. ``color``, ``line_width``).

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
            kind="segments",
            source=data,
            held=held,
            symbology=Symbology(
                props={
                    "via": "coords",
                    "columns": [x0, y0, x1, y1],
                    "opts": described_opts,
                }
            ),
        )

    def rectangles(
        self,
        data: Any,
        *,
        x0: str = "x0",
        y0: str = "y0",
        x1: str = "x1",
        y1: str = "y1",
        name: str | None = None,
        visible: bool = True,
        **opts: Any,
    ) -> Self:
        """Draw axis-aligned rectangles from ``(x0, y0, x1, y1)`` corner columns (``gv.Rectangles``) — #677 IBT-13.

        Each row is one box with lower-left ``(x0, y0)`` and upper-right ``(x1, y1)`` in the map's display
        coordinates (Web-Mercator metres) — e.g. bounding boxes or tile footprints.

        Args:
            data: A frame with the four corner columns.
            x0: Column of each box's lower-left x (default ``"x0"``).
            y0: Column of each box's lower-left y (default ``"y0"``).
            x1: Column of each box's upper-right x (default ``"x1"``).
            y1: Column of each box's upper-right y (default ``"y1"``).
            name: The caller's own name for the layer; ``None`` generates one from the kind.
            visible: Whether the layer is drawn.
            **opts: HoloViews style options applied to the element (e.g. ``fill_color``, ``fill_alpha``).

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
            kind="rectangles",
            source=data,
            held=held,
            symbology=Symbology(
                props={
                    "via": "coords",
                    "columns": [x0, y0, x1, y1],
                    "opts": described_opts,
                }
            ),
        )

    @_skips_off_limb
    def polygons(
        self,
        features: Any,
        *,
        column: str | None = None,
        scheme: Any | None = None,
        k: int = 5,
        cmap: str = "viridis",
        opacity: float | None = None,
        rasterize: Any = "auto",
        big_data_threshold: int | None = None,
        resample: bool = False,
        resample_options: dict | None = None,
        name: str | None = None,
        visible: bool = True,
        **opts: Any,
    ) -> Self:
        """Add a polygon layer — outlines, a continuous fill, or classified by an attribute column.

        Args:
            features: A pyramids `FeatureCollection` of polygon geometries; reprojected through
                pyramids when needed. A path or URL naming one is taken too, and is the only input a
                figure carrying this layer can be written down with.
            opacity: How opaque the layer is, in `[0, 1]`. The spelling
                :data:`~digitalearth.base.spec.encoding.CHANNELS` and the Core contract use, and the one the
                web and 3-D tiers take, so the same channel is written the same way on every tier (#332).
                HoloViews reads it as `alpha`, which :func:`apply_opacity` is the one place to know.
                `None` (default) hands the engine no opacity at all, which is not `1.0`: it leaves a
                colormap's own alpha channel in force.
            column: Optional column filling the polygons (also shown on hover); `None` draws unfilled
                outlines.
            scheme: Optional classification of `column`, spelled and computed the way :meth:`choropleth`
                and the web tier's `polygons` do, so the three answer the same call the same way (#331).
                `None` (default) is a continuous ramp, a named `cleopatra.styling.styles.classify` scheme
                (`"quantiles"`, `"equal_interval"`, `"fisher_jenks"`, …) cuts `column` into `k`
                classes, and `"categorical"` gives every distinct value its own colour. It styles
                `column`, so naming a scheme without one is refused rather than ignored. A classified
                polygon layer is described as a `choropleth` on this tier, the same as calling
                :meth:`choropleth` — the class edges land on `last_breaks` and the layer's colour scale.
            k: Number of classes a named `scheme` is cut into; ignored when `scheme` is `None` or
                `"categorical"`. `5` is the shared cross-tier default (#246).
            cmap: Colormap used when `column` is given (a qualitative map is used for `"categorical"`
                when left at the default; sampled once per class for a graduated scheme).
            rasterize: `"auto"` (default) routes through Datashader above
                `big_data_threshold` rows — logged, never silent; `True`/`False` force it.
                Polygon datashading needs the optional `spatialpandas` package. Not applied to a classified
                layer (`scheme` set), which draws raw glyphs so each class keeps its colour — so
                `rasterize=True` (force datashade) or an explicit `big_data_threshold` alongside
                `scheme` **warns**, because that request is dropped. `rasterize=False` asks for the same
                raw glyphs and `"auto"` names no request, so both are silent.
            big_data_threshold: Row count above which `"auto"` switches to Datashader; `None`
                (default) uses the map's `big_data_threshold` attribute (#250). Counted off `features`
                as given, so a path is measured as a string rather than as rows — see the note below.
            resample: Draw only the polygons in view, without the corners too close together to see, and again
                each time the viewer moves. They stay **vector** geometry, so hover/selection survive (unlike
                datashade). `resample=True` forces the raw-glyph path and drops a datashade request with a
                warning. Following the viewer needs a **live server**.
            resample_options: What to change about it, as :meth:`lines` takes them; refused unless
                `resample=True`.
            name: The caller's own name for the layer, used as its id and its label; `None`
                (default) generates one from the kind, and a name already on the map is suffixed
                `-2`, `-3`, … (#321).
            visible: Whether the layer is drawn. `False` builds it hidden **and** describes it
                hidden — before, the flag fell through `**opts` to HoloViews, which hid the
                element while the figure went on calling it visible (#327).
            **opts: Extra HoloViews style options applied to the element. Also `hatch_pattern` with
                `hatch_color`, `hatch_scale`, `hatch_weight` and `hatch_alpha`, which Bokeh draws over the
                fill; a `.png`, which matplotlib writes, leaves the hatching out.

        Note:
            `rasterize="auto"` counts the **rows**, whether `features` is a loaded collection or a path.
            A path used to be measured as a string — a layer named by a 25-character path was reported as
            *25* features when the file held 10, so a ten-row layer routed through Datashader on the strength
            of its filename (#316). pyramids now answers the count without reading the geometry
            (`FeatureCollection.feature_count`, serapeum-org/pyramids#1200, shipped in 0.65.0), so naming a
            file still costs no open and the two spellings of one input agree. The routing log line names the
            number the decision used, so a surprising one is visible rather than silent.

        Examples:
            - Outline catchment polygons over a basemap:
                ```python
                >>> from pyramids.feature import FeatureCollection                # doctest: +SKIP
                >>> from digitalearth.interactive import InteractiveMap           # doctest: +SKIP
                >>> basins = FeatureCollection.read_file("basins.geojson")        # doctest: +SKIP
                >>> InteractiveMap().polygons(basins).basemap().save("m.html").name  # doctest: +SKIP
                'm.html'

                ```

        Returns:
            The same map instance, so builder calls chain.

        Raises:
            ValueError: if `scheme` is given without a `column` to classify, or when the column
                cannot be classified (unknown scheme, no spread, `k < 1`, or an explicit colour list
                shorter than the class count).
            KeyError: when `scheme` is given and `column` is not one of `features`' columns — named
                the way :meth:`choropleth` names it, rather than a bare pandas `KeyError` from the
                classifier.
            ImportError: when the layer routes through Datashader (`rasterize=True`, or
                `"auto"` above the threshold) and `spatialpandas` is not installed. It is
                datashader's own polygon backend, not a Digital-Earth dependency, so the tier says
                which package to install — or to pass `rasterize=False` and draw raw glyphs —
                rather than failing deeper inside datashader.

        Warns:
            UserWarning: when a classified call (`scheme` set) is also given `rasterize=True` or an
                explicit `big_data_threshold=`, which a classified layer cannot honour (it draws raw
                glyphs), so the request is dropped rather than silently ignored. `rasterize=False` is
                consistent with raw glyphs and does not warn.
        """
        self._require_vector(features, "polygons")
        apply_opacity(opacity, opts)
        resample_props = _resample_props(resample, resample_options)
        # resample keeps the geometry (for viewport decluttering with live hover); datashade rasterizes it to
        # pixels. They are alternatives — a resampled layer forces the raw-glyph path, dropping a datashade
        # request with a warning rather than silently (DG-3).
        if resample_props and rasterize is not False:
            if rasterize is True or big_data_threshold is not None:
                warnings.warn(
                    "InteractiveMap.polygons(): resample= keeps vector geometry and cannot also datashade; "
                    f"rasterize={rasterize!r} is ignored. Drop resample= to datashade instead.",
                    UserWarning,
                    stacklevel=2,
                )
            rasterize = False
            # resample already dropped the datashade request; clear the threshold too so the classified
            # (scheme=) path below does not re-warn about the same dropped keyword (review R2-L1).
            big_data_threshold = None
        # A classified polygon layer is a choropleth, cut by the very classifier `choropleth` uses (#331).
        # The whole scheme path lives in its own method so this builder stays a thin dispatch.
        if scheme is not None:
            return self._classified_polygons(
                features,
                column=column,
                scheme=scheme,
                k=k,
                cmap=cmap,
                rasterize=rasterize,
                big_data_threshold=big_data_threshold,
                resample=resample_props,
                name=name,
                visible=visible,
                **opts,
            )
        threshold = self._resolve_big_data_threshold(
            big_data_threshold, caller="InteractiveMap.polygons()"
        )
        return self._polygon_layer(
            features,
            "polygons",
            column=column,
            cmap=cmap,
            rasterize=rasterize,
            threshold=threshold,
            resample=resample_props,
            name=name,
            visible=visible,
            **opts,
        )

    def _classified_polygons(
        self,
        features: Any,
        *,
        column: str | None,
        scheme: Any,
        k: int,
        cmap: str,
        rasterize: Any,
        big_data_threshold: int | None,
        resample: dict | None = None,
        name: str | None,
        visible: bool,
        **opts: Any,
    ) -> Self:
        """Classify a polygon layer — the body :meth:`polygons` runs when a ``scheme`` is given.

        Split out of :meth:`polygons` so that builder stays a thin dispatch (its cognitive complexity was
        past the gate otherwise). It validates the request, warns about datashading keywords a classified
        layer cannot honour, and hands off to the very categorical/graduated helpers :meth:`choropleth`
        uses, so a classified ``polygons`` call and the matching ``choropleth`` call cut identical breaks
        (#331).

        Args:
            features: A pyramids ``FeatureCollection`` of polygon geometries, or a path/URL to one.
            column: The column to classify; required, since a scheme styles a column.
            scheme: ``"categorical"`` for distinct-value colouring, or a graduated scheme name / explicit
                sequence of class edges.
            k: Number of classes for a graduated scheme.
            cmap: Colormap name.
            rasterize: As :meth:`polygons` takes it; ``True`` or an explicit ``big_data_threshold`` warns.
            big_data_threshold: As :meth:`polygons` takes it.
            name: The caller's own name for the layer, or ``None`` to generate one.
            visible: Whether the layer is drawn.
            **opts: Extra HoloViews style options.

        Returns:
            The same map instance, so builder calls chain.

        Raises:
            ValueError: if ``column`` was not given, or the column cannot be classified (unknown scheme,
                no spread, ``k < 1``, or a short colour list).
            KeyError: if ``column`` is not one of ``features``' columns — named as :meth:`choropleth`
                names it, rather than a bare pandas ``KeyError`` from the classifier.

        Warns:
            UserWarning: when ``rasterize=True`` or an explicit ``big_data_threshold`` is given, which a
                classified layer (raw glyphs, never datashaded) cannot honour. ``rasterize=False`` asks for
                the same raw glyphs, so it is silent.
        """
        if not column:
            # A scheme with nothing to classify is a dropped styling request, refused as `points` and
            # `choropleth` refuse it rather than drawing plain polygons and saying nothing (#331).
            raise ValueError(
                "InteractiveMap.polygons(): scheme= classifies column=, which was not given; "
                "name the column to classify, or drop scheme="
            )
        if column not in getattr(features, "columns", [column]):
            # Named as choropleth names it, rather than letting the classifier reach into the frame and
            # surface a bare pandas KeyError for a column that is simply absent. A path/URL has no
            # `columns`, so it falls through and is read when the drawer opens it, exactly as choropleth.
            raise KeyError(
                f"polygons column {column!r} not found in the feature attributes"
            )
        # A classified layer draws raw glyphs so each class keeps its colour, and is never datashaded.
        # `rasterize=False` asks for those same raw glyphs (consistent, silent); only `rasterize=True` or an
        # explicit `big_data_threshold` is dropped, and is named rather than discarded (as graticule() warns).
        dropped = []
        if rasterize is True:
            dropped.append(f"rasterize={rasterize!r}")
        if big_data_threshold is not None:
            dropped.append(f"big_data_threshold={big_data_threshold!r}")
        if dropped:
            # stacklevel=4: warn -> this method -> polygons() -> the @_skips_off_limb wrapper -> the caller.
            warnings.warn(
                f"InteractiveMap.polygons(): a classified layer (scheme={scheme!r}) draws raw glyphs "
                f"and is not datashaded, so {' and '.join(dropped)} "
                f"{'is' if len(dropped) == 1 else 'are'} ignored; drop scheme= to datashade instead.",
                UserWarning,
                stacklevel=4,
            )
        if isinstance(scheme, str) and scheme.lower() == "categorical":
            return self._categorical_polygons(
                features,
                column,
                cmap=cmap,
                resample=resample,
                name=name,
                visible=visible,
                **opts,
            )
        return self._graduated_polygons(
            features,
            column,
            scheme=scheme,
            k=k,
            cmap=cmap,
            resample=resample,
            name=name,
            visible=visible,
            **opts,
        )

    def _polygon_layer(
        self,
        features: Any,
        kind: str,
        *,
        column: str | None,
        cmap: str,
        rasterize: Any,
        threshold: int,
        resample: dict | None = None,
        name: str | None = None,
        visible: bool = True,
        **opts: Any,
    ) -> Self:
        """Draw polygons outlined or filled by a column, described under the kind the caller asked for.

        The body `polygons()` and the continuous `choropleth()` share. It takes the kind as an argument
        because the two draw the same element yet are different layers to a reader of the figure: the
        continuous ramp used to reach here through `polygons()` and so was described as `polygons`, while
        the categorical and graduated schemes said `choropleth` (review L6). The big-data cutoff arrives
        resolved, because the public builders take it and this body does not.

        Args:
            features: A pyramids ``FeatureCollection`` of polygon geometries.
            kind: The registered kind to describe the layer as — ``"polygons"`` or ``"choropleth"``.
            column: Optional numeric column filling the polygons; ``None`` draws outlines.
            cmap: Colormap used when ``column`` is given.
            rasterize: ``"auto"``, ``True`` or ``False``, as the public builders take it.
            threshold: The resolved row count above which ``"auto"`` routes through Datashader.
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
            ImportError: when the layer routes through Datashader and ``spatialpandas`` is not installed.
        """
        from digitalearth.interactive.builders.bigdata import (
            _feature_count,
            _route_through_rasterize,
        )

        # Counted on the caller's frame, not a warped copy: the drawer warps what it draws, and a warp keeps
        # every row (review M8). Only the datashaded path below builds its element here, so only it warps.
        # Counted through `_feature_count`, not `len()`: `features` may be a path, and `len()` of a path is
        # its character count, so the threshold used to be compared against the filename (#316). pyramids reads
        # the count without the geometry, so naming a file still costs no open.
        if rasterize is True or (
            rasterize == "auto"
            and _route_through_rasterize(kind, _feature_count(features), threshold)
        ):
            from importlib.util import find_spec

            if (
                find_spec("spatialpandas") is None
            ):  # datashader's polygon backend (its dep, not ours)
                raise ImportError(
                    "polygon datashading needs the optional spatialpandas package "
                    "(pip install spatialpandas) — or pass rasterize=False to draw raw glyphs"
                )
            element = (
                self._vector_element(  # pragma: no cover - needs optional spatialpandas
                    "Polygons",
                    self._display_gdf(features, method=kind),
                    vdims=[column] if column else None,
                )
            )
            return self.rasterize(  # pragma: no cover - needs optional spatialpandas
                element,
                aggregator="mean" if column else "count",
                column=column,
                cmap=cmap,
                name=name,
                visible=visible,
                **opts,
            )
        held: dict[str, Any] = {}
        described_opts = describe_opts(held, opts)
        common: dict = {}
        if column:
            common.update(
                {
                    "color": column,
                    "cmap": style_value(held, "cmap", cmap, cmap_name(cmap)),
                    "colorbar": True,
                }
            )
        elif "fill_alpha" not in opts:
            common["fill_alpha"] = 0.0
        return self.add_layer(
            None,
            name=name,
            visible=visible,
            kind=kind,
            source=features,
            held=held,
            symbology=_vector_symbology(
                "Polygons",
                [column] if column else None,
                common,
                None,
                described_opts,
                (),
                # Filled by the column when there is one, and drawn as outlines when there is not — which is
                # why the key is refused on an unfilled `polygons()` layer. The limits are the caller's
                # `clim`, which `choropleth` forwards through `**opts`; without one the engine measures them.
                None
                if not column
                else Encoding.by_field(
                    "color", column, scale=limits_scale(opts.get("clim"))
                ),
                resample=resample,
            ),
        )

    def _categorical_polygons(
        self,
        features: Any,
        column: str,
        *,
        cmap: str = "viridis",
        resample: dict | None = None,
        name: str | None = None,
        visible: bool = True,
        **opts: Any,
    ) -> Self:
        """Fill polygons by a distinct-value attribute, one colour per category (DC.8).

        The categorical counterpart of the continuous :meth:`polygons` path: each distinct value of ``column``
        gets a colour from :func:`digitalearth.base.symbology.categorical_colors`. The colour column is cast to
        **string** and the colours are handed to GeoViews as a ``{label: colour}`` dict ``cmap`` — a numeric
        column would otherwise be treated as a continuous dimension and the palette interpolated, so this is
        what guarantees one discrete colour per distinct value (no continuous colorbar). Missing values
        (``NaN``/``None``) are drawn with a neutral ``"#cccccc"`` fallback, matching the web tier's default.
        The categories (original values, in classifier order) are recorded on ``last_breaks``, which stays the
        raw-values accessor the web tier publishes too.

        Because the fill is keyed on the **string** form of each value, this assumes a single-dtype attribute
        column: two categories that stringify identically (e.g. the integer ``1`` and the string ``"1"``, or
        ``1`` and ``1.0``) collapse to one colour. Realistic categorical columns are single-dtype; the web tier
        keeps such mixed values distinct via its native ``match``.

        The layer also publishes a **categorical** :class:`~digitalearth.base.spec.scale.Scale` on its colour
        encoding, carrying the very colours the fill was drawn with, so a key derived from it
        (:meth:`~digitalearth.base.spec.legend.LegendSpec.from_scale`) cannot disagree with the polygons —
        which is what order 24 puts in place of the hand-maintained ``last_breaks`` parallel.

        Args:
            features: A pyramids ``FeatureCollection`` of polygons (reprojected through pyramids).
            column: The attribute to colour by (any hashable value; assumed single-dtype — see above).
            cmap: A qualitative colormap name (defaults to ``"tab10"`` when left at the continuous default).
            name: The caller's own name for the layer, used as its id and its label; ``None``
                (default) generates one from the kind, and a name already on the map is suffixed
                ``-2``, ``-3``, … (#321).
            visible: Whether the layer is drawn. ``False`` builds it hidden **and** describes it
                hidden — before, the flag fell through ``**opts`` to HoloViews, which hid the
                element while the figure went on calling it visible (#327).
            **opts: Extra HoloViews style options.

        Returns:
            The same map instance, so builder calls chain.
        """
        plan = ColourRequest(column, "categorical", cmap=cmap).plan(features)
        self.last_breaks = plan.breaks
        held: dict[str, Any] = {}
        described_opts = describe_opts(held, opts)
        return self.add_layer(
            None,
            name=name,
            visible=visible,
            kind="choropleth",
            source=features,
            held=held,
            symbology=_vector_symbology(
                "Polygons",
                [column],
                describe_style(held, dict(plan.styling)),
                plan.labels,
                described_opts,
                (),
                plan.encoding,
                palette=_palette("categorical", cmap),
                resample=resample,
            ),
        )

    def _graduated_polygons(
        self,
        features: Any,
        column: str,
        *,
        scheme: Any,
        k: int,
        cmap: str,
        resample: dict | None = None,
        name: str | None = None,
        visible: bool = True,
        **opts: Any,
    ) -> Self:
        """Fill polygons by classified value — one flat colour per class (the graduated scheme).

        A thin adapter over :class:`~digitalearth.base.spec.scale.Scale`, which every tier now cuts its
        class edges through, so ``scheme``/``k`` mean one thing across the four. The edges it returns are
        handed to HoloViews as ``color_levels`` alongside a per-class ``cmap`` list, which is what makes
        Bokeh draw discrete classes instead of interpolating the ramp. The classification itself is never
        reimplemented here.

        Args:
            features: A pyramids ``FeatureCollection`` of polygons (reprojected through pyramids).
            column: The numeric attribute to classify and colour by.
            scheme: A cleopatra classification scheme (``"quantiles"``/``"equal_interval"``/
                ``"fisher_jenks"``/… or an explicit edge sequence).
            k: Number of classes.
            cmap: Colormap name sampled once per class.
            name: The caller's own name for the layer, used as its id and its label; ``None``
                (default) generates one from the kind, and a name already on the map is suffixed
                ``-2``, ``-3``, … (#321).
            visible: Whether the layer is drawn. ``False`` builds it hidden **and** describes it
                hidden — before, the flag fell through ``**opts`` to HoloViews, which hid the
                element while the figure went on calling it visible (#327).
            **opts: Extra HoloViews style options.

        Returns:
            The same map instance, so builder calls chain.

        Raises:
            ValueError: when the column cannot be classified (unknown scheme, no spread, ``k < 1``, …),
                wrapped with the column/scheme/``k`` context exactly as the web tier's ``_color_expr`` does.
        """
        plan = ColourRequest(column, scheme, k, cmap).plan(features)
        self.last_breaks = plan.breaks
        held: dict[str, Any] = {}
        described_opts = describe_opts(held, opts)
        return self.add_layer(
            None,
            name=name,
            visible=visible,
            kind="choropleth",
            source=features,
            held=held,
            symbology=_vector_symbology(
                "Polygons",
                [column],
                describe_style(held, dict(plan.styling)),
                None,
                described_opts,
                (),
                plan.encoding,
                palette=_palette(scheme, cmap),
                resample=resample,
            ),
        )

    @_skips_off_limb
    def choropleth(
        self,
        features: Any,
        column: str,
        *,
        scheme: str | None = None,
        k: int = 5,
        cmap: str = "viridis",
        opacity: float | None = None,
        clim: tuple[float, float] | None = None,
        name: str | None = None,
        visible: bool = True,
        **opts: Any,
    ) -> Self:
        """Add a choropleth — polygons filled and coloured by ``column`` (hover shows the value).

        A thin colour-by-attribute :meth:`polygons`, mirroring the static ``Map.choropleth``. Pass
        ``scheme="categorical"`` to colour an unordered attribute by distinct value instead of a continuous
        ramp (DC.8), or a **graduated** scheme (``"quantiles"``/``"equal_interval"``/``"fisher_jenks"``/…)
        to classify a numeric column into ``k`` flat classes. Either way the categories or class edges are
        published on the layer's own colour encoding, as the :class:`~digitalearth.base.spec.scale.Scale` it
        was classified through — which is what :meth:`colorbar` and :meth:`legend` hang their key on (order
        24) and what :meth:`~digitalearth.base.spec.legend.LegendSpec.from_scale` derives a swatch list from.
        They are recorded on ``last_breaks`` as well, which keeps the caller's own category values (the scale
        colours by their string form) and stays the raw-numbers accessor the web tier also publishes.

        Graduated classification goes through :class:`~digitalearth.base.spec.scale.Scale` — the one place
        every tier reaches the classifier — so the same ``column``/``scheme``/``k`` yields the same breaks on
        every tier. Note the *default* ``scheme`` still differs: this interactive tier (like the static
        ``Map.choropleth``) defaults to a **continuous** ramp, whereas the **web** ``choropleth`` is
        graduated-by-default (``"quantiles"``). Pass ``scheme`` explicitly for identical classification.

        Args:
            features: A pyramids ``FeatureCollection`` of polygon geometries; reprojected through
                pyramids when needed. A path or URL naming one is taken too, and is the only input a
                figure carrying this layer can be written down with.
            column: The column driving the fill colour (required); numeric for the continuous ramp, or any
                hashable value for ``scheme="categorical"``.
            scheme: ``"categorical"`` for distinct-value colouring; a graduated scheme name (or an explicit
                sequence of class edges) for classified colouring; ``None`` (default) for a continuous ramp.
            k: Number of classes for a graduated ``scheme`` (ignored by ``"categorical"``/``None``);
                ``5`` is the shared cross-tier default (#246).
            cmap: Colormap name (a qualitative map such as ``"tab10"`` is used for the categorical scheme when
                left at the default); sampled once per class for a graduated scheme.
            opacity: How opaque the layer is, in ``[0, 1]``. The spelling
                :data:`~digitalearth.base.spec.encoding.CHANNELS` and the Core contract use, and the one the
                web and 3-D tiers take, so the same channel is written the same way on every tier (#332).
                HoloViews reads it as ``alpha``, which :func:`apply_opacity` is the one place to know.
                ``None`` (default) hands the engine no opacity at all, which is not ``1.0``: it leaves a
                colormap's own alpha channel in force.
            clim: Optional ``(vmin, vmax)`` colour limits for the continuous ramp; ``None`` auto-scales.
            name: The caller's own name for the layer, used as its id and its label; ``None``
                (default) generates one from the kind, and a name already on the map is suffixed
                ``-2``, ``-3``, … (#321).
            visible: Whether the layer is drawn. ``False`` builds it hidden **and** describes it
                hidden — before, the flag fell through ``**opts`` to HoloViews, which hid the
                element while the figure went on calling it visible (#327).
            **opts: Extra HoloViews style options applied to the element.

        Returns:
            The same map instance, so builder calls chain.

        Examples:
            - Fill polygons by a population column with fixed colour limits:
                ```python
                >>> from pyramids.feature import FeatureCollection              # doctest: +SKIP
                >>> from digitalearth.interactive import InteractiveMap         # doctest: +SKIP
                >>> admin = FeatureCollection.read_file("admin.geojson")        # doctest: +SKIP
                >>> m = InteractiveMap().choropleth(admin, "pop", clim=(0, 1e6))  # doctest: +SKIP
                >>> [d.name for d in m.layers[0].vdims]                         # doctest: +SKIP
                ['pop']

                ```

        Raises:
            KeyError: when ``column`` is not a column of ``features``.
            ValueError: when a graduated ``scheme`` cannot classify ``column`` (unknown scheme name, a
                constant column, ``k < 1``, …).
        """
        self._require_vector(features, "choropleth")
        if column not in getattr(features, "columns", [column]):
            raise KeyError(
                f"choropleth column {column!r} not found in the feature attributes"
            )
        apply_opacity(opacity, opts)
        if isinstance(scheme, str) and scheme.lower() == "categorical":
            return self._categorical_polygons(
                features, column, cmap=cmap, name=name, visible=visible, **opts
            )
        if scheme is not None:
            if clim is not None:
                opts = {"clim": clim, **opts}
            return self._graduated_polygons(
                features,
                column,
                scheme=scheme,
                k=k,
                cmap=cmap,
                name=name,
                visible=visible,
                **opts,
            )
        # Continuous ramp: no discrete breaks — clear any recorded from a prior categorical call.
        self.last_breaks = None
        if clim is not None:
            opts = {"clim": clim, **opts}
        # Resolved here rather than by `polygons()`, which never sees the keyword: `choropleth` takes it
        # through `**opts`.
        threshold = self._resolve_big_data_threshold(
            opts.pop("big_data_threshold", None),
            caller="InteractiveMap.choropleth()",
        )
        return self._polygon_layer(
            features,
            "choropleth",
            column=column,
            cmap=cmap,
            rasterize=opts.pop("rasterize", "auto"),
            threshold=threshold,
            name=name,
            visible=visible,
            **opts,
        )

    def _uv_arrays(
        self, u: Any, v: Any, *, band: int | Sequence[int], density: float
    ) -> tuple:
        """Extract subsampled ``(x, y, u, v)`` display-CRS arrays from two pyramids bands.

        Args:
            u: The eastward-component ``Dataset`` / ``Source`` (reprojected through pyramids).
            v: The northward-component ``Dataset`` / ``Source`` (same grid as ``u``).
            band: 1-based band read from each, or the two bands when they differ.
            density: Keep-fraction in ``(0, 1]`` — the grid is strided by ``round(1/density)`` so the
                field stays legible at web resolution (``1.0`` keeps every cell).

        Returns:
            ``(x, y, u, v)`` — 1-D ``x``/``y`` cell-centre coords and 2-D ``u``/``v`` arrays, strided.

        Raises:
            ValueError: when ``density`` is not in ``(0, 1]``.
        """
        _refuse_density(density)
        u_band, v_band = component_bands(band)
        su = self._to_display_source(u, band=u_band)
        sv = self._to_display_source(v, band=v_band)
        step = max(1, round(1.0 / density))
        x = su.x.values[::step]
        y = su.y.values[::step]
        u_arr = _masked_to_nan(su.z.values)[::step, ::step]
        v_arr = _masked_to_nan(sv.z.values)[::step, ::step]
        return x, y, u_arr, v_arr

    @_skips_off_limb
    def vectorfield(
        self,
        u: Any,
        v: Any,
        *,
        band: int = DEFAULT_BAND,
        density: float = 1.0,
        color_by: str | None = "magnitude",
        cmap: str = "viridis",
        name: str | None = None,
        visible: bool = True,
        **opts: Any,
    ) -> Self:
        """Add a u/v vector field as interactive arrows (parity with ``Map.quiver``, recipe I6).

        Args:
            u: Eastward-component ``Dataset`` / ``Source``; reprojected through pyramids.
            v: Northward-component ``Dataset`` / ``Source`` on the same grid.
            band: 1-based band read from each component.
            density: Keep-fraction in ``(0, 1]`` controlling arrow density (``1.0`` = every cell).
            color_by: ``"magnitude"`` colours arrows by speed; ``None`` draws uniform arrows.
            cmap: Colormap used when ``color_by="magnitude"``.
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
            ValueError: when ``density`` is not in ``(0, 1]``.
        """
        _require_holoviz()
        held: dict[str, Any] = {}
        described_opts = describe_opts(held, opts)
        return self.add_layer(
            None,
            name=name,
            visible=visible,
            kind="vectors",
            # The pair is the source: a field is not drawable from either component alone.
            source=(u, v),
            held=held,
            symbology=Symbology(
                props={
                    "via": "vectorfield",
                    "band": band,
                    "density": density,
                    "color_by": color_by,
                    "cmap": describe(held, "cmap", cmap, cmap_name(cmap)),
                    "opts": described_opts,
                }
            ),
        )

    @_skips_off_limb
    def streamlines(
        self,
        u: Any,
        v: Any,
        *,
        band: int = DEFAULT_BAND,
        density: float = 1.0,
        name: str | None = None,
        visible: bool = True,
        **opts: Any,
    ) -> Self:
        """Add streamlines of a u/v field: the lines along which the flow runs, each with an arrow head.

        They are worked out once, from the whole grid, and drawn as paths, so they are on the live map as well as in
        a saved image. For the speed of the flow, put them over a :meth:`vectorfield` or a :meth:`field`.

        Args:
            u: Eastward-component `Dataset` / `Source`; reprojected through pyramids.
            v: Northward-component `Dataset` / `Source` on the same grid.
            band: 1-based band read from each component.
            density: How close together the lines are, in `(0, 1]`. `1.0` fills the map; a lower one leaves
                more space between them.
            name: The caller's own name for the layer, used as its id and its label; `None`
                (default) generates one from the kind, and a name already on the map is suffixed
                `-2`, `-3`, … (#321).
            visible: Whether the layer is drawn. `False` builds it hidden **and** describes it
                hidden — before, the flag fell through `**opts` to HoloViews, which hid the
                element while the figure went on calling it visible (#327).
            **opts: Extra HoloViews style options applied to the lines, such as `color` and `line_width`.

        Returns:
            The same map instance, so builder calls chain.

        Raises:
            ValueError: when `density` is not in `(0, 1]`, or the grid is a single row or column of cells.
        """
        _require_holoviz()
        held: dict[str, Any] = {}
        described_opts = describe_opts(held, opts)
        return self.add_layer(
            None,
            name=name,
            visible=visible,
            kind="streamlines",
            source=(u, v),
            held=held,
            symbology=Symbology(
                props={
                    "via": "streamlines",
                    "band": band,
                    "density": density,
                    "opts": described_opts,
                }
            ),
        )

    def barbs(
        self,
        u: Any,
        v: Any,
        *,
        band: int = DEFAULT_BAND,
        density: float = 1.0,
        name: str | None = None,
        visible: bool = True,
        **opts: Any,
    ) -> Self:
        """Add wind barbs of a u/v field (parity with ``Map.barbs``).

        A notebook shows a map with barbs in a frame of its own. It pans and zooms like any other, but what a reader
        does on it does not reach Python.

        Args:
            u: Eastward-component ``Dataset`` / ``Source``; reprojected through pyramids.
            v: Northward-component ``Dataset`` / ``Source`` on the same grid.
            band: 1-based band read from each component.
            density: Keep-fraction in ``(0, 1]`` subsampling the field before drawing barbs (same
                meaning as :meth:`vectorfield`'s ``density``; ``1.0`` keeps every cell).
            name: The caller's own name for the layer, used as its id and its label; ``None``
                (default) generates one from the kind, and a name already on the map is suffixed
                ``-2``, ``-3``, … (#321).
            visible: Whether the layer is drawn. ``False`` builds it hidden **and** describes it
                hidden — before, the flag fell through ``**opts`` to HoloViews, which hid the
                element while the figure went on calling it visible (#327).
            **opts: Extra style options in matplotlib's words. The live map follows `color`, `barbcolor`, `linewidth`,
                `alpha`, `cmap` and `visible`; the others, such as `length`, are for a saved image.

        Returns:
            The same map instance, so builder calls chain.

        Raises:
            ImportError: when the installed GeoViews has no ``WindBarbs`` element.
            ValueError: when ``density`` is not in ``(0, 1]``.
        """
        gv, _ = _require_holoviz()
        # Refused here, because the message answers the builder the caller called.
        if not hasattr(gv, "WindBarbs"):
            raise ImportError(
                "barbs need gv.WindBarbs (GeoViews ≥1.15); it is absent in this GeoViews build"
            )
        held: dict[str, Any] = {}
        described_opts = describe_opts(held, opts)
        return self.add_layer(
            None,
            name=name,
            visible=visible,
            kind="vectors",
            source=(u, v),
            held=held,
            symbology=Symbology(
                props={
                    "via": "barbs",
                    "band": band,
                    "density": density,
                    "opts": described_opts,
                }
            ),
        )

    @_skips_off_limb
    def hexbin(
        self,
        features: Any,
        *,
        gridsize: int = 30,
        aggregator: str = "mean",
        column: str | None = None,
        cmap: str = "viridis",
        name: str | None = None,
        visible: bool = True,
        **opts: Any,
    ) -> Self:
        """Add an equal-area hex-bin density layer (honest no-overplot density, recipe I7).

        Args:
            features: A point `FeatureCollection`; reprojected through pyramids.
            gridsize: Number of hexagons across — higher is finer.
            aggregator: Per-bin reducer of `column`: `"count"`, `"mean"`, `"sum"`, `"min"`, `"max"` or
                `"std"`. `"count"` ignores `column`, and without a `column` every hexagon holds its number
                of points, whatever is named here.
            column: Value column aggregated per bin (required for non-`count` aggregators).
            cmap: Colormap name.
            name: The caller's own name for the layer, used as its id and its label; `None`
                (default) generates one from the kind, and a name already on the map is suffixed
                `-2`, `-3`, … (#321).
            visible: Whether the layer is drawn. `False` builds it hidden **and** describes it
                hidden — before, the flag fell through `**opts` to HoloViews, which hid the
                element while the figure went on calling it visible (#327).
            **opts: Extra HoloViews style options applied to the element.

        Returns:
            The same map instance, so builder calls chain.

        Raises:
            ValueError: when a `column` is given and `aggregator` is not one of the names above. The
                refusal lists them.

        Examples:
            - Without a column each hexagon holds the number of points in it:
                ```python
                >>> from pyramids.feature import FeatureCollection
                >>> from digitalearth.interactive import InteractiveMap
                >>> wells = FeatureCollection.from_features(
                ...     [
                ...         {
                ...             "type": "Feature",
                ...             "geometry": {"type": "Point", "coordinates": [lon, 52.0]},
                ...             "properties": {"depth": depth},
                ...         }
                ...         for lon, depth in [(4.0, 2.0), (4.0, 60.0), (5.0, 9.0)]
                ...     ],
                ...     crs=4326,
                ... )
                >>> m = InteractiveMap(crs=4326).hexbin(wells, gridsize=10)
                >>> m.layer_ids, m.get_layer("heatmap-1").symbology.props["column"]
                (['heatmap-1'], None)

                ```
            - Colour each hexagon by the sum of a column, and read back what the layer records:
                ```python
                >>> from pyramids.feature import FeatureCollection
                >>> from digitalearth.interactive import InteractiveMap
                >>> wells = FeatureCollection.from_features(
                ...     [
                ...         {
                ...             "type": "Feature",
                ...             "geometry": {"type": "Point", "coordinates": [lon, 52.0]},
                ...             "properties": {"depth": depth},
                ...         }
                ...         for lon, depth in [(4.0, 2.0), (4.0, 60.0), (5.0, 9.0)]
                ...     ],
                ...     crs=4326,
                ... )
                >>> m = InteractiveMap(crs=4326).hexbin(wells, column="depth", aggregator="sum", name="deep")
                >>> props = m.get_layer("deep").symbology.props
                >>> props["column"], props["aggregator"], props["gridsize"]
                ('depth', 'sum', 30)

                ```
            - A name the layer cannot reduce a column by is refused at the call, and nothing is added:
                ```python
                >>> from pyramids.feature import FeatureCollection
                >>> from digitalearth.interactive import InteractiveMap
                >>> wells = FeatureCollection.from_features(
                ...     [
                ...         {
                ...             "type": "Feature",
                ...             "geometry": {"type": "Point", "coordinates": [lon, 52.0]},
                ...             "properties": {"depth": depth},
                ...         }
                ...         for lon, depth in [(4.0, 2.0), (4.0, 60.0), (5.0, 9.0)]
                ...     ],
                ...     crs=4326,
                ... )
                >>> m = InteractiveMap(crs=4326)
                >>> m.hexbin(wells, column="depth", aggregator="median")  # doctest: +ELLIPSIS
                Traceback (most recent call last):
                    ...
                ValueError: hexbin() got an unknown aggregator 'median'; choose from ['count', 'mean', ...]
                >>> m.layer_ids
                []

                ```
        """
        _require_holoviz()
        if column:
            # Called for its refusal: the drawer reads the same table when the layer is drawn.
            _hexbin_reducer(aggregator)
        held: dict[str, Any] = {}
        described_opts = describe_opts(held, opts)
        return self.add_layer(
            None,
            name=name,
            visible=visible,
            kind="heatmap",
            source=features,
            held=held,
            symbology=Symbology(
                props={
                    "via": "hexbin",
                    "gridsize": gridsize,
                    "aggregator": aggregator,
                    "column": column,
                    "cmap": describe(held, "cmap", cmap, cmap_name(cmap)),
                    "opts": described_opts,
                }
            ),
        )

    @_skips_off_limb
    def kde(
        self,
        features: Any,
        *,
        filled: bool = True,
        cmap: str = "viridis",
        name: str | None = None,
        visible: bool = True,
        **opts: Any,
    ) -> Self:
        """Add a 2-D kernel-density layer of point positions (parity with ``Map.kde``, recipe I7).

        Args:
            features: A point ``FeatureCollection``; reprojected through pyramids.
            filled: Fill the density bands (``True``) or draw contour lines (``False``).
            cmap: Colormap name.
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
        held: dict[str, Any] = {}
        described_opts = describe_opts(held, opts)
        return self.add_layer(
            None,
            name=name,
            visible=visible,
            kind="heatmap",
            source=features,
            held=held,
            symbology=Symbology(
                props={
                    "via": "kde",
                    "filled": filled,
                    "cmap": describe(held, "cmap", cmap, cmap_name(cmap)),
                    "opts": described_opts,
                }
            ),
        )

    @_skips_off_limb
    def graph(
        self,
        nodes: Any,
        edges: Any,
        *,
        weight: str | None = None,
        bundle: bool = False,
        node_id: str = "id",
        cmap: str = "viridis",
        name: str | None = None,
        visible: bool = True,
        **opts: Any,
    ) -> Self:
        """Add a network / origin-destination flow map (parity-plus for ``Map.sankey``, recipe I9).

        Args:
            nodes: A point ``FeatureCollection``/GeoDataFrame of network nodes; reprojected through
                pyramids. Each node's ``node_id`` column is the index the edges reference.
            edges: An iterable of ``(src_id, dst_id[, weight])`` tuples, or a DataFrame with those
                columns.
            weight: Optional edge-weight column driving line width/colour.
            bundle: Bundle edges (``holoviews.operation.connect_edges``) then datashade them — for
                dense networks. Note ``hammer_bundle`` (the heavy variant) is not used; this is the
                cheap ``connect_edges``.
            node_id: The node-id column name on ``nodes``.
            cmap: Colormap used when ``weight`` is given.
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
        held: dict[str, Any] = {}
        described_opts = describe_opts(held, opts)
        return self.add_layer(
            None,
            name=name,
            visible=visible,
            kind="flow",
            # One source, because the layer draws the join of the two: neither the node table nor the
            # edge table describes it on its own.
            source=(nodes, edges),
            held=held,
            symbology=Symbology(
                props={
                    "via": "graph",
                    "weight": weight,
                    "bundle": bundle,
                    "node_id": node_id,
                    "cmap": describe(held, "cmap", cmap, cmap_name(cmap)),
                    "opts": described_opts,
                }
            ),
        )

    def flow(
        self,
        nodes: Any,
        edges: Any,
        *,
        weight: str | None = None,
        name: str | None = None,
        visible: bool = True,
        **opts: Any,
    ) -> Self:
        """Spatial-flow alias of :meth:`graph` mirroring ``Map.sankey``'s framing (DI.15).

        Args:
            nodes: A point ``FeatureCollection`` of flow endpoints.
            edges: ``(src_id, dst_id[, weight])`` tuples.
            weight: Optional flow-magnitude column.
            name: The caller's own name for the layer, used as its id and its label; ``None``
                (default) generates one from the kind, and a name already on the figure is suffixed
                ``-2``, ``-3``, … (#321).
            visible: Whether the layer is drawn. ``False`` builds it hidden **and** describes it
                hidden, so a switcher reading the figure agrees with the drawing (#327).
            **opts: Forwarded to :meth:`graph`.

        Returns:
            The same map instance, so builder calls chain.
        """
        return self.graph(
            nodes, edges, weight=weight, name=name, visible=visible, **opts
        )
