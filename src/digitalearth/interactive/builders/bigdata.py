"""BigDataMixin — Datashader wrappers for :class:`~digitalearth.interactive.map.InteractiveMap`.

Owns ``rasterize`` / ``datashade`` (DI.2), categorical aggregation (DI.2a) and trajectory aggregation
(DI.2b). The point of this mixin: million-plus-row layers render as **server-rasterized density images**
that re-aggregate on every pan/zoom (``dynamic=True`` attaches a viewport stream), instead of emitting one
browser glyph per feature — the reason this tier scales where the static one cannot.

Datashader output depends on the canvas size, so callers (and tests) pin ``width``/``height`` for
deterministic arrays. Reprojection still happens upstream in pyramids; Datashader aggregates already-
projected planar coordinates.
"""

from collections.abc import Mapping
from pathlib import PurePath
from typing import TYPE_CHECKING, Any, Self

from loguru import logger

from digitalearth.base.spec import LayerSpec, Symbology
from digitalearth.interactive.builders.raster import _engine_pair, _travelling_pair
from digitalearth.interactive.core.base import (
    _require_holoviz,
    cmap_name,
    describe,
    describe_opts,
    free_axes,
    held_props,
    style_value,
)

#: Datashader reduction names accepted as ``aggregator=`` strings. ``count`` needs no column; the rest
#: aggregate the ``column=`` argument; ``first``/``last`` keep the first/last value landing in each cell;
#: ``count_cat`` blends per-category counts (DI.2a). Deliberately excluded: ``mode`` (Datashader implements
#: it only for rasters — it raises ``NotImplementedError`` for the point aggregation this path feeds), and
#: the top-N variants (``first_n``/``last_n``/``max_n``/``min_n``, which need an ``n=`` argument and return a
#: stacked extra dimension this thin wrapper does not render).
_AGGREGATORS = (
    "count",
    "any",
    "sum",
    "mean",
    "min",
    "max",
    "std",
    "var",
    "first",
    "last",
    "count_cat",
)


def _reject_invalid_span(clim: Any, cnorm: Any, color_key: Any, method: str) -> None:
    """Refuse a frozen span the shaded path cannot honour, with an actionable message (IN-4, M2/R2-L1).

    Two combinations reach Datashader as cryptic engine errors and are refused up front instead:

    * a span under eq-hist shading (``cnorm="eq_hist"``) — Datashader's ``shade`` raises
      ``span is not (yet) valid to use with eq_hist``; the match is case-insensitive so ``"EQ_HIST"`` is
      caught too (R2-L1);
    * a span together with a categorical ``color_key`` — a span is a continuous range and means nothing for
      ``count_cat`` category colours, which otherwise surfaces as a cryptic ``Invalid hex color`` (R2-L1).

    Args:
        clim: The recorded span, or ``None`` (nothing to check when absent).
        cnorm: The recorded normalisation, or ``None``.
        color_key: The categorical colour mapping, or ``None``.
        method: The builder name, for the message.

    Raises:
        ValueError: when a span is given under eq-hist, or together with a categorical ``color_key``.
    """
    if clim is None:
        return
    if str(cnorm).lower() == "eq_hist":
        raise ValueError(
            f"{method}() cannot freeze a span (clim=) under cnorm='eq_hist' — Datashader refuses it. Use "
            "rasterize(clim=..., cnorm='eq_hist'), which equalises via Bokeh's EqHistColorMapper, or pass a "
            "different cnorm (e.g. 'linear' or 'log') to this builder."
        )
    if color_key is not None:
        raise ValueError(
            f"{method}() cannot freeze a span (clim=) on a categorical shade (color_key=): a span is a "
            "continuous range and does not apply to category colours. Drop clim, or shade a continuous "
            "column without color_key."
        )


#: Reductions that select a single row per pixel (an argmax/argmin), so ``where=`` can look a value up at it.
_SELECTING_AGGREGATORS = ("max", "min", "first", "last")


def _resolve_aggregator(
    aggregator: Any, column: str | None, where: str | None = None
) -> Any:
    """Turn an ``aggregator`` name (+ optional ``column``/``where``) into a Datashader reduction.

    Args:
        aggregator: A name from :data:`_AGGREGATORS`, or an already-built Datashader reduction
            (passed through untouched).
        column: The value column the reduction aggregates; required for everything but ``count``.
        where: A column to look up at the per-pixel argmax/argmin of a selecting reduction (DG-10), wrapping
            the reduction in ``datashader.where``; ``None`` (default) returns the bare reduction.

    Returns:
        A Datashader reduction object (a ``where`` reduction when ``where`` is given).

    Raises:
        ValueError: for an unknown aggregator name, a column-requiring name without ``column``, or ``where``
            with a non-selecting aggregator.
    """
    import datashader as ds

    if aggregator is None:
        # A reduction object has no JSON form, so a figure read back without the held object describes
        # none. Counting is what this tier's builders default to, and what such a figure draws.
        reduction: Any = ds.count()
    elif not isinstance(aggregator, str):
        reduction = aggregator
    elif aggregator not in _AGGREGATORS:
        raise ValueError(
            f"unknown aggregator {aggregator!r}; choose from {_AGGREGATORS}"
        )
    elif aggregator == "count":
        reduction = ds.count()
    elif column is None:
        raise ValueError(f"aggregator {aggregator!r} needs a column= to aggregate")
    else:
        reduction = getattr(ds, aggregator)(column)
    if where is None:
        return reduction
    # ``None`` resolves to ``count()`` (non-selecting); treat it as ``"count"`` so ``where=`` is refused
    # cleanly rather than crashing inside datashader. A pre-built reduction object is trusted, as the rest of
    # this resolver trusts one (review R2-L3).
    name = "count" if aggregator is None else aggregator
    if isinstance(name, str) and name not in _SELECTING_AGGREGATORS:
        raise ValueError(
            f"where= looks up a value at the argmax/argmin of a selecting reduction; aggregator "
            f"{name!r} does not select — use one of {_SELECTING_AGGREGATORS}."
        )
    return ds.where(reduction, where)


def _spread_props(spread: Any, dynspread: Any) -> dict:
    """Normalise ``spread=``/``dynspread=`` builder arguments into persistable prop entries (DG-1).

    Args:
        spread: A pixel-radius ``int``, a ``{px, shape, how}`` mapping, or ``None``.
        dynspread: ``True`` / a ``{max_px, threshold, shape, how}`` mapping to grow adaptively, or
            ``False`` / ``None``.

    Returns:
        A dict carrying a ``"spread"`` and/or ``"dynspread"`` scalar-dict entry (empty when neither is
        active); ``px=0`` is an identity spread and is treated as off.
    """
    out: dict = {}
    if spread is not None:
        cfg = {"px": spread} if isinstance(spread, int) else dict(spread)
        if cfg.get("px", 1):
            out["spread"] = cfg
    if dynspread:
        out["dynspread"] = {} if dynspread is True else dict(dynspread)
    return out


def _render_options(render: Any, allowed: tuple[str, ...], caller: str) -> dict:
    """Validate a ``render=`` datashade-appearance options mapping against a builder's accepted keys.

    The datashade appearance knobs (``spread``/``dynspread`` pixel growing, the shade ``max_alpha``/
    ``min_alpha``/``rescale_discrete_levels``, the trajectory ``line_width``/``antialias``) are grouped under
    one ``render=`` mapping per builder rather than a dozen individual keyword arguments.

    Args:
        render: The caller's ``render=`` mapping, or ``None``.
        allowed: The option names this builder recognises.
        caller: The builder name, for the error message.

    Returns:
        A plain dict of the given options (empty when ``render`` is falsy).

    Raises:
        ValueError: when ``render`` names an option outside ``allowed``.
    """
    if not render:
        return {}
    options = dict(render)
    unknown = sorted(set(options) - set(allowed))
    if unknown:
        raise ValueError(
            f"{caller}(): unknown render option(s) {unknown}; choose from {list(allowed)}"
        )
    return options


#: Datashade shade-control knobs (DG-12): the builder's prop name -> the shade op's kwarg name. ``max_alpha``
#: avoids colliding with the tier-wide ``alpha`` element-opacity keyword (a float 0..1 passed through
#: ``**opts`` to ``element.opts``); it feeds the shade op's own ``alpha`` (the 0..255 maximum). The rest map 1:1.
_SHADE_KNOBS = {
    "max_alpha": "alpha",
    "min_alpha": "min_alpha",
    "rescale_discrete_levels": "rescale_discrete_levels",
}


def _shade_knobs(props: Mapping) -> dict:
    """Return the recorded datashade shade controls as shade-op kwargs (DG-12).

    Args:
        props: The layer's resolved props.

    Returns:
        A dict keyed by the shade op's own kwarg names (``alpha``/``min_alpha``/``rescale_discrete_levels``),
        holding only the knobs that were recorded (not ``None``), for splatting into the shade op.
    """
    return {
        op_kw: props[prop]
        for prop, op_kw in _SHADE_KNOBS.items()
        if props.get(prop) is not None
    }


def _apply_spread(element: Any, props: Mapping) -> Any:
    """Apply a layer's recorded ``spread``/``dynspread`` to its rasterized/shaded element (DG-1).

    Both grow the footprint of each lit pixel so a sparse layer (scattered gauges, occurrence points) stays
    visible — ``spread`` by a fixed radius, ``dynspread`` by a zoom-adaptive one. Recorded as scalar dicts so
    they travel in the figure and re-apply on every redraw, the same post-op :meth:`trajectory` runs for its
    own ``dynspread``.

    Args:
        element: The rasterized/shaded element (or its ``DynamicMap``) to grow.
        props: The layer's resolved props, read for ``spread``/``dynspread`` configs.

    Returns:
        The element with the spread ops applied, or unchanged when neither is recorded.
    """
    spread_cfg = props.get("spread")
    if spread_cfg:
        from holoviews.operation.datashader import spread as _spread

        element = _spread(element, **dict(spread_cfg))
    dyn_cfg = props.get("dynspread")
    if dyn_cfg is not None:
        from holoviews.operation.datashader import dynspread as _dynspread

        element = _dynspread(element, **dict(dyn_cfg))
    return element


def _color_key(recorded: Any) -> Any:
    """Return a recorded `color_key` in the shape Datashader reads it.

    HoloViews and Datashader take either a ``{category: colour}`` mapping or a colour list in category order.
    A description stores a list as a tuple, so the drawer gets one back as a tuple — and passing that through
    ``dict()``, as both drawers did, refused every colour list (review L6).

    Args:
        recorded: The `color_key` the layer recorded: a mapping, or a sequence of colours.

    Returns:
        A plain ``dict`` for a mapping, a ``list`` for a sequence.
    """
    if isinstance(recorded, Mapping):
        return dict(recorded)
    return list(recorded)


if TYPE_CHECKING:  # pragma: no cover - resolved by the type checker, never at runtime
    from digitalearth.interactive.core.base import InteractiveMapBase as _MixinBase
else:  # at runtime the mixin stays a plain class, so the composed MRO is unchanged
    _MixinBase = object


def _track_path(hv: Any, gdf: Any, track_column: str | None, by: str | None) -> Any:
    """Connect ordered point rows into one NaN-separated path per track.

    Datashader aggregates a path with `Canvas.line`, which needs every track in one table separated by a
    row of NaNs — otherwise the last point of one track is joined to the first of the next.

    Args:
        hv: The HoloViews module.
        gdf: The reprojected point frame, in track order.
        track_column: The column identifying each track, or `None` for one track.
        by: A categorical column colouring the tracks, carried as the path's value dimension.

    Returns:
        A ``hv.Path`` over the concatenated tracks.
    """
    import numpy as np
    import pandas as pd

    groups = gdf.groupby(track_column, sort=False) if track_column else [(None, gdf)]
    frames = []
    for _, track in groups:
        frame = pd.DataFrame(
            {"x": track.geometry.x.to_numpy(), "y": track.geometry.y.to_numpy()}
        )
        if by is not None:
            frame[by] = track[by].to_numpy()
        frames.append(frame)
        frames.append(
            frame.iloc[:1].assign(x=np.nan, y=np.nan)
        )  # NaN row separates tracks
    table = pd.concat(frames[:-1], ignore_index=True)
    if by is not None:
        table[by] = table[by].astype("category")
    return hv.Path(table, kdims=["x", "y"], vdims=[by] if by else [])


def draw_rasterize(interactive_map: Any, data: Any, layer: LayerSpec) -> Any:
    """Re-aggregate a layer's rows into a numeric image at the described reduction.

    Args:
        interactive_map: The map being drawn.
        data: The layer's source — an element, or a frame that becomes a point layer.
        layer: The layer's description.

    Returns:
        A :class:`~digitalearth.interactive.render.renderer.DrawnLayer`.

    Raises:
        ValueError: when the recorded reduction is not one :func:`_resolve_aggregator` knows, or is one
            that needs a column and none was recorded.
    """
    from holoviews.operation.datashader import rasterize as _rasterize

    from digitalearth.interactive.render.renderer import DrawnLayer

    _require_holoviz()
    props = held_props(interactive_map, layer)
    column = props.get("column")
    where = props.get("where")
    # Carry both the selector column and the where= lookup column as vdims so a where reduction can read it.
    vdims = [c for c in (column, where) if c] or None
    element = interactive_map._as_element(data, method="rasterize", vdims=vdims)
    rasterize_kwargs = dict(props.get("canvas") or {})
    rasterized = _rasterize(
        element,
        aggregator=_resolve_aggregator(props.get("aggregator"), column, where),
        dynamic=props.get("dynamic", True),
        **rasterize_kwargs,
    )
    # The builder's own style, then the caller's keywords over it. Both halves are read off the
    # description here; what the map holds beside the layer is merged in earlier, by `held_props`.
    common = {**dict(props.get("common") or {}), **dict(props.get("opts") or {})}
    # A frozen colour scale (IN-4): `clim` + `cnorm` reach Bokeh's colour mapper here. For `eq_hist` this is
    # the X-4 workaround — datashader refuses `span` under eq-hist, so the equalisation is handed to Bokeh's
    # `EqHistColorMapper`, which does take explicit `low`/`high`. The recorded list is restored to the
    # `(low, high)` tuple HoloViews declares `clim` with, exactly as `field`/`timecube` do.
    if "clim" in common:
        common["clim"] = _engine_pair(common["clim"])
    rasterized = _apply_spread(rasterized, props)
    rasterized = interactive_map._styled(
        rasterized, common=common, bokeh={"tools": ["hover"]}, element_name="Image"
    )
    return DrawnLayer(element=rasterized, style=common)


def draw_datashade(interactive_map: Any, data: Any, layer: LayerSpec) -> Any:
    """Shade a layer's rows into an RGB image at the described reduction.

    Args:
        interactive_map: The map being drawn.
        data: The layer's source — an element, or a frame that becomes a point layer.
        layer: The layer's description.

    Returns:
        A :class:`~digitalearth.interactive.render.renderer.DrawnLayer`.

    Raises:
        ValueError: when the recorded reduction is not one :func:`_resolve_aggregator` knows, or is one
            that needs a column and none was recorded.
    """
    from holoviews.operation.datashader import datashade as _datashade

    from digitalearth.interactive.render.renderer import DrawnLayer

    _require_holoviz()
    props = held_props(interactive_map, layer)
    column = props.get("column")
    element = interactive_map._as_element(
        data,
        method="datashade",
        vdims=[column] if column else None,
        columnar=bool(props.get("inspect")),
    )
    op_kwargs: dict = dict(props.get("canvas") or {})
    color_key = props.get("color_key")
    if color_key is not None:
        op_kwargs["color_key"] = _color_key(color_key)
    else:
        op_kwargs["cmap"] = props.get("cmap")
    # Frozen colour scale (IN-4): a recorded `clim` becomes the shade `clims` (span), and `cnorm` its
    # normalisation — defaulting to "linear" because Datashader refuses a span under eq-hist (X-4). Without a
    # `clim` the shade re-autoranges per frame, HoloViews' default, so neither key is passed then.
    clim = _engine_pair(props.get("clim"))
    cnorm = props.get("cnorm")
    if clim is not None:
        op_kwargs["clims"] = clim
        op_kwargs["cnorm"] = cnorm or "linear"
    elif cnorm is not None:
        op_kwargs["cnorm"] = cnorm
    op_kwargs.update(_shade_knobs(props))
    shaded = _datashade(
        element,
        aggregator=_resolve_aggregator(props.get("aggregator"), column),
        dynamic=props.get("dynamic", True),
        **op_kwargs,
    )
    shaded = interactive_map._warped(_apply_spread(shaded, props))
    common = {**dict(props.get("common") or {}), **dict(props.get("opts") or {})}
    styled = interactive_map._styled(shaded, common=common or None, element_name="RGB")
    if props.get("inspect") and interactive_map._projection is None:
        # Overlay HoloViews' inspect_points so hover reads the aggregate under the cursor, not the bare
        # RGB pixel (D9). Built off the un-styled shade, which carries the datashade pipeline it samples;
        # it follows the layer's own dynamic/static mode.
        from holoviews.operation.datashader import inspect_points as _inspect_points

        styled = styled * _inspect_points(shaded, dynamic=props.get("dynamic", True))
    return DrawnLayer(element=styled, style=common)


def draw_trajectory(interactive_map: Any, data: Any, layer: LayerSpec) -> Any:
    """Shade a layer's ordered points as track density.

    Args:
        interactive_map: The map being drawn.
        data: The layer's source — the point frame whose row order walks each track.
        layer: The layer's description.

    Returns:
        A :class:`~digitalearth.interactive.render.renderer.DrawnLayer`.
    """
    from holoviews.operation.datashader import datashade as _datashade
    from holoviews.operation.datashader import dynspread as _dynspread

    from digitalearth.interactive.render.renderer import DrawnLayer

    _, hv = _require_holoviz()
    props = held_props(interactive_map, layer)
    by = props.get("by")
    path = _track_path(
        hv,
        interactive_map._display_gdf(data, method="trajectory"),
        props.get("track_column"),
        by,
    )
    op_kwargs: dict = dict(props.get("canvas") or {})
    if by is not None:
        import datashader as ds

        op_kwargs["aggregator"] = ds.count_cat(by)
        color_key = props.get("color_key")
        if color_key is not None:
            op_kwargs["color_key"] = _color_key(color_key)
    else:
        op_kwargs["cmap"] = props.get("cmap")
    # Frozen colour scale (IN-4), as in draw_datashade: clims=span, cnorm defaults to "linear" under a span.
    traj_clim = _engine_pair(props.get("clim"))
    traj_cnorm = props.get("cnorm")
    if traj_clim is not None:
        op_kwargs["clims"] = traj_clim
        op_kwargs["cnorm"] = traj_cnorm or "linear"
    elif traj_cnorm is not None:
        op_kwargs["cnorm"] = traj_cnorm
    if props.get("line_width"):
        op_kwargs["line_width"] = props["line_width"]
    op_kwargs.update(_shade_knobs(props))
    shaded = _datashade(path, dynamic=props.get("dynamic", True), **op_kwargs)
    if props.get("dynspread"):
        shaded = _dynspread(shaded)
    shaded = interactive_map._warped(shaded)
    common = {**dict(props.get("common") or {}), **dict(props.get("opts") or {})}
    return DrawnLayer(
        element=interactive_map._styled(
            shaded, common=common or None, element_name="RGB"
        ),
        style=common,
    )


class BigDataMixin(_MixinBase):
    """Datashader builders (DI.2): viewport-rasterized density layers for huge vector data.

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

    def _as_element(
        self,
        layer: Any,
        *,
        method: str,
        vdims: list | None = None,
        columnar: bool = False,
    ) -> Any:
        """Return `layer` as a HoloViews element (GeoDataFrames become point layers).

        Args:
            layer: A HoloViews/GeoViews element, or a (Feature)GeoDataFrame routed through the
                vector plumbing (reproject in pyramids → `gv.Points`).
            method: The calling builder's name, quoted in the raster guard applied to a GeoDataFrame input.
            vdims: Value dimensions to carry when building from a GeoDataFrame.
            columnar: Build a GeoDataFrame's points from two columns of numbers, carrying every attribute. The
                engine's search for the point under the cursor finds nothing in a geometry column.

        Returns:
            The HoloViews element to rasterize.
        """
        gv, hv = _require_holoviz()
        if isinstance(layer, hv.core.Dimensioned):
            # A pre-built element handed straight to rasterize/datashade is not reprojected through pyramids
            # like a (Feature)GeoDataFrame is, so its CRS is guarded here too (IN-16).
            self._guard_element_crs(layer, caller="rasterize/datashade")
            kind = type(layer).__name__
            if self._projection is None or hasattr(layer, "crs"):
                return layer
            if not hasattr(gv, kind):
                return layer
            # It is in the map's CRS without saying so, which under a projection it has to.
            return self._placed(kind, layer, kdims=layer.kdims, vdims=layer.vdims)
        gdf = self._display_gdf(layer, method=method)
        if not columnar:
            return self._vector_element("Points", gdf, vdims=vdims)
        table = gdf.drop(columns=gdf.geometry.name)
        attributes = list(table.columns)
        axes = free_axes(attributes, ("Longitude", "Latitude"))
        table = table.assign(
            **dict(zip(axes, (gdf.geometry.x, gdf.geometry.y), strict=True))
        )
        shapes, where = self._shapes()
        return shapes.Points(table, kdims=axes, vdims=attributes, **where)

    def rasterize(
        self,
        layer: Any,
        *,
        aggregator: Any = "count",
        column: str | None = None,
        dynamic: bool = True,
        cmap: str = "viridis",
        clim: tuple[float, float] | None = None,
        cnorm: str | None = None,
        where: str | None = None,
        render: Mapping[str, Any] | None = None,
        name: str | None = None,
        visible: bool = True,
        **opts: Any,
    ) -> Self:
        """Add a server-rasterized density layer that re-aggregates on zoom.

        Produces a numeric image (Bokeh keeps colorbar + hover + live recolor), aggregating all
        rows per screen pixel — a million points cost the same as a thousand.

        Args:
            layer: A HoloViews element or a (Feature)GeoDataFrame (becomes a point layer).
            aggregator: Reduction name (``"count"``/``"mean"``/``"sum"``/…/``"count_cat"``) or a
                Datashader reduction object.
            column: The value column aggregated by column-requiring reductions.
            dynamic: Re-rasterize on every viewport change (needs a live kernel/server); ``False``
                bakes a single static image (deterministic — what the tests assert on).
            cmap: Colormap for the rasterized image.
            clim: Frozen ``(vmin, vmax)`` colour limits (IN-4). ``None`` (default) lets Bokeh auto-range
                the rasterized image, which re-ranges per viewport; a pair pins the colour scale so a
                rasterized layer can share one range with a neighbouring ``field``. The limits reach Bokeh's
                colour mapper rather than Datashader, so a frozen scale works even under ``cnorm="eq_hist"``,
                which Datashader itself refuses to combine with a span (the X-4 workaround).
            cnorm: Colour normalisation Bokeh applies — ``"linear"`` (the default when limits are pinned),
                ``"log"`` or ``"eq_hist"``. ``None`` leaves Bokeh's default. With ``clim`` and
                ``cnorm="eq_hist"`` the equalisation is Bokeh's ``EqHistColorMapper``, which takes explicit
                limits. (``"cbrt"`` is **not** valid here — ``rasterize`` normalises in Bokeh's colour mapper,
                which takes ``linear``/``log``/``eq_hist`` only; ``cbrt`` applies to ``datashade``/``trajectory``.)
            where: Look up a column's value at the per-pixel argmax/argmin of a **selecting** aggregator
                (DG-10) — e.g. ``aggregator="max", column="value", where="id"`` paints each pixel with the id
                of the row whose ``value`` is highest there. Needs a selecting ``aggregator``
                (``max``/``min``/``first``/``last``); ``None`` (default) returns the plain aggregate.
            render: Datashade appearance options (DG-1), a mapping with any of: ``spread`` (grow each pixel by
                a fixed radius — an ``int`` or a ``{px, shape, how}`` mapping — so a sparse layer stays visible;
                ``px=0`` is a no-op) and ``dynspread`` (grow by a **zoom-adaptive** radius — ``True`` for
                Datashader's defaults, or a ``{max_px, threshold, shape, how}`` mapping). ``None`` (default)
                leaves the image ungrown.
            name: The caller's own name for the layer, used as its id and its label; ``None``
                (default) generates one from the kind, and a name already on the map is suffixed
                ``-2``, ``-3``, … (#321).
            visible: Whether the layer is drawn. ``False`` builds it hidden **and** describes it
                hidden — before, the flag fell through ``**opts`` to HoloViews, which hid the
                element while the figure went on calling it visible (#327).
            **opts: ``width``/``height`` pin the canvas; everything else styles the result.

        Returns:
            The same map instance, so builder calls chain.
        """
        _require_holoviz()
        render_opts = _render_options(render, ("spread", "dynspread"), "rasterize")
        canvas = {key: opts.pop(key) for key in ("width", "height") if key in opts}
        held: dict = {}
        described_opts = describe_opts(held, opts)
        common: dict[str, Any] = {
            "cmap": style_value(held, "cmap", cmap, cmap_name(cmap)),
            "colorbar": True,
        }
        # A frozen colour scale rides in `common` so the drawer hands it to Bokeh's colour mapper (IN-4). The
        # pair is recorded in the travelling (list) spelling, as `field`/`timecube` record theirs.
        if clim is not None:
            common["clim"] = style_value(held, "clim", _travelling_pair(clim))
        if cnorm is not None:
            common["cnorm"] = cnorm
        return self.add_layer(
            None,
            name=name,
            visible=visible,
            kind="raster",
            source=layer,
            held=held,
            symbology=Symbology(
                props={
                    "via": "rasterize",
                    # A Datashader reduction is a live object; held beside the layer, and described as
                    # nothing, which is the `"count"` every reader without it aggregates by.
                    "aggregator": describe(held, "aggregator", aggregator),
                    "column": column,
                    "where": where,
                    "dynamic": dynamic,
                    "canvas": canvas,
                    "common": common,
                    "opts": described_opts,
                    **_spread_props(
                        render_opts.get("spread"), render_opts.get("dynspread")
                    ),
                }
            ),
        )

    def datashade(
        self,
        layer: Any,
        *,
        cmap: str = "viridis",
        color_key: Any | None = None,
        aggregator: Any = "count",
        column: str | None = None,
        dynamic: bool = True,
        clim: tuple[float, float] | None = None,
        cnorm: str | None = None,
        render: Mapping[str, Any] | None = None,
        inspect: bool = False,
        name: str | None = None,
        visible: bool = True,
        **opts: Any,
    ) -> Self:
        """Add a fully shaded (RGB) density layer — categorical blends via ``color_key`` (DI.2a).

        Unlike :meth:`rasterize` the colour-mapping happens server-side too (no Bokeh colorbar /
        live recolor) — use it when categories must blend per pixel, e.g. landcover classes.

        Args:
            layer: A HoloViews element or a (Feature)GeoDataFrame (becomes a point layer).
            cmap: Colormap for continuous shading (ignored when ``color_key`` is given).
            color_key: ``{category: colour}`` mapping for categorical shading, or a list of colours in
                category order — the two forms HoloViews takes; requires a
                ``count_cat``/``by`` aggregation over ``column``. Non-categorical columns are
                converted (and the conversion logged — no silent dtype switch).
            aggregator: Reduction name or Datashader reduction; ``color_key`` implies
                ``count_cat`` when the aggregator is left at ``"count"``.
            column: The value/category column.
            dynamic: Re-shade on every viewport change; ``False`` bakes a static RGB.
            clim: Frozen ``(vmin, vmax)`` colour span (IN-4). ``None`` (default) re-autoranges per frame;
                a pair pins the shade's domain (passed to the shade operation as ``clims``).
            cnorm: Shade normalisation — ``"linear"`` / ``"log"`` / ``"cbrt"`` / ``"eq_hist"``. ``None`` leaves
                HoloViews' default, but **defaults to ``"linear"`` when ``clim`` is set**, because
                Datashader refuses a span under ``eq_hist`` (the X-4 trap).
            render: Datashade appearance options (DG-1/DG-12), a mapping with any of: ``spread`` (fixed-radius
                pixel grow — an ``int`` or ``{px, shape, how}``) and ``dynspread`` (zoom-adaptive grow —
                ``True`` or ``{max_px, threshold, shape, how}``) so a sparse layer stays visible; ``max_alpha``
                (the shade op's **maximum** alpha ``0``–``255`` — named so it does not collide with the
                tier-wide ``alpha`` element-opacity keyword, which still passes through ``**opts`` to
                ``element.opts``); ``min_alpha`` (the **minimum** alpha ``0``–``255``, raised so faint pixels
                read more strongly); and ``rescale_discrete_levels`` (rescale the alpha ramp for discrete
                levels, meaningful under ``cnorm="eq_hist"``). ``None`` (default) leaves every shade default.
            inspect: Overlay a hover layer (HoloViews' ``inspect_points``) so hovering the shaded RGB
                reads the **aggregate under the cursor** rather than the bare image pixel (D9). The drawn
                layer becomes an overlay of the RGB and the inspect points; it needs a live server to
                populate (like any dynamic datashaded layer), so a static ``dynamic=False`` render shows
                the empty hover layer. ``False`` (default) leaves the plain RGB. Pair it with a **numeric**
                aggregation (a ``column`` of numbers) — ``inspect_points`` samples the layer's columns, and
                Datashader cannot aggregate a non-numeric (string) column.
            name: The caller's own name for the layer, used as its id and its label; ``None``
                (default) generates one from the kind, and a name already on the map is suffixed
                ``-2``, ``-3``, … (#321).
            visible: Whether the layer is drawn. ``False`` builds it hidden **and** describes it
                hidden — before, the flag fell through ``**opts`` to HoloViews, which hid the
                element while the figure went on calling it visible (#327).
            **opts: ``width``/``height`` pin the canvas; everything else styles the result.

        Returns:
            The same map instance, so builder calls chain.
        """
        _require_holoviz()
        render_opts = _render_options(
            render,
            (
                "spread",
                "dynspread",
                "max_alpha",
                "min_alpha",
                "rescale_discrete_levels",
            ),
            "datashade",
        )
        _reject_invalid_span(clim, cnorm, color_key, "datashade")
        if color_key is not None and aggregator == "count":
            aggregator = "count_cat"
        if aggregator == "count_cat" and column is not None:
            # Cast before the source is recorded, so the frame the layer draws is the categorical one the
            # reduction needs — the drawer opens what was recorded, not what the caller passed.
            layer = self._ensure_categorical(layer, column)
        canvas: dict = {
            key: opts.pop(key) for key in ("width", "height") if key in opts
        }
        held: dict = {}
        described_opts = describe_opts(held, opts)
        return self.add_layer(
            None,
            name=name,
            visible=visible,
            kind="points",
            source=layer,
            held=held,
            symbology=Symbology(
                props={
                    "via": "datashade",
                    "aggregator": describe(held, "aggregator", aggregator),
                    "column": column,
                    "dynamic": dynamic,
                    "canvas": canvas,
                    "color_key": describe(held, "color_key", color_key),
                    "cmap": describe(held, "cmap", cmap, cmap_name(cmap)),
                    "clim": describe(held, "clim", _travelling_pair(clim)),
                    "cnorm": cnorm,
                    "inspect": inspect,
                    "max_alpha": render_opts.get("max_alpha"),
                    "min_alpha": render_opts.get("min_alpha"),
                    "rescale_discrete_levels": render_opts.get(
                        "rescale_discrete_levels"
                    ),
                    "common": {},
                    "opts": described_opts,
                    **_spread_props(
                        render_opts.get("spread"), render_opts.get("dynspread")
                    ),
                }
            ),
        )

    def trajectory(
        self,
        features: Any,
        *,
        track_column: str | None = None,
        by: str | None = None,
        dynspread: bool = True,
        cmap: str = "viridis",
        color_key: Any | None = None,
        dynamic: bool = True,
        clim: tuple[float, float] | None = None,
        cnorm: str | None = None,
        render: Mapping[str, Any] | None = None,
        name: str | None = None,
        visible: bool = True,
        **opts: Any,
    ) -> Self:
        """Datashade millions of ordered track points as line density (GPS/AIS, DI.2b).

        Point rows are connected into per-track paths (NaN-separated, the ``Canvas.line`` recipe)
        and aggregated server-side; with ``by`` the tracks blend per class via ``count_cat``.

        Args:
            features: A point (Feature)GeoDataFrame whose row order walks each track; reprojected
                through pyramids first.
            track_column: Column identifying the track each point belongs to; ``None`` treats the
                whole table as one track.
            by: Optional categorical column colouring tracks per class (``count_cat`` blend).
            dynspread: Grow isolated pixels so sparse tracks stay visible.
            clim: Frozen ``(vmin, vmax)`` colour span (IN-4). ``None`` (default) re-autoranges per frame;
                a pair pins the shade's domain (passed to the shade operation as ``clims``).
            cnorm: Shade normalisation — ``"linear"`` / ``"log"`` / ``"cbrt"`` / ``"eq_hist"``. ``None`` leaves
                HoloViews' default, but **defaults to ``"linear"`` when ``clim`` is set**, because
                Datashader refuses a span under ``eq_hist`` (the X-4 trap).
            render: Datashade appearance options (DG-6/DG-12), a mapping with any of: ``line_width`` (width in
                pixels of the aggregated track lines; ``> 0`` also antialiases them — Datashader antialiases
                whenever a width is set — ``0.0`` is the hairline aggregation-only line); ``antialias``
                (``True`` sets ``line_width`` to ``1.0`` when it is left at ``0.0``); ``max_alpha`` (the shade
                op's **maximum** alpha ``0``–``255``, named so it does not collide with the tier-wide ``alpha``
                element-opacity keyword); ``min_alpha`` (the **minimum** alpha, raised so faint tracks read
                more strongly); and ``rescale_discrete_levels`` (meaningful under ``eq_hist``). ``None``
                (default) leaves every default.
            cmap: Colormap for continuous shading (ignored when ``color_key`` is given).
            color_key: ``{category: colour}`` mapping used with ``by``, or a list of colours in category
                order — the two forms HoloViews takes.
            dynamic: Re-shade on every viewport change; ``False`` bakes a static RGB.
            name: The caller's own name for the layer, used as its id and its label; ``None``
                (default) generates one from the kind, and a name already on the map is suffixed
                ``-2``, ``-3``, … (#321).
            visible: Whether the layer is drawn. ``False`` builds it hidden **and** describes it
                hidden — before, the flag fell through ``**opts`` to HoloViews, which hid the
                element while the figure went on calling it visible (#327).
            **opts: ``width``/``height`` pin the canvas; everything else styles the result.

        Returns:
            The same map instance, so builder calls chain.
        """
        _require_holoviz()
        render_opts = _render_options(
            render,
            (
                "line_width",
                "antialias",
                "max_alpha",
                "min_alpha",
                "rescale_discrete_levels",
            ),
            "trajectory",
        )
        _reject_invalid_span(clim, cnorm, color_key, "trajectory")
        canvas: dict = {
            key: opts.pop(key) for key in ("width", "height") if key in opts
        }
        held: dict = {}
        described_opts = describe_opts(held, opts)
        return self.add_layer(
            None,
            name=name,
            visible=visible,
            kind="lines",
            source=features,
            held=held,
            symbology=Symbology(
                props={
                    "clim": describe(held, "clim", _travelling_pair(clim)),
                    "cnorm": cnorm,
                    "via": "trajectory",
                    "track_column": track_column,
                    "by": by,
                    "dynspread": dynspread,
                    "line_width": (render_opts.get("line_width") or 0.0)
                    or (1.0 if render_opts.get("antialias") else 0.0),
                    "max_alpha": render_opts.get("max_alpha"),
                    "min_alpha": render_opts.get("min_alpha"),
                    "rescale_discrete_levels": render_opts.get(
                        "rescale_discrete_levels"
                    ),
                    "cmap": describe(held, "cmap", cmap, cmap_name(cmap)),
                    "color_key": describe(held, "color_key", color_key),
                    "dynamic": dynamic,
                    "canvas": canvas,
                    "common": {},
                    "opts": described_opts,
                }
            ),
        )

    def _ensure_categorical(self, features: Any, column: str) -> Any:
        """Return ``features`` with ``column`` as a pandas category dtype (logged, never silent).

        Datashader's ``count_cat``/``by`` reductions require a categorical column; converting a
        plain object/int column is a cheap pandas cast, not a GIS operation.

        Args:
            features: The (Feature)GeoDataFrame (or HoloViews element, returned untouched).
            column: The category column name.

        Returns:
            The input with ``column`` cast to ``category`` when it was not already.
        """
        dtype = getattr(getattr(features, column, None), "dtype", None)
        if dtype is not None and str(dtype) != "category":
            logger.info(
                f"datashade: casting column {column!r} (dtype {dtype}) to 'category' for count_cat"
            )
            features = features.copy()
            features[column] = features[column].astype("category")
        return features


def _feature_count(features: Any) -> int:
    """Return how many features an input holds, whether it is opened or still a path.

    A builder on this tier may be handed a path rather than an opened collection — that became a first-class
    input when builders started recording a `DataRef` and left the opening to the drawer. `len()` answers a
    collection's row count and a **path's character count**, and the two are indistinguishable to it, so asking
    `len()` of the input compared the big-data threshold against a filename (#316).

    pyramids answers the path case without reading geometry (`FeatureCollection.feature_count`, added upstream in
    serapeum-org/pyramids#1200 and shipped in 0.65.0), which is what makes naming a file cheap again: the count no
    longer costs an open.

    Args:
        features: An opened collection, a `GeoDataFrame`, or a path to a vector file.

    Returns:
        The number of features.

    Raises:
        Exception: whatever pyramids raises for a path it cannot read — unchanged and not wrapped, since a
            builder handed an unreadable path has a problem this function cannot describe better.
    """
    if isinstance(features, (str, PurePath)):
        from pyramids.feature import FeatureCollection

        return int(FeatureCollection.feature_count(features))
    return len(features)


def _route_through_rasterize(kind: str, n_features: int, threshold: int) -> bool:
    """Decide (and log) whether a vector builder auto-routes through Datashader.

    The no-silent-caps rule: when the row count crosses the threshold the switch is logged, so a
    user always knows their glyph layer became a density image.

    Args:
        kind: The calling builder name (for the log line).
        n_features: Row count of the layer.
        threshold: The auto-routing threshold.

    Returns:
        ``True`` when the layer should be rasterized instead of drawn as glyphs.
    """
    if n_features <= threshold:
        return False
    logger.info(
        f"{kind}: {n_features:,} features exceed big_data_threshold={threshold:,} — "
        "auto-routing through Datashader (pass rasterize=False to force raw glyphs)"
    )
    return True
