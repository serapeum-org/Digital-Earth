"""ProjectionMixin — non-Mercator projections for :class:`~digitalearth.interactive.map.InteractiveMap`.

Owns ``projection`` and ``graticule`` (DI.9). Bokeh renders Web-Mercator only, so arbitrary map
projections (orthographic **globe**, Robinson, Mollweide, polar stereographic) go through HoloViews'
**matplotlib** backend: ``projection(name)`` records the target, and ``render()`` (base) switches the
backend and passes ``projection=`` through. GeoViews builds the cartopy CRS object *internally* from the
name/EPSG — this package never imports cartopy (DX.3), exactly the §Projection-note option-B path.

The trade is deliberate and documented: the matplotlib path is **static** (no live pan/zoom/tiles). Tile
basemaps auto-disable under a non-Mercator projection (a tile call raises via the Web-Mercator guard).
"""

import warnings
from collections.abc import Sequence
from math import isfinite
from typing import TYPE_CHECKING, Any, Self

from digitalearth.base.spec import Bounds, LayerSpec, Symbology, Viewport
from digitalearth.interactive.core.base import (
    _require_holoviz,
    describe_opts,
    held_props,
)

if TYPE_CHECKING:  # pragma: no cover - resolved by the type checker, never at runtime
    from digitalearth.interactive.core.base import InteractiveMapBase as _MixinBase
else:  # at runtime the mixin stays a plain class, so the composed MRO is unchanged
    _MixinBase = object

#: Graticule spacings (degrees) :meth:`ProjectionMixin.graticule` can honour. GeoViews draws the grid from
#: Natural Earth's pre-cut ``graticules_<n>`` line layers, which exist only at these steps and are always
#: **symmetric** (the same spacing in longitude and latitude) — so anything else is refused rather than
#: silently rounded to the nearest shipped layer.
_GRATICULE_STEPS = (1, 5, 10, 15, 20, 30)

#: The ``group`` stamped on the static projection basemap (:meth:`_static_tile_rgb`), so the dashboard basemap
#: switcher can tell this ``gv.RGB`` basemap apart from a data ``rgb()`` layer (also an ``RGB``) and drop only
#: the former when a new basemap is picked, the same way it drops a live ``WMTS``.
_BASEMAP_RGB_GROUP = "DigitalEarthBasemap"

#: The spacing :meth:`ProjectionMixin.graticule` draws when the caller names no step — the same default the
#: static tier's :data:`~digitalearth.static.builders.projection.DEFAULT_GRATICULE_STEP` takes. It is a named
#: constant rather than a literal in the signature so the two tiers' defaults cannot drift apart unnoticed
#: (a parity probe holds them equal), and so ``lon_step``/``lat_step`` can default to ``None`` — which is what
#: lets a step the caller wrote be told from one they did not, so ``spacing=`` can warn when it discards one
#: (#336).
DEFAULT_GRATICULE_STEP: float = 30.0


def _padded(box: Bounds, fraction: float) -> Bounds:
    """Return `box` grown by `fraction` of its own span, or `box` itself for no padding.

    Args:
        box: The rectangle to grow.
        fraction: How much to grow it by, as a proportion of its width and height.

    Returns:
        The padded rectangle.

    Raises:
        ValueError: from :meth:`~digitalearth.base.spec.bounds.Bounds.padded`, for a fraction below ``-0.5``.
    """
    return box if not fraction else box.padded(fraction)


def _element_extent(element: Any) -> tuple[float, float, float, float] | None:
    """Return the region one HoloViews element covers, as ``(xmin, ymin, xmax, ymax)``.

    Asked of the element rather than of the data behind it: ``range`` is HoloViews' own answer for every
    element type, so an image, a scatter, a path and a caller's own object are all measured the same way and
    each reports where it was actually placed.

    Args:
        element: The element a layer composed into.

    Returns:
        The rectangle it covers, or ``None`` when it has no finite range to give — an element built from no
        data ranges to ``(None, None)``, and a frame cannot be set from that.
    """
    if element is None:
        return None
    xmin, xmax = element.range(0)
    ymin, ymax = element.range(1)
    edges = (xmin, ymin, xmax, ymax)
    if any(edge is None for edge in edges):
        return None
    floats = tuple(float(edge) for edge in edges)
    if not all(isfinite(edge) for edge in floats):
        return None
    xmin_f, ymin_f, xmax_f, ymax_f = floats
    return xmin_f, ymin_f, xmax_f, ymax_f


#: The Web-Mercator world span in metres — XYZ tiles double resolution per zoom level, so the level whose
#: world-fraction matches the framed span is ``log2(world / span)``.
_WEB_MERCATOR_WORLD_M = 40_075_016.0

#: The latitude where Web Mercator is truncated to a square; XYZ tiles exist only within this band. A framed
#: extent is clamped to it before any EPSG:3857 work so a global or high-latitude map still gets a basemap over
#: its Mercator-valid band (blank beyond it), rather than a reprojection refusal.
_WEB_MERCATOR_MAX_LAT = 85.0511287798

#: The longitude edge of the Web-Mercator world. A framed extent is clamped to it alongside the latitude band:
#: data reaching a hair past the antimeridian (e.g. a global field whose western edge is -180.2 degrees) would
#: otherwise wrap when round-tripped through EPSG:3857, collapsing the measured span and over-zooming the mosaic.
_WEB_MERCATOR_MAX_LON = 180.0


def _tile_zoom_for(span_m: float) -> int:
    """Pick the XYZ zoom level whose tile resolution matches a framed span, clamped to the usual web range.

    Args:
        span_m: The framed horizontal span in Web-Mercator metres.

    Returns:
        A zoom level in ``0..19``; a degenerate (non-positive) span falls back to ``2``.
    """
    from math import log2

    if span_m <= 0:
        return 2
    return max(0, min(19, round(log2(_WEB_MERCATOR_WORLD_M / span_m))))


def draw_graticule(interactive_map: Any, _data: Any, layer: LayerSpec) -> Any:
    """Build the GeoViews graticule element for a described grid.

    A graticule draws from no data: GeoViews cuts it from Natural Earth's pre-made line layers, chosen by
    the step the caller asked for, which is why `_data` is unused.

    Args:
        interactive_map: The map being drawn, whose held values carry the caller's own keywords.
        _data: Unused — a graticule has no source.
        layer: The layer's description.

    Returns:
        A :class:`~digitalearth.interactive.render.renderer.DrawnLayer` holding the element.
    """
    from digitalearth.interactive.render.renderer import DrawnLayer

    gv, _ = _require_holoviz()
    props = held_props(interactive_map, layer)
    step = int(props["step"])
    # cartopy's NaturalEarthFeature, reached through the element GeoViews already built rather than through an
    # `import cartopy` (DX.3 — the tier never imports cartopy itself). A new one each time, under its own CRS: the
    # shared one takes the CRS of its file once it has been drawn, and no longer agrees with a copy.
    shared = gv.feature.grid.data
    lines = type(shared)(shared.category, f"graticules_{step}", shared.scale)
    element = gv.feature.grid.clone(lines, crs=lines.crs)
    opts = dict(props.get("opts") or {})
    if opts:
        element = element.opts(**opts)
    if interactive_map._projection is not None:
        # The lines close along the edge of the world, and matplotlib fills what is closed.
        element = element.opts(facecolor="none", backend="matplotlib")
    return DrawnLayer(element=element, style=opts)


class ProjectionMixin(_MixinBase):
    """Projection builders (DI.9): arbitrary display projections via the matplotlib backend.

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

    #: The region the last :meth:`set_bounds` call asked for, in the display CRS, or ``None`` while nothing
    #: has framed the map. Declared on the class rather than set in a constructor, because this mixin is
    #: composed into :class:`~digitalearth.interactive.map.InteractiveMap` and owns no ``__init__`` — the
    #: class attribute is the default every instance reads until :meth:`set_bounds` writes one of its own.
    _frame_bounds: Bounds | None = None

    @property
    def viewport(self) -> Viewport:
        """Where the map is looking, as a value — including the region it has been framed on.

        Returns:
            The view :class:`~digitalearth.interactive.core.base.InteractiveMapBase` builds from the display CRS,
            carrying the region :meth:`set_bounds` asked for when there has been one. It still carries no
            centre or zoom: this tier is framed by an extent, not by a camera position.
        """
        view = super().viewport
        framed = self._frame_bounds
        return view if framed is None else view.framed(framed)

    def set_bounds(
        self,
        bounds: Bounds | Sequence[float] | None = None,
        *,
        padding: float = 0.0,
    ) -> Self:
        """Frame the map on a region, or on everything it draws.

        Bokeh pans and zooms, so before this the view was whatever HoloViews autoranged to and there was no
        call a caller could make to open the map on a region — the tier had no framing method under any
        spelling. It still pans: this sets the *initial* view rather than locking it.

        Args:
            bounds: A :class:`~digitalearth.base.spec.bounds.Bounds` in **any** CRS — it is reprojected to
                the display CRS, which is the point of passing one — or a bare
                ``(west, south, east, north)`` sequence taken to be in the display CRS. That is the bbox
                order :meth:`~digitalearth.base.spec.bounds.Bounds.as_bbox` and pyramids use, and it is the
                order **every** tier's ``set_bounds`` reads: the static tier kept matplotlib's
                ``[xmin, xmax, ymin, ymax]`` for one branch, so the same sequence framed two different
                rectangles across the 2-D tiers, and that ordering is gone rather than aliased.

                ``None`` (the default) **fits the map to its data**: the union of what the panel's data
                layers cover, read from the elements themselves. Only the ``data`` band counts — a tile
                basemap, a graticule and a coastline are drawn around the subject rather than being it, and
                GeoViews reports a ``Feature``'s range in degrees whatever the display CRS is, so unioning
                one in would be wrong in units as well as in extent.
            padding: Breathing room around the frame, as a fraction of its own span — ``0.05`` leaves a 5%
                margin. Note the **units are this tier's**: a HoloViews figure is framed by data-coordinate
                limits, so a proportion of the span is the only padding that means anything, where the web
                tier's ``padding`` is a number of screen pixels.

        Returns:
            The same map instance, so builder calls chain — which is what the Core declares and what the web
            and 3-D tiers already answer.

        Raises:
            ValueError: for a sequence that is not four values; when ``bounds`` is ``None`` and the map
                draws nothing with an extent, because silently doing nothing is indistinguishable from the
                call being dropped; or, from `Bounds`, for a non-finite edge or a ``padding`` below
                ``-0.5``, which would turn the frame inside out.

        Examples:
            - Open the map on a region rather than on whatever the data autoranges to:
                ```python
                >>> from digitalearth.interactive import InteractiveMap       # doctest: +SKIP
                >>> m = InteractiveMap(crs=4326).set_bounds((3.0, 50.0, 7.0, 54.0))  # doctest: +SKIP
                >>> m.viewport.bounds.as_bbox()                              # doctest: +SKIP
                [3.0, 50.0, 7.0, 54.0]

                ```
        """
        self._frame_bounds = self._frame_asked(bounds, padding)
        return self

    def _frame_asked(
        self,
        bounds: Bounds | Sequence[float] | None,
        padding: float,
    ) -> Bounds:
        """Resolve what a caller asked for into one rectangle in the display CRS, padded.

        Split from :meth:`set_bounds` because the two halves answer different questions: this one is *which
        rectangle*, its caller is *what to do with it*. Each of the three spellings pads exactly once, inside
        its own branch, so no route can pad twice and none can skip it.

        Args:
            bounds: What the caller passed — a `Bounds`, a ``(west, south, east, north)`` sequence, or
                ``None`` to fit the data.
            padding: The fraction to grow the rectangle by.

        Returns:
            The region to frame on, in the display CRS.

        Raises:
            ValueError: as described on :meth:`set_bounds`.
        """
        if bounds is None:
            return self._fitted_box(padding)
        if isinstance(bounds, Bounds):
            # to_crs is a no-op when the CRSs already match. Without it a rectangle that carries its CRS
            # would be trusted to be in the display one, which is the mistake Bounds exists to stop.
            return _padded(bounds.to_crs(self.crs), padding)
        values = [float(value) for value in bounds]
        if len(values) != 4:
            raise ValueError(
                f"set_bounds(bounds=...) takes (west, south, east, north); got {len(values)} values"
            )
        west, south, east, north = values
        return _padded(Bounds(west, south, east, north, self.crs), padding)

    def _fitted_box(self, padding: float) -> Bounds:
        """Return the region the panel's own data layers cover, padded.

        Args:
            padding: The fraction to grow the union by.

        Returns:
            The union, in the display CRS. The panel does the merging
            (:meth:`~digitalearth.base.spec.figure.PanelSpec.bounds_of`): which layers count is its layer
            list and which CRS they meet in is its view, and neither is this tier's to decide.

        Raises:
            ValueError: when no data layer had an extent to give.
        """
        panel = self.figure_spec.panels[0]
        box = panel.bounds_of(self._data_extents(), padding=padding)
        if box is None:
            raise ValueError(
                "set_bounds() has nothing to frame on: this map draws no data layer with an extent — a "
                "basemap, graticule or coastline is drawn around the subject rather than being it, and a "
                "hidden layer is not drawn at all. Add the data first, or pass (west, south, east, north)."
            )
        return box

    def _data_extents(self) -> dict:
        """Return what each of the panel's data layers covers, by layer id, in the display CRS.

        Read from the **elements**, not from the sources: a layer is placed where the reprojection left it,
        and that is the region the frame has to hold. An element HoloViews cannot range — one with no data
        in it — simply has no entry, which
        :meth:`~digitalearth.base.spec.figure.PanelSpec.bounds_of` reads as "no extent to give".

        Returns:
            ``{layer_id: Bounds}`` for the visible layers of the ``data`` band.
        """
        measured = {}
        for layer in self._layer_tree.layers:
            if self._renderer.band_for(layer) != "data":
                continue
            if not self._layer_tree.is_visible(layer.id):
                continue
            drawn = self._renderer.drawn.get(layer.id)
            covered = None if drawn is None else _element_extent(drawn.element)
            if covered is not None:
                measured[layer.id] = Bounds(*covered, self.crs)
        return measured

    def _projected(self, obj: Any) -> Any:
        """Return `obj` drawn in the view this map was asked for — its projection, and its frame.

        The one hook both render paths share (``render`` and the dashboard's widget builders each call it),
        which is why the frame goes on here rather than in ``render``: a framed map has to stay framed when
        it is composed into a dashboard.

        Args:
            obj: The composed figure.

        Returns:
            `obj` carrying the projection, from the base implementation, plus the ``xlim``/``ylim`` of the
            region :meth:`set_bounds` asked for — set on **both** backends by name, so the frame holds on
            the live Bokeh map and on the matplotlib image a :meth:`save` writes, and under a projection the
            frame's corners are the projection's coordinates on the matplotlib side. Unframed, it is whatever
            the base returned — this tier's default is the view the engine autoranges to, and an unasked-for
            limit would take that away.
        """
        projected = super()._projected(obj)
        framed = self._frame_bounds
        if framed is None:
            return projected
        xmin, xmax, ymin, ymax = framed.as_mpl()
        gv, hv = _require_holoviz()
        # The live map is Bokeh's and reads the frame in the map's own CRS. Named so it lands on that
        # backend's store rather than on whichever one happens to be current when ``render`` runs.
        hv.renderer("bokeh")
        projected = projected.opts(
            xlim=(xmin, xmax), ylim=(ymin, ymax), backend="bokeh"
        )
        if self._projection is None:
            xlim, ylim = (xmin, xmax), (ymin, ymax)
        else:
            # A projected matplotlib axis is drawn in the projection's coordinates, not the map's, so the
            # frame's corners are turned into them first (``project_extents`` returns west, south, east, north).
            crs = gv.util.process_crs(self.crs)
            west, south, east, north = gv.util.project_extents(
                (xmin, ymin, xmax, ymax), crs, self._projection
            )
            # ``project_extents`` (cartopy/pyproj, C) clears coverage's trace, so the assignment below is not
            # recorded though it runs -- the Robinson-frame save test proves it. ``no cover``, not a real gap.
            xlim, ylim = (west, east), (south, north)  # pragma: no cover
        # A saved image is matplotlib's, so the frame has to reach that backend too; without naming it the
        # option fell on whatever backend was current and the image was cut to its layers instead (#942).
        hv.renderer("matplotlib")
        return projected.opts(xlim=xlim, ylim=ylim, backend="matplotlib")

    def projection(self, name: Any, **opts: Any) -> Self:
        """Set the display projection, rendering through the matplotlib backend.

        Args:
            name: A cartopy-projection name GeoViews resolves internally (e.g. `"Orthographic"`,
                `"Robinson"`, `"Mollweide"`), an EPSG code, or a pre-built cartopy CRS. Pass
                `None` to return to the default Bokeh Web-Mercator path.
            **opts: Reserved for future projection options (currently unused).

        A notebook shows the map as a picture, as large as its `width` and `height`, when the map itself is the last
        line of a cell. What `render()` returns is drawn by whatever the session draws with, which knows no projection.

        A layer added before this call is drawn again where the projection puts it, so the order does not matter.
        A tile basemap composes with a projection: under a non-Mercator projection the tiles are fetched once
        as a static reprojectable `gv.RGB` (see :meth:`_static_tile_rgb`) and cartopy reprojects them with the
        rest of the matplotlib figure, rather than the live Bokeh WMTS path which is Web-Mercator only.

        Returns:
            The same map instance, so builder calls chain.

        Raises:
            ImportError: when the `interactive` extra is not installed.
        """
        # Called for its actionable ImportError; the cartopy projection itself is resolved through the
        # modules GeoViews already imported (`_resolve_projection`).
        _require_holoviz()
        asked = None if name is None else self._resolve_projection(name)
        if (asked is None) != (self._projection is None) or asked != self._projection:
            self._projection = asked
            self._place_again()
        return self

    def _place_again(self) -> None:
        """Draw the rasters and densities already on the map for the projection it has now.

        The basemap is left to :meth:`render`, which knows the region to fetch.
        """
        from digitalearth.interactive.render.renderer import PLACED_RECIPES

        figure = self.figure_spec
        for index, layer in enumerate(self._layer_tree):
            if layer.symbology.props.get("via") not in PLACED_RECIPES:
                continue
            drawn = self._renderer.draw_layer(figure, layer.id)
            if drawn is not None:
                self.layers[index] = drawn.element
        # A dashboard keeps the figures it has composed; they are of the projection before.
        self._figure_generation += 1

    def _static_tile_rgb(self, tile_source: Any) -> Any:
        """Fetch a static, reprojectable ``gv.RGB`` basemap for the framed extent (projection path).

        Bokeh's live WMTS cannot reproject, so under :meth:`projection` the basemap is fetched once as an
        ``RGB`` via ``geoviews.util.get_tile_rgb`` and cartopy reprojects it with the rest of the figure. The
        frame bounds are handed over in lon/lat with ``bbox_crs=None`` (``get_tile_rgb`` reads that as
        ``PlateCarree``), which keeps cartopy out of this module; the zoom is chosen from the Web-Mercator
        metre span.

        Args:
            tile_source: The ``gv.WMTS``/``gv.Tiles`` element :meth:`_build_tiles` resolved.

        Returns:
            A ``gv.RGB`` holding the tile mosaic for the framed extent.

        Raises:
            ValueError: when the map has nothing to frame on (via :meth:`_fitted_box`).
        """
        import geoviews as gv

        box = self._frame_bounds or self._fitted_box(0.0)
        # Take the framed extent in lon/lat, then clamp it to the Web-Mercator world before any 3857 work. Tiles
        # exist only within `_WEB_MERCATOR_MAX_LAT`, and an extent reaching past it — a global field, or one padded
        # beyond the pole — cannot be reprojected through EPSG:3857 at all. Clamping draws the basemap over the
        # Mercator-valid band (blank beyond it), the way the static tier does, rather than refusing the basemap
        # outright (#944). Longitude is clamped to `_WEB_MERCATOR_MAX_LON` for the same reason: a western edge a
        # hair past -180 degrees wraps when round-tripped through EPSG:3857 below, collapsing the measured span to
        # a few hundred kilometres and over-zooming the mosaic into a multi-gigabyte fetch that cannot be warped.
        gxmin, gxmax, gymin, gymax = box.to_crs(4326).as_mpl()
        gymin = max(gymin, -_WEB_MERCATOR_MAX_LAT)
        gymax = min(gymax, _WEB_MERCATOR_MAX_LAT)
        gxmin = max(gxmin, -_WEB_MERCATOR_MAX_LON)
        gxmax = min(gxmax, _WEB_MERCATOR_MAX_LON)
        # The zoom comes from the Web-Mercator metre span of the clamped extent. Routing it through a 4326 box
        # is a no-op for a 3857 map (the span round-trips to the same metres) and is what lets a non-Mercator
        # display CRS (#944) be handed to `_tile_zoom_for` as metres rather than degrees.
        mxmin, mxmax, _mymin, _mymax = (
            Bounds(gxmin, gymin, gxmax, gymax, 4326).to_crs(3857).as_mpl()
        )
        zoom = _tile_zoom_for(mxmax - mxmin)
        bbox = (
            gxmin,
            gymin,
            gxmax,
            gymax,
        )  # get_tile_rgb wants (left, bottom, right, top)
        address = tile_source.data
        if not isinstance(address, str):
            # A provider from the wider catalogue is an object; the fetcher fills in text.
            address = address.build_url()
        return gv.util.get_tile_rgb(address, bbox, zoom, bbox_crs=None).relabel(
            group=_BASEMAP_RGB_GROUP
        )

    def _display_tile_rgb(self, tile_source: Any) -> Any:
        """Fetch a basemap and warp it into a non-Mercator display CRS as a ``gv.RGB`` (#944).

        Bokeh renders live WMTS tiles in EPSG:3857 only, so a map drawn in any other display CRS cannot show
        them live. Rather than refuse, the tiles for the framed extent are fetched once as an RGB mosaic (the
        same `geoviews.util.get_tile_rgb` fetch :meth:`_static_tile_rgb` performs, which returns the mosaic in
        EPSG:3857) and warped into the display CRS through pyramids
        (:func:`~digitalearth.base.crs.warp_tile_image_to_crs`) — the same answer the 3-D tier gives its draped
        tiles (#610). The result is a *static* image: it is placed at the reprojected extent so it lands on the
        data, but it does not re-tile as the viewer pans, exactly as the `projection()` basemap does not.

        Args:
            tile_source: The ``gv.WMTS``/``gv.Tiles`` element :meth:`_build_tiles` resolved.

        Returns:
            A ``gv.RGB`` holding the reprojected tile mosaic, tagged with the map's display CRS so GeoViews
            draws it at the same coordinates as the data rather than reprojecting it again.

        Raises:
            ValueError: when the map has nothing to frame on (via :meth:`_fitted_box`).
        """
        import geoviews as gv
        import numpy as np

        from digitalearth.base.crs import warp_tile_image_to_crs

        mosaic = self._static_tile_rgb(
            tile_source
        )  # a gv.RGB in EPSG:3857 for the framed extent
        xs = mosaic.dimension_values(0, expanded=False)
        ys = mosaic.dimension_values(1, expanded=False)
        image = np.dstack(
            [mosaic.dimension_values(d, flat=False) for d in mosaic.vdims]
        )
        rows, cols = image.shape[:2]
        xmin, xmax = float(xs.min()), float(xs.max())
        ymin, ymax = float(ys.min()), float(ys.max())
        # `dimension_values` give cell centres; grow the extent by half a cell to its edges. HoloViews grids
        # run south-to-north, so flip the rows to put the north edge first — the orientation the warp's
        # negative-y geo-transform expects.
        half_x = (xmax - xmin) / (cols - 1) / 2 if cols > 1 else 0.0
        half_y = (ymax - ymin) / (rows - 1) / 2 if rows > 1 else 0.0
        extent_3857 = (xmin - half_x, ymin - half_y, xmax + half_x, ymax + half_y)
        north_up = image[::-1] if ys[0] < ys[-1] else image
        warped, (west, south, east, north) = warp_tile_image_to_crs(
            north_up, extent_3857, self.crs
        )
        return gv.RGB(
            warped,
            bounds=(west, south, east, north),
            vdims=["R", "G", "B", "A"],
            crs=gv.util.process_crs(self.crs),
        ).relabel(group=_BASEMAP_RGB_GROUP)

    @staticmethod
    def _resolve_projection(name: Any) -> Any:
        """Resolve a projection ``name``/EPSG to a cartopy projection (no cartopy import here, DX.3).

        A pre-built cartopy CRS (or any non-str/int) passes straight through — the recommended path is
        to pass ``cartopy.crs.Robinson()`` directly. A **name** (``"Robinson"``/``"Orthographic"``) is
        resolved by ``getattr`` on the cartopy ``crs`` module that **GeoViews already imported**
        (reached via ``geoviews.util``/``hvplot.util`` — *not* an ``import cartopy`` in our code, so the
        DX.3 guard stays green). An **EPSG int** goes through ``hvplot.util.proj_to_cartopy``.

        Args:
            name: A projection name, an EPSG code, or a pre-built cartopy CRS.

        Returns:
            A cartopy projection object.

        Raises:
            ValueError: when a name cannot be resolved to a cartopy projection.
        """
        if not isinstance(name, (str, int)):
            return name
        if isinstance(name, int):
            import geoviews as gv

            return gv.util.process_crs(name)  # process_crs accepts EPSG codes
        import geoviews.util as _gvutil
        import hvplot.util as _hvutil

        ccrs = getattr(_gvutil, "ccrs", None) or getattr(_hvutil, "ccrs", None)
        factory = getattr(ccrs, name, None) if ccrs is not None else None
        if factory is None:
            raise ValueError(
                f"unknown projection {name!r}; pass a cartopy.crs name (e.g. 'Robinson', "
                "'Orthographic', 'Mollweide') or a pre-built cartopy projection object"
            )
        return factory()

    def graticule(
        self,
        lon_step: float | None = None,
        lat_step: float | None = None,
        *,
        spacing: float | None = None,
        name: str | None = None,
        visible: bool = True,
        **opts: Any,
    ) -> Self:
        """Add a longitude/latitude graticule at the requested spacing (parity with ``Map.graticule``).

        The spacing arguments mirror the static ``Map.graticule(lon_step, lat_step)`` so the same call
        means the same thing on both tiers. GeoViews draws the grid from Natural Earth's pre-cut
        ``graticules_<n>`` line layers rather than generating meridians on the fly, so only the shipped,
        **symmetric** steps can be honoured: ``1``, ``5``, ``10``, ``15``, ``20`` and ``30`` degrees, with
        ``lon_step == lat_step``. Any other request raises instead of being quietly ignored.

        Args:
            lon_step: Meridian spacing in degrees; one of :data:`_GRATICULE_STEPS`. ``None`` (default)
                means :data:`DEFAULT_GRATICULE_STEP` — a named constant, not a literal, so a step the
                caller wrote can be told from one they did not (#336).
            lat_step: Parallel spacing in degrees; must equal ``lon_step``. ``None`` (default) means
                :data:`DEFAULT_GRATICULE_STEP`, the same way round.
            spacing: One step for both, for a caller who wants a square grid; it overrides the two
                above, and **warns** when it does, because a call that names all three has had two of its
                own arguments thrown away (#336). The same **keyword** the static and web tiers take, so
                one call draws one grid on every tier that draws a graticule at all (#324) — but its
                **value** domain is this engine's, not theirs: only the shipped steps listed above are
                honoured, so ``spacing=7.5`` raises here while it draws on both of them (review R-L10).
            name: The caller's own name for the layer, used as its id and its label; ``None``
                (default) generates one from the kind, and a name already on the map is suffixed
                ``-2``, ``-3``, … (#321).
            visible: Whether the layer is drawn. ``False`` builds it hidden **and** describes it
                hidden — before, the flag fell through ``**opts`` to HoloViews, which hid the
                element while the figure went on calling it visible (#327).
            **opts: Extra HoloViews style options applied to the grid feature.

        Returns:
            The same map instance, so builder calls chain.

        Warns:
            UserWarning: when ``spacing`` is given beside ``lon_step`` or ``lat_step``, which discards the
                step — the same report the static tier makes, so the two tiers answer the over-specified
                call the same way (#336).

        Raises:
            ValueError: when ``lon_step`` and ``lat_step`` differ, or when the step is not one of the
                Natural-Earth graticule spacings GeoViews can draw.

        Examples:
            - A 10-degree graticule instead of the 30-degree default:
                ```python
                >>> from digitalearth.interactive import InteractiveMap         # doctest: +SKIP
                >>> m = InteractiveMap().graticule(lon_step=10, lat_step=10)    # doctest: +SKIP
                >>> m.layers[-1].data.name                                      # doctest: +SKIP
                'graticules_10'

                ```
        """
        _require_holoviz()
        # Validated here, because the message names the caller's own arguments. The grid itself is built by
        # `draw_graticule` from exactly what this records, so the figure describes the graticule rather
        # than holding one somebody else built.
        if spacing is not None:
            # `spacing` names both steps by definition, so it overrides `lon_step`/`lat_step` — but a call
            # that named them too has had two of its own arguments thrown away, which used to happen in
            # silence (the static tier's R2-L3 defect, on this tier; #336). Warn naming them, matching the
            # static tier's wording, then let `spacing` win.
            if lon_step is not None or lat_step is not None:
                warnings.warn(
                    f"graticule() was given spacing={spacing!r} together with "
                    f"lon_step={lon_step!r}/lat_step={lat_step!r}; spacing sets both, so those two are "
                    "discarded. Pass one or the other.",
                    UserWarning,
                    stacklevel=2,
                )
            lon_step = lat_step = spacing
        else:
            # A step the caller did not name falls back to the shared default — a named constant, not a
            # literal, so the two tiers cannot drift (#336).
            if lon_step is None:
                lon_step = DEFAULT_GRATICULE_STEP
            if lat_step is None:
                lat_step = DEFAULT_GRATICULE_STEP
        step = self._graticule_step(lon_step, lat_step)
        held: dict = {}
        described_opts = describe_opts(held, opts)
        return self.add_layer(
            None,
            name=name,
            visible=visible,
            kind="graticule",
            held=held,
            symbology=Symbology(
                props={
                    "via": "graticule",
                    "step": int(step),
                    "opts": described_opts,
                }
            ),
        )

    @staticmethod
    def _graticule_step(lon_step: float, lat_step: float) -> int:
        """Validate the requested graticule spacing and return it as a Natural-Earth step.

        Args:
            lon_step: Meridian spacing in degrees.
            lat_step: Parallel spacing in degrees.

        Returns:
            int: the spacing naming the ``graticules_<n>`` Natural-Earth layer to draw.

        Raises:
            ValueError: when the two steps differ, or the step is not a shipped Natural-Earth spacing.
        """
        shipped = {float(known) for known in _GRATICULE_STEPS}
        for name, value in (("lon_step", lon_step), ("lat_step", lat_step)):
            if float(value) not in shipped:
                known = ", ".join(str(entry) for entry in _GRATICULE_STEPS)
                raise ValueError(
                    f"graticule() cannot honour {name}={value!r} — GeoViews draws Natural Earth's "
                    f"pre-cut graticule layers, which exist only at: {known} degrees"
                )
        if float(lon_step) != float(lat_step):
            raise ValueError(
                f"graticule() cannot honour lon_step={lon_step!r} with lat_step={lat_step!r} — GeoViews "
                "draws Natural Earth's pre-cut graticule layers, which are symmetric; pass the same "
                "spacing for both, or use the static tier for an asymmetric grid"
            )
        return int(float(lon_step))
