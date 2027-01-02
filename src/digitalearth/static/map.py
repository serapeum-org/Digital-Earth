"""Map — a Scene with a display CRS, pyramids reprojection, and basemap/coastline decoration (no Cartopy).

``Map`` reprojects each input to a chosen display CRS via **pyramids** (``Dataset.spatial.to_crs``), renders on a plain
matplotlib axes in that projected space, and decorates it with an XYZ-tile basemap (``cleopatra.basemap.tiles``) and
Natural-Earth vector features (``cleopatra.basemap.reference``). There is deliberately **no Cartopy**: the
projection is applied to the *data* upstream, not to the axes.

This module is a **thin composition and nothing else**: it lists the six capability mixins `Map` is built
from and adds the two figure-replay entry points, `draw_figure` and `from_figure`. No render method is
defined here — `field`, `contours`, `pcolormesh` and `block` are all `RasterMixin`
(`digitalearth.static.builders.raster`), the vector builders are `VectorMixin`, and so on. A new capability
joins the mixin it belongs to, or arrives as a seventh mixin composed in below; it does not land in this
file.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any, Self

from loguru import logger

from digitalearth.base.areafills import filled_polygons, measure_ramps
from digitalearth.static.builders.animation import AnimationMixin
from digitalearth.static.builders.base import GeoLayerBase
from digitalearth.static.builders.decoration import (
    DecorationMixin,
    draws_furniture,
)
from digitalearth.static.builders.inset import InsetMixin
from digitalearth.static.builders.projection import ProjectionMixin
from digitalearth.static.builders.raster import RasterMixin
from digitalearth.static.builders.vector import VectorMixin

if TYPE_CHECKING:
    from digitalearth.base.spec import FigureSpec, Furniture

__all__ = ["Map"]


class Map(
    RasterMixin,
    VectorMixin,
    DecorationMixin,
    InsetMixin,
    ProjectionMixin,
    AnimationMixin,
    GeoLayerBase,
):
    """A geospatial :class:`~digitalearth.static.core.scene.Scene` that reprojects to a display CRS.

    The tier's workhorse, and a **composition rather than a class with methods of its own**: every
    capability lives in one of the six mixins under `digitalearth.static.builders` — `RasterMixin` (fields,
    composites, spaghetti), `VectorMixin` (points, polygons, unstructured, flow, u/v fields),
    `DecorationMixin` (text, annotate, basemap, Natural-Earth layers), `InsetMixin` (`inset`,
    `mark_extent`), `ProjectionMixin` (extent, domain, globe frame, save/show) and `AnimationMixin`
    (`animate`, `rotate`) — and `map.py` only lists them. `tests/static/test_map_composition.py` pins that
    MRO, so a seventh mixin fails it until the list is updated.

    **Every data builder returns `Self`, so calls chain** (`m.field(ds).coastlines().colorbar()`), and the
    matplotlib artist a layer drew is reached by name through :meth:`~digitalearth.static.core.scene.Scene.artist`
    — never through the renderer's private record.

    Args:
        crs: Display CRS as an EPSG int / string / CRS (anything ``Dataset.spatial.to_crs`` accepts). Default 3857.
        domain: A registered region name (`"europe"`, `"africa"`, …) or an explicit
            `(west, south, east, north)` bbox in EPSG:4326. **Stored, not applied**: constructing with one
            does not frame the axes, and it is not validated either — it becomes the fallback a bare
            :meth:`~digitalearth.static.builders.projection.ProjectionMixin.set_domain` call resolves, and the
            `domain` the panel's `Viewport` carries. `None` (the default) leaves the view to fit the data.
        ax: Existing axes to draw on (a new figure/axes is created when ``None``). One axes holds one map;
            two maps sharing one is unsupported (see :class:`~digitalearth.static.core.scene.Scene`).
        fig: Figure owning ``ax``. Taken from `ax` (its root figure) when only `ax` is given.
        figsize: New-figure size in inches when one is created; `(8, 8)` by default.
        globe: Draw the projection boundary/graticule and clip layers to it (an orthographic globe).
        strict: When ``True`` a layer whose data cannot be placed in the display CRS raises
            :class:`~digitalearth.base.crs.OffLimbError` instead of being skipped with a warning.

    Attributes:
        crs: The display CRS every layer is reprojected to, exactly as it was passed.
        domain: The configured domain (or ``None``). Never rewritten by a framing call.
        strict: Whether a layer that would draw nothing raises instead of being skipped.

    Examples:
        - Create a map in Web Mercator and read its display CRS; it describes nothing yet:
            ```python
            >>> import matplotlib
            >>> matplotlib.use("Agg")
            >>> from digitalearth.static import Map
            >>> m = Map(crs=3857)
            >>> m.crs
            3857
            >>> m.layers
            []
            >>> m.close()

            ```
        - Render a reprojected raster and chain decoration onto it — each builder hands the map back, so
            the layer ids accumulate in draw order:
            ```python
            >>> import matplotlib
            >>> matplotlib.use("Agg")
            >>> from pyramids.dataset import Dataset
            >>> from digitalearth.static import Map
            >>> ds = Dataset.read_file("examples/data/acc4000.tif")
            >>> m = Map(crs=ds.epsg)          # same CRS -> no reprojection
            >>> m.field(ds).coastlines(name="coast") is m
            True
            >>> m.layer_ids
            ['raster-1', 'coast']
            >>> m.close()

            ```
        - A domain is remembered rather than applied: the axes is framed only once `set_domain()` asks for
            it, and the attribute survives the framing:
            ```python
            >>> import matplotlib
            >>> matplotlib.use("Agg")
            >>> from digitalearth.static import Map
            >>> m = Map(crs=4326, domain="europe")
            >>> [float(v) for v in m.ax.get_xlim()]
            [0.0, 1.0]
            >>> _ = m.set_domain()
            >>> [float(v) for v in m.ax.get_xlim()], m.domain
            ([-25.0, 45.0], 'europe')
            >>> m.close()

            ```
    """

    def draw_figure(self, figure: FigureSpec) -> Self:
        """Draw a figure into this map, bringing it from whatever it showed before.

        The 2-D counterpart of the 3-D tier's `draw_figure`, with one difference in the plumbing: this
        tier's :meth:`~digitalearth.static.core.scene.Scene._change` derives a candidate's sources from
        `self._sources` (filtered to the tree), not from the incoming figure, so the figure's own sources
        are installed here first — otherwise :meth:`~digitalearth.static.render.renderer.Renderer.apply` would have
        nothing to open. The 3-D tier replays its incoming figure's sources directly and needs no such step.

        **A map that already shows layers is brought from them to the figure's.** The figure the map shows
        is read before the incoming sources are installed: it is what the renderer reconciles from, and
        what it draws again if the incoming figure is refused, so it has to name the data the layers on the
        axes were drawn from. A layer only the map holds is taken off, a layer only the figure holds is
        drawn, and a layer both hold under one id is drawn again when the data behind that id differs. A
        figure that is refused leaves the map as it was — its layers, its sources, what it holds beside
        them, its furniture, its title, its view and its picture — so the map still describes itself and can
        be drawn into again. A figure framed on a region this map's CRS cannot show is refused before anything
        is replaced.

        **The furniture is replaced with the layers.** The map's own scale bar and north arrow come off the
        axes and the figure's go on, or nothing when it carries none. They go on after the map is framed as the
        figure is, so a scale bar covers the length it names. A bar the axes has no room for refuses the whole
        figure.

        **The view follows the data.** A figure framed on a region frames this map on it, and without one a map
        framed with :meth:`~digitalearth.static.builders.projection.ProjectionMixin.set_bounds` keeps its own
        frame. Neither given, the map is fitted to the figure's data once a layer it showed has gone, as a map
        built from the figure is, and a layer added later widens the view again. Limits set on the axes itself
        are not a frame the map knows about, so they go with the old data.

        **A layer is drawn as the figure describes it, whatever the map held under that id.** A map keeps
        what a figure cannot carry beside each layer it built: a `Normalize`, a colormap object, a path
        effect, an artist of the caller's own. Redrawing the map's own figure, or that figure with a layer
        restyled, goes on using them. A layer over other data, a label with other words, or a layer that
        was coloured on another scale came from somewhere else, and nothing the map held is laid over it.
        A layer the figure leaves out takes what was held for it along, so a later figure that uses the id
        again is drawn from its own description. One case cannot be told apart: another map's layer over
        the same file, of the same kind and on the same colour scale, is read as this map's own. The rule
        is :meth:`~digitalearth.static.core.scene.Scene._let_go_of_replaced`.

        **What may be drawn on top afterwards follows from the layers the figure brought.** A bare numpy
        array is placed at its own indices and cannot share an axes with a georeferenced layer, so a map
        drawn over with a georeferenced figure takes georeferenced layers again, and one that was handed an
        array refuses them as the map that drew the array does.

        **The two titles land in their own slots, and the round trip is idempotent.** This tier describes a
        heading in two places — the panel's title, which `set_title` paints on the axes, and the figure's
        heading, which is its `suptitle` — so each is restored to the one it was described from. Measured on
        a figure carrying both: described `('rainfall, 2020', 'January')` as
        `(figure.title, figure.panels[0].title)`, restored to the same pair as
        `(fig.get_suptitle(), ax.get_title())`, and redescribed unchanged; `to_dict()` of the figure before
        and after is equal, and equal again on a third pass.

        **The heading is figure-wide, so it is restored only onto a figure this map owns.** A `grid` panel
        is built on an axes :func:`~digitalearth.static.panels.figure.grid` laid out, and every panel of that grid
        shares one figure — so writing the described heading through `Figure.suptitle` from one panel
        reaches the whole figure and its siblings, which then describe the incoming heading as their own.
        Measured on a two-panel grid headed `'grid heading'`, drawing a description headed `'INCOMING'`
        into `maps[1]`: before the guard `fig.get_suptitle()` became `'INCOMING'` and `maps[0]` described
        `'INCOMING'`; now both still read `'grid heading'` and the declined heading is named in a
        `UserWarning`. A map that made its own figure — `Map(crs=4326)`, and so every
        :meth:`from_figure` round trip — restores it as before. The panel's title is not guarded, because
        `set_title` paints the axes and that is panel-local.

        **A title is written only when the incoming figure carries one**, so drawing an untitled figure does
        not blank a heading the map already had. "Carries one" is decided by
        :meth:`~digitalearth.static.core.scene.Scene._recorded_title`, the same normaliser `set_title` and
        `grid(suptitle=)` use: a `FigureSpec` refuses `""` but accepts `"   "`, and a whitespace heading is
        the request "no heading" rather than a heading made of spaces. It used to be painted and then
        described as none, so a figure written down and read back drew a different picture (R2-L5). The
        layers are reconciled, not merely added — that part really does bring the map from whatever it
        showed before.

        One asymmetry is worth knowing, because the two titles live in different places. The figure's
        heading is on the figure and always survives. The panel's title is painted on the **axes**, and a
        cleopatra glyph clears the axes on a scene's *first* render — so on a map that has not drawn a glyph
        yet, an axes title set beforehand is wiped by the incoming figure's first layer while the scene goes
        on describing it. Measured, drawing an untitled figure into a map titled
        `('stale heading', 'stale panel')`: a map that had **already** drawn a layer reports
        `('stale heading', 'stale panel')` from `(fig.get_suptitle(), ax.get_title())`, while a map that had
        drawn nothing reports `('stale heading', '')` — and `figure_spec` still says `'stale panel'` for
        both, because the panel's title is held on the scene rather than read back off the axes.

        Args:
            figure: The figure to draw. Its one panel's :class:`~digitalearth.base.spec.Viewport` set the
                display CRS/domain/globe at construction; here its layers are drawn in order, each title it
                carries is restored to its own slot, and any `set_bounds` framing on the panel's view is
                reapplied (a fit-to-data view carries no bounds and is fitted again). An `object:`
                (in-memory) source is replayed in process, so the scene that registered it must stay alive
                until this returns; a path or URL source has no such constraint.

        Returns:
            This map, so the call chains.

        Raises:
            KeyError: when a layer names a kind this tier does not draw, or a recipe it does not know —
                `"the static tier does not draw 'terrain' layers; it draws [...]"`.
            ValueError: when a choropleth does not say which column colours it, or its data has no such column,
                when the figure's scale bar does not fit on the axes, or when the figure is framed on a region
                that this map's CRS cannot show.
            OffLimbError: when a layer's data cannot be placed and the map is `strict`.

        Warns:
            UserWarning: when the incoming figure carries a heading and this map does not own its figure —
                naming the heading that was not drawn, and the `fig.suptitle` call that would draw it.

        Examples:
            - A figure drawn into a fresh map comes back describing exactly what it described, each title
                in its own place, and stays there on a second pass:
                ```python
                >>> import matplotlib
                >>> matplotlib.use("Agg")
                >>> from digitalearth.base.spec import FigureSpec
                >>> from digitalearth.static import Map
                >>> first = Map(crs=4326)
                >>> _ = first.field("examples/data/acc4000.tif")
                >>> _ = first.set_title("January")
                >>> _ = first.fig.suptitle("rainfall, 2020")
                >>> stored = first.figure_spec.to_dict()
                >>> first.close()
                >>> second = Map(crs=4326).draw_figure(FigureSpec.from_dict(stored))
                >>> second.fig.get_suptitle(), second.ax.get_title()
                ('rainfall, 2020', 'January')
                >>> second.figure_spec.to_dict() == stored
                True
                >>> second.close()

                ```
            - A figure that carries no title of its own does not blank the headings already on the map —
                and the panel title survives on the axes because this map had already drawn a layer:
                ```python
                >>> import matplotlib
                >>> matplotlib.use("Agg")
                >>> from digitalearth.base.spec import FigureSpec
                >>> from digitalearth.static import Map
                >>> blank = Map(crs=4326)
                >>> _ = blank.field("examples/data/acc4000.tif")
                >>> untitled = FigureSpec.from_dict(blank.figure_spec.to_dict())
                >>> blank.close()
                >>> m = Map(crs=4326)
                >>> _ = m.field("examples/data/acc4000.tif")
                >>> _ = m.set_title("stale panel")
                >>> _ = m.fig.suptitle("stale heading")
                >>> _ = m.draw_figure(untitled)
                >>> m.fig.get_suptitle(), m.ax.get_title()
                ('stale heading', 'stale panel')
                >>> m.close()

                ```
            - On a map that has drawn **nothing** yet, the first layer's render clears the axes and takes a
                pre-existing axes title with it, while the description keeps it:
                ```python
                >>> import matplotlib
                >>> matplotlib.use("Agg")
                >>> from digitalearth.base.spec import FigureSpec
                >>> from digitalearth.static import Map
                >>> blank = Map(crs=4326)
                >>> _ = blank.field("examples/data/acc4000.tif")
                >>> untitled = FigureSpec.from_dict(blank.figure_spec.to_dict())
                >>> blank.close()
                >>> m = Map(crs=4326)
                >>> _ = m.set_title("stale panel")
                >>> _ = m.draw_figure(untitled)
                >>> m.ax.get_title(), m.figure_spec.panels[0].title
                ('', 'stale panel')
                >>> m.close()

                ```
            - A kind this tier has no drawer for is refused by name, and the map is left as it was:
                ```python
                >>> import copy
                >>> import matplotlib
                >>> matplotlib.use("Agg")
                >>> from digitalearth.base.spec import FigureSpec
                >>> from digitalearth.static import Map
                >>> source = Map(crs=4326)
                >>> _ = source.field("examples/data/acc4000.tif")
                >>> stored = copy.deepcopy(source.figure_spec.to_dict())
                >>> source.close()
                >>> stored["layers"]["layers"][0]["kind"] = "terrain"
                >>> m = Map(crs=4326)
                >>> try:
                ...     m.draw_figure(FigureSpec.from_dict(stored))
                ... except KeyError as error:
                ...     print(str(error).split(";")[0].strip('"'))
                the static tier does not draw 'terrain' layers
                >>> m.layer_ids
                []
                >>> m.close()

                ```
            - A map that holds a layer of its own is brought to the figure's layers and sources:
                ```python
                >>> import matplotlib
                >>> matplotlib.use("Agg")
                >>> from digitalearth.base.spec import FigureSpec
                >>> from digitalearth.static import Map
                >>> source = Map(crs=4326)
                >>> _ = source.field("examples/data/acc4000.tif", name="theirs")
                >>> stored = source.figure_spec.to_dict()
                >>> source.close()
                >>> m = Map(crs=4326)
                >>> _ = m.field("examples/data/acc4000.tif", name="mine")
                >>> _ = m.draw_figure(FigureSpec.from_dict(stored))
                >>> m.layer_ids, sorted(m.figure_spec.sources)
                (['theirs'], ['theirs'])
                >>> m.close()

                ```
            - A refused figure leaves such a map with the layer, the source and the picture it had:
                ```python
                >>> import copy
                >>> import matplotlib
                >>> matplotlib.use("Agg")
                >>> from digitalearth.base.spec import FigureSpec
                >>> from digitalearth.static import Map
                >>> source = Map(crs=4326)
                >>> _ = source.field("examples/data/acc4000.tif", name="theirs")
                >>> stored = copy.deepcopy(source.figure_spec.to_dict())
                >>> source.close()
                >>> stored["layers"]["layers"][0]["kind"] = "terrain"
                >>> m = Map(crs=4326)
                >>> _ = m.field("examples/data/acc4000.tif", name="mine")
                >>> try:
                ...     m.draw_figure(FigureSpec.from_dict(stored))
                ... except KeyError as error:
                ...     print(str(error).split(";")[0].strip('"'))
                the static tier does not draw 'terrain' layers
                >>> m.layer_ids, sorted(m.figure_spec.sources), len(m.ax.images)
                (['mine'], ['mine'], 1)
                >>> m.close()

                ```
            - A figure framed on a region this map's CRS cannot show is refused before anything is replaced:
                ```python
                >>> import matplotlib
                >>> matplotlib.use("Agg")
                >>> from digitalearth.static import Map
                >>> world = Map(crs="ESRI:54009").text(4.9, 52.4, "Amsterdam", name="theirs")
                >>> _ = world.set_bounds((-2.0e7, -1.0e7, 2.0e7, 1.0e7))
                >>> m = Map(crs=4326).text(2.35, 48.86, "Paris", name="mine")
                >>> try:
                ...     m.draw_figure(world.figure_spec)
                ... except ValueError as error:
                ...     print("cannot be reprojected into 4326" in str(error))
                True
                >>> m.layer_ids
                ['mine']
                >>> m.close()
                >>> world.close()

                ```
            - The figure's scale bar replaces the map's own, on the axes as in the description:
                ```python
                >>> import matplotlib
                >>> matplotlib.use("Agg")
                >>> from digitalearth.static import Map
                >>> theirs = Map(crs=4326)
                >>> _ = theirs.field("examples/data/acc4000.tif").scale_bar(0.1)
                >>> m = Map(crs=4326)
                >>> _ = m.field("examples/data/acc4000.tif").scale_bar(0.2)
                >>> _ = m.draw_figure(theirs.figure_spec)
                >>> [text.get_text() for text in m.ax.texts], len(m.ax.child_axes)
                (['0', '0.05', '0.1', '0.1'], 1)
                >>> m.close()
                >>> theirs.close()

                ```
            - The map looks at the figure's data, and no longer at its own:
                ```python
                >>> import matplotlib
                >>> matplotlib.use("Agg")
                >>> from pyramids.feature import FeatureCollection
                >>> from digitalearth.static import Map
                >>> def towns(west):
                ...     return FeatureCollection.from_features(
                ...         [
                ...             {
                ...                 "type": "Feature",
                ...                 "geometry": {"type": "Point", "coordinates": [lon, 50.0]},
                ...                 "properties": {},
                ...             }
                ...             for lon in (west, west + 10.0)
                ...         ],
                ...         crs=4326,
                ...     )
                >>> theirs = Map(crs=4326).points(towns(100.0))
                >>> m = Map(crs=4326).points(towns(0.0))
                >>> [round(float(edge), 1) for edge in m.draw_figure(theirs.figure_spec).ax.get_xlim()]
                [99.5, 110.5]
                >>> m.close()
                >>> theirs.close()

                ```
            - Two maps whose first raster is `raster-1`: the figure's limits are drawn, not the ones the
                map was given for the layer that went:
                ```python
                >>> import matplotlib
                >>> matplotlib.use("Agg")
                >>> from digitalearth.static import Map
                >>> theirs = Map(crs=4326)
                >>> _ = theirs.field("examples/data/acc4000.tif", limits=(0, 10))
                >>> m = Map(crs=4326)
                >>> _ = m.field("examples/data/acc4000.tif", limits=(0, 1000))
                >>> [float(limit) for limit in m.draw_figure(theirs.figure_spec).artist("raster-1").get_clim()]
                [0.0, 10.0]
                >>> m.close()
                >>> theirs.close()

                ```
            - The map's own figure is drawn with the object the caller passed, which no figure carries:
                ```python
                >>> import matplotlib
                >>> matplotlib.use("Agg")
                >>> from matplotlib.colors import Normalize
                >>> from digitalearth.static import Map
                >>> norm = Normalize(0, 50)
                >>> m = Map(crs=4326)
                >>> _ = m.field("examples/data/acc4000.tif", name="dem", norm=norm)
                >>> m.draw_figure(m.figure_spec).artist("dem").norm is norm
                True
                >>> m.close()

                ```
        """
        # Normalise recipe names before drawing, so a figure the web or interactive tier described draws here:
        # a foreign recipe is retargeted to this tier's own, and the field drawer fills the style a portable
        # figure omits from its own defaults. A same-tier figure already knows every recipe, so this is a no-op.
        from digitalearth.static.render.renderer import retarget_via

        figure = measure_ramps(retarget_via(filled_polygons(figure)))
        # The region the figure is framed on. Brought to this map's CRS before anything is replaced, because a
        # region that CRS cannot show is a refusal.
        bounds = getattr(figure.panels[0].view, "bounds", None)
        if bounds is not None:
            bounds = bounds.to_crs(self.crs)
        # Read before the sources are replaced. The figure the map shows now is what the renderer reconciles
        # from, and what it draws again if the incoming one is refused, so it has to name the data the
        # layers on the axes were drawn from. Read afterwards, a layer of this map's own named a source the
        # incoming figure does not hold and the read itself raised; a layer both figures hold named the
        # incoming data on both sides, so it compared equal and was left showing the old data.
        shown = self.figure_spec
        own_sources = self._sources
        self._sources = dict(figure.sources)
        hold_again = self._let_go_of_replaced(shown, figure)
        view_again = self._hold_view()
        # The view follows the data, unless the figure or this map asks for a region, or the frame of a globe
        # or of a `set_boundary` ring is already on the axes. So it lets go of the layers that go.
        change = shown.diff(figure)
        gone = {*change.removed, *change.rebuilt}
        # A figure with a region of its own is drawn the same way and framed after its layers, or a basemap in
        # it would be fetched for the place of the old data.
        own_frame = self.viewport.bounds is not None and bounds is None
        leaves = bool(gone) and not own_frame and not self._framed
        refit = leaves and bounds is None

        def put_back() -> None:
            """Hold what the map held, over the view and under the title it had."""
            self._sources = own_sources
            hold_again()
            view_again()

        try:
            if leaves:
                self._leave_view_of(gone)
            self._change(figure, before=shown, on_refusal=put_back)
        except BaseException:
            # The renderer calls `put_back` before it draws the old layers again, because they are drawn from
            # what the map holds. Called again here for what that drawing moved, and for a change stopped
            # before the renderer was asked.
            put_back()
            raise
        # After the change, when the tree and the sources are the figure's: a layer that came in with it
        # passed no builder, so nothing has said yet whether it is placed on the map or at array indices.
        self._claim_placements()
        # Frame furniture (scale bar, north arrow) is anchored to the panel, not drawn in map coordinates, so
        # `_change` — which reconciles the layer tree — does not carry it. Replay it from the panel here, after
        # the layers are drawn (a cleopatra glyph clears the axes on its first render, so furniture must go on
        # after), so a stored figure reproduces its furniture. It takes the place of the map's own, which
        # comes off the axes last: a figure is refused over its furniture too, and then nothing has gone.
        furniture = self._furniture_drawn_here(figure.panels[0].furniture)
        try:
            # The view's explicit framing is not a layer, so `_change` does not carry it: restore any
            # `set_bounds` region from the panel's viewport, or a map framed on a subregion replays showing the
            # full data extent. Before the furniture, because a scale bar is sized as a share of the view it
            # is drawn on.
            if bounds is not None:
                self.set_bounds(bounds)
            elif refit:
                self._fit_view()
            self._replace_furniture(furniture)
        except BaseException:
            # The layers are on the axes and installed by now, so they are brought back the way they came:
            # from the figure the map shows to the one it showed, with its own sources and keywords. A
            # graticule both figures hold was cut to the refused frame, so it is cut to the old view again.
            drawn = self.figure_spec
            put_back()
            self._change(shown, before=drawn)
            put_back()
            self._relabel_graticule()
            raise
        # The layer diff does not re-read either title, so both are set here — each into the slot it was
        # described from. This tier describes two: the **panel's** title, which `set_title` paints on the
        # axes (ST-18), and the **figure's** heading, which is its `suptitle` (M4). Restoring them through
        # one `set_title` — `figure.title or figure.panels[0].title` — put the heading on the axes and
        # dropped the panel's title with it, so the round trip was not even idempotent. Measured on a
        # one-panel grid carrying both: described `('rainfall, 2020', 'January')` as
        # `(figure.title, panels[0].title)`, restored `('', 'rainfall, 2020')` as
        # `(fig.get_suptitle(), ax.get_title())`, and redescribed `(None, 'rainfall, 2020')`.
        if figure.panels[0].title:
            self.set_title(figure.panels[0].title)
        # Only onto a figure this map owns. `Figure.suptitle` is figure-level, and in a `grid` every panel
        # shares one figure, so an unguarded restore is a per-panel call rewriting the whole figure's
        # heading: measured on a two-panel grid headed `'grid heading'`, drawing a description headed
        # `'INCOMING'` into `maps[1]` left `fig.get_suptitle()` as `'INCOMING'`, and `maps[0]` — never
        # drawn into — then described `'INCOMING'` as its own (R2-M1). The panel's title above is
        # unguarded because `set_title` paints the **axes**, which is panel-local.
        # Through `_recorded_title`, like `set_title` and `grid(suptitle=)`: a `FigureSpec` refuses `""`
        # but accepts `"   "`, so whitespace is the blank spelling that reaches this tier, and the
        # `if figure.title:` guard let it through to be painted and then described as no heading (R2-L5).
        heading = self._recorded_title(figure.title)
        if heading is not None:
            if self._owns_fig:
                self.fig.suptitle(heading)
            else:
                warnings.warn(
                    f"draw_figure() did not restore the figure heading {heading!r}: this map was "
                    f"built on an axes somebody else laid out, and the heading belongs to the figure "
                    f"that axes is in, which its siblings share. Call "
                    f"`map.fig.suptitle({heading!r})` yourself if the whole figure should carry it.",
                    UserWarning,
                    stacklevel=2,
                )
        return self

    @staticmethod
    def _furniture_drawn_here(items: Iterable[Furniture]) -> list[Furniture]:
        """Return the furniture of a figure that this tier draws, with a warning for each item it leaves out.

        Another tier's control has no counterpart here, and its scale bar measures itself in the page, where this
        tier's needs a length. The map is still worth drawing without them.

        Args:
            items: The furniture the figure's panel describes.

        Returns:
            The items this tier draws, in the same order.

        Examples:
            - A scale bar without a length is left out:
                ```python
                >>> from digitalearth.base.spec import Furniture
                >>> from digitalearth.static import Map
                >>> bar, arrow = Furniture("scale_bar"), Furniture("north_arrow")
                >>> [item.kind for item in Map._furniture_drawn_here((bar, arrow))]
                ['north_arrow']

                ```
        """
        drawn = []
        for item in items:
            if draws_furniture(item):
                drawn.append(item)
            else:
                logger.warning(f"the static tier leaves out the figure's {item.kind!r}")
        return drawn

    @classmethod
    def from_figure(cls, figure: FigureSpec, **scene_kwargs: Any) -> Self:
        """Build a map and draw a figure into it — the round trip the description seam exists for.

        A map describes itself with :attr:`~digitalearth.static.core.scene.Scene.figure_spec`, the description
        survives ``to_dict()``/``from_dict()``, and this draws it again. :func:`digitalearth.api.to_backend`
        dispatches here for ``backend="static"``.

        Args:
            figure: The figure to draw.
            **scene_kwargs: Passed to the constructor — ``figsize``, ``strict``, ``ax``/``fig``; a ``crs``,
                ``domain`` or ``globe`` here overrides the one the figure's viewport carries.

        Returns:
            The map, with every layer drawn.

        Raises:
            KeyError: from :meth:`draw_figure`, when a layer names a kind this tier does not draw or a
                recipe it does not know. The map has been constructed by then, so its figure is left open.
            ValueError: from :meth:`draw_figure`, when a choropleth does not say which column colours it, or its data
                has no such column.
            OffLimbError: from :meth:`draw_figure`, when a layer's data cannot be placed and `strict=True`
                was passed through `**scene_kwargs`.

        Examples:
            - A figure a map describes draws again into a fresh map, carrying its display CRS:
                ```python
                >>> import matplotlib
                >>> matplotlib.use("Agg")
                >>> from pyramids.dataset import Dataset
                >>> from digitalearth.static import Map
                >>> ds = Dataset.read_file("examples/data/acc4000.tif")
                >>> first = Map(crs=ds.epsg)
                >>> _ = first.field(ds)
                >>> second = Map.from_figure(first.figure_spec)
                >>> second.layer_ids == first.layer_ids
                True
                >>> first.close()
                >>> second.close()

                ```
        """
        view = figure.panels[0].view
        kwargs: dict[str, Any] = {
            "domain": getattr(view, "domain", None),
            "globe": bool(getattr(view, "globe", False)),
        }
        crs = getattr(view, "crs", None)
        if crs is not None:
            kwargs["crs"] = crs
        scene = cls(**{**kwargs, **scene_kwargs})
        scene.draw_figure(figure)
        return scene
