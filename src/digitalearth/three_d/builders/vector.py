"""VectorMixin — 3-D vector-field glyphs and extruded-polygon footprints.

Two vector visualizations:

- :meth:`vectors` — arrow **glyphs** oriented and scaled by a ``(u, v, w)`` field at a set of points
  (``mesh.glyph``); the classic flow/wind arrows in 3-D.
- :meth:`extruded_polygons` — turn polygon footprints into **3-D prisms** (``triangulate().extrude(...)``), the
  building-block of extruded-building / choropleth-relief views. A footprint with holes (interior rings) is
  carved all the way through (#199), so a ring courtyard or a lake in a landmass is a shaft, not a filled column.

Polygons come from the GeoDataFrame pyramids returns (a ``FeatureCollection``, which *is* a GeoDataFrame, or
``Dataset.vector.to_geodataframe(geometry="polygon")``); only their coordinates are read (``geom.exterior.coords``,
``geom.interiors``, ``geom.geoms``), so this module imports neither shapely nor geopandas (the HARD RULE /
``test_no_competitor_imports`` guard). CRS work stays in pyramids.
"""

import math
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

import numpy as np

from digitalearth.base.bigdata import refuse_complex_polygons
from digitalearth.base.crs import WEB_MERCATOR_WORLD, is_web_mercator
from digitalearth.base.spec import Encoding, LayerSpec, Scale
from digitalearth.base.triangulation import triangulate_surface
from digitalearth.three_d.core.base import classified_scalars
from digitalearth.three_d.core.layer import drawing_props
from digitalearth.three_d.core.placement import placement_props

#: Attribute name the vector array is stored under for glyph orientation/scaling.
VECTORS = "vectors"
#: Attribute name the magnitude / per-prism value scalar is stored under.
MAGNITUDE = "magnitude"
VALUE = "value"
#: Cell-data name tagging each building face with its source FeatureCollection row, so a cell pick maps back to
#: that surface's attributes (surface_type / city_object_id / …). Carried for picking, never drawn (CM-7).
FEATURE = "feature"


def uncoloured(mesh: Any) -> Any:
    """Return a mesh that is drawn in one colour, whatever arrays it carries.

    PyVista takes `scalars=None` for "the active ones", and the first array a mesh is given becomes active. A layer that
    only carries its row numbers would be coloured by them.

    Args:
        mesh: The mesh, changed in place.
    """
    mesh.set_active_scalars(None)
    return mesh


def _polygon_parts(
    geom: Any, world: float | None = None
) -> Iterator[tuple[np.ndarray, list[np.ndarray]]]:
    """Yield each polygon part as its exterior ring and its interior (hole) rings.

    Handles ``Polygon`` (one part) and ``MultiPolygon`` (one part per member), duck-typed on the public
    ``.exterior`` / ``.interiors`` / ``.geoms`` attributes so neither shapely nor geopandas is imported (the
    HARD RULE). This is the hole-aware reader the extrusion draws from; :func:`_exterior_rings` is the
    exterior-only view kept for the callers (and tests) that never cared about holes.

    Args:
        geom: A shapely ``Polygon``/``MultiPolygon`` (read via its public attributes, never imported).
        world: When set, clamp each ring's x/y into the ``±world`` square — the Web-Mercator world bound
            (:data:`~digitalearth.base.crs.WEB_MERCATOR_WORLD`). A polygon edge at a pole reprojects to an
            extreme finite value in EPSG:3857, which the mesh built from these coordinates would otherwise
            carry straight into ``plotter.bounds`` and blow the scene framing out ~10x (#637). ``None``
            (the default) leaves the coordinates untouched, for a non-Web-Mercator display CRS.

    Yields:
        ``(exterior, interiors)`` per part — the ``(M, 2)`` exterior ring and a (possibly empty) list of
        ``(K, 2)`` interior-ring arrays, one per hole.

    Raises:
        TypeError: if ``geom`` is not a ``Polygon`` or ``MultiPolygon`` (e.g. a ``Point``/``LineString``).
    """
    geom_type = geom.geom_type
    if geom_type not in ("Polygon", "MultiPolygon"):
        raise TypeError(
            f"extruded_polygons expects Polygon/MultiPolygon geometries, got {geom_type}"
        )
    parts = geom.geoms if geom_type == "MultiPolygon" else [geom]
    for part in parts:
        exterior = np.asarray(part.exterior.coords, dtype="float64")
        interiors = [
            np.asarray(ring.coords, dtype="float64") for ring in part.interiors
        ]
        if world is not None:
            exterior = np.clip(exterior, -world, world)
            interiors = [np.clip(ring, -world, world) for ring in interiors]
        yield exterior, interiors


def _exterior_rings(geom: Any) -> Iterator[np.ndarray]:
    """Yield each polygon part's exterior ring as an ``(M, 2)`` coordinate array (duck-typed; no shapely).

    The exterior-only view over :func:`_polygon_parts`; holes are read and carved by the extrusion itself
    (:func:`_extrude_polygon`), not here.

    Args:
        geom: A shapely ``Polygon``/``MultiPolygon`` (read via its public attributes, never imported).

    Yields:
        numpy.ndarray: the ``(M, 2)`` exterior-ring coordinates of each polygon part.

    Raises:
        TypeError: if ``geom`` is not a ``Polygon`` or ``MultiPolygon`` (e.g. a ``Point``/``LineString``).
    """
    for exterior, _interiors in _polygon_parts(geom):
        yield exterior


def _extrude_ring(ring: np.ndarray, height: float) -> "pv.PolyData":
    """Extrude a flat ``(M, 2)`` polygon ring into a capped 3-D prism of the given height.

    The solid-footprint path: a part with no holes is extruded straight from its one ring, so the common case
    keeps the exact geometry it always had. A part *with* holes goes through :func:`_extrude_polygon` instead.

    Args:
        ring: ``(M, 2)`` exterior-ring coordinates (the first/last point may repeat).
        height: Extrusion height along +z.

    Returns:
        pyvista.PolyData: the solid prism (triangulated cap + walls).
    """
    import pyvista as pv

    z = np.zeros((len(ring), 1))
    face = pv.PolyData(np.hstack([ring, z]), faces=np.r_[len(ring), range(len(ring))])
    return face.triangulate().extrude((0.0, 0.0, float(height)), capping=True)


def _ring_loops(rings: list[np.ndarray]) -> "pv.PolyData":
    """Build one ``PolyData`` of closed polyline loops from a list of ``(M, 2)`` rings.

    The input :func:`_cap_with_holes` hands to the contour triangulator: every ring becomes a closed polyline
    cell, so the triangulator sees the exterior and each hole as the nested contours it fills by the even-odd
    rule.

    Args:
        rings: The rings to turn into loops — the exterior first, then each interior.

    Returns:
        pyvista.PolyData: the loops, all at ``z=0``.
    """
    import pyvista as pv

    points: list[np.ndarray] = []
    lines: list[int] = []
    offset = 0
    for ring in rings:
        # Drop a repeated closing vertex; the loop is closed by pointing the last line segment back at the
        # first index, so a duplicated first/last point would otherwise be a zero-length edge.
        coords = ring[:-1] if len(ring) > 1 and np.allclose(ring[0], ring[-1]) else ring
        count = len(coords)
        points.append(np.column_stack([coords, np.zeros(count)]))
        lines.extend([count + 1, *range(offset, offset + count), offset])
        offset += count
    return pv.PolyData(np.vstack(points), lines=np.array(lines))


def _cap_with_holes(exterior: np.ndarray, interiors: list[np.ndarray]) -> "pv.PolyData":
    """Triangulate a polygon-with-holes into a flat cap at ``z=0``, with each interior ring carved out.

    Uses VTK's ``vtkContourTriangulator`` — the one filter that triangulates a set of nested closed contours
    by the even-odd rule, so a hole inside the exterior is removed. ``PolyData.triangulate()`` and
    ``delaunay_2d`` both fill the holes instead (measured), which is the #199 bug. ``vtkmodules`` is the render
    engine PyVista is built on, not a GIS dependency, so importing this one filter is within the tier's rule.

    Args:
        exterior: The ``(M, 2)`` exterior ring.
        interiors: The ``(K, 2)`` interior (hole) rings; may be empty for a plain cap with no holes (the
            flat-fill and reference-fill drawers pass no interiors for a hole-free polygon), in which case
            the triangulator fills the single exterior contour.

    Returns:
        pyvista.PolyData: the triangulated planar cap with the holes carved out.
    """
    import pyvista as pv
    from vtkmodules.vtkFiltersGeneral import vtkContourTriangulator

    triangulator = vtkContourTriangulator()
    triangulator.SetInputData(_ring_loops([exterior, *interiors]))
    triangulator.Update()
    return pv.wrap(triangulator.GetOutput())


def _extrude_polygon(
    exterior: np.ndarray, interiors: list[np.ndarray], height: float
) -> "pv.PolyData":
    """Extrude a polygon **with holes** into a capped prism whose holes pass all the way through.

    The cap is triangulated with its holes carved (:func:`_cap_with_holes`); extruding that surface with
    ``capping=True`` sweeps both the exterior boundary and every hole boundary into walls, so each hole is a
    shaft through the solid rather than a filled column (#199).

    Args:
        exterior: The ``(M, 2)`` exterior ring.
        interiors: The ``(K, 2)`` interior (hole) rings.
        height: Extrusion height along +z.

    Returns:
        pyvista.PolyData: the solid prism with the holes carved through it.
    """
    return _cap_with_holes(exterior, interiors).extrude(
        (0.0, 0.0, float(height)), capping=True
    )


def _line_parts(geom: Any) -> Iterator[np.ndarray]:
    """Yield each line part as an ``(M, 2)``/``(M, 3)`` coordinate array (duck-typed; no shapely import).

    Handles ``LineString`` (one part) and ``MultiLineString`` (one per part), read through the public
    ``.coords`` / ``.geoms`` attributes so neither shapely nor geopandas is imported (the HARD RULE).

    Args:
        geom: A shapely ``LineString``/``MultiLineString`` (read via its public attributes, never imported).

    Yields:
        numpy.ndarray: the vertices of each part, with whatever dimensionality the geometry carries (2-D or
        3-D); :func:`_polyline` lifts a 2-D part onto ``z=0``.

    Raises:
        TypeError: if ``geom`` is not a ``LineString`` or ``MultiLineString`` (e.g. a ``Point``/``Polygon``).
    """
    geom_type = geom.geom_type
    if geom_type == "LineString":
        yield np.asarray(geom.coords, dtype="float64")
    elif geom_type == "MultiLineString":
        for part in geom.geoms:
            yield np.asarray(part.coords, dtype="float64")
    else:
        raise TypeError(
            f"lines expects LineString/MultiLineString geometries, got {geom_type}"
        )


def _polyline(coords: np.ndarray) -> "pv.PolyData":
    """Build a single-polyline ``PolyData`` through ``coords``, lifting a 2-D line onto ``z=0``.

    Args:
        coords: ``(M, 2)`` or ``(M, 3)`` vertices of one line part.

    Returns:
        pyvista.PolyData: one polyline cell through every vertex.
    """
    import pyvista as pv

    points = np.asarray(coords, dtype="float64")
    if points.shape[1] == 2:
        points = np.column_stack([points, np.zeros(len(points))])
    count = len(points)
    return pv.PolyData(points, lines=np.hstack([[count], range(count)]).astype("int64"))


if TYPE_CHECKING:  # pragma: no cover - resolved by the type checker, never at runtime
    import pyvista as pv

    from digitalearth.three_d.core.base import Scene3DBase as _MixinBase
else:  # at runtime the mixin stays a plain class, so the composed MRO is unchanged
    _MixinBase = object


def _classify_or_refuse(
    colours: np.ndarray | None,
    *,
    scheme: str | None,
    k: int,
    cmap: Any,
    pinned: dict[str, Any],
    scale: Scale | None = None,
    caller: str = "extruded_polygons",
) -> tuple[dict[str, Any], np.ndarray | None]:
    """Cut `colours` into classes once, per feature, and refuse a colour keyword the scheme owns.

    Classifying before the prisms are built lets the per-cell array be filled straight from the result, so a
    label column (``scheme="categorical"``) and a column carrying NaN both work — neither survives the
    round-trip through `float()` that re-keying the raw values required.

    Args:
        colours: The value column to classify, or `None` when the caller asked for no classification.
        scheme: Classification scheme passed through to `classified_scalars`.
        k: Number of classes.
        cmap: Colormap the classes are drawn from.
        pinned: The caller's remaining keyword arguments, checked for a collision with the scheme's own.
        scale: The classification the layer's colour encoding already carries, when it has one.
            `_color_encoding` cut this very column with this very `scheme`/`k` to describe the layer, so
            cutting it again here is a second full pass for a result that is by construction identical.
            :func:`~digitalearth.three_d.core.base.classified_scalars` reads it only as far as it answers this
            request — a `scheme`/`k`/`cmap` the description was not cut with is cut here — so the saving
            cannot become a veto over a restyle (review R2-L11, R2-H3).
        caller: The public method this is classifying for, named in the clash message so `lines()` and
            `extruded_polygons()` each report in their own words.

    Returns:
        A ``(style, scalars)`` pair: the colour keywords to forward to `add_mesh`, and the per-feature class
        indices — both empty/`None` when `colours` is `None`.

    Raises:
        TypeError: when a keyword the scheme *derives* (`clim` / `n_colors`) was also passed by the caller.
            `nan_color` is not one of them: it is the colour missing data is drawn in, which the classifier
            fills from a shared default rather than computing from the classes, so a caller's own is honoured
            — the same rule :func:`~digitalearth.three_d.builders.point_cloud._refuse_derived_colours` follows, and one
            builder refusing what its neighbour honours is the asymmetry (review R2-L2).
    """
    if colours is None:
        return {}, None
    style = classified_scalars(colours, scheme=scheme, k=k, cmap=cmap, scale=scale)
    scalars = np.asarray(style.pop("scalars"), dtype=float)
    chosen_nan_color = pinned.pop("nan_color", None)
    clashing = sorted(set(style) & set(pinned))
    if clashing:
        # `**style, **kwargs` into one call is a "got multiple values" TypeError about Python's internals;
        # the caller's real mistake is pinning a colour setting the scheme owns, so say that instead
        # (review L1). The scheme's values cannot lose: `clim`/`n_colors` are the class indices the scalars
        # were rewritten to, and overriding them re-colours the wrong classes.
        names = ", ".join(f"{name}=" for name in clashing)
        raise TypeError(
            f"{caller}() got {names} together with scheme={scheme!r}, which sets "
            f"{names} from the classes it cut; drop it, or drop scheme="
        )
    if chosen_nan_color is not None:
        style["nan_color"] = chosen_nan_color
    return style, scalars


def _finite_height(heights: np.ndarray | None, height: Any, index: int) -> float:
    """The extrusion height for one feature, refusing a non-finite one by name.

    Args:
        heights: The height column as an array, or `None` when every feature shares one height.
        height: The caller's `height=` argument — a column name when `heights` is given, else a number.
        index: Position of the feature in the collection, used to name the offending row.

    Returns:
        The finite height to extrude this feature to.

    Raises:
        ValueError: when the height is NaN or infinite. Such a prism has all-NaN z coordinates: it vanishes
            from the render with no error while the actor still reports cells (review L2).
    """
    resolved = float(heights[index]) if heights is not None else float(height)
    if math.isfinite(resolved):
        return resolved
    where = (
        f"row {index} of column {height!r}"
        if heights is not None
        else f"height={height!r}"
    )
    raise ValueError(
        f"extruded_polygons() needs a finite extrusion height; {where} is {resolved}"
    )


#: The shapes :meth:`VectorMixin.vectors` draws.
_GLYPHS = ("arrow", "cone", "disc", "plane")


class VectorMixin(_MixinBase):
    """Adds :meth:`vectors` and :meth:`extruded_polygons` to a :class:`Scene3D`.

    A capability mixin of :class:`~digitalearth.three_d.scene3d.Scene3D`: it is only ever composed into that scene
    class, never instantiated or subclassed on its own. Its methods reach the wrapped ``pyvista.Plotter``, the layer
    registry and the render/export lifecycle — and the sibling mixins' methods — through ``self``, and only the
    composition supplies those.

    The ``if TYPE_CHECKING`` base declared above the class is what records that contract for a type checker: it
    resolves each ``self.<attr>`` against :class:`~digitalearth.three_d.core.base.Scene3DBase`, the state ``Scene3D``
    inherits. At runtime that base is plain ``object``, so composing this mixin leaves the ``Scene3D`` MRO exactly
    what it was before the annotation.

    See Also:
        digitalearth.three_d.scene3d.Scene3D: the composition that supplies the state these methods use.
        digitalearth.three_d.core.base.Scene3DBase: the typing-only base declared above the class.
    """

    def vectors(
        self,
        points: np.ndarray,
        vectors: np.ndarray,
        *,
        name: Any = None,
        glyph: str = "arrow",
        factor: float = 1.0,
        cmap: str = "viridis",
        **kwargs: Any,
    ) -> Any:
        """Render a 3-D vector field as glyphs (oriented + scaled by magnitude) and register it.

        Args:
            points: ``(N, 3)`` glyph anchor positions.
            vectors: ``(N, 3)`` ``(u, v, w)`` vectors at each point.
            glyph: The shape drawn: `"arrow"` or `"cone"`, which point along the vector, or `"disc"` or `"plane"`, which
                face along it. A measured rock surface is a disc whose vector is its normal.
            factor: Overall glyph length scale.
            cmap: Colormap applied to the arrow magnitudes.
            **kwargs: Forwarded to :meth:`pyvista.Plotter.add_mesh`.

        Returns:
            The registered :class:`pyvista.Actor` for the glyph mesh, or ``None`` when there were no points
            to place a glyph at (see ``strict`` on :class:`~digitalearth.three_d.core.base.Scene3DBase`).

        Raises:
            ValueError: if `points` and `vectors` do not have the same shape, or for an unknown `glyph`. Also
                — only when the scene
                was built with ``strict=True`` — :class:`~digitalearth.base.crs.OffLimbError` for an empty
                field, which is otherwise skipped with a warning.

        Examples:
            - A uniform eastward field renders as same-length arrows coloured by magnitude:
                ```python
                >>> import numpy as np
                >>> from digitalearth.three_d import Scene3D
                >>> ax = np.linspace(0, 1, 6)
                >>> xx, yy = np.meshgrid(ax, ax)
                >>> pts = np.column_stack([xx.ravel(), yy.ravel(), np.zeros(xx.size)])
                >>> vec = np.column_stack([np.ones(pts.shape[0]), np.zeros(pts.shape[0]), np.zeros(pts.shape[0])])
                >>> scene = Scene3D(off_screen=True)
                >>> _ = scene.vectors(pts, vec, factor=0.1)
                >>> len(scene.layers)
                1
                >>> scene.close()

                ```
        """
        if glyph not in _GLYPHS:
            raise ValueError(f"vectors(glyph=) is one of {_GLYPHS}, got {glyph!r}")
        shape: dict[str, Any] = {} if glyph == "arrow" else {"glyph": glyph}
        return self._add_described_layer(
            kind="vectors",
            data=points,
            name=name,
            vectors=vectors,
            **shape,
            factor=factor,
            cmap=cmap,
            **kwargs,
        )

    def lines(
        self,
        features: Any,
        *,
        name: Any = None,
        column: str | None = None,
        scheme: Any | None = None,
        k: int = 5,
        cmap: str = "viridis",
        width: float | None = None,
        color: Any = None,
        opacity: float | None = None,
        drape: bool | str = False,
        offset: float | None = None,
        visible: bool = True,
        **kwargs: Any,
    ) -> Any:
        """Draw line features (rivers, roads, trajectories) as 3-D polylines and register them as one layer.

        The tier's Core ``lines`` verb. The geometries are placed in the scene's display CRS — setting it when
        the scene has none, reprojected through pyramids when they are in another — then drawn as polylines; a
        2-D line is lifted onto ``z=0``, a line that already carries a z keeps it.

        Args:
            features: A GeoDataFrame of ``LineString``/``MultiLineString`` geometries (e.g. a pyramids
                ``FeatureCollection``); coordinates are read by duck-typing (no geopandas/shapely import).
            column: Optional attribute column to colour the lines by; ``None`` for a flat colour.
            scheme: How ``column`` is classified — ``None`` for a continuous ramp over the raw values,
                ``"categorical"`` for one colour per distinct value, or any
                ``cleopatra.styling.styles.classify`` name (``"quantiles"``, ``"equal_interval"``, …) for ``k``
                graduated classes, computed exactly as the 2-D tiers compute them.
            k: Number of classes for a graduated ``scheme``; ignored otherwise.
            cmap: Colormap used when colouring by ``column``.
            width: Line width in **screen pixels** (PyVista's ``line_width``), the same screen measure the
                other tiers' ``width`` is; ``None`` leaves the engine default. A raw polyline is one pixel
                wide, so a wider ``width`` is usually wanted to read a 3-D line against relief.
            color: Flat colour for every line when ``column`` is not given; ignored when it is.
            opacity: Line opacity in ``[0, 1]``; ``None`` leaves the engine default.
            drape: `True` to lay the lines on the last terrain or mesh added, or the id of the one to follow. They are
                drawn again when it is. Without it they lie at height 0, where a terrain can hide them.
            offset: How far above the ground to draw them: metres, or radii on a globe. `None` is a small lift on a
                terrain or a globe, and none on a flat map.
            visible: Whether the layer is drawn when added (``False`` adds it hidden but addressable).
            **kwargs: Forwarded to :meth:`pyvista.Plotter.add_mesh`. A classified layer derives ``clim`` and
                ``n_colors`` from the classes it cut, so passing one of those *and* a ``scheme`` is a
                ``TypeError`` naming the keyword.

        Returns:
            The registered :class:`pyvista.Actor` for the merged polyline mesh, or ``None`` when there were no
            line geometries to draw (see ``strict`` on :class:`~digitalearth.three_d.core.base.Scene3DBase`).

        Raises:
            ValueError: if ``scheme`` cannot classify ``column``. Also — only under ``strict=True`` —
                :class:`~digitalearth.base.crs.OffLimbError` when there were no lines, otherwise skipped
                with a warning.
            TypeError: if the geometries are not lines, or if ``scheme`` is combined with a colour keyword it
                sets (``clim`` / ``n_colors``).

        Examples:
            - Two line features coloured by an attribute (needs geopandas at the call site — only ever as the
              type pyramids hands back):
                ```python
                >>> import geopandas as gpd
                >>> from shapely.geometry import LineString
                >>> from digitalearth.three_d import Scene3D
                >>> gdf = gpd.GeoDataFrame(
                ...     {"flow": [3.0, 7.0]},
                ...     geometry=[LineString([(0, 0), (1, 1), (2, 0)]),
                ...               LineString([(0, 2), (2, 2)])],
                ... )
                >>> scene = Scene3D(off_screen=True)
                >>> actor = scene.lines(gdf, column="flow", width=4.0)
                >>> scene.layers[0][0].n_cells
                2
                >>> scene.close()

                ```
        """
        return self._add_described_layer(
            kind="lines",
            data=features,
            name=name,
            visible=visible,
            # The lines' colour comes from `column`, so a key over this layer explains that column (order 24);
            # no column is a flat colour and publishes nothing for a key to label. The scale carries the
            # classes the drawer cuts, from the same classifier, so a legend cannot disagree with the lines.
            encodings=_color_encoding(features, column, scheme, k, cmap),
            column=column,
            scheme=scheme,
            k=k,
            cmap=cmap,
            width=width,
            color=color,
            opacity=opacity,
            **placement_props(drape, offset),
            **kwargs,
        )

    def streamlines(
        self,
        field: np.ndarray,
        *,
        name: Any = None,
        n_points: int = 100,
        source_center: tuple[float, float, float] | None = None,
        source_radius: float | None = None,
        max_length: float | None = None,
        tube_radius: float | None = None,
        cmap: str = "viridis",
        **kwargs: Any,
    ) -> Any:
        """Trace streamlines through a 3-D vector field and register them as one layer.

        Flow visualization: seed a sphere of points in the field and integrate the paths a massless particle
        would follow, coloured by speed. This is the 3-D counterpart of a 2-D streamplot — the scientific half
        of the tier, distinct from :meth:`vectors`, which draws a fixed arrow at each sample rather than
        following the flow.

        Args:
            field: A ``(nz, ny, nx, 3)`` array of ``(u, v, w)`` vectors on a regular grid — the same
                ``(level, y, x)`` axis order the volume builders use, with the three components last.
            n_points: How many seed points to integrate from (placed on the source sphere).
            source_center: World ``(x, y, z)`` centre of the seed sphere; ``None`` uses the grid's centre.
            source_radius: Radius of the seed sphere; ``None`` uses a quarter of the grid's diagonal, which
                seeds the interior rather than a single point.
            max_length: Maximum integration length per streamline; ``None`` lets VTK choose from the grid size.
            tube_radius: If given, render each streamline as a tube of this radius (world units) so it reads
                against the scene; ``None`` draws one-pixel polylines.
            cmap: Colormap for the speed (vector magnitude) the streamlines are coloured by.
            **kwargs: Forwarded to :meth:`pyvista.Plotter.add_mesh`.

        Returns:
            The registered :class:`pyvista.Actor` for the streamline mesh, or ``None`` when the field seeded
            no streamlines (see ``strict`` on :class:`~digitalearth.three_d.core.base.Scene3DBase`).

        Raises:
            ValueError: if ``field`` is not a ``(nz, ny, nx, 3)`` array. Also — only under ``strict=True`` —
                :class:`~digitalearth.base.crs.OffLimbError` when nothing integrated, otherwise skipped with a
                warning.

        Examples:
            - Trace a simple rotational field:
                ```python
                >>> import numpy as np
                >>> from digitalearth.three_d import Scene3D
                >>> ax = np.linspace(-1, 1, 10)
                >>> x, y, z = np.meshgrid(ax, ax, ax, indexing="ij")
                >>> field = np.stack([-y, x, np.zeros_like(z)], axis=-1)
                >>> scene = Scene3D(off_screen=True)
                >>> _ = scene.streamlines(field, n_points=40, tube_radius=0.02)
                >>> len(scene.layers)
                1
                >>> scene.close()

                ```
        """
        return self._add_described_layer(
            kind="streamlines",
            data=field,
            name=name,
            n_points=n_points,
            source_center=source_center,
            source_radius=source_radius,
            max_length=max_length,
            tube_radius=tube_radius,
            cmap=cmap,
            **kwargs,
        )

    def extruded_polygons(
        self,
        gdf: Any,
        *,
        name: Any = None,
        height: float | str = 1.0,
        column: str | None = None,
        scheme: Any | None = None,
        k: int = 5,
        cmap: str = "viridis",
        **kwargs: Any,
    ) -> Any:
        """Extrude polygon footprints into 3-D prisms and register them as a single layer.

        The footprints are placed in the scene's display CRS — setting it when the scene has none, reprojected
        through pyramids when they are in another.

        Args:
            gdf: A GeoDataFrame of ``Polygon``/``MultiPolygon`` geometries (e.g. a pyramids
                ``FeatureCollection`` / ``to_geodataframe(geometry="polygon")``); coordinates are read by
                duck-typing (no geopandas/shapely import).
            height: Uniform extrusion height (``float``), or the name of a column (``str``) to read a
                per-feature height from. Every height must be finite: a ``NaN`` one builds a prism whose
                coordinates are all ``NaN``, which draws nothing while still counting as cells on the
                actor, so it is refused by row rather than rendered as an invisible building.
            column: Optional attribute column to colour the prisms by; ``None`` for a flat colour.
            scheme: How ``column`` is classified. ``None`` (the default) is a continuous ramp over the raw
                values; ``"categorical"`` gives every distinct value its own colour; any other
                ``cleopatra.styling.styles.classify`` scheme name (``"quantiles"``, ``"equal_interval"``,
                ``"fisher_jenks"``, …) colours ``k`` graduated classes — computed exactly as the 2-D tiers
                compute them, so one ``scheme``/``k`` pair means one set of classes on every tier.
            k: Number of classes for a graduated ``scheme``; ignored otherwise.
            cmap: Colormap used when colouring by ``column``.
            **kwargs: Forwarded to :meth:`pyvista.Plotter.add_mesh`. A classified layer derives ``clim`` and
                ``n_colors`` from the classes it cut, so passing one of those *and* a ``scheme`` is a
                ``TypeError`` naming the keyword rather than a "multiple values" error out of Python's call
                machinery. ``nan_color`` is the exception and is honoured: the colour missing data is drawn in
                is a choice the classifier only fills a default for, so a caller's own wins, as ``cmap`` does.

        Returns:
            The registered :class:`pyvista.Actor` for the merged prism mesh, or ``None`` when there was
            nothing to extrude (see ``strict`` on :class:`~digitalearth.three_d.core.base.Scene3DBase`).

        Raises:
            ValueError: if ``scheme`` cannot classify ``column``, or if an extrusion height is not finite.
                Also — only when the scene was built with ``strict=True`` —
                :class:`~digitalearth.base.crs.OffLimbError` when no polygon rings were found, which is
                otherwise skipped with a warning.
            TypeError: if ``scheme`` is combined with a colour keyword the scheme itself sets
                (``clim`` / ``n_colors`` / ``nan_color``).

        Examples:
            - Extrude two squares to different heights and colour by an attribute (needs geopandas at the
              call site — only ever as the type pyramids hands back):
                ```python
                >>> import geopandas as gpd
                >>> from shapely.geometry import Polygon
                >>> from digitalearth.three_d import Scene3D
                >>> gdf = gpd.GeoDataFrame(
                ...     {"pop": [10.0, 20.0]},
                ...     geometry=[Polygon([(0, 0), (1, 0), (1, 1), (0, 1)]),
                ...               Polygon([(2, 0), (3, 0), (3, 1), (2, 1)])],
                ... )
                >>> scene = Scene3D(off_screen=True)
                >>> actor = scene.extruded_polygons(gdf, height="pop", column="pop")
                >>> scene.layers[0][0].n_cells > 0
                True
                >>> scene.close()

                ```
            - Nothing to extrude is a skipped layer with a warning, not a dead scene — unless the scene was
              built ``strict=True``:
                ```python
                >>> import geopandas as gpd
                >>> from digitalearth.three_d import Scene3D
                >>> from digitalearth.base.crs import OffLimbError
                >>> empty = gpd.GeoDataFrame({"pop": []}, geometry=[])
                >>> scene = Scene3D(off_screen=True)
                >>> scene.extruded_polygons(empty) is None, len(scene.layers)
                (True, 0)
                >>> scene.close()
                >>> strict = Scene3D(off_screen=True, strict=True)
                >>> try:
                ...     strict.extruded_polygons(empty)
                ... except OffLimbError as error:
                ...     print(error)
                ... finally:
                ...     strict.close()
                extruded_polygons: no polygon geometries to extrude

                ```
        """
        return self._add_described_layer(
            kind="extrusion",
            data=gdf,
            name=name,
            # The prisms' colour comes from `column`, so a key over this layer explains that column and is
            # titled after it (order 24). No column is a flat fill, which publishes nothing: there is nothing
            # for a key to label. The scale carries the classes the drawer cuts, from the same classifier, so
            # a legend derived from it cannot disagree with the fill.
            encodings=_color_encoding(gdf, column, scheme, k, cmap),
            height=height,
            column=column,
            scheme=scheme,
            k=k,
            cmap=cmap,
            **kwargs,
        )

    def buildings(
        self,
        data: Any,
        *,
        name: Any = None,
        visible: bool = True,
        column: str | None = None,
        scheme: Any | None = None,
        k: int = 5,
        cmap: str = "viridis",
        **kwargs: Any,
    ) -> Any:
        """Draw 3-D building surfaces (LOD2 city models) as a triangulated mesh, registered as one layer (A7).

        Where :meth:`extruded_polygons` raises a flat 2-D footprint into a prism, this renders geometry that is
        already 3-D — the ``Polygon Z`` surfaces a semantic city model carries (CityGML / CityJSON / 3D Tiles,
        read upstream by ``pyramids-citymodels`` and handed over as a ``FeatureCollection``), with their real
        roofs and façades. Each surface is triangulated (VTK ear-clips a non-convex planar face correctly) and
        the surfaces are merged into one mesh, placed in the scene's display CRS — set when the scene has none,
        reprojected through pyramids when they are in another. Only each surface's exterior ring is drawn: an
        interior ring (a hole/opening) is not carved, which LOD2 surfaces rarely need (a hole is an LOD3+
        concern) (A7).

        The surfaces are coloured the same way :meth:`extruded_polygons` colours its prisms. A semantic city
        model carries a ``surface_type`` column (``RoofSurface`` / ``WallSurface`` / ``GroundSurface`` / …), so
        when the input has one and no ``column`` (nor a flat ``color``) is given, the mesh is coloured by it
        categorically out of the box — roofs, walls and ground read apart. A caller's own ``column`` / ``color``
        wins. CityGML/CityJSON define no standard palette, so the default is Digital-Earth's own.

        Args:
            data: A GeoDataFrame / pyramids ``FeatureCollection`` of 3-D ``Polygon``/``MultiPolygon`` (``Z``)
                building surfaces; only their coordinates are read (duck-typed, no shapely/geopandas import).
            name: The layer's name; ``None`` numbers it by kind.
            visible: Whether the layer is drawn when it is added.
            column: Attribute column to colour the surfaces by; ``None`` colours by ``surface_type`` when the
                input carries values for it, else by ``city_object_type`` when that is populated (a mixed model
                whose non-building objects have no ``surface_type``), else a flat fill. Each row is one surface,
                so one class value per face.
            scheme: How ``column`` is classified — ``None`` is a continuous ramp over the raw values,
                ``"categorical"`` gives every distinct value its own colour (the ``surface_type`` default), and
                any other ``cleopatra`` scheme (``"quantiles"``, ``"equal_interval"``, …) cuts ``k`` classes,
                exactly as :meth:`extruded_polygons` does.
            k: Number of classes for a graduated ``scheme``; ignored otherwise.
            cmap: Colormap used when colouring by ``column``.
            **kwargs: Forwarded to :meth:`pyvista.Plotter.add_mesh` (e.g. ``color``, ``opacity``). As in
                :meth:`extruded_polygons`, combining ``scheme`` with a colour keyword it derives
                (``clim`` / ``n_colors``) is a ``TypeError`` naming the keyword; ``nan_color`` is honoured.

        Returns:
            The registered :class:`pyvista.Actor`, or ``None`` when there were no surfaces to draw (see
            ``strict`` on :class:`~digitalearth.three_d.core.base.Scene3DBase`).
        """
        if column is None and "color" not in kwargs:
            # A semantic city model reads apart out of the box; an explicit column/flat color still wins.
            # Prefer surface_type, but only when it has values: a mixed model's non-building objects (WaterBody,
            # LandUse, …) leave it null, so fall back to city_object_type rather than crash on an all-null column.
            if _has_values(data, "surface_type"):
                column, scheme = "surface_type", "categorical"
            elif _has_values(data, "city_object_type"):
                column, scheme = "city_object_type", "categorical"
        return self._add_described_layer(
            kind="buildings",
            data=data,
            name=name,
            visible=visible,
            encodings=_color_encoding(data, column, scheme, k, cmap),
            column=column,
            scheme=scheme,
            k=k,
            cmap=cmap,
            **kwargs,
        )


def _has_field(data: Any, name: str) -> bool:
    """Whether `data` exposes a column named `name` (duck-typed; no geopandas import).

    Args:
        data: The input a builder was handed — a GeoDataFrame / pyramids `FeatureCollection`, or anything else.
        name: The column name to look for.

    Returns:
        `True` only when `data` carries a `columns` container that holds `name`; `False` for any input that has
        no columns or whose membership test raises.
    """
    columns = getattr(data, "columns", None)
    try:
        return columns is not None and name in columns
    except TypeError:
        return False


def _has_values(data: Any, name: str) -> bool:
    """Whether `data` has a column `name` carrying at least one non-null value (duck-typed; no geopandas import).

    A column that is present but all-null is not a usable colour default — classifying it raises
    ("no non-null values to colour categorically"), so a mixed city model whose non-building rows leave
    `surface_type` null must fall back rather than default to it (CMF-2).

    Args:
        data: The input a builder was handed — a GeoDataFrame / pyramids `FeatureCollection`, or anything else.
        name: The column name to look for.

    Returns:
        `True` only when `name` is present and at least one of its values is non-null; `False` otherwise.
    """
    if not _has_field(data, name):
        return False
    try:
        return bool(data[name].notna().any())
    except (TypeError, AttributeError, KeyError):
        return False


def _color_encoding(
    gdf: Any, column: str | None, scheme: Any, k: int, cmap: Any
) -> dict[str, Encoding] | None:
    """Return the colour encoding an extrusion publishes, or `None` for a flat-filled one.

    Args:
        gdf: The polygons, read for `column` when one was named.
        column: The attribute column the fill is coloured by, or `None`.
        scheme: How the values are classified, or `None` for a continuous ramp.
        k: How many classes a graduated scheme cuts.
        cmap: The colormap the classes come from.

    Returns:
        `{"color": Encoding}` naming `column`, with the scale its values are cut into, or `None` when the
        layer colours by nothing. The scale is `None` where the column cannot be reached or classified: the
        drawer reads the same column moments later and raises the tier's own message for it (see
        :func:`~digitalearth.three_d.legends.legend.color_scale`).
    """
    from digitalearth.three_d.legends.legend import color_scale

    if not column:
        return None
    try:
        values = np.asarray(gdf[column])
    # A column these polygons do not carry, or an input that cannot be subscripted. The drawer reads the same
    # column through the placed features and raises there.
    except Exception:  # noqa: BLE001
        return None
    return {
        "color": Encoding.by_field(
            "color", column, scale=color_scale(values, scheme=scheme, k=k, cmap=cmap)
        )
    }


def draw_vectors(scene: Any, data: Any, layer: LayerSpec) -> Any:
    """Build the arrow glyphs a `vectors` layer describes.

    Args:
        scene: The scene being drawn into.
        data: The layer's source object: the `(N, 3)` anchor points.
        layer: The layer's description, whose props carry the vectors, the arrow scale and the colormap.

    Returns:
        The `(glyph, actor)` pair, or `None` when the field had no points and the scene is not `strict`.

    Raises:
        ValueError: if the points and the vectors do not have the same shape.
        OffLimbError: when the field is empty and the scene is `strict`.
    """
    props = drawing_props(layer.symbology.props)
    factor = props.pop("factor", 1.0)
    shape = props.pop("glyph", "arrow")
    pts = np.asarray(data, dtype="float64")
    vec = np.asarray(props.pop("vectors"), dtype="float64")
    if pts.shape != vec.shape:
        raise ValueError(
            f"points and vectors must have the same shape, got {pts.shape} and {vec.shape}"
        )
    if pts.size == 0:
        scene._skip_empty("vectors", "the field has no points")
        return None
    import pyvista as pv

    cloud = pv.PolyData(pts)
    cloud[VECTORS] = vec
    cloud[MAGNITUDE] = np.linalg.norm(vec, axis=1)
    # Each shape points or faces along x, which is the direction VTK turns onto the vector.
    geometry = {
        "arrow": lambda: None,
        "cone": lambda: pv.Cone(center=(0.5, 0, 0), radius=0.25, resolution=16),
        "disc": lambda: pv.Disc(inner=0, outer=0.5, normal=(1, 0, 0), c_res=24),
        "plane": lambda: pv.Plane(direction=(1, 0, 0), i_resolution=1, j_resolution=1),
    }[shape]()
    glyph = cloud.glyph(orient=VECTORS, scale=MAGNITUDE, factor=factor, geom=geometry)
    return glyph, scene.plotter.add_mesh(glyph, scalars=MAGNITUDE, **props)


def draw_extruded_polygons(scene: Any, data: Any, layer: LayerSpec) -> Any:
    """Build the prisms an `extrusion` layer describes.

    Args:
        scene: The scene being drawn into.
        data: The layer's source object: the polygons to extrude.
        layer: The layer's description, whose props carry the height, the colour column and the classification.

    Returns:
        The `(mesh, actor)` pair, or `None` when there was nothing to extrude and the scene is not `strict`.

    Raises:
        ValueError: if the scheme cannot classify the column, or a pinned colour keyword clashes with it.
        OffLimbError: when there are no polygons and the scene is `strict`.
    """
    props = drawing_props(layer.symbology.props)
    height = props.pop("height", 1.0)
    column = props.pop("column", None)
    scheme = props.pop("scheme", None)
    k = props.pop("k", 5)
    cmap = props.pop("cmap", "viridis")
    gdf = scene._place(data, layer="extruded_polygons")
    geoms = gdf.geometry
    # Refuse a layer too complex to extrude without hanging, before the per-part loop below (#625).
    refuse_complex_polygons(geoms, caller="Scene3D.extruded_polygons()")
    # A polygon edge at a pole reprojects to an extreme finite value in Web Mercator; clamp the reprojected
    # rings into the world square so a prism built from them does not blow out the scene bounds (#637).
    world = WEB_MERCATOR_WORLD if is_web_mercator(gdf.crs) else None
    heights = gdf[height].to_numpy() if isinstance(height, str) else None
    colours = gdf[column].to_numpy() if column else None

    # Classify once, per feature, *before* building the prisms. The per-cell array is then filled
    # straight from the result, so a label column ("categorical") and a column carrying NaN both work:
    # neither survives a round-trip through float(), which is what re-keying the raw values required.
    # "Once" counts the builder's cut too: the layer's colour encoding already carries the classification
    # `_color_encoding` made of this column, so handing it over is what makes the tier's one-computation
    # claim true of the extrusion and not only of the point cloud (review R2-L11).
    encoding = layer.symbology.encoding("color")
    style, scalars = _classify_or_refuse(
        colours,
        scheme=scheme,
        k=k,
        cmap=cmap,
        pinned=props,
        scale=None if encoding is None else encoding.scale,
    )

    import pyvista as pv

    prisms: list[pv.PolyData] = []
    for i, geom in enumerate(geoms):
        h = _finite_height(heights, height, i)
        for exterior, interiors in _polygon_parts(geom, world):
            # A solid footprint keeps the exact geometry it always had; a footprint with holes is carved
            # through (#199) rather than filled.
            prism = (
                _extrude_ring(exterior, h)
                if not interiors
                else _extrude_polygon(exterior, interiors, h)
            )
            prism.cell_data[FEATURE] = np.full(prism.n_cells, i)
            if scalars is not None:
                prism.cell_data[VALUE] = np.full(prism.n_cells, scalars[i])
            prisms.append(prism)

    if not prisms:
        scene._skip_empty("extruded_polygons", "no polygon geometries to extrude")
        return None

    merged = pv.MultiBlock(prisms).combine()
    # Draw the prisms unlit, so each face shows its mapped colour flat. `extrude` leaves the prism with no
    # normals, and under Mesa 26's llvmpipe a *lit* normal-less surface came out blank white, then (with
    # normals) black — its diffuse term on the camera-facing walls is ~0. Unlit flat shading does not use
    # normals or that broken term at all: it shows the viridis colour on every face, the same flat colour on
    # every GL, so the render no longer rides on a driver's lighting (#538). A caller's own `lighting` wins
    # (`setdefault`), so a caller who wants the lit look back can ask for it.
    props.setdefault("lighting", False)
    if colours is None:
        return merged, scene.plotter.add_mesh(
            uncoloured(merged), scalars=None, cmap=cmap, **props
        )
    return merged, scene.plotter.add_mesh(merged, scalars=VALUE, **style, **props)


def _lift_ring(ring: np.ndarray) -> np.ndarray:
    """Return a ring as ``(M, 3)`` ``float64``, lifting a 2-D ring onto ``z=0`` and dropping a closing dup."""
    ring = ring[:-1] if len(ring) > 1 and np.allclose(ring[0], ring[-1]) else ring
    if ring.shape[1] == 2:
        ring = np.column_stack([ring, np.zeros(len(ring))])
    return np.asarray(ring[:, :3], dtype="float64")


def _surface_polygons(geom: Any) -> Iterator[tuple[np.ndarray, list[np.ndarray]]]:
    """Yield each polygon part as its ``(M, 3)`` exterior ring and its ``(K, 3)`` interior (hole) rings.

    The hole-aware view used by :func:`draw_buildings`: unlike the flat builders it preserves the ring's own
    ``z`` (the façade/roof heights an LOD2 surface carries), and unlike the old exterior-only reader it keeps the
    interior rings so an LoD3 façade's window/door openings can be carved (CMF-1). A 2-D ring is lifted onto
    ``z=0`` and a repeated closing vertex is dropped.

    Args:
        geom: A shapely ``Polygon``/``MultiPolygon`` (read via its public attributes, never imported).

    Yields:
        ``(exterior, interiors)`` per part — the exterior ring and a (possibly empty) list of hole rings, all as
        ``(·, 3)`` 3-D coordinate arrays.
    """
    for exterior, interiors in _polygon_parts(geom):
        yield _lift_ring(exterior), [_lift_ring(ring) for ring in interiors]


def _record_surface_attributes(scene: Any, layer_id: str, gdf: Any) -> None:
    """Stash a buildings layer's per-row attributes on the scene, so a cell pick resolves to them (CMF-3, #599).

    The records are positional — row ``i`` matches the ``FEATURE`` tag ``i`` every face of that surface carries —
    and hold each non-geometry column. They live only at runtime (a dict on the scene), never in the
    ``FigureSpec``: a figure records the mesh as values, and picking is below the description seam.

    Args:
        scene: The scene being drawn into, where the picking resolver reads them back.
        layer_id: The buildings layer's id.
        gdf: The placed GeoDataFrame whose non-geometry columns are the surfaces' attributes.
    """
    store = getattr(scene, "_surface_attributes", None)
    if store is None:
        store = {}
        scene._surface_attributes = store
    try:
        store[layer_id] = gdf.drop(columns=[gdf.geometry.name]).to_dict("records")
    except (AttributeError, TypeError, KeyError):
        store[layer_id] = []


def _buildings_mesh_arrays(gdf: Any, scalars: Any) -> tuple[list, list, list, list]:
    """Triangulate every surface (carving its holes) into merged PyVista ``PolyData`` arrays.

    Each ``Polygon Z`` surface is triangulated by the shared base triangulator, and its triangles are appended
    to one shared vertex list. Every triangle of a surface carries that surface's source-row index (for picking)
    and, when the mesh is classified, its row's class value.

    Args:
        gdf: The placed building surfaces (one row per surface).
        scalars: The per-row class values, or ``None`` when the mesh is drawn flat.

    Returns:
        ``(points, faces, feature_index, cell_values)`` — the per-surface vertex blocks, the VTK triangle face
        list (``[3, i, j, k, …]``), the source-row index per triangle, and the per-triangle class value (empty
        when ``scalars`` is ``None``).
    """
    points: list[np.ndarray] = []
    faces: list[int] = []
    feature_index: list[int] = []
    cell_values: list[float] = []
    offset = 0
    for i, geom in enumerate(gdf.geometry):
        for exterior, interiors in _surface_polygons(geom):
            if len(exterior) < 3:
                continue
            verts, tris = triangulate_surface(exterior, interiors)
            if len(tris) == 0:
                continue  # a degenerate surface triangulated to nothing
            points.append(verts)
            for a, b, c in tris:
                faces.extend((3, offset + int(a), offset + int(b), offset + int(c)))
                feature_index.append(i)
                if scalars is not None:
                    cell_values.append(
                        scalars[i]
                    )  # a MultiPolygon row stamps every part with its row's value
            offset += len(verts)
    return points, faces, feature_index, cell_values


def draw_buildings(scene: Any, data: Any, layer: LayerSpec) -> Any:
    """Build the triangulated 3-D surfaces a `buildings` layer describes (LOD2/LoD3 city models).

    Each planar surface is triangulated by the shared engine-neutral triangulator
    (:func:`digitalearth.base.triangulation.triangulate_surface`), which carves any interior rings and ear-clips
    a non-convex face correctly, so an LoD3 façade's window/door openings are cut out instead of filled solid
    (CMF-1). Surfaces are drawn in the scene's display CRS via :meth:`_place`.

    Args:
        scene: The scene being drawn into.
        data: The layer's source object: 3-D Polygon/MultiPolygon building surfaces.
        layer: The layer's description, whose props are forwarded to ``add_mesh``.

    Returns:
        The `(mesh, actor)` pair, or `None` when there were no surfaces and the scene is not `strict`.
    """
    props = drawing_props(layer.symbology.props)
    column = props.pop("column", None)
    scheme = props.pop("scheme", None)
    k = props.pop("k", 5)
    cmap = props.pop("cmap", "viridis")
    gdf = scene._place(data, layer="buildings")
    colours = gdf[column].to_numpy() if column else None
    # Keep each surface row's attributes (surface_type / city_object_id / …) so a pick can resolve the clicked
    # face back to them via its FEATURE tag (CMF-7's desktop sibling, #599). Runtime-only — below the figure
    # seam, like the picking it serves — so it is not recorded in the FigureSpec.
    _record_surface_attributes(scene, layer.id, gdf)

    # Classify once, per surface row, before the mesh is built — the recipe `draw_extruded_polygons` uses, so a
    # `surface_type` label column ("categorical") and a NaN-carrying column both colour correctly (neither
    # survives a round-trip through float()). The layer's colour encoding already carries this cut, so it is
    # handed over rather than recomputed (review R2-L11).
    encoding = layer.symbology.encoding("color")
    style, scalars = _classify_or_refuse(
        colours,
        scheme=scheme,
        k=k,
        cmap=cmap,
        pinned=props,
        scale=None if encoding is None else encoding.scale,
        caller="buildings",
    )

    import pyvista as pv

    points, faces, feature_index, cell_values = _buildings_mesh_arrays(gdf, scalars)
    if not faces:
        scene._skip_empty("buildings", "no polygon surfaces to draw")
        return None

    mesh = pv.PolyData(np.vstack(points), faces=np.asarray(faces, dtype="int64"))
    # The surfaces arrive already triangulated (interior rings carved by the shared base triangulator), so the
    # per-face FEATURE/VALUE arrays line up one-to-one with the triangles — no VTK triangle filter is needed.
    mesh.cell_data[FEATURE] = np.asarray(feature_index, dtype="int64")
    if scalars is not None:
        mesh.cell_data[VALUE] = np.asarray(cell_values, dtype=float)
    if scalars is None:
        # scalars=None is explicit: the FEATURE index is the mesh's last-written cell array, and we must not let
        # it be drawn as a colour — it is carried for picking only. A flat `color=` in props still wins.
        return mesh, scene.plotter.add_mesh(uncoloured(mesh), scalars=None, **props)
    # Unlit flat shading so the mapped colour shows on every face and every GL, as the extrusion drawer does
    # (#538); a caller's own `lighting` still wins.
    props.setdefault("lighting", False)
    return mesh, scene.plotter.add_mesh(mesh, scalars=VALUE, **style, **props)


#: The point-data array name the vector field is attached to the streamline grid under.
_FLOW = "vectors"
#: The scalar name the per-point speed is stored under for colouring the streamlines.
_SPEED = "speed"


def draw_streamlines(scene: Any, data: Any, layer: LayerSpec) -> Any:
    """Integrate the streamlines a `streamlines` layer describes through its vector field.

    Args:
        scene: The scene being drawn into.
        data: The layer's source object: the ``(nz, ny, nx, 3)`` vector field.
        layer: The layer's description, whose props carry the seeding, the tube radius and the colormap.

    Returns:
        The `(mesh, actor)` pair, or `None` when nothing integrated and the scene is not `strict`.

    Raises:
        ValueError: if the field is not a ``(nz, ny, nx, 3)`` array.
        OffLimbError: when nothing integrated and the scene is `strict`.
    """
    props = drawing_props(layer.symbology.props)
    n_points = int(props.pop("n_points", 100))
    source_center = props.pop("source_center", None)
    source_radius = props.pop("source_radius", None)
    max_length = props.pop("max_length", None)
    tube_radius = props.pop("tube_radius", None)
    cmap = props.pop("cmap", "viridis")

    field = np.asarray(data, dtype="float64")
    if field.ndim != 4 or field.shape[3] != 3:
        raise ValueError(
            f"streamlines expects a (nz, ny, nx, 3) vector field, got shape {field.shape}"
        )
    nz, ny, nx, _ = field.shape

    import pyvista as pv

    # Dimensions (nx, ny, nz) put lon→X, lat→Y, level→Z, matching the volume builders; a C-order ravel of a
    # [z, y, x] array varies x fastest, which is exactly VTK's point order for that grid, so the vectors line
    # up with the points without a transpose.
    grid = pv.ImageData(dimensions=(nx, ny, nz))
    grid.point_data[_FLOW] = field.reshape(-1, 3)
    seed = {
        "n_points": n_points,
        "source_center": tuple(source_center)
        if source_center is not None
        else grid.center,
        # A quarter of the diagonal seeds the interior; VTK's own default radius can collapse to a point and
        # integrate nothing on a small grid.
        "source_radius": float(source_radius)
        if source_radius is not None
        else float(grid.length) / 4.0,
    }
    if max_length is not None:
        seed["max_length"] = float(max_length)
    streams = grid.streamlines(_FLOW, **seed)

    if streams.n_points == 0:
        scene._skip_empty(
            "streamlines", "no streamlines were integrated from the field"
        )
        return None

    streams[_SPEED] = np.linalg.norm(np.asarray(streams[_FLOW]), axis=1)
    mesh = streams.tube(radius=float(tube_radius)) if tube_radius else streams
    return mesh, scene.plotter.add_mesh(mesh, scalars=_SPEED, cmap=cmap, **props)


def draw_lines(scene: Any, data: Any, layer: LayerSpec) -> Any:
    """Build the polylines a `lines` layer describes.

    Args:
        scene: The scene being drawn into — its display CRS places the features, its `strict` policy decides
            what an empty collection does.
        data: The layer's source object: the line features to draw.
        layer: The layer's description, whose props carry the colour column, the classification and the width.

    Returns:
        The `(mesh, actor)` pair, or `None` when there were no lines and the scene is not `strict`.

    Raises:
        ValueError: if the scheme cannot classify the column.
        TypeError: if the geometries are not lines, or a pinned colour keyword clashes with the scheme.
        OffLimbError: when there are no lines and the scene is `strict`.
    """
    props = drawing_props(layer.symbology.props)
    column = props.pop("column", None)
    scheme = props.pop("scheme", None)
    k = props.pop("k", 5)
    cmap = props.pop("cmap", "viridis")
    width = props.pop("width", None)
    color = props.pop("color", None)
    opacity = props.pop("opacity", None)
    gdf = scene._place(data, layer="lines")
    geoms = gdf.geometry
    colours = gdf[column].to_numpy() if column else None

    # Classify once, per feature, before building the polylines — the same one-pass contract the extrusion
    # keeps, reusing the cut the builder already recorded on the layer's colour encoding (review R2-L11).
    encoding = layer.symbology.encoding("color")
    style, scalars = _classify_or_refuse(
        colours,
        scheme=scheme,
        k=k,
        cmap=cmap,
        pinned=props,
        scale=None if encoding is None else encoding.scale,
        caller="lines",
    )

    import pyvista as pv

    placement = scene.renderer.placement_for(layer)
    parts = [(i, held) for i, geom in enumerate(geoms) for held in _line_parts(geom)]
    polylines: list[pv.PolyData] = []
    for i, line in (
        (i, _polyline(part)) for i, held in parts for part in placement.line(held)
    ):
        line.cell_data[FEATURE] = np.full(line.n_cells, i)
        if scalars is not None:
            line.cell_data[VALUE] = np.full(line.n_cells, scalars[i])
        polylines.append(line)

    if not polylines:
        scene._skip_empty(
            "lines",
            "no line lies over the terrain it is draped on"
            if parts
            else "no line geometries to draw",
        )
        return None

    # `width` is a screen measure (pixels), so it is `line_width`, not geometry; `color`/`opacity` are only
    # passed when given, since `add_mesh` reads `None` for some of them as "no value" rather than "default".
    extra: dict[str, Any] = {}
    if width is not None:
        extra["line_width"] = float(width)
    if opacity is not None:
        extra["opacity"] = float(opacity)
    merged = pv.MultiBlock(polylines).combine()
    if colours is None:
        if color is not None:
            extra["color"] = color
        return merged, scene.plotter.add_mesh(
            uncoloured(merged), scalars=None, cmap=cmap, **extra, **props
        )
    return merged, scene.plotter.add_mesh(
        merged, scalars=VALUE, **style, **extra, **props
    )
