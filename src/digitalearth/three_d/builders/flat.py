"""FlatMixin — the flat (2-D-on-3-D) Core builders: points, polygons, choropleth (TD-24/25/26).

The tier draws *positioned* geometry — a point with a z, a polygon extruded into a prism — but it also has to
answer the Core verbs for **flat** features drawn on the ground plane: ``points`` (markers, distinct from
``point_cloud``'s z-per-point), ``polygons`` (a filled footprint, distinct from ``extruded_polygons``' prism)
and ``choropleth`` (a polygon fill coloured by a column). All three lie at ``z=0`` so they read as a map laid
under the 3-D scene, and all three reuse the tier's existing machinery: the point cloud's coordinate readers
and classification for ``points``, and the vector module's hole-aware cap triangulation for the fills.
"""

from typing import TYPE_CHECKING, Any

import numpy as np

from digitalearth.base.bigdata import refuse_complex_polygons
from digitalearth.base.crs import WEB_MERCATOR_WORLD, is_web_mercator
from digitalearth.base.spec import LayerSpec
from digitalearth.three_d.builders.bigdata import reduce_points
from digitalearth.three_d.builders.point_cloud import (
    SCALAR,
    _coords_from_array,
    _coords_from_geodataframe,
)
from digitalearth.three_d.builders.point_cloud import (
    _color_encoding as _point_encoding,
)
from digitalearth.three_d.builders.symbols import (
    asked_symbols,
    draw_symbols,
    sizes_for,
    symbol_props,
)
from digitalearth.three_d.builders.vector import (
    FEATURE,
    VALUE,
    _cap_with_holes,
    _classify_or_refuse,
    _polygon_parts,
    uncoloured,
)
from digitalearth.three_d.builders.vector import (
    _color_encoding as _polygon_encoding,
)
from digitalearth.three_d.core.base import classified_scalars
from digitalearth.three_d.core.layer import drawing_props
from digitalearth.three_d.core.placement import placement_props

if TYPE_CHECKING:  # pragma: no cover - resolved by the type checker, never at runtime
    from digitalearth.three_d.core.base import Scene3DBase as _MixinBase
else:  # at runtime the mixin stays a plain class, so the composed MRO is unchanged
    _MixinBase = object


#: How much nearer than its place a marker is drawn, in the smallest steps of depth VTK tells apart. On a steep slope 120
#: is enough to see all of it, and at 10,000 it shows through a hill.
_MARKER_OFFSET = -300


def _only_when_given(**candidates: Any) -> dict[str, Any]:
    """Return the keyword arguments whose value is not ``None``.

    ``add_mesh``/``add_points`` read ``None`` for some keywords (``opacity``, ``color``) as "no value" rather
    than "use the default", so an unset optional is dropped rather than passed as ``None``.

    Args:
        **candidates: The optional keywords and their values.

    Returns:
        Only the ones that were actually given.
    """
    return {name: value for name, value in candidates.items() if value is not None}


class FlatMixin(_MixinBase):
    """Adds the flat Core builders :meth:`points`, :meth:`polygons` and :meth:`choropleth` to a :class:`Scene3D`.

    A capability mixin of :class:`~digitalearth.three_d.scene3d.Scene3D`, composed into that scene and never
    instantiated on its own; it reaches the plotter and layer registry through ``self``.

    See Also:
        digitalearth.three_d.scene3d.Scene3D: the composition that supplies the state these methods use.
    """

    def points(
        self,
        features: Any,
        *,
        name: Any = None,
        column: str | None = None,
        scheme: Any | None = None,
        k: int = 5,
        cmap: str = "viridis",
        size: float = 5.0,
        opacity: float | None = None,
        drape: bool | str = False,
        offset: float | None = None,
        visible: bool = True,
        **kwargs: Any,
    ) -> Any:
        """Draw flat point features (markers on the ground plane, ``z=0``) and register them as one layer.

        The Core ``points`` verb, distinct from :meth:`~digitalearth.three_d.builders.point_cloud.PointCloudMixin.point_cloud`,
        which takes a z per point: ``points`` lays markers flat, as a 2-D map would, under the 3-D scene.

        Args:
            features: A numpy ``(N, 2)``/``(N, 3)`` table (z is ignored — the markers are flattened to the
                ground) or a GeoDataFrame of ``Point`` geometries.
            column: Attribute column to colour by; ``None`` for a flat colour.
            scheme: How ``column`` is classified (``None`` ramp, ``"categorical"``, or a ``classify`` name).
            k: Number of classes for a graduated ``scheme``.
            cmap: Colormap used when colouring by ``column``.
            size: Marker size in pixels.
            opacity: Marker opacity in ``[0, 1]``; ``None`` leaves the engine default.
            drape: `True` to lay the markers on the last terrain or mesh added, or the id of the one to follow. They are
                drawn again when it is. Without it they lie at height 0, where a terrain can hide them.
            offset: How far above the ground to draw them: metres, or radii on a globe. `None` is a small lift on a
                terrain or a globe, and none on a flat map.
            visible: Whether the layer is drawn when added.
            **kwargs: The symbols, if any. The rest is forwarded to :meth:`pyvista.Plotter.add_points`, or to
                :meth:`pyvista.Plotter.add_mesh` for symbols.

                `symbol` draws a solid shape at each point instead of a marker: `"sphere"`, `"cube"`, `"cone"` or
                `"cylinder"`, which stand on the ground, or a model of your own, as a PyVista mesh or the path of a
                file PyVista reads. A model stands with z up and its origin on the point, and is drawn in one colour.

                `symbol_size` is how wide a named shape is, in metres, or radii on a globe. For a model of your own,
                it is how many times larger to draw it. With `size_column`, it is what each value is multiplied by.
                `None` picks a size that can be seen, or a model's own.

                `size_column` is the column that says how big each symbol is, such as a magnitude, or one number per
                point. A point whose size is missing, 0 or less is left out. Without a `symbol` it draws spheres.

        Returns:
            The registered actor, or ``None`` when there were no points (see ``strict``).

        Raises:
            ValueError: for a shape there is not, a `symbol_size` that is not above 0 or has no symbol to size, or a
                number of sizes other than one per point.
            KeyError: when `size_column` is not a column of the features.

        Examples:
            - Earthquakes as spheres, twice as wide for twice the magnitude:
                ```python
                >>> import geopandas as gpd
                >>> from shapely.geometry import Point
                >>> from digitalearth.three_d import Scene3D
                >>> quakes = gpd.GeoDataFrame({"m": [2.0, 4.0]}, geometry=[Point(0, 0), Point(900, 0)])
                >>> scene = Scene3D(off_screen=True)
                >>> _ = scene.points(quakes, size_column="m", symbol_size=10, name="quakes")
                >>> [round(float(v)) for v in scene.mesh_of("quakes").bounds[4:]]
                [0, 40]
                >>> scene.close()

                ```
        """
        symbol = kwargs.pop("symbol", None)
        symbol_size = kwargs.pop("symbol_size", None)
        size_column = kwargs.pop("size_column", None)
        return self._add_described_layer(
            kind="points",
            data=features,
            name=name,
            visible=visible,
            encodings=_point_encoding(features, None, column, scheme, k, cmap),
            column=column,
            scheme=scheme,
            k=k,
            cmap=cmap,
            size=size,
            opacity=opacity,
            **symbol_props(symbol, symbol_size, size_column),
            **placement_props(drape, offset),
            **kwargs,
        )

    def polygons(
        self,
        features: Any,
        *,
        name: Any = None,
        column: str | None = None,
        scheme: Any | None = None,
        k: int = 5,
        cmap: str = "viridis",
        opacity: float | None = None,
        drape: bool | str = False,
        offset: float | None = None,
        visible: bool = True,
        **kwargs: Any,
    ) -> Any:
        """Draw flat filled polygons (footprints on the ground plane, ``z=0``) and register them as one layer.

        The Core ``polygons`` verb, distinct from
        :meth:`~digitalearth.three_d.builders.vector.VectorMixin.extruded_polygons`, which raises each footprint into a
        prism: ``polygons`` fills them flat. Holes are carved (the same hole-aware triangulation the extrusion
        uses).

        Args:
            features: A GeoDataFrame of ``Polygon``/``MultiPolygon`` geometries.
            column: Attribute column to colour by; ``None`` for a flat colour.
            scheme: How ``column`` is classified.
            k: Number of classes for a graduated ``scheme``.
            cmap: Colormap used when colouring by ``column``.
            opacity: Fill opacity; ``None`` leaves the engine default.
            drape: `True` to lay the polygons on the last terrain or mesh added, or the id of the one to follow.
                They are drawn again when it is. Without it they lie at height 0, where a terrain can hide them.
            offset: How far above the ground to draw them: metres, or radii on a globe. `None` is a small lift on a
                terrain or a globe, and none on a flat map.
            visible: Whether the layer is drawn when added.
            **kwargs: Forwarded to :meth:`pyvista.Plotter.add_mesh`.

        Returns:
            The registered actor, or ``None`` when there were no polygons (see ``strict``).

        Raises:
            ValueError: at draw time, if the layer's total vertex count exceeds
                :data:`~digitalearth.base.bigdata.POLYGON_VERTEX_BUDGET` — this tier triangulates every part in
                Python and would otherwise hang (#625); simplify upstream or use the static/web backend.
        """
        return self._add_described_layer(
            kind="polygons",
            data=features,
            name=name,
            visible=visible,
            encodings=_polygon_encoding(features, column, scheme, k, cmap),
            column=column,
            scheme=scheme,
            k=k,
            cmap=cmap,
            opacity=opacity,
            **placement_props(drape, offset),
            **kwargs,
        )

    def choropleth(
        self,
        features: Any,
        *,
        name: Any = None,
        column: str | None = None,
        scheme: Any | None = None,
        k: int = 5,
        cmap: str = "viridis",
        opacity: float | None = None,
        drape: bool | str = False,
        offset: float | None = None,
        visible: bool = True,
        **kwargs: Any,
    ) -> Any:
        """Draw a flat polygon fill coloured by a column (a map choropleth on the ground plane).

        The Core ``choropleth`` verb: :meth:`polygons` that always colours by a column. ``scheme`` defaults to
        ``None`` — a continuous ramp over the raw values — exactly as the static, web and interactive tiers'
        ``choropleth`` default, so one call classifies the same way whichever tier draws it; pass a scheme name
        (``"quantiles"``, …) to cut classes.

        Args:
            features: A GeoDataFrame of ``Polygon``/``MultiPolygon`` geometries.
            column: The attribute column to colour by — **required**; for an unclassified fill use
                :meth:`polygons`.
            scheme: How ``column`` is classified; ``None`` (the default) is a continuous ramp, as on every
                other tier.
            k: Number of classes for a graduated ``scheme``.
            cmap: Colormap for the classes.
            opacity: Fill opacity; ``None`` leaves the engine default.
            drape: `True` to lay the polygons on the last terrain or mesh added, or the id of the one to follow.
                They are drawn again when it is. Without it they lie at height 0, where a terrain can hide them.
            offset: How far above the ground to draw them: metres, or radii on a globe. `None` is a small lift on a
                terrain or a globe, and none on a flat map.
            visible: Whether the layer is drawn when added.
            **kwargs: Forwarded to :meth:`pyvista.Plotter.add_mesh`.

        Returns:
            The registered actor, or ``None`` when there were no polygons (see ``strict``).

        Raises:
            ValueError: if ``column`` is not given — a choropleth with no column has nothing to colour by; or,
                at draw time, if the layer's total vertex count exceeds
                :data:`~digitalearth.base.bigdata.POLYGON_VERTEX_BUDGET` (see :meth:`polygons`).
        """
        if not column:
            raise ValueError(
                "choropleth() needs a column= to colour by; for an unclassified fill use polygons()"
            )
        return self._add_described_layer(
            kind="choropleth",
            data=features,
            name=name,
            visible=visible,
            encodings=_polygon_encoding(features, column, scheme, k, cmap),
            column=column,
            scheme=scheme,
            k=k,
            cmap=cmap,
            opacity=opacity,
            **placement_props(drape, offset),
            **kwargs,
        )


def _in_front(actor: Any) -> Any:
    """Return a marker's actor, drawn a little nearer than it is.

    A marker is a square of some pixels at one point of the ground, and ground that slopes towards the reader would cut
    through it. What is well in front of it, such as a hill or the globe itself, still hides it.

    Args:
        actor: The markers' actor.
    """
    actor.mapper.SetResolveCoincidentTopologyToPolygonOffset()
    actor.mapper.SetRelativeCoincidentTopologyPointOffsetParameter(_MARKER_OFFSET)
    return actor


def draw_points(scene: Any, data: Any, layer: LayerSpec) -> Any:
    """Build the flat markers a `points` layer describes.

    Args:
        scene: The scene being drawn into.
        data: The layer's source: a point table or a GeoDataFrame of points.
        layer: The layer's description.

    Returns:
        The `(cloud, actor)` pair, or `None` when the table was empty and the scene is not `strict`.
    """
    props = drawing_props(layer.symbology.props)
    column = props.pop("column", None)
    scheme = props.pop("scheme", None)
    k = props.pop("k", 5)
    cmap = props.pop("cmap", "viridis")
    size = props.pop("size", 5.0)
    opacity = props.pop("opacity", None)
    placed = scene._place(data, layer="points")
    if hasattr(placed, "geometry"):
        points, _ = _coords_from_geodataframe(placed, None)
        # As it is, so that a column of names can be classified.
        values = placed[column].to_numpy() if column else None
    else:
        points, values = _coords_from_array(placed), None
    if len(points) == 0:
        scene._skip_empty("points", "the point table is empty")
        return None
    asked = asked_symbols(props)
    style = None
    if values is not None:
        encoding = layer.symbology.encoding("color")
        scale = None if encoding is None else encoding.scale
        style = classified_scalars(values, scheme=scheme, k=k, cmap=cmap, scale=scale)
    placement = scene.renderer.placement_for(layer)
    # The input's own heights are dropped, which is what distinguishes this from point_cloud: a marker stands on
    # whatever the scene's ground is.
    flat = points[:, :2]
    points = placement.points(flat)
    standing = np.isfinite(points).all(axis=1)
    if not standing.any():
        scene._skip_empty("points", "no point lies over the terrain it is draped on")
        return None
    if asked:
        drawn = draw_symbols(
            scene,
            asked,
            points,
            sizes_for(placed, asked.get("size_column"), len(points)),
            up=placement.points(flat, 1.0) - points,
            placement=placement,
            style=style,
            budget=scene.big_data_threshold,
            **_only_when_given(opacity=opacity),
            **props,
        )
        if drawn is None:
            scene._skip_empty("points", "no point has a size above 0")
        return drawn
    points = points[standing]
    rows = np.flatnonzero(standing)

    import pyvista as pv

    cloud = pv.PolyData(points)
    cloud.point_data[FEATURE] = rows
    extra = _only_when_given(opacity=opacity)
    extra["point_size"] = float(size)
    if style is not None:
        cloud[SCALAR] = np.asarray(style.pop("scalars"))[standing]
        cloud = reduce_points(cloud, scene.big_data_threshold, kind="points")
        actor = scene.plotter.add_points(
            cloud, scalars=SCALAR, **style, **extra, **props
        )
        return cloud, _in_front(actor)
    cloud = reduce_points(cloud, scene.big_data_threshold, kind="points")
    actor = scene.plotter.add_points(uncoloured(cloud), cmap=cmap, **extra, **props)
    return cloud, _in_front(actor)


def draw_polygons(scene: Any, data: Any, layer: LayerSpec) -> Any:
    """Build the flat filled polygons a `polygons` or `choropleth` layer describes.

    One drawer serves both kinds: a `choropleth` is a `polygons` layer that always carries a colour column.

    Args:
        scene: The scene being drawn into.
        data: The layer's source: the polygons to fill.
        layer: The layer's description, whose props carry the colour column and the classification.

    Returns:
        The `(mesh, actor)` pair, or `None` when there were no polygons and the scene is not `strict`.

    Raises:
        ValueError: if the layer's total vertex count exceeds
            `digitalearth.base.bigdata.POLYGON_VERTEX_BUDGET`, before the per-part triangulation that would
            otherwise hang (#625) — matching the sibling `draw_extruded_polygons`.
    """
    props = drawing_props(layer.symbology.props)
    column = props.pop("column", None)
    scheme = props.pop("scheme", None)
    k = props.pop("k", 5)
    cmap = props.pop("cmap", "viridis")
    opacity = props.pop("opacity", None)
    gdf = scene._place(data, layer=layer.kind)
    geoms = gdf.geometry
    # Refuse a layer too complex to cap-triangulate without hanging, before the per-part loop below (#625).
    refuse_complex_polygons(geoms, caller=f"Scene3D.{layer.kind}()")
    # Clamp a pole-touching ring into the Web-Mercator world square so the cap mesh does not carry an
    # extreme reprojected vertex into the scene bounds (#637).
    world = WEB_MERCATOR_WORLD if is_web_mercator(gdf.crs) else None
    colours = gdf[column].to_numpy() if column else None

    encoding = layer.symbology.encoding("color")
    style, scalars = _classify_or_refuse(
        colours,
        scheme=scheme,
        k=k,
        cmap=cmap,
        pinned=props,
        scale=None if encoding is None else encoding.scale,
        caller=layer.kind,
    )

    import pyvista as pv

    caps: list[pv.PolyData] = []
    for i, geom in enumerate(geoms):
        for exterior, interiors in _polygon_parts(geom, world):
            cap = _cap_with_holes(exterior, interiors)
            cap.cell_data[FEATURE] = np.full(cap.n_cells, i)
            if scalars is not None:
                cap.cell_data[VALUE] = np.full(cap.n_cells, scalars[i])
            caps.append(cap)

    if not caps:
        scene._skip_empty(layer.kind, "no polygon geometries to draw")
        return None

    merged = scene.renderer.placement_for(layer).fill(pv.MultiBlock(caps).combine())
    if merged.n_cells == 0:
        scene._skip_empty(
            layer.kind, "no polygon lies over the terrain it is draped on"
        )
        return None
    extra = _only_when_given(opacity=opacity)
    if colours is None:
        return merged, scene.plotter.add_mesh(
            uncoloured(merged), scalars=None, cmap=cmap, **extra, **props
        )
    return merged, scene.plotter.add_mesh(
        merged, scalars=VALUE, **style, **extra, **props
    )
