"""MeshMixin — unstructured triangle meshes for :class:`~digitalearth.interactive.map.InteractiveMap`.

Owns `trimesh` and the lines `contours` traces on a mesh. The geometry and the values both come from the shared
:class:`~digitalearth.base.sources.MeshSource`, which the static and 3-D tiers read too: pyramids supplies the
connectivity and the reprojection, and this module turns the result into a GeoViews element.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Self

import numpy as np

from digitalearth.base.levels import levels_every
from digitalearth.base.points import PointArrays
from digitalearth.base.sources import DimensionInfo, MeshSource, get_source
from digitalearth.base.spec import DEFAULT_BAND, Encoding, LayerSpec, Symbology
from digitalearth.interactive.builders.colour import _classifiable
from digitalearth.interactive.core.base import (
    _require_holoviz,
    _skips_off_limb,
    cmap_name,
    describe,
    describe_opts,
    held_props,
)

if TYPE_CHECKING:  # pragma: no cover - resolved by the type checker, never at runtime
    from digitalearth.interactive.core.base import InteractiveMapBase as _MixinBase
else:  # at runtime the mixin stays a plain class, so the composed MRO is unchanged
    _MixinBase = object

#: What values handed in as a bare array are called, on the colour bar and in the tooltip.
UNNAMED_VALUES = "value"


def is_mesh_dataset(data: Any) -> bool:
    """Whether `data` is a pyramids `MeshDataset`: a mesh together with its variables and its CRS."""
    from pyramids.netcdf.ugrid.dataset import MeshDataset

    return isinstance(data, MeshDataset)


@dataclass(frozen=True, eq=False)
class MeshShading:
    """What a mesh is coloured by: a named variable or column, or an array of values.

    Attributes:
        column: A point collection's column, or a `MeshDataset`'s variable. `None` takes a mesh's first variable.
        values: The caller's own array, which wins over the mesh's variables.
        location: `"node"` or `"face"`: what `values` line up with.
        band: The 1-based step of a variable that has a time or layer axis.
    """

    column: str | None = None
    values: Any = None
    location: str = "node"
    band: int = DEFAULT_BAND

    def of_mesh(self, data: Any) -> MeshSource:
        """Read the geometry and the values to colour it by off a mesh.

        Args:
            data: A pyramids `MeshDataset`, or a bare `Mesh2d`.

        Returns:
            The mesh source, in the mesh's own CRS.

        Raises:
            ValueError: when a bare mesh is asked for a named variable, which it cannot hold.
        """
        whole = is_mesh_dataset(data)
        if whole and self.values is None and data.variable_names:
            read = get_source(data, variable=self.column, band=self.band)
            assert isinstance(read, MeshSource)  # nosec B101 - the extractor's own contract
            return read
        if self.column is not None and self.values is None:
            raise ValueError(
                f"value_column={self.column!r} names a variable, but this mesh carries none; pass a "
                "MeshDataset, or the numbers themselves as values="
            )
        return MeshSource.of_mesh(
            data.mesh if whole else data,
            self.values,
            location=self.location,
            name=self.column or UNNAMED_VALUES,
            crs=data.crs if whole else None,
        )

    def of_points(self, gdf: Any) -> MeshSource:
        """Triangulate a point frame that is already in the display CRS.

        Args:
            gdf: The points.

        Returns:
            The mesh source, with the named column on its nodes.

        Raises:
            ValueError: when an array of values was given, which belongs to a mesh.
        """
        from matplotlib.tri import Triangulation  # matplotlib, not a GIS engine

        if self.values is not None:
            raise ValueError(
                "values= colours a mesh; name a column with value_column= to colour points"
            )
        column = gdf[self.column].to_numpy() if self.column else None
        # The non-finite drop keeps the column in step with the points it removes. centroids=False refuses
        # polygons: a triangulation is only meaningful on real points.
        points, (column,) = PointArrays.from_features(gdf, centroids=False).finite(
            column
        )
        z = None
        if self.column is not None and column is not None:
            z = DimensionInfo(column, self.column)
        return MeshSource(
            z,
            DimensionInfo(points.x, "x"),
            DimensionInfo(points.y, "y"),
            triangles=Triangulation(points.x, points.y).triangles,
            location="node",
            metadata={"kind": "mesh", "variable": self.column},
        )


def mesh_element(source: MeshSource, shapes: Any, where: dict[str, Any]) -> Any:
    """Build the element for a mesh that is already in the display CRS.

    Args:
        source: The mesh.
        shapes: The module to take the shapes from.
        where: What to build them with: the `crs=` that GeoViews' shapes take.

    Returns:
        A `TriMesh`. A mesh with values carries one per triangle, which is what fills it.
    """
    import pandas as pd

    nodes = shapes.Points((source.x.values, source.y.values), **where)
    values = source.triangle_values
    if values is None:
        return shapes.TriMesh((source.triangles, nodes), **where)
    name = value_name(source)
    corners = {f"node{i}": source.triangles[:, i] for i in range(3)}
    table = pd.DataFrame({**corners, name: values})
    return shapes.TriMesh((table, nodes), vdims=[name], **where)


def _written_values(values: Any) -> list[float | None] | None:
    """Return the caller's numbers as a figure can store them, a missing one as `None`."""
    if values is None:
        return None
    numbers = np.ma.filled(np.ma.asarray(values, dtype="float64"), np.nan)
    return [None if np.isnan(number) else float(number) for number in numbers]


def value_name(source: MeshSource) -> str:
    """Return what a mesh's values are called."""
    return source.metadata("variable", None) or UNNAMED_VALUES


def draw_trimesh(interactive_map: Any, data: Any, layer: LayerSpec) -> Any:
    """Build the triangular mesh a described mesh layer asks for.

    Args:
        interactive_map: The map being drawn.
        data: The layer's source — a UGRID mesh, or the points to triangulate.
        layer: The layer's description.

    Returns:
        A :class:`~digitalearth.interactive.render.renderer.DrawnLayer`.
    """
    from digitalearth.interactive.render.renderer import DrawnLayer

    props = held_props(interactive_map, layer)
    # The builder had to build this mesh to count its faces, and hands it over while its own call is still
    # running. Taken only for the object it was built from, so a figure drawn from its description alone — by
    # the renderer, or on another map — builds its own.
    handed = getattr(interactive_map, "_built_mesh", None)
    if handed is not None and handed[0] is data:
        source = handed[1]
    else:
        source = interactive_map._mesh_source(
            data,
            MeshShading(
                props.get("value_column"),
                props.get("values"),
                props.get("location") or "node",
                props.get("band") or DEFAULT_BAND,
            ),
        )
    opts = dict(props.get("opts") or {})
    common = opts
    bokeh: dict[str, Any] = {"tools": ["hover"]}
    # An unvalued mesh draws its wireframe, and a `cmap` on it would be a style nothing reads.
    if source.z is not None:
        name = value_name(source)
        common = {
            "edge_color": name,
            "edge_cmap": props.get("cmap"),
            "filled": True,
            "node_size": 0,
            "colorbar": True,
            "clabel": interactive_map._auto_clabel(source, None),
            **opts,
        }
        bokeh.update(
            inspection_policy="edges",
            hover_tooltips=[name],
            # Outlined in its own fill colour, a triangle leaves no light seam against its neighbour.
            edge_line_color="black" if props.get("show_edges") else name,
        )
        bokeh = {key: value for key, value in bokeh.items() if key not in opts}
    element = interactive_map._styled(
        mesh_element(source, *interactive_map._shapes()),
        common=common or None,
        bokeh=bokeh,
    )
    return DrawnLayer(element=element, style=common)


def values_on_faces(data: Any, column: str | None, band: int) -> Any:
    """Return one step of one variable as a mesh with a value per face, called `value`.

    Args:
        data: The `MeshDataset`.
        column: The variable; `None` takes the first.
        band: The 1-based step of a variable with a time or layer axis.

    Returns:
        A `MeshDataset`. A variable on the nodes gives each triangle the mean of its corners, as it is drawn.
    """
    from pyramids.netcdf.ugrid import MeshDataset

    source = MeshShading(column, band=band).of_mesh(data)
    values = source.triangle_values
    if values is None:
        raise ValueError("this mesh carries no variable to read")
    return MeshDataset.from_arrays(
        data.mesh.node_x, data.mesh.node_y, source.triangles, data={"value": values}
    )


def _with_values_only(data: Any, name: str, band: int) -> Any:
    """Return one step of one variable on the part of a mesh that holds it.

    pyramids traces a variable's numbers as they are stored, so a missing face or node would be contoured as its
    no-data number, or stop the tracing as `NaN`. The faces that have a missing value, or stand on a node that has
    one, are left out instead.

    Args:
        data: The `MeshDataset`.
        name: The variable.
        band: The 1-based step of a variable with a time or layer axis.

    Returns:
        A `MeshDataset` holding that variable alone, one value per element.

    Raises:
        ValueError: when no face is left.
    """
    from pyramids.netcdf.ugrid import MeshDataset

    values = np.ma.filled(
        np.ma.asarray(data.analysis.masked_values(name), dtype="float64"), np.nan
    )
    if values.ndim > 1:
        values = values[band - 1]
    location = data.variables[name].location
    faces = np.ma.filled(data.mesh.face_node_connectivity.as_masked(), -1)
    held = np.isfinite(values)
    if location == "node":
        held = np.where(faces >= 0, held[faces], True).all(axis=1)
    # A node with no place takes its faces with it, as it does when the mesh is filled.
    placed = np.isfinite(data.mesh.node_x) & np.isfinite(data.mesh.node_y)
    held &= np.where(faces >= 0, placed[faces], True).all(axis=1)
    if not held.any():
        raise ValueError(f"no face of the mesh holds a value of {name!r}")
    return MeshDataset.from_arrays(
        data.mesh.node_x,
        data.mesh.node_y,
        faces[held],
        data={name: values if location == "node" else values[held]},
        data_locations={name: location},
    )


def _warn_no_crs(caller: str, crs: Any) -> None:
    """Say that a mesh with no CRS is drawn as given.

    Args:
        caller: The builder that draws it.
        crs: The display CRS its coordinates are taken to be in.
    """
    from loguru import logger

    logger.warning(
        f"{caller}: the mesh declares no CRS, so its coordinates are taken to be in {crs}"
    )


def draw_mesh_contours(interactive_map: Any, data: Any, layer: LayerSpec) -> Any:
    """Draw the contour lines pyramids traces on a mesh, without gridding it first.

    Args:
        interactive_map: The map being drawn.
        data: The `MeshDataset` to contour. Its first variable is the one traced.
        layer: The layer's description.

    Returns:
        A :class:`~digitalearth.interactive.render.renderer.DrawnLayer`.

    Raises:
        ValueError: when filled bands are asked for, or no level crosses the values.
    """
    from pyramids.feature import FeatureCollection

    from digitalearth.interactive.render.renderer import DrawnLayer

    props = held_props(interactive_map, layer)
    if props.get("filled"):
        raise ValueError(
            "filled=True is not available on a mesh, whose contours are traced as lines; trimesh() fills its "
            "faces by value"
        )
    band = props.get("band") or DEFAULT_BAND
    source = MeshShading(band=band).of_mesh(data)
    if source.z is None:
        raise ValueError("this mesh carries no variable to contour")
    name = value_name(source)
    interval = props.get("interval")
    levels = (
        levels_every(source.z.values, interval)
        if interval is not None
        else interactive_map._auto_levels(source, props.get("levels"))
    )
    traced = _with_values_only(data, name, band).vector.contour(levels, name)
    if traced.empty:
        low, high = np.nanmin(source.z.values), np.nanmax(source.z.values)
        raise ValueError(
            f"no contour level crosses {name!r}, whose values run from {low:g} to {high:g}"
            + (
                "; values on faces are averaged onto the nodes first, which flattens a peak"
                if source.location == "face"
                else ""
            )
        )
    if source.crs is None:
        _warn_no_crs("contours", interactive_map.crs)
        traced = traced.set_crs(interactive_map.crs, allow_override=True)
    else:
        traced = traced.set_crs(source.crs, allow_override=True)
    gdf = interactive_map._display_gdf(
        FeatureCollection(traced.rename(columns={"level": name})), method="contours"
    )
    common = dict(props.get("opts") or {})
    element = interactive_map._styled(
        interactive_map._vector_element("Contours", gdf, [name]),
        common=common or None,
        bokeh={"tools": ["hover"]},
    )
    return DrawnLayer(element=element, style=common)


class MeshMixin(_MixinBase):
    """The unstructured-mesh builder.

    A capability mixin of :class:`~digitalearth.interactive.map.InteractiveMap`: it is only ever composed into that
    map class, never instantiated or subclassed on its own.
    """

    @_skips_off_limb
    def trimesh(
        self,
        data: Any,
        *,
        value_column: str | None = None,
        values: Any = None,
        location: str = "node",
        band: int = DEFAULT_BAND,
        rasterize: Any = "auto",
        big_data_threshold: int | None = None,
        cmap: str = "viridis",
        name: str | None = None,
        visible: bool = True,
        **opts: Any,
    ) -> Self:
        """Add an unstructured triangular mesh, filled by value (parity with `Map.tripcolor`, recipe I7).

        The triangles come from one of two sources, both pyramids-fed:

        - a **UGRID mesh**, whose own faces are cut into triangles. A `MeshDataset` brings its variables and its
          CRS, so it is coloured and put in the display CRS. A bare `Mesh2d` brings only its geometry, and takes
          its colours from `values`;
        - a **point** `FeatureCollection`, triangulated locally with `matplotlib.tri`.

        Each triangle has one flat colour: its face's value, or the mean of its three nodes. A mesh with nothing
        to colour by is drawn as a wireframe. Above `big_data_threshold` triangles the mesh is rasterized: the
        mean value per pixel, or a density image when there are no values.

        Args:
            data: A `MeshDataset`, a `Mesh2d`, or a point `FeatureCollection`; reprojected through pyramids. A
                mesh that declares no CRS is taken to be in the display CRS.
            value_column: The point column, or the mesh variable, to colour by. `None` takes a `MeshDataset`'s
                first variable.
            values: Your own numbers to colour a mesh by, instead of its variables.
            location: What `values` line up with: `"node"` or `"face"`.
            band: The 1-based step to draw from a mesh variable with a time or layer axis.
            rasterize: `"auto"` (default) rasterizes above the threshold; `True`/`False` force it.
            big_data_threshold: Triangle count above which `"auto"` rasterizes; `None` (default) uses the map's
                `big_data_threshold` attribute (#250).
            cmap: Colormap name.
            name: The caller's own name for the layer, used as its id and its label; `None` (default) generates
                one from the kind, and a name already on the map is suffixed `-2`, `-3`, … (#321).
            visible: Whether the layer is drawn. `False` builds it hidden and describes it hidden (#327).
            **opts: Extra HoloViews style options applied to the element. `show_edges=True` also outlines the
                triangles; a face with more than three sides then shows the cuts inside it.

        Returns:
            The same map instance, so builder calls chain.

        Raises:
            TypeError: when `data` is a pyramids raster (#175).
            ValueError: when `values` does not match the mesh, when `value_column` names something `data` does not
                carry, or when `values` is given with points.

        Examples:
            - A mesh with a value on each face:
                ```python
                >>> import numpy as np                                            # doctest: +SKIP
                >>> from pyramids.netcdf.ugrid import MeshDataset                 # doctest: +SKIP
                >>> from digitalearth.interactive import InteractiveMap           # doctest: +SKIP
                >>> mesh = MeshDataset.from_arrays(                               # doctest: +SKIP
                ...     node_x=np.array([10.0, 11.0, 11.0, 10.0]),
                ...     node_y=np.array([50.0, 50.0, 51.0, 51.0]),
                ...     face_node_connectivity=np.array([[0, 1, 2], [0, 2, 3]]),
                ...     data={"depth": np.array([2.0, 4.0])},
                ...     epsg=4326,
                ... )
                >>> m = InteractiveMap().trimesh(mesh)                            # doctest: +SKIP
                >>> m.layers[0].dimension_values("depth").tolist()                # doctest: +SKIP
                [2.0, 4.0]

                ```
            - Colour the same mesh by something worked out from it, here the area of each face:
                ```python
                >>> m = InteractiveMap().trimesh(                                 # doctest: +SKIP
                ...     mesh, values=mesh.mesh.face_areas, location="face"
                ... )
                >>> m.layers[0].dimension_values("value").tolist()                # doctest: +SKIP
                [0.5, 0.5]

                ```
            - Triangulate scattered points and colour the triangles by a column:
                ```python
                >>> from pyramids.feature import FeatureCollection                # doctest: +SKIP
                >>> fc = FeatureCollection.read_file("tests/data/points.geojson")  # doctest: +SKIP
                >>> m = InteractiveMap().trimesh(fc, value_column="fid")          # doctest: +SKIP
                >>> [d.name for d in m.layers[0].vdims]                           # doctest: +SKIP
                ['fid']

                ```

        See Also:
            digitalearth.interactive.builders.raster.RasterMixin.contours: contour lines, of a raster or a mesh.
            digitalearth.interactive.charts.charts.mesh_quality: how the areas or shapes of the faces spread.
        """
        self._reject_raster(data, "trimesh")  # type: ignore[attr-defined]
        show_edges = bool(opts.pop("show_edges", False))
        threshold = self._resolve_big_data_threshold(
            big_data_threshold, caller="InteractiveMap.trimesh()"
        )
        # The mesh is built here because the routing decision below is made on the triangle count. The drawer
        # would build the same one again from the same data, so it is handed over for this call (review M8).
        source = self._mesh_source(
            data, MeshShading(value_column, values, location, band)
        )
        count = source.n_triangles
        shaded = value_name(source) if source.z is not None else None
        if rasterize is True or (rasterize == "auto" and count > threshold):
            from loguru import logger

            gv, _ = _require_holoviz()
            if rasterize == "auto":
                logger.info(
                    f"trimesh: {count:,} triangles exceed big_data_threshold={threshold:,} — rasterizing the mesh"
                )
            return self.rasterize(  # type: ignore[attr-defined, no-any-return]
                # Kept as the source of the layer, so it says which CRS it is in whatever the map does later.
                mesh_element(source, gv, {"crs": gv.util.process_crs(self.crs)}),
                aggregator="count" if shaded is None else "mean",
                column=shaded,
                dynamic=True,
                cmap=cmap,
                name=name,
                visible=visible,
                **opts,
            )
        self._built_mesh = (data, source)
        try:
            held: dict[str, Any] = {}
            described_opts = describe_opts(held, opts)
            return self.add_layer(
                None,
                name=name,
                visible=visible,
                kind="unstructured",
                source=data,
                held=held,
                symbology=Symbology(
                    encodings=(
                        {}
                        if shaded is None
                        else {"color": Encoding.by_field("color", shaded)}
                    ),
                    props={
                        "via": "trimesh",
                        "value_column": value_column,
                        "values": describe(
                            held,
                            "values",
                            values,
                            _written_values(values),
                        ),
                        "location": location,
                        "band": band,
                        "show_edges": show_edges,
                        "cmap": describe(held, "cmap", cmap, cmap_name(cmap)),
                        "opts": described_opts,
                    },
                ),
            )
        finally:
            # Released as soon as the layer is drawn: holding it would keep the mesh alive for as long as the
            # map, and a later draw from the description must build its own.
            self._built_mesh = None

    def _mesh_source(self, data: Any, shading: MeshShading) -> MeshSource:
        """Return the mesh to draw, in the display CRS and with the values it is coloured by.

        Args:
            data: A UGRID mesh, or points to triangulate — or a path to the points.
            shading: What to colour it by.

        Returns:
            The mesh source.
        """
        opened = _classifiable(data)
        if not (is_mesh_dataset(opened) or hasattr(opened, "fan_triangles")):
            return shading.of_points(self._display_gdf(opened, method="trimesh"))  # type: ignore[attr-defined]
        source = shading.of_mesh(opened)
        if source.crs is None:
            _warn_no_crs("trimesh", self.crs)
        return source.to_crs(self.crs)
