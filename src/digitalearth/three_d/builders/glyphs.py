"""GlyphMixin — one solid per place: columns whose height is a value, and ellipsoids that show a tensor.

:func:`stamped` is what both are built with. It repeats one small shape at every place, each with its own stretch and
direction, as array arithmetic rather than one mesh per feature.
"""

from typing import TYPE_CHECKING, Any, Self

import numpy as np

from digitalearth.base.guards import above_zero
from digitalearth.base.spec import Encoding, LayerSpec
from digitalearth.three_d.builders.vector import (
    FEATURE,
    VALUE,
    _classify_or_refuse,
    _color_encoding,
    uncoloured,
)
from digitalearth.three_d.core.layer import drawing_props
from digitalearth.three_d.core.placement import (
    SpherePlacement,
    placement_props,
    vertical_unit_scale,
)

if TYPE_CHECKING:  # pragma: no cover - resolved by the type checker, never at runtime
    import pyvista as pv

    from digitalearth.three_d.core.base import Scene3DBase as _MixinBase
else:  # at runtime the mixin stays a plain class, so the composed MRO is unchanged
    _MixinBase = object

__all__ = ["GlyphMixin", "stamped"]


def stamped(shape: Any, places: np.ndarray, frames: np.ndarray) -> "pv.PolyData":
    """Return one copy of a shape per place, each turned and stretched by its own matrix.

    Args:
        shape: The shape, around the origin.
        places: The `(N, 3)` positions.
        frames: The `(N, 3, 3)` matrices the shape's points are multiplied by.

    Returns:
        One mesh, whose cells come in place order: the first `shape.n_cells` belong to the first place.

    Examples:
        - Two unit boxes, the second twice as tall:
            ```python
            >>> import numpy as np
            >>> import pyvista as pv
            >>> from digitalearth.three_d.builders.glyphs import stamped
            >>> frames = np.array([np.eye(3), np.diag([1.0, 1.0, 2.0])])
            >>> boxes = stamped(pv.Cube(), np.array([[0.0, 0, 0], [5.0, 0, 0]]), frames)
            >>> boxes.n_cells, [round(float(v), 1) for v in boxes.bounds[4:]]
            (24, [-1.0, 1.0])

            ```
    """
    import pyvista as pv

    shape = shape.triangulate() if not shape.is_all_triangles else shape
    points = np.einsum("nij,pj->npi", frames, np.asarray(shape.points, dtype="float64"))
    points += np.asarray(places)[:, None, :]
    faces = (
        shape.regular_faces[None]
        + (np.arange(len(places)) * shape.n_points)[:, None, None]
    )
    return pv.PolyData.from_regular_faces(points.reshape(-1, 3), faces.reshape(-1, 3))


def add_stamped(
    scene: Any,
    mesh: Any,
    rows: np.ndarray,
    scalars: Any,
    style: dict[str, Any],
    props: dict[str, Any],
) -> tuple[Any, Any]:
    """Add a mesh of :func:`stamped` shapes to a scene, each coloured by its own feature.

    Args:
        scene: The scene being drawn into.
        mesh: The shapes, in the order of `rows`.
        rows: Which feature each shape belongs to.
        scalars: One value per feature to colour by, or `None` for one colour.
        style: What maps the values to colours.
        props: Forwarded to :meth:`pyvista.Plotter.add_mesh`.

    Returns:
        The `(mesh, actor)` pair.
    """
    each = mesh.n_cells // len(rows)
    mesh.cell_data[FEATURE] = np.repeat(rows, each)
    if scalars is None:
        return mesh, scene.plotter.add_mesh(uncoloured(mesh), scalars=None, **props)
    mesh.cell_data[VALUE] = np.repeat(np.asarray(scalars, dtype="float64")[rows], each)
    return mesh, scene.plotter.add_mesh(mesh, scalars=VALUE, **style, **props)


class GlyphMixin(_MixinBase):
    """Adds :meth:`columns` and :meth:`tensors` to a :class:`~digitalearth.three_d.scene3d.Scene3D`."""

    def columns(
        self,
        features: Any,
        *,
        height: float | str,
        radius: float,
        factor: float = 1.0,
        sides: int = 24,
        column: str | None = None,
        scheme: Any | None = None,
        k: int = 5,
        cmap: str = "viridis",
        drape: bool | str = False,
        offset: float | None = None,
        name: Any = None,
        visible: bool = True,
        **kwargs: Any,
    ) -> Self:
        """Stand a column at every point, as tall as its value: the bars of a 3-D bar map.

        Args:
            features: Point features. Lines and polygons get their column at a point inside them.
            height: The column holding each height, or one height for all. A feature without one is left out, and a
                negative one hangs below the ground.
            radius: How wide a column is from its middle to its edge, in metres, or in radii on a globe.
            factor: What heights are multiplied by to make metres, or radii on a globe.
            sides: How many sides a column has. 4 makes square bars.
            column: The attribute to colour by; `None` for one colour.
            scheme: How `column` is classified, as :meth:`extruded_polygons`.
            k: Number of classes for a graduated scheme.
            cmap: Colormap used when colouring by `column`.
            drape: `True` to stand them on the last terrain or mesh added, or the id of the one to follow.
            offset: How far above the ground they start.
            name: The layer's name; `None` numbers it by kind.
            visible: Whether the layer is drawn when added.
            **kwargs: Forwarded to :meth:`pyvista.Plotter.add_mesh`.

        Returns:
            This scene.

        Raises:
            ValueError: when `radius` is not positive or `sides` is below 3.

        Examples:
            - Two towns, by population:
                ```python
                >>> import geopandas as gpd
                >>> from shapely.geometry import Point
                >>> from digitalearth.three_d import Scene3D
                >>> towns = gpd.GeoDataFrame({"pop": [300, 900]}, geometry=[Point(0, 0), Point(500, 0)])
                >>> scene = Scene3D(off_screen=True)
                >>> _ = scene.columns(towns, height="pop", radius=50, name="towns")
                >>> scene.mesh_of("towns").bounds[4:]
                (0.0, 900.0)
                >>> scene.close()

                ```
        """
        if not above_zero(radius) or sides < 3:
            raise ValueError(
                f"columns() needs a radius above 0 and at least 3 sides, got radius={radius!r}, sides={sides!r}"
            )
        self._add_described_layer(
            kind="columns",
            data=features,
            name=name,
            visible=visible,
            encodings=_color_encoding(features, column, scheme, k, cmap),
            height=height,
            radius=float(radius),
            factor=float(factor),
            sides=int(sides),
            column=column,
            scheme=scheme,
            k=k,
            cmap=cmap,
            **placement_props(drape, offset),
            **kwargs,
        )
        return self

    def tensors(
        self,
        points: Any,
        tensors: Any,
        *,
        factor: float = 1.0,
        values: Any = None,
        cmap: str = "viridis",
        name: Any = None,
        visible: bool = True,
        **kwargs: Any,
    ) -> Self:
        """Draw a symmetric tensor at each point as an ellipsoid, such as a stress, strain or uncertainty.

        Each ellipsoid reaches as far along each principal direction as the size of the tensor's value there.

        Args:
            points: The `(N, 3)` positions, in the scene's coordinates.
            tensors: The `(N, 3, 3)` tensors, or their `(N, 6)` parts in the order xx, yy, zz, xy, yz, xz.
            factor: What a tensor's values are multiplied by to make lengths in the scene.
            values: What to colour by, one number per point. `None` colours by the largest principal value.
            cmap: The colormap.
            name: The layer's name; `None` numbers it by kind.
            visible: Whether the layer is drawn when added.
            **kwargs: Forwarded to :meth:`pyvista.Plotter.add_mesh`.

        Returns:
            This scene.

        Raises:
            ValueError: when the shapes do not match, or a tensor is not symmetric.

        Examples:
            - A stress three times stronger along x:
                ```python
                >>> import numpy as np
                >>> from digitalearth.three_d import Scene3D
                >>> scene = Scene3D(off_screen=True)
                >>> _ = scene.tensors([[0, 0, 0]], [np.diag([3.0, 1.0, 1.0])], name="stress")
                >>> [round(float(v)) for v in scene.mesh_of("stress").bounds]
                [-3, 3, -1, 1, -1, 1]
                >>> scene.close()

                ```
        """
        places = np.asarray(points, dtype="float64")
        matrices = _symmetric(np.asarray(tensors, dtype="float64"))
        if places.ndim != 2 or places.shape[1] != 3 or len(places) != len(matrices):
            raise ValueError(
                f"tensors() needs one tensor per (x, y, z) point, got points of shape {places.shape} and "
                f"{len(matrices)} tensors"
            )
        if values is None:
            principal = np.linalg.eigvalsh(matrices)
            largest = np.abs(principal).argmax(axis=1)
            values = principal[np.arange(len(principal)), largest]
        self._add_described_layer(
            kind="tensors",
            data=places,
            name=name,
            visible=visible,
            encodings={"color": Encoding.by_field("color", VALUE)},
            tensors=matrices,
            factor=float(factor),
            values=np.asarray(values, dtype="float64"),
            cmap=cmap,
            **kwargs,
        )
        return self


def _symmetric(tensors: np.ndarray) -> np.ndarray:
    """Return tensors as `(N, 3, 3)` matrices.

    Args:
        tensors: The matrices, or their `(N, 6)` parts in the order xx, yy, zz, xy, yz, xz.

    Raises:
        ValueError: when they are neither, or a matrix is not symmetric.
    """
    if tensors.ndim == 2 and tensors.shape[1] == 6:
        return tensors[:, [0, 3, 5, 3, 1, 4, 5, 4, 2]].reshape(-1, 3, 3)
    if tensors.ndim != 3 or tensors.shape[1:] != (3, 3):
        raise ValueError(
            f"tensors() takes (N, 3, 3) matrices or (N, 6) parts, got shape {tensors.shape}"
        )
    if not np.allclose(tensors, tensors.transpose(0, 2, 1)):
        raise ValueError("tensors() draws symmetric tensors, and one of these is not")
    return tensors


def draw_columns(scene: Any, data: Any, layer: LayerSpec) -> tuple[Any, Any] | None:
    """Stand the columns a `columns` layer describes.

    Args:
        scene: The scene being drawn into.
        data: The layer's source object: the features.
        layer: The layer's description, whose props carry the heights, the width and the colours.

    Returns:
        The `(mesh, actor)` pair, or `None` when no feature has a height and a place and the scene is not `strict`.
    """
    props = drawing_props(layer.symbology.props)
    height, radius = props.pop("height"), props.pop("radius")
    factor, sides = props.pop("factor", 1.0), props.pop("sides", 24)
    column, scheme = props.pop("column", None), props.pop("scheme", None)
    k, cmap = props.pop("k", 5), props.pop("cmap", "viridis")
    placed = scene._place(data, layer="columns")
    middles = placed.geometry.representative_point()
    xy = np.column_stack([middles.x, middles.y]).astype("float64")
    heights = (
        placed[height].to_numpy(dtype="float64", na_value=np.nan)
        if isinstance(height, str)
        else np.full(len(placed), float(height))
    ) * factor
    encoding = layer.symbology.encoding("color")
    style, scalars = _classify_or_refuse(
        placed[column].to_numpy() if column else None,
        scheme=scheme,
        k=k,
        cmap=cmap,
        pinned=props,
        scale=None if encoding is None else encoding.scale,
        caller="columns",
    )
    placement = scene.renderer.placement_for(layer)
    if not isinstance(placement, SpherePlacement):
        metres = vertical_unit_scale(scene.display_crs)
        heights, radius = heights * metres, radius * metres
    base = placement.points(xy)
    # Where a height of 1 reaches from each foot is the way up there: straight up on a map, outwards on a globe.
    up = placement.points(xy, 1.0) - base
    standing = np.isfinite(heights) & np.isfinite(base).all(axis=1) & (heights != 0)
    if not standing.any():
        scene._skip_empty("columns", "no feature has a height and a place to stand")
        return None
    base, up, heights = base[standing], up[standing], heights[standing]
    frames = (
        _upright(up)
        * np.stack([np.full(len(base), radius)] * 2 + [heights], axis=1)[:, None, :]
    )
    mesh = stamped(_unit_column(sides), base, frames)
    props.setdefault("smooth_shading", False)
    return add_stamped(scene, mesh, np.flatnonzero(standing), scalars, style, props)


def _unit_column(sides: int) -> "pv.PolyData":
    """Return a closed column of radius 1 standing on the origin, 1 high.

    Args:
        sides: How many sides it has. A square one is turned to line up with the axes and is 2 wide.
    """
    import pyvista as pv

    turn = np.pi / 4 if sides == 4 else 0.0
    reach = np.sqrt(2) if sides == 4 else 1.0
    angles = turn + np.arange(sides) * 2 * np.pi / sides
    ring = np.column_stack([np.cos(angles), np.sin(angles)]) * reach
    foot = np.column_stack([ring, np.zeros(sides)])
    points = np.vstack([foot, foot + [0, 0, 1], [[0, 0, 0], [0, 0, 1]]])
    here = np.arange(sides)
    after = (here + 1) % sides
    low, high = np.full(sides, 2 * sides), np.full(sides, 2 * sides + 1)
    faces = np.vstack(
        [
            np.column_stack([here, after, after + sides]),
            np.column_stack([here, after + sides, here + sides]),
            np.column_stack([low, after, here]),
            np.column_stack([high, here + sides, after + sides]),
        ]
    )
    return pv.PolyData.from_regular_faces(points, faces)


def _upright(up: np.ndarray) -> np.ndarray:
    """Return a frame for each way up: two level directions, then the way up, as the columns of a matrix.

    Args:
        up: The `(N, 3)` ways up, of length 1.
    """
    east = np.cross([0.0, 1.0, 0.0], up)
    length = np.linalg.norm(east, axis=1, keepdims=True)
    # At a point where up is the y axis itself, any level direction will do.
    east = np.where(length > 1e-9, east / np.maximum(length, 1e-9), [1.0, 0.0, 0.0])
    return np.stack([east, np.cross(up, east), up], axis=2)


def draw_tensors(scene: Any, data: Any, layer: LayerSpec) -> tuple[Any, Any] | None:
    """Draw the ellipsoids a `tensors` layer describes.

    Args:
        scene: The scene being drawn into.
        data: The layer's source object: the `(N, 3)` positions.
        layer: The layer's description, whose props carry the tensors and the values.

    Returns:
        The `(mesh, actor)` pair, or `None` when there are no points and the scene is not `strict`.
    """
    import pyvista as pv

    props = drawing_props(layer.symbology.props)
    tensors, factor = np.asarray(props.pop("tensors")), props.pop("factor", 1.0)
    values = np.asarray(props.pop("values"))
    if not len(tensors):
        scene._skip_empty("tensors", "there are no points")
        return None
    ball = pv.Sphere(radius=1.0, theta_resolution=20, phi_resolution=20)
    ball.clear_data()
    # A symmetric matrix turns the unit ball into the ellipsoid of its principal values.
    mesh = stamped(ball, np.asarray(data, dtype="float64"), tensors * factor)
    mesh.point_data[VALUE] = np.repeat(values, ball.n_points)
    return mesh, scene.plotter.add_mesh(mesh, scalars=VALUE, **props)
