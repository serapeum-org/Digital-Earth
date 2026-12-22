"""TrajectoryMixin — paths through space drawn as tubes: boreholes, flight tracks, dives."""

from typing import TYPE_CHECKING, Any, Self

import numpy as np

from digitalearth.base.spec import Encoding, LayerSpec
from digitalearth.three_d.builders.vector import _line_parts, _polyline
from digitalearth.three_d.core.layer import drawing_props
from digitalearth.three_d.core.placement import vertical_unit_scale

if TYPE_CHECKING:  # pragma: no cover - resolved by the type checker, never at runtime
    from digitalearth.three_d.core.base import Scene3DBase as _MixinBase
else:  # at runtime the mixin stays a plain class, so the composed MRO is unchanged
    _MixinBase = object

__all__ = ["TrajectoryMixin"]

#: How thick a tube is when no radius is given, as a share of the layer's extent.
_RADIUS = 0.004


class TrajectoryMixin(_MixinBase):
    """Adds :meth:`trajectories` to a :class:`~digitalearth.three_d.scene3d.Scene3D`."""

    def trajectories(
        self,
        features: Any,
        *,
        values: str | None = None,
        radius: float | None = None,
        sides: int = 12,
        cmap: str = "viridis",
        color: Any = None,
        name: Any = None,
        visible: bool = True,
        **kwargs: Any,
    ) -> Self:
        """Draw 3-D paths as tubes, coloured by what was measured along them.

        Args:
            features: Line features whose vertices carry a height in metres, such as a borehole's or an aircraft's.
            values: The column holding the measurements: a sequence with one number per vertex, such as a well log, or
                one number for the whole path. `None` draws one colour.
            radius: How thick a tube is from its middle to its edge, in metres. `None` picks one that can be seen.
            sides: How many sides a tube has.
            cmap: Colormap used when colouring by `values`.
            color: Colour of the tubes when `values` is not given.
            name: The layer's name; `None` numbers it by kind.
            visible: Whether the layer is drawn when added.
            **kwargs: Forwarded to :meth:`pyvista.Plotter.add_mesh`.

        Returns:
            This scene.

        Raises:
            KeyError: when `values` is not a column of the features.
            ValueError: when a path has a different number of measurements than vertices.

        Examples:
            - A borehole with a reading at each depth:
                ```python
                >>> import geopandas as gpd
                >>> from shapely.geometry import LineString
                >>> from digitalearth.three_d import Scene3D
                >>> hole = LineString([(0, 0, 0), (0, 0, -50), (10, 0, -120)])
                >>> wells = gpd.GeoDataFrame({"gamma": [[20.0, 80.0, 45.0]]}, geometry=[hole])
                >>> scene = Scene3D(off_screen=True)
                >>> _ = scene.trajectories(wells, values="gamma", radius=2, name="wells")
                >>> [float(v) for v in scene.mesh_of("wells").get_data_range("gamma")]
                [20.0, 80.0]
                >>> scene.close()

                ```
        """
        self._add_described_layer(
            kind="trajectories",
            data=features,
            name=name,
            visible=visible,
            encodings=None
            if values is None
            else {"color": Encoding.by_field("color", values)},
            values=values,
            radius=None if radius is None else float(radius),
            sides=int(sides),
            cmap=cmap,
            color=color,
            **kwargs,
        )
        return self


def _along(measured: Any, count: int, column: str) -> np.ndarray:
    """Return one measurement per vertex of a path.

    Args:
        measured: The path's measurements: one per vertex, or one for all of it.
        count: How many vertices the path has.
        column: Where they came from, for the refusal.

    Raises:
        ValueError: when there is another number of them.
    """
    held = np.asarray(measured, dtype="float64")
    if held.ndim == 0:
        return np.full(count, float(held))
    if held.shape != (count,):
        raise ValueError(
            f"trajectories(values={column!r}) needs one value per vertex; a path of {count} vertices has {held.size}"
        )
    return held


def draw_trajectories(
    scene: Any, data: Any, layer: LayerSpec
) -> tuple[Any, Any] | None:
    """Draw the tubes a `trajectories` layer describes.

    Args:
        scene: The scene being drawn into.
        data: The layer's source object: the paths.
        layer: The layer's description, whose props carry the measurements' column and the thickness.

    Returns:
        The `(mesh, actor)` pair, or `None` when there are no paths and the scene is not `strict`.
    """
    import pyvista as pv

    props = drawing_props(layer.symbology.props)
    column, radius = props.pop("values", None), props.pop("radius", None)
    sides, cmap = props.pop("sides", 12), props.pop("cmap", "viridis")
    color = props.pop("color", None)
    placed = scene._place(data, layer="trajectories")
    if column is not None and column not in placed.columns:
        raise KeyError(
            f"trajectories(): {column!r} is not a property of the features; it has {sorted(placed.columns)}"
        )
    metres = vertical_unit_scale(scene.display_crs)
    lines = []
    for index, geometry in enumerate(placed.geometry):
        parts = [] if geometry is None else list(_line_parts(geometry))
        vertices = sum(map(len, parts))
        measured = (
            None
            if column is None or not parts
            else _along(placed[column].iloc[index], vertices, column)
        )
        start = 0
        for part in parts:
            line = _polyline(part)
            line.points[:, 2] *= metres
            if measured is not None:
                line.point_data[column] = measured[start : start + len(part)]
            start += len(part)
            # A tube cannot turn on a step of no length.
            moved = np.append(True, np.any(np.diff(line.points, axis=0) != 0, axis=1))
            if moved.sum() > 1:
                kept = _polyline(np.asarray(line.points)[moved])
                if measured is not None:
                    kept.point_data[column] = np.asarray(line[column])[moved]
                lines.append(kept)
    if not lines:
        scene._skip_empty("trajectories", "there are no paths to draw")
        return None
    paths = pv.merge(lines, merge_points=False)
    thick = paths.length * _RADIUS if radius is None else radius * metres
    tubes = paths.extract_surface(algorithm="dataset_surface").tube(
        radius=thick, n_sides=sides
    )
    tubes.clear_cell_data()
    if column is None:
        if color is not None:
            props["color"] = color
        return tubes, scene.plotter.add_mesh(tubes, scalars=None, **props)
    return tubes, scene.plotter.add_mesh(tubes, scalars=column, cmap=cmap, **props)
