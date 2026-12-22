"""TrajectoryMixin — paths through space: boreholes and flight tracks as tubes, and things that move along a path."""

from dataclasses import replace as with_fields
from typing import TYPE_CHECKING, Any, Self

import numpy as np

from digitalearth.base.spec import Encoding, LayerSpec
from digitalearth.three_d.builders.vector import _line_parts, _polyline
from digitalearth.three_d.core.layer import drawing_props
from digitalearth.three_d.core.placement import (
    FlatPlacement,
    placement_props,
    vertical_unit_scale,
)

if TYPE_CHECKING:  # pragma: no cover - resolved by the type checker, never at runtime
    from digitalearth.three_d.core.base import Scene3DBase as _MixinBase
else:  # at runtime the mixin stays a plain class, so the composed MRO is unchanged
    _MixinBase = object

__all__ = ["TrajectoryMixin"]

#: How thick a tube is when no radius is given, as a share of the layer's extent.
_RADIUS = 0.004
#: How many places a trail is drawn through, so it follows the ground under it.
_TRAIL_STEPS = 64


class TrajectoryMixin(_MixinBase):
    """Adds :meth:`trajectories`, :meth:`trips` and :meth:`set_time` to a
    :class:`~digitalearth.three_d.scene3d.Scene3D`."""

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

    def trips(
        self,
        features: Any,
        *,
        timestamps: str = "timestamps",
        trail_length: float = 180.0,
        time: float | None = None,
        size: float = 12.0,
        width: float = 4.0,
        color: Any = "#fd805d",
        drape: bool | str = False,
        offset: float | None = None,
        name: Any = None,
        visible: bool = True,
        **kwargs: Any,
    ) -> Self:
        """Draw things moving along their paths, each with a fading trail behind it: vehicles, vessels, animals, storms.

        The layer shows one moment. :meth:`set_time` moves it to another, which is what to call for each frame of
        :meth:`record` or of a dashboard's time slider.

        Args:
            features: Line features, one per trip.
            timestamps: The column holding when each trip passed its vertices, one number per vertex, in rising order.
            trail_length: How far back the trail reaches, in the units of the timestamps.
            time: The moment to show. `None` is the last one any trip was under way.
            size: Size of the marker at the head, in pixels.
            width: Width of the trail, in pixels.
            color: Colour of the marker and the trail.
            drape: `True` to move along the last terrain or mesh added, or the id of the one to follow.
            offset: How far above the ground to draw them: metres, or radii on a globe.
            name: The layer's name; `None` numbers it by kind.
            visible: Whether the layer is drawn when added.
            **kwargs: Forwarded to :meth:`pyvista.Plotter.add_mesh` for the trails.

        Returns:
            This scene.

        Raises:
            KeyError: when `timestamps` is not a column of the features.
            ValueError: when a trip has a different number of times than vertices.

        Examples:
            - Half way along at half time:
                ```python
                >>> import geopandas as gpd
                >>> from shapely.geometry import LineString
                >>> from digitalearth.three_d import Scene3D
                >>> bus = gpd.GeoDataFrame({"t": [[0, 60]]}, geometry=[LineString([(0, 0), (900, 0)])])
                >>> scene = Scene3D(off_screen=True)
                >>> _ = scene.trips(bus, timestamps="t", trail_length=20, time=30, name="bus")
                >>> [round(float(x)) for x in scene.mesh_of("bus").bounds[:2]]
                [150, 450]
                >>> scene.set_time(60).mesh_of("bus").bounds[1]
                900.0
                >>> scene.close()

                ```

        See Also:
            set_time: Move every trip to another moment.
        """
        self._add_described_layer(
            kind="trips",
            data=features,
            name=name,
            visible=visible,
            timestamps=timestamps,
            trail_length=float(trail_length),
            time=None if time is None else float(time),
            size=float(size),
            width=float(width),
            color=color,
            **placement_props(drape, offset),
            **kwargs,
        )
        return self

    def set_time(self, time: float) -> Self:
        """Move every :meth:`trips` layer to a moment.

        Args:
            time: The moment, in the units of the layers' timestamps.

        Returns:
            This scene.

        Examples:
            - Write a movie of a day, one frame per hour:
                ```python
                >>> from digitalearth.three_d import Scene3D
                >>> def film(scene, path):
                ...     return scene.record(range(24), path, lambda s, hour: s.set_time(hour * 3600))

                ```
        """
        layers = self._figure.layers
        for layer_id in layers.ids:
            layer = layers.get(layer_id)
            if layer.kind == "trips":
                props = {**layer.symbology.props, "time": float(time)}
                moved = with_fields(
                    layer, symbology=with_fields(layer.symbology, props=props)
                )
                layers = layers.replace(moved)
        self._change(self._figure_with(layers=layers))
        return self


def _along(
    measured: Any, count: int, column: str, asked: str = "trajectories(values="
) -> np.ndarray:
    """Return one measurement per vertex of a path.

    Args:
        measured: The path's measurements: one per vertex, or one for all of it.
        count: How many vertices the path has.
        column: Where they came from, for the refusal.
        asked: The keyword that named the column, for the refusal.

    Raises:
        ValueError: when there is another number of them.
    """
    held = np.asarray(measured, dtype="float64")
    if held.ndim == 0:
        return np.full(count, float(held))
    if held.shape != (count,):
        raise ValueError(
            f"{asked}{column!r}) needs one value per vertex; a path of {count} vertices has {held.size}"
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


def draw_trips(scene: Any, data: Any, layer: LayerSpec) -> tuple[Any, Any] | None:
    """Draw where the trips of a `trips` layer are at its moment, and the trails behind them.

    Args:
        scene: The scene being drawn into.
        data: The layer's source object: the paths.
        layer: The layer's description, whose props carry the times' column, the moment and the look.

    Returns:
        The `(trails, actor)` pair, or `None` when there are no paths and the scene is not `strict`.
    """
    import pyvista as pv

    props = drawing_props(layer.symbology.props)
    column, trail = props.pop("timestamps"), props.pop("trail_length")
    now, size = props.pop("time", None), props.pop("size")
    width, color = props.pop("width"), props.pop("color")
    placed = scene._place(data, layer="trips")
    if column not in placed.columns:
        raise KeyError(
            f"trips(): {column!r} is not a property of the features; it has {sorted(placed.columns)}"
        )
    placement = scene.renderer.placement_for(layer)
    paths = []
    for index, geometry in enumerate(placed.geometry):
        if geometry is None or geometry.is_empty:
            continue
        path = _polyline(np.vstack(list(_line_parts(geometry)))).points
        times = _along(
            placed[column].iloc[index], len(path), column, "trips(timestamps="
        )
        paths.append((np.array(path, dtype="float64"), times))
    if not paths:
        scene._skip_empty("trips", "there are no paths to follow")
        return None
    if now is None:
        now = max(times[-1] for _, times in paths)
    metres = vertical_unit_scale(scene.display_crs)
    trails, heads = [], []
    for path, times in paths:
        start, end = max(now - trail, times[0]), min(now, times[-1])
        if start > end:
            continue
        inside = times[(times > start) & (times < end)]
        moments = np.unique(
            np.concatenate([np.linspace(start, end, _TRAIL_STEPS), inside])
        )
        place = np.column_stack([np.interp(moments, times, axis) for axis in path.T])
        if isinstance(placement, FlatPlacement):
            place[:, 2] *= metres
        points = placement.points(place)
        standing = np.isfinite(points).all(axis=1)
        if standing.sum() > 1:
            line = _polyline(points[standing])
            # Full strength at the head, nothing at the far end of the trail.
            line.point_data["strength"] = np.clip(
                1.0 - (now - moments[standing]) / trail, 0.0, 1.0
            )
            trails.append(line)
        if now <= times[-1] and standing[-1]:
            heads.append(points[-1])
    solid = props.pop("opacity", 1.0)

    def _marked() -> Any:
        """Draw the markers at the heads."""
        return scene.plotter.add_points(
            np.array(heads),
            color=color,
            point_size=size,
            opacity=solid,
            render_points_as_spheres=True,
            reset_camera=False,
        )

    if not trails and heads:
        # Setting out: there is a place to be, and none to come from.
        return pv.PolyData(np.array(heads)), _marked()
    if not trails:
        # Nobody is under way. The layer stays, holding a point nobody sees, so that a later moment can show them.
        nowhere = pv.PolyData(placement.points(paths[0][0][:1]))
        return nowhere, scene.plotter.add_mesh(nowhere, opacity=0.0, color=color)
    drawn = pv.merge(trails, merge_points=False)
    if heads:
        scene.renderer.accompany(layer, _marked())
    actor = scene.plotter.add_mesh(
        drawn,
        color=color,
        line_width=width,
        opacity=np.asarray(drawn["strength"]) * solid,
        reset_camera=False,
        **props,
    )
    return drawn, actor
