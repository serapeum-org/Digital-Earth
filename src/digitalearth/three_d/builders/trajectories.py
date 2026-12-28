"""TrajectoryMixin — paths through space: flight tracks and wells as tubes, and things that move along a path."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from dataclasses import replace as with_fields
from typing import TYPE_CHECKING, Any, Self

import numpy as np

from digitalearth.base.guards import above_zero
from digitalearth.base.spec import Encoding, LayerSpec
from digitalearth.three_d.builders.glyphs import _unit_column, add_stamped, stamped
from digitalearth.three_d.builders.vector import (
    FEATURE,
    VALUE,
    _classify_or_refuse,
    _color_encoding,
    _line_parts,
    _polyline,
)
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
#: The array holding how thick a path is at each vertex, when that changes along it.
_WIDTH = "digitalearth:width"
#: How many places a trail is drawn through, so it follows the ground under it.
_TRAIL_STEPS = 64


class TrajectoryMixin(_MixinBase):
    """Adds :meth:`trajectories`, :meth:`boreholes`, :meth:`trips` and :meth:`set_time` to a
    :class:`~digitalearth.three_d.scene3d.Scene3D`."""

    def trajectories(
        self,
        features: Any,
        *,
        values: str | None = None,
        radius: float | str | None = None,
        scheme: Any | None = None,
        k: int = 5,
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
                one number for the whole path. Names, such as rock types, hold from their vertex to the next one. `None`
                draws one colour.
            radius: How thick a tube is from its middle to its edge, in metres, or the column that says so, with one
                number per vertex. `None` picks one that can be seen.
            scheme: How names are classified; `None` is `"categorical"`. Numbers are always drawn as a ramp.
            k: Number of classes for a graduated `scheme`.
            sides: How many sides a tube has.
            cmap: Colormap used when colouring by `values`.
            color: Colour of the tubes when `values` is not given.
            name: The layer's name; `None` numbers it by kind.
            visible: Whether the layer is drawn when added.
            **kwargs: Forwarded to :meth:`pyvista.Plotter.add_mesh`.

        Returns:
            This scene.

        Raises:
            KeyError: when `values` or `radius` is not a column of the features.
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
            encodings=_path_encoding(features, values, scheme, k, cmap),
            values=values,
            radius=radius
            if radius is None or isinstance(radius, str)
            else float(radius),
            scheme=scheme,
            k=k,
            sides=int(sides),
            cmap=cmap,
            color=color,
            **kwargs,
        )
        return self

    def boreholes(
        self,
        features: Any,
        *,
        top: str = "top",
        bottom: str = "bottom",
        collar: str | None = None,
        column: str | None = None,
        radius: float | str | None = None,
        factor: float = 1.0,
        sides: int = 16,
        drape: bool | str = False,
        offset: float | None = None,
        name: Any = None,
        visible: bool = True,
        **kwargs: Any,
    ) -> Self:
        """Draw straight wells from a table of what was found in them, one cylinder per layer.

        This is how a drilling log is kept: a row for each layer of each well, with its top, its bottom and what it is
        made of. For a well that bends, or a reading at every depth, use :meth:`trajectories`.

        Args:
            features: Points, one for each layer of each well, at the place of the well.
            top: The column holding where each layer begins, in metres.
            bottom: The column holding where it ends.
            collar: The column holding the height of the mouth of the well. `top` and `bottom` are then depths below it.
                Without it, or `drape`, they are heights.
            column: The column to colour by, such as a rock type.
            radius: How thick a cylinder is from its middle to its edge, in metres, or the column that says so, such as
                a grain size. `None` picks one that can be seen.
            factor: What a `radius` read from a column is multiplied by.
            sides: How many sides a cylinder has, at least 3.
            drape: `True` to measure `top` and `bottom` down from the last terrain or mesh added, or the id of the one
                to measure from.
            offset: How far above its place to draw the wells, in metres.
            name: The layer's name; `None` numbers it by kind.
            visible: Whether the layer is drawn when added.
            **kwargs: `scheme` is how `column` is classified: `"categorical"`, the default, gives each name its own
                colour, the same in every well, and `None` is a ramp over numbers. `k` is the number of classes for a
                graduated `scheme`, 5 unless given. `cmap` is the colormap, `"viridis"` unless given. The rest is
                forwarded to :meth:`pyvista.Plotter.add_mesh`.

        Returns:
            This scene.

        Raises:
            KeyError: when a named column is not one of the features'.
            ValueError: for `collar` together with `drape`, a `radius` or `factor` that is not above 0, or fewer than 3
                sides.

        Examples:
            - One well through sand and clay, its mouth at 30 m:
                ```python
                >>> import geopandas as gpd
                >>> from shapely.geometry import Point
                >>> from digitalearth.three_d import Scene3D
                >>> log = gpd.GeoDataFrame(
                ...     {"top": [0, 12], "bottom": [12, 40], "rock": ["sand", "clay"], "mouth": [30, 30]},
                ...     geometry=[Point(0, 0), Point(0, 0)],
                ... )
                >>> scene = Scene3D(off_screen=True)
                >>> _ = scene.boreholes(log, collar="mouth", column="rock", radius=1, name="log")
                >>> [float(v) for v in scene.mesh_of("log").bounds[4:]]
                [-10.0, 30.0]
                >>> scene.close()

                ```
        """
        if collar is not None and drape:
            raise ValueError(
                "boreholes() measures depths from collar= or drape=, not both: each says where the ground is"
            )
        if (
            radius is not None
            and not isinstance(radius, str)
            and not above_zero(radius)
        ):
            raise ValueError(f"boreholes(radius=) must be above 0, got {radius!r}")
        if not above_zero(factor):
            raise ValueError(f"boreholes(factor=) must be above 0, got {factor!r}")
        if sides < 3:
            raise ValueError(f"boreholes(sides=) is at least 3, got {sides!r}")
        scheme = kwargs.pop("scheme", "categorical")
        k = kwargs.pop("k", 5)
        cmap = kwargs.pop("cmap", "viridis")
        self._add_described_layer(
            kind="boreholes",
            data=features,
            name=name,
            visible=visible,
            encodings=_color_encoding(features, column, scheme, k, cmap),
            top=top,
            bottom=bottom,
            collar=collar,
            column=column,
            scheme=scheme,
            k=k,
            cmap=cmap,
            radius=radius,
            factor=float(factor),
            sides=int(sides),
            # The small lift that keeps a road in front of its terrain would only make a depth wrong.
            **placement_props(drape, 0.0 if drape and offset is None else offset),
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

        Particles that a wind or a current carries are drawn the same way. `trace_particles()` of a pyramids
        `Dataset` works out where they go through a flow that changes in time, and what it returns can be passed
        as it is.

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
            pyramids.dataset.Dataset.vector: Its `trace_particles()` works out the paths of particles.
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


def _column(placed: Any, name: str, caller: str) -> Any:
    """Return a column of features.

    Args:
        placed: The features.
        name: The column.
        caller: The verb, for the refusal.

    Raises:
        KeyError: when they have no such column.
    """
    if name not in placed.columns:
        raise KeyError(
            f"{caller}(): {name!r} is not a property of the features; it has {sorted(map(str, placed.columns))}"
        )
    return placed[name]


def _numbers(placed: Any, name: str) -> np.ndarray:
    """Return a column of a drilling log as numbers, with NaN where there is none.

    Args:
        placed: The log.
        name: The column.
    """
    held = _column(placed, name, "boreholes")
    return np.asarray(held.to_numpy(dtype="float64", na_value=np.nan))


def _log_spans(
    placed: Any, top: str, bottom: str, collar: str | None, from_ground: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Return where each layer of a log begins and ends, lowest first, in metres.

    Args:
        placed: The log.
        top: The column holding where a layer begins.
        bottom: The column holding where it ends.
        collar: The column holding the height of the mouth of the well, or `None`.
        from_ground: Whether the two are depths below the ground under the well.
    """
    ends = [_numbers(placed, top), _numbers(placed, bottom)]
    if collar is not None or from_ground:
        mouth = 0.0 if collar is None else _numbers(placed, collar)
        ends = [mouth - end for end in ends]
    return np.minimum(*ends), np.maximum(*ends)


def _log_widths(
    placed: Any, radius: Any, factor: float, sizes: Sequence[float], metres: float
) -> np.ndarray:
    """Return how thick each layer of a log is drawn, in the scene's units.

    Args:
        placed: The log.
        radius: The thickness in metres, the column that says it, or `None` for one that can be seen.
        factor: What a column is multiplied by.
        sizes: How far the log reaches along each axis, in the scene's units.
        metres: What a metre is multiplied by to draw it.
    """
    if isinstance(radius, str):
        return _numbers(placed, radius) * factor * metres
    wide = 2 * _RADIUS * float(np.linalg.norm(np.nan_to_num(sizes)))
    return np.full(len(placed), wide if radius is None else radius * metres)


def draw_boreholes(scene: Any, data: Any, layer: LayerSpec) -> tuple[Any, Any] | None:
    """Stand the cylinders a `boreholes` layer describes.

    Args:
        scene: The scene being drawn into.
        data: The layer's source object: the layers of the wells.
        layer: The layer's description, whose props name the columns.

    Returns:
        The `(mesh, actor)` pair, or `None` when no layer has a top, a bottom and a place and the scene is not `strict`.
    """
    props = drawing_props(layer.symbology.props)
    top, bottom, collar, column = (
        props.pop(key) for key in ("top", "bottom", "collar", "column")
    )
    radius, factor = props.pop("radius"), props.pop("factor")
    sides, scheme = props.pop("sides"), props.pop("scheme")
    k, cmap = props.pop("k"), props.pop("cmap")
    placed = scene._place(data, layer="boreholes")
    middles = placed.geometry.representative_point()
    xy = np.column_stack([middles.x, middles.y]).astype("float64")
    metres = vertical_unit_scale(scene.display_crs)
    ground = scene.renderer.placement_for(layer).points(xy)
    draped = bool(layer.symbology.props.get("drape"))
    low, high = (
        end * metres for end in _log_spans(placed, top, bottom, collar, draped)
    )
    tall = high - low
    reach = [*np.ptp(xy, axis=0), np.nanmax(tall, initial=0.0)] if len(xy) else [0.0]
    wide = _log_widths(placed, radius, factor, reach, metres)
    encoding = layer.symbology.encoding("color")
    held = None if column is None else _column(placed, column, "boreholes").to_numpy()
    style, scalars = _classify_or_refuse(
        held,
        scheme=scheme,
        k=k,
        cmap=cmap,
        pinned=props,
        scale=None if encoding is None else encoding.scale,
        caller="boreholes",
    )
    drawn = (tall > 0) & (wide > 0) & np.isfinite(ground).all(axis=1)
    if not drawn.any():
        scene._skip_empty("boreholes", "no layer has a top, a bottom and a place")
        return None
    foot = ground[drawn]
    foot[:, 2] += low[drawn]
    size = np.column_stack([wide, wide, tall])[drawn]
    mesh = stamped(_unit_column(sides), foot, np.eye(3)[None] * size[:, None, :])
    props.setdefault("smooth_shading", False)
    return add_stamped(scene, mesh, np.flatnonzero(drawn), scalars, style, props)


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


def _measured_lines(
    parts: Sequence[Any], measured: Mapping[str, np.ndarray], metres: float
) -> list[Any]:
    """Return the lines of one path, carrying what was measured along it.

    Args:
        parts: The vertices of each of its parts.
        measured: By name, a value for each vertex of all of them, one part after another.
        metres: What a height is multiplied by to draw it.
    """
    lines, start = [], 0
    for part in parts:
        points = np.array(_polyline(part).points)
        points[:, 2] *= metres
        # A tube cannot turn on a step of no length.
        moved = np.append(True, np.any(np.diff(points, axis=0) != 0, axis=1))
        if moved.sum() > 1:
            line = _polyline(points[moved])
            for column, values in measured.items():
                line.point_data[column] = values[start : start + len(part)][moved]
            lines.append(line)
        start += len(part)
    return lines


def _widths(placed: Any, radius: Any, index: int, count: int) -> np.ndarray:
    """Return how thick a path is at each of its vertices, in metres.

    Args:
        placed: The features.
        radius: The column that says so.
        index: Which feature the path belongs to.
        count: How many vertices it has.
    """
    held = _column(placed, radius, "trajectories").iloc[index]
    return _along(held, count, radius, "trajectories(radius=")


def _measured_path(
    placed: Any, index: int, column: str | None, radius: Any, metres: float
) -> list[Any]:
    """Return the lines of one path, with its measurements and its widths.

    Args:
        placed: The paths.
        index: Which one.
        column: The column holding the measurements, or `None`.
        radius: The column holding the widths, or anything else for none.
        metres: What a height is multiplied by to draw it.
    """
    parts = list(_line_parts(placed.geometry.iloc[index]))
    count = sum(map(len, parts))
    held = {}
    if column is not None:
        held[column] = _along(placed[column].iloc[index], count, column)
    if isinstance(radius, str):
        held[_WIDTH] = _widths(placed, radius, index, count) * metres
    return _measured_lines(parts, held, metres)


def _named_stretches(
    parts: Sequence[Any], names: Any, column: str
) -> list[tuple[Any, Any]]:
    """Return the stretches of a path that share a name, each as the name and its vertices.

    Args:
        parts: The vertices of each part of the path.
        names: One name per vertex of all of them, or one for the whole path.
        column: Where the names came from, for the refusal.

    Raises:
        ValueError: when there is another number of names than vertices.
    """
    count = sum(map(len, parts))
    one = isinstance(names, str) or np.ndim(names) == 0
    held = [names] * count if one else list(names)
    if len(held) != count:
        raise ValueError(
            f"trajectories(values={column!r}) needs one value per vertex; a path of {count} vertices has {len(held)}"
        )
    stretches, start = [], 0
    for part in parts:
        mine = held[start : start + len(part)]
        start += len(part)
        first = 0
        for i in range(1, len(part)):
            if i == len(part) - 1 or mine[i] != mine[first]:
                stretches.append((mine[first], part[first : i + 1]))
                first = i
    return stretches


def _draw_named(
    scene: Any,
    layer: LayerSpec,
    placed: Any,
    column: str,
    sides: int,
    props: dict[str, Any],
) -> tuple[Any, Any] | None:
    """Draw paths as tubes coloured by names along them.

    Args:
        scene: The scene being drawn into.
        layer: The layer.
        placed: The paths, in the scene's CRS.
        column: The column holding the names.
        sides: How many sides a tube has.
        props: The layer's remaining properties.
    """
    import pyvista as pv

    metres = vertical_unit_scale(scene.display_crs)
    radius, scheme = props.pop("radius"), props.pop("scheme")
    k, cmap = props.pop("k"), props.pop("cmap")
    if isinstance(radius, str):
        raise ValueError(
            "trajectories() takes a radius= in metres with names, which hold for a stretch and not at a vertex"
        )
    named = [
        (index, name, line)
        for index, geometry in enumerate(placed.geometry)
        if geometry is not None
        for name, stretch in _named_stretches(
            list(_line_parts(geometry)), placed[column].iloc[index], column
        )
        for line in _measured_lines([stretch], {}, metres)
    ]
    if not named:
        return None
    rows, names, lines = zip(*named, strict=True)
    paths = pv.MultiBlock(list(lines))
    thick = _extent(paths) * _RADIUS if radius is None else radius * metres
    encoding = layer.symbology.encoding("color")
    style, scalars = _classify_or_refuse(
        np.array(names, dtype=object),
        scheme=scheme or "categorical",
        k=k,
        cmap=cmap,
        pinned=props,
        scale=None if encoding is None else encoding.scale,
        caller="trajectories",
    )
    assert scalars is not None  # there is a name for every line
    tubes = []
    for index, value, line in zip(rows, scalars, lines, strict=True):
        tube = line.tube(radius=thick, n_sides=sides, capping=True)
        tube.clear_data()
        tube.cell_data[VALUE] = np.full(tube.n_cells, float(value))
        tube.cell_data[FEATURE] = np.full(tube.n_cells, index)
        tubes.append(tube)
    mesh = pv.merge(tubes, merge_points=False)
    return mesh, scene.plotter.add_mesh(mesh, scalars=VALUE, **style, **props)


def _extent(mesh: Any) -> float:
    """Return the length of the diagonal of a mesh's box.

    Args:
        mesh: The mesh, or a collection of them.
    """
    box = np.asarray(mesh.bounds).reshape(3, 2)
    return float(np.linalg.norm(box[:, 1] - box[:, 0]))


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
    column, sides = props.pop("values", None), props.pop("sides", 12)
    color = props.pop("color", None)
    placed = scene._place(data, layer="trajectories")
    if column is not None and _names_in(_column(placed, column, "trajectories")):
        drawn = _draw_named(scene, layer, placed, column, sides, props)
        if drawn is None:
            scene._skip_empty("trajectories", "there are no paths to draw")
        return drawn
    radius, cmap = props.pop("radius", None), props.pop("cmap", "viridis")
    props.pop("scheme", None)
    props.pop("k", None)
    metres = vertical_unit_scale(scene.display_crs)
    lines = [
        line
        for index, geometry in enumerate(placed.geometry)
        if geometry is not None
        for line in _measured_path(placed, index, column, radius, metres)
    ]
    if not lines:
        scene._skip_empty("trajectories", "there are no paths to draw")
        return None
    paths = pv.merge(lines, merge_points=False).extract_surface(
        algorithm="dataset_surface"
    )
    if isinstance(radius, str):
        tubes = paths.tube(scalars=_WIDTH, absolute=True, n_sides=sides)
    else:
        thick = paths.length * _RADIUS if radius is None else radius * metres
        tubes = paths.tube(radius=thick, n_sides=sides)
    tubes.clear_cell_data()
    tubes.point_data.pop(_WIDTH, None)
    if column is None:
        if color is not None:
            props["color"] = color
        return tubes, scene.plotter.add_mesh(tubes, scalars=None, **props)
    return tubes, scene.plotter.add_mesh(tubes, scalars=column, cmap=cmap, **props)


def _names_in(held: Any) -> list[Any]:
    """Return the names a column holds, alone or in sequences, and nothing for a column of numbers.

    Args:
        held: The column.
    """
    return [name for cell in held for name in np.ravel(cell) if isinstance(name, str)]


def _path_encoding(
    features: Any, values: str | None, scheme: Any, k: int, cmap: Any
) -> dict[str, Encoding] | None:
    """Return what paths are coloured by, with the classes of a column of names, which a legend lists.

    Args:
        features: The paths.
        values: The column, or `None` for one colour.
        scheme: How names are classified, or `None`.
        k: How many classes a graduated scheme cuts.
        cmap: The colormap.
    """
    from digitalearth.three_d.legends.legend import color_scale

    if values is None:
        return None
    # A column that is not there is refused by the drawer, which can name the ones that are.
    names = (
        _names_in(features[values])
        if values in getattr(features, "columns", ())
        else []
    )
    scale = None
    if names:
        scale = color_scale(
            np.array(names, dtype=object),
            scheme=scheme or "categorical",
            k=k,
            cmap=cmap,
        )
    return {"color": Encoding.by_field("color", values, scale=scale)}


@dataclass(frozen=True)
class _Trip:
    """One path and when it was where.

    Attributes:
        path: Its `(N, 3)` vertices.
        times: The moment at each of them.
    """

    path: np.ndarray
    times: np.ndarray

    @classmethod
    def along(cls, geometry: Any, times: Any, column: str) -> "_Trip":
        """Read a trip off a feature.

        Args:
            geometry: The feature's line.
            times: What its `column` holds.
            column: The column of times, for the refusal.
        """
        path = _polyline(np.vstack(list(_line_parts(geometry)))).points
        held = _along(times, len(path), column, "trips(timestamps=")
        return cls(np.array(path, dtype="float64"), held)

    def at(
        self, now: float, trail: float, placement: Any, metres: float
    ) -> tuple[Any, np.ndarray | None]:
        """Return the trail behind the trip at a moment, and where it is.

        Args:
            now: The moment.
            trail: How long before it the trail starts.
            placement: How the scene lays the path.
            metres: What a height is multiplied by first.

        Returns:
            The trail's line, with its `strength` from 0 to 1, and the place. Either is `None` when there is none.
        """
        start, end = max(now - trail, self.times[0]), min(now, self.times[-1])
        if start > end:
            return None, None
        inside = self.times[(self.times > start) & (self.times < end)]
        moments = np.unique(
            np.concatenate([np.linspace(start, end, _TRAIL_STEPS), inside])
        )
        place = np.column_stack(
            [np.interp(moments, self.times, axis) for axis in self.path.T]
        )
        place[:, 2] *= metres
        points = placement.points(place)
        standing = np.isfinite(points).all(axis=1)
        line = None
        if standing.sum() > 1:
            line = _polyline(points[standing])
            # Full strength at the head, nothing at the far end of the trail.
            line.point_data["strength"] = np.clip(
                1.0 - (now - moments[standing]) / trail, 0.0, 1.0
            )
        return line, points[-1] if now <= self.times[-1] and standing[-1] else None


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
    trips = [
        _Trip.along(geometry, moments, column)
        for geometry, moments in zip(placed.geometry, placed[column], strict=True)
        if geometry is not None and not geometry.is_empty
    ]
    if not trips:
        scene._skip_empty("trips", "there are no paths to follow")
        return None
    if now is None:
        now = max(trip.times[-1] for trip in trips)
    # On a globe and on a terrain, the placement turns metres into the scene's own units.
    flat = isinstance(placement, FlatPlacement)
    metres = vertical_unit_scale(scene.display_crs) if flat else 1.0
    trails, heads = [], []
    for trip in trips:
        line, head = trip.at(now, trail, placement, metres)
        trails += [] if line is None else [line]
        heads += [] if head is None else [head]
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
        nowhere = pv.PolyData(placement.points(trips[0].path[:1]))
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
