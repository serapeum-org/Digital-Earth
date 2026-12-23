"""MeasureMixin — distances, angles and profiles, asked for in code or drawn on the scene.

What is on the screen is stretched: heights are exaggerated, and on a geographic map metres are drawn as degrees. Every
answer here is given in metres of ground with both undone, and pyramids does the part that depends on the shape of the
earth.
"""

import math
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Self

import numpy as np

from digitalearth.base.crs import is_geographic
from digitalearth.base.guards import above_zero
from digitalearth.base.map_path import MapPath
from digitalearth.base.measure import Measurement
from digitalearth.base.profile import Profile
from digitalearth.base.spec.bounds import same_crs
from digitalearth.three_d.core.placement import DrapePlacement, vertical_unit_scale

if TYPE_CHECKING:  # pragma: no cover - resolved by the type checker, never at runtime
    from digitalearth.three_d.core.base import Scene3DBase as _MixinBase
else:  # at runtime the mixin stays a plain class, so the composed MRO is unchanged
    _MixinBase = object

__all__ = ["MeasureMixin"]

#: The names of what the measuring tools draw, so each new measurement replaces the last.
_LINE, _LABEL = "digitalearth_measure_line", "digitalearth_measure_label"

#: A depth offset large enough to draw a line over everything, in VTK's units.
_ON_TOP = -66_000


class MeasureMixin(_MixinBase):
    """Adds :meth:`measure`, :meth:`measure_angle` and :meth:`profile`, and the tools that draw them."""

    def measure(self, a: Any, b: Any, *, crs: Any = 4326) -> Measurement:
        """Measure from one place to another.

        Args:
            a: The first place, as `(lon, lat)` or `(lon, lat, height in metres)`. Without a height it is on the ground.
            b: The second.
            crs: What their coordinates are in.

        Returns:
            The ground distance, the climb, the straight line and the bearing.

        Raises:
            ValueError: when a place is nowhere in the scene's CRS.

        Examples:
            - A degree of latitude:
                ```python
                >>> from digitalearth.three_d import Scene3D
                >>> scene = Scene3D(off_screen=True)
                >>> measured = scene.measure((5, 50), (5, 51))
                >>> round(measured.distance / 1000, 1), measured.bearing
                (111.2, 0.0)
                >>> scene.close()

                ```
        """
        return _between(self, a, b, crs)

    def measure_angle(self, a: Any, b: Any, c: Any, *, crs: Any = 4326) -> float:
        """Measure the angle at `b` between the straight lines to `a` and to `c`.

        Args:
            a: The place one line leads to, as :meth:`measure` takes it.
            b: The place the angle is at.
            c: The place the other line leads to.
            crs: What their coordinates are in.

        Returns:
            The angle, in degrees.

        Raises:
            ValueError: when `a` or `c` is the same place as `b`.

        Examples:
            - A right angle on a projected map:
                ```python
                >>> from digitalearth.three_d import Scene3D
                >>> scene = Scene3D(off_screen=True, crs=32631)
                >>> round(scene.measure_angle((5e5, 5e6), (5e5, 5.001e6), (5.02e5, 5.001e6), crs=32631), 1)
                90.0
                >>> scene.close()

                ```
        """
        lines = []
        for end in (a, c):
            to = _between(self, b, end, crs)
            if not above_zero(to.slope_distance):
                raise ValueError("measure_angle() needs three different places")
            turn = math.radians(to.bearing)
            lines.append(
                np.array(
                    [
                        to.distance * math.sin(turn),
                        to.distance * math.cos(turn),
                        to.rise,
                    ]
                )
                / to.slope_distance
            )
        return math.degrees(math.acos(min(max(float(lines[0] @ lines[1]), -1.0), 1.0)))

    def enable_measuring(
        self, callback: Callable[[Measurement], Any] | None = None, **kwargs: Any
    ) -> Self:
        """Let the viewer measure with two clicks: the line and its length are drawn on the scene.

        Args:
            callback: Called with each :class:`~digitalearth.base.measure.Measurement`.
            **kwargs: Forwarded to :meth:`pyvista.Plotter.enable_point_picking`, such as `left_clicking=True`. Without
                it a right click, or the P key, picks a point.

        Returns:
            This scene.
        """
        clicked: list[np.ndarray] = []

        def _picked(point: Any) -> None:
            if len(clicked) == 2:
                clicked.clear()
            clicked.append(np.array(point, dtype="float64"))
            if len(clicked) == 2:
                start, end = (_on_map(self, spot) for spot in clicked)
                measured = _measured(start, end, self.display_crs)
                _show_measurement(self, clicked, str(measured))
                if callback is not None:
                    callback(measured)

        kwargs.setdefault("show_message", "Click two places to measure between them")
        self.plotter.enable_point_picking(_picked, picker="cell", **kwargs)
        return self

    def profile(
        self,
        layer_id: str,
        line: Any,
        *,
        n: int = 200,
        line_crs: Any = None,
        height: float | None = None,
    ) -> Profile:
        """Read a layer's values along a line.

        A raster is read by pyramids, from the data. A volume is read as it is drawn, along a line through it. Any other
        surface is read as it is drawn, which gives its heights.

        Args:
            layer_id: The layer to read, such as a terrain.
            line: `(N, 2)` coordinates, or a `FeatureCollection` whose first feature is the line. Through a volume the
                coordinates can have a height in metres too, which lets the line climb, or go straight down a well.
            n: How many places to read.
            line_crs: What the coordinates are in, when the line does not say. `None` is the scene's CRS.
            height: How high to read a volume, in metres, for a line without heights. `None` is the middle of it.

        Returns:
            The values against distance. Pass it to :meth:`chart` to show it.

        Raises:
            KeyError: when no layer has that id.
            ValueError: when the layer has no surface to read.

        Examples:
            - Up a slope:
                ```python
                >>> import numpy as np
                >>> from digitalearth.three_d import Scene3D
                >>> scene = Scene3D(off_screen=True)
                >>> _ = scene.terrain(np.tile(np.arange(9.0), (5, 1)), name="hill")
                >>> walk = scene.profile("hill", [(1, 2), (7, 2)], n=4)
                >>> [round(float(v), 3) for v in walk.values], walk.climb
                ([1.0, 3.0, 5.0, 7.0], 6.0)
                >>> scene.close()

                ```
        """
        from digitalearth.three_d.builders.volume import (
            _transect_coords,
            reprojected_path,
        )

        mesh = self.mesh_of(layer_id)
        coords, crs = _transect_coords(line, line_crs, "profile")
        layer = self.get_layer(layer_id)
        source = self.renderer.source_of(layer_id)
        analysis = getattr(source, "analysis", None)
        if hasattr(analysis, "transect") and source.epsg is not None:
            return _raster_profile(self, source, layer, coords, crs, n)
        if layer.kind == "volume" and mesh is not None:
            return _volume_profile(self, mesh, layer_id, coords, crs, n, height)
        if mesh is None or getattr(mesh, "area", 0.0) <= 0:
            raise ValueError(f"layer {layer_id!r} has no surface to read a profile off")
        path = reprojected_path(self, coords, crs)
        return _drawn_profile(self, mesh, layer_id, path, n)

    def enable_profile(
        self,
        layer_id: str,
        callback: Callable[[Profile], Any] | None = None,
        *,
        n: int = 200,
        chart: bool = True,
        **kwargs: Any,
    ) -> Self:
        """Let the viewer draw a line and see a layer's profile along it.

        Args:
            layer_id: The layer to read, as :meth:`profile`.
            callback: Called with the :class:`~digitalearth.base.profile.Profile` after each click from the second on.
            n: How many places to read.
            chart: Whether to show the profile in a corner of the scene.
            **kwargs: Forwarded to :meth:`pyvista.Plotter.enable_path_picking`.

        Returns:
            This scene.

        Raises:
            KeyError: when no layer has that id.
        """
        self.get_layer(layer_id)
        scene: Any = self

        def _drawn(path: Any) -> None:
            corners = np.array([_on_map(self, point)[:2] for point in path.points])
            if len(corners) < 2:
                return
            read = self.profile(layer_id, corners, n=n)
            if chart:
                scene.chart(read)
            if callback is not None:
                callback(read)

        kwargs.setdefault("show_message", "Click along a line to see its profile")
        self.plotter.enable_path_picking(_drawn, **kwargs)
        return self


def _between(scene: Any, a: Any, b: Any, crs: Any) -> Measurement:
    """Return the measurement between two places given by a caller.

    Args:
        scene: The scene.
        a: The first, as `(x, y)` or `(x, y, height in metres)`.
        b: The second.
        crs: What their coordinates are in.
    """
    ends = []
    for place in (a, b):
        x, y = _in_scene(scene, place[0], place[1], crs)
        height = place[2] if len(place) > 2 else _ground(scene, x, y)
        ends.append((x, y, float(height)))
    own = scene.display_crs if scene.display_crs is not None else crs
    return _measured(ends[0], ends[1], own)


def _in_scene(scene: Any, x: float, y: float, crs: Any) -> tuple[float, float]:
    """Return a place in the scene's CRS.

    Args:
        scene: The scene.
        x: The place, in `crs`.
        y: The place, in `crs`.
        crs: What it is in.

    Raises:
        ValueError: when the scene's CRS does not reach it.
    """
    from digitalearth.three_d.decoration.decoration import _display_point

    place = _display_point(scene, float(x), float(y), crs)
    if place is None:
        raise ValueError(f"({x}, {y}) is nowhere in the scene's CRS")
    return place


def _ground(scene: Any, x: float, y: float) -> float:
    """Return how high the ground is at a place, in metres.

    Args:
        scene: The scene.
        x: The place, in the scene's CRS.
        y: The place, in the scene's CRS.
    """
    if scene.renderer.on_globe:
        return 0.0
    shown = scene.renderer.ground_height(x, y)
    return float(
        shown / scene.vertical_exaggeration / vertical_unit_scale(scene.display_crs)
    )


def _on_map(scene: Any, point: Any) -> tuple[float, float, float]:
    """Return where a point of the scene is on the map: its coordinates, and its height in metres.

    Args:
        scene: The scene.
        point: The point, before the vertical exaggeration, as PyVista's pickers give it.
    """
    x, y, z = (float(v) for v in point)
    if scene.renderer.on_globe:
        level = math.hypot(x, y)
        return math.degrees(math.atan2(y, x)), math.degrees(math.atan2(z, level)), 0.0
    return x, y, z / vertical_unit_scale(scene.display_crs)


def _measured(
    a: tuple[float, float, float], b: tuple[float, float, float], crs: Any
) -> Measurement:
    """Return the measurement between two places on the map.

    Args:
        a: The first, as `(x, y, height in metres)`.
        b: The second.
        crs: What x and y are in. `None` takes them for metres.
    """
    distance = math.hypot(b[0] - a[0], b[1] - a[1])
    bearing = math.degrees(math.atan2(b[0] - a[0], b[1] - a[1]))
    if crs is not None:
        lon, lat = _degrees([a[0], b[0]], [a[1], b[1]], crs)
        from pyramids.base.geodesy import geodesic_distance

        distance = float(geodesic_distance(lon[0], lat[0], lon[1], lat[1], crs=crs))
        north0, north1, east = np.radians([lat[0], lat[1], lon[1] - lon[0]])
        bearing = math.degrees(
            math.atan2(
                math.sin(east) * math.cos(north1),
                math.cos(north0) * math.sin(north1)
                - math.sin(north0) * math.cos(north1) * math.cos(east),
            )
        )
    return Measurement(a, b, distance, b[2] - a[2], bearing % 360.0)


def _degrees(xs: Any, ys: Any, crs: Any) -> tuple[Any, Any]:
    """Return coordinates as longitudes and latitudes.

    Args:
        xs: The x coordinates.
        ys: The y coordinates.
        crs: What they are in.
    """
    if is_geographic(crs):
        return xs, ys
    from pyramids.base.crs import reproject_coordinates

    # Rounded to 6 decimals, as it is by default, a degree is only good to a tenth of a metre.
    lon, lat = reproject_coordinates(
        list(xs), list(ys), from_crs=crs, to_crs=4326, precision=None
    )
    return lon, lat


def _show_measurement(scene: Any, points: list[np.ndarray], text: str) -> None:
    """Draw a measured line and what it came to, in place of the last one.

    Args:
        scene: The scene.
        points: The two ends, before the vertical exaggeration.
        text: What to write.
    """
    import pyvista as pv

    plotter = scene.plotter
    line = plotter.add_mesh(
        pv.Line(*points),
        color="red",
        line_width=3,
        name=_LINE,
        pickable=False,
        reset_camera=False,
    )
    # The straight line runs through any hill between its ends, and is drawn over it all the same.
    line.mapper.SetResolveCoincidentTopologyToPolygonOffset()
    line.mapper.SetRelativeCoincidentTopologyLineOffsetParameters(0, _ON_TOP)
    middle = (points[0] + points[1]) / 2 * [1.0, 1.0, scene.vertical_exaggeration]
    plotter.add_point_labels(
        middle[None],
        [text],
        name=_LABEL,
        always_visible=True,
        show_points=False,
        font_size=12,
        reset_camera=False,
    )


def _raster_profile(
    scene: Any, source: Any, layer: Any, coords: np.ndarray, crs: Any, n: int
) -> Profile:
    """Read a raster along a line, through pyramids.

    Args:
        scene: The scene, whose CRS the line is in when it does not say.
        source: The raster.
        layer: The layer that draws it, whose selection names the band.
        coords: The line's corners.
        crs: What they are in, or `None`.
        n: How many places to read.
    """
    import pandas as pd

    held = crs if crs is not None else scene.display_crs
    corners = coords[:, :2]
    if held is not None and not same_crs(held, source.epsg):
        from pyramids.base.crs import reproject_coordinates

        corners = np.column_stack(
            reproject_coordinates(
                list(corners[:, 0]),
                list(corners[:, 1]),
                from_crs=held,
                to_crs=source.epsg,
                precision=None,
            )
        )
    points = MapPath(corners).at(np.linspace(0, 1, n))
    band = layer.selection.band[0] - 1 if layer.selection.band else 0
    read = source.analysis.sample(
        pd.DataFrame({"x": points[:, 0], "y": points[:, 1]}), bands=band, masked=True
    )
    values = np.ma.asarray(read, dtype="float64").filled(np.nan)
    missing = source.no_data_value[band]
    if missing is not None:
        values = np.where(np.isclose(values, float(missing)), np.nan, values)
    return Profile(_walked(points, source.epsg), values, points, layer.id)


def _drawn_profile(
    scene: Any, mesh: Any, name: str, path: np.ndarray, n: int
) -> Profile:
    """Read the heights of a drawn surface along a line, in metres.

    Args:
        scene: The scene.
        mesh: The surface.
        name: The layer's id.
        path: The line's corners, in the scene's CRS.
        n: How many places to read.
    """
    points = MapPath(path).at(np.linspace(0, 1, n))
    heights = DrapePlacement.on(mesh, 0.0).points(points)[:, 2]
    crs = scene.display_crs
    return Profile(
        _walked(points, crs), heights / vertical_unit_scale(crs), points, name
    )


def _volume_profile(
    scene: Any,
    mesh: Any,
    name: str,
    coords: np.ndarray,
    crs: Any,
    n: int,
    height: float | None,
) -> Profile:
    """Read a cube along a line through it.

    Args:
        scene: The scene.
        mesh: The cube as it is drawn.
        name: The layer's id.
        coords: The line's corners, with heights in metres where they have them.
        crs: What the corners are in, or `None`.
        n: How many places to read.
        height: The height of a line without any, in metres, or `None` for the middle of the cube.
    """
    import pyvista as pv

    from digitalearth.three_d.builders.volume import reprojected_path

    metres = vertical_unit_scale(scene.display_crs)
    if height is None and coords.shape[1] > 2:
        heights = coords[:, 2] * metres
    else:
        level = mesh.center[2] if height is None else height * metres
        heights = np.full(len(coords), level)
    corners = np.column_stack([reprojected_path(scene, coords, crs), heights])
    steps = np.linalg.norm(np.diff(corners, axis=0), axis=1)
    share = np.concatenate([[0.0], np.cumsum(steps)]) / (steps.sum() or 1.0)
    points = np.column_stack(
        [np.interp(np.linspace(0, 1, n), share, axis) for axis in corners.T]
    )
    found = pv.PolyData(points).sample(mesh)
    values = np.where(
        np.asarray(found["vtkValidPointMask"], dtype=bool),
        np.asarray(found[mesh.active_scalars_name], dtype="float64"),
        np.nan,
    )
    along = np.diff(_walked(points[:, :2], scene.display_crs))
    climbed = np.diff(points[:, 2]) / metres
    distance = np.concatenate([[0.0], np.cumsum(np.hypot(along, climbed))])
    return Profile(distance, values, points[:, :2], name)


def _walked(points: np.ndarray, crs: Any) -> np.ndarray:
    """Return how far each point of a line is from its start, in metres of ground.

    Args:
        points: The `(N, 2)` points, in order.
        crs: What they are in. `None` takes them for metres.
    """
    if crs is None:
        steps = np.hypot(*np.diff(points, axis=0).T)
    else:
        from pyramids.base.geodesy import geodesic_distance

        lon, lat = (np.asarray(v) for v in _degrees(points[:, 0], points[:, 1], crs))
        steps = geodesic_distance(lon[:-1], lat[:-1], lon[1:], lat[1:], crs=crs)
    return np.concatenate([[0.0], np.cumsum(steps)])
