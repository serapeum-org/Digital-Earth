"""FlowMixin — a flow through a cube: the lines it follows, and arrows on slices of it.

Both read the flow through :class:`~digitalearth.three_d.builders.cubes.FieldCube`, one component at a time, so it lies
on the map where a volume of the same data does. On a geographic map its metres per second are turned into degrees at
each latitude, so that a line runs the way the flow does.
"""

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Self

import numpy as np

from digitalearth.base.crs import is_geographic
from digitalearth.base.guards import above_zero
from digitalearth.base.spec import Encoding, LayerSpec
from digitalearth.three_d.builders.cubes import FieldCube, written_levels
from digitalearth.three_d.builders.sections import cut_planes, written_cuts
from digitalearth.three_d.builders.vector import GLYPHS, VECTORS, glyph_shape
from digitalearth.three_d.core.layer import drawing_props
from digitalearth.three_d.core.placement import vertical_unit_scale

if TYPE_CHECKING:  # pragma: no cover - resolved by the type checker, never at runtime
    from digitalearth.three_d.core.base import Scene3DBase as _MixinBase
else:  # at runtime the mixin stays a plain class, so the composed MRO is unchanged
    _MixinBase = object

__all__ = ["FlowMixin"]

#: The scalar name the speed is stored under for colouring.
_SPEED = "speed"
#: How to follow a flow, in shares of a cell. With VTK's own longer steps a line ends up to half a cell before the edge
#: of the field, and in a field with holes it may not be begun at all.
_SHORT_STEPS: dict[str, Any] = {
    "initial_step_length": 0.1,
    "max_step_length": 0.1,
    "step_unit": "cl",
    "max_steps": 20_000,
}
#: What the arrows of a slice are placed by.
_PLACE = "place"


class FlowMixin(_MixinBase):
    """Adds :meth:`streamlines` and :meth:`vector_slices` to a :class:`~digitalearth.three_d.scene3d.Scene3D`."""

    def streamlines(
        self,
        field: Any,
        *,
        name: Any = None,
        n_points: int = 100,
        source_center: tuple[float, float, float] | None = None,
        source_radius: float | None = None,
        seeds: Any = None,
        max_length: float | None = None,
        tube_radius: float | None = None,
        cmap: str = "viridis",
        origin: tuple[float | None, ...] | None = None,
        spacing: tuple[float | None, ...] | None = None,
        levels: Any = None,
        **kwargs: Any,
    ) -> Any:
        """Trace streamlines through a 3-D vector field and register them as one layer.

        Flow visualization: the paths a massless particle would follow from some starting places, coloured by speed.
        This is the 3-D counterpart of a 2-D streamplot, distinct from :meth:`vectors`, which draws a fixed arrow at
        each sample rather than following the flow.

        Args:
            field: A `(nz, ny, nx, 3)` array of `(u, v, w)` vectors, in the `(level, y, x)` axis order the volume
                builders use, or its parts as a tuple `(u, v, w)`: three cubes, such as pyramids `DatasetCollection`
                objects, which say where they are on the map. `w` may be `None` for a flow without a vertical part. A
                missing value stops a line.
            name: The layer's name; `None` numbers it by kind.
            n_points: How many lines to start, from random places in a ball.
            source_center: World `(x, y, z)` centre of the ball; `None` uses the grid's centre.
            source_radius: Radius of the ball; `None` uses a quarter of the grid's diagonal.
            seeds: Where to start instead of the ball: `(N, 3)` places, with heights in metres, or a PyVista mesh, one
                line from each of its points. `pyvista.Line` and `pyvista.Plane` make rows and grids of them.
            max_length: Longest a line may be; `None` lets VTK choose from the grid size.
            tube_radius: Draw each line as a tube of this radius (world units); `None` draws one-pixel lines.
            cmap: Colormap for the speed.
            origin: World `(x, y, z)` of the cube's south-west-bottom corner, as :meth:`volume`.
            spacing: World size `(dx, dy, dz)` of a cell, as :meth:`volume`.
            levels: Where the levels are, in metres, when they are not evenly spaced, as :meth:`volume`.
            **kwargs: Forwarded to :meth:`pyvista.Plotter.add_mesh`.

        Returns:
            The registered :class:`pyvista.Actor` for the lines, or `None` when nothing flows from the starting places
            (see `strict` on :class:`~digitalearth.three_d.core.base.Scene3DBase`).

        Raises:
            ValueError: when the field is neither a `(nz, ny, nx, 3)` array nor parts of one shape, or for `seeds` that
                are not places with a height, or are given with a ball. Also, only under `strict=True`,
                :class:`~digitalearth.base.crs.OffLimbError` when nothing flowed.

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
            - On the map, from three places:
                ```python
                >>> import numpy as np
                >>> from digitalearth.three_d import Scene3D
                >>> wind = np.zeros((3, 5, 6, 3))
                >>> wind[..., 0] = 4.0
                >>> scene = Scene3D(off_screen=True)
                >>> starts = [[500_000, 5_000_100 + 100 * i, 50] for i in range(3)]
                >>> _ = scene.streamlines(wind, origin=(5e5, 5e6, 0), spacing=(100, 100, 50), seeds=starts, name="wind")
                >>> [round(float(x), -1) for x in scene.mesh_of("wind").bounds[:2]]
                [500000.0, 500500.0]
                >>> scene.close()

                ```
        """
        ball: dict[str, Any] = {
            "source_center": source_center,
            "source_radius": source_radius,
        }
        if seeds is not None:
            given = [key for key, value in ball.items() if value is not None]
            if given:
                raise ValueError(
                    f"streamlines() starts from seeds= or from a ball, not both; got {given[0]}= as well"
                )
            seeds = np.asarray(getattr(seeds, "points", seeds), dtype="float64")
            if seeds.ndim != 2 or seeds.shape[1] != 3 or not len(seeds):
                raise ValueError(
                    f"streamlines(seeds=) needs (N, 3) places with a height, or a mesh, got shape {seeds.shape}"
                )
            ball = {"seeds": seeds.tolist()}
        return self._add_described_layer(
            kind="streamlines",
            data=field,
            name=name,
            n_points=n_points,
            **ball,
            max_length=max_length,
            tube_radius=tube_radius,
            cmap=cmap,
            origin=origin,
            spacing=spacing,
            levels=written_levels(levels),
            **kwargs,
        )

    def vector_slices(
        self,
        field: Any,
        *,
        axis: str = "z",
        count: int = 1,
        at: Sequence[float] | None = None,
        along: Any = None,
        along_crs: Any = None,
        density: int = 20,
        origin: tuple[float | None, ...] | None = None,
        spacing: tuple[float | None, ...] | None = None,
        levels: Any = None,
        name: Any = None,
        visible: bool = True,
        **kwargs: Any,
    ) -> Self:
        """Draw arrows on slices through a flow, in even rows.

        :meth:`vectors` needs every place listed. This reads them off the flow, so the arrows neither crowd nor miss a
        part of it, however fine its grid is.

        Args:
            field: The flow, as :meth:`streamlines`.
            axis: What the slices are stacked along: `"x"`, `"y"` or `"z"`.
            count: How many slices, spaced evenly.
            at: Where to cut along the axis, instead of `count` even places: the coordinates of the map along `"x"`
                and `"y"`, and heights along `"z"`. Those are in metres with `levels`, and otherwise in the units of
                `origin` and `spacing`.
            along: A path to stand the slices across, as :meth:`slices`.
            along_crs: What the coordinates of `along` are in, when it does not say.
            density: How many arrows fit along the longer side of the map.
            origin: World `(x, y, z)` of the cube's south-west-bottom corner, as :meth:`volume`.
            spacing: World size `(dx, dy, dz)` of a cell, as :meth:`volume`.
            levels: Where the levels are, in metres, when they are not evenly spaced, as :meth:`volume`.
            name: The layer's name; `None` numbers it by kind.
            visible: Whether the layer is drawn when added.
            **kwargs: How the arrows look. `glyph` is the shape drawn, as :meth:`vectors`, `"arrow"` unless given.
                `factor` is how long an arrow is for each unit of speed, in metres; without it the longest reaches the
                next one. `cmap` is the colormap they are coloured by, by their speed, `"viridis"` unless given. The
                rest is forwarded to :meth:`pyvista.Plotter.add_mesh`.

        Returns:
            This scene.

        Raises:
            ValueError: for an unknown axis or glyph, a `count` or `density` below 1, a `factor` that is not above 0,
                `at` together with `along`, or a field as :meth:`streamlines` refuses.

        Examples:
            - One level of a wind field, five arrows to a side:
                ```python
                >>> import numpy as np
                >>> from digitalearth.three_d import Scene3D
                >>> wind = np.zeros((3, 11, 11, 3))
                >>> wind[..., 1] = 6.0
                >>> scene = Scene3D(off_screen=True)
                >>> _ = scene.vector_slices(wind, at=[1], density=5, name="wind")
                >>> len(np.unique(scene.mesh_of("wind")["place"], axis=0))
                25
                >>> scene.close()

                ```

        See Also:
            digitalearth.three_d.builders.sections.SectionMixin.slices: The same slices of a field without a direction.
        """
        glyph = kwargs.pop("glyph", "arrow")
        factor = kwargs.pop("factor", None)
        cmap = kwargs.pop("cmap", "viridis")
        cuts = written_cuts("vector_slices", axis, count, at, along, along_crs)
        if density < 1:
            raise ValueError(f"vector_slices(density=) is at least 1, got {density!r}")
        if glyph not in GLYPHS:
            raise ValueError(f"vector_slices(glyph=) is one of {GLYPHS}, got {glyph!r}")
        if factor is not None and not above_zero(factor):
            raise ValueError(f"vector_slices(factor=) must be above 0, got {factor!r}")
        self._add_described_layer(
            kind="vector_slices",
            data=field,
            name=name,
            visible=visible,
            encodings={"color": Encoding.by_field("color", _SPEED)},
            **cuts,
            density=int(density),
            glyph=glyph,
            factor=factor,
            cmap=cmap,
            origin=origin,
            spacing=spacing,
            levels=written_levels(levels),
            **kwargs,
        )
        return self


def _components(field: Any, caller: str) -> list[Any]:
    """Return a flow as its eastward, northward and upward parts.

    Args:
        field: What the caller gave: an array with the parts last, or the parts themselves.
        caller: The verb, for the refusal.

    Raises:
        ValueError: when it is neither.
    """
    if isinstance(field, tuple) and len(field) in (2, 3):
        return [*field, None][:3]
    values = np.asarray(field, dtype="float64")
    if values.ndim != 4 or values.shape[3] != 3:
        raise ValueError(
            f"{caller} expects a (nz, ny, nx, 3) vector field or its (u, v, w) parts, got shape {values.shape}"
        )
    return [values[..., part] for part in range(3)]


def _flow_grid(scene: Any, data: Any, layer: LayerSpec) -> Any:
    """Return the grid a flow fills, holding its speed and the way it moves across the scene.

    Args:
        scene: The scene being drawn into.
        data: The layer's source object: the flow.
        layer: The layer's description, whose props may place the cube.

    Raises:
        ValueError: when the parts do not cover the same cells.
    """
    parts = _components(data, layer.kind)
    cubes = [
        None if part is None else FieldCube.for_layer(scene, part, layer)
        for part in parts
    ]
    first = cubes[0]
    if first is None or cubes[1] is None:
        raise ValueError(f"{layer.kind} needs the eastward and the northward part")
    shapes = [cube.values.shape for cube in cubes if cube is not None]
    if len(set(shapes)) > 1:
        raise ValueError(f"the parts of a flow must have the same shape, got {shapes}")
    grid = first.nodes()
    east, north, up = (
        np.zeros(grid.n_points) if cube is None else cube.scalars() for cube in cubes
    )
    vectors = np.nan_to_num(np.column_stack([east, north, up]))
    missing = ~(np.isfinite(east) & np.isfinite(north) & np.isfinite(up))
    vectors[missing] = 0.0
    grid.clear_data()
    grid.point_data[_SPEED] = np.linalg.norm(vectors, axis=1)
    if is_geographic(scene.display_crs):
        shrink = np.cos(np.radians(np.clip(grid.points[:, 1], -89.9, 89.9)))
        vectors = vectors * vertical_unit_scale(scene.display_crs)
        vectors[:, 0] /= shrink
    grid.point_data[VECTORS] = vectors
    if not missing.any():
        return grid
    # The tracer steps over a node where nothing flows. A hole in the grid ends the line instead.
    return grid.extract_points(~missing, adjacent_cells=False, include_cells=True)


def draw_streamlines(scene: Any, data: Any, layer: LayerSpec) -> Any:
    """Integrate the streamlines a `streamlines` layer describes through its vector field.

    Args:
        scene: The scene being drawn into.
        data: The layer's source object: the flow.
        layer: The layer's description, whose props carry the starting places, the tube radius and the colormap.

    Returns:
        The `(mesh, actor)` pair, or `None` when nothing integrated and the scene is not `strict`.

    Raises:
        ValueError: if the field is not a flow.
        OffLimbError: when nothing integrated and the scene is `strict`.
    """
    import pyvista as pv

    props = drawing_props(layer.symbology.props)
    count = int(props.pop("n_points", 100))
    center, radius = props.pop("source_center", None), props.pop("source_radius", None)
    seeds = props.pop("seeds", None)
    max_length = props.pop("max_length", None)
    tube_radius = props.pop("tube_radius", None)
    cmap = props.pop("cmap", "viridis")
    for placed in ("origin", "spacing", "levels"):
        props.pop(placed, None)
    grid = _flow_grid(scene, data, layer)
    if not grid.n_cells or not np.any(grid[_SPEED]):
        scene._skip_empty("streamlines", "nothing flows in the field")
        return None
    steps = dict(_SHORT_STEPS)
    if max_length is not None:
        steps["max_length"] = float(max_length)
    if seeds is None:
        streams = grid.streamlines(
            VECTORS,
            n_points=count,
            source_center=grid.center if center is None else tuple(center),
            # VTK's own default radius can collapse to a point and integrate nothing on a small grid.
            source_radius=float(grid.length) / 4.0 if radius is None else float(radius),
            **steps,
        )
    else:
        starts = np.array(seeds, dtype="float64")
        starts[:, 2] *= vertical_unit_scale(scene.display_crs)
        streams = grid.streamlines_from_source(
            pv.PolyData(starts), vectors=VECTORS, **steps
        )
    if streams.n_points == 0:
        scene._skip_empty(
            "streamlines", "no streamlines were integrated from the field"
        )
        return None
    mesh = streams.tube(radius=float(tube_radius)) if tube_radius else streams
    return mesh, scene.plotter.add_mesh(mesh, scalars=_SPEED, cmap=cmap, **props)


def _rows(low: float, high: float, step: float) -> np.ndarray:
    """Return places `step` apart that fill a span and leave the same margin at both ends.

    Args:
        low: The start of the span.
        high: Its end.
        step: The distance between places.
    """
    count = max(int(round((high - low) / step)), 1) if high > low else 1
    return low + (np.arange(count) + 0.5) * (high - low) / count


def _sheet(
    grid: Any, normal: np.ndarray, place: np.ndarray, step: float, rows: int
) -> np.ndarray:
    """Return evenly spaced `(N, 3)` places on a plane, some of which may be outside the grid.

    Args:
        grid: The grid the plane cuts.
        normal: Which way the plane faces.
        place: A point on it.
        step: The distance between places on the map.
        rows: The most rows to put above each other.
    """
    west, east, south, north, low, high = grid.bounds
    if abs(normal[2]) > 0.5:
        x, y = np.meshgrid(_rows(west, east, step), _rows(south, north, step))
        return np.column_stack([x.ravel(), y.ravel(), np.full(x.size, place[2])])
    aside = np.array([-normal[1], normal[0], 0.0])
    corners = np.array([[x, y, 0.0] for x in (west, east) for y in (south, north)])
    reach = (corners - [place[0], place[1], 0.0]) @ aside
    along, up = np.meshgrid(
        _rows(reach.min(), reach.max(), step),
        _rows(low, high, max((high - low) / rows, 1e-300)),
    )
    foot = np.array([place[0], place[1], 0.0])
    return np.asarray(
        foot + along.ravel()[:, None] * aside + up.ravel()[:, None] * [0, 0, 1]
    )


def draw_vector_slices(
    scene: Any, data: Any, layer: LayerSpec
) -> tuple[Any, Any] | None:
    """Put the arrows a `vector_slices` layer describes on its slices.

    Args:
        scene: The scene being drawn into.
        data: The layer's source object: the flow.
        layer: The layer's description, whose props say where to cut and how many arrows to draw.

    Returns:
        The `(arrows, actor)` pair, or `None` when nothing flows on the slices and the scene is not `strict`.
    """
    import pyvista as pv

    props = drawing_props(layer.symbology.props)
    grid = _flow_grid(scene, data, layer)
    if not grid.n_cells or not np.any(grid[_SPEED]):
        scene._skip_empty("vector_slices", "nothing flows in the field")
        return None
    density, glyph = props.pop("density"), props.pop("glyph")
    factor, cmap = props.pop("factor", None), props.pop("cmap")
    planes = cut_planes(scene, grid, props)
    for placed in ("origin", "spacing", "levels"):
        props.pop(placed, None)
    west, east, south, north, _, _ = grid.bounds
    step = max(east - west, north - south) / density
    rows = min(density, len(np.unique(np.round(grid.points[:, 2], 9))))
    places = np.vstack([_sheet(grid, *plane, step, rows) for plane in planes])
    found = pv.PolyData(places).sample(grid)
    flowing = np.asarray(found["vtkValidPointMask"], dtype=bool)
    flowing &= np.asarray(found[_SPEED]) > 0
    if not flowing.any():
        scene._skip_empty("vector_slices", "nothing flows on the slices")
        return None
    arrows = pv.PolyData(places[flowing])
    for held in (VECTORS, _SPEED):
        arrows[held] = np.asarray(found[held])[flowing]
    arrows[_PLACE] = places[flowing]
    length = (
        step / float(arrows[_SPEED].max())
        if factor is None
        else factor * vertical_unit_scale(scene.display_crs)
    )
    mesh = arrows.glyph(
        orient=VECTORS, scale=_SPEED, factor=length, geom=glyph_shape(glyph)
    )
    return mesh, scene.plotter.add_mesh(mesh, scalars=_SPEED, cmap=cmap, **props)
