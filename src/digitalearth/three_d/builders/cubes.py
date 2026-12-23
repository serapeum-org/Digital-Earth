"""FieldCube — a 3-D field and where it sits on the map.

Every verb that draws a cube (`volume`, `isosurface`, `cross_section`) needs the same three answers: which way
round the rows go, where the cube's corner is, and how big a cell is. They are worked out once, here.

**Axes.** A cube is indexed `(nz, ny, nx)`, that is `(level, row, column)`, and is drawn with columns along x, rows
along y and levels along z.

**Rows.** A north-up raster stores its north row first, while VTK's grids start at the south. The rows of a
georeferenced cube are therefore reversed on the way in, so the north is drawn in the north. A bare array says
nothing about north, and keeps row 0 at the bottom.

**Levels.** They are evenly spaced unless `levels` says otherwise: a height for each, as an ocean model has, or a height
for every cell of each, as levels that follow the ground have.
"""

import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np

from digitalearth.base.crs import declared_crs
from digitalearth.base.display import needs_reproject
from digitalearth.three_d.core.placement import vertical_unit_scale

if TYPE_CHECKING:  # pragma: no cover - resolved by the type checker, never at runtime
    import pyvista as pv

#: Attribute name the field is stored under on the generated grids.
FIELD = "field"
#: The most even steps a volume is cut into to follow levels that follow the ground.
_MOST_STEPS = 256


def _georeference(data: Any) -> Any:
    """Return the object that says where a cube is: the data itself, or a collection's first raster.

    Args:
        data: The layer's source object.

    Returns:
        The object carrying a six-number `geotransform`, or `None` when there is none.
    """
    for candidate in (data, getattr(data, "base", None)):
        geotransform = getattr(candidate, "geotransform", None)
        if geotransform is not None and len(tuple(geotransform)) == 6:
            return candidate
    return None


def in_scene_crs(scene: Any, data: Any, layer: str, levels: Any = None) -> Any:
    """Return `data` in the scene's CRS, giving the scene the data's CRS when it has none.

    A collection keeps its CRS on its first raster, which `Scene3DBase._place` does not look at, so that one case is
    handled here.

    Args:
        scene: The scene being drawn into.
        data: The layer's source object.
        layer: The verb's name, for a refusal.
        levels: The heights of its levels, as the caller gave them, or `None`.

    Returns:
        The data, reprojected through pyramids when it is in another CRS.

    Raises:
        ValueError: when it has to be reprojected and has a height for every cell, which cannot follow.
    """
    placed = _reprojected(scene, data, layer)
    if placed is not data and np.ndim(levels) > 1:
        raise ValueError(
            f"{layer}() has to reproject this cube into {scene.display_crs!r}, and a height for every cell cannot "
            "follow; reproject the cube and its heights in pyramids first, or give one height per level"
        )
    return placed


def _reprojected(scene: Any, data: Any, layer: str) -> Any:
    """Return `data` in the scene's CRS, as :func:`in_scene_crs` does, without a word about its levels.

    Args:
        scene: The scene being drawn into.
        data: The layer's source object.
        layer: The verb's name, for a refusal.
    """
    reference = _georeference(data)
    if reference is None or reference is data:
        return scene._place(data, layer=layer)
    if scene.display_crs is None:
        scene.display_crs = declared_crs(reference)
    elif needs_reproject(reference, scene.display_crs):
        return data.to_crs(scene.display_crs)
    return data


def _values(data: Any, reference: Any) -> np.ndarray:
    """Read a cube's values, with missing cells as NaN.

    Args:
        data: A 3-D array-like, or an object exposing one as `values`.
        reference: What the cube is georeferenced by, which names its no-data value, or `None`.

    Returns:
        The `(nz, ny, nx)` float cube.

    Raises:
        ValueError: when the array is not 3-dimensional.
    """
    values = np.asarray(
        data.values if hasattr(data, "values") else data, dtype="float64"
    )
    if values.ndim != 3:
        raise ValueError(f"volume expects a 3-D cube, got shape {values.shape}")
    missing = getattr(reference, "no_data_value", None)
    if missing and missing[0] is not None:
        values = np.where(np.isclose(values, float(missing[0])), np.nan, values)
    return values


def _filled(given: Any, derived: tuple[float, float, float]) -> tuple[Any, ...]:
    """Return a triple, taking each part the caller left out from the derived one.

    Args:
        given: The caller's triple, any part of which may be `None`, or `None` for all of it.
        derived: What the data says.

    Returns:
        Three floats.
    """
    if given is None:
        return derived
    return tuple(
        fallback if value is None else float(value)
        for value, fallback in zip(given, derived, strict=True)
    )


def written_levels(levels: Any) -> Any:
    """Return levels as a layer stores them: plain numbers, or `None`.

    Args:
        levels: What the caller gave.
    """
    return None if levels is None else np.asarray(levels, dtype="float64").tolist()


def _boundaries(levels: Any, shape: tuple[int, ...]) -> np.ndarray:
    """Return the heights that levels lie between.

    Args:
        levels: The height of each level's middle, or of the boundaries, of which there is one more. Either is one
            number per level, or one per cell of it.
        shape: The cube's `(nz, ny, nx)` shape.

    Returns:
        The `(nz + 1,)` or `(nz + 1, ny, nx)` boundaries.

    Raises:
        ValueError: when there are not as many heights as the cube has levels or cells, when they do not go one way, or
            when there is one level and only its middle is given.
    """
    heights = np.asarray(levels, dtype="float64")
    count = shape[0]
    if heights.shape[:1] not in ((count,), (count + 1,)) or heights.shape[1:] not in (
        (),
        tuple(shape[1:]),
    ):
        raise ValueError(
            f"levels= needs a height for each of the cube's {count} levels, or their {count + 1} boundaries, as one "
            f"number each or as {shape[1]} by {shape[2]} cells; got shape {heights.shape}"
        )
    steps = np.diff(heights, axis=0)
    if not ((steps > 0).all() or (steps < 0).all()):
        raise ValueError("levels= must rise or fall from each level to the next")
    if len(heights) == count + 1:
        return heights
    if count == 1:
        raise ValueError(
            "levels= needs both boundaries of a single level; its middle does not say how thick it is"
        )
    inner = (heights[:-1] + heights[1:]) / 2
    first, last = heights[0] - steps[0] / 2, heights[-1] + steps[-1] / 2
    return np.concatenate([first[None], inner, last[None]])


def _at_corners(heights: np.ndarray) -> np.ndarray:
    """Return heights given at the middles of cells as heights at their corners.

    Args:
        heights: The `(n, ny, nx)` heights.

    Returns:
        The `(n, ny + 1, nx + 1)` heights, each the mean of the cells around it.
    """
    around = np.pad(heights, ((0, 0), (1, 1), (1, 1)), mode="edge")
    rows = around[:, :-1] + around[:, 1:]
    return np.asarray((rows[:, :, :-1] + rows[:, :, 1:]) / 4)


def _block_means(values: np.ndarray, step: int) -> np.ndarray:
    """Return a cube with every `step` by `step` cells of a level joined into their mean, without the missing ones.

    Args:
        values: The `(n, ny, nx)` values.
        step: How many cells to join along each side. The last block of a row or a column may hold fewer.
    """
    held = np.isfinite(values)

    def _summed(cells: np.ndarray) -> np.ndarray:
        for axis in (1, 2):
            starts = np.arange(0, cells.shape[axis], step)
            cells = np.add.reduceat(cells, starts, axis=axis)
        return cells

    total = _summed(np.where(held, values, 0.0))
    known = _summed(held.astype("float64"))
    return np.asarray(
        np.divide(total, known, out=np.full(total.shape, np.nan), where=known > 0)
    )


@dataclass(frozen=True)
class FieldCube:
    """A 3-D field with its place on the map.

    Attributes:
        values: The `(nz, ny, nx)` field, south row first when it is georeferenced, with missing cells as NaN.
        origin: World `(x, y, z)` of the cube's south-west-bottom corner.
        spacing: World size `(dx, dy, dz)` of one cell.
        georeferenced: Whether the data said where it is, as opposed to being a bare array.
        levels: The heights between which the levels lie, lowest first: `(nz + 1,)`, or `(nz + 1, ny, nx)` when they
            differ from cell to cell. `None` spaces them evenly, from `origin` and `spacing`.

    Examples:
        - The north row of a north-up cube is drawn at the north edge:
            ```python
            >>> import numpy as np
            >>> from digitalearth.three_d.builders.cubes import FieldCube
            >>> class Cube:
            ...     values = np.arange(4.0).reshape(1, 2, 2)
            ...     geotransform = (0.0, 10.0, 0.0, 20.0, 0.0, -10.0)
            >>> cube = FieldCube.of(Cube())
            >>> cube.origin, cube.spacing
            ((0.0, 0.0, 0.0), (10.0, 10.0, 10.0))
            >>> cube.values[0].tolist()
            [[2.0, 3.0], [0.0, 1.0]]

            ```
        - A bare array is one unit per cell from the world's origin:
            ```python
            >>> import numpy as np
            >>> from digitalearth.three_d.builders.cubes import FieldCube
            >>> FieldCube.of(np.zeros((2, 3, 4))).spacing
            (1.0, 1.0, 1.0)

            ```
    """

    values: np.ndarray
    origin: tuple[float, float, float]
    spacing: tuple[float, float, float]
    georeferenced: bool = False
    levels: np.ndarray | None = None

    @classmethod
    def of(
        cls, data: Any, *, origin: Any = None, spacing: Any = None, levels: Any = None
    ) -> "FieldCube":
        """Read a cube and work out its place.

        Args:
            data: A 3-D array, or an object with 3-D `values` such as a pyramids `DatasetCollection`. Its
                `geotransform`, or its first raster's, places it. A cube that is placed already is returned as it is.
            origin: World `(x, y, z)` of the south-west-bottom corner. `None`, whole or in part, derives it.
            spacing: World size `(dx, dy, dz)` of a cell. `None`, whole or in part, derives it. A geotransform says
                nothing about levels, so a level is as thick as a cell is wide unless this says otherwise.
            levels: The height of each level's middle, or of the boundaries between them, of which there is one more;
                one number per level, or one per cell of it. `None` spaces them evenly.

        Returns:
            The placed cube.

        Raises:
            ValueError: when the data is not 3-dimensional, when the levels do not fit it, or when `origin` or `spacing`
                gives a height as well.
        """
        if isinstance(data, cls):
            return data
        reference = _georeference(data)
        values = _values(data, reference)
        corner, cell = (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)
        if reference is not None:
            x0, dx, _, y0, _, dy = (float(v) for v in reference.geotransform)
            if dy < 0:
                values = values[:, ::-1, :]
            corner = (x0, min(y0, y0 + dy * values.shape[1]), 0.0)
            cell = (abs(dx), abs(dy), (abs(dx) + abs(dy)) / 2)
        bounds = None
        if levels is not None:
            if any(
                given is not None and given[2] is not None
                for given in (origin, spacing)
            ):
                raise ValueError(
                    "levels= says where every level is; leave the height out of origin= and spacing=, as in "
                    "spacing=(dx, dy, None)"
                )
            bounds = _boundaries(levels, values.shape)
            if bounds.ndim == 3 and reference is not None and dy < 0:
                bounds = bounds[:, ::-1, :]
            # Within one cell. On steep ground the top level of one place is below the bottom one of another.
            if np.ravel(bounds[-1])[0] < np.ravel(bounds[0])[0]:
                values, bounds = values[::-1], bounds[::-1]
        return cls(
            values,
            _filled(origin, corner),  # type: ignore[arg-type]
            _filled(spacing, cell),  # type: ignore[arg-type]
            reference is not None,
            bounds,
        )

    @classmethod
    def for_layer(cls, scene: Any, data: Any, layer: Any) -> "FieldCube":
        """Read the cube a layer draws, in the scene's CRS.

        Args:
            scene: The scene being drawn into.
            data: The layer's source object.
            layer: The layer's description, whose props may hold an `origin`, a `spacing` and `levels` in metres.

        Returns:
            The placed cube.
        """
        props = layer.symbology.props
        placed = in_scene_crs(scene, data, layer.kind, props.get("levels"))
        cube = cls.of(
            placed,
            origin=props.get("origin"),
            spacing=props.get("spacing"),
            levels=props.get("levels"),
        )
        if cube.levels is None:
            return cube
        return replace(
            cube, levels=cube.levels * vertical_unit_scale(scene.display_crs)
        )

    def scalars(self) -> np.ndarray:
        """Return the values in the order VTK fills a grid: columns fastest, then rows, then levels."""
        return self.values.transpose(2, 1, 0).ravel(order="F")

    def _axis(self, index: int, count: int, shift: float = 0.0) -> np.ndarray:
        """Return evenly spaced coordinates along x or y.

        Args:
            index: 0 for x, 1 for y.
            count: How many.
            shift: How far into its cell the first is, in cells.
        """
        return self.origin[index] + self.spacing[index] * (np.arange(count) + shift)

    def evenly(self, budget: int) -> "FieldCube":
        """Return a cube with one height per level, for ray-casting, which cannot follow the ground.

        A cube whose levels differ from cell to cell is cut into even steps, thin enough for its thinnest level where
        256 of them reach. Each step holds the value of the level it is in, and is missing outside all of them.

        Args:
            budget: The most cells to make. Neighbours on the map are joined first to stay under it.
        """
        bounds = self.levels
        if bounds is None or bounds.ndim == 1:
            return self
        low, high = float(bounds.min()), float(bounds.max())
        steps = min(
            math.ceil((high - low) / float(np.diff(bounds, axis=0).min())), _MOST_STEPS
        )
        cube = self._joined(budget, steps)
        bounds = cube.levels
        assert bounds is not None  # joining keeps the levels
        edges = np.linspace(low, high, steps + 1)
        middles = (edges[:-1] + edges[1:])[:, None, None] / 2
        held = np.full((steps, *cube.values.shape[1:]), np.nan)
        for values, floor, top in zip(
            cube.values, bounds[:-1], bounds[1:], strict=True
        ):
            np.copyto(held, values, where=(middles >= floor) & (middles < top))
        return replace(cube, values=held, levels=edges)

    def thinned(self, budget: int) -> "FieldCube":
        """Return the cube with at most `budget` cells, by joining neighbours on the map. Its levels are all kept.

        Args:
            budget: The most cells to keep. One per level is the fewest there can be.
        """
        return self._joined(budget, len(self.values))

    def _joined(self, budget: int, levels: int) -> "FieldCube":
        """Return the cube with neighbours on the map joined until it would fit.

        Args:
            budget: The most cells there can be.
            levels: How many levels they will be counted over.
        """
        _, ny, nx = self.values.shape
        step = 1
        while (
            step < max(ny, nx)
            and levels * math.ceil(ny / step) * math.ceil(nx / step) > budget
        ):
            step += 1
        if step == 1:
            return self
        values = _block_means(self.values, step)
        bounds = self.levels
        if bounds is not None and bounds.ndim == 3:
            bounds = _block_means(bounds, step)
        dx, dy, dz = self.spacing
        _, rows, columns = values.shape
        # The cells are stretched over the same ground, so a remainder does not widen the cube.
        spacing = (dx * nx / columns, dy * ny / rows, dz)
        return replace(self, values=values, spacing=spacing, levels=bounds)

    def cells(self) -> "pv.DataSet":
        """Return the cube as a grid with one value per cell, for ray-casting and blocks."""
        import pyvista as pv

        if self.levels is not None:
            _, ny, nx = self.values.shape
            return self._uneven(
                self._axis(0, nx + 1),
                self._axis(1, ny + 1),
                self.levels if self.levels.ndim == 1 else _at_corners(self.levels),
            )
        grid = pv.ImageData(
            dimensions=np.array(self.values.shape[::-1]) + 1,
            origin=self.origin,
            spacing=self.spacing,
        )
        grid.cell_data[FIELD] = self.scalars()
        return grid

    def _uneven(self, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> "pv.DataSet":
        """Return a grid whose levels are not evenly spaced, holding the values at its cells or its nodes.

        Args:
            x: The nodes' x coordinates.
            y: Their y coordinates.
            z: The height of each level of nodes, or of every node.
        """
        import pyvista as pv

        if z.ndim == 1:
            grid = pv.RectilinearGrid(x, y, z)
        else:
            across, along = np.meshgrid(x, y)
            grid = pv.StructuredGrid(
                *(
                    np.broadcast_to(part, z.shape).transpose(2, 1, 0)
                    for part in (across, along, z)
                )
            )
        held = grid.point_data if grid.n_points == self.values.size else grid.cell_data
        held[FIELD] = self.scalars()
        return grid

    def nodes(self) -> "pv.DataSet":
        """Return the cube as a grid with one value per node, for contouring and slicing.

        A georeferenced value belongs to the middle of its cell, so the nodes are the cell centres.
        """
        import pyvista as pv

        shift = 0.5 if self.georeferenced else 0.0
        if self.levels is not None:
            _, ny, nx = self.values.shape
            return self._uneven(
                self._axis(0, nx, shift),
                self._axis(1, ny, shift),
                (self.levels[:-1] + self.levels[1:]) / 2,
            )
        corner = tuple(
            o + shift * s for o, s in zip(self.origin, self.spacing, strict=True)
        )
        grid = pv.ImageData(
            dimensions=self.values.shape[::-1], origin=corner, spacing=self.spacing
        )
        grid.point_data[FIELD] = self.scalars()
        return grid
