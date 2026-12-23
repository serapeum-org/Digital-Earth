"""FieldCube — a 3-D field and where it sits on the map.

Every verb that draws a cube (`volume`, `isosurface`, `cross_section`) needs the same three answers: which way
round the rows go, where the cube's corner is, and how big a cell is. They are worked out once, here.

**Axes.** A cube is indexed `(nz, ny, nx)`, that is `(level, row, column)`, and is drawn with columns along x, rows
along y and levels along z.

**Rows.** A north-up raster stores its north row first, while VTK's grids start at the south. The rows of a
georeferenced cube are therefore reversed on the way in, so the north is drawn in the north. A bare array says
nothing about north, and keeps row 0 at the bottom.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from digitalearth.base.crs import declared_crs
from digitalearth.base.display import needs_reproject

if TYPE_CHECKING:  # pragma: no cover - resolved by the type checker, never at runtime
    import pyvista as pv

#: Attribute name the field is stored under on the generated grids.
FIELD = "field"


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


def _in_scene_crs(scene: Any, data: Any, layer: str) -> Any:
    """Return `data` in the scene's CRS, giving the scene the data's CRS when it has none.

    A collection keeps its CRS on its first raster, which `Scene3DBase._place` does not look at, so that one case is
    handled here.

    Args:
        scene: The scene being drawn into.
        data: The layer's source object.
        layer: The verb's name, for a refusal.

    Returns:
        The data, reprojected through pyramids when it is in another CRS.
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


@dataclass(frozen=True)
class FieldCube:
    """A 3-D field with its place on the map.

    Attributes:
        values: The `(nz, ny, nx)` field, south row first when it is georeferenced, with missing cells as NaN.
        origin: World `(x, y, z)` of the cube's south-west-bottom corner.
        spacing: World size `(dx, dy, dz)` of one cell.
        georeferenced: Whether the data said where it is, as opposed to being a bare array.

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

    @classmethod
    def of(cls, data: Any, *, origin: Any = None, spacing: Any = None) -> "FieldCube":
        """Read a cube and work out its place.

        Args:
            data: A 3-D array, or an object with 3-D `values` such as a pyramids `DatasetCollection`. Its
                `geotransform`, or its first raster's, places it.
            origin: World `(x, y, z)` of the south-west-bottom corner. `None`, whole or in part, derives it.
            spacing: World size `(dx, dy, dz)` of a cell. `None`, whole or in part, derives it. A geotransform says
                nothing about levels, so a level is as thick as a cell is wide unless this says otherwise.

        Returns:
            The placed cube.

        Raises:
            ValueError: when the data is not 3-dimensional.
        """
        reference = _georeference(data)
        values = _values(data, reference)
        corner, cell = (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)
        if reference is not None:
            x0, dx, _, y0, _, dy = (float(v) for v in reference.geotransform)
            if dy < 0:
                values = values[:, ::-1, :]
            corner = (x0, min(y0, y0 + dy * values.shape[1]), 0.0)
            cell = (abs(dx), abs(dy), (abs(dx) + abs(dy)) / 2)
        return cls(
            values,
            _filled(origin, corner),  # type: ignore[arg-type]
            _filled(spacing, cell),  # type: ignore[arg-type]
            reference is not None,
        )

    @classmethod
    def for_layer(cls, scene: Any, data: Any, layer: Any) -> "FieldCube":
        """Read the cube a layer draws, in the scene's CRS.

        Args:
            scene: The scene being drawn into.
            data: The layer's source object.
            layer: The layer's description, whose props may hold an `origin` and a `spacing`.

        Returns:
            The placed cube.
        """
        props = layer.symbology.props
        return cls.of(
            _in_scene_crs(scene, data, layer.kind),
            origin=props.get("origin"),
            spacing=props.get("spacing"),
        )

    def _scalars(self) -> np.ndarray:
        """Return the values in the order VTK fills a grid: columns fastest, then rows, then levels."""
        return self.values.transpose(2, 1, 0).ravel(order="F")

    def cells(self) -> "pv.ImageData":
        """Return the cube as a grid with one value per cell, for ray-casting and blocks."""
        import pyvista as pv

        grid = pv.ImageData(
            dimensions=np.array(self.values.shape[::-1]) + 1,
            origin=self.origin,
            spacing=self.spacing,
        )
        grid.cell_data[FIELD] = self._scalars()
        return grid

    def nodes(self) -> "pv.ImageData":
        """Return the cube as a grid with one value per node, for contouring and slicing.

        A georeferenced value belongs to the middle of its cell, so the nodes are the cell centres.
        """
        import pyvista as pv

        shift = 0.5 if self.georeferenced else 0.0
        corner = tuple(
            o + shift * s for o, s in zip(self.origin, self.spacing, strict=True)
        )
        grid = pv.ImageData(
            dimensions=self.values.shape[::-1], origin=corner, spacing=self.spacing
        )
        grid.point_data[FIELD] = self._scalars()
        return grid
