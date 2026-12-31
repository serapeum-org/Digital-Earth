"""A point's size on the ground: a circle, an ellipse or a rectangle measured in metres.

`points(size=6)` is the size of a marker, which stays the same however far the map zooms. The types here say something
else on purpose, so a call reads as what it does: `size=GroundRadius(500)` is a circle with a radius of 500 m, drawn as
large as that is on the map. pyramids works out the shapes.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from numbers import Real
from typing import Any

import numpy as np

from digitalearth.base.spec import Symbology

__all__ = ["GroundEllipse", "GroundRadius", "GroundRectangle"]

#: The recipe every tier records for a point drawn at its size on the ground.
FOOTPRINT = "footprint"


def _is_length(value: Any) -> bool:
    """Return whether a value is a finite number above zero, and not a boolean."""
    number = isinstance(value, Real) and not isinstance(value, bool)
    return number and math.isfinite(value) and value > 0


def _outlines(shapes: Any) -> list[np.ndarray]:
    """Return the outer line of each polygon of a collection as `(n, 2)` coordinates."""
    return [np.asarray(shape.exterior.coords) for shape in shapes.geometry]


@dataclass(frozen=True)
class GroundRadius:
    """Draw each point as a circle with this radius on the ground, so it grows as the map zooms in.

    Attributes:
        metres: One radius for every point, or the name of a column holding one each. A row whose radius is
            missing or not positive is left out.

    Raises:
        ValueError: when `metres` is neither a positive number nor a column name.

    Examples:
        - A sampling radius of half a kilometre:
            ```python
            >>> from digitalearth import GroundRadius
            >>> GroundRadius(500).metres
            500

            ```
        - A radius that is no length is refused:
            ```python
            >>> from digitalearth import GroundRadius
            >>> try:
            ...     GroundRadius(-5)
            ... except ValueError as error:
            ...     print(error)
            GroundRadius needs a positive number of metres or a column name; got -5

            ```

    See Also:
        GroundEllipse: an ellipse, turned to a bearing.
        GroundRectangle: a rectangle, turned to a bearing.
    """

    metres: float | str

    def __post_init__(self) -> None:
        """Check the radius; see the class for what is refused."""
        if not (
            bool(self.metres)
            if isinstance(self.metres, str)
            else _is_length(self.metres)
        ):
            raise ValueError(
                f"GroundRadius needs a positive number of metres or a column name; got {self.metres!r}"
            )

    def described(self, symbology: Symbology, _frame: Any = None) -> Symbology:
        """Return a point layer's description with this radius in it.

        Args:
            symbology: The description without a size.
            _frame: Unused — the radius is read as the layer is drawn. Taken so that every size is asked alike.

        Returns:
            The description, from which :func:`ground_size` reads the radius back.
        """
        return _described(symbology, radius=self.metres)

    def radii(self, points: Any) -> np.ndarray:
        """Return the radius of each point in metres, as the column has it.

        Args:
            points: The points, as a table.

        Returns:
            One number per row.
        """
        if isinstance(self.metres, str):
            return np.asarray(points[self.metres], dtype="float64")
        return np.full(len(points), float(self.metres))

    def outlines(self, points: Any) -> tuple[np.ndarray, list[np.ndarray]]:
        """Return the circle around each point.

        Args:
            points: A pyramids `FeatureCollection` of points in degrees.

        Returns:
            The number of the row each circle is of, and its line as `(n, 2)` coordinates in degrees. The largest
            come first, so that a small circle is drawn over a large one and stays visible.

        Raises:
            ValueError: when no point has a positive radius.

        Examples:
            - The second place has the larger circle, and the third has none:
                ```python
                >>> import geopandas as gpd
                >>> from pyramids.feature import FeatureCollection
                >>> from shapely.geometry import Point
                >>> from digitalearth import GroundRadius
                >>> places = FeatureCollection(gpd.GeoDataFrame(
                ...     {"reach": [500.0, 2000.0, None]}, geometry=[Point(i, 0) for i in range(3)], crs=4326
                ... ))
                >>> rows, circles = GroundRadius("reach").outlines(places)
                >>> rows.tolist(), len(circles)
                ([1, 0], 2)

                ```
        """
        radii = self.radii(points)
        sizes = np.unique(radii[np.isfinite(radii) & (radii > 0)])[::-1]
        if not sizes.size:
            raise ValueError(f"no point has a positive radius in {self.metres!r}")
        rows: list[int] = []
        lines: list[np.ndarray] = []
        # pyramids takes one radius per call, so the points are drawn a radius at a time.
        for size in sizes:
            (same,) = np.nonzero(radii == size)
            rows.extend(same.tolist())
            lines.extend(_outlines(points.iloc[same].geodesic_circles(float(size))))
        return np.array(rows, dtype=int), lines


@dataclass(frozen=True)
class GroundEllipse:
    """Draw each point as an ellipse with this size on the ground.

    Attributes:
        a_m: Half the length of the ellipse along `bearing`, in metres.
        b_m: Half its length across, in metres.
        bearing: The direction of `a_m`, in degrees clockwise from north.

    Raises:
        ValueError: when a length is not a positive number, or `bearing` is not a finite one.

    Examples:
        - The area an instrument sees, 30 km long to the north-east and 10 km wide:
            ```python
            >>> from digitalearth import GroundEllipse
            >>> GroundEllipse(15_000, 5_000, bearing=45)
            GroundEllipse(a_m=15000, b_m=5000, bearing=45)

            ```
    """

    a_m: float
    b_m: float
    bearing: float = 0.0

    def __post_init__(self) -> None:
        """Check the size; see the class for what is refused."""
        _check_sides(self, "a_m", "b_m")

    def described(self, symbology: Symbology, _frame: Any = None) -> Symbology:
        """Return a point layer's description with this ellipse in it.

        Args:
            symbology: The description without a size.
            _frame: Unused. Taken so that every size is asked alike.

        Returns:
            The description, from which :func:`ground_size` reads the ellipse back.
        """
        return _described(symbology, ellipse=[self.a_m, self.b_m, self.bearing])

    def outlines(self, points: Any) -> tuple[np.ndarray, list[np.ndarray]]:
        """Return the ellipse around each point.

        Args:
            points: A pyramids `FeatureCollection` of points in degrees.

        Returns:
            The number of the row each ellipse is of, in the points' order, and its line as `(n, 2)` coordinates in
            degrees.

        Examples:
            - An ellipse that lies east to west is wider than it is high, both in degrees:
                ```python
                >>> import geopandas as gpd
                >>> from pyramids.feature import FeatureCollection
                >>> from shapely.geometry import Point
                >>> from digitalearth import GroundEllipse
                >>> places = FeatureCollection(gpd.GeoDataFrame(geometry=[Point(0, 0)], crs=4326))
                >>> rows, (line,) = GroundEllipse(200_000, 100_000, bearing=90).outlines(places)
                >>> [round(float(size), 1) for size in line.max(axis=0) - line.min(axis=0)]
                [3.6, 1.8]

                ```
        """
        shapes = points.geodesic_ellipses(self.a_m, self.b_m, bearing=self.bearing)
        return np.arange(len(points)), _outlines(shapes)


@dataclass(frozen=True)
class GroundRectangle:
    """Draw each point as a rectangle with this size on the ground.

    Attributes:
        width_m: The side across `bearing`, in metres.
        height_m: The side along `bearing`, in metres.
        bearing: The direction of `height_m`, in degrees clockwise from north.

    Raises:
        ValueError: when a side is not a positive number, or `bearing` is not a finite one.

    Examples:
        - A satellite scene of 185 by 180 km, turned with the track:
            ```python
            >>> from digitalearth import GroundRectangle
            >>> GroundRectangle(185_000, 180_000, bearing=12)
            GroundRectangle(width_m=185000, height_m=180000, bearing=12)

            ```
    """

    width_m: float
    height_m: float
    bearing: float = 0.0

    def __post_init__(self) -> None:
        """Check the size; see the class for what is refused."""
        _check_sides(self, "width_m", "height_m")

    def described(self, symbology: Symbology, _frame: Any = None) -> Symbology:
        """Return a point layer's description with this rectangle in it.

        Args:
            symbology: The description without a size.
            _frame: Unused. Taken so that every size is asked alike.

        Returns:
            The description, from which :func:`ground_size` reads the rectangle back.
        """
        return _described(
            symbology, rectangle=[self.width_m, self.height_m, self.bearing]
        )

    def outlines(self, points: Any) -> tuple[np.ndarray, list[np.ndarray]]:
        """Return the rectangle around each point.

        Args:
            points: A pyramids `FeatureCollection` of points in degrees.

        Returns:
            The number of the row each rectangle is of, in the points' order, and its line as `(n, 2)` coordinates
            in degrees.

        Examples:
            - The line runs through the four corners and back to the first:
                ```python
                >>> import geopandas as gpd
                >>> from pyramids.feature import FeatureCollection
                >>> from shapely.geometry import Point
                >>> from digitalearth import GroundRectangle
                >>> places = FeatureCollection(gpd.GeoDataFrame(geometry=[Point(0, 0)], crs=4326))
                >>> rows, (line,) = GroundRectangle(200_000, 100_000).outlines(places)
                >>> len(line), [round(float(size), 1) for size in line.max(axis=0) - line.min(axis=0)]
                (5, [1.8, 0.9])

                ```
        """
        shapes = points.geodesic_rectangles(
            self.width_m, self.height_m, bearing=self.bearing
        )
        return np.arange(len(points)), _outlines(shapes)


#: Every size on the ground, for a signature and for `isinstance`.
GroundSize = GroundRadius | GroundEllipse | GroundRectangle


def _described(symbology: Symbology, **size: Any) -> Symbology:
    """Return a description that draws its points at a size on the ground."""
    return replace(symbology, props={**symbology.props, "via": FOOTPRINT, **size})


def _check_sides(shape: Any, *sides: str) -> None:
    """Refuse a shape with a side that is no length, or a bearing that is no direction."""
    kind = type(shape).__name__
    for side in sides:
        value = getattr(shape, side)
        if not _is_length(value):
            raise ValueError(
                f"{kind} needs {side}= as a positive number of metres; got {value!r}"
            )
    bearing = shape.bearing
    if not isinstance(bearing, Real) or not math.isfinite(bearing):
        raise ValueError(
            f"{kind} needs bearing= as a number of degrees clockwise from north; got {bearing!r}"
        )


def ground_size(props: Mapping[str, Any]) -> GroundSize:
    """Return the size on the ground a layer's description carries.

    Args:
        props: The properties of the layer's symbology.

    Returns:
        The size, equal to the one the layer was given.

    Raises:
        ValueError: when the description has none.

    Examples:
        - Read a size back from what it adds to a description:
            ```python
            >>> from digitalearth import GroundEllipse
            >>> from digitalearth.base.ground import ground_size
            >>> from digitalearth.base.spec import Symbology
            >>> ground_size(GroundEllipse(1500, 500).described(Symbology()).props)
            GroundEllipse(a_m=1500, b_m=500, bearing=0.0)

            ```
    """
    if "radius" in props:
        return GroundRadius(props["radius"])
    if "ellipse" in props:
        return GroundEllipse(*props["ellipse"])
    if "rectangle" in props:
        return GroundRectangle(*props["rectangle"])
    raise ValueError(
        "the layer draws its points at their size on the ground, but does not say how large"
    )
