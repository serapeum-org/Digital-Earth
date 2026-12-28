"""Draw no more of a layer than a view can show: the shapes in it, without the corners that fall on one pixel."""

from dataclasses import dataclass, field
from typing import Any

import numpy as np

__all__ = ["GeometryInView"]


@dataclass(frozen=True)
class GeometryInView:
    """Lines or polygons, as detailed as each view of them needs.

    Attributes:
        shapes: The whole layer, a GeoDataFrame in the CRS it is drawn in.
        tolerance_factor: How far a simplified outline may lie from the true one, as a share of the size of the view.
        display_threshold: The share of the view a shape has to cover to be drawn; `None` draws them all.
        preserve_topology: Whether a simplified shape must stay valid. It takes longer.
        zoom_levels: How often the view can be halved before its shapes get no more detail.

    Examples:
        - A zigzag of a metre is a straight line in a view of a kilometre:
            ```python
            >>> import geopandas as gpd
            >>> from shapely.geometry import LineString
            >>> from digitalearth.interactive.builders.in_view import GeometryInView
            >>> zigzag = LineString([(x, x % 2) for x in range(1001)])
            >>> view = GeometryInView(gpd.GeoDataFrame(geometry=[zigzag], crs=3857))
            >>> len(view.at((0, 1000), (-500, 500)).geometry[0].coords)
            2
            >>> len(view.at((0, 10), (-5, 5)).geometry[0].coords)
            1001

            ```
    """

    shapes: Any
    tolerance_factor: float = 0.002
    display_threshold: float | None = 0.0001
    preserve_topology: bool = False
    zoom_levels: int = 20
    #: The outlines simplified last, by zoom level. A viewer who pans stays on one level.
    _simplified: dict[int, Any] = field(default_factory=dict, repr=False, compare=False)

    def at(self, x_range: Any, y_range: Any) -> Any:
        """Return the rows a view shows, with outlines as detailed as it needs.

        A line of several parts comes as a row for each. A view with nothing in it gets the first row, which lies
        outside: the engine cannot colour a layer that has no row at all.

        Args:
            x_range: The left and the right edge of the view, or `None` for the whole layer.
            y_range: Its lower and upper edge.

        Returns:
            Some of the rows, with every column. An outline that shrinks to a dot is left out.
        """
        west, south, east, north = self.shapes.total_bounds
        left, right = x_range or (west, east)
        lower, upper = y_range or (south, north)
        boxes = self.shapes.bounds.to_numpy()
        width, height = boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]
        shown = (
            (boxes[:, 0] <= right)
            & (boxes[:, 2] >= left)
            & (boxes[:, 1] <= upper)
            & (boxes[:, 3] >= lower)
        )
        view = float((right - left) * (upper - lower))
        if self.display_threshold is not None and view > 0:
            # By its longer side, so that a road along an axis counts for its length.
            shown &= np.maximum(width, height) ** 2 >= self.display_threshold * view
        outlines = self._outlines(self._level(view)).to_numpy()[shown]
        rows = self.shapes.loc[shown].set_geometry(outlines, crs=self.shapes.crs)
        rows = rows.loc[~rows.geometry.is_empty]
        if rows.geom_type.str.startswith("Multi").any() and not self._has_area:
            # A small ring becomes a line back to its own start. The engine takes a line of several parts for broken
            # when one of them is such a dot, and leaves all of it out.
            parts = rows.geometry.reset_index(drop=True).explode(index_parts=False)
            rows = rows.iloc[parts.index].set_geometry(parts.to_numpy(), crs=rows.crs)
        ends = rows.bounds.to_numpy()
        rows = rows.loc[(ends[:, :2] < ends[:, 2:]).any(axis=1)]
        return rows if len(rows) else self.shapes.iloc[:1]

    @property
    def _has_area(self) -> bool:
        """Whether the shapes are polygons rather than lines."""
        return bool(self.shapes.geom_type.str.contains("Polygon").any())

    @property
    def _size(self) -> float:
        """The size of a view of the whole layer: the side of a square that is as large."""
        west, south, east, north = self.shapes.total_bounds
        sides = (east - west), (north - south)
        return float(np.sqrt(sides[0] * sides[1]) or max(sides))

    def _level(self, view: float) -> int:
        """Return how often the whole has to be halved to come to a view.

        Args:
            view: The area of the view.

        Returns:
            The zoom level: 0 for the whole layer, up to `zoom_levels` closer by, below 0 from further away.
        """
        if not all(size > 0 for size in (view, self._size)):  # nor when it is NaN
            return 0
        halvings = np.ceil(np.log2(self._size / np.sqrt(view)))
        return int(min(halvings, self.zoom_levels))

    def _outlines(self, level: int) -> Any:
        """Return every outline as a zoom level shows it.

        Args:
            level: The zoom level.

        Returns:
            The simplified geometry of the whole layer. Only the last level is kept.
        """
        if level not in self._simplified:
            tolerance = self._size * 2.0**-level * self.tolerance_factor
            outlines = self.shapes.geometry.simplify(
                tolerance, preserve_topology=self.preserve_topology
            )
            self._simplified.clear()
            self._simplified[level] = outlines
        return self._simplified[level]
