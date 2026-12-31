"""A large table as numbers: what its shapes are, written as bytes instead of text.

A page holds the features of a deck.gl layer as GeoJSON, which spells out every coordinate and carries every column of
the table. That is easy to read and heavy: 200,000 points take 38 MB. From `PACKED_FROM` features on, a layer sends its
coordinates as the bytes of 64-bit numbers, and only the columns its tooltip shows. deck.gl gets them as typed arrays,
the form it needs them in on the graphics card.

The layout is GeoArrow's: one list of coordinates, and lists of where each ring, part and feature starts. It needs no
Arrow library, in Python or on the page: `de_columns.js` reads it.
"""

from base64 import b64decode, b64encode
from collections.abc import Mapping
from itertools import pairwise
from typing import Any

import numpy as np

__all__ = ["PACKED_FROM", "packed_array", "packed_shapes", "plain_layer"]

#: From how many features on a table goes to the page as numbers. A smaller one stays GeoJSON, which a person can read.
PACKED_FROM = 5_000


def packed_array(values: Any) -> dict[str, Any]:
    """Write numbers as a page takes them.

    Args:
        values: A list of numbers, or a table of them with a row for each point.

    Returns:
        Their `type`, how many of them make up one row (`size`), and the bytes in base64 (`value`), the lowest byte of a
        number first.

    Examples:
        - Two places on a map, of 16 bytes each:
            ```python
            >>> from digitalearth.web.builders.columns import packed_array
            >>> held = packed_array([[4.9, 52.4], [5.1, 52.1]])
            >>> held["type"], held["size"], len(held["value"])
            ('float64', 2, 44)

            ```
        - The numbers come back as they were:
            ```python
            >>> import base64
            >>> import numpy as np
            >>> from digitalearth.web.builders.columns import packed_array
            >>> np.frombuffer(base64.b64decode(packed_array([4.9, 52.4])["value"])).tolist()
            [4.9, 52.4]

            ```
    """
    numbers = np.asarray(values)
    return {
        "type": numbers.dtype.name,
        "size": 1 if numbers.ndim == 1 else numbers.shape[1],
        "value": b64encode(
            numbers.astype(numbers.dtype.newbyteorder("<")).tobytes()
        ).decode("ascii"),
    }


def _starts(sizes: Any) -> dict[str, Any]:
    """Return where each of some runs starts, and where the last one ends, as a page takes it.

    Args:
        sizes: How long each run is.

    Returns:
        One number more than there are runs, packed.
    """
    return packed_array(np.concatenate([[0], np.cumsum(sizes)]).astype(np.uint32))


def _ring_sizes(parts: Any) -> tuple[np.ndarray, np.ndarray]:
    """Count the rings of some polygons, and the corners of each ring.

    Args:
        parts: The polygons, a GeoSeries without any of several parts.

    Returns:
        How many rings each polygon has, and how many corners each ring, the outer one of a polygon first.
    """
    holes = parts.count_interior_rings().to_numpy()
    corners = parts.count_coordinates().to_numpy()
    first = np.cumsum(1 + holes) - (1 + holes)
    sizes = np.zeros(int(np.sum(1 + holes)), dtype=np.int64)
    sizes[first] = corners
    for row in np.flatnonzero(holes):
        inner = [len(ring.coords) for ring in parts.iloc[row].interiors]
        sizes[first[row] + 1 : first[row] + 1 + len(inner)] = inner
        sizes[first[row]] -= sum(inner)
    return 1 + holes, sizes


def packed_shapes(geometry: Any) -> dict[str, Any] | None:
    """Write points or polygons as columns of numbers.

    Args:
        geometry: The shapes, a GeoSeries in the CRS they are drawn in.

    Returns:
        Under `columns`: the `position` of every point or corner, with its height when any of them has one; for polygons
        also where each `ring` starts in that list, and each `part` in the list of rings; where each `shape` starts in
        the list of parts, when one has several; and the row each shape has in the table (`feature`), when some of the
        table's rows have none. `None` for shapes that are neither all points nor all polygons.

    Examples:
        - A square is a ring of five corners:
            ```python
            >>> import geopandas as gpd
            >>> from shapely.geometry import box
            >>> from digitalearth.web.builders.columns import packed_shapes
            >>> sorted(packed_shapes(gpd.GeoSeries([box(0, 0, 1, 1)]))["columns"])
            ['part', 'position', 'ring']

            ```
        - A height is a third number for every point, and 0 for one without:
            ```python
            >>> import geopandas as gpd
            >>> from shapely.geometry import Point
            >>> from digitalearth.web.builders.columns import _numbers, packed_shapes
            >>> wells = gpd.GeoSeries([Point(5, 52, 30), Point(6, 52)])
            >>> _numbers(packed_shapes(wells)["columns"]["position"]).tolist()
            [[5.0, 52.0, 30.0], [6.0, 52.0, 0.0]]

            ```
        - A line has no columns to go in:
            ```python
            >>> import geopandas as gpd
            >>> from shapely.geometry import LineString
            >>> from digitalearth.web.builders.columns import packed_shapes
            >>> print(packed_shapes(gpd.GeoSeries([LineString([(0, 0), (1, 1)])])))
            None

            ```
    """
    kept = np.flatnonzero(~(geometry.isna() | geometry.is_empty).to_numpy())
    shapes = geometry.iloc[kept].reset_index(drop=True)
    types = set(shapes.geom_type)
    high = bool(shapes.has_z.any())
    corners = shapes.get_coordinates(include_z=high).to_numpy()
    # Among shapes with a height, one without lies on the ground.
    columns = {"position": packed_array(np.nan_to_num(corners) if high else corners)}
    if types and types <= {"Polygon", "MultiPolygon"}:
        parts = shapes.explode(index_parts=False)
        rings, sizes = _ring_sizes(parts)
        columns |= {"ring": _starts(sizes), "part": _starts(rings)}
        if len(parts) > len(shapes):
            columns["shape"] = _starts(np.bincount(parts.index))
    elif types != {"Point"}:
        return None
    if len(kept) < len(geometry):
        columns["feature"] = packed_array(kept.astype(np.uint32))
    return {"columns": columns}


def _numbers(column: Mapping[str, Any]) -> np.ndarray:
    """Read a column that :func:`packed_array` wrote.

    Args:
        column: The column.

    Returns:
        The numbers, one row for each point when several of them make up one.
    """
    kind = np.dtype(column["type"]).newbyteorder("<")
    numbers = np.frombuffer(b64decode(column["value"]), dtype=kind)
    return numbers if column["size"] == 1 else numbers.reshape(-1, column["size"])


def _geometries(columns: Mapping[str, np.ndarray]) -> list[dict[str, Any]]:
    """Return the shapes of a table as GeoJSON has them.

    Args:
        columns: The columns of the table, as numbers.

    Returns:
        A geometry for each shape.
    """
    places = columns["position"].tolist()
    if "part" not in columns:
        return [{"type": "Point", "coordinates": place} for place in places]

    def between(starts: np.ndarray, held: list) -> list[list]:
        """Cut a list where each of its runs starts."""
        return [held[low:high] for low, high in pairwise(starts.tolist())]

    parts = between(columns["part"], between(columns["ring"], places))
    if "shape" not in columns:
        return [{"type": "Polygon", "coordinates": rings} for rings in parts]
    return [
        {"type": "Polygon", "coordinates": held[0]}
        if len(held) == 1
        else {"type": "MultiPolygon", "coordinates": held}
        for held in between(columns["shape"], parts)
    ]


def plain_layer(layer: Mapping[str, Any]) -> dict[str, Any]:
    """Return a deck.gl layer that any page with deck.gl can read.

    Args:
        layer: The layer, as this map draws it. Its table may be columns, which only `de_columns.js` reads.

    Returns:
        A copy. Columns are GeoJSON again, or rows for a cloud of points, with the attributes a tooltip shows. Other
        data is the layer's own.

    Examples:
        - A point of a cloud, which the layer reads by name again:
            ```python
            >>> from digitalearth.web.builders.columns import packed_array, plain_layer
            >>> place = packed_array([[4.9, 52.4, 3.0]])
            >>> plain_layer({"@@type": "PointCloudLayer", "data": {"columns": {"position": place}}})["data"]
            [{'position': [4.9, 52.4, 3.0]}]

            ```
        - A layer that names an address is left as it is:
            ```python
            >>> from digitalearth.web.builders.columns import plain_layer
            >>> plain_layer({"@@type": "Tile3DLayer", "data": "https://a.org/tileset.json"})["data"]
            'https://a.org/tileset.json'

            ```
    """
    data = layer.get("data")
    if not (isinstance(data, Mapping) and "columns" in data):
        return dict(layer)
    columns = {name: _numbers(column) for name, column in data["columns"].items()}
    shown = data.get("properties") or {}

    def attributes(row: int) -> dict[str, Any]:
        """Return what a tooltip shows of one row of the table."""
        return {name: values[row] for name, values in shown.items()}

    if layer["@@type"] != "GeoJsonLayer":
        rows = [{"position": place} for place in columns["position"].tolist()]
        plain = {**layer, "data": rows}
        if shown:
            for at, row in enumerate(rows):
                row["properties"] = attributes(at)
        if "color" in columns:
            plain["getColor"] = "@@=color"
            for row, colour in zip(rows, columns["color"].tolist()):
                row["color"] = colour
        return plain
    shapes = _geometries(columns)
    places = columns.get("feature", np.arange(len(shapes)))
    features = [
        {"type": "Feature", "geometry": geometry, "properties": attributes(row)}
        for geometry, row in zip(shapes, places.tolist())
    ]
    return {**layer, "data": {"type": "FeatureCollection", "features": features}}
