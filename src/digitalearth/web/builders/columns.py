"""A large table as numbers: what its shapes are, written as bytes instead of text.

A page holds the features of a deck.gl layer as GeoJSON, which spells out every coordinate and carries every column of
the table. That is easy to read and heavy: 200,000 points take 38 MB. From `PACKED_FROM` features on, a layer sends its
coordinates as the bytes of 64-bit numbers, and only the columns its tooltip shows. deck.gl gets them as typed arrays,
the form it needs them in on the graphics card.

The layout is GeoArrow's: one list of coordinates, and lists of where each ring, part and feature starts. It needs no
Arrow library, in Python or on the page: `de_columns.js` reads it.
"""

from base64 import b64encode
from typing import Any

import numpy as np

__all__ = ["PACKED_FROM", "packed_array", "packed_shapes"]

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


def packed_shapes(geometry: Any) -> dict[str, Any] | None:
    """Write points or polygons as columns of numbers.

    Args:
        geometry: The shapes, one per feature, in the CRS they are drawn in.

    Returns:
        Under `columns`: the `position` of every point or corner; for polygons also where each `ring` starts in that
        list, each `part` in the list of rings, and each `shape` in the list of parts; and the row each shape has in the
        table (`feature`), when some of the table's rows have none. `None` for shapes that are neither all points nor
        all polygons.

    Examples:
        - A square is a ring of five corners:
            ```python
            >>> from shapely.geometry import box
            >>> from digitalearth.web.builders.columns import packed_shapes
            >>> sorted(packed_shapes([box(0, 0, 1, 1)])["columns"])
            ['part', 'position', 'ring']

            ```
        - A line has no columns to go in:
            ```python
            >>> from shapely.geometry import LineString
            >>> from digitalearth.web.builders.columns import packed_shapes
            >>> print(packed_shapes([LineString([(0, 0), (1, 1)])]))
            None

            ```
    """
    import shapely

    every = np.asarray(geometry, dtype=object)
    kept = np.flatnonzero(~(shapely.is_missing(every) | shapely.is_empty(every)))
    shapes = every[kept]
    types = {
        shapely.GeometryType(each) for each in np.unique(shapely.get_type_id(shapes))
    }
    if types == {shapely.GeometryType.POINT}:
        columns = {"position": packed_array(shapely.get_coordinates(shapes))}
    elif types and types <= {
        shapely.GeometryType.POLYGON,
        shapely.GeometryType.MULTIPOLYGON,
    }:
        _, corners, starts = shapely.to_ragged_array(shapes, include_z=False)
        columns = {"position": packed_array(corners)}
        for name, start in zip(("ring", "part", "shape"), starts):
            columns[name] = packed_array(start.astype(np.uint32))
    else:
        return None
    if len(kept) < len(every):
        columns["feature"] = packed_array(kept.astype(np.uint32))
    return {"columns": columns}
