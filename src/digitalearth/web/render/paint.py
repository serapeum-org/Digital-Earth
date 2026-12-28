"""Compile what a layer describes into what the page draws it with.

`Encoding` says what drives a channel in terms every tier shares: a field, a scale and the range it is stretched into.
MapLibre draws from its own expression language, evaluated in the browser for each feature. This is the translation for
the channels that are magnitudes — size and width. Colour has its own, in
:class:`~digitalearth.web.builders.vector.VectorMixin`, because a colour has to be sampled from a colormap first.
"""

from collections.abc import Iterator, Mapping, Sequence
from typing import Any

import numpy as np

from digitalearth.base.spec import Encoding, LayerSpec, Scale

__all__ = [
    "bivariate_expression",
    "cog_colors",
    "columns_read",
    "numeric_encoding",
    "numeric_expression",
    "require_numbers",
]

#: The recipe whose three bands are read as hue, saturation and value.
_HSV = "hsv_composite"

#: The values a deck.gl builder records that name a column of its rows.
_ROW_COLUMNS = ("column", "height", "ids", "timestamps", "weight", "z_column")


def columns_read(layer: LayerSpec) -> list[str]:
    """Return the names a layer's drawing looks up in its data.

    Args:
        layer: The layer's description.

    Returns:
        Each name once: those that drive an encoding, those a paint, layout, cluster or filter expression gets, those
        the rows of a deck.gl layer are built from, and those a viewer filters, lists or counts it by. An expression may
        also get a property that is only sometimes there. A `field` names its band.

    Examples:
        - A label names its column in the text expression, and nowhere else:
            ```python
            >>> import geopandas as gpd
            >>> from shapely.geometry import Point
            >>> from digitalearth.web import WebMap
            >>> from digitalearth.web.render.paint import columns_read
            >>> towns = gpd.GeoDataFrame({"town": ["Edam"]}, geometry=[Point(5.05, 52.51)], crs=4326)
            >>> m = WebMap().labels(towns, "town", name="names")
            >>> columns_read(m.get_layer("names"))
            ['town']

            ```
    """
    props = layer.symbology.props
    # The browser works these out for each cluster, or each square of a density, so no feature has them.
    made = {*(props.get("cluster_properties") or ()), props.get("measured")}
    named = [encoding.field for encoding in layer.symbology.encodings.values()]
    named += [props.get(key) for key in _ROW_COLUMNS]
    named += [held["column"] for held in props.get("viewer_filters") or ()]
    named += (props.get("charts") or {}).get("columns", ())
    named += (props.get("table") or {}).get("columns", ())
    named += [held["column"] for held in props.get("linked_charts") or ()]
    expressions = (
        props.get("paint"),
        props.get("layout"),
        props.get("cluster_properties"),
        layer.filter,
    )
    return list(
        dict.fromkeys(
            name
            for name in (*named, *_gotten(expressions))
            if isinstance(name, str) and name not in made
        )
    )


def _gotten(value: Any) -> Iterator[str]:
    """Yield the name of every `["get", name]` inside a MapLibre value.

    Args:
        value: A paint or layout mapping, an expression, or anything one holds.

    Yields:
        The names, in the order they are met.
    """
    if isinstance(value, Mapping):
        value = tuple(value.values())
    if not isinstance(value, (list, tuple)):
        return
    if len(value) == 2 and value[0] == "get" and isinstance(value[1], str):
        yield value[1]
        return
    for part in value:
        yield from _gotten(part)


def require_numbers(layer: LayerSpec, table: Any, *, caller: str) -> None:
    """Refuse a table whose columns do not hold the numbers a layer is drawn from.

    Args:
        layer: The layer's description.
        table: The new features. One without rows has no values to refuse.
        caller: The public method, for the messages.

    Raises:
        ValueError: by the rules of the builders. A size or width column takes numbers only. A colour ramp, a heat
            map's weight and a cluster's total also take text that reads as a number, and flags.
    """
    props, columns = layer.symbology.props, [str(name) for name in table.columns]
    if not len(table):
        return
    ramps = [*_gotten(props.get("cluster_properties"))]
    ramps += _gotten((props.get("paint") or {}).get("heatmap-weight"))
    ramps += (props.get("bivariate") or {}).get("columns", ())
    for channel, encoding in layer.symbology.encodings.items():
        name, scale = encoding.field, encoding.scale
        if name not in columns or scale is None or scale.is_categorical:
            continue
        if channel in {"size", "width"}:
            span = encoding.output_range
            numeric_encoding(channel, name, table[name], span, caller=caller)
        else:
            ramps.append(name)
    for name in dict.fromkeys(ramps):
        if name not in columns:
            continue
        try:
            np.asarray(table[name].dropna(), dtype=float)
        except (TypeError, ValueError):
            raise ValueError(
                f"{caller}: layer {layer.id!r} needs numbers in the column {name!r}, and the new data holds others"
            ) from None


def numeric_encoding(
    channel: str, column: str, values: Any, output_range: Any, *, caller: str
) -> Encoding:
    """Bind a numeric channel to a column, over the column's own span.

    Args:
        channel: `"size"` or `"width"`.
        column: The column that drives it.
        values: The column's values.
        output_range: `(smallest, largest)` in pixels, for the lowest and the highest value.
        caller: The public method, for the messages.

    Returns:
        The encoding. Size grows in a straight line with the value.

    Raises:
        ValueError: when the range is not two finite numbers in increasing order from zero up, or when the column
            holds text, true/false, or no numbers.
    """
    argument = f"{channel}_range"
    try:
        low, high = (float(bound) for bound in output_range)
    except (TypeError, ValueError):
        low = high = float("nan")
    if not (0 <= low < high < float("inf")):
        raise ValueError(
            f"{caller} needs {argument}= as (smallest, largest) in pixels, from 0 up; got {output_range!r}"
        )
    if any(isinstance(value, (str, bool, np.bool_)) for value in values):
        # NumPy would read "100" and True as numbers and the browser does not, so the scale would span values nothing
        # is drawn from.
        raise ValueError(
            f"{caller} needs {channel}_column= to hold numbers; column {column!r} holds text or true/false. Convert it "
            f"first, for example with pandas.to_numeric or astype(int)"
        )
    try:
        numbers = np.asarray(values, dtype=float)
    except (TypeError, ValueError):
        numbers = np.empty(0)
    finite = numbers[np.isfinite(numbers)]
    if finite.size == 0:
        raise ValueError(
            f"{caller} needs {channel}_column= to hold numbers; column {column!r} has none"
        )
    # `from_finite` widens a column of one value, so there is always a span to stretch over.
    scale = Scale.from_limits(*Scale.from_finite(finite).as_limits())
    return Encoding.by_field(channel, column, scale=scale, output_range=(low, high))


def numeric_expression(encoding: Encoding, *, missing: float) -> Any:
    """Compile a numeric channel into the value MapLibre paints with.

    Args:
        encoding: The channel. One driven by a field carries a numeric scale and an `output_range`.
        missing: What a feature without a number is drawn at. MapLibre fails on arithmetic over `null`, and would
            drop the feature.

    Returns:
        The constant itself, or a `["case", ...]` expression that agrees with `Encoding.resolve` for every value: a
        `step` over the class edges of a classified scale, and an `interpolate` over the limits of any other. Both
        hold a value outside the scale at the nearest end.

    Examples:
        - A continuous scale is a straight line between two sizes:
            ```python
            >>> from digitalearth.base.spec import Encoding, Scale
            >>> from digitalearth.web.render.paint import numeric_expression
            >>> size = Encoding.by_field(
            ...     "size", "pop", scale=Scale.from_limits(0.0, 100.0), output_range=(4.0, 20.0)
            ... )
            >>> numeric_expression(size, missing=4.0)[2]
            ['interpolate', ['linear'], ['get', 'pop'], 0.0, 4.0, 100.0, 20.0]

            ```
        - A constant is drawn as it is:
            ```python
            >>> from digitalearth.base.spec import Encoding
            >>> from digitalearth.web.render.paint import numeric_expression
            >>> numeric_expression(Encoding.constant("size", 6.0), missing=4.0)
            6.0

            ```
    """
    if encoding.is_constant or encoding.scale is None or encoding.output_range is None:
        return encoding.value
    value = ["get", encoding.field]
    body: list[Any]
    if encoding.scale.is_classified:
        ranges = encoding.scale.class_ranges()
        # Read at each class's middle: an edge belongs to the class below it, so resolving where a class starts
        # answers with its neighbour's size.
        sizes = encoding.resolve([(low + high) / 2 for low, high in ranges])
        body = ["step", value, sizes[0]]
        for (start, _), size in zip(ranges[1:], sizes[1:]):
            body += [start, size]
    else:
        lowest, highest = encoding.scale.as_limits()
        small, large = encoding.output_range
        body = ["interpolate", ["linear"], value, lowest, small, highest, large]
    return ["case", ["==", ["typeof", value], "number"], body, missing]


def bivariate_expression(
    columns: tuple[str, str],
    edges: tuple[Any, Any],
    matrix: Any,
    missing: str,
) -> list[Any]:
    """Compile two classified columns into the MapLibre expression that picks a colour from a square of them.

    Args:
        columns: The two columns.
        edges: The class edges of each.
        matrix: The colours, by the first column's class and then the second's.
        missing: The colour of a feature without a number in one of the columns.

    Returns:
        The expression. A value on an edge belongs to the class above it, and one outside all classes to the nearest,
        as :func:`~digitalearth.base.raster_classes.class_index` puts them.

    Examples:
        - Two classes a side:
            ```python
            >>> from digitalearth.web.render.paint import bivariate_expression
            >>> square = (("#00f", "#0f0"), ("#f00", "#fff"))
            >>> steps = bivariate_expression(("a", "b"), ((0, 1, 2), (0, 5, 9)), square, "#ccc")[2]
            >>> steps[2], steps[3], steps[4]
            (['step', ['get', 'b'], '#00f', 5.0, '#0f0'], 1.0, ['step', ['get', 'b'], '#f00', 5.0, '#fff'])

            ```
    """
    first, second = columns

    def steps(column: str, inner: Sequence[Any], cut: Any) -> Any:
        """Pick one of `inner` by the class of a column's value."""
        rest = [
            part
            for edge, value in zip(cut[1:-1], inner[1:])
            for part in (float(edge), value)
        ]
        # A column of mostly one value has one class, and MapLibre refuses steps without an edge between them.
        return ["step", ["get", column], inner[0], *rest] if rest else inner[0]

    rows = [steps(second, list(row), edges[1]) for row in matrix]
    numbers = [["==", ["typeof", ["get", column]], "number"] for column in columns]
    return ["case", ["all", *numbers], steps(first, rows, edges[0]), missing]


def cog_colors(props: Mapping[str, Any]) -> dict[str, Any] | None:
    """Work out how the page paints the values of a raster file it reads by itself.

    Args:
        props: A raster layer's recorded props: a colormap and its limits for one band, or a composite's bands and the
            limits of each, and how the file stores its numbers.

    Returns:
        The `bands` to read, the `ranges` they span, and either a `table` of colours or the `recipe` that mixes three
        bands. The table's first and last entries are for values below and above the range. With them go `unpack` and
        `opaque_bits`, when :func:`~digitalearth.web.builders.cog.packing` recorded them. `None` when the file is
        painted as it describes itself.

    Examples:
        - The ends of the range take the ends of the colormap:
            ```python
            >>> from digitalearth.web.render.paint import cog_colors
            >>> colors = cog_colors({"cmap": "gray", "vmin": 0, "vmax": 10, "band": 1})
            >>> colors["bands"], colors["ranges"], len(colors["table"])
            ([1], [[0.0, 10.0]], 258)
            >>> colors["table"][1], colors["table"][-2]
            ([0, 0, 0, 255], [255, 255, 255, 255])

            ```
        - Three bands are mixed in the page:
            ```python
            >>> from digitalearth.web.render.paint import cog_colors
            >>> cog_colors({"via": "rgb_composite", "bands": (3, 2, 1), "limits": ((0, 1), (0, 1), (0, 1))})["recipe"]
            'rgb'

            ```
    """
    if props.get("as_stored"):
        return None
    packed = props.get("unpack")
    stored: dict[str, Any] = {}
    if packed is not None:
        stored["unpack"] = [list(pair) for pair in packed]
    if props.get("opaque_bits") is not None:
        stored["opaque_bits"] = int(props["opaque_bits"])
    if props.get("via") is not None:
        # A band with nothing to measure has no value to stretch either; the page draws those cells transparent.
        spans = [
            [0.0, 1.0] if None in pair else [float(value) for value in pair]
            for pair in props["limits"]
        ]
        return {
            "bands": [int(band) for band in props["bands"]],
            "ranges": spans,
            "recipe": "hsv" if props["via"] == _HSV else "rgb",
            **stored,
        }
    from digitalearth.base.symbology import as_colormap

    ramp = as_colormap(props["cmap"])
    entries = [-1, *range(ramp.N), ramp.N]
    return {
        "bands": [int(props.get("band", 1))],
        "ranges": [[float(props["vmin"]), float(props["vmax"])]],
        "table": np.asarray(ramp(np.array(entries), bytes=True)).tolist(),
        **stored,
    }
