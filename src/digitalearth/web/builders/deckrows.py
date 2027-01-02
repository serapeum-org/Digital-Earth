"""What every deck.gl drawer shares: rows, the hover details they carry, and the drawing they become.

A deck.gl layer is a template — its class, its accessors, its constants — and a list of rows for the accessors to read.
Each drawer works out its own rows and hands them here, so what is common to all of them is written once: the id, the
route onto the page's one overlay, and the attributes a tooltip shows.
"""

import html
from collections.abc import Mapping
from typing import Any

import numpy as np

from digitalearth.base.raster_classes import class_index
from digitalearth.base.spec import LayerSpec
from digitalearth.base.symbology import MISSING_COLOR, is_null
from digitalearth.web.core.base import placed_features
from digitalearth.web.decoration.details import recorded_details

__all__ = [
    "BINNED_DECK_KINDS",
    "FEATURE_DECK_KINDS",
    "deck_drawn",
    "deck_tooltip",
    "in_range",
    "placed_in_range",
    "row_colors",
    "row_numbers",
    "whole_turns",
    "with_hover_rows",
]

#: The deck.gl kinds drawn from one row per feature, so a tooltip has attributes to show.
FEATURE_DECK_KINDS: frozenset[str] = frozenset(
    {
        "deck_scatter",
        "deck_polygons",
        "deck_arc",
        "deck_trips",
        "deck_cells",
        "deck_columns",
        "point_cloud",
    }
)


#: The deck.gl kinds that bin points themselves, so a row on the map is a bin and not one of the caller's features.
BINNED_DECK_KINDS: frozenset[str] = frozenset({"deck_hexbin", "deck_grid"})


def whole_turns(west: Any, east: Any = None) -> Any:
    """Return how far places or shapes are from the range of longitudes that a deck.gl layer is seen in.

    A table can count its longitudes from 0 to 360. The browser wraps those of its own layers, and draws nothing of a
    deck.gl layer at 255 degrees for a viewer who looks at 105 degrees west, which is the same place.

    Args:
        west: The longitudes of places, or of the western ends of shapes, in degrees.
        east: The longitudes of the eastern ends; `None` for places.

    Returns:
        The degrees to take off each, a multiple of 360. It is 0 from -180 to 180, both included, and for a shape that
        lies partly in that range: moved, it would no longer be seen from the side where it is seen now.

    Examples:
        - Denver, counted from 0 to 360, and the two ends of the range:
            ```python
            >>> from digitalearth.web.builders.deckrows import whole_turns
            >>> whole_turns([255.0, -180.0, 180.0]).tolist()
            [360.0, 0.0, 0.0]

            ```
        - A flight from Auckland to Honolulu, across the date line, and one from Honolulu to Los Angeles:
            ```python
            >>> from digitalearth.web.builders.deckrows import whole_turns
            >>> whole_turns([174.8, 202.1], [202.1, 241.6]).tolist()
            [0.0, 360.0]

            ```
    """
    first = np.asarray(west, dtype=float)
    last = first if east is None else np.asarray(east, dtype=float)
    middle = (first + last) / 2
    seen = (np.abs(middle) <= 180) | ((first < 180) & (last > -180))
    return np.where(seen, 0.0, 360 * np.floor((middle + 180) / 360))


def in_range(frame: Any) -> Any:
    """Return a table with every shape between 180 degrees west and 180 degrees east, or across the date line.

    Args:
        frame: The table, in longitude and latitude.

    Returns:
        The table itself when nothing has to move, and otherwise a copy. A shape moves as a whole, by whole turns.

    Examples:
        - Denver and Utrecht, counted from 0 to 360:
            ```python
            >>> from pyramids.feature import FeatureCollection
            >>> from digitalearth.web.builders.deckrows import in_range
            >>> cities = FeatureCollection.from_xyz([255.0, 5.0], [39.75, 52.0], crs=4326)
            >>> in_range(cities).geometry.x.tolist()
            [-105.0, 5.0]

            ```
    """
    shapes = frame.geometry
    edges = shapes.bounds
    turns = whole_turns(edges["minx"], edges["maxx"])
    away = np.unique(turns[np.isfinite(turns) & (turns != 0)])
    if not away.size:
        return frame
    for turn in away.tolist():
        shapes = shapes.where(turns != turn, shapes.translate(xoff=-turn))
    return frame.assign(**{shapes.name: shapes})


def placed_in_range(web_map: Any, data: Any, layer: LayerSpec) -> Any:
    """Return a drawer's source in longitude and latitude, where a deck.gl layer is seen.

    Args:
        web_map: The map being drawn.
        data: The layer's source.
        layer: The layer's description.

    Returns:
        The table that :func:`~digitalearth.web.core.base.placed_features` makes, as :func:`in_range` leaves it.

    Raises:
        TypeError: when the source is not a vector layer, and OffLimbError when none of it can be placed and the map
            is `strict`, both from :func:`~digitalearth.web.core.base.placed_features`.
    """
    return in_range(placed_features(web_map, data, layer))


def row_colors(fill: Mapping[str, Any], values: Any) -> list[list[int]]:
    """Return each row's colour, read off the same classification the legend shows.

    Args:
        fill: The classification: its `kind`, its `values` — categories, class edges or ramp stops — and their
            `colors`.
        values: The column's values, one per row.

    Returns:
        One `[red, green, blue, alpha]` per row, 0 to 255. A row without a value, or with a category the
        classification does not hold, takes the colour every tier draws missing data in.

    Examples:
        - A value on an inner edge opens the class above it, as MapLibre's `step` has it, and one beyond the last
          edge takes the last class:
            ```python
            >>> from digitalearth.web.builders.deckrows import row_colors
            >>> fill = {"kind": "graduated", "values": [0, 10, 20], "colors": ["#ff0000", "#0000ff"]}
            >>> row_colors(fill, [9.9, 10, 35])
            [[255, 0, 0, 255], [0, 0, 255, 255], [0, 0, 255, 255]]

            ```
        - A row without a value is drawn in the colour for missing data:
            ```python
            >>> from digitalearth.web.builders.deckrows import row_colors
            >>> fill = {"kind": "categorical", "values": ["clay", "sand"], "colors": ["#ff0000", "#0000ff"]}
            >>> row_colors(fill, ["sand", None])
            [[0, 0, 255, 255], [204, 204, 204, 255]]

            ```

    See Also:
        digitalearth.base.raster_classes.class_index: the rule that puts a number in a class.
    """
    from matplotlib.colors import to_rgba_array

    palette = np.round(to_rgba_array([*fill["colors"], MISSING_COLOR]) * 255)
    missing = len(palette) - 1
    stops = list(fill["values"])
    items = list(values)
    if fill["kind"] == "categorical":
        place = {stop: index for index, stop in enumerate(stops)}
        chosen = palette[
            [missing if is_null(item) else place.get(item, missing) for item in items]
        ]
    else:
        numbers = np.array(row_numbers(items), dtype=float)
        if fill["kind"] == "graduated":
            # A missing number is class -1, which is the last colour of the palette: the one for missing data.
            chosen = palette[class_index(numbers, stops)]
        else:
            chosen = np.stack(
                [np.interp(numbers, stops, palette[:-1, part]) for part in range(4)],
                axis=1,
            )
        chosen = np.where(np.isfinite(numbers)[:, None], chosen, palette[missing])
    rounded: list[list[int]] = np.round(chosen).astype(int).tolist()
    return rounded


def row_numbers(values: Any) -> list[float | None]:
    """Return a column as plain numbers, for a page to carry.

    Args:
        values: The column's values.

    Returns:
        One number per row, and `None` where there is none.
    """
    return [None if is_null(value) else float(value) for value in values]


def _row_value(value: Any) -> Any:
    """Return an attribute as JSON can hold it.

    Args:
        value: One value of a column, in Python's own types.

    Returns:
        `None` for a missing value, a date or a time as ISO text, and text for whatever else JSON has no word for.
    """
    if is_null(value):
        return None
    if isinstance(value, (str, int, float)):
        return value
    return value.isoformat() if hasattr(value, "isoformat") else str(value)


def with_hover_rows(deck_layer: dict, layer: LayerSpec, placed: Any) -> dict:
    """Return a deck.gl layer whose rows carry what its tooltip reads.

    A row holds only what the layer draws, because every attribute on it is sent once per feature. The columns a
    tooltip shows are added when there is one, under `properties`, where a GeoJSON row already keeps them. A table that
    goes as numbers keeps them by column.

    Args:
        deck_layer: The deck.gl JSON layer a drawer built, with its `data`.
        layer: The layer's description.
        placed: The features the rows were built from, one per row and in the same order.

    Returns:
        The same layer when it has no tooltip, else a copy deck.gl can pick from.
    """
    details = recorded_details(layer).get("hover")
    if details is None:
        return deck_layer
    rows = deck_layer["data"]
    names = details.properties("hover")
    if "columns" in rows:
        shown = {
            name: [_row_value(value) for value in placed[name].tolist()]
            for name in names
        }
        rows = {**rows, "properties": shown}
    elif isinstance(rows, list):
        columns = [placed[name].tolist() for name in names]
        rows = [
            {
                **row,
                "properties": {
                    name: _row_value(value) for name, value in zip(names, values)
                },
            }
            for row, values in zip(rows, zip(*columns))
        ]
    return {**deck_layer, "data": rows, "pickable": True}


def deck_tooltip(layer: LayerSpec) -> str | None:
    """Return the template deck.gl fills in when one of this layer's rows is hovered.

    Args:
        layer: The layer's description.

    Returns:
        The template, or `None` when the layer has no tooltip.
    """
    props = layer.symbology.props
    if layer.kind in BINNED_DECK_KINDS and "hover" in (props.get("interactions") or {}):
        # A bin is not one of the caller's rows: deck.gl reports the points it holds and the value it is
        # coloured by.
        lines = "<b>count</b>: {{ points.length }}<br>"
        if props.get("weight") is not None:
            aggregate = str(props["deck"].get("colorAggregation", "SUM")).lower()
            name = html.escape(f"{aggregate} of {props['weight']}")
            lines += f"<b>{name}</b>: {{{{ colorValue }}}}<br>"
        return lines
    details = recorded_details(layer).get("hover")
    if details is None or layer.kind not in FEATURE_DECK_KINDS:
        return None
    return details.template("hover", prefix="properties.")


def deck_drawn(layer: LayerSpec, template: Any, rows: Any, placed: Any = None) -> Any:
    """Return the drawing of one deck.gl layer.

    Args:
        layer: The layer's description.
        template: The deck.gl JSON the builder recorded: the class, the accessors and the constants.
        rows: The data the accessors read — a list of rows, a GeoJSON collection, or a table as numbers.
        placed: The features the rows were built from, one per row, for a tooltip to show their attributes. `None`
            for a layer whose cells are not the caller's features.

    Returns:
        A :class:`~digitalearth.web.render.renderer.DrawnLayer` on the deck route.
    """
    from digitalearth.web.render.renderer import DECK_ROUTE, DrawnLayer

    built = {**template, "id": layer.id, "data": rows}
    if placed is not None:
        built = with_hover_rows(built, layer, placed)
    return DrawnLayer(source_id=None, source_spec=None, layer=built, route=DECK_ROUTE)
