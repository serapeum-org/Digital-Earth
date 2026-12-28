"""What every deck.gl drawer shares: rows, the hover details they carry, and the drawing they become.

A deck.gl layer is a template — its class, its accessors, its constants — and a list of rows for the accessors to read.
Each drawer works out its own rows and hands them here, so what is common to all of them is written once: the id, the
route onto the page's one overlay, and the attributes a tooltip shows.
"""

import html
from collections.abc import Mapping
from typing import Any

import numpy as np

from digitalearth.base.spec import LayerSpec
from digitalearth.base.symbology import MISSING_COLOR, is_null
from digitalearth.web.decoration.details import recorded_details

__all__ = [
    "BINNED_DECK_KINDS",
    "FEATURE_DECK_KINDS",
    "deck_drawn",
    "deck_tooltip",
    "row_colors",
    "row_numbers",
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


def row_colors(fill: Mapping[str, Any], values: Any) -> list[list[int]]:
    """Return each row's colour, read off the same classification the legend shows.

    Args:
        fill: The classification: its `kind`, its `values` — categories, class edges or ramp stops — and their
            `colors`.
        values: The column's values, one per row.

    Returns:
        One `[red, green, blue, alpha]` per row, 0 to 255. A row without a value, or with a category the
        classification does not hold, takes the colour every tier draws missing data in.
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
            # A value on an inner edge opens the class above it, as MapLibre's `step` has it.
            classes = np.searchsorted(stops[1:-1], numbers, side="right")
            chosen = palette[classes]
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
