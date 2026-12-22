"""What every deck.gl drawer shares: rows, the hover details they carry, and the drawing they become.

A deck.gl layer is a template — its class, its accessors, its constants — and a list of rows for the accessors to read.
Each drawer works out its own rows and hands them here, so what is common to all of them is written once: the id, the
route onto the page's one overlay, and the attributes a tooltip shows.
"""

import html
from typing import Any

from digitalearth.base.spec import LayerSpec
from digitalearth.base.symbology import is_null
from digitalearth.web.decoration.details import recorded_details

__all__ = ["FEATURE_DECK_KINDS", "deck_drawn", "deck_tooltip", "with_hover_rows"]

#: The deck.gl kinds drawn from one row per feature, so a tooltip has attributes to show.
FEATURE_DECK_KINDS: frozenset[str] = frozenset(
    {"deck_scatter", "deck_polygons", "deck_arc", "deck_trips", "point_cloud"}
)


def with_hover_rows(deck_layer: dict, layer: LayerSpec, placed: Any) -> dict:
    """Return a deck.gl layer whose rows carry what its tooltip reads.

    A row holds only what the layer draws, because every attribute on it is sent once per feature. The columns a
    tooltip shows are added when there is one, under ``properties``, where a GeoJSON row already keeps them.

    Args:
        deck_layer: The deck.gl JSON layer a drawer built, with its ``data``.
        layer: The layer's description.
        placed: The features the rows were built from, one per row and in the same order.

    Returns:
        The same layer when it has no tooltip, else a copy deck.gl can pick from.
    """
    details = recorded_details(layer).get("hover")
    if details is None:
        return deck_layer
    rows = deck_layer["data"]
    if isinstance(rows, list):
        names = details.properties("hover")
        columns = [placed[name].tolist() for name in names]
        rows = [
            {
                **row,
                "properties": {
                    name: None if is_null(value) else value
                    for name, value in zip(names, values)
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
        The template, or ``None`` when the layer has no tooltip.
    """
    props = layer.symbology.props
    if layer.kind == "deck_hexbin" and "hover" in (props.get("interactions") or {}):
        # A hexagon is not one of the caller's rows: deck.gl reports the points it holds and the value it is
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
        rows: The data the accessors read — a list of rows, or a GeoJSON collection.
        placed: The features the rows were built from, one per row, for a tooltip to show their attributes. ``None``
            for a layer whose cells are not the caller's features.

    Returns:
        A :class:`~digitalearth.web.render.renderer.DrawnLayer` on the deck route.
    """
    from digitalearth.web.render.renderer import DECK_ROUTE, DrawnLayer

    built = {**template, "id": layer.id, "data": rows}
    if placed is not None:
        built = with_hover_rows(built, layer, placed)
    return DrawnLayer(source_id=None, source_spec=None, layer=built, route=DECK_ROUTE)
