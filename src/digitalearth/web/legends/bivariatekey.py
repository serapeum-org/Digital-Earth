"""The key of a map coloured by two columns: a square of colours, one column along each side.

Like the other keys it is derived from the live layers each time they change, so it leaves and hides with its layer.
What it shows is recorded on the layer by `bivariate()`, and that it is shown, by `bivariate_legend()`.
"""

from collections.abc import Mapping
from typing import Any

__all__ = ["bivariate_layer_ids", "bivariate_panel", "refresh_bivariate_panel"]

#: The side of one colour's square, in pixels.
_SWATCH = 22


def bivariate_layer_ids(web_map: Any) -> list[str]:
    """Return the layers coloured by two columns, bottom first.

    Args:
        web_map: The map to read.

    Returns:
        The ids in draw order.
    """
    tree = web_map._layer_tree
    return [
        i for i in web_map.layer_ids if tree.get(i).symbology.props.get("bivariate")
    ]


def bivariate_panel(
    classes: Mapping[str, Any], key: Mapping[str, Any]
) -> tuple[str, str]:
    """Draw the key.

    Args:
        classes: What the layer recorded: its two `columns` and the `matrix` of colours, first column's class first.
        key: How the key is asked for: a `title`, the two `labels`, and its `position`.

    Returns:
        The `(content, position)` pair a floating panel is made of.
    """
    from digitalearth.web.decoration.decoration import _css_color, _text

    matrix = classes["matrix"]
    across, up = key.get("labels") or classes["columns"]
    # The first column grows to the right and the second upwards, so both are high in the top right corner.
    squares = "".join(
        f'<rect x="{first * _SWATCH}" y="{(len(matrix) - 1 - second) * _SWATCH}" width="{_SWATCH}" '
        f'height="{_SWATCH}" fill="{_css_color(row[second])}"/>'
        for first, row in enumerate(matrix)
        for second in range(len(matrix))
    )
    side = len(matrix) * _SWATCH
    head = (
        f'<div style="font-weight:600;margin-bottom:4px">{_text(key["title"])}</div>'
        if key.get("title")
        else ""
    )
    body = (
        '<div style="display:flex;align-items:center;gap:4px">'
        f'<div style="writing-mode:vertical-rl;transform:rotate(180deg)">{_text(up)} →</div>'
        f'<div><svg width="{side}" height="{side}" style="display:block">{squares}</svg>'
        f"<div>{_text(across)} →</div></div></div>"
    )
    return f"<div>{head}{body}</div>", key["position"]


def refresh_bivariate_panel(web_map: Any) -> None:
    """Rebuild the map's square key from the topmost visible layer that asks for one.

    Args:
        web_map: The map whose panel to rebuild. Its `_panels["bivariate_legend"]` is written or removed.
    """
    web_map._panels.pop("bivariate_legend", None)
    for layer_id in reversed(bivariate_layer_ids(web_map)):
        props = web_map._layer_tree.get(layer_id).symbology.props
        if props.get("bivariate_key") and web_map._layer_tree.is_visible(layer_id):
            web_map._panels["bivariate_legend"] = bivariate_panel(
                props["bivariate"], props["bivariate_key"]
            )
            return
