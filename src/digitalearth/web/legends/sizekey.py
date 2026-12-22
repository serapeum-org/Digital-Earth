"""The key that explains a size: circles, or strokes, graded over the column's span.

A colour key says which colour is which value. This is the same for a layer whose point size or line width is driven by
a column. It is derived from the layers every time they change, as the colour key is, so it leaves and hides with the
layer it explains.
"""

from typing import Any

from digitalearth.base.spec import Encoding

__all__ = ["refresh_size_panel", "size_channel", "size_panel", "sized_layer_ids"]

#: The channels a size key can explain, in the order one is looked for on a layer.
_SIZE_CHANNELS = ("size", "width")

#: Where on the column's span the key's rows are taken: its lowest value, the middle and its highest.
_KEY_POSITIONS = (0.0, 0.5, 1.0)


def size_channel(layer: Any) -> Encoding | None:
    """Return the encoding of a layer's data-driven size.

    Args:
        layer: The layer's description.

    Returns:
        The ``size`` or ``width`` encoding when a column drives it, else ``None``: one size for every feature has
        nothing to explain.
    """
    for channel in _SIZE_CHANNELS:
        encoding: Encoding | None = layer.symbology.encoding(channel)
        if (
            encoding is not None
            and encoding.scale is not None
            and encoding.output_range
        ):
            return encoding
    return None


def sized_layer_ids(web_map: Any) -> list[str]:
    """Return the layers a size key could explain, bottom first.

    Args:
        web_map: The map to read.

    Returns:
        The ids in draw order.
    """
    tree = web_map._layer_tree
    return [i for i in web_map.layer_ids if size_channel(tree.get(i)) is not None]


def _label(value: float) -> str:
    """Write a value for the key, to four significant digits.

    Args:
        value: The value a row stands for.

    Returns:
        The number, with thousands separators and no trailing decimals on a whole one.
    """
    rounded = float(f"{value:.4g}")
    return f"{int(rounded):,}" if rounded.is_integer() else f"{rounded:,}"


def _mark(channel: str, size: float, box: float) -> str:
    """Draw one row's mark at the size it has on the map.

    Args:
        channel: ``"size"`` for a circle, ``"width"`` for a stroke.
        size: The circle's radius, or the stroke's width, in pixels.
        box: The side of the square every row's mark is centred in, so the labels line up.

    Returns:
        The SVG.
    """
    middle = f"{box / 2:g}"
    if channel == "size":
        shape = f'<circle cx="{middle}" cy="{middle}" r="{size:g}" fill="none" stroke="#666"/>'
    else:
        shape = f'<line x1="0" x2="{box:g}" y1="{middle}" y2="{middle}" stroke="#666" stroke-width="{size:g}"/>'
    return f'<svg width="{box:g}" height="{box:g}" style="vertical-align:middle">{shape}</svg>'


def size_panel(encoding: Encoding) -> tuple[str, str]:
    """Build the key for one data-driven size.

    Args:
        encoding: The channel, with the guide that asked for the key.

    Returns:
        The ``(content, position)`` pair a floating panel is made of.

    Raises:
        ValueError: when no column drives the channel, so there is nothing to grade.
    """
    from digitalearth.web.decoration.decoration import DEFAULT_KEY_ANCHOR, _text

    if encoding.scale is None or encoding.output_range is None:
        raise ValueError(
            f"a size key needs a column that drives {encoding.channel!r}; this layer draws one size"
        )
    lowest, highest = encoding.scale.as_limits()
    small, large = encoding.output_range
    box = 2 * large + 2 if encoding.channel == "size" else max(large + 4, 24)
    rows = "".join(
        f'<div style="white-space:nowrap">{_mark(encoding.channel, small + at * (large - small), box)} '
        f"{_text(_label(lowest + at * (highest - lowest)))}</div>"
        for at in _KEY_POSITIONS
    )
    guide = encoding.guide
    heading = (guide.title if guide else None) or encoding.field
    head = f'<div style="font-weight:600;margin-bottom:4px">{_text(heading)}</div>'
    anchor = (guide.anchor if guide else None) or DEFAULT_KEY_ANCHOR
    return f"<div>{head}{rows}</div>", anchor


def refresh_size_panel(web_map: Any) -> None:
    """Rebuild the map's size key from the topmost visible layer that asks for one.

    Args:
        web_map: The map whose panel to rebuild. Its ``_panels["size_legend"]`` is written or removed.
    """
    web_map._panels.pop("size_legend", None)
    for layer_id in reversed(sized_layer_ids(web_map)):
        encoding = size_channel(web_map._layer_tree.get(layer_id))
        if encoding is None or encoding.guide is None or not encoding.guide.show:
            continue
        if web_map._layer_tree.is_visible(layer_id):
            web_map._panels["size_legend"] = size_panel(encoding)
            return
