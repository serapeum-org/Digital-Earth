"""What a `text` or a `labels` layer says about itself, in the names every 2-D tier reads.

A tier draws such a layer with its own engine, but the description it leaves behind has to be readable by the others:
where the text stands, which column a label shows, and how large and in what colours it is written.
"""

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

from loguru import logger

from digitalearth.base.spec import LayerSpec
from digitalearth.base.stylefiles import hex_color
from digitalearth.base.symbology import (
    DEFAULT_LABEL_COLOR,
    DEFAULT_LABEL_HALO_COLOR,
    DEFAULT_LABEL_HALO_WIDTH,
    DEFAULT_LABEL_TEXT_SIZE,
)

__all__ = [
    "TEXT_STYLE",
    "drawn_style",
    "needed_props",
    "readable_color",
    "text_place",
    "text_style",
]

#: How a text is written when its description does not say.
TEXT_STYLE: Mapping[str, Any] = MappingProxyType(
    {
        "text_size": DEFAULT_LABEL_TEXT_SIZE,
        "color": DEFAULT_LABEL_COLOR,
        "halo_color": DEFAULT_LABEL_HALO_COLOR,
        "halo_width": DEFAULT_LABEL_HALO_WIDTH,
    }
)


def text_style(props: Mapping[str, Any]) -> dict[str, Any]:
    """Return the size and the colours a text is written with, filling in what its description leaves out.

    Args:
        props: The layer's recorded properties.

    Returns:
        `text_size`, `color`, `halo_color` and `halo_width`.

    Examples:
        - A recorded colour is kept, and the rest are the shared defaults:
            ```python
            >>> from digitalearth.base.textlayers import text_style
            >>> text_style({"color": "#cc0000"})
            {'text_size': 12.0, 'color': '#cc0000', 'halo_color': '#000000', 'halo_width': 1.0}

            ```
    """
    return {
        name: default if props.get(name) is None else props[name]
        for name, default in TEXT_STYLE.items()
    }


def readable_color(color: Any, default: str) -> Any:
    """Return a colour matplotlib reads, for a text another tier wrote in one that a browser reads.

    Args:
        color: The colour.
        default: What to write in when nobody can read it here.

    Returns:
        The colour as it is when matplotlib reads it, as `#rrggbb` when it is CSS's `rgb()`, and `default` otherwise,
        with a warning.

    Examples:
        - A browser's red:
            ```python
            >>> from digitalearth.base.textlayers import readable_color
            >>> readable_color("rgb(255, 0, 0)", "#ffffff"), readable_color("red", "#ffffff")
            ('#ff0000', 'red')

            ```
    """
    from matplotlib.colors import is_color_like

    if is_color_like(color):
        return color
    try:
        return hex_color(color)
    except (TypeError, ValueError, AttributeError):
        logger.warning(
            "the colour {!r} cannot be read here; {} is used", color, default
        )
        return default


def drawn_style(props: Mapping[str, Any]) -> dict[str, Any]:
    """Return the size and the colour a static map wrote a text in, under the names every tier reads.

    The static tier takes them as matplotlib's own keywords, and records them as such.

    Args:
        props: The layer's recorded properties.

    Returns:
        `text_size` and `color`, each only when the caller gave one another tier can read: a size as a number, and a
        colour by name or in numbers.

    Examples:
        - A red text of twenty points:
            ```python
            >>> from digitalearth.base.textlayers import drawn_style
            >>> drawn_style({"opts": {"color": "red", "fontsize": 20}})
            {'color': '#ff0000', 'text_size': 20.0}
            >>> drawn_style({"opts": {"fontsize": "large"}})
            {}

            ```
    """
    from matplotlib.colors import is_color_like, to_hex

    opts = props.get("opts") or {}
    style: dict[str, Any] = {}
    color = opts.get("color", opts.get("c"))
    if color is not None and is_color_like(color):
        style["color"] = to_hex(color)
    size = opts.get("fontsize", opts.get("size"))
    if isinstance(size, (int, float)):
        style["text_size"] = float(size)
    return style


def needed_props(layer: LayerSpec, props: Mapping[str, Any], *names: str) -> None:
    """Refuse a layer that does not say something it cannot be drawn without.

    Args:
        layer: The layer being drawn.
        props: Its properties, as its drawer reads them.
        *names: The properties it needs.

    Raises:
        ValueError: naming the layer, its kind and what is missing.

    Examples:
        - Labels that do not say which column they show are refused by the layer's name:
            ```python
            >>> from digitalearth.base.spec import LayerSpec
            >>> from digitalearth.base.textlayers import needed_props
            >>> try:
            ...     needed_props(LayerSpec("towns", "labels"), {}, "column")
            ... except ValueError as error:
            ...     print(error)
            layer 'towns' (labels) cannot be drawn: its description does not say 'column'

            ```
    """
    missing = [name for name in names if props.get(name) is None]
    if missing:
        raise ValueError(
            f"layer {layer.id!r} ({layer.kind}) cannot be drawn: its description does not say "
            f"{', '.join(repr(name) for name in missing)}"
        )


def text_place(
    layer: LayerSpec, props: Mapping[str, Any], *, drawn_in: Any
) -> tuple[float, float, Any]:
    """Return where a `text` layer stands, and the CRS that is measured in.

    A figure holds the place in one of three forms. `lon` and `lat` with their `crs` is what the static, the
    interactive and the web backend record. `x` and `y` with their `crs` is what the 3-D backend records, beside a
    `z` this does not read. `x` and `y` alone is an interactive map's text in a figure saved by an earlier version:
    coordinates of the map it was drawn on.

    Args:
        layer: The layer, for the message.
        props: Its properties: `lon`, `lat` and their `crs`, which is longitude and latitude when it does not say; or
            `x`, `y` and their `crs`.
        drawn_in: The CRS of `x` and `y` when no `crs` is recorded beside them, or the recorded one is `None`.

    Returns:
        `(x, y, crs)`.

    Raises:
        ValueError: when the layer does not say where it stands.

    Examples:
        - A place that names no CRS is in longitude and latitude:
            ```python
            >>> from digitalearth.base.spec import LayerSpec
            >>> from digitalearth.base.textlayers import text_place
            >>> layer = LayerSpec("town", "text")
            >>> text_place(layer, {"lon": 5.0, "lat": 52.0}, drawn_in=3857)
            (5.0, 52.0, 4326)
            >>> text_place(layer, {"x": 556597.0, "y": 6800125.0}, drawn_in=3857)
            (556597.0, 6800125.0, 3857)

            ```
        - An `x` and a `y` are read in the CRS recorded beside them, whatever the map is drawn in:
            ```python
            >>> from digitalearth.base.spec import LayerSpec
            >>> from digitalearth.base.textlayers import text_place
            >>> layer = LayerSpec("town", "text")
            >>> text_place(layer, {"x": 5.0, "y": 52.0, "z": 0.0, "crs": 4326}, drawn_in=3857)
            (5.0, 52.0, 4326)

            ```
        - A layer that gives half a place is refused by its name and by the half it lacks:
            ```python
            >>> from digitalearth.base.spec import LayerSpec
            >>> from digitalearth.base.textlayers import text_place
            >>> text_place(LayerSpec("town", "text"), {"x": 5.0}, drawn_in=3857)
            Traceback (most recent call last):
                ...
            ValueError: layer 'town' (text) cannot be drawn: its description does not say 'y'

            ```

    See Also:
        needed_props: Makes the refusal, naming the layer and what it lacks.
        text_style: Reads how the same layer is written, where this reads where it stands.
    """
    if props.get("lon") is None and props.get("x") is not None:
        needed_props(layer, props, "x", "y")
        # Only a CRS that is recorded and is not `None` says what `x` and `y` are in. Without one they are the older
        # interactive form, which holds the coordinates of the map itself and must stay where it was drawn.
        recorded = props.get("crs")
        return (
            float(props["x"]),
            float(props["y"]),
            drawn_in if recorded is None else recorded,
        )
    needed_props(layer, props, "lon", "lat")
    return float(props["lon"]), float(props["lat"]), props.get("crs") or 4326
