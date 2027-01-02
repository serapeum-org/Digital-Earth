"""What a `choropleth` layer is coloured by, read from the description any 2-D tier leaves behind.

A tier draws such a layer with its own engine and records the result in its own words. The column, the classes and the
colormap are what the others need to draw the same map.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from digitalearth.base.ask import ASKED_PROP
from digitalearth.base.spec import FigureSpec, LayerSpec, Scale
from digitalearth.base.symbology import described_cmap

__all__ = [
    "AreaFill",
    "blended",
    "filled_polygons",
    "measure_ramps",
    "palette_record",
    "refuse_worked_out",
    "table_of",
]

#: The recipes of the static tier that work their areas out while they draw: cells around points, cells of a grid, and
#: areas that are scaled. The figure holds what they were made from, which is not what the map showed.
_WORKED_OUT = frozenset({"cartogram", "grid_cells", "hexbin", "quadtree", "voronoi"})

#: The recipe of the static tier that colours areas by their neighbours, so that no two that touch share a colour. The
#: figure holds the areas and no column, because none colours them.
_GREEDY = "greedy"

#: The paint key a web map records a fill's opacity under.
_WEB_OPACITY = "fill-opacity"


@dataclass(frozen=True)
class AreaFill:
    """How areas are coloured by a column.

    Attributes:
        column: The column.
        scheme: The limits of the classes, `"categorical"` for a colour per value, or `None` for a ramp. The limits are
            the ones the layer was drawn with, so another tier does not cut the column again.
        cmap: The colormap's name or a list of colours, which for `"categorical"` are those of the values in
            their order; `None` when the layer does not say.
        limits: The two values a ramp runs between; `None` when the layer does not say, or has classes.
        opacity: How opaque the caller asked the areas to be, from 0 to 1; `None` when they did not.
    """

    column: str
    scheme: str | tuple[float, ...] | None = None
    cmap: str | tuple[str, ...] | None = None
    limits: tuple[float, float] | None = None
    opacity: float | None = None

    @classmethod
    def of(cls, layer: LayerSpec) -> "AreaFill":
        """Read the fill of a layer that any 2-D tier described.

        Args:
            layer: The layer.

        Returns:
            Its fill.

        Raises:
            ValueError: when the layer does not say which column colours it, its areas were worked out while it was
                drawn, or it is filled with greedy colours, naming the layer.

        Examples:
            - Three classes in the colours of a named colormap, as a web map records them:
                ```python
                >>> from digitalearth.base.areafills import AreaFill
                >>> from digitalearth.base.spec import Encoding, LayerSpec, Scale, Symbology
                >>> scale = Scale(0.0, 9.0, scheme="quantiles", breaks=(0.0, 2.0, 5.0, 9.0))
                >>> symbology = Symbology(
                ...     encodings={"color": Encoding.by_field("color", "size", scale=scale)},
                ...     props={"palette": "YlGnBu"},
                ... )
                >>> fill = AreaFill.of(LayerSpec("states", "choropleth", symbology=symbology))
                >>> fill.column, fill.scheme, fill.cmap
                ('size', (0.0, 2.0, 5.0, 9.0), 'YlGnBu')

                ```
            - A layer that names no column is refused by its own name:
                ```python
                >>> from digitalearth.base.areafills import AreaFill
                >>> from digitalearth.base.spec import LayerSpec
                >>> try:
                ...     AreaFill.of(LayerSpec("states", "choropleth"))
                ... except ValueError as error:
                ...     print(error)
                layer 'states' (choropleth) cannot be drawn: its description does not say which column colours it

                ```

        See Also:
            refuse_worked_out: Makes the refusal for areas worked out while drawn and for greedy colours.
        """
        refuse_worked_out(layer)
        props = layer.symbology.props
        encoding = layer.symbology.encoding("color")
        column = props.get("column") if encoding is None else encoding.field
        if column is None:
            raise ValueError(
                f"layer {layer.id!r} ({layer.kind}) cannot be drawn: its description does not say which column "
                "colours it"
            )
        scheme: str | tuple[float, ...] | None = None
        cmap = _colormap(props)
        limits = None
        scale = None if encoding is None else encoding.scale
        if scale is not None:
            if scale.is_categorical:
                scheme = "categorical"
                # The colour of each value, which may have been chosen by hand and be in no colormap.
                colours = map(scale.color_for, scale.categories)
                cmap = tuple(each for each in colours if each is not None)
            elif scale.breaks:
                scheme = tuple(scale.breaks)
            else:
                limits = scale.as_limits()
        return cls(str(column), scheme, cmap, limits, _opacity(props))

    def values(self, layer: LayerSpec, table: Any) -> Any:
        """Return the column the areas are coloured by.

        Args:
            layer: The layer, for the message.
            table: Its data.

        Returns:
            The column of the table.

        Raises:
            ValueError: when the data has no such column, which is so for a layer whose values were worked out while it
                was drawn. It names the layer and the column.
        """
        if self.column not in getattr(table, "columns", ()):
            raise ValueError(
                f"layer {layer.id!r} ({layer.kind}) cannot be drawn: it is coloured by {self.column!r}, and its data "
                "has no such column"
            )
        return table[self.column]


def table_of(figure: FigureSpec, layer: LayerSpec) -> Any:
    """Open the data of a layer.

    Args:
        figure: The figure the layer is in.
        layer: The layer.

    Returns:
        The table; `None` for a layer drawn from no data.
    """
    source = figure.sources.get(layer.source_id or "")
    return None if source is None else source.open()


def _measured(fill: AreaFill, layer: LayerSpec, table: Any) -> Scale:
    """Return the scale of a ramp from the lowest value of its column to the highest.

    Args:
        fill: What the layer is coloured by.
        layer: The layer, for the message.
        table: Its data.

    Returns:
        The scale.

    Raises:
        ValueError: when the data has no such column, or it does not hold numbers.
    """
    values = fill.values(layer, table)
    if values.dtype.kind not in "biuf":
        raise ValueError(
            f"layer {layer.id!r} ({layer.kind}) cannot be drawn: a ramp needs numbers, and {fill.column!r} holds "
            'none; draw it with scheme="categorical"'
        )
    return Scale.from_values(values)


def measure_ramps(figure: FigureSpec) -> FigureSpec:
    """Say of every ramp what the browser makes of it: the limits it measures, and the bands it draws.

    The interactive tier leaves both to the browser. A ramp without limits runs from the lowest value to the highest,
    and one over a list of colours is not blended: each colour has an equal part of the ramp to itself.

    Args:
        figure: The figure about to be drawn.

    Returns:
        The figure with those limits and bands; the same object when no ramp left them open.

    Raises:
        ValueError: when the data of such a layer has no column of the name it is coloured by, or the column does not
            hold numbers.

    Examples:
        - Two areas with the values 2 and 8, of which the layer says nothing:
            ```python
            >>> import geopandas as gpd
            >>> from shapely.geometry import box
            >>> from digitalearth.base.areafills import measure_ramps
            >>> from digitalearth.base.spec import DataRef, Encoding, FigureSpec, LayerSpec, LayerTree
            >>> from digitalearth.base.spec import PanelSpec, Symbology
            >>> areas = gpd.GeoDataFrame({"size": [2, 8]}, geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1)], crs=4326)
            >>> ramp = Symbology(encodings={"color": Encoding.by_field("color", "size")})
            >>> layer = LayerSpec("areas", "choropleth", source_id="table", symbology=ramp)
            >>> panels, sources = (PanelSpec("map"),), {"table": DataRef.of(areas)}
            >>> figure = FigureSpec(panels=panels, layers=LayerTree((layer,)), sources=sources)
            >>> (drawn,) = measure_ramps(figure).layers
            >>> drawn.symbology.encoding("color").scale.as_limits()
            (2.0, 8.0)

            ```
    """
    tree = figure.layers
    for layer in figure.layers:
        encoding = layer.symbology.encoding("color")
        if layer.kind != "choropleth" or encoding is None:
            continue
        fill = AreaFill.of(layer)
        banded = isinstance(fill.cmap, tuple) and "common" in layer.symbology.props
        if fill.scheme is not None or (encoding.scale is not None and not banded):
            continue
        scale = encoding.scale or _measured(fill, layer, table_of(figure, layer))
        if banded:
            edges = np.linspace(*scale.as_limits(), len(fill.cmap or ()) + 1).tolist()
            scale = Scale(edges[0], edges[-1], scheme=tuple(edges), breaks=tuple(edges))
        encodings = {
            **dict(layer.symbology.encodings),
            "color": replace(encoding, scale=scale),
        }
        symbology = replace(layer.symbology, encodings=encodings)
        tree = tree.replace(replace(layer, symbology=symbology))
    return figure if tree is figure.layers else replace(figure, layers=tree)


def filled_polygons(figure: FigureSpec, own: str = "") -> FigureSpec:
    """Read the polygons a column colours as the choropleth they look like, unless this tier described them.

    `polygons(column=...)` is recorded as a `polygons` layer on purpose (it keeps the public kind a user asked for),
    so the cross-backend colour carrying that #886 wired in — which only reads a foreign colour off a `choropleth` —
    never reaches it. Here such a layer is re-read as the `choropleth` it draws, but only on a tier that did not draw
    it: a tier marks its own coloured polygons with a property named by `own`, and those are left alone so the tier
    draws them with its own recipe.

    Args:
        figure: The figure about to be drawn.
        own: The property a tier records on the polygons it drew itself; a layer that has it is left untouched. The
            empty default matches no property, so every coloured-by-column polygon layer is re-read.

    Returns:
        The figure with those layers re-read as choropleths; the same object when none matched.

    Examples:
        - A column-coloured polygon layer another tier left behind is read as a choropleth:
            ```python
            >>> from digitalearth.base.areafills import filled_polygons
            >>> from digitalearth.base.spec import Encoding, FigureSpec, LayerSpec, LayerTree, PanelSpec, Symbology
            >>> ramp = Symbology(encodings={"color": Encoding.by_field("color", "size")})
            >>> layer = LayerSpec("areas", "polygons", symbology=ramp)
            >>> figure = FigureSpec(panels=(PanelSpec("map"),), layers=LayerTree((layer,)))
            >>> filled_polygons(figure).layers.get("areas").kind
            'choropleth'

            ```
        - A polygon layer with no column that colours it is left as it is, the same object returned:
            ```python
            >>> plain = LayerSpec("areas", "polygons")
            >>> figure = FigureSpec(panels=(PanelSpec("map"),), layers=LayerTree((plain,)))
            >>> filled_polygons(figure) is figure
            True

            ```
    """
    tree = figure.layers
    for layer in figure.layers:
        encoding = layer.symbology.encoding("color")
        coloured = encoding is not None and encoding.field is not None
        if layer.kind == "polygons" and coloured and own not in layer.symbology.props:
            tree = tree.replace(replace(layer, kind="choropleth"))
    return figure if tree is figure.layers else replace(figure, layers=tree)


def refuse_worked_out(layer: LayerSpec) -> None:
    """Refuse a layer whose areas, or whose colours, only the tier that drew it can make again.

    Args:
        layer: The layer, as that tier described it.

    Raises:
        ValueError: naming the layer and the method that drew it, or the greedy colours it is filled with.

    Examples:
        - Cells around points are not in the figure, the points are:
            ```python
            >>> from digitalearth.base.areafills import refuse_worked_out
            >>> from digitalearth.base.spec import LayerSpec, Symbology
            >>> cells = LayerSpec("cells", "choropleth", symbology=Symbology(props={"via": "voronoi"}))
            >>> try:
            ...     refuse_worked_out(cells)
            ... except ValueError as error:
            ...     print(error)
            layer 'cells' (choropleth) cannot be drawn: voronoi() works out its areas, which only the static tier can do

            ```
        - Greedy colours come from which areas touch, not from a column another tier could colour by:
            ```python
            >>> from digitalearth.base.areafills import refuse_worked_out
            >>> from digitalearth.base.spec import LayerSpec, Symbology
            >>> areas = LayerSpec("areas", "choropleth", symbology=Symbology(props={"via": "greedy"}))
            >>> try:
            ...     refuse_worked_out(areas)
            ... except ValueError as error:
            ...     print(str(error).split(": ")[1])
            scheme="greedy" gives areas that touch different colours, which only the static backend draws

            ```
        - A fill by a column is one any backend can draw, so it passes and its fill can be read:
            ```python
            >>> from digitalearth.base.areafills import AreaFill, refuse_worked_out
            >>> from digitalearth.base.spec import Encoding, LayerSpec, Symbology
            >>> symbology = Symbology(
            ...     encodings={"color": Encoding.by_field("color", "size")},
            ...     props={"via": "choropleth"},
            ... )
            >>> areas = LayerSpec("areas", "choropleth", symbology=symbology)
            >>> refuse_worked_out(areas)
            >>> AreaFill.of(areas).column
            'size'

            ```

    See Also:
        AreaFill.of: Calls this before it reads a layer's fill, so the greedy refusal comes before the
            one about a missing column.
    """
    via = layer.symbology.props.get("via")
    if layer.kind == "choropleth" and via in _WORKED_OUT:
        raise ValueError(
            f"layer {layer.id!r} ({layer.kind}) cannot be drawn: {via}() works out its areas, which only the static "
            "tier can do"
        )
    if layer.kind == "choropleth" and via == _GREEDY:
        # Named here, before anything asks for the column: a greedy fill records none, and the refusal that follows
        # from that reads as a figure with something missing rather than as a fill one backend alone draws.
        raise ValueError(
            f'layer {layer.id!r} ({layer.kind}) cannot be drawn: scheme="greedy" gives areas that touch different '
            "colours, which only the static backend draws"
        )


def blended(colours: Sequence[str]) -> Any:
    """Return a colormap that runs evenly through a list of colours.

    Args:
        colours: The colours, at least two of them.

    Returns:
        The colormap, a `matplotlib.colors.Colormap`.

    Examples:
        - The middle of a ramp from red to blue:
            ```python
            >>> from digitalearth.base.areafills import blended
            >>> from digitalearth.base.symbology import sample_cmap
            >>> sample_cmap(blended(["#ff0000", "#0000ff"]), 3)
            ['#ff0000', '#7f0080', '#0000ff']

            ```
    """
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list("blended", list(colours))


def palette_record(cmap: Any) -> dict[str, Any]:
    """Return the property that says which colormap a layer's colours were taken from.

    A layer often records the colours alone, and a map on another tier needs their source to draw the same ones.

    Args:
        cmap: The colormap, as the caller gave it.

    Returns:
        The property; empty for no colormap, and for one built on the spot, which cannot be written down.

    Examples:
        - A name is recorded, and the lack of one is not:
            ```python
            >>> from digitalearth.base.areafills import palette_record
            >>> palette_record("YlGnBu"), palette_record(None)
            ({'palette': 'YlGnBu'}, {})

            ```
    """
    described = described_cmap(cmap)
    return {} if described is None else {"palette": described}


def _colormap(props: Mapping[str, Any]) -> str | tuple[str, ...] | None:
    """Return the colormap a layer records, wherever its tier keeps it.

    Args:
        props: The layer's recorded properties.

    Returns:
        The name or the colours. The static tier keeps the caller's keyword, the others what they resolved it to.
        `None` when there is none, or when it gives a colour to each value and so says nothing of the colormap.
    """
    kept = (
        (props.get("opts") or {}).get("cmap"),
        props.get("palette"),
        (props.get("common") or {}).get("cmap"),
    )
    for cmap in kept:
        if isinstance(cmap, str):
            return cmap
        if isinstance(cmap, (list, tuple)):
            return tuple(cmap)
    return None


def _opacity(props: Mapping[str, Any]) -> float | None:
    """Return the opacity the caller asked for, wherever the layer's tier keeps it.

    Args:
        props: The layer's recorded properties.

    Returns:
        The opacity. `None` when nobody asked, so that the next tier draws with its own.
    """
    asked = (props.get("opts") or {}).get("alpha")
    if asked is None and _WEB_OPACITY in (props.get(ASKED_PROP) or ()):
        asked = props["paint"].get(_WEB_OPACITY)
    return float(asked) if isinstance(asked, (int, float)) else None
