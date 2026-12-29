"""CellsMixin — data keyed by a grid cell, and columns standing on points, drawn by deck.gl.

A discrete global grid gives every cell on the ground an id: `8928308280fffff` in H3, `9q8yy` in geohash. A table
keyed by such ids needs no geometry, because the id is the place, so a page carries a short string per row where a
polygon would take a ring of coordinates. deck.gl knows the shape of a cell in four systems; :data:`CELL_SYSTEMS` is
the table of them.

Making the cells is not done here: `pyramids.feature.FeatureCollection.h3_bin` aggregates points into them.
"""

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Self

from digitalearth.base.spec import Encoding, LayerSpec, Symbology
from digitalearth.web.builders.bigdata import DECK_TYPE_KEY
from digitalearth.web.builders.deckrows import (
    deck_drawn,
    placed_in_range,
    row_colors,
    row_numbers,
)
from digitalearth.web.core.base import _require_layer_api, as_finite
from digitalearth.web.decoration.details import with_shown_values

if TYPE_CHECKING:
    from digitalearth.web.core.base import WebMapBase as _MixinBase
else:
    _MixinBase = object

__all__ = [
    "CELL_SYSTEMS",
    "CellSystem",
    "CellsMixin",
    "draw_deck_cells",
    "draw_deck_columns",
]


@dataclass(frozen=True)
class _Shading:
    """How a layer's rows are coloured: by a column's classification, or all alike.

    Attributes:
        column: The column that drives the colour, or `None` for `color`.
        scheme: Its classification scheme; `None` is a continuous ramp.
        k: The number of classes.
        cmap: The colormap.
        color: The one colour without a column.
    """

    column: str | None
    scheme: Any | None
    k: int
    cmap: str
    color: str


@dataclass(frozen=True)
class CellSystem:
    """One discrete grid: how deck.gl draws its cells, and what an id looks like.

    Attributes:
        name: The name a caller writes.
        deck_type: The deck.gl layer that knows the cells' shape.
        accessor: The property that layer reads an id from.
        pattern: What a whole id matches. deck.gl draws nothing for an id it cannot read, and says nothing.
        example: A valid id, for the message that refuses another.
    """

    name: str
    deck_type: str
    accessor: str
    pattern: str
    example: str

    def checked(self, ids: Sequence[Any], caller: str) -> list[str]:
        """Return the ids as text, refusing the first that is not one of this system's.

        Args:
            ids: The column's values.
            caller: The public method, for the message.

        Returns:
            One id per row. An H3 index held as a whole number is written in the hexadecimal deck.gl reads.

        Raises:
            ValueError: naming the row and the value.
        """
        whole = re.compile(self.pattern)
        texts = []
        for row, value in enumerate(ids):
            number = self.name == "h3" and hasattr(value, "__index__")
            text = f"{int(value):x}" if number else str(value)
            if not whole.fullmatch(text):
                raise ValueError(
                    f"{caller} cannot read {value!r} in row {row} as a {self.name} cell; an id looks like "
                    f"{self.example!r}"
                )
            texts.append(text)
        return texts


#: The grids deck.gl can draw a cell of, by the name `cells(system=)` takes.
CELL_SYSTEMS: Mapping[str, CellSystem] = MappingProxyType(
    {
        system.name: system
        for system in (
            CellSystem(
                "h3", "H3HexagonLayer", "getHexagon", "8[0-9a-f]{14}", "8928308280fffff"
            ),
            CellSystem("s2", "S2Layer", "getS2Token", "[0-9a-f]{1,16}", "80858004"),
            CellSystem(
                "geohash",
                "GeohashLayer",
                "getGeohash",
                "[0-9b-hjkmnp-z]{1,12}",
                "9q8yy",
            ),
            CellSystem(
                "quadkey", "QuadkeyLayer", "getQuadkey", "[0-3]{1,30}", "0230102"
            ),
        )
    }
)


def _rows(
    layer: LayerSpec, frame: Any, places: Mapping[str, Sequence[Any]]
) -> list[dict]:
    """Return one deck.gl row per feature: where it is, its colour, and its height when it has one.

    Args:
        layer: The layer's description, which holds the classification its colours come from.
        frame: The features.
        places: The property that says where each row is, by the name the template's accessor reads.

    Returns:
        The rows, in the frame's order.
    """
    props = layer.symbology.props
    columns: dict[str, Sequence[Any]] = dict(places)
    if props.get("fill") is not None:
        columns["fill"] = row_colors(props["fill"], frame[props["column"]])
    if props.get("height") is not None:
        columns["height"] = row_numbers(frame[props["height"]])
    return [dict(zip(columns, values)) for values in zip(*columns.values())]


def draw_deck_cells(_web_map: Any, data: Any, layer: LayerSpec) -> Any:
    """Build the deck.gl layer a `cells` layer describes.

    Args:
        _web_map: Unused — a cell's id is its place, so nothing is reprojected.
        data: The table, or whatever the figure's reference opened to.
        layer: The layer's description.

    Returns:
        A :class:`~digitalearth.web.render.renderer.DrawnLayer` on the deck route.

    Raises:
        ValueError: when the description lacks what the layer is built from, or an id is not one of its system's.
    """
    from digitalearth.web.render.renderer import required_props

    _require_layer_api()
    props = required_props(layer, "deck", "system", "ids")
    system = CELL_SYSTEMS[props["system"]]
    frame = with_shown_values(data, layer)
    ids = system.checked(frame[props["ids"]].tolist(), "WebMap.cells()")
    return deck_drawn(layer, props["deck"], _rows(layer, frame, {"cell": ids}), frame)


def draw_deck_columns(web_map: Any, data: Any, layer: LayerSpec) -> Any:
    """Build the deck.gl `ColumnLayer` a `columns` layer describes.

    Args:
        web_map: The map being drawn, whose display CRS the points are placed in.
        data: The layer's source — the placed frame, or what the figure's reference opened to.
        layer: The layer's description.

    Returns:
        A :class:`~digitalearth.web.render.renderer.DrawnLayer` on the deck route.
    """
    from digitalearth.web.render.renderer import required_props

    _require_layer_api()
    props = required_props(layer, "deck")
    placed = placed_in_range(web_map, data, layer)
    positions = [[float(point.x), float(point.y)] for point in placed.geometry]
    return deck_drawn(
        layer, props["deck"], _rows(layer, placed, {"position": positions}), placed
    )


class CellsMixin(_MixinBase):
    """Grid cells by id, and columns on points."""

    if TYPE_CHECKING:  # what the sibling mixins of the composed map provide
        _color_expr: Callable[..., tuple[Any, Encoding]]
        _require_column: Callable[[Any, str], Any]
        _require_points: Callable[[Any, str], None]

    def cells(
        self,
        data: Any,
        column: str | None = None,
        *,
        system: str = "h3",
        value: str | None = None,
        scheme: Any | None = None,
        k: int = 5,
        cmap: str = "viridis",
        color: str = "#3388ff",
        opacity: float = 0.8,
        height: str | None = None,
        name: str | None = None,
        visible: bool = True,
    ) -> Self:
        """Draw the cells of a discrete global grid from their ids, on the GPU.

        The table needs no geometry: the id says where the cell is. A geometry it does carry is used to frame the map
        and is not sent to the page; without one, frame the map yourself with `set_bounds` or a `center`.

        Args:
            data: A table with a column of cell ids — a pyramids `FeatureCollection`, a data frame, or a path or URL
                to one.
            column: The column holding the ids; `None` reads the one named after the system, which is what
                pyramids' `h3_bin` writes.
            system: The grid: `"h3"`, `"s2"`, `"geohash"` or `"quadkey"`.
            value: The column the cells are coloured by; `None` draws them in `color`.
            scheme: A classification scheme for `value`; `None` is a continuous ramp.
            k: Number of classes for a `scheme`.
            cmap: Matplotlib colormap for `value`.
            color: The one colour of cells drawn without a `value`.
            opacity: Opacity in `[0, 1]`.
            height: A column that raises each cell, in metres; tilt the map to see it.
            name: The layer id; `None` numbers it `cells-1`, `cells-2`, …
            visible: Whether the layer starts drawn.

        Returns:
            This map (chainable).

        Raises:
            ValueError: when `system` is not one of the four, when an id is not one of that system's — naming the row —
                or when `opacity` is not a finite number.
            KeyError: when `column`, `value` or `height` names no column of the table.

        Examples:
            - Two H3 cells coloured by their count, and the key that explains them:
                ```python
                >>> import pandas as pd
                >>> from digitalearth.web import WebMap
                >>> counts = pd.DataFrame({"h3": ["8928308280fffff", "89283082803ffff"], "count": [3, 8]})
                >>> m = WebMap(center=(-122.42, 37.77), zoom=12).cells(counts, value="count").legend()
                >>> m.get_layer("cells-1").symbology.encoding("color").field
                'count'

                ```

        See Also:
            digitalearth.web.builders.bigdata.BigDataMixin.hexbin: bins points into hexagons of its own.
        """
        call = "WebMap.cells()"
        _require_layer_api()
        if system not in CELL_SYSTEMS:
            raise ValueError(
                f"{call} knows the grids {list(CELL_SYSTEMS)}; got system={system!r}"
            )
        grid = CELL_SYSTEMS[system]
        table = self._opened(data)
        if hasattr(table, "geometry"):
            table = self._display_gdf(table, method="cells")
        ids = system if column is None else column
        self._require_column(table, ids)
        template = {
            DECK_TYPE_KEY: grid.deck_type,
            grid.accessor: "@@=cell",
            "opacity": as_finite(opacity, "opacity", call),
            "extruded": height is not None,
        }
        return self._deck_filled(
            "cells",
            "deck_cells",
            template,
            data=data,
            frame=table,
            shading=_Shading(value, scheme, k, cmap, color),
            height=height,
            props={"system": system, "ids": ids},
            name=name,
            visible=visible,
        )

    def columns(
        self,
        features: Any,
        height: str,
        *,
        radius: float = 1000.0,
        column: str | None = None,
        scheme: Any | None = None,
        k: int = 5,
        cmap: str = "viridis",
        color: str = "#3388ff",
        opacity: float = 0.8,
        name: str | None = None,
        visible: bool = True,
    ) -> Self:
        """Stand a column on each point, on the GPU, as high as one of its values.

        A bar chart on the map: tilt it with `view` to read the heights.

        Args:
            features: A point `FeatureCollection` / GeoDataFrame, or a path or URL to one.
            height: The column holding each height, in metres on the ground. Scale small values up first.
            radius: Each column's radius, in metres.
            column: The column they are coloured by; `None` draws them in `color`.
            scheme: A classification scheme for `column`; `None` is a continuous ramp.
            k: Number of classes for a `scheme`.
            cmap: Matplotlib colormap for `column`.
            color: The one colour of columns drawn without a `column`.
            opacity: Opacity in `[0, 1]`.
            name: The layer id; `None` numbers it `columns-1`, `columns-2`, …
            visible: Whether the layer starts drawn.

        Returns:
            This map (chainable).

        Raises:
            TypeError: when `features` is not a vector layer.
            KeyError: when `height` or `column` names no feature attribute.
            ValueError: when a geometry is not a point, or `radius` or `opacity` is not a finite number.

        Examples:
            - One bar per town, seen from the side:
                ```python
                >>> import geopandas as gpd
                >>> from shapely.geometry import Point
                >>> from digitalearth.web import WebMap
                >>> towns = gpd.GeoDataFrame(
                ...     {"metres": [900.0, 350.0]}, geometry=[Point(4.90, 52.37), Point(5.12, 52.09)], crs=4326
                ... )
                >>> m = WebMap(pitch=50).columns(towns, "metres", radius=800, name="towns")
                >>> m.layer_ids
                ['towns']

                ```
        """
        call = "WebMap.columns()"
        _require_layer_api()
        gdf = self._display_gdf(features, method="columns")
        self._require_points(gdf, "columns")
        template = {
            DECK_TYPE_KEY: "ColumnLayer",
            "getPosition": "@@=position",
            "radius": as_finite(radius, "radius", call),
            "opacity": as_finite(opacity, "opacity", call),
            "extruded": True,
        }
        return self._deck_filled(
            "columns",
            "deck_columns",
            template,
            data=features,
            frame=gdf,
            shading=_Shading(column, scheme, k, cmap, color),
            height=height,
            props={},
            name=name,
            visible=visible,
        )

    def _deck_filled(
        self,
        prefix: str,
        kind: str,
        template: dict[str, Any],
        *,
        data: Any,
        frame: Any,
        shading: _Shading,
        height: str | None,
        props: Mapping[str, Any],
        name: str | None,
        visible: bool,
    ) -> Self:
        """Record a deck.gl layer whose rows are coloured, and perhaps raised, by a column.

        Args:
            prefix: The layer id's prefix.
            kind: The registered kind.
            template: The deck.gl JSON so far.
            data: What the figure records as the source.
            frame: The opened table.
            shading: What colours the rows.
            height: The height's column, or `None`.
            props: Further values the drawer reads.
            name: The caller's name for the layer.
            visible: Whether it starts drawn.

        Returns:
            This map (chainable).

        Raises:
            KeyError: when a column is not in the table.
        """
        from matplotlib.colors import to_rgba

        encodings: dict[str, Encoding] = {}
        fill = None
        column = shading.column
        if column is None:
            template["getFillColor"] = [
                round(part * 255) for part in to_rgba(shading.color)
            ]
        else:
            values = self._require_column(frame, column)
            _, encodings["color"] = self._color_expr(
                values, column, shading.scheme, shading.k, shading.cmap
            )
            # The key's own values and colours, so what is drawn and what explains it are one classification.
            key = self.last_legend or {}
            fill = {part: key[part] for part in ("kind", "values", "colors")}
            template["getFillColor"] = "@@=fill"
        if height is not None:
            self._require_column(frame, height)
            encodings["height"] = Encoding.by_field("height", height)
            template["getElevation"] = "@@=height"
        self._index_layer(
            self._layer_id(prefix, name),
            name,
            kind=kind,
            visible=visible,
            source=data,
            placed=frame,
            symbology=Symbology(
                encodings=encodings,
                props={
                    **props,
                    "deck": template,
                    "fill": fill,
                    "column": column,
                    "height": height,
                },
            ),
        )
        return self
