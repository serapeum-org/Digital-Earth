"""SymbolsMixin — thematic maps that put marks on areas: dots for counts, and a small chart on each feature."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, Self, cast

import numpy as np

from digitalearth.base.ask import UNSET, Maybe
from digitalearth.base.dotdensity import dots_for
from digitalearth.base.spec import Encoding, LayerSpec, LegendSpec, Scale, Symbology
from digitalearth.base.symbology import categorical_colors
from digitalearth.web.core.base import _require_layer_api, as_finite, placed_features

if TYPE_CHECKING:
    from digitalearth.web.core.base import WebMapBase as _MixinBase
else:
    _MixinBase = object

__all__ = ["CHART_KINDS", "ChartImages", "SymbolsMixin", "draw_feature_charts"]

#: The charts `feature_charts` can draw.
CHART_KINDS: tuple[str, ...] = ("pie", "donut", "bar")

#: How much of a ring is its hole, as a share of the radius.
_HOLE = 0.55

#: The smallest chart, in pixels. A smaller one shows no parts.
_SMALLEST = 10.0

#: The property that says which picture a feature is drawn with.
_CHART = "de:chart"


@dataclass(frozen=True)
class ChartImages:
    """The pictures of one layer's charts, which the page draws from these numbers.

    Attributes:
        layer_id: The layer they belong to; their names start with it.
        look: What they share: the `kind`, the `colors`, the `line` between parts, and the size of the `hole`.
        charts: One `[size, parts]` per feature: its size in pixels, and its parts from 0 to 1.
    """

    method: ClassVar[str] = "addChartImages"

    layer_id: str
    look: dict[str, Any]
    charts: list[Any] = field(default_factory=list)

    def call(self) -> tuple[str, dict[str, Any], list[Any]]:
        """Return the arguments of the page's `addChartImages`.

        Returns:
            The layer's id, the look, and the charts.
        """
        return self.layer_id, self.look, self.charts


def _parts_of(gdf: Any, chart: Any, caller: str) -> tuple[np.ndarray, np.ndarray]:
    """Work out how every feature's chart divides, and how large it is.

    Args:
        gdf: The features.
        chart: What the layer recorded: its `kind`, `columns`, `size`, and whether it is sized `by_total`.
        caller: The public method, for the messages.

    Returns:
        `(parts, sizes)`: the parts from 0 to 1, one row per feature, and the sizes in pixels. A feature with nothing to
        show has size 0.

    Raises:
        KeyError: when a column is missing.
        ValueError: when a column holds something other than numbers of zero and above.
    """
    held = []
    for column in chart["columns"]:
        if column not in gdf.columns:
            raise KeyError(
                f"{caller}: column {column!r} not found in the feature attributes"
            )
        try:
            values = np.asarray(gdf[column], dtype=float)
        except (TypeError, ValueError):
            raise ValueError(
                f"{caller} needs numbers in the column {column!r}"
            ) from None
        if (values < 0).any() or np.isinf(values).any():
            raise ValueError(
                f"{caller} needs numbers of zero and above in the column {column!r}"
            )
        held.append(np.nan_to_num(values))
    table = np.stack(held, axis=-1)
    totals = table.sum(axis=-1)
    empty = totals <= 0
    size = float(chart["size"])
    if chart["kind"] == "bar":
        # One scale for the whole map: a bar twice as tall is a value twice as large, wherever it stands.
        parts = table / max(float(table.max(initial=0.0)), 1e-300)
        sizes = np.full(len(table), size)
    else:
        parts = table / np.where(empty, 1.0, totals)[:, None]
        sizes = np.full(len(table), size)
        if chart["by_total"] and not empty.all():
            # The area says how much there is, so the width follows its square root.
            sizes = np.maximum(size * np.sqrt(totals / totals.max()), _SMALLEST)
    return parts, np.where(empty, 0.0, sizes)


def draw_feature_charts(web_map: Any, data: Any, layer: LayerSpec) -> Any:
    """Build the point source, the pictures and the symbol layer of a map of small charts.

    Args:
        web_map: The map being drawn, whose display CRS the features are placed in.
        data: The layer's source.
        layer: The layer's description.

    Returns:
        A :class:`~digitalearth.web.render.renderer.DrawnLayer`.

    Raises:
        KeyError: when the data lacks one of the columns.
        ValueError: when the description does not say what to draw, or a column does not hold numbers of zero and above.
    """
    from digitalearth.web.render.renderer import DrawnLayer, required_props

    layer_cls, layer_types = _require_layer_api()
    chart = required_props(layer, "charts")["charts"]
    gdf = placed_features(web_map, data, layer)
    parts, sizes = _parts_of(gdf, chart, f"layer {layer.id!r}")
    # An area gets one chart, inside it. MapLibre would put one on every piece of an island state.
    here = (sizes > 0) & ~(gdf.geometry.isna() | gdf.geometry.is_empty).to_numpy()
    marks = gdf[here].copy()
    marks.geometry = marks.geometry.representative_point()
    marks[_CHART] = np.arange(len(marks))
    look = {
        "kind": chart["kind"],
        "colors": list(chart["colors"]),
        "line": chart["line_color"],
        "hole": _HOLE if chart["kind"] == "donut" else 0,
    }
    charts = [
        [round(float(size), 1), [round(float(part), 4) for part in row]]
        for size, row in zip(sizes[here], parts[here])
    ]
    source_id = f"{layer.id}-src"
    return DrawnLayer(
        source_id=source_id,
        source_spec=marks,
        layer=layer_cls(
            id=layer.id,
            type=layer_types.SYMBOL,
            source=source_id,
            layout={
                "icon-image": [
                    "concat",
                    f"{layer.id}-chart-",
                    ["to-string", ["get", _CHART]],
                ],
                "icon-allow-overlap": True,
                # Bars stand on their place; a round chart is centred on it.
                "icon-anchor": "bottom" if chart["kind"] == "bar" else "center",
            },
            paint={"icon-opacity": float(chart["opacity"])},
            filter=layer.filter,
        ),
        images=(ChartImages(layer.id, look, charts),),
    )


class SymbolsMixin(_MixinBase):
    """Adds :meth:`dot_density` and :meth:`feature_charts` to a :class:`~digitalearth.web.map.WebMap`."""

    @staticmethod
    def _column_colors(columns: Sequence[str], colors: Any) -> list[str]:
        """Return one colour per column, in the order of the columns.

        Args:
            columns: The columns.
            colors: A colormap, or one colour per column.

        Returns:
            The colours, as hex.

        Raises:
            ValueError: when a list of colours is shorter than the columns.
        """
        if not isinstance(colors, str) and isinstance(colors, Sequence):
            if len(colors) < len(columns):
                raise ValueError(
                    f"colors= gives {len(colors)} colours for {len(columns)} columns"
                )
        numbered = categorical_colors(np.arange(len(columns)), colors)[1]
        return list(numbered)

    @staticmethod
    def _named_columns(columns: str | Sequence[str], caller: str) -> list[str]:
        """Return the columns as a list, refusing none and the same one twice.

        Args:
            columns: One column, or several.
            caller: The public method, for the message.

        Returns:
            The columns.

        Raises:
            ValueError: when there are none, or one is named twice.
        """
        named = [columns] if isinstance(columns, str) else list(columns)
        if not named or len(set(named)) != len(named):
            raise ValueError(
                f"{caller} needs one or more different columns; got {named}"
            )
        return named

    def dot_density(
        self,
        features: Any,
        columns: str | Sequence[str],
        *,
        per_dot: float | None = None,
        colors: Any = "tab10",
        size: float = 1.5,
        opacity: float = 0.9,
        seed: int = 0,
        name: str | None = None,
        visible: bool = True,
    ) -> Self:
        """Show counts per area as dots: one dot for so many people, cows or hectares.

        The dots of an area are placed in it at random, each square kilometre being as likely as the next, so they show
        how many and roughly where, not the exact places. Several columns give dots of several colours in one layer.

        Args:
            features: Polygons with counts: a pyramids `FeatureCollection`, a GeoDataFrame, or a path or URL to one.
            columns: The column of counts, or several. Counts, not shares or densities: they are added up.
            per_dot: What one dot stands for. `None` picks a round number that gives at most about 5000 dots.
            colors: A colormap, or one colour per column.
            size: The radius of a dot, in pixels.
            opacity: The dots' opacity, from 0 to 1.
            seed: Where the random numbers start. The same seed gives the same map.
            name: What a layer switcher calls this layer; `None` uses its generated id.
            visible: Whether the layer starts visible.

        Returns:
            The same map instance, so builder calls chain. The layer is a `points` layer of the dots, so `set_data`
            takes dots too. Its key, drawn by `legend()`, is titled with what a dot stands for.

        Raises:
            KeyError: when a column is not there.
            TypeError: when a shape is not a polygon.
            ValueError: when a column does not hold counts, `per_dot` is not above zero, or there is no dot to draw.

        Examples:
            - Each dot is ten people, so the town of 300 gets thirty:
                ```python
                >>> import geopandas as gpd
                >>> from shapely.geometry import box
                >>> from digitalearth.web import WebMap
                >>> town = gpd.GeoDataFrame({"people": [300]}, geometry=[box(5, 52, 5.1, 52.1)], crs=4326)
                >>> m = WebMap().dot_density(town, "people", per_dot=10, name="dots")
                >>> len(m.figure_spec.sources["dots"].open()), m.last_legend["column"]
                (30, '1 dot = 10')

                ```

        See Also:
            digitalearth.web.builders.vector.VectorMixin.choropleth: colours each area by a share or a density.
        """
        call = "WebMap.dot_density()"
        named = self._named_columns(columns, call)
        palette = self._column_colors(named, colors)
        areas = self._display_gdf(features, method="dot_density")
        dots, per_dot = dots_for(areas, named, per_dot=per_dot, seed=seed, caller=call)
        title = f"1 dot = {per_dot:,.12g}"
        # The columns take their colours in the order given, and a categorical scale takes them sorted.
        order = categorical_colors(dots["counted"], "tab10")[0]
        # `points` is a sibling mixin's, which the type of this one does not show.
        cast(Any, self).points(
            dots.rename(columns={"counted": title}),
            column=title,
            scheme="categorical",
            cmap=[palette[named.index(each)] for each in order],
            size=size,
            opacity=opacity,
            name=name,
            visible=visible,
        )
        return self

    def feature_charts(
        self,
        features: Any,
        columns: Sequence[str],
        *,
        kind: str = "pie",
        size: float = 40.0,
        by_total: bool = True,
        colors: Any = "tab10",
        line_color: str = "#ffffff",
        opacity: Maybe[float] = UNSET,
        name: str | None = None,
        visible: bool = True,
    ) -> Self:
        """Draw a small chart on every feature, showing how several columns compare.

        Args:
            features: Points, lines or polygons: a pyramids `FeatureCollection`, a GeoDataFrame, or a path or URL to
                one. A chart on an area stands inside it.
            columns: The columns to compare: numbers of zero and above in one unit. A missing number counts as zero, and
                a feature with nothing in any column gets no chart.
            kind: `"pie"`, `"donut"`, or `"bar"`. Bars share one scale over the whole map.
            size: The size of the largest chart, in pixels.
            by_total: Whether the area of a pie or a ring follows its total. `False` draws them all alike.
            colors: A colormap, or one colour per column.
            line_color: The line between the parts.
            opacity: The charts' opacity, from 0 to 1. Opaque when not given.
            name: What a layer switcher calls this layer; `None` uses its generated id.
            visible: Whether the layer starts visible.

        Returns:
            The same map instance, so builder calls chain.

        Raises:
            KeyError: when a column is not there.
            ValueError: for a chart that is not one of the three, for no columns or one named twice, for fewer colours
                than columns, for a size that is not above zero, or for a column that does not hold numbers of zero and
                above.

        Examples:
            - A ring per town, with a key that names the columns:
                ```python
                >>> import geopandas as gpd
                >>> from shapely.geometry import Point
                >>> from digitalearth.web import WebMap
                >>> towns = gpd.GeoDataFrame(
                ...     {"car": [60, 10], "bike": [40, 30]}, geometry=[Point(5.1, 52.1), Point(5.4, 52.2)], crs=4326
                ... )
                >>> m = WebMap().feature_charts(towns, ["car", "bike"], kind="donut", name="trips")
                >>> m.legend(title="Trips by").last_legend["values"]
                ['car', 'bike']

                ```

        See Also:
            dot_density: shows how many there are, rather than how they divide.
        """
        call = "WebMap.feature_charts()"
        if kind not in CHART_KINDS:
            raise ValueError(
                f"{call}: kind= is one of {list(CHART_KINDS)}; got {kind!r}"
            )
        _require_layer_api()
        named = self._named_columns(columns, call)
        size = as_finite(size, "size", call)
        if size <= 0:
            raise ValueError(f"{call} needs a size above zero; got {size}")
        palette = self._column_colors(named, colors)
        chart = {
            "kind": kind,
            "columns": named,
            "size": size,
            "by_total": bool(by_total),
            "colors": palette,
            "line_color": line_color,
            "opacity": 1.0 if opacity is UNSET else as_finite(opacity, "opacity", call),
        }
        gdf = self._display_gdf(features, method="feature_charts")
        _parts_of(gdf, chart, call)
        scale = Scale.categorical(named, palette)
        # Before the layer, which files the key it finds here as its own.
        self.last_breaks = list(named)
        self.last_legend = self._legend_dict(
            LegendSpec.from_scale(scale, title=None), "column"
        )
        layer_id = self._layer_id("charts", name)
        self._index_layer(
            layer_id,
            name,
            kind="feature_charts",
            visible=visible,
            source=features,
            placed=gdf,
            symbology=Symbology(
                encodings={"color": Encoding.by_field("color", "column", scale=scale)},
                props={"charts": chart},
            ),
        )
        self._last_layer_id = layer_id
        return self
