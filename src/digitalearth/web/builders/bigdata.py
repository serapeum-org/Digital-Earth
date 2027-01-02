"""BigDataMixin — web-tier big-data builders (DW.3, recipes W3/W4).

GPU-friendly renderers for large feature sets:

* ``heatmap`` — a MapLibre ``heatmap`` layer (optionally weighted by a column);
* ``cluster`` — a MapLibre clustered GeoJSON source with cluster bubbles, count labels and unclustered points;
* ``deck_scatter`` / ``deck_polygons`` — deck.gl ``GeoJsonLayer`` layers driven through the maplibre widget's
  ``add_deck_layers`` (deck.gl JSON), so millions of features render on the GPU instead of one DOM glyph each.
  Each owns a ``LayerSpec`` and a queue slot (#396), so it is in ``layer_ids`` and is removable, hideable and
  reorderable by id — :func:`draw_deck_geojson` rebuilds it from the recorded template, the same way
  ``point_cloud``/``gltf`` are rebuilt.

A large table of points or polygons is not written out as GeoJSON: from
:data:`~digitalearth.web.builders.columns.PACKED_FROM` features on, `deck_scatter` and `deck_polygons` send the
coordinates as the bytes of numbers, laid out as GeoArrow does, and the page hands them to deck.gl as typed arrays
(#426). That needs no Arrow library on either side.

Builders that colour by value reuse the base ``_color_expr`` helpers; numpy/maplibre are imported lazily.
"""

import math
import sys
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, Self

import numpy as np
from loguru import logger

from digitalearth.base.ask import UNSET, Ask, Maybe
from digitalearth.base.bigdata import validate_big_data_threshold
from digitalearth.base.spec import (
    Encoding,
    LayerSpec,
    LegendSpec,
    Scale,
    Symbology,
)
from digitalearth.base.symbology import as_colormap
from digitalearth.web.builders import columns
from digitalearth.web.builders.deckrows import deck_drawn, placed_in_range, whole_turns
from digitalearth.web.core.base import _require_layer_api, as_finite, placed_features

if TYPE_CHECKING:  # pragma: no cover - resolved by the type checker, never at runtime
    from digitalearth.web.core.base import WebMapBase as _MixinBase
else:  # at runtime the mixin stays a plain class, so the composed MRO is unchanged
    _MixinBase = object


#: deck.gl's JSON layer protocol names the layer class under this key. The ``@@`` prefix is the
#: converter's marker for "interpret this value, do not pass it through", so it is protocol rather
#: than a label — worth naming once so a typo cannot silently produce a layer deck.gl ignores.
#: What an unstyled heatmap is drawn at. The value left the signature with #334; this is where it lives
#: now, cited by name from the docstring that used to show it.
HEATMAP_OPACITY = 0.8

DECK_TYPE_KEY = "@@type"

#: The length of a degree of latitude, in metres.
_DEGREE = 111_320.0

#: The most squares a contour layer may lay. The page holds each of them, and takes about 25 MB for a million.
_MOST_SQUARES = 20_000_000

#: The cluster aggregates ``cluster(color_by=...)`` offers, mapped to the MapLibre ``clusterProperties``
#: operator that accumulates them in the browser (``["+", map]`` sums, ``["max", map]`` takes the maximum).
#: A name outside this table is refused rather than accepted and left building nothing — the inertness
#: #242/#244 removed from the controls.
CLUSTER_AGGREGATES = {"sum": "+", "max": "max"}

#: How the weights in a square are combined: over the weights of every point, and the square each point is in.
CELL_AGGREGATES = {
    "count": lambda weights, cells: np.bincount(cells),
    "sum": lambda weights, cells: np.bincount(cells, weights),
    "mean": lambda weights, cells: np.bincount(cells, weights) / np.bincount(cells),
    "max": lambda weights, cells: _extreme(np.maximum, weights, cells),
    "min": lambda weights, cells: _extreme(np.minimum, weights, cells),
}


def _extreme(keep: Any, weights: Any, cells: Any) -> Any:
    """Return the largest or the smallest weight in each square.

    Args:
        keep: `np.maximum` or `np.minimum`.
        weights: The weight of every point.
        cells: The number of the square each point is in.

    Returns:
        One weight for each square.
    """
    held = np.empty(cells.max() + 1)
    held[cells] = weights  # any weight of the square to start from
    keep.at(held, cells, weights)
    return held


def _combination(aggregate: str, weight: str | None, caller: str) -> str:
    """Return how the weights of a square are combined, or refuse what the page cannot do.

    Args:
        aggregate: The caller's `aggregate=`, in any case.
        weight: The caller's `weight=`.
        caller: The builder, for the message.

    Returns:
        One of :data:`CELL_AGGREGATES`.

    Raises:
        ValueError: when it is none of those, or does not go with the `weight`.
    """
    wanted = aggregate.lower()
    if wanted not in CELL_AGGREGATES:
        raise ValueError(
            f"{caller} combines with one of {list(CELL_AGGREGATES)}; got aggregate={aggregate!r}"
        )
    if wanted != "count" and weight is None:
        raise ValueError(
            f"{caller} needs weight=, the column to combine, for aggregate={aggregate!r}"
        )
    if wanted == "count" and weight is not None:
        raise ValueError(
            f"{caller} counts the points unless it is told how to combine {weight!r}; "
            'pass aggregate="sum", "mean", "max" or "min" with weight='
        )
    return wanted


def _asked_levels(levels: Sequence[float], caller: str) -> list[float]:
    """Return the levels a caller names, or refuse a list that does not go up.

    Args:
        levels: The caller's `levels=`.
        caller: The builder, for the message.

    Returns:
        The levels as numbers, from low to high.

    Raises:
        ValueError: when there are none, or they do not go up.
    """
    steps = [as_finite(level, "levels", caller) for level in levels]
    if not steps or np.any(np.diff(steps) <= 0):
        raise ValueError(
            f"{caller} takes levels that go up, from low to high; got {levels!r}"
        )
    return steps


def _cell_values(places: Any, weights: Any, cell_size: float, aggregate: str) -> Any:
    """Return what the squares that hold a point come to, much as the page works it out.

    Args:
        places: The points, in degrees.
        weights: Their weights, or `None` to count them.
        cell_size: The side of a square, in metres.
        aggregate: One of :data:`CELL_AGGREGATES`.

    Returns:
        A number for each square. The page may lay its squares elsewhere, so its numbers differ a little.

    Examples:
        - Two points in one square and one in another:
            ```python
            >>> import geopandas as gpd
            >>> from digitalearth.web.builders.bigdata import _cell_values
            >>> places = gpd.GeoSeries(gpd.points_from_xy([0.001, 0.002, 5.0], [0.001, 0.002, 5.0]))
            >>> _cell_values(places, None, 1000, "count").tolist()
            [2, 1]

            ```
    """
    lon, lat = places.x.to_numpy(), places.y.to_numpy()
    high = cell_size / _DEGREE
    wide = high / np.cos(np.radians(lat.mean()))
    held = np.ones(len(lon)) if weights is None else np.asarray(weights, dtype=float)
    known = np.isfinite(lon) & np.isfinite(lat) & np.isfinite(held)
    squares = np.floor(np.stack([lon / wide, lat / high], axis=1)[known])
    _, cells = np.unique(squares, axis=0, return_inverse=True)
    return CELL_AGGREGATES[aggregate](held[known], cells.ravel())


def _as_one_cloud(longitudes: Any) -> Any:
    """Return the longitudes of points with those on the two sides of the date line next to each other.

    The page lays one grid over all the points of a contour layer. With points at 179 and at -179 it would go around the
    world, draw false lines along the date line, and need a gigabyte for squares of a kilometre.

    Args:
        longitudes: The longitudes, in degrees.

    Returns:
        The longitudes from -180 to 180. Points that lie around the date line, within a quarter of the world, are
        counted on past it instead, on the side where most of the cloud lies.

    Examples:
        - Points around Fiji, and points in Samoa and in Europe, which stay apart:
            ```python
            >>> import numpy as np
            >>> from digitalearth.web.builders.bigdata import _as_one_cloud
            >>> _as_one_cloud(np.array([177.0, 179.0, -179.0])).tolist()
            [177.0, 179.0, 181.0]
            >>> _as_one_cloud(np.array([188.0, 5.0, 10.0])).tolist()
            [-172.0, 5.0, 10.0]

            ```
    """
    held = longitudes - whole_turns(longitudes)
    known = np.sort(held[np.isfinite(held)])
    gaps = np.diff(known)
    if not gaps.size or gaps.max() < 270:
        return held
    last, first = known[gaps.argmax()], known[gaps.argmax() + 1]
    joined = held + 360 * (held <= last)
    return joined - whole_turns((first + last + 360) / 2)


def _refuse_too_many_squares(places: Any, cell_size: float, caller: str) -> None:
    """Refuse squares that are too small for the area the points cover.

    Args:
        places: The points, in degrees.
        cell_size: The side of a square, in metres.
        caller: The builder, for the message.

    Raises:
        ValueError: when more than :data:`_MOST_SQUARES` would cover the points. The message has a size that fits.
    """
    corners = np.stack([_as_one_cloud(places.x.to_numpy()), places.y.to_numpy()])
    corners = corners[:, np.isfinite(corners).all(axis=0)]
    if not corners.size:
        return
    across, down = np.ptp(corners, axis=1) * _DEGREE
    area = across * np.cos(np.radians(corners[1].mean())) * down
    smallest = math.sqrt(area / _MOST_SQUARES)
    if cell_size < smallest:
        step = 10 ** (math.floor(math.log10(smallest)) - 1)
        raise ValueError(
            f"{caller} would lay more squares over these points than a browser can hold; pass a cell_size of "
            f"{math.ceil(smallest / step) * step:g} metres or more, got {cell_size:g}"
        )


def _spread_levels(values: Any, count: int, caller: str) -> list[float]:
    """Return levels spread evenly between the lowest and the highest of some values.

    Args:
        values: The values.
        count: How many levels.
        caller: The builder, for the message.

    Returns:
        The levels, from low to high. Just the value where all are the same.

    Raises:
        ValueError: when `count` is not above 0, or there are no values.

    Examples:
        - Three levels between 0 and 40:
            ```python
            >>> from digitalearth.web.builders.bigdata import _spread_levels
            >>> _spread_levels([0, 7, 40], 3, "density_contours()")
            [10.0, 20.0, 30.0]

            ```
    """
    if count < 1:
        raise ValueError(f"{caller} draws at least one level; got levels={count!r}")
    if len(values) == 0:
        raise ValueError(f"{caller} got no point with a place and a weight")
    lowest, highest = float(min(values)), float(max(values))
    if lowest == highest:
        return [highest]
    return [float(step) for step in np.linspace(lowest, highest, count + 2)[1:-1]]


def draw_heatmap(web_map: Any, data: Any, layer: LayerSpec) -> Any:
    """Build the MapLibre heatmap layer over a point collection.

    Args:
        web_map: The map being drawn, whose display CRS the points are placed in.
        data: The layer's source — the point frame the builder already placed, or whatever the figure's
            reference opened to when the layer is drawn back from a description.
        layer: The layer's description.

    Returns:
        A :class:`~digitalearth.web.render.renderer.DrawnLayer`.

    Raises:
        ValueError: when the description records no `paint` for the heatmap, naming the layer, its kind
            and what is missing.
        TypeError: when the figure's source is not a vector layer, and OffLimbError when the warp
            places none of its geometry and the map is `strict` — both from :func:`placed_features`,
            which places the data when the drawer is handed nothing already placed.
    """
    from digitalearth.web.render.renderer import DrawnLayer, required_props

    layer_cls, layer_types = _require_layer_api()
    paint = required_props(layer, "paint")["paint"]
    source_id = f"{layer.id}-src"
    return DrawnLayer(
        source_id=source_id,
        source_spec=placed_features(web_map, data, layer),
        layer=layer_cls(
            id=layer.id,
            type=layer_types.HEATMAP,
            source=source_id,
            paint=dict(paint),
        ),
    )


def draw_clusters(web_map: Any, data: Any, layer: LayerSpec) -> Any:
    """Build the clustered source and its three layers: bubbles, counts and loose points.

    One description carries all three because they are one thing to a viewer — removing the layer takes
    the counts and the loose points with it.

    Args:
        web_map: The map being drawn, whose display CRS the points are placed in.
        data: The layer's source — the point frame the builder already placed, or whatever the figure's
            reference opened to when the layer is drawn back from a description.
        layer: The layer's description.

    Returns:
        A :class:`~digitalearth.web.render.renderer.DrawnLayer` whose `extra_layers` hold the counts and the
        unclustered points, drawn under the layer's own id suffixed ``-count`` and ``-unclustered``.

    Raises:
        ValueError: when the description records none of the values the clustering is built from —
            its colours, its radius or the zoom it stops clustering at — naming the layer, its kind and
            what is missing.
        TypeError: when the figure's source is not a vector layer, and OffLimbError when the warp
            places none of its geometry and the map is `strict` — both from :func:`placed_features`,
            which places the data when the drawer is handed nothing already placed.
    """
    from maplibre.sources import GeoJSONSource, geopandas_to_geojson

    from digitalearth.web.render.renderer import DrawnLayer, derived_ids, required_props

    layer_cls, layer_types = _require_layer_api()
    props = required_props(layer, "color", "text_color", "radius", "max_zoom")
    count_id, loose_id = derived_ids("clusters", layer.id)
    source_id = f"{layer.id}-src"
    color, text_color = props["color"], props["text_color"]
    # The value-styling half (WB-22), both optional: `cluster_properties` is the browser accumulator the
    # source needs, and `cluster_color` is the classified expression that reads its result. Absent — a plain
    # cluster — the source clusters without aggregating and the bubbles keep the flat colour, exactly as before.
    cluster_properties = layer.symbology.props.get("cluster_properties")
    bubble_color = layer.symbology.props.get("cluster_color", color)
    source_options: dict = {
        "cluster": True,
        "cluster_radius": int(props["radius"]),
        "cluster_max_zoom": int(props["max_zoom"]),
    }
    if cluster_properties:
        source_options["cluster_properties"] = dict(cluster_properties)
    return DrawnLayer(
        source_id=source_id,
        source_spec=GeoJSONSource(
            data=geopandas_to_geojson(placed_features(web_map, data, layer)),
            **source_options,
        ),
        layer=layer_cls(
            id=layer.id,
            type=layer_types.CIRCLE,
            source=source_id,
            filter=["has", "point_count"],
            paint={
                "circle-color": bubble_color,
                "circle-radius": ["step", ["get", "point_count"], 15, 50, 20, 200, 25],
            },
        ),
        extra_layers=(
            layer_cls(
                id=count_id,
                type=layer_types.SYMBOL,
                source=source_id,
                filter=["has", "point_count"],
                layout={
                    "text-field": ["get", "point_count_abbreviated"],
                    "text-size": 12,
                },
                paint={"text-color": text_color},
            ),
            layer_cls(
                id=loose_id,
                type=layer_types.CIRCLE,
                source=source_id,
                filter=["!", ["has", "point_count"]],
                paint={"circle-color": color, "circle-radius": 5},
            ),
        ),
    )


def draw_deck_geojson(web_map: Any, data: Any, layer: LayerSpec) -> Any:
    """Build the deck.gl ``GeoJsonLayer`` a `deck_scatter` or `deck_polygons` layer describes.

    The big-data counterpart of :func:`~digitalearth.web.builders.threed.draw_point_cloud` and
    :func:`~digitalearth.web.builders.threed.draw_model`: it rebuilds the deck.gl JSON layer from the template the
    builder recorded, serialising the layer's own feature collection into its ``data`` field. Because the
    layer owns a description and a queue slot (#396), it joins the page's one deck overlay from that slot —
    so it carries the style layer it draws beneath as ``beforeId`` and is addressable by id like every other
    layer, which is what the single shared :class:`~digitalearth.web.core.base._DeckOverlay` slot could not give
    the undescribed routes.

    Args:
        web_map: The map being drawn, whose display CRS the geometry is placed in.
        data: The layer's source — the frame the builder already placed, or whatever the figure's reference
            opened to when the layer is drawn back from a description.
        layer: The layer's description.

    Returns:
        A :class:`~digitalearth.web.render.renderer.DrawnLayer` on the deck route, carrying the deck.gl JSON layer
        the page composes into its one overlay.

    Raises:
        ValueError: when the description records no ``deck`` template — the deck.gl layer dict the builder
            recorded — naming the layer, its kind and what is missing.
        TypeError: when the figure's source is not a vector layer, and OffLimbError when the warp places
            none of its geometry and the map is `strict` — both from
            :func:`~digitalearth.web.core.base.placed_features`.
    """
    from maplibre.sources import geopandas_to_geojson

    from digitalearth.web.render.renderer import required_props

    _require_layer_api()
    template = required_props(layer, "deck")["deck"]
    placed = placed_in_range(web_map, data, layer)
    large = len(placed) >= columns.PACKED_FROM
    rows = columns.packed_shapes(placed.geometry) if large else None
    if rows is None:
        rows = geopandas_to_geojson(placed)
    return deck_drawn(layer, template, rows, placed)


def draw_deck_arc(web_map: Any, data: Any, layer: LayerSpec) -> Any:
    """Build the deck.gl ``ArcLayer`` an `arcs` layer describes.

    Each line's endpoints become one arc's source and target. The template the builder recorded carries the
    colours and width and the ``@@=`` accessors (``source``/``target``); this fills the ``data`` with one
    ``{"source": [lon, lat], "target": [lon, lat]}`` row per line, read off the placed geometry.

    Args:
        web_map: The map being drawn, whose display CRS the geometry is placed in.
        data: The layer's source — the placed frame, or what the figure's reference opened to.
        layer: The layer's description.

    Returns:
        A :class:`~digitalearth.web.render.renderer.DrawnLayer` on the deck route.
    """
    from digitalearth.web.render.renderer import required_props

    _require_layer_api()
    template = required_props(layer, "deck")["deck"]
    placed = placed_in_range(web_map, data, layer)
    rows = []
    for geom in placed.geometry:
        coords = list(geom.coords)
        rows.append(
            {
                "source": [float(coords[0][0]), float(coords[0][1])],
                "target": [float(coords[-1][0]), float(coords[-1][1])],
            }
        )
    return deck_drawn(layer, template, rows, placed)


def draw_deck_aggregate(web_map: Any, data: Any, layer: LayerSpec) -> Any:
    """Build the deck.gl layer a `hexbin`, `gridbin` or `density_contours` layer describes.

    The template carries the cell's size, the aggregation and the `@@=position` (and, when a weight column was
    named, ``@@=<weight>``) accessors; this fills the ``data`` with one ``{"position": [lon, lat]}`` row per
    point — plus the weight value under its column name when one was named — read off the placed points.

    Args:
        web_map: The map being drawn, whose display CRS the points are placed in.
        data: The layer's source — the placed frame, or what the figure's reference opened to.
        layer: The layer's description.

    Returns:
        A :class:`~digitalearth.web.render.renderer.DrawnLayer` on the deck route.
    """
    from digitalearth.web.render.renderer import required_props

    _require_layer_api()
    props = required_props(layer, "deck", "weight")
    template = props["deck"]
    weight = props["weight"]
    placed = placed_in_range(web_map, data, layer)
    longitudes = placed.geometry.x.to_numpy()
    if layer.kind == "deck_contours":
        longitudes = _as_one_cloud(longitudes)
    rows = []
    for lng, (_, row) in zip(longitudes.tolist(), placed.iterrows()):
        record: dict[str, Any] = {"position": [lng, float(row.geometry.y)]}
        if weight is not None:
            record[weight] = float(row[weight])
        rows.append(record)
    return deck_drawn(layer, template, rows)


def draw_deck_trips(web_map: Any, data: Any, layer: LayerSpec) -> Any:
    """Build the deck.gl ``TripsLayer`` a `trips` layer describes.

    Each line's vertices become one trajectory's ``path``, paired with the per-vertex times read off the named
    timestamp column. The template the builder recorded carries the colour, width, ``trailLength`` and the
    ``currentTime`` baseline, plus the ``@@=`` accessors (``path``/``timestamps``); this fills the ``data`` with
    one ``{"path": [[lon, lat], ...], "timestamps": [t, ...]}`` row per line, read off the placed geometry.

    Args:
        web_map: The map being drawn, whose display CRS the geometry is placed in.
        data: The layer's source — the placed frame, or what the figure's reference opened to.
        layer: The layer's description.

    Returns:
        A :class:`~digitalearth.web.render.renderer.DrawnLayer` on the deck route.

    Raises:
        ValueError: when a trajectory's timestamp array does not match its vertex count — naming the layer,
            so a mis-built figure fails loudly rather than drawing a trail deck.gl cannot animate.
    """
    from digitalearth.web.render.renderer import required_props

    _require_layer_api()
    props = required_props(layer, "deck", "timestamps")
    template = props["deck"]
    ts_col = props["timestamps"]
    placed = placed_in_range(web_map, data, layer)
    rows = []
    for _, row in placed.iterrows():
        path = [[float(coord[0]), float(coord[1])] for coord in row.geometry.coords]
        times = [float(t) for t in row[ts_col]]
        if len(times) != len(path):
            raise ValueError(
                f"trips layer {layer.id!r}: a trajectory has {len(path)} vertices but "
                f"{len(times)} timestamp(s); each vertex needs exactly one timestamp"
            )
        rows.append({"path": path, "timestamps": times})
    return deck_drawn(layer, template, rows, placed)


class BigDataMixin(_MixinBase):
    """Heatmap / cluster / deck.gl builders for :class:`~digitalearth.web.map.WebMap`.

    A capability mixin of :class:`~digitalearth.web.map.WebMap`: it is only ever composed into that map class, never
    instantiated or subclassed on its own. Its methods reach the layer registry, the display CRS and the render/save
    lifecycle — and the sibling mixins' methods — through ``self``, and only the composition supplies those.

    The ``if TYPE_CHECKING`` base declared above the class is what records that contract for a type checker: it
    resolves each ``self.<attr>`` against :class:`~digitalearth.web.core.base.WebMapBase`, the state ``WebMap`` inherits.
    At runtime that base is plain ``object``, so composing this mixin leaves the ``WebMap`` MRO exactly what it was
    before the annotation.

    See Also:
        digitalearth.web.map.WebMap: the composition that supplies the state these methods use.
        digitalearth.web.core.base.WebMapBase: the typing-only base declared above the class.
    """

    if TYPE_CHECKING:  # what the sibling mixins of the composed map provide
        _band_key: Callable[..., dict]
        _require_column: Callable[[Any, str], Any]

    @staticmethod
    def _require_points(gdf: Any, method: str) -> None:
        """Raise ``TypeError`` unless every geometry in ``gdf`` is a point (the only kind these layers map).

        Args:
            gdf: The display-CRS GeoDataFrame about to be drawn.
            method: The calling builder name (quoted in the error).

        Raises:
            TypeError: when ``gdf`` holds any non-point geometry (MapLibre heatmap/clustering are point-only,
                so polygons/lines would render nothing).
        """
        kinds = set(gdf.geometry.geom_type.unique())
        if not kinds <= {"Point", "MultiPoint"}:
            raise TypeError(
                f"{method}() needs point geometries; got {sorted(kinds)}. Use choropleth/polygons for areas."
            )

    def heatmap(
        self,
        features: Any,
        *,
        weight: str | None = None,
        radius: float = 30.0,
        intensity: float = 1.0,
        opacity: Maybe[float] = UNSET,
    ) -> Self:
        """Render a point ``FeatureCollection`` as a MapLibre heatmap (recipe W4).

        Args:
            features: A pyramids point ``FeatureCollection`` / GeoDataFrame.
                A path or URL to one is taken too, and is the only input this layer can be
                written down with — a pyramids object does not know where it came from. The reference
                is opened at the display choke point
                (:meth:`~digitalearth.web.core.base.WebMapBase._opened`) and the caller's own path is what
                the figure records.
            weight: Optional value column; cells are weighted by it (normalised to ``[0, 1]``). ``None``
                weights every point equally.
            radius: Heat kernel radius in pixels.
            intensity: Global intensity multiplier.
            opacity: Heatmap layer opacity in ``[0, 1]``.

        Returns:
            The same map instance, so builder calls chain.

        Raises:
            ValueError: when ``radius``, ``intensity`` or ``opacity`` is not a finite number — refused at
                this call, because a figure holding NaN or infinity could not be written down.
            TypeError: when ``features`` is not a point layer.
            KeyError: when ``weight`` names no feature attribute, or when ``features`` is a URL with no
                resolver registered for its scheme.
            FileNotFoundError: when ``features`` is a path that names nothing.
        """
        #: This builder's own name, for the refusals below to quote back at the caller.
        call = "WebMap.heatmap()"
        import numpy as np

        _require_layer_api()
        ask = Ask()
        paint: dict = {
            "heatmap-radius": as_finite(radius, "radius", call),
            "heatmap-intensity": as_finite(intensity, "intensity", call),
            "heatmap-opacity": as_finite(
                ask("heatmap-opacity", opacity, HEATMAP_OPACITY), "opacity", call
            ),
        }
        gdf = self._display_gdf(features, method="heatmap")
        self._require_points(gdf, "heatmap")
        if weight is not None:
            values = np.asarray(self._require_column(gdf, weight), dtype=float)
            finite = values[np.isfinite(values)]
            lo, hi = Scale.from_finite(finite).as_limits()

            paint["heatmap-weight"] = [
                "interpolate",
                ["linear"],
                ["get", weight],
                lo,
                0.0,
                hi,
                1.0,
            ]

        layer_id = self._uid("heatmap")
        self._index_layer(
            layer_id,
            None,
            kind="heatmap",
            # The caller's own reference is what a figure can be written down with; the warped frame is
            # handed to the first draw so nothing is warped twice (review H1).
            source=features,
            placed=gdf,
            symbology=Symbology(props={"paint": dict(paint), **ask.record}),
        )
        self._last_layer_id = layer_id
        return self

    def cluster(
        self,
        features: Any,
        *,
        radius: int = 50,
        max_zoom: int = 14,
        color: str = "#51bbd6",
        text_color: str = "#ffffff",
        color_by: str | None = None,
        aggregate: str = "sum",
        scheme: Any | None = None,
        k: int = 5,
        cmap: str = "viridis",
    ) -> Self:
        """Render a point ``FeatureCollection`` as MapLibre clustered circles + count labels (recipe W4).

        Builds a clustered GeoJSON source and three layers: cluster bubbles (sized by point count), the count
        label, and the unclustered points. All three are **one description** under one id — the bubbles'
        — so a layer switcher lists them once and :meth:`~digitalearth.web.core.base.WebMapBase.remove_layer`
        takes all three off together. The count and the loose points are drawn beside it, under that id
        suffixed ``-count`` and ``-unclustered``.

        **Styling by value and a key (WB-22).** With ``color_by=`` the bubbles are coloured by an aggregate
        of a feature property rather than one flat colour: MapLibre ``clusterProperties`` accumulate the
        property per cluster (``aggregate="sum"`` or ``"max"``) in the browser, and the bubble is painted by
        that aggregate with the same classified ``step``/``interpolate`` expression ``choropleth`` builds —
        reused through :meth:`~digitalearth.web.builders.vector.VectorMixin._color_expr`, not re-implemented here. A
        classified cluster is then **keyable** exactly as a choropleth is, so
        :meth:`~digitalearth.web.legends.legend.LegendMixin.legend` /
        :meth:`~digitalearth.web.core.base.WebMapBase.colorbar` draw its key from the colours it rendered. The
        aggregate is computed per cluster in the browser, while the class breaks are derived from the
        **single-feature** column's own spread, so the key shows the breaks the paint was compiled from. That
        is **exact only for** ``aggregate="max"`` — a cluster's max lies within the feature range, so a
        bubble's colour and its legend label agree. For ``aggregate="sum"`` the legend breaks describe
        **single-feature values, not cluster sums**: a cluster's sum can run past the top break, so a dense
        cluster clamps to the top colour while its legend label reads lower than the quantity the colour
        encodes. Without ``color_by`` the bubbles stay the flat ``color`` and the cluster carries no key,
        which is an honest refusal rather than an empty box.

        Args:
            features: A pyramids point ``FeatureCollection`` / GeoDataFrame.
                A path or URL to one is taken too, and is the only input this layer can be
                written down with — a pyramids object does not know where it came from. The reference
                is opened at the display choke point
                (:meth:`~digitalearth.web.core.base.WebMapBase._opened`) and the caller's own path is what
                the figure records.
            radius: Cluster radius in pixels (MapLibre ``clusterRadius``).
            max_zoom: Zoom at/after which points stop clustering (``clusterMaxZoom``).
            color: Fill colour for cluster bubbles and unclustered points. Still the loose points' colour
                when ``color_by`` recolours the bubbles, since a single point carries its own value rather
                than an aggregate.
            text_color: Colour of the cluster count label.
            color_by: A feature attribute to colour the bubbles by, aggregated per cluster. ``None`` keeps
                the flat ``color`` and files no key.
            aggregate: How to accumulate ``color_by`` across a cluster — ``"sum"`` or ``"max"`` (the
                :data:`CLUSTER_AGGREGATES` MapLibre has). Ignored without ``color_by``.
            scheme: The classification of the aggregate's colours, as
                :meth:`~digitalearth.web.builders.vector.VectorMixin.choropleth` takes it — a cleopatra scheme or an
                explicit edge sequence for a graduated ``step``, or ``None`` (the default) for a continuous
                ramp. Ignored without ``color_by``.
            k: Number of classes for a graduated ``scheme``. Ignored without ``color_by``.
            cmap: matplotlib colormap sampled for the class / ramp colours. Ignored without ``color_by``.

        Returns:
            The same map instance, so builder calls chain.

        Raises:
            TypeError: when ``features`` is not a point layer.
            KeyError: when ``color_by`` names no feature attribute, or when ``features`` is a URL with no
                resolver registered for its scheme.
            ValueError: when ``aggregate`` is not one of :data:`CLUSTER_AGGREGATES`, or propagated from the
                classifier (unknown scheme, constant column, …).
            FileNotFoundError: when ``features`` is a path that names nothing.
        """

        _require_layer_api()
        gdf = self._display_gdf(features, method="cluster")
        self._require_points(gdf, "cluster")
        from digitalearth.web.render.renderer import derived_ids

        props: dict = {
            "color": color,
            "text_color": text_color,
            "radius": int(radius),
            "max_zoom": int(max_zoom),
        }
        # The classification, when asked for, is built before the id is allocated, so a bad aggregate or an
        # unknown column raises with nothing reserved. `_color_expr` records `last_legend`/`last_breaks`, which
        # `_index_layer` then files under this layer — the same path a classified `choropleth` takes, so the
        # cluster's key is drawn by exactly the machinery the choropleth's is (reuse, not a second copy).
        encodings: dict = {}
        if color_by is not None:
            operator = CLUSTER_AGGREGATES.get(aggregate)
            if operator is None:
                raise ValueError(
                    f"WebMap.cluster(aggregate={aggregate!r}) must be one of "
                    f"{sorted(CLUSTER_AGGREGATES)}"
                )
            values = self._require_column(gdf, color_by)
            aggregated = f"{color_by}_{aggregate}"
            color_expr, color_encoding = self._color_expr(
                values, aggregated, scheme, k, cmap
            )
            # The accumulator MapLibre runs per cluster, and the colour expression that reads its result:
            # the drawer wires the first onto the source and paints the bubbles with the second.
            props["cluster_properties"] = {aggregated: [operator, ["get", color_by]]}
            props["cluster_color"] = color_expr
            encodings = {"color": color_encoding}

        # The counts and the loose points are drawn under ids derived from this one, so the allocation
        # reserves those too — a caller's `name=` can no longer take one of them (review M5).
        layer_id = self._uid("clusters", kind="clusters")
        # One description covers the bubbles, their counts and the loose points, so removing it removes
        # all three together — they are one thing to a viewer.
        registered = self._index_layer(
            layer_id,
            None,
            kind="clusters",
            # As `heatmap` above: the figure records what the caller named, the first draw takes the
            # frame already warped here (review H1).
            source=features,
            placed=gdf,
            symbology=Symbology(encodings=encodings, props=props),
        )
        if registered:
            # The loose points, which are the layer carrying the caller's own columns: the bubbles are
            # aggregates whose only properties are `cluster`, `cluster_id` and the point counts, so a popup
            # bound to them shows none of what was asked for (review H8). It is not the indexed id, so the
            # description is skipped — which is what the guard in `_record_tooltip` is for.
            self._last_layer_id = derived_ids("clusters", layer_id)[-1]
        return self

    def _add_deck_layer(self, layer: dict) -> Self:
        """Accumulate an **undescribed** deck.gl JSON ``layer`` for the page's one deck overlay.

        The last off-tree deck route: `tiles_3d` alone reaches here. `deck_scatter`, `deck_polygons` and the
        big-data route of `points`/`polygons` were off-tree too until #396 gave each its own `LayerSpec` and
        queue slot — they now register through
        :meth:`~digitalearth.web.core.base.WebMapBase._index_layer` and :func:`draw_deck_geojson`, exactly as
        `point_cloud`/`model` do, and so are in `layer_ids`, removable and toggleable. `tiles_3d` stays here
        because its tileset streams from a URL rather than a feature frame this tier can serve.

        All deck layers are applied together — deck.gl owns one overlay, and a second ``add_deck_layers``
        call replaces the first rather than adding to it — so the first undescribed deck builder queues the
        marker that says where this list joins the overlay, and later ones append to it. The described deck
        kinds (`point_cloud`, `model`, `deck_scatter`, `deck_polygons`) join the same overlay from their own
        queue slots, which is what lets `move_layer` reorder them.

        Args:
            layer: A deck.gl JSON layer dict (``{"@@type": ..., ...}``).

        Returns:
            The same map instance, so builder calls chain.

        Note:
            One marker for the whole undescribed list is also the limit of what `tiles_3d` can be told: the
            marker is a single queue slot, so it cannot say where each layer belongs, and these therefore
            name no ``beforeId`` and draw **above every style layer** whichever order the builders ran in
            (review R2-H5). A layer that has to sit under a style layer, or be reordered/removed/hidden by id,
            needs a description to be ordered by — which every deck builder but `tiles_3d` now has.
        """
        from digitalearth.web.core.base import _DeckOverlay

        if self._deck_layers is None:
            self._deck_layers = []
            self._queue(_DeckOverlay())
        self._deck_layers.append(layer)
        return self

    def deck_scatter(
        self,
        features: Any,
        *,
        fill_color: Sequence[int] = (51, 136, 255, 200),
        size: float = 5.0,
        name: str | None = None,
        visible: bool = True,
        _placed: Any = None,
    ) -> Self:
        """Render points as a GPU deck.gl ``GeoJsonLayer`` (recipe W3).

        A large table goes to the page as numbers, with only the columns a tooltip shows; a small one as GeoJSON, with
        all of them (see :mod:`~digitalearth.web.builders.columns`).

        Since #396 the layer owns a :class:`~digitalearth.base.spec.LayerSpec` and a queue slot, just as
        `point_cloud` and `gltf` do: it appears in :attr:`~digitalearth.web.core.base.WebMapBase.layer_ids`, and
        :meth:`~digitalearth.web.core.base.WebMapBase.remove_layer`,
        :meth:`~digitalearth.web.core.base.WebMapBase.set_visible` and
        :meth:`~digitalearth.web.core.base.WebMapBase.move_layer` address it by id. :func:`draw_deck_geojson`
        rebuilds the deck.gl layer from the recorded template, so a figure that names a path survives
        :meth:`~digitalearth.web.core.base.WebMapBase.figure_spec`'s ``to_dict``/``from_dict`` round trip.

        Args:
            features: A pyramids point ``FeatureCollection`` / GeoDataFrame.
                A path or URL to one is taken too, and is the only input this layer can be
                written down with — a pyramids object does not know where it came from. The reference
                is opened at the display choke point
                (:meth:`~digitalearth.web.core.base.WebMapBase._opened`) and the caller's own path is what
                the figure records.
            fill_color: RGBA fill colour (0-255 per channel).
            size: Point radius in pixels. The same ``size`` that means marker size on every tier, and
                the same number
                :meth:`~digitalearth.web.builders.vector.VectorMixin.points` hands down when it routes a large
                layer here.
            name: What the layer is addressed by — ``set_visible``, ``move_layer``, ``replace_layer`` and
                ``remove_layer`` all take it. ``None`` generates ``deck-scatter-1``, ``deck-scatter-2``, …
                as every other unnamed layer is numbered.
            visible: Whether the layer starts drawn. A hidden deck layer carries deck.gl's own
                ``visible: false`` and draws nothing. This is the *initial* state only: a deck.gl overlay is
                not a MapLibre style layer, so the live layer-switcher toggle (MapLibre ``setLayoutProperty``)
                does not reach it — the same limitation the other deck kinds (``point_cloud``/``gltf``) have.
                Hide or show it after the fact from Python (``set_visible``), not from the saved page's switcher.

        Returns:
            The same map instance, so builder calls chain.

        Raises:
            TypeError: when ``features`` is a raster rather than a vector layer.
            OffLimbError: when the map is ``strict`` and the placed geometry falls off the display
                (raised as the layer is drawn, through the shared off-limb policy).

        Examples:
            - Build the layer and read back the spec that will be handed to deck.gl (needs the
              ``web`` extra, so the block is skipped without it):
                ```python
                >>> import geopandas as gpd                          # doctest: +SKIP
                >>> from shapely.geometry import Point               # doctest: +SKIP
                >>> from digitalearth.web import WebMap              # doctest: +SKIP
                >>> gdf = gpd.GeoDataFrame(                          # doctest: +SKIP
                ...     geometry=[Point(0, 0), Point(1, 1)], crs=4326,
                ... )
                >>> m = WebMap().deck_scatter(gdf, size=7.0, name="obs")  # doctest: +SKIP
                >>> layer = m.layers[0]                              # doctest: +SKIP
                >>> layer["@@type"], layer["getPointRadius"]         # doctest: +SKIP
                ('GeoJsonLayer', 7.0)

                ```
            - The layer is addressable by the name it was given, like any other:
                ```python
                >>> m.layer_ids                                      # doctest: +SKIP
                ['obs']

                ```
        See Also:
            digitalearth.web.builders.vector.VectorMixin.points: the per-feature path, which routes
                here above ``big_data_threshold``.
            digitalearth.web.builders.bigdata.BigDataMixin.deck_polygons: the polygon counterpart.
        """
        _require_layer_api()
        # `_placed` is the internal handoff from `points()`: it has already opened and placed the frame, so it
        # passes it here to avoid a second open (review L1) while `features` stays the caller's own reference
        # (a path/URL) so the recorded source is portable (review H1). A direct caller leaves it unset.
        gdf = (
            _placed
            if _placed is not None
            else self._display_gdf(features, method="deck_scatter")
        )
        # The deck.gl layer, as a template without its id and data: `draw_deck_geojson` fills those from the
        # layer's id and the placed frame. Recorded as values on the symbology so the figure carries it.
        template = {
            DECK_TYPE_KEY: "GeoJsonLayer",
            "pointType": "circle",
            "filled": True,
            # deck.gl's own outline is black and a metre wide, which close by covers a point of a few pixels.
            "stroked": False,
            "getFillColor": list(fill_color),
            "getPointRadius": float(size),
            "pointRadiusUnits": "pixels",
            "pointRadiusMinPixels": float(size),
        }
        layer_id = self._layer_id("deck-scatter", name)
        self._index_layer(
            layer_id,
            name,
            kind="deck_scatter",
            visible=visible,
            # The caller's own reference is what a figure can be written down with; the placed frame is
            # handed to the first draw so nothing is warped twice (review H1).
            source=features,
            placed=gdf,
            symbology=Symbology(props={"deck": template}),
        )
        # A deck.gl overlay layer is not a MapLibre style layer, so MapLibre's click handler cannot reach it;
        # leaving it as `_last_layer_id` would make a default popup()/tooltip() bind to a layer that never
        # fires (review L2). Deck layers are not click targets, so they do not claim the default binding.
        return self

    def deck_polygons(
        self,
        features: Any,
        *,
        fill_color: Sequence[int] = (51, 136, 255, 180),
        line_color: Sequence[int] = (255, 255, 255, 255),
        name: str | None = None,
        visible: bool = True,
        _placed: Any = None,
    ) -> Self:
        """Render polygons as a GPU deck.gl ``GeoJsonLayer`` (recipe W3).

        A large table goes to the page as numbers, as it does for :meth:`deck_scatter`.

        Since #396 the layer owns a :class:`~digitalearth.base.spec.LayerSpec` and a queue slot, so it is in
        :attr:`~digitalearth.web.core.base.WebMapBase.layer_ids` and is removable, hideable and reorderable by id
        — the polygon counterpart of :meth:`deck_scatter`.

        Args:
            features: A pyramids polygon ``FeatureCollection`` / GeoDataFrame.
                A path or URL to one is taken too, and is the only input this layer can be
                written down with — a pyramids object does not know where it came from. The reference
                is opened at the display choke point
                (:meth:`~digitalearth.web.core.base.WebMapBase._opened`) and the caller's own path is what
                the figure records.
            fill_color: RGBA fill colour (0-255 per channel).
            line_color: RGBA outline colour (0-255 per channel).
            name: What the layer is addressed by — ``set_visible``, ``move_layer``, ``replace_layer`` and
                ``remove_layer`` all take it. ``None`` generates ``deck-polygons-1``, ``deck-polygons-2``, …
                as every other unnamed layer is numbered.
            visible: Whether the layer starts drawn (the initial state only). As for :meth:`deck_scatter`,
                the live layer-switcher toggle does not reach a deck.gl overlay; use ``set_visible`` from
                Python to change it afterwards.

        Returns:
            The same map instance, so builder calls chain.

        Raises:
            TypeError: when ``features`` is a raster rather than a vector layer.
            OffLimbError: when the map is ``strict`` and the placed geometry falls off the display
                (raised as the layer is drawn, through the shared off-limb policy).

        See Also:
            digitalearth.web.builders.vector.VectorMixin.polygons: the per-feature path, which routes
                here above ``big_data_threshold``.
            digitalearth.web.builders.bigdata.BigDataMixin.deck_scatter: the point counterpart.
        """
        _require_layer_api()
        # `_placed` is the internal handoff from `polygons()` (see deck_scatter): the placed frame, so the
        # frame is not opened twice, while `features` stays the caller's portable reference.
        gdf = (
            _placed
            if _placed is not None
            else self._display_gdf(features, method="deck_polygons")
        )
        template = {
            DECK_TYPE_KEY: "GeoJsonLayer",
            "filled": True,
            "stroked": True,
            "getFillColor": list(fill_color),
            "getLineColor": list(line_color),
            "lineWidthMinPixels": 1,
        }
        layer_id = self._layer_id("deck-polygons", name)
        self._index_layer(
            layer_id,
            name,
            kind="deck_polygons",
            visible=visible,
            source=features,
            placed=gdf,
            symbology=Symbology(props={"deck": template}),
        )
        # Not a MapLibre style layer, so it does not claim the default popup()/tooltip() binding (review L2).
        return self

    def arcs(
        self,
        features: Any,
        *,
        source_color: Sequence[int] = (0, 128, 200, 180),
        target_color: Sequence[int] = (200, 0, 80, 180),
        width: float = 2.0,
        great_circle: bool = False,
        name: str | None = None,
        visible: bool = True,
    ) -> Self:
        """Draw origin→destination arcs on the GPU as a deck.gl ``ArcLayer``.

        Each line feature becomes one arc rising between its endpoints — the first coordinate is the origin,
        the last the destination — so a set of routes, flows or connections (migration, trade, traffic) draws
        as arcs rather than flat lines. Like the other deck builders it owns a description and a queue slot, so
        it is addressable by id and round-trips through the figure; :func:`draw_deck_arc` rebuilds the layer.

        Args:
            features: A line ``FeatureCollection`` / GeoDataFrame (or a path/URL to one), each geometry an
                origin→destination ``LineString``.
            source_color: RGBA colour at the origin end (0-255 per channel).
            target_color: RGBA colour at the destination end.
            width: Arc stroke width in pixels.
            great_circle: Lay each arc on the ground along the shortest path over the globe, in place of raising it
                between its ends.
            name: The layer id; ``None`` numbers it ``arcs-1``, ``arcs-2``, …
            visible: Whether the layer starts drawn.

        Returns:
            This map (chainable).
        """
        _require_layer_api()
        gdf = self._display_gdf(features, method="arcs")
        template: dict[str, Any] = {
            DECK_TYPE_KEY: "ArcLayer",
            "getSourcePosition": "@@=source",
            "getTargetPosition": "@@=target",
            "getSourceColor": list(source_color),
            "getTargetColor": list(target_color),
            "getWidth": float(width),
            "widthUnits": "pixels",
        }
        if great_circle:
            # Without a height of its own the arc would still rise, which hides that it is a path on the ground.
            template.update({"greatCircle": True, "getHeight": 0})
        layer_id = self._layer_id("arcs", name)
        self._index_layer(
            layer_id,
            name,
            kind="deck_arc",
            visible=visible,
            source=features,
            placed=gdf,
            symbology=Symbology(props={"deck": template}),
        )
        return self

    def hexbin(
        self,
        features: Any,
        *,
        radius: float = 1000.0,
        aggregate: str = "count",
        weight: str | None = None,
        name: str | None = None,
        visible: bool = True,
    ) -> Self:
        """Bin points into hexagons on the GPU as a deck.gl `HexagonLayer`.

        The aggregation between point clustering (:meth:`cluster`, count bubbles) and a density raster
        (:meth:`heatmap`): points are binned into hexagons of a ground `radius`, each coloured by an aggregate
        — the bin count, or the sum/mean of a named `weight` column. Owns a description and a queue slot;
        :func:`draw_deck_aggregate` rebuilds the layer.

        Args:
            features: A point `FeatureCollection` / GeoDataFrame (or a path/URL to one).
            radius: Hexagon radius in metres.
            aggregate: How to combine a bin's weights — `"count"` / `"sum"` / `"mean"` / `"max"` /
                `"min"`, in any case.
            weight: The column whose values are aggregated; `None` aggregates the bin count.
            name: The layer id; `None` numbers it `hexbin-1`, `hexbin-2`, …
            visible: Whether the layer starts drawn.

        Returns:
            This map (chainable).

        Raises:
            ValueError: when `aggregate` is not one of those names.

        Examples:
            - Count the shops in each hexagon of 500 m. deck.gl counts by default, so the layer names no
              aggregation:
                ```python
                >>> import geopandas as gpd
                >>> from shapely.geometry import Point
                >>> from digitalearth.web import WebMap
                >>> shops = gpd.GeoDataFrame(
                ...     {"sales": [10.0, 30.0]}, geometry=[Point(4.90, 52.37), Point(4.91, 52.37)], crs=4326
                ... )
                >>> m = WebMap().hexbin(shops, radius=500)
                >>> m.layer_ids
                ['hexbin-1']
                >>> deck = m.get_layer("hexbin-1").symbology.props["deck"]
                >>> deck["radius"], deck.get("colorAggregation")
                (500.0, None)

                ```
            - Colour each hexagon by its mean sales. The name is read in any case, and reaches deck.gl in the
              capitals its enum has:
                ```python
                >>> import geopandas as gpd
                >>> from shapely.geometry import Point
                >>> from digitalearth.web import WebMap
                >>> shops = gpd.GeoDataFrame(
                ...     {"sales": [10.0, 30.0]}, geometry=[Point(4.90, 52.37), Point(4.91, 52.37)], crs=4326
                ... )
                >>> m = WebMap().hexbin(shops, aggregate="Mean", weight="sales", name="takings")
                >>> deck = m.get_layer("takings").symbology.props["deck"]
                >>> deck["colorAggregation"], deck["getColorWeight"]
                ('MEAN', '@@=sales')

                ```
            - A name deck.gl does not have is refused when the layer is built, not in the browser:
                ```python
                >>> import geopandas as gpd
                >>> from shapely.geometry import Point
                >>> from digitalearth.web import WebMap
                >>> shops = gpd.GeoDataFrame(
                ...     {"sales": [10.0, 30.0]}, geometry=[Point(4.90, 52.37), Point(4.91, 52.37)], crs=4326
                ... )
                >>> WebMap().hexbin(shops, aggregate="median")  # doctest: +ELLIPSIS
                Traceback (most recent call last):
                    ...
                ValueError: WebMap.hexbin() combines with one of ['count', 'sum', 'mean', 'max', 'min']; ...

                ```

        See Also:
            gridbin: the same aggregation over square cells.
            cluster: groups points into count bubbles instead of cells of a fixed size.
            heatmap: draws the density of the points as a smooth surface.
        """
        return self._binned(
            features,
            "hexbin",
            "deck_hexbin",
            {DECK_TYPE_KEY: "HexagonLayer", "radius": float(radius)},
            aggregate=aggregate,
            weight=weight,
            name=name,
            visible=visible,
        )

    def gridbin(
        self,
        features: Any,
        *,
        cell_size: float = 1000.0,
        aggregate: str = "count",
        weight: str | None = None,
        name: str | None = None,
        visible: bool = True,
    ) -> Self:
        """Bin points into squares on the GPU as a deck.gl `GridLayer`.

        :meth:`hexbin` with square cells, which line up with a raster or another gridded product.

        Args:
            features: A point `FeatureCollection` / GeoDataFrame (or a path/URL to one).
            cell_size: The side of a cell, in metres.
            aggregate: How to combine a cell's weights — `"count"` / `"sum"` / `"mean"` / `"max"` /
                `"min"`, in any case.
            weight: The column whose values are aggregated; `None` counts the points.
            name: The layer id; `None` numbers it `gridbin-1`, `gridbin-2`, …
            visible: Whether the layer starts drawn.

        Returns:
            This map (chainable).

        Raises:
            ValueError: when `aggregate` is not one of those names.

        Examples:
            - Mean rainfall per 5 km square:
                ```python
                >>> import geopandas as gpd
                >>> from shapely.geometry import Point
                >>> from digitalearth.web import WebMap
                >>> gauges = gpd.GeoDataFrame(
                ...     {"rain": [3.0, 5.0]}, geometry=[Point(4.90, 52.37), Point(4.91, 52.37)], crs=4326
                ... )
                >>> m = WebMap().gridbin(gauges, cell_size=5000, aggregate="mean", weight="rain")
                >>> m.layer_ids
                ['gridbin-1']

                ```
            - Count the gauges in each square. The aggregate is read in any case, and a count names no aggregation,
              because deck.gl counts by default:
                ```python
                >>> import geopandas as gpd
                >>> from shapely.geometry import Point
                >>> from digitalearth.web import WebMap
                >>> gauges = gpd.GeoDataFrame(
                ...     {"rain": [3.0, 5.0]}, geometry=[Point(4.90, 52.37), Point(4.91, 52.37)], crs=4326
                ... )
                >>> m = WebMap().gridbin(gauges, cell_size=5000, aggregate="COUNT", name="gauges")
                >>> deck = m.get_layer("gauges").symbology.props["deck"]
                >>> deck["cellSize"], deck.get("colorAggregation")
                (5000.0, None)

                ```
            - A name deck.gl does not have is refused when the layer is built, not in the browser:
                ```python
                >>> import geopandas as gpd
                >>> from shapely.geometry import Point
                >>> from digitalearth.web import WebMap
                >>> gauges = gpd.GeoDataFrame(
                ...     {"rain": [3.0, 5.0]}, geometry=[Point(4.90, 52.37), Point(4.91, 52.37)], crs=4326
                ... )
                >>> WebMap().gridbin(gauges, aggregate="median")  # doctest: +ELLIPSIS
                Traceback (most recent call last):
                    ...
                ValueError: WebMap.gridbin() combines with one of ['count', 'sum', 'mean', 'max', 'min']; ...

                ```

        See Also:
            hexbin: the same aggregation over hexagons.
        """
        return self._binned(
            features,
            "gridbin",
            "deck_grid",
            # Binned on the CPU, as hexagons are, because only then does a hovered cell report the points it holds.
            {
                DECK_TYPE_KEY: "GridLayer",
                "cellSize": float(cell_size),
                "gpuAggregation": False,
            },
            aggregate=aggregate,
            weight=weight,
            name=name,
            visible=visible,
        )

    def density_contours(
        self,
        features: Any,
        *,
        cell_size: float = 1000.0,
        levels: int | Sequence[float] = 5,
        filled: bool = False,
        aggregate: str = "count",
        weight: str | None = None,
        cmap: str = "viridis",
        width: float = 2.0,
        opacity: float = 1.0,
        name: str | None = None,
        visible: bool = True,
    ) -> Self:
        """Draw lines around the places where points lie close together, on the GPU.

        The page counts the points in squares, as :meth:`gridbin` does, and draws a line where the count passes a level,
        or fills the bands between the levels. Each line has the colour of its level, which
        :meth:`~digitalearth.web.legends.legend.LegendMixin.legend` explains.

        Points around the date line are one cloud. A viewer who zooms in until the date line is off the screen sees it
        on the side where most of the cloud lies, and nothing on the other.

        Args:
            features: A point `FeatureCollection` / GeoDataFrame (or a path/URL to one).
            cell_size: The side of a square, in metres. Smaller squares follow the points more closely, and need more
                points to give a smooth line. The page holds every square between the points, also the empty ones, so
                points far apart need larger squares: about 6 km for points all over the world.
            levels: The counts to draw a line at, from low to high, or how many levels to spread evenly between the
                emptiest and the fullest square. Those of a count are whole numbers, so few points may give fewer.
            filled: Whether to fill the bands between the levels, and above the last, instead of drawing lines.
            aggregate: How to combine a square's weights — `"count"` / `"sum"` / `"mean"` / `"max"` / `"min"`.
            weight: The column whose values are combined, which needs an `aggregate` other than `"count"`.
            cmap: The matplotlib colormap the levels take their colours from.
            width: The width of the lines, in pixels.
            opacity: Opacity in `[0, 1]`.
            name: The layer id; `None` numbers it `density-contours-1`, `density-contours-2`, …
            visible: Whether the layer starts drawn.

        Returns:
            This map (chainable).

        Raises:
            ValueError: when `aggregate` is not one of the five, has no `weight` to combine, or is `"count"` while a
                `weight` is given; when `levels` do not go up, or are fewer than one; and when `cell_size` is so small
                that a browser cannot hold the squares.
            KeyError: when `weight` names no column.

        Examples:
            - Two lines around the centre of a cloud of points, and their key:
                ```python
                >>> import geopandas as gpd
                >>> import numpy as np
                >>> from digitalearth.web import WebMap
                >>> lon, lat = np.random.default_rng(0).normal([4.9, 52.37], 0.02, (500, 2)).T
                >>> cloud = gpd.GeoDataFrame(geometry=gpd.points_from_xy(lon, lat), crs=4326)
                >>> m = WebMap().density_contours(cloud, cell_size=500, levels=[5, 10]).legend()
                >>> [contour["threshold"] for contour in m.layers[0]["contours"]]
                [5.0, 10.0]

                ```
            - Bands of the people who live in squares of 2 km, instead of the number of places:
                ```python
                >>> import geopandas as gpd
                >>> from digitalearth.web import WebMap
                >>> places = gpd.GeoDataFrame(
                ...     {"people": [900.0, 400.0, 2500.0]},
                ...     geometry=gpd.points_from_xy([4.900, 4.901, 5.120], [52.370, 52.370, 52.090]),
                ...     crs=4326,
                ... )
                >>> m = WebMap().density_contours(
                ...     places, cell_size=2000, levels=[1000, 2000], filled=True, aggregate="sum", weight="people"
                ... )
                >>> m.layers[0]["contours"][0]["threshold"], m.last_legend["column"]
                ([1000.0, 2000.0], 'sum of people')

                ```
            - A weight does not say by itself how it is combined:
                ```python
                >>> import geopandas as gpd
                >>> from digitalearth.web import WebMap
                >>> places = gpd.GeoDataFrame(
                ...     {"people": [900.0]}, geometry=gpd.points_from_xy([4.9], [52.37]), crs=4326
                ... )
                >>> WebMap().density_contours(places, weight="people")  # doctest: +ELLIPSIS
                Traceback (most recent call last):
                    ...
                ValueError: WebMap.density_contours() counts the points unless it is told how to combine 'people'; ...

                ```

        See Also:
            digitalearth.web.builders.bigdata.BigDataMixin.gridbin: draws the squares themselves.
            digitalearth.web.builders.bigdata.BigDataMixin.heatmap: shades the density, without levels.
        """
        call = "WebMap.density_contours()"
        _require_layer_api()
        combined = _combination(aggregate, weight, call)
        gdf = self._display_gdf(features, method="density_contours")
        self._require_points(gdf, "density_contours")
        weights = None if weight is None else self._require_column(gdf, weight)
        _refuse_too_many_squares(gdf.geometry, cell_size, call)
        if isinstance(levels, (int, np.integer)):
            held = _cell_values(gdf.geometry, weights, cell_size, combined)
            steps = _spread_levels(held, int(levels), call)
            if combined == "count":
                steps = sorted({float(max(1, round(step))) for step in steps})
        else:
            steps = _asked_levels(levels, call)
        measured = combined if weight is None else f"{combined} of {weight}"
        colours = as_colormap(cmap)(
            (np.array(steps) - steps[0]) / ((steps[-1] - steps[0]) or 1), bytes=True
        ).tolist()
        if len(steps) == 1:
            # A ramp has two ends, and one level has no second number to put there.
            scale = Scale.categorical(
                steps, ["#{:02x}{:02x}{:02x}".format(*colours[0])]
            )
            self.last_legend = self._legend_dict(
                LegendSpec.from_scale(scale, title=measured), measured
            )
        else:
            scale = Scale.from_finite(np.array(steps))
            self.last_legend = self._band_key(measured, scale, cmap, None)
        self.last_breaks = list(steps)
        # The band above the last level has no end; JSON has no word for that.
        ends = [*steps[1:], sys.float_info.max]
        contours = [
            {"threshold": [low, high] if filled else low, "color": colour}
            | ({} if filled else {"strokeWidth": float(width)})
            for low, high, colour in zip(steps, ends, colours)
        ]
        template: dict[str, Any] = {
            DECK_TYPE_KEY: "ContourLayer",
            "getPosition": "@@=position",
            "cellSize": float(cell_size),
            "gpuAggregation": False,
            "contours": contours,
            "opacity": as_finite(opacity, "opacity", call),
        }
        if weight is not None:
            template["getWeight"] = f"@@={weight}"
        if combined != "count":
            template["aggregation"] = combined.upper()
        self._index_layer(
            self._layer_id("density-contours", name),
            name,
            kind="deck_contours",
            visible=visible,
            source=features,
            placed=gdf,
            symbology=Symbology(
                encodings={"color": Encoding.by_field("color", measured, scale=scale)},
                props={"deck": template, "weight": weight, "measured": measured},
            ),
        )
        return self

    def _binned(
        self,
        features: Any,
        method: str,
        kind: str,
        cell: dict[str, Any],
        *,
        aggregate: str,
        weight: str | None,
        name: str | None,
        visible: bool,
    ) -> Self:
        """Record a layer that bins points in the browser, whatever the shape of its cells.

        Args:
            features: The points.
            method: The public method, which is also the layer id's prefix.
            kind: The registered kind.
            cell: The deck.gl class and the size of its cells.
            aggregate: How to combine a cell's weights.
            weight: The column aggregated, or `None` to count.
            name: The caller's name for the layer.
            visible: Whether it starts drawn.

        Returns:
            This map (chainable).

        Raises:
            ValueError: when `aggregate` is not one of :data:`CELL_AGGREGATES`, in any case. The name is written
                into the deck.gl layer, and one deck.gl does not have fails in the browser, not here.

        Examples:
            - The largest sale in each hexagon, asked for in capitals. The name is lowered once, and the lowered
              name is what is checked and what decides the layer's `colorAggregation`:
                ```python
                >>> import geopandas as gpd
                >>> from shapely.geometry import Point
                >>> from digitalearth.web import WebMap
                >>> shops = gpd.GeoDataFrame(
                ...     {"sales": [10.0, 30.0]}, geometry=[Point(4.90, 52.37), Point(4.91, 52.37)], crs=4326
                ... )
                >>> cell = {"@@type": "HexagonLayer", "radius": 500.0}
                >>> m = WebMap()._binned(
                ...     shops, "hexbin", "deck_hexbin", cell, aggregate="MAX", weight="sales", name=None, visible=True
                ... )
                >>> m.layer_ids
                ['hexbin-1']
                >>> m.get_layer("hexbin-1").symbology.props["deck"]["colorAggregation"]
                'MAX'

                ```
            - The refusal names the public method the layer was asked of, and leaves the map as it was:
                ```python
                >>> import geopandas as gpd
                >>> from shapely.geometry import Point
                >>> from digitalearth.web import WebMap
                >>> shops = gpd.GeoDataFrame(
                ...     {"sales": [10.0, 30.0]}, geometry=[Point(4.90, 52.37), Point(4.91, 52.37)], crs=4326
                ... )
                >>> m = WebMap()
                >>> m._binned(
                ...     shops, "gridbin", "deck_grid", {"@@type": "GridLayer"}, aggregate=None, weight=None,
                ...     name=None, visible=True,
                ... )  # doctest: +ELLIPSIS
                Traceback (most recent call last):
                    ...
                ValueError: WebMap.gridbin() combines with one of [...]; got aggregate=None
                >>> m.layer_ids
                []

                ```

        See Also:
            hexbin: the public builder for hexagonal cells.
            gridbin: the public builder for square cells.
        """
        _require_layer_api()
        if not isinstance(aggregate, str) or aggregate.lower() not in CELL_AGGREGATES:
            raise ValueError(
                f"WebMap.{method}() combines with one of {list(CELL_AGGREGATES)}; got aggregate={aggregate!r}"
            )
        known = aggregate.lower()
        gdf = self._display_gdf(features, method=method)
        self._require_points(gdf, method)
        template: dict[str, Any] = {
            **cell,
            "getPosition": "@@=position",
            "extruded": False,
            "pickable": True,
        }
        # deck.gl's colorAggregation enum is SUM / MEAN / MIN / MAX; a plain count is its default (unit weights
        # summed), so "count" sets no aggregation rather than an invalid "COUNT".
        if known != "count":
            template["colorAggregation"] = known.upper()
        if weight is not None:
            template["getColorWeight"] = f"@@={weight}"
        self._index_layer(
            self._layer_id(method, name),
            name,
            kind=kind,
            visible=visible,
            source=features,
            placed=gdf,
            symbology=Symbology(props={"deck": template, "weight": weight}),
        )
        return self

    def trips(
        self,
        features: Any,
        *,
        timestamps: str = "timestamps",
        trail_length: float = 180.0,
        width: float = 2.0,
        color: Sequence[int] = (253, 128, 93),
        loop: bool = True,
        duration: float | None = None,
        fps: float | None = None,
        name: str | None = None,
        visible: bool = True,
    ) -> Self:
        """Draw time-stamped trajectories on the GPU as an animated deck.gl ``TripsLayer``.

        Each line feature becomes one trajectory whose head sweeps along its vertices over time, leaving a
        fading trail of length `trail_length` — the standard view for movement (vehicles, vessels, migration,
        storm tracks). Every vertex needs a timestamp: the `timestamps` column holds, per row, a sequence of
        times (one per vertex, in the same order as the line's coordinates). The animation — a `currentTime`
        clock that loops over the trajectories' time span — plays in a saved page (the export runtime drives it)
        and in the live widget (a Python frame driver pushes it); the layer renders statically at the start of
        the span until the clock runs. Like the other deck builders it owns a description and a queue slot, so
        it is addressable by id and round-trips through the figure; :func:`draw_deck_trips` rebuilds the layer.

        Args:
            features: A line ``FeatureCollection`` / GeoDataFrame (or a path/URL to one), each geometry a
                trajectory ``LineString``, plus the `timestamps` column.
            timestamps: The column holding each trajectory's per-vertex time sequence (one value per vertex).
            trail_length: How long (in the timestamps' own units) the fading trail behind the head lasts.
            width: Trail stroke width in pixels.
            color: RGB trail colour (0-255 per channel).
            loop: Whether the `currentTime` clock restarts at the span's start after reaching its end.
            duration: The animation loop length in the timestamps' units; ``None`` uses the trajectories' own
                time span (its latest timestamp).
            fps: Frames per second for the **live** widget's Python-driven playback; ``None`` names no rate, so
                `play()` uses the highest one another trips layer names, or 12. A rate given to `play()` itself
                wins, and the saved page animates per browser frame and ignores this.
            name: The layer id; ``None`` numbers it ``trips-1``, ``trips-2``, …
            visible: Whether the layer starts drawn.

        Returns:
            This map (chainable).

        Raises:
            ValueError: when the `timestamps` column is not present in `features`.
        """
        _require_layer_api()
        gdf = self._display_gdf(features, method="trips")
        if timestamps not in gdf.columns:
            raise ValueError(
                f"trips() needs a {timestamps!r} column holding each trajectory's per-vertex timestamps; "
                f"the data has columns {sorted(map(str, gdf.columns))}"
            )
        template = {
            DECK_TYPE_KEY: "TripsLayer",
            "getPath": "@@=path",
            "getTimestamps": "@@=timestamps",
            "getColor": list(color),
            "getWidth": float(width),
            "widthUnits": "pixels",
            "trailLength": float(trail_length),
            "currentTime": 0.0,
        }
        animation = {
            "loop": bool(loop),
            "duration": None if duration is None else float(duration),
            "fps": None if fps is None else float(fps),
        }
        layer_id = self._layer_id("trips", name)
        self._index_layer(
            layer_id,
            name,
            kind="deck_trips",
            visible=visible,
            source=features,
            placed=gdf,
            symbology=Symbology(
                props={
                    "deck": template,
                    "timestamps": timestamps,
                    "animation": animation,
                }
            ),
        )
        return self

    def _threshold(
        self, big_data_threshold: int | None = None, *, caller: str = "WebMap"
    ) -> int:
        """Resolve the feature count that routes a layer to the GPU: the call's, else the map's.

        The two ways of setting it are deliberately the same name: assigning
        :attr:`~digitalearth.web.core.base.WebMapBase.big_data_threshold` on the map moves the cutoff for
        every layer that follows, while passing ``big_data_threshold=`` to one builder moves it for that
        call alone and leaves the map's setting untouched.

        A per-call cutoff is checked by :func:`~digitalearth.base.bigdata.validate_big_data_threshold`, the
        shared guard the interactive tier applies too — so a negative cutoff is refused identically on both
        rather than raising here and routing every layer, empty ones included, there.

        Args:
            big_data_threshold: The per-call override, or ``None`` to use the map's attribute.
            caller: The builder the keyword was written on, named in the error so the message points at the
                call rather than at this helper.

        Returns:
            The feature count above which a builder auto-routes to a deck.gl layer.

        Raises:
            ValueError: when the override is negative — a cutoff below zero routes everything, including
                an empty layer, which is never what the caller meant.
        """
        if big_data_threshold is None:
            return int(self.big_data_threshold)
        return validate_big_data_threshold(big_data_threshold, caller=caller)

    def _route_big(self, gdf: Any, kind: str, *, threshold: int | None = None) -> bool:
        """Whether ``gdf`` exceeds the big-data threshold — and log the routing decision when it does.

        Args:
            gdf: The display-CRS GeoDataFrame about to be drawn.
            kind: The builder name (for the log message).
            threshold: The caller's per-call ``big_data_threshold``; ``None`` uses the map's attribute.

        Returns:
            ``True`` when the feature count exceeds the resolved ``big_data_threshold`` (the caller should
            route to a GPU layer); ``False`` otherwise. The decision is logged when it fires (the M2
            "never silent" rule).
        """
        limit = self._threshold(threshold, caller=f"WebMap.{kind}()")
        n = len(gdf)
        if n > limit:
            logger.info(
                f"{kind}: {n} features exceed big_data_threshold={limit}; "
                "routing to a GPU deck.gl layer (pass big=False to keep per-feature rendering)"
            )
            return True
        return False
