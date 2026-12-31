"""ThreeDMixin — web-tier 3-D builders (DW.4, recipe W5).

The GeoLibre 3-D surface without VTK, all on the GPU:

* ``extrusion`` — a MapLibre ``fill-extrusion`` layer (3-D choropleth: height and colour from a column);
* ``point_cloud`` / ``tiles_3d`` / ``gltf`` — deck.gl ``PointCloudLayer`` / ``Tile3DLayer`` / ``ScenegraphLayer``
  driven through the maplibre widget's ``add_deck_layers`` (deck.gl JSON);
* ``terrain_tiles`` — draped 3-D terrain from a ``raster-dem`` tile source: **a pyramids DEM, which is encoded
  here** (``Dataset.io.to_terrain_rgb``), a tile-URL template for a pyramid already served,
  or nothing at all for the public AWS *terrarium* tiles (DE-28);
* ``projection`` — switch the map to the spherical (globe) projection, and back to Web Mercator.

extrusion reuses the base ``_color_expr`` for graduated/continuous colouring; deck builders reuse the
``_add_deck_layer`` accumulator. maplibre/numpy are imported lazily.

MapLibre terrain reads its heights from *tiles*, which is why this tier's terrain writes a pyramid rather than
embedding a DEM the way :mod:`digitalearth.web.builders.raster` can embed a band. The tile writing is pyramids'
(``to_terrain_rgb`` packs heights into R/G/B and warps to Web Mercator); what is here is the choice of where it
goes and the promise that the page decodes with the scheme it was written with.
"""

import math
from collections.abc import Mapping, Sequence
from datetime import datetime
from os import PathLike, fspath
from typing import TYPE_CHECKING, Any, Self

from digitalearth.base.ask import UNSET, Ask, Maybe
from digitalearth.base.engines import supports
from digitalearth.base.spec import Encoding, LayerSpec, Symbology
from digitalearth.base.triangulation import triangulate_surface
from digitalearth.web.builders.bigdata import DECK_TYPE_KEY

# The tier writes two kinds of tile pyramid — a coloured raster and a terrain-RGB DEM — and they agree on where
# the tiles go, how the zoom range is resolved and how the page addresses them. Shared rather than re-derived,
# so a terrain pyramid cannot end up addressed one way and a raster pyramid another.
from digitalearth.web.builders.raster import (  # noqa: E402 - see the comment above
    _TILE_SIZE,
    _destination,
    _lonlat_bounds,
    _tile_reference,
    _zoom_range,
)
from digitalearth.web.core.base import _require_layer_api, as_finite, placed_features

#: Default DEM for ``terrain_tiles`` — AWS Terrain Tiles (open data), terrarium-encoded terrain-RGB. It is the
#: fallback for a map that names no DEM of its own; a pyramids ``Dataset`` passed as ``dem`` is encoded to a
#: pyramid beside the page instead, so a caller with their own elevation data serves nothing.
#: What an unstyled extrusion is drawn at. The values left the signatures with #334; these are where they
#: live now, cited by name from the docstrings that used to show them.
EXTRUSION_COLOR = "#3388ff"
EXTRUSION_OPACITY = 0.9

_DEFAULT_TERRAIN_TILES = (
    "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
)

#: What marks a string as a tile-URL template rather than a path to a DEM — MapLibre's own zoom placeholder.
_TILE_TEMPLATE_MARK = "{z}"

#: The projections the page draws. It takes any other name too, draws Mercator, and says so only in its console.
_PROJECTIONS = ("globe", "mercator", "vertical-perspective")

#: How long (milliseconds) a `tour()` keyframe eases for when the caller names no `duration` — MapLibre's own
#: `easeTo`/`flyTo` default, so an unspecified leg moves at the library's native pace.
_DEFAULT_TOUR_DURATION_MS = 2000.0


def _normalise_tour_keyframe(index: int, keyframe: Any) -> dict[str, Any]:
    """Validate and normalise one `tour()` keyframe (see :meth:`ThreeDMixin._normalise_tour`).

    Args:
        index: The keyframe's position, named in any error so a mis-built tour points at the offending leg.
        keyframe: The caller's keyframe — a mapping of camera fields plus an optional ``duration`` (ms).

    Returns:
        The normalised keyframe: camera fields as floats (``center`` as a two-float list) and a ``duration``
        float defaulting to :data:`_DEFAULT_TOUR_DURATION_MS`.

    Raises:
        ValueError: when the keyframe is not a mapping, its ``center`` is not a ``[lon, lat]`` pair, or it sets
            no camera field.
    """
    if not isinstance(keyframe, Mapping):
        raise ValueError(
            f"tour() keyframe {index} must be a mapping of camera fields; got {type(keyframe).__name__}"
        )
    frame: dict[str, Any] = {}
    center = keyframe.get("center")
    if center is not None:
        pair = list(center)
        if len(pair) != 2:
            raise ValueError(
                f"tour() keyframe {index} center must be a [lon, lat] pair; got {center!r}"
            )
        frame["center"] = [float(pair[0]), float(pair[1])]
    for key in ("zoom", "pitch", "bearing"):
        if keyframe.get(key) is not None:
            frame[key] = float(keyframe[key])
    if "pitch" in frame:
        from digitalearth.web.core.base import checked_pitch

        checked_pitch(frame["pitch"], f"tour() keyframe {index}")
    if not frame:
        raise ValueError(
            f"tour() keyframe {index} sets no camera field — give at least one of "
            "center / zoom / pitch / bearing"
        )
    frame["duration"] = float(keyframe.get("duration", _DEFAULT_TOUR_DURATION_MS))
    return frame


#: deck.gl RGBA (0-255) a building surface takes when the caller names no colour and the model carries no
#: `surface_type` — a warm neutral, the web counterpart of the 3-D tier's untextured fill.
BUILDINGS_COLOR = (200, 180, 150, 255)

#: Fallback RGBA for a surface whose category is null/unknown — the shared "missing" grey, as opaque bytes.
BUILDINGS_MISSING_COLOR = (190, 190, 190, 255)

#: Metres per degree of latitude (WGS84 mean); longitude scales by cos(latitude). Used only to place a
#: building mesh in deck.gl's ``METER_OFFSETS`` frame anchored at the model's centroid — a local
#: equirectangular placement, not a reprojection. The reprojection of the vertices to lon/lat is pyramids'.
_METERS_PER_DEGREE = 111_320.0

#: deck.gl's `COORDINATE_SYSTEM.METER_OFFSETS`, by its value: not every reader of a written layer knows it by name.
_METER_OFFSETS = 2


if TYPE_CHECKING:  # pragma: no cover - resolved by the type checker, never at runtime
    from digitalearth.web.core.base import WebMapBase as _MixinBase
else:  # at runtime the mixin stays a plain class, so the composed MRO is unchanged
    _MixinBase = object


def draw_extruded_polygons(web_map: Any, data: Any, layer: LayerSpec) -> Any:
    """Build the MapLibre extruded-fill layer for a polygon collection.

    Args:
        web_map: The map being drawn, whose display CRS the polygons are placed in.
        data: The layer's source — the polygon frame the builder already placed, or whatever the figure's
            reference opened to when the layer is drawn back from a description.
        layer: The layer's description.

    Returns:
        A :class:`~digitalearth.web.render.renderer.DrawnLayer`.

    Raises:
        ValueError: when the description records no `paint` for the extrusion, naming the layer, its kind
            and what is missing.
        TypeError: when the figure's source is not a vector layer, and OffLimbError when the warp
            places none of its geometry and the map is `strict` — both from :func:`placed_features`,
            which places the data when the drawer is handed nothing already placed.
    """
    from digitalearth.web.render.renderer import DrawnLayer, required_props

    layer_cls, layer_types = _require_layer_api()
    source_id = f"{layer.id}-src"
    return DrawnLayer(
        source_id=source_id,
        source_spec=placed_features(web_map, data, layer),
        layer=layer_cls(
            id=layer.id,
            type=layer_types.FILL_EXTRUSION,
            source=source_id,
            paint=dict(required_props(layer, "paint")["paint"]),
        ),
    )


def draw_terrain(_web_map: Any, _data: Any, layer: LayerSpec) -> Any:
    """Build the MapLibre DEM source that drapes the map over terrain.

    Terrain draws from no source in the figure. MapLibre reads heights from a **tile pyramid** and nothing
    else, so :meth:`ThreeDMixin.terrain_tiles` encodes a DEM to tiles when it is given one and records the
    tile-URL template it then reads — a plain string, which is why `_data` is unused and why a terrain layer
    survives being written down and read back.

    Args:
        _web_map: Unused — every drawer takes the map, and this one draws without it.
        _data: Unused — terrain has no source in the figure to open (see
            :data:`~digitalearth.web.render.renderer.DESCRIPTION_ONLY_KINDS`).
        layer: The layer's description.

    Returns:
        A :class:`~digitalearth.web.render.renderer.DrawnLayer` on the terrain route: its source is the
        ``raster-dem`` source, and its "layer" is the ``set_terrain`` call's own arguments, which is what
        MapLibre takes in place of a style layer. Its visibility is read there, so hiding a terrain layer
        leaves the map flat instead of half-draped.

    Raises:
        ValueError: when the description carries neither the tiles the heights are read from, the scheme
            they are encoded with, nor the exaggeration they are drawn at — naming the layer, its kind and
            what is missing.
    """
    from maplibre.sources import RasterDEMSource

    from digitalearth.web.render.renderer import (
        TERRAIN_ROUTE,
        DrawnLayer,
        required_props,
    )

    _require_layer_api()
    props = required_props(layer, "tiles", "encoding", "exaggeration")
    source_id = f"{layer.id}-src"
    return DrawnLayer(
        source_id=source_id,
        source_spec=RasterDEMSource(
            tiles=[props["tiles"]],
            encoding=props["encoding"],
            tile_size=_TILE_SIZE,
        ),
        layer={
            "id": layer.id,
            "source": source_id,
            "exaggeration": float(props["exaggeration"]),
        },
        route=TERRAIN_ROUTE,
    )


def draw_point_cloud(web_map: Any, data: Any, layer: LayerSpec) -> Any:
    """Build the deck.gl `PointCloudLayer` for a described point cloud.

    Args:
        web_map: The map being drawn, whose display CRS a GeoDataFrame source is placed in.
        data: The layer's source — the frame or coordinate array the builder already placed, or whatever
            the figure's reference opened to when the layer is drawn back from a description.
        layer: The layer's description.

    Returns:
        A :class:`~digitalearth.web.render.renderer.DrawnLayer` on the deck route, carrying the deck.gl JSON layer
        the page composes into its one overlay.

    Raises:
        ValueError: when the description records none of the values the cloud is built from — its colour,
            its point size or the column its heights come from — naming the layer, its kind and what is
            missing.
    """
    import numpy as np

    from digitalearth.web.builders import columns
    from digitalearth.web.builders.columns import packed_array
    from digitalearth.web.builders.deckrows import deck_drawn, row_colors, whole_turns
    from digitalearth.web.builders.inview import cloud_rows
    from digitalearth.web.render.renderer import required_props

    _require_layer_api()
    props = required_props(layer, "color", "size", "z_column")
    template: dict[str, Any] = {
        DECK_TYPE_KEY: "PointCloudLayer",
        "getPosition": "@@=position",
        "getColor": list(props["color"]),
        "pointSize": float(props["size"]),
        # A point has no surface: light would only darken the colour it was given.
        "material": False,
    }
    if layer.symbology.props.get("file") is not None:
        web_map._events.subscribe("view", web_map._show_detail)
        file = web_map._cloud_in_view(props["file"])
        return deck_drawn(layer, template, cloud_rows(file, props, None))
    placed = (
        placed_features(web_map, data, layer) if hasattr(data, "geometry") else data
    )
    fill, column = props.get("fill"), props.get("value_column")
    colours = None if fill is None else row_colors(fill, placed[column])
    positions = ThreeDMixin._point_positions(placed, props["z_column"])
    lngs = positions[:, 0]
    positions = np.column_stack([lngs - whole_turns(lngs), positions[:, 1:]])
    rows: Any
    if len(positions) >= columns.PACKED_FROM:
        rows = {"columns": {"position": packed_array(positions)}}
        if colours is not None:
            painted = np.array(colours).astype(np.uint8)
            rows["columns"]["color"] = packed_array(painted)
    else:
        rows = [{"position": place} for place in positions.tolist()]
        if colours is not None:
            template["getColor"] = "@@=color"
            rows = [{**row, "color": colour} for row, colour in zip(rows, colours)]
    return deck_drawn(layer, template, rows, placed)


def draw_model(_web_map: Any, _data: Any, layer: LayerSpec) -> Any:
    """Build the deck.gl ``ScenegraphLayer`` for a described glTF/GLB model.

    A model draws from no source in the figure: the page reads it from the address its description carries, or
    holds it when that is a file, and the one position it stands at is what the caller passed — which is why
    `_data` is unused and why a model layer survives being written down and read back.

    Args:
        _web_map: Unused — every drawer takes the map, and this one draws without it.
        _data: Unused — a model has no source in the figure to open.
        layer: The layer's description.

    Returns:
        A :class:`~digitalearth.web.render.renderer.DrawnLayer` on the deck route, carrying the deck.gl JSON layer
        the page composes into its one overlay.

    Raises:
        ValueError: when the description records none of the values the model is placed from — its URL, its
            position or its size scale — naming the layer, its kind and what is missing. Also as
            :func:`~digitalearth.web.builders.modelfile.model_address` does.
    """
    from digitalearth.web.builders.deckrows import whole_turns
    from digitalearth.web.builders.modelfile import model_address
    from digitalearth.web.render.renderer import DECK_ROUTE, DrawnLayer, required_props

    _require_layer_api()
    props = required_props(layer, "url", "lng", "lat", "size")
    lng = float(props["lng"])
    return DrawnLayer(
        source_id=None,
        source_spec=None,
        layer={
            DECK_TYPE_KEY: "ScenegraphLayer",
            "id": layer.id,
            "data": [
                {"position": [lng - float(whole_turns(lng)), float(props["lat"])]}
            ],
            "scenegraph": model_address(props["url"]),
            "getPosition": "@@=position",
            "sizeScale": float(props["size"]),
            "_lighting": "pbr",
        },
        route=DECK_ROUTE,
    )


def _ring_xyz(ring: Any) -> list:
    """Return a shapely ring's vertices as ``(x, y, z)`` floats, closing dup dropped, 2-D read as ``z=0``."""
    coords = list(ring.coords)[:-1]
    return [
        (float(c[0]), float(c[1]), float(c[2]) if len(c) > 2 else 0.0) for c in coords
    ]


def _surface_polygons(geom: Any) -> list:
    """Return each polygon part as ``(exterior, interiors)`` of ``(x, y, z)`` vertices — holes kept (CMF-1).

    It keeps the interior rings so an LoD3 façade's window/door openings can be carved by the shared
    triangulator (:func:`digitalearth.base.triangulation.triangulate_surface`) instead of filled solid.

    Args:
        geom: A shapely ``Polygon`` / ``MultiPolygon`` (``Z`` or 2-D), read via its public attributes.

    Returns:
        One ``(exterior, [hole, …])`` tuple per polygon part, each ring a ``[(x, y, z), …]`` list.
    """
    parts = getattr(geom, "geoms", None)
    if parts is not None:
        surfaces: list = []
        for part in parts:
            surfaces.extend(_surface_polygons(part))
        return surfaces
    exterior = getattr(geom, "exterior", None)
    if exterior is None:
        return []
    return [(_ring_xyz(exterior), [_ring_xyz(ring) for ring in geom.interiors])]


def _rgba_bytes(spec: Any) -> tuple:
    """Return a ``(r, g, b, a)`` 0-255 tuple for a colour given as a deck RGBA list or a name/hex.

    Args:
        spec: A sequence of 3-4 numeric channels (used as-is, alpha defaulting to 255), or a matplotlib
            colour name / ``#rrggbb`` hex string.

    Returns:
        The colour as four 0-255 integer channels.
    """
    if isinstance(spec, (list, tuple)) and all(
        isinstance(v, (int, float)) for v in spec
    ):
        channels = [int(v) for v in spec]
        channels = (
            (channels + [255, 255, 255, 255])[:4] if len(channels) < 4 else channels[:4]
        )
        return tuple(channels)
    from matplotlib.colors import to_rgba

    red, green, blue, alpha = to_rgba(spec)
    return (round(red * 255), round(green * 255), round(blue * 255), round(alpha * 255))


def _column_has_values(gdf: Any, name: str) -> bool:
    """Whether ``gdf`` has a column ``name`` carrying at least one non-null value (no geopandas import needed).

    A present-but-all-null column is not a usable colour default — classifying it raises — so a mixed city model
    whose non-building rows leave ``surface_type`` null must fall back rather than default to it (CMF-2).
    """
    columns = getattr(gdf, "columns", None)
    if columns is None or name not in list(columns):
        return False
    try:
        return bool(gdf[name].notna().any())
    except (TypeError, AttributeError, KeyError):
        return False


def _surface_attribute_records(gdf: Any) -> list:
    """Return each row's non-geometry attributes as a JSON-safe dict (for the web pick payload, CMF-7).

    A ``NaN`` / numpy scalar is coerced to a plain JSON value so the records survive the figure round-trip. No
    geopandas import — the geometry column name and the row dicts come off the GeoDataFrame the tier already
    holds.
    """
    try:
        frame = gdf.drop(columns=[gdf.geometry.name])
    except (AttributeError, TypeError, KeyError):
        return [{} for _ in range(len(getattr(gdf, "geometry", [])))]
    records: list = []
    for row in frame.to_dict("records"):
        clean: dict = {}
        for key, value in row.items():
            if value is None or (
                isinstance(value, float) and math.isnan(value)
            ):  # None / NaN
                clean[str(key)] = None
            elif isinstance(value, (str, bool, int, float)):
                clean[str(key)] = value
            else:
                clean[str(key)] = str(
                    value
                )  # dates, numpy scalars, … -> a stable string
        records.append(clean)
    return records or [{} for _ in range(len(gdf.geometry))]


def draw_buildings(_web_map: Any, _data: Any, layer: LayerSpec) -> Any:
    """Build the deck.gl ``SimpleMeshLayer`` for a described 3-D city-model layer (CM-6).

    The web sibling of the 3-D tier's ``buildings``: it renders the semantic ``Polygon Z`` surfaces of a city
    model as one true-3-D mesh in the browser, with each surface coloured by its ``surface_type`` (or another
    categorical column). The mesh — vertex positions in a deck.gl ``METER_OFFSETS`` frame, per-vertex RGBA and
    the triangle indices — is recorded on the layer as **values** by :meth:`ThreeDMixin.buildings`, so a model
    layer draws from its description alone and a stored figure round-trips (like the ``mesh`` kind, unlike the
    glTF ``model`` which carries a URL). This drawer only assembles the deck.gl JSON from those values.

    Args:
        _web_map: Unused — the geometry is on the layer, already placed in the deck ``METER_OFFSETS`` frame.
        _data: Unused — a building mesh has no feature source in the figure to open.
        layer: The layer's description, whose props carry ``positions`` / ``colors`` / ``indices`` / ``origin``.

    Returns:
        A :class:`~digitalearth.web.render.renderer.DrawnLayer` on the deck route, carrying the deck.gl JSON
        layer the page composes into its one overlay.

    Raises:
        ValueError: when the description records none of the mesh values the layer is built from — naming the
            layer, its kind and what is missing.
    """
    from digitalearth.web.builders.deckrows import whole_turns
    from digitalearth.web.render.renderer import DECK_ROUTE, DrawnLayer, required_props

    _require_layer_api()
    props = required_props(layer, "positions", "colors", "indices", "origin")
    stored = layer.symbology.props
    lng, *rest = props["origin"]
    deck_layer = {
        DECK_TYPE_KEY: "SimpleMeshLayer",
        "id": layer.id,
        # One instance at the origin; the whole model lives in the mesh, in metres east/north/up of it.
        "data": [{"position": [0.0, 0.0, 0.0]}],
        "getPosition": "@@=position",
        "coordinateSystem": _METER_OFFSETS,
        "coordinateOrigin": [lng - float(whole_turns(lng)), *rest],
        "mesh": {
            "attributes": {
                "POSITION": {"value": list(props["positions"]), "size": 3},
                "COLOR_0": {"value": list(props["colors"]), "size": 4},
            },
            "indices": {"value": list(props["indices"]), "size": 1},
        },
        # deck multiplies the per-vertex COLOR_0 by getColor; white leaves the surface colours as recorded.
        "getColor": [255, 255, 255, 255],
        "pickable": True,
        "_lighting": "pbr",
    }
    # Per-surface attribute payload for picking (CMF-7). deck.gl picks a SimpleMeshLayer as one unit, so the
    # library's default pick does not resolve a single surface; these carry the data a per-primitive-picking
    # integration (or a custom getPickingInfo) needs: the attributes per surface, and the surface each vertex
    # belongs to. Omitted when a figure predates the payload, so an older stored layer still draws.
    surface_attributes = stored.get("surface_attributes")
    if surface_attributes is not None:
        deck_layer["_surfaceAttributes"] = list(surface_attributes)
        deck_layer["_vertexSurface"] = list(stored.get("vertex_surface", []))
    return DrawnLayer(
        source_id=None, source_spec=None, layer=deck_layer, route=DECK_ROUTE
    )


def _sun_position(
    when: datetime, lon: float, lat: float, *, call: str
) -> tuple[float, float, float]:
    """Return the light that shines from where the sun is.

    Args:
        when: The moment.
        lon: The longitude the sun is seen from.
        lat: The latitude the sun is seen from.
        call: The public method, for the message.

    Returns:
        `[radial, azimuthal, polar]` as MapLibre places a light: its distance, its compass angle, and its angle from
        straight up.

    Raises:
        ValueError: when the sun is below the horizon.
    """
    from cleopatra.basemap.solar import solar_altitude, subsolar_point

    altitude = float(solar_altitude(lon, lat, when))
    if altitude <= 0:
        raise ValueError(
            f"{call}: the sun is {-altitude:.0f} degrees below the horizon at ({lon}, {lat}) on {when.isoformat()}"
        )
    sun_lon, sun_lat = subsolar_point(when)
    # The compass direction towards the place the sun stands over.
    here, there = math.radians(lat), math.radians(sun_lat)
    apart = math.radians(sun_lon - lon)
    east = math.sin(apart) * math.cos(there)
    north = math.cos(here) * math.sin(there) - math.sin(here) * math.cos(
        there
    ) * math.cos(apart)
    return 1.5, math.degrees(math.atan2(east, north)) % 360.0, 90.0 - altitude


class ThreeDMixin(_MixinBase):
    """3-D builders for :class:`~digitalearth.web.map.WebMap` (fill-extrusion + deck.gl + terrain/globe)."""

    def buildings(
        self,
        features: Any,
        *,
        column: str | None = None,
        cmap: Any = None,
        color: Any = None,
        name: str | None = None,
        visible: bool = True,
    ) -> Self:
        """Draw a semantic 3-D city model's surfaces as a deck.gl ``SimpleMeshLayer`` (CM-6).

        The browser sibling of the 3-D tier's
        :meth:`~digitalearth.three_d.builders.vector.VectorMixin.buildings`. It triangulates the ``Polygon Z``
        surfaces a ``pyramids-citymodels`` ``FeatureCollection`` carries into one mesh and renders it as a
        true-3-D deck.gl layer — roofs, walls and ground with their real geometry, not a flat footprint. When no
        ``column`` / ``color`` is given, the surfaces are coloured categorically out of the box by ``surface_type``
        when it has values (roofs/walls/ground read apart), else by ``city_object_type`` for a mixed model whose
        non-building objects carry no ``surface_type`` — the same default the 3-D tier applies; a caller's
        categorical ``column`` or flat ``color`` wins.

        The vertices are reprojected to lon/lat through pyramids (an unreferenced model is read as lon/lat, the
        bargain every web builder strikes), then placed in a deck.gl ``METER_OFFSETS`` frame anchored at the
        model's centroid — so it sits on the basemap at the right ground position while keeping its true
        vertical extent. The mesh is recorded as values, so the layer round-trips through a stored figure.

        For a *textured* city view, export the model to glTF / 3D-Tiles upstream and stream it with
        :meth:`gltf` / :meth:`tiles_3d` — a ``FeatureCollection`` carries no appearance (see the city-models
        reference). This draws the semantic surfaces with Digital-Earth's own colours.

        Args:
            features: A GeoDataFrame / pyramids ``FeatureCollection`` of 3-D ``Polygon`` / ``MultiPolygon``
                (``Z``) building surfaces — what ``pyramids-citymodels`` hands over.
            column: Categorical attribute column to colour the surfaces by; ``None`` colours by ``surface_type``
                when the input carries one, else a flat fill. Each row is one surface.
            cmap: Qualitative colormap for the categorical colouring (default ``tab10``, as the other tiers).
            color: A flat fill (deck RGBA list, or a matplotlib name / ``#rrggbb``) for every surface; wins over
                ``column``.
            name: The layer's name; ``None`` numbers it ``buildings-1``, ``buildings-2``, ….
            visible: Whether the layer starts drawn. The live layer-switcher toggle does not reach a deck
                overlay; use ``set_visible`` from Python.

        Returns:
            The same map instance, so builder calls chain.

        Raises:
            ValueError: when ``color`` is given together with ``column``, or the model has no drawable
                ``Polygon`` surface.
        """
        import numpy as np
        from pyramids.base.crs import reproject_coordinates

        from digitalearth.base.spec import Scale
        from digitalearth.base.spec.bounds import same_crs
        from digitalearth.web.core.base import DISPLAY_CRS

        if color is not None and column is not None:
            raise ValueError(
                "buildings() takes either a flat color= or a categorical column=, not both; drop one"
            )
        gdf = (
            features.to_geodataframe()
            if hasattr(features, "to_geodataframe")
            else features
        )
        if column is None and color is None:
            # A semantic city model reads apart out of the box, as on the 3-D tier. Prefer surface_type when it
            # has values; a mixed model's non-building objects leave it null, so fall back to city_object_type
            # rather than crash on an all-null categorical column (CMF-2).
            if _column_has_values(gdf, "surface_type"):
                column = "surface_type"
            elif _column_has_values(gdf, "city_object_type"):
                column = "city_object_type"

        # One colour per row (surface). Categorical: each distinct value → a qualitative colour, shared with the
        # other tiers; else a single flat fill.
        encoding = None
        if column is not None:
            from digitalearth.base.symbology import (
                categorical_colors,
                resolve_categorical_cmap,
            )

            values = list(gdf[column])
            categories, hex_colors = categorical_colors(
                values, resolve_categorical_cmap(cmap)
            )
            swatch = dict(zip(categories, hex_colors))
            row_rgba = [
                _rgba_bytes(swatch[value])
                if value in swatch
                else BUILDINGS_MISSING_COLOR
                for value in values
            ]
            encoding = Encoding.by_field(
                "color",
                column,
                scale=Scale.categorical(list(categories), list(hex_colors)),
            )
        else:
            flat = _rgba_bytes(color) if color is not None else BUILDINGS_COLOR
            row_rgba = [flat] * len(gdf.geometry)

        # Triangulate every surface in its own plane, carving any interior rings (CMF-1), into one shared vertex
        # list; keep which row each vertex came from for its colour and the triangle indices into that list.
        # Also carry each surface's source attributes and which surface every vertex belongs to, so a browser
        # pick can resolve a face back to its surface_type / city_object_id (CMF-7, #603).
        attr_records = _surface_attribute_records(gdf)
        xs: list = []
        ys: list = []
        zs: list = []
        colors: list = []
        indices: list = []
        vertex_surface: list = []  # the index into `surface_attributes` each vertex belongs to
        surface_attributes: list = []  # one attribute dict per drawn surface, in draw order
        offset = 0
        for row_index, geom in enumerate(gdf.geometry):
            for exterior, interiors in _surface_polygons(geom):
                if len(exterior) < 3:
                    continue  # a degenerate surface triangulates to nothing
                verts, tris = triangulate_surface(exterior, interiors)
                if len(tris) == 0:
                    continue
                surface_index = len(surface_attributes)
                surface_attributes.append(attr_records[row_index])
                for vx, vy, vz in verts:
                    xs.append(float(vx))
                    ys.append(float(vy))
                    zs.append(float(vz))
                    colors.extend(row_rgba[row_index])
                    vertex_surface.append(surface_index)
                for a, b, c in tris:
                    indices.extend([offset + int(a), offset + int(b), offset + int(c)])
                offset += len(verts)
        if not xs:
            raise ValueError(
                "buildings() found no Polygon surface to draw; pass a FeatureCollection of 3-D "
                "Polygon/MultiPolygon building surfaces (what pyramids-citymodels hands over)"
            )

        # Reproject the vertices to lon/lat through pyramids (unreferenced → read as lon/lat), then place the
        # mesh in a deck METER_OFFSETS frame about its centroid. The metres-from-degrees step is local
        # placement, not GIS — the reprojection itself is pyramids'.
        held = getattr(gdf, "crs", None)
        if held is not None and not same_crs(held, DISPLAY_CRS):
            lons, lats = reproject_coordinates(
                xs, ys, from_crs=held, to_crs=DISPLAY_CRS
            )
        else:
            lons, lats = xs, ys
        lon0 = float(np.mean(lons))
        lat0 = float(np.mean(lats))
        scale_e = math.cos(math.radians(lat0)) * _METERS_PER_DEGREE
        positions: list = []
        for lon, lat, up in zip(lons, lats, zs):
            positions.extend(
                [
                    (float(lon) - lon0) * scale_e,
                    (float(lat) - lat0) * _METERS_PER_DEGREE,
                    float(up),
                ]
            )
        self._note_lonlat_bounds((min(lons), min(lats), max(lons), max(lats)))
        layer_id = self._layer_id("buildings", name)
        self._index_layer(
            layer_id,
            name,
            kind="buildings",
            visible=visible,
            # No figure source: the mesh is the geometry, recorded as values so the layer draws from its
            # description alone and a stored figure round-trips (as the `mesh` kind does).
            symbology=Symbology(
                encodings={} if encoding is None else {"color": encoding},
                props={
                    "positions": positions,
                    "colors": colors,
                    "indices": indices,
                    "origin": [lon0, lat0, 0.0],
                    # Per-surface attributes + the surface each vertex belongs to, so a browser pick can resolve
                    # a face to its surface_type / city_object_id (CMF-7). Recorded as values -> round-trips.
                    "surface_attributes": surface_attributes,
                    "vertex_surface": vertex_surface,
                },
            ),
        )
        return self

    def extrusion(
        self,
        features: Any,
        *,
        height: Any,
        column: str | None = None,
        scheme: Any | None = None,
        k: int = 5,
        cmap: str = "viridis",
        color: Maybe[str] = UNSET,
        opacity: Maybe[float] = UNSET,
    ) -> Self:
        """Draw a 3-D choropleth: polygons extruded by ``height`` and coloured by ``column`` (recipe W5).

        Args:
            features: A pyramids polygon ``FeatureCollection`` / GeoDataFrame.
                A path or URL to one is taken too, and is the only input this layer can be
                written down with — a pyramids object does not know where it came from. The reference
                is opened at the display choke point
                (:meth:`~digitalearth.web.core.base.WebMapBase._opened`) and the caller's own path is what
                the figure records.
            height: Extrusion height — a column name (read with ``["get", name]``) or a constant in metres.
            column: Optional value column colouring the extrusions (graduated if ``scheme`` is set, else a
                continuous ramp). ``None`` uses the flat ``color``.
            scheme: A cleopatra classification scheme for graduated colouring.
            k: Number of classes for the graduated schemes.
            cmap: matplotlib colormap for the value colouring.
            color: Flat fill colour used when ``column`` is ``None``.
            opacity: Extrusion opacity in ``[0, 1]``.

        Returns:
            This map (chainable).

        Raises:
            ValueError: when ``opacity`` is not a finite number, or when ``height`` is a number that is
                not finite — refused at this call, because a figure holding NaN or infinity could not be
                written down.
            TypeError: when ``features`` is not a polygon layer.
            KeyError: when ``column`` names no feature attribute, or when ``features`` is a URL with no
                resolver registered for its scheme.
            FileNotFoundError: when ``features`` is a path that names nothing.
        """
        _require_layer_api()
        ask = Ask()
        # `height=` is a required argument, so whatever is under it was asked for — there is no default of
        # this tier's own for it to be indistinguishable from.
        ask.always("fill-extrusion-height")
        paint: dict = {
            "fill-extrusion-opacity": as_finite(
                ask("fill-extrusion-opacity", opacity, EXTRUSION_OPACITY),
                "opacity",
                "WebMap.extrusion()",
            ),
            # A string names the column to read the height from and is carried as it is; a number is the
            # height itself, and the figure has to be able to carry that too (review L1).
            "fill-extrusion-height": ["get", height]
            if isinstance(height, str)
            else as_finite(height, "height", "WebMap.extrusion()"),
        }
        gdf = self._display_gdf(features, method="extrusion")
        color_encoding: Encoding | None = None
        if column is not None:
            paint["fill-extrusion-color"], color_encoding = self._color_expr(
                self._require_column(gdf, column), column, scheme, k, cmap
            )
        else:
            paint["fill-extrusion-color"] = ask(
                "fill-extrusion-color", color, EXTRUSION_COLOR
            )

        layer_id = self._uid("extrusion")
        self._index_layer(
            layer_id,
            None,
            kind="extrusion",
            # The caller's own reference is what a figure can be written down with; the warped frame is
            # handed to the first draw so nothing is warped twice (review H1).
            source=features,
            placed=gdf,
            symbology=Symbology(
                # An extruded fill coloured by a column drives the same `color` channel a choropleth does,
                # so it publishes the same encoding and can be given the same colour key — the extrusion
                # builder does not go through `_vector_layer`, so it files it here itself.
                encodings={} if color_encoding is None else {"color": color_encoding},
                props={"paint": dict(paint), **ask.record},
            ),
        )
        self._last_layer_id = layer_id
        return self

    def terrain_tiles(
        self,
        dem: Any = None,
        *,
        exaggeration: float = 1.0,
        encoding: str = "terrarium",
        tiles_path: Any = None,
        zooms: Any = None,
        name: str | None = None,
    ) -> Self:
        """Drape the map over 3-D terrain, from a pyramids DEM or from tiles already served (recipe W5).

        This took a tile-URL template and nothing else, and its documentation told the caller to encode their
        DEM to terrain-RGB tiles and serve them — work pyramids does in one call
        (``Dataset.io.to_terrain_rgb``), so the advice was pointing at a route the tier
        could have wired itself (DE-28). It now takes the DEM, exactly as the raster builders take a dataset.

        Args:
            dem: What supplies the heights. A pyramids ``Dataset`` (or a path to one) is **encoded here** to a
                ``{z}/{x}/{y}.png`` terrain-RGB pyramid under ``tiles_path``, and the layer reads that. A
                string holding ``{z}`` is taken as a tile-URL template for a pyramid already served, and used
                unchanged. ``None`` uses the public AWS terrarium tiles.
            exaggeration: Vertical exaggeration factor.
            encoding: Terrain-RGB scheme — ``"terrarium"`` or ``"mapbox"``. It is what the page decodes with
                **and** what an encoded DEM is written with, so the two cannot disagree; the schemes are exact
                inverses of different formulae, so a mismatch misreads every height on the map.
            tiles_path: The pyramid's root directory, required when ``dem`` is a DEM to encode and ignored
                otherwise. As with a tiled raster, the page addresses what sits beside it, so the output is a
                **folder** — save the page into the same directory.
            zooms: ``(lowest, highest)`` zoom levels to encode. ``None`` derives ``(0, native)``, the same
                range a tiled raster derives, so terrain and imagery over one extent stop at the same level.
            name: What the terrain is addressed by — ``set_visible``, ``move_layer``, ``replace_layer`` and
                ``remove_layer`` all take it, and hiding it leaves the map flat. ``None`` generates
                ``dem-1``, ``dem-2``, … as every other unnamed layer is numbered.

        Returns:
            This map (chainable).

        Raises:
            TypeError: when ``dem`` is neither ``None``, a string, a path, nor a pyramids ``Dataset`` — an
                ``xyzservices.TileProvider`` in particular, which is a ``dict`` and would otherwise be written
                into the saved page whole, API key included.
            ValueError: when a DEM is given with no ``tiles_path``, ``zooms`` is not an ordered pair of
                levels, or ``exaggeration`` is not a finite number — refused at this call, because a figure
                holding NaN or infinity could not be written down.
            FileNotFoundError: when ``dem`` is a path that names nothing.

        Examples:
            - Encode a DEM and drape the map over it (needs the ``web`` extra, so the block is skipped):
                ```python
                >>> from pyramids.dataset import Dataset                          # doctest: +SKIP
                >>> from digitalearth.web import WebMap                           # doctest: +SKIP
                >>> dem = Dataset.read_file("examples/data/LisbonElevation.tif")  # doctest: +SKIP
                >>> m = WebMap().basemap().terrain_tiles(dem, tiles_path="out/dem")  # doctest: +SKIP
                >>> m.save("out/index.html")                                      # doctest: +SKIP

                ```
        """
        _require_layer_api()
        template = self._terrain_template(
            dem, encoding=encoding, tiles_path=tiles_path, zooms=zooms
        )
        layer_id = self._layer_id("dem", name)
        # The pyramid, as values: :func:`draw_terrain` builds the DEM source and the `set_terrain` call from
        # exactly this, so the figure describes the terrain rather than naming a closure that drew it. The
        # template is what is recorded rather than the DEM — a DEM is encoded to tiles here, and the tiles
        # are what the page reads — so a terrain layer round-trips through `to_dict` whatever it was given.
        self._index_layer(
            layer_id,
            name,
            kind="terrain",
            symbology=Symbology(
                props={
                    "tiles": template,
                    "encoding": encoding,
                    "exaggeration": as_finite(
                        exaggeration, "exaggeration", "WebMap.terrain_tiles()"
                    ),
                }
            ),
        )
        return self

    def _terrain_template(
        self, dem: Any, *, encoding: str, tiles_path: Any, zooms: Any
    ) -> str:
        """Return the tile-URL template the terrain source reads, encoding a DEM first when given one.

        Args:
            dem: The caller's ``dem=``.
            encoding: The terrain-RGB scheme to write with, which is the one the page decodes with.
            tiles_path: Where an encoded pyramid goes.
            zooms: The zoom range to encode, or ``None`` to derive it.

        Returns:
            A served template unchanged, the tier's default when nothing was named, or — for a DEM — the
            reference to the pyramid just written, carrying `tiles_path` as it was given (its subdirectory
            included) so an inline cell resolves it. `WebMapBase._rebased_source_spec` then re-expresses it
            relative to wherever the page lives, so a saved page addresses the pyramid without an absolute
            path naming the machine that made it (#631).

        Raises:
            TypeError: for anything that is neither a template, a path, nor a raster pyramids can encode.
            ValueError: from :func:`~digitalearth.web.builders.raster._destination` when a DEM names no destination,
                or from :func:`~digitalearth.web.builders.raster._zoom_range` for an unusable range.
            FileNotFoundError: when ``dem`` is a path that names nothing.
        """
        caller = "WebMap.terrain_tiles()"
        if dem is None:
            return _DEFAULT_TERRAIN_TILES
        if isinstance(dem, str) and _TILE_TEMPLATE_MARK in dem:
            return dem
        # A mapping is refused before `_opened` sees it: an `xyzservices.TileProvider` *is* a `dict`, and one
        # handed to the source's `tiles` list lands in the saved page with every field it holds — this repo
        # has leaked a key that way once already. Pull the URL out of it and pass that instead.
        if isinstance(dem, dict):
            raise TypeError(
                f"{caller} dem must be a tile-URL template (a string holding "
                f"'{_TILE_TEMPLATE_MARK}'), a pyramids Dataset, or a path to one; got a "
                f"{type(dem).__name__}, whose every field — an API key among them — would be written into "
                "the saved page. Pass its URL template instead"
            )
        opened = self._opened(dem)
        if not supports(opened, "to_terrain_rgb"):
            raise TypeError(
                f"{caller} dem must be a tile-URL template (a string holding "
                f"'{_TILE_TEMPLATE_MARK}'), a pyramids Dataset, or a path to one; got a "
                f"{type(dem).__name__}"
            )
        destination = _destination(tiles_path, "xyz", caller, named="tiles_path=")
        lowest, highest = _zoom_range(_lonlat_bounds(opened), opened, zooms, caller)
        opened.io.to_terrain_rgb(
            destination,
            encoding=encoding,
            tiles=True,
            min_zoom=lowest,
            max_zoom=highest,
            tile_size=_TILE_SIZE,
        )
        return _tile_reference("xyz", destination.as_posix())

    def projection(self, name: str = "globe") -> Self:
        """Draw the map in another projection, by name.

        Args:
            name: `"globe"` for the sphere, which flattens as the viewer zooms in; `"vertical-perspective"` for a
                sphere at every zoom; `"mercator"` for the flat Web-Mercator map. Case and surrounding spaces are
                ignored.

        Returns:
            This map (chainable).

        Raises:
            ValueError: for any other name. The map is left as it was.

        Examples:
            - The globe is a projection, which is what the interactive tier already calls it:
                ```python
                >>> from digitalearth.web import WebMap
                >>> WebMap().projection("globe").viewport.globe
                True

                ```
            - And back again:
                ```python
                >>> from digitalearth.web import WebMap
                >>> WebMap().projection("globe").projection("mercator").viewport.globe
                False

                ```
        """
        known = str(name).strip().lower()
        if known not in _PROJECTIONS:
            raise ValueError(
                f"WebMap.projection() name must be one of {list(_PROJECTIONS)}; got {name!r}"
            )
        return self._set_projection(known)

    def _set_projection(self, projection: str) -> Self:
        """Switch the map's projection and record it on the view.

        Args:
            projection: The MapLibre projection name.

        Returns:
            This map (chainable).
        """
        self._projection = projection

        def apply(widget: Any) -> None:
            widget.set_projection(projection)

        return self._queue(apply)

    def view(self, *, pitch: float | None = None, bearing: float | None = None) -> Self:
        """Tilt and/or rotate the camera, so a 3-D scene reads as 3-D.

        A flat-down camera (the default) hides the relief of `terrain_tiles`, the height of `extrusion` and
        `buildings`, and the sky set by :meth:`sky`. `pitch` tilts the camera away from straight down;
        `bearing` rotates it away from north. Both are recorded on the map **and** queued, so they apply in
        the live widget and in a saved page alike — the stored values also reach `MapOptions`, so a page opens
        already tilted rather than snapping after load. Pass either alone to change just that one.

        Args:
            pitch: Camera tilt in degrees, from `0` (straight down) to `85`; `None` leaves the current tilt. The
                horizon, and the sky above it, come into view beyond `60`.
            bearing: Camera rotation in degrees clockwise from north; `None` leaves the current rotation.

        Returns:
            This map (chainable).

        Raises:
            ValueError: when `pitch` is not from 0 to 85.

        Examples:
            - A tilt is recorded on the view and chains:
                ```python
                >>> from digitalearth.web import WebMap
                >>> WebMap().view(pitch=45).pitch
                45.0

                ```
        """
        if pitch is not None:
            from digitalearth.web.core.base import checked_pitch

            self.pitch = checked_pitch(pitch, "WebMap.view()")
        if bearing is not None:
            self.bearing = float(bearing)

        def apply(widget: Any) -> None:
            if pitch is not None:
                widget.add_call("setPitch", float(pitch))
            if bearing is not None:
                widget.add_call("setBearing", float(bearing))

        return self._queue(apply)

    @staticmethod
    def _normalise_tour(keyframes: Any) -> list[dict[str, Any]]:
        """Validate and normalise a `tour()` keyframe sequence.

        Each keyframe is a mapping of camera fields — any of ``center`` (a ``[lon, lat]`` pair), ``zoom``,
        ``pitch``, ``bearing`` — plus an optional ``duration`` in milliseconds. A keyframe that sets no camera
        field is a no-op leg and is refused, so a mis-built tour fails on the call rather than playing nothing.

        Args:
            keyframes: The caller's keyframe sequence.

        Returns:
            One normalised dict per keyframe — camera fields as floats (``center`` as a two-float list) and a
            ``duration`` float, defaulting to :data:`_DEFAULT_TOUR_DURATION_MS`.

        Raises:
            ValueError: when the sequence is empty, a keyframe is not a mapping, a ``center`` is not a
                ``[lon, lat]`` pair, or a keyframe sets no camera field.
        """
        frames = list(keyframes)
        if not frames:
            raise ValueError(
                "tour() needs at least one keyframe; got an empty sequence"
            )
        return [
            _normalise_tour_keyframe(i, keyframe) for i, keyframe in enumerate(frames)
        ]

    def tour(self, keyframes: Any, *, loop: bool = False) -> Self:
        """Record a scripted camera fly-through the saved page and live widget play as a guided tour.

        Each keyframe moves the camera to a view — any of `center` (`[lon, lat]`), `zoom`, `pitch`, `bearing` —
        easing over its `duration` (milliseconds), so a sequence sweeps the map from one framing to the next:
        an overview, a dive into a region, a tilt to reveal relief. The tour is recorded as a side channel of
        the figure (it is a sequence, not one view), so the camera opens at the first keyframe immediately and
        the legs play from there — driven by the export runtime in a saved page, and by `play()` in the live
        widget.

        Args:
            keyframes: A sequence of keyframe mappings. Each sets one or more of `center` / `zoom` / `pitch` /
                `bearing`, plus an optional `duration` in milliseconds (default
                :data:`_DEFAULT_TOUR_DURATION_MS`).
            loop: Whether the tour restarts from the first keyframe after the last.

        Returns:
            This map (chainable).

        Raises:
            ValueError: when `keyframes` is empty, a keyframe is not a mapping, a `center` is not a `[lon, lat]`
                pair, a `pitch` is not from 0 to 85, or a keyframe sets no camera field.

        Examples:
            - A tour records its keyframes and chains:
                ```python
                >>> from digitalearth.web import WebMap
                >>> frames = [{"center": (4.9, 52.4), "zoom": 6}, {"center": (5.1, 52.1), "zoom": 9}]
                >>> WebMap().tour(frames)._camera_tour["keyframes"][0]["zoom"]
                6.0

                ```
        """
        normalised = self._normalise_tour(keyframes)
        self._camera_tour = {"keyframes": normalised, "loop": bool(loop)}
        first = normalised[0]
        camera = {
            key: first[key]
            for key in ("center", "zoom", "pitch", "bearing")
            if key in first
        }

        def apply(widget: Any) -> None:
            widget.add_call("jumpTo", camera)

        return self._queue(apply)

    def set_light(
        self,
        *,
        anchor: str = "map",
        position: Any = None,
        color: str = "#ffffff",
        intensity: float = 0.5,
        when: Any = None,
        place: tuple[float, float] | None = None,
    ) -> Self:
        """Light the 3-D scene — the illumination `fill-extrusion` geometry is shaded by (WBT-2).

        `extrusion` and `buildings` raise geometry but take no light, so they render flat-lit; this sets the
        style's global light, exactly as MapLibre's ``setLight`` does. It is queued like :meth:`projection`,
        so the light is applied both in the live widget and in a saved page (``to_html`` replays the same
        queue). The scene has one light, so calling this again replaces it.

        Args:
            anchor: `"map"` (the light moves with the map) or `"viewport"` (fixed to the screen).
            position: `[radial, azimuthal, polar]` — the light's distance, its compass angle, and its angle from
                straight up; `None` keeps MapLibre's default `[1.15, 210, 30]`.
            color: The light's colour.
            intensity: Brightness in ``[0, 1]`` (MapLibre refuses anything outside it).
            when: Light the scene from where the sun is at this moment, in place of `position`: a `datetime` or ISO
                8601 text. One without a time zone is UTC. The sun keeps its compass direction as the viewer turns the
                map with `anchor="map"` only.
            place: The `(lon, lat)` the sun is seen from. `None` takes the map's `center`.

        Returns:
            This map (chainable).

        Raises:
            TypeError: when `when` is neither a `datetime` nor text.
            ValueError: when `when` is text that is not ISO 8601, is given together with `position`, without a place to
                see the sun from, or at a moment the sun is below the horizon there; when `place` is given without
                `when`; or when MapLibre has no such `anchor` or `intensity`.

        Examples:
            - The call returns the map, so it chains onto the geometry it lights:
                ```python
                >>> from digitalearth.web import WebMap
                >>> m = WebMap()
                >>> m.set_light(intensity=0.8) is m
                True

                ```
            - At midnight in June the sun is below the horizon in the Netherlands:
                ```python
                >>> from digitalearth.web import WebMap
                >>> WebMap(center=(5, 52)).set_light(when="2026-06-21T00:00")
                Traceback (most recent call last):
                    ...
                ValueError: WebMap.set_light(): the sun is 14 degrees below the horizon at (5, 52) on \
2026-06-21T00:00:00+00:00

                ```
        """
        from maplibre.light import Light

        settings: dict[str, Any] = {
            "anchor": anchor,
            "color": color,
            "intensity": intensity,
        }
        from digitalearth.web.decoration.decoration import utc_moment

        call = "WebMap.set_light()"
        if when is not None:
            if position is not None:
                raise ValueError(
                    f"{call} takes a position or the moment the sun gives it, not both"
                )
            seen_from = place if place is not None else self.center
            if seen_from is None:
                raise ValueError(
                    f"{call} needs a place to see the sun from: pass place=(lon, lat), or give the map a center"
                )
            position = _sun_position(utc_moment(when, call), *seen_from, call=call)
        elif place is not None:
            raise ValueError(
                f"{call} uses place to find the sun, so it needs when= too"
            )
        if position is not None:
            settings["position"] = list(position)
        light = Light(**settings)

        def apply(widget: Any) -> None:
            widget.set_light(light)

        return self._queue(apply)

    def sky(
        self,
        *,
        sky_color: str | list | None = None,
        sky_horizon_blend: float | None = None,
        horizon_color: str | list | None = None,
        horizon_fog_blend: float | None = None,
        fog_color: str | list | None = None,
        fog_ground_blend: float | list | None = None,
        atmosphere_blend: float | list | None = None,
    ) -> Self:
        """Add an atmospheric sky to the scene — the horizon and halo a globe / tilted view needs (WBT-3).

        A flat 2-D map shows no sky, but a globe (:meth:`projection`), draped terrain or a pitched 3-D view
        reads as a scene only with one. This sets the style's ``sky``, as MapLibre's ``setSky`` does; only the
        arguments you pass are sent, so the rest keep MapLibre's defaults. Queued like :meth:`projection`, so
        it applies in the live widget and in a saved page alike. The scene has one sky, so a later call
        replaces it.

        The sky, the horizon and the fog in front of it come into view when the map is tilted beyond 60 degrees, as
        with `view(pitch=75)`. A map with a sky lets its viewer tilt it to 85.

        Args:
            sky_color: The upper-sky colour.
            sky_horizon_blend: How far the sky colour blends toward the horizon, in ``[0, 1]``.
            horizon_color: The horizon-band colour.
            horizon_fog_blend: How far the horizon blends into the fog, in ``[0, 1]``.
            fog_color: The fog colour near the ground.
            fog_ground_blend: How far the fog blends into the ground, in ``[0, 1]`` — or a list (a MapLibre
                zoom expression) for a value that varies with zoom.
            atmosphere_blend: Overall atmosphere opacity, in ``[0, 1]`` — or a list (a MapLibre zoom
                expression) for a value that varies with zoom.

        Returns:
            This map (chainable).

        Examples:
            - The glow of the air around a globe:
                ```python
                >>> from digitalearth.web import WebMap
                >>> m = WebMap().projection("globe").sky(atmosphere_blend=0.8)
                >>> m.viewport.globe
                True

                ```
            - A valley with its horizon in view:
                ```python
                >>> from digitalearth.web import WebMap
                >>> m = WebMap(center=(6.87, 45.94), zoom=12, pitch=80)
                >>> m.sky(sky_color="#3b82d6", horizon_color="#f8e8d0").pitch
                80.0

                ```
        """
        provided = {
            "sky-color": sky_color,
            "sky-horizon-blend": sky_horizon_blend,
            "horizon-color": horizon_color,
            "horizon-fog-blend": horizon_fog_blend,
            "fog-color": fog_color,
            "fog-ground-blend": fog_ground_blend,
            "atmosphere-blend": atmosphere_blend,
        }
        # A plain dict of only the keys the caller set — `set_sky` takes a dict and MapLibre merges it over the
        # sky defaults, so unset fields stay at their defaults rather than being re-sent. (A maplibre `Sky`
        # object would serialise all seven with its own defaults, which is not "only what was passed".)
        sky = {key: value for key, value in provided.items() if value is not None}
        self._has_sky = True

        def apply(widget: Any) -> None:
            widget.set_sky(sky)

        return self._queue(apply)

    @staticmethod
    def _point_positions(points: Any, z_column: str | None) -> Any:
        """Return where the points of a cloud are.

        Args:
            points: A point GeoDataFrame (z from `z_column` or 0) or an `(N, 2|3)` array-like of
                coordinates.
            z_column: Elevation column for a GeoDataFrame input; ignored for array input.

        Returns:
            Longitude, latitude and height, `(N, 3)`.
        """
        import numpy as np

        if hasattr(points, "geometry"):
            places = points.geometry
            heights = (
                np.zeros(len(points))
                if z_column is None
                else np.asarray(points[z_column], dtype=float)
            )
            return np.column_stack([places.x.to_numpy(), places.y.to_numpy(), heights])
        rows = np.asarray(points, dtype=float)
        if rows.size == 0:
            return np.empty((0, 3))
        if rows.ndim == 2 and rows.shape[1] == 2:
            rows = np.column_stack([rows, np.zeros(len(rows))])
        return rows.reshape(-1, rows.shape[-1])[:, :3]

    def point_cloud(
        self,
        points: Any,
        *,
        z_column: str | None = None,
        value_column: str | None = None,
        scheme: Any | None = None,
        k: int = 5,
        cmap: str = "viridis",
        color: Sequence[int] = (255, 140, 0),
        size: float = 2.0,
        crs: Any = None,
        max_points: int = 200_000,
        name: str | None = None,
    ) -> Self:
        """Render a 3-D point cloud as a deck.gl `PointCloudLayer` (recipe W5).

        A file can hold more points than a page can. It gets at most `max_points` of them, spread over the whole file.
        In a notebook Python reads the part in view again each time the map comes to rest, so there are more of them
        close by. A saved page has no Python behind it and keeps the first ones.

        Args:
            points: A point `FeatureCollection` / GeoDataFrame (reprojected to lon/lat), an
                `(N, 2|3)` coordinate array, or the path of a LAS, LAZ or COPC file or an EPT folder. The last two
                have an index, so that only the part in view is read. They can also be on a server, a folder by the
                address of its `ept.json`; that needs `pointclouds[cloud]`.
            z_column: Elevation column for a GeoDataFrame input (0 when omitted).
            value_column: What the points are coloured by: a column of a GeoDataFrame, or `classification`, `intensity`,
                `return_number`, `x`, `y` or `z` of a file. `None` takes the colours a file has, else `color`.
            scheme: How the values are classified; `None` is a continuous ramp, and `"categorical"` gives each value a
                colour of its own.
            k: The number of classes of a `scheme`.
            cmap: The matplotlib colormap for `value_column`.
            color: RGB point colour (0-255 per channel).
            size: Point size in pixels. The same `size` that means marker size on every tier.
            crs: The CRS of a file that names none.
            max_points: The most points of a file that are drawn at a time.
            name: What the cloud is addressed by — `set_visible`, `move_layer`, `replace_layer` and
                `remove_layer` all take it. `None` generates `deck-pointcloud-1`,
                `deck-pointcloud-2`, … as every other unnamed layer is numbered.

        Returns:
            This map (chainable).

        Raises:
            TypeError: when `points` is a raster. The full vector guard would be too strict
                here — a bare `(N, 2|3)` coordinate array is a valid input — so only a raster
                is refused.
            FileNotFoundError: when `points` is a path that names nothing.
            ImportError: when a file is given and `pointclouds` is not installed.
            KeyError: when `value_column` is no column of the table.
            ValueError: when a file is not a point cloud, names no CRS and none was given, or has no such field; and
                when `value_column` is given for a bare array, which has no columns.

        Examples:
            - An `(N, 3)` xyz table becomes deck.gl positions verbatim, in lon/lat/height order
              (needs the `web` extra, so the block is skipped without it):
                ```python
                >>> import numpy as np                               # doctest: +SKIP
                >>> from digitalearth.web import WebMap              # doctest: +SKIP
                >>> xyz = np.array([[0.0, 0.0, 5.0], [1.0, 1.0, 9.0]])  # doctest: +SKIP
                >>> m = WebMap().point_cloud(xyz, size=3.0)          # doctest: +SKIP
                >>> m.layers[0]["pointSize"]                         # doctest: +SKIP
                3.0
                >>> m.layers[0]["data"]                              # doctest: +SKIP
                [{'position': [0.0, 0.0, 5.0]}, {'position': [1.0, 1.0, 9.0]}]

                ```
            - A GeoDataFrame is reprojected to lon/lat first, and `z_column` supplies the
              height — omit it and every point sits flat at `z = 0`:
                ```python
                >>> import geopandas as gpd                          # doctest: +SKIP
                >>> from shapely.geometry import Point               # doctest: +SKIP
                >>> gdf = gpd.GeoDataFrame(                          # doctest: +SKIP
                ...     {"h": [12.0, 30.0]},
                ...     geometry=[Point(0, 0), Point(1, 1)], crs=4326,
                ... )
                >>> m = WebMap().point_cloud(gdf, z_column="h")      # doctest: +SKIP
                >>> m.layers[0]["data"]                              # doctest: +SKIP
                [{'position': [0.0, 0.0, 12.0]}, {'position': [1.0, 1.0, 30.0]}]

                ```
            - A laser scan from its file, coloured by what each point was found to be:
                ```python
                >>> from digitalearth.web import WebMap
                >>> m = WebMap(pitch=60).point_cloud(
                ...     "examples/data/golden_beach_lidar.laz",
                ...     value_column="classification",
                ...     scheme="categorical",
                ...     max_points=10_000,
                ...     name="scan",
                ... )
                >>> m.last_legend["values"]
                [1, 2, 9, 10, 11]

                ```

        See Also:
            digitalearth.web.builders.threed.ThreeDMixin.tiles_3d: streams a prebuilt 3-D tileset instead.
            digitalearth.three_d.Scene3D.point_cloud: the PyVista tier's desktop counterpart.
        """
        _require_layer_api()
        # point_cloud also accepts a raw sequence of xyz triples, so the full vector guard would be too
        # strict here; reject only a raster, which would otherwise die inside `_point_positions`.
        self._reject_raster(points, "point_cloud")
        held = None
        if isinstance(points, (str, PathLike)):
            held = {
                "address": fspath(points),
                "most": int(max_points),
                "crs": None if crs is None else str(crs),
            }
            placed = None
            values = self._file_values(held, value_column)
        elif hasattr(points, "geometry"):
            placed = self._display_gdf(points, method="point_cloud")
            values = (
                None
                if value_column is None
                else self._require_column(placed, value_column)
            )
        else:
            placed, values = points, None
            if value_column is not None:
                raise ValueError(
                    "point_cloud(value_column=) names a column, and an array has none; pass a GeoDataFrame or a file"
                )
        encodings: dict[str, Encoding] = {}
        fill = None
        if values is not None:
            _, encodings["color"] = self._color_expr(
                values, value_column, scheme, k, cmap
            )
            # The key's own values and colours, so what is drawn and what explains it are one classification.
            key = self.last_legend or {}
            fill = {part: key[part] for part in ("kind", "values", "colors")}
        layer_id = self._layer_id("deck-pointcloud", name)
        # The colour, the point size and the height column, as values: :func:`draw_point_cloud` builds the
        # deck.gl layer from exactly this plus the source. The caller's own reference is what a figure can be
        # written down with; the placed frame is handed to the first draw so nothing is warped twice.
        self._index_layer(
            layer_id,
            name,
            kind="point_cloud",
            # A file is read by its address, in parts, so the figure names it there and not as a source.
            source=points if held is None else None,
            placed=placed,
            symbology=Symbology(
                encodings=encodings,
                props={
                    "color": list(color),
                    "size": float(size),
                    "z_column": z_column,
                    "value_column": value_column,
                    "fill": fill,
                    "file": held,
                },
            ),
        )
        return self

    def tiles_3d(self, url: str, *, opacity: float = 1.0) -> Self:
        """Render an OGC 3D Tiles / Cesium tileset as a deck.gl ``Tile3DLayer`` (recipe W5).

        **Not browser-verified:** the layer spec is built and serialised, but its in-browser render is not
        covered by the headless smoke test because it streams a **remote** ``tileset.json`` (the hermetic CI
        job does not fetch network assets).

        Args:
            url: URL of the tileset's ``tileset.json``.
            opacity: Layer opacity in ``[0, 1]``.

        Returns:
            This map (chainable).
        """
        _require_layer_api()
        layer = {
            DECK_TYPE_KEY: "Tile3DLayer",
            "id": self._uid("deck-tiles3d"),
            "data": url,
            "opacity": float(opacity),
        }
        return self._add_deck_layer(layer)

    def gltf(
        self,
        url: str | PathLike[str],
        lng: float,
        lat: float,
        *,
        size: float = 1.0,
        name: str | None = None,
    ) -> Self:
        """Place a glTF/GLB 3-D model at `(lng, lat)` as a deck.gl `ScenegraphLayer`.

        Args:
            url: Address or path of the `.gltf` / `.glb` model. A file goes into the page with the files it refers to,
                since a browser cannot open them, and its surfaces without a material are drawn plain white. A page
                reads a web address by itself, and deck.gl does not draw what has no material there.
            lng: Longitude to place the model at.
            lat: Latitude to place the model at.
            size: Model size scale factor.
            name: What the model is addressed by — ``set_visible``, ``move_layer``, ``replace_layer`` and
                ``remove_layer`` all take it. ``None`` generates ``deck-gltf-1``, ``deck-gltf-2``, … as
                every other unnamed layer is numbered.

        Returns:
            This map (chainable).

        Raises:
            ValueError: when `lng`, `lat` or `size` is not a finite number — refused at this call, because a figure
                holding NaN or infinity could not be written down. Also when a file is not a glTF model, or refers to
                one outside its folder.
            FileNotFoundError: when a file the model refers to is missing.
        """
        _require_layer_api()
        caller = "WebMap.gltf()"
        layer_id = self._layer_id("deck-gltf", name)
        # The asset and where it stands, as values: :func:`draw_model` builds the deck.gl layer from exactly
        # this. A URL is the whole source, so a model layer round-trips through `to_dict` unchanged.
        self._index_layer(
            layer_id,
            name,
            kind="model",
            symbology=Symbology(
                props={
                    "url": fspath(url),
                    "lng": as_finite(lng, "lng", caller),
                    "lat": as_finite(lat, "lat", caller),
                    "size": as_finite(size, "size", caller),
                }
            ),
        )
        return self
