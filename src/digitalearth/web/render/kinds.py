"""The layer kinds the web tier draws, each with the function that draws it.

One table answers three questions: which kinds the tier declares (:mod:`digitalearth.web.capabilities`), which it draws
(:data:`~digitalearth.web.render.renderer.DRAWN_KINDS`), and what draws a layer
(:func:`~digitalearth.web.render.renderer.drawer_for`). A new kind is one row.

The functions are named and not imported, so the declaration can be read without loading a builder.
"""

from digitalearth.base.registry import DrawerTable

__all__ = ["TABLE"]

#: Kinds that differ only in what they mean: each is one GeoJSON source and the style layers recorded with it.
_FEATURES = "digitalearth.web.builders.vector:draw_vector"

#: A deck.gl `GeoJsonLayer`, rebuilt from the template its builder recorded.
_DECK_FEATURES = "digitalearth.web.builders.bigdata:draw_deck_geojson"

#: A deck.gl layer that bins points itself.
_DECK_BINS = "digitalearth.web.builders.bigdata:draw_deck_aggregate"

#: What this tier draws. A kind has one drawer, whatever recipe (`via`) a layer from another tier records.
TABLE = DrawerTable.by_kind(
    "web",
    {
        "graticule": "digitalearth.web.decoration.decoration:draw_graticule",
        "nightshade": "digitalearth.web.decoration.decoration:draw_nightshade",
        "text": "digitalearth.web.decoration.decoration:draw_text",
        "raster": "digitalearth.web.builders.raster:draw_field",
        "rgb": "digitalearth.web.builders.raster:draw_rgb_composite",
        # Shaded relief on a flat map, unlike `terrain`, which raises the ground.
        "hillshade": "digitalearth.web.builders.raster:draw_hillshade",
        # An image or a video the caller names by its address, laid on four corners.
        "image_overlay": "digitalearth.web.builders.raster:draw_image_overlay",
        "video_overlay": "digitalearth.web.builders.raster:draw_video_overlay",
        "points": _FEATURES,
        "lines": _FEATURES,
        "polygons": _FEATURES,
        "choropleth": _FEATURES,
        "bivariate_choropleth": _FEATURES,
        "feature_charts": "digitalearth.web.builders.symbols:draw_feature_charts",
        "gaussian_splats": "digitalearth.web.builders.splats:draw_gaussian_splats",
        "labels": _FEATURES,
        "contours": _FEATURES,
        "filled_contours": _FEATURES,
        # A tile address is its source, so it draws from its description and not from data in the figure.
        "vector_tiles": "digitalearth.web.builders.vector:draw_vector_tiles",
        "heatmap": "digitalearth.web.builders.bigdata:draw_heatmap",
        "clusters": "digitalearth.web.builders.bigdata:draw_clusters",
        "deck_scatter": _DECK_FEATURES,
        "deck_polygons": _DECK_FEATURES,
        "deck_arc": "digitalearth.web.builders.bigdata:draw_deck_arc",
        "deck_hexbin": _DECK_BINS,
        "deck_grid": _DECK_BINS,
        "deck_contours": _DECK_BINS,
        "deck_cells": "digitalearth.web.builders.cells:draw_deck_cells",
        "deck_columns": "digitalearth.web.builders.cells:draw_deck_columns",
        "deck_trips": "digitalearth.web.builders.bigdata:draw_deck_trips",
        "streamlines": "digitalearth.web.builders.flow:draw_streamlines",
        "extrusion": "digitalearth.web.builders.threed:draw_extruded_polygons",
        # The surfaces of a 3-D city model, coloured by what they are: not a footprint raised (`extrusion`), and not
        # a textured glTF file (`model`).
        "buildings": "digitalearth.web.builders.threed:draw_buildings",
        "basemap": "digitalearth.web.decoration.decoration:draw_tiles",
        "terrain": "digitalearth.web.builders.threed:draw_terrain",
        "point_cloud": "digitalearth.web.builders.threed:draw_point_cloud",
        "model": "digitalearth.web.builders.threed:draw_model",
        # A UGRID mesh's faces as deck.gl polygons, from the rings its builder placed and recorded.
        "mesh": "digitalearth.web.builders.mesh:draw_trimesh",
        # A caller's own MapLibre layer, drawn by the module that holds it.
        "custom:maplibre": "digitalearth.web.core.base:draw_custom",
    },
)
