"""The layer kinds the static tier draws, and the function that draws each of their recipes.

One table answers every question the tier is asked about its kinds: which it declares
(:mod:`digitalearth.static.capabilities`), which it draws (:data:`~digitalearth.static.render.renderer.DRAWN_KINDS`),
what draws a layer (:func:`~digitalearth.static.render.renderer.drawer_for`) and which recipe a layer another tier
described is drawn with (:func:`~digitalearth.static.render.renderer.retarget_via`). A new kind is one row.

**The table is keyed by kind and then by recipe.** The kind vocabulary is shared with every other tier and names
*what* a layer is, so it cannot say which builder made it. Each builder records that under `via`, and that is the
second key.

The functions are named and not imported, so the declaration can be read without loading a builder.
"""

from digitalearth.base.registry import DrawerTable

__all__ = ["TABLE"]

#: A band drawn as an image, as cells, or as contours: the kind says which.
_FIELD = "digitalearth.static.builders.raster:draw_field"

#: One u/v field, drawn with the glyph its recipe names.
_UV_FIELD = "digitalearth.static.builders.vector:draw_uv_field"

#: Values on a triangulation, drawn the way the recipe names.
_TRIANGLES = "digitalearth.static.builders.vector:draw_tri"

#: A Natural-Earth reference layer. Its recipe is the dataset's own name, which is not always the kind's.
_REFERENCE = "digitalearth.static.builders.decoration:draw_natural_earth"

#: What this tier draws.
TABLE = DrawerTable(
    "static",
    recipes={
        "raster": {"imshow": _FIELD},
        # `Map.block`. It is a kind of its own and not a second recipe of `raster`.
        "mesh": {"pcolormesh": _FIELD},
        "contours": {"contour": _FIELD},
        "filled_contours": {"contourf": _FIELD},
        "rgb": {
            "rgb_composite": "digitalearth.static.builders.raster:draw_rgb_composite",
            "hsv_composite": "digitalearth.static.builders.raster:draw_hsv_composite",
        },
        "points": {
            "scatter": "digitalearth.static.builders.vector:draw_scatter",
            # A shape on the ground around each point instead of a marker.
            "footprint": "digitalearth.static.builders.vector:draw_footprint",
            "grid_points": "digitalearth.static.builders.vector:draw_grid_points",
            # shade=True aggregates the points into a density image instead of drawing markers.
            "shade": "digitalearth.static.builders.vector:draw_shaded_points",
        },
        # What makes a polygon layer a choropleth is that its polygons carry values, not where the polygons came
        # from. `greedy` is the exception: its colours only tell neighbours apart.
        "choropleth": {
            "grid_cells": "digitalearth.static.builders.vector:draw_grid_cells",
            "choropleth": "digitalearth.static.builders.vector:draw_choropleth",
            "greedy": "digitalearth.static.builders.vector:draw_greedy",
            "voronoi": "digitalearth.static.builders.vector:draw_voronoi",
            "cartogram": "digitalearth.static.builders.vector:draw_cartogram",
            "quadtree": "digitalearth.static.builders.vector:draw_quadtree",
            "hexbin": "digitalearth.static.builders.vector:draw_hexbin",
        },
        # Drawn without values: an outline-only layer is `polygons`.
        "polygons": {
            "shapes": "digitalearth.static.builders.vector:draw_shapes",
            "voronoi": "digitalearth.static.builders.vector:draw_voronoi",
            "cartogram": "digitalearth.static.builders.vector:draw_cartogram",
        },
        # Arrows and wind barbs are one u/v field drawn with two glyphs; a streamplot integrates that field into
        # flow lines, which is a layer of its own.
        "vectors": {"quiver": _UV_FIELD, "barbs": _UV_FIELD},
        "streamlines": {"streamplot": _UV_FIELD},
        "unstructured": {
            "tricontour": _TRIANGLES,
            "tricontourf": _TRIANGLES,
            "tripcolor": _TRIANGLES,
        },
        "heatmap": {"kde": "digitalearth.static.builders.vector:draw_kde"},
        "lines": {"lines": "digitalearth.static.builders.vector:draw_lines"},
        "flow": {"sankey": "digitalearth.static.builders.vector:draw_sankey"},
        "text": {
            "text": "digitalearth.static.builders.decoration:draw_text",
            "annotate": "digitalearth.static.builders.decoration:draw_annotate",
        },
        # One string at one coordinate is `text`; one string per feature, read from a column, is its own kind, and
        # its drawer is in the vector module, because the coordinates come from the geometry.
        "labels": {"labels": "digitalearth.static.builders.vector:draw_labels"},
        "graticule": {
            "graticule": "digitalearth.static.builders.projection:draw_graticule"
        },
        "basemap": {"basemap": "digitalearth.static.builders.decoration:draw_basemap"},
        "coastlines": {"coastline": _REFERENCE},
        "borders": {"borders": _REFERENCE},
        "land": {"land": _REFERENCE},
        "ocean": {"ocean": _REFERENCE},
        "lakes": {"lakes": _REFERENCE},
        "rivers": {"rivers": _REFERENCE},
        "states": {"states": _REFERENCE},
        "urban_areas": {"urban_areas": _REFERENCE},
        "cities": {"populated_places": _REFERENCE},
        "nightshade": {
            "nightshade": "digitalearth.static.builders.decoration:draw_nightshade"
        },
        "tissot": {"tissot": "digitalearth.static.builders.decoration:draw_tissot"},
        # The caller's own artist. Declared and drawn like any other kind, as each other tier declares its engine's
        # custom layers. What it cannot be is rebuilt, which is why the scene holds the object.
        "custom:matplotlib": {
            "custom": "digitalearth.static.render.renderer:draw_custom"
        },
    },
    # The plain recipe of each kind drawn more than one way: the one a bare `field`, `points` or `choropleth`
    # records. It is read only for a layer whose `via` this tier does not have.
    canonical={
        "rgb": "rgb_composite",
        "points": "scatter",
        "choropleth": "choropleth",
        "polygons": "shapes",
        "vectors": "quiver",
        "unstructured": "tricontour",
        "text": "text",
    },
)
