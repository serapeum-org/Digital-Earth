"""The layer kinds the interactive tier draws, and the function that draws each of their recipes.

One table answers every question the tier is asked about its kinds: which it declares
(:mod:`digitalearth.interactive.capabilities`), which it draws
(:data:`~digitalearth.interactive.render.renderer.DRAWN_KINDS`), which it keeps instead
(:data:`~digitalearth.interactive.render.renderer.KEPT_KINDS`), what draws a layer
(:func:`~digitalearth.interactive.render.renderer.drawer_for`) and which recipe a layer another tier described is drawn
with (:func:`~digitalearth.interactive.render.renderer.retarget_via`). A new kind is one row.

**The table is keyed by kind and then by recipe.** The kind vocabulary is shared with every other tier and names
*what* a layer is, so it cannot say which builder made it. Each builder records that under `via`, and that is the
second key.

The functions are named and not imported, so the declaration can be read without loading a builder.
"""

from digitalearth.base.custom import custom_kind
from digitalearth.base.registry import DrawerTable

__all__ = ["TABLE"]

#: A frame of geometry: points, paths or filled shapes, as the kind says.
_GEOMETRY = "digitalearth.interactive.builders.vector:draw_vector"

#: Segments or rectangles, from the coordinates of their ends or corners.
_COORDS = "digitalearth.interactive.builders.vector:draw_box_coords"

#: One u/v field, drawn with the glyph its recipe names.
_UV_FIELD = "digitalearth.interactive.builders.vector:draw_uv_field"

#: Contour lines, or the areas between them.
_CONTOURS = "digitalearth.interactive.builders.raster:draw_contours"

#: A Natural-Earth reference layer. The kind says which.
_REFERENCE = "digitalearth.interactive.decoration.decoration:draw_natural_earth"

#: What this tier draws, and the one kind it keeps.
TABLE = DrawerTable(
    "interactive",
    recipes={
        "graticule": {
            "graticule": "digitalearth.interactive.view.projection:draw_graticule"
        },
        "text": {"text": "digitalearth.interactive.decoration.decoration:draw_text"},
        "coastlines": {
            "coastlines": "digitalearth.interactive.decoration.decoration:draw_coastlines"
        },
        "points": {
            "geometry": _GEOMETRY,
            "footprint": "digitalearth.interactive.builders.sizes:draw_footprint",
            "datashade": "digitalearth.interactive.builders.bigdata:draw_datashade",
        },
        "lines": {
            "geometry": _GEOMETRY,
            "trajectory": "digitalearth.interactive.builders.bigdata:draw_trajectory",
            "tracks": "digitalearth.interactive.builders.tracks:draw_tracks",
        },
        "polygons": {"geometry": _GEOMETRY},
        "segments": {"coords": _COORDS},
        "rectangles": {"coords": _COORDS},
        "choropleth": {"geometry": _GEOMETRY},
        "raster": {
            "image": "digitalearth.interactive.builders.raster:draw_image",
            "large_image": "digitalearth.interactive.builders.raster:draw_large_image",
            "rasterize": "digitalearth.interactive.builders.bigdata:draw_rasterize",
            "timecube": "digitalearth.interactive.temporal.temporal:draw_timecube",
            "class_stack": "digitalearth.interactive.builders.raster:draw_class_raster",
        },
        "rgb": {"rgb": "digitalearth.interactive.builders.raster:draw_rgb"},
        "mesh": {"quadmesh": "digitalearth.interactive.builders.raster:draw_quadmesh"},
        "contours": {"contours": _CONTOURS},
        "filled_contours": {"contours": _CONTOURS},
        # Two ways to draw one density, told apart by the recipe rather than by two invented kinds.
        "heatmap": {
            "hexbin": "digitalearth.interactive.builders.vector:draw_hexbin",
            "kde": "digitalearth.interactive.builders.vector:draw_kde",
        },
        "flow": {"graph": "digitalearth.interactive.builders.vector:draw_graph"},
        # Arrows and wind barbs are one u/v field drawn with two glyphs.
        "vectors": {"vectorfield": _UV_FIELD, "barbs": _UV_FIELD},
        "streamlines": {"streamlines": _UV_FIELD},
        "unstructured": {
            "trimesh": "digitalearth.interactive.builders.mesh:draw_trimesh"
        },
        "basemap": {
            "tiles": "digitalearth.interactive.decoration.decoration:draw_tiles"
        },
        "labels": {
            "labels": "digitalearth.interactive.decoration.decoration:draw_labels"
        },
        "land": {"natural_earth": _REFERENCE},
        "ocean": {"natural_earth": _REFERENCE},
        "borders": {"natural_earth": _REFERENCE},
        "states": {"natural_earth": _REFERENCE},
        "rivers": {"natural_earth": _REFERENCE},
        "lakes": {"natural_earth": _REFERENCE},
        "reference": {
            "reference": "digitalearth.interactive.decoration.decoration:draw_reference"
        },
        "nightshade": {
            "solar": "digitalearth.interactive.decoration.decoration:draw_nightshade"
        },
        "tissot": {
            "solar": "digitalearth.interactive.decoration.decoration:draw_tissot"
        },
    },
    # What a bare `points`, `lines`, `field` or `vectorfield` records. `heatmap` has no entry on purpose: whether a
    # density is `hexbin` or `kde` is the caller's judgement, so a foreign one is refused rather than guessed.
    canonical={
        "points": "geometry",
        "lines": "geometry",
        "raster": "image",
        "vectors": "vectorfield",
    },
    kept={
        custom_kind("holoviews"): (
            "a caller's own element, drawn by being kept: add_layer() holds no description to rebuild it "
            "from"
        ),
    },
)
