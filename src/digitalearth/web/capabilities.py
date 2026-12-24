"""What the web tier can draw, declared as data (U-1, #294).

The tier answered this in as many places as there were questions: `api.py` held the `quickmap` keywords it
honours, `WebMap(crs=)` refused anything but EPSG:4326 in its own words, and whether a builder existed was
something a caller found out by calling it. This module is the tier's own answer, readable without importing
MapLibre, so a dispatcher can consult it before it decides which backend to build.

The `absent` half is where the web tier differs most from the others. It pans and zooms, so there is no extent
to set; its colour key is a builder that takes content rather than a toggle; and the u/v vector-field and
streamline renderings the matplotlib tier offers have no MapLibre equivalent, which is a decision about what
this tier is for rather than a gap somebody has yet to fill. A UGRID mesh's own faces, by contrast, are drawn
here — as a deck.gl polygon overlay, through the `mesh` kind (#547).

**One capability here is conditional, and stays a tier check.** `display_crs` is declared — every layer is
drawn in one CRS the caller may name — but the only value this tier accepts is EPSG:4326
(:data:`~digitalearth.web.core.base.DISPLAY_CRS`), because MapLibre places a GeoJSON source and an image source
by lon/lat degrees and reads anything else as degrees anyway. A `Capabilities` answers by name, not by value,
so it cannot say "yes, but only 4326"; :meth:`~digitalearth.web.core.base.WebMapBase._validate_display_crs` says
it instead, and is named here so the two are read together.
"""

from digitalearth.base.capabilities import Capabilities

__all__ = ["CAPABILITIES"]

#: The web tier's declaration. The kinds are the builders `WebMap` composes, plus `custom:maplibre` for a layer
#: a caller builds and hands to `add_layer` (#293). The furniture is the tier's controls and its time slider,
#: declared under the names #292 registers them with.
CAPABILITIES = Capabilities(
    backend="web",
    kinds=frozenset(
        {
            "raster",
            "rgb",
            "hillshade",
            "image_overlay",
            "video_overlay",
            "contours",
            "filled_contours",
            "points",
            "lines",
            "polygons",
            "choropleth",
            "bivariate_choropleth",
            "feature_charts",
            "labels",
            "vector_tiles",
            "heatmap",
            "clusters",
            "deck_scatter",
            "deck_polygons",
            "deck_arc",
            "deck_hexbin",
            "deck_grid",
            "deck_cells",
            "deck_columns",
            "deck_trips",
            "point_cloud",
            "gaussian_splats",
            "extrusion",
            # Semantic 3-D city-model surfaces (Polygon Z, from pyramids-citymodels) as a deck.gl
            # SimpleMeshLayer — the browser sibling of the 3-D tier's `buildings`, coloured by `surface_type`
            # (CM-6). Distinct from `extrusion` (a flat footprint raised) and `model` (a textured glTF URL).
            "buildings",
            "terrain",
            "model",
            # A UGRID mesh's triangulated faces, drawn as a deck.gl polygon overlay — the web sibling of the
            # static tripcolor and interactive trimesh renders (#547).
            "mesh",
            "text",
            "graticule",
            "nightshade",
            "basemap",
            "custom:maplibre",
        }
    ),
    channels=frozenset(
        {"color", "opacity", "size", "width", "height", "text", "tooltip"}
    ),
    data_driven=frozenset({"color", "height", "size", "text", "width"}),
    schemes=frozenset(
        {
            "categorical",
            "quantiles",
            "equal_interval",
            "natural_breaks",
            "fisher_jenks",
            "percentiles",
            "std_mean",
            # Added in cleopatra 0.47.0; cut by the shared classifier, declared on every tier (C4).
            "boxplot",
            "headtail_breaks",
            "maximum_breaks",
            "pretty_breaks",
            "jenks_caspall",
            "jenks_caspall_forced",
            "maxp",
        }
    ),
    features=frozenset(
        {
            "display_crs",
            "legend",
            "animation",
            "export_image",
            "export_html",
            "navigation",
            "scale_bar",
            "fullscreen",
            "layer_switcher",
            "time_slider",
            "measure",
            # WB-15: a MapTiler-backed place-search box (`DecorationMixin.geocoder`). The control ships in
            # py-maplibregl 0.3.6 but was never exposed; it is keyed, and the caller supplies the key.
            "geocoder",
            "attribution",
            # WB-14: the remaining py-maplibregl controls the tier never exposed — the viewer-locate button,
            # the flat/globe toggle, and the 3-D-terrain toggle over a DEM source.
            "geolocate",
            "globe_control",
            "terrain_control",
            "cursor_position",
            "panel",
            # The tier's colour key: `colorbar()` selects a layer's classification and `legend()` draws it.
            # It was listed as absent, on the grounds that the key is a builder rather than a toggle — but
            # the method exists and `quickmap(colorbar=...)` reaches it, so "not here" was untrue (M19).
            "colorbar",
        }
    ),
    absent={
        "domain": "a web map pans and zooms, so it is framed by a centre and a zoom rather than by a region",
        "raster_renderer": (
            "a raster is drawn as an image and contours are their own builder, so there is no choice of "
            "renderer to make on top of one"
        ),
        "coastline_overlay": (
            "the tier draws coastlines and borders as Natural-Earth overlay layers through coastlines() and "
            "borders(); what is absent is the quickmap(coastlines=True) overlay kwarg, whose cross-tier wiring "
            "is tracked in #398"
        ),
        "vectors": "MapLibre has no arrow glyph; a u/v field is drawn on the static or interactive tier",
        "streamlines": "there is no streamline primitive to trace a field with in a browser",
        "unstructured": (
            "a scattered point collection has no MapLibre layer type to triangulate into, so a Delaunay "
            "mesh of points goes to the static tier; a UGRID mesh's own faces are drawn through the 'mesh' "
            "kind"
        ),
        "north_arrow": (
            "the navigation control's compass already shows the bearing, and turns the map back to north when "
            "it is clicked"
        ),
        "export_vector": (
            "a page is a raster canvas, so its layers cannot be written as lines; save_print() writes a PDF with a "
            "picture of the map"
        ),
    },
)
