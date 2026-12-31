"""What the matplotlib tier can draw, declared as data (U-1, #294; the static seam's part of #303).

The last tier to say so in its own words. Until now its answer lived in `api.py`, as one hand-written row of
six keyword names — the only row left after the other three tiers declared theirs — and everything beyond
those six was a refusal raised wherever the builder happened to reach it.

This is the tier's own declaration, readable without importing matplotlib. `api.py` derives the
`"matplotlib"` row of :data:`~digitalearth.api.BACKEND_CAPABILITIES` from it, and it answers the same six
keywords it answered before: `crs`, `kind`, `domain`, `basemap`, `coastlines`, `colorbar`.

Two fields are worth reading twice, because they are where this tier differs most from the other three:

- **`channels` is two names.** `opacity` and `size` are the two
  :data:`~digitalearth.static.render.compat.STATIC_STYLE_SCHEMA` declares, and `data_driven` is empty: the
  flat keywords cleopatra's glyphs take carry a *constant*, so a channel driven by a field has to be resolved
  to values by the builder — which :func:`~digitalearth.static.render.compat.fold_symbology` reports as
  unsupported rather than pretends to do.
- **`export_vector` is this tier's alone.** A matplotlib figure is written as PDF, SVG or EPS. The
  interactive and web tiers draw onto a canvas and say so in their own `absent` — "a vector export is the
  static tier's" and "a PDF of it would be a screenshot in a wrapper". The 3-D tier names it **neither**
  way: it declares `export_image` and `export_html` and leaves `export_vector` out of both `features` and
  `absent`, so (measured) `supports("export_vector")` is `False`, `reason("export_vector")` is `None`, and
  only `require` speaks — `CapabilityError: ... needs 'export_vector', which backend='3d' does not
  support`. An unlisted name is a refusal without an explanation, not a declared one.
- **`custom:matplotlib` is declared**, as each other tier declares its own engine's custom kind: an
  artist a caller hands to :meth:`~digitalearth.static.core.scene.Scene._add_layer` is described, held, and
  drawn back from that description. Drawing straight onto ``Map.ax`` is still the escape hatch, and is
  still outside the description by design (D-3) — the figure never hears about it.

**Unlike the other three tiers, this module does not promise an engine-free import.** `three_d`,
`web` and `interactive` keep their declaration readable without pyvista, maplibre or holoviews,
because each of those is an optional extra and `api.py` has to answer for a backend nobody installed.
matplotlib is a core dependency, and `digitalearth.static` imports `Map` eagerly, so importing this
module loads it. There is nothing to defer: a caller who can import `digitalearth` at all already has
matplotlib (#294).
"""

from digitalearth.base.capabilities import Capabilities

__all__ = ["CAPABILITIES"]

#: The static tier's declaration. The kinds are the builders `Map` composes — the registry's own
#: descriptions name them (`raster` is "static field", `flow` is "static sankey") — and the schemes are the
#: shared classifier's, so one `scheme`/`k` pair paints the same classes here as on every other tier
#: (contract C4). `categorical` is among them for the vector glyphs; cleopatra's `ArrayGlyph` refuses it,
#: since a raster's cells are a continuous field rather than nominal labels.
CAPABILITIES = Capabilities(
    backend="static",
    kinds=frozenset(
        {
            "raster",
            "mesh",
            "rgb",
            "contours",
            "filled_contours",
            "vectors",
            "streamlines",
            "points",
            "polygons",
            "choropleth",
            "unstructured",
            "heatmap",
            "lines",
            "flow",
            "text",
            "labels",
            "graticule",
            "basemap",
            "coastlines",
            "borders",
            "land",
            "ocean",
            "lakes",
            "rivers",
            "states",
            "urban_areas",
            "cities",
            "nightshade",
            "tissot",
            "custom:matplotlib",
        }
    ),
    channels=frozenset({"opacity", "size"}),
    data_driven=frozenset(),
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
            "domain",
            "coastline_overlay",
            "raster_renderer",
            "colorbar",
            "legend",
            "animation",
            "export_image",
            "export_vector",
            "scale_bar",
            "north_arrow",
            # points(shade=True): aggregate a large point cloud into a density image (PAR-H3), via datashader
            # (a core dependency).
            "density_shading",
            # polygons(scheme="greedy"). Not one of the schemes: those cut a column into classes, on every tier.
            "greedy_colors",
        }
    ),
    absent={
        "tooltip": (
            "nothing follows the pointer: a saved figure is a picture, and on a live canvas the gesture this "
            "tier delivers is a click, not a hover — `Scene.on_pick` reports the layer a click landed on "
            "and its data coordinates, which a caller prints or annotates themselves. A value is otherwise "
            "read from the colorbar or printed into the cell"
        ),
        "label_collision": (
            "matplotlib draws every label it is given, wherever it lands; there is no collision index to ask "
            "which ones overlap, so `labels` takes no allow_overlap= and a crowded column is thinned by "
            "filtering the features before drawing them. MapLibre's symbol layer is where that decision is "
            "made for the tier that has one: the web tier's `labels` takes an `allow_overlap=` of its own "
            "(False by default) and hands it straight to `text-allow-overlap`"
        ),
        "height": (
            "an axes is flat; a layer raised by a column is the 3-D tier's extrusion or the web tier's"
        ),
        "export_html": (
            "the figure is written as an image, not as a page; an HTML export is every other tier's — "
            "interactive, web and 3-D all declare `export_html` as a feature, and this is the only tier "
            "that does not"
        ),
        "layer_switcher": (
            "the tier draws no control onto the figure for a reader to toggle: visibility is set from code, "
            "with `set_visible` before or between draws, and a live canvas can do that from a "
            "`Scene.on_pick` callback — but the switch itself is a widget the interactive and web tiers' "
            "engines provide and this one does not. The 3-D tier has none either, and gives its own reason: "
            "its layers are switched by id through the scene's API rather than from a panel"
        ),
        "time_slider": (
            "a sequence over time is written out as an animation here rather than scrubbed, which is what "
            "`animate` is"
        ),
        "navigation": "there is no viewport to pan: the extent is set by `set_bounds` before drawing",
        "fullscreen": "a saved image has no screen to fill; its size is the figure's",
        "measure": "there is no pointer to measure with; a distance is drawn as a layer of its own",
        "attribution": (
            "a credit is text placed on the figure — `text` or `stamp` — rather than a control the tier draws"
        ),
    },
)
