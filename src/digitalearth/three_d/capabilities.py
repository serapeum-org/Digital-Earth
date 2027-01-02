"""What the 3-D tier can draw, declared as data (U-1, #294).

`api.py` knew one thing about this tier — which `quickmap` keywords it honours — and everything else was
answered by trying: a builder either existed or it did not, a keyword either reached PyVista or raised. This
module is the tier's own answer, readable without importing PyVista, so a dispatcher can consult it before it
decides which backend to build.

Read it as a list of decisions rather than a list of methods. `absent` is the interesting half: a 3-D scene has
no extent to frame and no tile basemap, and that is a property of drawing in a camera's view rather than a gap
somebody has yet to fill. What is simply not built yet is in neither half, because "we decided not to" and "not
yet" are different answers and only the tier can tell them apart. Text at a coordinate was in neither half and
is now a declared kind (#203); the scalar bar and the keyed list were in neither either, and order 24 has built
both — so `colorbar` and `legend` are declared **features** here and are no longer in `contract.PENDING`
(:mod:`digitalearth.three_d.legends.legend`).
"""

from digitalearth.base.capabilities import Capabilities
from digitalearth.three_d.render.kinds import KINDS

__all__ = ["CAPABILITIES"]

#: The 3-D tier's declaration. The kinds are the builders `Scene3D` composes, plus `custom:pyvista` for a mesh
#: or volume a caller builds and hands to `add_mesh`/`add_volume` (#293). The schemes are the shared
#: classifier's, which every tier cuts its classes with, so one `scheme`/`k` pair paints the same classes here
#: as on a static map (contract C4).
CAPABILITIES = Capabilities(
    backend="3d",
    kinds=frozenset(KINDS),
    channels=frozenset({"color", "opacity", "size", "height"}),
    data_driven=frozenset({"color", "height"}),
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
            "colorbar",
            # "a keyed list of classes", which order 24 built: a classified layer's classes are drawn as
            # PyVista's own legend box, derived from the `Scale` the layer was painted with. `colorbar` was
            # already here on the strength of the scalar bar PyVista draws for a scalar layer; the two are
            # now both real methods as well as declared features (:mod:`digitalearth.three_d.legends.legend`).
            "legend",
            "animation",
            "export_image",
            "export_html",
            # Vector export (`export_vector()` / `save("scene.svg")`) through VTK's GL2PS writer (#494).
            # SVG/PDF/EPS/PS/TEX; a high-resolution raster master is `screenshot(scale=N)`.
            # Textured surfaces embed as raster insets, and EXR is not offered (VTK writes 8-bit rasters).
            "export_vector",
            # The map can be framed to a named region or a bbox: `domain()` sets the camera to frame that
            # extent rather than leaving the view to whatever the data happened to fit (#294 follow-up). It
            # used to be declared absent ("framed by its camera, not an extent"); framing the camera *to* an
            # extent is how that reconciles, which is what region framing does too.
            "domain",
            # A ground-distance scale bar (`scale_bar()`), drawn as VTK's legend-scale ruler. Honest only
            # under a parallel (orthographic) projection — where one screen distance is one ground distance
            # everywhere — so the method turns parallel projection on, and says so.
            "scale_bar",
            # A camera-aware north arrow (`north_arrow()`): an orientation-marker arrow pointing along the
            # display CRS's north, placed in a corner and turning with the camera, so it reads correctly from
            # any viewpoint. The companion to `orientation_axes`, for the one direction a map most wants named.
            "north_arrow",
            # A data/tile credit line (`attribution()`), drawn in a corner like the title's subtitle. The old
            # reason ("a caller writes one beside the image") was under-building; the tier draws it now.
            "attribution",
            # Directional sun (`sun(azimuth, elevation)`) plus cast shadows (`shadows()`) and ambient
            # occlusion (`ambient_occlusion()`) — rasterization-grade relief shading (#493).
            # Drawn view state, re-applied on each plotter like the camera; not path tracing (VTK is a
            # rasterizer), which stays out of scope.
            "lighting",
            # The whole scene saved to a versioned zip and opened back (`save_bundle()`/`open_bundle()`) —
            # a reloadable scene bundle (#495). Stores the figure description plus the drawn decoration; a
            # layer drawn from a path or URL round-trips, an in-memory source or a caller mesh is refused.
            "scene_bundle",
            # Order-independent transparency via VTK's depth-peeling pass (`transparency()`, PV2). Drawn view
            # state like `lighting`, re-applied on each plotter so overlapping translucent surfaces (volume,
            # isosurface, extrusion, draped basemap) blend in depth order rather than draw order.
            "order_independent_transparency",
            # Camera focal depth via VTK's depth-of-field pass (`depth_of_field()`, PV9). Drawn view state.
            "depth_of_field",
            # Stereoscopic rendering via VTK's stereo render (`stereo()`, PV10) — anaglyph glasses or a headset.
            # Drawn view state, re-applied on each plotter.
            "stereo",
            # Image-based lighting from an environment map (`environment()`, PV1): an equirectangular image is
            # draped as the scene's environment so the PBR glTF surfaces reflect it. Drawn view state, read
            # through the tier's image I/O (never GIS), re-applied on each plotter.
            "environment_lighting",
        }
    ),
    absent={
        "raster_renderer": (
            "a raster becomes a surface, a volume or a globe here — which one is the builder that was called, "
            "not a rendering choice on top of one"
        ),
        # The scene draws the lines: `coastlines()`/`borders()` add Natural-Earth reference lines to a
        # non-globe scene (the `reference_lines` kind above, TD-5b), and a globe traces its own. What this
        # entry answers for is the `coastlines=True` keyword of `quickmap`, which is the one thing that asks
        # for `coastline_overlay` and which is not wired to either. Listed in neither half, the keyword was
        # refused with no reason at all; declared as a feature it would be accepted and then dropped, since
        # nothing passes it on. So it is absent, and the reason says what to call.
        "coastline_overlay": (
            "a scene draws coastlines and borders as Natural-Earth reference lines through coastlines() and "
            "borders(), and a globe traces its own shoreline. What is absent is the quickmap(coastlines=True) "
            "keyword, which is wired to neither: call coastlines() on the scene quickmap returns"
        ),
        # `domain`, `basemap`, `scale_bar`, `north_arrow` and `attribution` were all declared absent until the
        # #294 follow-up built them; they are declared above now (the first four as features, `basemap` as a
        # kind) and so are gone from here — "we decided against it" became "the tier does it".
        "navigation": "the render window pans, zooms and rotates with the mouse rather than with buttons",
        "fullscreen": "the render window is resized by the window manager, not by a control in the scene",
        "layer_switcher": "layers are switched by id through the scene's own API rather than from a panel",
        "time_slider": "frames over time are rendered by record() rather than scrubbed in the window",
    },
)
