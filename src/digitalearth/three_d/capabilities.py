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

__all__ = ["CAPABILITIES"]

#: The 3-D tier's declaration. The kinds are the builders `Scene3D` composes, plus `custom:pyvista` for a mesh
#: or volume a caller builds and hands to `add_mesh`/`add_volume` (#293). The schemes are the shared
#: classifier's, which every tier cuts its classes with, so one `scheme`/`k` pair paints the same classes here
#: as on a static map (contract C4).
CAPABILITIES = Capabilities(
    backend="3d",
    kinds=frozenset(
        {
            "terrain",
            "point_cloud",
            "points",
            "polygons",
            "choropleth",
            # An unstructured UGRID mesh drawn as one PyVista surface — the mesh's own faces (pyramids'
            # `fan_triangles`), flat-filled because a bare `Mesh2d` has no value table, with optional relief
            # from `node_z` (#546). The unstructured counterpart of `terrain`, and the 3-D sibling of the
            # static `tripcolor` and the interactive/web `trimesh`. Declaring it here is what adds `"3d"` to
            # the derived `MESH_BACKENDS` the mesh gate reads.
            "mesh",
            "volume",
            "isosurface",
            # A vertical cross-section cut through a 3-D field along a transect line, drawn by
            # `cross_section()` with `DataSet.slice_along_line` (PV7). The volume stays unseen; what is drawn is
            # the "curtain" where the transect cuts the field, coloured by it — a bathymetry/geology section or
            # an atmospheric profile. The transect comes as coordinates or a pyramids `FeatureCollection` line.
            "cross_section",
            "vectors",
            "extrusion",
            # 3-D building surfaces (LOD2 city models) handed over as Polygon-Z features by
            # `pyramids-citymodels`; triangulated per face and drawn as a mesh by `buildings()` (A7). Distinct
            # from `extrusion`, which raises a flat 2-D footprint — this draws geometry that is already 3-D.
            "buildings",
            # A textured glTF / GLB model (CityGML / CityJSON exported by `pyramids-citymodels`'
            # `to_gltf(materials=True)`), imported through VTK's glTF importer by `import_gltf()` with its PBR
            # materials and textures intact (CM-8). The textured counterpart of `buildings`, which draws the
            # appearance-less `FeatureCollection`: a glTF model's source is its file path, so the layer
            # round-trips through a bundle. Distinct from `custom:pyvista`, a caller mesh held in memory.
            "gltf",
            "lines",
            "streamlines",
            "raster",
            # A globe draws its own shoreline onto the sphere — `globe(data)` records one by default — so the
            # tier draws this kind even though it has no standalone coastline builder (review M6).
            "coastlines",
            # A great-circle (geodesic) polyline on the globe sphere, drawn by `geodesic_line()` with
            # `geovista.geodesic.line` — the curved companion to the flat reference lines, for flight paths or
            # region frames. A no-source overlay kind like `coastlines`.
            "geodesic_line",
            # Point markers draped on the globe sphere, drawn by `globe_points()` with
            # `geovista.Transform.from_points` — the sphere analogue of the flat point layers.
            "globe_points",
            # Base imagery (Natural-Earth / Blue-Marble textures) draped on a sphere under the globe field,
            # added by `globe(imagery=)` — a textured backdrop built with `Transform.from_1d` + computed UVs.
            "globe_base",
            # An unstructured UGRID mesh or a curvilinear 2-D-coordinate grid draped on the globe sphere, by
            # `globe_mesh()` (`Transform.from_unstructured`) and `globe_curvilinear()` (`Transform.from_2d`).
            "globe_mesh",
            # Natural-Earth coastlines/borders drawn as reference lines in a non-globe scene (TD-5b, #205),
            # through `coastlines()`/`borders()` on the decoration mixin.
            "reference_lines",
            # Natural-Earth land/ocean/lakes drawn as hole-aware polygon fills in a non-globe scene — the
            # fill half of TD-5b/#205, unblocked by cleopatra 0.42.0's `natural_earth_polygons` (#384),
            # through `land()`/`ocean()`/`lakes()` on the decoration mixin.
            "reference_fill",
            # A string placed at a coordinate (#203). It is a layer rather than furniture for the same reason
            # it is one on the interactive and web tiers: it is drawn where the data is, not in a corner.
            "text",
            # Web-map tiles draped on the ground plane as an underlay (#294 follow-up). The tiles are read
            # through cleopatra (image I/O, never GIS) and draped as a textured z=0 plane, the same way
            # `terrain(texture=)` drapes imagery onto relief. It used to be declared absent; the tier draws it
            # now, so it is a kind here and gone from `absent`.
            "basemap",
            # A latitude/longitude grid drawn across the framed extent and labelled along its edges
            # (#490). A layer rather than furniture for the same reason `text` is: it is
            # drawn where the data is, reprojected into the display CRS through pyramids, not pinned to a
            # corner of the window.
            "graticule",
            # Two rasters encoded as one colour from an n×n matrix (#492).
            # The class/colour maths is engine-neutral (`base/bivariate.py`); this tier drapes the RGBA image
            # on a ground plane, so it is a drawn kind like `basemap`, not a feature.
            "bivariate",
            # A set of placed labels, each with a filled halo and occlusion handling (#491).
            # The plural, styled companion to `text`: a layer, drawn where the data is and reprojected into
            # the display CRS, not corner furniture.
            "labels",
            "custom:pyvista",
        }
    ),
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
        # `coastline_overlay` used to be declared absent ("a flat scene has none to trace"); TD-5b built it.
        # `coastlines()`/`borders()` now draw Natural-Earth reference lines in a non-globe scene (the
        # `reference_lines` kind above), so the overlay is a feature of the tier rather than a gap.
        # `domain`, `basemap`, `scale_bar`, `north_arrow` and `attribution` were all declared absent until the
        # #294 follow-up built them; they are declared above now (the first four as features, `basemap` as a
        # kind) and so are gone from here — "we decided against it" became "the tier does it".
        "navigation": "the render window pans, zooms and rotates with the mouse rather than with buttons",
        "fullscreen": "the render window is resized by the window manager, not by a control in the scene",
        "layer_switcher": "layers are switched by id through the scene's own API rather than from a panel",
        "time_slider": "frames over time are rendered by record() rather than scrubbed in the window",
        "measure": "PyVista's own measurement widget is the tier's answer, and is not part of a figure",
    },
)
