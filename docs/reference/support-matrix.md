<!-- This page is generated from each tier's Capabilities declaration. Do not edit it by hand; run
`python -m tests.test_support_matrix` to regenerate it, and tests/test_support_matrix.py fails if it
drifts. -->

# Backend support matrix

What each rendering backend can draw and style, read straight from its `Capabilities`
declaration. `✓` means the backend supports it; `—` means it does not.

The columns are the four rendering tiers, under the names `quickmap` keys on.
`matplotlib` is accepted as an alias of `static`. Through pyramids'
`plot(backend=...)` only `static` reaches this package — `"matplotlib"` there is
pyramids' own cleopatra path; see
[the plot-backend reference](pyramids-plot-backend.md).

## Backends, extras and aliases

Install a tier with `pip install 'digitalearth[<extra>]'`; `static` needs no extra, as
it is carried by the core dependencies. An alias is accepted by `quickmap`,
`to_backend` and the CLI — through pyramids' `plot(backend=...)` only the canonical
names are registered, and `matplotlib` there is pyramids' own cleopatra path rather
than this tier.

| backend | extra | aliases |
| --- | --- | --- |
| `static` | — (core) | `matplotlib`, `mpl` |
| `web` | `web` | `deck`, `deckgl`, `maplibre` |
| `interactive` | `interactive` | `bokeh`, `geoviews`, `holoviews`, `holoviz` |
| `3d` | `3d` | `pyvista`, `three_d`, `vtk` |

What each tier requires — `static`'s are the package's core dependencies, the others
only what their extra adds:

- **static** — `numpy`, `pandas`, `matplotlib`, `geopandas`, `cleopatra`, `xyzservices`, `pyramids-core`, `loguru`,
  `pyyaml`, `datashader`, `numba`
- **web** — `maplibre`, `ipywidgets`, `jupyterlab_widgets`, `anywidget`, `pointclouds`
- **interactive** — `geoviews`, `holoviews`, `hvplot`, `datashader`, `panel`, `cartopy`
- **3d** — `pyvista`, `geovista`, `pointclouds`, `imageio`, `imageio-ffmpeg`

## Layer kinds

| capability | static | web | interactive | 3d |
| --- | --- | --- | --- | --- |
| `basemap` | ✓ | ✓ | ✓ | ✓ |
| `bivariate` | — | — | — | ✓ |
| `bivariate_choropleth` | — | ✓ | — | — |
| `blocks` | — | — | — | ✓ |
| `borders` | ✓ | — | ✓ | — |
| `boreholes` | — | — | — | ✓ |
| `buildings` | — | ✓ | — | ✓ |
| `choropleth` | ✓ | ✓ | ✓ | ✓ |
| `cities` | ✓ | — | — | — |
| `clusters` | — | ✓ | — | — |
| `coastlines` | ✓ | — | ✓ | ✓ |
| `columns` | — | — | — | ✓ |
| `contours` | ✓ | ✓ | ✓ | ✓ |
| `cross_section` | — | — | — | ✓ |
| `curtain` | — | — | — | ✓ |
| `custom:holoviews` | — | — | ✓ | — |
| `custom:maplibre` | — | ✓ | — | — |
| `custom:matplotlib` | ✓ | — | — | — |
| `custom:pyvista` | — | — | — | ✓ |
| `deck_arc` | — | ✓ | — | — |
| `deck_cells` | — | ✓ | — | — |
| `deck_columns` | — | ✓ | — | — |
| `deck_contours` | — | ✓ | — | — |
| `deck_grid` | — | ✓ | — | — |
| `deck_hexbin` | — | ✓ | — | — |
| `deck_polygons` | — | ✓ | — | — |
| `deck_scatter` | — | ✓ | — | — |
| `deck_trips` | — | ✓ | — | — |
| `extrusion` | — | ✓ | — | ✓ |
| `feature_charts` | — | ✓ | — | — |
| `filled_contours` | ✓ | ✓ | ✓ | — |
| `flow` | ✓ | — | ✓ | — |
| `flow_texture` | — | — | — | ✓ |
| `gaussian_splats` | — | ✓ | — | ✓ |
| `geodesic_line` | — | — | — | ✓ |
| `globe_base` | — | — | — | ✓ |
| `globe_mesh` | — | — | — | ✓ |
| `globe_points` | — | — | — | ✓ |
| `gltf` | — | — | — | ✓ |
| `graticule` | ✓ | ✓ | ✓ | ✓ |
| `heatmap` | ✓ | ✓ | ✓ | — |
| `hillshade` | — | ✓ | — | — |
| `image_overlay` | — | ✓ | — | — |
| `isosurface` | — | — | — | ✓ |
| `labels` | ✓ | ✓ | ✓ | ✓ |
| `lakes` | ✓ | — | ✓ | — |
| `land` | ✓ | — | ✓ | — |
| `lines` | ✓ | ✓ | ✓ | ✓ |
| `mesh` | ✓ | ✓ | ✓ | ✓ |
| `model` | — | ✓ | — | — |
| `nightshade` | ✓ | ✓ | ✓ | — |
| `ocean` | ✓ | — | ✓ | — |
| `point_cloud` | — | ✓ | — | ✓ |
| `points` | ✓ | ✓ | ✓ | ✓ |
| `polygons` | ✓ | ✓ | ✓ | ✓ |
| `raster` | ✓ | ✓ | ✓ | ✓ |
| `rectangles` | — | — | ✓ | — |
| `reference` | — | — | ✓ | — |
| `reference_fill` | — | — | — | ✓ |
| `reference_lines` | — | — | — | ✓ |
| `rgb` | ✓ | ✓ | ✓ | — |
| `rivers` | ✓ | — | ✓ | — |
| `segments` | — | — | ✓ | — |
| `slices` | — | — | — | ✓ |
| `states` | ✓ | — | ✓ | — |
| `streamlines` | ✓ | ✓ | ✓ | ✓ |
| `tensors` | — | — | — | ✓ |
| `terrain` | — | ✓ | — | ✓ |
| `text` | ✓ | ✓ | ✓ | ✓ |
| `tissot` | ✓ | — | ✓ | — |
| `trajectories` | — | — | — | ✓ |
| `trips` | — | — | — | ✓ |
| `unstructured` | ✓ | — | ✓ | — |
| `urban_areas` | ✓ | — | — | — |
| `vector_slices` | — | — | — | ✓ |
| `vector_tiles` | — | ✓ | — | — |
| `vectors` | ✓ | — | ✓ | ✓ |
| `video_overlay` | — | ✓ | — | — |
| `volume` | — | — | — | ✓ |

## Encoding channels

| capability | static | web | interactive | 3d |
| --- | --- | --- | --- | --- |
| `color` | — | ✓ | ✓ | ✓ |
| `height` | — | ✓ | — | ✓ |
| `opacity` | ✓ | ✓ | ✓ | ✓ |
| `rotation` | — | — | ✓ | — |
| `size` | ✓ | ✓ | ✓ | ✓ |
| `text` | — | ✓ | — | — |
| `tooltip` | — | ✓ | ✓ | — |
| `width` | — | ✓ | ✓ | — |

## Data-driven channels

| capability | static | web | interactive | 3d |
| --- | --- | --- | --- | --- |
| `color` | — | ✓ | ✓ | ✓ |
| `height` | — | ✓ | — | ✓ |
| `size` | — | ✓ | ✓ | — |
| `text` | — | ✓ | — | — |
| `width` | — | ✓ | — | — |

## Classification schemes

| capability | static | web | interactive | 3d |
| --- | --- | --- | --- | --- |
| `boxplot` | ✓ | ✓ | ✓ | ✓ |
| `categorical` | ✓ | ✓ | ✓ | ✓ |
| `equal_interval` | ✓ | ✓ | ✓ | ✓ |
| `fisher_jenks` | ✓ | ✓ | ✓ | ✓ |
| `headtail_breaks` | ✓ | ✓ | ✓ | ✓ |
| `jenks_caspall` | ✓ | ✓ | ✓ | ✓ |
| `jenks_caspall_forced` | ✓ | ✓ | ✓ | ✓ |
| `maximum_breaks` | ✓ | ✓ | ✓ | ✓ |
| `maxp` | ✓ | ✓ | ✓ | ✓ |
| `natural_breaks` | ✓ | ✓ | ✓ | ✓ |
| `percentiles` | ✓ | ✓ | ✓ | ✓ |
| `pretty_breaks` | ✓ | ✓ | ✓ | ✓ |
| `quantiles` | ✓ | ✓ | ✓ | ✓ |
| `std_mean` | ✓ | ✓ | ✓ | ✓ |

## Features

| capability | static | web | interactive | 3d |
| --- | --- | --- | --- | --- |
| `animation` | ✓ | ✓ | ✓ | ✓ |
| `attribution` | — | ✓ | — | ✓ |
| `coastline_overlay` | ✓ | — | ✓ | — |
| `colorbar` | ✓ | ✓ | ✓ | ✓ |
| `cursor_position` | — | ✓ | — | — |
| `density_shading` | ✓ | — | — | — |
| `depth_of_field` | — | — | — | ✓ |
| `display_crs` | ✓ | ✓ | ✓ | ✓ |
| `domain` | ✓ | — | — | ✓ |
| `environment_lighting` | — | — | — | ✓ |
| `export_html` | — | ✓ | ✓ | ✓ |
| `export_image` | ✓ | ✓ | ✓ | ✓ |
| `export_vector` | ✓ | — | — | ✓ |
| `fullscreen` | — | ✓ | ✓ | — |
| `geocoder` | — | ✓ | ✓ | — |
| `geolocate` | — | ✓ | — | — |
| `globe_control` | — | ✓ | — | — |
| `greedy_colors` | ✓ | — | — | — |
| `layer_switcher` | — | ✓ | ✓ | — |
| `legend` | ✓ | ✓ | ✓ | ✓ |
| `lighting` | — | — | — | ✓ |
| `measure` | — | ✓ | — | — |
| `navigation` | — | ✓ | — | — |
| `north_arrow` | ✓ | — | — | ✓ |
| `order_independent_transparency` | — | — | — | ✓ |
| `panel` | — | ✓ | — | — |
| `raster_renderer` | ✓ | — | ✓ | — |
| `scale_bar` | ✓ | ✓ | ✓ | ✓ |
| `scene_bundle` | — | — | — | ✓ |
| `stereo` | — | — | — | ✓ |
| `terrain_control` | — | ✓ | — | — |
| `time_slider` | — | ✓ | ✓ | — |

## What a backend omits, and why

Some entries here (for example a control a tier has no surface for) are not rows in the tables above: they are
omissions with no positive counterpart on any backend, so they appear only in this section.

### static

- **`attribution`** — a credit is text placed on the figure — `text` or `stamp` — rather than a control the tier
  draws
- **`export_html`** — the figure is written as an image, not as a page; an HTML export is every other tier's —
  interactive, web and 3-D all declare `export_html` as a feature, and this is the only tier that does not
- **`fullscreen`** — a saved image has no screen to fill; its size is the figure's
- **`height`** — an axes is flat; a layer raised by a column is the 3-D tier's extrusion or the web tier's
- **`label_collision`** — matplotlib draws every label it is given, wherever it lands; there is no collision
  index to ask which ones overlap, so `labels` takes no allow_overlap= and a crowded column is thinned by
  filtering the features before drawing them. MapLibre's symbol layer is where that decision is made for the
  tier that has one: the web tier's `labels` takes an `allow_overlap=` of its own (False by default) and hands
  it straight to `text-allow-overlap`
- **`layer_switcher`** — the tier draws no control onto the figure for a reader to toggle: visibility is set
  from code, with `set_visible` before or between draws, and a live canvas can do that from a `Scene.on_pick`
  callback — but the switch itself is a widget the interactive and web tiers' engines provide and this one does
  not. The 3-D tier has none either, and gives its own reason: its layers are switched by id through the scene's
  API rather than from a panel
- **`measure`** — there is no pointer to measure with; a distance is drawn as a layer of its own
- **`navigation`** — there is no viewport to pan: the extent is set by `set_bounds` before drawing
- **`time_slider`** — a sequence over time is written out as an animation here rather than scrubbed, which is
  what `animate` is
- **`tooltip`** — nothing follows the pointer: a saved figure is a picture, and on a live canvas the gesture
  this tier delivers is a click, not a hover — `Scene.on_pick` reports the layer a click landed on and its data
  coordinates, which a caller prints or annotates themselves. A value is otherwise read from the colorbar or
  printed into the cell

### web

- **`coastline_overlay`** — the tier draws coastlines and borders as Natural-Earth overlay layers through
  coastlines() and borders(); what is absent is the quickmap(coastlines=True) overlay kwarg, whose cross-tier
  wiring is tracked in #398
- **`domain`** — a web map pans and zooms, so it is framed by a centre and a zoom rather than by a region
- **`export_vector`** — a page is a raster canvas, so its layers cannot be written as lines; save_print() writes
  a PDF with a picture of the map
- **`north_arrow`** — the navigation control's compass already shows the bearing, and turns the map back to
  north when it is clicked
- **`raster_renderer`** — a raster is drawn as an image and contours are their own builder, so there is no
  choice of renderer to make on top of one
- **`unstructured`** — a scattered point collection has no MapLibre layer type to triangulate into, so a
  Delaunay mesh of points goes to the static tier; a UGRID mesh's own faces are drawn through the 'mesh' kind
- **`vectors`** — MapLibre has no arrow glyph; a u/v field is drawn on the static or interactive tier

### interactive

- **`attribution`** — a tile source's credit is drawn by the tile layer itself, not by a separate control
- **`domain`** — no domain= on the constructor: a region is asked for with set_bounds(), which frames the map on
  a rectangle or on its own data, and the viewer pans on from there
- **`export_vector`** — the figure is a Bokeh canvas; a vector export is the static tier's
- **`height`** — HoloViews has no z-height option: an extrusion is a 3-D or web layer (measured in #298)
- **`measure`** — there is no measurement tool in Bokeh's toolbar; a distance is drawn as a layer
- **`navigation`** — Bokeh's own toolbar pans and zooms, so a second set of buttons would duplicate it
- **`north_arrow`** — a Bokeh frame is drawn north-up, so an arrow would say only what the axes say

### 3d

- **`coastline_overlay`** — a scene draws coastlines and borders as Natural-Earth reference lines through
  coastlines() and borders(), and a globe traces its own shoreline. What is absent is the
  quickmap(coastlines=True) keyword, which is wired to neither: call coastlines() on the scene quickmap returns
- **`fullscreen`** — the render window is resized by the window manager, not by a control in the scene
- **`layer_switcher`** — layers are switched by id through the scene's own API rather than from a panel
- **`navigation`** — the render window pans, zooms and rotates with the mouse rather than with buttons
- **`raster_renderer`** — a raster becomes a surface, a volume or a globe here — which one is the builder that
  was called, not a rendering choice on top of one
- **`time_slider`** — frames over time are rendered by record() rather than scrubbed in the window
