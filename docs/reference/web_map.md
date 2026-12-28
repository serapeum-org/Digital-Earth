# Web maps

`WebMap` renders pyramids rasters and vectors as MapLibre GL JS / deck.gl layers and exports the result as one
self-contained HTML page.

```python
from digitalearth.web import WebMap

(
    WebMap()
    .basemap()
    .choropleth(gdf, column="pop", name="Population")
    .legend(title="People per km²")
    .layer_control()
    .set_title("Population, 2024", subtitle="Source: CBS")
    .save("map.html")
)
```

The map frames itself on the data you gave it, so there is no `center`/`zoom` to work out by hand — pass them
only when you want a view of your own.

## What this tier is for

Thematic maps, 3-D layers, contours, and sharing the result as one file. It is deliberately **not** a peer of
the static tier for scientific field rendering: vector/flow fields, unstructured meshes and KDE have no native
MapLibre primitive and live in `digitalearth.static` and `digitalearth.interactive`.

## Naming layers, and why the name matters

py-maplibregl's layer switcher has no separate label: its JavaScript captions each row with the layer's **id**
and reads that same string back to toggle it. So a `name=` you pass becomes the layer's id, and that is what a
viewer reads in the switcher:

```python
WebMap().basemap().choropleth(gdf, column="pop", name="Population").layer_control()
# the switcher shows: Population
```

Without a name a layer gets a generated id (`fill-4`), which is what the switcher would then show. A repeated
name is suffixed (`Population-2`) because two layers cannot share a MapLibre id. `WebMap.layer_ids` lists them,
and `remove_layer(id)` drops one.

The big-data path works the same way: past `big_data_threshold` features, `points`/`polygons` render a deck.gl
layer rather than one MapLibre style layer per feature, but the layer still owns a tree slot, so `name=` and
`visible=` are honoured and `WebMap.layer_ids`/`remove_layer`/`set_visible`/`move_layer` all reach it like any
other layer. (`tiles_3d`, whose tileset streams from a URL, is the one deck builder still off the tree.)

## Drawing order

Layers sit in three bands, and a later call cannot slip under an earlier band:

1. **basemaps** — `basemap()`, `tiles()` (`add_underlay`)
2. **reference** — `graticule()` (`add_reference`)
3. **data** — everything else (`add_layer`)

Within a band, layers keep the order you added them in. That is why `.basemap().graticule()` works: a
reference grid belongs over the ground and under the data, which neither end of a flat list can express.

A builder that draws several MapLibre layers — `cluster` (bubbles, counts, loose points), `graticule`
(lines, degree labels) and `lines(arrows=True)` (lines, arrowheads) — appears once in `layer_ids`, under its
main layer. `remove_layer` takes the whole group, and one row of the layer switcher hides it all.

`group("Roads", ["motorways", "tracks"])` lists layers together under one box in the switcher, and
`layer_control(controls=["visibility", "opacity"])` gives every row a slider that dims its layer. Shaded relief has no
opacity, so its row gets none.

## Showing what a feature is

`popup()` answers a click and `tooltip()` a hover. Name a column for its bare value, or describe it with
`DetailField` for a label, a number or date format, a link or an image:

```python
from digitalearth.web import DetailField, WebMap

fields = [
    DetailField("flow", label="Flow", kind="number", digits=0, suffix=" m³/s"),
    DetailField("page", label="Station page", kind="link"),
]
WebMap().points(gauges, name="gauges").popup(fields, title="name").highlight("gauges")
```

- A deck.gl layer answers a hover only, so `popup()` refuses it and `tooltip()` works.
- Vector tiles need `fields=`, because the map cannot list the attributes inside a tile.
- `highlight()` outlines the feature under the cursor. It leaves the layer's own colours alone.

## Clicks, the view, and values

In a notebook, `on_click(callback)` calls you with the longitude and latitude, and `on_view_change(callback)` with
the new view after each move. `current_view()` answers the same question once, and is `None` until the map has been
on screen. What a callback prints goes to the notebook's log, so write to an `ipywidgets.Output`:

```python
import ipywidgets

out = ipywidgets.Output()
m = WebMap().field(flow, name="flow")

@out.capture(clear_output=True)
def show(lon, lat):
    print(m.value_at(lon, lat))

m.on_click(show)
```

`value_at()` reads the raster itself, in its own units and at its own resolution, and not the picture on the map. It
needs no notebook. A saved page has no Python behind it, so callbacks do not run there; `cursor_position()`,
`highlight()`, popups and tooltips do.

## Filtering and selecting

A viewer can filter a layer by any of its columns, on a saved page too:

```python
m = WebMap().points(wells, name="wells")
m.filter_control("wells", "depth", label="Depth (m)")  # numbers and dates: two sliders
m.filter_control("wells", "use")  # names: boxes to tick
```

A feature has to meet every control, and the layer's own `filter()`. One without a value stays until the viewer uses
the control.

`selectable("wells")` lets the viewer select features: a click selects, Shift or Ctrl adds and takes away, and
dragging with Shift held selects what the box touches. In a notebook `selected_features()` returns the rows of your
own data, and `on_select(callback)` calls you with their row numbers. `features_within("wells")` returns those the
shapes drawn with `measure()` touch, for any layer drawn from a table. To draw an area, press the tool, click each
corner, and click twice on the last one. Dragging still moves the map.

`filter_control()` and `selectable()` need the features in the page. A layer that deck.gl draws, clusters, an image and
vector tiles are refused; pass `big=False` to keep a large layer out of deck.gl. `selectable()` also refuses labels,
heat maps and extruded polygons, which it cannot outline.

## A table and charts beside the map

```python
m = WebMap().points(wells, name="wells")
m.attribute_table("wells", ["name", "depth"])
m.linked_chart("wells", "depth", bins=8)  # numbers: by range
m.linked_chart("wells", "use", position="top-right")  # names: one bar each
```

All of them follow the map, on a saved page too. The table lists the features the map shows now: a click on a row
selects the feature on the map, and one selected on the map is marked in the table. The coloured part of a bar counts
what the map shows, and the grey part the whole layer. A click on a bar filters the layer to it.

## Live data

`follow("buses", "https://example.org/buses.geojson", every=10)` keeps a layer up to date from an address that serves
GeoJSON. The page reads it itself, so a saved page stays live with no Python behind it. The layer keeps the colours it
was drawn with, so start it with features that have the same columns.

In a notebook, `set_data()` replaces a layer's data from Python, from any source `pyramids` reads.

## Several maps together

`panels(first, second, cols=2)` shows maps side by side and `swipe(before, after)` puts one over the other with a
divider to drag. Both show themselves in a notebook and write one page with `save()`. The maps move together there
as well, and open where the first one does. The page plays their `trips()`, but one `tour()` only, because maps that
move together have one camera.

```python
from digitalearth.web import WebMap, swipe

swipe(WebMap().field(before), WebMap().field(after)).save("change.html")
```

## Sharing a page safely

- **A keyed basemap puts its credential in the saved HTML.** See [Keyed basemaps](basemaps.md) — treat such a
  file as a secret.
- **Values from your data are escaped** before they reach the legend, the title, a popup or a tooltip, so a
  hostile attribute in a downloaded shapefile cannot inject markup into the page you share.

## Open a tiled-raster page over HTTP, not by double-clicking it

A raster rendered with `tiles=TileRoute(...)` writes its pixels as a folder of `{z}/{x}/{y}.png` tile images
beside the page, and MapLibre fetches those tiles with a background request (`XMLHttpRequest`). Browsers block
that kind of request when a page is opened as a local file (a `file://` URL), so **double-clicking the saved
HTML shows the basemap and legend but no raster** — every tile is refused before it loads. This is browser
security, not a rendering bug.

Serve the page over HTTP instead, which is how it is normally viewed anyway — a notebook in Jupyter/JupyterLab,
the docs site, or a one-liner for a saved file:

```bash
python -m http.server --directory <folder with the .html and its tile folder>
# then open http://localhost:8000/<page>.html
```

`TileRoute("cog", path)` writes one Cloud Optimized GeoTIFF instead of a folder, and the page reads parts of it.
That needs a server that sends parts of a file, which `python -m http.server` does not do; most web servers and
object stores do.

### A raster that is already on a server

`cog(url)` draws a Cloud Optimized GeoTIFF from its address, without copying it. The page fetches only the parts it
shows, so its size does not matter:

```python
WebMap().cog("https://example.org/dem.tif", cmap="terrain", rescale=(0, 3000)).colorbar()
```

A file of three or four byte bands is drawn as the picture it is, and any other by its first band; `bands=` chooses.
`rescale` is in the values the file stands for, also when it stores them packed with a scale and an offset.

The file has to be in Web Mercator, because the page does not reproject, and its server has to let other sites read
it (CORS). When the page cannot read the file, the map says so in its corner.

A small raster plotted **without** `TileRoute` is inlined as a `data:` URI rather than tiled, so it is not
affected and opens from `file://` directly.

## Wind and currents

```python
WebMap().field(speed).streamlines(u, v, color=(255, 255, 255))
```

`streamlines(u, v)` lets particles drift through a field, given as the speed to the east and to the north in metres per
second. They move by themselves, in a notebook as on a saved page, and need no `play()`. `band=(1, 22)` takes the two
from one file. A longer `duration` follows a particle further, which makes it look faster. A figure with a flow cannot
be written down yet, because a layer names one source and this one has two.

## Large tables and large files

- `deck_scatter()` and `deck_polygons()` draw on the graphics card. From 5,000 features on the page gets their
  coordinates as numbers instead of text, with only the columns a `tooltip()` shows. A page of 200,000 points is 4 MB.
- `density_contours(points, cell_size=, levels=)` draws lines, or bands with `filled=True`, where points lie close
  together. `weight="people", aggregate="sum"` adds up a column instead of counting.
- `zarr(store, variable)` draws a variable of a Zarr store, in a folder or on a server.
- `point_cloud(path)` draws a LAS, LAZ or COPC file or an EPT folder, coloured by `value_column=`, by the colours the
  scanner gave the points, or in one `color`. For a file on a server, install `pointclouds[cloud]`.

The page gets a coarse copy of a store or a point cloud: at most 1,024 cells across, or `max_points` points. In a
running notebook, Python reads the part in view again each time the map comes to rest, and sends it. A saved page has no
Python behind it and keeps the coarse copy. The file is read again when a stored figure is opened, so it has to be where
it was.

## Time series

`timeslider(collection)` gives a notebook an `ipywidgets` slider. A **saved** page has no kernel, so it gets a
step picker instead — the steps are labelled with the times you passed, because those labels become the layer
ids. `save("out.gif")` writes the steps as an animation, which needs a headless browser (Playwright or
Selenium); that is deliberately not part of `digitalearth[web]`. The method behind that suffix is
`save_animation(path, fps=...)`. `save("out.png")` writes a picture with the same browser. Both work in a notebook.

For features, `mode="window", width=3` shows the last three steps up to the slider's place and `mode="cumulative"`
every step up to it. The slider and a play button are then on the saved page too, and the page holds the features
once however many steps there are.

## Thematic maps

- `bivariate(gdf, "income", "age")` colours polygons by two columns at once, and `bivariate_legend()` explains the
  square of colours.
- `dot_density(areas, ["cattle", "pigs"], per_dot=1000)` draws a dot for every thousand, placed at random in the area
  they were counted in. `legend()` says what a dot stands for.
- `feature_charts(areas, ["cattle", "pigs"], kind="donut")` draws a small ring, pie (`"pie"`) or bars (`"bar"`) on every
  feature.
- `blend("areas", "multiply")` mixes a layer with what lies under it, so a hillshade shows through the colours. The
  other modes are `"screen"` and `"add"`.
- `field(raster, scheme="worldcover")` draws a land-cover raster in the colours it is published in, and `legend()`
  names its classes. The other maps it knows are `nlcd`, `corine`, `igbp` and `dynamic_world`.
- `labels()` takes a `DetailField` for a unit or a number format, and a `LabelPlacement` for text along a line or a
  polygon's edge, or for which labels stay when there is no room for all:

```python
from digitalearth.web import DetailField, LabelPlacement

length = DetailField("km", kind="number", digits=0, suffix=" km")
WebMap().labels(rivers, length, placement=LabelPlacement(along_line=True, priority="km"))
```

## A map on paper

```python
m.save_print("flood.pdf", title="Flood depth", caption="Source: Rhine model, 2026")
```

This writes a page for print with the map, its legends, a scale bar and a north arrow. `paper=` takes `"A0"` to `"A5"`,
`"letter"` or your own size in millimetres, and `dpi=` says how sharp the map is. The map is a picture on the page,
drawn by a headless browser, so this needs Playwright, which is not part of `digitalearth[web]`.

`to_backend(m.figure_spec, "static")` draws the map again with matplotlib, as lines and text. It carries fields, lines,
polygons, choropleths, labels and text, but not every style.

## Styles from and for other programs

`save_style("rivers.qml")` writes how a layer of points, lines or polygons is drawn as QGIS's own style file, and a name
that ends in `.sld` as the open standard map servers read. `LayerStyle.read()` reads either, and its `options()` draw a
table with the colours of the file:

```python
from digitalearth import LayerStyle

style = LayerStyle.read("landuse.sld")
WebMap().choropleth(areas, **style.options(areas))
```

`Map`, the static tier, has the same method. What is exchanged is a colour for each value or range of one column, the
outline, and the width or the size. Rules of another kind, and the styles of rasters, are refused by name.

## A scanned scene

`gaussian_splats(centers, scales, at=(lon, lat))` draws a scan kept as Gaussian splats: soft blobs that together look
like a photograph. The places and the sizes are in metres, east, north and up from `at`; `transform=` turns a scan with
other axes. Give the map a `pitch` to see it from the side. The page carries every splat, about 4 MB for 100,000.

## Small additions

`WebMap(pitch=75)` tilts a map as it opens, and `view()` does it later. Beyond 60 degrees the horizon comes into view,
and `sky()` colours what is above it.

`wms(url, layers)` adds a Web Map Service beneath the data. `nightshade(when)` shades the night side of the world,
and `set_light(when=, place=)` lights a 3-D scene from where the sun is. `video_overlay(urls, corners)` plays a
video on four corners. `panel(html)` puts your own HTML, such as a logo, in a corner. It is put on the page as it
is, so escape text that comes from data.

## How this tier spells a few things

Four keywords are worth naming, because the word alone does not say which of two sizes it means: a marker's
visual size is `size=`, a label's font size is `text_size=`, and a frame rate is `fps=` — frames per second,
not seconds per frame. `padding` on `set_bounds` is a fraction of the frame's own span, as on the two 2-D
tiers, so `0.05` leaves a margin of 5%. `padding_px` is the margin in screen pixels.

::: digitalearth.web.map.WebMap
    options:
      inherited_members: true
      members:
        - set_bounds
        - layer_ids
        - layer_control
        - remove_layer
        - legend
        - set_title
        - text
        - labels
        - graticule
        - contours
        - rgb_composite
        - save_animation
        - layer_style
        - save_style
        - save_print
        - popup
        - tooltip
        - highlight
        - cursor_position
        - on_click
        - on_view_change
        - forget_callback
        - current_view
        - value_at
        - size_legend
        - zoom_range
        - blend
        - cells
        - columns
        - gridbin
        - density_contours
        - streamlines
        - zarr
        - point_cloud
        - cog
        - filter_control
        - selectable
        - attribute_table
        - linked_chart
        - follow
        - on_select
        - selected_features
        - features_within
        - group
        - bivariate
        - bivariate_legend
        - dot_density
        - feature_charts
        - gaussian_splats
        - wms
        - nightshade
        - video_overlay
        - panel

::: digitalearth.web.layout
