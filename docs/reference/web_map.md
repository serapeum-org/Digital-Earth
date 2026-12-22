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
main layer. `remove_layer` takes the whole group; the layer switcher toggles only that main layer, because that is
what py-maplibregl's control does.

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

A small raster plotted **without** `TileRoute` is inlined as a `data:` URI rather than tiled, so it is not
affected and opens from `file://` directly.

## Time series

`timeslider(collection)` gives a notebook an `ipywidgets` slider. A **saved** page has no kernel, so it gets a
step picker instead — the steps are labelled with the times you passed, because those labels become the layer
ids. `save("out.gif")` writes the steps as an animation, which needs a headless browser (Playwright or
Selenium); that is deliberately not part of `digitalearth[web]`. The method behind that suffix is
`save_animation(path, fps=...)`.

## How this tier spells a few things

Three keywords are worth naming, because the word alone does not say which of two sizes it means: a marker's
visual size is `size=`, a label's font size is `text_size=`, and a frame rate is `fps=` — frames per second,
not seconds per frame. `padding` on `set_bounds` is a number of **screen pixels** here, where the two 2-D
tiers pad by a fraction of the frame's own span; a page is framed in pixels, so that is the only padding that
means anything on it.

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
        - cells
        - columns
        - gridbin
