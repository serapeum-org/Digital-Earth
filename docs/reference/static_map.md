# Maps (matplotlib)

`Map` is the default backend's host: a matplotlib figure with a display CRS, one axes, and a list of layers it
can re-order, hide and replace after they are drawn.

```python
from digitalearth import Map

m = Map(crs=3857)
m.field(dataset, cmap="terrain")
m.points(stations, name="obs")
m.lines(rivers, column="discharge", width=1.5)
m.coastlines()
m.colorbar()
m.save("map.png")
```

`colorbar()` with no argument keys **the most recent layer that is coloured by a value** — a coastline, a
basemap or a text label added after the data cannot take the key. Name a layer (`colorbar("obs")`) to key that
one instead, and `colorbars()` keys every layer that has a key to show. The request is recorded on the layer,
so the bar moves, hides and disappears with it.

Every input is reprojected to the display CRS through **pyramids** and drawn on a plain axes — there is no
Cartopy, because the projection is applied to the *data* rather than to the axes. The rendering itself is
**cleopatra**'s: each builder assembles a glyph and hands the styling keywords straight to it, which is why
`cmap`, `levels`, `figsize` and the `cbar_*` family are documented there rather than here.

## What this tier is for

Scientific field rendering and anything that has to come back as a file: rasters, contours, unstructured
meshes, vector and flow fields, KDE, ensemble series and animations. It is the one tier installed without an
extra, which is all that distinguishes it: `digitalearth.interactive`, `digitalearth.web` and
`digitalearth.three_d` are peers, answering to the same method names wherever they can draw the same thing,
and each owns what the others have no primitive for.

## The layer list

A builder returns the artist it drew and records a layer beside it, addressed by the `name=` you gave it (or a
generated id). `layer_ids` lists them in draw order, and `move_layer`, `remove_layer`, `replace_layer` and
`set_visible` work on that list afterwards, so a figure can be rearranged without being rebuilt. Layers sit in
bands — `underlay`, `reference`, `data`, `overlay` — and a later call cannot slip under an earlier band, so a
basemap stays under the data and a label stays over it however the calls were ordered.

`figure_spec` is the whole figure as a value: its panels, their layers, the view each is drawn in and the
furniture anchored to them. That description is what the other tiers read back, and it is the reason a layer
records its recipe (`via`) rather than the method that drew it.

## What `field` accepts

A pyramids `Dataset`, a path or URL to a raster — and a **bare 2-D NumPy array**, for the "just show me this
grid" case. Such a layer is not georeferenced: it is placed at its own indices, nothing is reprojected, and no
georeferenced layer may share the figure with it (a basemap, a coastline and a reprojected raster are all in
the display CRS, so mixing them is refused rather than drawn with one of them as an invisible speck). Nodata in
a bare array is a masked array, since there is no sidecar to carry a `no_data_value`. Anything else is refused
by name, saying what the call takes.

## The domain the ramp spans

`robust=True` clips the colour limits to the 2nd and 98th percentile of the band, xarray-style, so a single
outlier stops flattening the rest of the field.

`center=` states the value a **diverging** scale is built around — zero for an anomaly, a difference or a
trend, and whatever the reference is otherwise. The limits are symmetrised on it, so one unit of departure is
one step of colour on either side, and the ramp becomes a diverging one centred there: its lightest colour
lands on the centre and the two arms darken away from it. `color_scale="midpoint", midpoint=` is the other
spelling, and a different request — it keeps the data's own asymmetric limits and moves the colour centre
instead. Both get the diverging ramp.

```python
m.field(anomaly, center=0, robust=True)
m.field(anomaly, color_scale="midpoint", midpoint=0)   # asymmetric limits, colour centred on zero
```

The ramp is only substituted where no colormap was named: `cmap=` is always what draws. And the centre has to
be **inside** the data — a ramp centred outside it draws every value in one arm, which is worse than the
sequential ramp it would replace — so for a centre the band does not straddle the *diverging ramp* is
declined, the resolved colormap is kept, and the decline is logged at `WARNING` naming the centre and the
range it measured.

Only the ramp is declined. `center=` is cleopatra's own keyword and it symmetrises the colour limits whether
the band straddles the centre or not, so an off-band centre still widens the colour domain to reach it:
measured, a band running `12` to `88` drawn with `center=0` goes through limits `(-88.0, 88.0)` instead of
`(12.0, 88.0)`, leaving the data in the top 43% of the ramp. The `color_scale="midpoint", midpoint=`
spelling has no such effect — it keeps the data's own limits — so an off-band centre there costs nothing but
the ramp. Either way the remedy the warning names is the same: move the centre inside the data, or drop it.

## The colours a ramp cannot place

Three values fall outside a colour ramp, and a field render takes a colour for each: `missing=` for a cell with
no value, `under=` for a value below `vmin` and `over=` for one above `vmax`. They are stated on the call and
folded onto the layer's colormap, so they also reach the figure's description — the layer's colour `Scale`
carries them, so a backend that read them back could colour the same values the same way. None does yet: the
static style schema declares `missing`/`over`/`under` and the interactive one declares none of the three, so the
round trip that works today is this tier reading back its own figure.

```python
m.field(dataset, vmin=0, vmax=100, missing="#cccccc", under="#0000ff", over="#ff0000")
```

Stating one is **opt-in and leaves the rest alone**. Without `missing=` a nodata cell keeps matplotlib's default
— fully transparent, so the gap shows through — and without `over=` a clipped value keeps the ramp's own end
colour, which is why a field clipped at `vmax` reads the same as one that really peaks there. A colormap you
built yourself keeps the extremes it already carried; only the ones named in the call are restated.

## Small multiples on one scale

`facet(stack)` draws a raster stack — a multi-band `Dataset`, a `DatasetCollection` or a list of frames — as
one panel per frame, and resolves the colour scale **once over the whole stack**: the frames are warped into
the display CRS and measured together, so every panel colours one value the same way, and a named `scheme` is
cut into one set of class edges for all of them. `col_wrap` folds the row, `col`/`labels` title the panels, and
one colorbar spans them. Each panel is an ordinary `Map`, returned for further drawing.

```python
from digitalearth.static import facet

fig, maps = facet(monthly_rain, crs=4326, col="month", labels=months, col_wrap=4, cbar_label="mm")
for m in maps:
    m.coastlines()
fig.savefig("rain.png")
```

::: digitalearth.static.panels.figure.facet
    options:
      heading_level: 3

## Hatching a mask

`contours(..., filled=True, hatches=[...])` gives each band between `levels` a hatch pattern, and `fill=False`
leaves the bands uncoloured so only the hatching draws — the usual way to mark a significance or uncertainty
mask over another field without spending its colours. `legend()` on such a layer keys the bands it marks by
their pattern; `hatch_color=` colours the strokes on the map and in the key alike.

`labels=` names the bands `levels=` declares — one label per band, the same count as `hatches=` — and the
labels of the bands the map does not mark are dropped alongside their rows. The count therefore comes from the
call and not from the raster, so a `labels=` written against one reading of the field keeps working when the
data stops reaching a band (or starts reaching another).

```python
m.field(trend, cmap="RdBu_r")
m.contours(p_value, levels=[0, 0.05, 1], filled=True, hatches=["///", ""], fill=False, name="sig")
m.legend("sig", labels=["p < 0.05", "not significant"])  # two declared bands; only the hatched one is keyed
```

A layer that marks none of its bands — every pattern empty, or every hatched band past where the data reaches
— has no rows to key, so `legend()` draws nothing rather than an empty framed box, and logs
`legend(): layer 'sig' marks none of its 4 hatched bands, …` at `WARNING`. The guide is still recorded on the
layer, so the figure says what was asked for.

## Points at their size on the ground

`points(size=6)` is the size of a marker, which stays the same however large the area is. A sampling radius or the
area an instrument sees has a size in metres instead, and `size=` takes that as well:

```python
from digitalearth import GroundEllipse, GroundRadius, GroundRectangle

m.points(gauges, size=GroundRadius(5_000), color="red")                 # 5 km around each gauge
m.points(gauges, size=GroundRadius("reach_m"), column="flow")           # a radius per gauge, from a column
m.points(soundings, size=GroundEllipse(15_000, 5_000, bearing=45))      # 30 by 10 km, to the north-east
m.points(scenes, size=GroundRectangle(185_000, 180_000, bearing=12))    # a satellite scene
```

pyramids works out the shapes on the ellipsoid, so a circle of 5 km is drawn larger on a Web Mercator map near the
poles than at the equator, as the land under it is. One over the 180th meridian stays in one piece, and one that a
globe hides or cuts is left out. The shapes are half see-through unless `opacity=` says otherwise.

::: digitalearth.base.ground
    options:
      heading_level: 3
      members:
        - GroundRadius
        - GroundEllipse
        - GroundRectangle

## Neighbours in different colours

A map of regions often needs no more than to tell them apart. `polygons(regions, scheme="greedy")` fills them so
that no two neighbours have the same colour, without a column. The colours mean nothing else, so there is no legend.

```python
m.polygons(regions, scheme="greedy", cmap="Set2", edgecolor="white")
```

Neighbours are areas that touch, along an edge or at a corner. Two areas whose borders overlap, even by a sliver, do
not count as neighbours and can get the same colour, which is common in borders that were digitised one by one.

## Overlays computed from the globe itself

`nightshade(when)` shades the night side of the day/night terminator at one instant, and `tissot()` draws
Tissot's indicatrices — circles of one ground radius, shown as the projection distorts them. cleopatra computes
both in lon/lat (`cleopatra.basemap.solar`) and they are projected into the display CRS through pyramids, so a
Web Mercator map shows the polar night reaching the pole and the indicatrices swelling toward it. On a globe
the night side is filled only where it faces the viewer, and a circle on the far side is left out.

```python
from datetime import datetime, timezone

m = Map(crs=3857)
m.nightshade(datetime(2026, 6, 21, 12, tzinfo=timezone.utc), alpha=0.3)
m.nightshade("2026-06-21T12:00:00", refraction=-6.0, alpha=0.15)  # civil twilight
m.tissot(edgecolor="crimson")                                      # a world grid of 500 km circles
```

::: digitalearth.static.map.Map
    options:
      inherited_members: true
      members:
        - field
        - contours
        - pcolormesh
        - block
        - rgb_composite
        - points
        - grid_points
        - grid_cells
        - lines
        - polygons
        - choropleth
        - hexbin
        - quiver
        - streamplot
        - labels
        - set_bounds
        - set_domain
        - graticule
        - basemap
        - coastlines
        - nightshade
        - tissot
        - colorbar
        - legend
        - layer_ids
        - move_layer
        - remove_layer
        - replace_layer
        - set_visible
        - animate
        - figure_spec
        - viewport
        - save
        - show
        - close
