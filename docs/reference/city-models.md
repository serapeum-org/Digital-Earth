# 3-D city models (CityGML / CityJSON / 3D Tiles)

Digital-Earth visualizes semantic 3-D city models — buildings with real roofs, façades and ground. It does
**not** decode the exchange formats itself: the upstream [`pyramids-citymodels`](https://github.com/serapeum-org/pyramids-citymodels)
driver reads CityGML / CityJSON / 3D Tiles and flattens them to an ordinary pyramids
`FeatureCollection`, which Digital-Earth consumes like any other vector input. `pyramids-citymodels` is **not a
runtime dependency** of this package — install it (it registers through pyramids' `vector_drivers` entry point)
and `FeatureCollection.read_file("city.gml")` resolves to it.

```python
import pyramids  # noqa: F401
from pyramids.feature import FeatureCollection

fc = FeatureCollection.read_file("building.city.json")  # pyramids-citymodels must be installed
```

!!! note "What reaches the `FeatureCollection` (and what does not)"
    `pyramids-citymodels` flattens only **areal** geometry — `MultiSurface`, `CompositeSurface`, `Solid`,
    `MultiSolid`, `CompositeSolid` — into the `FeatureCollection`. Point, line and *instanced*
    (geometry-template) city objects — much vegetation, street furniture and some transport — are **dropped
    during the flatten** (with a warning you will not see once you hold the `FeatureCollection`), so they never
    reach `buildings()` and a mixed model draws only its areal surfaces. To see those objects, use the
    **textured export** (`Scene3D.import_gltf` / `WebMap.tiles_3d` / `gltf`, below), which carries the model's
    full geometry. The `FeatureCollection` also carries **no appearance** — textures live only on the export
    (see *Textured models*).

There are two ways to draw the result, suited to two different needs.

## Semantic surfaces — colour by surface type

### Desktop — `Scene3D.buildings`

The semantic-surfaces `FeatureCollection` is one row per boundary surface, carrying a `surface_type` column
(`RoofSurface` / `WallSurface` / `GroundSurface` / …) and `Polygon Z` geometry. `Scene3D.buildings()`
triangulates those surfaces into a mesh and, because the column is present, colours each surface by it
categorically out of the box:

```python
from digitalearth.three_d import Scene3D

Scene3D().buildings(fc).show()               # roofs, walls and ground read apart
Scene3D().buildings(fc, column="height").show()   # or colour by any attribute, like extruded_polygons
Scene3D().buildings(fc, color="tan").show()       # or a flat colour (explicit color wins)
```

`quickmap(fc, backend="3d")` recognises a 3-D city model (its `Polygon Z` surfaces) and routes it to
`buildings()` automatically, rather than re-extruding a flat footprint. A 2-D footprint `FeatureCollection`
instead extrudes by height through `extruded_polygons()`.

!!! note "No standard palette"
    CityGML/CityJSON define no standard colour for `surface_type`, so the default roof/wall/ground palette is
    Digital-Earth's own; override it with `column=` / `scheme=` / `cmap=` or a flat `color=`.

See the runnable example: **3-D → City models** (`docs/examples/threed/20_city_models.ipynb`).

### Browser — `WebMap.buildings`

`WebMap.buildings()` is the browser sibling: it triangulates the same `Polygon Z` surfaces into one **true-3-D**
deck.gl `SimpleMeshLayer` (roofs, walls and ground with their real geometry, not a flat footprint) and colours
each surface by `surface_type` out of the box. The vertices are reprojected to lon/lat through pyramids and
placed in a deck.gl `METER_OFFSETS` frame anchored at the model's centroid, so the model sits on the basemap.

```python
from digitalearth.web import WebMap

WebMap().buildings(fc).show()                     # surfaces colour apart by surface_type
WebMap().buildings(fc, column="lod").show()       # or by another categorical column
WebMap().buildings(fc, color=[200, 180, 150, 255]).show()  # or a flat deck RGBA / name / hex
```

This draws the *semantic* surfaces (no textures — the `FeatureCollection` carries none). For a *textured*
browser view, stream the glTF / 3D-Tiles export with `tiles_3d()` / `gltf()` (below).

!!! note "Picking a surface — desktop vs. browser"
    On the desktop tier a click resolves to a surface's attributes directly: `Scene3D.surface_attributes(cell)`
    / `Scene3D.pick_surfaces(callback)` map a picked face back to its `surface_type` / `city_object_id`. In the
    browser the model is one deck.gl `SimpleMeshLayer`, which deck picks as a **single unit**, so the library's
    default pick does not resolve an individual surface. The `buildings` layer still carries the data a custom
    per-primitive-picking handler needs — each surface's attributes in `_surfaceAttributes`, and the surface each
    vertex belongs to in `_vertexSurface` — so wiring a `getPickingInfo` that uses them is left to the embedding
    page.

### Colour by level of detail (`lod`)

Every semantic surface carries a `lod` column — the **level of detail** it was read at (LoD1 is a block
model, LoD2 adds real roof shapes). Because `buildings()` colours by any categorical column, `column="lod"`
draws the surfaces coloured by their LOD:

```python
Scene3D().buildings(city, column="lod", scheme="categorical").show()   # desktop
WebMap().buildings(city, column="lod").show()                          # browser (string column → categorical)
```

One subtlety from the upstream driver: `pyramids-citymodels` selects a **single** LOD per read — the one you
ask for (`FeatureCollection.read_file(path, lod="2")`), else the highest present — so one read gives a `lod`
column of a single value. To *compare* levels, read each and concatenate them (ordinary pandas, not a GIS
operation), then colour the combined collection:

```python
import pandas as pd

city = pd.concat(
    [FeatureCollection.read_file(path, lod=level) for level in ("1", "2")],
    ignore_index=True,
)
Scene3D().buildings(city, column="lod", scheme="categorical").show()
city[city["lod"] == "2"]   # isolate one level with plain row-selection — no filter method needed
```

Worked examples: *City models by level of detail (LOD)* in the 3-D gallery (reads a real multi-LOD CityJSON),
and its web and interactive siblings (the interactive tier draws a 2-D plan coloured by `lod`, since it has no
3-D mesh). `scheme="categorical"` is the desktop default's scheme; the web `buildings()` has no `scheme`
argument and colours a string column categorically on its own.

## Textured models — from the glTF / 3D-Tiles export

Textures and materials are **not** carried on the `FeatureCollection` — `pyramids-citymodels` drops appearance
on the flatten path and surfaces it only through its *mesh writers* (`to_gltf(materials=True)`, 3D-Tiles export).
So a *textured* city view reads that export, not the `FeatureCollection`. There are two ways to draw it.

### Desktop — `Scene3D.import_gltf` (textured, offline)

`Scene3D.import_gltf(path)` imports a `.gltf` / `.glb` model through VTK's glTF importer, which keeps each
surface's PBR material and texture — where `buildings(fc)` draws the appearance-less `FeatureCollection` flat.
It is a first-class layer: its source is the file path, so it is in `layer_ids`, hides and removes by id, and
(because the source is a path, not an in-memory mesh) **round-trips through a scene bundle**.

```python
from digitalearth.three_d import Scene3D

# pyramids-citymodels exports the textured geometry upstream:
#   model.to_gltf("city.glb", materials=True)

scene = Scene3D()
scene.import_gltf("city.glb").show()        # roofs/façades with their real materials and textures
```

!!! note "glTF carries appearance; the FeatureCollection does not"
    Use `import_gltf` when you want the model's **textures**; use `buildings(fc)` when you want to **colour the
    semantic surfaces yourself** (by `surface_type` or an attribute). `pyvista.read(gltf)` is not the route —
    it returns geometry only and drops the materials.

### Browser — `WebMap.tiles_3d` / `gltf` (textured, streamed at scale)

`pyramids-citymodels` writes the tileset / model upstream, and the web tier streams it — the full
producer → consumer chain:

```python
from digitalearth.web import WebMap

# producer (upstream, pyramids-citymodels):
#   model.to_3dtiles("city_tiles/")             # an OGC 3D Tiles tileset (tileset.json + tiles)
#   model.to_gltf("city.glb", materials=True)   # or a single textured glTF / GLB

WebMap().tiles_3d("https://example.com/city_tiles/tileset.json").show()   # deck.gl Tile3DLayer (OGC 3D Tiles)
WebMap().gltf("city.glb", lng=4.9, lat=52.4).show()                       # deck.gl ScenegraphLayer
```

Prefer **3D Tiles** for large models and for the `crs=None` convex-hull case that `buildings()` renders only
crudely: the tileset streams level-of-detail tiles, so a whole city renders at scale without loading every
surface at once; a single `gltf()` suits one textured building. This mirrors the mainstream pipeline (CesiumJS /
deck.gl rendering 3D Tiles produced by tools such as `py3dtilers`).

`gltf()` puts a model that is in a file into the page, with the files it refers to, so the page can be sent on by
itself. A tileset is many files, which the browser fetches as it needs them: serve its folder and give `tiles_3d()` the
address.

!!! note "A model without a material"
    deck.gl does not draw a surface that has no material. `gltf()` gives such surfaces a plain white one when the model
    is in a file; a model it reads from a web address needs materials of its own.

See the runnable example: **Web → Textured city models** (`docs/examples/web/city_models_textured.ipynb`), which
renders a bundled glTF export offline with `gltf()`.

## 2-D plan maps — static & interactive

Sometimes a flat **plan** is what you want: a footprint map coloured by what each object is, not a 3-D scene.
Both 2-D tiers — matplotlib (`static`) and HoloViz (`interactive`) — already draw categorical choropleths, so a
city model maps there through the generic `choropleth()`. The one wrinkle: a semantic city `FeatureCollection`
is `Polygon Z`, and the 2-D tiers plot the XY plane, so **drop the height first** with geopandas `force_2d()`
(the 3-D tiers keep it; the 2-D tiers would otherwise reject the 3-D vertices):

```python
plan = fc.set_geometry(fc.geometry.force_2d())   # Polygon Z -> 2-D footprint

from digitalearth.static import Map
Map().choropleth(plan, column="city_object_type", scheme="categorical").show()   # matplotlib plan

from digitalearth.interactive import InteractiveMap
InteractiveMap().choropleth(plan, "city_object_type", scheme="categorical").render()  # HoloViz plan
```

Runnable examples: **City models in 2-D** (`docs/examples/city_models_2d.ipynb`, static) and
(`docs/examples/interactive/city_models_2d.ipynb`, interactive).

## Which path?

| Need | Path |
| --- | --- |
| Inspect/colour semantic surfaces, offline, in a desktop scene | `Scene3D.buildings(fc)` (FC path) |
| Colour semantic surfaces in a browser (untextured, true 3-D) | `WebMap.buildings(fc)` (FC path) |
| One call, any 3-D city FeatureCollection | `quickmap(fc, backend="3d")` |
| A flat 2-D plan coloured by object type | `force_2d()` then `.choropleth(scheme="categorical")` (2-D tiers) |
| Textured buildings, offline, in a desktop scene | `Scene3D.import_gltf(path)` (glTF export) |
| Textured buildings in a browser, streamed at scale | `WebMap.tiles_3d(url)` / `gltf(url)` (3D-Tiles / glTF) |

The `FeatureCollection` is the *semantic/analysis* surface; the glTF / tiles exports are the *textured
visualization* surface — drawn offline with `import_gltf` or streamed in a browser with the `web` tier.
