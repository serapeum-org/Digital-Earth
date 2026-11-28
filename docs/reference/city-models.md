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

There are two ways to draw the result, suited to two different needs.

## Semantic surfaces — the desktop `3d` tier (`Scene3D.buildings`)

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

## Textured models — the `web` tier (3D Tiles / glTF)

Textures and materials are **not** carried on the `FeatureCollection` — `pyramids-citymodels` drops appearance
on the flatten path and surfaces it only through its *mesh writers* (`to_gltf(materials=True)`, 3D-Tiles export).
So a *textured* city view is an export-then-stream pipeline, which the `web` tier already renders with no extra
code:

```python
from digitalearth.web import WebMap

# pyramids-citymodels exports the textured geometry upstream:
#   model.to_gltf("city.glb", materials=True)   # or its 3D-Tiles writer -> tileset.json

WebMap().tiles_3d("https://example.org/tileset.json").show()   # deck.gl Tile3DLayer (OGC 3D Tiles / Cesium)
WebMap().gltf("https://example.org/city.glb", lng=4.9, lat=52.4).show()  # deck.gl ScenegraphLayer
```

This mirrors the mainstream pipeline (CesiumJS / deck.gl rendering 3D Tiles produced by tools such as
`py3dtilers`). `tiles_3d()` / `gltf()` stream a **remote** asset, so they are not exercised by the hermetic
headless test.

## Which path?

| Need | Path |
| --- | --- |
| Inspect/colour semantic surfaces, offline, in a desktop scene | `Scene3D.buildings(fc)` (FC path) |
| One call, any 3-D city FeatureCollection | `quickmap(fc, backend="3d")` |
| Textured buildings in a browser, streamed at scale | `WebMap.tiles_3d(url)` / `gltf(url)` (3D-Tiles / glTF) |

The `FeatureCollection` is the *semantic/analysis* surface; the mesh/tiles exports are the *textured
visualization* surface.
