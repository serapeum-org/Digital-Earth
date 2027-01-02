---
name: make-3d-scene
description: >-
  Make a 3D scene of geographic data, as a picture or as a page to turn around in a browser: terrain from an
  elevation raster, buildings or other polygons raised by a height, or points. Use when the user wants a 3D
  view, 3D terrain or relief, or raised buildings. Not for a flat map.
---

# Make a 3D scene

A 3D scene needs the extra `3d` of digitalearth.

- If the `digitalearth` command or module is not found, or the message is `No module named 'pyvista'`, use the
  `install-digitalearth` skill. Do not make the scene with another package instead.
- **Ask first** before you replace a file that exists. `-o` and `save` replace it without a warning.

## 1. Look at the data

```bash
pyramids raster info dem.tif
pyramids vector info buildings.geojson
pyramids vector inspect estimate-utm buildings.geojson
```

`epsg` is the CRS of the scene, unless you name another one. A raster becomes terrain, polygons are raised, and points
stay points. The last command prints a CRS in metres that fits a vector file, which raised polygons need.

## 2. Make the scene

```bash
digitalearth plot dem.tif -o scene.html --backend 3d
```

The page can be turned and zoomed in a browser. For a picture, or for higher relief, use Python:

```python
from pyramids.dataset import Dataset

from digitalearth import quickmap

dem = Dataset.read_file("dem.tif")
scene = quickmap(dem, backend="3d", off_screen=True, z_exaggeration=5)
scene.save("scene.png")
```

- **Say how much the heights are stretched.** At the true scale, most terrain looks flat. `z_exaggeration=5` makes
  every height five times as large, so name the factor in your answer. Only terrain takes it, and polygons and points
  refuse it.
- **Keep `off_screen=True`,** so that no window opens.
- On Linux without a screen, start the command with `xvfb-run -a`.

**Raised polygons need a CRS in metres.** In longitude and latitude, as in most GeoJSON files, the heights are read as
degrees. Then the scene is one thin vertical line, and no message says why. So name the CRS of step 1:

```python
from pyramids.feature import FeatureCollection

from digitalearth import quickmap

buildings = FeatureCollection.read_file("buildings.geojson")
scene = quickmap(buildings, backend="3d", off_screen=True, column="height", crs=32631)
scene.save("buildings.png")
```

`column` is the column with the heights in metres. It also colours the polygons. Terrain needs no other CRS, because
digitalearth converts its heights.

## 3. Look at the result

Open the picture before you report it, and check that the relief is visible and that nothing is cut off. If the
user wants a page, save the picture as well, so that you can look at it. Tell the user where the files are, and how
much the heights are stretched.
