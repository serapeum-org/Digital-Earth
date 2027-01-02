---
name: make-map
description: >-
  Make one map image from a raster or vector file, such as a GeoTIFF, a NetCDF variable, a GeoJSON or a
  shapefile, with a colour bar, title, basemap or coastlines. Use when the user wants a map, a picture, a plot
  or a figure of geographic data. Not for changing the data itself, such as reprojecting or clipping it, and
  not for charts without a location.
---

# Make a map

digitalearth draws the data as it is, and does not change the file.

- If the `digitalearth` command or module is not found, use the `install-digitalearth` skill. Do not draw the map
  with another package instead.
- **Ask first** in these three cases:
    - The picture exists already. `-o` replaces it without a warning.
    - The user wants a basemap or coastlines. Both need the network.
    - The file has several bands or variables, and the user named none.

## 1. Look at the data

```bash
pyramids raster info acc4000.tif
pyramids vector info points.geojson
pyramids nc info daily_rain.nc
```

- All three print `epsg`, which is the CRS of the file. For a raster, `bands` says how many it has.
- **Use `nc info` for a NetCDF file.** It lists the variables and the number of time steps. Do not use the `bounds` that
  it prints, because they can be far too large.

## 2. Draw it

```bash
digitalearth plot acc4000.tif -o map.png --crs 32618
digitalearth plot points.geojson -o points.png --crs 32618
```

- **Name the CRS.** Without `--crs`, the map is in Web Mercator (EPSG:3857), also when the data is in another one.
  Use the `epsg` of the data, unless the user asks for a basemap, which is in Web Mercator.
- **The picture needs `-o`.** A second file name after the input is an error. Without `-o`, the picture is
  `<input>.png` in the current folder.
- `--cmap`, `--kind contourf` and `--no-colorbar` change the look. `digitalearth plot --help` lists the rest.

For a title, another band or several layers, use Python:

```python
from pyramids.dataset import Dataset
from pyramids.feature import FeatureCollection

from digitalearth import quickmap

data = Dataset.read_file("acc4000.tif")
figure = quickmap(data, crs=data.epsg, cmap="Blues")
figure.points(FeatureCollection.read_file("points.geojson"))
figure.set_title("Flow accumulation")
figure.save("titled.png")
```

- `band=2` draws the second band. Without it, the first band is drawn, and no message says that there are more.
- `figure.points`, `figure.polygons` and `figure.field` each add a layer to the same map.

**A NetCDF file needs `NetCDF.read_file`.** With `Dataset.read_file`, `variable=` is refused, and a file with several
variables has no CRS:

```python
from pyramids.netcdf import NetCDF

from digitalearth import quickmap

rain = NetCDF.read_file("daily_rain.nc")
figure = quickmap(rain, variable="precipitation", band=10, crs=rain.epsg)
figure.set_title("Rainfall on 10 June 2022")
figure.save("rain.png")
```

Here `band` is the time step, counted from 1. Without it, the first one is drawn. Say in your answer which one it is.

## 3. Look at the result

Open the image before you report it, and check three things: the data is where you expect it, nothing is cut off,
and the colours show the values. Then tell the user where the picture is, and which CRS, colours and range of
values it shows.
