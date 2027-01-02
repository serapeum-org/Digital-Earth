---
name: make-many-maps
description: >-
  Make the same map for many raster or vector files at once, one picture per file, and a gallery page that
  shows all of them. Use when the user wants maps of every file in a folder, of a list of files or of the steps
  of a time series, or one page to look through them. Not for one file, and not for several layers on one map.
---

# Make many maps

`digitalearth batch` draws every file with the same settings. Do not write a loop around `digitalearth plot`.

- If the `digitalearth` command or module is not found, use the `install-digitalearth` skill. Do not draw the maps
  with another package instead.
- **Ask first** in these two cases:
    - The output folder has pictures with the names of these files. The batch replaces them without a warning.
    - The user wants a basemap or coastlines. Both need the network.

## 1. Look at the files

```bash
pyramids raster info acc4000.tif
pyramids raster info dem.tif
```

- **A file that cannot be read stops the batch.** The pictures before it exist, and the ones after it do not. So
  look at each file first, or at a few of them when there are many.
- **Compare the `epsg` values.** One `--crs` is used for every file. If the files are in different ones, say so, and
  either leave `--crs` out, or make one batch per CRS.

## 2. Draw them

```bash
digitalearth batch acc4000.tif dem.tif -o maps --html maps/index.html
```

- **`-o` is the folder here, and it is required.** Each picture gets the name of its file, such as
  `maps/acc4000.png`. When a name is taken, the place of the file in the list is added, counted from 0. So for
  `a/x.tif y.tif b/x.tif`, the picture of the third file is `x_2.png`.
- **digitalearth does not expand `*.tif`.** A shell such as bash does it. In PowerShell, list the files.
- `--html` also writes a gallery, which is one page that holds every picture. It can be sent as one file.
- Without `--crs`, every map is in Web Mercator (EPSG:3857). `--cmap`, `--kind` and `--no-colorbar` work as for one
  map, and `digitalearth batch --help` lists the rest.

## 3. Look at the result

The command prints `wrote 2 image(s) to maps`. Compare that number with the number of files. Then open two or three
of the pictures, and check them as you would check one map. Tell the user where the pictures and the gallery are, and
name every file that has no picture.
