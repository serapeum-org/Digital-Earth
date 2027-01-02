---
name: make-web-map
description: >-
  Make an interactive map as a web page that can be panned, zoomed and sent to somebody, from a raster or
  vector file. Use when the user wants an interactive map, a web map, an HTML page, or a map to open in a
  browser or to share. Not for a picture file, and not for a 3D scene.
---

# Make a web map

The page is one HTML file that holds the data. It needs the extra `web` of digitalearth.

- If the `digitalearth` command or module is not found, or the message says `pip install 'digitalearth[web]'`, use
  the `install-digitalearth` skill. Do not make the page with another package instead.
- **Ask first** before you replace a page that exists. `-o` and `save` replace it without a warning.

## 1. Look at the data

```bash
pyramids raster info acc4000.tif
```

A web page holds all the data that it shows. **A raster with more than 4,000,000 cells is refused.** They are counted
after the conversion to longitude and latitude, so `rows` times `columns` is only an estimate. Near the limit, try it.
After a refusal, tell the user, and offer a picture with the `make-map` skill. digitalearth can also write tiles, which
make a folder and not one file. The message says how.

## 2. Make the page

```bash
digitalearth plot acc4000.tif -o map.html --backend web
```

- **Do not name a CRS.** A web map is always in longitude and latitude, and digitalearth converts the data itself.
  `--crs 32618` is refused here, although a picture needs it.
- **The name ends in `.html`.** `.png` needs Playwright and a browser, which the extra `web` does not bring. For a
  picture, use the `make-map` skill.

For a title, or a page that opens without the network, use Python:

```python
from pyramids.dataset import Dataset

from digitalearth import quickmap

data = Dataset.read_file("acc4000.tif")
page = quickmap(data, backend="web")
page.save("titled.html", title="Flow accumulation")
print(page.layer_ids)
```

- **The page loads its map program from the network each time it is opened.** `offline=True` in `save` puts the
  program into the page, which is then about 1 MB larger. The map in the background always comes from the network.
- `--backend interactive` makes another kind of page, with the extra `interactive`. Use it only if the user asks
  for HoloViz or Bokeh.

## 3. Check the result

You cannot look at a web page as you look at a picture. So check that the file is there, and that `layer_ids`
names a layer. Tell the user where the page is, that it needs the network when it is opened, and that you have not
seen it yourself.
