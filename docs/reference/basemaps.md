# Keyed basemaps

Most basemaps in `digitalearth` need nothing from you — `Map().basemap()`, `WebMap().basemap()` and
`InteractiveMap().basemap()` all draw the token-free default (`Esri.WorldGrayCanvas`), and `"OSM"` is token-free
too. A **keyed**
basemap is one the service will not serve without a credential, so it needs two things you have to know in
advance: an environment variable to set, and the preset's own keywords.

## Planet NICFI

[Planet's NICFI basemaps](https://www.planet.com/nicfi/) are ~4.77 m monthly mosaics of the tropics, free for
**non-commercial use** under the NICFI terms. They are the first keyed preset.

```bash
export PLANET_API_KEY="…"        # Windows PowerShell: $env:PLANET_API_KEY = "…"
```

```python
from digitalearth import Map

m = Map(domain=(-60, -5, -55, 0))          # somewhere in the Amazon
m.basemap("Planet.NICFI", preset={"date": "2024-01"})
```

Every tier takes the preset the same way — as a `preset` dict, because on the static tier `**kwargs` belongs
to cleopatra and on the interactive tier it belongs to HoloViews' style options:

```python
from digitalearth.web import WebMap
from digitalearth.interactive import InteractiveMap

WebMap().basemap("Planet.NICFI", preset={"date": "2024-01"})
InteractiveMap().tiles("Planet.NICFI", preset={"date": "2024-01"})
```

### Keywords

- **`date`** (required) — the mosaic month, `YYYY-MM`. The monthly series starts at **2020-09**; earlier
  periods are biannual and need an explicit `mosaic`.
- **`flavour`** — `"analytic"` (default, surface reflectance) or `"visual"`. These are different Planet
  products, not a styling flag.
- **`mosaic`** — an explicit Planet mosaic id, overriding the one derived from `date` and `flavour`.

Write them in the `preset` dict, not loose: `basemap("Planet.NICFI", date="2024-01")` is refused with a
message pointing at the right form.

`api_key=` overrides the environment variable for one call. Passing it to a basemap that needs no credential
is an error rather than a no-op, so a call that looks authenticated always is.

### Coverage

NICFI publishes roughly 30°N–30°S. The **static** tier checks the extent it is about to draw against that band
and refuses a basemap that would render blank after a round of failed fetches — it renders one fixed extent, so
an uncovered basemap is a dead end. The web and interactive tiers do not check: their maps are pannable, so the
opening view is not where the viewer stays.

## CARTO

CARTO serves its raster basemaps `"CartoLight"`, `"CartoDark"` and `"CartoVoyager"` with a key only. The key is free and
comes by mail from [its site](https://carto.com/basemaps/apikey).

```bash
export CARTO_API_KEY="…"
```

```python
WebMap().basemap("CartoLight")                 # reads the variable
Map(crs=3857).field(dem).basemap("CartoLight", api_key="…")
```

The same holds for the names of the catalog, such as `"CartoDB.Positron"` and `"CartoDB.PositronNoLabels"`. `Scene3D`
reads the variable only.

Without a key the map is drawn with "API KEY REQUIRED" across it, and a warning says why. The styles of
`WebMap(style="positron")`, `"dark"` and `"voyager"` are other maps, and need no key.

## Treat a saved map as a secret

The credential is part of the tile URL. That is how an XYZ service authenticates a browser, so it is inherent
rather than a bug — but it has consequences:

- **A saved web map contains the key.** `WebMap.basemap("Planet.NICFI").save("map.html")` writes the tile URL,
  key and all, into the HTML, and `basemap("CartoLight")` with a key does the same. CARTO can tie a key to the sites
  it may be used from. So does a rendered interactive map, which means a committed notebook with saved
  output carries it too. Do not commit, publish, or paste such a file.
- **The static tier does not have this exposure.** It fetches tiles at plot time and embeds only the resulting
  image. It also silences the one cleopatra log record that would carry the URL.
- **Do not run tile fetches at `DEBUG` into shared logs.**

## OGC services: WMS and WMTS

The static tier tiles an OGC service through cleopatra's provider objects, passed to `basemap()` as they are.
`WMSProvider` requests one `GetMap` per Web Mercator tile; `WMTSProvider` requests `GetTile` on the service's
tile matrix set, by key-value parameters or by filling a RESTful URL template.

```python
from cleopatra.basemap.ogc import WMSProvider, WMTSProvider
from digitalearth import Map

m = Map(crs=3857)
m.set_domain((3.3, 50.7, 7.3, 53.6))       # tiles cover what the axes shows
m.basemap(WMSProvider("https://example.org/geoserver/wms", "topp:states"))
m.basemap(WMTSProvider("https://example.org/wmts/{TileMatrix}/{TileRow}/{TileCol}.png", "basemap"))
```

A credential the service needs goes in the provider's `extra_params` — **not** in the service URL's query
string, which a figure does not record (see below).

### What a figure records of an OGC basemap

The provider **object** is held beside the layer — it is an engine object, and it carries whatever is in
`extra_params`. What the figure's description carries is the provider's own fields, every one of them except
`extra_params`, and `url` reduced to its scheme, host and path:

```python
m.figure_spec.layers.get("bm").symbology.props["source"]
# {'ogc': 'wms', 'url': 'https://example.org/geoserver/wms', 'layers': 'topp:states',
#  'styles': '', 'version': '1.3.0', 'image_format': 'image/png', 'transparent': True,
#  'tile_size': 256, 'attribution': ''}
```

That is enough to rebuild the provider, so a figure saved to JSON and drawn again on this tier — through
`Map.from_figure`, or `to_backend(spec, "matplotlib")` — asks the **same service** for the same layer. Before
this was recorded, such a figure named no service at all and quietly drew the shared default basemap in its
place.

Replaying it on *another* tier is a separate matter and does not work today: `WebMap.from_figure` refuses a
static `basemap` layer outright — `layer <id> (basemap) cannot be drawn by the web tier: its symbology records
none of ['opacity']` — and it does so whether the source was an OGC provider or a plain provider name. That is
the cross-tier basemap gap, not an OGC one.

`extra_params` deliberately does not travel, for the same reason an `xyzservices` `apikey` does not: a figure
is written to JSON and read back, and a token written into one leaks with it. So a replayed figure asks the
service **without** a credential. If the service needs one, it answers with its own error — which is the
honest outcome; pass the provider again, with its `extra_params`, to draw it authenticated.

**A query string on the service URL does not travel either, whatever it holds.** `?token=`, `?api_key=` and
`?SERVICE_KEY=` are ordinary ways for an OGC service to authenticate, and nothing in this tier can tell such a
parameter from a harmless one — so the whole query is dropped and only the base URL is recorded. The drop is
warned about by name, because the replayed figure will not carry it:

```python
m.basemap(WMSProvider("https://example.org/geoserver/wms?token=s3cret", "topp:states"))
# UserWarning: the figure records this OGC service as 'https://example.org/geoserver/wms': its query string
# is dropped because a parameter there may be a credential, and a figure is written to JSON and read back.
# Dropped parameters: ['token']. Pass what the service needs through extra_params=, which is held beside the
# layer and never recorded.
```

So the two paths a credential can take into a provider — `extra_params` and the URL's query — both stay on
the object, and every field a figure records names the service. This is the same value `_quiet_tile_urls`
keeps out of the logs for keyed XYZ tiles, and it is now treated as a secret in both places.

## Adding a preset

Presets live in [`digitalearth.base.basemaps`][digitalearth.base.basemaps] — engine-neutral definitions (URL
template, credential variable, attribution, coverage) that every backend resolves by name. A new one is a
factory returning a `KeyedTileSource`, registered in `KEYED_BASEMAPS` with its display spelling in
`KEYED_BASEMAP_NAMES`. The backends pick up its keywords automatically.

::: digitalearth.base.basemaps
    options:
      members:
        - KeyedTileSource
        - planet_nicfi
        - get_keyed_basemap
        - is_keyed_basemap
