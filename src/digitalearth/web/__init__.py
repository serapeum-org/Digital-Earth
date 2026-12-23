"""web — Digital-Earth's MapLibre + deck.gl web-map tier.

Public surface::

    from digitalearth.web import WebMap, ContourInterval, VectorTileSource
    m = WebMap()                                  # constructing needs no engine
    m.render()                                     # builders lazy-import maplibre
    m.save("map.html")                             # standalone HTML page

**Scope.** This tier draws thematic maps (choropleth/points/lines, heatmap, clustering), 3-D layers
(extrusion, point cloud, 3D tiles, glTF, terrain, globe) and contours, and exports the result as one
self-contained HTML page. It is deliberately *not* a peer of the static tier for scientific field
rendering: vector/flow fields, unstructured meshes and KDE have no native MapLibre primitive, and belong to
:mod:`digitalearth.static` and :mod:`digitalearth.interactive`.

MapLibre GL JS + deck.gl (via the ``maplibre`` py-maplibregl anywidget, which drives deck.gl JSON layers
for the big-data path) are a **renderer, not a GIS engine**: every layer is built from
pyramids-sourced numpy / GeoDataFrames — **never** ``xarray``/``rasterio``/``cartopy`` or any GIS competitor
(enforced by ``tests/test_no_competitor_imports.py``). All CRS/reproject work happens upstream in pyramids
(``Dataset.spatial.to_crs``) — by the builder before it describes the layer, or by the drawer when a layer is drawn
back from a description and nothing was placed for it; MapLibre renders EPSG:3857 / 4326 only.

The engine import is **lazy**: this package imports without the optional ``web`` extra; calling a
builder/render method without it raises an actionable ``ImportError`` (``pip install 'digitalearth[web]'``).

**Rendering inline.** ``plot(backend="web")`` shows a live MapLibre widget. If a notebook front-end has a
broken widget stack (e.g. a stale ``@jupyter-widgets/jupyterlab-manager`` labextension) it may show
"model not found"; ``digitalearth.web.doctor()`` diagnoses that, and ``set_option("web.inline", "static")``
renders the self-contained HTML map instead, which needs no widget manager. The ``[web]`` extra floors the
widget stack (``ipywidgets>=8``, ``jupyterlab_widgets>=3``, ``anywidget>=0.9``) to rule out an outdated
kernel-side package — but it installs into the *kernel* env, so it only helps when that is also the serving
env; a conflicting *front-end* labextension (the usual "model not found" cause) can only be removed where
JupyterLab is served.
"""

from digitalearth.web.builders.raster import TileRoute
from digitalearth.web.builders.vector import (
    ContourInterval,
    LabelPlacement,
    VectorTileSource,
)
from digitalearth.web.decoration.details import DetailField, FeatureDetails
from digitalearth.web.doctor import WidgetStackReport, doctor
from digitalearth.web.layout import MapLayout, panels, swipe
from digitalearth.web.map import WebMap
from digitalearth.web.output.export import (
    measure_html,
    minimap_html,
    save_measure,
    save_minimap,
    save_swipe,
    swipe_html,
)

__all__ = [
    "WebMap",
    "ContourInterval",
    "DetailField",
    "FeatureDetails",
    "LabelPlacement",
    "MapLayout",
    "TileRoute",
    "VectorTileSource",
    "doctor",
    "WidgetStackReport",
    "panels",
    "swipe",
    "swipe_html",
    "save_swipe",
    "minimap_html",
    "save_minimap",
    "measure_html",
    "save_measure",
]
