/*
 * de_behaviors.js — what a map does by itself while someone looks at it.
 *
 * Each behaviour is a call like any other: Python records it, and the notebook widget and every page drawn by
 * `de_maplibre.js` replay it. They are kept apart from that file because MapLibre and py-maplibregl know nothing of
 * them; `OWN_CALLS` in `client/page.py` lists them, and a map that records one is drawn by our own runtime.
 */
(function (global) {
  "use strict";

  const DE = global.DE;

  /* ----------------------------------------------------------------------------------------- where the cursor is */

  // 52.37° N reads the same whichever way round a reader expects the two numbers.
  function positionText(position, digits) {
    const half = (value, positive, negative) => {
      const text = Math.abs(value).toFixed(digits);
      // The side is that of the number shown: a hair west of Greenwich rounds to 0, which is not west.
      return text + "° " + (value < 0 && Number(text) !== 0 ? negative : positive);
    };
    return half(position.lat, "N", "S") + ", " + half(position.lng, "E", "W");
  }

  class CursorPosition {
    constructor(options) {
      this._digits = options.digits;
    }
    onAdd(map) {
      this._map = map;
      this._box = Object.assign(document.createElement("div"), {
        className: "maplibregl-ctrl de-cursor-position",
        hidden: true,
      });
      this._show = (event) => {
        // Wrapped: past the date line the map counts on to 181, 182, …
        this._box.textContent = positionText(event.lngLat.wrap(), this._digits);
        this._box.hidden = false;
      };
      this._hide = () => (this._box.hidden = true);
      map.on("mousemove", this._show);
      map.on("mouseout", this._hide);
      return this._box;
    }
    onRemove() {
      this._map.off("mousemove", this._show);
      this._map.off("mouseout", this._hide);
      this._box.remove();
    }
  }

  DE.calls.addCursorPosition = (map, position, options) => map.addControl(new CursorPosition(options), position);

  /* --------------------------------------------------------------------------------- the feature under the cursor */

  // The browser finds a feature again by its id, and GeoJSON written from a table has none it can use. Numbering them
  // changes nothing that is drawn.
  DE.calls.addSource = function (map, id, source) {
    const unnumbered = source.type === "geojson" && !source.promoteId && source.generateId === undefined;
    map.addSource(id, unnumbered ? { ...source, generateId: true } : source);
  };

  // How the outline of each layer type is drawn, `width` pixels wide and outside the feature itself.
  const OUTLINES = {
    fill: (map, id, { color, width }, seen) => ({
      type: "line",
      paint: { "line-color": color, "line-width": width, "line-opacity": seen },
    }),
    line: (map, id, { color, width }, seen) => ({
      type: "line",
      layout: { "line-cap": "butt", "line-join": "round" },
      paint: {
        "line-color": color,
        "line-width": width,
        "line-gap-width": map.getPaintProperty(id, "line-width") ?? 1,
        "line-opacity": seen,
      },
    }),
    circle: (map, id, { color, width }, seen) => ({
      type: "circle",
      paint: {
        "circle-radius": map.getPaintProperty(id, "circle-radius") ?? 5,
        "circle-opacity": 0,
        "circle-stroke-color": color,
        "circle-stroke-width": width,
        "circle-stroke-opacity": seen,
      },
    }),
  };

  // Lay an outline of every feature over a layer, unseen, and show it for those whose `state` is set. The layer itself
  // is left as it was drawn, so its colours, sizes and legend still hold. Returns the source that holds the features.
  DE.addOutline = function (map, layerId, suffix, state, options) {
    const layer = map.getLayer(layerId);
    if (!layer || !OUTLINES[layer.type]) {
      throw new Error("de_behaviors: cannot outline the features of layer " + layerId);
    }
    const seen = ["case", ["boolean", ["feature-state", state], false], 1, 0];
    // Copied only where the layer has them. MapLibre refuses a layer whose `minzoom` is there and undefined, and says
    // so in an event instead of an error.
    const copied = {};
    for (const end of ["minzoom", "maxzoom"]) if (layer[end] !== undefined) copied[end] = layer[end];
    const filter = map.getFilter(layerId);
    if (filter) copied.filter = filter;
    const order = map.getStyle().layers.map((each) => each.id);
    map.addLayer(
      {
        id: layerId + suffix,
        source: layer.source,
        ...copied,
        ...OUTLINES[layer.type](map, layerId, options, seen),
      },
      order[order.indexOf(layerId) + 1]
    );
    return layer.source;
  };

  DE.calls.highlightLayer = function (map, layerId, options) {
    const key = "hover:" + layerId;
    const source = DE.addOutline(map, layerId, "-highlight", key, options);
    let held = null;
    const point = (id) => {
      if (id === held) return;
      if (held !== null) map.setFeatureState({ source, id: held }, { [key]: false });
      held = id;
      if (held !== null) map.setFeatureState({ source, id: held }, { [key]: true });
    };
    map.on("mousemove", layerId, (event) => point(event.features[0].id ?? null));
    map.on("mouseleave", layerId, () => point(null));
  };
})(typeof window !== "undefined" ? window : globalThis);
