/*
 * de_maplibre.js — Digital-Earth's own standalone-HTML runtime for the web tier.
 *
 * Why this exists (WB-13/17/20). py-maplibregl's own `to_html` renders the map through a sealed,
 * minified bundle that hardcodes a single container id (`#pymaplibregl`), never exposes the map
 * object, and keeps maplibre-gl / its custom controls internal. That makes a split/swipe export,
 * a synced minimap, and a live on-map measure readout impossible, because each needs the map
 * object and/or a second map in one page. This runtime rebuilds the map from the SAME serialized
 * state py-maplibregl records — `{mapOptions, calls}` from `Map.to_dict()` — against a container we
 * own, exposes the map on `window.DE.maps[id]`, and can host more than one map in a page, so the
 * export document can wire features across them.
 *
 * It reads the serialized `calls` list, each item `[method, [arg, ...]]`, and replays it onto a
 * real `maplibregl.Map` loaded from CDN. Most calls are a plain `map[method](...args)`; a handful
 * (controls, popups, fit-bounds) are interpreted here. The custom controls py-maplibregl ships in
 * its bundle (the layer switcher, the info box) are reimplemented as small maplibre `IControl`s so
 * a page exported through this runtime keeps the switcher the widget path has.
 */
(function (global) {
  "use strict";

  const DE = (global.DE = global.DE || { maps: {}, version: 1 });

  /* ------------------------------------------------------------------ controls */

  // A checkbox layer switcher — the reimplementation of py-maplibregl's LayerSwitcherControl. It
  // toggles each named layer's `visibility` layout property, which is exactly what the widget's
  // control does, so a saved page keeps the show/hide rows the step picker and `layer_control` add.
  class DELayerSwitcher {
    constructor(options) {
      this._layerIds = (options && options.layerIds) || [];
      this._theme = (options && options.theme) || "default";
    }
    onAdd(map) {
      this._map = map;
      const el = (this._container = document.createElement("div"));
      el.className =
        "maplibregl-ctrl maplibregl-ctrl-group de-layer-switcher de-theme-" +
        this._theme;
      for (const id of this._layerIds) {
        const row = document.createElement("label");
        row.className = "de-ls-row";
        const box = document.createElement("input");
        box.type = "checkbox";
        // A layer built hidden must read unchecked; "none" is the only hidden value.
        box.checked = map.getLayer(id)
          ? map.getLayoutProperty(id, "visibility") !== "none"
          : true;
        box.addEventListener("change", () => {
          if (!map.getLayer(id)) return;
          map.setLayoutProperty(
            id,
            "visibility",
            box.checked ? "visible" : "none"
          );
        });
        row.appendChild(box);
        row.appendChild(document.createTextNode(" " + id));
        el.appendChild(row);
      }
      return el;
    }
    onRemove() {
      if (this._container && this._container.parentNode) {
        this._container.parentNode.removeChild(this._container);
      }
      this._map = undefined;
    }
  }

  // A static HTML box pinned to a corner — the reimplementation of py-maplibregl's InfoBoxControl,
  // used by the tier for a legend / title panel.
  class DEInfoBox {
    constructor(options) {
      // `content` is a required field on the widget's InfoBoxControl, so it is always present; default
      // to "" if ever absent rather than falling back to `cssText` (which would render the inline CSS
      // string as HTML body).
      this._content = (options && options.content) || "";
      this._css = (options && options.cssText) || "";
    }
    onAdd() {
      const el = (this._container = document.createElement("div"));
      el.className = "maplibregl-ctrl de-infobox";
      if (this._css) el.setAttribute("style", this._css);
      el.innerHTML = this._content;
      return el;
    }
    onRemove() {
      if (this._container && this._container.parentNode) {
        this._container.parentNode.removeChild(this._container);
      }
    }
  }

  // A place-search box — the reimplementation of py-maplibregl's MapTilerGeocodingControl. Rather
  // than vendor the upstream geocoding-control bundle, it calls MapTiler's geocoding API directly
  // with the caller's key and flies/fits to a chosen result, which is all the tier's `geocoder()`
  // asks for and keeps the control small and dependency-free.
  class DEGeocoder {
    constructor(options) {
      options = options || {};
      this._key = options.apiKey;
      this._placeholder = options.placeholder || "Search";
      // Honour the recorded geocoder options rather than silently degrading: the widget serialises
      // language/country/limit/flyTo, so the standalone control applies them too (flyTo defaults to
      // true, matching the widget, and is only disabled when explicitly recorded as false).
      this._language = options.language;
      this._country = options.country;
      this._limit = options.limit != null ? options.limit : 5;
      this._flyTo = options.flyTo !== false;
    }
    onAdd(map) {
      this._map = map;
      const el = (this._container = document.createElement("div"));
      el.className = "maplibregl-ctrl maplibregl-ctrl-group de-geocoder";
      const input = document.createElement("input");
      input.type = "text";
      input.placeholder = this._placeholder;
      input.className = "de-geocoder-input";
      const results = document.createElement("div");
      results.className = "de-geocoder-results";
      el.appendChild(input);
      el.appendChild(results);
      const self = this;
      input.addEventListener("keydown", (ev) => {
        if (ev.key === "Enter") self._search(input.value, results);
      });
      return el;
    }
    _search(query, results) {
      if (!query || !this._key) return;
      const map = this._map;
      let url =
        "https://api.maptiler.com/geocoding/" +
        encodeURIComponent(query) +
        ".json?key=" +
        encodeURIComponent(this._key) +
        "&limit=" +
        encodeURIComponent(this._limit);
      if (this._language) url += "&language=" + encodeURIComponent(this._language);
      if (this._country) url += "&country=" + encodeURIComponent(this._country);
      fetch(url)
        .then((r) => r.json())
        .then((data) => {
          results.innerHTML = "";
          (data.features || []).forEach((f) => {
            const row = document.createElement("div");
            row.className = "de-geocoder-row";
            row.textContent = f.place_name || f.text || "";
            row.addEventListener("click", () => {
              // Only move the camera when flyTo is on (the widget's fly_to); otherwise just clear.
              if (self._flyTo) {
                if (f.bbox) {
                  map.fitBounds([
                    [f.bbox[0], f.bbox[1]],
                    [f.bbox[2], f.bbox[3]],
                  ]);
                } else if (f.center) {
                  map.flyTo({ center: f.center, zoom: 12 });
                }
              }
              results.innerHTML = "";
            });
            results.appendChild(row);
          });
        })
        .catch(() => {
          results.textContent = "search failed";
        });
    }
    onRemove() {
      if (this._container && this._container.parentNode) {
        this._container.parentNode.removeChild(this._container);
      }
      this._map = undefined;
    }
  }

  // The standard maplibre-gl controls, by the class name py-maplibregl serializes. Each is a real
  // `maplibregl.*Control`, constructed with the options dict the widget recorded.
  const STANDARD_CONTROLS = {
    NavigationControl: true,
    ScaleControl: true,
    FullscreenControl: true,
    GeolocateControl: true,
    AttributionControl: true,
    GlobeControl: true,
    TerrainControl: true,
  };

  function makeControl(type, options) {
    if (type === "LayerSwitcherControl") return new DELayerSwitcher(options);
    if (type === "InfoBoxControl") return new DEInfoBox(options);
    if (type === "MapTilerGeocodingControl") return new DEGeocoder(options);
    if (STANDARD_CONTROLS[type] && global.maplibregl[type]) {
      return new global.maplibregl[type](options || {});
    }
    // An unknown control is reported, not silently dropped — the export would otherwise look
    // complete while quietly missing a control the caller asked for.
    throw new Error("de_maplibre: unsupported control " + type);
  }

  /* -------------------------------------------------------------- popups/tooltips */

  // Escape a value for safe insertion into popup HTML. A popup is built as an HTML string and set
  // with `setHTML` (which assigns `innerHTML`), so a feature property containing markup would render
  // as live HTML — the same injection class as the embedded map state. Keys and values are escaped.
  function escapeHtml(value) {
    return String(value)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;");
  }

  function propertyHtml(feature, field) {
    const props = (feature && feature.properties) || {};
    if (field && Object.prototype.hasOwnProperty.call(props, field)) {
      return escapeHtml(field) + ": " + escapeHtml(props[field]);
    }
    return Object.keys(props)
      .map((k) => escapeHtml(k) + ": " + escapeHtml(props[k]))
      .join("<br>");
  }

  function bindPopup(map, layerId, field, onHover) {
    const Popup = global.maplibregl.Popup;
    if (onHover) {
      const popup = new Popup({ closeButton: false, closeOnClick: false });
      map.on("mousemove", layerId, (e) => {
        map.getCanvas().style.cursor = "pointer";
        const f = e.features && e.features[0];
        if (f) popup.setLngLat(e.lngLat).setHTML(propertyHtml(f, field)).addTo(map);
      });
      map.on("mouseleave", layerId, () => {
        map.getCanvas().style.cursor = "";
        popup.remove();
      });
    } else {
      map.on("click", layerId, (e) => {
        const f = e.features && e.features[0];
        if (f) {
          new Popup().setLngLat(e.lngLat).setHTML(propertyHtml(f, field)).addTo(map);
        }
      });
    }
  }

  /* ----------------------------------------------------------------- call replay */

  // Methods replayed verbatim as `map[name](...args)` — these are maplibre-gl's own, and the widget
  // records them in the shape maplibre expects.
  const PASSTHROUGH = {
    addSource: true,
    addLayer: true,
    setPaintProperty: true,
    setLayoutProperty: true,
    setFilter: true,
    setSourceData: true,
    setSky: true,
    setProjection: true,
    setLight: true,
  };

  // The one call the digitalearth web tier never emits — it draws circle layers, not `Marker`s — so
  // it is refused by name rather than reimplemented against nothing. A refusal (not a silent drop)
  // means a future map that did add a marker would fail loudly here instead of exporting it missing.
  const UNSUPPORTED = {
    addMarker: "markers",
  };

  // Turn a deck.gl `@@=<path>` accessor string into the per-row function deck expects. The tier emits only
  // the simple field-path form — `@@=source`, `@@=position`, `@@=properties.v` — never a deck *expression*
  // (operators, calls). So `@@=<path>` becomes `row => row.<path>` (walking dotted segments), and anything
  // after `@@=` that is not a plain field path is refused loudly rather than mis-evaluated. This is what lets
  // the row-array layers (ArcLayer, HexagonLayer, TripsLayer) render in a saved page — the live widget gets
  // the same accessors resolved by py-maplibregl's own deck JSON converter, which this lean runtime lacks.
  const _ACCESSOR_PATH = /^[A-Za-z_$][\w$]*(\.[A-Za-z_$][\w$]*)*$/;

  function makeAccessor(expr) {
    if (!_ACCESSOR_PATH.test(expr)) {
      throw new Error("de_maplibre: deck.gl accessor expression not supported: @@=" + expr);
    }
    const parts = expr.split(".");
    return function (row) {
      let value = row;
      for (let i = 0; i < parts.length; i++) {
        if (value == null) return undefined;
        value = value[parts[i]];
      }
      return value;
    };
  }

  // Resolve a deck.gl prop value: a `@@=<path>` string becomes an accessor function; a string beginning with
  // `@@` in any *other* form (e.g. `"@@#1"`), or an object *key* beginning with `@@` (e.g. `{"@@function": …}`),
  // is refused — those are deck closures/references this runtime does not evaluate. Plain values (numbers,
  // colour arrays, nested option objects) pass through, resolved recursively. The GeoJSON/row `data` is never
  // passed here — it is feature data, not deck config.
  function resolveDeckAccessors(value) {
    if (typeof value === "string") {
      if (value.indexOf("@@=") === 0) return makeAccessor(value.slice(3));
      if (value.indexOf("@@") === 0) {
        throw new Error("de_maplibre: deck.gl accessor expression not supported: " + value);
      }
      return value;
    }
    if (Array.isArray(value)) return value.map(resolveDeckAccessors);
    if (value && typeof value === "object") {
      const out = {};
      for (const key in value) {
        if (!Object.prototype.hasOwnProperty.call(value, key)) continue;
        if (key.indexOf("@@") === 0) {
          throw new Error("de_maplibre: deck.gl accessor key not supported: " + key);
        }
        out[key] = resolveDeckAccessors(value[key]);
      }
      return out;
    }
    return value;
  }

  // deck.gl layers are serialized in deck's `@@type` JSON. Each layer is built directly from its class in the
  // deck.gl standalone bundle (which ships the layers and `MapboxOverlay` but not the separate `@deck.gl/json`
  // converter), with every `@@=<path>` prop resolved to an accessor function (see `resolveDeckAccessors`). A
  // `MapboxOverlay` draws the layers over the map; the overlay is kept on the map so a later `setDeckLayers`
  // (and the animation clock) can swap them.
  function deckLayersFrom(specs) {
    const deck = global.deck;
    return (specs || []).map(function (spec) {
      const type = spec["@@type"];
      const Layer = deck[type];
      if (!Layer) throw new Error("de_maplibre: unknown deck.gl layer " + type);
      const props = {};
      for (const key in spec) {
        if (!Object.prototype.hasOwnProperty.call(spec, key)) continue;
        // Skip `__proto__`: JSON.parse makes it an OWN property, and `props["__proto__"] = …` would
        // trigger the prototype setter (pollution) rather than set a plain key. Not reachable from
        // the tier's own serialization, but a cheap guard against a hand-crafted spec.
        if (key === "@@type" || key === "__proto__") continue;
        // `data` is the row/feature array — feature data, not deck config — so it is never scanned for
        // accessors; every other prop is resolved (a `@@=` becomes a function, a bad `@@` is refused).
        props[key] = key === "data" ? spec[key] : resolveDeckAccessors(spec[key]);
      }
      return new Layer(props);
    });
  }

  function applyCall(map, call) {
    const name = call[0];
    const args = call[1] || [];
    if (PASSTHROUGH[name]) {
      map[name].apply(map, args);
      return;
    }
    if (name === "addControl") {
      const [type, options, position] = args;
      map.addControl(makeControl(type, options), position || "top-right");
      return;
    }
    if (name === "fitBounds") {
      // py-maplibregl records a flat [w, s, e, n]; maplibre wants [[w, s], [e, n]].
      const [b, options] = args;
      map.fitBounds(
        [
          [b[0], b[1]],
          [b[2], b[3]],
        ],
        options || {}
      );
      return;
    }
    if (name === "addPopup" || name === "addTooltip") {
      const [layerId, field] = args;
      bindPopup(map, layerId, field || null, name === "addTooltip");
      return;
    }
    if (name === "addDeckOverlay") {
      // Keep the raw layer specs on the map: the animation clock mutates a trips layer's `currentTime` on
      // each spec and rebuilds the overlay from them (see `DE.startAnimation`).
      map._deckSpecs = args[0] || [];
      const overlay = new global.deck.MapboxOverlay({
        interleaved: false,
        layers: deckLayersFrom(map._deckSpecs),
      });
      map.addControl(overlay);
      map._deOverlay = overlay;
      return;
    }
    if (name === "setDeckLayers") {
      if (!map._deOverlay) {
        throw new Error(
          "de_maplibre: setDeckLayers with no deck overlay on the map (addDeckOverlay must come first)"
        );
      }
      map._deckSpecs = args[0] || [];
      map._deOverlay.setProps({ layers: deckLayersFrom(map._deckSpecs) });
      return;
    }
    if (name === "addMapboxDraw") {
      const draw = new global.MapboxDraw(args[0] || {});
      map.addControl(draw);
      map._deDraw = draw;
      return;
    }
    if (UNSUPPORTED[name]) {
      throw new Error(
        "de_maplibre: the standalone export does not support " +
          UNSUPPORTED[name] +
          " yet (call " +
          name +
          ")"
      );
    }
    // Anything else mirrors py-maplibregl's own contract: a serialized call is a method name on the
    // maplibre Map, so it is invoked directly. This is a general pass-through, not a curated allowlist
    // — any call whose name is a Map method is executed, which is what lets new widget calls work here
    // without a code change. The loud refusal below therefore only catches a name that is NOT a Map
    // method; a call that needs bespoke handling but collides with a method name is handled ahead of
    // here (the special cases above) or listed in UNSUPPORTED, not caught by this fall-through.
    if (typeof map[name] === "function") {
      map[name].apply(map, args);
      return;
    }
    throw new Error("de_maplibre: unknown call " + name);
  }

  function replay(map, calls) {
    for (const call of calls || []) applyCall(map, call);
  }

  /* ----------------------------------------------------------------- animation */

  // One full trips loop plays over this many real milliseconds, whatever the trajectories' own time units —
  // so a saved page animates at a predictable, legible pace regardless of whether timestamps are seconds,
  // minutes or epoch values. (The live widget's Python driver paces itself from the builder's `fps` instead.)
  const TRIPS_LOOP_WALL_MS = 10000;

  // The [min, max] of every timestamp across a trips layer's rows, or null when the layer/its times are absent.
  // The loop needs the span to sweep `currentTime` across it; a null span means there is nothing to animate.
  function tripsTimeRange(specs, layerId) {
    let min = Infinity;
    let max = -Infinity;
    (specs || []).forEach(function (spec) {
      if (spec.id !== layerId) return;
      (spec.data || []).forEach(function (row) {
        (row.timestamps || []).forEach(function (t) {
          if (t < min) min = t;
          if (t > max) max = t;
        });
      });
    });
    return isFinite(min) && isFinite(max) ? [min, max] : null;
  }

  function setSpecCurrentTime(specs, layerId, current) {
    (specs || []).forEach(function (spec) {
      if (spec.id === layerId) spec.currentTime = current;
    });
  }

  // Advance each trips layer's `currentTime` every frame and rebuild the overlay from the mutated specs. A
  // looping layer sweeps its span forever; a non-looping one sweeps once and holds at the end.
  function startTripsClock(map, trips) {
    const clocks = [];
    trips.forEach(function (t) {
      const range = tripsTimeRange(map._deckSpecs, t.layerId);
      if (!range) return;
      let span = t.duration != null ? t.duration : range[1] - range[0];
      if (!(span > 0)) span = 1;
      clocks.push({ layerId: t.layerId, start: range[0], span: span, loop: t.loop !== false });
    });
    if (!clocks.length || !map._deOverlay) return;
    let t0 = null;
    function frame(now) {
      if (t0 === null) t0 = now;
      const elapsed = now - t0;
      clocks.forEach(function (c) {
        let phase = (elapsed % TRIPS_LOOP_WALL_MS) / TRIPS_LOOP_WALL_MS;
        if (!c.loop) phase = Math.min(elapsed / TRIPS_LOOP_WALL_MS, 1);
        setSpecCurrentTime(map._deckSpecs, c.layerId, c.start + phase * c.span);
      });
      map._deOverlay.setProps({ layers: deckLayersFrom(map._deckSpecs) });
      map._deTripsRAF = global.requestAnimationFrame(frame);
    }
    map._deTripsRAF = global.requestAnimationFrame(frame);
  }

  // Ease the camera through the tour's keyframes in order, each over its own `duration`. The map already
  // opened at keyframe 0 (a queued `jumpTo`), so the tour eases from there to keyframe 1, 2, … — and, when
  // the tour loops, back to 0 and on again. Each leg is chained on `moveend`, so one finishes before the next.
  function startCameraTour(map, tour) {
    const frames = (tour && tour.keyframes) || [];
    if (frames.length < 2 && !(tour && tour.loop && frames.length)) return;
    let i = 1 % frames.length;
    function leg() {
      const kf = frames[i];
      const opts = { duration: kf.duration != null ? kf.duration : 2000 };
      if (kf.center != null) opts.center = kf.center;
      if (kf.zoom != null) opts.zoom = kf.zoom;
      if (kf.pitch != null) opts.pitch = kf.pitch;
      if (kf.bearing != null) opts.bearing = kf.bearing;
      map.once("moveend", function () {
        const next = i + 1;
        if (next < frames.length) {
          i = next;
          leg();
        } else if (tour.loop) {
          i = 0;
          leg();
        }
      });
      map.easeTo(opts);
    }
    leg();
  }

  // Start a page's animation from the spec the export embedded: `{trips: [...], camera: {...}}`. Both are
  // optional — a page may animate only a camera tour, only trips, or both. Safe to call with a null spec.
  DE.startAnimation = function (map, spec) {
    if (!spec) return;
    if (spec.camera) startCameraTour(map, spec.camera);
    if (spec.trips && spec.trips.length) startTripsClock(map, spec.trips);
  };

  /* --------------------------------------------------------------- map building */

  // Build one map from its serialized `{mapOptions, calls}` into the container with id `containerId`,
  // register it on `window.DE.maps[containerId]`, and return it. `onReady(map)` runs once the style
  // has loaded and the calls have been replayed — which is where a feature wires itself.
  DE.buildMap = function (containerId, data, onReady) {
    const options = Object.assign({ container: containerId }, data.mapOptions || {});
    const map = new global.maplibregl.Map(options);
    DE.maps[containerId] = map;
    map.on("load", function () {
      replay(map, data.calls || []);
      if (typeof onReady === "function") onReady(map);
    });
    return map;
  };

  DE.DELayerSwitcher = DELayerSwitcher;
  DE.DEInfoBox = DEInfoBox;
  // Exposed so a test can check popup content is HTML-escaped without having to fire a map event.
  DE.propertyHtml = propertyHtml;
  DE.escapeHtml = escapeHtml;
})(typeof window !== "undefined" ? window : this);
