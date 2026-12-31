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

  // Escape a value for insertion into HTML. A popup is set with `setHTML` (which assigns `innerHTML`), so a feature
  // property holding markup would run as markup. Quotes are escaped too: a template may put a value inside an
  // attribute, such as a link's address, which an unescaped quote would end.
  const HTML_ENTITIES = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };

  function escapeHtml(value) {
    return String(value).replace(/[&<>"']/g, (character) => HTML_ENTITIES[character]);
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

  // The value a template tag names. A column called `a.b` is looked up whole before the name is read as a path into
  // nested objects, which is how a deck.gl GeoJSON row holds its attributes (`properties.a`).
  function lookUp(view, name) {
    if (view == null) return undefined;
    if (Object.prototype.hasOwnProperty.call(view, name)) return view[name];
    return name.split(".").reduce((value, key) => (value == null ? undefined : value[key]), view);
  }

  // Fill in a template. Two parts of mustache are enough for what the tier writes: `{{ name }}` is a value, always
  // escaped, and blank when it is missing or null; `{{#name}}...{{/name}}` is kept only when that value is not blank,
  // which is how a link or a picture without an address leaves nothing behind.
  function renderTemplate(template, view) {
    return template
      .replace(/\{\{#([^{}]+)\}\}([\s\S]*?)\{\{\/\1\}\}/g, (_section, name, body) =>
        lookUp(view, name.trim()) ? body : ""
      )
      .replace(/\{\{\s*([^\s{}#/][^{}]*?)\s*\}\}/g, (_tag, name) => {
        const value = lookUp(view, name);
        return value == null ? "" : escapeHtml(value);
      });
  }

  function bindPopup(map, layerId, field, template, onHover) {
    const Popup = global.maplibregl.Popup;
    const content = (feature) =>
      template ? renderTemplate(template, feature.properties || {}) : propertyHtml(feature, field);
    if (onHover) {
      const popup = new Popup({ closeButton: false, closeOnClick: false });
      map.on("mousemove", layerId, (e) => {
        map.getCanvas().style.cursor = "pointer";
        const f = e.features && e.features[0];
        if (f) popup.setLngLat(e.lngLat).setHTML(content(f)).addTo(map);
      });
      map.on("mouseleave", layerId, () => {
        map.getCanvas().style.cursor = "";
        popup.remove();
      });
    } else {
      map.on("click", layerId, (e) => {
        const f = e.features && e.features[0];
        if (f) new Popup({ closeButton: false }).setLngLat(e.lngLat).setHTML(content(f)).addTo(map);
      });
    }
  }

  // What deck.gl calls with the picked object. `templates` is one template for every layer, or one per layer id.
  function deckTooltip(templates) {
    if (!templates) return null;
    return ({ layer, object, index }) => {
      const template = typeof templates === "string" ? templates : layer && templates[layer.id];
      // Points that came as numbers are no objects: deck.gl names the row, and the table knows its attributes.
      const row = object || (index >= 0 ? layer?.props?.data?.rowAt?.(index) : null);
      if (!template || !row) return null;
      return { html: renderTemplate(template, row), style: DECK_TOOLTIP_STYLE };
    };
  }

  const DECK_TOOLTIP_STYLE = { background: "white", color: "black", "border-radius": "3px" };

  /* ----------------------------------------------------------------- call replay */

  // Turn a deck.gl `@@=<path>` accessor string into the per-row function deck expects. The tier emits only
  // the simple field-path form — `@@=source`, `@@=position`, `@@=properties.v` — never a deck *expression*
  // (operators, calls). So `@@=<path>` becomes `row => row.<path>` (walking dotted segments), and anything
  // after `@@=` that is not a plain field path is refused loudly rather than mis-evaluated. This is what lets
  // the row-array layers (ArcLayer, HexagonLayer, TripsLayer) render in a saved page. The notebook widget loads
  // deck.gl's own JSON reader instead (see `deckReader`), since a caller's own layer may use the whole language.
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

  // deck.gl: our own copy where `de_libraries.js` loaded one, else the one a saved page has loaded.
  const deckLibrary = () => global.DE?.deckNames?.deck || global.deck;

  // deck.gl takes a mesh as typed arrays only, which a layer that is written down cannot hold. Each is made once: a map
  // that moves builds its layers again for every frame, and a new mesh would be sent to the graphics card each time.
  const meshes = new WeakMap();
  function meshFrom(written) {
    if (!meshes.has(written)) {
      const attributes = {};
      for (const [name, { value, size }] of Object.entries(written.attributes)) {
        attributes[name] =
          name === "COLOR_0"
            ? { value: Uint8Array.from(value), size, normalized: true }
            : { value: Float32Array.from(value), size };
      }
      const indices = written.indices && { value: Uint32Array.from(written.indices.value), size: 1 };
      meshes.set(written, { attributes, indices });
    }
    return meshes.get(written);
  }

  // The layers a `MapboxOverlay` draws over the map; the overlay is kept on the map so a later `setDeckLayers` (and the
  // animation clock) can swap them.
  function deckLayersFrom(specs) {
    const read = deckReader(deckLibrary());
    return (specs || []).map((spec) => {
      if (spec.data?.columns) {
        const [rest, props] = DE.tableLayer(spec);
        return read(rest).clone(props);
      }
      const { mesh, ...rest } = spec;
      return mesh?.attributes ? read(rest).clone({ mesh: meshFrom(mesh) }) : read(spec);
    });
  }

  // What turns one written layer into a layer of deck.gl. They are serialized in deck's `@@type` JSON. Each layer is
  // built directly from its class in the deck.gl standalone bundle (which ships the layers and `MapboxOverlay` but not
  // the separate `@deck.gl/json` converter), with every `@@=<path>` prop resolved to an accessor function (see
  // `resolveDeckAccessors`).
  function deckReader(deck) {
    // Where deck.gl's own reader is loaded, as the notebook widget does, it takes everything deck's JSON can say.
    if (deck.JSONConverter) {
      const configuration = new deck.JSONConfiguration({ classes: deck });
      const converter = new deck.JSONConverter({ configuration });
      // It copies the data of a layer, and deck.gl takes a copy for new data: a map with a flow would send all of it to
      // the graphics card again for every frame. Rows and GeoJSON have nothing in them to read, so they are put back.
      const plain = (data) => Array.isArray(data) || data?.type === "FeatureCollection";
      return (spec) =>
        plain(spec.data)
          ? converter.convert({ ...spec, data: [] }).clone({ data: spec.data })
          : converter.convert(spec);
    }
    return function (spec) {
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
    };
  }

  // Swap the overlay's layers for `specs`, keeping its tooltips unless new ones are given.
  function setDeckLayers(map, specs, tooltip) {
    if (!map._deOverlay) {
      throw new Error(
        "de_maplibre: setDeckLayers with no deck overlay on the map (addDeckOverlay must come first)"
      );
    }
    map._deckSpecs = specs || [];
    const props = { layers: deckLayersFrom(map._deckSpecs) };
    if (tooltip) props.getTooltip = deckTooltip(tooltip);
    map._deOverlay.setProps(props);
  }

  // The recorded calls that are not a plain method of a MapLibre map, each with what it does. Every other call is a
  // map method and is invoked as one. The names are the ones py-maplibregl's own script answers itself, and a test
  // compares the two lists, so a map drawn here loses nothing it has there.
  const CALLS = {
    addControl(map, type, options, position) {
      map.addControl(makeControl(type, options), position || "top-right");
    },
    // py-maplibregl records a flat [w, s, e, n]; maplibre wants [[w, s], [e, n]].
    fitBounds(map, b, options) {
      const corners = b.length === 4 ? [[b[0], b[1]], [b[2], b[3]]] : b;
      map.fitBounds(corners, options || {});
    },
    addPopup(map, layerId, field, template) {
      bindPopup(map, layerId, field, template, false);
    },
    addTooltip(map, layerId, field, template) {
      bindPopup(map, layerId, field, template, true);
    },
    addMarker(map, spec) {
      const marker = new global.maplibregl.Marker(spec.options || {}).setLngLat(spec.lngLat);
      // The text is set as HTML, as the widget does; the map escapes data before recording it.
      if (spec.popup) {
        marker.setPopup(new global.maplibregl.Popup(spec.popup.options || {}).setHTML(spec.popup.text));
      }
      marker.addTo(map);
    },
    setSourceData(map, sourceId, data) {
      const source = map.getSource(sourceId);
      if (source) source.setData(data);
    },
    // The raw layer specs stay on the map: the animation clock changes a trips layer's `currentTime` on each one and
    // rebuilds the overlay from them (see `DE.startAnimation`).
    addDeckOverlay(map, specs, tooltip) {
      map._deckSpecs = specs || [];
      map._deOverlay = new (deckLibrary().MapboxOverlay)({
        interleaved: true,
        layers: deckLayersFrom(map._deckSpecs),
        getTooltip: deckTooltip(tooltip),
      });
      map.addControl(map._deOverlay);
    },
    setDeckLayers,
    // The part of a file that is in view, which a notebook sends in more detail each time the map comes to rest.
    showImage(map, sourceId, url, coordinates) {
      map.getSource(sourceId)?.updateImage({ url, coordinates });
    },
    showTable(map, layerId, data) {
      setDeckLayers(map, (map._deckSpecs || []).map((spec) => (spec.id === layerId ? { ...spec, data } : spec)));
    },
    // A flow plays by itself, wherever its map is drawn: Python sends no frames.
    playFlow(map, layerId, { duration }) {
      runClocks(map, [{ layerId, start: 0, span: duration, loop: true }]);
    },
    addMapboxDraw(map, options, position, shapes) {
      // The control is written for Mapbox GL and finds its place by class names, which are MapLibre's here.
      const classes = (global.MapboxDraw.constants || {}).classes;
      if (classes) {
        classes.CONTROL_BASE = "maplibregl-ctrl";
        classes.CONTROL_PREFIX = "maplibregl-ctrl-";
        classes.CONTROL_GROUP = "maplibregl-ctrl-group";
      }
      map._deDraw = new global.MapboxDraw(options || {});
      map.addControl(map._deDraw, position);
      if (shapes) map._deDraw.add(shapes);
    },
  };

  // Do one recorded call: a handler of our own, else the map's method of that name. A name that is neither is
  // refused, so a call this page cannot honour stops it instead of being lost.
  function applyCall(map, call) {
    const [name, args] = [call[0], call[1] || []];
    if (Object.prototype.hasOwnProperty.call(CALLS, name)) {
      CALLS[name](map, ...args);
    } else if (typeof map[name] === "function") {
      map[name](...args);
    } else {
      throw new Error("de_maplibre: unknown call " + name);
    }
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
    runClocks(map, clocks);
  }

  // Sweep the time of some layers for as long as the map is there. One loop drives all of a map's clocks, because every
  // step hands the overlay all of its layers.
  function runClocks(map, clocks) {
    if (!clocks.length || !map._deOverlay) return;
    const running = map._deClocks;
    map._deClocks = [...(running || []), ...clocks];
    if (running) return;
    let t0 = null;
    function frame(now) {
      if (map._removed) return;
      if (t0 === null) t0 = now;
      const elapsed = now - t0;
      map._deClocks.forEach(function (c) {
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
      // For whoever comes after the map told of its loading, which it does once.
      map._deReady = true;
      if (typeof onReady === "function") onReady(map);
    });
    return map;
  };

  // Say on the map itself that something could not be drawn. A browser console is where a reader never looks.
  DE.showProblem = function (box, error) {
    console.error(error);
    let note = box.querySelector(".de-live-problem");
    if (!note) {
      note = Object.assign(document.createElement("div"), { className: "de-live-problem" });
      box.appendChild(note);
    }
    note.textContent = error.message;
  };

  DE.clearProblem = (box) => box.querySelector(".de-live-problem")?.remove();

  DE.calls = CALLS;
  DE.replay = replay;
  DE.renderTemplate = renderTemplate;
  DE.deckLayersFrom = deckLayersFrom;
  DE.deckTooltip = deckTooltip;
  DE.DELayerSwitcher = DELayerSwitcher;
  DE.DEInfoBox = DEInfoBox;
  // Exposed so a test can check popup content is HTML-escaped without having to fire a map event.
  DE.propertyHtml = propertyHtml;
  DE.escapeHtml = escapeHtml;
})(typeof window !== "undefined" ? window : this);
