/*
 * de_widget.js — the tier's own notebook widget, the live counterpart of a saved page.
 *
 * It draws a map with the same runtime a saved page uses (`de_maplibre.js`), so a call, a control or a behaviour is
 * written once and works in both. What is added here is what only a notebook has: a model to take calls from as they
 * are made, and to report clicks, moves and drawn shapes to.
 *
 * Python assembles the module in this order: maplibre-gl, `de_maplibre.js`, the behaviours, a `LIBRARIES` table of the
 * addresses the saved pages load too, and this file. It is an anywidget module: its default export has a `render`.
 */

/* -------------------------------------------------------------------------------------------------- libraries */

// Which libraries a list of calls needs, in the order they have to be loaded. maplibre-gl is always there; the rest
// are large, and most maps use none of them.
function librariesFor(calls, mapOptions) {
  const names = new Set((calls || []).map((call) => call[0]));
  const needed = [];
  if (names.has("addDeckOverlay") || names.has("setDeckLayers")) needed.push("h3", "deck", "deckJson");
  if (names.has("addMapboxDraw")) needed.push("draw");
  const archived = (calls || []).some(
    ([name, args]) => name === "addSource" && String((args[1] && args[1].url) || "").startsWith("pmtiles://")
  );
  if (archived || JSON.stringify((mapOptions && mapOptions.style) || "").includes("pmtiles://")) needed.push("pmtiles");
  return needed;
}

// Load one script, once per page however many maps ask for it. A page with an AMD loader (a classic notebook, Voila)
// would have these scripts register with it and never define their global, so it is hidden while each one runs.
function loadScript(address) {
  return new Promise((resolve, reject) => {
    const script = document.createElement("script");
    const define = globalThis.define;
    const amd = define && define.amd;
    if (amd) define.amd = undefined;
    const done = (settle) => () => {
      if (amd) define.amd = amd;
      settle();
    };
    script.onload = done(resolve);
    script.onerror = done(() => reject(new Error("could not load " + address)));
    script.src = address;
    document.head.appendChild(script);
  });
}

// One at a time, over every map on the page: two maps asking together must not both hide the AMD loader.
function loadLibraries(names) {
  const DE = globalThis.DE;
  DE.libraries = DE.libraries || {};
  for (const name of names) {
    if (DE.libraries[name]) continue;
    const { script, style } = LIBRARIES[name];
    DE.libraries[name] = (DE.lastLoad || Promise.resolve()).then(async () => {
      if (style) {
        const link = Object.assign(document.createElement("link"), { rel: "stylesheet", href: style });
        document.head.appendChild(link);
      }
      await loadScript(script);
      if (name === "pmtiles") {
        globalThis.maplibregl.addProtocol("pmtiles", new globalThis.pmtiles.Protocol().tile);
      }
    });
    // A failed load is reported to the map that asked, and may be tried again by the next one.
    DE.lastLoad = DE.libraries[name].catch(() => {
      delete DE.libraries[name];
    });
  }
  return Promise.all(names.map((name) => DE.libraries[name]));
}

/* ------------------------------------------------------------------------------------------------ what is reported */

const place = (position) => ({ lng: position.lng, lat: position.lat });

function viewOf(map) {
  const bounds = map.getBounds();
  return {
    center: place(map.getCenter()),
    zoom: map.getZoom(),
    bearing: map.getBearing(),
    pitch: map.getPitch(),
    bounds: { _sw: place(bounds.getSouthWest()), _ne: place(bounds.getNorthEast()) },
  };
}

// Tell the model what the viewer does. Python listens to these properties.
function reportTo(model, map) {
  const report = (name, value) => {
    model.set(name, value);
    model.save_changes();
  };
  let clicks = 0;
  // Counted, because a property set to what it already holds is not a change: the same place clicked twice would be
  // reported once.
  map.on("click", (event) => report("clicked", { ...place(event.lngLat), count: ++clicks }));
  map.on("moveend", () => report("view_state", viewOf(map)));
  map.once("load", () => report("view_state", viewOf(map)));
  map.on("draw.selectionchange", (event) => report("draw_features_selected", event.features));
  for (const [event, property] of [
    ["draw.create", "draw_features_created"],
    ["draw.update", "draw_features_updated"],
    ["draw.delete", "draw_features_deleted"],
  ]) {
    map.on(event, (drawn) => {
      model.set("draw_feature_collection_all", map._deDraw.getAll());
      report(property, drawn.features);
    });
  }
}

/* ------------------------------------------------------------------------------------------------------ the widget */

// Say on the map itself that something could not be drawn. A browser console is where a notebook reader never looks.
function showProblem(box, error) {
  console.error(error);
  let note = box.querySelector(".de-live-problem");
  if (!note) {
    note = Object.assign(document.createElement("div"), { className: "de-live-problem" });
    box.appendChild(note);
  }
  note.textContent = error.message;
}

async function render({ model, el }) {
  const box = Object.assign(document.createElement("div"), { className: "de-live-map" });
  box.style.height = model.get("height");
  el.appendChild(box);

  let map = null;
  let closed = false;
  // Calls are done in the order they were made, each after whatever library it needs. One that fails is shown and the
  // rest still run: a map without its last layer says more than no map.
  let work = Promise.resolve();
  const replay = (calls) => {
    work = work
      .then(() => loadLibraries(librariesFor(calls)))
      .then(() => {
        for (const call of closed ? [] : calls || []) {
          try {
            globalThis.DE.replay(map, [call]);
          } catch (error) {
            showProblem(box, error);
          }
        }
      })
      .catch((error) => showProblem(box, error));
    return work;
  };
  const onMessage = (message) => replay(message.calls);

  const options = model.get("map_options") || {};
  try {
    await loadLibraries(librariesFor([], options));
    map = new globalThis.maplibregl.Map({ ...options, container: box });
  } catch (error) {
    showProblem(box, error);
    return undefined;
  }
  // The maps on the page, newest last: a script beside the widget, or a reader at the console, can reach them.
  globalThis.DE.live = [...(globalThis.DE.live || []), map];
  reportTo(model, map);
  map.on("load", async () => {
    await replay(model.get("calls"));
    model.on("msg:custom", onMessage);
    // Python has held its calls until now, and sends them when this turns true.
    model.set("_rendered", true);
    model.save_changes();
  });
  return () => {
    closed = true;
    model.off("msg:custom", onMessage);
    globalThis.DE.live = globalThis.DE.live.filter((held) => held !== map);
    map.remove();
  };
}

export default { render };
