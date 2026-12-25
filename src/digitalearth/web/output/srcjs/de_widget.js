/*
 * de_widget.js — the tier's own notebook widget, the live counterpart of a saved page.
 *
 * It draws a map with the same runtime a saved page uses (`de_maplibre.js`), so a call, a control or a behaviour is
 * written once and works in both. What is added here is what only a notebook has: a model to take calls from as they
 * are made, and to report clicks, moves and drawn shapes to.
 *
 * Python assembles the module in this order: maplibre-gl, `de_maplibre.js`, the behaviours, a `LIBRARIES` table of the
 * addresses the saved pages load too, `de_libraries.js`, and this file. It is an anywidget module: its default export
 * has a `render`.
 */

/* -------------------------------------------------------------------------------------------------- libraries */

// Which libraries a list of calls needs, in the order they have to be loaded. maplibre-gl is always there; the rest
// are large, and most maps use none of them.
function librariesFor(calls, mapOptions) {
  const names = new Set((calls || []).map((call) => call[0]));
  const needed = [];
  if (names.has("addDeckOverlay") || names.has("setDeckLayers")) needed.push("h3", "deck", "deckJson");
  if (names.has("addMapboxDraw")) needed.push("draw");
  const reads = (scheme) =>
    (calls || []).some(([name, args]) => name === "addSource" && String(args[1]?.url || "").startsWith(scheme));
  if (reads("pmtiles://") || JSON.stringify(mapOptions?.style || "").includes("pmtiles://")) needed.push("pmtiles");
  if (reads("cog://")) needed.push("cog");
  return needed;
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
  map.on("de.select", ({ selected, bounds }) => report("selected", { selected, bounds }));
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

const showProblem = (box, error) => globalThis.DE.showProblem(box, error);

// Resolves once an element has a width. A notebook fills a cell before it puts it on the page, and a map made then is
// 400 x 300 pixels and stays so: maplibre-gl ignores the first change of size it hears of, and that is the one here.
const onceSized = (element) =>
  new Promise((resolve) => {
    const watch = new ResizeObserver(() => {
      if (!element.clientWidth) return;
      watch.disconnect();
      resolve();
    });
    watch.observe(element);
  });

function render({ model, el }) {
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

  const start = async () => {
    const options = model.get("map_options") || {};
    await loadLibraries(librariesFor([], options));
    await onceSized(box);
    if (closed) return;
    map = new globalThis.maplibregl.Map({ ...options, container: box });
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
  };
  // Not waited for: the notebook may put the cell on the page only after this function is done.
  start().catch((error) => showProblem(box, error));
  return () => {
    closed = true;
    if (!map) return;
    model.off("msg:custom", onMessage);
    globalThis.DE.live = globalThis.DE.live.filter((held) => held !== map);
    map.remove();
  };
}

export default { render };
