/*
 * de_libraries.js — loads what a map draws with, once per page however many maps ask for it.
 *
 * A notebook has many maps on one page: live widgets, or the pages an exported notebook holds in its cells. A second copy
 * of deck.gl breaks the layers the first one drew. It reads a `LIBRARIES` table that Python writes before it: the address
 * of each library, by name.
 */

// Load one script, once per page however many maps ask for it. A page with an AMD loader (a classic notebook, Voila)
// would have these scripts register with it and never define their global, so it is hidden while each one runs.
function loadScript(address) {
  return new Promise((resolve, reject) => {
    const script = document.createElement("script");
    const define = globalThis.define;
    const amd = define?.amd;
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
      // Two copies of the engine would not recognise each other's objects, so a page that has it keeps the one it has.
      if (name !== "maplibre" || !globalThis.maplibregl) await loadScript(script);
      if (name === "pmtiles") {
        globalThis.maplibregl.addProtocol("pmtiles", new globalThis.pmtiles.Protocol().tile);
      }
      if (name === "cog") globalThis.maplibregl.addProtocol("cog", DE.cogProtocol);
    });
    // A failed load is reported to the map that asked, and may be tried again by the next one.
    DE.lastLoad = DE.libraries[name].catch(() => {
      delete DE.libraries[name];
    });
  }
  return Promise.all(names.map((name) => DE.libraries[name]));
}
