/*
 * de_libraries.js — loads what a map draws with, once per page however many maps ask for it.
 *
 * A notebook has many maps on one page: live widgets, or what an exported notebook holds in its cells. A second copy of
 * deck.gl breaks the layers the first one drew. This reads a `LIBRARIES` table that Python writes before it: the
 * address of each library, by name.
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

// The names deck.gl puts on the page. Another tool there may have a deck.gl of its own, as a Panel dashboard does. It
// would take ours for its own and leave out what else it needs, and two versions under one name refuse each other.
const DECK_NAMES = ["deck", "luma", "loaders", "mathgl", "probe"];

// Put these values under those names, and return the ones that were there.
function exchangeDeck(values) {
  const held = {};
  for (const name of DECK_NAMES) {
    held[name] = globalThis[name];
    if (values[name] === undefined) delete globalThis[name];
    else globalThis[name] = values[name];
  }
  return held;
}

// Run a script of deck.gl with its names on the page only while it runs, and keep them as `DE.deckNames`. It is fetched
// first, so that no script of another tool can run in between.
async function loadDeckScript(address) {
  const DE = globalThis.DE;
  const text = await fetch(address).then((answer) => (answer.ok ? answer.text() : null), () => null);
  // A page that may not fetch it can still load it, with its names left on the page.
  if (text === null) return loadScript(address);
  const script = document.createElement("script");
  script.textContent = text + "\n//# sourceURL=" + address;
  const define = globalThis.define;
  const amd = define?.amd;
  const theirs = exchangeDeck(DE.deckNames || {});
  if (amd) define.amd = undefined;
  document.head.appendChild(script);
  if (amd) define.amd = amd;
  DE.deckNames = exchangeDeck(theirs);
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
      if (name === "deck" || name === "deckJson") await loadDeckScript(script);
      else if (name !== "maplibre" || !globalThis.maplibregl) await loadScript(script);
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
