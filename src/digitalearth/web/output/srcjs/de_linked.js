/*
 * de_linked.js — a table and charts that go with the map, and a layer that keeps itself up to date.
 *
 * `addAttributeTable` lists the features of a layer the map shows now, and shares its selection with the map.
 * `addLinkedChart` counts them in bars; a click on a bar filters the layer to it. `followData` reads a layer's features
 * from an address again and again. None of them needs Python, so they work on a saved page.
 */
(function (global) {
  "use strict";

  const DE = global.DE;

  const make = (tag, properties = {}, children = []) => {
    const element = Object.assign(document.createElement(tag), properties);
    for (const child of children) element.appendChild(child);
    return element;
  };

  // The features of a layer on the map now, by row number. One cut by a tile's edge is found once for each part.
  function featuresShown(map, layerId) {
    const rows = new Map();
    for (const feature of map.queryRenderedFeatures({ layers: [layerId] })) {
      if (feature.id != null) rows.set(feature.id, feature.properties);
    }
    return rows;
  }

  // A panel in a corner that follows the map: `update` runs each time the map comes to rest.
  class LinkedPanel {
    constructor(className, title, update) {
      this.box = make("div", { className: "maplibregl-ctrl maplibregl-ctrl-group de-linked " + className }, [
        make("div", { className: "de-linked-title", textContent: title }),
      ]);
      this.update = update;
    }
    onAdd(map) {
      this.map = map;
      map.on("idle", this.update);
      return this.box;
    }
    onRemove() {
      this.map.off("idle", this.update);
      this.box.remove();
    }
  }

  /* --------------------------------------------------------------------------------------------------- the table */

  // Numbers before text, each in its own order, or all of that the other way round. What is missing is last either way.
  function compare(a, b, down) {
    const missing = (value) => value === null || value === undefined;
    if (missing(a) || missing(b)) return missing(a) - missing(b);
    const turn = down ? -1 : 1;
    if (typeof a !== typeof b) return typeof a === "number" ? -turn : turn;
    return a < b ? -turn : a > b ? turn : 0;
  }

  DE.calls.addAttributeTable = function (map, position, layerId, { title, columns, rows }) {
    if (!map.getLayer(layerId)) return;
    const body = make("tbody");
    const note = make("div", { className: "de-linked-note" });
    let sorted = null;
    let shownNow = "";
    const chosen = () => map._deSelection.layers.get(layerId).chosen;

    const mark = (scroll) => {
      for (const row of body.children) {
        row.className = chosen().has(row.featureId) ? "de-chosen" : "";
        if (scroll && row.className) {
          row.scrollIntoView({ block: "nearest" });
          scroll = false;
        }
      }
    };

    const update = () => {
      const found = [...featuresShown(map, layerId)].sort(([a], [b]) => a - b);
      if (sorted) {
        const { column, down } = sorted;
        found.sort(([, a], [, b]) => compare(a[column], b[column], down));
      }
      // The map comes to rest after every change, its own outlines included. The rows are written again only when they
      // differ, so the table does not jump while it is read.
      const now = JSON.stringify([found.map(([id]) => id), sorted, found.map(([, held]) => columns.map((c) =>
      held[c]))]); if (now === shownNow) return;
      shownNow = now;
      body.replaceChildren(
        ...found.slice(0, rows).map(([id, held]) => {
          const cells = columns.map((column) => make("td", { textContent: DE.shownValue(held[column] ?? "") }));
          const row = make("tr", { featureId: id }, cells);
          row.addEventListener("click", (event) => {
            const adding = event.shiftKey || event.ctrlKey || event.metaKey;
            const ids = new Set(adding ? chosen() : []);
            if (!ids.delete(id)) ids.add(id);
            map._deSelection.chooseIn(layerId, ids);
          });
          return row;
        })
      );
      const more = found.length > rows ? "; the first " + rows + " are listed" : "";
      note.textContent = found.length + " on the map" + more;
      mark(false);
    };

    const heads = columns.map((column) => {
      const head = make("th", { textContent: column, title: "Sort by " + column });
      head.addEventListener("click", () => {
        sorted = { column, down: sorted !== null && sorted.column === column && !sorted.down };
        update();
      });
      return head;
    });
    const table = make("table", { className: "de-table-grid" }, [make("thead", {}, [make("tr", {}, heads)]), body]);
    const panel = new LinkedPanel("de-table", title, update);
    panel.box.append(make("div", { className: "de-table-rows" }, [table]), note);
    map.addControl(panel, position);
    map.on("de.select", () => mark(true));
  };

  /* ---------------------------------------------------------------------------------------------------- the chart */

  // Which bar a value belongs to; -1 for none. The last bar of a range takes its upper end too.
  function barOf(bars, value) {
    if (value === null || value === undefined) return -1;
    return bars.findIndex((bar, index) => {
      if ("value" in bar) return bar.value === value;
      const under = index === bars.length - 1 ? value <= bar.high : value < bar.high;
      return typeof value === "number" && value >= bar.low && under;
    });
  }

  function countsOf(bars, column, held) {
    const counts = bars.map(() => 0);
    for (const properties of held) {
      const index = barOf(bars, properties[column]);
      if (index >= 0) counts[index]++;
    }
    return counts;
  }

  // The features one of the chosen bars counts, as a MapLibre filter.
  function conditionOf(bars, column, chosen) {
    if (!chosen.size) return null;
    const value = ["get", column];
    const parts = [...chosen].map((index) => {
      const bar = bars[index];
      if ("value" in bar) return ["==", value, bar.value];
      const last = index === bars.length - 1;
      return ["all", [">=", value, bar.low], [last ? "<=" : "<", value, bar.high]];
    });
    const any = ["any", ...parts];
    // Comparing a missing value with a number is an error for every feature that has none.
    return "value" in bars[0] ? any : ["case", ["==", ["typeof", value], "number"], any, false];
  }

  DE.calls.addLinkedChart = function (map, position, asked, { title, column, color, bars }) {
    const layerIds = asked.filter((id) => map.getLayer(id));
    if (!layerIds.length) return;
    const chosen = new Set();
    const source = map.getSource(map.getLayer(layerIds[0]).source);
    const rows = bars.map((bar, index) => {
      const [all, now] = ["de-bar-all", "de-bar-now"].map((className) => make("span", { className }));
      now.style.background = color;
      const count = make("span", { className: "de-bar-count" });
      const track = make("span", { className: "de-bar-track" }, [all, now]);
      const label = make("span", { className: "de-bar-label", textContent: bar.label, title: bar.label });
      const row = make("button", { type: "button", className: "de-bar" }, [label, track, count]);
      row.addEventListener("click", () => {
        if (!chosen.delete(index)) chosen.add(index);
        rows.forEach((each, i) => each.row.classList.toggle("de-chosen", chosen.has(i)));
        // Named after the chart, so it is met together with a filter control on the same column.
        DE.filterBy(map, layerIds, "chart " + column, conditionOf(bars, column, chosen));
      });
      return { row, all, now, count };
    });
    const update = () => {
      const every = source.serialize().data.features.map((feature) => feature.properties || {});
      const totals = countsOf(bars, column, every);
      const counts = countsOf(bars, column, featuresShown(map, layerIds[0]).values());
      const most = Math.max(1, ...totals);
      rows.forEach(({ all, now, count }, index) => {
        all.style.width = (100 * totals[index]) / most + "%";
        now.style.width = (100 * counts[index]) / most + "%";
        count.textContent = counts[index];
      });
    };
    const panel = new LinkedPanel("de-chart", title, update);
    panel.box.append(...rows.map(({ row }) => row));
    map.addControl(panel, position);
  };

  /* ------------------------------------------------------------------------------------------------- live features */

  DE.calls.followData = function (map, sourceId, { url, every }) {
    const source = map.getSource(sourceId);
    if (!source) return;
    let last = "";
    let failed = false;
    let reading = false;
    // One read may take as long as the wait between two, and half a minute at least. Without an end, one answer that
    // never comes would stop them all.
    const longest = Math.max(every, 30) * 1000;
    // Features are numbered by their place in the answer, so a number stands for another feature in the next one.
    const forget = () => {
      const selection = map._deSelection;
      for (const [id, held] of selection ? selection.layers : []) {
        if (held.source === sourceId && held.chosen.size) selection.chooseIn(id, new Set());
      }
    };
    const read = async () => {
      // A page nobody looks at asks for nothing. While an answer is on its way none is asked for either: the late one
      // would replace what came after it.
      if (document.hidden || reading) return;
      reading = true;
      try {
        const answer = await fetch(url, { cache: "no-store", signal: AbortSignal.timeout(longest) });
        if (!answer.ok) throw new Error("the server answered " + answer.status);
        const text = await answer.text();
        if (text !== last) {
          const data = JSON.parse(text);
          if (data.type !== "FeatureCollection") throw new Error("the answer is not a GeoJSON FeatureCollection");
          last = text;
          if (map.getSource(sourceId) === source) {
            forget();
            source.setData(data);
          }
        }
        if (failed) DE.clearProblem(map.getContainer());
        failed = false;
      } catch (error) {
        failed = true;
        // What was read last stays on the map, and the next time may go better.
        DE.showProblem(map.getContainer(), new Error("Live data: " + error.message));
      } finally {
        reading = false;
      }
    };
    const timer = setInterval(read, every * 1000);
    map.once("remove", () => clearInterval(timer));
    // Whoever takes a picture of the map waits for these.
    map._deAwaited = (map._deAwaited || 0) + 1;
    return read().finally(() => (map._deAwaited -= 1));
  };

  DE.linked = { barOf, countsOf, conditionOf, compare };
})(typeof window !== "undefined" ? window : globalThis);
