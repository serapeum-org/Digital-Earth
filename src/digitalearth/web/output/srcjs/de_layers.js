/*
 * de_layers.js — the layer panel: rows to switch layers on and off, sliders to dim them, and groups.
 *
 * A row stands for one layer as Python describes it, which may be several on the page: a cluster has its counts, a line
 * its arrowheads, and an outlined layer its outlines. They are switched and dimmed together. Layers of deck.gl are
 * switched and dimmed in the list the overlay is drawn from.
 */
(function (global) {
  "use strict";

  const DE = global.DE;

  // The paint properties that make each layer type fainter.
  const OPACITIES = {
    background: ["background-opacity"],
    circle: ["circle-opacity", "circle-stroke-opacity"],
    fill: ["fill-opacity"],
    "fill-extrusion": ["fill-extrusion-opacity"],
    heatmap: ["heatmap-opacity"],
    line: ["line-opacity"],
    raster: ["raster-opacity"],
    symbol: ["text-opacity", "icon-opacity"],
  };

  // The outlines drawn for a layer in the page. They are seen by the state of a feature, so they are not dimmed.
  const outlinesOf = (map, id) => [id + "-highlight", id + "-selected"].filter((each) => map.getLayer(each));

  const deckSpec = (map, id) => (map._deckSpecs || []).find((spec) => spec.id === id);

  // Shaded relief, terrain and a caller's own drawing have no opacity to set.
  const canDim = (map, id) => {
    const layer = map.getLayer(id);
    return Boolean(deckSpec(map, id) || !layer || layer.type === "custom" || OPACITIES[layer.type]);
  };

  function redrawDeck(map) {
    DE.calls.setDeckLayers(map, map._deckSpecs);
  }

  function switchRow(map, row, on) {
    let redraw = false;
    for (const id of row.layers) {
      const spec = deckSpec(map, id);
      if (spec) {
        spec.visible = on;
        redraw = true;
        continue;
      }
      if (!map.getLayer(id)) continue;
      for (const each of [id, ...outlinesOf(map, id)]) {
        map.setLayoutProperty(each, "visibility", on ? "visible" : "none");
      }
    }
    if (redraw) redrawDeck(map);
  }

  // `share` is of what the layer was drawn with: at 1 it looks as it did. An opacity that is an expression is
  // multiplied where MapLibre allows it. It does not for one that follows the zoom, which is then replaced.
  function dimRow(map, row, share, drawn) {
    let redraw = false;
    for (const id of row.layers) {
      const spec = deckSpec(map, id);
      if (spec) {
        if (!drawn.has(id)) drawn.set(id, spec.opacity ?? 1);
        spec.opacity = drawn.get(id) * share;
        redraw = true;
        continue;
      }
      const layer = map.getLayer(id);
      for (const property of (layer && OPACITIES[layer.type]) || []) {
        const key = id + " " + property;
        if (!drawn.has(key)) drawn.set(key, map.getPaintProperty(id, property) ?? 1);
        const was = drawn.get(key);
        let now = was;
        if (typeof was === "number") now = was * share;
        else if (share < 1) now = JSON.stringify(was).includes('["zoom"]') ? share : ["*", share, was];
        map.setPaintProperty(id, property, now);
      }
    }
    if (redraw) redrawDeck(map);
  }

  const make = (tag, properties = {}, children = []) => {
    const element = Object.assign(document.createElement(tag), properties);
    for (const child of children) element.appendChild(child);
    return element;
  };

  const tick = (text, checked, className) => {
    const box = make("input", { type: "checkbox", checked });
    return [box, make("label", { className }, [box, document.createTextNode(" " + text)])];
  };

  class LayerPanel {
    constructor({ rows, opacity, theme }) {
      this.rows = rows;
      this.opacity = opacity;
      this.theme = theme;
    }

    onAdd(map) {
      this.box = make("div", {
        className: "maplibregl-ctrl maplibregl-ctrl-group de-layer-switcher de-theme-" + this.theme,
      });
      const groups = new Map();
      for (const row of this.rows) {
        const [box, label] = tick(row.label, row.visible, "de-ls-row");
        const parts = [label];
        if (this.opacity && row.layers.some((id) => canDim(map, id))) {
          const name = "Opacity of " + row.label;
          const slider = make("input", { type: "range", min: 0, max: 100, value: 100, ariaLabel: name, title: name });
          const drawn = new Map();
          slider.addEventListener("input", () => dimRow(map, row, Number(slider.value) / 100, drawn));
          parts.push(slider);
        }
        const line = make("div", { className: "de-layer" }, parts);
        if (!row.group) {
          box.addEventListener("change", () => switchRow(map, row, box.checked));
          this.box.appendChild(line);
          continue;
        }
        if (!groups.has(row.group)) groups.set(row.group, this.addGroup(map, row.group));
        groups.get(row.group).add(row, box, line);
      }
      return this.box;
    }

    // A group is switched as a whole and remembers what was on in it.
    addGroup(map, name) {
      const [whole, heading] = tick(name, true, "de-ls-row de-layer-group");
      const list = make("div", { className: "de-layer-members" });
      this.box.appendChild(heading);
      this.box.appendChild(list);
      const members = [];
      const update = () => members.forEach(([row, box]) => switchRow(map, row, whole.checked && box.checked));
      whole.addEventListener("change", () => {
        members.forEach(([, box]) => (box.disabled = !whole.checked));
        update();
      });
      return {
        add(row, box, line) {
          members.push([row, box]);
          box.addEventListener("change", update);
          list.appendChild(line);
        },
      };
    }

    onRemove() {
      this.box.remove();
    }
  }

  DE.calls.addLayerPanel = (map, position, options) => map.addControl(new LayerPanel(options), position);
})(typeof window !== "undefined" ? window : globalThis);
