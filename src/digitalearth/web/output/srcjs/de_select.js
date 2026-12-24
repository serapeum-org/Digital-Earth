/*
 * de_select.js — features a viewer picks out on the map.
 *
 * `selectLayer` makes one layer selectable. A click selects a feature, Shift or Ctrl adds to the selection or takes
 * from it, a click beside every feature clears it, and dragging with Shift held selects what the box touches. The
 * selected features are outlined. The map says so with a `de.select` event, which the notebook widget passes on to
 * Python.
 */
(function (global) {
  "use strict";

  const DE = global.DE;
  const SMALLEST_BOX = 4;

  class Selection {
    constructor(map) {
      this.map = map;
      // By layer: its source, the state that shows an outline, and the ids of the selected features.
      this.layers = new Map();
      // Dragging with Shift zooms to a box otherwise, and one drag cannot do both.
      map.boxZoom.disable();
      map.on("click", (event) => this.clicked(event));
      map.on("mousedown", (event) => this.pressed(event));
    }

    add(layerId, source, state) {
      this.layers.set(layerId, { source, state, chosen: new Set() });
    }

    // The ids at a place or in a box, by layer. A feature cut by a tile's edge is found once for each part.
    found(where) {
      const ids = new Map([...this.layers.keys()].map((layerId) => [layerId, new Set()]));
      const features = this.map.queryRenderedFeatures(where, { layers: [...this.layers.keys()] });
      for (const feature of features) if (feature.id != null) ids.get(feature.layer.id).add(feature.id);
      return { ids, features };
    }

    choose(ids, bounds) {
      for (const [layerId, held] of this.layers) {
        const wanted = ids.get(layerId);
        const mark = (id, on) => this.map.setFeatureState({ source: held.source, id }, { [held.state]: on });
        for (const id of held.chosen) if (!wanted.has(id)) mark(id, false);
        for (const id of wanted) if (!held.chosen.has(id)) mark(id, true);
        held.chosen = wanted;
      }
      const selected = Object.fromEntries(
        [...this.layers].map(([layerId, { chosen }]) => [layerId, [...chosen].sort((a, b) => a - b)])
      );
      this.map.fire("de.select", { selected, bounds });
    }

    // Choose features of one layer from outside the map, and leave the other layers as they are.
    chooseIn(layerId, wanted) {
      const kept = [...this.layers].map(([each, { chosen }]) => [each, new Set(each === layerId ? wanted : chosen)]);
      this.choose(new Map(kept), null);
    }

    clicked({ point, originalEvent }) {
      const { features } = this.found(point);
      const top = features.find((feature) => feature.id != null);
      const adding = originalEvent.shiftKey || originalEvent.ctrlKey || originalEvent.metaKey;
      if (!top && adding) return;
      const kept = [...this.layers].map(([layerId, { chosen }]) => [layerId, new Set(adding ? chosen : [])]);
      const ids = new Map(kept);
      if (top) {
        const picked = ids.get(top.layer.id);
        if (!picked.delete(top.id)) picked.add(top.id);
      }
      this.choose(ids, null);
    }

    pressed(event) {
      if (!event.originalEvent.shiftKey || event.originalEvent.button !== 0) return;
      event.preventDefault(); // the map would pan
      const start = event.point;
      const box = Object.assign(document.createElement("div"), { className: "de-select-box" });
      this.map.getContainer().appendChild(box);
      // Listened to on the document, so letting go outside the map ends the box too.
      const at = (moved) => {
        const edge = this.map.getCanvasContainer().getBoundingClientRect();
        return { x: moved.clientX - edge.left, y: moved.clientY - edge.top };
      };
      const corners = (end) => [
        [Math.min(start.x, end.x), Math.min(start.y, end.y)],
        [Math.max(start.x, end.x), Math.max(start.y, end.y)],
      ];
      const draw = (moved) => {
        const [[left, top], [right, bottom]] = corners(at(moved));
        const pixels = { left, top, width: right - left, height: bottom - top };
        for (const side in pixels) box.style[side] = pixels[side] + "px";
      };
      const finish = (released) => {
        document.removeEventListener("mousemove", draw);
        document.removeEventListener("mouseup", finish);
        box.remove();
        const [low, high] = corners(at(released));
        // Hardly moved: a click with Shift held, which has its own meaning.
        if (high[0] - low[0] < SMALLEST_BOX && high[1] - low[1] < SMALLEST_BOX) return;
        // All four corners: on a map that is turned, the outermost degrees are at any of them.
        const places = [low, [high[0], low[1]], high, [low[0], high[1]]].map((at) => this.map.unproject(at));
        const [lngs, lats] = [places.map((place) => place.lng), places.map((place) => place.lat)];
        this.choose(this.found([low, high]).ids, [
          Math.min(...lngs),
          Math.min(...lats),
          Math.max(...lngs),
          Math.max(...lats),
        ]);
      };
      document.addEventListener("mousemove", draw);
      document.addEventListener("mouseup", finish);
    }
  }

  DE.calls.selectLayer = function (map, layerId, options) {
    map._deSelection = map._deSelection || new Selection(map);
    const state = "selected:" + layerId;
    map._deSelection.add(layerId, DE.addOutline(map, layerId, "-selected", state, options), state);
  };
})(typeof window !== "undefined" ? window : globalThis);
