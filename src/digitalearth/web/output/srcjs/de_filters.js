/*
 * de_filters.js — controls a viewer filters a layer with.
 *
 * `addFilterControl` adds one row to a panel in a corner of the map: two sliders for a range, boxes to tick, or a time
 * line with a play button. Each row holds one condition; a layer shows the features that meet all of them and the
 * filter it was drawn with. Nothing goes back to Python, so the figure is what it was.
 */
(function (global) {
  "use strict";

  const DE = global.DE;
  const PLAY_MS = 800;

  /* ------------------------------------------------------------------------------------------------ conditions */

  // Compared only where the feature has a value of the right type: a missing one meets no condition, and MapLibre would
  // report comparing it as an error for every feature.
  function among(column, sample, test) {
    const value = ["get", column];
    return ["case", ["==", ["typeof", value], typeof sample], test(value), false];
  }

  const between = (column, low, high) =>
    among(column, low, (value) => ["all", [">=", value, low], ["<=", value, high]]);

  // A value is looked for as it is, so a column may mix numbers and names, and a missing one is in no list.
  const oneOf = (column, chosen) => ["in", ["get", column], ["literal", chosen]];

  // Set the filter of a row's layers to what they were drawn with and every condition in force.
  function applyFilters(map, layerIds) {
    for (const id of layerIds) {
      const { drawn, conditions } = map._deFilters.get(id);
      const active = [drawn, ...conditions.values()].filter(Boolean);
      const filter = active.length > 1 ? ["all", ...active] : active[0] || null;
      // The outlines of the features that are left out go with them.
      for (const drawnFor of [id, id + "-highlight", id + "-selected"]) {
        if (map.getLayer(drawnFor)) map.setFilter(drawnFor, filter);
      }
    }
  }

  /* --------------------------------------------------------------------------------------------------- the rows */

  const make = (tag, properties = {}, children = []) => {
    const element = Object.assign(document.createElement(tag), properties);
    for (const child of children) element.appendChild(child);
    return element;
  };

  // A date without its midnight, and a number as the reader's own language writes it.
  const shown = (value) =>
    typeof value === "number"
      ? value.toLocaleString(undefined, { maximumFractionDigits: 3, useGrouping: Math.abs(value) >= 10000 })
      : String(value).replace(/T00:00:00(\.0+)?$/, "");

  const slider = (name, last, start) =>
    make("input", { type: "range", min: 0, max: last, step: 1, value: start, ariaLabel: name, title: name });

  // What the places of a slider stand for: the listed values, or even steps from one end to the other.
  function scaleOf({ stops, low, high, steps }) {
    if (stops) return { last: stops.length - 1, at: (place) => stops[place] };
    return { last: steps, at: (place) => (place === steps ? high : low + ((high - low) * place) / steps) };
  }

  const ROWS = {
    range(spec, set) {
      const { last, at } = scaleOf(spec);
      const [from, to] = [slider(spec.label + ": from", last, 0), slider(spec.label + ": to", last, last)];
      const text = make("div", { className: "de-filter-text" });
      const update = (moved) => {
        // An end pushed past the other takes it along, so the two never cross.
        if (Number(from.value) > Number(to.value)) (moved === from ? to : from).value = moved.value;
        const [first, final] = [Number(from.value), Number(to.value)];
        text.textContent = shown(at(first)) + " – " + shown(at(final));
        // The whole range asks nothing, so features without a value stay until the viewer moves an end.
        set(first === 0 && final === last ? null : between(spec.column, at(first), at(final)));
      };
      for (const end of [from, to]) end.addEventListener("input", () => update(end));
      update(from);
      return [text, from, to];
    },

    choice(spec, set) {
      const boxes = spec.choices.map((value) => ({ value, box: make("input", { type: "checkbox", checked: true }) }));
      const update = () => {
        const chosen = boxes.filter(({ box }) => box.checked).map(({ value }) => value);
        set(chosen.length === boxes.length ? null : oneOf(spec.column, chosen));
      };
      return boxes.map(({ value, box }) => {
        box.addEventListener("change", update);
        return make("label", { className: "de-filter-choice" }, [box, document.createTextNode(" " + shown(value))]);
      });
    },

    // `width` steps up to the slider's place, or every step up to it when there is no width.
    window(spec, set) {
      const { last, at } = scaleOf(spec);
      const place = slider(spec.label, last, 0);
      const text = make("div", { className: "de-filter-text" });
      const play = make("button", { type: "button", className: "de-filter-play" });
      let timer = null;
      const update = () => {
        const end = Number(place.value);
        const start = spec.width ? Math.max(0, end - spec.width + 1) : 0;
        text.textContent = start === end ? shown(at(end)) : shown(at(start)) + " – " + shown(at(end));
        set(between(spec.column, at(start), at(end)));
      };
      const run = (going) => {
        clearInterval(timer);
        timer = going ? setInterval(advance, PLAY_MS) : null;
        play.textContent = going ? "❚❚" : "▶";
        play.ariaLabel = play.title = going ? "Pause" : "Play";
      };
      const advance = () => {
        if (place.isConnected === false) return run(false); // the map was closed while it played
        place.value = Number(place.value) >= last ? 0 : Number(place.value) + 1;
        update();
      };
      place.addEventListener("input", () => {
        run(false);
        update();
      });
      play.addEventListener("click", () => run(timer === null));
      run(false);
      update();
      return [text, make("div", { className: "de-filter-time" }, [play, place])];
    },
  };
  ROWS.cumulative = ROWS.window;

  /* --------------------------------------------------------------------------------------------------- the panel */

  class FilterPanel {
    onAdd() {
      this.box = make("div", { className: "maplibregl-ctrl maplibregl-ctrl-group de-filters" });
      return this.box;
    }
    onRemove() {
      this.box.remove();
    }
  }

  // Put one condition in force on some layers, beside the others that are, or take it off with `null`.
  DE.filterBy = function (map, layerIds, name, condition) {
    map._deFilters = map._deFilters || new Map();
    for (const id of layerIds) {
      if (!map._deFilters.has(id)) map._deFilters.set(id, { drawn: map.getFilter(id), conditions: new Map() });
      map._deFilters.get(id).conditions.set(name, condition);
    }
    applyFilters(map, layerIds);
  };

  DE.shownValue = shown;

  DE.calls.addFilterControl = function (map, position, asked, spec) {
    // A layer the page could not draw has nothing to filter, and is no reason to stop drawing the others.
    const layerIds = asked.filter((id) => map.getLayer(id));
    if (!layerIds.length) return;
    map._deFilterPanels = map._deFilterPanels || {};
    if (!map._deFilterPanels[position]) {
      map._deFilterPanels[position] = new FilterPanel();
      map.addControl(map._deFilterPanels[position], position);
    }
    const set = (condition) => DE.filterBy(map, layerIds, spec.column, condition);
    const heading = make("div", { className: "de-filter-name", textContent: spec.label });
    const row = make("div", { className: "de-filter" }, [heading, ...ROWS[spec.kind](spec, set)]);
    map._deFilterPanels[position].box.appendChild(row);
  };
})(typeof window !== "undefined" ? window : globalThis);
