/*
 * de_columns.js — a large table that was sent as numbers, for deck.gl to draw.
 *
 * `web/builders/columns.py` writes the bytes and says what is in them. Here they become typed arrays, which deck.gl
 * hands to the graphics card without making an object of every feature.
 */
(function (global) {
  "use strict";

  const DE = global.DE;

  const ARRAYS = { float64: Float64Array, float32: Float32Array, uint32: Uint32Array, uint8: Uint8Array };

  // The bytes behind a base64 text.
  DE.bytesOf = function (text) {
    const raw = atob(text);
    const bytes = new Uint8Array(raw.length);
    for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
    return bytes;
  };

  const numbersOf = ({ type, value }) => new ARRAYS[type](DE.bytesOf(value).buffer);

  // What a tooltip reads of a row: the attributes that were sent, which are kept by feature.
  function attributesOf(feature, properties) {
    const names = Object.keys(properties || {});
    return (row) => ({
      properties: Object.fromEntries(names.map((name) => [name, properties[name][feature ? feature[row] : row]])),
    });
  }

  // Points, as the GeoJSON layer takes them: groups of points, lines and polygons, of which two are empty.
  function pointsFrom({ position }, size) {
    const group = (positions, count) => {
      const ids = { value: Uint32Array.from({ length: count }, (_, row) => row), size: 1 };
      const starts = { value: new Uint32Array(1), size: 1 };
      return {
        positions: { value: positions, size },
        featureIds: ids,
        globalFeatureIds: ids,
        pathIndices: starts,
        polygonIndices: starts,
        primitivePolygonIndices: starts,
        properties: [],
        numericProps: {},
      };
    };
    const none = () => group(new Float64Array(0), 0);
    return { points: group(position, position.length / size), lines: none(), polygons: none() };
  }

  // Polygons, a row for each part. Its corners are a view into the one list, and its holes are where each starts.
  function polygonsFrom({ position, ring, part, shape, feature }, size, properties) {
    const attributes = properties && attributesOf(feature, properties);
    const rows = [];
    let at = 0;
    for (let each = 0; each + 1 < part.length; each++) {
      while (shape && shape[at + 1] <= each) at++;
      const [first, last] = [ring[part[each]], ring[part[each + 1]]];
      const polygon = { positions: position.subarray(size * first, size * last) };
      const holes = Array.from(ring.subarray(part[each] + 1, part[each + 1]), (start) => size * (start - first));
      if (holes.length) polygon.holeIndices = holes;
      rows.push(attributes ? { polygon, ...attributes(shape ? at : each) } : { polygon });
    }
    return rows;
  }

  // Each table is read once: an animated map builds its layers again for every frame.
  const tables = new WeakMap();

  // Take a written layer apart: what is still to be read as deck.gl's JSON, and the props the numbers make.
  DE.tableLayer = function (spec) {
    const { data, ...rest } = spec;
    if (!tables.has(data)) {
      const columns = Object.fromEntries(Object.entries(data.columns).map(([name, each]) => [name, numbersOf(each)]));
      const { size } = data.columns.position;
      const asGeoJson = spec["@@type"] === "GeoJsonLayer";
      let made;
      if (columns.part) made = polygonsFrom(columns, size, data.properties);
      else if (asGeoJson) made = pointsFrom(columns, size);
      else {
        const attribute = (name) => "get" + name[0].toUpperCase() + name.slice(1);
        made = { length: columns.position.length / size, attributes: {} };
        for (const name of ["position", "color"]) {
          if (columns[name]) {
            made.attributes[attribute(name)] = { value: columns[name], size: data.columns[name].size };
          }
        }
      }
      if (!Array.isArray(made)) made.rowAt = attributesOf(columns.feature, data.properties);
      tables.set(data, made);
    }
    // The GeoJSON layer fills the holes of polygons that come as numbers. The one it draws them with does not, and has
    // the same settings.
    if (data.columns.part) rest["@@type"] = "PolygonLayer";
    const props = { data: tables.get(data) };
    if (data.columns.part) {
      Object.assign(props, { positionFormat: data.columns.position.size === 3 ? "XYZ" : "XY", _normalize: false });
    }
    return [{ ...rest, data: [] }, props];
  };
})(typeof window !== "undefined" ? window : globalThis);
