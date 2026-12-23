/*
 * de_cog.js — raster files the page reads by itself.
 *
 * A `cog://` source names one Cloud Optimized GeoTIFF, and the page fetches only the parts it shows. The file is read
 * by `@geomatico/maplibre-cog-protocol`, which `htmldoc.py` and `de_widget.js` load for the maps that need it. What is
 * done here is the colour: Python has worked out the limits and the colour table, so the page paints a value as the
 * inline route and the colour key do. A source without `colors` is painted as the file itself says.
 */
(function (global) {
  "use strict";

  const DE = global.DE;
  const SCHEME = "cog://";
  const YCBCR = 6;

  /* ------------------------------------------------------------------------------------------ one pixel's colour */

  const unit = (value, [low, high]) => Math.min(1, Math.max(0, (value - low) / (high - low || 1)));

  function fromHsv([hue, saturation, value]) {
    const channel = (shift) => {
      const k = (shift + hue * 6) % 6;
      return value - value * saturation * Math.max(0, Math.min(k, 4 - k, 1));
    };
    return [channel(5), channel(3), channel(1)];
  }

  // The missing value is written in the file as text, so a 32-bit band holds it rounded.
  const isMissing = (value, missing) =>
    !Number.isFinite(value) || (missing != null && (value === missing || value === Math.fround(missing)));

  // `table` runs from the colour below the range, through the range, to the colour above it.
  // `unpack` is the scale and offset of each band, for a file that stores its numbers packed: the ranges are in what
  // the numbers stand for.
  function painter({ bands, ranges, table, recipe, unpack }) {
    const places = bands.map((band) => band - 1);
    const meant = (pixel, index) => {
      const stored = pixel[places[index]];
      return unpack ? stored * unpack[index][0] + unpack[index][1] : stored;
    };
    const inside = table && table.length - 2;
    return (pixel, color, metadata) => {
      if (metadata.photometricInterpretation === YCBCR) {
        throw new Error("its colours are packed as YCbCr, so its bands cannot be chosen; draw it with bands=None");
      }
      if (places.some((place) => isMissing(pixel[place], metadata.noData))) {
        color[3] = 0;
        return;
      }
      if (table) {
        const [low, high] = ranges[0];
        const share = (meant(pixel, 0) - low) / (high - low || 1);
        let entry = Math.min(inside - 1, Math.floor(share * inside)) + 1;
        if (share < 0) entry = 0;
        if (share > 1) entry = inside + 1;
        color.set(table[entry]);
        return;
      }
      const channels = places.map((_place, index) => unit(meant(pixel, index), ranges[index]));
      const mixed = recipe === "hsv" ? fromHsv(channels) : channels;
      color.set([...mixed.map((share) => share * 255), 255]);
    };
  }

  /* -------------------------------------------------------------------------------------------- a file's opacity */

  // How many bits "opaque" fills in a file's band of transparency, by address. GDAL writes 32767 there for signed
  // 16-bit numbers and 255 for wider ones, while the library takes the largest number the band could hold: a file of
  // floats was drawn invisible. The library reads this from what it keeps about the file, so it is put right there
  // before a tile is painted.
  const opaqueBits = new Map();

  DE.cogProtocol = async function (params, ...rest) {
    const address = params.url.slice(SCHEME.length).replace(/\/\d+\/\d+\/\d+$/, "");
    if (opaqueBits.has(address)) {
      const about = await global.MaplibreCOGProtocol.getCogMetadata(address);
      if (about.alphaBand !== undefined && about.bitsPerSample) {
        about.bitsPerSample[about.alphaBand] = opaqueBits.get(address);
      }
    }
    return global.MaplibreCOGProtocol.cogProtocol(params, ...rest);
  };

  /* ------------------------------------------------------------------------------------------------- the source */

  // The library keeps one way of colouring per address, for the whole page. The same file drawn twice therefore gets a
  // different spelling of its address each time: the browser drops a `/.` before it asks for the file.
  DE.cogAddresses = DE.cogAddresses || new Map();

  function ownAddress(path) {
    // Beside the page: a page shown inside another has no address of its own, and is given the other's.
    const address = new URL(path, (global.document && global.document.baseURI) || global.location.href);
    if (address.origin === "null") return address.href;
    const drawn = DE.cogAddresses.get(address.href) || 0;
    DE.cogAddresses.set(address.href, drawn + 1);
    return address.origin + "/.".repeat(drawn) + address.pathname + address.search;
  }

  function readable(map, id, { colors, ...source }) {
    const path = source.url.slice(SCHEME.length);
    const address = ownAddress(path);
    if (colors) global.MaplibreCOGProtocol.setColorFunction(address, painter(colors));
    if (colors && colors.opaque_bits) opaqueBits.set(address, colors.opaque_bits);
    map.on("error", (event) => {
      if (event.sourceId !== id) return;
      const reason = (event.error && event.error.message) || "it could not be read";
      DE.showProblem(
        map.getContainer(),
        new Error(
          `${path}: ${reason}. The file has to come from a web server that sends parts of a file and lets this ` +
            "page read it."
        )
      );
    });
    return { ...source, url: SCHEME + address };
  }

  const addSource = DE.calls.addSource;
  DE.calls.addSource = (map, id, source) =>
    addSource(map, id, String(source.url || "").startsWith(SCHEME) ? readable(map, id, source) : source);

  DE.cogPainter = painter;
})(typeof window !== "undefined" ? window : globalThis);
