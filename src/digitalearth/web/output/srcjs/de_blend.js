/*
 * de_blend.js — a layer mixed with what lies under it, instead of laid over it.
 *
 * MapLibre has no setting for this. It asks its painter how to mix colours each time it draws a layer, so that answer
 * is changed while a blended layer is drawn, and only then. The names used here are the painter's own and are not part
 * of MapLibre's documented interface: check this file when the version in `htmldoc.py` is raised.
 */
(function (global) {
  "use strict";

  const DE = global.DE;

  // How much of the layer and of what is under it each mode takes, as WebGL blend factors. Colours are already
  // multiplied by their opacity, so a half-clear layer has half the effect.
  const FACTORS = {
    multiply: ["DST_COLOR", "ONE_MINUS_SRC_ALPHA"],
    screen: ["ONE", "ONE_MINUS_SRC_COLOR"],
    add: ["ONE", "ONE"],
  };

  function drawBlended(painter, blendFunction, draw) {
    // MapLibre draws solid areas first, from the top down and without looking at what is under them. A blended layer
    // has to wait for the second round, and still stay behind the solid layers above it.
    if (painter.renderPass === "opaque") return;
    const { colorModeForRenderPass, getDepthModeForSublayer } = painter;
    painter.colorModeForRenderPass = () => ({ ...colorModeForRenderPass.call(painter), blendFunction });
    const waits = () => false;
    painter.opaquePassEnabledForLayer = waits;
    painter.getDepthModeForSublayer = (...args) => {
      delete painter.opaquePassEnabledForLayer;
      const mode = getDepthModeForSublayer.apply(painter, args);
      painter.opaquePassEnabledForLayer = waits;
      return mode;
    };
    try {
      draw();
    } finally {
      delete painter.colorModeForRenderPass;
      delete painter.opaquePassEnabledForLayer;
      delete painter.getDepthModeForSublayer;
    }
  }

  DE.calls.blendLayers = function (map, ids, mode) {
    const painter = map.painter;
    if (!map._deBlends) {
      map._deBlends = new Map();
      const drawLayer = painter.renderLayer;
      painter.renderLayer = function (...args) {
        const factors = map._deBlends.get(args[2].id);
        const draw = () => drawLayer.apply(painter, args);
        // The offscreen round prepares relief and heat maps, and mixes nothing with the map.
        if (!factors || painter.renderPass === "offscreen") draw();
        else drawBlended(painter, factors, draw);
      };
    }
    const gl = painter.context.gl;
    for (const id of ids) map._deBlends.set(id, FACTORS[mode].map((name) => gl[name]));
    map.triggerRepaint();
  };
})(typeof window !== "undefined" ? window : globalThis);
