/*
 * de_charts.js — the small charts drawn on features: a pie, a ring or bars for each.
 *
 * Python says how the parts divide and how large each chart is. The pictures are drawn here, because a page would
 * otherwise carry every pixel of every one of them.
 */
(function (global) {
  "use strict";

  const DE = global.DE;

  // Twice the size on screen, so that a chart is sharp on a display with small pixels.
  const RATIO = 2;

  function drawSlices(pen, side, parts, { colors, line, hole }) {
    const middle = side / 2;
    const radius = middle - RATIO;
    let angle = -Math.PI / 2;
    pen.strokeStyle = line;
    pen.lineWidth = RATIO;
    parts.forEach((part, index) => {
      if (!(part > 0)) return;
      const end = angle + part * 2 * Math.PI;
      pen.beginPath();
      // A part that is the whole has no sides to draw.
      if (part < 1) pen.moveTo(middle, middle);
      pen.arc(middle, middle, radius, angle, end);
      pen.closePath();
      pen.fillStyle = colors[index];
      pen.fill();
      pen.stroke();
      angle = end;
    });
    if (!hole) return;
    pen.globalCompositeOperation = "destination-out";
    pen.beginPath();
    pen.arc(middle, middle, radius * hole, 0, 2 * Math.PI);
    pen.fill();
    pen.globalCompositeOperation = "source-over";
    pen.beginPath();
    pen.arc(middle, middle, radius * hole, 0, 2 * Math.PI);
    pen.stroke();
  }

  function drawBars(pen, side, parts, { colors, line }) {
    const width = (side - 2 * RATIO) / parts.length;
    const tallest = side - 2 * RATIO;
    pen.strokeStyle = line;
    pen.lineWidth = RATIO;
    parts.forEach((part, index) => {
      const height = part * tallest;
      if (!(height > 0)) return;
      const box = [RATIO + index * width, side - RATIO - height, width, height];
      pen.fillStyle = colors[index];
      pen.fillRect(...box);
      pen.strokeRect(...box);
    });
  }

  // `charts` holds one `[size, parts]` per feature; its picture is named after the layer and its place in the list.
  DE.calls.addChartImages = function (map, layerId, look, charts) {
    charts.forEach(([size, parts], index) => {
      const side = Math.max(1, Math.round(size * RATIO));
      const canvas = Object.assign(document.createElement("canvas"), { width: side, height: side });
      const pen = canvas.getContext("2d");
      (look.kind === "bar" ? drawBars : drawSlices)(pen, side, parts, look);
      const name = layerId + "-chart-" + index;
      if (map.hasImage(name)) map.removeImage(name);
      map.addImage(name, pen.getImageData(0, 0, side, side), { pixelRatio: RATIO });
    });
  };
})(typeof window !== "undefined" ? window : globalThis);
