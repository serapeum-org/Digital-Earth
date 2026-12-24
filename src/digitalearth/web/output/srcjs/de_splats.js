/*
 * de_splats.js — a scanned scene drawn as Gaussian splats: soft coloured blobs that together look like a photograph.
 *
 * Each blob is a square facing the viewer, stretched and turned to the shape the blob has from there, and see-through
 * towards its edge. They have to be drawn from back to front, so they are put in order again when the view turns.
 */
(function (global) {
  "use strict";

  const DE = global.DE;

  // One splat is 32 bytes: three numbers for its place, three for its size, its colour, and its rotation (w, x, y, z).
  const BYTES = 32;
  // The splats are held in a picture the graphics card reads numbers from: four pixels each, this many in a row.
  const ACROSS = 1024;
  // How far the view turns before the order is worked out again, as the cosine of the angle: about a degree.
  const TURNED = 0.9998;

  const VERTEX = `#version 300 es
    precision highp float;
    precision highp sampler2D;
    uniform mat4 u_matrix;
    uniform vec2 u_viewport;
    uniform sampler2D u_splats;
    in vec2 a_corner;
    in uint a_splat;
    out vec2 v_spot;
    out vec4 v_color;

    vec4 held(int part) {
      int splat = int(a_splat);
      return texelFetch(u_splats, ivec2((splat % ${ACROSS}) * 4 + part, splat / ${ACROSS}), 0);
    }

    // How many pixels a step along an axis of the blob moves it on screen.
    vec2 onScreen(vec3 axis, vec3 right, vec3 up) {
      return vec2(dot(right, axis), dot(up, axis));
    }

    void main() {
      vec3 center = held(0).xyz;
      vec3 size = held(1).xyz;
      vec4 q = held(2);
      v_color = held(3);
      v_spot = a_corner * 3.0;
      vec4 clip = u_matrix * vec4(center, 1.0);
      if (clip.w <= 0.0) {
        gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
        return;
      }
      vec2 at = clip.xy / clip.w;
      mat4 rows = transpose(u_matrix);
      vec3 right = (rows[0].xyz - at.x * rows[3].xyz) / clip.w * u_viewport.x * 0.5;
      vec3 up = (rows[1].xyz - at.y * rows[3].xyz) / clip.w * u_viewport.y * 0.5;
      float w = q.x, x = q.y, y = q.z, z = q.w;
      vec2 a = onScreen(vec3(1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z), 2.0 * (x * z - w * y)), right, up);
      vec2 b = onScreen(vec3(2.0 * (x * y - w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + w * x)), right, up);
      vec2 c = onScreen(vec3(2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y)), right, up);
      a *= size.x;
      b *= size.y;
      c *= size.z;
      // The shape on screen is an ellipse. Its two half-axes come from how the spread along x and y go together.
      float xx = a.x * a.x + b.x * b.x + c.x * c.x;
      float yy = a.y * a.y + b.y * b.y + c.y * c.y;
      float xy = a.x * a.y + b.x * b.y + c.x * c.y;
      float middle = (xx + yy) * 0.5;
      float apart = length(vec2((xx - yy) * 0.5, xy));
      vec2 along = abs(xy) > 1e-6 ? normalize(vec2(xy, middle + apart - xx)) : (xx >= yy ? vec2(1, 0) : vec2(0, 1));
      // No thinner than about a third of a pixel, or it would fall between two of them.
      float longer = sqrt(max(middle + apart, 0.1));
      float shorter = sqrt(max(middle - apart, 0.1));
      vec2 pixels = v_spot.x * longer * along + v_spot.y * shorter * vec2(along.y, -along.x);
      gl_Position = vec4((at + pixels * 2.0 / u_viewport) * clip.w, clip.z, clip.w);
    }`;

  const FRAGMENT = `#version 300 es
    precision highp float;
    in vec2 v_spot;
    in vec4 v_color;
    out vec4 color;
    void main() {
      float away = dot(v_spot, v_spot);
      if (away > 9.0) discard;
      float cover = v_color.a * exp(-0.5 * away);
      color = vec4(v_color.rgb * cover, cover);
    }`;

  function compile(gl, type, text) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, text);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error("splats: " + gl.getShaderInfoLog(shader));
    return shader;
  }

  // Two 4 by 4 matrices, column by column, in full precision: a place on the map takes more digits than the graphics
  // card has, so everything is multiplied together before it is handed over.
  function times(a, b) {
    const out = new Float64Array(16);
    for (let column = 0; column < 4; column++) {
      for (let row = 0; row < 4; row++) {
        for (let k = 0; k < 4; k++) out[column * 4 + row] += a[k * 4 + row] * b[column * 4 + k];
      }
    }
    return out;
  }

  // Splats are measured east, north and up. MapLibre places a model whose axes are east, up and south.
  const AXES = [1, 0, 0, 0, 0, 0, -1, 0, 0, 1, 0, 0, 0, 0, 0, 1];

  function unpack(encoded) {
    const bytes = Uint8Array.from(atob(encoded), (each) => each.charCodeAt(0));
    const numbers = new Float32Array(bytes.buffer);
    const count = bytes.length / BYTES;
    const rows = Math.max(1, Math.ceil(count / ACROSS));
    const texels = new Float32Array(ACROSS * rows * 16);
    const places = new Float32Array(count * 3);
    for (let i = 0; i < count; i++) {
      const [from, to] = [i * 8, i * 16];
      for (let k = 0; k < 3; k++) {
        texels[to + k] = places[i * 3 + k] = numbers[from + k];
        texels[to + 4 + k] = numbers[from + 3 + k];
      }
      const turn = [0, 1, 2, 3].map((k) => (bytes[i * BYTES + 28 + k] - 128) / 127);
      const length = Math.hypot(...turn) || 1;
      for (let k = 0; k < 4; k++) {
        texels[to + 8 + k] = turn[k] / length;
        texels[to + 12 + k] = bytes[i * BYTES + 24 + k] / 255;
      }
    }
    return { count, rows, texels, places };
  }

  // The splats from the farthest to the nearest, counted into 65536 steps of distance: a sort that takes the same time
  // whatever the order was.
  function backToFront(places, count, away) {
    const distance = new Float32Array(count);
    let [nearest, farthest] = [Infinity, -Infinity];
    for (let i = 0; i < count; i++) {
      const d = places[i * 3] * away[0] + places[i * 3 + 1] * away[1] + places[i * 3 + 2] * away[2];
      distance[i] = d;
      if (d < nearest) nearest = d;
      if (d > farthest) farthest = d;
    }
    const steps = 65536;
    const scale = (steps - 1) / (farthest - nearest || 1);
    const step = (i) => ((farthest - distance[i]) * scale) | 0;
    const starts = new Uint32Array(steps + 1);
    for (let i = 0; i < count; i++) starts[step(i) + 1]++;
    for (let s = 0; s < steps; s++) starts[s + 1] += starts[s];
    const order = new Uint32Array(count);
    for (let i = 0; i < count; i++) order[starts[step(i)]++] = i;
    return order;
  }

  class SplatLayer {
    constructor(id, { at, altitude, splats }) {
      Object.assign(this, { id, type: "custom", renderingMode: "3d", at, altitude, splats });
    }

    onAdd(map, gl) {
      this.map = map;
      Object.assign(this, unpack(this.splats));
      this.splats = null;
      const program = (this.program = gl.createProgram());
      gl.attachShader(program, compile(gl, gl.VERTEX_SHADER, VERTEX));
      gl.attachShader(program, compile(gl, gl.FRAGMENT_SHADER, FRAGMENT));
      gl.linkProgram(program);
      if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error("splats: " + gl.getProgramInfoLog(program));
      this.texture = gl.createTexture();
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.texture);
      for (const setting of ["TEXTURE_MIN_FILTER", "TEXTURE_MAG_FILTER"]) {
        gl.texParameteri(gl.TEXTURE_2D, gl[setting], gl.NEAREST);
      }
      // MapLibre leaves these as its last picture needed them.
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
      gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, ACROSS * 4, this.rows, 0, gl.RGBA, gl.FLOAT, this.texels);
      this.texels = null;
      this.array = gl.createVertexArray();
      gl.bindVertexArray(this.array);
      this.corners = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, this.corners);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
      const corner = gl.getAttribLocation(program, "a_corner");
      gl.enableVertexAttribArray(corner);
      gl.vertexAttribPointer(corner, 2, gl.FLOAT, false, 0, 0);
      this.order = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, this.order);
      const splat = gl.getAttribLocation(program, "a_splat");
      gl.enableVertexAttribArray(splat);
      gl.vertexAttribIPointer(splat, 1, gl.UNSIGNED_INT, 0, 0);
      gl.vertexAttribDivisor(splat, 1);
      gl.bindVertexArray(null);
    }

    render(gl, args) {
      const model = times(this.map.transform.getMatrixForModel(this.at, this.altitude), AXES);
      const matrix = times(args.defaultProjectionData.mainMatrix, model);
      // The last row says how far away a place is.
      const away = [matrix[3], matrix[7], matrix[11]];
      const length = Math.hypot(...away) || 1;
      const view = away.map((each) => each / length);
      if (!this.view || view[0] * this.view[0] + view[1] * this.view[1] + view[2] * this.view[2] < TURNED) {
        this.view = view;
        gl.bindBuffer(gl.ARRAY_BUFFER, this.order);
        gl.bufferData(gl.ARRAY_BUFFER, backToFront(this.places, this.count, view), gl.DYNAMIC_DRAW);
      }
      gl.useProgram(this.program);
      gl.uniformMatrix4fv(gl.getUniformLocation(this.program, "u_matrix"), false, new Float32Array(matrix));
      gl.uniform2f(gl.getUniformLocation(this.program, "u_viewport"), gl.drawingBufferWidth, gl.drawingBufferHeight);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.texture);
      gl.uniform1i(gl.getUniformLocation(this.program, "u_splats"), 0);
      // Behind what stands in front of them, and see-through to each other.
      gl.enable(gl.DEPTH_TEST);
      gl.depthFunc(gl.LEQUAL);
      gl.depthMask(false);
      gl.disable(gl.CULL_FACE);
      gl.disable(gl.STENCIL_TEST);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      gl.bindVertexArray(this.array);
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, this.count);
      gl.bindVertexArray(null);
    }

    onRemove(map, gl) {
      gl.deleteProgram(this.program);
      gl.deleteTexture(this.texture);
      gl.deleteVertexArray(this.array);
      gl.deleteBuffer(this.corners);
      gl.deleteBuffer(this.order);
    }
  }

  DE.splatOrder = backToFront;
  DE.unpackSplats = unpack;
  DE.calls.addSplats = function (map, id, options) {
    map.addLayer(new SplatLayer(id, options));
    if (options.visible === false) map.setLayoutProperty(id, "visibility", "none");
  };
})(typeof window !== "undefined" ? window : globalThis);
