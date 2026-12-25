/*
 * de_layout.js — several maps that move together, side by side or one over the other.
 *
 * The maps of a layout share a group name and find each other on the page, so moving them needs no Python: it is as
 * smooth as moving one map, and works on a saved page. `linkCamera` keeps the cameras of a group the same, and
 * `swipeOver` clips one map to the right of a divider dragged over another.
 */
(function (global) {
  "use strict";

  const DE = global.DE;
  DE.groups = DE.groups || new Map();

  // The maps of a group, in the order they were added. A map that is taken off the page leaves it.
  function join(map, name) {
    if (!DE.groups.has(name)) DE.groups.set(name, { maps: [], moving: false });
    const group = DE.groups.get(name);
    group.maps.push(map);
    // A map tilts to 60 degrees, and to 85 when it needs to. Those that move together follow each other that far.
    const limit = Math.max(...group.maps.map((held) => held.getMaxPitch()));
    for (const held of group.maps) if (held.getMaxPitch() < limit) held.setMaxPitch(limit);
    map.once("remove", () => (group.maps = group.maps.filter((held) => held !== map)));
    return group;
  }

  const copyCamera = (from, to) =>
    to.jumpTo({ center: from.getCenter(), zoom: from.getZoom(), bearing: from.getBearing(), pitch: from.getPitch() });

  // The first map of a layout leads: the others open where it does, whichever of them is loaded first. From then on a
  // move of one is a move of all. `moving` stops the followers' own moves from coming back. MapLibre tells of a move
  // inside `jumpTo`, before it returns, so it is still set when they do.
  function linkCamera(map, name, leads) {
    const group = join(map, name);
    if (leads) {
      group.leader = map;
      for (const other of group.maps) if (other !== map) copyCamera(map, other);
    } else if (group.leader) copyCamera(group.leader, map);
    map.on("move", () => {
      if (group.moving) return;
      group.moving = true;
      for (const other of group.maps) if (other !== map) copyCamera(map, other);
      group.moving = false;
    });
  }

  // Clip `cover`, which lies over another map inside `wrap`, to the right of a divider that can be dragged.
  DE.wipe = function (wrap, cover) {
    const divider = document.createElement("div");
    divider.className = "de-swipe-divider";
    divider.setAttribute("role", "separator");
    divider.setAttribute("aria-label", "swipe divider");
    wrap.appendChild(divider);

    let fraction = 0.5;
    const place = (at) => {
      fraction = at;
      const pct = Math.max(0, Math.min(1, fraction)) * 100;
      cover.style.clipPath = "inset(0 0 0 " + pct + "%)";
      divider.style.left = pct + "%";
    };
    place(0.5);

    const fractionFrom = (event) => {
      const box = wrap.getBoundingClientRect();
      const x = (event.touches ? event.touches[0].clientX : event.clientX) - box.left;
      return box.width ? x / box.width : 0.5;
    };
    // Dragging goes on when the pointer leaves the divider, so moves are heard on the window, and only during a drag.
    const move = (event) => place(fractionFrom(event));
    const stop = () => {
      for (const name of ["mousemove", "touchmove"]) global.removeEventListener(name, move);
      for (const name of ["mouseup", "touchend"]) global.removeEventListener(name, stop);
    };
    const start = (event) => {
      move(event);
      event.preventDefault();
      global.addEventListener("mousemove", move);
      global.addEventListener("touchmove", move, { passive: false });
      for (const name of ["mouseup", "touchend"]) global.addEventListener(name, stop);
    };
    divider.addEventListener("mousedown", start);
    divider.addEventListener("touchstart", start, { passive: false });
    return { setFraction: place, getFraction: () => fraction, divider };
  };

  DE.calls.linkCamera = linkCamera;

  // In a notebook each map has an element of its own, and the two lie in one cell. The upper one has to let the pointer
  // through where its map is clipped away.
  DE.calls.swipeOver = function (map) {
    const cover = map.getContainer();
    const wrap = cover.parentNode;
    Object.assign(wrap.style, { position: "relative", pointerEvents: "none" });
    cover.style.pointerEvents = "auto";
    map._deSwipe = DE.wipe(wrap, cover);
    map._deSwipe.divider.style.pointerEvents = "auto";
  };
})(typeof window !== "undefined" ? window : globalThis);
