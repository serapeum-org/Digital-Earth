"""An animated web page — every frame of a scene in one page, with a slider and a play button.

The page's viewer is a megabyte and a scene's camera belongs to its reader, so there is one of each: everything any
frame draws is put into one scene, and the page shows one frame's share of it at a time.
"""

import html
import json
import logging
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

__all__ = ["write_animated_page"]

logger = logging.getLogger(__name__)

#: Above this many bytes a page is slow to open, and a movie would serve better.
_HEAVY = 100_000_000

_CONTROLS = """
<div style="position:fixed;left:0;right:0;bottom:0;padding:10px 16px;display:flex;gap:12px;align-items:center;
            background:rgba(255,255,255,.88);font:14px sans-serif;z-index:10">
  <button id="play" style="width:72px;font:inherit">Play</button>
  <input id="frame" type="range" min="0" max="__LAST__" value="0" step="1" style="flex:1" aria-label="Frame">
  <output id="label" for="frame" style="min-width:9em"></output>
</div>
<script>
(function () {
  const shows = __SHOWS__, labels = __LABELS__, wait = __WAIT__;
  const slider = document.getElementById("frame"), button = document.getElementById("play");
  let timer = null;
  function parts() {
    const held = window.global && window.global.renderWindow;
    if (!held) return null;
    for (const view of held.getRenderers()) {
      const all = view.getActors().concat(view.getVolumes());
      if (all.length === shows.length) return [held, all];
    }
    return null;
  }
  function draw() {
    const found = parts(), now = Number(slider.value);
    document.getElementById("label").textContent = labels[now];
    if (!found) return false;
    found[1].forEach((part, i) => part.setVisibility(shows[i].includes(now)));
    found[0].render();
    return true;
  }
  function stop() { clearInterval(timer); timer = null; button.textContent = "Play"; }
  button.onclick = function () {
    if (timer) return stop();
    button.textContent = "Pause";
    timer = setInterval(() => { slider.value = (Number(slider.value) + 1) % labels.length; draw(); }, wait);
  };
  slider.oninput = draw;
  const opening = setInterval(() => { if (draw()) clearInterval(opening); }, 50);
})();
</script>
"""


def write_animated_page(
    scene: Any,
    destination: str,
    frames: Sequence[Any],
    update: Callable[[Any, Any], Any],
    fps: float,
    labels: Sequence[str],
    export: Callable[[str], Any],
) -> None:
    """Write a page that holds every frame of a scene.

    Args:
        scene: The scene, left on its last frame.
        destination: The page's path.
        frames: The states to draw.
        update: Draws one of them, as `update(scene, frame)`.
        fps: How many frames a second the page plays.
        labels: What to call each frame.
        export: Writes the scene as it is to a page of its own.
    """
    renderer = scene.plotter.renderer
    seen: dict[int, tuple[Any, list[int]]] = {}
    for index, frame in enumerate(frames):
        update(scene, frame)
        for actor in _solid(renderer):
            if actor.GetVisibility():
                # Held as well as counted, or a removed actor's place in memory could be given to the next one.
                seen.setdefault(id(actor), (actor, []))[1].append(index)
    current = {id(actor) for actor in _solid(renderer)}
    gone = [actor for key, (actor, _) in seen.items() if key not in current]
    shown = {id(actor): bool(actor.GetVisibility()) for actor in _solid(renderer)}
    try:
        for actor in gone:
            renderer.AddViewProp(actor)
        for actor, _ in seen.values():
            actor.SetVisibility(True)
        # The page lists surfaces before volumes, each in the order the scene holds them.
        there = [actor for actor in _solid(renderer) if id(actor) in seen]
        there.sort(key=lambda actor: actor.IsA("vtkVolume"))
        export(destination)
    finally:
        for actor in gone:
            renderer.RemoveViewProp(actor)
        for actor in _solid(renderer):
            actor.SetVisibility(shown.get(id(actor), True))
    page = Path(destination)
    controls = (
        _CONTROLS.replace("__LAST__", str(len(frames) - 1))
        .replace("__SHOWS__", json.dumps([seen[id(actor)][1] for actor in there]))
        .replace(
            "__LABELS__",
            json.dumps([str(name) for name in labels]).replace("<", "\\u003c"),
        )
        .replace("__WAIT__", str(round(1000 / fps)))
    )
    text = page.read_text(encoding="utf-8")
    before, closing, after = text.rpartition("</body>")
    page.write_text(before + controls + closing + after, encoding="utf-8")
    if page.stat().st_size > _HEAVY:
        logger.warning(
            "%s is %.0f MB, because it holds every frame; fewer frames or a coarser layer make a lighter page, and "
            "record() writes a movie",
            html.escape(page.name),
            page.stat().st_size / 1e6,
        )


def _solid(renderer: Any) -> list[Any]:
    """Return the surfaces and volumes of a renderer that hold something, in order.

    Args:
        renderer: The renderer.
    """
    props = renderer.GetViewProps()
    held = [props.GetItemAsObject(index) for index in range(props.GetNumberOfItems())]
    solid = []
    for prop in held:
        mapper = (
            prop.GetMapper() if prop.IsA("vtkActor") or prop.IsA("vtkVolume") else None
        )
        if mapper is not None and mapper.GetInputAlgorithm() is not None:
            # A mapper has nothing to show for itself until its input is asked for, which a first render would do.
            mapper.GetInputAlgorithm().Update()
        data = None if mapper is None else mapper.GetInputDataObject(0, 0)
        if data is not None and data.GetNumberOfElements(0):
            solid.append(prop)
    return solid
