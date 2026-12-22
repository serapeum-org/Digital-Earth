"""An animated web page — every frame of a scene in one page, with a slider and a play button.

The page's viewer is a megabyte and a scene's camera belongs to its reader, so there is one of each: everything any
frame draws is copied into one scene, and the page shows one frame's share of it at a time. A copy is made whenever a
layer looks different, whether it was drawn again or only moved or recoloured.
"""

import html
import json
import logging
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from digitalearth.three_d.core.actors import frozen, solid_parts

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
    # Each part as it looked, held with the part itself: a freed one's place in memory could be given to the next.
    seen: dict[Any, tuple[Any, Any, list[int]]] = {}
    for index, frame in enumerate(frames):
        update(scene, frame)
        for part, matrix in solid_parts(renderer):
            look = _look(part, matrix)
            if look not in seen:
                seen[look] = (part, frozen(part, matrix), [])
            seen[look][2].append(index)
    # The page lists surfaces before volumes, each in the order the scene holds them.
    held = sorted(seen.values(), key=lambda entry: entry[1].IsA("vtkVolume"))
    props = renderer.GetViewProps()
    live = [props.GetItemAsObject(index) for index in range(props.GetNumberOfItems())]
    hidden = [prop for prop in live if prop.IsA("vtkProp3D") and prop.GetVisibility()]
    try:
        for prop in hidden:
            prop.SetVisibility(False)
        for _, copy, _ in held:
            renderer.AddViewProp(copy)
        export(destination)
    finally:
        for _, copy, _ in held:
            renderer.RemoveViewProp(copy)
        for prop in hidden:
            prop.SetVisibility(True)
    page = Path(destination)
    controls = (
        _CONTROLS.replace("__LAST__", str(len(frames) - 1))
        .replace("__SHOWS__", json.dumps([shows for _, _, shows in held]))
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


def _look(part: Any, matrix: Any) -> tuple[Any, ...]:
    """Return what tells one look of a part from another: a change of anything here is another picture.

    Args:
        part: The surface or volume.
        matrix: What places it.
    """
    mapper = part.GetMapper()
    table = mapper.GetLookupTable() if part.IsA("vtkActor") else None
    return (
        id(part),
        tuple(matrix.GetElement(i, j) for i in range(4) for j in range(4)),
        mapper.GetInputDataObject(0, 0).GetMTime(),
        None if table is None else table.GetMTime(),
        part.GetProperty().GetMTime(),
    )
