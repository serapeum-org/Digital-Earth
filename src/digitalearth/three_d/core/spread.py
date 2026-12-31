"""Drawing a scene's layers apart from each other, one above the next, without moving their data.

How far each layer is lifted belongs to the view, like the vertical exaggeration. It is kept on the actors as a matrix,
so the meshes, what is measured on them and what is stored in the figure stay where the map puts them.
"""

from typing import Any

import numpy as np

from digitalearth.three_d.core.placement import vertical_unit_scale

__all__ = ["settle_spread"]


def _middle(actor: Any, base: Any) -> float:
    """Return the middle height of what an actor shows, without any lift it has now.

    Args:
        actor: The actor.
        base: The matrix that puts it in its place, or `None`.
    """
    # A layer of nothing but labels has no bounds.
    bounds = actor.GetBounds() or (0.0,) * 6
    moved = actor.GetUserMatrix()
    lift = 0.0 if moved is None else moved.GetElement(2, 3)
    return float(
        (bounds[4] + bounds[5]) / 2 - lift + (0 if base is None else base[2][3])
    )


def _lifts(scene: Any, renderer: Any) -> dict[str, float]:
    """Return how far each drawn layer is lifted, in the scene's units.

    Args:
        scene: The scene, whose decoration says how far apart its layers are.
        renderer: Its renderer.
    """
    asked = scene._decoration.get("spread")
    if not asked:
        return {}
    drawn = {name: actor for name, (_, actor) in renderer.drawn.items()}
    # What lies on a layer goes with it.
    under = {name: renderer.carrier_of(name) or name for name in drawn}
    order = asked["layers"]
    if order is None:
        middles = {
            name: _middle(part, base)
            for name, part, base in renderer.placed_parts()
            if part is drawn[name] and under[name] == name
        }
        order = sorted(middles, key=lambda name: middles[name])
    step = float(asked["gap"]) * vertical_unit_scale(scene.display_crs)
    height = {name: rank * step for rank, name in enumerate(order)}
    return {name: height.get(name, height.get(under[name], 0.0)) for name in drawn}


def settle_spread(scene: Any, renderer: Any) -> None:
    """Lift every drawn layer to where the scene's spread puts it, and fit the box and the floor to the result.

    Every change to what is drawn ends here.

    Args:
        scene: The scene.
        renderer: Its renderer, which may just have drawn a layer the scene does not hold yet.
    """
    import vtk

    from digitalearth.three_d.decoration.furniture import fit_furniture

    lifts = _lifts(scene, renderer)
    if not lifts and not renderer.lifted:
        fit_furniture(scene)
        return
    for name, part, base in renderer.placed_parts():
        matrix = np.eye(4) if base is None else np.array(base, dtype="float64")
        # The exaggeration is a scale on the actor, which its matrix comes after.
        matrix[2, 3] += lifts.get(name, 0.0) * scene.vertical_exaggeration
        held = vtk.vtkMatrix4x4()
        held.DeepCopy(matrix.ravel())
        part.SetUserMatrix(held)
    renderer.lift(lifts)
    fit_furniture(scene)
