"""What is drawn, taken for use somewhere else: a mesh without its no-data gaps, and actors copied as they are now.

A layer's mesh keeps its no-data points, hidden and at a height that is made up, and an actor belongs to one window and
changes with its scene. Code that cuts, writes or shows a layer elsewhere asks here for a version it can use.
"""

from collections.abc import Iterator
from typing import Any

import numpy as np

__all__ = ["frozen", "solid_parts", "without_gaps"]

#: The array VTK hides points with.
_GHOSTS = "vtkGhostType"


def without_gaps(mesh: Any) -> Any:
    """Return a mesh without the cells that touch a hidden point, which are the ones the scene does not show.

    Args:
        mesh: A layer's mesh.

    Returns:
        The surface that is left, with its arrays; or the mesh itself, when nothing in it is hidden.

    Examples:
        - A hole of one point takes the four cells around it:
            ```python
            >>> import numpy as np
            >>> import pyvista as pv
            >>> from digitalearth.three_d.core.actors import without_gaps
            >>> x, y = np.meshgrid(np.arange(5.0), np.arange(5.0))
            >>> ground = pv.StructuredGrid(x, y, x * 0)
            >>> _ = ground.hide_points([12])
            >>> ground.n_cells, without_gaps(ground).n_cells
            (16, 12)

            ```
    """
    hidden = mesh.point_data.get(_GHOSTS) if hasattr(mesh, "point_data") else None
    if hidden is None or not np.any(hidden):
        return mesh
    colours = mesh.active_scalars_name
    surface = mesh.extract_surface(algorithm="dataset_surface")
    gone = np.asarray(surface.point_data[_GHOSTS], dtype=bool)
    shown = ~gone[surface.regular_faces].any(axis=1)
    del surface.point_data[_GHOSTS]
    left = surface.extract_cells(shown).extract_surface(algorithm="dataset_surface")
    for name in ("vtkOriginalCellIds", "vtkOriginalPointIds"):
        left.cell_data.pop(name, None)
        left.point_data.pop(name, None)
    if colours in left.array_names:
        left.set_active_scalars(colours)
    return left


def solid_parts(renderer: Any) -> Iterator[tuple[Any, Any]]:
    """Yield every visible surface and volume of a renderer that holds something, with the matrix that places it.

    A model made of several parts yields each of them.

    Args:
        renderer: The renderer.

    Yields:
        The `(actor, matrix)` pairs, in the order the renderer holds them.
    """
    import vtk

    props = renderer.GetViewProps()
    for index in range(props.GetNumberOfItems()):
        prop = props.GetItemAsObject(index)
        if not prop.GetVisibility() or not prop.IsA("vtkProp3D"):
            continue
        prop.InitPathTraversal()
        while (path := prop.GetNextPath()) is not None:
            node = path.GetLastNode()
            part = node.GetViewProp()
            if _holds_something(part):
                matrix = vtk.vtkMatrix4x4()
                matrix.DeepCopy(node.GetMatrix() or part.GetMatrix())
                yield part, matrix


def _holds_something(part: Any) -> bool:
    """Return whether a part of a model is a visible surface or volume with something in it.

    Args:
        part: The part.
    """
    if not part.GetVisibility() or not (part.IsA("vtkActor") or part.IsA("vtkVolume")):
        return False
    mapper = part.GetMapper()
    if mapper is None or mapper.GetInputAlgorithm() is None:
        return False
    # A mapper has nothing to show for itself until its input is asked for, which a first render would do.
    mapper.GetInputAlgorithm().Update()
    data = mapper.GetInputDataObject(0, 0)
    return data is not None and bool(data.GetNumberOfElements(0))


def frozen(part: Any, matrix: Any) -> Any:
    """Return a copy of an actor as it is now, which nothing that happens to the actor will change.

    Args:
        part: The surface or volume.
        matrix: What places it, as :func:`solid_parts` gives it.

    Returns:
        The copy. A surface has its place worked into its points, so it needs no other.
    """
    import pyvista as pv

    data = pv.wrap(part.GetMapper().GetInputDataObject(0, 0)).copy()
    twin = part.NewInstance()
    twin.ShallowCopy(part)
    look = part.GetProperty().NewInstance()
    look.DeepCopy(part.GetProperty())
    twin.SetProperty(look)
    mapper = part.GetMapper().NewInstance()
    mapper.ShallowCopy(part.GetMapper())
    if part.IsA("vtkActor"):
        table = part.GetMapper().GetLookupTable()
        if table is not None:
            own = table.NewInstance()
            own.DeepCopy(table)
            mapper.SetLookupTable(own)
        place = np.array(
            [[matrix.GetElement(i, j) for j in range(4)] for i in range(4)]
        )
        if not np.allclose(place, np.eye(4)):
            data = data.transform(place, inplace=False)
        twin.SetUserMatrix(None)
        twin.SetPosition(0, 0, 0)
        twin.SetOrientation(0, 0, 0)
        twin.SetOrigin(0, 0, 0)
        twin.SetScale(1, 1, 1)
    mapper.SetInputDataObject(data)
    twin.SetMapper(mapper)
    twin.SetVisibility(True)
    return twin
