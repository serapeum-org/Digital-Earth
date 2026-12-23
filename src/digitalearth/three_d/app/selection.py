"""SelectionMixin — what is under the pointer, and which features lie inside a rectangle."""

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, Self

import numpy as np

from digitalearth.three_d.app.measuring import _on_map

if TYPE_CHECKING:  # pragma: no cover - resolved by the type checker, never at runtime
    from digitalearth.three_d.core.base import Scene3DBase as _MixinBase
else:  # at runtime the mixin stays a plain class, so the composed MRO is unchanged
    _MixinBase = object

__all__ = ["SelectionMixin"]

#: The mesh array that says which row of the source each point or cell was drawn from.
FEATURE = "feature"
#: The name of the hover text, so each replaces the last.
_HOVER = "digitalearth_hover"


class SelectionMixin(_MixinBase):
    """Adds :meth:`features_in`, :meth:`enable_hover` and :meth:`disable_hover` to a :class:`Scene3D`."""

    def features_in(self, x0: float, y0: float, x1: float, y1: float) -> dict[str, Any]:
        """Return the features whose middle is inside a rectangle of the window, whether or not something hides them.

        Args:
            x0: One side of the rectangle, in pixels from the left.
            y0: Its bottom, in pixels from the bottom.
            x1: The other side.
            y1: Its top.

        Returns:
            The rows of each layer's source that were caught, by layer id. Layers with none, hidden layers, and layers
            that do not draw features are left out.

        Examples:
            - The whole window holds everything:
                ```python
                >>> import geopandas as gpd
                >>> from shapely.geometry import Point
                >>> from digitalearth.three_d import Scene3D
                >>> towns = gpd.GeoDataFrame({"n": ["a", "b"]}, geometry=[Point(0, 0), Point(9, 0)])
                >>> scene = Scene3D(off_screen=True, window_size=(200, 100))
                >>> _ = scene.points(towns, name="towns")
                >>> _ = scene.view("top")
                >>> list(scene.features_in(0, 0, 200, 100)["towns"]["n"])
                ['a', 'b']
                >>> list(scene.features_in(100, 0, 200, 100)["towns"]["n"])
                ['b']
                >>> scene.close()

                ```
        """
        left, right = sorted((x0, x1))
        low, high = sorted((y0, y1))
        caught = {}
        layers = self.figure_spec.layers
        for layer_id in self.layer_ids:
            mesh = self.mesh_of(layer_id)
            if mesh is None or not layers.is_visible(layer_id):
                continue
            if FEATURE in mesh.point_data:
                places, rows = mesh.points, mesh.point_data[FEATURE]
            elif FEATURE in mesh.cell_data:
                places, rows = mesh.cell_centers().points, mesh.cell_data[FEATURE]
            else:
                continue
            middles, order = _middles(np.asarray(places), np.asarray(rows))
            across, up = self._on_screen(middles).T
            inside = (across >= left) & (across <= right) & (up >= low) & (up <= high)
            if inside.any():
                source = self.renderer.source_of(layer_id)
                caught[layer_id] = (
                    source.iloc[order[inside]]
                    if hasattr(source, "iloc")
                    else np.asarray(source)[order[inside]]
                )
        return caught

    def _on_screen(self, points: np.ndarray) -> np.ndarray:
        """Return where points of the scene are in the window, in pixels from the bottom left.

        Args:
            points: The `(N, 3)` points, before the vertical exaggeration. One behind the camera comes back as NaN.
        """
        plotter = self.plotter
        width, height = plotter.window_size
        stretched = points * [1.0, 1.0, self.vertical_exaggeration]
        matrix = plotter.camera.GetCompositeProjectionTransformMatrix(
            width / height, -1, 1
        )
        project = np.array(
            [[matrix.GetElement(i, j) for j in range(4)] for i in range(4)]
        )
        seen = np.column_stack([stretched, np.ones(len(points))]) @ project.T
        depth = np.where(seen[:, 3:] > 0, seen[:, 3:], np.nan)
        return np.asarray((seen[:, :2] / depth + 1.0) / 2.0 * [width, height])

    def enable_hover(
        self,
        callback: Callable[[dict[str, Any]], Any] | None = None,
        *,
        fields: Sequence[str] | None = None,
        **kwargs: Any,
    ) -> Self:
        """Show what is under the pointer: the layer, the place, the value, and the feature's columns.

        Args:
            callback: Called with what was found each time it changes, as a dictionary with `layer`, `x`, `y`, `height`
                and, where there are any, `value` and `properties`, which holds the feature's columns. It is empty over
                the background.
            fields: The columns of a feature to show. `None` shows them all, and an empty list none.
            **kwargs: Forwarded to :meth:`pyvista.Plotter.add_text`, such as `font_size` and `position`.

        Returns:
            This scene.

        See Also:
            disable_hover: Stop.
        """
        self.disable_hover()
        style: dict[str, Any] = {"position": "lower_left", "font_size": 10, **kwargs}
        last: list[Any] = [None]

        def _moved(interactor: Any, _event: Any) -> None:
            found = self.what_is_at(*interactor.GetEventPosition(), fields=fields)
            if found == last[0]:
                return
            last[0] = found
            place = [pair for pair in found.items() if pair[0] != "properties"]
            columns = found.get("properties", {}).items()
            text = "\n".join(f"{key}: {_shown(it)}" for key, it in [*place, *columns])
            self.plotter.add_text(text, name=_HOVER, **style)
            if callback is not None:
                callback(found)

        self._hover = self.plotter.iren.add_observer("MouseMoveEvent", _moved)
        return self

    def disable_hover(self) -> Self:
        """Stop showing what is under the pointer.

        Returns:
            This scene.
        """
        observer = getattr(self, "_hover", None)
        if observer is not None:
            self.plotter.iren.remove_observer(observer)
            self.plotter.remove_actor(_HOVER)
            self._hover = None
        return self

    def what_is_at(
        self, x: float, y: float, *, fields: Sequence[str] | None = None
    ) -> dict[str, Any]:
        """Return what is drawn at a pixel of the window.

        Args:
            x: Pixels from the left.
            y: Pixels from the bottom.
            fields: The columns of a feature to include. `None` includes them all.

        Returns:
            The `layer`, the place as `x`, `y` and `height` (metres), the `value` the layer is coloured by, and the
            feature's columns as `properties`. Empty over the background.
        """
        import pyvista as pv

        picker = pv._vtk.vtkCellPicker()
        picker.SetTolerance(0.002)
        picker.Pick(x, y, 0, self.plotter.renderer)
        cell, actor = picker.GetCellId(), picker.GetActor()
        layer_id = next(
            (n for n, (_, drawn) in self.renderer.drawn.items() if drawn is actor), None
        )
        if actor is None or layer_id is None or cell < 0:
            return {}
        point = np.array(picker.GetPickPosition()) / [1, 1, self.vertical_exaggeration]
        point[2] -= self.renderer.lift_of(layer_id)
        place = _on_map(self, point)
        found: dict[str, Any] = {
            "layer": layer_id,
            **dict(zip(("x", "y", "height"), place, strict=True)),
        }
        mesh = pv.wrap(picker.GetDataSet())
        coloured = mesh.active_scalars_name
        nearest = picker.GetPointId()
        for held, index in ((mesh.point_data, nearest), (mesh.cell_data, cell)):
            if 0 <= index < (held.valid_array_len or 0):
                if coloured != FEATURE:
                    found |= _value_of(held, coloured, index)
                if FEATURE in held:
                    row = int(held[FEATURE][index])
                    found |= self._columns(layer_id, row, fields)
        return found

    def _columns(
        self, layer_id: str, row: int, fields: Sequence[str] | None
    ) -> dict[str, Any]:
        """Return a feature's columns as `properties`, without its geometry, or nothing when it has none.

        Args:
            layer_id: The layer it was drawn by.
            row: Its place in the layer's source.
            fields: The columns to return, or `None` for all of them.
        """
        source = self.renderer.source_of(layer_id)
        if not hasattr(source, "columns"):
            return {}
        shape = source.geometry.name
        names = [c for c in source.columns if c != shape]
        columns = {
            name: source[name].iloc[row]
            for name in (names if fields is None else fields)
            if name in names
        }
        return {"properties": columns} if columns else {}


def _value_of(held: Any, name: str | None, index: int) -> dict[str, Any]:
    """Return the number a point or a cell is coloured by as `value`, or nothing when there is none.

    Args:
        held: The mesh's point or cell arrays.
        name: The array it is coloured by.
        index: Which point or cell.
    """
    if name not in held or np.ndim(held[name][index]):
        return {}
    return {"value": held[name][index].item()}


def _middles(places: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the middle of each feature, and which row of the source it is.

    Args:
        places: The `(N, 3)` positions of its parts.
        rows: The row each part was drawn from.
    """
    order, part = np.unique(rows, return_inverse=True)
    sums = np.zeros((len(order), 3))
    np.add.at(sums, part, places)
    return sums / np.bincount(part)[:, None], order


def _shown(value: Any) -> str:
    """Return a value as the hover text writes it.

    Args:
        value: What was found.
    """
    return f"{value:.6g}" if isinstance(value, (float, np.floating)) else str(value)
