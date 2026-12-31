"""The box round the data and the plane at one side of it, which stay fitted to the data as the scene changes.

PyVista has both, but it measures what is drawn, which the vertical exaggeration has stretched already, and then
stretches the result again. It also draws them again by itself when something is added, without their look (#903).
"""

import inspect
from abc import ABC, abstractmethod
from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Self

import numpy as np

if TYPE_CHECKING:  # pragma: no cover - resolved by the type checker, never at runtime
    import pyvista as pv

__all__ = ["DataBox", "DataFloor", "DataFurniture", "fit_furniture"]

#: Marks an actor that stands beside the data, so that nothing is fitted to it.
_BESIDE = "_de_beside_data"
#: Where a plotter keeps what is fitted to its data.
_FITTED = "_de_fitted"
#: The sides a floor can lie at, each as its axis and which end of it.
FACES = {
    f"{sign}{axis}": (index, end)
    for index, axis in enumerate("xyz")
    for end, sign in enumerate("-+")
}


def set_beside_data(actor: Any) -> Any:
    """Mark an actor as furniture, which the box and the floor do not count as data.

    Args:
        actor: The actor.

    Returns:
        The same actor.

    Examples:
        - A second block that does not make the box round the first any wider:
            ```python
            >>> import pyvista as pv
            >>> from digitalearth.three_d.decoration.furniture import data_bounds, set_beside_data
            >>> plotter = pv.Plotter(off_screen=True)
            >>> _ = plotter.add_mesh(pv.Box((0, 4, 0, 4, 1, 3)))
            >>> _ = set_beside_data(plotter.add_mesh(pv.Box((90, 99, 0, 4, 1, 3))))
            >>> data_bounds(plotter.renderer).tolist()
            [[0.0, 4.0], [0.0, 4.0], [1.0, 3.0]]
            >>> plotter.close()

            ```
    """
    actor.SetObjectName(_BESIDE)
    return actor


@contextmanager
def handles_beside_data(plotter: Any, *, meshes: bool = False) -> Iterator[None]:
    """Mark the handles of a tool that is added meanwhile, which reach past the data they are for.

    They are marked as well when the tool fails, since those it had added by then stay in the scene.

    Args:
        plotter: The plotter the tool is added to.
        meshes: Whether its meshes are handles as well, such as the arrows a model is moved by. The mesh a tool cuts
            is data.

    Yields:
        Nothing. The tool is added inside the `with` block.

    Examples:
        - A plane that cuts a block, whose own outline is larger than the block:
            ```python
            >>> import pyvista as pv
            >>> from digitalearth.three_d.decoration.furniture import data_bounds, handles_beside_data
            >>> plotter = pv.Plotter(off_screen=True)
            >>> with handles_beside_data(plotter):
            ...     _ = plotter.add_mesh_clip_plane(pv.Box((10, 20, 10, 20, 5, 7)), normal="z")
            >>> data_bounds(plotter.renderer).round(2).tolist()[:2]
            [[10.0, 20.0], [10.0, 20.0]]
            >>> plotter.close()

            ```
    """
    import pyvista as pv

    before = list(plotter.renderer.GetViewProps())
    try:
        yield
    finally:
        for prop in plotter.renderer.GetViewProps():
            if prop not in before and (meshes or not isinstance(prop, pv.Prop3D)):
                set_beside_data(prop)


def data_bounds(renderer: Any) -> np.ndarray | None:
    """Return the box the data is in, without the exaggeration.

    Hidden layers, labels, the labelled axes, and what :func:`set_beside_data` and :func:`handles_beside_data` marked
    are left out.

    Args:
        renderer: The renderer the data is drawn in.

    Returns:
        The lower and upper end along each axis, as `(3, 2)` numbers, or `None` when there is no data.

    Examples:
        - A block drawn twice as tall as it is:
            ```python
            >>> import pyvista as pv
            >>> from digitalearth.three_d.decoration.furniture import data_bounds
            >>> plotter = pv.Plotter(off_screen=True)
            >>> plotter.set_scale(zscale=2)
            >>> _ = plotter.add_mesh(pv.Box((0, 4, 0, 4, 1, 3)))
            >>> data_bounds(plotter.renderer).tolist()
            [[0.0, 4.0], [0.0, 4.0], [1.0, 3.0]]
            >>> plotter.close()

            ```
        - Nothing drawn yet:
            ```python
            >>> import pyvista as pv
            >>> from digitalearth.three_d.decoration.furniture import data_bounds
            >>> plotter = pv.Plotter(off_screen=True)
            >>> print(data_bounds(plotter.renderer))
            None
            >>> plotter.close()

            ```
    """
    boxes = []
    for actor in renderer.actors.values():
        # The labelled axes are known by where PyVista keeps them, since a served page has a button that draws them.
        if actor.GetObjectName() == _BESIDE or actor is renderer.cube_axes_actor:
            continue
        if not (actor.GetVisibility() and actor.GetUseBounds()):
            continue
        bounds = actor.GetBounds()
        # A label has none, and an empty one has its ends the wrong way round.
        if bounds is not None and bounds[0] <= bounds[1]:
            boxes.append(np.reshape(bounds, (3, 2)))
    if not boxes:
        return None
    every = np.array(boxes)
    ends = np.column_stack([every[:, :, 0].min(axis=0), every[:, :, 1].max(axis=0)])
    return np.asarray(ends / np.reshape(renderer.scale, (3, 1)))


def _side(face: Any) -> str:
    """Return the name of a side as :data:`FACES` spells it.

    Args:
        face: The side. A letter alone is the lower end, as PyVista reads it.

    Returns:
        A key of :data:`FACES`.

    Raises:
        ValueError: when there is no such side.
    """
    side = str(face).lower()
    side = f"-{side}" if side in ("x", "y", "z") else side
    if side not in FACES:
        raise ValueError(f"floor(face=) is one of {list(FACES)}, got {face!r}")
    return side


def fit_furniture(scene: Any) -> None:
    """Fit the box and the floor of a scene to its data, because that has changed.

    Args:
        scene: The scene. One without a window has neither yet.

    Examples:
        - After something was added to the plotter behind the scene's back:
            ```python
            >>> import pyvista as pv
            >>> from digitalearth.three_d import Scene3D
            >>> from digitalearth.three_d.decoration.furniture import fit_furniture
            >>> scene = Scene3D(off_screen=True)
            >>> _ = scene.add_mesh(pv.Box((0, 4, 0, 4, 1, 3)))
            >>> _ = scene.bounding_box()
            >>> _ = scene.plotter.add_mesh(pv.Box((0, 9, 0, 4, 1, 3)), render=False)
            >>> fit_furniture(scene)
            >>> [box] = [one for one in scene.plotter.actors.values() if one.GetObjectName()]
            >>> [float(end) for end in box.GetBounds()]
            [0.0, 9.0, 0.0, 4.0, 1.0, 3.0]
            >>> scene.close()

            ```
    """
    for piece in getattr(getattr(scene, "_plotter", None), _FITTED, []):
        piece.fit()


class DataFurniture(ABC):
    """Something that is fitted to the data again before each frame.

    Args:
        plotter: The plotter to draw on.
        color: Its colour; `None` is the theme's.
        opacity: How solid it is, from 0 to 1.
        line_width: How wide its lines are, in pixels.
        lighting: Whether light falls on it; `None` is the theme's choice.
        reset_camera: Whether to frame the whole scene again.
    """

    def __init__(
        self,
        plotter: Any,
        *,
        color: Any = None,
        opacity: float = 1.0,
        line_width: float | None = None,
        lighting: bool | None = None,
        reset_camera: bool | None = None,
    ):
        """Record how it looks. Nothing is drawn until :meth:`draw`."""
        self.plotter = plotter
        self.renderer = plotter.renderer
        self.theme = plotter.theme
        self.color = color
        self.opacity = opacity
        self.line_width = line_width
        self.lighting = self.theme.lighting if lighting is None else lighting
        self.reset_camera = reset_camera
        self._fitted = np.zeros((3, 2))
        self._mesh: Any = None
        self._actor: Any = None

    @classmethod
    def check(cls, style: dict[str, Any]) -> None:
        """Refuse keywords it does not take, before there is a window to draw it in.

        Args:
            style: The keywords.

        Raises:
            TypeError: for one it does not take.

        Examples:
            - A colour spelled in another way than PyVista does:
                ```python
                >>> from digitalearth.three_d.decoration.furniture import DataBox
                >>> DataBox.check({"color": "red"})
                >>> DataBox.check({"colour": "red"})  # doctest: +ELLIPSIS
                Traceback (most recent call last):
                    ...
                TypeError: 'colour' is not a keyword of it; it takes ['color', 'corner_factor', ...]

                ```
        """
        taken = {
            name
            for kind in (cls, DataFurniture)
            for name, one in inspect.signature(kind).parameters.items()
            if one.kind is one.KEYWORD_ONLY
        }
        for name in style:
            if name not in taken:
                raise TypeError(
                    f"{name!r} is not a keyword of it; it takes {sorted(taken)}"
                )

    @abstractmethod
    def shape(self, box: np.ndarray) -> "pv.PolyData":
        """Return the shape that goes with a box.

        Args:
            box: The ends of the data along each axis, as `(3, 2)` numbers.

        Returns:
            The shape, in the coordinates of the data.
        """

    @abstractmethod
    def style(self, prop: Any) -> None:
        """Set the part of the look that only this shape has.

        Args:
            prop: The property of its actor.
        """

    def add(self, actor: Any) -> None:
        """Put the actor in the scene.

        Args:
            actor: The actor.
        """
        self.renderer.add_actor(
            actor, reset_camera=self.reset_camera, pickable=False, render=False
        )

    def build(self) -> Self:
        """Make its actor, which is where a colour there is not is refused.

        Returns:
            Itself.
        """
        import pyvista as pv

        self._mesh = self.shape(np.zeros((3, 2)))
        self._actor = set_beside_data(pv.Actor(mapper=pv.DataSetMapper(self._mesh)))
        prop = self._actor.prop
        prop.opacity = self.opacity
        prop.lighting = self.lighting
        if self.line_width:
            prop.line_width = self.line_width
        self.style(prop)
        return self

    def draw(self) -> Any:
        """Put it round the data and keep it there.

        Returns:
            Its actor.
        """
        if self._actor is None:
            self.build()
        actor = self._actor
        self.fit()
        self.add(actor)
        fitted = [
            piece
            for piece in getattr(self.plotter, _FITTED, [])
            if piece.renderer.HasViewProp(piece._actor)
        ]
        setattr(self.plotter, _FITTED, [*fitted, self])
        watch: list[int] = []

        def _fit(*_event: Any) -> None:
            if self.renderer.HasViewProp(actor):
                self.fit()
            else:
                self.renderer.RemoveObserver(watch[0])

        # A scene fits it after each change of its own. This is for what is added to the plotter directly.
        watch.append(self.renderer.AddObserver("StartEvent", _fit))
        return actor

    def fit(self) -> None:
        """Fit it to the data as it is now. Without any data it is not seen."""
        box = data_bounds(self.renderer)
        self._actor.SetVisibility(box is not None)
        if box is None or np.array_equal(box, self._fitted):
            return
        self._fitted = box
        self._mesh.copy_from(self.shape(box))


class DataBox(DataFurniture):
    """The outline of the box the data is in.

    Args:
        plotter: The plotter to draw on.
        color: Its colour; `None` is the theme's.
        corner_factor: How far the lines reach from each corner, as a share of the side; 0.5 joins them.
        outline: Whether to draw lines rather than solid sides.
        culling: Which side of a solid face to leave out, `"front"`, `"back"` or `False`.
        render_lines_as_tubes: Whether the lines are shaded like tubes.
        **look: As :class:`DataFurniture`.

    Examples:
        - The box of a layer drawn twice as tall, before it is stretched:
            ```python
            >>> import pyvista as pv
            >>> from digitalearth.three_d.decoration.furniture import DataBox
            >>> plotter = pv.Plotter(off_screen=True)
            >>> plotter.set_scale(zscale=2)
            >>> _ = plotter.add_mesh(pv.Box((0, 4, 0, 4, 0, 3)))
            >>> box = DataBox(plotter, color="black").draw()
            >>> [float(end) for end in box.mapper.dataset.bounds]
            [0.0, 4.0, 0.0, 4.0, 0.0, 3.0]
            >>> [float(end) for end in box.GetBounds()]
            [0.0, 4.0, 0.0, 4.0, 0.0, 6.0]
            >>> plotter.close()

            ```
    """

    def __init__(
        self,
        plotter: Any,
        *,
        color: Any = "grey",
        corner_factor: float = 0.5,
        outline: bool = True,
        culling: Any = "front",
        render_lines_as_tubes: bool = False,
        **look: Any,
    ):
        """Record how the box looks."""
        super().__init__(plotter, color=color, **look)
        self.corner_factor = corner_factor
        self.outline = outline
        self.culling = culling
        self.render_lines_as_tubes = render_lines_as_tubes

    def shape(self, box: np.ndarray) -> "pv.PolyData":
        """Return the outline of a box, or its six sides.

        Args:
            box: The ends of the data along each axis.

        Returns:
            Lines, or six faces with `outline=False`.
        """
        import pyvista as pv

        solid = pv.Box(box.ravel())
        if not self.outline:
            return solid
        return solid.outline_corners(factor=self.corner_factor)

    def style(self, prop: Any) -> None:
        """Set the colour and how the lines and sides are drawn.

        Args:
            prop: The property of the box.
        """
        prop.color = self.theme.outline_color if self.color is None else self.color
        prop.render_lines_as_tubes = self.render_lines_as_tubes
        prop.culling = self.culling or "none"


class DataFloor(DataFurniture):
    """A plane at one side of the box the data is in.

    Args:
        plotter: The plotter to draw on.
        face: The side: `"-z"` for the bottom, `"+z"`, `"-x"`, `"+x"`, `"-y"` or `"+y"`.
        color: Its colour; `None` is the theme's.
        lighting: Whether light falls on it.
        i_resolution: How many cells it has one way.
        j_resolution: And the other.
        show_edges: Whether to draw the edges of its cells.
        edge_color: Their colour; `None` is the theme's.
        pad: How much wider than the data it is, as a share of the size of the data.
        offset: How far out it lies, as a share of the size of the data that way.
        pickable: Whether a click can hit it.
        **look: As :class:`DataFurniture`.

    Raises:
        ValueError: for a side there is not.

    Examples:
        - Under the lowest point of the data:
            ```python
            >>> import pyvista as pv
            >>> from digitalearth.three_d.decoration.furniture import DataFloor
            >>> plotter = pv.Plotter(off_screen=True)
            >>> _ = plotter.add_mesh(pv.Box((0, 4, 0, 4, 5, 7)))
            >>> floor = DataFloor(plotter, face="-z").draw()
            >>> [float(end) for end in floor.GetBounds()]
            [0.0, 4.0, 0.0, 4.0, 5.0, 5.0]
            >>> plotter.close()

            ```
        - A wall behind the data, half as wide again as the data is:
            ```python
            >>> import pyvista as pv
            >>> from digitalearth.three_d.decoration.furniture import DataFloor
            >>> plotter = pv.Plotter(off_screen=True)
            >>> _ = plotter.add_mesh(pv.Box((0, 4, 0, 4, 1, 3)))
            >>> wall = DataFloor(plotter, face="+x", pad=0.5).draw()
            >>> [float(end) for end in wall.GetBounds()]
            [4.0, 4.0, -1.0, 5.0, 0.5, 3.5]
            >>> plotter.close()

            ```
    """

    def __init__(
        self,
        plotter: Any,
        *,
        face: str = "-z",
        color: Any = None,
        lighting: bool | None = False,
        i_resolution: int = 10,
        j_resolution: int = 10,
        show_edges: bool = False,
        edge_color: Any = None,
        pad: float = 0.0,
        offset: float = 0.0,
        pickable: bool = False,
        **look: Any,
    ):
        """Record where the floor lies and how it looks."""
        self.face = _side(face)
        super().__init__(plotter, color=color, lighting=lighting, **look)
        self.resolution = (int(i_resolution), int(j_resolution))
        self.show_edges = show_edges
        self.edge_color = edge_color
        self.pad = pad
        self.offset = offset
        self.pickable = pickable

    @classmethod
    def check(cls, style: dict[str, Any]) -> None:
        """Refuse keywords it does not take and a side there is not, before there is a window to draw it in.

        Args:
            style: The keywords.

        Raises:
            TypeError: for a keyword it does not take.
            ValueError: for a side there is not.
        """
        super().check(style)
        _side(style.get("face", "-z"))

    def shape(self, box: np.ndarray) -> "pv.PolyData":
        """Return the plane at its side of a box.

        Args:
            box: The ends of the data along each axis.

        Returns:
            The plane, in as many cells as were asked for.
        """
        import pyvista as pv

        axis, end = FACES[self.face]
        size = (box[:, 1] - box[:, 0]) * (1 + self.pad)
        corner = box.mean(axis=1) - size / 2
        corner[axis] = box[axis, end] + (2 * end - 1) * size[axis] * self.offset
        one, other = (np.eye(3)[side] * size[side] for side in range(3) if side != axis)
        plane = pv.Plane(
            i_size=1,
            j_size=1,
            i_resolution=self.resolution[0],
            j_resolution=self.resolution[1],
        )
        across, along = plane.points[:, 0] + 0.5, plane.points[:, 1] + 0.5
        plane.points = corner + np.outer(across, one) + np.outer(along, other)
        plane.clear_data()
        return plane

    def style(self, prop: Any) -> None:
        """Set the colour and the edges.

        Args:
            prop: The property of the floor.
        """
        prop.color = self.theme.floor_color if self.color is None else self.color
        prop.show_edges = self.show_edges
        prop.edge_color = (
            self.theme.edge_color if self.edge_color is None else self.edge_color
        )

    def add(self, actor: Any) -> None:
        """Put the floor in the scene, where a click can hit it if that was asked for.

        Args:
            actor: The floor.
        """
        super().add(actor)
        actor.SetPickable(self.pickable)
