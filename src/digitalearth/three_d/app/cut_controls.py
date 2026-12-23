"""The dashboard controls that cut into a layer: a range of values, a box, and slices.

They share one :class:`LayerCut`, so a viewer can take the low values of the western half and slice what is left. The
layer itself is not changed. A cut copy of it is shown in its place, and goes when nothing is cut any more.
"""

from functools import partial
from typing import Any

import numpy as np

from digitalearth.three_d.app.controls import ControlPage, DashboardControl
from digitalearth.three_d.core.actors import without_gaps

__all__ = ["ClipControl", "LayerCut", "SlicesControl", "ThresholdControl"]

#: What the axes of a map are called on the panel.
_AXES = ("West to east", "South to north", "Bottom to top")


class LayerCut:
    """One layer, and what a viewer has cut off it.

    Args:
        scene: The scene the layer is in.
        layer_id: The layer.
    """

    def __init__(self, scene: Any, layer_id: str) -> None:
        """Start with nothing cut off."""
        self.scene = scene
        self.layer_id = layer_id
        #: The lowest and highest value kept, or `None` for all of them.
        self.between: tuple[float, float] | None = None
        #: The share of each axis that is kept, from 0 to 100.
        self.box: list[tuple[float, float]] = [(0.0, 100.0)] * 3
        #: Where along each axis a slice is, from 0 to 100, or `None` to show what is left whole.
        self.planes: tuple[float, float, float] | None = None
        #: The cut copy. It is changed rather than replaced: a page the browser draws knows a table of colours by an id
        #: that is used again once the table is gone, and would give the next copy none.
        self._copy: Any = None

    @classmethod
    def on(cls, page: ControlPage) -> "LayerCut":
        """Return the cut a page's controls share, on the scene's last volume or, without one, its last terrain or mesh.

        Args:
            page: The page, of a scene in which :func:`cuttable` found one.
        """
        cut = page.cut
        if not isinstance(cut, cls):
            cut = page.cut = cls(page.scene, str(cuttable(page.scene)))
        return cut

    @property
    def name(self) -> str:
        """What the cut copy is called on the plotter."""
        return f"{self.layer_id}-dashboard-cut"

    @property
    def mesh(self) -> Any:
        """The whole layer, as it is drawn now."""
        return self.scene.mesh_of(self.layer_id)

    @property
    def span(self) -> tuple[float, float]:
        """The lowest and highest value of the layer."""
        low, high = self.mesh.get_data_range(self.mesh.active_scalars_name)
        return float(low), float(high)

    @property
    def active(self) -> bool:
        """Whether anything is cut off."""
        whole = all(low <= 0 and high >= 100 for low, high in self.box)
        return self.between is not None or self.planes is not None or not whole

    def settle(self) -> None:
        """Show what the scene now holds: the layer, its cut copy, or neither when it is hidden."""
        scene = self.scene
        if self._copy is not None:
            self._copy.SetVisibility(False)
        if self.layer_id not in scene.layer_ids:
            return
        actor = scene.actor_of(self.layer_id)
        if actor is None or not scene.figure_spec.layers.is_visible(self.layer_id):
            return
        # With what is drawn beside it, such as the sides of a solid terrain.
        scene.renderer.set_visible(self.layer_id, not self.active)
        if not self.active:
            return
        cut = self._left()
        if cut.n_cells:
            self._draw(cut, actor)

    def _left(self) -> Any:
        """Return what is left of the layer."""
        import pyvista as pv

        whole = self.mesh
        scalars = whole.active_scalars_name
        cut = without_gaps(whole)
        if self.between is not None:
            cut = cut.threshold(self.between, scalars=scalars, all_scalars=False)
        ends = np.array(whole.bounds).reshape(3, 2)
        size = ends[:, 1] - ends[:, 0]
        for axis, kept in zip(np.eye(3), self.box, strict=True):
            # A plane for each end that was moved. A box filter leaves whole cells standing on a flat surface.
            for share, whole_way, outwards in zip(kept, (0, 100), (-1, 1), strict=True):
                if share != whole_way and cut.n_cells:
                    place = ends[:, 0] + size * share / 100
                    cut = cut.clip(normal=axis * outwards, origin=place * axis)
        if cut.n_cells and self.planes is not None:
            places = ends[:, 0] + size * np.array(self.planes) / 100
            # A plane exactly on the outside of the layer cuts nothing.
            places = np.clip(places, ends[:, 0] + size * 1e-6, ends[:, 1] - size * 1e-6)
            sheets = [
                cut.slice(normal=axis, origin=place * axis)
                for axis, place in zip(np.eye(3), places, strict=True)
                if size[axis.argmax()] > 0
            ]
            cut = pv.MultiBlock([sheet for sheet in sheets if sheet.n_cells]).combine()
        return cut

    def _draw(self, cut: Any, actor: Any) -> None:
        """Draw the cut copy in the layer's own colours.

        Args:
            cut: What is left of the layer.
            actor: The layer's actor.
        """
        import pyvista as pv

        table = actor.mapper.lookup_table
        # A volume's table also says how see-through each value is, and the copy is solid.
        colours = np.array(table.values)
        colours[:, -1] = 255
        if self._copy is None:
            solid = pv.LookupTable()
            solid.values, solid.scalar_range = colours, tuple(table.scalar_range)
            self._copy = self.scene.plotter.add_mesh(
                cut,
                name=self.name,
                scalars=self.mesh.active_scalars_name,
                cmap=solid,
                show_scalar_bar=False,
                reset_camera=False,
                lighting=self.scene.get_layer(self.layer_id).kind != "volume",
            )
            self.scene.renderer.follow(self.layer_id, self.name, self._copy)
            return
        mapper = self._copy.mapper
        mapper.dataset = cut
        mapper.Update()
        mapper.lookup_table.values = colours
        mapper.scalar_range = tuple(table.scalar_range)
        self._copy.SetVisibility(True)


def cuttable(scene: Any) -> str | None:
    """Return the layer a dashboard cuts: the last volume, or the last terrain or mesh, or `None` without either.

    Args:
        scene: The scene.
    """
    kinds: dict[str, str] = {
        name: scene.get_layer(name).kind for name in scene.layer_ids
    }
    for wanted in (("volume",), ("terrain", "mesh", "blocks", "isosurface")):
        for name in reversed(kinds):
            mesh = scene.mesh_of(name) if kinds[name] in wanted else None
            if mesh is not None and mesh.active_scalars_name is not None:
                return name
    return None


class ThresholdControl(DashboardControl):
    """A slider with two ends: which values of a layer are shown."""

    name = "threshold"

    def build(self) -> None:
        """Add the slider, open on every value."""
        self._cut = LayerCut.on(self.page)
        low, high = self._cut.span
        step = float(f"{(high - low) / 100 or 1.0:.1g}")
        # Whole steps, so that the two ends of the slider are reached.
        self._ends = [
            float(step * np.floor(low / step)),
            float(step * np.ceil(high / step)),
        ]
        key = self.page.key("threshold")
        self.page.watch(key, list(self._ends), self._keep)
        self.page.slider(
            key,
            f"Values from {{{{ {key}[0] }}}} to {{{{ {key}[1] }}}}",
            self._ends[0],
            self._ends[1],
            step,
            ends=2,
        )

    def _keep(self, ends: Any) -> None:
        """Keep the values between two.

        Args:
            ends: The lowest and the highest.
        """
        low, high = (float(v) for v in ends)
        whole = low <= self._ends[0] and high >= self._ends[1]
        self._cut.between = None if whole else (low, high)


class ClipControl(DashboardControl):
    """A slider with two ends for each axis: which part of a layer is shown."""

    name = "clip"

    def build(self) -> None:
        """Add the three sliders, open on the whole layer."""
        self._cut = LayerCut.on(self.page)
        for index, axis in enumerate(_AXES):
            key = self.page.key(f"clip_{index}")
            self.page.watch(key, [0, 100], partial(self._keep, index))
            self.page.slider(
                key,
                f"{axis}: {{{{ {key}[0] }}}} to {{{{ {key}[1] }}}} %",
                0,
                100,
                1,
                ends=2,
            )

    def _keep(self, index: int, ends: Any) -> None:
        """Keep a part of one axis.

        Args:
            index: Which axis.
            ends: Where the part begins and ends, in percent.
        """
        self._cut.box[index] = (float(ends[0]), float(ends[1]))


class SlicesControl(DashboardControl):
    """A switch that shows a layer as three slices, and a slider for each."""

    name = "slices"

    def build(self) -> None:
        """Add the switch, which is off, and the sliders, which are half way."""
        from trame.widgets import vuetify3

        self._cut = LayerCut.on(self.page)
        shown = self.page.key("slices_shown")
        self.page.watch(shown, False, self._show)
        vuetify3.VCheckbox(
            v_model=(shown,),
            label="Slices",
            density="compact",
            hide_details=True,
        )
        self._places = [50.0, 50.0, 50.0]
        for index, axis in enumerate(_AXES):
            key = self.page.key(f"slices_{index}")
            self.page.watch(key, 50, partial(self._move, index))
            self.page.slider(key, f"{axis}: {{{{ {key} }}}} %", 0, 100, 1)

    def _show(self, shown: bool) -> None:
        """Switch the slices on or off.

        Args:
            shown: Whether they are on.
        """
        self._cut.planes = tuple(self._places) if shown else None  # type: ignore[assignment]

    def _move(self, index: int, place: float) -> None:
        """Move one of the slices.

        Args:
            index: Which one.
            place: How far along its axis, in percent.
        """
        self._places[index] = float(place)
        self._show(self._cut.planes is not None)
