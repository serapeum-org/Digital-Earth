"""The controls of a served dashboard, one class each, and the page they share.

A :class:`DashboardControl` lays out its own widgets, applies what the viewer does with them, and follows the scene
when something else changes it. The :class:`ControlPage` gives each its state variables and tells a viewer's move from
the page's own echo of it, so a control only says what a new value means.

:class:`PlayableControl` is the base of the two that run by themselves: time and the tour.
"""

import asyncio
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from functools import partial
from typing import Any, ClassVar
from uuid import uuid4

import numpy as np

from digitalearth.base.camera_path import CameraPath
from digitalearth.base.opacity import OpacityCurve

__all__ = [
    "ControlPage",
    "DashboardControl",
    "ExaggerationControl",
    "LayersControl",
    "OpacityControl",
    "PlayableControl",
    "TimeControl",
    "TourControl",
]

#: Where the panel sits. `fixed` because PyVista's menu card, which hosts it, clips anything positioned inside it.
_PANEL_STYLE = (
    "position: fixed; top: 64px; left: 20px; z-index: 1; width: 280px; "
    "max-height: calc(100vh - 84px); overflow-y: auto;"
)

#: How many values of a volume get a slider of their own.
_OPACITY_STOPS = 5
#: The colormaps a viewer can choose from, beside the one the volume has.
_COLORMAPS = ("viridis", "magma", "turbo", "coolwarm", "terrain", "gray")
#: How much faster or slower than its own rate a playing control can run.
_SPEEDS = (0.25, 0.5, 1, 2, 4)
#: How many times a second the camera moves on a playing tour.
_TOUR_FPS = 10.0


@contextmanager
def _camera_kept(camera: Any) -> Iterator[None]:
    """Put a camera back where it was after something that moves it.

    Args:
        camera: The plotter's camera.

    Yields:
        Nothing; the camera is restored on leaving.
    """
    kept = {
        name: getattr(camera, name)
        for name in (
            "position",
            "focal_point",
            "up",
            "parallel_projection",
            "parallel_scale",
        )
    }
    try:
        yield
    finally:
        for name, value in kept.items():
            setattr(camera, name, value)


class ControlPage:
    """The page a scene is served on, as its controls see it.

    Every state variable is named with a prefix of its own: a notebook serves all its scenes from one server, and two
    dashboards sharing a name would move each other's controls.

    Args:
        scene: The scene the controls act on.
    """

    def __init__(self, scene: Any) -> None:
        """Hold the scene until the page is built."""
        self.scene = scene
        self.controls: list[DashboardControl] = []
        #: What the viewer cut off a layer, shared by the controls that cut.
        self.cut: Any = None
        self._prefix = f"digitalearth_{uuid4().hex[:12]}"
        #: Each variable's last known value, so an echo of it is not taken for a move.
        self._values: dict[str, Any] = {}
        self._viewer: Any = None

    def build(self) -> None:
        """Lay the controls out in the page being built. PyVista calls this as its `add_menu_items`."""
        from pyvista.trame.ui import get_viewer
        from trame.widgets import vuetify3

        plotter = self.scene.plotter
        self._viewer = get_viewer(
            plotter, suppress_rendering=plotter.suppress_rendering
        )
        with vuetify3.VCard(style=_PANEL_STYLE, classes="pa-3"):
            for control in self.controls:
                control.build()

    @property
    def state(self) -> Any:
        """The page's state, shared with the browser."""
        return self._viewer.server.state

    @property
    def controller(self) -> Any:
        """The server's own events, such as a viewer leaving."""
        return self._viewer.server.controller

    def key(self, name: str) -> str:
        """Return this page's name for a state variable.

        Args:
            name: What the control calls it.
        """
        return f"{self._prefix}_{name}"

    def watch(self, key: str, value: Any, moved: Callable[[Any], Any]) -> None:
        """Call `moved` when a variable changes, then refresh the live view.

        Args:
            key: The state variable.
            value: The value it opens with. trame reports a variable's first value as a change too, and the scene
                already shows that one.
            moved: Applies a new value to the scene.
        """
        self.set(key, value)

        def _changed(**values: Any) -> None:
            if values[key] == self._values[key]:
                return
            self._values[key] = values[key]
            moved(values[key])
            self._settle()
            self._viewer.update()

        self.state.change(key)(_changed)

    def set(self, key: str, value: Any) -> None:
        """Move a control to match the scene, without that counting as the viewer moving it.

        Args:
            key: The state variable.
            value: What the scene shows now.
        """
        self._values[key] = value
        self.state[key] = value

    def value(self, key: str) -> Any:
        """Return a variable's last known value.

        Args:
            key: The state variable.
        """
        return self._values[key]

    def aim(self) -> None:
        """Send the scene's camera to the browser, which owns it wherever the browser renders."""
        self._viewer.push_camera()

    def sync(self) -> None:
        """Let every control follow what was just drawn."""
        for control in self.controls:
            control.sync()
        self._settle()

    def _settle(self) -> None:
        """Cut again what was just changed: the cut itself, or the layer it is made in."""
        if self.cut is not None:
            self.cut.settle()

    @staticmethod
    def slider(
        key: str, caption: str, low: float, high: float, step: float, ends: int = 1
    ) -> None:
        """Add a captioned slider.

        Args:
            key: The state variable it moves.
            caption: The text above it, which may read `key`.
            low: The smallest value.
            high: The largest.
            step: The distance between stops.
            ends: 1 for a slider that picks a value, 2 for one that picks a range.
        """
        from trame.widgets import html, vuetify3

        html.Div(caption, classes="text-body-2 mt-2")
        widget = vuetify3.VRangeSlider if ends == 2 else vuetify3.VSlider
        widget(
            v_model=(key,),
            min=(low,),
            max=(high,),
            step=(step,),
            density="compact",
            hide_details=True,
        )


class DashboardControl(ABC):
    """One thing a viewer can change about a served scene.

    Args:
        page: The page it is on.
    """

    #: What `dashboard(controls=)` calls it.
    name: ClassVar[str]

    def __init__(self, page: ControlPage) -> None:
        """Join a page."""
        self.page = page

    @property
    def scene(self) -> Any:
        """The scene the control acts on."""
        return self.page.scene

    @abstractmethod
    def build(self) -> None:
        """Add the control's widgets to the page."""

    def sync(self) -> None:  # noqa: B027 - a control that nothing else moves has nothing to follow
        """Follow a scene that something else just changed."""


class LayersControl(DashboardControl):
    """A checkbox per layer the scene holds when the page opens."""

    name = "layers"

    def __init__(self, page: ControlPage) -> None:
        """Join a page."""
        super().__init__(page)
        #: The layers the viewer unticked, which a redrawn frame must not bring back.
        self._hidden: set[str] = set()
        #: The state variable behind each layer's checkbox.
        self._boxes: dict[str, str] = {}

    def build(self) -> None:
        """Add the checkboxes."""
        from trame.widgets import vuetify3

        layers = self.scene.figure_spec.layers
        names = list(self.scene.layer_ids)
        # The labels are read from the state rather than written into the markup, because a layer id is any text the
        # caller chose and the page is a Vue template.
        labels = self.page.key("names")
        self.page.state[labels] = names
        for index, layer_id in enumerate(names):
            key = self.page.key(f"layer_{index}")
            self._boxes[layer_id] = key
            self.page.watch(
                key, layers.is_visible(layer_id), partial(self._show, layer_id)
            )
            vuetify3.VCheckbox(
                v_model=(key,),
                label=(f"{labels}[{index}]",),
                density="compact",
                hide_details=True,
            )

    def _show(self, layer_id: str, visible: bool) -> None:
        """Show or hide a layer because the viewer asked.

        Args:
            layer_id: The layer whose checkbox moved. One the scene no longer holds is only remembered, so it is still
                hidden if a later frame draws it again.
            visible: Whether the box is ticked.
        """
        if visible:
            self._hidden.discard(layer_id)
        else:
            self._hidden.add(layer_id)
        if layer_id in self.scene.layer_ids:
            self.scene.set_visible(layer_id, bool(visible))

    def sync(self) -> None:
        """Keep the layers the viewer hid hidden, and tick the boxes of the ones that show."""
        for layer_id in self._hidden.intersection(self.scene.layer_ids):
            self.scene.set_visible(layer_id, False)
        layers = self.scene.figure_spec.layers
        for layer_id, key in self._boxes.items():
            if layer_id in self.scene.layer_ids:
                self.page.set(key, layers.is_visible(layer_id))


class ExaggerationControl(DashboardControl):
    """A slider over the scene's vertical exaggeration.

    The slider carries a factor of the scale the page opened with, not the scale. A scene drawing metres over degrees
    is legible around 1e-5, and Vuetify rounds a slider to the decimals its step is written with: a step of 8e-7 is
    written with none, so every position would round to 0.
    """

    name = "exaggeration"

    def build(self) -> None:
        """Add the slider."""
        self._key = self.page.key("exaggeration")
        self._scale = self.scene.vertical_exaggeration
        self.page.watch(self._key, 1.0, self._exaggerate)
        self.page.slider(
            self._key,
            f"Vertical exaggeration: {{{{ Number({self._key} * {self._scale}).toPrecision(2) }}}}",
            0.1,
            10.0,
            0.1,
        )

    def _exaggerate(self, factor: float) -> None:
        """Set the scene's vertical exaggeration, keeping the viewer's zoom and direction.

        Setting it re-fits the camera to the whole scene, which a viewer dragging a slider would pay for on every step.
        The camera is put back instead, moved up or down with the point it looks at: the scale stretches heights from
        zero, so high ground would otherwise leave the picture.

        Args:
            factor: The slider's value, a multiple of the scale the page opened with.
        """
        camera = self.scene.plotter.camera
        before = self.scene.vertical_exaggeration
        with _camera_kept(camera):
            self.scene.vertical_exaggeration = float(factor) * self._scale
        position, focal_point = camera.position, camera.focal_point
        rise = focal_point[2] * (self.scene.vertical_exaggeration / before - 1)
        camera.position = (*position[:2], position[2] + rise)
        camera.focal_point = (*focal_point[:2], focal_point[2] + rise)
        self.scene.plotter.renderer.ResetCameraClippingRange()

    def sync(self) -> None:
        """Move the slider to the scale the scene has now."""
        self.page.set(self._key, self.scene.vertical_exaggeration / self._scale)


class OpacityControl(DashboardControl):
    """How solid each value of a volume is, as a slider for each of several values, and its colours.

    Args:
        page: The page it is on.
        layer_id: The volume.
    """

    name = "opacity"

    def __init__(self, page: ControlPage, layer_id: str) -> None:
        """Join a page."""
        super().__init__(page)
        self.layer_id = layer_id
        #: What the viewer changed, which a redrawn frame must not undo.
        self._chosen: dict[str, Any] = {}

    def build(self) -> None:
        """Add the sliders, which open on what the volume shows now, and the choice of colours."""
        from trame.widgets import vuetify3

        table = self.scene.actor_of(self.layer_id).mapper.lookup_table
        low, high = (float(v) for v in table.scalar_range)
        self._values = np.linspace(low, high, _OPACITY_STOPS)
        shown = np.interp(
            self._values,
            np.linspace(low, high, table.n_values),
            table.values[:, -1] / 255,
        )
        self._keys = []
        for index, value in enumerate(self._values):
            key = self.page.key(f"opacity_{index}")
            self._keys.append(key)
            self.page.watch(
                key, round(float(np.asarray(shown)[index]), 2), self._reshape
            )
            self.page.slider(
                key,
                f"Opacity at {value:.3g}: {{{{ Number({key}).toFixed(2) }}}}",
                0.0,
                1.0,
                0.05,
            )
        colours = self.page.key("opacity_cmap")
        now = self.scene.get_layer(self.layer_id).symbology.props.get("cmap")
        names = list(dict.fromkeys([str(now), *_COLORMAPS]))
        self.page.watch(
            colours,
            str(now),
            lambda cmap: self._restyle(cmap=cmap),
        )
        vuetify3.VSelect(
            v_model=(colours,),
            items=(repr(names),),
            label="Colours",
            density="compact",
            hide_details=True,
            classes="mt-2",
        )

    def _reshape(self, _opacity: float) -> None:
        """Give the volume the curve the sliders draw.

        Args:
            _opacity: The value of the slider that moved; all of them are read.
        """
        solid = [float(self.page.value(key)) for key in self._keys]
        curve = OpacityCurve(tuple(zip(self._values, solid, strict=True)))
        self._restyle(opacity=curve)

    def _restyle(self, **chosen: Any) -> None:
        """Change the volume because the viewer asked, and remember it.

        Args:
            **chosen: The `opacity` or the `cmap`.
        """
        self._chosen |= chosen
        self.sync()

    def sync(self) -> None:
        """Give a volume that was drawn again what the viewer chose for the one before."""
        if not self._chosen or self.layer_id not in self.scene.layer_ids:
            return
        if self.scene.actor_of(self.layer_id) is not None:
            self.scene.restyle_volume(self.layer_id, **self._chosen)


class PlayableControl(DashboardControl):
    """A slider that can also run by itself: a play button, a speed, and a position.

    Args:
        page: The page it is on.
        count: How many positions there are.
        fps: How many it passes a second at normal speed.
    """

    def __init__(self, page: ControlPage, count: int, fps: float) -> None:
        """Join a page."""
        super().__init__(page)
        self.count = count
        self.fps = fps
        self._running: asyncio.Task[None] | None = None

    @property
    @abstractmethod
    def caption(self) -> str:
        """The text above the slider."""

    @abstractmethod
    def show(self, index: int) -> None:
        """Show one position.

        Args:
            index: Which one, from 0.
        """

    def build(self) -> None:
        """Add the slider, and the button and speed that run it."""
        from trame.widgets import vuetify3

        self._key = self.page.key(self.name)
        self._playing = self.page.key(f"{self.name}_playing")
        self._speed = self.page.key(f"{self.name}_speed")
        self.page.watch(self._key, 0, self.show)
        self.page.slider(self._key, self.caption, 0, self.count - 1, 1)
        if self.count < 2:
            return
        self.page.watch(self._playing, False, self._play)
        self.page.watch(self._speed, 1, lambda speed: None)
        says = f"({self._playing} ? 'Pause ' : 'Play ') + '{self.name}'"
        with vuetify3.VRow(classes="ma-0 mt-1", align="center", no_gutters=True):
            vuetify3.VBtn(
                icon=(f"{self._playing} ? 'mdi-pause' : 'mdi-play'",),
                click=f"{self._playing} = !{self._playing}",
                size="small",
                variant="text",
                # trame leaves out attributes it does not know, and a screen reader needs this one.
                raw_attrs=[f':aria-label="{says}"'],
            )
            vuetify3.VSelect(
                v_model=(self._speed,),
                items=(repr([{"title": f"{s:g}×", "value": s} for s in _SPEEDS]),),
                density="compact",
                hide_details=True,
                variant="plain",
                style="max-width: 80px;",
            )
        # Playing stops when a viewer leaves, or it could go on with nobody there to pause it. Another viewer can start
        # it again.
        self.page.controller.on_client_exited.add(self._leave)

    def _play(self, playing: bool) -> None:
        """Start or stop running.

        Args:
            playing: Whether the button now says pause.
        """
        if self._running is not None:
            self._running.cancel()
            self._running = None
        if playing:
            self._running = asyncio.get_event_loop().create_task(self._run())

    def _leave(self, *_args: Any, **_kwargs: Any) -> None:
        """Stop, because a viewer left."""
        if self._running is not None:
            with self.page.state as state:
                state[self._playing] = False

    async def _run(self) -> None:
        """Move on one position at a time, from the start again after the end."""
        while True:
            await asyncio.sleep(1.0 / (self.fps * float(self.page.value(self._speed))))
            with self.page.state as state:
                state[self._key] = (int(self.page.value(self._key)) + 1) % self.count


class TimeControl(PlayableControl):
    """A slider over the frames of a time stack, which opens on the first.

    Args:
        page: The page it is on.
        frames: The states to step through.
        update: Draws one of them, as `update(scene, frame)`.
        fps: How many are drawn a second while playing.
    """

    name = "time"

    def __init__(
        self,
        page: ControlPage,
        frames: Sequence[Any],
        update: Callable[[Any, Any], Any],
        fps: float,
    ) -> None:
        """Join a page."""
        super().__init__(page, len(frames), fps)
        self.frames = frames
        self.update = update

    @property
    def caption(self) -> str:
        """Which frame of how many."""
        return f"Frame {{{{ {self._key} + 1 }}}} of {self.count}"

    def show(self, index: int) -> None:
        """Draw a frame, then let the other controls follow what it left in the scene.

        Args:
            index: The frame's position in `frames`.
        """
        self.update(self.scene, self.frames[int(index)])
        self.page.sync()


class TourControl(PlayableControl):
    """A slider along a flight of the camera.

    Args:
        page: The page it is on.
        flight: Where the camera goes.
    """

    name = "tour"

    def __init__(self, page: ControlPage, flight: CameraPath) -> None:
        """Join a page."""
        super().__init__(page, round(flight.duration * _TOUR_FPS) + 1, _TOUR_FPS)
        self.flight = flight

    @property
    def caption(self) -> str:
        """How far into the flight, in seconds."""
        return (
            f"Tour: {{{{ ({self._key} / {_TOUR_FPS:g}).toFixed(1) }}}} of "
            f"{self.flight.duration:.1f} s"
        )

    def show(self, index: int) -> None:
        """Put the camera where it is at one moment of the flight.

        Args:
            index: The moment, in steps of the flight.
        """
        self.scene.camera = self.flight.at(int(index) / _TOUR_FPS)
        self.scene.plotter.renderer.ResetCameraClippingRange()
        self.page.aim()
