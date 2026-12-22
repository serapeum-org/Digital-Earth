"""ServeMixin — a live trame view of the scene in a browser/notebook (TD-12).

:meth:`~digitalearth.three_d.core.base.Scene3DBase.export_html` writes a **frozen** vtk.js page whose own docstring
measures the cost — "~19 bytes per point … a 4700x4700 DEM gives ~430 MB". A served scene is the correct answer
to that: geometry (or rendered images) stream on demand, so there is no per-point page-size floor, and the
scene is usable from a notebook against a remote or headless machine. The whole trame stack ships with the
``3d`` extra (``pyvista[jupyter]`` pulls trame + trame-vtk/-server/-client/-vuetify), so this is wiring, not a
new dependency.

``serve()`` hands the live view back through PyVista's own trame integration; the three render modes trade off
where rendering happens — ``"client"`` streams geometry and needs no server GPU, ``"server"`` renders remotely
and streams images, ``"trame"`` switches at runtime.

``dashboard()`` opens the same view with controls for the scene beside it (#730): layer checkboxes, a vertical
exaggeration slider and a time slider. The controls sit on the page around the figure, not in it, which is why
``layer_switcher`` and ``time_slider`` stay declared absent in :mod:`digitalearth.three_d.capabilities`.
"""

from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from digitalearth.base.guards import did_you_mean

if TYPE_CHECKING:  # pragma: no cover - resolved by the type checker, never at runtime
    from digitalearth.three_d.core.base import Scene3DBase as _MixinBase
else:  # at runtime the mixin stays a plain class, so the composed MRO is unchanged
    _MixinBase = object

#: The controls :meth:`ServeMixin.dashboard` can put on the page.
_DASHBOARD_CONTROLS: tuple[str, ...] = ("layers", "exaggeration", "time")

#: The render modes a dashboard can run in. PyVista's ``"html"`` is left out: it is a frozen page with no server
#: behind it, so a control would have nothing to call.
_DASHBOARD_MODES: tuple[str, ...] = ("trame", "client", "server")

#: Where the panel sits. ``fixed`` because PyVista's menu card, which hosts it, clips anything positioned inside it.
_PANEL_STYLE = (
    "position: fixed; top: 64px; left: 20px; z-index: 1; width: 280px; "
    "max-height: calc(100vh - 84px); overflow-y: auto;"
)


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


def _settle(viewer: Any) -> None:
    """Stop PyVista's menu buttons from acting on their opening values.

    Each button's opening value counts as a change, which a running server holds back until the state next
    changes: the first click on the page, on any button. Every button then acts at once. Parallel projection
    moves the camera and turns perspective on (#734), edges hides the edges the scene was drawn with, and the
    ruler and bounding box replace the scene's own with PyVista's. The opening values are marked as already seen
    instead, so a button acts only when someone clicks it.

    Args:
        viewer: PyVista's viewer for the page.
    """
    state = viewer.server.state
    # PyVista opens these two as "off" whatever the scene uses, so a first click would change nothing.
    state[viewer.PARALLEL] = bool(viewer.plotter.camera.parallel_projection)
    state[viewer.EDGES] = any(actor.prop.show_edges for actor in viewer.actors.values())
    state.clean(
        viewer.EDGES,
        viewer.GRID,
        viewer.OUTLINE,
        viewer.AXIS,
        viewer.PARALLEL,
        viewer.SERVER_RENDERING,
    )


@dataclass
class _DashboardPanel:
    """The controls beside a served scene, and what moving each one does.

    :meth:`build` is handed to PyVista as ``add_menu_items``, so it runs inside the page being laid out. Every
    control is one state variable, named with a prefix of its own: a notebook serves all its scenes from one
    server, and two dashboards sharing a name would move each other's controls.

    Args:
        scene: The scene the controls act on.
        controls: The controls to show, in order.
        frames: The states the time slider steps through; empty without one.
        update: Draws one of `frames`, as ``update(scene, frame)``; `None` without frames.
    """

    scene: Any
    controls: tuple[str, ...]
    frames: tuple[Any, ...]
    update: Any
    _prefix: str = field(default_factory=lambda: f"digitalearth_{uuid4().hex[:12]}")
    #: The layers the viewer unticked, which a redrawn frame must not bring back.
    _hidden: set[str] = field(default_factory=set)
    #: The scene's vertical exaggeration when the page opened, which the slider multiplies.
    _scale: float = 1.0
    #: Each control's last known value, by state variable, so an echo of it is not taken for a move.
    _values: dict[str, Any] = field(default_factory=dict)
    #: The state variable behind each layer's checkbox.
    _boxes: dict[str, str] = field(default_factory=dict)
    _viewer: Any = None

    @property
    def _exaggeration_key(self) -> str:
        """The state variable behind the exaggeration slider."""
        return f"{self._prefix}_exaggeration"

    def build(self) -> None:
        """Lay the controls out in the page being built."""
        from pyvista.trame.ui import get_viewer
        from trame.widgets import vuetify3

        plotter = self.scene.plotter
        self._viewer = get_viewer(
            plotter, suppress_rendering=plotter.suppress_rendering
        )
        builders = {
            "layers": self._layers,
            "exaggeration": self._exaggeration,
            "time": self._time,
        }
        with vuetify3.VCard(style=_PANEL_STYLE, classes="pa-3"):
            for name in self.controls:
                builders[name]()

    def _watch(self, key: str, value: Any, moved: Callable[[Any], Any]) -> None:
        """Call `moved` when a control changes, then refresh the live view.

        Args:
            key: The control's state variable.
            value: The value it opens with. trame reports a variable's first value as a change too, and the
                scene already shows that one.
            moved: Applies a new value to the scene.
        """
        self._set(key, value)

        def _changed(**values: Any) -> None:
            if values[key] == self._values[key]:
                return
            self._values[key] = values[key]
            moved(values[key])
            self._viewer.update()

        self._viewer.server.state.change(key)(_changed)

    def _set(self, key: str, value: Any) -> None:
        """Move a control to match the scene, without that counting as the viewer moving it.

        Args:
            key: The control's state variable.
            value: What the scene shows now.
        """
        self._values[key] = value
        self._viewer.server.state[key] = value

    def _layers(self) -> None:
        """Add one checkbox per layer the scene holds now."""
        from trame.widgets import vuetify3

        layers = self.scene.figure_spec.layers
        names = list(self.scene.layer_ids)
        # The labels are read from the state rather than written into the markup, because a layer id is any
        # text the caller chose and the page is a Vue template.
        labels = f"{self._prefix}_names"
        self._viewer.server.state[labels] = names
        for index, layer_id in enumerate(names):
            key = f"{self._prefix}_layer_{index}"
            self._boxes[layer_id] = key
            self._watch(
                key,
                layers.is_visible(layer_id),
                partial(self._show, layer_id),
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
            layer_id: The layer whose checkbox moved. One the scene no longer holds is only remembered, so it
                is still hidden if a later frame draws it again.
            visible: Whether the box is ticked.
        """
        if visible:
            self._hidden.discard(layer_id)
        else:
            self._hidden.add(layer_id)
        if layer_id in self.scene.layer_ids:
            self.scene.set_visible(layer_id, bool(visible))

    def _exaggeration(self) -> None:
        """Add the vertical exaggeration slider."""
        from trame.widgets import vuetify3

        key = self._exaggeration_key
        # The slider carries a factor of the scale the page opened with, not the scale. A scene drawing metres
        # over degrees is legible around 1e-5, and Vuetify rounds a slider to the decimals its step is written
        # with: a step of 8e-7 is written with none, so every position would round to 0.
        self._scale = self.scene.vertical_exaggeration
        self._watch(key, 1.0, self._exaggerate)
        self._slider(
            vuetify3,
            key,
            f"Vertical exaggeration: {{{{ Number({key} * {self._scale}).toPrecision(2) }}}}",
            0.1,
            10.0,
            0.1,
        )

    def _exaggerate(self, factor: float) -> None:
        """Set the scene's vertical exaggeration, keeping the viewer's zoom and direction.

        Setting it re-fits the camera to the whole scene, which a viewer dragging a slider would pay for on
        every step. The camera is put back instead, moved up or down with the point it looks at: the scale
        stretches heights from zero, so high ground would otherwise leave the picture.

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

    def _time(self) -> None:
        """Add the slider that steps through `frames`, which opens on the first."""
        from trame.widgets import vuetify3

        key = f"{self._prefix}_time"
        self._watch(key, 0, self._step)
        self._slider(
            vuetify3,
            key,
            f"Frame {{{{ {key} + 1 }}}} of {len(self.frames)}",
            0,
            len(self.frames) - 1,
            1,
        )

    def _step(self, index: int) -> None:
        """Draw the frame the viewer moved to, then move the other controls to what it left in the scene.

        Args:
            index: The frame's position in `frames`.
        """
        self.draw(index)
        layers = self.scene.figure_spec.layers
        for layer_id, key in self._boxes.items():
            if layer_id in self.scene.layer_ids:
                self._set(key, layers.is_visible(layer_id))
        if "exaggeration" in self.controls:
            factor = self.scene.vertical_exaggeration / self._scale
            self._set(self._exaggeration_key, factor)

    def draw(self, index: int) -> None:
        """Draw one frame, keeping the layers the viewer hid hidden.

        Args:
            index: The frame's position in `frames`.
        """
        self.update(self.scene, self.frames[int(index)])
        for layer_id in self._hidden.intersection(self.scene.layer_ids):
            self.scene.set_visible(layer_id, False)

    @staticmethod
    def _slider(
        vuetify3: Any, key: str, caption: str, low: float, high: float, step: float
    ) -> None:
        """Add a captioned slider.

        Args:
            vuetify3: trame's widget module.
            key: The state variable it moves.
            caption: The text above it, which may read `key`.
            low: The smallest value.
            high: The largest.
            step: The distance between stops.
        """
        from trame.widgets import html

        html.Div(caption, classes="text-body-2 mt-2")
        vuetify3.VSlider(
            v_model=(key,),
            min=(low,),
            max=(high,),
            step=(step,),
            density="compact",
            hide_details=True,
        )


class ServeMixin(_MixinBase):
    """Adds :meth:`serve` — a live trame view — to a :class:`Scene3D`.

    A capability mixin of :class:`~digitalearth.three_d.scene3d.Scene3D`, composed into that scene and never
    instantiated on its own; it reaches the wrapped ``pyvista.Plotter`` through ``self``.

    See Also:
        digitalearth.three_d.scene3d.Scene3D: the composition that supplies the plotter this serves.
        digitalearth.three_d.core.base.Scene3DBase.export_html: the frozen-page alternative this streams instead of.
    """

    def serve(self, *, mode: str = "client", **kwargs: Any) -> Any:
        """Open the scene as a live, interactive trame view and return its handle.

        Unlike :meth:`~digitalearth.three_d.core.base.Scene3DBase.export_html`, which bakes the whole scene into one
        self-contained page, a served view streams on demand — so a huge cloud or DEM that makes a frozen page
        hundreds of megabytes serves without that floor.

        The page opens on the scene as it was built, camera and projection included, and each of PyVista's menu
        buttons changes only what it names.

        Args:
            mode: Where rendering happens — ``"client"`` (geometry streams to the browser, no server GPU
                needed), ``"server"`` (the server renders and streams images) or ``"trame"`` (switchable at
                runtime).
            **kwargs: Forwarded to :func:`pyvista.trame.jupyter.show_trame` (``name``, ``server``,
                ``collapse_menu`` …).

        Returns:
            The trame view handle PyVista returns — a widget to display in a notebook, or a handle whose
            server a standalone script runs.

        Examples:
            - Build a scene and hand back a live view (shown here through a stand-in for the trame launcher,
              so the doctest does not open a browser):
                ```python
                >>> import numpy as np
                >>> import pyvista.trame.jupyter as trame_jupyter
                >>> from digitalearth.base.sources import get_source
                >>> from digitalearth.three_d import Scene3D
                >>> original = trame_jupyter.show_trame
                >>> trame_jupyter.show_trame = lambda plotter, **kw: ("view", kw.get("mode"))
                >>> scene = Scene3D(off_screen=True)
                >>> _ = scene.terrain(get_source(np.add.outer(np.arange(4.0), np.arange(5.0))))
                >>> scene.serve(mode="client")
                ('view', 'client')
                >>> trame_jupyter.show_trame = original
                >>> scene.close()

                ```
        """
        # A process must use one VTK build for trame and PyVista; the base's guard raises a clear RuntimeError
        # naming the fix rather than failing deep inside trame on a wrapped-type mismatch (see base.py).
        from digitalearth.three_d.core.base import _require_one_vtk_build

        _require_one_vtk_build()
        # Imported at call time, not module load: the trame launcher is only needed when a scene is actually
        # served, and importing it eagerly would load the trame stack for every scene that only renders a frame.
        from pyvista.trame.jupyter import show_trame

        view = show_trame(self.plotter, mode=mode, **kwargs)
        # A frozen `mode="html"` page has no viewer, because nothing on it reports back.
        viewer = getattr(view, "viewer", None)
        if viewer is not None:
            _settle(viewer)
        return view

    def dashboard(
        self,
        *,
        controls: Sequence[str] = ("layers", "exaggeration"),
        frames: Iterable[Any] | None = None,
        update: Callable[[Any, Any], Any] | None = None,
        mode: str = "trame",
        **kwargs: Any,
    ) -> Any:
        """Open the scene as a live view with controls for its layers, exaggeration and time (#730).

        :meth:`serve` opens the view alone; this puts a panel beside it, so whoever looks at the page can change
        the scene without writing Python. The controls act on this scene, so what a viewer switches off is
        off in the scene too. The panel hides and shows with PyVista's own menu.

        The controls follow the scene as well: when a frame hides a layer or changes the exaggeration, the
        checkbox or slider moves with it. A layer the viewer hid stays hidden whatever a later frame draws.

        Args:
            controls: What to put on the panel, in order:

                - ``"layers"`` — a checkbox per layer the scene holds when the page opens.
                - ``"exaggeration"`` — a slider for
                  :attr:`~digitalearth.three_d.core.base.Scene3DBase.vertical_exaggeration`, from a tenth of its
                  value when the page opens to ten times it. The viewer keeps their zoom, and the view rises with
                  the ground they are looking at, except where the browser renders (``"client"``): it owns the
                  camera there, so the ground moves in the view instead.
                - ``"time"`` — a slider over `frames`.
            frames: The states the time slider steps through, usually the slices of a time stack. The first is
                drawn when the page opens.
            update: Draws one frame, as ``update(scene, frame)`` — the callback
                :meth:`~digitalearth.three_d.temporal.animation.AnimationMixin.record` takes.
            mode: Where rendering happens — ``"trame"`` (switchable at runtime), ``"client"`` or ``"server"``, as
                for :meth:`serve`.
            **kwargs: Forwarded to :func:`pyvista.trame.jupyter.show_trame` (``name``, ``collapse_menu`` …).

        Returns:
            The trame view handle PyVista returns, as :meth:`serve` does.

        Raises:
            ValueError: for no controls or an unknown one, an unknown `mode`, ``"time"`` without `frames` and
                `update` (or either of them without ``"time"``), no frames, or ``add_menu`` /
                ``add_menu_items``, because the panel is built in that menu.

        Examples:
            - A misspelled control is refused before anything is served:
                ```python
                >>> from digitalearth.three_d import Scene3D
                >>> scene = Scene3D(off_screen=True)
                >>> try:
                ...     scene.dashboard(controls=["layer"])
                ... except ValueError as error:
                ...     print(str(error).split(";")[0])
                unknown dashboard control 'layer' (did you mean 'layers'?)
                >>> scene.close()

                ```
            - Step a time stack beside the layer list (shown through a stand-in for the trame launcher, so
              the doctest does not start a server); the first frame is drawn on opening:
                ```python
                >>> import numpy as np
                >>> import pyvista.trame.jupyter as trame_jupyter
                >>> from digitalearth.base.sources import get_source
                >>> from digitalearth.three_d import Scene3D
                >>> def draw(scene, scale):
                ...     if "relief" in scene.layer_ids:
                ...         scene.remove_layer("relief")
                ...     scene.terrain(get_source(np.ones((4, 5)) * scale), name="relief")
                >>> original = trame_jupyter.show_trame
                >>> trame_jupyter.show_trame = lambda plotter, **kw: ("view", kw.get("mode"))
                >>> scene = Scene3D(off_screen=True)
                >>> scene.dashboard(controls=["layers", "time"], frames=[1.0, 2.0], update=draw)
                ('view', 'trame')
                >>> scene.layer_ids
                ['relief']
                >>> trame_jupyter.show_trame = original
                >>> scene.close()

                ```

        See Also:
            serve: The same live view without the panel.
            digitalearth.three_d.temporal.animation.AnimationMixin.record: Writes the same frames to a file.
        """
        names = tuple(dict.fromkeys(controls))
        steps = tuple(frames) if frames is not None else None
        _check_dashboard(names, steps, update, mode, kwargs)
        panel = _DashboardPanel(self, names, steps or (), update)
        if steps:
            panel.draw(0)
        return self.serve(mode=mode, add_menu_items=panel.build, **kwargs)


def _check_dashboard(
    controls: tuple[str, ...],
    frames: tuple[Any, ...] | None,
    update: Callable[[Any, Any], Any] | None,
    mode: str,
    keywords: dict[str, Any],
) -> None:
    """Refuse the :meth:`ServeMixin.dashboard` arguments that would open a page with a dead or missing control.

    Args:
        controls: The controls asked for.
        frames: The time slider's states, or `None` when not passed.
        update: The callback that draws one, or `None`.
        mode: The render mode.
        keywords: What would be forwarded to `show_trame`.

    Raises:
        ValueError: naming the argument at fault.
    """
    if not controls:
        raise ValueError(
            f"dashboard() needs at least one control; choose from {list(_DASHBOARD_CONTROLS)}, or use serve() "
            "for the view alone"
        )
    for name in controls:
        if name not in _DASHBOARD_CONTROLS:
            raise ValueError(
                did_you_mean("dashboard control", name, _DASHBOARD_CONTROLS)
            )
    if mode not in _DASHBOARD_MODES:
        raise ValueError(did_you_mean("dashboard mode", mode, _DASHBOARD_MODES))
    for name in ("add_menu", "add_menu_items"):
        if name in keywords:
            raise ValueError(
                f"dashboard() builds its controls in PyVista's menu, so it takes no {name}=; use serve() to "
                "set the menu yourself"
            )
    _check_time(controls, frames, update)


def _check_time(
    controls: tuple[str, ...],
    frames: tuple[Any, ...] | None,
    update: Callable[[Any, Any], Any] | None,
) -> None:
    """Refuse a time slider with nothing to step, or frames with no slider to step them.

    Args:
        controls: The controls asked for.
        frames: The states to step through, or `None` when not passed.
        update: The callback that draws one, or `None`.

    Raises:
        ValueError: naming what is missing.
    """
    if "time" not in controls:
        if frames is not None or update is not None:
            raise ValueError(
                "frames= and update= drive the 'time' control, which is not in controls="
            )
        return
    if frames is None or update is None:
        raise ValueError("the 'time' control needs both frames= and update=")
    if not frames:
        raise ValueError("the 'time' control needs at least one frame in frames=")
