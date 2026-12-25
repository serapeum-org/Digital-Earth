"""ServeMixin — a live trame view of the scene in a browser/notebook (TD-12).

:meth:`~digitalearth.three_d.core.base.Scene3DBase.export_html` writes a **frozen** vtk.js page whose own docstring
measures the cost — "~19 bytes per point … a 4700x4700 DEM gives ~430 MB". A served scene is the correct answer
to that: geometry (or rendered images) stream on demand, so there is no per-point page-size floor, and the
scene is usable from a notebook against a remote or headless machine. The whole trame stack ships with the
`3d` extra (`pyvista[jupyter]` pulls trame + trame-vtk/-server/-client/-vuetify), so this is wiring, not a
new dependency.

`serve()` hands the live view back through PyVista's own trame integration; the three render modes trade off
where rendering happens — `"client"` streams geometry and needs no server GPU, `"server"` renders remotely
and streams images, `"trame"` switches at runtime.

`dashboard()` opens the same view with controls for the scene beside it (#730): layer checkboxes, a vertical
exaggeration slider, a time slider and a tour of the camera. Each is a class of its own in
:mod:`digitalearth.three_d.app.controls`. The controls sit on the page around the figure, not in it, which is why
`layer_switcher` and `time_slider` stay declared absent in :mod:`digitalearth.three_d.capabilities`.
"""

from collections.abc import Callable, Iterable, Sequence
from typing import TYPE_CHECKING, Any

from digitalearth.base.animation import DEFAULT_FPS
from digitalearth.base.guards import above_zero, did_you_mean
from digitalearth.three_d.app.controls import (
    ControlPage,
    DashboardControl,
    ExaggerationControl,
    LayersControl,
    OpacityControl,
    TimeControl,
    TourControl,
)
from digitalearth.three_d.app.cut_controls import (
    ClipControl,
    SlicesControl,
    ThresholdControl,
    cuttable,
)

if TYPE_CHECKING:  # pragma: no cover - resolved by the type checker, never at runtime
    from digitalearth.three_d.core.base import Scene3DBase as _MixinBase
else:  # at runtime the mixin stays a plain class, so the composed MRO is unchanged
    _MixinBase = object

#: The controls that cut into a layer, by name.
_CUTTING: dict[str, type[DashboardControl]] = {
    control.name: control for control in (ThresholdControl, ClipControl, SlicesControl)
}
#: The controls :meth:`ServeMixin.dashboard` can put on the page.
_DASHBOARD_CONTROLS: tuple[str, ...] = (
    "layers",
    "exaggeration",
    "opacity",
    "threshold",
    "clip",
    "slices",
    "time",
    "tour",
)

#: The render modes a dashboard can run in. PyVista's `"html"` is left out: it is a frozen page with no server
#: behind it, so a control would have nothing to call.
_DASHBOARD_MODES: tuple[str, ...] = ("trame", "client", "server")


def _settle(viewer: Any, scene: Any) -> None:
    """Stop PyVista's menu buttons from acting on their opening values.

    Each button's opening value counts as a change, which a running server holds back until the state next
    changes: the first click on the page, on any button. Every button then acts at once. Parallel projection
    moves the camera and turns perspective on (#734), edges hides the edges the scene was drawn with, and the
    ruler and bounding box replace the scene's own with PyVista's. The opening values are marked as already seen
    instead, so a button acts only when someone clicks it.

    Args:
        viewer: PyVista's viewer for the page.
        scene: The scene on the page.
    """
    state = viewer.server.state
    _switch_own_box(viewer, scene)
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


def _switch_own_box(viewer: Any, scene: Any) -> None:
    """Let the menu's box button switch the box of the scene, not the one PyVista draws.

    PyVista's does not fit data whose heights are exaggerated, and has none of the look the scene's was given (#903).

    Args:
        viewer: PyVista's viewer for the page.
        scene: The scene on the page.
    """
    state, name = viewer.server.state, viewer.OUTLINE
    # Without this a first box would frame the whole scene again, and move the viewer.
    look: dict[str, Any] = {"reset_camera": False}
    state[name] = "bounding_box" in scene._decoration

    def _switch(**values: Any) -> None:
        for renderer in viewer.plotter.renderers:
            renderer.remove_bounding_box(render=False)
        # As it is now, since it can be changed from Python while the page is open.
        look.update(scene._decoration.get("bounding_box", {}))
        scene.bounding_box(bool(values[name]), **look)
        viewer.update()

    # PyVista listens too, and was here first, so its box is there to be taken away.
    state.change(name)(_switch)


class ServeMixin(_MixinBase):
    """Adds :meth:`serve` — a live trame view — to a :class:`Scene3D`.

    A capability mixin of :class:`~digitalearth.three_d.scene3d.Scene3D`, composed into that scene and never
    instantiated on its own; it reaches the wrapped `pyvista.Plotter` through `self`.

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
            mode: Where rendering happens — `"client"` (geometry streams to the browser, no server GPU
                needed), `"server"` (the server renders and streams images) or `"trame"` (switchable at
                runtime).
            **kwargs: Forwarded to :func:`pyvista.trame.jupyter.show_trame` (`name`, `server`,
                `collapse_menu` …).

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

        if mode == "client":
            scene: Any = self
            scene.name_what_no_page_shows()
        view = show_trame(self.plotter, mode=mode, **kwargs)
        # A frozen `mode="html"` page has no viewer, because nothing on it reports back.
        viewer = getattr(view, "viewer", None)
        if viewer is not None:
            _settle(viewer, self)
        return view

    def dashboard(
        self,
        *,
        controls: Sequence[str] = ("layers", "exaggeration"),
        frames: Iterable[Any] | None = None,
        update: Callable[[Any, Any], Any] | None = None,
        fps: float = DEFAULT_FPS,
        tour: Sequence[Any] | None = None,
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

                - `"layers"` — a checkbox per layer the scene holds when the page opens.
                - `"exaggeration"` — a slider for
                  :attr:`~digitalearth.three_d.core.base.Scene3DBase.vertical_exaggeration`, from a tenth of its
                  value when the page opens to ten times it. The viewer keeps their zoom, and the view rises with
                  the ground they are looking at, except where the browser renders (`"client"`): it owns the
                  camera there, so the ground moves in the view instead.
                - `"opacity"` — for the scene's last volume, a slider for how solid each of five values is, and a
                  choice of colours.
                - `"threshold"` — for the last volume, or the last terrain or mesh, a slider with two ends for the
                  values to show.
                - `"clip"` — a slider with two ends for each axis, for the part of that layer to show.
                - `"slices"` — a switch that shows that layer as three slices, and a slider to move each. These three
                  work together: a viewer can slice what a threshold leaves.
                - `"time"` — a slider over `frames`, with a button that plays them and a choice of speed.
                - `"tour"` — a slider along the flight through `tour`, played the same way.
            frames: The states the time slider steps through, usually the slices of a time stack. The first is
                drawn when the page opens.
            update: Draws one frame, as `update(scene, frame)` — the callback
                :meth:`~digitalearth.three_d.temporal.animation.AnimationMixin.record` takes.
            fps: How many frames a second the play button shows at normal speed.
            tour: The viewpoints to fly through, as
                :meth:`~digitalearth.three_d.temporal.animation.AnimationMixin.tour` takes them.
            mode: Where rendering happens — `"trame"` (switchable at runtime), `"client"` or `"server"`, as
                for :meth:`serve`.
            **kwargs: Forwarded to :func:`pyvista.trame.jupyter.show_trame` (`name`, `collapse_menu` …).

        Returns:
            The trame view handle PyVista returns, as :meth:`serve` does.

        Raises:
            ValueError: for no controls or an unknown one, an unknown `mode`, `"time"` without `frames` and
                `update` (or either of them without `"time"`), no frames, `"tour"` without `tour` (or the reverse), a
                rate that is not above 0, or `add_menu` / `add_menu_items`, because the panel is built in that menu.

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
        _check_playing(names, fps, tour)
        if steps and update is not None:
            update(self, steps[0])
        page = ControlPage(self)
        for name in names:
            page.controls.append(self._control(page, name, steps, update, fps, tour))
        return self.serve(mode=mode, add_menu_items=page.build, **kwargs)

    def _control(
        self,
        page: ControlPage,
        name: str,
        frames: Any,
        update: Any,
        fps: float,
        tour: Any,
    ) -> DashboardControl:
        """Return one of a dashboard's controls.

        Args:
            page: The page it goes on.
            name: What the caller called it.
            frames: The time slider's states.
            update: The callback that draws one.
            fps: How many are drawn a second while playing.
            tour: The viewpoints of the tour.
        """
        if name == "time":
            return TimeControl(page, frames, update, fps)
        if name == "opacity":
            kinds = {n: self.get_layer(n).kind for n in self.layer_ids}
            volumes = [n for n, kind in kinds.items() if kind == "volume"]
            if not volumes:
                raise ValueError(
                    "the 'opacity' control needs a volume, and the scene has none"
                )
            return OpacityControl(page, volumes[-1])
        if name == "tour":
            from digitalearth.three_d.view.navigation import camera_path

            return TourControl(page, camera_path(self, tour))
        if name in _CUTTING and cuttable(self) is None:
            raise ValueError(
                f"the {name!r} control needs a volume, or a terrain or mesh coloured by its values, and the scene "
                "has none"
            )
        plain: dict[str, type[DashboardControl]] = {
            "layers": LayersControl,
            "exaggeration": ExaggerationControl,
            **_CUTTING,
        }
        return plain[name](page)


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


def _check_playing(
    controls: tuple[str, ...], fps: float, tour: Sequence[Any] | None
) -> None:
    """Refuse a rate nothing can play at, or a tour with nowhere to go or no control.

    Args:
        controls: The controls asked for.
        fps: The frames a second.
        tour: The tour's viewpoints, or `None` when not passed.

    Raises:
        ValueError: naming what is wrong.
    """
    if not above_zero(fps):
        raise ValueError(f"dashboard() needs a frame rate above 0, got fps={fps!r}")
    if ("tour" in controls) != (tour is not None):
        raise ValueError(
            "the 'tour' control and tour= go together: the control flies through the viewpoints given there"
        )
