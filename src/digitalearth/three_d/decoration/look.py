"""LookMixin — lamps placed in the scene, and a second scene shown in a corner of the window.

Both are held in the scene's decoration, like the sun and the title, and put on every plotter the scene is given.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Self

import numpy as np

from digitalearth.base.guards import above_zero, did_you_mean
from digitalearth.three_d.core.actors import frozen, solid_parts
from digitalearth.three_d.core.placement import vertical_unit_scale
from digitalearth.three_d.core.spread import settle_spread
from digitalearth.three_d.view.views import camera_of

if TYPE_CHECKING:  # pragma: no cover - resolved by the type checker, never at runtime
    from digitalearth.three_d.core.base import Scene3DBase as _MixinBase
else:  # at runtime the mixin stays a plain class, so the composed MRO is unchanged
    _MixinBase = object

__all__ = [
    "LookMixin",
    "cell_of",
    "keep_effects_in_cell",
    "place_lights",
    "settle_shadows",
    "show_inset",
]

#: Where an inset can sit, as the shares of the free width and height to its left and below it.
_CORNERS = {
    "bottom-left": (0.0, 0.0),
    "bottom-right": (1.0, 0.0),
    "top-left": (0.0, 1.0),
    "top-right": (1.0, 1.0),
}
#: The gap between an inset and the edge of the window, or of its cell of one, as a share of it.
_MARGIN = 0.02
#: Where VTK declares the place of a pixel in its shaders, and one to fall back on. Where VTK declares it too, inside
#: `main`, its own is the one that is used.
_PLACE = "//VTK::PositionVC::Dec"
_ANY_PLACE = f"{_PLACE}\nvec4 vertexVC = vec4(0.0, 0.0, 0.0, 1.0);\n"
#: The passes that draw their result at the lower left of the window, whatever cell it is of.
_FROM_THE_CORNER = {"vtkSSAOPass", "vtkDepthOfFieldPass", "vtkEDLShading"}
#: What OpenGL calls blending.
_GL_BLEND = 0x0BE2
#: How solid an axes box is while its renderer has shadows. Nothing that is see-through has a part in them, and a
#: picture does not change in a single pixel for it.
_NEARLY_SOLID = 0.999


class LookMixin(_MixinBase):
    """Adds :meth:`light`, :meth:`spread_layers` and :meth:`inset` to a
    :class:`~digitalearth.three_d.scene3d.Scene3D`."""

    def light(
        self,
        position: Any = None,
        target: Any = None,
        *,
        cone: float | None = None,
        color: Any = "white",
        intensity: float = 1.0,
    ) -> Self:
        """Put a lamp somewhere in the scene, beside the lights it already has.

        Args:
            position: Where the lamp is, as `(x, y, height in metres)` in the scene's CRS; on a globe, any point around
                its centre, in radii. `None` takes away every lamp added this way.
            target: What it points at, given the same way. Needed for a cone.
            cone: How wide a spotlight opens, in degrees from its middle to its edge, below 90. `None` shines in every
                direction.
            color: The light's colour.
            intensity: How bright it is.

        Returns:
            This scene.

        Raises:
            ValueError: for a place that is not three numbers, a cone out of range or without a target, or an intensity
                that is not above 0.

        Examples:
            - A lamp over a valley and a spotlight on a dam:
                ```python
                >>> from digitalearth.three_d import Scene3D
                >>> scene = Scene3D(off_screen=True)
                >>> _ = scene.light((500, 500, 900), color="orange")
                >>> _ = scene.light((0, 0, 500), target=(200, 100, 0), cone=15)
                >>> len(scene.plotter.renderer.lights) >= 2
                True
                >>> scene.close()

                ```

        See Also:
            digitalearth.three_d.decoration.decoration.DecorationMixin.sun: Light from far away, in one direction.
        """
        if position is None:
            self._decoration.pop("lights", None)
        else:
            if cone is not None and (target is None or not 0 < cone < 90):
                raise ValueError(
                    f"a spotlight needs a target and a cone between 0 and 90 degrees, got target={target!r}, "
                    f"cone={cone!r}"
                )
            if not above_zero(intensity):
                raise ValueError(f"a light's intensity is above 0, got {intensity!r}")
            lamp = {
                "position": _place3(position, "position"),
                "target": None if target is None else _place3(target, "target"),
                "cone": None if cone is None else float(cone),
                "color": color,
                "intensity": float(intensity),
            }
            self._decoration["lights"] = [*self._decoration.get("lights", ()), lamp]
        if self._plotter is not None:
            place_lights(self)
            self._plotter.render()
        return self

    def spread_layers(
        self, gap: float | None, *, layers: Sequence[str] | None = None
    ) -> Self:
        """Draw the layers apart from each other, one above the next, to see what lies between them.

        This is the exploded view of a drawing: the lowest layer stays, and each one above it is lifted by one more gap.
        What is draped on a layer goes with it. Only the picture changes. The data, what is measured on it, and the
        heights shown by hovering stay as they are.

        Args:
            gap: How far to draw them apart, in metres. `None` or 0 puts them back.
            layers: The layers to spread, from the bottom up. The others stay. `None` takes all of them, by their
                height, and makes room for the ones added later.

        Returns:
            This scene.

        Raises:
            ValueError: for a `gap` below 0, or on a globe, where `offset=` raises a layer.
            KeyError: when no layer has one of the names.

        Examples:
            - Two beds 10 m apart, drawn 500 m apart:
                ```python
                >>> import numpy as np
                >>> from digitalearth.three_d import Scene3D
                >>> scene = Scene3D(off_screen=True)
                >>> _ = scene.terrain(np.full((4, 4), 0.0), name="clay")
                >>> _ = scene.terrain(np.full((4, 4), 10.0), name="sand")
                >>> _ = scene.spread_layers(490)
                >>> scene.actor_of("sand").GetBounds()[4]
                500.0
                >>> scene.close()

                ```
        """
        if gap is not None and (np.isnan(gap) or gap < 0):
            raise ValueError(f"spread_layers(gap=) is at least 0, got {gap!r}")
        for name in layers or ():
            self.get_layer(name)
        if gap and self.renderer.on_globe:
            raise ValueError(
                "spread_layers() needs a flat map, and this scene is a globe; raise its layers with offset="
            )
        if gap:
            self._decoration["spread"] = {
                "gap": float(gap),
                "layers": None if layers is None else list(layers),
            }
        else:
            self._decoration.pop("spread", None)
        settle_spread(self, self.renderer)
        self.plotter.renderer.ResetCameraClippingRange()
        return self

    def inset(
        self,
        scene: Any = None,
        *,
        loc: str = "bottom-left",
        size: float | tuple[float, float] = 0.25,
        follow: bool = False,
        border: Any = "black",
    ) -> Self:
        """Show another scene in a corner of this one's window, such as a globe that says where a valley is.

        Args:
            scene: The other :class:`~digitalearth.three_d.scene3d.Scene3D`. Its layers are copied as they are now, so
                it can be closed afterwards; its labels and colour bars are left out. `None` takes the inset away.
            loc: `"bottom-left"`, `"bottom-right"`, `"top-left"` or `"top-right"`.
            size: How much of the window it takes, or of its cell in a :func:`~digitalearth.three_d.grid`: one share for
                both ways, or `(width, height)`.
            follow: Whether the inset turns with this scene's camera. It keeps its own distance.
            border: Colour of the line around it, or `None` for none.

        Returns:
            This scene.

        Raises:
            ValueError: for another corner, a size outside 0 to 1, or this very scene.

        Examples:
            - A small cube in the corner:
                ```python
                >>> import pyvista as pv
                >>> from digitalearth.three_d import Scene3D
                >>> small, scene = Scene3D(off_screen=True), Scene3D(off_screen=True)
                >>> _ = small.add_mesh(pv.Cube())
                >>> scene.inset(small, loc="top-right", size=0.3) is scene
                True
                >>> scene.close(); small.close()

                ```
        """
        if scene is None:
            self._decoration.pop("inset", None)
        else:
            if loc not in _CORNERS:
                raise ValueError(did_you_mean("inset corner", loc, tuple(_CORNERS)))
            if scene is self:
                raise ValueError("inset() needs another scene, and was given this one")
            share = size if isinstance(size, tuple) else (size, size)
            if len(share) != 2 or not all(0 < part < 1 for part in share):
                raise ValueError(f"an inset's size is between 0 and 1, got {size!r}")
            self._decoration["inset"] = {
                "view": _View.of(scene),
                "loc": loc,
                "size": share,
                "follow": bool(follow),
                "border": border,
            }
        if self._plotter is not None:
            show_inset(self)
            self._plotter.render()
        return self


@dataclass(frozen=True)
class _View:
    """Another scene as it was when it was put in a corner, which neither changing nor closing it alters.

    Attributes:
        parts: Copies of its surfaces and volumes.
        lights: Copies of its lights.
        background: Its background colour.
        camera: A copy of its camera.
    """

    parts: tuple[Any, ...]
    lights: tuple[Any, ...]
    background: tuple[float, float, float]
    camera: Any

    @classmethod
    def of(cls, scene: Any) -> "_View":
        """Copy what a scene shows now.

        Args:
            scene: The scene.
        """
        renderer = scene.plotter.renderer
        lights = []
        for lamp in renderer.lights:
            lights.append(lamp.NewInstance())
            lights[-1].DeepCopy(lamp)
        camera = camera_of(scene.plotter)
        kept = camera.NewInstance()
        kept.DeepCopy(camera)
        parts = tuple(frozen(part, matrix) for part, matrix in solid_parts(renderer))
        return cls(parts, tuple(lights), tuple(renderer.GetBackground()), kept)


def _place3(place: Any, name: str) -> list[float]:
    """Return a place as three plain numbers.

    Args:
        place: What the caller gave.
        name: What it is, for the refusal.

    Raises:
        ValueError: when it is not three finite numbers.
    """
    held = np.asarray(place, dtype="float64")
    if held.shape != (3,) or not np.isfinite(held).all():
        raise ValueError(f"a light's {name} is three numbers, got {place!r}")
    return [float(v) for v in held]


def cell_of(plotter: Any) -> Any:
    """Return where what belongs to one scene is kept: the renderer of the active cell of its plotter.

    The scenes of a :func:`~digitalearth.three_d.grid` share a plotter, and each has a renderer of its own.

    Args:
        plotter: The plotter. A stand-in without a renderer is returned itself.

    Returns:
        The renderer, or the stand-in.

    Examples:
        - The second of two cells, after it was made the active one:
            ```python
            >>> import pyvista as pv
            >>> from digitalearth.three_d.decoration.look import cell_of
            >>> plotter = pv.Plotter(shape=(1, 2), off_screen=True)
            >>> plotter.subplot(0, 1)
            >>> cell_of(plotter).GetViewport()
            (0.5, 0.0, 1.0, 1.0)
            >>> plotter.close()

            ```
    """
    return getattr(plotter, "renderer", plotter)


def settle_shadows(renderer: Any, on: bool) -> None:
    """Draw what is not solid, and what no light falls on, as it should be while a renderer has shadows.

    PyVista draws the whole scene, and then what is solid once more with shadows on it, over anything see-through, any
    volume and any chart in front of it. Here the shadows are part of drawing what is solid, and all else comes after
    it as usual.

    Args:
        renderer: The renderer, whose shadow pass was turned on or off just before.
        on: Whether it has shadows.

    Examples:
        - A red ball that no light falls on, in the middle of the picture:
            ```python
            >>> import pyvista as pv
            >>> from digitalearth.three_d.decoration.look import settle_shadows
            >>> plotter = pv.Plotter(off_screen=True, window_size=(120, 90))
            >>> _ = plotter.add_mesh(pv.Sphere(), color="red", lighting=False)
            >>> plotter.enable_shadows()
            >>> settle_shadows(plotter.renderer, True)
            >>> plotter.screenshot()[45, 60].tolist()
            [255, 0, 0]
            >>> plotter.close()

            ```
    """
    order = getattr(renderer, "_de_shadow_order", None)
    if on and order is None:
        order = renderer._de_shadow_order = _shadows_in_order(renderer)
    if order is not None:
        whole, steps, usual, shaded = order
        steps.SetOpaquePass(shaded if on else usual)
        if on and renderer.GetPass() is None:
            renderer.SetPass(whole)
        if not on:
            # Nothing else would, once it is not among the passes that are used.
            shaded.ReleaseGraphicsResources(renderer.GetRenderWindow())
            if renderer.GetPass() is whole:
                # PyVista leaves it there, and a renderer draws a little differently with it than without any.
                renderer.SetPass(None)
    _with_each_frame(renderer, "_de_unlit_watch", _see_to_the_rest if on else None)
    if not on:
        _leave_box_out(renderer, False)


def _shadows_in_order(renderer: Any) -> tuple[Any, Any, Any, Any] | None:
    """Take the shadow passes out of the list PyVista put them in, to be used for what is solid instead.

    Args:
        renderer: The renderer.

    Returns:
        The pass that draws the whole scene, the one in it that does so step by step, what that draws the solid step
        with, and the same with shadows. `None` when the passes are not as expected, and then they are left as they are.
    """
    from vtkmodules.vtkRenderingOpenGL2 import vtkRenderPassCollection, vtkSequencePass

    order = _passes_of(renderer.GetPass())
    # The one that draws the scene has a list of them in it. Another of its kind may be put round an effect.
    if len(order) < 2 or not hasattr(order[-1], "GetPasses"):
        return None
    last, listed = order[-2], order[-1].GetPasses
    passes = [listed().GetItemAsObject(i) for i in range(listed().GetNumberOfItems())]
    steps = [each for each in passes if each.IsA("vtkRenderStepsPass")]
    shadows = [
        each
        for each in passes
        if each.IsA("vtkShadowMapBakerPass") or each.IsA("vtkShadowMapPass")
    ]
    if len(steps) != 1 or len(shadows) != 2:
        return None
    held = vtkRenderPassCollection()
    for each in shadows:
        listed().RemoveItem(each)
        held.AddItem(each)
    shaded = vtkSequencePass()
    shaded.SetPasses(held)
    return last, steps[0], steps[0].GetOpaquePass(), shaded


def _see_to_the_rest(renderer: Any, _event: str) -> None:
    """See to what VTK's shadow passes would not draw, before each frame of a renderer that has shadows.

    Args:
        renderer: The renderer that is about to draw.
    """
    _declare_place(renderer)
    _leave_box_out(renderer, True)


def _declare_place(renderer: Any) -> None:
    """Declare `vertexVC` in the shader of every actor that has not got it yet.

    VTK's shadow pass asks every shader for it, the place of the pixel, but VTK declares it only in the shader of what
    is lit. That of a line, a point or an unlit surface does not compile then, and it is not drawn (#963).

    Args:
        renderer: The renderer that is about to draw.
    """
    from vtkmodules.vtkCommonCore import reference

    for actor in renderer.GetActors():
        shader = actor.GetShaderProperty()
        old, first, new, every = (
            reference(""),
            reference(0),
            reference(""),
            reference(0),
        )
        for i in range(shader.GetNumberOfShaderReplacements()):
            shader.GetNthShaderReplacement(i, old, first, new, every)
            if str(new) == _ANY_PLACE:
                break
        else:
            shader.AddFragmentShaderReplacement(_PLACE, True, _ANY_PLACE, False)


def _leave_box_out(renderer: Any, out: bool) -> None:
    """Have the axes box of a renderer drawn after everything solid, or with it again.

    Its lines are actors inside the box, out of reach of :func:`_declare_place`, so most of them were not drawn while
    the renderer had shadows, and its labels threw shadows on the scene (#973). What is see-through has no part in
    VTK's shadow passes, so the box is made so, by an amount that nobody sees.

    What is see-through hides nothing either, and is drawn in the order it was added. So the box is told to hide what
    is behind it, and put before everything else, to be seen through what is in front of it.

    Args:
        renderer: The renderer. One without an axes box is left alone.
        out: Whether it has shadows. Only what is solid is changed, and only what was changed here is put back.
    """
    from vtkmodules.vtkCommonCore import vtkInformation
    from vtkmodules.vtkRenderingOpenGL2 import vtkOpenGLActor

    box = getattr(renderer, "cube_axes_actor", None)
    if box is None:
        return
    hides = vtkOpenGLActor.GLDepthMaskOverride()
    if box.GetPropertyKeys() is None:
        box.SetPropertyKeys(vtkInformation())
    if out:
        box.GetPropertyKeys().Set(hides, 1)
        drawn = renderer.GetViewProps()
        # Not one that is being taken away: PyVista draws once more while it does that.
        if drawn.IsItemPresent(box) and drawn.GetItemAsObject(0) is not box:
            drawn.RemoveItem(box)
            drawn.InsertItem(-1, box)
    else:
        box.GetPropertyKeys().Remove(hides)
    held, wanted = (1.0, _NEARLY_SOLID) if out else (_NEARLY_SOLID, 1.0)
    for i, axis in enumerate("XYZ"):
        for look in (
            getattr(box, f"Get{axis}AxesLinesProperty")(),
            getattr(box, f"Get{axis}AxesGridlinesProperty")(),
            box.GetTitleTextProperty(i),
            box.GetLabelTextProperty(i),
        ):
            if look.GetOpacity() == held:
                look.SetOpacity(wanted)


@dataclass
class _Place:
    """The passes that put the picture of a renderer in its cell.

    Attributes:
        whole: The outer one, which is the renderer's pass. It copies the picture as it is.
        scissor: The one in it, which says which part of that picture is drawn in.
        held: The passes they were put round last, from the outside in.
    """

    whole: Any
    scissor: Any
    held: Sequence[Any] = ()


def keep_effects_in_cell(renderer: Any) -> None:
    """Have the picture of a renderer put in its own cell of the window, whatever effects it has now or gets later.

    VTK draws the result of ambient occlusion, depth of field and eye-dome lighting at the lower left of the window,
    whatever cell it is of, and takes the depths from the wrong height when there are cells above. A cell stayed empty
    then, or was blurred in the wrong places (#964).

    Args:
        renderer: The renderer, whose effects were turned on or off just before.

    Examples:
        - A red ball in the first of two cells, with depth of field:
            ```python
            >>> import pyvista as pv
            >>> from digitalearth.three_d.decoration.look import keep_effects_in_cell
            >>> plotter = pv.Plotter(shape=(1, 2), off_screen=True, window_size=(200, 100))
            >>> _ = plotter.add_mesh(pv.Sphere(), color="red", lighting=False)
            >>> plotter.enable_depth_of_field()
            >>> keep_effects_in_cell(plotter.renderer)
            >>> plotter.screenshot()[50, 50].tolist()
            [255, 0, 0]
            >>> plotter.close()

            ```
    """
    _with_each_frame(renderer, "_de_cell_watch", _put_in_cell)
    _with_each_frame(renderer, "_de_blend_watch", _blend_again, "EndEvent")
    placed = getattr(renderer, "_de_cell_pass", None)
    if placed is None:
        _put_in_cell(renderer)
        return
    lost = [each for each in placed.held if each.GetClassName() in _FROM_THE_CORNER]
    _put_in_cell(renderer)
    used = _passes_of(renderer.GetPass())
    if placed.whole not in used:
        renderer._de_cell_pass = None
        lost += [placed.whole, placed.scissor]
    for each in lost:
        if each not in used:
            # Nothing else releases it. What it was given to draw is still used, and would be released with it.
            each.SetDelegatePass(None)
            each.ReleaseGraphicsResources(renderer.GetRenderWindow())


def _passes_of(outer: Any) -> list[Any]:
    """Return a render pass and the ones inside it, from the outside in.

    Args:
        outer: The pass, or `None`.
    """
    found = []
    while outer is not None:
        found.append(outer)
        outer = outer.GetDelegatePass() if hasattr(outer, "GetDelegatePass") else None
    return found


def _put_in_cell(renderer: Any, _event: str = "") -> None:
    """Let the picture of a renderer go through passes that know its cell and change nothing else, if it needs them.

    Depth of field needs them in a window of its own as well. It leaves it to others to say which part of the window can
    be drawn in, and in the first frame of a window nobody has, so that frame was black (#902). It also blurs a little
    differently with some drivers when it draws in the window itself, and a cell is to look like a window of its own.

    Args:
        renderer: The renderer that is about to draw.
    """
    from vtkmodules.vtkRenderingOpenGL2 import vtkCameraPass, vtkFramebufferPass

    last = renderer.GetPass()
    placed = getattr(renderer, "_de_cell_pass", None)
    if last is None or placed is not None and last is placed.whole:
        return
    held = _passes_of(last)
    names = {each.GetClassName() for each in held}
    shares = tuple(renderer.GetViewport()) != (0.0, 0.0, 1.0, 1.0)
    if not names & (_FROM_THE_CORNER if shares else {"vtkDepthOfFieldPass"}):
        return
    if placed is None:
        placed = renderer._de_cell_pass = _Place(vtkFramebufferPass(), vtkCameraPass())
        placed.whole.SetDelegatePass(placed.scissor)
    placed.held = held
    placed.scissor.SetDelegatePass(last)
    renderer.SetPass(placed.whole)


def _blend_again(renderer: Any, _event: str) -> None:
    """Turn blending on again, as a window does before each frame, for the cells, charts and insets still to be drawn.

    Depth of field and eye-dome lighting leave it off, and what is see-through in the cells after them was drawn wrong.

    Args:
        renderer: The renderer that has just drawn.
    """
    placed = getattr(renderer, "_de_cell_pass", None)
    if placed is not None and renderer.GetPass() is placed.whole:
        renderer.GetRenderWindow().GetState().vtkglEnable(_GL_BLEND)


def _with_each_frame(
    renderer: Any, name: str, do: Any, event: str = "StartEvent"
) -> None:
    """Have something done with each frame of a renderer, once, or no longer.

    Args:
        renderer: The renderer.
        name: What it is filed under.
        do: What to do, called with the renderer and the event, or `None` to stop.
        event: When: `"StartEvent"` is before the frame is drawn, and `"EndEvent"` after it.
    """
    watch = getattr(renderer, name, None)
    if do is not None and watch is None:
        setattr(renderer, name, renderer.AddObserver(event, do))
    elif do is None and watch is not None:
        renderer.RemoveObserver(watch)
        setattr(renderer, name, None)


def place_lights(scene: Any, globe: bool | None = None) -> None:
    """Put the scene's lamps in its cell of the plotter, in place of the ones put there before.

    Args:
        scene: The scene. Its lamps are given in metres and drawn at its vertical exaggeration.
        globe: Whether the scene is a globe, when it is about to become one or to stop being one.
    """
    import pyvista as pv

    plotter = scene.plotter
    if not hasattr(plotter, "add_light"):
        return
    cell = cell_of(plotter)
    for lamp in getattr(cell, "_de_lamps", ()):
        cell.RemoveLight(lamp)
    height = _lamp_height(scene, globe)
    stretch = np.array([1.0, 1.0, height])
    lamps = []
    for held in scene._decoration.get("lights", ()):
        lamp = pv.Light(
            position=tuple(np.array(held["position"]) * stretch),
            focal_point=tuple(np.array(held["target"] or (0, 0, 0)) * stretch),
            color=held["color"],
            intensity=held["intensity"],
            positional=True,
            # From 90 degrees on, VTK takes a lamp for a bare bulb rather than a spotlight.
            cone_angle=90.0 if held["cone"] is None else held["cone"],
        )
        plotter.add_light(lamp, only_active=True)
        lamps.append(lamp)
    cell._de_lamps, cell._de_lamp_height = lamps, height


def _lamp_height(scene: Any, globe: bool | None) -> float:
    """Return what a lamp's height in metres is multiplied by to place it.

    Args:
        scene: The scene, whose CRS and exaggeration decide it.
        globe: Whether it is a globe, or `None` to ask the scene.
    """
    if scene.renderer.on_globe if globe is None else globe:
        return 1.0
    return float(scene.vertical_exaggeration * vertical_unit_scale(scene.display_crs))


def settle_lights(scene: Any, globe: bool) -> None:
    """Move the scene's lamps when the layer just drawn changed what a metre is, such as the first one with a CRS.

    Args:
        scene: The scene, which may not hold that layer yet.
        globe: Whether that layer makes it a globe.
    """
    placed = getattr(cell_of(scene.plotter), "_de_lamp_height", None)
    if scene._decoration.get("lights") and placed not in (
        None,
        _lamp_height(scene, globe),
    ):
        place_lights(scene, globe)


def show_inset(scene: Any) -> None:
    """Put the scene's inset in its cell of the plotter, in place of the one put there before.

    Args:
        scene: The scene whose window, or cell of a window, the inset is drawn in.
    """
    from vtkmodules.vtkRenderingCore import vtkRenderer

    plotter = scene.plotter
    cell = cell_of(plotter)
    old = getattr(cell, "_de_inset", None)
    if old is not None:
        plotter.render_window.RemoveRenderer(old)
        cell._de_inset = None
    held = scene._decoration.get("inset")
    if held is None or not hasattr(plotter, "render_window"):
        return
    shown, (width, height) = held["view"], held["size"]
    left, low = _CORNERS[held["loc"]]
    x = _MARGIN + left * (1 - 2 * _MARGIN - width)
    y = _MARGIN + low * (1 - 2 * _MARGIN - height)
    view = vtkRenderer()
    # Its place is a share of the cell, which is the whole window for a scene of its own.
    west, south, east, north = cell.GetViewport()
    across, up = east - west, north - south
    view.SetViewport(
        west + across * x,
        south + up * y,
        west + across * (x + width),
        south + up * (y + height),
    )
    view.SetBackground(*shown.background)
    view.SetInteractive(0)
    for part in shown.parts:
        # Copied once more, because an actor can only be drawn in one window and the scene may be given another.
        view.AddViewProp(frozen(part, part.GetMatrix()))
    for lamp in shown.lights:
        view.AddLight(lamp)
    if held["border"] is not None:
        view.AddViewProp(_frame(held["border"]))
    camera = view.GetActiveCamera()
    camera.DeepCopy(shown.camera)
    view.ResetCameraClippingRange()
    if held["follow"]:
        view.AddObserver("StartEvent", lambda *_event: _turn_with(view, cell))
    plotter.render_window.AddRenderer(view)
    cell._de_inset = view


def _frame(color: Any) -> Any:
    """Return a line around the edge of a view.

    Args:
        color: Its colour.
    """
    import pyvista as pv
    from vtkmodules.vtkRenderingCore import (
        vtkActor2D,
        vtkCoordinate,
        vtkPolyDataMapper2D,
    )

    corners = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype="float64")
    outline = pv.PolyData(corners, lines=[5, 0, 1, 2, 3, 0])
    place = vtkCoordinate()
    place.SetCoordinateSystemToNormalizedViewport()
    mapper = vtkPolyDataMapper2D()
    mapper.SetInputData(outline)
    mapper.SetTransformCoordinate(place)
    frame = vtkActor2D()
    frame.SetMapper(mapper)
    frame.GetProperty().SetColor(*pv.Color(color).float_rgb)
    frame.GetProperty().SetLineWidth(2)
    return frame


def _turn_with(view: Any, main: Any) -> None:
    """Turn a view the way another looks, keeping what it looks at and from how far.

    Args:
        view: The view to turn.
        main: The view to follow.
    """
    leader, camera = main.GetActiveCamera(), view.GetActiveCamera()
    focus, away = np.array(camera.GetFocalPoint()), camera.GetDistance()
    camera.SetPosition(*(focus - np.array(leader.GetDirectionOfProjection()) * away))
    camera.SetViewUp(*leader.GetViewUp())
    view.ResetCameraClippingRange()
