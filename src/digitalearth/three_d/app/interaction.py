"""InteractionMixin — live widgets and picking on a 3-D scene (TD-9, TD-10).

These are the tier's **interactive** surface, and they sit deliberately *below the seam*: a clip plane, a
slice, a threshold or a value slider is a live VTK callback bound to the render window, and a pick is a gesture
answered against what is currently drawn. None of it is part of a :class:`~digitalearth.base.spec.FigureSpec` —
a figure records the *result* a caller reads back (a clip plane's origin and normal, a slider's value, a picked
layer id), never the widget — which is why these are methods that return a **handle** rather than builders that
record a layer. The shared plan is explicit that hover/tap/draw handlers and feature picking stay below the
seam, so nothing here touches the layer tree, the capabilities declaration or the cross-tier contract.

The widgets wrap :mod:`pyvista`'s own (``add_mesh_clip_plane``, ``add_mesh_slice``, ``add_mesh_threshold``,
``add_mesh_isovalue``, ``add_mesh_clip_box``, ``add_slider_widget``); the pickers wrap its ``enable_*_picking``.
A widget added over a layer hides that layer's plain actor first, so the interactive copy is the only thing
drawn rather than a second mesh on top of the first.
"""

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Self

import numpy as np

from digitalearth.three_d.decoration.furniture import handles_beside_data

if TYPE_CHECKING:  # pragma: no cover - resolved by the type checker, never at runtime
    from digitalearth.three_d.core.base import Scene3DBase as _MixinBase
else:  # at runtime the mixin stays a plain class, so the composed MRO is unchanged
    _MixinBase = object

#: The picking gestures :meth:`InteractionMixin.enable_picking` dispatches to, by the PyVista enabler each uses.
_PICKERS: dict[str, str] = {
    "point": "enable_point_picking",
    "cell": "enable_cell_picking",
    "mesh": "enable_mesh_picking",
    "rectangle": "enable_rectangle_picking",
}


class InteractionMixin(_MixinBase):
    """Adds live widgets (clip / slice / threshold / isovalue / slider) and picking to a :class:`Scene3D`.

    A capability mixin of :class:`~digitalearth.three_d.scene3d.Scene3D`: it is only ever composed into that
    scene class, never instantiated on its own, and reaches the wrapped ``pyvista.Plotter`` and the layer
    registry through ``self``. Every method returns the PyVista handle it created, so a caller can tune or
    remove the widget; the scene's figure is unchanged, because a live widget is below the description seam.

    See Also:
        digitalearth.three_d.scene3d.Scene3D: the composition that supplies the state these methods use.
    """

    def _widget_mesh(self, layer_id: str, lift: float | None = None) -> Any:
        """Return a drawn layer's mesh and hide its plain actor, so a widget's copy is the only draw.

        Args:
            layer_id: The layer whose mesh the widget acts on.
            lift: How far to raise the mesh. `None` raises it to where the layer is drawn, in a scene whose layers are
                apart.

        Returns:
            The PyVista mesh the layer drew.

        Raises:
            KeyError: if no layer has that id (named by the scene).
            ValueError: if the layer was described but drew nothing — there is no mesh to attach a widget to.
        """
        mesh = self.mesh_of(layer_id)
        if mesh is None:
            raise ValueError(
                f"layer {layer_id!r} has nothing drawn, so there is no mesh to add a widget to"
            )
        # The plain layer is already on the plotter; the widget adds its own (clipped/sliced) copy, so hide the
        # original or the two overdraw. The layer keeps its id and description — only its actor is hidden.
        self.set_visible(layer_id, False)
        return _where_seen(
            mesh, self.renderer.lift_of(layer_id) if lift is None else lift
        )

    def _unlit_if_volume(self, layer_id: str, kwargs: dict[str, Any]) -> None:
        """Default a widget over a ``volume`` layer to an unlit draw, in place on ``kwargs``.

        The cut/extract widgets (clip_plane, slice_planes, clip_box, threshold) hand back a surface with **no
        normals**. A strict GL renders a normal-less surface blank — under Mesa 26's llvmpipe the clipped-volume
        cross-section came back blank (#538) — so a widget over a ``volume`` layer defaults to ``lighting=False``:
        flat shading shows the mapped colour and needs no normals. A surface layer keeps the normals it was drawn
        with and is left lit, so this narrows to the volume case; a caller's own ``lighting`` still wins
        (``setdefault``). ``isovalue`` does not use this: a ``volume`` is cell data, which its contour filter
        refuses before drawing.

        Args:
            layer_id: The layer the widget is added over.
            kwargs: The widget call's keyword arguments, mutated in place.
        """
        if self.get_layer(layer_id).kind == "volume":
            kwargs.setdefault("lighting", False)

    def clip_plane(
        self, layer_id: str, *, normal: Any = (1.0, 0.0, 0.0), **kwargs: Any
    ) -> Any:
        """Add an interactive clip-plane widget over a layer's mesh and return its actor.

        When the layer is a ``volume``, the cut surface is drawn unlit by default so its colour shows under a
        strict GL (see :meth:`_unlit_if_volume`, #538); a surface layer stays lit. ``lighting=`` overrides.

        Args:
            layer_id: The layer to clip.
            normal: The clipping plane's normal.
            **kwargs: Forwarded to :meth:`pyvista.Plotter.add_mesh_clip_plane` (e.g. ``lighting``, ``cmap``).

        Returns:
            The clipped-mesh actor PyVista produced.
        """
        self._unlit_if_volume(layer_id, kwargs)
        mesh = self._widget_mesh(layer_id)
        with handles_beside_data(self.plotter):
            actor = self.plotter.add_mesh_clip_plane(mesh, normal=normal, **kwargs)
        return self.renderer.follow(
            layer_id, None, actor, self.renderer.lift_of(layer_id)
        )

    def slice_planes(self, layer_id: str, *, normal: Any = "x", **kwargs: Any) -> Any:
        """Add an interactive orthogonal-slice widget over a layer's mesh and return its actor.

        A ``volume`` layer's slice is drawn unlit by default (see :meth:`_unlit_if_volume`, #538); a surface
        layer stays lit. ``lighting=`` overrides.

        Args:
            layer_id: The layer to slice.
            normal: The slice plane's normal (an axis name or a vector).
            **kwargs: Forwarded to :meth:`pyvista.Plotter.add_mesh_slice`.

        Returns:
            The slice actor PyVista produced.
        """
        self._unlit_if_volume(layer_id, kwargs)
        mesh = self._widget_mesh(layer_id)
        with handles_beside_data(self.plotter):
            actor = self.plotter.add_mesh_slice(mesh, normal=normal, **kwargs)
        return self.renderer.follow(
            layer_id, None, actor, self.renderer.lift_of(layer_id)
        )

    def clip_box(self, layer_id: str, **kwargs: Any) -> Any:
        """Add an interactive clip-box widget over a layer's mesh and return its actor.

        A ``volume`` layer's clip is drawn unlit by default (see :meth:`_unlit_if_volume`, #538); a surface
        layer stays lit. ``lighting=`` overrides.

        Args:
            layer_id: The layer to clip.
            **kwargs: Forwarded to :meth:`pyvista.Plotter.add_mesh_clip_box`.

        Returns:
            The clipped-mesh actor PyVista produced.
        """
        self._unlit_if_volume(layer_id, kwargs)
        mesh = self._widget_mesh(layer_id)
        with handles_beside_data(self.plotter):
            actor = self.plotter.add_mesh_clip_box(mesh, **kwargs)
        return self.renderer.follow(
            layer_id, None, actor, self.renderer.lift_of(layer_id)
        )

    def threshold(self, layer_id: str, **kwargs: Any) -> Any:
        """Add an interactive threshold widget over a layer's mesh and return its actor.

        A ``volume`` layer's thresholded region is drawn unlit by default (see :meth:`_unlit_if_volume`, #538);
        a surface layer stays lit. ``lighting=`` overrides.

        Args:
            layer_id: The layer to threshold (its active scalar is thresholded).
            **kwargs: Forwarded to :meth:`pyvista.Plotter.add_mesh_threshold`.

        Returns:
            The thresholded-mesh actor PyVista produced.
        """
        self._unlit_if_volume(layer_id, kwargs)
        actor = self.plotter.add_mesh_threshold(self._widget_mesh(layer_id), **kwargs)
        return self.renderer.follow(
            layer_id, None, actor, self.renderer.lift_of(layer_id)
        )

    def isovalue(self, layer_id: str, **kwargs: Any) -> Any:
        """Add an interactive isovalue (contour) widget over a layer's mesh and return its actor.

        Unlike the other mesh widgets, this one is not given the volume-unlit default: a ``volume`` layer
        carries cell data, and ``add_mesh_isovalue`` (a contour filter) refuses cell data before any mesh is
        drawn, so there is no volume draw to make unlit (#538). A point-data field is the separate
        ``isosurface`` kind, not ``volume``.

        Args:
            layer_id: The layer to contour (its active scalar is contoured).
            **kwargs: Forwarded to :meth:`pyvista.Plotter.add_mesh_isovalue`.

        Returns:
            The contour actor PyVista produced.
        """
        actor = self.plotter.add_mesh_isovalue(self._widget_mesh(layer_id), **kwargs)
        return self.renderer.follow(
            layer_id, None, actor, self.renderer.lift_of(layer_id)
        )

    def slider(
        self,
        callback: Callable[[float], Any],
        value_range: Any,
        *,
        value: float | None = None,
        title: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """Add a value slider the render window drives, and return its widget.

        The slider carries a *value* — a clip height, an isovalue, a time step — not a layer, so the figure
        records only the value a caller reads back, never the widget.

        Args:
            callback: Called with the slider's current value as it moves.
            value_range: The ``(low, high)`` the slider spans.
            value: The starting value; ``None`` starts at ``low``.
            title: The slider's label.
            **kwargs: Forwarded to :meth:`pyvista.Plotter.add_slider_widget`.

        Returns:
            The ``vtkSliderWidget`` PyVista produced.
        """
        low, high = (float(value_range[0]), float(value_range[1]))
        return self.plotter.add_slider_widget(
            callback, [low, high], value=value, title=title, **kwargs
        )

    def add_button(
        self,
        label: str,
        callback: Callable[[bool], Any],
        *,
        value: bool = False,
        size: int = 24,
        **kwargs: Any,
    ) -> Self:
        """Add a labelled button to the window, which turns something on and off.

        Args:
            label: What it says.
            callback: Called with `True` when it is switched on and `False` when it is switched off.
            value: Whether it starts on.
            size: How big it is, in pixels.
            **kwargs: Forwarded to :meth:`pyvista.Plotter.add_checkbox_button_widget`, such as `color_on`. Buttons are
                stacked up from the bottom left unless `position` says otherwise.

        Returns:
            This scene.
        """
        taken = getattr(self, "_buttons", 0)
        self._buttons = taken + 1
        x, y = kwargs.pop("position", (10.0, 10.0 + taken * (size + 8)))
        self.plotter.add_checkbox_button_widget(
            callback, value=value, position=(x, y), size=size, border_size=2, **kwargs
        )
        self.plotter.add_text(
            label,
            position=(x + size + 6, y + size / 8),
            font_size=round(size * 0.4),
            name=f"digitalearth_button_{taken}",
        )
        return self

    def on_key(self, key: str, callback: Callable[[], Any]) -> Self:
        """Call something when a key is pressed in the window.

        Args:
            key: The key, such as `"n"` or `"space"`.
            callback: Called with nothing.

        Returns:
            This scene.
        """
        self.plotter.add_key_event(key, callback)
        return self

    def move_model(
        self, layer_id: str, callback: Callable[[Any], Any] | None = None, **kwargs: Any
    ) -> Self:
        """Let the viewer drag and turn an imported model into place.

        Where it is left is written on the layer, so the model is there again when the figure is saved and reopened.
        Layers that come from the map stay where the map puts them, and are refused.

        Args:
            layer_id: The model, drawn by `import_model()` or `import_gltf()`.
            callback: Called with the model's 4 by 4 placement matrix each time it is let go.
            **kwargs: Forwarded to :meth:`pyvista.Plotter.add_affine_transform_widget`, such as `scale`.

        Returns:
            This scene.

        Raises:
            KeyError: when no layer has that id.
            ValueError: when the layer is not an imported model.

        Examples:
            - A shed with arrows to drag it by, which code can still move, here 10 to the east:
                ```python
                >>> import pathlib, tempfile
                >>> import numpy as np
                >>> import pyvista as pv
                >>> from digitalearth.three_d import Scene3D
                >>> scene = Scene3D(off_screen=True)
                >>> with tempfile.TemporaryDirectory() as folder:
                ...     file = pathlib.Path(folder) / "shed.stl"
                ...     pv.Box((0, 4, 0, 6, 0, 3)).triangulate().save(file)
                ...     _ = scene.import_model(file, name="shed")
                >>> _ = scene.move_model("shed")
                >>> place = np.eye(4)
                >>> place[0, 3] = 10
                >>> _ = scene.place_model("shed", place)
                >>> scene.actor_of("shed").GetBounds()[:2]
                (10.0, 14.0)
                >>> scene.close()

                ```

        See Also:
            digitalearth.three_d.builders.mesh.MeshMixin.place_model: Put it somewhere from code.
        """
        import pyvista as pv

        from digitalearth.three_d.builders.mesh import _checked_model, put_model

        layer = _checked_model(self, layer_id, "move_model")
        actor = self.actor_of(layer_id)
        # The widget drives an actor of PyVista's own, which a model made of several parts is not. It is given a box
        # nobody sees, and the model follows it.
        put_model(actor, None)
        held = pv.Box(actor.GetBounds())
        with handles_beside_data(self.plotter, meshes=True):
            box = self.plotter.add_mesh(
                held, opacity=0.0, pickable=False, reset_camera=False
            )
        placed = layer.symbology.props.get("transform")
        box.user_matrix = np.eye(4) if placed is None else np.array(placed)
        put_model(actor, box.user_matrix)

        scene: Any = self

        def _let_go(matrix: Any) -> None:
            scene.place_model(layer_id, matrix)
            if callback is not None:
                callback(np.array(matrix))

        old = self._model_widgets.pop(layer_id, None)
        if old is not None:
            old.remove()
        with handles_beside_data(self.plotter, meshes=True):
            self._model_widgets[layer_id] = self.plotter.add_affine_transform_widget(
                box,
                interact_callback=lambda matrix: put_model(actor, matrix),
                release_callback=_let_go,
                **kwargs,
            )
        return self

    def enable_picking(
        self,
        callback: Callable[..., Any] | None = None,
        *,
        mode: str = "point",
        **kwargs: Any,
    ) -> Any:
        """Turn on picking so a click reports what it hit, and return PyVista's result.

        Args:
            callback: Called with what was picked (a point, a cell, or a mesh, by ``mode``). ``None`` uses
                PyVista's default handler, which labels the pick on the scene. For a rectangle it is called with the
                features caught, by layer id, as
                :meth:`~digitalearth.three_d.app.selection.SelectionMixin.features_in` returns them.
            mode: `"point"`, `"cell"`, `"mesh"` or `"rectangle"` — which gesture to enable. A rectangle is
                dragged after pressing R.
            **kwargs: Forwarded to the matching ``pyvista.Plotter.enable_*_picking``.

        Returns:
            Whatever the PyVista enabler returns.

        Raises:
            ValueError: if `mode` is not one of these.
        """
        if mode not in _PICKERS:
            raise ValueError(
                f"enable_picking() got mode={mode!r}; choose one of {sorted(_PICKERS)}"
            )
        enabler = getattr(self.plotter, _PICKERS[mode])
        if mode == "rectangle" and callback is not None:
            scene: Any = self
            return enabler(
                lambda drawn: callback(scene.features_in(*drawn.viewport)), **kwargs
            )
        return enabler(callback, **kwargs)

    def disable_picking(self) -> None:
        """Turn picking off again (so another picking mode can be enabled)."""
        self.plotter.disable_picking()

    def picked_layer(self) -> str | None:
        """Return the id of the layer the last pick hit, or ``None``.

        This is the half only this tier can supply: PyVista reports the actor that was picked, and the
        renderer knows which layer id each actor belongs to, so a "which layer did I click?" is answerable
        where a bare PyVista pick only gives geometry.

        Returns:
            The layer id whose actor PyVista last picked, or ``None`` when nothing was picked or the picked
            actor is not one of the scene's layers (a widget's own, say).
        """
        picked = getattr(self.plotter, "picked_actor", None)
        if picked is None:
            return None
        for layer_id, (_mesh, actor) in self.renderer.drawn.items():
            if actor is picked:
                return layer_id
        return None

    def surface_attributes(self, cell: int, layer_id: str | None = None) -> dict | None:
        """Return the source-row attributes of the city-model surface a picked cell belongs to (CMF-3).

        Completes CM-7: ``buildings`` tags every face with the ``FeatureCollection`` row it came from
        (``cell_data["feature"]``), and ``draw_buildings`` keeps that row's attributes on the scene. This maps a
        picked cell id back to them, so a click on a façade reports its ``surface_type`` / ``city_object_id`` /
        … — the resolution a bare geometry pick cannot give.

        Args:
            cell: The picked cell's id in the layer's mesh (as a cell pick reports).
            layer_id: The layer the cell is in; ``None`` uses the layer the last pick hit
                (:meth:`picked_layer`).

        Returns:
            The surface's attributes as a dict (every non-geometry column), or ``None`` when there is no such
            layer, it carries no ``feature`` tag (not a ``buildings`` layer), or the cell id is out of range.
        """
        layer_id = layer_id if layer_id is not None else self.picked_layer()
        if layer_id is None:
            return None
        records = getattr(self, "_surface_attributes", {}).get(layer_id)
        mesh = self.mesh_of(layer_id)
        if records is None or mesh is None or "feature" not in mesh.cell_data:
            return None
        features = mesh.cell_data["feature"]
        if not 0 <= int(cell) < len(features):
            return None
        index = int(features[int(cell)])
        return records[index] if 0 <= index < len(records) else None

    def _surface_of_pick(self, picked: Any) -> dict | None:
        """Resolve the attributes of the surface a cell pick hit, reading the FEATURE tag off the picked cell."""
        layer_id = self.picked_layer()
        if layer_id is None:
            return None
        records = getattr(self, "_surface_attributes", {}).get(layer_id)
        cell_data = getattr(picked, "cell_data", None)
        if records is None or cell_data is None or "feature" not in cell_data:
            return None
        tags = np.asarray(cell_data["feature"]).ravel()
        if tags.size == 0:
            return None
        index = int(tags[0])
        return records[index] if 0 <= index < len(records) else None

    def pick_surfaces(self, callback: Callable[..., Any], **kwargs: Any) -> Any:
        """Enable cell picking that reports a clicked city-model surface's attributes (CMF-3).

        Wires :meth:`surface_attributes` into the existing cell-pick gesture: on each pick ``callback`` is
        called with the surface's attribute dict (or ``None`` when the pick is not on a ``buildings`` surface)
        and the picked cell mesh PyVista produced.

        Args:
            callback: Called ``callback(attributes, picked_cell)`` on each pick.
            **kwargs: Forwarded to :meth:`enable_picking` (and so to ``enable_cell_picking``).

        Returns:
            Whatever the PyVista cell-pick enabler returns.
        """

        def _on_pick(picked: Any, *_args: Any) -> None:
            callback(self._surface_of_pick(picked), picked)

        return self.enable_picking(_on_pick, mode="cell", **kwargs)


def _where_seen(mesh: Any, lift: float) -> Any:
    """Return a mesh at the height its layer is drawn, so that a tool lies on what the viewer sees.

    Args:
        mesh: The layer's mesh, at its own height.
        lift: How far above it the layer is drawn, in the scene's units.
    """
    return mesh.translate((0.0, 0.0, lift)) if lift else mesh
