"""The renderer — what turns a `FigureSpec` into meshes and actors on one PyVista plotter.

This is the seam. Before it, a 3-D builder computed a mesh and handed it straight to the plotter, and what the
layer *was* survived only as a `(mesh, actor)` pair in a list: no id, no kind, no source, no style. A scene could
be drawn, and then only looked at.

Now a builder describes what it wants drawn — a :class:`~digitalearth.base.spec.LayerSpec` with a kind, a source
and the engine keywords it was given — and this renderer draws it. One consequence is worth the change on its
own: the description can be saved, read back and drawn again, so
`FigureSpec.from_dict(scene.figure_spec.to_dict())` renders the same picture. The others follow from having ids:
a layer can be removed, hidden or re-described without rebuilding the scene around it.

**Changes go through the diff.** When the scene's figure changes, the renderer is handed the old and the new one
and applies :meth:`~digitalearth.base.spec.FigureSpec.diff` (#289): added layers are drawn, removed ones taken
off the plotter, rebuilt ones drawn again, and shown/hidden ones toggled on their actor. A restyle is drawn
again **only when it reaches the engine** — VTK has no cheap restyle, so a colour change is a rebuild of that
one layer, while a change of `label` alone is not (see :meth:`Renderer3D._reaches_pyvista`). Draw order is
recorded but not applied: VTK composites by depth, not by the order actors were added.
"""

import logging
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import replace as with_fields
from typing import Any

from digitalearth.base.custom import MissingObject, held_object
from digitalearth.base.spec import FigureSpec, LayerSpec
from digitalearth.three_d.builders.bigdata import report_unreduced
from digitalearth.three_d.capabilities import CAPABILITIES

__all__ = ["Renderer3D", "drawer_for"]

logger = logging.getLogger(__name__)


#: The layer kinds this tier draws. Names only, so what is drawable can be asked — by a caller, and by the
#: tier's own capability test — without importing every builder module behind them. `drawer_for` resolves
#: them to functions and is checked against this tuple, which is what keeps the two from drifting: the hole
#: this closes was a kind with a drawer and no declaration (review M6).
DRAWN_KINDS: tuple[str, ...] = (
    "terrain",
    "point_cloud",
    "points",
    "polygons",
    "choropleth",
    "mesh",
    "volume",
    "isosurface",
    "cross_section",
    "vectors",
    "extrusion",
    "buildings",
    "gltf",
    "lines",
    "streamlines",
    "raster",
    "coastlines",
    "geodesic_line",
    "globe_points",
    "globe_base",
    "globe_mesh",
    "reference_lines",
    "reference_fill",
    "text",
    "basemap",
    "graticule",
    "labels",
    "bivariate",
    "custom:pyvista",
)


def drawer_for(kind: str) -> Any:
    """Return the function that draws one kind of layer in this tier.

    Args:
        kind: The layer's kind, as its `LayerSpec` holds it.

    Returns:
        A callable ``draw(scene, data, layer) -> (mesh, actor) | None``, where `data` is the layer's source
        object (or `None` for a layer drawn from no source) and `layer` is its `LayerSpec`. `None` comes back
        for a layer that had nothing to draw and was skipped.

    Raises:
        KeyError: for a kind this tier does not draw, naming the kinds it does and, when the tier declared
            one, the reason it does not draw this one — the check a figure written for another backend runs
            into.

    Examples:
        - Every kind the tier declares has a drawer:
            ```python
            >>> from digitalearth.three_d.capabilities import CAPABILITIES
            >>> from digitalearth.three_d.render.renderer import drawer_for
            >>> sorted(kind for kind in CAPABILITIES.kinds if drawer_for(kind) is None)
            []

            ```
        - A kind from another tier is refused by name:
            ```python
            >>> from digitalearth.three_d.render.renderer import drawer_for
            >>> drawer_for("hexbin")  # doctest: +ELLIPSIS
            Traceback (most recent call last):
                ...
            KeyError: "the 3-D tier does not draw 'hexbin' layers; it draws [...]"

            ```
    """
    # Before the imports: the point of naming the kinds separately is that what is drawable can be asked
    # without loading every builder behind them (review L4).
    if kind not in DRAWN_KINDS:
        # The reason is the tier's own, read from the declaration rather than written again here (#294).
        # This tier declares no layer kind absent today — its `absent` names features, not kinds — so the
        # clause is usually empty; the rule is the same on all four tiers, and a kind it later decides
        # against explains itself for free.
        reason = CAPABILITIES.reason(kind)
        raise KeyError(
            f"the 3-D tier does not draw {kind!r} layers"
            + (f" — {reason}" if reason else "")
            + f"; it draws {sorted(DRAWN_KINDS)}"
        )
    # Imported here rather than at module level: every builder module imports the scene, so a module-level
    # import would close a cycle, and a scene that draws nothing should not pay for loading all of them.
    from digitalearth.three_d.builders import (
        flat,
        globe,
        mesh,
        point_cloud,
        terrain,
        vector,
        volume,
    )
    from digitalearth.three_d.decoration import decoration

    drawers = {
        "terrain": terrain.draw_terrain,
        "point_cloud": point_cloud.draw_point_cloud,
        "points": flat.draw_points,
        "polygons": flat.draw_polygons,
        "choropleth": flat.draw_polygons,
        "mesh": mesh.draw_trimesh,
        "volume": volume.draw_volume,
        "isosurface": volume.draw_isosurface,
        "cross_section": volume.draw_cross_section,
        "vectors": vector.draw_vectors,
        "extrusion": vector.draw_extruded_polygons,
        "buildings": vector.draw_buildings,
        "gltf": mesh.draw_gltf,
        "lines": vector.draw_lines,
        "streamlines": vector.draw_streamlines,
        "raster": globe.draw_globe,
        "coastlines": globe.draw_coastlines,
        "geodesic_line": globe.draw_geodesic_line,
        "globe_points": globe.draw_globe_points,
        "globe_base": globe.draw_globe_base,
        "globe_mesh": globe.draw_globe_mesh,
        "reference_lines": decoration.draw_reference_lines,
        "reference_fill": decoration.draw_reference_fill,
        "text": decoration.draw_text,
        "basemap": decoration.draw_basemap,
        "graticule": decoration.draw_graticule,
        "labels": decoration.draw_labels,
        "bivariate": terrain.draw_bivariate,
        "custom:pyvista": draw_custom,
    }
    # The two lists are one list said twice, and drift either way is a defect: a kind in `drawers` and not
    # in `DRAWN_KINDS` would be refused with a message that is false, and one in `DRAWN_KINDS` with no drawer
    # would raise a bare `KeyError` where the message belongs (review L3).
    if set(drawers) != set(DRAWN_KINDS):
        raise KeyError(
            f"the 3-D tier's drawer table and DRAWN_KINDS disagree: "
            f"{sorted(set(drawers).symmetric_difference(DRAWN_KINDS))}"
        )
    return drawers[kind]


def draw_custom(scene: Any, _data: Any, layer: LayerSpec) -> tuple[Any, Any] | None:
    """Draw an object the caller built themselves and handed to the scene.

    Args:
        scene: The scene holding the object and the plotter.
        _data: The source slot every drawer takes, unread here — a custom layer has no source, and the
            object is held by the scene (#293).
        layer: The layer to draw. Its `volume` property says whether it is ray-cast.

    Returns:
        The ``(object, actor)`` pair, or `None` when the scene no longer holds the object and is not `strict`.

    Raises:
        OffLimbError: when the object is missing and the scene is `strict`.
    """
    from digitalearth.three_d.core.layer import drawing_props

    props = drawing_props(layer.symbology.props)
    try:
        obj = held_object(
            layer.id,
            layer.kind,
            scene.held_objects,
            engine="pyvista",
            backend="3d",
        )
    except MissingObject as error:
        scene._skip_empty(layer.id, str(error))  # raises under strict
        return None
    volume = bool(props.pop("volume", False))
    add = scene.plotter.add_volume if volume else scene.plotter.add_mesh
    return obj, add(obj, **props)


class Renderer3D:
    """Draws a scene's `FigureSpec` onto its plotter, and keeps what it drew addressable by layer id.

    Attributes:
        scene: The scene whose plotter is drawn on. The renderer reads its display CRS and its `strict` policy
            through it, and never holds a plotter of its own — a scene has exactly one.

    Examples:
        - A scene's renderer holds what it drew, keyed by layer id:
            ```python
            >>> import numpy as np
            >>> from digitalearth.base.sources import get_source
            >>> from digitalearth.three_d import Scene3D
            >>> scene = Scene3D(off_screen=True)
            >>> _ = scene.terrain(get_source(np.add.outer(np.arange(4.0), np.arange(5.0))))
            >>> sorted(scene.renderer.drawn)
            ['terrain-1']
            >>> scene.close()

            ```
    """

    def __init__(self, scene: Any) -> None:
        """Bind a renderer to the scene whose plotter it draws on.

        Args:
            scene: The `Scene3DBase` (or subclass) that owns the plotter and the figure.
        """
        self.scene = scene
        self._drawn: dict[str, tuple[Any, Any]] = {}
        # A layer drawn with `outline=` also gets a PyVista silhouette actor, held here beside its main actor
        # (not grouped into it — a shaded layer's main actor carries the scalar mapper the colorbar reads, so an
        # assembly would hide it). Keyed by layer id; the entry rides with the layer through hide and remove.
        self._silhouettes: dict[str, Any] = {}

    @property
    def drawn(self) -> Mapping[str, tuple[Any, Any]]:
        """The `(mesh, actor)` pair drawn for each layer, keyed by layer id.

        Returns:
            A read-only view. A layer that was skipped — an empty raster, a missing custom object — has no
            entry, which is how a caller tells "drawn" from "described".
        """
        return dict(self._drawn)

    @property
    def silhouettes(self) -> Mapping[str, Any]:
        """The outline (silhouette) actor drawn for each layer that asked for one, keyed by layer id.

        Returns:
            A read-only view. Only layers drawn with ``outline=`` have an entry; it is added, hidden, shown and
            removed in step with the layer's main actor.
        """
        return dict(self._silhouettes)

    def draw_layer(self, figure: FigureSpec, layer_id: str) -> Any:
        """Draw one layer of a figure and keep what it produced.

        Args:
            figure: The figure the layer belongs to, which also holds its source.
            layer_id: The layer to draw.

        Returns:
            The PyVista actor, or `None` when the layer had nothing to draw and was skipped.

        Raises:
            KeyError: when the tier has no drawer for the layer's kind.
            OffLimbError: when a layer cannot be drawn and the scene is `strict`.
        """
        layer = figure.layers.get(layer_id)
        drawn = drawer_for(layer.kind)(
            self.scene, self._source_object(figure, layer), layer
        )
        if drawn is None:
            return None
        # The kinds that *can* reduce did so in their drawer, where the mesh was built. This is the other half
        # (#207): a kind with no reduction route is drawn whole, and saying so here — once, for every kind —
        # is what stops "too big" being a hung notebook instead of a line in the log.
        report_unreduced(layer.kind, drawn[0], self.scene.big_data_threshold)
        self._drawn[layer_id] = drawn
        self._draw_outline(layer, layer_id, drawn[0])
        if not figure.layers.is_visible(layer_id):
            _set_visible(drawn[1], False)
            silhouette = self._silhouettes.get(layer_id)
            if silhouette is not None:
                _set_visible(silhouette, False)
        return drawn[1]

    def _draw_outline(self, layer: LayerSpec, layer_id: str, mesh: Any) -> None:
        """Draw a silhouette around ``mesh`` when the layer asked for one, and record it (PV3).

        Reads ``outline`` (and the optional ``outline_color`` / ``outline_width`` /
        ``outline_feature_angle``) off the layer's own props — not the drawer's, which never see them because
        :func:`~digitalearth.three_d.core.layer.drawing_props` strips them before ``add_mesh``. The outline is
        best-effort: a mesh VTK cannot silhouette (no renderable surface) is left without one rather than failing
        the whole draw, matching the scene's best-effort decoration policy.

        Args:
            layer: The layer being drawn, whose props carry the outline keywords.
            layer_id: The id the silhouette is registered under, so it rides with the layer.
            mesh: The mesh the drawer built (``drawn[0]``) — what the silhouette is traced around.
        """
        props = layer.symbology.props
        if not props.get("outline"):
            return
        with suppress(Exception):
            self._silhouettes[layer_id] = self.scene.plotter.add_silhouette(
                mesh,
                color=props.get("outline_color"),
                line_width=props.get("outline_width"),
                feature_angle=props.get("outline_feature_angle"),
            )

    @staticmethod
    def _source_object(figure: FigureSpec, layer: LayerSpec) -> Any:
        """Return the object a layer draws, or `None` when it draws from no source.

        Args:
            figure: The figure holding the sources.
            layer: The layer being drawn.

        Returns:
            The opened source object — a pyramids dataset, a `Source`, an array — or `None`.
        """
        if layer.source_id is None:
            return None
        return figure.sources[layer.source_id].open()

    def apply(self, before: FigureSpec, after: FigureSpec) -> None:
        """Bring the plotter from the figure it was drawn from to another one.

        Args:
            before: The figure the plotter currently shows.
            after: The figure it should show.

        Raises:
            KeyError: when the tier has no drawer for a layer's kind.
            OffLimbError: when a layer cannot be drawn and the scene is `strict`.

        Note:
            `order` is read and deliberately not acted on: VTK composites its actors by depth, so the order
            they were added in does not decide what is in front. The figure still records it, because the
            2-D tiers draw in that order and one description serves all four.
        """
        change = before.diff(after)
        for layer_id in change.removed:
            self.remove(layer_id)
        # A rebuilt layer is one whose *data* changed — its kind, source, slice, or the reference behind its
        # source id — and every one of those means a new mesh. Only a restyle is worth asking about, because
        # `diff` groups a change of `label` with a change of colormap and one of those never reaches VTK.
        # The guard ran over both, so a layer that pointed at new data kept its old mesh while `figure_spec`
        # advertised the new one (review H1).
        for layer_id in change.rebuilt:
            self.remove(layer_id)
            self.draw_layer(after, layer_id)
        for layer_id in change.restyled:
            if not self._reaches_pyvista(before, after, layer_id):
                continue
            # VTK has no cheap restyle: a colormap or a class break is baked into the mesh's scalars and the
            # actor's mapper, so the layer is drawn again from its description.
            self.remove(layer_id)
            self.draw_layer(after, layer_id)
        for layer_id in change.added:
            self.draw_layer(after, layer_id)
        for layer_id in change.shown:
            self.set_visible(layer_id, True)
        for layer_id in change.hidden:
            self.set_visible(layer_id, False)
        # Last, and for every change rather than only a restyle: a colour key follows its layer, so a layer
        # added, removed, hidden, shown, moved or restyled all change what keys the scene should be showing —
        # and this is the one place all six funnel through, and the only one where the actors a scalar bar
        # reads its mapper from are current (order 24). `after` is passed rather than read off the scene:
        # during a `_change` the scene still holds the figure it is leaving.
        from digitalearth.three_d.legends.legend import redraw_guides

        redraw_guides(self.scene, after)

    @staticmethod
    def _reaches_pyvista(before: FigureSpec, after: FigureSpec, layer_id: str) -> bool:
        """Whether a restyle changes anything PyVista draws.

        `diff` groups a change to `label` — what a layer switcher calls the layer — with a change to its
        colormap, because both are "the description changed". Only one of them reaches the engine, and
        answering both with a rebuild meant renaming a layer re-opened its source, re-ran the reprojection
        and built the whole mesh again (review M8).

        **A guide is in the same position as a label** (order 24): asking for a colour key, titling it or
        switching it off changes the layer's `Symbology`, and none of it changes the mesh or the mapper — the
        key is drawn beside them by :func:`~digitalearth.three_d.legends.legend.redraw_guides`. Compared whole, a
        `colorbar(label=...)` on a 1000x1000 DEM re-opened the raster, re-ran the reprojection and rebuilt the
        surface to add a text label to the window.

        Args:
            before: The figure the plotter shows.
            after: The figure it should show.
            layer_id: The layer whose restyle is being judged.

        Returns:
            `True` when the layer's symbology apart from its guides, or its filter or group, differs — the
            parts a drawer reads — and for a layer either figure does not hold, which is a question about the
            layer rather than about its style. `False` for a change to `label` or to a guide alone.
        """
        try:
            was = before.layers.get(layer_id)
            now = after.layers.get(layer_id)
        except KeyError:
            # `restyled` only ever names ids both figures hold, so neither lookup raises on the path that
            # calls this. Guarding both rather than the first is what makes that true of a direct call too
            # (review L13) — and the answer for a layer that is not in both is to draw it.
            return True
        return (_mesh_style(was), was.filter, was.group) != (
            _mesh_style(now),
            now.filter,
            now.group,
        )

    def remove(self, layer_id: str) -> None:
        """Take a layer off the plotter and forget what was drawn for it.

        Args:
            layer_id: The layer to remove. One that was never drawn — skipped, or described but not yet
                rendered — is ignored, so removing a layer twice is harmless.
        """
        drawn = self._drawn.pop(layer_id, None)
        silhouette = self._silhouettes.pop(layer_id, None)
        if drawn is None:
            return
        # Only through the plotter the scene already has: asking for `scene.plotter` here would build one for
        # a scene that never drew anything, which is what #290 made lazy.
        plotter = getattr(self.scene, "_plotter", None)
        if (
            plotter is not None
        ):  # pragma: no branch - a drawn layer means a plotter was built
            plotter.remove_actor(drawn[1], render=False)
            if silhouette is not None:
                # The layer's outline (PV3) goes off with it, so a removed layer leaves no orphan silhouette.
                plotter.remove_actor(silhouette, render=False)

    def set_visible(self, layer_id: str, visible: bool) -> None:
        """Show or hide what was drawn for a layer.

        Args:
            layer_id: The layer to toggle. An id nothing was drawn for is ignored, which is how the other
                three tiers answer one too — note its neighbour :meth:`is_visible` **raises** for the same
                id, because there is no visibility to report where there is nothing to toggle.
            visible: Whether it is drawn.
        """
        drawn = self._drawn.get(layer_id)
        if drawn is not None:
            _set_visible(drawn[1], visible)
            silhouette = self._silhouettes.get(layer_id)
            if silhouette is not None:
                # A layer's outline (PV3) shows and hides with it, so a hidden layer shows no stray silhouette.
                _set_visible(silhouette, visible)

    def is_visible(self, layer_id: str) -> bool:
        """Whether the plotter is currently drawing the actor this renderer holds for a layer.

        The read-back of :meth:`set_visible`. Every tier's renderer answers this, in its own terms, so the
        question "is this layer drawn hidden?" can be asked of any of them — which is what the shared
        renderer conformance suite does (review M4).

        Args:
            layer_id: The layer to ask about.

        Returns:
            `True` when the actor is visible.

        Raises:
            KeyError: when nothing was drawn for `layer_id`, naming it. A layer the plotter does not hold
                has no visibility to report, and :attr:`drawn` is what says which those are.
        """
        drawn = self._drawn.get(layer_id)
        if drawn is None:
            raise KeyError(
                f"nothing is drawn for layer {layer_id!r}, so it has no visibility to report; the 3-D "
                f"tier holds {sorted(self._drawn)}"
            )
        return _is_visible(drawn[1])


def _mesh_style(layer: LayerSpec) -> tuple[Any, Any]:
    """Return the part of a layer's symbology a drawer reads, with its guides taken out.

    Args:
        layer: The layer whose style is being compared.

    Returns:
        A `(encodings-without-guides, props)` pair. A guide explains an encoding to the reader; it is not part
        of what the mesh or the mapper is built from, so two descriptions that differ only in their guides
        describe the same picture plus a different label beside it.
    """
    symbology = layer.symbology
    bare = {
        channel: with_fields(encoding, guide=None)
        for channel, encoding in symbology.encodings.items()
    }
    # Plain dicts, compared by content: nothing here is hashed, and sorting the items would have to compare
    # property values of whatever types a tier's keywords carry.
    return bare, dict(symbology.props)


def _set_visible(actor: Any, visible: bool) -> None:
    """Set an actor's visibility, whichever PyVista version built it.

    Args:
        actor: The actor to toggle.
        visible: Whether it is drawn.
    """
    try:
        actor.visibility = bool(visible)
    # A volume actor, and older PyVista actors, expose only VTK's own setter.
    except AttributeError:  # pragma: no cover - depends on the installed PyVista
        actor.SetVisibility(bool(visible))


def _is_visible(actor: Any) -> bool:
    """Whether an actor is currently drawn, whichever PyVista version built it.

    Args:
        actor: The actor to ask.

    Returns:
        Its visibility.
    """
    try:
        return bool(actor.visibility)
    # The same pair of spellings :func:`_set_visible` writes through.
    except AttributeError:  # pragma: no cover - depends on the installed PyVista
        return bool(actor.GetVisibility())
