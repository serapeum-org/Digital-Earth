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
from collections.abc import Iterator, Mapping
from contextlib import suppress
from dataclasses import replace as with_fields
from typing import Any

import numpy as np

from digitalearth.base.custom import MissingObject, held_object
from digitalearth.base.spec import FigureSpec, LayerSpec
from digitalearth.three_d.builders.bigdata import report_unreduced
from digitalearth.three_d.capabilities import CAPABILITIES
from digitalearth.three_d.core.placement import (
    DrapePlacement,
    FlatPlacement,
    Placement,
    SpherePlacement,
    vertical_unit_scale,
)
from digitalearth.three_d.core.spread import settle_spread
from digitalearth.three_d.render.kinds import KINDS, Ground

__all__ = ["Renderer3D", "drawer_for"]

logger = logging.getLogger(__name__)

#: What a layer on a globe lies on, beside the id of a surface and `None` for the flat map.
_GLOBE = object()


#: The layer kinds this tier draws.
DRAWN_KINDS: tuple[str, ...] = (*KINDS,)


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
    if kind not in KINDS:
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
    return KINDS[kind].load()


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
        #: Whatever else was drawn for a layer beside its main actor, such as the labels of a graticule.
        self._companions: dict[str, list[Any]] = {}
        #: The points each layer's labels hang from, with the height each has before the view is exaggerated.
        self._anchors: dict[str, list[tuple[Any, np.ndarray]]] = {}
        #: The figure being drawn, which says whether the scene is a globe.
        self._figure: FigureSpec | None = None
        #: What each drawn layer lies on, so it can be moved when that changes: `_GLOBE`, a surface's id or `None`.
        self._lies_on: dict[str, Any] = {}
        #: The order the layers lying on something were first drawn in, which is the order they are stacked in.
        self._levels: dict[str, int] = {}
        #: The draped layers that lay wholly beside their ground when they were last drawn.
        self._missed: set[str] = set()
        #: Whether layers are being drawn again because their ground changed.
        self._settling = False
        #: What was cut from a layer and is drawn in its place, by the layer and the name of the copy, with the lift
        #: that is already in it.
        self._copies: dict[tuple[str, str], tuple[Any, float]] = {}
        #: How far each layer is drawn above its place, for a scene whose layers are spread apart.
        self._lifts: dict[str, float] = {}
        #: The layers already reported as hidden under a terrain.
        self._told_buried: set[str] = set()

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
        drawer = drawer_for(layer.kind)
        self._figure = figure
        _refuse_mixed_ground(figure, layer)
        drawn = drawer(self.scene, self._source_object(figure, layer), layer)
        self._lies_on[layer_id] = self._ground_under(figure, layer)
        if drawn is None:
            if layer.symbology.props.get("drape"):
                self._missed.add(layer_id)
            return None
        self._missed.discard(layer_id)
        # The kinds that *can* reduce did so in their drawer, where the mesh was built. This is the other half
        # (#207): a kind with no reduction route is drawn whole, and saying so here — once, for every kind —
        # is what stops "too big" being a hung notebook instead of a line in the log.
        report_unreduced(layer.kind, drawn[0], self.scene.big_data_threshold)
        self._drawn[layer_id] = drawn
        self._draw_outline(layer, layer_id, drawn[0])
        if not figure.layers.is_visible(layer_id):
            self.set_visible(layer_id, False)
        self._settle_ground(figure, moved=layer_id)
        self._warn_if_buried(figure, layer)
        from digitalearth.three_d.decoration.look import settle_lights

        settle_lights(self.scene, _is_globe(figure))
        settle_spread(self.scene, self)
        return drawn[1]

    @property
    def lifted(self) -> bool:
        """Whether any layer is drawn away from its place."""
        return any(self._lifts.values())

    def lift_of(self, layer_id: str) -> float:
        """Return how far a layer is drawn above its place, in the scene's units.

        Args:
            layer_id: The layer.
        """
        return self._lifts.get(layer_id, 0.0)

    def settle_lifts(self, figure: FigureSpec) -> None:
        """Put every layer where the figure and the scene's spread say, after a model was given another place.

        Args:
            figure: The figure as it is now.
        """
        self._figure = figure
        settle_spread(self.scene, self)

    def lift(self, lifts: Mapping[str, float]) -> None:
        """Remember how far each layer is lifted, and move their labels, which no matrix applies to.

        Args:
            lifts: The distance for each layer.
        """
        self._lifts = dict(lifts)
        self.stretch_labels()

    def follow(
        self, layer_id: str, name: str | None, actor: Any, lifted: float = 0.0
    ) -> Any:
        """Keep a cut copy of a layer where the layer is drawn, also when the layers are spread apart later.

        Args:
            layer_id: The layer it was cut from.
            name: What the copy is called, if it is replaced by the next one of that name. `None` for one that stays.
            actor: The copy, or `None` when nothing was left.
            lifted: How far above the layer's place the copy was made, in the scene's units.

        Returns:
            The actor.
        """
        key = (layer_id, name or f"copy-{id(actor)}")
        self._copies.pop(key, None)
        if hasattr(actor, "SetUserMatrix"):
            self._copies[key] = (actor, lifted)
            settle_spread(self.scene, self)
        return actor

    def carrier_of(self, layer_id: str) -> str | None:
        """Return the layer another is draped on, or `None`.

        Args:
            layer_id: The layer on top.
        """
        ground = self._lies_on.get(layer_id)
        return ground if isinstance(ground, str) and ground in self._drawn else None

    def placed_parts(self) -> Iterator[tuple[str, Any, Any]]:
        """Yield everything drawn for each layer that can be moved, with the matrix that puts it in its place.

        Yields:
            The layer's id, an actor, and the matrix of an imported model, or `None`.
        """
        for name, (_, actor) in self._drawn.items():
            place = (
                None
                if self._figure is None or name not in self._figure.layers.ids
                else self._figure.layers.get(name).symbology.props.get("transform")
            )
            beside = [*self._companions.get(name, ()), self._silhouettes.get(name)]
            for part, matrix in [(actor, place), *((held, None) for held in beside)]:
                if hasattr(part, "SetUserMatrix"):
                    yield name, part, matrix
        stretch = float(self.scene.vertical_exaggeration)
        for (name, _), (copy, lifted) in self._copies.items():
            if name in self._drawn:
                place = np.eye(4)
                place[2, 3] = -lifted * stretch
                yield name, copy, place

    @property
    def on_globe(self) -> bool:
        """Whether the scene is a globe."""
        return _is_globe(self.scene.figure_spec)

    def ground_height(self, x: float, y: float) -> float:
        """Return how high the ground is at a place, as the scene shows it: 0 where there is no terrain.

        Args:
            x: The place, in the scene's CRS.
            y: The place, in the scene's CRS.
        """
        layers = self.scene.figure_spec.layers
        for name in reversed(layers.ids):
            if name in self._drawn and KINDS[layers.get(name).kind].carries:
                surface = DrapePlacement.on(self._drawn[name][0], 0.0)
                height = float(surface.points(np.array([[x, y]]))[0, 2])
                if np.isfinite(height):
                    return height * float(self.scene.vertical_exaggeration)
        return 0.0

    def source_of(self, layer_id: str) -> Any:
        """Return the object a layer draws, or `None` when it draws from none.

        Args:
            layer_id: The layer.
        """
        figure = self.scene.figure_spec
        return self._source_object(figure, figure.layers.get(layer_id))

    def accompany(self, layer: LayerSpec, actor: Any) -> None:
        """Record a second actor drawn for a layer, so it is hidden and removed with it.

        Args:
            layer: The layer being drawn.
            actor: The actor beside its main one.
        """
        self._companions.setdefault(layer.id, []).append(actor)

    def hang_labels(self, layer: LayerSpec, anchors: Any) -> Any:
        """Return the points a layer's labels hang from, kept at the exaggerated height of the scene.

        The exaggeration is a scale on the view, which VTK applies to surfaces and not to labels.

        Args:
            layer: The layer being drawn.
            anchors: Where the labels belong, in the scene's own heights.

        Returns:
            A copy of `anchors` that moves with :meth:`stretch_labels`.
        """
        hung = anchors.copy()
        self._anchors.setdefault(layer.id, []).append(
            (hung, np.array(anchors.points[:, 2]))
        )
        self.stretch_labels()
        return hung

    def stretch_labels(self) -> None:
        """Move every label to the height the scene's vertical exaggeration gives it."""
        for name, held in self._anchors.items():
            for hung, heights in held:
                shown = heights + self.lift_of(name)
                hung.points[:, 2] = shown * self.scene.vertical_exaggeration
                hung.Modified()

    def placement_for(self, layer: LayerSpec) -> Placement:
        """Return what turns a layer's map coordinates into scene coordinates.

        Args:
            layer: The layer being drawn, whose props may hold `drape` and `offset`.

        Returns:
            The sphere on a globe; the surface the layer is draped on, once that is drawn; the flat map otherwise.

        Raises:
            ValueError: when a layer on a globe asks to be draped.
        """
        offset = layer.symbology.props.get("offset")
        ground = (
            None if self._figure is None else self._ground_under(self._figure, layer)
        )
        level = self._levels.setdefault(
            layer.id, max(self._levels.values(), default=0) + 1
        )
        if ground is _GLOBE:
            drape = layer.symbology.props.get("drape", False)
            if drape:
                raise ValueError(
                    f"{layer.kind}(drape={drape!r}) needs a terrain, and this scene is a globe; use offset= to lift "
                    "the layer off the globe"
                )
            return SpherePlacement(None if offset is None else float(offset), level)
        # The heights of a terrain are metres, drawn as degrees on a geographic map, so an offset is too.
        if offset is not None:
            offset = float(offset) * vertical_unit_scale(self.scene.display_crs)
        if ground is not None:
            return DrapePlacement.on(self._drawn[ground][0], offset, level)
        self._warn_if_undraped(layer)
        return FlatPlacement(offset or 0.0)

    def _warn_if_undraped(self, layer: LayerSpec) -> None:
        """Say so when a layer asks for a terrain that is not there.

        Args:
            layer: The layer being drawn flat.

        Raises:
            ValueError: when it names a layer that nothing can be draped on.
        """
        drape = layer.symbology.props.get("drape", False)
        if not drape:
            return
        if drape in self._drawn:
            raise ValueError(
                f"{layer.kind}(drape={drape!r}): only a terrain or a mesh can be draped on, and {drape!r} is neither"
            )
        logger.warning(
            "%s(drape=%r): %s, so the layer is drawn at height 0 until there is one",
            layer.kind,
            drape,
            "the scene has no terrain yet"
            if drape is True
            else "no layer has that name",
        )

    def _ground_under(self, figure: FigureSpec, layer: LayerSpec) -> Any:
        """Return what a layer lies on: `_GLOBE`, the id of the surface it is draped on, or `None` for the flat map.

        Args:
            figure: The figure being drawn.
            layer: The layer in question.
        """
        if not KINDS[layer.kind].drapes:
            return None
        if _is_globe(figure):
            return _GLOBE
        drape = layer.symbology.props.get("drape", False)
        carriers = [
            name
            for name in figure.layers.ids
            if name in self._drawn and KINDS[figure.layers.get(name).kind].carries
        ]
        if drape is True:
            return carriers[-1] if carriers else None
        return drape if drape in carriers else None

    def _settle_ground(self, figure: FigureSpec, moved: str | None = None) -> None:
        """Draw again every layer whose ground has changed.

        A terrain drawn after the roads draped on it, or drawn again for the next frame, moves them. The first globe
        layer turns a flat map into a globe, and removing the last one turns it back. Nothing is draped on a layer that
        is itself draped, so drawing one of these again never moves another.

        Args:
            figure: The figure the plotter shows.
            moved: The layer just drawn, whose own followers have to be drawn again even if they already lay on it.
        """
        self._figure = figure
        if self._settling:
            return
        self._levels = {n: v for n, v in self._levels.items() if n in figure.layers.ids}
        self._missed.intersection_update(figure.layers.ids)
        held = self._missed.union(self._drawn)
        self._settling = True
        try:
            for name in [n for n in figure.layers.ids if n in held and n != moved]:
                ground = self._ground_under(figure, figure.layers.get(name))
                if self._lies_on.get(name) != ground or (
                    moved is not None and ground == moved
                ):
                    self.remove(name)
                    self.draw_layer(figure, name)
        finally:
            self._settling = False

    def _warn_if_buried(self, figure: FigureSpec, layer: LayerSpec) -> None:
        """Say so when a flat layer and a terrain are drawn with the layer underneath.

        Args:
            figure: The figure being drawn.
            layer: The layer just drawn: the terrain, or something that may be under one.
        """
        drawn = [name for name in figure.layers.ids if name in self._drawn]
        pairs = [
            (name, other)
            for name in drawn
            for other in drawn
            if layer.id in (name, other)
            and KINDS[figure.layers.get(name).kind].ground is Ground.EITHER
            and KINDS[figure.layers.get(other).kind].carries
        ]
        for name, terrain in pairs:
            flat = self._drawn[name][0].bounds
            relief = self._drawn[terrain][0].bounds
            apart = (
                flat[1] < relief[0]
                or flat[0] > relief[1]
                or flat[3] < relief[2]
                or flat[2] > relief[3]
            )
            draped = figure.layers.get(name).symbology.props.get("drape", False)
            if name in self._told_buried or draped or apart or flat[5] >= relief[4]:
                continue
            self._told_buried.add(name)
            logger.warning(
                "layer %r is drawn at height %.4g, under the terrain %r whose heights start at %.4g, so the "
                "relief hides it; pass drape=True to lay it on the terrain",
                name,
                flat[5],
                terrain,
                relief[4],
            )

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
        self._settle_ground(after)
        settle_spread(self.scene, self)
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
        companions = self._companions.pop(layer_id, [])
        self._anchors.pop(layer_id, None)
        self._lifts.pop(layer_id, None)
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
            for actor in companions:
                plotter.remove_actor(actor, render=False)

    def draw_again(self) -> None:
        """Draw every layer of the scene on the plotter it has now, because it was given another one."""
        from digitalearth.three_d.legends.legend import redraw_guides

        for held in (
            self._drawn,
            self._silhouettes,
            self._companions,
            self._anchors,
            self._lies_on,
        ):
            held.clear()
        figure = self.scene.figure_spec
        for layer_id in figure.layers.ids:
            if layer_id not in self._drawn:
                self.draw_layer(figure, layer_id)
        redraw_guides(self.scene, figure)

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
            for actor in self._companions.get(layer_id, []):
                _set_visible(actor, visible)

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


def _is_globe(figure: FigureSpec) -> bool:
    """Whether a figure is drawn on a globe, which is so once any of its layers is a globe layer.

    Args:
        figure: The figure being drawn.
    """
    return any(
        KINDS[layer.kind].ground is Ground.GLOBE
        for layer in map(figure.layers.get, figure.layers.ids)
        if layer.kind in KINDS
    )


def _refuse_mixed_ground(figure: FigureSpec, layer: LayerSpec) -> None:
    """Refuse a layer that needs a flat map on a globe, and a globe over one.

    Drawn together they do not meet: a globe is a sphere of radius 1 at the origin, and a flat map is measured in
    degrees or metres.

    Args:
        figure: The figure the layer belongs to.
        layer: The layer about to be drawn.

    Raises:
        ValueError: when the layer and the scene do not go together.
    """
    ground = KINDS[layer.kind].ground
    if ground is Ground.FLAT and _is_globe(figure):
        raise ValueError(
            f"a {layer.kind!r} layer is drawn on a flat map, and this scene is a globe; drape a raster on the globe "
            "with globe(), or draw this layer in its own Scene3D"
        )
    if ground is Ground.GLOBE:
        flat = [
            name
            for name in figure.layers.ids
            if name != layer.id
            and figure.layers.get(name).kind in KINDS
            and KINDS[figure.layers.get(name).kind].ground is Ground.FLAT
        ]
        if flat:
            raise ValueError(
                f"a {layer.kind!r} layer makes the scene a globe, and {flat} can only be drawn on a flat map; draw the "
                "globe in its own Scene3D"
            )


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
