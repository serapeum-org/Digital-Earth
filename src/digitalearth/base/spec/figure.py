"""A figure that describes itself: panels, their views, their layers, and where the data comes from.

The design's test for the description tier is one line: ``FigureSpec.from_dict(fig.to_dict())`` reproduces the
figure **with no renderer imported**. Before this module no figure could describe itself at all — the only serialisers
in the package were `DataRef`'s and `LegendSpec`'s — and multi-panel existed on one tier, as a ``grid()`` that gave
every panel the same CRS.

:class:`FigureSpec` is the whole description: a schema version, the sources by id, one
:class:`~digitalearth.base.spec.layer.LayerTree`, and the panels. :class:`PanelSpec` holds a view and the ids of the
layers it shows. Two decisions:

* **A panel names layers; it does not own them.** Linked views and swipe-compare show the same layer in two panels,
  and a tree per panel would copy it.
* **`schema_version` is written from the first version.** It is free to add now and impossible to add later, and a
  reader that meets a version it does not know refuses by name instead of guessing.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import EllipsisType
from typing import Any

from digitalearth.base.registry import OBJECT_SCHEME
from digitalearth.base.spec._serial import (
    FrozenDict,
    as_list,
    as_mapping,
    plain_text,
    positive_number,
    read_entry,
    refuse_unknown,
    require,
)
from digitalearth.base.spec.bounds import Bounds, check_padding
from digitalearth.base.spec.dataref import DataRef
from digitalearth.base.spec.furniture import Furniture
from digitalearth.base.spec.layer import LayerSpec, LayerTree
from digitalearth.base.spec.viewport import Camera, Viewport

__all__ = ["FigureDiff", "FigureSpec", "PanelSpec", "SCHEMA_VERSION"]

#: The version of the figure description this package writes and reads. Bumped when a stored figure written by an
#: older version would be read differently; a reader refuses any version it does not know.
SCHEMA_VERSION = 1


def _is_known_version(version: Any) -> bool:
    """Whether `version` is exactly the schema version this module reads.

    Args:
        version: The candidate.

    Returns:
        `True` only for :data:`SCHEMA_VERSION` as a Python `int`; a float, a boolean, a string or a numpy integer
        is `False`. `True == 1` and `1.0 == 1` both hold in Python, so an `==` test needs a type check beside it.
        The check this replaced guarded booleans but not floats, and a figure built with `1.0` wrote
        `"schema_version": 1.0` back out, a version spelling no reader should have to expect.
    """
    return type(version) is int and version == SCHEMA_VERSION


def _identifier(owner: str, value: Any) -> None:
    """Refuse an id that could not address anything.

    Args:
        owner: The type being built, for the message.
        value: The candidate id.

    Raises:
        ValueError: for a non-string or an empty string.

    Note:
        An id is compared exactly and nothing else, so whitespace in it is kept rather than refused: `" a"` and
        `"a"` are two ids. Refusing padding broke the web tier, which uses a caller's layer name as the MapLibre id
        verbatim — `WebMap().text(..., name=" amsterdam")` worked on `main` and raised once its index became a
        `LayerTree`.
    """
    if not isinstance(value, str) or not value:
        raise ValueError(
            f"{owner} needs an id that is a non-empty string; got {value!r}"
        )


def _optional_title(owner: str, title: Any) -> str | None:
    """Return a title normalised to ``None`` or a non-blank string.

    Args:
        owner: The type being built, for the message.
        title: The candidate title.

    Returns:
        ``None`` for ``None`` or a blank string, and the string unchanged otherwise. A blank title is the same
        request as ``None`` — the one spelling of "no title" — so a ``"   "`` the spec once carried while no tier
        drew it is now recorded as ``None``, matching what the static tier's `set_title` already does. The text is
        kept as given rather than stripped, as a label is.

    Raises:
        ValueError: for a non-string that is not ``None``.
    """
    if title is None:
        return None
    if not isinstance(title, str):
        raise ValueError(f"{owner} title must be a string or None; got {title!r}")
    return title if title.strip() else None


@dataclass(frozen=True)
class PanelSpec:
    """One panel of a figure: a view, and the layers it shows.

    Attributes:
        id: The panel's identity within its figure.
        view: What the panel shows the layers through — a `Viewport` for a flat map, a `Camera` for a 3-D scene. Each
            panel has its own, so two panels can be drawn in two CRSs.
        layers: The ids of the layers the panel shows. The draw order is the figure's tree order, not this tuple's.
        title: The panel's title, or ``None``.
        furniture: What is fixed to the panel's frame rather than drawn on the ground — a scale bar, a north
            arrow, zoom buttons, a time slider. Each item names a registered kind and the corner it sits in; a
            tier that cannot draw one skips it. Anything with a place on the ground is a layer instead, and
            anything explaining an encoding is a guide on that encoding.

    Raises:
        ValueError: for an id that is not a non-empty string, a view that is neither a
            `Viewport` nor a `Camera`, `layers` given as a bare string, a layer id that is not a non-empty string, a
            layer listed twice, a title that is not a string or ``None`` (a blank title is kept as ``None``), a
            furniture entry that is not a :class:`~digitalearth.base.spec.furniture.Furniture`, or one furniture
            kind listed twice.

    Examples:
        - Two panels over the same layer, in two projections:
            ```python
            >>> from digitalearth.base.spec import PanelSpec, Viewport
            >>> left = PanelSpec("mercator", Viewport(3857), layers=("t2m",))
            >>> right = PanelSpec("polar", Viewport("EPSG:3413"), layers=("t2m",))
            >>> left.view.crs, right.view.crs, left.layers == right.layers
            (3857, 'EPSG:3413', True)

            ```
        - A panel with no view named is a Web Mercator map, and a list of layer ids is stored as a tuple:
            ```python
            >>> from digitalearth.base.spec import PanelSpec
            >>> panel = PanelSpec("main", layers=["dem", "roads"])
            >>> panel.view.crs, panel.layers
            (3857, ('dem', 'roads'))

            ```
        - Furniture is anchored to the frame, wherever the map is panned:
            ```python
            >>> from digitalearth.base.spec import Furniture, PanelSpec
            >>> panel = PanelSpec("main", furniture=(Furniture("scale_bar"), Furniture("north_arrow")))
            >>> [(item.kind, item.anchor) for item in panel.furniture]
            [('scale_bar', 'bottom-left'), ('north_arrow', 'top-right')]

            ```
        - A bare string is refused rather than read as one layer id per letter:
            ```python
            >>> from digitalearth.base.spec import PanelSpec
            >>> PanelSpec("main", layers="t2m")
            Traceback (most recent call last):
                ...
            ValueError: PanelSpec layers must be a sequence of layer ids; got the string 't2m'

            ```
    """

    id: str
    view: Viewport | Camera = field(default_factory=Viewport)
    layers: tuple[str, ...] = ()
    title: str | None = None
    furniture: tuple[Furniture, ...] = ()

    def __post_init__(self) -> None:
        """Refuse a panel that could not be drawn or addressed.

        Raises:
            ValueError: as described on the class.
        """
        _identifier("PanelSpec", self.id)
        if not isinstance(self.view, (Viewport, Camera)):
            raise ValueError(
                f"PanelSpec view must be a Viewport or a Camera; got {type(self.view).__name__}"
            )
        if isinstance(self.layers, str):
            # A bare string is iterable, and tuple("t2m") would be three one-letter layer ids.
            raise ValueError(
                f"PanelSpec layers must be a sequence of layer ids; got the string {self.layers!r}"
            )
        layers = tuple(self.layers)
        for layer_id in layers:
            if not isinstance(layer_id, str) or not layer_id:
                raise ValueError(
                    f"PanelSpec layers must be non-empty layer ids; got {layer_id!r}"
                )
        repeated = sorted(
            {layer_id for layer_id in layers if layers.count(layer_id) > 1}
        )
        if repeated:
            raise ValueError(
                f"panel {self.id!r} lists layers {repeated} more than once"
            )
        object.__setattr__(self, "layers", layers)
        object.__setattr__(self, "title", _optional_title("PanelSpec", self.title))
        furniture = tuple(self.furniture)
        for item in furniture:
            if not isinstance(item, Furniture):
                raise ValueError(
                    f"PanelSpec furniture must be Furniture items; got {type(item).__name__}"
                )
        kinds_listed = [item.kind for item in furniture]
        repeated_kinds = sorted(
            {kind for kind in kinds_listed if kinds_listed.count(kind) > 1}
        )
        if repeated_kinds:
            # Two scale bars on one panel is a caller who added the same item twice, not a design: whichever is
            # drawn second would sit on top of the first, in the same corner.
            raise ValueError(
                f"panel {self.id!r} lists furniture {repeated_kinds} more than once"
            )
        object.__setattr__(self, "furniture", furniture)

    def bounds_of(
        self,
        extents: Mapping[str, Bounds | None],
        *,
        padding: float = 0.0,
    ) -> Bounds | None:
        """Return the region this panel's own layers cover, in the CRS the panel draws in.

        What a tier needs to frame a figure on its data, composed where both halves of the question are
        already held: *which* layers count is this panel's `layers`, and *which CRS* they have to meet in is
        its `view`. Neither is the figure's — a linked-view figure frames each panel on its own subset — and
        neither is the tier's, which can measure a layer's extent but not decide those two things.

        Nothing is computed here that :class:`~digitalearth.base.spec.bounds.Bounds` did not already do:
        :meth:`~digitalearth.base.spec.bounds.Bounds.to_crs` converts,
        :meth:`~digitalearth.base.spec.bounds.Bounds.union` merges and
        :meth:`~digitalearth.base.spec.bounds.Bounds.padded` grows. This is the order they go in.

        Args:
            extents: What each layer covers, by layer id, as the tier measured it — from the artists or
                elements it actually drew, in any CRS. It is read as *what is known* rather than as one
                entry per layer: a layer with no key, and a layer whose value is ``None``, are both skipped,
                because a text label carries a point and a graticule is computed from the CRS rather than
                covering anything. Ids this panel does not show are ignored.
            padding: Breathing room around the union, as a fraction of its own span — ``0.05`` leaves a 5%
                margin. The default leaves the frame exactly the rectangle the layers cover.

        Returns:
            The padded union, in the view's CRS, or ``None`` when no layer this panel shows had an extent to
            give — which a caller has to be able to tell from a frame that came out empty.

        Raises:
            TypeError: if `extents` is not a mapping, or if one of its values is neither a `Bounds` nor
                ``None`` — named with the layer id, because a figure has many layers and only one is wrong.
            ValueError: from `Bounds`, for two extents that cannot be made to meet — a view with no CRS
                cannot convert, so rectangles in two CRSs are refused rather than reinterpreted. And from
                :func:`~digitalearth.base.spec.bounds.check_padding`, for a `padding` that is not finite or
                is below :data:`~digitalearth.base.spec.bounds.MIN_PADDING`, which would turn the frame inside
                out:
                that one is raised **before** any `Bounds` exists, which is the point of checking it here —
                behind the union it was checked only on the branch where some layer had an extent, so the same
                bad call was a hard error on a figure with data and a silent ``None`` on one without.

        Examples:
            - Two layers, framed on the rectangle that holds both:
                ```python
                >>> from digitalearth.base.spec import Bounds, PanelSpec, Viewport
                >>> panel = PanelSpec("main", Viewport(3857), layers=("dem", "gauges"))
                >>> covers = {
                ...     "dem": Bounds(0.0, 0.0, 10.0, 10.0, crs=3857),
                ...     "gauges": Bounds(5.0, 20.0, 30.0, 40.0, crs=3857),
                ... }
                >>> panel.bounds_of(covers).as_bbox()
                [0.0, 0.0, 30.0, 40.0]

                ```
            - A layer measured in the data's CRS is converted into the panel's before it is merged:
                ```python
                >>> from digitalearth.base.spec import Bounds, PanelSpec, Viewport
                >>> panel = PanelSpec("main", Viewport(3857), layers=("here",))
                >>> framed = panel.bounds_of({"here": Bounds(0.0, 0.0, 1.0, 1.0, crs=4326)})
                >>> framed.crs, round(framed.xmax)
                (3857, 111319)

                ```
            - A panel whose layers measured nothing has no region to report:
                ```python
                >>> from digitalearth.base.spec import PanelSpec
                >>> PanelSpec("main", layers=("grid",)).bounds_of({}) is None
                True

                ```
        """
        if not isinstance(extents, Mapping):
            raise TypeError(
                f"bounds_of takes a mapping of layer id to Bounds; got {type(extents).__name__}"
            )
        # Before anything is measured, so the fraction is judged on its own. Behind the union it was checked
        # only by `padded`, on the branch where some layer had an extent — so the same bad call was a hard
        # error on a figure with data and a silent `None` on one without (review L2).
        check_padding(padding)
        target = self.view.crs
        total: Bounds | None = None
        for layer_id in self.layers:
            covered = extents.get(layer_id)
            if covered is None:
                continue
            if not isinstance(covered, Bounds):
                raise TypeError(
                    f"bounds_of needs a Bounds for layer {layer_id!r}; got "
                    f"{type(covered).__name__}"
                )
            # Converted before the merge, not after: `union` refuses two CRSs outright rather than
            # reinterpreting the numbers, which is the whole reason the panel is the one doing this.
            placed = covered if target is None else covered.to_crs(target)
            total = placed if total is None else total.union(placed)
        if total is None or not padding:
            return total
        return total.padded(padding)

    def to_dict(self) -> dict[str, Any]:
        """Return the plain-dict form a figure stores.

        Returns:
            ``id``, the view under ``viewport`` or ``camera`` — which names the kind of view without a separate type
            field — plus ``layers`` and ``title`` when set.

        Examples:
            - The view is stored under the key that names its kind:
                ```python
                >>> from digitalearth.base.spec import PanelSpec, Viewport
                >>> PanelSpec("main", Viewport(4326), layers=("dem",)).to_dict()
                {'id': 'main', 'viewport': {'crs': 4326}, 'layers': ['dem']}

                ```
            - A 3-D panel stores a camera, and its title:
                ```python
                >>> from digitalearth.base.spec import Camera, PanelSpec
                >>> stored = PanelSpec("3d", Camera((0.0, -10.0, 5.0)), title="Terrain").to_dict()
                >>> sorted(stored), stored["camera"]["position"]
                (['camera', 'id', 'title'], [0.0, -10.0, 5.0])

                ```
        """
        out: dict[str, Any] = {"id": plain_text(self.id)}
        if isinstance(self.view, Camera):
            out["camera"] = self.view.to_dict()
        else:
            out["viewport"] = self.view.to_dict()
        if self.layers:
            out["layers"] = [plain_text(layer_id) for layer_id in self.layers]
        if self.title is not None:
            out["title"] = plain_text(self.title)
        if self.furniture:
            out["furniture"] = [item.to_dict() for item in self.furniture]
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PanelSpec":
        """Rebuild a panel from its dict form.

        Args:
            data: A mapping as produced by :meth:`to_dict`.

        Returns:
            The panel, validated as the constructor validates it.

        Raises:
            TypeError: if `data` or its view is not a mapping, or `layers` is not a list, naming the field.
            ValueError: for a missing id, an unknown key, both or neither of `viewport` and `camera`, a view its own
                `from_dict` refuses, or a panel the constructor refuses. An error of either type from the stored view
                names where it sits: `PanelSpec.from_dict viewport: Viewport.from_dict needs a mapping; got int`.

        Examples:
            - A stored 3-D panel reads back with its camera:
                ```python
                >>> from digitalearth.base.spec import PanelSpec
                >>> panel = PanelSpec.from_dict({"id": "3d", "camera": {"position": [0, -10, 5]}})
                >>> panel.view.position
                (0.0, -10.0, 5.0)

                ```
            - A panel must say which kind of view it has:
                ```python
                >>> from digitalearth.base.spec import PanelSpec
                >>> PanelSpec.from_dict({"id": "main", "layers": ["dem"]})  # doctest: +ELLIPSIS
                Traceback (most recent call last):
                    ...
                ValueError: PanelSpec.from_dict needs exactly one of 'viewport' (a flat map) or 'camera' ...

                ```
        """
        refuse_unknown(
            "PanelSpec",
            data,
            ("id", "viewport", "camera", "layers", "title", "furniture"),
        )
        if ("viewport" in data) == ("camera" in data):
            raise ValueError(
                "PanelSpec.from_dict needs exactly one of 'viewport' (a flat map) or 'camera' (a 3-D scene); "
                f"got keys {sorted(data)}"
            )
        view: Viewport | Camera = (
            read_entry("PanelSpec", "camera", Camera.from_dict, data["camera"])
            if "camera" in data
            else read_entry(
                "PanelSpec", "viewport", Viewport.from_dict, data["viewport"]
            )
        )
        return cls(
            id=require("PanelSpec", data, "id"),
            view=view,
            layers=as_list("PanelSpec", "layers", data.get("layers", ())),
            title=data.get("title"),
            furniture=tuple(
                read_entry("PanelSpec", "furniture", Furniture.from_dict, item)
                for item in as_list("PanelSpec", "furniture", data.get("furniture", ()))
            ),
        )


@dataclass(frozen=True)
class FigureDiff:
    """What changed between two figures, sorted into the updates a renderer makes.

    Built by :meth:`FigureSpec.diff`. Every field is empty when nothing changed, and the diff is then falsy, so a
    renderer can skip an update with ``if not diff``.

    Attributes:
        added: Ids of layers only the new figure holds, in its draw order.
        removed: Ids of layers only the old figure holds, in its draw order.
        rebuilt: Ids of layers on both sides whose data changed — a new kind, source, elevation source or
            selection, or a source id that now points at a different `DataRef`. A renderer cannot restyle its way
            to other data, so these are drawn again from scratch.
        restyled: Ids of layers on both sides whose data is the same but whose symbology, filter, label or group
            changed. A layer that was rebuilt is not listed here as well.
        shown: Ids of layers on both sides that are drawn in the new figure and were not in the old one — by their
            own switch or their group's.
        hidden: Ids of layers on both sides that were drawn and no longer are.
        order: The new figure's full draw order when the layers on both sides changed their relative order;
            `None` otherwise. Added and removed layers alone are not a reorder.
        sources: Ids of sources added, removed, or pointing at a different `DataRef`, sorted.
        panels: Ids of panels whose view, layer list or title changed, or that exist on one side only — the new
            figure's panels first, in its order, then panels only the old figure had.
        figure: Whether the figure's own `size` or `title` changed.
        relabelled: Those of `restyled` whose symbology, filter and group are the same. Only the label differs, which
            is nothing a map draws.
        reguided: Those of `restyled` whose symbology differs only in its guides, with the same filter and group. What
            the layer draws is the same, and its colour key is not. The label may differ too.

    Examples:
        - Nothing changed between two figures built alike:
            ```python
            >>> from digitalearth.base.spec import FigureSpec, PanelSpec
            >>> diff = FigureSpec(panels=(PanelSpec("p"),)).diff(FigureSpec(panels=(PanelSpec("p"),)))
            >>> bool(diff), diff.added, diff.order
            (False, (), None)

            ```
        - A layer added on top of an existing one:
            ```python
            >>> from digitalearth.base.spec import FigureSpec, LayerSpec, LayerTree, PanelSpec
            >>> before = FigureSpec(
            ...     panels=(PanelSpec("p", layers=("a",)),), layers=LayerTree((LayerSpec("a", "text"),))
            ... )
            >>> after = FigureSpec(
            ...     panels=(PanelSpec("p", layers=("a", "b")),),
            ...     layers=LayerTree((LayerSpec("a", "text"), LayerSpec("b", "graticule"))),
            ... )
            >>> diff = before.diff(after)
            >>> diff.added, diff.panels, diff.order
            (('b',), ('p',), None)

            ```
        - A new label and a new colour key are restyles that leave what the layer draws alone:
            ```python
            >>> from dataclasses import replace
            >>> from digitalearth.base.spec import Encoding, FigureSpec, Guide, LayerSpec, LayerTree, PanelSpec
            >>> from digitalearth.base.spec import Symbology
            >>> ramp = Symbology(encodings={"color": Encoding.by_field("color", "pop")})
            >>> a, b = (LayerSpec(name, "points", symbology=ramp) for name in "ab")
            >>> before = FigureSpec(panels=(PanelSpec("p"),), layers=LayerTree((a, b)))
            >>> keyed = replace(b, symbology=ramp.with_guide(Guide(title="People")))
            >>> after = FigureSpec(panels=(PanelSpec("p"),), layers=LayerTree((replace(a, label="Towns"), keyed)))
            >>> diff = before.diff(after)
            >>> diff.restyled, diff.relabelled, diff.reguided
            (('a', 'b'), ('a',), ('b',))

            ```
    """

    added: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()
    rebuilt: tuple[str, ...] = ()
    restyled: tuple[str, ...] = ()
    shown: tuple[str, ...] = ()
    hidden: tuple[str, ...] = ()
    order: tuple[str, ...] | None = None
    sources: tuple[str, ...] = ()
    panels: tuple[str, ...] = ()
    figure: bool = False
    relabelled: tuple[str, ...] = ()
    reguided: tuple[str, ...] = ()

    def __bool__(self) -> bool:
        """Whether anything changed.

        Returns:
            `True` when any field reports a change.

        Examples:
            - An empty diff is falsy; one with a change is truthy:
                ```python
                >>> from digitalearth.base.spec import FigureDiff
                >>> bool(FigureDiff()), bool(FigureDiff(hidden=("roads",)))
                (False, True)

                ```
        """
        return self != FigureDiff()

    def steps(
        self,
        *,
        guides_rebuild: bool = True,
        order: Sequence[str] | None = None,
        clear_added: bool = False,
    ) -> tuple[tuple[str, str], ...]:
        """Return what a renderer does to its layers, one step after another.

        The renderers differ in three things, and there is an argument for each. With none of them given the steps
        are those of a renderer that draws the layers of one sort of change after those of another.

        Args:
            guides_rebuild: Whether a layer is drawn again when only its guides changed. `False` for a renderer that
                draws its colour keys apart from the layers.
            order: The new figure's draw order, its `layers.ids`, for a renderer that draws every layer in that order.
                `None` draws the rebuilt layers, then the restyled ones, then the added ones, each sort in draw order.
            clear_added: Whether an added layer is removed before it is drawn, for a renderer that may hold something
                under its id already.

        Returns:
            `(verb, layer id)` pairs: `"remove"` for each layer that is gone; `"remove"` and then `"draw"` for each
            layer to draw again, and `"draw"` for each added one; then `"show"` and `"hide"`. A layer with only
            another label takes no step. Where the layers lie over each other is no step either: `order` of the diff
            says whether that changed.

        Raises:
            ValueError: if `order` does not hold a layer that has to be drawn.

        Examples:
            - A layer that moved to other data is drawn again, before the one that is new:
                ```python
                >>> from digitalearth.base.spec import FigureDiff
                >>> diff = FigureDiff(added=("dem",), removed=("old",), rebuilt=("roads",), hidden=("roads",))
                >>> for step in diff.steps():
                ...     print(*step)
                remove old
                remove roads
                draw roads
                draw dem
                hide roads

                ```
            - In the order of the figure the new one comes first:
                ```python
                >>> from digitalearth.base.spec import FigureDiff
                >>> diff = FigureDiff(added=("dem",), rebuilt=("roads",))
                >>> diff.steps(order=("dem", "roads"), clear_added=True)
                (('remove', 'dem'), ('draw', 'dem'), ('remove', 'roads'), ('draw', 'roads'))

                ```
            - A colour key that changed is no reason to draw the layer for a renderer that draws keys apart:
                ```python
                >>> from digitalearth.base.spec import FigureDiff
                >>> diff = FigureDiff(restyled=("dem",), reguided=("dem",))
                >>> diff.steps(), diff.steps(guides_rebuild=False)
                ((('remove', 'dem'), ('draw', 'dem')), ())

                ```
        """
        alike = {*self.relabelled, *(() if guides_rebuild else self.reguided)}
        again = (*self.rebuilt, *(each for each in self.restyled if each not in alike))
        drawn = (*again, *self.added)
        if order is not None:
            missing = sorted(set(drawn) - set(order))
            if missing:
                raise ValueError(
                    f"FigureDiff.steps order does not hold {missing}, which have to be drawn; got {list(order)}"
                )
            to_draw = set(drawn)
            drawn = tuple(layer_id for layer_id in order if layer_id in to_draw)
        cleared = {*again, *(self.added if clear_added else ())}
        steps = [("remove", layer_id) for layer_id in self.removed]
        for layer_id in drawn:
            if layer_id in cleared:
                steps.append(("remove", layer_id))
            steps.append(("draw", layer_id))
        steps += [("show", layer_id) for layer_id in self.shown]
        steps += [("hide", layer_id) for layer_id in self.hidden]
        return tuple(steps)


@dataclass(frozen=True, eq=True)
class FigureSpec:
    """A whole figure, described with no renderer present.

    Attributes:
        panels: The panels, in reading order. At least one.
        sources: Source id -> :class:`~digitalearth.base.spec.dataref.DataRef`. Layers name their data by these ids,
            so several layers can draw one source without repeating its address.
        layers: Every layer in the figure, in draw order. A panel shows the ones it names.
        size: ``(width, height)`` of the whole figure, in the renderer's units, or ``None``.
        title: The figure's title, or ``None``.
        schema_version: The description's version. Only :data:`SCHEMA_VERSION`, as an `int`, is accepted.

    Raises:
        ValueError: for a schema version that is not :data:`SCHEMA_VERSION` as an `int` (`1.0` is refused), no
            panels, a panel that is not a `PanelSpec`, two panels sharing an id, a source id that is not a non-empty
            string or maps to something other than a `DataRef`, a layer tree that is
            not a `LayerTree`, a layer whose source or elevation source is not among the sources, a panel naming a
            layer that is not in the tree, a 3-D (`Camera`) panel showing a draped layer without the layer it
            drapes over, a size that is not two positive finite numbers (a boolean counts as
            neither), or a title that is not a string or ``None`` (a blank title is kept as ``None``).

    Examples:
        - One source, one layer, one panel:
            ```python
            >>> from digitalearth.base.spec import DataRef, FigureSpec, LayerSpec, LayerTree, PanelSpec, Viewport
            >>> fig = FigureSpec(
            ...     panels=(PanelSpec("main", Viewport(4326), layers=("dem",)),),
            ...     sources={"srtm": DataRef("data/dem.tif")},
            ...     layers=LayerTree((LayerSpec("dem", "raster", source_id="srtm"),)),
            ... )
            >>> [layer.id for layer in fig.layers_of("main")], fig.schema_version
            (['dem'], 1)

            ```
        - A panel may only show layers the figure holds:
            ```python
            >>> from digitalearth.base.spec import FigureSpec, PanelSpec
            >>> FigureSpec(panels=(PanelSpec("main", layers=("dem",)),))
            Traceback (most recent call last):
                ...
            ValueError: panel 'main' shows layers ['dem'] that are not in the figure; layers are []

            ```
        - The version is the integer, not a float equal to it:
            ```python
            >>> from digitalearth.base.spec import FigureSpec, PanelSpec
            >>> FigureSpec(panels=(PanelSpec("main"),), schema_version=1.0)
            Traceback (most recent call last):
                ...
            ValueError: FigureSpec schema_version 1.0 is not one this version of digitalearth reads; it reads 1

            ```
    """

    panels: tuple[PanelSpec, ...]
    sources: Mapping[str, DataRef] = field(default_factory=dict)
    layers: LayerTree = field(default_factory=LayerTree)
    size: tuple[float, float] | None = None
    title: str | None = None
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        """Refuse a figure whose parts do not refer to each other correctly.

        Raises:
            ValueError: as described on the class.
        """
        if not _is_known_version(self.schema_version):
            raise ValueError(
                f"FigureSpec schema_version {self.schema_version!r} is not one this version of digitalearth reads; "
                f"it reads {SCHEMA_VERSION}"
            )
        object.__setattr__(self, "panels", self._checked_panels(self.panels))
        object.__setattr__(
            self, "sources", FrozenDict(self._checked_sources(self.sources))
        )
        if not isinstance(self.layers, LayerTree):
            raise ValueError(
                f"FigureSpec layers must be a LayerTree; got {type(self.layers).__name__}"
            )
        for layer in self.layers:
            self._check_sources(layer, self.sources)
        self._check_panel_layers()
        object.__setattr__(self, "size", self._checked_size(self.size))
        object.__setattr__(self, "title", _optional_title("FigureSpec", self.title))

    def __reduce__(self) -> tuple[Any, tuple[Any, ...]]:
        """Pickle and copy by rebuilding through the constructor.

        Returns:
            ``(type(self), (panels, dict(sources), layers, size, title, schema_version))`` — the caller's
            subclass, not `FigureSpec` by name. Rebuilding from a plain dict goes through the same validation and
            freezing as any other construction.

        Examples:
            - A copy is equal to the original, and is a separate object:
                ```python
                >>> import copy
                >>> from digitalearth.base.spec import FigureSpec, PanelSpec
                >>> original = FigureSpec(panels=(PanelSpec("p"),))
                >>> clone = copy.deepcopy(original)
                >>> clone == original, clone is original
                (True, False)

                ```
        """
        return type(self), (
            self.panels,
            dict(self.sources),
            self.layers,
            self.size,
            self.title,
            self.schema_version,
        )

    def __hash__(self) -> int:
        """Hash by value, like every other type in the vocabulary.

        Returns:
            A hash over every field. `sources` is held as a read-only `FrozenDict`, which has no hash of its own, so
            it is hashed as its sorted items — hashed as held, it raises `unhashable type: 'FrozenDict'`, while
            `LayerTree`, `PanelSpec` and `Viewport` all hash.

        Raises:
            TypeError: if a part holds a value that is unhashable for its own reasons. A mapping is not among
                them wherever a layer's style puts one — a property or a channel's constant, however deeply
                nested — since `Symbology` and `Encoding` each hash one as its items; nor is a list or a
                numpy array, which the vocabulary stores as tuples.

        Examples:
            - Two figures built alike hash alike, so a figure can key a cache:
                ```python
                >>> from digitalearth.base.spec import DataRef, FigureSpec, PanelSpec
                >>> one = FigureSpec(panels=(PanelSpec("p"),), sources={"a": DataRef("a.tif")})
                >>> two = FigureSpec.from_dict(one.to_dict())
                >>> hash(one) == hash(two), len({one, two})
                (True, 1)

                ```
        """
        return hash(
            (
                self.panels,
                tuple(sorted(self.sources.items())),
                self.layers,
                self.size,
                self.title,
                self.schema_version,
            )
        )

    @staticmethod
    def _checked_panels(panels: Any) -> tuple[PanelSpec, ...]:
        """Return the panels as a tuple, refusing none, a non-panel, or two panels sharing an id.

        Args:
            panels: What the constructor was given.

        Returns:
            The panels, in order.

        Raises:
            ValueError: for an empty sequence, something that is not a `PanelSpec`, or a repeated id.
        """
        checked = tuple(panels)
        if not checked:
            raise ValueError("FigureSpec needs at least one panel")
        for panel in checked:
            if not isinstance(panel, PanelSpec):
                raise ValueError(
                    f"FigureSpec panels must be PanelSpec values; got {type(panel).__name__}"
                )
        ids = [panel.id for panel in checked]
        shared = sorted({panel_id for panel_id in ids if ids.count(panel_id) > 1})
        if shared:
            raise ValueError(
                f"FigureSpec panel ids must be unique; {shared} appear more than once"
            )
        return checked

    @staticmethod
    def _checked_sources(sources: Mapping[str, Any]) -> dict[str, DataRef]:
        """Return the sources as a dict, refusing an id that addresses nothing or a value that is not a `DataRef`.

        Args:
            sources: What the constructor was given.

        Returns:
            A fresh dict of the sources.

        Raises:
            ValueError: for a source id that is not a string or is empty, or a value
                that is not a `DataRef`.
        """
        checked = dict(sources)
        for source_id, ref in checked.items():
            _identifier("FigureSpec source", source_id)
            if not isinstance(ref, DataRef):
                raise ValueError(
                    f"source {source_id!r} must be a DataRef; got {type(ref).__name__}"
                )
        return checked

    def _check_panel_layers(self) -> None:
        """Refuse a panel that names a layer the figure does not have, or a 3-D panel missing a drape's surface.

        Raises:
            ValueError: naming the panel, the missing layers and the layers that exist; or, for a `Camera` panel,
                naming the draped layer and the surface it does not show. The tree already refuses a drape over a
                layer it lacks; a 3-D panel is held to the same rule over what it shows, because a renderer has
                nothing to drape the layer onto otherwise. A flat (`Viewport`) panel draws a draped layer flat,
                so it may show one without its surface.
        """
        for panel in self.panels:
            missing = [
                layer_id for layer_id in panel.layers if layer_id not in self.layers
            ]
            if missing:
                raise ValueError(
                    f"panel {panel.id!r} shows layers {missing} that are not in the figure; layers are "
                    f"{list(self.layers.ids)}"
                )
            if not isinstance(panel.view, Camera):
                continue
            for layer_id in panel.layers:
                surface = self.layers.get(layer_id).z_layer
                if surface is not None and surface not in panel.layers:
                    raise ValueError(
                        f"panel {panel.id!r} shows {layer_id!r}, draped over {surface!r}, without {surface!r}; a 3-D "
                        "panel needs the surface a layer takes its elevation from"
                    )

    @staticmethod
    def _checked_size(size: Any) -> tuple[float, float] | None:
        """Return the figure size as two floats, or ``None``.

        Args:
            size: What the constructor was given.

        Returns:
            ``(width, height)`` as floats, or ``None`` when unset.

        Raises:
            ValueError: for anything but two positive finite numbers — a string, a non-iterable, the wrong count,
                or a boolean, which counts as no number.
        """
        if size is None:
            return None
        if isinstance(size, (str, bytes)) or not hasattr(size, "__iter__"):
            raise ValueError(f"FigureSpec size must be (width, height); got {size!r}")
        # Numpy numbers count, as they do for every other number in the vocabulary: a size is often computed.
        dimensions = [positive_number(value) for value in size]
        if len(dimensions) == 2:
            width, height = dimensions
            if width is not None and height is not None:
                return width, height
        raise ValueError(
            f"FigureSpec size must be two positive finite numbers; got {size!r}"
        )

    @staticmethod
    def _check_sources(layer: LayerSpec, sources: Mapping[str, DataRef]) -> None:
        """Refuse a layer whose data or elevation names a source the figure does not have.

        Args:
            layer: The layer to check.
            sources: The figure's sources.

        Raises:
            ValueError: naming the layer, the missing source and the sources that exist.
        """
        wanted = [layer.source_id]
        if layer.z_source is not None and layer.z_layer is None:
            wanted.append(layer.z_source)
        for source_id in wanted:
            if source_id is not None and source_id not in sources:
                raise ValueError(
                    f"layer {layer.id!r} reads source {source_id!r}, which is not in the figure; sources are "
                    f"{sorted(sources)}"
                )

    def panel(self, panel_id: str) -> PanelSpec:
        """Return the panel with this id.

        Args:
            panel_id: The id to look up.

        Returns:
            The panel.

        Raises:
            KeyError: if no panel has that id, listing the ids that exist.

        Examples:
            - Look a panel up by id:
                ```python
                >>> from digitalearth.base.spec import FigureSpec, PanelSpec
                >>> FigureSpec(panels=(PanelSpec("a", title="Left"),)).panel("a").title
                'Left'

                ```
            - An id no panel has is named beside the ids that exist:
                ```python
                >>> from digitalearth.base.spec import FigureSpec, PanelSpec
                >>> FigureSpec(panels=(PanelSpec("a"),)).panel("b")
                Traceback (most recent call last):
                    ...
                KeyError: "no panel 'b' in this figure; panels are ['a']"

                ```
        """
        for panel in self.panels:
            if panel.id == panel_id:
                return panel
        raise KeyError(
            f"no panel {panel_id!r} in this figure; panels are {[panel.id for panel in self.panels]}"
        )

    def layers_of(self, panel_id: str) -> tuple[LayerSpec, ...]:
        """Return the layers a panel shows, in draw order.

        Args:
            panel_id: The panel.

        Returns:
            The panel's layers, ordered as the figure's tree orders them — so reordering the tree reorders every
            panel that shows those layers.

        Raises:
            KeyError: if no panel has that id.

        Examples:
            - A panel's layers follow the tree's order, not the order the panel listed them in:
                ```python
                >>> from digitalearth.base.spec import FigureSpec, LayerSpec, LayerTree, PanelSpec
                >>> tree = LayerTree((LayerSpec("base", "tiles"), LayerSpec("roads", "lines")))
                >>> fig = FigureSpec(panels=(PanelSpec("p", layers=("roads", "base")),), layers=tree)
                >>> [layer.id for layer in fig.layers_of("p")]
                ['base', 'roads']

                ```
        """
        shown = set(self.panel(panel_id).layers)
        return tuple(layer for layer in self.layers if layer.id in shown)

    def open_source(self, layer_id: str) -> Any:
        """Open the data a layer draws.

        Args:
            layer_id: The layer.

        Returns:
            What the layer's source opens to: a raster, a table, or the object a reference points at. `None` for a
            layer that names no source, such as a graticule. A source the layer only takes its elevation from is
            not opened.

        Raises:
            KeyError: if no layer has that id, listing the ids that exist.
            Exception: whatever opening the source raises, such as a `KeyError` for a reference to an object that is
                no longer registered.

        Examples:
            - The data of a layer, and a layer that draws from none:
                ```python
                >>> from digitalearth.base.spec import DataRef, FigureSpec, LayerSpec, LayerTree, PanelSpec
                >>> table = {"depth": [3.0, 7.5]}
                >>> layers = LayerTree((LayerSpec("wells", "points", source_id="t"), LayerSpec("grid", "graticule")))
                >>> sources = {"t": DataRef.to_object(table, name="open-source-example")}
                >>> figure = FigureSpec(panels=(PanelSpec("map"),), layers=layers, sources=sources)
                >>> figure.open_source("wells") is table, figure.open_source("grid")
                (True, None)

                ```
        """
        source_id = self.layers.get(layer_id).source_id
        return None if source_id is None else self.sources[source_id].open()

    # ------------------------------------------------------------------ edits (each returns a new figure)

    def _one_panel(self, edit: str) -> PanelSpec:
        """Return the panel of a figure that has one, which is the one an edit means.

        Args:
            edit: The method asking, for the message.

        Returns:
            The panel.

        Raises:
            ValueError: if the figure has several panels, naming them.
        """
        if len(self.panels) > 1:
            raise ValueError(
                f"FigureSpec.{edit} needs a figure with one panel; this one has "
                f"{[panel.id for panel in self.panels]}"
            )
        return self.panels[0]

    def _with_layers(
        self, edit: str, layers: LayerTree, sources: Mapping[str, DataRef]
    ) -> "FigureSpec":
        """Return this figure with other layers, its panel showing them and its sources cut back to theirs.

        Args:
            edit: The method asking, for a message.
            layers: The new layers.
            sources: What the sources are taken from.

        Returns:
            The new figure.

        Raises:
            ValueError: if the figure has several panels, or a layer reads a source that is not in `sources`.
        """
        panel = replace(self._one_panel(edit), layers=layers.ids)
        wanted: set[str | None] = set(layers.ids)
        for layer in layers:
            wanted.add(layer.source_id)
            if layer.z_layer is None:
                wanted.add(layer.z_source)
        kept = {key: ref for key, ref in sources.items() if key in wanted}
        return replace(self, panels=(panel,), layers=layers, sources=kept)

    def with_layers(
        self, layers: LayerTree, *, sources: Mapping[str, DataRef] | None = None
    ) -> "FigureSpec":
        """Return this figure with other layers, and with its panel and its sources in step.

        Args:
            layers: The new layers. The panel shows all of them, in this order.
            sources: What the sources are taken from. `None` means the sources this figure has.

        Returns:
            The new figure. It keeps a source while one of `layers` reads it, as its data or as its elevation, and a
            source filed under the id of one of `layers`. The view, the titles, the furniture and the size stay.

        Raises:
            ValueError: if `layers` is not a `LayerTree`, the figure has several panels, or a layer reads a source that
                is not there.

        Examples:
            - The source of a layer goes with its last reader:
                ```python
                >>> from digitalearth.base.spec import DataRef, FigureSpec, LayerSpec, LayerTree, PanelSpec
                >>> dem = LayerSpec("dem", "raster", source_id="srtm")
                >>> figure = FigureSpec(
                ...     panels=(PanelSpec("map", layers=("dem",)),),
                ...     layers=LayerTree((dem,)),
                ...     sources={"srtm": DataRef("dem.tif")},
                ... )
                >>> lines = figure.with_layers(LayerTree((LayerSpec("lines", "contour", source_id="srtm"),)))
                >>> lines.panels[0].layers, sorted(lines.sources)
                (('lines',), ['srtm'])
                >>> sorted(lines.with_layers(LayerTree()).sources)
                []

                ```
        """
        if not isinstance(layers, LayerTree):
            raise ValueError(
                f"FigureSpec.with_layers needs a LayerTree; got {type(layers).__name__}"
            )
        return self._with_layers(
            "with_layers", layers, self.sources if sources is None else sources
        )

    def with_layer(
        self, layer: LayerSpec, source: DataRef | None = None
    ) -> "FigureSpec":
        """Return this figure with one layer more, and its data when it brings some.

        Args:
            layer: The layer. It goes on top of its band, as :meth:`LayerTree.add
                <digitalearth.base.spec.layer.LayerTree.add>` puts it, and on the panel.
            source: The data the layer draws, filed under the layer's `source_id`. `None` for a layer that draws from
                no source, or from one this figure has.

        Returns:
            The new figure.

        Raises:
            ValueError: if `layer` is not a `LayerSpec`, or its id is taken; if `source` is given for a layer without a
                `source_id`, or under a key that is other data of this figure; if the layer reads a source, or takes
                its elevation from a layer, that is not there; or if the figure has several panels.

        Examples:
            - A layer and its data are added together, and removed together:
                ```python
                >>> from digitalearth.base.spec import DataRef, FigureSpec, LayerSpec, PanelSpec
                >>> empty = FigureSpec(panels=(PanelSpec("map"),))
                >>> figure = empty.with_layer(LayerSpec("dem", "raster", source_id="dem"), DataRef("dem.tif"))
                >>> figure.panels[0].layers, figure.sources["dem"].uri
                (('dem',), 'dem.tif')
                >>> figure.without_layer("dem") == empty
                True

                ```
        """
        layers = self.layers.add(layer)
        sources = dict(self.sources)
        if source is not None:
            key = layer.source_id
            if key is None:
                raise ValueError(
                    f"layer {layer.id!r} names no source_id, so there is no key to file its data under"
                )
            if sources.get(key, source) != source:
                raise ValueError(
                    f"source {key!r} is already in the figure and is other data; give layer {layer.id!r} a "
                    "source_id of its own"
                )
            sources[key] = source
        return self._with_layers("with_layer", layers, sources)

    def without_layer(self, layer_id: str) -> "FigureSpec":
        """Return this figure without one layer, and without the sources only that layer reads.

        Args:
            layer_id: The layer to remove.

        Returns:
            The new figure. What it keeps of the sources is as :meth:`with_layers` says.

        Raises:
            KeyError: if no layer has that id.
            ValueError: if another layer takes its elevation from this one, or the figure has several panels.

        Examples:
            - A source two layers read stays until both are gone:
                ```python
                >>> from digitalearth.base.spec import DataRef, FigureSpec, LayerSpec, PanelSpec
                >>> wells = DataRef("wells.geojson")
                >>> figure = FigureSpec(panels=(PanelSpec("map"),))
                >>> figure = figure.with_layer(LayerSpec("dots", "points", source_id="wells"), wells)
                >>> figure = figure.with_layer(LayerSpec("heat", "kde", source_id="wells"))
                >>> sorted(figure.without_layer("dots").sources)
                ['wells']
                >>> sorted(figure.without_layer("dots").without_layer("heat").sources)
                []

                ```
        """
        return self._with_layers(
            "without_layer", self.layers.remove(layer_id), self.sources
        )

    def with_view(self, view: Viewport | Camera) -> "FigureSpec":
        """Return this figure with its panel seen in another way.

        Args:
            view: A `Viewport` for a flat map, or a `Camera` for a 3-D scene.

        Returns:
            The new figure.

        Raises:
            ValueError: if `view` is neither, the figure has several panels, or `view` is a `Camera` and the panel
                shows a draped layer without the layer under it.

        Examples:
            - The same layers in another CRS:
                ```python
                >>> from digitalearth.base.spec import FigureSpec, PanelSpec, Viewport
                >>> FigureSpec(panels=(PanelSpec("map"),)).with_view(Viewport(4326)).panels[0].view.crs
                4326

                ```
        """
        return replace(self, panels=(replace(self._one_panel("with_view"), view=view),))

    def with_panel(
        self,
        *,
        title: str | None | EllipsisType = ...,
        furniture: Sequence[Furniture] | EllipsisType = ...,
    ) -> "FigureSpec":
        """Return this figure with another title or other furniture on its panel.

        Args:
            title: The panel's title; `None` takes it off. This is not the title of the figure.
            furniture: Everything fixed to the panel's frame, in place of what is there. An empty list takes it all
                off.

        Returns:
            The new figure. What is not named stays as it is.

        Raises:
            ValueError: for a title or furniture :class:`PanelSpec` refuses, or if the figure has several panels.
            TypeError: if `furniture` is not a sequence, such as `None`.

        Examples:
            - The title and the furniture are set apart from each other:
                ```python
                >>> from digitalearth.base.spec import FigureSpec, Furniture, PanelSpec
                >>> figure = FigureSpec(panels=(PanelSpec("map", title="Relief"),))
                >>> panel = figure.with_panel(furniture=[Furniture("scale_bar")]).panels[0]
                >>> panel.title, [item.kind for item in panel.furniture]
                ('Relief', ['scale_bar'])
                >>> figure.with_panel(title=None).panels[0].title is None
                True

                ```
        """
        panel = self._one_panel("with_panel")
        if title is not ...:
            panel = replace(panel, title=title)
        if furniture is not ...:
            panel = replace(panel, furniture=tuple(furniture))
        return replace(self, panels=(panel,))

    def diff(self, other: "FigureSpec") -> FigureDiff:
        """Return what turns this figure into `other`, sorted into the updates a renderer makes.

        Layers are matched by id. A layer on both sides is **rebuilt** when what it draws changed — its kind,
        source, elevation source or selection, or the `DataRef` behind its source id — and **restyled** when only
        its symbology, filter, label or group did. A new selection is a rebuild rather than a restyle: another band
        or time step is other pixels to read. Visibility is **effective** visibility
        (:meth:`LayerTree.is_visible <digitalearth.base.spec.layer.LayerTree.is_visible>`), so hiding a group
        reports every layer it hides, and a change of a layer's own `visible` is reported only there.

        Args:
            other: The figure to compare with.

        Returns:
            The changes, as a :class:`FigureDiff`.

        Raises:
            TypeError: if `other` is not a `FigureSpec`.

        Examples:
            - Hiding a group reports the layers it hides:
                ```python
                >>> from digitalearth.base.spec import FigureSpec, LayerSpec, LayerTree, PanelSpec
                >>> layers = (LayerSpec("s", "points", group="obs"), LayerSpec("t", "text"))
                >>> before = FigureSpec(panels=(PanelSpec("p", layers=("s", "t")),), layers=LayerTree(layers))
                >>> after = FigureSpec(
                ...     panels=(PanelSpec("p", layers=("s", "t")),),
                ...     layers=LayerTree(layers, hidden_groups=frozenset({"obs"})),
                ... )
                >>> before.diff(after).hidden
                ('s',)

                ```
            - Swapping two layers reports the whole new order:
                ```python
                >>> from digitalearth.base.spec import FigureSpec, LayerSpec, LayerTree, PanelSpec
                >>> a, b = LayerSpec("a", "text"), LayerSpec("b", "graticule")
                >>> panels = (PanelSpec("p", layers=("a", "b")),)
                >>> before = FigureSpec(panels=panels, layers=LayerTree((a, b)))
                >>> after = FigureSpec(panels=panels, layers=LayerTree((b, a)))
                >>> before.diff(after).order
                ('b', 'a')

                ```
        """
        if not isinstance(other, FigureSpec):
            raise TypeError(
                f"FigureSpec.diff needs a FigureSpec; got {type(other).__name__}"
            )
        old_ids, new_ids = self.layers.ids, other.layers.ids
        old_set, new_set = set(old_ids), set(new_ids)
        kept = tuple(layer_id for layer_id in new_ids if layer_id in old_set)
        changed_sources = tuple(
            sorted(
                source_id
                for source_id in set(self.sources) | set(other.sources)
                if self.sources.get(source_id) != other.sources.get(source_id)
            )
        )
        rebuilt, restyled, shown, hidden = _kept_layer_changes(
            self.layers, other.layers, kept, set(changed_sources)
        )
        relabelled, reguided = _restyles_that_draw_the_same(
            self.layers, other.layers, restyled
        )
        kept_set = set(kept)
        survivors_before = tuple(
            layer_id for layer_id in old_ids if layer_id in kept_set
        )
        return FigureDiff(
            added=tuple(layer_id for layer_id in new_ids if layer_id not in old_set),
            removed=tuple(layer_id for layer_id in old_ids if layer_id not in new_set),
            rebuilt=rebuilt,
            restyled=restyled,
            shown=shown,
            hidden=hidden,
            order=None if survivors_before == kept else new_ids,
            sources=changed_sources,
            panels=self._changed_panels(other),
            figure=(self.size, self.title) != (other.size, other.title),
            relabelled=relabelled,
            reguided=reguided,
        )

    def _changed_panels(self, other: "FigureSpec") -> tuple[str, ...]:
        """Return the ids of panels that differ between this figure and `other`.

        Args:
            other: The figure being compared with.

        Returns:
            Panels of `other` that are new or differ, in `other`'s order, then panels only this figure has.
        """
        old = {panel.id: panel for panel in self.panels}
        new_ids = {panel.id for panel in other.panels}
        changed = [panel.id for panel in other.panels if old.get(panel.id) != panel]
        gone = [panel.id for panel in self.panels if panel.id not in new_ids]
        return tuple(changed + gone)

    def to_dict(self) -> dict[str, Any]:
        """Return the plain-dict form of the whole figure.

        Returns:
            `schema_version` and `panels`, plus `sources`, `layers`, `size` and `title` when set. The free-form
            values — encoding constants, style properties, scale categories and schemes, selection axes — go
            through the JSON check as they are written, so a figure built from plain, finite Python numbers,
            strings, lists and dicts gives a dict `json.dumps` writes as is.

        Raises:
            TypeError: if a free-form value has no JSON form. A view's CRS is checked when the view is built, so
                it is not a reason this can fail.
            ValueError: if a source is an ``object:`` reference from :meth:`DataRef.to_object
                <digitalearth.base.spec.dataref.DataRef.to_object>`. It names an object in this process's memory,
                so a stored figure holding one would read back and then fail to open anywhere else. Building the
                figure in memory with one is fine; storing it is not.

        Examples:
            - The version is always written:
                ```python
                >>> from digitalearth.base.spec import FigureSpec, PanelSpec
                >>> FigureSpec(panels=(PanelSpec("main"),)).to_dict()
                {'schema_version': 1, 'panels': [{'id': 'main', 'viewport': {'crs': 3857}}]}

                ```
            - A figure survives a JSON round trip, with no renderer involved:
                ```python
                >>> import json
                >>> from digitalearth.base.spec import DataRef, FigureSpec, LayerSpec, LayerTree, PanelSpec, Viewport
                >>> fig = FigureSpec(
                ...     panels=(PanelSpec("main", Viewport(4326), layers=("dem",)),),
                ...     sources={"srtm": DataRef("data/dem.tif")},
                ...     layers=LayerTree((LayerSpec("dem", "raster", source_id="srtm"),)),
                ...     size=(8, 4),
                ... )
                >>> text = json.dumps(fig.to_dict(), allow_nan=False)
                >>> back = FigureSpec.from_dict(json.loads(text))
                >>> back == fig, back.size
                (True, (8.0, 4.0))

                ```
        """
        out: dict[str, Any] = {
            "schema_version": self.schema_version,
            "panels": [panel.to_dict() for panel in self.panels],
        }
        if self.sources:
            for source_id, ref in self.sources.items():
                if ref.uri.startswith(f"{OBJECT_SCHEME}:"):
                    raise ValueError(
                        f"source {source_id!r} is {ref.uri!r}, which only resolves in the process that registered "
                        "it, so FigureSpec.to_dict cannot store it. Save the data and reference it by path or URL"
                    )
            out["sources"] = {
                plain_text(source_id): ref.to_dict()
                for source_id, ref in self.sources.items()
            }
        if len(self.layers):
            out["layers"] = self.layers.to_dict()
        if self.size is not None:
            out["size"] = list(self.size)
        if self.title is not None:
            out["title"] = plain_text(self.title)
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "FigureSpec":
        """Rebuild a figure from its dict form.

        The version is read first: a figure written by a newer schema is refused by name before any of its fields is
        interpreted, since a field whose meaning changed would otherwise be read the old way without a word.

        Args:
            data: A mapping as produced by :meth:`to_dict`.

        Returns:
            The figure, validated as the constructor validates it.

        Raises:
            TypeError: if `data` is not a mapping, or a part is the wrong shape — a panel, the layer tree or
                `sources` that is not a mapping, or `panels` or `size` that is not a list — naming the field.
            ValueError: for a missing or unknown schema version, a missing panel list, an unknown key, a part its own
                `from_dict` refuses, or a figure the constructor refuses. An error of either type from a stored
                panel, source or layer tree names where the part sits — `panels[0]`, `sources['a']`, `layers` — and
                each nested read adds its own step, so the message is the path from the figure down to the broken
                entry.

        Examples:
            - A figure from a newer schema is refused before it is read:
                ```python
                >>> from digitalearth.base.spec import FigureSpec
                >>> FigureSpec.from_dict({"schema_version": 2, "panels": []})
                Traceback (most recent call last):
                    ...
                ValueError: FigureSpec.from_dict got schema_version 2; this version of digitalearth reads 1

                ```
            - A broken entry deep in the figure is named by its path:
                ```python
                >>> from digitalearth.base.spec import FigureSpec
                >>> stored = {"schema_version": 1, "panels": [{"id": "p", "viewport": {"crs": True}}]}
                >>> FigureSpec.from_dict(stored)  # doctest: +ELLIPSIS
                Traceback (most recent call last):
                    ...
                ValueError: FigureSpec.from_dict panels[0]: PanelSpec.from_dict viewport: Viewport needs a display ...

                ```
        """
        if not isinstance(data, Mapping):
            raise TypeError(
                f"FigureSpec.from_dict needs a mapping; got {type(data).__name__}"
            )
        version = require("FigureSpec", data, "schema_version")
        if not _is_known_version(version):
            raise ValueError(
                f"FigureSpec.from_dict got schema_version {version!r}; this version of digitalearth reads "
                f"{SCHEMA_VERSION}"
            )
        refuse_unknown(
            "FigureSpec",
            data,
            ("schema_version", "panels", "sources", "layers", "size", "title"),
        )
        size = data.get("size")
        layers = data.get("layers")
        return cls(
            panels=tuple(
                read_entry("FigureSpec", f"panels[{index}]", PanelSpec.from_dict, panel)
                for index, panel in enumerate(
                    as_list(
                        "FigureSpec", "panels", require("FigureSpec", data, "panels")
                    )
                )
            ),
            sources={
                source_id: read_entry(
                    "FigureSpec", f"sources[{source_id!r}]", DataRef.from_dict, ref
                )
                for source_id, ref in as_mapping(
                    "FigureSpec", "sources", data.get("sources", {})
                ).items()
            },
            layers=LayerTree()
            if layers is None
            else read_entry("FigureSpec", "layers", LayerTree.from_dict, layers),
            size=None if size is None else as_list("FigureSpec", "size", size),
            title=data.get("title"),
            schema_version=version,
        )


def _kept_layer_changes(
    old_tree: LayerTree,
    new_tree: LayerTree,
    kept: tuple[str, ...],
    changed_sources: set[str],
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """Sort the layers two figures share into rebuilt, restyled, shown and hidden.

    Args:
        old_tree: The old figure's layers.
        new_tree: The new figure's layers.
        kept: Ids on both sides, in the new figure's draw order.
        changed_sources: Ids of sources whose `DataRef` changed.

    Returns:
        ``(rebuilt, restyled, shown, hidden)``, each in the new figure's draw order.
    """
    old_layers = {layer.id: layer for layer in old_tree}
    new_layers = {layer.id: layer for layer in new_tree}
    rebuilt: list[str] = []
    restyled: list[str] = []
    shown: list[str] = []
    hidden: list[str] = []
    for layer_id in kept:
        old, new = old_layers[layer_id], new_layers[layer_id]
        if _draws_other_data(old, new, changed_sources):
            rebuilt.append(layer_id)
        elif _restyled(old, new):
            restyled.append(layer_id)
        was, now = old_tree.is_visible(layer_id), new_tree.is_visible(layer_id)
        if was != now:
            (shown if now else hidden).append(layer_id)
    return tuple(rebuilt), tuple(restyled), tuple(shown), tuple(hidden)


def _restyles_that_draw_the_same(
    old_tree: LayerTree, new_tree: LayerTree, restyled: tuple[str, ...]
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Find the restyled layers whose drawing is the same on both sides.

    Args:
        old_tree: The old figure's layers.
        new_tree: The new figure's layers.
        restyled: Ids of the layers whose look or label changed.

    Returns:
        `(relabelled, reguided)`, as :class:`FigureDiff` describes them, each in the order of `restyled`.
    """
    old_layers = {layer.id: layer for layer in old_tree}
    new_layers = {layer.id: layer for layer in new_tree}
    relabelled: list[str] = []
    reguided: list[str] = []
    for layer_id in restyled:
        old, new = old_layers[layer_id], new_layers[layer_id]
        if (old.symbology, old.filter, old.group) == (
            new.symbology,
            new.filter,
            new.group,
        ):
            relabelled.append(layer_id)
        elif (_unguided(old), old.filter, old.group) == (
            _unguided(new),
            new.filter,
            new.group,
        ):
            reguided.append(layer_id)
    return tuple(relabelled), tuple(reguided)


def _unguided(layer: LayerSpec) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return the look of a layer without the guides that explain it.

    Args:
        layer: The layer.

    Returns:
        Its encodings, none of them with a guide, and its style properties.
    """
    encodings = {
        channel: replace(encoding, guide=None)
        for channel, encoding in layer.symbology.encodings.items()
    }
    return encodings, dict(layer.symbology.props)


def _draws_other_data(
    old: LayerSpec, new: LayerSpec, changed_sources: set[str]
) -> bool:
    """Whether a layer kept across two figures now draws something a renderer has to read or build again.

    Args:
        old: The layer in the old figure.
        new: The layer with the same id in the new figure.
        changed_sources: Ids of sources whose `DataRef` changed between the figures.

    Returns:
        `True` for a new kind, source, elevation source or selection, or a source id whose data changed.
    """
    if (old.kind, old.source_id, old.z_source, old.selection) != (
        new.kind,
        new.source_id,
        new.z_source,
        new.selection,
    ):
        return True
    reads = {new.source_id, None if new.z_layer is not None else new.z_source}
    return bool(reads & changed_sources)


def _restyled(old: LayerSpec, new: LayerSpec) -> bool:
    """Whether a layer drawing the same data changed how it is presented.

    Args:
        old: The layer in the old figure.
        new: The layer with the same id in the new figure.

    Returns:
        `True` when its symbology, filter, label or group differ. `visible` is left out: it is reported as a
        visibility change.
    """
    return (old.symbology, old.filter, old.label, old.group) != (
        new.symbology,
        new.filter,
        new.label,
        new.group,
    )


def retarget_recipes(
    figure: FigureSpec,
    recipes: Mapping[str, Mapping[str, Any]],
    canonical: Mapping[str, str],
) -> FigureSpec:
    """Rewrite each layer's recorded recipe (``via``) to the drawing tier's own, for cross-tier replay.

    Engine-neutral: it only rewrites ``LayerSpec.symbology.props['via']`` on ``figure`` and imports no
    renderer. The static and interactive renderers call it with their own recipe tables (DE-24 / U-6), so the
    one loop lives here rather than being copied per tier.

    Args:
        figure: The figure to draw, as another tier (or this one) described it.
        recipes: The drawing tier's ``kind -> {via -> drawer}`` table. A ``via`` already in the kind's entry is
            left untouched, so a same-tier figure passes through unchanged.
        canonical: The drawing tier's plain ``via`` for each kind drawn more than one way. A single-recipe kind
            retargets to its sole recipe; a kind absent from this table keeps its foreign ``via`` and is
            refused downstream rather than drawn as a guess.

    Returns:
        The figure with foreign recipes retargeted; the same object when nothing needed changing.
    """
    tree = figure.layers
    changed = False
    for layer in figure.layers:
        kind_recipes = recipes.get(layer.kind)
        if not kind_recipes:
            continue
        via = layer.symbology.props.get("via")
        if via in kind_recipes:
            continue
        target = (
            next(iter(kind_recipes))
            if len(kind_recipes) == 1
            else canonical.get(layer.kind)
        )
        if target is None:
            continue
        props = {**dict(layer.symbology.props), "via": target}
        tree = tree.replace(
            replace(layer, symbology=replace(layer.symbology, props=props))
        )
        changed = True
    return replace(figure, layers=tree) if changed else figure
