"""How one layer looks, as a declared value instead of undeclared keyword soup.

`CLAUDE.md` states the position plainly: most styling kwargs *"are passed straight through ``**kwargs``"* and
are not handled in this repo. The static tier alone has **26** such keys — the flat members
:mod:`digitalearth.static.render.compat` folds into cleopatra's typed groups — and not one of them appears in
any signature. Three things follow, and all three are why this module exists:

* **Nothing can be discovered.** A caller cannot ask what a builder accepts, and neither can tooling.
* **A typo is not an error.** ``cmpa="viridis"`` is a silently ignored keyword and a map in the wrong colours.
  `IN-13` ("option validation with did-you-mean") is a task only because there is no schema to check against.
* **Every visual channel costs N × M.** Without :class:`~digitalearth.base.spec.encoding.Encoding`, each new
  channel is a new keyword on every builder on every tier.

Two pieces answer it. :class:`StyleSchema` **declares** the keys — each with the channel it drives, or none if
it is a static property — and :class:`Symbology` is what a declared style resolves *to*: the encodings for one
layer, plus the static properties that are not channels.

:meth:`StyleSchema.route` is the half that did not exist before. Today
:func:`digitalearth.static.render.compat.prepare_plot_kwargs` can only *reject* a keyword it has no home for;
routing means a flat public kwarg **finds** the channel that owns it, and only a genuinely homeless key is
reported back — with :meth:`StyleSchema.suggest` naming the nearest declared key, which is what turns a
silently-ignored typo into an answerable error.

Nothing here knows a renderer. Folding a `Symbology` into the flat form a particular engine wants is the
backend's job, and in the static tier there is exactly one place it happens.
"""

from collections.abc import Container, Mapping
from dataclasses import dataclass, field
from dataclasses import replace as with_fields
from difflib import get_close_matches
from typing import Any

import numpy as np

from digitalearth.base.spec._serial import (
    FrozenDict,
    as_mapping,
    frozen_value,
    hashable_value,
    plain_text,
    read_entry,
    refuse_unknown,
    to_json_value,
    travels_in_a_figure,
)
from digitalearth.base.spec.encoding import CHANNELS, Encoding, Guide

__all__ = [
    "GUIDE_KINDS",
    "GUIDE_KIND_KEY",
    "PORTABLE_VALUES",
    "StyleKey",
    "StyleSchema",
    "Symbology",
    "portable_constants",
]

#: The property a layer records the kind of its colour key under. Its value is one of :data:`GUIDE_KINDS`.
#:
#: It is a property and not a field of the :class:`~digitalearth.base.spec.encoding.Guide`, because a guide says what
#: any engine can draw, and not every engine has both kinds.
GUIDE_KIND_KEY: str = "guide_kind"

#: The kinds of colour key: a bar that shows a range, or a list of labelled swatches.
GUIDE_KINDS: tuple[str, ...] = ("colorbar", "legend")


@dataclass(frozen=True)
class StyleKey:
    """One declared style keyword: its name, what it does, and whether it drives a channel.

    Attributes:
        name: The public keyword, exactly as a caller writes it.
        doc: One line saying what it controls. This is the text a discovery surface shows, so it is part of
            the declaration rather than a comment beside it.
        channel: The visual channel the keyword sets, or ``None`` when it is a static property — a flag,
            a threshold, a nested kwargs dict — that varies with nothing.

    Raises:
        ValueError: if `channel` names something that is not a declared channel.

    Examples:
        - A keyword that drives a channel says which one:
            ```python
            >>> from digitalearth.base.spec import StyleKey
            >>> key = StyleKey("alpha", "Layer opacity, 0 transparent to 1 opaque.", channel="opacity")
            >>> key.name, key.channel
            ('alpha', 'opacity')

            ```
        - A static property declares no channel, and that is how routing tells the two apart:
            ```python
            >>> from digitalearth.base.spec import StyleKey
            >>> StyleKey("hillshade", "Shade the surface with relief.").channel is None
            True

            ```
    """

    name: str
    doc: str
    channel: str | None = None

    def __post_init__(self) -> None:
        """Refuse a key pointing at a channel that does not exist.

        Raises:
            ValueError: for an undeclared channel name.
        """
        if self.channel is not None and self.channel not in CHANNELS:
            raise ValueError(
                f"style key {self.name!r} names channel {self.channel!r}, which is not declared; "
                f"declared channels are {sorted(CHANNELS)}"
            )


@dataclass(frozen=True)
class Symbology:
    """The look of one layer: what drives each channel, plus the properties that drive nothing.

    Attributes:
        encodings: Channel name -> :class:`~digitalearth.base.spec.encoding.Encoding`. Each entry is stored
            under the channel it drives, so a renderer asks by channel rather than searching.
        props: Static style properties that are not visual channels — a contour level list, a hillshade flag,
            a legend kwargs dict. Declared, unlike the keyword soup they replace, but not resolved per datum. Every
            list in a value, however nested, is stored as a tuple.

    Raises:
        ValueError: if an encoding is filed under a channel it does not drive. That mismatch would make
            :meth:`encoding` answer with something that styles a different channel.

    Examples:
        - Constants, which is what plain styling keywords mean:
            ```python
            >>> from digitalearth.base.spec import Symbology
            >>> sym = Symbology.of(color="#f00", opacity=0.5)
            >>> sym.encoding("color").resolve()
            '#f00'

            ```
        - Defaults fill the gaps a caller left, and never overwrite what they set:
            ```python
            >>> from digitalearth.base.spec import Symbology
            >>> caller = Symbology.of(color="#f00")
            >>> theme = Symbology.of(color="#000", opacity=0.8)
            >>> merged = caller.merged_over(theme)
            >>> merged.encoding("color").resolve(), merged.encoding("opacity").resolve()
            ('#f00', 0.8)

            ```
    """

    encodings: Mapping[str, Encoding] = field(default_factory=dict)
    props: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Check every encoding is filed under its own channel, then freeze both mappings.

        The dataclass is frozen, but a plain ``dict`` field is not — a caller holding the dict it passed in
        could still re-key the symbology afterwards. Holding both as a read-only
        :class:`~digitalearth.base.spec._serial.FrozenDict` closes that at the **top level**, and still copies,
        pickles and converts under `dataclasses.asdict`. A mapping stored *inside* a property is a plain dict,
        so a caller who kept a reference to it can still write through it — and, since a property holding a
        mapping is hashed (review L5/N1), change this symbology's hash under whoever is holding it.

        Property values are stored in their canonical form: every list and tuple in them, however nested,
        becomes a tuple (see :func:`~digitalearth.base.spec._serial.frozen_value`). That copies a caller's list —
        appending to it afterwards no longer changes the symbology — and it is what lets a symbology written with
        `to_dict`, where tuples become JSON lists, read back equal and hashable. A numpy array is stored as nested
        tuples too, and a dict is rebuilt with each of its values frozen the same way — so the mapping stored is
        never the mapping passed. Any other value, a custom object say, is held as given.

        Raises:
            ValueError: if a key does not match its encoding's channel.
        """
        for key, encoding in dict(self.encodings).items():
            if encoding.channel != key:
                raise ValueError(
                    f"encoding filed under {key!r} drives channel {encoding.channel!r}; "
                    "a Symbology stores each encoding under the channel it drives"
                )
        object.__setattr__(self, "encodings", FrozenDict(dict(self.encodings)))
        object.__setattr__(
            self,
            "props",
            FrozenDict(
                {key: frozen_value(value) for key, value in dict(self.props).items()}
            ),
        )

    def __reduce__(self) -> tuple[Any, tuple[Any, ...]]:
        """Pickle and copy by rebuilding through the constructor.

        Returns:
            ``(type(self), (dict(encodings), dict(props)))`` — the caller's subclass, not `Symbology` by name.

            Rebuilding from plain dicts goes through the same validation and freezing as any other construction.

        Examples:
            - A copy is equal to the original, and is a separate object:
                ```python
                >>> import copy
                >>> from digitalearth.base.spec import Symbology
                >>> original = Symbology.of(color="#f00").with_props(levels=(1, 2))
                >>> clone = copy.deepcopy(original)
                >>> clone == original, clone is original
                (True, False)

                ```
        """
        return type(self), (dict(self.encodings), dict(self.props))

    def __hash__(self) -> int:
        """Hash by the channels driven and the properties set, so a style can key a cache.

        Returns:
            A hash over the encodings and the properties. `Bounds`, `Scale`, `Selection` and `Encoding` all
            hash; a symbology that did not would be the odd one out the moment the data tier wants to key a set
            or a cache on a layer's style.

        Raises:
            TypeError: if any value in it is itself unhashable — and that alone. Neither a list nor a dict is
                among them: a list is stored as a tuple, so ``Symbology.of(color=[1, 0, 0])`` hashes, and a
                mapping is hashed as its items in key order wherever it sits — which is what every tier
                needs, since each records one (MapLibre's ``paint``, the resolved HoloViews style, a tile
                preset). The mapping's *keys* need not compare with each other either: ordering them by
                `repr` where they do not is what keeps the sort from raising where the values are fine
                (review L6). Nor is a numpy array unhashable here, being stored as nested tuples of its
                elements.
        """
        return hash(
            (
                tuple(sorted(self.encodings.items(), key=lambda item: item[0])),
                hashable_value(dict(self.props)),
            )
        )

    # ------------------------------------------------------------------ builders

    @classmethod
    def of(cls, **channels: Any) -> "Symbology":
        """Build a symbology from constant channel values — the common, simple case.

        Args:
            **channels: Channel name -> constant, or an already-built
                :class:`~digitalearth.base.spec.encoding.Encoding` to use as is.

        Returns:
            The symbology.

        Raises:
            ValueError: if a name is not a declared channel.

        Examples:
            - A constant and a field-driven encoding side by side:
                ```python
                >>> from digitalearth.base.spec import Encoding, Symbology
                >>> sym = Symbology.of(opacity=0.5, color=Encoding.by_field("color", "class"))
                >>> sorted(sym.encodings)
                ['color', 'opacity']

                ```
        """
        encodings = {
            name: value
            if isinstance(value, Encoding)
            else Encoding.constant(name, value)
            for name, value in channels.items()
        }
        return cls(encodings=encodings)

    # ------------------------------------------------------------------ readers

    def encoding(self, channel: str) -> Encoding | None:
        """Return what drives one channel.

        Args:
            channel: The channel to look up.

        Returns:
            Its encoding, or ``None`` when the layer does not style that channel — which is the renderer's
            cue to use its own default rather than to raise.

        Examples:
            - Ask what drives a channel, then resolve it:
                ```python
                >>> from digitalearth.base.spec import Symbology
                >>> Symbology.of(color="#f00").encoding("color").resolve()
                '#f00'

                ```
            - An unstyled channel answers ``None``, so the renderer keeps its own default:
                ```python
                >>> from digitalearth.base.spec import Symbology
                >>> Symbology.of(color="#f00").encoding("width") is None
                True

                ```
        """
        return self.encodings.get(channel)

    def guide(self, channel: str = "color") -> Guide | None:
        """Return what explains one channel to the reader — the legend or colorbar asked for on it.

        The read side of :meth:`with_guide`, and the reason a guide lives on the encoding rather than beside
        it: a renderer asking "does this layer want a colour key, and what is it called?" asks the layer, so
        the answer moves, hides and disappears with it (DE-48, order 24).

        Args:
            channel: The channel whose guide is wanted. Defaults to ``"color"``, which is the channel a
                colorbar and a keyed legend both explain — the other channels have guides too, and none of
                them has a default worth guessing.

        Returns:
            The :class:`~digitalearth.base.spec.encoding.Guide` on that channel's encoding, or ``None`` —
            both when nothing drives the channel and when something does and nobody asked for a guide.
            The two are one answer on purpose: a renderer's question is whether to draw a key, and there is
            nothing to draw in either case.

        Examples:
            - A guide asked for on a channel is read back from it:
                ```python
                >>> from digitalearth.base.spec import Encoding, Guide, Symbology
                >>> sym = Symbology(encodings={"color": Encoding.by_field("color", "dem")})
                >>> sym.with_guide(Guide(title="Elevation (m)")).guide().title
                'Elevation (m)'

                ```
            - A channel nobody asked a guide of, and a channel nothing drives, both answer ``None``:
                ```python
                >>> from digitalearth.base.spec import Encoding, Symbology
                >>> sym = Symbology(encodings={"color": Encoding.by_field("color", "dem")})
                >>> sym.guide() is None, sym.guide("size") is None
                (True, True)

                ```
        """
        encoding = self.encodings.get(channel)
        return None if encoding is None else encoding.guide

    def guide_kind(self) -> str:
        """Return which kind of colour key this style asks for.

        Returns:
            The kind recorded under :data:`GUIDE_KIND_KEY` when it is one of :data:`GUIDE_KINDS`. Without one, the
            scale of the colour decides: `"legend"` for a categorical scale, whose values are names and not a range,
            and `"colorbar"` for any other scale and for a style with no scale at all.

        Examples:
            - The scale answers when no kind is recorded:
                ```python
                >>> from digitalearth.base.spec import Encoding, Scale, Symbology
                >>> classes = Scale.categorical(["a", "b"], ["#f00", "#00f"])
                >>> named = Symbology(encodings={"color": Encoding.by_field("color", "zone", scale=classes)})
                >>> ramp = Symbology(encodings={"color": Encoding.by_field("color", "dem")})
                >>> named.guide_kind(), ramp.guide_kind()
                ('legend', 'colorbar')

                ```
            - A recorded kind wins, and a recorded value that names no kind is passed over:
                ```python
                >>> from digitalearth.base.spec import Encoding, Symbology
                >>> from digitalearth.base.spec.style import GUIDE_KIND_KEY
                >>> ramp = Symbology(encodings={"color": Encoding.by_field("color", "dem")})
                >>> ramp.with_props(**{GUIDE_KIND_KEY: "legend"}).guide_kind()
                'legend'
                >>> ramp.with_props(**{GUIDE_KIND_KEY: "box"}).guide_kind()
                'colorbar'

                ```
        """
        recorded = self.props.get(GUIDE_KIND_KEY)
        if recorded in GUIDE_KINDS:
            return str(recorded)
        encoding = self.encoding("color")
        scale = None if encoding is None else encoding.scale
        return "legend" if scale is not None and scale.is_categorical else "colorbar"

    def merged_over(self, defaults: "Symbology") -> "Symbology":
        """Return this symbology laid over `defaults`, channel by channel and property by property.

        Args:
            defaults: The symbology to fall back to — a theme, a layer-kind default, a figure-wide style.

        Returns:
            A new symbology where this one wins every key it sets and `defaults` supplies the rest. Merging
            per key rather than per object is the point: a caller who names one colour must not lose the
            theme's opacity.

        Examples:
            - The caller's channel wins; the default's survives where the caller was silent:
                ```python
                >>> from digitalearth.base.spec import Symbology
                >>> Symbology.of(color="#f00").merged_over(Symbology.of(size=6)).encoding("size").resolve()
                6

                ```
        """
        encodings = dict(defaults.encodings)
        encodings.update(self.encodings)
        props = dict(defaults.props)
        props.update(self.props)
        return Symbology(encodings=encodings, props=props)

    def with_props(self, **props: Any) -> "Symbology":
        """Return a copy carrying extra static properties.

        Args:
            **props: The properties to add or replace.

        Returns:
            A new symbology; this one is unchanged.

        Examples:
            - Properties accumulate, and the original is untouched:
                ```python
                >>> from digitalearth.base.spec import Symbology
                >>> one = Symbology().with_props(scheme="quantiles")
                >>> both = one.with_props(k=7)
                >>> sorted(both.props), sorted(one.props)
                (['k', 'scheme'], ['scheme'])

                ```
            - Naming a property again replaces it:
                ```python
                >>> from digitalearth.base.spec import Symbology
                >>> Symbology().with_props(k=5).with_props(k=9).props["k"]
                9

                ```
        """
        merged = dict(self.props)
        merged.update(props)
        return Symbology(encodings=dict(self.encodings), props=merged)

    def with_guide(self, guide: Guide | None, *, channel: str = "color") -> "Symbology":
        """Return a copy whose `channel` encoding carries `guide`.

        **A guide explains an encoding**, so it is attached to one rather than held beside it. That is the
        whole of what order 24 changes: a colour key used to be figure decoration a tier drew when asked and
        then forgot — keyed by position on the static tier, a `show=` toggle on the most recent layer on the
        interactive one — so it could not move with its layer, could not go away with it, and could not be
        written into a figure and read back. Attached here it does all three for free, because the layer's
        `Symbology` is already what travels.

        Args:
            guide: What to say about the channel, or ``None`` to attach nothing — which is how a guide is
                taken off again, and why this does not raise for it: a channel nothing drives carries no
                guide, so asking for the one there to come off is already true.
            channel: The channel being explained. Defaults to ``"color"``.

        Returns:
            A new symbology; this one is unchanged, as every `Symbology` writer here is. For ``None`` on a
            channel nothing drives, an equal one — the detach is a no-op rather than a refusal.

        Raises:
            ValueError: when nothing drives `channel` **and** a guide is being attached to it. A key over a
                colour nothing varies would have no values to label and no scale to sample, so the tiers
                raise rather than draw an empty box — the message names the channels that *are* driven,
                since the usual cause is asking for a key on a layer whose colour is one flat constant.

        Examples:
            - Attached to the colour a field drives, and read back off the layer:
                ```python
                >>> from digitalearth.base.spec import Encoding, Guide, Symbology
                >>> sym = Symbology(encodings={"color": Encoding.by_field("color", "pop")})
                >>> sym.with_guide(Guide(title="People", anchor="bottom-right")).guide().anchor
                'bottom-right'

                ```
            - ``None`` takes it off again, so a caller does not have to rebuild the encoding to drop a key:
                ```python
                >>> from digitalearth.base.spec import Encoding, Guide, Symbology
                >>> sym = Symbology(encodings={"color": Encoding.by_field("color", "pop")})
                >>> sym.with_guide(Guide(title="People")).with_guide(None).guide() is None
                True

                ```
            - A channel nothing drives is refused, and the message says what the layer does drive:
                ```python
                >>> from digitalearth.base.spec import Encoding, Guide, Symbology
                >>> Symbology.of(size=6).with_guide(Guide())  # doctest: +ELLIPSIS
                Traceback (most recent call last):
                    ...
                ValueError: nothing drives the 'color' channel ...; the channels it does drive are ['size']

                ```
            - Taking a guide off that same channel is not, because there is none there to refuse:
                ```python
                >>> from digitalearth.base.spec import Symbology
                >>> flat = Symbology.of(size=6)
                >>> flat.with_guide(None) == flat
                True

                ```
        """
        encoding = self.encodings.get(channel)
        if encoding is None:
            if guide is None:
                # Detaching what is not there is not an error. The refusal below is about the *guide* — it
                # would have no values to label and no scale to sample — and so has nothing to say when
                # there is no guide to attach; applied to `None` as well it refused the one call that
                # cannot go wrong, and contradicted this method's own `Args` entry (review L1).
                return Symbology(encodings=dict(self.encodings), props=dict(self.props))
            raise ValueError(
                f"nothing drives the {channel!r} channel of this layer, so there is no encoding for a "
                f"guide to explain; the channels it does drive are {sorted(self.encodings)}"
            )
        encodings = dict(self.encodings)
        encodings[channel] = with_fields(encoding, guide=guide)
        return Symbology(encodings=encodings, props=dict(self.props))

    # ------------------------------------------------------------------ serialisation

    def to_dict(self) -> dict[str, Any]:
        """Return the plain-dict form a figure stores.

        Returns:
            ``encodings`` (channel -> encoding dict) and ``props``, each omitted when empty — so a layer with no
            styling stores an empty dict.

        Raises:
            TypeError: if a property, an encoding's constant, or the scheme or a category of an encoding's scale
                has no JSON form.

        Examples:
            - Encodings are stored under the channel they drive:
                ```python
                >>> from digitalearth.base.spec import Symbology
                >>> Symbology.of(color="#f00").to_dict()
                {'encodings': {'color': {'channel': 'color', 'value': '#f00'}}}

                ```
            - No styling at all is an empty dict:
                ```python
                >>> from digitalearth.base.spec import Symbology
                >>> Symbology().to_dict()
                {}

                ```
        """
        out: dict[str, Any] = {}
        if self.encodings:
            out["encodings"] = {
                plain_text(channel): encoding.to_dict()
                for channel, encoding in self.encodings.items()
            }
        if self.props:
            out["props"] = to_json_value(dict(self.props), "Symbology.props")
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Symbology":
        """Rebuild a symbology from its dict form.

        Args:
            data: A mapping as produced by :meth:`to_dict`.

        Returns:
            The symbology, with every encoding checked against the channel it is filed under.

        Raises:
            TypeError: if `data`, `encodings`, `props` or a stored encoding is not a mapping, naming the field.
            ValueError: for an unknown key, an encoding `Encoding.from_dict` refuses — an undeclared channel, say —
                or an encoding filed under a channel it does not drive. An error of either type from a stored
                encoding names where it sits:
                `Symbology.from_dict encodings['color']: Encoding.from_dict needs a mapping; got int`. The
                misfiled-channel refusal comes from the constructor, and carries no path.

        Examples:
            - A stored style reads back channel by channel:
                ```python
                >>> from digitalearth.base.spec import Symbology
                >>> stored = {"encodings": {"opacity": {"channel": "opacity", "value": 0.4}}, "props": {"k": 5}}
                >>> sym = Symbology.from_dict(stored)
                >>> sym.encoding("opacity").resolve(), sym.props["k"]
                (0.4, 5)

                ```
            - An encoding filed under a channel it does not drive is refused:
                ```python
                >>> from digitalearth.base.spec import Symbology
                >>> misfiled = {"encodings": {"color": {"channel": "opacity", "value": 0.4}}}
                >>> Symbology.from_dict(misfiled)  # doctest: +ELLIPSIS
                Traceback (most recent call last):
                    ...
                ValueError: encoding filed under 'color' drives channel 'opacity'; ...

                ```
        """
        refuse_unknown("Symbology", data, ("encodings", "props"))
        return cls(
            encodings={
                channel: read_entry(
                    "Symbology", f"encodings[{channel!r}]", Encoding.from_dict, encoding
                )
                for channel, encoding in as_mapping(
                    "Symbology", "encodings", data.get("encodings", {})
                ).items()
            },
            props=as_mapping("Symbology", "props", data.get("props", {})),
        )


#: The value types one channel may portably carry as a constant.
#:
#: What a caller writes for a channel is a number, a colour string or a flag. Everything else a tier keeps in
#: its own style bucket is that engine's machinery — a MapLibre paint expression such as
#: ``("step", ("get", "pop"), "#440154", "#fde725")``, a per-class colormap list, a Datashader reduction, a
#: tile provider — and it means nothing to another engine, so claiming it as a portable constant would
#: describe the layer wrongly rather than describe it at all.
#:
#: Restricting the lift to a scalar also keeps a container out of the figure — but it is the **second** line
#: of that defence and not the first, which is worth saying plainly so nobody reads this tuple as the thing
#: standing between a figure and an API key. An ``xyzservices.TileProvider`` **is** a mapping and one of its
#: values is the caller's key; since `ec56fb6e`/`0ee874c6`,
#: :func:`~digitalearth.base.spec._serial.travels_in_a_figure` refuses it at the shared gate, by
#: ``type(item) is dict`` rather than by ``isinstance``, so a `dict` subclass never reaches a description at
#: all (pinned by `tests/base/test_serialisation.py`). What this tuple adds is the narrower question — is
#: this one *channel's* constant — which is what also refuses a palette list and an engine expression
#: (review R2-N5).
#:
#: ``np.generic`` is every numpy *scalar* and no array, so the family answers as one. Without it the tuple
#: was a per-type accident (`R-L9`): ``np.float64`` subclasses `float` and lifted, while ``np.int64``,
#: ``np.bool_``, ``np.float32`` and ``np.uint8`` subclass nothing here, so a tier that recorded a numpy
#: number or flag published no channel at all and its layer crossed unstyled. Membership is not the whole
#: gate — :func:`~digitalearth.base.spec._serial.travels_in_a_figure` is, and it is what still refuses
#: ``datetime64``, a non-finite number and anything else no figure can be written with.
PORTABLE_VALUES: tuple[type, ...] = (bool, int, float, str, np.generic)


def portable_constants(
    flat: Mapping[str, Any], channels: Mapping[str, str]
) -> dict[str, Encoding]:
    """Lift a tier's own flat style values onto the declared channels they drive.

    The half of :meth:`StyleSchema.route` a backend needs when it has *already* resolved a caller's keywords
    into its engine's own spelling and wants the portable reading of them as well. A tier keeps recording
    what its renderer rebuilds from — MapLibre's ``paint``, HoloViews' resolved options — and calls this to
    say the same thing a second time in the vocabulary every other tier can read.

    Args:
        flat: The tier's own style values, keyed the way that engine spells them.
        channels: Which declared channel each of those keys drives. Keys absent from it are the engine's own
            business and are passed over; a key that drives no channel simply has no row.

    Returns:
        Channel name -> a constant :class:`~digitalearth.base.spec.encoding.Encoding`, for the keys that both
        name a channel and carry a value a channel can portably hold (see :data:`PORTABLE_VALUES`). A
        ``None`` is a caller declining a key rather than binding one, so it lifts nothing — the same reading
        :meth:`StyleSchema.route` gives it.

    Examples:
        - A tier lifts its own spelling onto the channel, and keeps the spelling:
            ```python
            >>> from digitalearth.base.spec.style import portable_constants
            >>> lifted = portable_constants({"circle-radius": 7.0}, {"circle-radius": "size"})
            >>> sorted(lifted), lifted["size"].resolve()
            (['size'], 7.0)

            ```
        - An engine's compiled expression is not a style value, so nothing is claimed for that channel:
            ```python
            >>> from digitalearth.base.spec.style import portable_constants
            >>> paint = {"fill-color": ("step", ("get", "pop"), "#440154", "#fde725")}
            >>> portable_constants(paint, {"fill-color": "color"})
            {}

            ```
    """
    lifted: dict[str, Encoding] = {}
    for keyword, value in flat.items():
        channel = channels.get(keyword)
        if channel is None or value is None:
            continue
        if not isinstance(value, PORTABLE_VALUES):
            continue
        if not travels_in_a_figure(value):
            # The two gates ask different questions and neither subsumes the other. `PORTABLE_VALUES` asks
            # whether this is one channel's constant at all, which is what refuses a palette and a tile
            # provider; the shared rule asks whether a figure can be written with it, which is what refuses
            # NaN, the infinities and `datetime64`. Lifting one of those would turn a drawable layer into a
            # figure `Symbology.to_dict` refuses outright — and asking the rule rather than re-deriving it
            # here is what keeps this module and `travels_in_a_figure` from drifting apart again (`R-L9`).
            continue
        lifted[channel] = Encoding.constant(channel, value)
    return lifted


def asked_constants(
    flat: Mapping[str, Any],
    channels: Mapping[str, str],
    asked: Container[str],
) -> dict[str, Encoding]:
    """Lift onto their channels only the style keys a caller actually named.

    :func:`portable_constants` with the one filter both 2-D tiers need. A builder resolves its defaults before
    it records anything, so the recorded style cannot tell an ask from a default on its own; publishing it
    wholesale made an unstyled layer claim one tier's defaults as the caller's own intent and repaint itself
    when the figure was carried elsewhere (review R-H2).

    What was asked for is **recorded at the builder** — :class:`~digitalearth.base.ask.Ask`, read back with
    :func:`~digitalearth.base.ask.asked_style` — rather than reconstructed here by subtracting tables of
    measured defaults. Those tables could not tell a caller who asked for exactly their tier's default from
    one who asked for nothing, and no row was tied to the default it mirrored; the record can, and a builder
    that records nothing publishes nothing, which under-describes a layer rather than mis-describing it
    (#334).

    Args:
        flat: The tier's own style values, keyed the way that engine spells them.
        channels: Which declared channel each of those keys drives.
        asked: The keys this layer's caller named, in that same spelling.

    Returns:
        Channel name -> a constant :class:`~digitalearth.base.spec.encoding.Encoding`, for the keys that were
        asked for, name a channel, and carry a value a channel can portably hold.

    Examples:
        - One value, one builder, and the only thing that decides whether it publishes:
            ```python
            >>> from digitalearth.base.spec.style import asked_constants
            >>> channels = {"circle-radius": "size"}
            >>> asked_constants({"circle-radius": 5.0}, channels, frozenset())
            {}
            >>> asked_constants({"circle-radius": 5.0}, channels, {"circle-radius"})["size"].resolve()
            5.0

            ```
        - A key nobody named is passed over even though the tier recorded a value under it:
            ```python
            >>> from digitalearth.base.spec.style import asked_constants
            >>> paint = {"line-width": 2.0, "line-color": "#ff0000"}
            >>> channels = {"line-width": "width", "line-color": "color"}
            >>> sorted(asked_constants(paint, channels, {"line-color"}))
            ['color']

            ```
    """
    return portable_constants(
        {key: value for key, value in flat.items() if key in asked}, channels
    )


@dataclass(frozen=True)
class StyleSchema:
    """The declared style keywords of one builder surface, and the routing they enable.

    Attributes:
        keys: Keyword name -> :class:`StyleKey`.

    Examples:
        - A declared channel keyword becomes an encoding; a declared property becomes a property; an
          undeclared keyword is handed back rather than swallowed:
            ```python
            >>> from digitalearth.base.spec import StyleKey, StyleSchema
            >>> schema = StyleSchema.of(
            ...     StyleKey("alpha", "Opacity.", channel="opacity"),
            ...     StyleKey("hillshade", "Shade the surface."),
            ... )
            >>> sym, leftover = schema.route({"alpha": 0.5, "hillshade": True, "cmpa": "viridis"})
            >>> sym.encoding("opacity").resolve(), dict(sym.props), leftover
            (0.5, {'hillshade': True}, {'cmpa': 'viridis'})

            ```
        - And the nearest declared name is available for the error a caller should get:
            ```python
            >>> from digitalearth.base.spec import StyleKey, StyleSchema
            >>> StyleSchema.of(StyleKey("hillshade", "Shade the surface.")).suggest("hillshde")
            'hillshade'

            ```
    """

    keys: Mapping[str, StyleKey] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Freeze the table, so a schema handed around cannot be extended behind a caller's back."""
        object.__setattr__(self, "keys", FrozenDict(dict(self.keys)))

    def __reduce__(self) -> tuple[Any, tuple[Any, ...]]:
        """Pickle and copy by rebuilding through the constructor.

        Returns:
            ``(type(self), (dict(keys),))`` — the caller's subclass, not `StyleSchema` by name. Rebuilding from a
            plain dict goes through the same freezing as any other construction.

        Examples:
            - A copy is equal to the original, and is a separate object:
                ```python
                >>> import copy
                >>> from digitalearth.base.spec import StyleKey, StyleSchema
                >>> original = StyleSchema.of(StyleKey("cmap", "Colormap name."))
                >>> clone = copy.deepcopy(original)
                >>> clone == original, clone is original
                (True, False)

                ```
        """
        return type(self), (dict(self.keys),)

    @classmethod
    def of(cls, *keys: StyleKey) -> "StyleSchema":
        """Build a schema from its keys.

        Args:
            *keys: The declared keywords.

        Returns:
            The schema.

        Raises:
            ValueError: if a name is declared twice — two rows for one keyword means one of them is dead, and
                which one wins would depend on argument order.

        Examples:
            - Declare a surface, then ask what it accepts and what a keyword controls:
                ```python
                >>> from digitalearth.base.spec import StyleKey, StyleSchema
                >>> schema = StyleSchema.of(
                ...     StyleKey("alpha", "Layer opacity.", channel="opacity"),
                ...     StyleKey("levels", "Contour levels."),
                ... )
                >>> schema.names()
                ('alpha', 'levels')
                >>> schema.keys["levels"].doc
                'Contour levels.'

                ```
            - Declaring one name twice is refused, because one of the two rows would be dead:
                ```python
                >>> from digitalearth.base.spec import StyleKey, StyleSchema
                >>> StyleSchema.of(StyleKey("alpha", "One."), StyleKey("alpha", "Two."))
                Traceback (most recent call last):
                    ...
                ValueError: style key 'alpha' is declared twice

                ```
        """
        table: dict[str, StyleKey] = {}
        driving: dict[str, str] = {}
        for key in keys:
            if key.name in table:
                raise ValueError(f"style key {key.name!r} is declared twice")
            if key.channel is not None:
                if key.channel in driving:
                    # route() writes encodings[key.channel], so a second keyword on one channel would
                    # overwrite the first in whatever order the caller's kwargs happened to iterate.
                    raise ValueError(
                        f"style keys {driving[key.channel]!r} and {key.name!r} both drive the "
                        f"{key.channel!r} channel; only one may, or routing would silently drop one"
                    )
                driving[key.channel] = key.name
            table[key.name] = key
        return cls(keys=table)

    def names(self) -> tuple[str, ...]:
        """Return every declared keyword, sorted.

        Returns:
            The names a caller may pass — the answer to "what does this builder accept?" that did not exist
            before.

        Examples:
            - The declared keywords, sorted:
                ```python
                >>> from digitalearth.base.spec import StyleKey, StyleSchema
                >>> schema = StyleSchema.of(StyleKey("levels", "Contour levels."), StyleKey("k", "Classes."))
                >>> schema.names()
                ('k', 'levels')

                ```
            - Which is enough to spot a keyword the surface does not accept:
                ```python
                >>> from digitalearth.base.spec import StyleKey, StyleSchema
                >>> schema = StyleSchema.of(StyleKey("hillshade", "Shade the surface."))
                >>> [name for name in ("hillshade", "cmpa") if name not in schema.names()]
                ['cmpa']

                ```
        """
        return tuple(sorted(self.keys))

    def channels(self) -> tuple[str, ...]:
        """Return the channels this surface can drive, sorted.

        Returns:
            The distinct channel names its keys point at.

        Examples:
            - Only the keys that drive a channel are counted:
                ```python
                >>> from digitalearth.base.spec import StyleKey, StyleSchema
                >>> schema = StyleSchema.of(
                ...     StyleKey("alpha", "Layer opacity.", channel="opacity"),
                ...     StyleKey("size", "Marker size.", channel="size"),
                ...     StyleKey("hillshade", "Shade the surface."),
                ... )
                >>> schema.channels()
                ('opacity', 'size')

                ```
            - A surface of static properties alone drives nothing:
                ```python
                >>> from digitalearth.base.spec import StyleKey, StyleSchema
                >>> StyleSchema.of(StyleKey("levels", "Contour levels.")).channels()
                ()

                ```
        """
        return tuple(sorted({key.channel for key in self.keys.values() if key.channel}))

    def route(self, flat: Mapping[str, Any]) -> tuple[Symbology, dict[str, Any]]:
        """Split flat keyword arguments into a declared symbology and whatever is left over.

        Args:
            flat: The caller's keyword dict. Not mutated.

        Returns:
            A ``(symbology, leftover)`` pair. A keyword declared with a channel becomes a constant
            :class:`~digitalearth.base.spec.encoding.Encoding` on it; a keyword declared without one becomes
            a static property; anything undeclared is returned in `leftover`.

            Leftovers are **returned, not raised**: this surface is not the only thing a builder's kwargs
            feed (the glyph constructor takes its own), so deciding that a key is homeless needs more
            knowledge than a schema has. :meth:`suggest` is what makes that decision answerable when a caller
            does reach it.

        Examples:
            - A ``None`` is a caller declining a key, so it routes nowhere rather than becoming a binding:
                ```python
                >>> from digitalearth.base.spec import StyleKey, StyleSchema
                >>> schema = StyleSchema.of(StyleKey("alpha", "Opacity.", channel="opacity"))
                >>> sym, leftover = schema.route({"alpha": None})
                >>> dict(sym.encodings), leftover
                ({}, {})

                ```
        """
        encodings: dict[str, Encoding] = {}
        props: dict[str, Any] = {}
        leftover: dict[str, Any] = {}
        for name, value in flat.items():
            key = self.keys.get(name)
            if key is None:
                leftover[name] = value
                continue
            if value is None:
                continue  # a caller declining a key, not a binding to None
            if key.channel is None:
                props[name] = value
            else:
                encodings[key.channel] = Encoding.constant(key.channel, value)
        return Symbology(encodings=encodings, props=props), leftover

    def suggest(self, name: str) -> str | None:
        """Return the declared keyword `name` was most likely meant to be.

        Args:
            name: The keyword a caller wrote.

        Returns:
            The closest declared name, or ``None`` when nothing is close enough to be worth guessing. A wrong
            guess is worse than none — it sends the caller to a key that was never their intent.

        Examples:
            - A near miss is named, which is what turns a silently ignored typo into an answerable error:
                ```python
                >>> from digitalearth.base.spec import StyleKey, StyleSchema
                >>> schema = StyleSchema.of(StyleKey("hillshade", "Shade the surface."))
                >>> schema.suggest("hillshde")
                'hillshade'

                ```
            - Something unlike every declared key is not guessed at:
                ```python
                >>> from digitalearth.base.spec import StyleKey, StyleSchema
                >>> StyleSchema.of(StyleKey("hillshade", "Shade the surface.")).suggest("zzzzzz") is None
                True

                ```
        """
        matches = get_close_matches(name, self.keys, n=1, cutoff=0.7)
        return matches[0] if matches else None
