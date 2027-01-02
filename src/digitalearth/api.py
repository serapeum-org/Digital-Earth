"""quickplot — one-call entry points that build a decorated :class:`~digitalearth.static.map.Map`.

``quickmap`` (and its alias ``quickplot``) dispatch on the input type, auto-style the data, draw it on a
``Map``, optionally decorate (basemap/coastlines/domain), and add a colorbar — returning the finished
``Map`` so callers can further tweak or ``save`` it. Module-level functions (``field``, ``contours``,
``points``, ``choropleth``, …) mirror the ``Map`` methods for a terse functional API.

**Decoration is best-effort, not error-proof.** A basemap or coastline overlay needs assets this process may
not be able to reach, so those steps tolerate *unavailability* — ``OSError`` and its network subclasses
(``ConnectionError``, ``urllib``'s ``URLError``), and ``ImportError`` when the optional tiles/reference extra
is not installed — and log a warning naming the step, so a bare figure is never silent. Everything else
propagates: a ``ValueError``/``TypeError`` out of these steps is the caller being told what to fix (a missing
credential, an empty extent, an unknown preset), and swallowing it left ``quickmap`` returning an
undecorated figure with no explanation.

**A parameter the chosen backend cannot honour is an error, not a no-op.** The four backends are not the same
map: only the matplotlib one has an extent setter, only the 2-D ones have a display CRS, and the 3-D scene
projects nothing at all. ``quickmap`` used to accept every keyword for every backend and quietly drop the ones
that did not apply, so ``quickmap(ds, backend="web", domain="europe")`` returned a world map with no hint that
the domain had been ignored. Now each such parameter is checked against
:data:`BACKEND_CAPABILITIES` and refused by name — see :func:`_reject_unsupported`. Everything a backend *does*
support is forwarded to it.

**The refusal is the declared one.** Both gates — :func:`_reject_unsupported` and the renderer wrappers
:func:`field`/:func:`contours`/:func:`pcolormesh` — decide from the tier's own
:class:`~digitalearth.base.capabilities.Capabilities`, carry the reason that declaration gave, and raise its
:class:`~digitalearth.base.capabilities.CapabilityError`. It subclasses ``ValueError``, so a caller catching
``ValueError`` around ``quickmap`` keeps catching it, and one that wants only this refusal can now name it.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, TypeVar, cast

from pyramids.dataset import Dataset
from pyramids.feature import FeatureCollection

from digitalearth.base.capabilities import Capabilities, CapabilityError
from digitalearth.base.types import PlottableData
from digitalearth.interactive.capabilities import (
    CAPABILITIES as CAPABILITIES_INTERACTIVE,
)
from digitalearth.three_d.capabilities import CAPABILITIES as CAPABILITIES_3D
from digitalearth.web.capabilities import CAPABILITIES as CAPABILITIES_WEB

if TYPE_CHECKING:
    # A type checker resolves `Map` from here; at runtime it is imported lazily inside each function that
    # builds one, so importing `api` — and a `web`/`interactive`/`3d` `quickmap` — never loads the
    # matplotlib tier, which `digitalearth.static` imports eagerly with `Map` (DE-24).
    from digitalearth.base.spec import FigureSpec
    from digitalearth.static import Map

logger = logging.getLogger(__name__)

#: What "the decoration could not be fetched" actually looks like. ``ConnectionError`` and
#: ``urllib.error.URLError`` are both ``OSError`` subclasses, so cleopatra's tile/reference failures land
#: here; ``ImportError`` covers the optional extras those helpers import lazily.
UNAVAILABLE = (OSError, ImportError)

#: What "this layer cannot carry a colorbar" looks like: an outline-only artist has no ``cmap``
#: (``AttributeError``), a non-mappable one is refused by matplotlib (``TypeError``), and cleopatra raises
#: ``ValueError`` when it cannot find an axes to steal space from.
UNMAPPABLE = (AttributeError, TypeError, ValueError)


class _Unset:
    """Sentinel type for "the caller did not pass this keyword"."""

    def __repr__(self) -> str:
        """Return the placeholder spelling used in signatures and messages."""
        return "<unset>"


#: "Not passed." Needed because every one of the checked parameters has a meaningful default — ``crs=3857``
#: and ``colorbar=True`` in particular — so the default value cannot itself signal absence: without this,
#: ``quickmap(ds, backend="3d")`` would be refused for a ``crs`` the caller never asked for.
_UNSET = _Unset()
#: Which capability each of `quickmap`'s map-shaped parameters needs, in the vocabulary every tier now
#: declares itself in (#294).
#: A keyword is honoured when the backend supports any of the capabilities listed for it: `colorbar=` is the
#: web tier's legend and the 3-D tier's scalar bar, which are one request with two names.
_KEYWORD_CAPABILITIES: dict[str, tuple[str, ...]] = {
    "crs": ("display_crs",),
    "kind": ("raster_renderer",),
    "domain": ("domain",),
    "basemap": ("basemap",),
    # The *keyword*, not the kind: the 3-D scene draws coastlines through its own `coastlines()` builder, and
    # a globe traces its own shoreline on the sphere, but `quickmap(coastlines=True)` is wired to neither, and
    # that keyword is what asks for this capability. One name answering both questions accepted a request
    # `quickmap` then dropped (review M6).
    "coastlines": ("coastline_overlay",),
    "colorbar": ("colorbar", "legend"),
}

_V = TypeVar("_V")


class _LazyBackendMap(Mapping[str, _V]):
    """A backend→value table whose ``matplotlib`` row is resolved, and cached, on first read.

    Reading the ``matplotlib`` row is what loads the matplotlib tier: ``digitalearth.static`` imports
    ``Map`` eagerly, so its :class:`~digitalearth.base.capabilities.Capabilities` cannot be read without
    loading matplotlib. The three tiers that declare their capabilities engine-free (``3d``, ``web``,
    ``interactive``) are held eagerly; ``matplotlib`` is deferred. Membership and iteration name all four
    backends **without** resolving any row, so ``import digitalearth.api`` and ``backend in
    BACKEND_CAPABILITIES`` — asked on every ``quickmap`` — and a *successful* ``web``/``interactive``/``3d``
    call never load matplotlib (DE-24). A refusal *message* is the one thing that does: it names the backends
    that honour the refused keyword from their real declared rows (:func:`_honoured_by`), and matplotlib's
    cannot be read without importing the tier — a rare error path where correctness beats the laziness N3
    tried to keep there (review L2). Only reading the matplotlib row itself loads the tier.

    **The cache is not thread-synchronized, and deliberately so.** ``__getitem__`` fills ``_cache`` with an
    unguarded read-modify-write, so two threads racing on the first read of a deferred row can both run its
    builder. That is benign: the deferred builder is **idempotent** — a deterministic ``frozenset`` over an
    import Python itself caches — so the worst a race does is build the same row twice and converge on an
    equal value, and after the first read the row is hot and no builder runs at all. A lock would guard a
    table read once and then never rebuilt, which was judged more machinery than the race is worth
    (review N2); a future deferred row whose builder stops being idempotent would need one.

    Args:
        eager: The rows that need no engine to build, by backend.
        lazy: The zero-argument builders for the deferred rows, by backend — each called once and cached.
    """

    def __init__(
        self, eager: Mapping[str, _V], lazy: Mapping[str, Callable[[], _V]]
    ) -> None:
        self._eager = dict(eager)
        self._lazy = dict(lazy)
        self._cache: dict[str, _V] = {}

    def __getitem__(self, backend: str) -> _V:
        """Return a backend's row, building and caching a deferred one on first read."""
        if backend in self._eager:
            return self._eager[backend]
        if backend not in self._lazy:
            raise KeyError(backend)
        if backend not in self._cache:
            self._cache[backend] = self._lazy[backend]()
        return self._cache[backend]

    def __contains__(self, backend: object) -> bool:
        """Answer membership from the backend names alone, resolving no deferred row."""
        return backend in self._eager or backend in self._lazy

    def __iter__(self) -> Iterator[str]:
        """Yield the backend names — the eager ones, then the deferred — resolving nothing."""
        yield from self._eager
        yield from self._lazy

    def __len__(self) -> int:
        """Return the number of backends, deferred rows included, resolving nothing."""
        return len(self._eager) + len(self._lazy)


def _static_declaration() -> Capabilities:
    """Return the matplotlib tier's :class:`Capabilities`, importing ``digitalearth.static`` lazily.

    That import loads matplotlib — the tier imports ``Map`` eagerly — so it is deferred to the moment a
    caller actually needs the matplotlib row, never at ``import digitalearth.api`` (DE-24).
    """
    from digitalearth.static.capabilities import CAPABILITIES

    return CAPABILITIES


#: Every tier's declaration, read from the tier's own `capabilities.py`. The three engine-free tiers are
#: held eagerly; `matplotlib` is deferred through :func:`_static_declaration`, because reading it loads the
#: matplotlib tier and importing `api` must not (DE-24). It still names all four backends, and reading its
#: `matplotlib` entry gives the same `Capabilities` the hand-written row derived from before.
_DECLARATIONS: Mapping[str, Capabilities] = _LazyBackendMap(
    eager={
        "3d": CAPABILITIES_3D,
        "web": CAPABILITIES_WEB,
        "interactive": CAPABILITIES_INTERACTIVE,
    },
    lazy={"static": _static_declaration},
)


def _declared_row(declaration: Capabilities) -> frozenset[str]:
    """Return the `quickmap` keywords a declaration says the backend honours.

    Args:
        declaration: The tier's `Capabilities`.

    Returns:
        The keyword names, as :data:`BACKEND_CAPABILITIES` holds them.

    Examples:
        - The 3-D tier's row is read from its own declaration rather than written here:
            ```python
            >>> from digitalearth.api import BACKEND_CAPABILITIES
            >>> sorted(BACKEND_CAPABILITIES["3d"])
            ['basemap', 'colorbar', 'crs', 'domain']

            ```
    """
    return frozenset(
        keyword
        for keyword, capabilities in _KEYWORD_CAPABILITIES.items()
        if any(declaration.supports(capability) for capability in capabilities)
    )


def _refusal_reason(backend: str, keyword: str) -> str:
    """Return the tier's own reason for not honouring a keyword, when it declared one.

    Args:
        backend: The backend that was asked.
        keyword: The `quickmap` keyword it cannot honour.

    Returns:
        The declared reason, or `""` when the tier keeps no declaration yet or said nothing about it.
    """
    declaration = _DECLARATIONS.get(backend)
    if declaration is None:
        return ""
    reasons = [
        declaration.reason(capability)
        for capability in _KEYWORD_CAPABILITIES.get(keyword, ())
    ]
    return next((reason for reason in reasons if reason), "")


#: Which of `quickmap`'s map-shaped parameters each backend can actually honour. Anything a caller passes
#: that is not listed for their backend is refused by name rather than dropped (:func:`_reject_unsupported`).
#: Every row is **derived** from that tier's own :class:`~digitalearth.base.capabilities.Capabilities`
#: (#294): the rows are read here, and decided there.
#:
#: * `matplotlib` is the only tier with an extent setter, so it is the only one that takes `domain`.
#: * `interactive` pans and zooms, so it has no fixed extent; it does have a display CRS, coastlines and a
#:   colorbar toggle.
#: * `3d` draws every layer in one display CRS, given as `crs` or taken from the first layer
#:   (:attr:`digitalearth.three_d.core.base.Scene3DBase.display_crs`). Its scene draws coastlines and borders
#:   through its own `coastlines()`/`borders()` builders; what it does not take is the
#:   `quickmap(coastlines=True)` keyword, which is not wired to them, so the keyword is refused with the
#:   builder to call named. Its `colorbar` toggle reaches the tier's own `colorbar`/`legend` through
#:   :func:`_add_3d_key` (order 24): PyVista's scalar bar for a layer coloured by a ramp, its keyed legend for
#:   one coloured by classes, and nothing at all — without an error — for a layer whose colour is flat.
#: * `web` places inline data in lon/lat and carries a `crs` of its own, which it validates. It draws
#:   coastlines and borders as Natural-Earth overlay layers through `WebMap.coastlines`/`WebMap.borders`;
#:   what it does not yet take is the `quickmap(coastlines=True)` overlay kwarg, whose cross-tier wiring is
#:   deferred to #398. Its colour key is `WebMap.legend`, which is a builder rather than a toggle, so
#:   `colorbar=` is translated here rather than forwarded: `True` builds the key only when a layer
#:   recorded a classification, and nothing is tolerated once the builder is reached (#254). Renaming the
#:   tier methods themselves — a builder that takes content vs a visibility flag — is Core-contract work
#:   and stays with U-3.
BACKEND_CAPABILITIES: Mapping[str, frozenset[str]] = _LazyBackendMap(
    eager={
        backend: _declared_row(_DECLARATIONS[backend])
        for backend in ("3d", "web", "interactive")
    },
    lazy={"static": lambda: _declared_row(_static_declaration())},
)


#: Alternative spellings accepted for a backend name, mapped to the canonical one.
#:
#: Each tier's canonical name is its subpackage (:mod:`digitalearth.static`,
#: :mod:`digitalearth.interactive`, :mod:`digitalearth.web`; the 3-D tier is `"3d"`, since
#: `three_d` is only a module name because an identifier cannot start with a digit). The aliases are
#: the **engines** those tiers draw with, which is how `matplotlib` came to be one: it was this
#: package's canonical name for the static tier until the two were swapped, and it is kept because
#: four releases of callers pass it.
#:
#: `"matplotlib"` is the one name that could not be registered with pyramids:
#: :meth:`pyramids.dataset.Dataset.plot` branches on `if backend != "matplotlib"` and takes its own
#: cleopatra path before it ever consults the registry, so an entry point under that name would never
#: be reached — which is why the canonical name is `static` and the facade spells this tier
#: `plot(backend="static")`. Every other alias **is** registered, on its tier's callable, under
#: `[project.entry-points."pyramids.plot_backends"]` in `pyproject.toml`: pyramids hands a name it
#: does not find to `quickmap` untranslated, so an alias added here needs its line there as well.
#:
#: An alias resolves in :func:`_canonical_backend` before :data:`BACKEND_CAPABILITIES` is read, so no
#: alias is a capability row of its own and none appears in the support matrix.
BACKEND_ALIASES: Mapping[str, str] = MappingProxyType(
    {
        # The tier's own engine, which is how `matplotlib` came to be an alias of `static` in the
        # first place. Each tier answers to the renderer it draws with, because that is the name a
        # caller is most likely to reach for and the one the refusal already glosses it by.
        "matplotlib": "static",
        "mpl": "static",
        "holoviews": "interactive",
        "geoviews": "interactive",
        "holoviz": "interactive",
        "bokeh": "interactive",
        "pyvista": "3d",
        "three_d": "3d",
        "vtk": "3d",
        "maplibre": "web",
        "deck": "web",
        "deckgl": "web",
    }
)


def _canonical_backend(backend: Any) -> Any:
    """Resolve an accepted alias to the backend name the rest of this module keys on.

    Args:
        backend: The backend name as the caller spelled it. A value that is not a known alias — or
            not a string at all — is handed back untouched, so the caller's own refusal reports it.

    Returns:
        The canonical name: ``"matplotlib"`` for ``"static"``, otherwise ``backend`` unchanged.

    Examples:
        - An alias resolves to the name the capability table is keyed on:
            ```python
            >>> from digitalearth.api import _canonical_backend
            >>> _canonical_backend("matplotlib")
            'static'

            ```
        - Every other name is handed back as it came, including an unknown one:
            ```python
            >>> from digitalearth.api import _canonical_backend
            >>> _canonical_backend("web"), _canonical_backend("nope")
            ('web', 'nope')

            ```

    See Also:
        BACKEND_ALIASES: The spellings this resolves, and why the matplotlib tier needs one.
        BACKEND_CAPABILITIES: Keyed on the canonical names, which is what this runs before.
    """
    return (
        BACKEND_ALIASES.get(backend, backend) if isinstance(backend, str) else backend
    )


def _known_backend(backend: Any) -> str:
    """Resolve a caller's `backend=` to its canonical name, and refuse one that names no backend.

    The one place the refusal is written, so every entry point that takes a `backend=` and dispatches on it
    offers the same names.

    Args:
        backend: The backend name as the caller spelled it, an alias included.

    Returns:
        The canonical name, a key of :data:`BACKEND_CAPABILITIES`.

    Raises:
        ValueError: if `backend` is neither a canonical name nor one of :data:`BACKEND_ALIASES`. The message
            lists the names to choose from.
        TypeError: if `backend` cannot be hashed, such as a list, from the lookup in the table.

    Examples:
        - A canonical name and the engine's own name lead to the same backend:
            ```python
            >>> from digitalearth.api import _known_backend
            >>> _known_backend("3d"), _known_backend("pyvista")
            ('3d', '3d')

            ```
        - Any other name is refused, with the ones to choose from:
            ```python
            >>> from digitalearth.api import _known_backend
            >>> try:
            ...     _known_backend("opengl")
            ... except ValueError as error:
            ...     print(str(error).split(";")[0])
            unknown backend 'opengl'

            ```

    See Also:
        _canonical_backend: Resolves the alias, and hands an unknown name back as it came.
    """
    backend = _canonical_backend(backend)
    if backend not in BACKEND_CAPABILITIES:
        raise ValueError(
            f"unknown backend {backend!r}; choose 'static' (or 'matplotlib'), 'interactive' "
            f"(HoloViz), '3d' (PyVista), or 'web' (MapLibre + deck.gl)"
        )
    return backend


#: The value of a checked parameter that asks for **nothing**, where one exists. Passing it to a backend that
#: cannot honour the parameter is not a dropped request — there was no request — so it is allowed through.
#:
#: ``colorbar=False`` was one of them (review L9). The rule here is about *dropped requests*, and what
#: ``False`` asked for was a map with no colorbar — exactly what the one tier that could not honour the
#: parameter (``web``) drew anyway. Nothing was lost, so refusing it was pedantry of the same shape as
#: refusing ``coastlines=False`` there, and it broke the caller who passes one kwargs dict through to
#: whichever backend they picked. The entry is now moot rather than wrong: ``web`` declares ``colorbar``
#: too (#254), so no value of it reaches this table on any backend.
#:
#: ``crs`` is absent on purpose and stays absent: it has no value that asks for nothing — every CRS names a
#: projection to display in, and there is no "no CRS" to pass.
_INERT: dict[str, Any] = {
    "domain": None,
    "coastlines": False,
    "kind": "auto",
    "basemap": False,
    "colorbar": False,
}


def _asks_for_nothing(value: Any, inert: Any) -> bool:
    """Return whether ``value`` is the "asks for nothing" value recorded in :data:`_INERT`.

    The comparison is deliberately *not* ``==``. Two things go wrong with equality here. An array-valued
    ``domain`` (a bbox as an ``ndarray``) compared against ``None`` returns an array, and the ``if`` over it
    raises numpy's "truth value ... is ambiguous" instead of this module's own message (review L3). And
    ``0 == False`` is ``True`` in Python, so ``basemap=0`` / ``colorbar=0`` were read as the inert ``False``
    even though the caller wrote a number (review L4) — the check means *identity* with the inert value, and
    only the string ``kind="auto"`` needs value equality, because a string literal is not interned by
    identity across every source.

    Args:
        value: The value the caller passed for the parameter.
        inert: The parameter's entry in :data:`_INERT` — the value that asks for nothing.

    Returns:
        ``True`` when ``value`` is that inert value, so nothing was dropped by ignoring it.

    Examples:
        - ``False`` is inert, but the number zero is a value the caller typed:
            ```python
            >>> from digitalearth.api import _asks_for_nothing
            >>> _asks_for_nothing(False, False), _asks_for_nothing(0, False)
            (True, False)

            ```
        - An array never reaches an ambiguous comparison:
            ```python
            >>> import numpy as np
            >>> from digitalearth.api import _asks_for_nothing
            >>> _asks_for_nothing(np.array([0.0, 0.0, 1.0, 1.0]), None)
            False

            ```
    """
    if isinstance(inert, str):
        return isinstance(value, str) and value == inert
    return value is inert


def _honoured_by(keyword: str) -> str:
    """List the backends that honour ``keyword``, for a refusal message, from each tier's real declared row.

    Reads every backend's row from :data:`BACKEND_CAPABILITIES`, resolving the deferred ``matplotlib`` one
    too, so a backend is named **iff** its own declaration honours the keyword. ``matplotlib`` is the only
    deferred row, and its declaration cannot be read as data without importing the tier —
    ``digitalearth.static`` imports ``Map`` eagerly, so importing ``digitalearth.static.capabilities`` loads
    matplotlib — so there is no engine-free row to read here.

    N3 avoided that load by naming ``matplotlib`` from the standing fact that the default full tier honours
    every checked keyword; but it applied that fact *unconditionally* (``keyword in _KEYWORD_CAPABILITIES``
    is true at every call site), so it named ``matplotlib`` for a keyword matplotlib does **not** honour as
    readily as for one it does — a message that would lie the moment such a keyword were added (review L2).
    A refusal is a rare error path — an exception is about to be raised — so resolving the real row here, at
    the cost of loading the tier on that path alone, buys a message that cannot lie. Import and a *successful*
    ``web``/``interactive``/``3d`` dispatch still never resolve the ``matplotlib`` row, which is the laziness
    that matters (DE-24).

    Args:
        keyword: The ``quickmap`` keyword a backend could not honour.

    Returns:
        The backends whose declaration honours it, ``repr``-quoted and comma-joined in sorted order. The
        refusing backend is absent for free: it does not honour ``keyword``, which is why it was refused.
    """
    honoured = {
        name for name in BACKEND_CAPABILITIES if keyword in BACKEND_CAPABILITIES[name]
    }
    return ", ".join(repr(name) for name in sorted(honoured))


def _reject_unsupported(backend: str, **passed: Any) -> None:
    """Refuse any keyword the chosen ``backend`` cannot honour, naming the parameter and the backend.

    Args:
        backend: The backend name ``quickmap`` was called with; already validated against
            :data:`BACKEND_CAPABILITIES`.
        **passed: The checked parameters as the caller left them — :data:`_UNSET` for the ones they never
            named.

    Raises:
        CapabilityError: for the first parameter that was actually requested and that ``backend`` cannot
            honour — a ``ValueError``, so a caller catching that keeps catching this. The message names both
            halves, so the caller learns which one to change, and carries the tier's own reason when it
            declared one.

    Examples:
        - A domain means nothing to the web tier, and saying so beats returning a world map:
            ```python
            >>> from digitalearth.api import _reject_unsupported, _UNSET
            >>> try:
            ...     _reject_unsupported("web", domain="europe", crs=_UNSET)
            ... except ValueError as error:
            ...     print(str(error).split(";")[0])
            domain= is not supported by backend='web'

            ```
        - A parameter left at a value that asks for nothing is not a dropped request, so it passes:
            ```python
            >>> from digitalearth.api import _reject_unsupported, _UNSET
            >>> _reject_unsupported("3d", domain=None, coastlines=False, crs=_UNSET) is None
            True

            ```
        - A bbox handed over as an array is refused by name too, not by numpy's ambiguity error:
            ```python
            >>> import numpy as np
            >>> from digitalearth.api import _reject_unsupported, _UNSET
            >>> try:
            ...     _reject_unsupported("web", domain=np.array([0.0, 0.0, 1.0, 1.0]), crs=_UNSET)
            ... except ValueError as error:
            ...     print(str(error).split(";")[0])
            domain= is not supported by backend='web'

            ```
        - ``kind=0`` is a number the caller typed, not the inert ``"auto"``, so it is refused:
            ```python
            >>> from digitalearth.api import _reject_unsupported, _UNSET
            >>> try:
            ...     _reject_unsupported("3d", kind=0, crs=_UNSET)
            ... except ValueError as error:
            ...     print(str(error).split(";")[0])
            kind= is not supported by backend='3d'

            ```
    """
    supported = BACKEND_CAPABILITIES[backend]
    for name, value in passed.items():
        if value is _UNSET or name in supported:
            continue
        if name in _INERT and _asks_for_nothing(value, _INERT[name]):
            continue  # they asked for nothing, so nothing was dropped
        honoured = _honoured_by(name)
        reason = _refusal_reason(backend, name)
        raise CapabilityError(
            f"{name}= is not supported by backend={backend!r}; "
            + (f"{reason}. " if reason else "")
            + f"It is honoured by {honoured} — drop the argument, or pick one of those backends"
        )


def _reject_scene_option(
    backend: str, *, off_screen: bool | None, inline: str | None
) -> None:
    """Refuse a per-call scene kwarg a backend cannot honour — ``off_screen`` is 3-D-only, ``inline`` web/interactive.

    These are scene-construction settings (#583), not draw capabilities, so they are checked here rather than
    through :func:`_reject_unsupported`. ``None`` asks for nothing and is accepted on every backend; a
    non-``None`` value is honoured only by the backend(s) that implement it and refused by name elsewhere,
    mirroring that function's message so a caller learns which backend to pick. ``inline=`` is honoured by both
    ``backend="web"`` (#583) and ``backend="interactive"`` (#634).

    Args:
        backend: The canonical backend name ``quickmap`` resolved.
        off_screen: The per-call ``off_screen=`` (honoured by ``backend="3d"``), or ``None``.
        inline: The per-call ``inline=`` (honoured by ``backend="web"`` and ``backend="interactive"``), or
            ``None``.

    Raises:
        CapabilityError: when ``off_screen`` is set on a non-3-D backend, or ``inline`` on a backend other than
            web/interactive, or when ``off_screen`` is set to something other than a ``bool`` (validated here
            for parity with ``inline``, which the tier validates at construction).

    Examples:
        - ``inline=`` means nothing to the static tier, and saying so beats silently ignoring it:
            ```python
            >>> from digitalearth.api import _reject_scene_option
            >>> try:
            ...     _reject_scene_option("static", off_screen=None, inline="static")
            ... except ValueError as error:
            ...     print(str(error).split(";")[0])
            inline= is not supported by backend='static'

            ```
        - Both left unset ask for nothing, so any backend accepts them:
            ```python
            >>> from digitalearth.api import _reject_scene_option
            >>> _reject_scene_option("static", off_screen=None, inline=None) is None
            True

            ```
    """
    if off_screen is not None and backend != "3d":
        raise CapabilityError(
            f"off_screen= is not supported by backend={backend!r}; it is honoured by backend='3d' — "
            "drop the argument, or pick that backend"
        )
    if off_screen is not None and not isinstance(off_screen, bool):
        raise CapabilityError(
            f"off_screen must be True, False or None; got {off_screen!r}"
        )
    if inline is not None and backend not in ("web", "interactive"):
        raise CapabilityError(
            f"inline= is not supported by backend={backend!r}; it is honoured by backend='web' and "
            "'interactive' — drop the argument, or pick one of those"
        )


def _reject_scene_kw_conflict(
    scene_kw: Mapping[str, Any] | None, *, off_screen: bool | None, inline: str | None
) -> None:
    """Refuse a scene kwarg given both first-class and inside ``scene_kw``, so neither is silently discarded.

    The first-class ``off_screen=``/``inline=`` are promoted ``scene_kw`` entries (#583); :func:`_scene_of`
    resolves a same-named ``scene_kw`` key over the promoted one, which would drop the first-class argument with
    no diagnostic (review L1). A duplicate specification is a caller mistake, so it is refused by name — like
    Python's own duplicate-keyword ``TypeError`` — rather than one silently winning.

    Args:
        scene_kw: The caller's scene-construction mapping, or ``None``.
        off_screen: The first-class ``off_screen=`` (honoured by ``backend="3d"``), or ``None``.
        inline: The first-class ``inline=`` (honoured by ``backend="web"`` and ``backend="interactive"``), or
            ``None``.

    Raises:
        CapabilityError: when a non-``None`` first-class value names a key also present in ``scene_kw``.

    Examples:
        - The same setting given twice is refused rather than one quietly winning:
            ```python
            >>> from digitalearth.api import _reject_scene_kw_conflict
            >>> try:
            ...     _reject_scene_kw_conflict({"off_screen": False}, off_screen=True, inline=None)
            ... except ValueError as error:
            ...     print(str(error).split(";")[0])
            off_screen= was given both as a keyword and in scene_kw

            ```
    """
    if not scene_kw:
        return
    for name, value in (("off_screen", off_screen), ("inline", inline)):
        if value is not None and name in scene_kw:
            raise CapabilityError(
                f"{name}= was given both as a keyword and in scene_kw; give it once (drop one)"
            )


__all__ = [
    "quickmap",
    "quickplot",
    "to_backend",
    "field",
    "contours",
    "pcolormesh",
    "points",
    "grid_cells",
    "choropleth",
    "voronoi",
    "cartogram",
    "quadtree",
    "kde",
    "sankey",
]


def _best_effort(step: str, call, *args, **kwargs) -> Any:
    """Run one best-effort decoration step, tolerating only its unavailability.

    Args:
        step: Human-readable name of the step, used in the warning (e.g. ``"basemap"``).
        call: The bound method to run (e.g. ``scene.basemap``).
        *args: Positional arguments for ``call``.
        **kwargs: Keyword arguments for ``call``.

    Returns:
        Whatever ``call`` returned, or ``None`` when the assets it needs were unreachable.

    Raises:
        Exception: anything that is not an unavailability (see :data:`UNAVAILABLE`) — in particular the
            ``ValueError``/``TypeError`` family that tells the caller what to fix.
    """
    try:
        return call(*args, **kwargs)
    except UNAVAILABLE as error:
        logger.warning(
            "quickmap: %s skipped — %s: %s", step, type(error).__name__, error
        )
        return None


def _add_static_key(scene: Map, *, visible: bool) -> None:
    """Ask the matplotlib tier for a layer's colour key, tolerating only a layer that cannot carry one.

    **Which key is a property of the layer, not of the flag** — the branch :func:`_add_3d_key` already had.
    The rule is stated in full at :func:`~digitalearth.static.legends.legend.guide_kind` and is the same on all four
    backends: a scale is explained by what it is made of. Here that means a **categorical** fill is keyed by
    a swatch list and every other scale by a bar — a classified one banded on its class edges, a continuous
    one as a ramp. ``Map.colorbar`` refuses the categorical case outright, because a bar over it would read
    the class codes cleopatra assigned rather than the class names. Calling only ``colorbar()`` and
    swallowing that refusal is what left the default backend recording no key at all for a fill the web and
    3-D paths both keyed (review M6); the choice is asked of
    :func:`~digitalearth.static.legends.legend.guide_kind`, which is where this tier already answers it.

    This docstring said "a continuous ramp is explained by a bar and a *categorical* fill by a keyed list"
    while :func:`_add_3d_key`'s said a *classified* fill gets the list, so the two stated different rules
    for the same layer a few hundred lines apart (review M2). Neither tier's behaviour changed: what
    differs is the furniture, and the table at ``guide_kind`` is the one place that says so.

    **Whether it is drawn is the caller's, and it is carried through rather than read as "skip the call".**
    This tier's builders draw a swatch legend of their own for ``scheme="categorical"``, so a path that only
    ever *added* a key could not take that one off: ``quickmap(colorbar=False)`` returned a map with a
    legend on it and a description that said nothing about a key at all, while the interactive and 3-D
    paths recorded ``Guide(show=False)`` and drew none. Passing the flag down records the decision either
    way — which is what lets a switcher offer the key back — and keeps the layer resolved and checked before
    the flag is read, the ordering all four tiers share.

    **Since #350 that swatch legend is the layer's guide**, adopted by the renderer when the glyph draws it
    (:meth:`~digitalearth.static.render.renderer.Renderer._adopt_glyph_legend`), so a single ``visible=False`` both
    records the decision and takes the legend off — ``draw_guide`` detaches the layer's recorded guide, which
    the glyph's legend now is. This used to take **two** calls: draw the key through the tier's own method to
    make it the layer's, then switch it off. The gap that forced the extra call is closed, so the extra call
    is gone.

    Args:
        scene: The :class:`Map` whose most recent colour-keyed layer the key describes. Which layer that is
            is ``Map.colorbar``/``Map.legend``'s own question since order 24 — the most recent one that
            publishes a colour encoding, never simply the last one added, so a coastline or a basemap drawn
            after the data cannot take the key. It is read here through the same
            :meth:`~digitalearth.static.core.scene.Scene._color_keyed` list those methods resolve through, so the
            layer this branches on and the layer they key cannot differ.
        visible: Whether the key is drawn. ``False`` records the guide switched **off** and takes off the
            key the builder drew, as ``quickmap(colorbar=False)`` asks for — in one call since #350, because
            the glyph's own swatch legend is now the layer's recorded guide and ``draw_guide`` takes it off.

    Returns:
        Nothing. Both methods return the map itself, as the Core declares, so there is no artist to hand
        back; the drawn key is reachable per layer from the renderer.
    """
    from digitalearth.static.legends.legend import guide_kind

    keyed = scene._color_keyed()
    if not keyed:  # pragma: no cover - `_has_a_key_to_draw` is asked first
        return
    kind = guide_kind(scene.get_layer(keyed[-1]))
    ask = scene.legend if kind == "legend" else scene.colorbar
    # One call, since #350. A categorical glyph's own swatch legend is now adopted as the layer's guide
    # (`Renderer._adopt_glyph_legend`), so `ask(visible=False)` both records the decision and takes that
    # legend off — `draw_guide` detaches the layer's recorded guide, which the glyph's legend now is. The
    # take-over draw that used to be needed first (draw the key through the tier's own method, then switch
    # it off) is gone with the gap that made it necessary.
    try:
        ask(visible=visible)
    except UNMAPPABLE as error:
        logger.warning(
            "quickmap: %s skipped — %s: %s", kind, type(error).__name__, error
        )


#: The static tier's renderer for each raster ``kind`` whose method is spelled differently, as
#: ``{kind: (method, keywords)}``.
#:
#: The companion of :data:`_INTERACTIVE_RASTER_KINDS`, and here for the same reason: a ``kind`` is a
#: **renderer** a caller names — matplotlib's own vocabulary, which is also what cleopatra's ``ArrayGlyph``
#: takes — and it is not the method's name. The static tier's Core renames (order 27a) moved those methods,
#: so dispatching on the kind alone would now reach nothing at all.
#:
#: The keywords are why this is a pair rather than a name. ``contour`` and ``contourf`` are one method now,
#: told apart by ``filled=`` (#262), so the kind carries the argument that picks the render. A kind not
#: listed here is the method's own name with no keywords — ``pcolormesh``, ``block``.
_STATIC_RASTER_KINDS = {
    "auto": ("field", {}),
    "imshow": ("field", {}),
    "contour": ("contours", {"filled": False}),
    "contourf": ("contours", {"filled": True}),
}


def _renderer_for(table: dict, kind: str, kwargs: dict, caller: str) -> tuple:
    """Resolve a raster ``kind`` to its method and keywords, refusing one the caller contradicted.

    A ``kind`` in either table can carry keywords, so a caller who names both the kind and one of its
    keywords has said one thing twice and disagreed with themselves. Splatting both reached Python's own
    collision — ``RasterMixin.contours() got multiple values for keyword argument 'filled'`` — which names a
    private mixin the caller never wrote and never says that ``kind="contourf"`` *is* ``filled=True``
    (review R2-L4). Shared by the two tiers that take a ``kind``, because both tables carry keywords now and
    a refusal written on one of them would have left the other leaking the mixin.

    Args:
        table: The tier's ``{kind: (method, keywords)}`` table.
        kind: The renderer the caller named.
        kwargs: The caller's remaining keywords, read but not consumed.
        caller: The public function to blame, e.g. ``"quickmap"``.

    Returns:
        ``(method, keywords)`` — the method to call and the keywords the kind implies, exactly as the table
        holds them. A kind the table does not list is the method's own name with no keywords.

    Raises:
        ValueError: when the caller passed a keyword the kind already settles. The message names the kind, what
            it draws with and what was asked instead, and — where the table holds a kind that means what they
            asked for — that kind, since the contradiction is usually a caller who wanted the other render.
    """
    method, picked = table.get(kind, (kind, {}))
    clashing = sorted(set(picked) & set(kwargs))
    if not clashing:
        return method, picked
    instead = sorted(
        spelling
        for spelling, (spelled, keywords) in table.items()
        if spelled == method
        and all(keywords.get(name) == kwargs[name] for name in clashing)
    )
    asked = ", ".join(f"{name}={kwargs[name]!r}" for name in clashing)
    implied = ", ".join(f"{name}={picked[name]!r}" for name in clashing)
    dropped = ", ".join(f"{name}=" for name in clashing)
    remedy = (
        f"ask for kind={instead[0]!r}"
        if instead
        else f"name the kind that draws {asked}"
    )
    raise ValueError(
        f"{caller} got kind={kind!r} with {asked}, which contradicts it: kind={kind!r} is itself "
        f"{implied}. Drop {dropped} and let the kind say it, or {remedy}"
    )


def _pinned_variable(data: PlottableData, variable: str | None) -> PlottableData:
    """Pin the NetCDF variable ``variable`` names, so every backend draws the field the caller asked for.

    A NetCDF container holds several variables and the extractor draws the **first** unless told otherwise.
    ``variable=`` is how a caller says which one, and it is answered here — once, before the backend
    dispatch — rather than threaded through four tiers' builders, because the choice is about the *input*
    and not about any renderer. Pinning is pyramids' own ``get_variable``, so the object handed on is the
    same subset a caller could have pinned themselves (#499).

    Args:
        data: The input ``quickmap`` was given.
        variable: The NetCDF or UGRID variable to draw, or ``None`` to leave the input alone.

    Returns:
        PlottableData: the narrowed input, or ``data`` unchanged when no variable was named.

    Raises:
        ValueError: when ``variable`` is named for an input that holds no variables to choose from, names
            one the input does not carry, names a *different* variable on an already-pinned subset, or
            names one pyramids cannot expose as a raster plane — a 1-D or non-numeric variable. Either way
            the caller learns which, rather than seeing the first variable drawn in silence.

    Examples:
        - Naming a variable on a non-NetCDF input is refused by name:
            ```python
            >>> import numpy as np
            >>> from digitalearth.api import _pinned_variable
            >>> try:
            ...     _pinned_variable(np.zeros((2, 2)), "t2m")
            ... except ValueError as error:
            ...     print(error)
            variable='t2m' selects a NetCDF or MeshDataset variable, but the input is a ndarray

            ```
        - Asking for nothing leaves the input exactly as it came:
            ```python
            >>> import numpy as np
            >>> from digitalearth.api import _pinned_variable
            >>> grid = np.zeros((2, 2))
            >>> _pinned_variable(grid, None) is grid
            True

            ```
    """
    if variable is None:
        return data
    from pyramids.netcdf.ugrid.dataset import MeshDataset

    from digitalearth.base.sources.extractors import _any_netcdf_type

    if isinstance(data, MeshDataset):
        # A mesh is narrowed by dropping the others rather than by pinning one: `_from_ugrid` draws the
        # first variable, so a single-variable mesh *is* the selection, and it keeps the variable's name,
        # units and standard name — which a pinned NetCDF subset cannot (review M4).
        carried = list(data.variable_names)
        if variable not in carried:
            raise ValueError(
                f"variable={variable!r} is not in this MeshDataset, which carries {carried}"
            )
        others = [held for held in carried if held != variable]
        return data.variables.drop_variables(others) if others else data
    if not isinstance(data, _any_netcdf_type()):
        raise ValueError(
            f"variable={variable!r} selects a NetCDF or MeshDataset variable, but the input is a "
            f"{type(data).__name__}"
        )
    from pyramids.netcdf import Variable

    if isinstance(data, Variable):
        # An already-pinned subset *is* one variable and reports no names of its own, so the container
        # wording below would describe the wrong situation ("which carries []"). Naming the same variable
        # asks for what is already in hand; naming another cannot be served from a subset (review L2).
        # The name is pyramids' own private record of which variable this subset is. Read through
        # getattr so a rename upstream degrades to a vaguer message rather than an AttributeError — and
        # so the message never prints `None` as though it were a name (round-2 L3).
        held = getattr(data, "_source_var_name", None)
        if held is not None and variable == held:
            return data
        already = f"the variable {held!r}" if held is not None else "a pinned variable"
        raise ValueError(
            f"this input is already {already}, so variable={variable!r} cannot select another from it; "  # nosec B608 (error text, not SQL)
            f"pass the NetCDF container instead"
        )
    # `isinstance(data, _any_netcdf_type())` is checked at runtime but cannot narrow the static type (the
    # second argument is a value, not a class literal), so bind the confirmed NetCDF container explicitly;
    # pyramids is untyped, so its members resolve as `Any`.
    container = cast("Any", data)
    carried = list(container.variable_names)
    if variable not in carried:
        raise ValueError(
            f"variable={variable!r} is not in this NetCDF, which carries {carried}"
        )
    pinned = container.get_variable(variable)
    if not isinstance(pinned, Dataset):
        # pyramids answers a LabeledArray for a variable it cannot expose as a raster plane — a 1-D or
        # non-numeric one. Refusing by name beats letting the input gate complain about the *pinned* type,
        # which the caller never asked for (review L3).
        raise ValueError(
            f"variable={variable!r} has no raster plane to draw: pyramids answered a "
            f"{type(pinned).__name__}, which a map cannot draw as a field"
        )
    return pinned


#: The backends that can draw an unstructured mesh, **derived** from each tier's own
#: :class:`~digitalearth.base.capabilities.Capabilities` (the ``"mesh"`` kind it declares) rather than
#: hardcoded, so a tier gains a mesh render by declaring the kind in its own ``capabilities.py`` and no
#: edit to this line is needed. ``static`` is named directly as the constant baseline — it has always
#: shaded each face through cleopatra's ``MeshGlyph``, and reading its declaration eagerly would load
#: matplotlib at import (DE-24) — while the three engine tiers are read from their eager declarations.
MESH_BACKENDS: frozenset[str] = frozenset(
    {"static"}
    | {
        name
        for name in ("interactive", "3d", "web")
        if _DECLARATIONS[name].supports("mesh")
    }
)


def _reject_mesh_backend(data: PlottableData, backend: str) -> None:
    """Refuse an unstructured mesh on a backend with no render for one, before any scene is built.

    Answered here rather than inside each tier's dispatch so no half-built figure or VTK plotter is left
    behind by the refusal, and so the message names the backend and the remedy once (#499).

    Args:
        data: The input ``quickmap`` was given, already normalised.
        backend: The backend name, already validated.

    Raises:
        TypeError: when ``data`` is a ``MeshDataset`` and ``backend`` is not one of
            :data:`MESH_BACKENDS`.

    Examples:
        - The static tier is always among those this lets through — it is the baseline mesh renderer,
          and a tier added to :data:`MESH_BACKENDS` joins it here:
            ```python
            >>> from digitalearth.api import MESH_BACKENDS
            >>> "static" in MESH_BACKENDS
            True

            ```
        - Only a mesh is refused: anything else passes on every backend, whatever it is:
            ```python
            >>> import numpy as np
            >>> from digitalearth.api import _reject_mesh_backend
            >>> _reject_mesh_backend(np.zeros((2, 2)), "web") is None
            True

            ```
    """
    if backend in MESH_BACKENDS:
        return
    from pyramids.netcdf.ugrid.dataset import MeshDataset

    if isinstance(data, MeshDataset):
        raise TypeError(
            f"backend={backend!r} has no unstructured-mesh render; draw a MeshDataset on a tier that "
            f"does — {sorted(MESH_BACKENDS)} — e.g. quickmap(data, backend='static'), which shades each "
            f"face through cleopatra (pyramids' own 'matplotlib' path)"
        )


def _mesh_of(data: Any) -> Any:
    """Return the `Mesh2d` a `MeshDataset` wraps, for the 3-D tier's mesh builder.

    The 3-D tier draws a mesh from the bare `Mesh2d` — connectivity plus node coordinates — and is handed the
    values and the CRS beside it (:func:`_draw_mesh_3d`, #546). The other three tiers take the `MeshDataset`
    itself, which is where its CRS is declared.

    Args:
        data: The normalised input — a `MeshDataset` on this path.

    Returns:
        Its `mesh` (a `pyramids.netcdf.ugrid.Mesh2d`).

    Examples:
        - The bare mesh holds the nodes and the faces of the dataset it was taken from:
            ```python
            >>> import numpy as np
            >>> from pyramids.netcdf.ugrid import MeshDataset
            >>> from digitalearth.api import _mesh_of
            >>> dataset = MeshDataset.from_arrays(
            ...     node_x=np.array([4.0, 5.0, 5.0, 4.0]),
            ...     node_y=np.array([51.0, 51.0, 52.0, 52.0]),
            ...     face_node_connectivity=np.array([[0, 1, 2, 3]]),
            ...     data={"depth": np.array([1.5])},
            ...     data_locations={"depth": "face"},
            ...     epsg=4326,
            ... )
            >>> mesh = _mesh_of(dataset)
            >>> mesh.n_node, mesh.n_face
            (4, 1)
            >>> mesh.node_x.tolist()
            [4.0, 5.0, 5.0, 4.0]

            ```
        - The CRS stays behind on the dataset, which is why a tier that places the mesh by its CRS is
          handed the dataset and not this:
            ```python
            >>> import numpy as np
            >>> from pyramids.netcdf.ugrid import MeshDataset
            >>> from digitalearth.api import _mesh_of
            >>> from digitalearth.base.crs import declared_crs
            >>> dataset = MeshDataset.from_arrays(
            ...     node_x=np.array([155000.0, 156000.0, 156000.0, 155000.0]),
            ...     node_y=np.array([463000.0, 463000.0, 464000.0, 464000.0]),
            ...     face_node_connectivity=np.array([[0, 1, 2, 3]]),
            ...     data={"depth": np.array([1.5])},
            ...     data_locations={"depth": "face"},
            ...     epsg=28992,
            ... )
            >>> declared_crs(dataset), declared_crs(_mesh_of(dataset))
            (28992, None)

            ```

    See Also:
        _draw_mesh_3d: The one caller, which passes the values and the CRS beside the bare mesh.
        _mesh_values_of: Reads the values the 3-D surface is shaded by.
    """
    return data.mesh


def _mesh_values_of(data: Any) -> tuple[Any, str]:
    """Return the ``(values, location)`` a ``MeshDataset`` shades its 3-D surface by (#557).

    The 3-D tier draws a mesh's geometry from its bare ``Mesh2d`` (:func:`_mesh_of`), but — unlike the
    interactive and web tiers — it also colours the surface by the plotted variable, the 3-D sibling of static
    ``tripcolor``. The variable's per-node or per-face values and where they sit come off the same engine-neutral
    :class:`~digitalearth.base.sources.MeshSource` the static tier reads (``get_source`` defaults to the first
    variable, or the one the pyramids facade selected), so one extraction serves both. A mesh that carries no
    data variable shades by nothing and is drawn in the flat ``trimesh`` colour.

    Args:
        data: The ``MeshDataset`` the mesh branch received.

    Returns:
        ``(values, location)`` — the value array and ``"node"``/``"face"``, or ``(None, "node")`` when the
        mesh carries no variable to shade by.
    """
    from digitalearth.base.sources import MeshSource, get_source

    if not getattr(data, "variable_names", None):
        return None, "node"
    source = get_source(data)
    if not isinstance(source, MeshSource):
        return None, "node"
    z = source.z
    if z is None:
        return None, "node"
    return z.values, source.location


def _mesh_declares_crs(data: Any) -> bool:
    """Whether a mesh input carries a CRS on its ``MeshDataset`` wrapper (the bare ``Mesh2d`` never does, #557)."""
    from digitalearth.base.crs import declared_crs

    return declared_crs(data) is not None


def _is_3d_surfaces(data: Any) -> bool:
    """Whether a polygon input is a 3-D city model (LOD2 surfaces) rather than flat footprints (CM-3).

    A semantic city model handed over by ``pyramids-citymodels`` is a ``FeatureCollection`` of ``Polygon Z``
    boundary surfaces carrying a ``surface_type`` column; a plain footprint FC is 2-D. The former is drawn by
    :meth:`Scene3D.buildings` (real roofs/façades), the latter extruded. Read by duck-typing (no geopandas
    import): a ``surface_type`` column, or any geometry with a z coordinate.

    Args:
        data: The polygon input ``_quickmap_3d`` is about to draw.

    Returns:
        ``True`` for a 3-D surface collection, ``False`` for flat footprints or anything without a z.
    """
    columns = getattr(data, "columns", None)
    try:
        if columns is not None and "surface_type" in columns:
            return True
    except TypeError:
        pass
    has_z = getattr(getattr(data, "geometry", None), "has_z", None)
    try:
        return bool(has_z.any()) if has_z is not None else False
    except Exception:  # noqa: BLE001
        return False


def _draw_mesh_3d(scene: Any, data: Any, kwargs: dict[str, Any]) -> None:
    """Route a ``MeshDataset`` to :meth:`Scene3D.trimesh` for the ``backend="3d"`` path (#546, #557).

    Factored out of :func:`_quickmap_3d` so the dispatcher stays flat: the mesh render is the one family that
    both validates a ``kind`` and threads three seam-derived keywords, which together tipped the dispatcher's
    cognitive complexity over the limit (SonarCloud ``python:S3776``).

    The geometry comes from the bare ``Mesh2d`` (:func:`_mesh_of`); the per-node/face values and their
    location come off the same :class:`~digitalearth.base.sources.MeshSource` the static tier reads
    (:func:`_mesh_values_of`); and the mesh's CRS comes from the ``MeshDataset`` wrapper, since the bare
    ``Mesh2d`` does not carry it, so the surface reprojects into the scene. A caller's own
    ``values``/``location``/``source_crs`` (a direct call) wins over the seam-derived ones. ``kind`` is
    validated for the direct-call path only — public ``quickmap`` refuses a non-auto ``kind`` on this tier
    upstream (``_reject_unsupported``), so it only reaches here on a direct ``_quickmap_3d(..., kind=...)`` call.

    Args:
        scene: The ``Scene3D`` being built.
        data: The ``MeshDataset`` the mesh branch received.
        kwargs: The remaining ``quickmap`` keywords; mutated in place (``kind`` popped, the seam defaults
            set) before being splatted into ``trimesh``.

    Raises:
        ValueError: if ``kind`` is neither ``"auto"`` nor ``"trimesh"``.
    """
    from digitalearth.base.crs import declared_crs

    kind = kwargs.pop("kind", "auto")
    if kind not in ("auto", "trimesh"):
        raise ValueError(
            f"kind={kind!r} is not a renderer for a mesh on backend='3d'; it draws a mesh with "
            f"'trimesh', one PyVista surface of the mesh's own faces"
        )
    mesh_values, mesh_location = _mesh_values_of(data)
    kwargs.setdefault("values", mesh_values)
    kwargs.setdefault("location", mesh_location)
    kwargs.setdefault("source_crs", declared_crs(data))
    scene.trimesh(_mesh_of(data), **kwargs)


def _input_kind(data: PlottableData, caller: str) -> str:
    """Classify a `quickmap` input into the base layer kind its geometry draws — the decision, made once.

    This is the single input-type→kind decision every backend routes through (DE-24). The `isinstance`
    ladder, the empty-collection guard and the geometry check used to be re-derived once per backend — four
    hand-written ladders that could drift apart; here they are one. Each family returned is a data family in
    the shared kind registry's vocabulary (:data:`digitalearth.base.registry.KIND_TAKES`): a `Dataset` is
    `"raster"`, and a uniform `FeatureCollection` is `"points"`, `"lines"` or `"polygons"`.

    A collection whose geometries disagree is `"mixed"`. No tier draws one uniformly — the static and web
    tiers draw it as a marker map, the interactive tier hands it to a marker builder that cannot read one,
    and the 3-D tier refuses it by name — so `"mixed"` is *named* here and answered by each backend rather
    than guessed once for all of them. `"lines"` is named apart from `"points"` so each backend can hand a
    line collection to its own `lines` builder.

    Args:
        data: A pyramids `Dataset` (raster), `MeshDataset` (unstructured mesh) or `FeatureCollection`
            (vector), or an unsupported type.
        caller: Public function name to blame in a refusal — `"quickmap"` or `"quickplot"`.

    Returns:
        `"raster"` for a `Dataset`; `"mesh"` for a `MeshDataset`; `"points"`, `"lines"` or
        `"polygons"` for a uniform `FeatureCollection`; `"mixed"` for one whose geometry types
        disagree.

    Raises:
        ValueError: when a `FeatureCollection` is empty. Without this guard the all-`True` result of an
            empty `geom_type` check reads as polygons and the map draws nothing, silently.
        TypeError: when `data` is none of a `Dataset`, a `MeshDataset` or a `FeatureCollection`.

    Examples:
        - A raster and a line collection are each named by the family their geometry draws:
            ```python
            >>> import geopandas as gpd
            >>> from pyramids.dataset import Dataset
            >>> from pyramids.feature import FeatureCollection
            >>> from shapely.geometry import LineString
            >>> from digitalearth.api import _input_kind
            >>> _input_kind(Dataset.read_file("examples/data/acc4000.tif"), "quickmap")
            'raster'
            >>> reaches = [LineString([(0, 0), (5, 5)]), LineString([(1, 0), (6, 2)])]
            >>> _input_kind(FeatureCollection(gpd.GeoDataFrame(geometry=reaches, crs=4326)), "quickmap")
            'lines'

            ```
        - A point beside a polygon is neither family, and is named as that for the backend to answer:
            ```python
            >>> import geopandas as gpd
            >>> from pyramids.feature import FeatureCollection
            >>> from shapely.geometry import Point, box
            >>> from digitalearth.api import _input_kind
            >>> rows = [Point(0, 0), box(0, 0, 1, 1)]
            >>> _input_kind(FeatureCollection(gpd.GeoDataFrame(geometry=rows, crs=4326)), "quickmap")
            'mixed'

            ```
        - An empty collection is refused in the name of the function the caller called:
            ```python
            >>> import geopandas as gpd
            >>> from pyramids.feature import FeatureCollection
            >>> from digitalearth.api import _input_kind
            >>> _input_kind(FeatureCollection(gpd.GeoDataFrame(geometry=[], crs=4326)), "quickplot")
            Traceback (most recent call last):
                ...
            ValueError: quickplot got an empty FeatureCollection (nothing to draw)

            ```
        - So is an input that is none of the three types:
            ```python
            >>> from digitalearth.api import _input_kind
            >>> _input_kind([1.0, 2.0], "quickmap")
            Traceback (most recent call last):
                ...
            TypeError: quickmap cannot draw a list

            ```

    See Also:
        _drop_undrawable_geometries: Runs before this on every backend's path, so a row with no geometry
            does not make a uniform collection read as `"mixed"`.
        digitalearth.base.registry.KIND_TAKES: The vocabulary the family names are taken from.
    """
    from pyramids.netcdf.ugrid.dataset import MeshDataset

    # Before the Dataset branch for clarity only — a MeshDataset is not a Dataset subclass, unlike NetCDF.
    if isinstance(data, MeshDataset):
        return "mesh"
    if isinstance(data, Dataset):
        return "raster"
    if isinstance(data, FeatureCollection):
        if len(data) == 0:
            raise ValueError(
                f"{caller} got an empty FeatureCollection (nothing to draw)"
            )
        geometry = data.geometry.geom_type
        if geometry.isin(["Polygon", "MultiPolygon"]).all():
            return "polygons"
        if geometry.isin(["Point", "MultiPoint"]).all():
            return "points"
        if geometry.isin(["LineString", "MultiLineString"]).all():
            return "lines"
        return "mixed"
    raise TypeError(f"{caller} cannot draw a {type(data).__name__}")


def _drop_undrawable_geometries(data: PlottableData) -> PlottableData:
    """Return `data` without its undrawable (null or empty) geometry rows, before any tier classifies it.

    Only a `FeatureCollection` can carry such a row; a `Dataset` or `MeshDataset` has geometry for
    every cell and is returned unchanged. Every backend's path calls this before :func:`_input_kind`, because
    a null row has no `geom_type` and so makes a uniform collection read as `"mixed"` — on the matplotlib
    and web tiers that sent polygons to the marker builder. Two kinds of row have nothing to draw, and they
    also break the interactive (geoviews) and 3-D (PyVista) tiers outright:

    - a **null** (missing) geometry — `geom_type` is `None`/`NaN`, so geoviews' `geom_length` reads
      `geom_type` off `None` at render time and the 3-D tier's rejection message sorts a mix of `None`
      and strings; and
    - an **empty** geometry (`POLYGON EMPTY` …) — `geom_type` is a real string and `isna()` is
      `False`, so a null-only filter left it in, but it has no coordinates and the 3-D extrusion path
      crashes on it (`TypeError: Indices must be either a mask or an integer array-like`).

    Both are dropped before anything else looks at the geometry, the way a plotting library skips a row with
    nothing to draw. A collection whose rows are *all* undrawable filters to empty, which :func:`_input_kind`
    then rejects with its clear "empty FeatureCollection" error rather than letting the tier crash
    downstream (#624).

    Args:
        data: A pyramids `Dataset`/`MeshDataset` (returned unchanged) or a `FeatureCollection`.

    Returns:
        `data` itself when every geometry is drawable (the common case, so no copy is made); otherwise a
        new `FeatureCollection` with the null- and empty-geometry rows removed, carrying the same CRS.

    Examples:
        - A row with no geometry is left out, and what remains reads as the polygons it is:
            ```python
            >>> import geopandas as gpd
            >>> from pyramids.feature import FeatureCollection
            >>> from shapely.geometry import box
            >>> from digitalearth.api import _drop_undrawable_geometries, _input_kind
            >>> rows = [box(0, 0, 1, 1), None, box(2, 0, 3, 1)]
            >>> areas = FeatureCollection(gpd.GeoDataFrame(geometry=rows, crs=4326))
            >>> _input_kind(areas, "quickmap")
            'mixed'
            >>> kept = _drop_undrawable_geometries(areas)
            >>> len(kept), kept.epsg, _input_kind(kept, "quickmap")
            (2, 4326, 'polygons')

            ```
        - An empty geometry is left out as well, although it has a geometry type:
            ```python
            >>> import geopandas as gpd
            >>> from pyramids.feature import FeatureCollection
            >>> from shapely import wkt
            >>> from shapely.geometry import box
            >>> from digitalearth.api import _drop_undrawable_geometries
            >>> rows = [box(0, 0, 1, 1), wkt.loads("POLYGON EMPTY")]
            >>> areas = FeatureCollection(gpd.GeoDataFrame(geometry=rows, crs=4326))
            >>> len(areas), len(_drop_undrawable_geometries(areas))
            (2, 1)

            ```
        - A collection with nothing to leave out comes back as the same object, and so does a raster:
            ```python
            >>> import geopandas as gpd
            >>> from pyramids.dataset import Dataset
            >>> from pyramids.feature import FeatureCollection
            >>> from shapely.geometry import box
            >>> from digitalearth.api import _drop_undrawable_geometries
            >>> areas = FeatureCollection(gpd.GeoDataFrame(geometry=[box(0, 0, 1, 1)], crs=4326))
            >>> _drop_undrawable_geometries(areas) is areas
            True
            >>> raster = Dataset.read_file("examples/data/acc4000.tif")
            >>> _drop_undrawable_geometries(raster) is raster
            True

            ```

    See Also:
        _input_kind: The classification this runs before, which refuses what is left when nothing is.
    """
    if not isinstance(data, FeatureCollection):
        return data
    undrawable = data.geometry.isna() | data.geometry.is_empty
    if not undrawable.any():
        return data
    return data[~undrawable]


def _draw_polygons(scene: Any, data: FeatureCollection, kwargs: dict) -> None:
    """Draw a polygon collection as a ``choropleth`` when a ``column`` selects one, else as outlines.

    The one branch the three 2-D tiers share once :func:`_input_kind` has said the input is polygons: a
    ``column`` picks ``choropleth``, its absence ``polygons``. Consumed in place from ``kwargs`` so the
    remaining styling keywords forward unchanged. The 3-D tier extrudes polygons instead, so it keeps its
    own polygon draw rather than this one.

    Args:
        scene: The map (static, interactive or web) being built.
        data: The polygon ``FeatureCollection`` to draw.
        kwargs: The caller's remaining keywords; ``column`` is popped here, the rest are forwarded.
    """
    column = kwargs.pop("column", None)
    if column is not None:
        scene.choropleth(data, column=column, **kwargs)
    else:
        scene.polygons(data, **kwargs)


def _draw(scene: Map, data: PlottableData, kind: str, **kwargs) -> None:
    """Draw `data` on `scene` using the renderer implied by its type and `kind`.

    Dispatch is by input type: a `FeatureCollection` of polygons becomes a `choropleth` (when a
    `column` kwarg is given) or outline `polygons`; one of lines becomes `lines` (coloured by
    `column` when given); points, and a collection whose geometry types disagree, become `points`; a
    `Dataset` is rendered with the method the `kind` names (`field` for `"auto"`); and a `MeshDataset`
    is shaded face by face with `tripcolor`. An empty `FeatureCollection` is rejected up front — without
    the guard its all-`True` empty `geom_type` check would misclassify it as polygons and silently draw
    nothing.

    Args:
        scene: The :class:`Map` to draw on.
        data: A pyramids `Dataset` (raster), `MeshDataset` (unstructured mesh) or `FeatureCollection`
            (vector).
        kind: Raster renderer name (`"auto"` → `field`), or `"tripcolor"` for a mesh; ignored for vector
            input.
        **kwargs: Forwarded to the chosen `Map` draw method (e.g. `column`, `cmap`, `levels`).

    Raises:
        ValueError: if `data` is an empty `FeatureCollection` (nothing to draw); if `column` was
            given for point input, or for a collection whose geometry types disagree — it names a polygon
            fill and `Map.points` has no such parameter, so forwarding it produced an opaque cleopatra
            error instead of naming the keyword (review M19); if `kind` names a renderer a mesh does not
            have; or, from :func:`_renderer_for`, if a keyword contradicts the `kind` that already
            settles it.
        TypeError: if `data` is none of a `Dataset`, a `MeshDataset` or a `FeatureCollection`.

    Examples:
        - A line collection is drawn as one `lines` layer, which `column` colours:
            ```python
            >>> import geopandas as gpd
            >>> import matplotlib
            >>> matplotlib.use("Agg")
            >>> from pyramids.feature import FeatureCollection
            >>> from shapely.geometry import LineString
            >>> from digitalearth import Map
            >>> from digitalearth.api import _draw
            >>> reaches = [LineString([(0, 0), (5, 5)]), LineString([(1, 0), (6, 2)])]
            >>> table = gpd.GeoDataFrame({"flow": [1.0, 2.0]}, geometry=reaches, crs=4326)
            >>> with Map(crs=4326) as scene:
            ...     _draw(scene, FeatureCollection(table), "auto", column="flow")
            ...     [scene.get_layer(layer_id).kind for layer_id in scene.layer_ids]
            ...     scene.artist().get_array().tolist()
            ['lines']
            [1.0, 2.0]

            ```
        - On polygons the same keyword picks the choropleth, and without it the outlines are drawn:
            ```python
            >>> import geopandas as gpd
            >>> import matplotlib
            >>> matplotlib.use("Agg")
            >>> from pyramids.feature import FeatureCollection
            >>> from shapely.geometry import box
            >>> from digitalearth import Map
            >>> from digitalearth.api import _draw
            >>> cells = [box(0, 0, 1, 1), box(2, 0, 3, 1)]
            >>> areas = FeatureCollection(gpd.GeoDataFrame({"size": [1.0, 2.0]}, geometry=cells, crs=4326))
            >>> with Map(crs=4326) as scene:
            ...     _draw(scene, areas, "auto", column="size")
            ...     _draw(scene, areas, "auto")
            ...     [scene.get_layer(layer_id).kind for layer_id in scene.layer_ids]
            ['choropleth', 'polygons']

            ```
        - On points it is refused by name, before anything is drawn:
            ```python
            >>> import geopandas as gpd
            >>> import matplotlib
            >>> matplotlib.use("Agg")
            >>> from pyramids.feature import FeatureCollection
            >>> from shapely.geometry import Point
            >>> from digitalearth import Map
            >>> from digitalearth.api import _draw
            >>> table = gpd.GeoDataFrame({"name": ["a", "b"]}, geometry=[Point(0, 0), Point(1, 1)], crs=4326)
            >>> with Map(crs=4326) as scene:
            ...     try:
            ...         _draw(scene, FeatureCollection(table), "auto", column="name")
            ...     except ValueError as error:
            ...         print(str(error).split(";")[0])
            ...     scene.layer_ids
            column='name' fills polygons and has no meaning for point input
            []

            ```

    See Also:
        _input_kind: Names the family each branch here answers.
        _draw_polygons: The polygon branch, shared with the interactive and web paths.
        _quickmap_matplotlib: The caller, which leaves out the rows with nothing to draw first.
    """
    family = _input_kind(data, "quickmap")
    if family == "raster":
        method, picked = _renderer_for(_STATIC_RASTER_KINDS, kind, kwargs, "quickmap")
        getattr(scene, method)(data, **picked, **kwargs)
        return
    if family == "mesh":
        # `tripcolor` is the render that shades a face its own colour, which is what a mesh carrying
        # face-located values is; it also draws node-located values, by averaging each triangle's nodes.
        if kind not in ("auto", "tripcolor"):
            raise ValueError(
                f"kind={kind!r} is not a renderer for a mesh; quickmap draws one with 'tripcolor', which "
                f"shades each face. Contour a node-located mesh with Map.tricontourf() directly."
            )
        scene.tripcolor(data, **kwargs)
        return
    if family == "polygons":
        _draw_polygons(scene, data, kwargs)
        return
    if family == "lines":
        # Lines have their own builder, which takes `column` to colour them; on the marker branch below a
        # river network came out as a scatter of its vertices and a column was refused as a polygon fill.
        scene.lines(data, **kwargs)
        return
    # points / mixed → a marker map, as this tier has always drawn a vector with no builder of its own.
    if "column" in kwargs:
        # `Map.points` has no fill column: it sizes markers by `size_column` and colours them from
        # the collection's own value column. Forwarding `column` reached cleopatra, which answered
        # with its own keyword list and never named the caller's parameter (review M19).
        raise ValueError(
            f"column={kwargs['column']!r} fills polygons and has no meaning for point input; "
            "size the markers with size_column=, or drop column="
        )
    scene.points(data, **kwargs)


def quickmap(
    data: PlottableData,
    *,
    crs: Any = _UNSET,
    kind: str = "auto",
    variable: str | None = None,
    domain: Any = _UNSET,
    basemap: bool | str | Any = False,
    coastlines: Any = _UNSET,
    colorbar: Any = _UNSET,
    backend: str = "static",
    scene_kw: Mapping[str, Any] | None = None,
    off_screen: bool | None = None,
    inline: str | None = None,
    **kwargs,
) -> Any:
    """Build a finished map from a single pyramids object in one call.

    Args:
        data: A pyramids `Dataset` (raster), `FeatureCollection` (points, lines or polygons) or
            `MeshDataset` (an unstructured mesh, drawn on the backends :data:`MESH_BACKENDS` lists). A
            row of a `FeatureCollection` whose geometry is missing or empty is left out before the input
            is classified, on every backend.
        crs: Display CRS for the map (`backend="static"`/`"interactive"`, where it defaults to `3857`, and
            `"web"`, which accepts only `4326`). With `backend="3d"` the scene is drawn in it; left out, the 3-D
            scene takes the data's own CRS.
        kind: Renderer for raster input (`"auto"` → `imshow`, which the `field` method draws; or
            `contourf`/`contour`/`pcolormesh`).
            `backend="static"`/`"interactive"` only — the web tier picks its own renderer and the 3-D
            tier has no 2-D analogue — so naming a renderer on those is refused, while `"auto"` (asking for
            nothing) is accepted anywhere.
        variable: Which variable to draw from a NetCDF container or a UGRID mesh, either of which
            otherwise draws its **first**.
            Every backend honours it, because it selects the input rather than asking anything of a
            renderer. Naming one for a non-NetCDF input, or one the container does not carry, is refused by
            name. To choose a slice of a variable that carries a band/time dimension, pass `band=` (1-based)
            alongside it; without one, the first slice is drawn and a warning names how many there were.
        domain: Optional named region / bbox to set the extent. Honoured by `backend="static"` (its fixed
            extent) and by `backend="3d"` (it frames the camera on the region); the `"interactive"` and
            `"web"` tiers pan and zoom instead, so passing it to those is refused by name.
        basemap: The basemap to draw beneath the data: `False` for none, `True` for the backend's
            default source, or the source itself — a cleopatra provider name, an `xyzservices`
            `TileProvider`, or a **keyed** preset name such as `"Planet.NICFI"` — forwarded to the
            backend's basemap method. Unreachable tiles are tolerated and warned about; a request the
            backend cannot satisfy (an unknown preset, a missing credential) is raised. Honoured by
            `"matplotlib"`, `"interactive"`, `"web"` and `"3d"`; on `"3d"` the tiles are EPSG:3857, so
            the automatic `basemap=` is applied only when the scene is built in EPSG:3857 and skipped with a
            warning otherwise (place tiles over other CRSes with `Scene3D.basemap` directly). `basemap=False`
            is accepted anywhere.
        coastlines: When True, overlay coastlines (tolerated and warned about if the assets are
            unreachable). `backend="static"`/`"interactive"` only. `coastlines=True` on another backend is
            refused: the 3-D scene and the web map draw coastlines through their own `coastlines()` method,
            which this keyword is not wired to, so call that on the scene this returns.
            `coastlines=False` — which asks for nothing — is accepted anywhere.
        colorbar: Whether the map carries a colour key for the drawn layer. `True` is the default and
            adds one **if there is one to draw**; `False` draws none. Every backend accepts it, so the
            same call is valid everywhere (#254), but each reaches its own mechanism: `matplotlib` builds
            a colorbar, `interactive` toggles one, `3d` shows or hides the scalar bar, and `web`
            builds :meth:`~digitalearth.web.legends.legend.LegendMixin.legend`.

            `False` is the half that is genuinely uniform: it reliably means "no key" on all four.
            `True` is not one behaviour but two. On `matplotlib` and `web` it **actively builds** a
            key; on `interactive` and `3d` it is **passive** — it leaves the builder's or engine's own
            default in place, which for PyVista means a scalar bar iff the layer carries scalars. Only
            `False` acts on those two.

            What "nothing to draw" means also differs, and both active tiers skip **silently** rather than
            warning. `matplotlib` builds a colorbar for almost any mappable layer, and skips when the last
            layer has no mappable or is categorical. `web` keys only a **classification** — what a builder
            recorded in :attr:`~digitalearth.web.core.base.WebMapBase.last_legend` — so an unclassified layer gets
            nothing. The split is not raster-vs-vector: the same unclassified polygon layer gets a colorbar
            on `matplotlib` and no key on `web`, and every raster falls on the empty side there because
            `field` records no classification. Giving the web tier a continuous ramp key for a raster
            is tier work, not part of this argument's contract. Neither active tier logs when it skips: the
            `matplotlib` path warns only if its builder refuses, and the `web` path lets a refusal
            surface, since past the guard only a malformed classification can raise.

            The *tier methods* also still differ in shape — a builder that takes content on
            `matplotlib`/`web`, a visibility flag on `interactive` — and unifying those names is
            Core-contract work (U-3).
        backend: `"matplotlib"` (default, and also accepted as `"static"`) returns a static
            :class:`Map`; `"interactive"` returns a
            pan/zoom :class:`~digitalearth.interactive.map.InteractiveMap` (needs the `interactive`
            extra); `"3d"` returns a :class:`~digitalearth.three_d.scene3d.Scene3D` (needs the `3d`
            extra); `"web"` returns a :class:`~digitalearth.web.map.WebMap` (MapLibre + deck.gl; needs the
            `web` extra) — all fed from the same input-type dispatch. Which of the arguments above each one
            honours is :data:`BACKEND_CAPABILITIES`; anything else you pass it is refused, not dropped.
        scene_kw: Settings for the scene itself, as opposed to the render — the HoloViz tier's
            `width`/`height`/`tiles`, the web tier's `center`/`zoom`/`style`, the
            matplotlib tier's `figsize`. A tier reads these only while the scene is built, and
            this call builds it, so they are unreachable otherwise. They live in their own mapping
            because a name alone cannot say which object it is for: `height` is the web map's
            pixel height *and* an extrusion height, and the HoloViz tier sizes a Datashader canvas
            from `width`/`height` taken out of a builder's `**opts`. Anything outside this
            mapping is the render's.
        off_screen: First-class `backend="3d"` setting (#583): render without opening a window.
            `None` (default) follows the `three_d.off_screen` option; `True`/`False` overrides it for
            this call. Refused on any other backend. Equivalent to `scene_kw={"off_screen": …}`, promoted so
            a seam-only caller can pass it as a plain keyword — giving it **both** ways at once is refused rather
            than one silently winning.
        inline: First-class setting honoured by `backend="web"` (#583) and `backend="interactive"` (#634):
            how the map renders inline — `"static"` serves a self-contained HTML map (no live widget/kernel
            needed, so a saved/exported notebook still renders), `"widget"` the live widget, `"auto"`
            decides per the stack (`"auto"` resolves to `"widget"` on the interactive tier). `None`
            (default) follows that tier's `inline` option (`web.inline` / `interactive.inline`). Refused
            on `backend="static"` and `backend="3d"`.
        **kwargs: Forwarded to the underlying draw method (e.g. `cmap`, `levels`, `column`;
            `z_exaggeration`/`height`/`size` for `backend="3d"`). On `backend="static"`, `column`
            fills polygons and colours lines. Points, and a collection of mixed geometry, are drawn there
            by `Map.points`, which sizes markers by `size_column` instead, so `column` on those is refused
            by name rather than forwarded.

    Returns:
        The decorated :class:`Map`, an :class:`InteractiveMap` when `backend="interactive"`, a
        :class:`Scene3D` when `backend="3d"`, or a :class:`WebMap` when `backend="web"`.

    Raises:
        CapabilityError: for a `crs`/`domain`/`basemap`/`coastlines`/`kind` the chosen backend
            cannot honour — the message names both the parameter and the backend, and adds the reason that
            tier's own declaration gave. It subclasses `ValueError`, so existing handlers still catch it.
        ValueError: for an unknown `backend`, for `column` on point input to the static backend, for an empty
            `FeatureCollection` — or one whose every row has a null or empty geometry, since those rows
            are left out first — which would otherwise draw nothing in silence, and for a keyword that
            contradicts the `kind` it was written beside — `kind="contourf"` *is* `filled=True`, so
            naming both says one thing twice and disagrees. `colorbar` is never refused, since every
            backend honours it. Also for a `variable` the input does not carry (or names on an input
            with no variables to choose from), and for a `kind` other than `"tripcolor"` on a mesh,
            which has only the one render.
        TypeError: if `data` is none of a `Dataset`, a `FeatureCollection` or a `MeshDataset`;
            for a `MeshDataset` on a backend that declares no mesh render (:data:`MESH_BACKENDS` lists
            the tiers that do); and, on `backend="3d"`, for a `FeatureCollection` whose geometry
            types disagree, which no 3-D builder draws.

    Examples:
        - One call turns a raster into a finished map with a colorbar:
            ```python
            >>> import matplotlib
            >>> matplotlib.use("Agg")
            >>> from pyramids.dataset import Dataset
            >>> from digitalearth.api import quickmap
            >>> ds = Dataset.read_file("examples/data/acc4000.tif")
            >>> m = quickmap(ds, crs=ds.epsg)
            >>> len(m.layers)
            1
            >>> len(m.fig.axes)  # main axes + colorbar
            2

            ```
        - Disable the colorbar to keep a single axes:
            ```python
            >>> import matplotlib
            >>> matplotlib.use("Agg")
            >>> from pyramids.dataset import Dataset
            >>> from digitalearth.api import quickmap
            >>> ds = Dataset.read_file("examples/data/acc4000.tif")
            >>> m = quickmap(ds, crs=ds.epsg, colorbar=False)
            >>> len(m.fig.axes)
            1

            ```
        - A parameter the backend cannot honour is refused by name, instead of being silently dropped:
            ```python
            >>> from pyramids.dataset import Dataset
            >>> from digitalearth.api import quickmap
            >>> ds = Dataset.read_file("examples/data/acc4000.tif")
            >>> try:
            ...     quickmap(ds, backend="3d", kind="imshow")
            ... except ValueError as error:
            ...     print(str(error).split(";")[0])
            kind= is not supported by backend='3d'

            ```
        - A line collection is drawn as lines, and a column colours them and brings the colorbar:
            ```python
            >>> import geopandas as gpd
            >>> import matplotlib
            >>> matplotlib.use("Agg")
            >>> from pyramids.feature import FeatureCollection
            >>> from shapely.geometry import LineString
            >>> from digitalearth.api import quickmap
            >>> reaches = [LineString([(0, 0), (5, 5)]), LineString([(1, 0), (6, 2)])]
            >>> table = gpd.GeoDataFrame({"flow": [1.0, 2.0]}, geometry=reaches, crs=4326)
            >>> with quickmap(FeatureCollection(table), crs=4326, column="flow") as m:
            ...     [m.get_layer(layer_id).kind for layer_id in m.layer_ids]
            ...     len(m.fig.axes)
            ['lines']
            2

            ```
        - A row with no geometry is left out first, so the polygons beside it are still drawn as polygons
          and not as the markers a collection of mixed geometry gets:
            ```python
            >>> import geopandas as gpd
            >>> import matplotlib
            >>> matplotlib.use("Agg")
            >>> from pyramids.feature import FeatureCollection
            >>> from shapely.geometry import box
            >>> from digitalearth.api import quickmap
            >>> rows = [box(0, 0, 1, 1), None, box(2, 0, 3, 1)]
            >>> areas = FeatureCollection(gpd.GeoDataFrame(geometry=rows, crs=4326))
            >>> with quickmap(areas, crs=4326) as m:
            ...     [m.get_layer(layer_id).kind for layer_id in m.layer_ids]
            ['polygons']

            ```
        - A backend answers to the name of the engine it draws with as well as to its own:
            ```python
            >>> import matplotlib
            >>> matplotlib.use("Agg")
            >>> from pyramids.dataset import Dataset
            >>> from digitalearth.api import BACKEND_ALIASES, quickmap
            >>> BACKEND_ALIASES["mpl"]
            'static'
            >>> ds = Dataset.read_file("examples/data/acc4000.tif")
            >>> with quickmap(ds, crs=ds.epsg, backend="mpl") as m:
            ...     m.layer_ids
            ['raster-1']

            ```

    See Also:
        quickplot: The same call under its other name.
        to_backend: Draws the figure one backend described on another.
        BACKEND_CAPABILITIES: Which of the arguments above each backend honours.
        BACKEND_ALIASES: The other names a backend answers to.
        MESH_BACKENDS: The backends that draw a `MeshDataset`.
    """
    backend = _known_backend(backend)
    # Refuse before anything is built, so a rejected call never leaves a half-made figure or VTK plotter.
    _reject_unsupported(
        backend,
        crs=crs,
        kind=kind,
        domain=domain,
        basemap=basemap,
        coastlines=coastlines,
        colorbar=colorbar,
    )
    _reject_scene_option(backend, off_screen=off_screen, inline=inline)
    _reject_scene_kw_conflict(scene_kw, off_screen=off_screen, inline=inline)
    # Select the input before any backend is built: `variable=` is about which field is drawn, so it is
    # answered the same way for all four tiers.
    # Refuse first, then narrow: narrowing a mesh the chosen backend cannot draw is work thrown away,
    # and `_reject_mesh_backend` only needs the input's type (round-2 N4).
    _reject_mesh_backend(data, backend)
    data = _pinned_variable(data, variable)
    # Past the gate, fill in the defaults the surviving backends share; an omitted `crs` is the backend's own.
    asked = {
        "crs": crs,
        "kind": kind,
        "domain": None if domain is _UNSET else domain,
        "basemap": basemap,
        "coastlines": False if coastlines is _UNSET else coastlines,
        "colorbar": True if colorbar is _UNSET else colorbar,
        "off_screen": off_screen,
        "inline": inline,
    }
    row = _BACKENDS[backend]
    return row.builder()(data, scene_kw=scene_kw, **row.arguments(asked), **kwargs)


def to_backend(figure: FigureSpec, backend: str = "static", **scene_kwargs: Any) -> Any:
    """Render an engine-neutral :class:`~digitalearth.base.spec.FigureSpec` on a chosen ``backend`` (U-6).

    The inverse of every tier's :attr:`figure_spec`: where that describes a built scene *as data*, this
    replays the description onto a fresh scene of the named ``backend`` by handing the whole figure to that
    tier's own ``from_figure``. So nothing here renders — it only dispatches, reusing the same lazy backend
    seam ``quickmap`` does (DE-24), so importing ``api`` still loads no renderer until one is asked for.

    **Every backend renders a figure it itself described** — the round trip the seam exists for: a scene's
    :attr:`figure_spec`, optionally through ``to_dict()``/``from_dict()``, drawn again on the same backend,
    carrying kinds, sources, draw order, visibility and the portable half of each layer's colour encoding.

    **Cross-tier — a figure one 2-D tier described drawn on *another* — works across the three 2-D tiers**
    (``matplotlib``, ``interactive``, ``web``): the foreign recipe name (``via``) is retargeted to the drawing
    tier's own, and each tier's drawers fill the resolved style a portable figure does not carry (a raster's
    ``cmap``/``vmin``/``vmax``, a vector's element type and paint) from their own defaults. It is exercised for
    raster fields and vector layers — a raster classified with ``scheme=`` too, graduated or categorical, whose
    classes travel in the layer's colour encoding and are painted and keyed alike on all three tiers
    (:mod:`digitalearth.base.raster_classes`). ``labels`` and ``text`` travel as well: what they say and where goes to
    every tier, and the static and web tiers also hand each other the size and the colours. A number or date format and
    a label's placement stay with the tier that offers them. A ``choropleth`` keeps its column, the limits of its
    classes, its colormap and the opacity the caller asked for; without a colormap of its own it takes the new tier's,
    and its outline, and what ``restyle()`` changed later, stay with the tier that drew it. One whose areas were worked
    out while it was drawn, such as the cells of ``voronoi()`` or the scaled areas of ``cartogram()``, is refused by
    name. A less-common kind whose target drawer still reads a builder prop not yet defaulted raises from inside that
    drawer. The **3-D** tier is not a cross-tier target — it draws terrain and volumes, not the flat fields and vectors
    a 2-D figure carries — so ``to_backend(fig, "3d")`` draws only a figure the 3-D tier itself described. A figure with
    an ``object:`` (in-memory) source replays in-process but cannot be stored (``to_dict`` refuses it).

    Args:
        figure: The :class:`~digitalearth.base.spec.FigureSpec` to draw, from another scene's
            :attr:`figure_spec` (optionally through ``to_dict()``/``from_dict()``).
        backend: ``"matplotlib"`` (the default, and also accepted as ``"static"`` — the name
            pyramids' plot-backend registry serves this tier under), ``"interactive"`` (HoloViz),
            ``"web"``
            (MapLibre + deck.gl) or ``"3d"`` (PyVista). Validated against :data:`BACKEND_CAPABILITIES`.
        **scene_kwargs: Forwarded to the tier's constructor (e.g. ``strict``, ``figsize``, ``off_screen``).
            A ``crs=`` here overrides the one the figure's view carries on the static, interactive and 3-D
            tiers; the web tier renders in EPSG:4326 only, so a ``crs=`` other than that is refused, not
            applied.

    Returns:
        The built tier scene (``Map`` / ``InteractiveMap`` / ``WebMap`` / ``Scene3D``), the same return
        contract as :func:`quickmap`.

    Raises:
        ValueError: if ``backend`` is not one of the four, or if ``figure`` has more than one panel (each
            tier renders a single panel, so a multi-panel figure is refused rather than silently flattened), or if a
            ``choropleth`` does not say which column colours it.
        TypeError: if ``figure`` is not a :class:`~digitalearth.base.spec.FigureSpec`.

    Examples:
        - An unknown backend is refused by name, before anything is built:
            ```python
            >>> from digitalearth.api import to_backend
            >>> to_backend("anything", backend="nope")  # doctest: +ELLIPSIS
            Traceback (most recent call last):
                ...
            ValueError: unknown backend 'nope'; choose 'static' (or 'matplotlib'), ...

            ```

        A round-trip example — build a scene, store it, draw it again — lives on each tier's ``from_figure``
        (e.g. :meth:`digitalearth.three_d.Scene3D.from_figure`).
    """
    backend = _known_backend(backend)
    from digitalearth.base.spec import FigureSpec

    if not isinstance(figure, FigureSpec):
        # Caught here, not deep inside a tier's from_figure, where a non-figure fails with an opaque
        # `AttributeError` on `.panels` that names neither the argument nor the type expected.
        raise TypeError(
            f"to_backend draws a FigureSpec; got {type(figure).__name__}. Pass a scene's `figure_spec` "
            f"(optionally through to_dict()/from_dict())."
        )
    if len(figure.panels) != 1:
        # Each of the four tiers renders one panel, and a tier's `from_figure` reads only `panels[0]` for the
        # view while drawing the whole layer tree — so a valid multi-panel figure (panels in different CRSs,
        # each showing a subset) would be silently flattened into panel 0's view. Refuse it by name rather
        # than draw the wrong picture; a caller splits a `grid()`-composed figure into one per panel.
        raise ValueError(
            f"to_backend draws a single-panel figure; got {len(figure.panels)} panels. Each tier renders "
            f"one panel, so split a multi-panel figure (e.g. from grid()) into one figure per panel."
        )
    return _BACKENDS[backend].scene_class().from_figure(figure, **scene_kwargs)


def _scene_of(
    scene_class: Any, scene_kw: Mapping[str, Any] | None, **seeded: Any
) -> Any:
    """Build a tier scene from the caller's ``scene_kw`` and this backend's own seeded values.

    A tier scene takes some settings only while it is being built, and `quickmap` builds the scene
    itself — so without a way to pass them, they are out of reach of a one-call plot. Deciding *by
    name* which of a call's keywords are the scene's cannot work: `height` is the web map's pixel
    height and `WebMap.extrusion`'s extrusion height, and the HoloViz tier takes `width`/`height`
    out of a builder's `**opts` to size a Datashader canvas without declaring them anywhere. A name
    carries no information about which object it is for.

    So the caller says. `scene_kw` is the scene's; every other keyword is the render's. No name can
    be ambiguous, because the two never share a namespace — the same separation matplotlib draws
    with `subplot_kw` and `gridspec_kw`.

    A key the constructor does not take is refused by the constructor itself, naming it, which is
    the behaviour of that class as documented; `scene_kw` means "these are for the scene", so its
    contents get the scene's own answer rather than a second opinion from here.

    Args:
        scene_class: The tier's scene class.
        scene_kw: The caller's construction settings, or `None`.
        **seeded: Values this backend decides itself (e.g. its default `crs`). A `scene_kw` entry of
            the same name wins, so the caller can override a default this function would otherwise
            impose.

    Returns:
        The constructed scene.

    Raises:
        TypeError: from the constructor, for a `scene_kw` key it does not take.

    Examples:
        - The caller's settings reach the constructor, with the backend's defaults behind them:
            ```python
            >>> from digitalearth.api import _scene_of
            >>> class Scene:
            ...     def __init__(self, *, crs=None, zoom=None):
            ...         self.crs, self.zoom = crs, zoom
            >>> scene = _scene_of(Scene, {"zoom": 6}, crs=3857)
            >>> scene.crs, scene.zoom
            (3857, 6)

            ```
        - A caller's value overrides the backend's seeded one:
            ```python
            >>> from digitalearth.api import _scene_of
            >>> class Scene:
            ...     def __init__(self, *, crs=None):
            ...         self.crs = crs
            >>> _scene_of(Scene, {"crs": 4326}, crs=3857).crs
            4326

            ```
        - No `scene_kw` leaves the backend's own values untouched:
            ```python
            >>> from digitalearth.api import _scene_of
            >>> class Scene:
            ...     def __init__(self, *, crs=None, zoom=None):
            ...         self.crs, self.zoom = crs, zoom
            >>> scene = _scene_of(Scene, None, crs=3857)
            >>> scene.crs, scene.zoom
            (3857, None)

            ```

    See Also:
        quickmap: The entry point that takes ``scene_kw`` and hands it to one of the four tier
            helpers, each of which builds its scene through this function.
    """
    return scene_class(**{**seeded, **(scene_kw or {})})


def _quickmap_matplotlib(
    data: PlottableData,
    *,
    scene_kw: Mapping[str, Any] | None = None,
    crs: Any,
    kind: str,
    domain: Any,
    basemap: bool | str | Any,
    coastlines: bool,
    colorbar: bool,
    **kwargs,
) -> Map:
    """Build a finished :class:`~digitalearth.static.map.Map` from `data` (the default backend's path).

    The fourth of the per-tier builders, so `quickmap` itself is one dispatch table rather than a dispatch
    table with one tier's assembly inlined after it. The steps are the ones the default path always took, in
    the order it took them, with one put in front: a row whose geometry is missing or empty is left out
    before the input is classified (:func:`_drop_undrawable_geometries`), so such a row cannot make a
    polygon collection read as mixed and be drawn as markers.

    Args:
        data: A pyramids `Dataset` (raster), `MeshDataset` (unstructured mesh) or `FeatureCollection`
            (vector).
        crs: Display CRS for the map.
        scene_kw: Construction settings for the scene, kept out of `**kwargs` so no name has to
            be guessed at (see :func:`_scene_of`).
        kind: Raster renderer (`"auto"` → `imshow`, drawn by `Map.field`).
        domain: A named region / bbox to frame on, or `None` to leave the extent to the data.
        basemap: `True` for the backend's default tile source, or the source itself.
        coastlines: When True, overlay coastlines.
        colorbar: Whether the map carries a colour key, where the drawn layer has one to carry. `False`
            records the key switched off and takes off the swatch legend a categorical fill's glyph drew of
            its own accord, rather than leaving a key the caller asked against — the same thing the
            interactive and 3-D paths mean by it.
        **kwargs: Forwarded to the chosen builder (e.g. `cmap`, `column`).

    Returns:
        The decorated map.

    Raises:
        ValueError: if `data` is an empty `FeatureCollection`, or one in which no row has a geometry to
            draw; if `column` is given for point input; or if a keyword contradicts the `kind` (all three
            from :func:`_draw`).
        TypeError: if `data` is none of a `Dataset`, a `MeshDataset` or a `FeatureCollection`.

    Examples:
        - A raster becomes a map of one layer, with the colorbar axes beside the map's own:
            ```python
            >>> import matplotlib
            >>> matplotlib.use("Agg")
            >>> from pyramids.dataset import Dataset
            >>> from digitalearth.api import _quickmap_matplotlib
            >>> ds = Dataset.read_file("examples/data/acc4000.tif")
            >>> asked = {"kind": "auto", "domain": None, "basemap": False, "coastlines": False}
            >>> with _quickmap_matplotlib(ds, crs=ds.epsg, colorbar=True, **asked) as m:
            ...     m.layer_ids
            ...     len(m.fig.axes)
            ['raster-1']
            2

            ```
        - A row with no geometry is left out, so the two polygons beside it are drawn as polygons:
            ```python
            >>> import geopandas as gpd
            >>> import matplotlib
            >>> matplotlib.use("Agg")
            >>> from pyramids.feature import FeatureCollection
            >>> from shapely.geometry import box
            >>> from digitalearth.api import _quickmap_matplotlib
            >>> rows = [box(0, 0, 1, 1), None, box(2, 0, 3, 1)]
            >>> areas = FeatureCollection(gpd.GeoDataFrame(geometry=rows, crs=4326))
            >>> asked = {"kind": "auto", "domain": None, "basemap": False, "coastlines": False}
            >>> with _quickmap_matplotlib(areas, crs=4326, colorbar=True, **asked) as m:
            ...     [m.get_layer(layer_id).kind for layer_id in m.layer_ids]
            ['polygons']

            ```
        - When no row has a geometry, nothing is left to draw and the call says so:
            ```python
            >>> import geopandas as gpd
            >>> import matplotlib
            >>> matplotlib.use("Agg")
            >>> from pyramids.feature import FeatureCollection
            >>> from digitalearth.api import _quickmap_matplotlib
            >>> nothing = FeatureCollection(gpd.GeoDataFrame(geometry=[None, None], crs=4326))
            >>> asked = {"kind": "auto", "domain": None, "basemap": False, "coastlines": False}
            >>> _quickmap_matplotlib(nothing, crs=4326, colorbar=True, **asked)
            Traceback (most recent call last):
                ...
            ValueError: quickmap got an empty FeatureCollection (nothing to draw)

            ```

    See Also:
        quickmap: The public entry point, which refuses what this backend cannot honour before it calls
            this.
        _draw: Draws the input on the map this builds.
        _drop_undrawable_geometries: Leaves out the rows with nothing to draw.
    """
    from digitalearth.static import Map

    scene = _scene_of(Map, scene_kw, crs=crs, domain=domain)
    # A null or empty geometry row has nothing to draw and no family of its own: left in, one null row made
    # a polygon collection read as "mixed" and reach `Map.points`. Dropped before the input is classified, as
    # the interactive and 3-D paths do; a collection with no drawable row is then refused as empty.
    data = _drop_undrawable_geometries(data)
    _draw(scene, data, kind, **kwargs)
    if coastlines:
        _best_effort("coastlines", scene.coastlines)
    if basemap:
        # `True` means "the backend's default source"; anything else names the source and is forwarded, so a
        # keyed preset reaches Map.basemap instead of being silently reduced to the default.
        _best_effort("basemap", scene.basemap, _basemap_source(basemap))
    if domain is not None:
        scene.set_domain()
    if _has_a_key_to_draw(scene):
        # Asked either way, because `colorbar=False` is a decision to record and a key to take off rather
        # than a call to skip. A map with nothing coloured by a value has no key to switch, so the gate
        # above still stands between the two. Reached through the one seam the four backends share.
        _add_key("static", scene, visible=colorbar)
    return scene


def _has_a_key_to_draw(scene: Map) -> bool:
    """Whether any layer on the map is one a colour key can describe.

    Asked of the **description** rather than of the last registered artist (order 24). The old reading was
    ``scene.layers[-1]``, which is the last layer that registered a mappable — so a coastline or a basemap
    drawn after the data answered for the data, and ``quickmap(ds, coastlines=True)`` decided whether to key
    a raster by looking at a coastline.

    It used to ask :func:`~digitalearth.static.legends.legend.bar_refusal` — "can a **bar** describe this?" — and so
    answered `False` for a categorical fill, which is a layer with a key, just not that one. Choosing
    between the two is :func:`_add_static_key`'s job; the question here is only whether there is anything to
    explain (review M6).

    Args:
        scene: The map that was just drawn.

    Returns:
        `False` for a map where nothing is coloured by a value — no layers, a globe fill, an outline-only
        polygon draw.
    """
    return bool(scene._color_keyed())


def _basemap_source(basemap: Any) -> Any:
    """Translate the ``basemap`` argument into the source a backend's basemap method takes.

    Args:
        basemap: The ``quickmap`` argument — ``True`` for the backend default, or a provider name /
            ``TileProvider`` / keyed preset name.

    Returns:
        ``None`` (the backend's own default) for a plain ``True``, else ``basemap`` unchanged.
    """
    return None if basemap is True else basemap


def quickplot(data: PlottableData, **kwargs) -> Any:
    """Alias of :func:`quickmap` — build a finished map from ``data`` in one call.

    Args:
        data: A pyramids ``Dataset`` or ``FeatureCollection`` to draw.
        **kwargs: Forwarded to :func:`quickmap` unchanged — ``crs``, ``domain``, ``basemap``,
            ``coastlines``, ``colorbar``, ``kind``, ``backend`` and the styling kwargs the chosen
            builder takes.

    Returns:
        Whatever :func:`quickmap` built for the chosen backend: a :class:`Map` by default, else an
        ``InteractiveMap``, a ``Scene3D`` or a ``WebMap``.

    Raises:
        CapabilityError: as :func:`quickmap` raises it, for an argument the chosen backend cannot honour.
        ValueError: as :func:`quickmap` raises it, for an unknown ``backend``, an empty collection, or a
            keyword that contradicts the ``kind`` it was written beside.
        TypeError: as :func:`quickmap` raises it, for input that is neither a ``Dataset`` nor a
            ``FeatureCollection``.
    """
    return quickmap(data, **kwargs)


#: The interactive tier's renderer for each ``kind`` `quickmap` accepts, as ``{kind: (method, keywords)}``.
#: A kind absent from this table is refused by name rather than drawn as something the caller did not ask
#: for.
#:
#: The same shape as :data:`_STATIC_RASTER_KINDS`, and for the reason that table gives: a ``kind`` names a
#: **renderer**, and telling ``contour`` from ``contourf`` is an *argument* to one method rather than a
#: second method's name. Naming a method alone was not enough to say it, so ``contourf`` reached a second
#: spelling this tier used to carry, which took no ``interval=`` — and ``interval=`` then fell through
#: ``**opts`` to HoloViews, which refused it as an unknown style option (review H3). That second spelling has
#: since been deleted, so there is one ``contours`` here as well. The tables stay separate because the tiers
#: really do spell their methods differently; what they now share is the ability to carry the keyword that
#: picks the render.
_INTERACTIVE_RASTER_KINDS = {
    "auto": ("field", {}),
    "imshow": ("field", {}),
    "contour": ("contours", {"filled": False}),
    "contourf": ("contours", {"filled": True}),
    "pcolormesh": ("quadmesh", {}),
}


def _draw_interactive_raster(
    scene: Any, data: Dataset, kind: str, kwargs: dict
) -> None:
    """Draw a raster with the interactive renderer `kind` names.

    Args:
        scene: The ``InteractiveMap`` being built.
        data: The raster to draw.
        kind: The renderer's `quickmap` spelling.
        kwargs: The caller's remaining keywords.

    Raises:
        ValueError: if `kind` names a renderer this tier does not have. It used to fall back to the
            tier's own default raster builder — `field` — and draw something the caller never asked
            for; the matplotlib backend has always refused it (review M7). And, from
            :func:`_renderer_for`, if a keyword contradicts the ``kind`` that already settles it.
    """
    if kind not in _INTERACTIVE_RASTER_KINDS:
        renderers = ", ".join(repr(name) for name in sorted(_INTERACTIVE_RASTER_KINDS))
        raise ValueError(
            f"kind={kind!r} is not a renderer of backend='interactive'; use one of {renderers}"
        )
    method, picked = _renderer_for(_INTERACTIVE_RASTER_KINDS, kind, kwargs, "quickmap")
    getattr(scene, method)(data, **picked, **kwargs)


def _decorate_interactive(scene: Any, basemap: Any, coastlines: bool) -> None:
    """Add the decoration `quickmap` asks for, in the order the tier draws it.

    Args:
        scene: The ``InteractiveMap`` being built.
        basemap: `True` for the tier default, or the source itself.
        coastlines: Whether to overlay a coastline.
    """
    if basemap:
        source = _basemap_source(basemap)
        if source is None:
            scene.basemap()
        else:
            scene.basemap(source)
    if coastlines:
        scene.coastlines()


def _quickmap_interactive(
    data: PlottableData,
    *,
    scene_kw: Mapping[str, Any] | None = None,
    crs: Any,
    kind: str,
    basemap: bool | str | Any,
    coastlines: bool,
    colorbar: bool = True,
    inline: str | None = None,
    **kwargs,
) -> Any:
    """Build a finished `InteractiveMap` from `data` (the `backend="interactive"` path, DX.1).

    Dispatches by input type as :func:`_draw` does, with **one deliberate difference in how point input
    treats** `column`: a polygon `FeatureCollection` with a `column` becomes a `choropleth` (else
    `polygons`); a line one becomes `lines`; points, and a collection whose geometry types disagree,
    are handed to `points`; a raster is drawn with the `kind` method
    (`"auto"` → `field`), and a `MeshDataset` with `trimesh`. Unlike the matplotlib path, `column` on
    **point** input is **not refused** here — it is forwarded, because `InteractiveMap.points` takes a
    `column` and colours the markers by it, whereas `Map.points` has no such parameter (it sizes by
    `size_column`), which is why :func:`_draw` raises for it (review L3). The `InteractiveMap` import is
    lazy so the core `api` works without the `interactive` extra.

    A collection whose geometry types disagree is not drawn by this tier: HoloViews reads one geometry type
    per element, so `InteractiveMap.points` answers it with a `DataError` of HoloViews' own, where the
    matplotlib and web paths draw a marker map and the 3-D path refuses by name.

    Args:
        data: A pyramids `Dataset` (raster), `MeshDataset` (unstructured mesh) or `FeatureCollection`
            (vector). A row whose geometry is missing or empty is left out before the input is
            classified.
        crs: Display CRS for the interactive map.
        scene_kw: Construction settings for the scene, kept out of `**kwargs` so no name has to
            be guessed at (see :func:`_scene_of`).
        kind: Raster renderer (`"auto"` → `imshow`, drawn by `InteractiveMap.field`; or
            `contourf`/`contour`/`pcolormesh`).
        basemap: `True` for the backend's default tile source, or the source itself (provider name or
            keyed preset), forwarded to `InteractiveMap.tiles`.
        coastlines: When True, overlay a coastline.
        colorbar: Whether the map carries a colour key, where the drawn layer has one to carry. Routed
            through the tier's own `colorbar`/`legend` (:func:`_add_interactive_key`) rather than left
            to the builder's option, so the key is recorded on the layer it explains either way — and so a
            categorical fill, which Bokeh draws no colorbar for, is keyed by its legend instead of not at
            all.
        inline: Per-call inline-display mode forwarded to `InteractiveMap` (#634): `"static"` renders the
            inline cell as a self-contained HTML page (so a saved/exported notebook renders without a live
            kernel), `"widget"`/`"auto"` keep the live-widget path, and `None` (default) follows the
            `interactive.inline` package option.
        **kwargs: Forwarded to the chosen builder (e.g. `cmap`, `column`).

    Returns:
        The decorated :class:`~digitalearth.interactive.map.InteractiveMap`.

    Raises:
        ValueError: if `data` is an empty `FeatureCollection`, or one in which no row has a geometry to
            draw; if `kind` names a renderer this tier does not have — it is refused by name rather than
            quietly drawn with `field`; or, as HoloViews' `DataError`, which is a `ValueError`, if the
            geometry types of `data` disagree.
        TypeError: if `data` is none of a `Dataset`, a `MeshDataset` or a `FeatureCollection`.
        ImportError: if the `interactive` extra is not installed.

    Examples:
        - A line collection is drawn as one `lines` layer, coloured by the column (needs the
          `interactive` extra, so this one is shown rather than run):
            ```python
            import geopandas as gpd
            from pyramids.feature import FeatureCollection
            from shapely.geometry import LineString

            from digitalearth.api import _quickmap_interactive

            reaches = [LineString([(0, 0), (5, 5)]), LineString([(1, 0), (6, 2)])]
            table = gpd.GeoDataFrame({"flow": [1.0, 2.0]}, geometry=reaches, crs=4326)
            asked = {"crs": 3857, "kind": "auto", "basemap": False, "coastlines": False}
            scene = _quickmap_interactive(FeatureCollection(table), column="flow", **asked)
            [scene.get_layer(layer_id).kind for layer_id in scene.layer_ids]  # ['lines']
            scene.get_layer(scene.layer_ids[0]).symbology.encodings["color"].field  # 'flow'
            ```
        - On points the same keyword colours the markers, where the matplotlib path refuses it (shown
          rather than run, for the same reason):
            ```python
            import geopandas as gpd
            from pyramids.feature import FeatureCollection
            from shapely.geometry import Point

            from digitalearth.api import _quickmap_interactive

            table = gpd.GeoDataFrame({"size": [1.0, 2.0]}, geometry=[Point(0, 0), Point(1, 1)], crs=4326)
            asked = {"crs": 3857, "kind": "auto", "basemap": False, "coastlines": False}
            scene = _quickmap_interactive(FeatureCollection(table), column="size", **asked)
            [scene.get_layer(layer_id).kind for layer_id in scene.layer_ids]  # ['points']
            scene.get_layer(scene.layer_ids[0]).symbology.encodings["color"].field  # 'size'
            ```

    See Also:
        quickmap: The public entry point, which refuses what this backend cannot honour before it calls
            this.
        _draw: The matplotlib path's dispatch, which this mirrors.
        _drop_undrawable_geometries: Leaves out the rows with nothing to draw.
        _draw_interactive_raster: The raster branch.
    """
    from digitalearth.interactive import InteractiveMap

    scene = _scene_of(InteractiveMap, scene_kw, crs=crs, inline=inline)
    # Undrawable (null or empty) geometry rows crash geoviews at render time (its `geom_length` reads
    # `geom_type` off `None`), so drop them before the handoff — a collection of uniform geometries plus some
    # undrawable rows then draws as its real family rather than reading as "mixed" and crashing on display (#624).
    data = _drop_undrawable_geometries(data)
    family = _input_kind(data, "quickplot")
    if family == "mesh":
        # Handed over whole, not unwrapped to its `Mesh2d` (#544): the values and the CRS are on the wrapper.
        if kind not in ("auto", "trimesh"):
            raise ValueError(
                f"kind={kind!r} is not a renderer for a mesh on backend='interactive'; it draws a mesh "
                f"with 'trimesh', which shades each face"
            )
        scene.trimesh(data, **kwargs)
    elif family == "raster":
        _draw_interactive_raster(scene, data, kind, kwargs)
    elif family == "polygons":
        _draw_polygons(scene, data, kwargs)
    elif family == "lines":
        scene.lines(data, **kwargs)
    else:  # points / mixed → a marker map
        scene.points(data, **kwargs)
    _add_key("interactive", scene, visible=colorbar)
    _decorate_interactive(scene, basemap, coastlines)
    return scene


def _add_interactive_key(scene: Any, *, visible: bool) -> None:
    """Ask the interactive tier for the colour key of whatever it just drew, tolerating a layer with none.

    The HoloViz counterpart of :func:`_add_static_key`, and here for the same reason. This path used to act
    only on ``colorbar=False``, leaving the builder's own option in place for ``True`` — so a one-call map
    carried no :class:`~digitalearth.base.spec.encoding.Guide` at all, and a **categorical** fill, whose
    builder sets ``colorbar: False`` for itself, came back with no key in the picture either. That is review
    M6 on this tier.

    **Which key it is, is the layer's property, and the categorical answer is measured rather than assumed.**
    A categorical fill is coloured through a ``{label: colour}`` map, which Bokeh reads as a
    `CategoricalColorMapper` and draws no ``ColorBar`` from at all: rendering one with ``colorbar=True``
    produces zero bars, while ``legend()`` produces one keyed box. So the builder's ``colorbar: False`` is
    load-bearing and stays; what changes is that the key asked for is the one the scale calls for, which is
    :func:`~digitalearth.interactive.render.style_fold.guide_kind`'s question.

    Args:
        scene: The `InteractiveMap` whose most recent colour-driven layer the key describes.
        visible: Whether the key is drawn. ``False`` records the guide switched **off** — under the kind the
            layer actually calls for, so switching it back on asks Bokeh for furniture it can build.

    Returns:
        Nothing. Both methods return the map itself, as the Core declares.
    """
    from digitalearth.interactive.render.style_fold import guide_kind

    # A layer whose colour varies with nothing — plain `points`, an outline-only `polygons`, a map with no
    # data layer at all — has no key to speak about, and `colorbar=False` asking for a map without one is
    # met by a map that already has none. Refusing the whole `quickplot` over that would be review L9 again.
    if not scene._guidable():
        return
    target = scene._guided_layer("quickplot", None)
    kind = guide_kind(scene.get_layer(target).symbology)
    ask = scene.legend if kind == "legend" else scene.colorbar
    try:
        ask(target, visible=visible)
    except UNMAPPABLE as error:
        logger.warning(
            "quickplot: %s skipped — %s: %s", kind, type(error).__name__, error
        )


def _add_web_legend(scene: Any, *, visible: bool) -> Any:
    """Add the web tier's colour key, tolerating a map with nothing classified to describe.

    The web counterpart of :func:`_add_static_key`. ``WebMap.legend`` is a *builder* — it reads the
    classification the last layer recorded — so on a map with no classified layer it raises rather than
    drawing an empty box. Under ``quickmap(colorbar=True)`` that is not a caller error: the default asks for
    a key *if there is one to draw*, exactly as the matplotlib path treats an unmappable layer.

    **The flag is carried through rather than read as "skip the call"**, which is the rule the other three
    backends already follow. This path gated the whole call on it, so ``quickmap(colorbar=False)`` left the
    layer carrying no :class:`~digitalearth.base.spec.encoding.Guide` at all while the matplotlib,
    interactive and 3-D paths each recorded ``Guide(show=False)`` — and a web figure written out after
    ``colorbar=False`` was indistinguishable from one where nobody asked (review M1). The picture agrees
    either way; the *record* is what travels through ``FigureSpec``, and recording the decision is what lets
    a switcher offer the key back.

    The layer is resolved through the tier's own ``_guide_target`` with ``visible=True``, for both values of
    the flag, and named in the call — the shape :func:`_add_interactive_key` already has. That resolution
    answers "which layer would a key describe"; the flag answers the different question of whether the key
    is drawn. Leaving it to ``legend(visible=False)`` to resolve instead asks for "the key this map already
    has", which on a one-call map is nothing at all, and the decision goes unrecorded again.

    Args:
        scene: The ``WebMap`` whose most recent classified layer should get a key.
        visible: Whether the key is drawn. ``False`` records the guide switched **off**, as
            ``quickmap(colorbar=False)`` asks for.

    Returns:
        The same map, or ``None`` when there was no classification to describe — including a **stale**
        ``last_legend``, which is a sticky side record: a map whose classified layer has since been removed
        or restyled to a constant colour still carries one while nothing on it can be keyed. Naming the
        layer moves that resolution out of ``legend()`` and in here, so its "nothing to describe" refusal is
        tolerated here as well; otherwise ``quickmap`` would start failing on a map it used to return
        unkeyed, which is the same tolerance the matplotlib path gives an unmappable artist.

    Raises:
        AttributeError: if ``scene`` carries no ``last_legend`` — that is a defect, not an unkeyed map.
        Exception: whatever ``legend()`` raises for a malformed classification, which is a web-tier bug and
            must surface rather than be reported as "no key to draw".
    """
    # Answered from recorded state before the engine is touched. `legend()` is a builder: it refuses a map
    # with nothing classified to describe, and reaching that refusal first calls `_require_maplibre()`. Under
    # the `colorbar=True` default neither is a caller error -- they asked for a key *if there is one* -- so a
    # map with no classification must not be the reason an ImportError surfaces.
    # Read straight off the map, not through getattr: `WebMapBase.__init__` always sets this, so a scene
    # without it is a defect rather than a map with nothing to key, and a rename must fail here loudly
    # instead of silently dropping every web key.
    if not scene.last_legend:
        return None
    try:
        target = scene._guide_target(None, visible=True, caller="quickmap()")
    except ValueError as error:
        # The same "no mappable layer" tolerance one line up, for the case `last_legend` cannot answer.
        # It is a *sticky* side record: a map whose classified layer has since been removed, or restyled to
        # a constant colour, still carries one while nothing on it can be keyed any more. Naming the layer
        # is what records the decision either way, and it moves this resolution out of `legend()` and in
        # here -- so its refusal has to be tolerated here too, or `quickmap` would start failing on a map
        # it used to return unkeyed.
        logger.warning(
            "quickmap: web key skipped -- %s: %s", type(error).__name__, error
        )
        return None
    # No `except` around the builder. The guards above leave only a malformed `last_legend` able to raise --
    # a bug in a web builder -- and swallowing that would report a library defect as "no key to draw".
    return scene.legend(layer_id=target, visible=visible)


def _quickmap_web(
    data: PlottableData,
    *,
    scene_kw: Mapping[str, Any] | None = None,
    inline: str | None = None,
    crs: Any = _UNSET,
    basemap: bool | str | Any = False,
    colorbar: bool = True,
    **kwargs,
) -> Any:
    """Build a finished `WebMap` from `data` (the `backend="web"` path, DX.1).

    Dispatches by input type as :func:`_draw` does, with **one deliberate difference in how point input
    treats** `column`: a polygon `FeatureCollection` with a `column` becomes a `choropleth` (else
    outline `polygons`); a line one becomes `lines`; points, and a collection whose geometry types
    disagree, become `points`; a raster `Dataset` becomes `field`; and a `MeshDataset` becomes `trimesh`,
    handed over whole so that the CRS it declares goes with it. Unlike
    the matplotlib path, `column` on **point** input is **not refused** here — it is forwarded, because
    `WebMap.points` takes a `column` and colours the markers by it, whereas `Map.points` has no such
    parameter (it sizes by `size_column`), which is why :func:`_draw` raises for it (review L3). The
    `WebMap` import is lazy so the core `api` works without the
    `web` extra. The web tier normalises data to lon/lat itself, so the matplotlib-oriented `kind` /
    `domain` / `coastlines` kwargs have no counterpart here and :func:`_reject_unsupported` refuses them
    upstream. `crs` **is** forwarded: `WebMap` carries one and validates it, so a CRS it cannot place
    inline is reported by the tier that knows why, rather than dropped here.

    Args:
        data: A pyramids `Dataset` (raster), `MeshDataset` (unstructured mesh) or `FeatureCollection`
            (points, lines or polygons). A row whose geometry is missing or empty is left out before the
            input is classified.
        inline: How the map renders inline, forwarded to `WebMap`: `"static"`, `"widget"` or `"auto"`;
            `None` (the default) follows the `web.inline` option.
        crs: Display CRS, forwarded to `WebMap`; :data:`_UNSET` leaves the web tier's own default.
        scene_kw: Construction settings for the scene, kept out of `**kwargs` so no name has to
            be guessed at (see :func:`_scene_of`). This is the tier where that matters most:
            `height` is both the map's pixel height, declared by the constructor, and the
            extrusion height `WebMap.extrusion` reads, so only the caller can say which one a
            given call means.
        basemap: `True` for the web tier's default dark tile basemap, or the source itself (provider name
            or keyed preset), forwarded to `WebMap.basemap`.
        colorbar: Whether this tier's colour key is drawn, carried through :func:`_add_web_legend` rather
            than read as "skip the call": `True` (the default) draws it and `False` records the guide
            switched **off**, so the figure says either way that the key was decided. The helper checks
            before it builds rather than catching afterwards, so a map with no classified layer to describe
            gets no key and no error, while a failure inside the builder still surfaces.
        **kwargs: Forwarded to the chosen `WebMap` builder (e.g. `cmap`, `column`, `scheme`, `k`).

    Returns:
        The built :class:`~digitalearth.web.map.WebMap`.

    Raises:
        ValueError: if `data` is an empty `FeatureCollection`, or one in which no row has a geometry to
            draw; if `WebMap` refuses `crs`; or if a `kind` other than `"auto"` or `"trimesh"` is given
            for a mesh.
        TypeError: if `data` is none of a `Dataset`, a `MeshDataset` or a `FeatureCollection`.
        ImportError: if the `web` extra is not installed.

    Examples:
        - A line collection is drawn as one `lines` layer, a MapLibre `line` coloured by the column
          (needs the `web` extra, so this one is shown rather than run):
            ```python
            import geopandas as gpd
            from pyramids.feature import FeatureCollection
            from shapely.geometry import LineString

            from digitalearth.api import _quickmap_web

            reaches = [LineString([(0, 0), (5, 5)]), LineString([(1, 0), (6, 2)])]
            table = gpd.GeoDataFrame({"flow": [1.0, 2.0]}, geometry=reaches, crs=4326)
            scene = _quickmap_web(FeatureCollection(table), column="flow")
            [scene.get_layer(layer_id).kind for layer_id in scene.layer_ids]  # ['lines']
            layer = scene.get_layer(scene.layer_ids[0])
            layer.symbology.props["maplibre_type"]  # 'line'
            layer.symbology.encodings["color"].field  # 'flow'
            ```
        - A row with no geometry is left out, so the polygons beside it are drawn as polygons (shown
          rather than run, for the same reason):
            ```python
            import geopandas as gpd
            from pyramids.feature import FeatureCollection
            from shapely.geometry import box

            from digitalearth.api import _quickmap_web

            rows = [box(0, 0, 1, 1), None, box(2, 0, 3, 1)]
            scene = _quickmap_web(FeatureCollection(gpd.GeoDataFrame(geometry=rows, crs=4326)))
            [scene.get_layer(layer_id).kind for layer_id in scene.layer_ids]  # ['polygons']
            ```
        - A mesh dataset in metres reaches the page in longitude and latitude, because the dataset is
          handed over with the CRS it declares (shown rather than run, for the same reason):
            ```python
            import numpy as np
            from pyramids.netcdf.ugrid import MeshDataset

            from digitalearth.api import _quickmap_web

            dataset = MeshDataset.from_arrays(
                node_x=np.array([155000.0, 156000.0, 156000.0, 155000.0]),
                node_y=np.array([463000.0, 463000.0, 464000.0, 464000.0]),
                face_node_connectivity=np.array([[0, 1, 2, 3]]),
                data={"depth": np.array([1.5])},
                data_locations={"depth": "face"},
                epsg=28992,
            )
            scene = _quickmap_web(dataset)
            layer = scene.get_layer(scene.layer_ids[0])
            layer.kind  # 'mesh'
            np.round(layer.symbology.props["polygons"][0], 3).tolist()
            # [[5.387, 52.155], [5.402, 52.155], [5.402, 52.164]]
            ```

    See Also:
        quickmap: The public entry point, which refuses what this backend cannot honour before it calls
            this.
        _draw: The matplotlib path's dispatch, which this mirrors.
        _drop_undrawable_geometries: Leaves out the rows with nothing to draw.
        _add_web_legend: Adds the colour key once the layer is drawn.
    """
    from digitalearth.web import WebMap

    seeded = {} if crs is _UNSET else {"crs": crs}
    seeded["inline"] = inline
    scene = _scene_of(WebMap, scene_kw, **seeded)
    # A null or empty geometry row has nothing to draw and no family of its own: left in, one null row made
    # a polygon collection read as "mixed" and reach `WebMap.points`. Dropped before the input is classified,
    # as the interactive and 3-D paths do; a collection with no drawable row is then refused as empty.
    data = _drop_undrawable_geometries(data)
    family = _input_kind(data, "quickplot")
    if family == "mesh":
        # The `trimesh` builder (and the tier's declared `mesh` kind) route a MeshDataset to the web mesh
        # render, closing #547. `kind` is forwarded through **kwargs only on a direct call; `quickmap`
        # refuses a non-auto `kind` on this tier upstream (no `raster_renderer`), so this guard is the
        # belt-and-braces for both paths and mirrors the interactive mesh branch.
        kind = kwargs.pop("kind", "auto")
        if kind not in ("auto", "trimesh"):
            raise ValueError(
                f"kind={kind!r} is not a renderer for a mesh on backend='web'; it draws a mesh with "
                f"'trimesh', which shades each face as a deck.gl polygon"
            )
        # Handed over whole, not unwrapped to its `Mesh2d`: the CRS is declared on the dataset, and the mesh
        # it wraps may carry none, so the bare mesh of a projected dataset had its metres read as degrees.
        scene.trimesh(data, **kwargs)
    elif family == "raster":
        scene.field(data, **kwargs)
    elif family == "polygons":
        _draw_polygons(scene, data, kwargs)
    elif family == "lines":
        scene.lines(data, **kwargs)
    else:  # points / mixed → a marker map
        scene.points(data, **kwargs)
    if basemap:
        source = _basemap_source(basemap)
        if source is None:
            scene.basemap()
        else:
            scene.basemap(source)
    # Called whichever way the flag is set, so the decision is recorded either way -- the rule the other
    # three backends follow. This tier's key is a builder, not a toggle, and it refuses a map with nothing
    # classified to describe; that is this tier's "no mappable layer" case, which the matplotlib path
    # tolerates too, so it is tolerated inside the helper rather than turning `colorbar=True` into an error
    # the caller did not cause. Reached through the one seam the four backends share.
    _add_key("web", scene, visible=colorbar)
    return scene


def _add_3d_key(scene: Any, *, visible: bool) -> Any:
    """Ask the 3-D tier for the colour key of whatever it just drew, tolerating a layer with none.

    The 3-D counterpart of :func:`_add_web_legend`, and the reason this path no longer reaches past the tier
    into a PyVista keyword: `Scene3D` has the methods now (order 24), and a `quickmap` flag routes through
    them. Which of the two is a property of the layer rather than of the flag, under the rule stated in full
    at :func:`~digitalearth.static.legends.legend.guide_kind`: a scale is explained by what it is made of, and a
    **classified** scale means its classes. Here that is the keyed list, because this tier paints a
    classified fill by class **index** — `classified_scalars` assigns `0, 1, 2 …` — so a scalar bar over it
    would read those indices where the class ranges belong. The matplotlib and interactive tiers answer the
    same case with a bar, and it is the same list: matplotlib's `BoundaryNorm` bands the strip and ticks it
    on the very edges this tier's list spells out (review M2, which found the two docstrings stating two
    different rules). A **continuous** scale gets PyVista's scalar bar, which reads the values themselves.

    Args:
        scene: The `Scene3D` whose most recent colour-driven layer should get a key.
        visible: Whether the key is drawn. `False` takes off the bar PyVista draws of its own accord, which is
            what ``colorbar=False`` has always meant here.

    Returns:
        The same scene, or `None` when nothing it drew is coloured by data — a flat-coloured surface, or a
        point cloud given no values. Under the `colorbar=True` default that is not a caller error: they asked
        for a key *if there is one to draw*, which is how the matplotlib and web paths treat it too.

    Raises:
        Exception: whatever the tier's own methods raise for a layer that is coloured by data but cannot be
            keyed, which would be a 3-D-tier defect rather than an unkeyed scene.
    """
    for layer_id in reversed(scene.layer_ids):
        encoding = scene.get_layer(layer_id).symbology.encoding("color")
        if encoding is None or encoding.field is None:
            continue
        scale = encoding.scale
        if scale is not None and (scale.is_classified or scale.is_categorical):
            return scene.legend(layer_id, visible=visible)
        return scene.colorbar(layer_id, visible=visible)
    return None


#: Each backend's colour-key adder — the one seam the four `_quickmap_*` builders reach a key through,
#: rather than four call sites naming four different functions. Each impl stays per-tier because each
#: engine's key is a different thing: a matplotlib colorbar or swatch legend, a Bokeh toggle, a MapLibre
#: legend builder, a PyVista scalar bar. What they share is the point they are called from and the
#: `visible=` flag carried through from `quickmap(colorbar=)` (DE-24).
_KEY_ADDERS: dict[str, Callable[..., Any]] = {
    "static": _add_static_key,
    "interactive": _add_interactive_key,
    "web": _add_web_legend,
    "3d": _add_3d_key,
}


def _add_key(backend: str, scene: Any, *, visible: bool) -> None:
    """Add ``scene``'s colour key through ``backend``'s own key impl — the single seam for all four tiers.

    The four impls differ (each engine's key is its own thing) and each guards internally against a map with
    nothing to key; this is the one place they are dispatched from, so a fifth backend or a changed key
    contract is wired here once rather than at four call sites (DE-24). The impl's own return value — some
    return the scene, some ``None`` — is discarded: every ``_quickmap_*`` builder returns its scene itself.

    Args:
        backend: The backend whose key impl to use — a key of :data:`_KEY_ADDERS`.
        scene: The finished map to key.
        visible: Whether the key is drawn, carried through from ``quickmap(colorbar=)``.
    """
    # Dispatch through this module's namespace *by name* rather than through the table's stored reference, so
    # a test that spies or patches the named impl on the module — `mocker.spy(api, "_add_web_legend")`, as the
    # web tier's colorbar test does — observes the call. `_KEY_ADDERS` still holds the real callables (the
    # introspectable seam `test_api_seam` asserts identity on), and a per-backend override installed *into the
    # table* with `monkeypatch.setitem(_KEY_ADDERS, ...)` is still honoured: such an override's ``__name__`` is
    # not a global of this module, so the lookup falls back to the stored object. Re-collapsing this to
    # ``_KEY_ADDERS[backend](...)`` silently re-breaks the spy path (CI: tests/web/test_web_colorbar_raster.py).
    impl = _KEY_ADDERS[backend]
    globals().get(impl.__name__, impl)(scene, visible=visible)


def _quickmap_3d(
    data: PlottableData,
    *,
    scene_kw: Mapping[str, Any] | None = None,
    off_screen: bool | None = None,
    colorbar: bool = True,
    crs: Any = None,
    domain: Any = None,
    basemap: Any = None,
    **kwargs,
) -> Any:
    """Build a finished `Scene3D` from `data` (the `backend="3d"` path, DX.1).

    Dispatches by input type, mirroring :func:`_draw`: a raster `Dataset` becomes 3-D relief
    (`terrain`); a point `FeatureCollection` becomes a `point_cloud` (coloured by `column` when
    given); a polygon `FeatureCollection` becomes `extruded_polygons` (extruded by, and coloured by,
    `column`), or `buildings` when its surfaces are already 3-D; a line `FeatureCollection` becomes
    `lines` (coloured by `column` when given); and a `MeshDataset` becomes `trimesh`. The
    `Scene3D` import is lazy so the core `api` works without the `3d` extra. `crs`
    becomes the scene's display CRS. `domain` frames the camera on a named region or box
    (:meth:`~digitalearth.three_d.core.base.Scene3DBase.domain`) and a truthy `basemap` drapes web-map tiles
    over the data's extent (:meth:`~digitalearth.three_d.decoration.decoration.DecorationMixin.basemap`). Of
    the two remaining map-only keywords, `kind` has no 3-D analogue, and `coastlines` is not wired to the
    scene's own `coastlines()` builder, which does draw them; both are refused by name in :func:`quickmap`
    before this is reached.

    The input is classified before the scene is built, so a refusal leaves no open plotter behind.

    Args:
        data: A pyramids `Dataset` (raster), `MeshDataset` (unstructured mesh) or `FeatureCollection`
            (points, lines or polygons). A row whose geometry is missing or empty is left out before the
            input is classified.
        off_screen: Whether to render without opening a window; `None` (the default) follows the
            `three_d.off_screen` option.
        colorbar: Whether the scene carries a colour key, routed through the tier's own
            :meth:`~digitalearth.three_d.legends.legend.GuideMixin.colorbar` /
            :meth:`~digitalearth.three_d.legends.legend.GuideMixin.legend` rather than through a PyVista keyword
            (order 24), so the key is recorded on the layer it explains. `True` (the default) keys the
            layer that was drawn, where its colour comes from data: a ramp gets PyVista's scalar bar, which
            is the bar the engine already drew, and a **classified** fill gets the keyed list instead of a
            scalar bar reading `0, 1, 2 …` over its class indices. `False` takes the bar off. Either way a
            layer whose colour is flat gets no key and no error, as on the matplotlib and web paths.
        crs: The scene's display CRS; `None` takes the data's own.
        domain: A named region or a box to frame the camera on once the layer is drawn; `None` (the
            default) leaves the view to the data.
        basemap: The basemap to drape beneath the data: `True` for the default tile source, or the source
            itself; `None` or `False` for none.
        scene_kw: Construction settings for the scene, kept out of `**kwargs` so no name has to
            be guessed at (see :func:`_scene_of`) — `window_size`, `off_screen`, `theme` and
            the rest of what `Scene3D` reads only while it is built.
        **kwargs: Forwarded to the chosen `Scene3D` builder (e.g. `cmap`, `z_exaggeration`,
            `column`, `height`, `size`).

    Returns:
        The built :class:`~digitalearth.three_d.scene3d.Scene3D`.

    Raises:
        ValueError: if `data` is an empty `FeatureCollection`, or one in which no row has a geometry to
            draw; or if a `kind` other than `"auto"` or `"trimesh"` is given for a mesh.
        TypeError: for a `FeatureCollection` whose geometry types disagree (no 3-D builder draws one) or a
            non-raster/vector input.
        ImportError: if the `3d` extra is not installed.

    Examples:
        - A collection whose geometry types disagree is refused before any scene is built, so this runs
          without the `3d` extra. The refusal lists what it was given:
            ```python
            >>> import geopandas as gpd
            >>> from pyramids.feature import FeatureCollection
            >>> from shapely.geometry import Point, box
            >>> from digitalearth.api import _quickmap_3d
            >>> rows = [Point(0, 0), box(0, 0, 1, 1)]
            >>> try:
            ...     _quickmap_3d(FeatureCollection(gpd.GeoDataFrame(geometry=rows, crs=4326)))
            ... except TypeError as error:
            ...     print(str(error).split("; ")[1])
            got geometry types ['Point', 'Polygon']

            ```
        - The same refusal lists the inputs this backend does draw, with line input the last of them:
            ```python
            >>> import geopandas as gpd
            >>> from pyramids.feature import FeatureCollection
            >>> from shapely.geometry import LineString, Point
            >>> from digitalearth.api import _quickmap_3d
            >>> rows = [Point(0, 0), LineString([(0, 0), (5, 5)])]
            >>> try:
            ...     _quickmap_3d(FeatureCollection(gpd.GeoDataFrame(geometry=rows, crs=4326)))
            ... except TypeError as error:
            ...     print(str(error).split("; ")[0].split(", or ")[-1])
            uniformly line input (lines)

            ```
        - A line collection is drawn as one `lines` layer of two polylines, coloured by the column
          (needs the `3d` extra, so this one is shown rather than run):
            ```python
            import geopandas as gpd
            from pyramids.feature import FeatureCollection
            from shapely.geometry import LineString

            from digitalearth.api import _quickmap_3d

            reaches = [LineString([(0, 0), (5, 5)]), LineString([(1, 0), (6, 2)])]
            table = gpd.GeoDataFrame({"flow": [1.0, 2.0]}, geometry=reaches, crs=4326)
            scene = _quickmap_3d(FeatureCollection(table), off_screen=True, column="flow")
            [scene.get_layer(layer_id).kind for layer_id in scene.layer_ids]  # ['lines']
            scene.layers[0][0].n_cells  # 2
            scene.get_layer(scene.layer_ids[0]).symbology.encodings["color"].field  # 'flow'
            scene.close()
            ```

    See Also:
        quickmap: The public entry point, which refuses what this backend cannot honour before it calls
            this.
        _draw: The matplotlib path's dispatch, which this mirrors.
        _drop_undrawable_geometries: Leaves out the rows with nothing to draw.
        _draw_mesh_3d: The mesh branch.
        _add_3d_key: Adds the colour key once the layer is drawn.
    """
    from digitalearth.three_d import Scene3D

    # Undrawable (null or empty) geometry rows have nothing to extrude: a null crashes this tier's own
    # rejection message (which sorts a mix of `None` and strings) and an empty geometry crashes the extrusion
    # path. Drop them before classifying — a collection of uniform geometries plus some undrawable rows then
    # reads as its real family rather than "mixed", and the message below never sees a null to sort (#624).
    data = _drop_undrawable_geometries(data)
    # Classify the input up front, through the same decision the other three backends make (DE-24): a bad
    # type, an empty collection or a geometry this tier has no builder for must raise BEFORE a Scene3D
    # (which opens a VTK plotter) is constructed, or every error path leaks an open plotter. The one family
    # this tier cannot draw — mixed — is refused here, in this tier's own words.
    family = _input_kind(data, "quickplot")
    if isinstance(data, FeatureCollection) and family == "mixed":
        # Only a FeatureCollection yields the `mixed` family, so this is the geometry this tier has no
        # builder for; the isinstance also narrows `data` for the geom-type read in the message.
        raise TypeError(
            "backend='3d' needs a uniformly point, polygon, or raster input "
            "(point_cloud / extruded_polygons / terrain), or uniformly line input (lines); "
            f"got geometry types {sorted(data.geometry.geom_type.unique())}"
        )

    # A basemap needs an EPSG:3857 scene to align its tiles. When the caller asks for one over a mesh that
    # declares a CRS (the CRS lives on the MeshDataset, not its bare Mesh2d) and names no display CRS, build
    # the scene in 3857 and let the mesh reproject into it, so the common "coloured mesh over a basemap" case
    # needs no manual set_crs/crs=3857 dance (#557).
    # A basemap needs an EPSG:3857 scene to align its tiles; a mesh that declares a CRS (on the MeshDataset,
    # not its bare Mesh2d) and names no display CRS is built in 3857 so the "coloured mesh over a basemap" case
    # needs no manual set_crs dance (#557). The import is lazy, behind the cheap guards' short-circuit.
    if family == "mesh" and basemap and crs is None and _mesh_declares_crs(data):
        crs = 3857

    # Constructed only after validation, so the error paths above leak no scene.
    scene = _scene_of(Scene3D, scene_kw, crs=crs, off_screen=off_screen)
    if family == "mesh":
        _draw_mesh_3d(scene, data, kwargs)
    elif family == "raster":
        scene.terrain(data, **kwargs)
    elif family == "polygons":
        if _is_3d_surfaces(data):
            # A true 3-D city model (Polygon Z / semantic surfaces): draw its real roofs and façades rather
            # than re-extruding a flat footprint and discarding the geometry it already has (CM-3).
            scene.buildings(data, column=kwargs.pop("column", None), **kwargs)
        else:
            column = kwargs.pop("column", None)
            height = kwargs.pop("height", column if column is not None else 1.0)
            scene.extruded_polygons(data, height=height, column=column, **kwargs)
    elif family == "lines":
        scene.lines(data, **kwargs)
    else:  # points
        scene.point_cloud(data, value_column=kwargs.pop("column", None), **kwargs)
    # After the layer, not before it as a `show_scalar_bar=` among its keywords: the key is a guide on that
    # layer's encoding, so there has to be a layer to put it on (order 24). Reached through the one seam the
    # four backends share.
    _add_key("3d", scene, visible=colorbar)
    # The two map keywords the 3-D tier now honours (#294 follow-up): a basemap is draped over the data's own
    # extent (derived from the scene after the layer is drawn), and the view is then framed on `domain`.
    if basemap:
        _add_quickmap_basemap(scene, basemap)
    if domain is not None:
        scene.domain(domain)
    return scene


def _add_quickmap_basemap(scene: Any, basemap: Any) -> None:
    """Drape a ``quickmap(basemap=...)`` basemap over a 3-D scene, in whatever CRS the scene is in.

    Web-map tiles are EPSG:3857, and :meth:`~digitalearth.three_d.decoration.decoration.DecorationMixin.basemap`
    fetches them in that CRS. When the scene's display CRS is also EPSG:3857 the plane lands on the data as
    fetched; over any other CRS (the common lon/lat raster is EPSG:4326) the tiles are warped into the scene's
    CRS through pyramids so the plane still lands on the data — the reprojection #610 added, replacing the old
    skip-and-warn that forced a caller to build the scene in EPSG:3857 (the #606 segfault path) or place tiles
    by hand.

    Vertically the plane is dropped a hairline below the data so an opaque basemap never occludes a flat mesh
    on the ground plane (#557). As rendered the drop is 1% of the scene's z-range, so it stays proportionate at
    any ``z_exaggeration`` rather than reading as a floating gap once relief is stretched (#611); on a flat scene
    it falls back to 1% of the xy span, which is the only extent there is. The geometry ``z`` divides the whole
    anchor-and-drop expression back out by the exaggeration, because the renderer re-applies that view scale to
    the plane after it is placed.

    Args:
        scene: The built ``Scene3D`` to drape onto.
        basemap: The ``basemap=`` value — a provider name/object, or ``True`` for the default provider.
    """
    # Drop the tile plane just below the data so an opaque basemap does not occlude a flat (z=0) mesh drawn on
    # the ground plane — the "value-shaded mesh reads over the tiles" ask (#557). Scale the drop by the scene's
    # z-range so it stays a hairline below the terrain at any `z_exaggeration` (#611): a fixed xy-span-derived
    # drop reads as a floating gap once relief is stretched. Fall back to the xy span only when the scene is flat
    # (z_range == 0), where there is no vertical extent to scale against but an opaque plane must still clear a
    # z=0 mesh.
    #
    # `plotter.bounds` is in the renderer's *exaggerated* space — `vertical_exaggeration` is a `set_scale(zscale)`
    # view transform the renderer re-applies to the plane actor after `basemap(z=)` places it as geometry. So the
    # plane's z, and the z-range the drop is a fraction of, are both already multiplied by the exaggeration;
    # divide the geometry z back out by it, or the drop (and the plane's own anchor) get scaled a second time and
    # the plane floats — or, for a DEM whose minimum is well above zero, renders above the terrain entirely.
    bounds = scene.plotter.bounds
    z_range = bounds[5] - bounds[4]
    reference = (
        z_range
        if z_range > 0
        else max(bounds[1] - bounds[0], bounds[3] - bounds[2], 1.0)
    )
    exaggeration = scene.vertical_exaggeration or 1.0
    # Route through the shared `_basemap_source`, like the other three backends: `True` -> the backend
    # default, and every other form (dotted name, keyed preset, an xyzservices TileProvider object) is
    # forwarded intact. The old `basemap if isinstance(basemap, str) else None` silently dropped a provider
    # object to the default (M1), the regression the api.py:1029-1030 comment warns against.
    scene.basemap(
        _basemap_source(basemap),
        bbox=_scene_bbox_4326(scene),
        z=(bounds[4] - 0.01 * reference) / exaggeration,
    )


def _scene_bbox_4326(scene: Any) -> tuple[float, float, float, float]:
    """Return a scene's drawn extent as a ``(west, south, east, north)`` box in EPSG:4326.

    Used by :func:`_quickmap_3d` to drape a ``basemap=`` over the data without the caller naming a box: the
    plotter's bounds give the extent in the scene's display CRS, reprojected to EPSG:4326 (what the tile math
    needs) through pyramids.

    Args:
        scene: A built ``Scene3D`` with at least one layer drawn.

    Returns:
        The extent in EPSG:4326. When the display CRS is not 4326 it is the envelope of the four reprojected
        corners — exact for the axis-aligned 4326↔3857 case, approximate for a curved projection over a wide
        extent.
    """
    from digitalearth.base.spec.bounds import same_crs

    bounds = scene.plotter.bounds
    display = scene.display_crs
    if display is None or same_crs(display, 4326):
        return float(bounds[0]), float(bounds[2]), float(bounds[1]), float(bounds[3])
    from pyramids.base.crs import reproject_coordinates

    xs, ys = reproject_coordinates(
        [bounds[0], bounds[1], bounds[0], bounds[1]],
        [bounds[2], bounds[2], bounds[3], bounds[3]],
        from_crs=display,
        to_crs=4326,
    )
    return float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys))


def _static_scene_class() -> Any:
    """Import and return the static backend's scene class, `Map`."""
    from digitalearth.static import Map

    return Map


def _interactive_scene_class() -> Any:
    """Import and return the interactive backend's scene class, `InteractiveMap`."""
    from digitalearth.interactive import InteractiveMap

    return InteractiveMap


def _web_scene_class() -> Any:
    """Import and return the web backend's scene class, `WebMap`."""
    from digitalearth.web import WebMap

    return WebMap


def _3d_scene_class() -> Any:
    """Import and return the 3-D backend's scene class, `Scene3D`."""
    from digitalearth.three_d import Scene3D

    return Scene3D


@dataclass(frozen=True)
class _Backend:
    """What `quickmap` and `to_backend` need to know about one backend.

    Args:
        scene_class: Imports the backend's scene class and returns it. A callable rather than the class, so
            that holding the row loads no engine; `to_backend` replays a figure through the class's own
            `from_figure`.
        quickmap: The backend's `_quickmap_*` function, which builds a finished scene from data.
        takes: The arguments of a `quickmap` call handed to that function, beside `crs` and `scene_kw`, which
            every backend takes. One that is not listed is left out: by then it has been refused, or it asks
            for nothing.
        crs: The display CRS of a call that names none.

    Examples:
        - An omitted `crs` is the backend's own, and only what the backend takes is handed on:
            ```python
            >>> from digitalearth.api import _BACKENDS, _UNSET
            >>> asked = {"crs": _UNSET, "kind": "auto", "domain": None, "basemap": True, "coastlines": False}
            >>> asked |= {"colorbar": True, "off_screen": None, "inline": None}
            >>> _BACKENDS["interactive"].arguments(asked)["crs"]
            3857
            >>> sorted(_BACKENDS["web"].arguments(asked))
            ['basemap', 'colorbar', 'crs', 'inline']

            ```
    """

    scene_class: Callable[[], Any]
    quickmap: Callable[..., Any]
    takes: tuple[str, ...]
    crs: Any

    def builder(self) -> Callable[..., Any]:
        """Return the backend's `_quickmap_*` function, as this module names it at the moment of the call.

        Read through the module's namespace, as :func:`_add_key` reads its own table, so that a function
        replaced on the module is the one that runs.
        """
        return globals().get(self.quickmap.__name__, self.quickmap)

    def arguments(self, asked: Mapping[str, Any]) -> dict[str, Any]:
        """Return the keywords the backend's `_quickmap_*` function is called with.

        Args:
            asked: The arguments of a `quickmap` call by name, `crs` as the caller left it.

        Returns:
            `crs`, which is the backend's own where the caller named none, and every argument in `takes`.
        """
        crs = self.crs if asked["crs"] is _UNSET else asked["crs"]
        return {"crs": crs, **{name: asked[name] for name in self.takes}}


#: The four backends by canonical name, which is what :func:`quickmap` and :func:`to_backend` dispatch on. The
#: rows hold functions and no scene class, so building the table loads no engine. The web row's `crs` stays
#: unset: `_quickmap_web` then leaves the choice to `WebMap`. The 3-D row's is `None`, which takes the data's
#: own.
_BACKENDS: Mapping[str, _Backend] = MappingProxyType(
    {
        "static": _Backend(
            scene_class=_static_scene_class,
            quickmap=_quickmap_matplotlib,
            takes=("kind", "domain", "basemap", "coastlines", "colorbar"),
            crs=3857,
        ),
        "interactive": _Backend(
            scene_class=_interactive_scene_class,
            quickmap=_quickmap_interactive,
            takes=("kind", "basemap", "coastlines", "colorbar", "inline"),
            crs=3857,
        ),
        "web": _Backend(
            scene_class=_web_scene_class,
            quickmap=_quickmap_web,
            takes=("basemap", "colorbar", "inline"),
            crs=_UNSET,
        ),
        "3d": _Backend(
            scene_class=_3d_scene_class,
            quickmap=_quickmap_3d,
            takes=("domain", "basemap", "colorbar", "off_screen"),
            crs=None,
        ),
    }
)


def _finish(scene: Map, *, colorbar: bool) -> Map:
    """Add the colour key to ``scene`` when this plot kind has one and a keyed layer exists; return it.

    The shared tail of the one-call wrappers: the key is added only when ``colorbar`` is true and some layer
    publishes a colour to explain (:func:`_has_a_key_to_draw`), and an outline-only / unmappable layer is
    warned about rather than raised (see :data:`UNMAPPABLE`; anything else propagates). Which key it is —
    a bar or a swatch legend — is :func:`_add_static_key`'s question.

    ``colorbar`` here is **the wrapper's own answer to "does this kind carry a key at all"**, not a caller's
    request: every call site spells it ``True`` or ``column is not None``, and a wrapper drawn without a
    column publishes no colour encoding, so the ``False`` arm and a keyed layer never meet. That is why this
    passes ``visible=True`` rather than the flag: a caller's ``colorbar=False`` — which *is* a request, and
    one that has to switch a drawn key off — reaches :func:`_quickmap_matplotlib` instead.

    Args:
        scene: The :class:`Map` a wrapper has already drawn on.
        colorbar: Whether this plot kind carries a colour key (e.g. only when a value ``column`` was set).

    Returns:
        The same ``scene`` (so wrappers can ``return _finish(...)``).
    """
    if colorbar and _has_a_key_to_draw(scene):
        _add_static_key(scene, visible=True)
    return scene


def _method(name: str, kind: str | None = None):
    """Build a module-level function that quick-draws via the ``Map`` method ``name``.

    The wrapper *is* the ``kind``: it injects one on the caller's behalf. So when the chosen
    backend has no renderer selector, :func:`_reject_unsupported`'s "drop the argument" message named a
    keyword the caller never typed (review L5). The wrapper answers for its own injection instead, naming
    itself and the call that does work.

    Its refusal is the declared one, like :func:`_reject_unsupported`'s: the tier that has no
    ``raster_renderer`` said why in its own `absent`, and that sentence is carried here rather than
    rewritten. A wrapper is the one gate a caller reaches without naming ``kind=``, so without the reason
    they were told a renderer is missing and never what the tier does instead.

    Args:
        name: The ``Map`` method the wrapper draws with, and the wrapper's own name.
        kind: The ``quickmap`` renderer it injects, where that is spelled differently from the
            method — ``field`` draws matplotlib's ``imshow`` kind, and ``contours`` draws
            ``contour`` or ``contourf`` depending on ``filled=``. ``None`` (default) means the
            two agree, which is the case for ``pcolormesh``.

    Returns:
        The module-level quick-draw function.
    """
    renderer = name if kind is None else kind

    def _fn(data: PlottableData, **kwargs) -> Map:
        # Canonicalised before the lookup: `BACKEND_CAPABILITIES` is keyed on canonical names, so an
        # alias found nothing here, `supported` came back `None`, and the gate below was skipped
        # entirely — the call then worked because `quickmap` canonicalises downstream. This is the
        # third site in the module that reads a caller-supplied `backend=`, and was the one the
        # alias was not applied to (round-1 L5).
        backend = _canonical_backend(kwargs.get("backend", "static"))
        supported = BACKEND_CAPABILITIES.get(backend)
        if supported is not None and "kind" not in supported:
            honoured = _honoured_by("kind")
            reason = _refusal_reason(backend, "kind")
            raise CapabilityError(
                f"{name}() draws with the {renderer!r} renderer, which backend={backend!r} does not have; "
                + (f"{reason}. " if reason else "")
                + f"It is honoured by {honoured} — call quickmap(data, backend={backend!r}) instead"
            )
        return quickmap(data, kind=renderer, **kwargs)

    _fn.__name__ = name
    _fn.__doc__ = f"""Quick-draw ``data`` with :meth:`Map.{name}` and return the finished Map.

    The wrapper *is* the renderer choice: it calls :func:`quickmap` with ``kind={renderer!r}`` on the
    caller's behalf, so everything else :func:`quickmap` accepts is written here unchanged.

    Args:
        data: A pyramids ``Dataset`` or ``FeatureCollection`` to draw.
        **kwargs: Forwarded to :func:`quickmap` (``crs``, ``domain``, ``basemap``, ``coastlines``,
            ``colorbar``, ``backend``, plus styling kwargs). ``kind`` is not among them — this wrapper
            supplies it.

    Returns:
        The finished map :func:`quickmap` built.

    Raises:
        CapabilityError: when ``backend=`` names a backend that has no renderer selector, since the
            {renderer!r} renderer is this wrapper's own injection rather than something the caller
            asked for. A ``ValueError``, so catching that still works. The message carries the
            tier's own reason for having no renderer selector, names the backends that do honour
            one, and points at :func:`quickmap` for the chosen one.
    """
    return _fn


field = _method("field", kind="imshow")
pcolormesh = _method("pcolormesh")

#: The two renderers :func:`contours` picks between, built once rather than per call so each keeps the
#: capability refusal every other wrapper has. The *kinds* are matplotlib's own two function names; the
#: method they reach is one ``contours`` on **both** tiers that take a ``kind``, because each tier's kind
#: table carries the ``filled=`` that tells the two renders apart (:data:`_STATIC_RASTER_KINDS`,
#: :data:`_INTERACTIVE_RASTER_KINDS`). Until the interactive table could carry it, ``contourf`` reached a
#: second method there and the rest of the call did not fit it (review H3).
_UNFILLED_CONTOURS = _method("contours", kind="contour")
_FILLED_CONTOURS = _method("contours", kind="contourf")


def contours(data: PlottableData, *, filled: bool = False, **kwargs) -> Map:
    """Quick-draw a raster as iso-value lines, or as filled bands between them.

    One function for both renders, which is what the tiers offer: ``filled=`` picks the render rather
    than the function's name doing it.

    Args:
        data: A pyramids ``Dataset`` to trace.
        filled: ``False`` (default) traces the levels as lines; ``True`` fills between them.
        **kwargs: Forwarded to :func:`quickmap` (``crs``, ``domain``, ``basemap``, ``coastlines``,
            ``colorbar``, ``backend``, plus the contour keywords ``levels`` and ``interval``).
            ``kind`` is not among them — this function supplies it.

    Returns:
        The finished map :func:`quickmap` built.

    Raises:
        CapabilityError: when ``backend=`` names a backend with no renderer selector, as every other
            renderer wrapper raises it.
    """
    wrapper = _FILLED_CONTOURS if filled else _UNFILLED_CONTOURS
    return wrapper(data, **kwargs)


def points(data: PlottableData, **kwargs) -> Map:
    """Quick-draw a FeatureCollection of points as a marker map; returns the finished Map.

    Point input is what makes it a marker map: this adds no `kind`, so :func:`quickmap`'s own
    input-type dispatch chooses the builder. Sizing by an attribute is `size_column`, not
    `column` — the latter fills polygons and colours lines, and the static backend refuses it on points by
    name.

    Args:
        data: A pyramids `FeatureCollection` of point geometries.
        **kwargs: Forwarded to :func:`quickmap` (`crs`, `domain`, `basemap`, `coastlines`,
            `colorbar`, `backend`, plus the styling kwargs `Map.points` takes).

    Returns:
        The finished :class:`Map` — or the other tier's map when `backend=` names one.

    Raises:
        ValueError: as :func:`quickmap` raises it, including for `column` on point input and for an
            empty collection.
        CapabilityError: as :func:`quickmap` raises it, for an argument the chosen backend cannot honour.
    """
    return quickmap(data, **kwargs)


def grid_cells(data: PlottableData, **kwargs) -> Map:
    """Quick-draw raster cells as coloured polygons; returns the finished Map.

    Unlike :func:`points` and :func:`choropleth`, this does not go through :func:`quickmap`: it builds a
    :class:`Map` and calls :meth:`Map.grid_cells` on it, so it is **matplotlib only**. There is no
    ``backend=`` to choose, and passing one reaches the cleopatra glyph as an unknown styling keyword and
    is refused there.

    Args:
        data: A pyramids ``Dataset`` whose cells become one coloured polygon each.
        **kwargs: ``crs`` sets the display CRS (default ``3857``); everything else goes to
            :meth:`Map.grid_cells` — ``band``, a ``scheme``, and the caller's own ``PolygonGlyph``
            styling.

    Returns:
        The finished :class:`Map`, with a colorbar added when the drawn layer has one to draw.

    Raises:
        ValueError: from ``PolygonGlyph`` for a styling keyword it does not accept — which is also what a
            stray ``backend=`` becomes here.
    """
    from digitalearth.static import Map

    scene = Map(crs=kwargs.pop("crs", 3857))
    scene.grid_cells(data, **kwargs)
    return _finish(scene, colorbar=True)


def choropleth(data: PlottableData, column: str, **kwargs) -> Map:
    """Quick-draw a polygon FeatureCollection coloured by ``column``; returns the finished Map.

    Args:
        data: A pyramids ``FeatureCollection`` of polygon geometries.
        column: The attribute whose value fills each polygon. It is what makes the map a choropleth, so
            it is positional here rather than a keyword; on **point** input :func:`quickmap` refuses it by
            name, since points are sized by ``size_column`` instead.
        **kwargs: Forwarded to :func:`quickmap` (``crs``, ``domain``, ``basemap``, ``coastlines``,
            ``colorbar``, ``backend``, plus ``scheme``/``k``/``cmap`` and the rest of the builder's
            styling).

    Returns:
        The finished :class:`Map` — or the other tier's map when ``backend=`` names one.

    Raises:
        ValueError: as :func:`quickmap` raises it, including for ``column`` on point input and for an
            empty collection.
        CapabilityError: as :func:`quickmap` raises it, for an argument the chosen backend cannot honour.
    """
    return quickmap(data, column=column, **kwargs)


def voronoi(data: PlottableData, column: str | None = None, **kwargs) -> Map:
    """Quick-draw the Voronoi diagram of a point FeatureCollection; returns the finished Map.

    With ``column`` the cells are filled and coloured by that value (a colorbar is added); without it the cell
    outlines are drawn. ``clip`` and styling kwargs are forwarded to :meth:`Map.voronoi`.

    Args:
        data: A pyramids ``FeatureCollection`` of point geometries.
        column: Numeric column whose value colours each cell, or ``None`` (default) for
            outlines only — which is also what decides whether a colorbar is added.
        **kwargs: ``crs`` sets the display CRS (default ``3857``); everything else is forwarded to
            :meth:`Map.voronoi` (``clip``, ``cmap``, ``scheme``, ``k``, …).

    Returns:
        The finished :class:`Map`, with the cells registered as its single layer.

    Examples:
        - Outlines only: one layer, and a single axes, because there is nothing to key:
            ```python
            >>> import matplotlib
            >>> matplotlib.use("Agg")
            >>> from pyramids.feature import FeatureCollection
            >>> from digitalearth.api import voronoi
            >>> fc = FeatureCollection.read_file("tests/data/points.geojson")
            >>> m = voronoi(fc, crs=fc.epsg)
            >>> len(m.layers)
            1
            >>> len(m.fig.axes)
            1

            ```
        - Naming a column fills the cells and adds the colorbar axes alongside the map:
            ```python
            >>> import matplotlib
            >>> matplotlib.use("Agg")
            >>> from pyramids.feature import FeatureCollection
            >>> from digitalearth.api import voronoi
            >>> fc = FeatureCollection.read_file("tests/data/points.geojson")
            >>> m = voronoi(fc, column="fid", crs=fc.epsg)
            >>> len(m.fig.axes)
            2

            ```

    See Also:
        digitalearth.static.builders.vector.VectorMixin.voronoi: the ``Map`` method this wraps.
    """
    from digitalearth.static import Map

    scene = Map(crs=kwargs.pop("crs", 3857))
    scene.voronoi(data, column=column, **kwargs)
    return _finish(scene, colorbar=column is not None)


def cartogram(
    data: PlottableData, scale: str, column: str | None = None, **kwargs
) -> Map:
    """Quick-draw a cartogram (polygons scaled by ``scale``); returns the finished Map.

    With ``column`` the scaled polygons are filled and coloured by that value (a colorbar is added); without it
    the outlines are drawn. ``limits`` and styling kwargs are forwarded to :meth:`Map.cartogram`.

    Args:
        data: A pyramids ``FeatureCollection`` of polygon geometries.
        scale: Numeric column whose value **sizes** each polygon — it is scaled about its own
            centroid by a factor normalised across the layer. Required, and distinct from
            ``column``: this one distorts area, ``column`` only colours.
        column: Numeric column whose value colours each scaled polygon, or ``None``
            (default) for outlines only — which also decides whether a colorbar is added.
        **kwargs: ``crs`` sets the display CRS (default ``3857``); everything else is forwarded to
            :meth:`Map.cartogram` (``limits``, ``cmap``, ``scheme``, ``k``, …).

    Returns:
        The finished :class:`Map`, with the scaled polygons registered as its single layer.

    Examples:
        - Size the polygons by a column and draw their outlines — one layer, one axes:
            ```python
            >>> import matplotlib
            >>> matplotlib.use("Agg")
            >>> from pyramids.feature import FeatureCollection
            >>> from digitalearth.api import cartogram
            >>> fc = FeatureCollection.read_file("tests/data/points.geojson")
            >>> fc["geometry"] = fc.geometry.buffer(500.0)
            >>> m = cartogram(fc, scale="fid", crs=fc.epsg)
            >>> len(m.layers)
            1
            >>> len(m.fig.axes)
            1

            ```
        - Size *and* colour by the same column: the fill is keyed by the colorbar axes:
            ```python
            >>> import matplotlib
            >>> matplotlib.use("Agg")
            >>> from pyramids.feature import FeatureCollection
            >>> from digitalearth.api import cartogram
            >>> fc = FeatureCollection.read_file("tests/data/points.geojson")
            >>> fc["geometry"] = fc.geometry.buffer(500.0)
            >>> m = cartogram(fc, scale="fid", column="fid", crs=fc.epsg)
            >>> len(m.fig.axes)
            2

            ```

    See Also:
        digitalearth.static.builders.vector.VectorMixin.cartogram: the ``Map`` method this wraps.
    """
    from digitalearth.static import Map

    scene = Map(crs=kwargs.pop("crs", 3857))
    scene.cartogram(data, scale=scale, column=column, **kwargs)
    return _finish(scene, colorbar=column is not None)


def quadtree(data: PlottableData, column: str | None = None, **kwargs) -> Map:
    """Quick-draw a quadtree choropleth of a point FeatureCollection; returns the finished Map.

    Cells are coloured by an aggregate of ``column`` (or point count when ``None``) and a colorbar is added.
    ``agg``/``nmax``/``nmin``/``clip`` and styling kwargs are forwarded to :meth:`Map.quadtree`.

    Args:
        data: A pyramids ``FeatureCollection`` of point geometries.
        column: Numeric column aggregated per cell, or ``None`` (default) to colour by point count.
            Unlike the other wrappers here, it does **not** decide the colorbar — a quadtree
            is always a filled choropleth, so the bar is always drawn.
        **kwargs: ``crs`` sets the display CRS (default ``3857``); everything else is forwarded to
            :meth:`Map.quadtree` (``agg``, ``nmax``, ``nmin``, ``clip``, ``cmap``, ``scheme``,
            ``k``, …).

    Returns:
        The finished :class:`Map`, with the aggregated cells registered as its single layer.

    Examples:
        - Without a column the cells carry density; ``nmax`` sets how finely the box splits:
            ```python
            >>> import matplotlib
            >>> matplotlib.use("Agg")
            >>> from pyramids.feature import FeatureCollection
            >>> from digitalearth.api import quadtree
            >>> fc = FeatureCollection.read_file("tests/data/points.geojson")
            >>> m = quadtree(fc, crs=fc.epsg, nmax=1)
            >>> len(m.layers)
            1
            >>> len(m.fig.axes)  # always filled, so always keyed
            2

            ```
        - With a column the cells carry an aggregate of it instead of a count:
            ```python
            >>> import matplotlib
            >>> matplotlib.use("Agg")
            >>> from pyramids.feature import FeatureCollection
            >>> from digitalearth.api import quadtree
            >>> fc = FeatureCollection.read_file("tests/data/points.geojson")
            >>> m = quadtree(fc, column="fid", agg="max", crs=fc.epsg, nmax=1)
            >>> len(m.fig.axes)
            2

            ```

    See Also:
        digitalearth.static.builders.vector.VectorMixin.quadtree: the ``Map`` method this wraps.
    """
    from digitalearth.static import Map

    scene = Map(crs=kwargs.pop("crs", 3857))
    scene.quadtree(data, column=column, **kwargs)
    return _finish(scene, colorbar=True)


def kde(data: PlottableData, **kwargs) -> Map:
    """Quick-draw a 2-D kernel-density surface of a point FeatureCollection; returns the finished Map.

    ``clip`` and styling kwargs (``levels``/``shade``/``gridsize``/``cmap``/…) are forwarded to :meth:`Map.kde`.

    Like :func:`grid_cells`, this builds a :class:`Map` and draws on it rather than going through
    :func:`quickmap`, so it is **matplotlib only**: there is no ``backend=`` to choose.

    Args:
        data: A pyramids ``FeatureCollection`` of point geometries.
        **kwargs: ``crs`` sets the display CRS (default ``3857``); everything else goes to
            :meth:`Map.kde` — ``clip``, and the caller's own ``KDEGlyph`` styling.

    Returns:
        The finished :class:`Map`, with a colorbar added when the drawn layer has one to draw.

    See Also:
        digitalearth.static.builders.vector.VectorMixin.kde: the ``Map`` method this wraps.
    """
    from digitalearth.static import Map

    scene = Map(crs=kwargs.pop("crs", 3857))
    scene.kde(data, **kwargs)
    return _finish(scene, colorbar=True)


def sankey(
    data: PlottableData,
    column: str | None = None,
    scale: str | None = None,
    **kwargs,
) -> Map:
    """Quick-draw a spatial flow / Sankey map of a line FeatureCollection; returns the finished Map.

    ``column`` colours each path and ``scale`` sets its width (both optional); styling kwargs are forwarded to
    :meth:`Map.sankey`. A colorbar is added when ``column`` is given.

    Args:
        data: A pyramids ``FeatureCollection`` of ``LineString``/``MultiLineString`` geometries; a
            MultiLineString contributes one path per part.
        column: Numeric column whose value **colours** each path, or ``None`` (default) for
            one colour — which is also what decides whether a colorbar is added.
        scale: Numeric column whose value sets each path's **line width**, or ``None``
            (default) for a uniform width. Independent of ``column``: either, both, neither.
        **kwargs: ``crs`` sets the display CRS (default ``3857``); everything else is forwarded to
            :meth:`Map.sankey` (``width_limits``, ``width_scale``, ``cmap``, ``size_legend``, …).

    Returns:
        The finished :class:`Map`, with the flow paths registered as its single layer.

    Examples:
        - Bare paths at a uniform width: nothing is encoded, so nothing is keyed:
            ```python
            >>> import matplotlib
            >>> matplotlib.use("Agg")
            >>> import geopandas as gpd
            >>> from shapely.geometry import LineString
            >>> from pyramids.feature import FeatureCollection
            >>> from digitalearth.api import sankey
            >>> gdf = gpd.GeoDataFrame(
            ...     {"flow": [1.0, 2.0]},
            ...     geometry=[LineString([(0, 0), (1, 1)]), LineString([(0, 1), (1, 2)])],
            ...     crs="EPSG:4326",
            ... )
            >>> m = sankey(FeatureCollection(gdf), crs=4326)
            >>> len(m.layers)
            1
            >>> len(m.fig.axes)
            1

            ```
        - Colour by one column and widen by another (the same one here) — colour gets the bar:
            ```python
            >>> import matplotlib
            >>> matplotlib.use("Agg")
            >>> import geopandas as gpd
            >>> from shapely.geometry import LineString
            >>> from pyramids.feature import FeatureCollection
            >>> from digitalearth.api import sankey
            >>> gdf = gpd.GeoDataFrame(
            ...     {"flow": [1.0, 2.0]},
            ...     geometry=[LineString([(0, 0), (1, 1)]), LineString([(0, 1), (1, 2)])],
            ...     crs="EPSG:4326",
            ... )
            >>> m = sankey(FeatureCollection(gdf), column="flow", scale="flow", crs=4326)
            >>> len(m.fig.axes)
            2

            ```

    See Also:
        digitalearth.static.builders.vector.VectorMixin.sankey: the ``Map`` method this wraps.
    """
    from digitalearth.static import Map

    scene = Map(crs=kwargs.pop("crs", 3857))
    scene.sankey(data, column=column, scale=scale, **kwargs)
    return _finish(scene, colorbar=column is not None)
