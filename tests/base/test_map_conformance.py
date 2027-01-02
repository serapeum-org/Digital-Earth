"""One set of behavioural questions every tier's map answers the same way (U-4, #323).

The conformance suite had a name half and no behavioural half. `tests/test_contract_names.py`,
`tests/base/test_contract.py` and `tests/base/test_capabilities.py` hold every facade to CORE /
PENDING and to its own `Capabilities`; `tests/base/test_renderer_conformance.py` holds all four renderers to
one behaviour. Between them nothing asked the question a caller actually asks: **does the same call, on any
tier, produce the same described result?** A tier can answer to every Core name, with every declared keyword,
and still describe a different figure than its neighbour — because a name test reads a signature and never
makes the call.

So this is the other half. A tier supplies three things — its name, a way to hand back an empty map, and
whatever it legitimately cannot do — and inherits every probe below. **Adding a tier is a subclass**, and
what the three that sign here write is a `backend` string, a `make()`, and — for the two framing probes
alone — a row in :data:`FRAME_READERS`. The probes never mention a tier: they call the Core names (`points`,
`choropleth`, `graticule`) and read `figure_spec`, which is the whole point of the contract those names were
frozen into.

**The two framing probes read the engine, not the figure.** `set_bounds` leaves no layer behind, so there is
nothing in `figure_spec` to read — and every tier keeps a *record* of the framing call (`_frame_bounds` on
the two 2-D tiers, `_fit` on the web one), so a probe reading that record back would agree with the caller
whether or not the frame ever reached the engine. That is how two `move_layer` probes on this branch
passed over a feature that does not reach the picture (review H5/H6), and it is why :data:`FRAME_READERS`
goes to matplotlib's axes limits, to the plot options of the *rendered* HoloViews object, and to the
``fitBounds`` call in the page a browser is handed. It is a table row rather than a method on the subclass so
that a fourth tier signing without one fails a statement about the package
(:meth:`TestTheTablesDescribeThePackage.test_every_tier_that_signs_can_have_its_frame_read`) rather than
failing two probes in the one job that carries its engine.

**Which tiers subclass it, and why the other two cannot yet.** The package has four —
:data:`ALL_TIERS` — and **three of them sign here**: `web`, `interactive` and, since order 27a, the
default `matplotlib` tier. The static tier could not before, and the reason was a spelling and nothing
else: `points` was `PENDING` under the Core name on it because the builder was called `scatter`, so probes
written against the frozen names had nothing to call. Order 27a adopted `field`/`points`/`polygons` there,
and `points` was the only name standing between this suite and the tier that draws most of the package's
figures — measured, its `choropleth` and `graticule` already took the arguments these probes pass, and its
seed figure already described exactly :data:`EXPECTED_SEED`.

The **3-D** tier draws a scene rather than a map and has no `points`/`graticule` at all, so it is held to
the drift tables instead, through :data:`ABSENT_TIERS`. Saying that nowhere is what let
:data:`NO_PORTABLE_CHANNELS` sit empty beside two tiers that record no portable channel, reading as a
statement about the package when it was one about the subset (review R-M4); it is named in the tables now,
and :class:`TestTheTablesDescribeThePackage` re-asks it the questions those tables answer for — so an entry
cannot outlive the defect it excuses on an unsubclassed tier either (review R-L7).

**A tier that signs may still be named in a drift table**, and the static tier is the first to be both: it
folds no style keyword into a channel, so it stays on :data:`NO_PORTABLE_CHANNELS`, and the probes hold it to
recording none — which is a stronger guard than the reverse branch that covered it while it was absent,
because the probe runs on every other question too.

**Two properties, not one, since order 24.** "Publishes an encoding" used to mean one thing, and
:func:`_classification_excuse` inferred the second from the first: a tier publishing no encoding at all has
nowhere to hang a `Scale`. That inference is now wrong, because a tier can publish a colour **binding**
(`Encoding.by_field`, which a colour key hangs on) while folding no **style constant** (`points(size=7.0)`
→ a `size` encoding). The static tier is exactly that, so the two tables measure separate things and the
probes count constants only. Reading them as one would excuse the static tier from a check it passes.

**About `to_backend()`.** The brief this was written from calls for a minimal `to_backend` round trip.
`to_backend()` landed as **order 33 (U-6, #355)**; building it was explicitly not this module's job, and
nothing here changed when it did — the promised one more probe was added and no constant moved. Each tier
builds the shared seed figure (:func:`_seed`) and is held to one described result, :data:`EXPECTED_SEED`, and
`test_the_seed_figure_carried_through_to_backend_still_describes_the_same_way` now carries that figure back
through `to_backend()` and holds the drawn-again figure to the same constant — so the replay is proven
faithful on every tier that signs the suite (the three 2-D tiers; 3-D is held to the drift tables, and
`to_backend` does not target it). A round trip is only worth having if the two ends describe the same figure, so the
seed probes are its precondition. Held to the same constant, the tiers are held to each other — which is what
lets each half run in its own CI job, where only one of them collects: `web` carries MapLibre, `interactive`
carries HoloViz, and neither of those two carries the other. The `all` environment does carry both, and
:class:`TestOneStyledLayerDescribesOneChannelOnBothTiers` uses it to ask the two live tiers directly; the
constant is what holds them in the jobs that cannot. The cross-engine carry itself — a figure one tier
described drawn on another — is the full matrix in `tests/test_cross_tier_to_backend.py`.

**What a described result is, and what it deliberately leaves out.** :func:`_described` reduces a figure to
`(kind, band, visible)` per layer in draw order. It does **not** compare `symbology.props`, because there is
nothing there to compare: the web tier records MapLibre's own paint
(`{"maplibre_type": "circle", "paint": {"circle-radius": 7.0, ...}}`) and the interactive tier records
HoloViews' (`{"via": "geometry", "hv_type": "Points", "common": {"size": 7.0}, ...}`). The vocabulary's
portable answer to the same question — `Symbology.encodings`, keyed by
:data:`~digitalearth.base.spec.encoding.CHANNELS` — was written by **neither tier**; both came back with
`encodings == {}`, so a figure could round-trip its kinds, its draw order and its visibility and then be
redrawn in the target engine's default colours and sizes. Both 2-D tiers record the declared channels now
(#328) and are off :data:`NO_PORTABLE_CHANNELS`, which names the static and 3-D tiers instead, and
:class:`TestOneStyledLayerDescribesOneChannelOnBothTiers` asks the two live tiers for the same styled layer
and holds them to one set of channels.

The seed figure still carries no style, and that is deliberate: it draws `points()` with no arguments, and
the tiers' *defaults* differ — the web tier's marker is 5 pixels and the interactive tier's is 6. Which
default a tier picks is not what a round trip has to agree about; what a caller **asked** for is, so the
styled probe passes an explicit value rather than comparing two silences — and
:meth:`MapConformanceBase.test_an_unstyled_layer_publishes_no_portable_channel` holds the tiers to the same
rule in `encodings`, which briefly published each tier's defaults as though a caller had asked for them
(review R-H2).

The classification is the other thing the two tiers are held to, and it is asked in **two** places, because
the two answers differ. `choropleth(..., scheme=, k=)` goes through
:class:`~digitalearth.base.spec.scale.Scale` on every tier and both publish the result as `last_breaks`, an
attribute of the live map that no `FigureSpec` carries; :data:`EXPECTED_BREAKS` pins that as live-map parity
between two engines — not as part of the `to_backend()` precondition, which it was framed as while reading
something a figure does not carry (review R-M6). What the **figure** carries is the `Scale` on the layer's
colour encoding, guarded by :data:`NO_PORTABLE_CLASSIFICATION` and its positive counterpart
:data:`PUBLISHES_CLASSIFICATION`: **all three 2-D tiers publish it since order 24** and are held to it live,
because that binding is what a `Guide` hangs on for a colour key to follow its layer (#261). The 3-D tier is
the one named in the excuse table, and for a reason that has nothing to do with encodings — it has no
`choropleth()` to classify with at all.

**The collection trap this module is built not to fall into.** The shared renderer contract collected nothing
useful in the 3-D and interactive jobs for its whole life: its classes are gated on optional engines, and the
only job collecting `tests/base` had neither installed, so every check it declared was skipped. `test-3d` and
`test-interactive` were fixed by naming that module in the task's own command. The same fix is applied here —
and, because a fix nobody checks is a fix with a shelf life, :class:`TestEveryTierIsReallyCollected` asserts
it three ways: the tier's task names this module, the tier's environment carries the engine that ungates it,
and a real `--collect-only` run reports a non-zero item count for every tier whose engine is importable. The
first two run in **every** environment, the plain `dev` matrix included, so they cannot themselves go
uncollected.
"""

import importlib
import importlib.util
import subprocess
import sys
import tomllib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from digitalearth import to_backend
from digitalearth.base.registry import band_of

#: This module, spelled the way a pixi task and a pytest node id spell it. Both the task guard and the
#: collection guard read it, so the path is written once.
MODULE_PATH = "tests/base/test_map_conformance.py"

#: The repository root. `tests/base/<this file>` — two parents up. Resolved from `__file__` rather than from
#: the working directory, so the guards below answer the same whichever directory pytest was started in.
REPO_ROOT = Path(__file__).resolve().parents[2]

#: The kinds the seed figure draws, by the engine-neutral name every tier files them under.
POINTS = "points"
CHOROPLETH = "choropleth"
GRATICULE = "graticule"

#: The bands those kinds are drawn in. A graticule is a reference, drawn beneath the data whenever it was
#: added; points and a choropleth are data.
DATA_BAND = "data"
REFERENCE_BAND = "reference"

#: The column, scheme and class count the classification probe asks for. One spelling, used by both tiers,
#: because the promise being checked is that one call classifies one way.
COLUMN = "pop"
SCHEME = "quantiles"
CLASSES = 2

#: The marker size the style probe asks for. `size` is a declared keyword of `points` in the Core contract
#: and a declared channel in :data:`~digitalearth.base.spec.encoding.CHANNELS`, so a tier has both a reason
#: to accept it and a place to record it — which is what made its absence from `Symbology.encodings` worth
#: asserting rather than assuming.
SIZE = 7.0

#: The opacity and the colour the cross-tier probe asks for alongside `SIZE`, so three channels of three
#: different kinds are held rather than one number: a number the tiers spell differently, and a colour.
OPACITY = 0.25
COLOUR = "#cc4444"

#: The three channels, in the one keyword spelling both tiers now take.
#:
#: **They used to differ**: the web tier's opacity keyword was `opacity=` and the interactive tier's was
#: `alpha=`, and this table carried both side by side because the promise being held is that the two describe
#: one *channel* whatever each calls the keyword. Order 27a closed that (#332) — `opacity=` is the Core
#: spelling on both, with `alpha=` a deprecated alias on the interactive tier for one release — so the table
#: is one dict per tier of the same keywords. It stays keyed by tier rather than collapsing to one dict,
#: because the next divergence the probe has to straddle will need it again, and because the probe's point is
#: that two tiers are asked *separately* and answer alike.
CROSS_TIER_STYLE: dict[str, dict] = {
    "web": {"size": SIZE, "opacity": OPACITY, "color": COLOUR},
    "interactive": {"size": SIZE, "opacity": OPACITY, "color": COLOUR},
}

#: What either tier must say the styled layer draws: channel -> the value the caller asked for, sorted.
EXPECTED_CHANNELS = (("color", COLOUR), ("opacity", OPACITY), ("size", SIZE))

#: The cross-backend job, as `(pixi task, pixi environment)`. The only job with both 2-D engines in one
#: process, and so the only one where :class:`TestOneStyledLayerDescribesOneChannelOnBothTiers` runs live.
CROSS_TIER_JOB = ("test-backends", "all")

#: The class edges `COLUMN`/`SCHEME`/`CLASSES` cut :func:`_polygons` into. Two polygons valued 1 and 9, in
#: two quantile classes: the minimum, the break, the maximum. Both tiers route the request through
#: :class:`~digitalearth.base.spec.scale.Scale`, so both must publish these — which is the one symbology
#: value portable enough to compare across tiers today.
EXPECTED_BREAKS = (1.0, 5.0, 9.0)

#: The bare four-value sequence the framing probes hand every tier, in the one order a sequence has here:
#: bbox order, ``(west, south, east, north)``.
#:
#: That is the order :class:`~digitalearth.base.spec.bounds.Bounds` holds its own four numbers in, the order
#: its `from_bbox` reads and its `as_bbox` writes, and the order the interactive and web tiers already took.
#: The static tier read the *same* sequence as matplotlib's ``[xmin, xmax, ymin, ymax]``, because the rename
#: to the Core name kept `set_extent`'s argument — so one call framed two different rectangles and neither
#: tier complained (review H2). Nothing here declared the ordering, and no probe made the call, which is why
#: a name test could pass on both tiers throughout.
#:
#: The numbers are chosen so the two orderings disagree about them **without** either answer being
#: degenerate: read as matplotlib's this is x 0→10 / y 20→30, read as bbox it is x 0→20 / y 10→30. A
#: sequence whose wrong reading collapses to a zero-width box would have been caught by anything that merely
#: refused degenerate frames, which is not the promise being held.
#:
#: The four numbers are in each tier's **own display CRS**, which is the only thing a bare sequence can mean:
#: the probe is about which edge each position names, not about where on the planet the rectangle lands.
FRAME_ASKED = (0.0, 10.0, 20.0, 30.0)

#: What :func:`_seed` must describe, on any tier: `(kind, band, visible)` per layer, in draw order.
#:
#: The seed adds points, then a choropleth, then a graticule. The graticule comes **first** here because its
#: kind is drawn in the reference band, under the data, whenever it was asked for; the points and the
#: choropleth keep the order they were added in, because they share a band. So this one constant pins all
#: three questions the brief asks of a round trip — the kinds drawn, the draw order, and the visibility.
EXPECTED_SEED = (
    (GRATICULE, REFERENCE_BAND, True),
    (POINTS, DATA_BAND, True),
    (CHOROPLETH, DATA_BAND, True),
)

#: The tiers that cannot build a layer already hidden, each with what they do instead.
#:
#: A drift guard, not an excuse:
#: :meth:`TestTheTablesDescribeThePackage.test_a_tier_excused_from_hiding_at_build_still_cannot` builds the
#: hidden layer on every listed tier and **fails when the tier has been fixed**, so an entry cannot outlive
#: what it excuses — the same shape as `UNDRAWN_KINDS` in the renderer contract. Taking a tier off the list
#: is what turns its `test_a_layer_built_hidden_is_described_hidden` on.
#:
#: **The interactive and 3-D tiers both came off it; the table is empty now.** The interactive tier was
#: listed here: `points(visible=False)` fell through the builder's `**opts` to HoloViews as a style option,
#: so the element was hidden while the figure went on describing the layer visible (#327); the flag is a
#: declared parameter of every builder on that tier now. The 3-D tier was listed too — `visible=` fell
#: through its builders' `**kwargs` to PyVista, which raised `TypeError` — until
#: `Scene3DBase._add_described_layer` gained a `visible` parameter (added with the line/flat builders that the
#: Core contract requires it on). Every 3-D builder forwards its `**kwargs` through that method, so
#: `Scene3D().point_cloud(cloud, visible=False)` now binds the flag and describes the layer hidden, and
#: `set_visible()` is no longer the only way. The static tier was never listed: measured,
#: `Map(crs=4326).points(features, visible=False)` describes the layer `visible=False` (R-M4).
#:
#: The table is **empty**, and the guards below still hold it in both directions — a tier taken off it fails
#: :meth:`TestTheTablesDescribeThePackage.test_a_tier_excused_from_hiding_at_build_still_cannot` the day it is
#: fixed, and a tier named here must be reachable from :data:`ABSENT_TIERS` or a subclass — so the next tier
#: that genuinely cannot hide at build has a home.
CANNOT_HIDE_AT_BUILD: dict[str, str] = {}

#: The tiers that record no portable channel for a layer's style, each with what they record instead.
#:
#: `Symbology.encodings` is the vocabulary's answer to "what drives this layer's colour, size and opacity",
#: keyed by :data:`~digitalearth.base.spec.encoding.CHANNELS` so any tier can read any other tier's.
#:
#: **The 2-D tiers came off it; the other two never did.** Both 2-D tiers were listed: each recorded its
#: engine's own spelling — MapLibre's paint under `props['paint']`, HoloViews' resolved options under
#: `props['common']` and `props['opts']` — and neither wrote an encoding, so a styled layer described its
#: style in a form only the tier that drew it could read. Both lift the declared channels out of what they
#: already record now (#328), and because the list is guarded in **both** directions a fixed tier left on it
#: fails just as a broken tier taken off it would.
#:
#: The static and 3-D tiers were never fixed, and the empty table said otherwise (review R-M4). Measured:
#: `Map(crs=4326).points(features, size=7.0)` records `props == ['opts', 'size_column', 'via']` and
#: `encodings == {}`; `Scene3D().point_cloud(cloud, size=7.0)` records `size` flat in `props` and
#: `encodings == {}`. Neither is a 2-D map, and neither has a fold that turns its own spelling into declared
#: channels, so both are named here with what they record instead — and both are held to it, in both
#: directions, by :class:`TestTheTablesDescribeThePackage`.
NO_PORTABLE_CHANNELS: dict[str, str] = {
    "static": (
        "the caller's keywords stay in props['opts'] and go to cleopatra as they are; nothing on this tier "
        "folds them into declared channels"
    ),
    "3d": (
        "the builders record their resolved keywords flat in props — size, cmap, scheme — with no fold onto "
        "declared channels"
    ),
}

#: Each tier's CI job, as `(pixi task, pixi environment, the pixi feature carrying its engine)`.
#:
#: Read by :class:`TestEveryTierIsReallyCollected`, which is the whole reason this is written down: the
#: renderer contract's classes were gated on an engine no collecting job had, and nothing said so. A tier is
#: really covered only when its task collects this module **and** the environment that task is run in carries
#: the feature that installs its engine.
#:
#: The static tier's row is a different shape from the other two and says so honestly. Its job is the `main`
#: matrix, which passes pytest **no path at all** and so collects `testpaths` — the whole `tests/` tree, this
#: module included. The single-backend tasks name their directories explicitly, which is exactly why they had
#: to name this module too. :func:`_task_collects_the_module` is what tells the two cases apart rather than
#: demanding the module be named in a command that needs no paths. Its feature is `dev`, the only one the
#: `dev` environment carries: matplotlib and cleopatra are core dependencies here, not an extra, which is the
#: same thing said the other way round — the default tier is the one no feature gates.
TIER_JOBS: dict[str, tuple[str, str, str]] = {
    "static": ("main", "dev", "dev"),
    "web": ("test-web", "web", "web"),
    "interactive": ("test-interactive", "interactive", "interactive"),
}

#: Each tier's engine, as the module whose absence gates the tier's class. The collection guard asks whether
#: it is importable to decide whether this environment is one where that tier must contribute items.
#:
#: The static tier's is `matplotlib`, which is never absent — so its class is gated on nothing and its row
#: here means "this tier must contribute items in every environment". That is the intended reading: a job
#: that collects this module at all has to collect the default tier's probes.
TIER_ENGINES: dict[str, str] = {
    "static": "matplotlib",
    "web": "maplibre",
    "interactive": "geoviews",
}

#: The tiers whose **figure** carries no class edges, each with what carries them instead.
#:
#: `choropleth(..., scheme=, k=)` classifies through :class:`~digitalearth.base.spec.scale.Scale` on every
#: tier, and every tier publishes the result on the live map as `last_breaks`. A `FigureSpec` carries that
#: attribute on no tier — the breaks appear in no layer's `symbology.props` anywhere — and the probe that read
#: it was framed as the `to_backend()` precondition while reading something a figure does not carry
#: (review R-M6). Where a tier carries the edges in its **figure** it is as the `Scale` on the layer's colour
#: encoding, which is what this table is about and what only the interactive tier publishes today.
#:
#: Guarded in both directions by
#: :meth:`MapConformanceBase.test_a_tier_whose_figure_carries_no_class_edges_is_named_as_such`, so the entry
#: retires itself the day a tier publishes the `Scale` on its colour encoding.
#:
#: This table is about the two tiers that record encodings at all. The static and 3-D tiers are excused
#: wholesale by :data:`NO_PORTABLE_CHANNELS` — a tier that publishes no encoding publishes no scale either —
#: and that second excuse is granted by :func:`_classification_excuse`, which the guard reads. It said so
#: here and the guard read this table alone, which nothing had noticed because the two tiers that sign the
#: suite are the two named here (#337).
NO_PORTABLE_CLASSIFICATION: dict[str, str] = {
    "3d": (
        "this tier has no choropleth() to classify with — `contract.PENDING['3d']` calls a classified fill "
        "unscheduled, following polygons — so there are no class edges for a figure to carry. Its "
        "value-driven layers do publish Encoding.by_field('color', …) with a Scale since order 24, but that "
        "scale carries vmin/vmax and breaks=(), because nothing cut any"
    ),
    # `web` was listed here — "the edges become a MapLibre step expression in paint['fill-color'], which
    # carries the interior stop (5.0) and neither end; the expression is refused as a colour, so the layer
    # publishes no colour encoding to hang a Scale on". Order 24 retired it for the same reason as the
    # interactive row below: the classifying builders hand back the very `Scale` they compiled the
    # expression from, and it is published as `Encoding.by_field("color", column, scale=…)` beside the
    # expression rather than reconstructed from it. The expression is still refused as a *colour* — that
    # part of the reason stayed true and is why `portable_encodings` lifts nothing for a classified fill.
    #
    # The table is empty, and an empty excuse table is exactly what review R-M4 warned reads as a fixed
    # problem when it is not. It is not empty by neglect here: every tier that signs this suite is named in
    # `PUBLISHES_CLASSIFICATION` instead, and
    # `TestAnExcuseComesFromATableAndNotFromItsAbsence.test_every_tier_the_package_ships_is_excused_by_a_named_table`
    # checks that both-ways, so a tier can be in exactly one of the two and never in neither.
    #
    # `interactive` was listed here — "the edges become props['common']['color_levels'] beside a color naming
    # the value dimension, and a colour that names a column is refused, so the layer publishes no colour
    # encoding either". Order 24 is what retired it, exactly as this table's docstring says it would: the
    # tier's classified builders now publish `Encoding.by_field("color", column, scale=…)` carrying the very
    # `Scale` they cut, because that is what a `Guide` has to hang on for a colour key to follow its layer
    # (#261). `_class_edges` reads that scale's breaks, so the probe below is now a live check on this tier
    # rather than an excused one, and the tier is named in `PUBLISHES_CLASSIFICATION` instead.
}

#: The tiers whose **figure** does carry its class edges, as the `Scale` on the layer's colour encoding.
#:
#: The positive counterpart of the two excuse tables, and the reason
#: :meth:`TestAnExcuseComesFromATableAndNotFromItsAbsence.test_every_tier_the_package_ships_is_excused_by_a_named_table`
#: is a both-directions guard rather than "every shipped tier is excused". While that was true, nothing but a
#: make-believe tier name could exercise `_classification_excuse`'s unexcused branch; order 24 made it live
#: for the first real tier, so the set is written down and held rather than asserted empty.
#:
#: A tier joins this tuple in the change that publishes its classification, and leaves the excuse table in the
#: same breath — the two cannot both name it, which is what the guard checks.
PUBLISHES_CLASSIFICATION: tuple[str, ...] = ("interactive", "static", "web")


def _shipped_tiers() -> tuple[str, ...]:
    """Return every tier the package ships, read off the `Capabilities` each one declares.

    Returns:
        The backend names, sorted. Discovered by walking `src/digitalearth/*/capabilities.py` and importing
        each — which costs no engine, because a tier's capability table is the one module of it that is
        pure data. `base/capabilities.py` defines the class rather than a tier and declares no
        `CAPABILITIES`, so it drops out.
    """
    shipped = []
    for module_path in sorted(
        (REPO_ROOT / "src" / "digitalearth").glob("*/capabilities.py")
    ):
        module = importlib.import_module(
            f"digitalearth.{module_path.parent.name}.capabilities"
        )
        declared = getattr(module, "CAPABILITIES", None)
        if declared is not None:
            shipped.append(declared.backend)
    return tuple(sorted(shipped))


#: Every tier the package ships, as its own `Capabilities` spells the backend.
#:
#: The tables above describe a *subset* and nothing said so. Two of these four subclass
#: :class:`MapConformanceBase`; the other two are held to the drift tables instead, and
#: :class:`TestTheTablesDescribeThePackage` refuses a tier that is in neither place (review R-M4).
#:
#: **Read off the package rather than written down.** The hand-written tuple made
#: :class:`TestTheTablesDescribeThePackage` set arithmetic over test-module constants alone: no symbol under
#: `src/digitalearth/**` took part, so a fifth tier could ship and pass both checks in silence (review
#: R2-M8). This is the same fix `tests/test_contract_names.py` already applies to `EVERY_TIER`, whose own
#: comment records why: "the listed version went stale silently (#324)".
ALL_TIERS: tuple[str, ...] = _shipped_tiers()

#: The name the naming probes ask for, and what a second layer asking for it again must be given.
#:
#: One constant per spelling because both probes read both: the first checks that the name a caller gives is
#: the id they get back, the second that a name used twice is *suffixed* rather than shared — the answer all
#: four tiers now give, through :func:`~digitalearth.base.spec.layer.free_layer_id` (#321).
ASKED_NAME = "wells"
SUFFIXED_NAME = "wells-2"

#: How many of :func:`_points`' features the replay probe draws after a figure is replayed. Fewer than the
#: figure's own layer holds, so which data a layer opens can be told from how many rows it has.
REPLAYED_ROWS = 2

#: A tier name the package does not ship, for the checks that are about what the tables say rather than about
#: a tier. Written once because two classes want it: the one that proves a subclass may bring a probe of its
#: own, and the one that proves an excuse is granted by a table rather than by default.
MAKE_BELIEVE = "make-believe"

# ---------------------------------------------------------------------------------------------------------
# The seam D-11 left behind, and closed. `points()` took no `name=` on either 2-D tier — the web tier's did,
# the interactive tier's swallowed it into `**opts` — so the probe that the id a caller asked for is the id
# the figure describes could not be written, and was reserved for here (#321). It is written now, directly
# beneath `test_two_layers_are_described_in_the_order_they_were_added`, reading `figure.layers.ids` against
# the names passed in.
#
# What has *not* changed is `_described`, which still compares the seed by kind and carries no ids. Those are
# two different promises: that a caller's own name is honoured (the probes below, on a named layer), and that
# an *unnamed* layer is numbered the same way everywhere — which it is not, since the web tier numbers a
# points layer after the MapLibre type it draws (`circle-1`) and the interactive tier after the kind
# (`points-1`). Neither spelling is wrong, and settling which one every tier generates is not what naming a
# layer was about.
# ---------------------------------------------------------------------------------------------------------


def _declared_probes() -> list:
    """Return every probe the contract declares, by name.

    Returns:
        The `test_`-prefixed callables defined on :class:`MapConformanceBase` itself, sorted. Read off the
        class body rather than off an instance, because an instance reports what it *resolves* and that is
        the other half of the question.
    """
    return sorted(
        name
        for name, declared in vars(MapConformanceBase).items()
        if name.startswith("test_") and callable(declared)
    )


def _shadowed_probes(tier: type) -> list:
    """Return the declared probes a tier answers with something other than the contract's own.

    Args:
        tier: A :class:`MapConformanceBase` subclass.

    Returns:
        The names, sorted, where what `tier` resolves the name to is not the function the base declares.
        That covers every shape of shadowing at once — a probe overridden with an empty body, one replaced
        by a non-callable, one shadowed by an attribute — where a name check covers none of them, because
        the name is present either way.

        A tier's *own* probes are not in it: only the names the contract declares are asked about, which is
        what lets a tier bring a question only it can answer (review R-L8).
    """
    return sorted(
        name
        for name in _declared_probes()
        if getattr(tier, name, None) is not getattr(MapConformanceBase, name)
    )


def _points():
    """Return the point features every tier's `points()` probe draws.

    A pyramids `FeatureCollection` in EPSG:4326 rather than a bare GeoDataFrame, so each builder really goes
    through its reproject-to-display-CRS path — the interactive tier's display CRS is Web Mercator and the
    web tier's is EPSG:4326, and a probe that skipped that path would not be drawing what a caller draws.

    Returns:
        A four-point `FeatureCollection` with one numeric column.
    """
    import geopandas as gpd
    from pyramids.feature import FeatureCollection
    from shapely.geometry import Point

    return FeatureCollection(
        gpd.GeoDataFrame(
            {"value": [1.0, 2.0, 3.0, 4.0]},
            geometry=[
                Point(4.9, 52.4),
                Point(5.1, 52.1),
                Point(4.5, 52.0),
                Point(5.5, 52.9),
            ],
            crs=4326,
        )
    )


def _polygons():
    """Return the polygon features the classification probe cuts into classes.

    Two squares valued 1 and 9. Small on purpose: the point of the probe is the class edges, and two values
    in two quantile classes give edges a reader can check by hand against :data:`EXPECTED_BREAKS`.

    Returns:
        A two-polygon `FeatureCollection` with the `COLUMN` attribute.
    """
    import geopandas as gpd
    from pyramids.feature import FeatureCollection
    from shapely.geometry import Polygon

    return FeatureCollection(
        gpd.GeoDataFrame(
            {COLUMN: [1.0, 9.0]},
            geometry=[
                Polygon([(0, 0), (1, 0), (1, 1), (0, 1)]),
                Polygon([(2, 0), (3, 0), (3, 1), (2, 1)]),
            ],
            crs=4326,
        )
    )


def _point_cloud():
    """Return the three points the 3-D tier's probe draws.

    Returns:
        An `(n, 3)` array of x/y/z coordinates. Three points because the probe is about what the tier
        *records*, not about what it renders, and three is the smallest cloud PyVista will take.
    """
    import numpy as np

    return np.array([[0.0, 0.0, 1.0], [1.0, 1.0, 2.0], [2.0, 0.5, 3.0]])


def _static_map():
    """Return an empty static map in the display CRS the other tiers' probes use.

    Returns:
        The matplotlib tier's `Map`.
    """
    from digitalearth.static import Map

    return Map(crs=4326)


def _scene_3d():
    """Return an empty 3-D scene.

    Returns:
        The 3-D tier's `Scene3D`.
    """
    from digitalearth.three_d import Scene3D

    return Scene3D()


def _cloud_styled(drawn) -> None:
    """Draw one explicitly styled point cloud on the 3-D tier.

    Args:
        drawn: The scene to draw on.
    """
    drawn.point_cloud(_point_cloud(), size=SIZE)


def _cloud_hidden(drawn) -> None:
    """Ask the 3-D tier for a point cloud that starts hidden.

    Args:
        drawn: The scene to draw on.
    """
    drawn.point_cloud(_point_cloud(), visible=False)


def _static_frame(drawn) -> tuple:
    """Return the rectangle matplotlib was left holding, as ``(west, south, east, north)``.

    Args:
        drawn: The static tier's map, already framed.

    Returns:
        The axes limits, re-ordered off matplotlib's own ``(xmin, xmax)`` / ``(ymin, ymax)`` pairs. Read from
        the axes rather than from `viewport`, because the axes are what every artist is drawn against.
    """
    xmin, xmax = drawn.ax.get_xlim()
    ymin, ymax = drawn.ax.get_ylim()
    return float(xmin), float(ymin), float(xmax), float(ymax)


def _interactive_frame(drawn) -> tuple:
    """Return the rectangle HoloViews was left holding, as ``(west, south, east, north)``.

    Args:
        drawn: The interactive tier's map, already framed.

    Returns:
        The ``xlim`` / ``ylim`` plot options of the **rendered** object — what the tier's `_projected` hook
        put on it, and what Bokeh opens the figure at.
    """
    import holoviews as hv

    options = hv.Store.lookup_options("bokeh", drawn.render(), "plot").kwargs
    xmin, xmax = options["xlim"]
    ymin, ymax = options["ylim"]
    return float(xmin), float(ymin), float(xmax), float(ymax)


def _web_frame(drawn) -> tuple:
    """Return the rectangle the exported page frames itself on, as ``(west, south, east, north)``.

    Args:
        drawn: The web tier's map, already framed.

    Returns:
        The first argument of the page's ``fitBounds`` call, out of the ``var data = {...}`` payload the
        browser is handed. The page inlines the whole MapLibre library, which names ``fitBounds`` in its own
        source, so the payload is parsed rather than the page searched.

    Raises:
        AssertionError: when the page carries no call payload, or carries no ``fitBounds`` call in it.
    """
    import json

    page = drawn.to_html()
    marker = page.rfind("var data = ")
    assert marker != -1, "the exported page carries no call payload"
    opening = marker + len("var data = ")
    payload = json.loads(page[opening : page.index("};", opening) + 1])
    for name, arguments in payload["calls"]:
        if name == "fitBounds":
            west, south, east, north = arguments[0]
            return float(west), float(south), float(east), float(north)
    raise AssertionError(f"the exported page never frames itself: {payload['calls']}")


#: How to read the frame each tier was left holding, by backend.
#:
#: **The read has to reach the engine, and that is why this is per tier rather than one probe.** Every tier
#: also keeps a *record* of the framing call — `_frame_bounds` on the two 2-D tiers, `_fit` on the web
#: one — and reading that record back is the trap two of this branch's other findings fell into: a probe that
#: asserts on a request passes while the engine ignores it (review H5/H6, both `move_layer`). So each reader
#: goes to where the frame lands: matplotlib's axes limits, the plot options of the *rendered* HoloViews
#: object, and the ``fitBounds`` call in the page a browser is handed.
#:
#: Keyed by the tiers that subclass :class:`MapConformanceBase`, and held to that by
#: :meth:`TestTheTablesDescribeThePackage.test_every_tier_that_signs_can_have_its_frame_read` — so a fourth
#: tier signing the suite cannot inherit the framing probes with nothing to read them with. The 3-D tier is
#: absent on purpose, but no longer because it lacks the Core name: it adopted `Scene3D.set_bounds` at GRP-1
#: (beside `domain()`), so `PENDING["3d"]` no longer lists it. It stays out of these readers because it draws a
#: scene, not a `Map`, and has no `points`/`graticule` under the Core names to subclass :class:`MapConformanceBase`
#: with — it is reached through `ABSENT_TIERS` below instead, and its `set_bounds` is covered by
#: `tests/three_d/test_set_bounds3d.py`.
FRAME_READERS: dict[str, Callable[[Any], tuple]] = {
    "static": _static_frame,
    "interactive": _interactive_frame,
    "web": _web_frame,
}


@dataclass(frozen=True)
class OutsideTheSuite:
    """How to reach a tier that does not subclass :class:`MapConformanceBase`.

    The tables above excuse a tier from a promise, and an excuse is only honest while something re-asks the
    question. The subclassed tiers are re-asked by the base class; the one that is not had nothing asking, so
    an entry for it would have been a claim rather than a measurement (review R-M4/R-L7).

    Attributes:
        engine: The module whose absence means this tier cannot be exercised here, for `importorskip`.
        make: Returns an empty map or scene of that tier.
        styled: Draws one layer on it with an explicit `size=`, so there is a channel to record.
        hidden: Asks it for a layer that starts hidden.
    """

    engine: str
    make: Callable[[], Any]
    styled: Callable[[Any], None]
    hidden: Callable[[Any], None]


#: The tier the probes above do not reach, and how to ask it the questions the tables answer for.
#:
#: The 3-D tier draws a scene rather than a map and has no `points` or `graticule` under any spelling, so it
#: cannot inherit probes written against the frozen Core names. That is why it is not a subclass, and it is
#: why it needs this.
#:
#: **The static tier came off.** It was here for one reason — `points` was `PENDING` under the Core spelling,
#: because the builder was called `scatter` — and order 27a adopted the spelling, so it signs the contract
#: directly now (:class:`TestStaticMapConformance`). Its reverse branches were the two checks below; the
#: probes it inherits ask the same questions, and eleven more.
ABSENT_TIERS: dict[str, OutsideTheSuite] = {
    "3d": OutsideTheSuite("pyvista", _scene_3d, _cloud_styled, _cloud_hidden),
}


def _closed(drawn) -> None:
    """Release a map built outside the `drawn` fixture.

    Args:
        drawn: The map or scene to close.
    """
    try:
        drawn.close()
    except Exception:  # pragma: no cover - a closed map may refuse a second close
        pass


def _asked_to_hide(tier: OutsideTheSuite, drawn) -> str:
    """Ask one tier for a layer that starts hidden, and say what it did about it.

    Args:
        tier: The tier's row in :data:`ABSENT_TIERS`.
        drawn: Its empty map or scene.

    Returns:
        `"refused"` when the builder raised rather than take the flag, `"hidden"` when the figure describes
        the layer hidden, and `"visible"` when it accepted the flag and described the layer visible anyway.
        Three answers rather than two because a tier on :data:`CANNOT_HIDE_AT_BUILD` can fail either way,
        and only `"hidden"` means the entry has to come off.
    """
    try:
        tier.hidden(drawn)
    except TypeError:
        return "refused"
    figure = drawn.figure_spec
    shown = figure.layers.get(figure.layers.ids[-1]).visible
    return "visible" if shown else "hidden"


def _class_edges(symbology) -> tuple:
    """Return the class edges a layer's symbology carries, from the one place they could portably live.

    Args:
        symbology: The layer's recorded `Symbology`.

    Returns:
        The `breaks` of the :class:`~digitalearth.base.spec.scale.Scale` on the layer's `color` encoding,
        or `()` when the layer publishes no colour encoding, or one with no scale. Only that one place is
        read: a tier's own spelling of the same edges — MapLibre's `step` expression, HoloViews'
        `color_levels` — is what `Symbology.encodings` exists to replace, so finding the edges there would
        say the figure carries them when only that tier can read them.
    """
    encoding = dict(symbology.encodings).get("color")
    scale = getattr(encoding, "scale", None)
    return tuple(getattr(scale, "breaks", None) or ())


def _task_collects_the_module(command: str, manifest: dict) -> bool:
    """Say whether a pixi task's pytest command really collects this module.

    Two shapes of task collect it, and only one of them names it. The single-backend tasks pass explicit
    directories (`pytest -vvv tests/web …`), so pytest collects those and nothing else — which is how the
    renderer contract went uncollected in every job for its whole life, and why naming this module in the
    command was the fix. The `main` matrix passes **no** path, so pytest falls back to `testpaths` and
    collects the whole tree, this module with it. Demanding the module be named there would demand a
    redundant argument; assuming a task collects everything would excuse the very defect this guards.

    Naming the module is not sufficient on its own either: nothing in it is marked, so a task that
    *selects* a marker (`-m mpl`) collects this module and deselects every item in it. Only a negated
    expression (`-m 'not mpl'`, `-m 'not image3d'`) leaves an unmarked item standing, which is what the real
    tier tasks use.

    Args:
        command: The task's command line, as the manifest spells it.
        manifest: The parsed `pyproject.toml`, for `testpaths`.

    Returns:
        `True` when the items here survive both the paths and the marker expression. `False` otherwise —
        which covers the two cases that matter: a command that names some `tests/` paths and not this one,
        and one that selects a marker nothing here carries.
    """
    tokens = command.split()
    if "-m" in tokens:
        selected = command.split("-m", 1)[1].lstrip().lstrip("'\"")
        if not selected.startswith("not "):
            return False
    if MODULE_PATH in command:
        return True
    if any(token.startswith("tests") for token in tokens):
        return False
    covered = manifest["tool"]["pytest"]["ini_options"]["testpaths"]
    return any(MODULE_PATH.startswith(f"{root.rstrip('/')}/") for root in covered)


def _classification_excuse(backend: str) -> str | None:
    """Return why a tier's figure carries no class edges, or `None` when it must carry them.

    **This once resolved two tables, and no longer can, because order 24 separated what they measure.**
    `NO_PORTABLE_CHANNELS` was read as a second, wholesale excuse — a tier publishing no encoding at all has
    nowhere to hang a `Scale`, so not publishing one followed from not publishing any (#337). That inference
    held while "publishes an encoding" was one property. It is now two:

    * **Folding style keywords into channels** — does `points(size=7.0)` record `size` as a *constant*
      encoding? That is what :data:`NO_PORTABLE_CHANNELS` is about, and the static and 3-D tiers still do not.
    * **Publishing a colour binding** — does a value-driven layer record `Encoding.by_field("color", …)` with
      the `Scale` it was classified by? Order 24 made all four tiers do this, because that binding is what a
      `Guide` hangs on for a colour key to follow its layer (#261).

    A tier can now do the second without the first, and the static tier is exactly that: no folded `size`, but
    a colour binding carrying `(1.0, 5.0, 9.0)`. Resolving the old inference here would have excused it from a
    check it passes, which is the same stale-excuse rot these tables exist to prevent — only pointing the
    other way.

    Args:
        backend: The tier's name, as its `Capabilities` spells it.

    Returns:
        The tier's row in :data:`NO_PORTABLE_CLASSIFICATION`, or `None` for a tier that must publish
        :data:`EXPECTED_BREAKS`.
    """
    return NO_PORTABLE_CLASSIFICATION.get(backend)


def _described(figure) -> tuple:
    """Reduce a figure to the part of it every tier must describe alike.

    Args:
        figure: The tier's `figure_spec`.

    Returns:
        `(kind, band, visible)` per layer, in draw order. The band is the layer's own override where it set
        one and its kind's band otherwise, because a tier that leaves `band` unset is not thereby drawing
        somewhere else — both tiers here leave it unset and rely on the kind, and comparing the raw field
        would say they agree while saying nothing.

        Ids are left out for the reason the D-11 seam above records. Style is left out because the seed asks
        for none, and a tier's *default* marker size is its own business —
        :class:`TestOneStyledLayerDescribesOneChannelOnBothTiers` is where an explicitly styled layer is
        held to one answer.
    """
    return tuple(
        (layer.kind, layer.band or band_of(layer.kind), layer.visible)
        for layer in figure.layers
    )


def _class_of(backend: str) -> str:
    """Return the name of the test class that signs the contract for a tier.

    Args:
        backend: The tier's name.

    Returns:
        The class name, derived from the backend the same way the classes below are named, so a tier added
        to :data:`TIER_JOBS` without a class is reported as collecting nothing rather than skipped silently.
    """
    return f"Test{backend.capitalize()}MapConformance"


def _collected_ids(target: str) -> tuple:
    """Return the pytest node ids a real collection of this module reports.

    Runs pytest in a child process rather than reasoning about what pytest *would* collect, because the
    regression being guarded against is precisely a gap between the two: the renderer contract's classes
    looked collected to a reader and reported nothing to a CI job.

    Args:
        target: What to collect, as a pytest argument — this module, optionally narrowed to one class.

    Returns:
        The node ids, one per collected item.

    Raises:
        AssertionError: when the child process fails for a reason other than collecting nothing, since a
            crashed collector answering "no items" would otherwise read as a tier that contributes none.
    """
    finished = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "--collect-only",
            "-q",
            "-p",
            "no:cacheprovider",
            target,
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert finished.returncode in (0, 5), (
        f"collecting {target!r} failed:\n{finished.stdout}\n{finished.stderr}"
    )
    return tuple(
        line.strip()
        for line in finished.stdout.splitlines()
        if "::" in line and line.strip().startswith(MODULE_PATH)
    )


class MapConformanceBase:
    """The behavioural probes themselves. A tier inherits them by naming itself and handing back a map.

    Every probe asks a question a caller would ask, through the Core names the contract froze — never through
    a tier's own spelling, and never about a signature, which the name half already covers. A tier that
    cannot answer one of them declares that in the module-level table the probe reads, with the reason and a
    guard that fails once the tier can.

    Attributes:
        backend: The tier's name as its `Capabilities` spells it, and the key into every table above.
    """

    backend: str = ""

    def make(self):
        """Return an open map with nothing drawn on it yet.

        Returns:
            The tier's map object.

        Raises:
            NotImplementedError: when the tier has not supplied one.
        """
        raise NotImplementedError

    def close(self, drawn) -> None:
        """Release the map and whatever it registered.

        Args:
            drawn: The object :meth:`make` returned.
        """
        drawn.close()

    @pytest.fixture
    def drawn(self):
        """Yield an open map, closed on the way out.

        The object registry holds strong references to what a builder was handed, so a probe that drew and
        walked away would leak its features for the life of the session.

        Yields:
            The tier's map object.
        """
        built = self.make()
        yield built
        try:
            self.close(built)
        except Exception:  # pragma: no cover - a closed map may refuse a second close
            pass

    def _seed(self, drawn):
        """Draw the shared seed figure — the one :data:`EXPECTED_SEED` describes.

        Points first, then a choropleth, then a graticule. The order is chosen so the result answers two
        questions at once: two data layers keep the order they were added in, and the reference layer added
        last is still described first.

        Args:
            drawn: The map to draw on.

        Returns:
            The map's `figure_spec` after the three calls.
        """
        drawn.points(_points())
        drawn.choropleth(_polygons(), COLUMN, scheme=SCHEME, k=CLASSES)
        drawn.graticule(lon_step=30.0, lat_step=30.0)
        return drawn.figure_spec

    def _hidden_layer(self, drawn):
        """Draw one layer the caller asked to be hidden, and return how the figure describes it.

        Args:
            drawn: The map to draw on.

        Returns:
            The drawn layer's `visible` flag, as the figure reports it.
        """
        drawn.points(_points(), visible=False)
        figure = drawn.figure_spec
        return figure.layers.get(figure.layers.ids[-1]).visible

    def test_two_layers_are_described_in_the_order_they_were_added(self, drawn):
        """Draw two things and the figure should say two things, in the order they were drawn.

        Args:
            drawn: The map under test.

        Test scenario:
            The most basic promise a description makes, and the one a tier can break without any name test
            noticing: three of the four tiers addressed a layer by its position in a list, so an underlay
            inserted at index 0 moved every position a caller held. Two layers of one kind, so the answer is
            about order alone and not about how a tier sorts bands.
        """
        drawn.points(_points())
        drawn.points(_points())
        figure = drawn.figure_spec
        assert [layer.kind for layer in figure.layers] == [POINTS, POINTS], (
            f"the {self.backend} tier drew two point layers and described "
            f"{[layer.kind for layer in figure.layers]}"
        )
        assert tuple(figure.layers.ids) == tuple(drawn.layer_ids), (
            f"the {self.backend} tier's figure and its layer_ids disagree about draw order: "
            f"{tuple(figure.layers.ids)} vs {tuple(drawn.layer_ids)}"
        )

    def test_the_name_a_caller_gives_is_the_id_the_figure_describes(self, drawn):
        """Name a layer and the figure should call it that, on any tier.

        Args:
            drawn: The map under test.

        Test scenario:
            The probe this module reserved and could not write (#321). An id is not decoration — it is what
            `get_layer`, `remove_layer` and a layer switcher key on — so a tier that accepts a name and files
            the layer under a generated one hands the caller an id they never asked for and cannot guess.
            The web and 3-D tiers honoured a name; the static and interactive tiers took no `name=` at all
            and dropped it into the engine's styling, where it either did nothing or coloured something.
        """
        drawn.points(_points(), name=ASKED_NAME)
        assert drawn.figure_spec.layers.ids == (ASKED_NAME,), (
            f"the {self.backend} tier was asked for a layer called {ASKED_NAME!r} and described "
            f"{drawn.figure_spec.layers.ids}"
        )

    def test_a_name_used_twice_is_suffixed_rather_than_shared(self, drawn):
        """Two layers under one name get one id each — the second suffixed, never the same.

        Args:
            drawn: The map under test.

        Test scenario:
            The other half of naming, and the half the tiers disagreed about: `free_layer_id` counts the
            **name** (`wells`, `wells-2`), while the static and interactive tiers counted the *scene* and
            produced `wells-4` when three other layers had been drawn first. Held here rather than per tier
            because the id is what a caller writes down afterwards, so the same script must address the same
            layer whichever backend drew it. Sharing one id instead would be worse than either: it makes the
            second layer unaddressable, and silently drops one of the two from anything keyed by id.
        """
        drawn.points(_points(), name=ASKED_NAME)
        drawn.points(_points(), name=ASKED_NAME)
        assert drawn.figure_spec.layers.ids == (ASKED_NAME, SUFFIXED_NAME), (
            f"the {self.backend} tier drew {ASKED_NAME!r} twice and described "
            f"{drawn.figure_spec.layers.ids}"
        )

    def test_an_unnamed_layer_on_a_replayed_map_is_numbered_past_the_one_it_holds(
        self, drawn
    ):
        """A map drawn from another map's figure gives its next unnamed layer of that kind the next number.

        Args:
            drawn: The map under test — the one whose figure is replayed, kept open so its data stays readable.

        Test scenario:
            A replayed map holds a layer no builder on it minted: the figure installs it whole, under the id
            it already carries. Each 2-D tier kept its own record of the ids it had issued, which knew
            nothing of that layer, so the next unnamed `points()` was handed the same id a second time. The
            layer tree refused the duplicate, and on two tiers the rollback of the refused add then removed
            the layer the figure had brought.

            The stem is read off the replayed id rather than written down, because the tiers generate
            different ones (`points` on two, `circle` on the web one) and that difference is not what this
            holds them to. What it holds them to is the rule: the new layer is `<stem>-2`, the replayed one is
            still there, and each of the two opens its own data — four points for the layer the figure
            brought, two for the one drawn after.
        """
        drawn.points(_points())
        (brought,) = drawn.figure_spec.layers.ids
        stem, _, number = brought.rpartition("-")
        assert number == "1", (
            f"the {self.backend} tier numbered its first unnamed point layer {brought!r}"
        )
        second = f"{stem}-2"
        replayed = to_backend(drawn.figure_spec, backend=self.backend)
        try:
            replayed.points(_points().iloc[:REPLAYED_ROWS])
            figure = replayed.figure_spec
            ids = tuple(figure.layers.ids)
            rows = {
                layer.id: len(figure.sources[layer.source_id or ""].open())
                for layer in figure.layers
            }
        finally:
            _closed(replayed)
        assert ids == (brought, second), (
            f"the {self.backend} tier replayed {brought!r}, drew one more unnamed point layer and "
            f"described {ids}"
        )
        assert rows == {brought: len(_points()), second: REPLAYED_ROWS}, (
            f"the {self.backend} tier's two point layers open {rows} rows; the replayed one holds "
            f"{len(_points())} and the one drawn after it {REPLAYED_ROWS}"
        )

    def test_a_reference_layer_is_described_beneath_the_data_it_references(self, drawn):
        """A graticule asked for last is still drawn under the data, so it must be described first.

        Args:
            drawn: The map under test.

        Test scenario:
            Draw order is the band's, not the call's. A tier that appended in call order would put a
            graticule over the map it references — which is what every tier did before the layer tree owned
            z-order, and what a name test cannot see.
        """
        drawn.points(_points())
        drawn.graticule(lon_step=30.0, lat_step=30.0)
        described = [layer.kind for layer in drawn.figure_spec.layers]
        assert described == [GRATICULE, POINTS], (
            f"the {self.backend} tier described {described}; a graticule belongs under the data whenever it "
            "was added"
        )

    def test_the_same_seed_figure_is_described_the_same_way_on_every_tier(self, drawn):
        """The round-trip probe: one sequence of Core calls, one described result, whichever tier made it.

        Args:
            drawn: The map under test.

        Test scenario:
            This is the check `to_backend()` (order 33, landed #355) is held to; the probe that carries the
            seed back through it is
            `test_the_seed_figure_carried_through_to_backend_still_describes_the_same_way` below, which reads
            the same constant off the drawn-again figure. Both tiers are compared with one constant rather than
            with each other,
            because the `web` and `interactive` jobs each carry one engine and collect one tier — so this
            probe still holds them to each other in the jobs where only one of them is live. The `all`
            environment carries both, and :class:`TestOneStyledLayerDescribesOneChannelOnBothTiers` is what
            asks them directly there.
        """
        described = _described(self._seed(drawn))
        assert described == EXPECTED_SEED, (
            f"the {self.backend} tier describes the seed figure as {described}"
        )

    def test_the_seed_figure_carried_through_to_backend_still_describes_the_same_way(
        self, drawn
    ):
        """The probe this module reserved for `to_backend()`: carry the seed back and read it unchanged.

        Args:
            drawn: The map under test — the tier that describes the seed, and the one it is carried back onto.

        Test scenario:
            The one more probe the module docstring promised `to_backend()` (order 33, U-6, landed #355)
            would gain. The probe above holds a tier's own `figure_spec` to :data:`EXPECTED_SEED`; this
            carries that figure back through `to_backend(..., backend=self.backend)` and holds the
            *drawn-again* figure to the same constant — so the replay through `from_figure`/`draw_figure` is
            proven faithful (every kind, band, visibility and the draw order) on each tier, in the job that
            carries its engine. Same-tier here, because each per-tier job holds one engine; the cross-engine
            matrix is `tests/test_cross_tier_to_backend.py`. The source map (`drawn`) is kept open across the
            carry — the fixture closes it only on teardown — so an in-memory source stays readable.
        """
        carried = to_backend(self._seed(drawn), backend=self.backend)
        try:
            described = _described(carried.figure_spec)
        finally:
            _closed(carried)
        assert described == EXPECTED_SEED, (
            f"the {self.backend} tier describes the seed carried through to_backend as {described}"
        )

    def test_the_same_classification_gives_the_same_class_edges_on_every_tier(
        self, drawn
    ):
        """One column, one scheme, one class count — one set of breaks on the **live map**, on any tier.

        Args:
            drawn: The map under test.

        Test scenario:
            Both tiers route a graduated `choropleth` through `Scale`, which is the single place the
            classifier is reached, and both publish the result as `last_breaks` — the interactive tier's
            docstring says so explicitly, "for legend parity with the web tier", and nothing checked it. A
            tier that classified locally would draw a legend that disagreed with its own fill.

            `last_breaks` is an attribute of the map object and **no `FigureSpec` carries it** (measured:
            it appears in no layer's `symbology.props` on either tier). So this is live-map parity between two
            engines, not a statement about what survives a write to JSON, and it is not part of the
            `to_backend()` precondition the probes above are — a probe cannot be the precondition for carrying
            a figure across while reading something the figure does not carry (review R-M6). What the figure
            carries is the `Scale` on the layer's colour encoding, asked separately by
            :meth:`test_a_tier_whose_figure_carries_no_class_edges_is_named_as_such`, which the interactive
            tier now answers and the web tier does not.
        """
        drawn.choropleth(_polygons(), COLUMN, scheme=SCHEME, k=CLASSES)
        assert tuple(drawn.last_breaks) == EXPECTED_BREAKS, (
            f"the {self.backend} tier cut {COLUMN!r} into {tuple(drawn.last_breaks)}"
        )

    def test_a_tier_whose_figure_carries_no_class_edges_is_named_as_such(self, drawn):
        """And the figure's own answer to the same question, which is a different answer.

        Args:
            drawn: The map under test.

        Test scenario:
            A drift guard over the gap the probe above leaves, in both directions.
            :class:`~digitalearth.base.spec.scale.Scale` on the layer's `color` encoding is where class
            edges would have to live for `to_backend()` to carry them, and :func:`_class_edges` looks
            exactly there. A tier :func:`_classification_excuse` excuses must carry none; a tier it does not
            must carry :data:`EXPECTED_BREAKS`, so the day a tier publishes its classification the entry
            comes off and this becomes the cross-seam check the classification probe was mistaken for.

            The excuse is resolved through that helper rather than read off
            :data:`NO_PORTABLE_CLASSIFICATION` here, because a tier that records **no** encoding has nowhere
            to hang a `Scale` and was excused in that table's prose and by nothing in this branch (#337).
        """
        drawn.choropleth(_polygons(), COLUMN, scheme=SCHEME, k=CLASSES)
        figure = drawn.figure_spec
        symbology = figure.layers.get(figure.layers.ids[-1]).symbology
        carried = _class_edges(symbology)
        excuse = _classification_excuse(self.backend)
        if excuse is not None:
            assert carried == (), (
                f"the {self.backend} tier's figure now carries {carried}, and it is excused because "
                f"{excuse}; take it off the table that excuses it so the cross-tier check holds it"
            )
            return
        assert carried == EXPECTED_BREAKS, (
            f"the {self.backend} tier's figure carries {carried} for a graduated choropleth; publish the "
            "Scale on the colour encoding, or name the tier in NO_PORTABLE_CLASSIFICATION"
        )

    def test_a_layer_nobody_hid_is_described_visible(self, drawn):
        """The complement that stops the hidden-layer probes passing by describing everything hidden.

        Args:
            drawn: The map under test.
        """
        drawn.points(_points())
        figure = drawn.figure_spec
        assert figure.layers.get(figure.layers.ids[-1]).visible is True, (
            f"the {self.backend} tier described a layer nobody hid as hidden"
        )

    def test_a_layer_built_hidden_is_described_hidden(self, drawn):
        """Ask for a layer to start hidden and the figure should say it is hidden.

        Args:
            drawn: The map under test.

        Test scenario:
            A switcher reads the figure to decide which boxes are ticked. A tier that accepts `visible=False`
            and describes the layer visible hands the switcher a tick for a layer nobody can see — and, where
            the flag reached the engine anyway, the description and the drawing disagree about one layer.
            The tiers that do exactly that are named in :data:`CANNOT_HIDE_AT_BUILD` and skip here.
        """
        excuse = CANNOT_HIDE_AT_BUILD.get(self.backend)
        if excuse is not None:
            pytest.skip(
                f"the {self.backend} tier cannot build a hidden layer: {excuse}"
            )
        assert self._hidden_layer(drawn) is False, (
            f"the {self.backend} tier was asked for a hidden layer and described it visible"
        )

    def test_a_tier_that_records_no_portable_channel_is_named_as_such(self, drawn):
        """`Symbology.encodings` is the one style reading any tier can take from any other.

        Args:
            drawn: The map under test.

        Test scenario:
            A drift guard over the finding, in both directions. The layer is drawn with an explicit `size=`,
            which the contract declares as a keyword of `points` and `CHANNELS` declares as a channel, so
            there really is something to record. A tier not on :data:`NO_PORTABLE_CHANNELS` must record it,
            **under that channel and with the value asked for** — recording *something* would pass a tier
            that filed the number under the wrong channel; a tier on the list must still record nothing.

            **Constants only.** This table is about a tier folding the caller's *style keywords* into
            declared channels, and since order 24 a value-driven layer also publishes a `color` **binding**
            (`Encoding.by_field`) so a colour key can hang on it. A binding is not a folded keyword — nobody
            asked for it as style — so counting one here would read the static tier's new colour binding as
            evidence it had started folding `size=`, which it has not. The binding is held by
            :data:`PUBLISHES_CLASSIFICATION` and the class-edges probe instead.
        """
        drawn.points(_points(), size=SIZE)
        figure = drawn.figure_spec
        symbology = figure.layers.get(figure.layers.ids[-1]).symbology
        recorded = sorted(
            channel
            for channel in symbology.encodings
            if symbology.encoding(channel).is_constant
        )
        if self.backend in NO_PORTABLE_CHANNELS:
            assert recorded == [], (
                f"the {self.backend} tier now folds {recorded} into constant encodings; take it off "
                "NO_PORTABLE_CHANNELS"
            )
            return
        assert "size" in recorded, (
            f"the {self.backend} tier records {recorded} for a layer drawn with size=; fold its style into "
            "Symbology.encodings, or name it in NO_PORTABLE_CHANNELS with what it records instead"
        )
        assert symbology.encoding("size").resolve() == SIZE, (
            f"the {self.backend} tier was asked for size={SIZE} and records "
            f"{symbology.encoding('size').resolve()!r}"
        )

    def test_an_unstyled_layer_publishes_no_portable_channel(self, drawn):
        """A layer nobody styled must publish no caller intent, because there was none to publish.

        Args:
            drawn: The map under test.

        Test scenario:
            The other half of the probe above, and the one the module docstring already promised: *"Which
            default a tier picks is not what a round trip has to agree about; what a caller **asked** for
            is."* `Symbology.encodings` is the field `to_backend()` (order 33) will read, so a tier that
            lifts its own builder defaults into it publishes them **as** the caller's intent — and the two
            tiers' defaults differ, so carrying an unstyled web layer across would draw it at the web
            tier's colour, opacity and size rather than the target tier's own (review R-H2). Measured
            before the fix: the web tier published `{'color': '#3388ff', 'opacity': 0.9, 'size': 5.0}` and
            the interactive tier `{'size': 6.0}` for the same `points(features)`.
        """
        drawn.points(_points())
        figure = drawn.figure_spec
        symbology = figure.layers.get(figure.layers.ids[-1]).symbology
        # Constants only, and not merely to keep `resolve()` answerable: a field binding is not a published
        # default. `resolve()` on one raises "driven by field 'value', so resolve() needs its values", which
        # is the type system saying the same thing — there is no value here that could be mistaken for the
        # caller's ask. What this probe guards against is a *builder default* published as intent, and a
        # default is by construction a constant.
        published = {
            channel: symbology.encoding(channel).resolve()
            for channel in sorted(symbology.encodings)
            if symbology.encoding(channel).is_constant
        }
        assert published == {}, (
            f"the {self.backend} tier was asked for an unstyled layer and published {published} as the "
            "caller's own style; a value its builder defaulted to is the tier's business, not a portable ask"
        )

    def _framed(self, drawn) -> tuple:
        """Return the rectangle this tier's engine was left holding.

        Args:
            drawn: The map under test, already framed.

        Returns:
            ``(west, south, east, north)``, read out of the engine by this tier's row in
            :data:`FRAME_READERS`.
        """
        reader = FRAME_READERS.get(self.backend)
        assert reader is not None, (
            f"the {self.backend} tier signs this suite and FRAME_READERS has no row for it, so the framing "
            "probes have nothing to read the engine with"
        )
        return reader(drawn)

    def test_one_sequence_frames_one_rectangle_on_every_tier(self, drawn):
        """``set_bounds`` on a bare sequence has to mean the same four edges wherever it is called.

        Args:
            drawn: The map under test.

        Test scenario:
            The probe that was missing while the name was declared (review H2). The static tier read the
            sequence as matplotlib's ``[xmin, xmax, ymin, ymax]`` and the other two as bbox
            ``(west, south, east, north)``, so `set_bounds([0, 10, 0, 50])` framed x 0→10 / y 0→50 on one
            tier and x 0→0 — a degenerate frame, accepted in silence — on the next. `CORE` declared the
            method's *keyword set* and nothing about the first positional parameter, so no name test could
            see it, and this module made no framing call at all. It declares the call shape now
            (`Method.first_argument` and `Method.sequence_order`, #344), so the spelling and the ordering are
            held by the declaration; these probes stay because they read what the **engine** framed, which a
            name test cannot.

            Read out of the engine rather than off the map's own record of the call: `_frame_bounds` and
            `_fit` would have agreed with the caller on every tier while the figure disagreed, which is the
            way two `move_layer` probes on this branch passed over a broken feature (review H5/H6).
        """
        drawn.set_bounds(list(FRAME_ASKED))
        framed = self._framed(drawn)
        assert framed == FRAME_ASKED, (
            f"the {self.backend} tier was handed {list(FRAME_ASKED)} as (west, south, east, north) and "
            f"framed {framed}"
        )

    def test_the_framing_argument_is_spelled_the_same_way_on_every_tier(self, drawn):
        """The same keyword call has to reach `set_bounds` on any tier, not just positionally.

        Args:
            drawn: The map under test.

        Test scenario:
            The other half of the same finding. The static tier's parameter was `bbox` and the other two
            tiers' was `bounds`, so `set_bounds(bounds=...)` raised `TypeError` on one and
            `set_bounds(bbox=...)` raised it on the others — a Core name whose argument ported in neither
            direction. Passed by keyword on purpose: positionally this probe would pass whatever the
            parameter were called, which is exactly why the frame is checked again afterwards.
        """
        drawn.set_bounds(bounds=list(FRAME_ASKED))
        framed = self._framed(drawn)
        assert framed == FRAME_ASKED, (
            f"the {self.backend} tier took bounds={list(FRAME_ASKED)} and framed {framed}"
        )

    def test_this_tier_contributes_a_non_zero_count_of_probes(self):
        """A tier whose class is live must really bring every probe with it.

        Test scenario:
            The per-tier half of the collection guard. It runs only where the tier's engine is installed —
            that is what its class is gated on — so reaching it at all is the evidence that this environment
            collects and runs this module for this tier. It then asks what the tier contributes, because a
            subclass that shadowed the probes, or a base class that lost them, would leave a green job
            covering nothing.

            Asked of the **resolved function**, by :func:`_shadowed_probes`. It used to be asked of names,
            with `dir(self)` on one side: `dir()` reports inherited names, so the difference was empty for
            any subclass of the base — measured, `declared=13, mine=13, missing=[]` for both real tiers and
            for a deliberately broken one too (review R2-M6). A `callable` check beside it caught only a
            probe replaced by a non-callable, so a subclass writing `def test_…(self): pass` passed both —
            which is the failure the paragraph above names. Comparing the function the tier resolves each
            name to against the one the base declares catches every shape of shadowing, and still lets a
            tier add probes of its own (review R-L8).
        """
        declared = _declared_probes()
        assert declared != [], "the contract declares no probes at all"
        shadowed = _shadowed_probes(type(self))
        assert shadowed == [], (
            f"the {self.backend} tier answers {shadowed} with something other than the probe the contract "
            f"declares, out of the {len(declared)} it declares, so those are collected and cover nothing"
        )


#: Skipping is per tier, not per module. A module-level `importorskip` would skip the base class and the
#: collection guard as well — in an environment where they are exactly what needs to run.
needs_maplibre = pytest.mark.skipif(
    importlib.util.find_spec("maplibre") is None,
    reason="the web tier needs the web environment",
)

needs_geoviews = pytest.mark.skipif(
    importlib.util.find_spec("geoviews") is None,
    reason="the interactive tier needs the interactive environment",
)


class TestStaticMapConformance(MapConformanceBase):
    """The static (matplotlib) tier — the default one, and the one that draws most of the package.

    Gated on nothing, because matplotlib is a core dependency rather than an extra: this class collects in
    every environment that collects this module, which is what makes the default tier the one tier no job can
    silently drop.

    It signs from order 27a. The only thing that had kept it out was a spelling — its point builder was
    `scatter`, so `points` was `PENDING` and the probes had nothing to call. Measured before the rename, with
    `scatter -> points` simulated, it already answered ten of the twelve probes; of the two that failed, one
    was the classification guard reading a single table (#337) and the other was a real gap, `last_breaks`,
    which this tier now publishes off the norm its polygons are coloured through.
    """

    backend = "static"

    def make(self):
        """Return an empty static map.

        Returns:
            The tier's `Map`, in EPSG:4326 — the display CRS the other tiers' probes draw in.
        """
        return _static_map()


@needs_maplibre
class TestWebMapConformance(MapConformanceBase):
    """The web (MapLibre + deck.gl) tier."""

    backend = "web"

    def make(self):
        """Return an empty web map.

        Returns:
            The map. Constructing one touches no engine; the builders lazy-import MapLibre.
        """
        from digitalearth.web import WebMap

        return WebMap()


@needs_geoviews
class TestInteractiveMapConformance(MapConformanceBase):
    """The interactive (HoloViz) tier."""

    backend = "interactive"

    def make(self):
        """Return an empty interactive map.

        Returns:
            The map. Constructing one touches no engine; the builders lazy-import HoloViz.
        """
        from digitalearth.interactive import InteractiveMap

        return InteractiveMap()


class TestEveryTierIsReallyCollected:
    """The guard the renderer contract did not have, and paid for (review M6).

    Its classes were gated on optional engines and the only job collecting `tests/base` had neither
    installed, so every check it declared skipped, in every job, for its whole life — and the suite was
    green throughout. Three checks close that here. The first two read the manifest and run in **every**
    environment, so they cannot themselves go uncollected; the third runs a real collection and counts.
    """

    @staticmethod
    def _manifest() -> dict:
        """Return the parsed `pyproject.toml`.

        Returns:
            The manifest, as a dict.
        """
        return tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))

    @pytest.mark.parametrize("backend", sorted(TIER_JOBS))
    def test_the_tiers_job_collects_this_module(self, backend):
        """A tier's task must collect this module, or the job runs none of its probes.

        Args:
            backend: The tier under test.

        Test scenario:
            `test-web` collects `tests/web` and `test-interactive` collects `tests/interactive`; neither
            reaches `tests/base` on its own. That is exactly how the renderer contract went uncollected, and
            it was fixed the same way — by naming the module in the task's own command.

            The static tier's job is the `main` matrix, which names no path and so collects `testpaths`.
            :func:`_task_collects_the_module` answers for both shapes off the manifest, and refuses the one
            that matters: a task that names *some* `tests/` paths and not this one.
        """
        task, _, _ = TIER_JOBS[backend]
        manifest = self._manifest()
        defined = manifest["tool"]["pixi"]["tasks"][task]
        command = defined["cmd"] if isinstance(defined, dict) else defined
        assert _task_collects_the_module(command, manifest), (
            f"the {task!r} task does not collect {MODULE_PATH}, so the {backend} tier's probes never run: "
            f"{command}"
        )

    @pytest.mark.parametrize("backend", sorted(TIER_JOBS))
    def test_the_tiers_environment_carries_its_engine(self, backend):
        """Collecting the module is half of it; the environment must also ungate the tier's class.

        Args:
            backend: The tier under test.

        Test scenario:
            The other half of the same failure. A job that collects this module in an environment without
            the engine collects the tier's class and skips every item in it — which reads green and covers
            nothing, and is what the `main` matrix did to the renderer contract.
        """
        _, environment, feature = TIER_JOBS[backend]
        features = self._manifest()["tool"]["pixi"]["environments"][environment][
            "features"
        ]
        assert feature in features, (
            f"the {environment!r} environment does not carry the {feature!r} feature, so the {backend} "
            f"tier's class would skip there; it has {features}"
        )

    def test_an_installed_tier_collects_a_non_zero_item_count(self):
        """Where a tier's engine is importable, collecting this module must report items for it.

        Test scenario:
            The measured half. `--collect-only` is run in a child process against this module, and every
            tier whose engine this environment has must appear in the result. An environment with no tier
            engine at all — `dev`, `viz3d`, the pure-wheel job — skips rather than passing on an empty
            question, and spawns no child process for an answer it could not check; the two manifest checks
            above are what cover those environments, which is why they read the manifest instead.
        """
        installed = [
            backend
            for backend, engine in sorted(TIER_ENGINES.items())
            if importlib.util.find_spec(engine) is not None
        ]
        if not installed:
            pytest.skip(
                "no tier engine is installed here, so there is no item count to measure; the two manifest "
                "checks above are what hold this environment"
            )
        collected = _collected_ids(MODULE_PATH)
        counted = {
            backend: len(
                [node for node in collected if f"::{_class_of(backend)}::" in node]
            )
            for backend in installed
        }
        empty = sorted(backend for backend, count in counted.items() if count == 0)
        assert empty == [], (
            f"{empty} have their engine installed here and collected no items from {MODULE_PATH}; "
            f"collected {len(collected)} items in total"
        )


class TestWhatCountsAsCollectingThisModule:
    """The helper the collection guard leans on, held to its own answers.

    :func:`_task_collects_the_module` widened that guard from "the command names this module" to "the command
    really collects it", which is the shape of change that can quietly turn a guard into a rubber stamp. So
    the four answers it has to give are asserted directly, including the two `False` ones — a helper that
    answered `True` for everything would leave `test_the_tiers_job_collects_this_module` passing for a task
    that runs none of these probes, which is precisely the defect that guard exists for.
    """

    @staticmethod
    def _manifest() -> dict:
        """Return the parsed `pyproject.toml`.

        Returns:
            The manifest, as a dict — the helper reads `testpaths` out of it.
        """
        return tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))

    def test_a_command_that_names_this_module_collects_it(self):
        """The original rule, and the one the single-backend tasks satisfy."""
        assert _task_collects_the_module(
            f"pytest -vvv tests/web {MODULE_PATH}", self._manifest()
        )

    def test_a_command_with_no_path_falls_back_to_testpaths(self):
        """The `main` matrix's shape: no path, so pytest collects the whole configured tree."""
        assert _task_collects_the_module(
            "pytest -vvv -m 'not mpl' --cov=src", self._manifest()
        )

    def test_a_command_that_names_other_test_paths_only_does_not(self):
        """The defect the guard was written for: explicit paths that leave this module out."""
        assert not _task_collects_the_module(
            "pytest -vvv tests/web tests/ops", self._manifest()
        )

    def test_a_command_that_selects_a_marker_does_not(self):
        """Nothing here is marked, so a positive `-m` collects this module and deselects every item."""
        assert not _task_collects_the_module(
            f"pytest -m mpl --mpl {MODULE_PATH}", self._manifest()
        )


class TestOneStyledLayerDescribesOneChannelOnBothTiers:
    """Two live 2-D tiers, one process, one styled layer — and one answer to "how is this styled?".

    The probes above hold each tier to a **constant**, because until the `all` environment existed no
    interpreter carried MapLibre and HoloViz at once. That is enough to stop the two drifting apart, and it
    is not enough to show that a style *crosses*: a constant can be met by a tier that spells the same
    reading in its own way. This asks the two directly, in one process, which is the capability the `all`
    environment exists for and the precondition `to_backend()` (order 33) is built on — carrying a figure
    across is only worth doing if both ends describe its style in the same words.

    **What that does and does not buy, said plainly.** Both probes below are gated on their own engine, so
    in a single-backend job one of them runs and in the `all` environment both do. What makes the two tiers
    agree is that both are held to one constant; a third probe asserting `web == interactive` was here and
    could not fail on its own, since in the only environment where it ran both sides had already been
    asserted equal to that constant (review R2-L10).

    The layer is styled explicitly, through :data:`CROSS_TIER_STYLE`. The web tier's opacity keyword was
    `opacity=` and the interactive tier's was `alpha=`, and the promise held here was never that the keywords
    match — it is that both describe the same *channel*, which is the whole reason a channel vocabulary
    exists. Order 27a made the keywords match too (#332), so the table now carries one spelling; the promise
    is unchanged, and it is the one that would survive the next divergence.

    The declaration check runs in **every** environment, so this class cannot become the thing this module
    was written to prevent: a contract that reads green because nothing collected it.
    """

    @staticmethod
    def _channels(build, style: dict) -> tuple:
        """Draw one styled point layer and return the channels the figure says it drives.

        Args:
            build: A no-argument callable returning an empty map of one tier.
            style: The keywords to draw with, in that tier's own spelling.

        Returns:
            `(channel, value)` per described encoding, sorted by channel — the portable reading of the
            layer's style, with no tier name anywhere in it.
        """
        drawn = build()
        try:
            drawn.points(_points(), **style)
            figure = drawn.figure_spec
            symbology = figure.layers.get(figure.layers.ids[-1]).symbology
            return tuple(
                (channel, symbology.encoding(channel).resolve())
                for channel in sorted(symbology.encodings)
            )
        finally:
            try:
                drawn.close()
            except (
                Exception
            ):  # pragma: no cover - a closed map may refuse a second close
                pass

    @staticmethod
    def _web() -> tuple:
        """Return the web tier's reading of the shared styled layer.

        Returns:
            Its `(channel, value)` pairs.
        """
        from digitalearth.web import WebMap

        return TestOneStyledLayerDescribesOneChannelOnBothTiers._channels(
            WebMap, CROSS_TIER_STYLE["web"]
        )

    @staticmethod
    def _interactive() -> tuple:
        """Return the interactive tier's reading of the shared styled layer.

        Returns:
            Its `(channel, value)` pairs.
        """
        from digitalearth.interactive import InteractiveMap

        return TestOneStyledLayerDescribesOneChannelOnBothTiers._channels(
            InteractiveMap, CROSS_TIER_STYLE["interactive"]
        )

    def test_the_cross_backend_job_collects_this_module(self):
        """The environment with both engines must run this module, or nothing here ever executes.

        Test scenario:
            The manifest half, and the reason it is here rather than assumed: this class skips in every
            single-backend job by design, so the only evidence that it runs at all is that the one job which
            can run it names this module. Read from `pyproject.toml`, so it answers in every environment —
            including the lean `dev` matrix, where neither engine is installed.
        """
        task, environment = CROSS_TIER_JOB
        manifest = tomllib.loads(
            (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        )
        defined = manifest["tool"]["pixi"]["tasks"][task]
        command = defined["cmd"] if isinstance(defined, dict) else defined
        assert MODULE_PATH in command, (
            f"the {task!r} task does not collect {MODULE_PATH}, so the cross-tier probes never run: "
            f"{command}"
        )
        carried = manifest["tool"]["pixi"]["environments"][environment]["features"]
        missing = sorted(
            feature for _, _, feature in TIER_JOBS.values() if feature not in carried
        )
        assert missing == [], (
            f"the {environment!r} environment is missing {missing}, so it cannot hold both 2-D tiers in "
            f"one process; it carries {carried}"
        )

    @needs_maplibre
    def test_the_web_tier_describes_the_styled_layer_by_channel(self):
        """One half of the pair, held to the constant so a wrong pair cannot agree its way to green.

        Test scenario:
            The map is built once and the answer kept, rather than rebuilt to format the message. Calling
            the helper a second time in the message built and closed a second map on a failing run, and
            could in principle report a value other than the one that failed (review R2-N2).
        """
        described = self._web()
        assert described == EXPECTED_CHANNELS, (
            f"the web tier describes the styled layer as {described}"
        )

    @needs_geoviews
    def test_the_interactive_tier_describes_the_styled_layer_by_channel(self):
        """The other half, held to the same constant, through its own keyword spelling.

        Test scenario:
            Built once, as above (review R2-N2). Between them these two are also what held the *pair*
            together: a third probe asserted `self._web() == self._interactive()`, and both sides were
            already asserted equal to :data:`EXPECTED_CHANNELS` under the same engine gates, so in the one
            environment where all three ran the pair could differ only when one of these had failed first.
            It is gone; the constant is what holds the two tiers to each other (review R2-L10).
        """
        described = self._interactive()
        assert described == EXPECTED_CHANNELS, (
            f"the interactive tier describes the styled layer as {described}"
        )


class TestTheTablesDescribeThePackage:
    """Every tier is either held by the probes above or named in a table, and nothing is silently absent."""

    def test_the_tier_list_is_read_off_the_package_and_not_written_down(self):
        """The set arithmetic below is only about the package while its scope comes from the package.

        Test scenario:
            Every symbol in the two checks that follow used to be defined in this module, `ALL_TIERS`
            included, so no change under `src/digitalearth/**` could fail either of them and a fifth tier
            would ship in silence (review R2-M8). :data:`ALL_TIERS` is discovered now, and this is what
            stops the discovery going quietly empty: a tier that ships a capability module without a
            `CAPABILITIES` table is skipped by :func:`_shipped_tiers`, which is exactly the way a derived
            list rots.
        """
        declaring = sorted(
            path.parent.name
            for path in (REPO_ROOT / "src" / "digitalearth").glob("*/capabilities.py")
            if path.parent.name != "base"
        )
        assert len(ALL_TIERS) == len(declaring), (
            f"{len(declaring)} packages under src/digitalearth declare a capability module ({declaring}) "
            f"and {len(ALL_TIERS)} of them name a backend ({list(ALL_TIERS)}); one is not being discovered"
        )

    def test_every_tier_either_signs_the_contract_or_is_named_in_a_table(self):
        """A tier that neither subclasses the base nor appears in a drift table is covered by nothing.

        Test scenario:
            The module opens "One set of behavioural questions **every tier's** map answers the same way",
            and two of the four tiers subclass it. That is defensible — and it was said nowhere, while
            `NO_PORTABLE_CHANNELS` sat empty beside two tiers that record no portable channel at all, so
            the ledger read as a statement about the package and was one about the subset (review R-M4).
        """
        unheld = sorted(
            backend
            for backend in ALL_TIERS
            if backend not in TIER_JOBS and backend not in NO_PORTABLE_CHANNELS
        )
        assert unheld == [], (
            f"{unheld} neither subclass MapConformanceBase nor appear in NO_PORTABLE_CHANNELS, so nothing "
            "in this module says anything about them"
        )

    def test_every_tier_that_signs_can_have_its_frame_read(self):
        """A tier the framing probes run on needs a way to read the frame out of its engine.

        Test scenario:
            :data:`FRAME_READERS` is the one table a tier cannot inherit its way out of: the two framing
            probes read the engine rather than the map's record of the request, and how to reach the engine
            differs per tier. A fourth tier subclassing the base with no row here would inherit both probes
            and fail them on the missing reader — this says so from the table instead, in every environment,
            rather than only in the job that carries that tier's engine.
        """
        unreadable = sorted(set(TIER_JOBS) - set(FRAME_READERS))
        assert unreadable == [], (
            f"{unreadable} subclass MapConformanceBase and have no row in FRAME_READERS, so the framing "
            "probes have no way to read what their engine was left holding"
        )

    def test_every_tier_a_table_excuses_can_be_re_asked_the_question(self):
        """An excuse is only honest while something re-asks the question it excuses.

        Test scenario:
            A tier named in a table is either a subclass — re-asked by the base class's reverse probes — or
            reachable through :data:`ABSENT_TIERS`, where the two checks below re-ask it. A name in neither
            place would be an excuse nothing can contradict, which is the shape this module exists to
            refuse.
        """
        named = (
            set(CANNOT_HIDE_AT_BUILD)
            | set(NO_PORTABLE_CHANNELS)
            | set(NO_PORTABLE_CLASSIFICATION)
        )
        unreachable = sorted(named - set(TIER_JOBS) - set(ABSENT_TIERS))
        assert unreachable == [], (
            f"{unreachable} are excused by a table and reachable from nowhere; give each one a row in "
            "ABSENT_TIERS or a subclass, so the day it is fixed something says so"
        )

    @pytest.mark.parametrize("backend", sorted(ABSENT_TIERS))
    def test_a_tier_excused_from_portable_channels_still_records_none(self, backend):
        """The reverse branch for the tiers that do not subclass the base.

        Args:
            backend: The tier under test.

        Test scenario:
            The same promise :meth:`MapConformanceBase.test_a_tier_that_records_no_portable_channel_is_named_as_such`
            makes for the subclassed tiers, asked of the two that cannot subclass. The layer is drawn with
            an explicit `size=`, which `CHANNELS` declares, so a tier that grew a fold would record
            something here and the entry would have to come off — which is what turns a real probe on for
            it. Before this existed the branch was unreachable in both directions (review R-L7).
        """
        if backend not in NO_PORTABLE_CHANNELS:
            pytest.skip(
                f"the {backend} tier is not excused from recording portable channels"
            )
        tier = ABSENT_TIERS[backend]
        pytest.importorskip(tier.engine)
        drawn = tier.make()
        try:
            tier.styled(drawn)
            figure = drawn.figure_spec
            symbology = figure.layers.get(figure.layers.ids[-1]).symbology
            recorded = sorted(symbology.encodings)
        finally:
            _closed(drawn)
        assert recorded == [], (
            f"the {backend} tier now records {recorded} for a layer drawn with size={SIZE}; take it off "
            "NO_PORTABLE_CHANNELS and give it a MapConformanceBase subclass, so the probes hold it"
        )

    @pytest.mark.parametrize("backend", sorted(ABSENT_TIERS))
    def test_a_tier_excused_from_hiding_at_build_still_cannot(self, backend):
        """The other reverse branch, for the same two tiers.

        Args:
            backend: The tier under test.

        Test scenario:
            A tier on :data:`CANNOT_HIDE_AT_BUILD` is asked for a hidden layer here too; the day it
            describes one correctly, this fails and the entry has to come off. `"refused"` and `"visible"`
            are both failures of the promise and so both leave the entry standing — only a layer really
            described hidden retires it.
        """
        if backend not in CANNOT_HIDE_AT_BUILD:
            pytest.skip(f"the {backend} tier is not on the hidden-at-build list")
        tier = ABSENT_TIERS[backend]
        pytest.importorskip(tier.engine)
        drawn = tier.make()
        try:
            outcome = _asked_to_hide(tier, drawn)
        finally:
            _closed(drawn)
        assert outcome != "hidden", (
            f"the {backend} tier now describes a layer built hidden as hidden; take it off "
            "CANNOT_HIDE_AT_BUILD so its probe runs"
        )


class TestATierMayBringAProbeOfItsOwn:
    """The count check must let a tier add to the contract, and still refuse a tier that subtracts."""

    @staticmethod
    def _with_its_own():
        """Return a subclass that declares one probe the base class does not.

        Returns:
            The class. Its name does not begin with `Test`, so pytest collects nothing from it — the point
            is the count check's answer about it, not running its probes.
        """

        class _WithItsOwn(MapConformanceBase):
            """A tier that answers every shared question and one of its own."""

            backend = MAKE_BELIEVE

            def test_something_only_this_tier_can_answer(self):
                """A probe a single tier is entitled to add, which is what the check must tolerate."""

        return _WithItsOwn

    def test_a_subclass_that_adds_a_probe_still_satisfies_the_count_check(self):
        """A tier-specific probe is a contribution, not a defect.

        Test scenario:
            The check asserted set **equality** between what a tier contributes and what the base declares,
            so any probe a tier added made the two differ and failed — with a message about "shadowed"
            probes that would not have described what happened. A tier could therefore never bring a
            question only it can answer (review R-L8).
        """
        self._with_its_own()().test_this_tier_contributes_a_non_zero_count_of_probes()

    def test_a_subclass_that_shadows_a_probe_with_a_non_callable_is_still_refused(self):
        """The direction the check exists for has to survive the widening.

        Test scenario:
            Relaxing equality to "declares at least the shared probes" is only safe while something still
            catches a subclass that keeps a probe's *name* and empties it — `dir()` reports the name either
            way, so a name check alone would pass. The check asks whether each declared probe is still
            callable on the tier.
        """
        shadowing = self._with_its_own()
        shadowing.test_a_layer_nobody_hid_is_described_visible = None
        probing = shadowing()
        with pytest.raises(AssertionError) as refusal:
            probing.test_this_tier_contributes_a_non_zero_count_of_probes()
        assert "test_a_layer_nobody_hid_is_described_visible" in str(refusal.value)

    def test_a_subclass_that_empties_a_probe_but_keeps_it_callable_is_refused_too(self):
        """The shape the name-and-callable check could not see (review R2-M6).

        Test scenario:
            A subclass writing `def test_a_layer_nobody_hid_is_described_visible(self): pass` keeps the
            name *and* stays callable, so the old check passed it — and that is precisely "a green job
            covering nothing", the failure its own docstring names. Written as a mutation rather than as a
            claim: the class below is the mutant, and the check has to refuse it.
        """
        shadowing = self._with_its_own()

        def emptied(self):
            """Stand in for the probe without asking anything."""

        shadowing.test_a_layer_nobody_hid_is_described_visible = emptied
        probing = shadowing()
        with pytest.raises(AssertionError) as refusal:
            probing.test_this_tier_contributes_a_non_zero_count_of_probes()
        assert "test_a_layer_nobody_hid_is_described_visible" in str(refusal.value)

    def test_a_subclass_that_changes_nothing_is_reported_as_shadowing_nothing(self):
        """The negative the two mutations above are measured against.

        Test scenario:
            A check that refused every subclass would pass both mutation tests and be useless. The
            untouched subclass has to come back clean, and the two real tiers are the same shape.
        """
        assert _shadowed_probes(self._with_its_own()) == [], (
            "an untouched subclass answers every declared probe with the contract's own function"
        )


class TestAnExcuseComesFromATableAndNotFromItsAbsence:
    """The half of the #337 fix that no tier's own probe can cover.

    :meth:`MapConformanceBase.test_a_tier_whose_figure_carries_no_class_edges_is_named_as_such` read
    :data:`NO_PORTABLE_CLASSIFICATION` alone, while the comment on that table excuses the tiers on
    :data:`NO_PORTABLE_CHANNELS` "wholesale — a tier that publishes no encoding publishes no scale either".
    Nothing had fired because the only tiers signing the suite were the two named in the first table; the
    static tier's Core rename made it a subclass, and against the unfixed guard its probe failed with
    "the matplotlib tier's figure carries () for a graduated choropleth; publish the Scale on the colour
    encoding, or name the tier in NO_PORTABLE_CLASSIFICATION" — a classification defect reported against a
    tier that publishes no colour encoding for a `Scale` to hang on.

    **That direction is covered by the live tier now**: `TestStaticMapConformance` runs the probe, in
    every environment, and its passing is the fix. What no tier covers is the *other* direction — that
    widening the guard's reading from one table to two did not excuse tiers no table names, which would make
    every tier's class-edge probe vacuous. That is what is asked here.
    """

    def test_a_tier_no_table_names_is_excused_from_nothing(self):
        """An excuse comes from a table, never from the absence of one.

        Test scenario:
            A helper that answered with a reason for every name would pass the live tiers' probes and excuse
            the whole package — the shape of a check narrowed until it passes rather than fixed. Measured
            against that mutation, re-measured against the helper as it now reads (R2-N7): giving
            :func:`_classification_excuse`'s lookup a default —
            ``NO_PORTABLE_CLASSIFICATION.get(backend, "it publishes no encoding at all for a Scale to hang
            on")`` — fails here with ``assert 'it publishes no encoding at all for a Scale to hang on' is
            None``, and reddens
            :meth:`test_every_tier_the_package_ships_is_excused_by_a_named_table` beside it. The mutation
            recorded before was "removing the `return None` branch", which described a two-table version of
            the helper that order 24 collapsed to a single ``.get`` — no such branch is left to remove.
        """
        assert _classification_excuse(MAKE_BELIEVE) is None, (
            f"{MAKE_BELIEVE} is named in neither table and was excused anyway, so no tier is held to its "
            "class edges any more"
        )

    def test_every_tier_the_package_ships_is_excused_by_a_named_table(self):
        """And the complement: each shipped tier's excuse, or lack of one, is traceable to a table.

        Test scenario:
            The reason the check above needs a tier name the package does not ship: while **no** shipped tier
            published its classification, nothing but a make-believe name could exercise the unexcused
            branch, and saying so was what stopped a reader concluding the branch was dead code. Order 24
            made the branch live for the interactive tier, so what is asked now is that the set of unexcused
            tiers is exactly :data:`PUBLISHES_CLASSIFICATION` — read in both directions, so a tier that
            starts publishing its `Scale` and a tier that stops both fail here rather than sliding between
            the two tables unnoticed.
        """
        unexcused = sorted(
            backend for backend in ALL_TIERS if _classification_excuse(backend) is None
        )
        assert unexcused == sorted(PUBLISHES_CLASSIFICATION), (
            f"{unexcused} are held to EXPECTED_BREAKS on their figure, and "
            f"PUBLISHES_CLASSIFICATION names {sorted(PUBLISHES_CLASSIFICATION)}; a tier that has gained or "
            "lost the Scale on its colour encoding belongs in that tuple or in one of the two excuse tables"
        )
