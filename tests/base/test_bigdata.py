"""Tests for :mod:`digitalearth.base.bigdata` — the shared big-data cutoff and the rule that validates it.

Round-2 review **L6**: ``validate_big_data_threshold`` ran the caller's value through ``int()``, which
*truncated* a fraction (``1.9`` became ``1``, cutting over one row earlier than asked) and let every other
bad value escape as a bare ``ValueError``/``TypeError`` from ``int`` itself, naming neither the parameter nor
the call. A cutoff is a count of rows, so anything that is not one is now refused by name.
"""

import importlib
import inspect
from pathlib import Path

import pytest

from digitalearth.base.bigdata import (
    DEFAULT_BIG_DATA_THRESHOLD,
    POLYGON_VERTEX_BUDGET,
    polygon_vertex_count,
    refuse_complex_polygons,
    validate_big_data_threshold,
)
from digitalearth.base.contract_clauses import clause

# The 3-D tier's own cutoff, read here rather than restated: `three_d.bigdata` is numpy and `logging` only, so
# naming it costs the lean `dev` environment no engine import (`tests/three_d/test_lazy_engine.py` holds that
# for the tier). Reading it is what ties C8's wording to the constant instead of to a copy of it (R2-M1).
from digitalearth.three_d.builders.bigdata import DEFAULT_CELL_BUDGET

CALLER = "InteractiveMap.points()"


class TestAWholeRowCountIsAccepted:
    """The values that really are a row count still pass, unchanged."""

    @pytest.mark.parametrize(
        ("given", "expected"), [(1000, 1000), (0, 0), (1000.0, 1000)]
    )
    def test_a_whole_count_comes_back_as_an_int(self, given, expected):
        """An integral value is the count it names, whether it was written as an ``int`` or a ``float``.

        Args:
            given: The cutoff as the caller wrote it.
            expected: The count it means.

        Test scenario:
            ``1000.0`` is a whole number of rows, so refusing it would be pedantry — the rule is about
            values that are *not* counts, not about which literal spelling was used.
        """
        assert validate_big_data_threshold(given, caller=CALLER) == expected

    def test_the_shared_default_survives_the_check(self):
        """The package default is itself a legal cutoff — the guard must never reject the fallback."""
        assert (
            validate_big_data_threshold(DEFAULT_BIG_DATA_THRESHOLD, caller=CALLER)
            == DEFAULT_BIG_DATA_THRESHOLD
        )


class TestAValueThatIsNotARowCountIsRefused:
    """L6 — a cutoff that cannot be a row count is named, not coerced into one."""

    def test_a_fraction_is_refused_instead_of_truncated(self):
        """``1.9`` used to become ``1`` silently, cutting over one row earlier than the caller asked.

        Test scenario:
            This is the actual defect: no error, no warning, and a routing decision one row off. The
            message has to name the keyword and the call, because the truncation is invisible in the
            output.
        """
        with pytest.raises(ValueError) as excinfo:
            validate_big_data_threshold(1.9, caller=CALLER)
        message = str(excinfo.value)
        assert message.startswith(CALLER), message
        assert "whole number of rows" in message, (
            f"the message must say what a valid cutoff is, got {message!r}"
        )
        assert "1.9" in message, (
            f"the message must quote the value it refused, got {message!r}"
        )

    @pytest.mark.parametrize(
        "given",
        [float("nan"), float("inf"), float("-inf"), "abc", None, True, False, "1000"],
    )
    def test_a_non_count_is_refused_with_the_parameter_named(self, given):
        """Every non-count answers the same way, naming ``big_data_threshold`` and the call.

        Args:
            given: A value that is not a whole number of rows.

        Test scenario:
            ``int("abc")`` and ``int(nan)`` raised a bare ``ValueError``, ``int(None)`` a ``TypeError`` and
            ``int(inf)`` an ``OverflowError`` — three different classes, none of them mentioning the
            keyword, and only the negative case was documented in ``Raises:``. ``True`` is in the list
            because ``int(True)`` is ``1``: a flag silently became a one-row cutoff.
        """
        with pytest.raises(ValueError) as excinfo:
            validate_big_data_threshold(given, caller=CALLER)
        message = str(excinfo.value)
        assert message.startswith(CALLER), message
        assert "whole number of rows" in message, message

    def test_a_negative_cutoff_keeps_its_own_message(self):
        """A negative cutoff is a different mistake (an "unlimited" sentinel) and keeps its own wording."""
        with pytest.raises(ValueError, match="must not be negative"):
            validate_big_data_threshold(-1, caller=CALLER)


#: Every tier that routes a layer by size, as `(module, facade)`. Written down rather than discovered, and
#: `TestEveryTierWithTheCutoffIsListed` is what refuses a tier that gained the cutoff without joining it.
CUTOFF_TIERS = (
    ("digitalearth.web", "WebMap"),
    ("digitalearth.interactive", "InteractiveMap"),
    ("digitalearth.three_d", "Scene3D"),
)

#: The Core name for the cutoff, and the suffix every spelling of it carries.
CUTOFF = "big_data_threshold"
CUTOFF_SUFFIX = "_threshold"


def _cutoff_builders(facade) -> dict:
    """Return every public builder on a facade that takes a size cutoff, and the names it takes it under.

    Args:
        facade: The tier's facade class.

    Returns:
        `{builder: [parameter, ...]}` for the builders with at least one `*_threshold` parameter. Read off
        signatures, so it costs no engine: all three facades import without theirs, which is what lets one
        check ask all three tiers in the `main` matrix.
    """
    found = {}
    for name in dir(facade):
        if name.startswith("_"):
            continue
        held = getattr(facade, name, None)
        if not callable(held):
            continue
        try:
            parameters = inspect.signature(held).parameters
        except (
            TypeError,
            ValueError,
        ):  # pragma: no cover - a C-level callable has no signature
            continue
        spellings = [
            parameter for parameter in parameters if parameter.endswith(CUTOFF_SUFFIX)
        ]
        if spellings:
            found[name] = spellings
    return found


def _cutoff_facade(module: str, name: str):
    """Return a tier's facade class, skipping the test when the package will not import.

    Args:
        module: The tier's package.
        name: The facade's class name.

    Returns:
        The class.
    """
    return getattr(pytest.importorskip(module), name)


class TestTheCutoffIsSpelledOneWayWhereverItAppears:
    """Contract C8, held across every tier that has the cutoff.

    The clause once ended "with one deprecated alias", which described the **interactive** tier's history as
    though it were a universal rule: that tier really did carry a prior spelling (`rasterize_threshold`, on
    `points`, `polygons` and `trimesh`), and `WebMap` and `Scene3D` never had one, so neither could keep the
    clause without inventing a keyword purely in order to retire it. Nothing here is released, so the prior
    spelling was deleted instead and the clause says what is left: the Core name everywhere, `None` as the
    per-call sentinel, and **no** second spelling on any tier.
    """

    @pytest.mark.parametrize(("module", "name"), CUTOFF_TIERS, ids=lambda value: value)
    def test_every_builder_takes_the_cutoff_under_the_core_name(self, module, name):
        """A builder that routes by size takes `big_data_threshold`.

        Args:
            module: The tier's package.
            name: The facade's class name.
        """
        facade = _cutoff_facade(module, name)
        builders = _cutoff_builders(facade)
        assert builders != {}, f"{name} has no builder taking a size cutoff"
        wrong = {
            builder: spellings
            for builder, spellings in builders.items()
            if CUTOFF not in spellings
        }
        assert wrong == {}, (
            f"{name} routes by size under another name only: {wrong}; the cutoff is spelled {CUTOFF!r} on "
            "every tier"
        )

    @pytest.mark.parametrize(("module", "name"), CUTOFF_TIERS, ids=lambda value: value)
    def test_the_per_call_override_defers_to_the_map_when_unset(self, module, name):
        """`None` is the sentinel that means "use the map's attribute" — the clause's second reach.

        Args:
            module: The tier's package.
            name: The facade's class name.

        Test scenario:
            A signature default other than `None` would make the per-call override indistinguishable from
            the map's own setting: the builder could not tell a caller's value from its own default, which is
            the distinction the shared resolver exists to keep.
        """
        facade = _cutoff_facade(module, name)
        defaults = {
            builder: inspect.signature(getattr(facade, builder))
            .parameters[CUTOFF]
            .default
            for builder in _cutoff_builders(facade)
        }
        wrong = {
            builder: default
            for builder, default in defaults.items()
            if default is not None
        }
        assert wrong == {}, (
            f"{name} defaults the per-call cutoff to a value rather than to the map: {wrong}"
        )

    @pytest.mark.parametrize(("module", "name"), CUTOFF_TIERS, ids=lambda value: value)
    def test_no_builder_takes_a_second_spelling_of_it(self, module, name):
        """The other half of "one way wherever it appears": there is no second name to pass instead.

        Args:
            module: The tier's package.
            name: The facade's class name.

        Test scenario:
            The builders are read for **any** parameter ending in the cutoff's suffix, so a tier that grew a
            second spelling — or kept its old one working beside the Core name — is reported with the builder
            that takes it. That is what the clause's earlier wording allowed and what it no longer does.
        """
        facade = _cutoff_facade(module, name)
        extra = {
            builder: [spelling for spelling in spellings if spelling != CUTOFF]
            for builder, spellings in _cutoff_builders(facade).items()
            if any(spelling != CUTOFF for spelling in spellings)
        }
        assert extra == {}, (
            f"{name} takes a second spelling of the cutoff beside {CUTOFF!r}: {extra}"
        )


class TestEveryTierWithTheCutoffIsListed:
    """`CUTOFF_TIERS` is written down, so something has to refuse a tier that is missing from it."""

    #: Every tier's facade, including the one with no size route, so the walk below can ask it.
    FACADES = {
        "digitalearth.static": "Map",
        "digitalearth.web": "WebMap",
        "digitalearth.interactive": "InteractiveMap",
        "digitalearth.three_d": "Scene3D",
    }

    def test_no_shipped_tier_routes_by_size_unlisted(self):
        """A tier that gained the cutoff would otherwise be held to none of the checks above.

        Test scenario:
            The static tier has no size route at all — it draws every row it is given — so it is
            legitimately absent from `CUTOFF_TIERS`. Discovered by walking the packages that ship a
            capability table rather than by trusting that, because "legitimately absent" is exactly the claim
            that goes stale.
        """
        root = Path(__file__).resolve().parents[2] / "src" / "digitalearth"
        listed = {module for module, _ in CUTOFF_TIERS}
        unlisted = []
        for path in sorted(root.glob("*/capabilities.py")):
            module = f"digitalearth.{path.parent.name}"
            if module in listed or module not in self.FACADES:
                continue
            facade = getattr(importlib.import_module(module), self.FACADES[module])
            if _cutoff_builders(facade):
                unlisted.append(module)
        assert unlisted == [], (
            f"{unlisted} route a layer by size and are not in CUTOFF_TIERS, so contract C8 is asserted of "
            "them nowhere"
        )


class TestTheCutoffsDefaultIsPerUnitOfMeasure:
    """Contract C8's wording about the default must be true of the 3-D tier too.

    The clause said "one shared default", which was true while the cutoff existed only on the two 2-D tiers:
    both read `DEFAULT_BIG_DATA_THRESHOLD`, 50 000 **rows**. The 3-D tier then took the same keyword over
    `DEFAULT_CELL_BUDGET`, 500 000 **cells** — deliberately, because a row is one feature and a cell is one
    triangle or one voxel, so one number could not mean both. The clause kept claiming a shared default
    anyway, and nothing asserted its words for the tier that broke them.
    """

    def test_the_clause_names_both_defaults_rather_than_one(self):
        """The rule must state a default per unit of measure, naming each number and its unit.

        Test scenario:
            The first version of this guard looked for the literals `"50 000"` and `"500 000"` written into
            the test, which is a second copy of the clause rather than a reading of the code: retuning
            `DEFAULT_CELL_BUDGET` to 777 000 left both this test and its sibling green while the clause named
            a number nothing used (review R2-M1). The numbers are now spelled **from the constants**, in the
            space-separated form the clause writes them in, so either constant moving breaks this.
        """
        rule = clause(8).rule
        spelled = {
            "the row cutoff": f"{DEFAULT_BIG_DATA_THRESHOLD:,}".replace(",", " "),
            "the cell budget": f"{DEFAULT_CELL_BUDGET:,}".replace(",", " "),
        }
        missing = [
            f"{what} ({number})"
            for what, number in spelled.items()
            if number not in rule
        ]
        assert missing == [], (
            f"contract C8 states the cutoff's default without naming {missing}: {rule}"
        )

    #: How each tier carrying the cutoff is named in prose. A clause is written for a reader rather than
    #: generated, so the word cannot be derived from the module name — but the *set* can be checked against
    #: `CUTOFF_TIERS`, which is what makes a tier that gains the cutoff have to be named in the clause too.
    IN_PROSE = {
        "digitalearth.interactive": "interactive",
        "digitalearth.web": "web",
        "digitalearth.three_d": "3-D",
    }

    def test_every_tier_with_the_cutoff_has_a_word_in_this_table(self):
        """The table above may not fall behind `CUTOFF_TIERS`, or the check below asks about fewer tiers."""
        listed = {module for module, _ in CUTOFF_TIERS}
        assert listed == set(self.IN_PROSE), sorted(
            listed.symmetric_difference(self.IN_PROSE)
        )

    @pytest.mark.parametrize("module", sorted(IN_PROSE))
    def test_the_clause_names_each_tier_that_has_the_cutoff(self, module):
        """Counting tiers instead of naming them is what made the clause false.

        Args:
            module: The tier whose prose word must appear.

        Test scenario:
            The clause said "the two 2-D tiers", and the two tiers that actually read
            `DEFAULT_BIG_DATA_THRESHOLD` are interactive and **web**. A reader checking that against a
            package whose four tiers are matplotlib, interactive, 3-D and web looks at static and interactive
            and finds the sentence false — while the branch's own guard says the static tier has no size
            route at all (review R2-M2). A count cannot be checked; a name can.
        """
        word = self.IN_PROSE[module]
        assert word in clause(8).rule, (
            f"contract C8 does not name the {word} tier, which routes by size: {clause(8).rule}"
        )

    def test_the_clause_says_the_one_tier_without_the_cutoff_has_none(self):
        """The other half of naming them: the tier a reader would otherwise count in is named out."""
        assert "static" in clause(8).rule, (
            f"contract C8 leaves a reader to work out which tier has no cutoff: {clause(8).rule}"
        )

    @pytest.mark.parametrize("unit", ["rows", "cells"])
    def test_the_clause_names_the_unit_each_default_is_counted_in(self, unit):
        """A number without its unit is the ambiguity the clause was restated to remove.

        Args:
            unit: The unit under test.
        """
        rule = clause(8).rule
        assert unit in rule, (
            f"contract C8 states a default without saying it counts {unit}: {rule}"
        )

    def test_the_two_defaults_are_different_quantities(self):
        """The row cutoff and the cell budget are separate constants, and must not be collapsed.

        Test scenario:
            The other way to make the clause true is to converge the defaults. That would either reduce a
            single DEM tile — hundreds of thousands of cells — or stop a 50 000-feature vector layer from
            switching renderer. `three_d/bigdata.py` records the measurements behind the 500 000, so the
            divergence is the deliberate half and the clause was the wrong half.
        """
        assert DEFAULT_CELL_BUDGET > DEFAULT_BIG_DATA_THRESHOLD, (
            f"a cell budget of {DEFAULT_CELL_BUDGET} is not above the {DEFAULT_BIG_DATA_THRESHOLD}-row "
            "cutoff, so the two no longer measure different things"
        )


class _Ring:
    """A minimal duck of a shapely ring: only ``coords``, whose ``len`` is the vertex count."""

    def __init__(self, n: int):
        self.coords = range(n)


class _Poly:
    """A duck of a shapely ``Polygon`` — exterior ring plus optional hole rings, no shapely import."""

    geom_type = "Polygon"

    def __init__(self, exterior: int, holes: tuple[int, ...] = ()):
        self.exterior = _Ring(exterior)
        self.interiors = [_Ring(h) for h in holes]


class _Multi:
    """A duck of a shapely ``MultiPolygon`` — one part per member."""

    geom_type = "MultiPolygon"

    def __init__(self, *parts: _Poly):
        self.geoms = list(parts)


class _Point:
    """A duck of a non-polygon geometry — a ``geom_type`` but no ``exterior``/``interiors``."""

    geom_type = "Point"


class TestThePolygonComplexityGuard:
    """#625 — the 3-D/interactive polygon fail-fast guard: count vertices, refuse over the budget."""

    def test_counts_every_ring_of_every_part(self):
        """A polygon's exterior and holes and each multipolygon member all contribute to the count."""
        geoms = [_Poly(5, holes=(4,)), _Multi(_Poly(5), _Poly(4))]
        assert polygon_vertex_count(geoms) == (5 + 4) + (5 + 4), (
            f"vertex count wrong: {polygon_vertex_count(geoms)}"
        )

    def test_under_the_budget_passes_silently(self):
        """A layer at or under the budget returns None (nothing raised)."""
        assert refuse_complex_polygons([_Poly(10)], caller="x", budget=10) is None

    def test_over_the_budget_refuses_naming_call_counts_and_remedy(self):
        """Over the budget it raises ValueError naming the caller, both counts and the simplify remedy."""
        geoms = [_Poly(11)]
        with pytest.raises(ValueError) as excinfo:
            refuse_complex_polygons(geoms, caller="Scene3D.polygons()", budget=10)
        message = str(excinfo.value)
        assert "Scene3D.polygons()" in message, message
        assert "11 polygon vertices" in message, message
        assert "complexity budget of 10" in message, message
        assert "simplify" in message.lower(), message
        assert "pyramids" in message.lower(), message

    def test_default_budget_is_read_at_call_time(self, monkeypatch):
        """Passing no budget uses POLYGON_VERTEX_BUDGET, read live so a lowered module value takes effect."""
        monkeypatch.setattr("digitalearth.base.bigdata.POLYGON_VERTEX_BUDGET", 3)
        geoms = [_Poly(4)]
        with pytest.raises(ValueError, match="complexity budget of 3"):
            refuse_complex_polygons(geoms, caller="Scene3D.polygons()")

    def test_the_budget_matches_the_cell_budget(self):
        """The vertex budget is tied to the 3-D cell budget, not a second free-floating literal."""
        assert POLYGON_VERTEX_BUDGET == DEFAULT_CELL_BUDGET, (
            f"vertex budget {POLYGON_VERTEX_BUDGET} drifted from the cell budget {DEFAULT_CELL_BUDGET}"
        )

    def test_a_non_polygon_is_skipped_not_dereferenced(self):
        """A non-polygon geom contributes zero rather than raising AttributeError on its missing exterior.

        The guard runs before the drawer's `_polygon_parts`, which owns the descriptive wrong-type
        `TypeError`; the count must not pre-empt that with a cryptic `AttributeError` (#625 review L1).
        """
        assert polygon_vertex_count([_Point()]) == 0
        assert polygon_vertex_count([_Poly(5), _Point(), _Multi(_Poly(4))]) == 5 + 4
        assert (
            refuse_complex_polygons([_Point()], caller="Scene3D.polygons()", budget=1)
            is None
        )
