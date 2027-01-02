"""The table of what one tier draws: its kinds, its recipes and its refusals, in names only.

A tier is asked three questions about a layer kind: whether it declares it, whether it draws it, and which function
does. `DrawerTable` answers all three from one mapping, and loads nothing to do so.
"""

import subprocess
import sys
from dataclasses import FrozenInstanceError

import pytest

from digitalearth.base.registry import DrawerTable
from digitalearth.base.spec import (
    FigureSpec,
    LayerSpec,
    LayerTree,
    PanelSpec,
    Symbology,
    retarget_recipes,
)

#: Two kinds, one of them drawn in two ways, as a tier that dispatches on the recipe declares them.
RECIPES = {
    "raster": {"image": "flat.raster:draw_image"},
    "points": {"marker": "flat.points:draw", "density": "flat.points:draw_density"},
}


@pytest.fixture
def table():
    """Return a table that dispatches on the recipe, with a kept kind.

    Returns:
        The table.
    """
    return DrawerTable(
        "flat",
        recipes=RECIPES,
        canonical={"points": "marker"},
        kept={"custom:flat": "the caller's own object"},
    )


class TestWhatATierDraws:
    """The lists read off the table."""

    def test_the_drawn_kinds_keep_their_order(self, table):
        """A tier's list of drawn kinds is a tuple others compare, so its order is the table's.

        Args:
            table: The table under test.
        """
        assert table.kinds == ("raster", "points"), table.kinds

    def test_a_kept_kind_is_declared_and_not_drawn(self, table):
        """The tier holds such a layer for the caller, and cannot build it from a description.

        Args:
            table: The table under test.
        """
        assert table.declared - set(table.kinds) == {"custom:flat"}, table.declared

    def test_it_declares_what_it_draws_and_what_it_keeps(self, table):
        """Which is the list a tier's `Capabilities` is given.

        Args:
            table: The table under test.
        """
        expected = {"raster", "points", "custom:flat"}
        assert table.declared == expected, sorted(table.declared)

    def test_the_table_cannot_be_edited(self, table):
        """It is a module constant that several modules read.

        Args:
            table: The table under test.
        """
        with pytest.raises(TypeError, match="does not support item assignment"):
            table.recipes["points"]["smoke"] = "flat.points:draw_smoke"

    @pytest.mark.parametrize("part", ["recipes", "canonical", "kept"])
    def test_no_kind_can_be_added(self, table, part):
        """Each mapping is read-only, and not only the recipes of a kind.

        Args:
            table: The table under test.
            part: The mapping.
        """
        held = getattr(table, part)
        with pytest.raises(TypeError, match="does not support item assignment"):
            held["volume"] = "flat.volume:draw"

    def test_no_part_can_be_replaced(self, table):
        """Replacing one would skip the check that the parts agree.

        Args:
            table: The table under test.
        """
        with pytest.raises(FrozenInstanceError):
            table.by_recipe = False

    def test_it_does_not_share_the_mapping_it_was_given(self):
        """Editing that mapping afterwards changes nothing."""
        rows = {"raster": {"image": "flat.raster:draw_image"}}
        table = DrawerTable("flat", recipes=rows)
        rows["raster"]["smoke"] = "flat.raster:draw_smoke"
        assert dict(table.recipes["raster"]) == {"image": "flat.raster:draw_image"}

    def test_it_does_not_share_the_other_two_mappings(self):
        """An entry added to either afterwards would never have been checked."""
        canonical, kept = {"points": "marker"}, {"custom:flat": "the caller's"}
        table = DrawerTable("flat", recipes=RECIPES, canonical=canonical, kept=kept)
        canonical["raster"] = "smoke"
        kept["raster"] = "held"
        held = (dict(table.canonical), dict(table.kept))
        assert held == ({"points": "marker"}, {"custom:flat": "the caller's"}), held

    def test_a_table_by_kind_has_the_same_parts(self):
        """The short way to build one passes on the tier's name and the kinds it keeps."""
        drawers, kept = {"raster": "flat.raster:draw"}, {"custom:flat": "the caller's"}
        table = DrawerTable.by_kind("flat", drawers, kept=kept)
        assert (table.tier, dict(table.kept)) == ("flat", kept), table


class TestChoosingADrawer:
    """`drawer` — the name of the function that draws a layer."""

    @pytest.mark.parametrize(
        "kind, via, expected",
        [
            ("raster", "image", "flat.raster:draw_image"),
            ("points", "marker", "flat.points:draw"),
            ("points", "density", "flat.points:draw_density"),
        ],
    )
    def test_the_recipe_chooses(self, table, kind, via, expected):
        """Each recipe has its own function.

        Args:
            table: The table under test.
            kind: The layer's kind.
            via: The recipe the layer records.
            expected: The function.
        """
        assert table.drawer(kind, via) == expected, (kind, via)

    @pytest.mark.parametrize("via", [None, "smoke", "marker"])
    def test_a_kind_with_one_recipe_still_refuses_another(self, table, via):
        """A layer described by another tier is translated first, so an unknown recipe here is a mistake.

        Args:
            table: The table under test.
            via: A recipe `raster` does not have.
        """
        with pytest.raises(KeyError) as refusal:
            table.drawer("raster", via)
        assert refusal.value.args[0] == (
            f"a 'raster' layer records {via!r} as how it was drawn; this tier draws one of ['image']"
        ), refusal.value.args[0]

    def test_the_canonical_recipe_is_not_assumed(self, table):
        """It says how to translate another tier's layer, and nothing about one that records no recipe.

        Args:
            table: The table under test.
        """
        with pytest.raises(KeyError, match="a 'points' layer records None as how it"):
            table.drawer("points", None)

    @pytest.mark.parametrize("via", [None, "", "imshow", "smoke"])
    def test_a_table_by_kind_does_not_read_the_recipe(self, via):
        """Such a tier draws a kind one way, so what another tier recorded makes no difference.

        Args:
            via: Whatever the layer records.
        """
        table = DrawerTable.by_kind("flat", {"raster": "flat.raster:draw"})
        assert table.drawer("raster", via) == "flat.raster:draw", via


class TestRefusingAKind:
    """`require` — the sentence every tier refuses a kind in."""

    def test_a_drawn_kind_passes(self, table):
        """It is a guard, not a getter.

        Args:
            table: The table under test.
        """
        assert table.require("raster") is None, "no refusal"

    def test_the_refusal_names_the_kinds_the_tier_draws(self, table):
        """Sorted, whatever order the table has them in, and without the kept one.

        Args:
            table: The table under test.
        """
        with pytest.raises(KeyError) as refusal:
            table.require("volume")
        assert refusal.value.args[0] == (
            "the flat tier does not draw 'volume' layers; it draws ['points', 'raster']"
        ), refusal.value.args[0]

    def test_the_tiers_reason_is_quoted(self, table):
        """A kind the tier decided against says why.

        Args:
            table: The table under test.
        """
        with pytest.raises(KeyError) as refusal:
            table.require("volume", reason=lambda kind: f"{kind} needs depth")
        assert refusal.value.args[0] == (
            "the flat tier does not draw 'volume' layers — volume needs depth; "
            "it draws ['points', 'raster']"
        ), refusal.value.args[0]

    def test_a_reason_that_is_not_there_leaves_no_gap(self, table):
        """Most refused kinds are ones the tier never mentioned.

        Args:
            table: The table under test.
        """
        with pytest.raises(KeyError) as refusal:
            table.require("volume", reason=lambda kind: None)
        assert "'volume' layers; it draws" in refusal.value.args[0], refusal.value

    def test_a_kept_kind_is_refused_as_a_kind_without_a_drawer(self, table):
        """It is declared, and there is still nothing to call for it.

        Args:
            table: The table under test.
        """
        with pytest.raises(KeyError, match="does not draw 'custom:flat' layers; it"):
            table.require("custom:flat")

    def test_choosing_a_drawer_refuses_the_kind_the_same_way(self, table):
        """Asked for directly, an unknown kind is not reported as an unknown recipe.

        Args:
            table: The table under test.
        """
        with pytest.raises(KeyError, match="the flat tier does not draw 'volume'"):
            table.drawer("volume", "image")


class TestATableThatContradictsItself:
    """A mistake in a tier's table is refused where the table is written."""

    @pytest.mark.parametrize(
        "parts, message",
        [
            ({"tier": ""}, "tier must be a non-empty name"),
            ({"tier": 3}, "tier must be a non-empty name"),
            ({"recipes": {"raster": {}}}, "gives 'raster' no drawer"),
            ({"recipes": {"raster": {"image": "draw_image"}}}, "'module:function'"),
            ({"recipes": {"raster": {"image": ":draw"}}}, "'module:function'"),
            ({"recipes": {"raster": {"image": print}}}, "'module:function'"),
            ({"recipes": {"raster": {"image": b"flat:draw"}}}, "'module:function'"),
            ({"recipes": {"raster": {"a": "flat:draw", "b": "draw"}}}, "under 'b'"),
            ({"canonical": {"points": "smoke"}}, "canonical recipe 'smoke' is not one"),
            ({"canonical": {"volume": "ray"}}, "canonical recipe 'ray' is not one"),
            ({"kept": {"raster": "held"}}, "as drawn and as kept"),
            ({"kept": {"custom:flat": " "}}, "needs the reason"),
            ({"kept": {"custom:flat": True}}, "needs the reason"),
            ({"by_recipe": False}, "gives 'points' 2 drawers"),
        ],
    )
    def test_it_is_refused(self, parts, message):
        """Each part is checked against the others.

        Args:
            parts: The fields that are wrong.
            message: What the refusal says.
        """
        fields = {"tier": "flat", "recipes": RECIPES, **parts}
        with pytest.raises(ValueError, match=message):
            DrawerTable(**fields)


class TestTranslatingAnotherTiersRecipes:
    """The table's two mappings are the ones `retarget_recipes` reads."""

    @pytest.mark.parametrize(
        "kind, expected", [("raster", "image"), ("points", "marker")]
    )
    def test_a_foreign_recipe_becomes_the_tiers_own(self, table, kind, expected):
        """A kind's only recipe is unambiguous, and the canonical one settles the rest.

        Args:
            table: The table under test.
            kind: The layer's kind.
            expected: The recipe it is drawn with here.
        """
        layer = LayerSpec("x", kind, symbology=Symbology(props={"via": "foreign"}))
        figure = FigureSpec(panels=(PanelSpec("map"),), layers=LayerTree((layer,)))
        drawn = retarget_recipes(figure, table.recipes, table.canonical)
        assert drawn.layers.get("x").symbology.props["via"] == expected, kind


class TestTheImportCost:
    """A tier's declaration reads its table before the tier's engine is known to be installed."""

    def test_building_and_asking_a_table_imports_nothing_it_names(self):
        """The module named here does not exist, so loading it would fail."""
        code = (
            "import sys; from digitalearth.base.registry import DrawerTable;"
            "t = DrawerTable.by_kind('flat', {'raster': 'no_such_package.raster:draw'});"
            "print(t.drawer('raster'), 'no_such_package' in sys.modules)"
        )
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=True
        )
        assert result.stdout.split() == ["no_such_package.raster:draw", "False"], (
            result.stdout or result.stderr
        )
