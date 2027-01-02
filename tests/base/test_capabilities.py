"""What a backend can draw, declared rather than discovered (U-1, #294).

`api.py` kept one table of the `quickmap` keywords each backend honours, and every other answer lived where it
was refused: the web tier's CRS check, the interactive tier's Web-Mercator guard, a channel table read by one
function. These cover the value type each tier's declaration is written in — the vocabularies it is checked
against, and the two outcomes a missing capability has.
"""

import json
import subprocess
import sys

import numpy as np
import pytest

from digitalearth.base.capabilities import (
    FEATURES,
    SCHEMES,
    Capabilities,
    CapabilityError,
    is_feature,
)
from digitalearth.base.custom import custom_kind
from digitalearth.base.raster_classes import BandClasses
from digitalearth.base.registry import furniture_kinds
from digitalearth.base.spec import CHANNELS
from tests.capability_surface import TIER_CAPABILITY_MODULES, tier_capabilities


class TestTheVocabularies:
    """Every name is checked against the table it belongs to, where the declaration is written."""

    def test_a_kind_nobody_registered_is_refused(self):
        """A typo would otherwise read as "this tier cannot draw rasters"."""
        with pytest.raises(ValueError, match="layer kinds nobody registered"):
            Capabilities("flat", kinds={"rastre"})

    def test_a_custom_kind_is_declarable(self):
        """A tier that holds a caller's own objects says which engine it holds them for (#293)."""
        declared = Capabilities("3d", kinds={custom_kind("pyvista")})
        assert "custom:pyvista" in declared.kinds, declared.kinds

    def test_a_channel_outside_the_table_is_refused(self):
        """Channels are a closed vocabulary, so a declaration cannot invent one."""
        with pytest.raises(ValueError, match="channels that are not declared"):
            Capabilities("flat", channels={"glow"})

    def test_the_tooltip_channel_is_declarable(self):
        """The channel #292 added is one a tier can claim."""
        assert "tooltip" in CHANNELS, sorted(CHANNELS)
        declared = Capabilities("web", channels={"tooltip"})
        assert declared.supports("tooltip"), declared.to_dict()

    def test_a_data_driven_channel_must_also_be_a_channel(self):
        """A channel the tier cannot set at all cannot be set from a field."""
        with pytest.raises(ValueError, match="does not list them as channels"):
            Capabilities("flat", channels={"color"}, data_driven={"size"})

    def test_furniture_is_declared_as_a_feature(self):
        """#292's furniture kinds are features under their own names."""
        declared = Capabilities("web", features={"scale_bar", "navigation"})
        assert declared.supports("scale_bar"), declared.to_dict()

    def test_every_registered_furniture_kind_is_a_feature(self):
        """The furniture registry is the growth axis; the feature table does not repeat it."""
        not_declarable = [name for name in furniture_kinds() if not is_feature(name)]
        assert not_declarable == [], (
            f"furniture no tier could declare: {not_declarable}"
        )

    def test_a_feature_nobody_declared_is_refused(self):
        """The message names both vocabularies, since a feature may come from either."""
        with pytest.raises(ValueError, match="neither declared nor furniture"):
            Capabilities("flat", features={"teleport"})

    def test_a_scheme_must_be_a_name(self):
        """Schemes come from the classifier, so only the spelling can be checked here."""
        with pytest.raises(ValueError, match="is not a name"):
            Capabilities("flat", schemes={"Quantiles"})

    def test_a_bare_string_is_refused_rather_than_split_into_letters(self):
        """`frozenset("crs")` would be three one-letter capabilities."""
        with pytest.raises(ValueError, match="must be a collection of names"):
            Capabilities("flat", features="domain")

    def test_a_backend_with_no_name_is_refused(self):
        """A declaration nobody can look up by backend name is useless."""
        with pytest.raises(ValueError, match="backend must be a non-empty name"):
            Capabilities("")

    def test_every_feature_in_the_table_documents_itself(self):
        """The table is the readable half of the support matrix."""
        undocumented = [name for name, doc in FEATURES.items() if not doc.strip()]
        assert undocumented == [], f"features with no description: {undocumented}"


class TestWhatIsDeliberatelyMissing:
    """`absent` is what separates a decision from a gap nobody has filled."""

    def test_an_absent_capability_carries_its_reason(self):
        """The reason is what a caller is shown, so it says what the tier does instead."""
        declared = Capabilities("3d", absent={"domain": "a scene has no extent to set"})
        assert declared.reason("domain") == "a scene has no extent to set", (
            declared.absent
        )

    def test_a_capability_nobody_mentioned_has_no_reason(self):
        """Silence is not an explanation, and does not pretend to be one."""
        assert Capabilities("3d").reason("domain") is None, "an undeclared absence"

    def test_a_reason_is_required(self):
        """An entry with no reason is the gap this field exists to rule out."""
        with pytest.raises(ValueError, match="needs a reason"):
            Capabilities("flat", absent={"domain": "   "})

    def test_claiming_and_disclaiming_one_name_is_refused(self):
        """ "We have it and we deliberately do not" is not an answer."""
        with pytest.raises(ValueError, match="as absent and as supported"):
            Capabilities(
                "flat", features={"colorbar"}, absent={"colorbar": "no colour key"}
            )

    def test_a_name_that_is_not_a_string_is_refused(self):
        """A number in a capability set would compare equal to nothing a caller can ask for."""
        with pytest.raises(ValueError, match="must be names"):
            Capabilities("flat", features={1})

    def test_absent_must_be_a_mapping_of_reasons(self):
        """A list of names would be an absence with no explanation, which is the point of the field."""
        with pytest.raises(ValueError, match="absent must be a mapping"):
            Capabilities("flat", absent=["domain"])

    def test_absent_must_be_keyed_by_name(self):
        """A reason filed under a number could never be looked up."""
        with pytest.raises(ValueError, match="absent must be keyed by name"):
            Capabilities("flat", absent={1: "no extent"})

    def test_the_declaration_cannot_be_edited_afterwards(self):
        """A frozen value type: a tier's answer is not something a caller can rewrite."""
        declared = Capabilities("flat", absent={"domain": "no extent"})
        with pytest.raises(TypeError):
            declared.absent["domain"] = "changed"


class TestAskingForSomething:
    """One question for a kind, a channel, a scheme or a feature."""

    @pytest.fixture
    def declared(self):
        """Return a small declaration covering each kind of capability.

        Returns:
            The declaration.
        """
        return Capabilities(
            "flat",
            kinds={"raster"},
            channels={"color"},
            schemes={"categorical"},
            features={"colorbar"},
            absent={"domain": "it has no extent to set"},
        )

    @pytest.mark.parametrize(
        "name, supported",
        [
            ("raster", True),
            ("color", True),
            ("categorical", True),
            ("colorbar", True),
            ("domain", False),
            ("graticule", False),
        ],
    )
    def test_support_is_one_question(self, declared, name, supported):
        """A caller asks the same way whatever sort of capability it is.

        Args:
            declared: The declaration under test.
            name: The capability asked about.
            supported: Whether it is declared.
        """
        assert declared.supports(name) is supported, name

    def test_a_supported_capability_passes_silently(self, declared):
        """`require` is a guard, not a getter.

        Args:
            declared: The declaration under test.
        """
        assert declared.require("raster", caller="quickmap") is None, "no refusal"

    def test_an_absent_capability_is_refused_with_its_reason(self, declared):
        """The caller is told what the tier does instead, not only that it refused.

        Args:
            declared: The declaration under test.
        """
        with pytest.raises(CapabilityError, match="it has no extent to set"):
            declared.require("domain", caller="quickmap")

    def test_an_undeclared_capability_is_refused_without_one(self, declared):
        """Nothing is invented for a capability the tier never mentioned.

        Args:
            declared: The declaration under test.
        """
        with pytest.raises(CapabilityError) as refusal:
            declared.require("graticule", caller="quickmap")
        assert str(refusal.value).endswith("does not support"), str(refusal.value)

    def test_the_refusal_names_the_caller(self, declared):
        """A figure with a dozen builders needs to say which one asked.

        Args:
            declared: The declaration under test.
        """
        with pytest.raises(CapabilityError, match="Map.graticule needs"):
            declared.require("graticule", caller="Map.graticule")

    def test_the_refusal_is_a_value_error(self, declared):
        """A caller catching `ValueError` around `quickmap` keeps catching it.

        Args:
            declared: The declaration under test.
        """
        assert issubclass(CapabilityError, ValueError), CapabilityError.__mro__


class TestTheSharedSchemes:
    """`SCHEMES` — the classification schemes, named once."""

    def test_the_fourteen_names(self):
        """A name added or dropped changes what every tier offers, so the set is written out here."""
        assert sorted(SCHEMES) == [
            "boxplot",
            "categorical",
            "equal_interval",
            "fisher_jenks",
            "headtail_breaks",
            "jenks_caspall",
            "jenks_caspall_forced",
            "maximum_breaks",
            "maxp",
            "natural_breaks",
            "percentiles",
            "pretty_breaks",
            "quantiles",
            "std_mean",
        ], sorted(SCHEMES)

    @pytest.mark.parametrize("backend", sorted(TIER_CAPABILITY_MODULES))
    def test_each_tier_declares_them(self, backend):
        """One `scheme=` means the same classes on every tier, which needs the same names on every tier.

        Args:
            backend: The tier whose declaration is compared.
        """
        declared = tier_capabilities(backend)["schemes"]
        assert declared == sorted(SCHEMES), f"{backend} offers {declared}"

    @pytest.mark.parametrize("scheme", sorted(SCHEMES - {"categorical"}))
    def test_the_shared_classifier_cuts_each_graduated_one(self, scheme):
        """A name only the declarations knew would be offered by every tier and refused by each builder.

        Args:
            scheme: A declared scheme that cuts a range of values.
        """
        band = np.arange(40.0) ** 2
        planned = BandClasses.planned(
            band, scheme=scheme, k=4, cmap=None, resolved_cmap="viridis"
        )
        assert len(planned.colors) > 1, planned.edges

    def test_a_greedy_fill_is_a_feature(self):
        """`polygons(scheme="greedy")` reads no column and cuts no classes, so it is not a scheme."""
        named = {name for name in ("greedy", "greedy_colors") if name in SCHEMES}
        assert named == set(), f"declared as schemes: {named}"

    def test_a_declaration_that_names_no_scheme_offers_none(self):
        """The shared set is passed by a tier, never assumed for one."""
        bare = Capabilities("flat").schemes
        assert bare == frozenset(), f"a bare declaration is empty; got {sorted(bare)}"


class TestUndecided:
    """`Capabilities.undecided` — the names a declaration leaves without an answer."""

    @pytest.fixture
    def declared(self):
        """Return a declaration with one capability of each kind and one absence.

        Returns:
            The declaration.
        """
        return Capabilities(
            "flat",
            kinds={"raster"},
            channels={"color"},
            schemes={"categorical"},
            features={"colorbar"},
            absent={"domain": "it has no extent to set"},
        )

    def test_a_supported_name_and_an_absent_one_are_decided(self, declared):
        """Both are answers: one draws, the other is refused with a reason.

        Args:
            declared: The declaration under test.
        """
        names = ["raster", "color", "categorical", "colorbar", "domain"]
        assert declared.undecided(names) == [], "every name has an answer"

    def test_the_rest_come_back_sorted_and_once(self, declared):
        """A name asked about twice is one gap.

        Args:
            declared: The declaration under test.
        """
        asked = iter(["legend", "colorbar", "animation", "legend"])
        assert declared.undecided(asked) == ["animation", "legend"], "sorted, each once"

    def test_it_is_what_require_refuses_without_a_reason(self, declared):
        """An undecided name is one whose refusal can say nothing more.

        Args:
            declared: The declaration under test.
        """
        name = declared.undecided(["legend"])[0]
        with pytest.raises(CapabilityError) as refusal:
            declared.require(name, caller="quickmap")
        assert str(refusal.value).endswith("does not support"), str(refusal.value)

    def test_one_string_is_refused_rather_than_read_by_letter(self, declared):
        """`undecided("legend")` would otherwise answer about one-letter capabilities.

        Args:
            declared: The declaration under test.
        """
        with pytest.raises(ValueError, match="must be a collection of names"):
            declared.undecided("legend")

    @pytest.mark.parametrize("value", ["", 3, None])
    def test_what_is_no_name_is_refused(self, declared, value):
        """It would otherwise be reported as a capability the declaration forgot.

        Args:
            declared: The declaration under test.
            value: Something no capability is called.
        """
        with pytest.raises(ValueError) as refusal:
            declared.undecided(["legend", value])
        assert str(refusal.value) == (
            f"Capabilities('flat') undecided names must be names; got {value!r}"
        ), str(refusal.value)


class TestTheSupportMatrix:
    """`to_dict` is what the docs' support matrix is built from (U-5)."""

    def test_every_field_is_written_sorted(self):
        """Two runs write the same table, so a docs diff shows a real change."""
        stored = Capabilities("flat", kinds={"raster", "points"}).to_dict()
        assert stored["kinds"] == ["points", "raster"], stored

    def test_the_table_row_survives_json(self):
        """The matrix is generated from JSON, so nothing in a row may be a set."""
        declared = Capabilities(
            "web",
            kinds={"raster"},
            channels={"color"},
            data_driven={"color"},
            schemes={"categorical"},
            features={"scale_bar"},
            absent={"domain": "the map pans"},
        )
        assert json.loads(json.dumps(declared.to_dict())) == declared.to_dict(), (
            declared.to_dict()
        )


class TestTheImportCost:
    """A declaration is read before a backend is chosen, so reading one must load no engine."""

    def test_the_value_type_loads_no_renderer(self):
        """A fresh interpreter imports the capabilities module and no engine with it.

        Test scenario:
            Contract C11: `quickmap` refuses an unsupported keyword before importing a backend, and it will do
            that by reading declarations. A declaration that dragged in pyvista would make the refusal cost the
            import it exists to avoid. Run in a subprocess, since this session has the engines loaded already.
        """
        code = (
            "import sys; import digitalearth.base.capabilities as c;"
            "print([e for e in ('pyvista', 'maplibre', 'holoviews', 'matplotlib.pyplot')"
            " if e in sys.modules], c.Capabilities('flat').backend)"
        )
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=True
        )
        assert result.stdout.strip() == "[] flat", result.stdout or result.stderr


class TestTheTwoDeclarationsDoNotContradict:
    """Review M19 — `Capabilities.absent` and `contract.PENDING` answer different questions."""

    @pytest.mark.parametrize("backend", ["static", "interactive", "3d", "web"])
    def test_nothing_is_both_declined_and_pending(self, backend):
        """ "We decided against it" and "nobody has written it yet" cannot both be true of one name.

        Args:
            backend: The tier whose two declarations are compared.

        Test scenario:
            The 3-D tier said both about `legend`: `absent` gave a design reason, `PENDING` gave a wave
            number. A reader had no way to tell which, and the whole point of `absent` carrying a reason is
            that the two are distinguishable.
        """
        from digitalearth.api import _DECLARATIONS
        from digitalearth.base.contract import pending_for

        declared = _DECLARATIONS[backend]
        both = sorted(set(declared.absent) & set(pending_for(backend)))
        assert both == [], (
            f"{backend} lists {both} as deliberately absent and as not yet built; pick one"
        )

    # `test_a_capability_may_outlive_a_core_method_that_is_pending` stood here. It pinned the one overlap
    # that was not a contradiction: the 3-D tier declared `colorbar` as a *feature*, on the strength of the
    # scalar bar PyVista draws for a scalar layer, while the Core *method* `colorbar()` was in
    # `contract.PENDING["3d"]` against order 24. Order 24 has built the method, so both rows came off that
    # list and the overlap is gone — the test asserted `"colorbar" in pending_for("3d")`, which is now false.
    # It is deleted rather than weakened: measured across all four tiers after the change, no
    # feature-and-pending pair of that shape is left anywhere (`matplotlib` is pending only `lines`, which is
    # a Core method and a layer kind and not a feature; `web` and `interactive` are pending nothing), so
    # there is nothing to re-point it at. The rule it guarded — that `test_nothing_is_both_declined_and_pending`
    # checks `absent` and not `features`, because a feature and a method of one name are different claims —
    # is stated in that test and in `three_d/capabilities.py` beside the reason `colorbar` was never
    # in `absent`.


class TestADeclarationIsAValue:
    """Review L2 — frozen, and hashable, so a declaration can be a set member or a dict key."""

    def test_two_declarations_of_the_same_thing_hash_alike(self):
        """Built twice from the same fields, it is the same value."""
        from digitalearth.base.capabilities import Capabilities

        made = Capabilities("flat", kinds={"raster"}, absent={"domain": "no extent"})
        again = Capabilities("flat", kinds={"raster"}, absent={"domain": "no extent"})
        assert hash(made) == hash(again), "a value type hashes by what it holds"

    def test_a_declaration_can_go_in_a_set(self):
        """Which is what `frozen=True` promised and `absent` being a mapping took away."""
        from digitalearth.base.capabilities import Capabilities

        held = {Capabilities("flat"), Capabilities("flat"), Capabilities("other")}
        assert len(held) == 2, sorted(item.backend for item in held)
