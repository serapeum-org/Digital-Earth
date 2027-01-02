"""`Symbology.guide_kind`: which kind of colour key a style asks for."""

import pytest

from digitalearth.base.spec import Encoding, Scale, Symbology
from digitalearth.base.spec.style import GUIDE_KIND_KEY, GUIDE_KINDS

CONTINUOUS = Scale.from_limits(0.0, 10.0)
CLASSIFIED = Scale.from_values([0.0, 2.0, 4.0, 10.0], scheme="equal_interval", k=3)
CATEGORICAL = Scale.categorical(["a", "b"], ["#ff0000", "#0000ff"])


def _coloured(scale=None, **props):
    """Return a symbology whose colour follows a column, on `scale`, with `props` beside it."""
    return Symbology(
        encodings={"color": Encoding.by_field("color", "v", scale=scale)}, props=props
    )


class TestGuideKind:
    """Which kind of colour key a style asks for."""

    def test_the_two_kinds_and_the_key_have_the_recorded_spelling(self):
        """The spelling is stored in figures, so a change of it would stop old figures reading."""
        assert GUIDE_KIND_KEY == "guide_kind", GUIDE_KIND_KEY
        assert GUIDE_KINDS == ("colorbar", "legend"), GUIDE_KINDS

    @pytest.mark.parametrize("kind", GUIDE_KINDS)
    @pytest.mark.parametrize("scale", [None, CONTINUOUS, CLASSIFIED, CATEGORICAL])
    def test_a_recorded_kind_wins_over_the_scale(self, kind, scale):
        """What the call that asked for the key recorded is the answer, whatever the scale is.

        Args:
            kind: The recorded kind.
            scale: The scale of the colour.
        """
        symbology = _coloured(scale, **{GUIDE_KIND_KEY: kind})
        assert symbology.guide_kind() == kind, symbology

    @pytest.mark.parametrize(
        ("scale", "expected"),
        [
            (None, "colorbar"),
            (CONTINUOUS, "colorbar"),
            (CLASSIFIED, "colorbar"),
            (CATEGORICAL, "legend"),
        ],
    )
    def test_without_a_recorded_kind_the_scale_answers(self, scale, expected):
        """Categories are listed; every other scale is a bar.

        Args:
            scale: The scale of the colour.
            expected: The kind it asks for.
        """
        assert _coloured(scale).guide_kind() == expected, scale

    @pytest.mark.parametrize(
        "recorded", ["bogus", "", "LEGEND", "legend ", None, 1, ["legend"], {"a": 1}]
    )
    def test_a_recorded_value_that_is_no_kind_is_passed_over(self, recorded):
        """Only the two kinds count, so the scale answers for anything else.

        Args:
            recorded: What the properties hold under the key.
        """
        props = {GUIDE_KIND_KEY: recorded}
        assert _coloured(CONTINUOUS, **props).guide_kind() == "colorbar", recorded
        assert _coloured(CATEGORICAL, **props).guide_kind() == "legend", recorded

    def test_a_style_with_no_colour_asks_for_a_bar(self):
        """The question has an answer for every style, so no caller has to guard it."""
        assert Symbology().guide_kind() == "colorbar"
        assert Symbology.of(color="#f00").guide_kind() == "colorbar"
