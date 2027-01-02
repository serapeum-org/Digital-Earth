"""What a renderer does about a `FigureDiff`."""

from dataclasses import replace

import pytest

from digitalearth.base.spec import (
    Encoding,
    FigureSpec,
    Guide,
    LayerSpec,
    LayerTree,
    PanelSpec,
    Symbology,
)

#: A layer whose colour follows a column, which is what a colour key explains.
RAMP = LayerSpec(
    "a",
    "points",
    symbology=Symbology(
        encodings={"color": Encoding.by_field("color", "pop")}, props={"k": 5}
    ),
)


def _diff(before, after):
    """Return what turns a figure of the layer `before` into one of the layer `after`."""
    first, second = (
        FigureSpec(
            panels=(PanelSpec("p", layers=(layer.id,)),), layers=LayerTree((layer,))
        )
        for layer in (before, after)
    )
    return first.diff(second)


def _keyed(layer, **guide):
    """Return `layer` with a colour key."""
    return replace(layer, symbology=layer.symbology.with_guide(Guide(**guide)))


class TestWhichRestylesReachAnEngine:
    """The two sorts of restyle a renderer may leave alone."""

    def test_another_label_alone_is_relabelled(self):
        """Nothing drawn on the map says what a layer is called."""
        diff = _diff(RAMP, replace(RAMP, label="Towns"))
        assert diff.restyled == ("a",)
        assert diff.relabelled == ("a",)
        assert diff.reguided == ()

    def test_another_colour_key_alone_is_reguided(self):
        """A key added, and a key that says something else."""
        added = _diff(RAMP, _keyed(RAMP))
        assert (added.restyled, added.relabelled, added.reguided) == (
            ("a",),
            (),
            ("a",),
        )
        renamed = _diff(_keyed(RAMP), _keyed(RAMP, title="People"))
        assert renamed.reguided == ("a",)

    def test_a_key_and_a_label_together_are_reguided(self):
        """The label does not reach an engine, so it does not make the change a larger one."""
        diff = _diff(RAMP, _keyed(replace(RAMP, label="Towns")))
        assert diff.relabelled == ()
        assert diff.reguided == ("a",)

    @pytest.mark.parametrize(
        "changed",
        [
            replace(RAMP, symbology=RAMP.symbology.with_props(k=7)),
            replace(RAMP, symbology=Symbology.of(color="#f00")),
            replace(RAMP, filter="pop > 100"),
            replace(RAMP, group="towns"),
        ],
        ids=["property", "encoding", "filter", "group"],
    )
    def test_any_other_restyle_is_neither(self, changed):
        """It is a restyle of what is drawn, with a key and a label changed beside it or not.

        Args:
            changed: The layer with one thing changed.
        """
        for after in (changed, replace(changed, label="Towns")):
            diff = _diff(RAMP, after)
            assert diff.restyled == ("a",), after
            assert (diff.relabelled, diff.reguided) == ((), ()), after

    def test_a_layer_drawn_from_other_data_is_neither(self):
        """It is rebuilt, whatever else changed."""
        diff = _diff(RAMP, _keyed(replace(RAMP, kind="lines", label="Towns")))
        assert diff.rebuilt == ("a",)
        assert (diff.relabelled, diff.reguided) == ((), ())

    def test_figures_that_do_not_differ_have_neither(self):
        """So a diff of two equal figures stays falsy."""
        assert not _diff(_keyed(RAMP), _keyed(RAMP))
