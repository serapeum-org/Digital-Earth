"""What a renderer does about a `FigureDiff`: which restyles reach it, and the steps it takes."""

from dataclasses import replace

import pytest

from digitalearth.base.spec import (
    Encoding,
    FigureDiff,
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

#: The colour of another column, and nothing else of `RAMP`.
BY_AREA = {"color": Encoding.by_field("color", "area")}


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
            replace(RAMP, symbology=Symbology(encodings=BY_AREA, props={"k": 5})),
            replace(RAMP, filter="pop > 100"),
            replace(RAMP, group="towns"),
        ],
        ids=["property", "encoding and property", "encoding", "filter", "group"],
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

    def test_every_restyled_layer_is_sorted_in_draw_order(self):
        """Each layer is judged by itself, and each sort keeps the order the layers are drawn in."""
        old = [replace(RAMP, id=name) for name in "abcde"]
        named = [replace(layer, label="Towns") for layer in old]
        new = [named[0], _keyed(old[1]), named[2], _keyed(old[3]), old[4]]
        before, after = (
            FigureSpec(panels=(PanelSpec("p"),), layers=LayerTree(tuple(layers)))
            for layers in (old, new)
        )
        diff = before.diff(after)
        assert diff.restyled == ("a", "b", "c", "d")
        assert diff.relabelled == ("a", "c")
        assert diff.reguided == ("b", "d")

    def test_figures_that_do_not_differ_have_neither(self):
        """So a diff of two equal figures stays falsy."""
        assert not _diff(_keyed(RAMP), _keyed(RAMP))


class TestTheSteps:
    """What to take off and draw, and in which order."""

    #: One layer of every sort. In the new figure they are drawn in the order of `ORDER`.
    DIFF = FigureDiff(
        added=("new",),
        removed=("gone",),
        rebuilt=("data",),
        restyled=("style", "label", "key"),
        shown=("on",),
        hidden=("off",),
        relabelled=("label",),
        reguided=("key",),
    )
    ORDER = ("new", "key", "label", "style", "on", "off", "data")

    def test_the_sorts_of_change_follow_each_other(self):
        """Taken off, drawn again, added, shown, hidden. A label is nothing to draw."""
        assert self.DIFF.steps() == (
            ("remove", "gone"),
            ("remove", "data"),
            ("draw", "data"),
            ("remove", "style"),
            ("draw", "style"),
            ("remove", "key"),
            ("draw", "key"),
            ("draw", "new"),
            ("show", "on"),
            ("hide", "off"),
        )

    def test_a_renderer_that_draws_its_keys_apart_leaves_the_layer(self):
        """Only the key differs, and it is not part of what was drawn for the layer."""
        steps = self.DIFF.steps(guides_rebuild=False)
        assert [step for step in steps if step[1] == "key"] == []
        assert ("draw", "style") in steps

    def test_the_layers_can_be_drawn_in_the_order_of_the_figure(self):
        """Whatever sort of change brought each of them."""
        steps = self.DIFF.steps(order=self.ORDER)
        drawn = [layer_id for verb, layer_id in steps if verb == "draw"]
        assert drawn == ["new", "key", "style", "data"]
        assert steps[0] == ("remove", "gone")
        assert steps[-2:] == (("show", "on"), ("hide", "off"))

    @pytest.mark.parametrize("order", [None, ORDER])
    def test_an_added_layer_can_be_removed_first(self, order):
        """Then there is a `remove` right before every `draw`.

        Args:
            order: The draw order, or none.
        """
        steps = self.DIFF.steps(order=order, clear_added=True)
        before = [steps[i - 1] for i, step in enumerate(steps) if step[0] == "draw"]
        drawn = [layer_id for verb, layer_id in steps if verb == "draw"]
        assert before == [("remove", layer_id) for layer_id in drawn]
        assert "new" in drawn

    def test_an_order_that_misses_a_layer_to_draw_is_refused(self):
        """Left out, the layer would be missing from the map."""
        with pytest.raises(ValueError, match=r"order does not hold \['data', 'new'\]"):
            self.DIFF.steps(order=("style", "key", "label"))

    def test_an_order_may_miss_a_layer_that_takes_no_step(self):
        """A layer with only another label is not drawn, so the order need not say where."""
        steps = self.DIFF.steps(order=("new", "key", "style", "data"))
        drawn = [layer_id for verb, layer_id in steps if verb == "draw"]
        assert drawn == ["new", "key", "style", "data"]

    def test_no_change_needs_no_steps(self):
        """And the steps can be read more than once."""
        assert FigureDiff().steps() == ()
        assert isinstance(self.DIFF.steps(), tuple)
