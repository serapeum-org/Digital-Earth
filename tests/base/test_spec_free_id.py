"""`LayerTree.free_id`: the id a new layer of a figure gets."""

import pytest

from digitalearth.base.spec import LayerSpec, LayerTree
from digitalearth.base.spec.layer import SUFFIX_LIMIT


def _tree(*ids):
    """Return a tree of point layers with these ids."""
    return LayerTree(tuple(LayerSpec(layer_id, "points") for layer_id in ids))


class TestAnUnnamedLayer:
    """A layer nobody named is numbered from its stem."""

    def test_the_count_starts_at_one(self):
        """The first layer of a kind is number one, and the count is per stem."""
        assert _tree().free_id("points") == "points-1"
        assert _tree("points-1", "points-2").free_id("text") == "text-1"

    def test_the_lowest_free_number_is_taken(self):
        """A number in the middle is free again once its layer is gone."""
        tree = _tree("points-1", "points-2", "points-3")
        assert tree.free_id("points") == "points-4"
        assert tree.remove("points-2").free_id("points") == "points-2"

    @pytest.mark.parametrize("blank", [None, "", "   "])
    def test_a_blank_name_is_no_name(self, blank):
        """Each of them means the caller named nothing.

        Args:
            blank: The name passed.
        """
        assert _tree("points-1").free_id("points", blank) == "points-2"

    def test_the_stem_is_used_as_given(self):
        """The namespace of an engine stays in the id, unless the caller cuts it off."""
        found = _tree("custom-1").free_id("custom:pyvista")
        assert found == "custom:pyvista-1"

    def test_a_reserved_number_is_stepped_over(self):
        """An id the caller holds back is taken, like one a layer has."""
        found = _tree("points-1").free_id("points", reserved={"points-2"})
        assert found == "points-3"

    def test_numbering_goes_on_past_the_suffix_limit(self):
        """The ids in hand are finite, so the search for a number ends without a limit."""
        reserved = {f"points-{number}" for number in range(1, SUFFIX_LIMIT + 2)}
        found = _tree().free_id("points", reserved=reserved)
        assert found == f"points-{SUFFIX_LIMIT + 2}"


class TestANamedLayer:
    """A layer keeps the name its caller gave it, when it can."""

    def test_a_free_name_is_the_id(self):
        """The stem has no part in it, and padding is removed."""
        assert _tree("points-1").free_id("points", " wells ") == "wells"

    def test_a_taken_name_is_suffixed(self):
        """The first suffix that is free, counted from two."""
        assert _tree("wells").free_id("points", "wells") == "wells-2"
        assert _tree("wells", "wells-2").free_id("points", "wells") == "wells-3"

    def test_the_label_of_another_layer_is_not_taken(self):
        """Two layers can be called the same as long as their ids differ."""
        tree = LayerTree((LayerSpec("points-1", "points", label="wells"),))
        assert tree.free_id("points", "wells") == "wells"

    def test_a_reserved_name_is_suffixed(self):
        """Ids from the tree and reserved ones count together."""
        found = _tree("wells").free_id("points", "wells", reserved={"wells-2"})
        assert found == "wells-3"

    def test_a_name_that_is_not_text_is_refused(self):
        """The message names the type."""
        tree = _tree()
        with pytest.raises(TypeError, match=r"a layer name must be a string; got int"):
            tree.free_id("points", 3)

    def test_a_name_with_no_free_suffix_is_refused(self):
        """The limit on suffixes holds here as it does in `free_layer_id`."""
        crowded = {"wells"} | {f"wells-{n}" for n in range(2, SUFFIX_LIMIT + 1)}
        tree = _tree()
        with pytest.raises(RuntimeError, match="no free id for layer name 'wells'"):
            tree.free_id("points", "wells", reserved=crowded)


class TestNothingIsChanged:
    """Asking for an id takes none."""

    def test_the_tree_and_the_reserved_ids_stay_as_they_were(self):
        """So the same question has the same answer until a layer is added."""
        tree, reserved = _tree("points-1"), {"points-2"}
        first = tree.free_id("points", reserved=reserved)
        assert tree.free_id("points", reserved=reserved) == first
        assert tree.ids == ("points-1",)
        assert reserved == {"points-2"}
