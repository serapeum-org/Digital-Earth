"""`FigureSpec.open_source`: the data a layer of a figure draws."""

import pytest

from digitalearth.base.registry import forget_object
from digitalearth.base.spec import (
    DataRef,
    FigureSpec,
    LayerSpec,
    LayerTree,
    PanelSpec,
)

#: The object the layers of the test figure read.
DATA = {"what": "a table"}


@pytest.fixture
def figure():
    """A figure with a layer that reads a source, one that lies on it, and one that reads none."""
    ref = DataRef.to_object(DATA, name="test-spec-open-source")
    layers = (
        LayerSpec("wells", "points", source_id="table"),
        LayerSpec("lifted", "points", z_source="table"),
        LayerSpec("grid", "graticule"),
    )
    yield FigureSpec(
        panels=(PanelSpec("p"),), layers=LayerTree(layers), sources={"table": ref}
    )
    forget_object(ref.uri)


class TestOpenSource:
    """What a renderer hands the drawer of a layer."""

    def test_the_source_the_layer_names_is_opened(self, figure):
        """The object itself, which is what the reference points at."""
        assert figure.open_source("wells") is DATA

    @pytest.mark.parametrize("layer_id", ["lifted", "grid"])
    def test_a_layer_that_draws_from_no_source_has_none(self, figure, layer_id):
        """An elevation is not what a layer draws, so it does not count.

        Args:
            figure: The test figure.
            layer_id: A layer with no `source_id`.
        """
        assert figure.open_source(layer_id) is None

    def test_an_id_no_layer_has_is_refused(self, figure):
        """The layers that exist are named."""
        with pytest.raises(KeyError, match="no layer 'roads' in this tree"):
            figure.open_source("roads")

    def test_a_source_that_cannot_be_opened_raises_what_opening_it_raises(self):
        """A reference to an object nobody registered."""
        gone = FigureSpec(
            panels=(PanelSpec("p"),),
            layers=LayerTree((LayerSpec("a", "points", source_id="a"),)),
            sources={"a": DataRef("object:test-spec-never-registered")},
        )
        with pytest.raises(KeyError, match="test-spec-never-registered"):
            gone.open_source("a")
