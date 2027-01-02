"""What a layer answers about itself, read off its description."""

import pytest

from digitalearth.base.registry import KIND_BANDS
from digitalearth.base.spec import (
    Encoding,
    Guide,
    LayerSpec,
    LayerTree,
    Scale,
    Symbology,
)

#: One scale of each sort, and no scale.
SCALES = (
    None,
    Scale.from_limits(0.0, 10.0),
    Scale.from_values([0.0, 2.0, 4.0, 10.0], scheme="equal_interval", k=3),
    Scale.categorical(["a", "b"], ["#ff0000", "#0000ff"]),
)


class TestColouredByAField:
    """Whether the data varies the colour of a layer."""

    @pytest.mark.parametrize("scale", SCALES)
    def test_a_colour_bound_to_a_field_counts(self, scale):
        """The scale makes no difference to the answer.

        Args:
            scale: The scale of the colour.
        """
        ramp = Symbology(
            encodings={"color": Encoding.by_field("color", "v", scale=scale)}
        )
        layer = LayerSpec("a", "polygons", symbology=ramp)
        assert layer.coloured_by_a_field is True, scale

    def test_one_flat_colour_does_not_count(self):
        """A constant names no column, with a guide on it or without."""
        flat = Symbology.of(color="#f00")
        assert LayerSpec("a", "points", symbology=flat).coloured_by_a_field is False
        keyed = flat.with_guide(Guide(title="Red"))
        assert LayerSpec("a", "points", symbology=keyed).coloured_by_a_field is False

    def test_a_layer_with_no_colour_does_not_count(self):
        """Nor does a field that drives another channel of it."""
        assert LayerSpec("a", "points").coloured_by_a_field is False
        sized = Symbology(encodings={"size": Encoding.by_field("size", "n")})
        assert LayerSpec("a", "points", symbology=sized).coloured_by_a_field is False

    def test_it_is_read_only(self):
        """It is read off the style, so it cannot be set beside it."""
        layer = LayerSpec("a", "points")
        with pytest.raises(AttributeError):
            layer.coloured_by_a_field = True


class TestDrawnBand:
    """Which band of the draw order a layer is in."""

    @pytest.mark.parametrize(
        ("kind", "expected"),
        [("basemap", "underlay"), ("raster", "data"), ("text", "overlay")],
    )
    def test_the_kind_answers_for_a_layer_with_no_band(self, kind, expected):
        """Ground cover lies under the data, and labels over it.

        Args:
            kind: The kind of layer.
            expected: The band that kind declares.
        """
        assert LayerSpec("a", kind).drawn_band == expected

    @pytest.mark.parametrize("band", KIND_BANDS)
    def test_the_band_of_the_layer_wins(self, band):
        """A caller's own object needs it: its kind names the engine and not what it draws.

        Args:
            band: The band the layer declares.
        """
        assert LayerSpec("a", "raster", band=band).drawn_band == band
        assert LayerSpec("a", "custom:pyvista", band=band).drawn_band == band

    def test_a_tree_places_a_layer_in_it(self):
        """The same answer decides where `LayerTree.add` puts the layer."""
        tree = LayerTree().add(LayerSpec("dem", "raster"))
        ground = LayerSpec("tiles", "raster", band="underlay")
        assert tree.add(ground).ids == ("tiles", "dem")

    def test_a_tree_reads_it_off_the_layers_it_holds(self):
        """A new layer goes on top of the layers of its band, counting one that is there by its own choice."""
        relief = LayerSpec("relief", "raster", band="underlay")
        tree = LayerTree().add(relief).add(LayerSpec("dem", "raster"))
        placed = tree.add(LayerSpec("tiles", "basemap"))
        assert placed.ids == ("relief", "tiles", "dem")

    def test_a_layer_is_moved_within_it(self):
        """The band of the layer bounds the move, and not the one its kind declares."""
        relief = LayerSpec("relief", "raster", band="underlay")
        tree = LayerTree().add(relief).add(LayerSpec("dem", "raster"))
        with pytest.raises(IndexError, match="underlay band"):
            tree.move("relief", 1)

    def test_a_replacement_in_another_band_is_placed_again(self):
        """The kind is the same and the band is not, so the layer leaves its position."""
        tree = LayerTree().add(LayerSpec("a", "raster")).add(LayerSpec("b", "raster"))
        raised = tree.replace(LayerSpec("a", "raster", band="overlay"))
        assert raised.ids == ("b", "a")
