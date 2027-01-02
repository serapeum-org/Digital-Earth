"""What a layer answers about itself, read off its description."""

import pytest

from digitalearth.base.spec import Encoding, Guide, LayerSpec, Scale, Symbology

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
