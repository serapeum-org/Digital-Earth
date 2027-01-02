"""What `InteractiveMap.field(limits=)` takes as colour limits, and what it refuses.

The colour limits are a pair, `(vmin, vmax)`, either end of which may be `None`. A value that was not a pair
went through the builder unchecked. Without a `scheme` it reached the engine as it was and the figure could not
be rendered, in words about one of the engine's own classes; under a `scheme` it was dropped without a word, or
failed inside numpy. It is now refused at the call, by the name of the keyword.

The first class pins what a pair does, which the refusal must leave alone: that includes a reversed pair, an
equal pair and an end that is not finite, whose handling is not decided here. The second is what is not a pair.
"""

import pytest

pytest.importorskip("geoviews")

import holoviews as hv  # noqa: E402
import numpy as np  # noqa: E402
from bokeh.models import ColorMapper  # noqa: E402

from digitalearth.base.sources import get_source  # noqa: E402
from digitalearth.interactive import InteractiveMap  # noqa: E402

#: The words every refusal of a malformed `limits=` carries.
REFUSAL = "field limits must be a"


def _band():
    """Return a band of the values 0 to 9, on a small lon/lat grid.

    Returns:
        A source in EPSG:4326.
    """
    return get_source(
        np.arange(10.0).reshape(2, 5),
        x=np.linspace(10.0, 10.4, 5),
        y=np.array([50.0, 49.9]),
        crs=4326,
    )


@pytest.fixture
def m():
    """Yield an empty map in EPSG:4326, closed on the way out.

    Yields:
        An `InteractiveMap`.
    """
    built = InteractiveMap(crs=4326)
    yield built
    built.close()


def _recorded(m: InteractiveMap):
    """Return what the map's last layer records of its colour limits.

    Args:
        m: A map whose last layer is a field.

    Returns:
        `(key, clim)`: the limits of the scale the colour key is drawn from, or `None` for a layer that
        publishes none, and the limits the layer describes for the engine, or `None`.
    """
    layer = m.get_layer(m.layer_ids[-1])
    scale = layer.symbology.encoding("color").scale
    return (
        None if scale is None else scale.as_limits(),
        layer.symbology.props.get("clim"),
    )


def _painted(m: InteractiveMap):
    """Return the values the browser is told the colours run between.

    Args:
        m: A map whose last layer is a field.

    Returns:
        The low and the high value of the rendered colour mapper.
    """
    (mapper,) = hv.render(m.render()).select({"type": ColorMapper})
    return mapper.low, mapper.high


class TestAPairOfLimits:
    """Two ends, each a number or `None`, are taken as they were before."""

    @pytest.mark.parametrize("spelling", [(2, 8), [2, 8]])
    def test_a_pair_is_recorded_and_painted(self, m, spelling):
        """A tuple and a list are one ask: the key, the description and the picture all say 2 to 8.

        Args:
            m: The map under test.
            spelling: The limits as a tuple or as a list.
        """
        m.field(_band(), limits=spelling)
        assert _recorded(m) == ((2.0, 8.0), (2, 8))
        assert _painted(m) == (2, 8)

    def test_no_limits_publishes_no_scale(self, m):
        """The engine measures the range, and the layer does not claim one.

        Args:
            m: The map under test.
        """
        m.field(_band())
        assert _recorded(m) == (None, None)
        assert _painted(m) == (0.0, 9.0)

    @pytest.mark.parametrize(
        ("limits", "painted"), [((None, 5), (0.0, 5)), ((3, None), (3, 9.0))]
    )
    def test_an_open_end_is_left_to_the_data(self, m, limits, painted):
        """One end given fixes that end; the other is measured, and no scale is published.

        Args:
            m: The map under test.
            limits: The limits, with one end `None`.
            painted: What the colours run between.
        """
        m.field(_band(), limits=limits)
        assert _recorded(m) == (None, limits)
        assert _painted(m) == painted

    def test_an_open_end_pins_one_side_of_the_classes(self, m):
        """Under a graduated scheme an open end is the data's, so the classes run from 0 to the given 6.

        Args:
            m: The map under test.
        """
        m.field(_band(), scheme="equal_interval", k=3, limits=(None, 6))
        layer = m.get_layer(m.layer_ids[-1])
        assert list(layer.symbology.encoding("color").scale.breaks) == [0, 2, 4, 6]

    def test_a_reversed_pair_is_still_recorded_as_it_was_given(self, m):
        """Not decided here: the description keeps `(8, 2)` and the key widens it to `(8, 9)`, as before.

        Args:
            m: The map under test.
        """
        m.field(_band(), limits=(8, 2))
        assert _recorded(m) == ((8.0, 9.0), (8, 2))

    def test_a_reversed_pair_is_still_refused_under_a_scheme(self, m):
        """The scale the classes are cut in refuses it, in its own words, as before.

        Args:
            m: The map under test.
        """
        band = _band()
        with pytest.raises(ValueError, match="Scale needs vmin <= vmax"):
            m.field(band, scheme="equal_interval", k=3, limits=(8, 2))

    def test_an_end_that_is_not_finite_still_publishes_no_scale(self, m):
        """A `NaN` end is an end the engine measures, and the layer is still added.

        Args:
            m: The map under test.
        """
        m.field(_band(), limits=(float("nan"), 5))
        assert _recorded(m) == (None, None)
        assert _painted(m) == (0.0, 5)

    def test_numbers_of_any_kind_are_ends(self, m):
        """A numpy number and a flag are numbers, as they were.

        Args:
            m: The map under test.
        """
        m.field(_band(), limits=(np.float64(2.0), True))
        assert _recorded(m)[0] == (2.0, 3.0)


class TestWhatIsNotAPair:
    """A value that is not two ends is refused when it is given."""

    @pytest.mark.parametrize(
        "limits",
        [
            "ab",
            b"ab",
            10.0,
            (1,),
            (0, 1, 2),
            ("a", "b"),
            ("1", "900"),
            np.array([0.0, 8.0]),
            {0, 8},
            range(0, 2),
            (object(), 8),
        ],
    )
    @pytest.mark.parametrize("scheme", [None, "equal_interval"])
    def test_it_is_refused_at_the_call(self, m, limits, scheme):
        """The refusal names the keyword, says what it takes, and leaves the map empty.

        Args:
            m: The map under test.
            limits: A value that is not a pair of numbers.
            scheme: No scheme, or a graduated one.

        Test scenario:
            Before the fix `field(band, limits="ab")` was accepted and the figure then failed to render with
            `Tuple parameter 'ColorbarPlot.clim' only takes a tuple value, not <class 'str'>`; under a scheme
            it was ignored, and `limits=("a", "b")` raised numpy's `ufunc 'clip' did not contain a loop`.
        """
        band = _band()
        with pytest.raises(ValueError, match=REFUSAL) as refusal:
            m.field(band, limits=limits, scheme=scheme)
        assert "limits" in str(refusal.value)
        assert m.layer_ids == []

    def test_an_end_that_spells_no_number_is_refused_in_the_same_words(self, m):
        """An end whose conversion fails is refused by the keyword's name, not in the converter's words.

        Args:
            m: The map under test.

        Test scenario:
            `float()` turns down a value in two ways: with a `TypeError` for an object that is no number
            at all, which the cases above cover, and with a `ValueError` for one it reads as text that
            spells no number. A `bytearray` is of the second kind without being `str` or `bytes`, so it
            reaches the conversion, and its refusal must still be the one that names `limits`.
        """
        band, ends = _band(), (bytearray(b"ab"), 8)
        with pytest.raises(ValueError, match=REFUSAL) as refusal:
            m.field(band, limits=ends)
        assert "bytearray(b'ab')" in str(refusal.value), refusal.value
        assert m.layer_ids == []

    def test_an_iterator_is_refused_without_being_read(self, m):
        """It is not a tuple or a list, so it is refused as it stands.

        Args:
            m: The map under test.
        """
        band, ends = _band(), iter((0, 8))
        with pytest.raises(ValueError, match=REFUSAL):
            m.field(band, limits=ends)
        assert next(ends) == 0
