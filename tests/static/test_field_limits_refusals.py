"""What `Map.field(limits=)` takes, and what it refuses at the call.

`limits` is the colour domain as a `(vmin, vmax)` pair, either end of which may be `None` to autoscale that
end. The builder unpacked whatever it was given straight into `vmin` and `vmax`, so a two-character string
unpacked as happily as a pair and failed later, inside numpy, in words about a ufunc; and a value of the
wrong length raised Python's own "too many values to unpack", which names neither the call nor the argument.

The first class pins every spelling of a pair that draws today. The second is what is now refused by name.
"""

import matplotlib
import pytest

matplotlib.use("Agg")

import numpy as np

from digitalearth.static import Map

#: The words every refusal of a malformed `limits=` starts with.
REFUSAL = r"Map\.field limits must be a \(vmin, vmax\) pair"


class TestAPairIsStillDrawn:
    """Every spelling of two ends that drew before still draws, with the same ends."""

    @pytest.mark.parametrize(
        ("limits", "expected"),
        [
            ((0, 1000), (0.0, 1000.0)),
            ([0, 1000], (0.0, 1000.0)),
            (np.array([0.0, 1000.0]), (0.0, 1000.0)),
            ((None, 500), (0.0, 500.0)),
            ((5, None), (5.0, 88.0)),
            ((None, None), (0.0, 88.0)),
        ],
        ids=["tuple", "list", "array", "open-low", "open-high", "open-both"],
    )
    def test_the_two_ends_reach_the_colour_scale(self, dataset, limits, expected):
        """The artist is normalised between the two ends given, and autoscaled at an end left `None`.

        Args:
            dataset: The raster drawn, whose band runs from 0 to 88.
            limits: The pair as the caller spells it.
            expected: The `(vmin, vmax)` the artist's norm must hold.

        Test scenario:
            A one-sided pair is the case a stricter check would take away: `(None, 500)` fixes the top
            of the ramp and leaves the bottom to the data.
        """
        with Map(crs=dataset.epsg) as m:
            norm = m.field(dataset, limits=limits).artist().norm
            drawn = (float(norm.vmin), float(norm.vmax))
        assert drawn == pytest.approx(expected)

    def test_a_pair_handed_over_as_an_iterator_is_read_once(self, dataset):
        """An iterator of two values is a pair, and checking it does not use it up.

        Args:
            dataset: The raster drawn.

        Test scenario:
            The check has to count the values, and an iterator can be counted only by consuming it. The
            ends drawn are the two it yielded.
        """
        with Map(crs=dataset.epsg) as m:
            norm = m.field(dataset, limits=iter((0, 1000))).artist().norm
            assert (float(norm.vmin), float(norm.vmax)) == pytest.approx((0.0, 1000.0))

    def test_the_ends_are_described_as_they_were_given(self, dataset):
        """The figure records the caller's own numbers, integers as integers.

        Args:
            dataset: The raster drawn.

        Test scenario:
            A check that converted the ends to `float` on the way through would write `0.0` where the
            caller wrote `0`, and every stored figure would change by it.
        """
        with Map(crs=dataset.epsg) as m:
            m.field(dataset, name="f", limits=(0, 1000))
            described = dict(m.get_layer("f").symbology.props["opts"])
            assert described == {"vmin": 0, "vmax": 1000}
            assert [type(value) for value in described.values()] == [int, int]

    def test_a_reversed_pair_is_not_refused_here(self, dataset):
        """`limits=(500, 1)` is two numbers, so this check lets it through as before.

        Args:
            dataset: The raster drawn.

        Test scenario:
            What a reversed pair should mean is a separate question with more than one defensible
            answer. This pins only that naming the malformed inputs did not decide it by the way.
        """
        with Map(crs=dataset.epsg) as m:
            m.field(dataset, limits=(500, 1))
            assert m.layer_ids == ["raster-1"]


class TestWhatIsNotAPairIsRefusedAtTheCall:
    """Text, the wrong number of values and a text end are refused by a `ValueError` naming `limits`."""

    @pytest.mark.parametrize(
        "limits",
        ["ab", b"ab", (0, 1, 2), (1,), (), 10.0, ("a", "b"), ("1", "900")],
        ids=[
            "text",
            "bytes",
            "three-values",
            "one-value",
            "no-values",
            "a-number",
            "text-ends",
            "numbers-as-text",
        ],
    )
    def test_it_is_refused_by_name(self, dataset, limits):
        """The refusal is a `ValueError`, says `limits`, and says what a pair is.

        Args:
            dataset: The raster the call is given.
            limits: The value that is not a pair of numbers.

        Test scenario:
            `"ab"` was unpacked into `vmin="a"`, `vmax="b"` and failed inside numpy with `ufunc
            'isfinite' not supported for the input types`; `(0, 1, 2)` raised `too many values to unpack
            (expected 2)`; `b"ab"` was drawn, against 97 and 98.
        """
        with Map(crs=dataset.epsg) as m:
            with pytest.raises(ValueError, match=REFUSAL):
                m.field(dataset, limits=limits)

    def test_the_refusal_quotes_what_was_given(self, dataset):
        """The message carries the offending value, so the caller can find it in their call.

        Args:
            dataset: The raster the call is given.
        """
        with Map(crs=dataset.epsg) as m:
            with pytest.raises(ValueError, match=r"got 3 values: \(0, 1, 2\)"):
                m.field(dataset, limits=(0, 1, 2))
            with pytest.raises(ValueError, match=r"got 'ab'"):
                m.field(dataset, limits="ab")

    @pytest.mark.parametrize(
        ("limits", "quoted"),
        [
            ((1,), r"got 1 value: \(1,\)$"),
            ((), r"got 0 values: \(\)$"),
            (10.0, r"got 10\.0$"),
            (b"ab", r"got b'ab'$"),
            ((0, "b"), r"got \(0, 'b'\)$"),
            ((b"a", 1), r"got \(b'a', 1\)$"),
        ],
        ids=[
            "one-value",
            "no-values",
            "a-number",
            "bytes",
            "a-text-top",
            "a-bytes-bottom",
        ],
    )
    def test_each_refusal_ends_with_what_was_wrong(self, dataset, limits, quoted):
        """Every way of not being a pair is told apart by how the message ends.

        Args:
            dataset: The raster the call is given.
            limits: The value that is not a pair of numbers.
            quoted: How the refusal must end.

        Test scenario:
            A wrong count is reported as a count, one value in the singular, with the values read. A
            value that cannot be read as a sequence, and text, are quoted as given. A pair holding one
            end that is text is quoted whole, whichever end it is, so a pair is not let through on the
            strength of its other end.
        """
        with Map(crs=dataset.epsg) as m:
            with pytest.raises(ValueError, match=quoted):
                m.field(dataset, limits=limits)

    def test_nothing_is_drawn_or_reserved(self, dataset):
        """The refusal comes before the layer exists, so it leaves no layer and no id behind.

        Args:
            dataset: The raster the call is given.

        Test scenario:
            Refused later, inside the draw, the layer had already been described and had to be unwound.
            Refused at the call there is nothing to unwind: the next unnamed raster is still `raster-1`.
        """
        with Map(crs=dataset.epsg) as m:
            with pytest.raises(ValueError, match=REFUSAL):
                m.field(dataset, limits="ab")
            assert m.layer_ids == []
            m.field(dataset)
            assert m.layer_ids == ["raster-1"]

    def test_a_classified_field_refuses_it_the_same_way(self, dataset):
        """The refusal does not depend on which path the limits would have travelled.

        Args:
            dataset: The raster the call is given.

        Test scenario:
            Under `scheme=` the limits are the classification window, and text there failed in a
            different place with a different numpy error: `ufunc 'clip' did not contain a loop`.
        """
        with Map(crs=dataset.epsg) as m:
            with pytest.raises(ValueError, match=REFUSAL):
                m.field(dataset, scheme="equal_interval", k=3, limits="ab")
