"""The two values a raster's colours span, as `field()`, `zarr()` and `cog()` read them.

Each of the three takes a low and a high value. `field(limits=)` checks that it was given two numbers and says
so in its own words. `zarr(limits=)` unpacked what it was given into `Scale.from_limits`, so one value or three
raised Python's message about that function's arguments, a number raised `'float' object is not iterable`, and
`b"ab"` was read as the numbers 97 and 98. `cog(rescale=)` read `b"ab"` the same way.

`zarr()` and `cog()` now refuse what is not two values, and text, in their own words. The first class pins what
each path does with a pair of numbers, which must not move: that includes a reversed pair, which `field()` and
`cog()` refuse and `zarr()` widens to `(low, low + 1)`.
"""

import pytest

pytest.importorskip("maplibre")

import numpy as np  # noqa: E402
from pyramids.dataset import Dataset  # noqa: E402

from digitalearth.web import WebMap  # noqa: E402
from digitalearth.web.builders.cog import value_range  # noqa: E402

#: A store of twelve months of sea-surface temperature, drawn by `zarr()`.
STORE = "examples/data/sea_surface_temperature.zarr"


@pytest.fixture(scope="module")
def band() -> Dataset:
    """Return a one-band raster for `field()`.

    Returns:
        The flow-accumulation raster, whose values run from 0 to 88.
    """
    return Dataset.read_file("examples/data/acc4000.tif")


def _span(web_map: WebMap) -> list[float]:
    """Return the values the colour key of the map's last layer runs between.

    Args:
        web_map: The map to read.

    Returns:
        The low and the high value of the layer's colour scale.
    """
    scale = web_map.get_layer(web_map.layer_ids[-1]).symbology.encoding("color").scale
    return list(scale.as_limits())


class TestAPairOfNumbers:
    """What each path makes of two numbers is what it made of them before."""

    @pytest.mark.parametrize(
        "asked, span",
        [
            ((0, 30), [0.0, 30.0]),
            ([0, 30], [0.0, 30.0]),
            (("1", "900"), [1.0, 900.0]),
            ((1, 1), [1.0, 2.0]),
        ],
    )
    def test_field_draws_over_the_pair(self, band, asked, span):
        """`field()` takes a sequence of two numbers, and widens a pair with no width."""
        assert _span(WebMap().field(band, limits=asked)) == span

    @pytest.mark.parametrize(
        "asked, span",
        [
            ((0, 30), [0.0, 30.0]),
            (("1", "900"), [1.0, 900.0]),
            ((1, 1), [1.0, 2.0]),
            (np.array([0.0, 30.0]), [0.0, 30.0]),
            (iter((0, 30)), [0.0, 30.0]),
        ],
    )
    def test_zarr_draws_over_the_pair(self, asked, span):
        """`zarr()` takes any two values that read as numbers."""
        assert _span(WebMap().zarr(STORE, "sst", band=1, limits=asked)) == span

    @pytest.mark.parametrize(
        "asked, span",
        [
            ((0, 1000), (0.0, 1000.0)),
            (("1", "900"), (1.0, 900.0)),
            (np.array([0.0, 1000.0]), (0.0, 1000.0)),
            (iter((0, 1000)), (0.0, 1000.0)),
        ],
    )
    def test_cog_reads_the_pair(self, asked, span):
        """`cog()` takes any two finite values, the lower first."""
        assert value_range(asked, "WebMap.cog()") == span

    def test_a_reversed_pair_has_the_outcome_each_path_had(self, band):
        """`field()` and `cog()` refuse a reversed pair, and `zarr()` widens it.

        Test scenario:
            The three paths do not agree, and this records what each does. `zarr()` draws `(500, 1)` against
            `(500, 501)`, and its key shows the same span.
        """
        web_map = WebMap()
        with pytest.raises(ValueError, match="Scale needs vmin <= vmax"):
            web_map.field(band, limits=(500, 1))
        with pytest.raises(ValueError, match="the lower first"):
            value_range((500, 1), "WebMap.cog()")
        widened = WebMap().zarr(STORE, "sst", band=1, limits=(500, 1))
        assert _span(widened) == [500.0, 501.0]
        assert widened.last_legend["values"][0] == 500.0
        assert widened.last_legend["values"][-1] == 501.0

    @pytest.mark.parametrize("asked", [(float("nan"), 1), (1, float("inf")), (None, 5)])
    def test_zarr_names_a_value_that_is_not_a_finite_number(self, asked):
        """An end that is not a finite number is refused as it was."""
        web_map = WebMap()
        with pytest.raises(
            ValueError, match=r"WebMap.zarr\(\) needs limits= as a finite"
        ):
            web_map.zarr(STORE, "sst", band=1, limits=asked)


class TestWhatIsNotAPair:
    """Something that is not two values is refused by the builder, in its own words."""

    @pytest.mark.parametrize("asked", [(1,), (0, 1, 2), 10.0, "ab", b"ab", ()])
    def test_zarr_refuses_it_by_name(self, asked):
        """The refusal names `zarr()`, its argument and what was passed.

        Test scenario:
            Before the fix `(1,)` raised `TypeError: Scale.from_limits() missing 1 required positional
            argument: 'vmax'`, `10.0` raised `TypeError: 'float' object is not iterable`, and `b"ab"` drew
            the band against `(97, 98)`.
        """
        web_map = WebMap()
        with pytest.raises(
            ValueError, match=r"WebMap.zarr\(\) needs limits="
        ) as refusal:
            web_map.zarr(STORE, "sst", band=1, limits=asked)
        assert f"got {asked!r}" in str(refusal.value)
        assert web_map.layer_ids == []

    @pytest.mark.parametrize("asked", ["ab", b"ab", "12"])
    def test_cog_refuses_text(self, asked):
        """Text is not two numbers, though its characters can be read as some.

        Test scenario:
            Before the fix `b"ab"` came back as `(97.0, 98.0)` and `"12"` as `(1.0, 2.0)`.
        """
        with pytest.raises(ValueError, match="needs rescale as two finite numbers"):
            value_range(asked, "WebMap.cog()")

    @pytest.mark.parametrize("asked", ["ab", b"ab", (1,), (0, 1, 2), 10.0])
    def test_field_refuses_it_as_it_did(self, band, asked):
        """`field()` already said so, and says it the same way."""
        web_map = WebMap()
        with pytest.raises(ValueError, match=r"limits must be a \(vmin, vmax\) pair"):
            web_map.field(band, limits=asked)
