"""The `aggregate=` of `hexbin()` and `gridbin()` is checked when the layer is built.

The two builders wrote `aggregate.upper()` into the deck.gl layer as its `colorAggregation`, whatever the
caller passed. deck.gl knows `SUM`, `MEAN`, `MIN` and `MAX`, so `aggregate="median"` put a value in the page
that deck.gl does not have, and the mistake showed only in the browser.

A name outside `CELL_AGGREGATES` is now refused at the call. The first class pins what the known names record,
which must not move.
"""

import pytest

pytest.importorskip("maplibre")

import geopandas as gpd  # noqa: E402
from shapely.geometry import Point  # noqa: E402

from digitalearth.web import WebMap  # noqa: E402
from digitalearth.web.builders.bigdata import CELL_AGGREGATES  # noqa: E402
from digitalearth.web.builders.deckrows import deck_tooltip  # noqa: E402

#: The two builders that bin points in the browser, and the id each gives an unnamed layer.
BINNERS = {"hexbin": "hexbin-1", "gridbin": "gridbin-1"}


@pytest.fixture
def points() -> gpd.GeoDataFrame:
    """Return two points with a numeric column.

    Returns:
        A GeoDataFrame in EPSG:4326.
    """
    return gpd.GeoDataFrame(
        {"pop": [10.0, 20.0]},
        geometry=[Point(4.90, 52.37), Point(4.91, 52.37)],
        crs=4326,
    )


def _deck(web_map: WebMap) -> dict:
    """Return the deck.gl template the map's last layer records.

    Args:
        web_map: The map to read.

    Returns:
        The template, as a plain dict.
    """
    return dict(web_map.get_layer(web_map.layer_ids[-1]).symbology.props["deck"])


@pytest.mark.parametrize("verb", sorted(BINNERS))
class TestWhatAKnownNameRecords:
    """Every name in `CELL_AGGREGATES` records what it recorded before."""

    def test_a_count_sets_no_aggregation(self, verb, points):
        """deck.gl counts by default, so `count` writes no `colorAggregation`."""
        web_map = getattr(WebMap(), verb)(points)
        assert "colorAggregation" not in _deck(web_map)
        assert web_map.layer_ids == [BINNERS[verb]]

    @pytest.mark.parametrize("name", ["sum", "mean", "max", "min"])
    def test_a_value_aggregate_is_written_in_upper_case(self, verb, points, name):
        """The name reaches deck.gl in the spelling its enum has."""
        web_map = getattr(WebMap(), verb)(points, aggregate=name, weight="pop")
        assert _deck(web_map)["colorAggregation"] == name.upper()

    def test_the_name_is_read_in_any_case(self, verb, points):
        """`SUM` and `Sum` are the same aggregate as `sum`."""
        for spelling in ("SUM", "Sum"):
            web_map = getattr(WebMap(), verb)(points, aggregate=spelling, weight="pop")
            assert _deck(web_map)["colorAggregation"] == "SUM"

    @pytest.mark.parametrize("spelling", ["COUNT", "Count"])
    def test_a_count_is_read_in_any_case(self, verb, points, spelling):
        """`COUNT` is the count deck.gl makes by default, so it writes no `colorAggregation` either.

        Args:
            verb: The builder, `hexbin` or `gridbin`.
            points: Two points with a numeric column.
            spelling: `count`, in a case other than lower.

        Test scenario:
            deck.gl has no `COUNT` in its enum. The name is lowered once and the lowered name decides, so a
            spelling in capitals must not reach the page as `colorAggregation: "COUNT"`.
        """
        deck = _deck(getattr(WebMap(), verb)(points, aggregate=spelling))
        assert "colorAggregation" not in deck, (
            f"{verb}(aggregate={spelling!r}) wrote colorAggregation={deck.get('colorAggregation')!r}"
        )

    def test_a_count_with_a_weight_still_draws_the_sum_of_the_weight(
        self, verb, points
    ):
        """`weight=` alone is deck.gl's default sum, and the tooltip says so."""
        web_map = getattr(WebMap(), verb)(points, weight="pop")
        deck = _deck(web_map)
        assert deck["getColorWeight"] == "@@=pop"
        assert "colorAggregation" not in deck
        web_map.tooltip()
        assert "sum of pop" in deck_tooltip(web_map.get_layer(BINNERS[verb]))


@pytest.mark.parametrize("verb", sorted(BINNERS))
class TestANameThatIsNotAnAggregate:
    """A name deck.gl does not have is refused when the layer is built."""

    @pytest.mark.parametrize("asked", ["median", "COUNTS", "", None, 3])
    def test_it_is_refused_with_the_known_names(self, verb, points, asked):
        """The refusal names the builder, the names it takes and what was passed.

        Test scenario:
            Before the fix `aggregate="median"` was recorded as `colorAggregation: "MEDIAN"`.
        """
        web_map = WebMap()
        build = getattr(web_map, verb)
        with pytest.raises(ValueError, match=r"combines with one of") as refusal:
            build(points, aggregate=asked, weight="pop")
        message = str(refusal.value)
        assert message.startswith(f"WebMap.{verb}()")
        assert str(list(CELL_AGGREGATES)) in message
        assert f"aggregate={asked!r}" in message

    def test_nothing_is_left_on_the_map(self, verb, points):
        """A refused call adds no layer and takes no id."""
        web_map = WebMap()
        build = getattr(web_map, verb)
        with pytest.raises(ValueError, match="median"):
            build(points, aggregate="median")
        assert web_map.layer_ids == []
        build(points)
        assert web_map.layer_ids == [BINNERS[verb]]
