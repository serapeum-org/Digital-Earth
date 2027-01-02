"""The reducer `hexbin` colours a hexagon by, and the refusal of a name it does not know.

`hexbin(points, column='depth', aggregator='median')` drew the mean of each hexagon and said nothing: the
drawer looked the name up in its own table and fell back to the mean for a name that was not there, and the
builder checked nothing. The name is now checked against that table when a column is given, and a name it
does not hold is refused with the names it does.

The first class pins what the known names and the plain calls draw, which the refusal must leave alone. The
second is the unknown name.
"""

from dataclasses import replace

import pytest

pytest.importorskip("geoviews")

import geopandas as gpd  # noqa: E402
import holoviews as hv  # noqa: E402
import numpy as np  # noqa: E402
from pyramids.feature import FeatureCollection  # noqa: E402
from shapely.geometry import Point  # noqa: E402

from digitalearth.interactive import InteractiveMap  # noqa: E402

#: The names the drawer reduces a column by, as the refusal lists them.
KNOWN = ["count", "mean", "sum", "min", "max", "std"]


def _wells() -> FeatureCollection:
    """Return six wells in three places, so a hexagon holds three, two and one of them.

    Returns:
        A pyramids `FeatureCollection` of points in EPSG:4326 with a `depth` column.
    """
    places = [(0, 0), (0, 0), (0, 0), (8, 8), (8, 8), (4, 4)]
    return FeatureCollection(
        gpd.GeoDataFrame(
            {"depth": [2.0, 4.0, 60.0, 100.0, 7.0, 9.0]},
            geometry=[Point(x, y) for x, y in places],
            crs=4326,
        )
    )


def _reducer(m: InteractiveMap):
    """Return the function the engine reduces the last layer's hexagons by.

    Args:
        m: A map whose last layer is a hexbin.

    Returns:
        The `aggregator` option of the drawn element.
    """
    element = m._renderer.drawn[m.layer_ids[-1]].element
    return hv.Store.lookup_options("bokeh", element, "plot").kwargs["aggregator"]


def _hexagons(m: InteractiveMap) -> list[float]:
    """Return the value each hexagon of the last layer is coloured by, as the browser is sent it.

    Args:
        m: A map whose last layer is a hexbin.

    Returns:
        One number per hexagon, in the order the figure holds them.
    """
    figure = hv.render(m._renderer.drawn[m.layer_ids[-1]].element)
    for renderer in figure.renderers:
        data = getattr(getattr(renderer, "data_source", None), "data", None)
        if data and "q" in data:
            (name,) = [key for key in data if key not in ("q", "r")]
            return [float(value) for value in data[name]]
    raise AssertionError("the figure holds no hexagons")


@pytest.fixture
def m():
    """Yield an empty map in EPSG:4326, closed on the way out.

    Yields:
        An `InteractiveMap`.
    """
    built = InteractiveMap(crs=4326)
    yield built
    built.close()


class TestWhatTheKnownNamesDraw:
    """The plain call counts, and each known name reduces the column by its own function."""

    def test_no_column_counts_the_points(self, m):
        """Without a column there is nothing to reduce, so each hexagon holds its number of points.

        Args:
            m: The map under test.
        """
        m.hexbin(_wells(), gridsize=3)
        assert _reducer(m) is np.size
        assert _hexagons(m) == [3.0, 2.0, 1.0]

    def test_no_column_ignores_the_name(self, m):
        """A name given without a column is not read, whatever it is: the points are counted.

        Args:
            m: The map under test.
        """
        m.hexbin(_wells(), gridsize=3, aggregator="median")
        assert _reducer(m) is np.size
        assert _hexagons(m) == [3.0, 2.0, 1.0]

    @pytest.mark.parametrize(
        ("name", "function", "values"),
        [
            ("mean", np.mean, [22.0, 53.5, 9.0]),
            ("sum", np.sum, [66.0, 107.0, 9.0]),
            ("min", np.min, [2.0, 7.0, 9.0]),
            ("max", np.max, [60.0, 100.0, 9.0]),
            ("std", np.std, [26.8824602048746, 46.5, 0.0]),
            ("count", np.size, [3.0, 2.0, 1.0]),
        ],
    )
    def test_each_known_name_reduces_the_column(self, m, name, function, values):
        """The engine is handed the numpy function of that name, and the hexagons hold its result.

        Args:
            m: The map under test.
            name: The aggregator asked for.
            function: The numpy function it stands for.
            values: What the three hexagons hold.
        """
        m.hexbin(_wells(), gridsize=3, column="depth", aggregator=name)
        assert _reducer(m) is function
        assert _hexagons(m) == pytest.approx(values)

    def test_a_column_alone_draws_the_mean(self, m):
        """The default reducer of a column is the mean.

        Args:
            m: The map under test.
        """
        m.hexbin(_wells(), gridsize=3, column="depth")
        assert _reducer(m) is np.mean


class TestANameItDoesNotKnow:
    """A column cannot be reduced by a name the drawer has no function for."""

    @pytest.mark.parametrize("name", ["median", "bogus", "Mean", None, np.median])
    def test_the_builder_refuses_it_and_lists_the_names_it_knows(self, m, name):
        """The call raises before anything is added to the map.

        Args:
            m: The map under test.
            name: An aggregator the drawer's table does not hold.

        Test scenario:
            Before the fix `aggregator='median'` was accepted, recorded as `median`, and drawn as the mean:
            the hexagons held `[22.0, 53.5, 9.0]` where the medians are `[4.0, 53.5, 9.0]`.
        """
        wells = _wells()
        with pytest.raises(ValueError, match="unknown aggregator") as refusal:
            m.hexbin(wells, gridsize=3, column="depth", aggregator=name)
        assert str(KNOWN) in str(refusal.value)
        assert m.layer_ids == []

    @pytest.mark.parametrize("name", [["mean"], {"mean": 1}])
    def test_a_value_that_is_not_a_name_is_refused_in_the_same_words(self, m, name):
        """A list or a dict cannot be looked up in the table, and is refused as an unknown aggregator.

        Args:
            m: The map under test.
            name: An aggregator that is not text and cannot be hashed.

        Test scenario:
            Looking such a value up in the table raises `TypeError: unhashable type` before the refusal is
            reached. It is asked whether it is a name first, so the caller is told what to choose from.
        """
        wells = _wells()
        with pytest.raises(ValueError, match="unknown aggregator") as refusal:
            m.hexbin(wells, gridsize=3, column="depth", aggregator=name)
        assert str(KNOWN) in str(refusal.value), refusal.value
        assert m.layer_ids == []

    def test_a_refused_call_takes_no_id(self, m):
        """The builder refuses before a layer is described, so the next hexbin is still `heatmap-1`.

        Args:
            m: The map under test.

        Test scenario:
            The drawer refuses the same name, so a builder that checked nothing would still raise and still
            leave the map empty, after minting an id for a layer that was then unwound. A generated number
            is handed out once per map, so the layer added next would be `heatmap-2`.
        """
        wells = _wells()
        with pytest.raises(ValueError, match="unknown aggregator"):
            m.hexbin(wells, gridsize=3, column="depth", aggregator="median")
        assert m._id_counters == {}, m._id_counters
        m.hexbin(wells, gridsize=3, column="depth")
        assert m.layer_ids == ["heatmap-1"], m.layer_ids

    def test_the_drawer_refuses_it_in_a_figure(self, m):
        """A described layer that names an unknown reducer is refused too, and not drawn as the mean.

        Args:
            m: The map under test.

        Test scenario:
            A figure can be edited or written by hand, so the builder's check is not the only way in. The
            drawer reads the same table, and no longer falls back for a name that is not in it.
        """
        source = InteractiveMap(crs=4326).hexbin(_wells(), gridsize=3, column="depth")
        try:
            figure = source.figure_spec
            layer = figure.layers.get("heatmap-1")
            props = {**layer.symbology.props, "aggregator": "median"}
            edited = replace(layer, symbology=replace(layer.symbology, props=props))
            figure = replace(figure, layers=figure.layers.replace(edited))
            with pytest.raises(ValueError, match="unknown aggregator 'median'"):
                m.draw_figure(figure)
            assert m.layer_ids == []
        finally:
            source.close()
