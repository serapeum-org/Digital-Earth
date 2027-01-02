"""A polygon layer filled with greedy colours, drawn again by the backend that drew it."""

import geopandas as gpd
import pytest
from pyramids.feature import FeatureCollection
from shapely.geometry import box

from digitalearth import Map, to_backend


@pytest.fixture
def areas():
    """Four unit boxes in a row, each touching the next, with the values 1 to 4.

    Returns:
        The polygon `FeatureCollection`.
    """
    boxes = [box(left, 50, left + 1, 51) for left in range(4)]
    table = gpd.GeoDataFrame({"size": [1.0, 2.0, 3.0, 4.0]}, geometry=boxes, crs=4326)
    return FeatureCollection(table)


class TestAGreedyFillOnItsOwnBackend:
    """The refusal other backends give a greedy fill does not reach the one that draws it."""

    def test_the_layer_records_the_recipe_and_no_column(self, areas):
        """A greedy fill is a `choropleth` whose description names the recipe and no column.

        Args:
            areas: The polygon fixture.

        Test scenario:
            The record the other backends recognise the fill by. It must stay as it is.
        """
        with Map(crs=4326) as drawn:
            drawn.polygons(areas, scheme="greedy", name="areas")
            layer = drawn.get_layer("areas")
        assert layer.kind == "choropleth", layer.kind
        assert dict(layer.symbology.props) == {"via": "greedy"}, layer.symbology.props
        assert layer.symbology.encoding("color") is None, layer.symbology

    def test_the_static_backend_draws_its_own_greedy_figure_again(self, areas):
        """The figure of a greedy map is drawn again by `to_backend(figure, "static")`.

        Args:
            areas: The polygon fixture.

        Test scenario:
            Neighbours still differ on the copy: the four boxes touch in a row, so no two next to
            each other may be given the same colour class.
        """
        with Map(crs=4326) as first:
            first.polygons(areas, scheme="greedy", name="areas")
            # Drawn while the first map is open: its data is registered only for as long as it lives.
            with to_backend(first.figure_spec, "static") as again:
                recipe = again.get_layer("areas").symbology.props["via"]
                classes = again.artist("areas").get_array().tolist()
        assert recipe == "greedy", recipe
        assert len(classes) == 4, f"expected a colour class per area, got {classes}"
        assert all(left != right for left, right in zip(classes, classes[1:])), classes
