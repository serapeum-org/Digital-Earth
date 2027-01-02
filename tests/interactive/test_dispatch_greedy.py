"""A polygon layer filled with greedy colours by the static backend, handed to the interactive one."""

import pytest

pytest.importorskip("geoviews")

import geopandas as gpd  # noqa: E402
from pyramids.feature import FeatureCollection  # noqa: E402
from shapely.geometry import box  # noqa: E402

from digitalearth import Map, to_backend  # noqa: E402
from digitalearth.interactive import InteractiveMap  # noqa: E402


@pytest.fixture
def areas():
    """Four unit boxes in a row, each touching the next, with the values 1 to 4.

    Returns:
        The polygon `FeatureCollection`.
    """
    boxes = [box(left, 50, left + 1, 51) for left in range(4)]
    table = gpd.GeoDataFrame({"size": [1.0, 2.0, 3.0, 4.0]}, geometry=boxes, crs=4326)
    return FeatureCollection(table)


class TestAGreedyFillFromTheStaticBackend:
    """Greedy colours are refused by name; a fill by a column crosses as it did."""

    def test_a_fill_by_a_column_is_still_drawn(self, areas):
        """A static choropleth of a column is drawn as a choropleth of that column.

        Args:
            areas: The polygon fixture.

        Test scenario:
            The ordinary crossing, which shares the reading the greedy refusal was added to.
        """
        with Map(crs=4326) as static:
            static.choropleth(areas, column="size", name="areas")
            drawn = to_backend(static.figure_spec, "interactive")
        assert isinstance(drawn, InteractiveMap), type(drawn)
        layer = drawn.get_layer("areas")
        assert layer.kind == "choropleth", layer.kind
        assert layer.symbology.encoding("color").field == "size", layer.symbology

    def test_polygons_of_a_column_from_this_backend_still_cross_to_static(self, areas):
        """`polygons(column=...)` drawn here is still filled by that column on a static map.

        Args:
            areas: The polygon fixture.

        Test scenario:
            The other direction of the same reading: a layer this backend coloured by a column
            has to reach the static one as before.
        """
        first = InteractiveMap().polygons(areas, column="size", name="areas")
        with to_backend(first.figure_spec, "static") as drawn:
            layer = drawn.get_layer("areas")
        assert layer.kind == "choropleth", layer.kind
        assert layer.symbology.encoding("color").field == "size", layer.symbology

    def test_greedy_colours_are_refused_by_name(self, areas):
        """A greedy fill is refused as one, naming the layer and the backend that draws it.

        Args:
            areas: The polygon fixture.

        Test scenario:
            The static backend colours such a layer by its neighbours and records no column. The
            refusal said its "description does not say which column colours it", as though the
            figure were broken; it now says that greedy colours are the static backend's alone.
        """
        with Map(crs=4326) as static:
            static.polygons(areas, scheme="greedy", name="areas")
            figure = static.figure_spec
            with pytest.raises(ValueError, match="only the static backend") as refusal:
                to_backend(figure, "interactive")
        message = str(refusal.value)
        assert "'areas'" in message, message
        assert "greedy" in message, message
        assert "which column" not in message, message
