"""A plain `GeoDataFrame` is placed like a `FeatureCollection`."""

import pytest

hv = pytest.importorskip("holoviews")
gpd = pytest.importorskip("geopandas")

from loguru import logger  # noqa: E402
from pyramids.feature import FeatureCollection  # noqa: E402
from shapely.geometry import LineString, Point  # noqa: E402

from digitalearth.interactive import InteractiveMap  # noqa: E402

#: 10 and 11 degrees east in Web Mercator metres.
WEST, EAST = 1113194.9, 1224514.4


@pytest.fixture
def wells():
    """Three lon/lat points with a number, in EPSG:4326."""
    return gpd.GeoDataFrame(
        {"depth": [12.0, 31.0, 20.0]},
        geometry=[Point(10, 60), Point(11, 60), Point(10, 61)],
        crs=4326,
    )


def _x_range(element):
    """Return the element's x extent, read off the nodes for a mesh."""
    return getattr(element, "nodes", element).range(0)


#: How each vector builder is called on the wells, reshaped to the geometry it draws.
BUILDERS = {
    "points": lambda m, g: m.points(g),
    "lines": lambda m, g: m.lines(
        g.iloc[:2].assign(
            geometry=[
                LineString([(10, 60), (11, 60)]),
                LineString([(10, 61), (11, 61)]),
            ]
        )
    ),
    "polygons": lambda m, g: m.polygons(g.assign(geometry=g.buffer(0.01))),
    "choropleth": lambda m, g: m.choropleth(g.assign(geometry=g.buffer(0.01)), "depth"),
    "labels": lambda m, g: m.labels(g, column="depth"),
    "hexbin": lambda m, g: m.hexbin(g),
    "trimesh": lambda m, g: m.trimesh(g, value_column="depth"),
    "rasterize": lambda m, g: m.rasterize(g, dynamic=False),
}


class TestPlainFramePlacement:
    """Every vector builder reprojects a frame that is not a `FeatureCollection`."""

    @pytest.mark.filterwarnings("ignore:Geometry is in a geographic CRS")
    @pytest.mark.parametrize("name", BUILDERS)
    def test_a_lonlat_frame_lands_where_its_coordinates_say(self, wells, name):
        """The layer spans 10 to 11 degrees east, in Web Mercator metres."""
        low, high = _x_range(BUILDERS[name](InteractiveMap(), wells).render())
        assert low == pytest.approx(WEST, abs=2000), f"{name}: {low}"
        assert high == pytest.approx(EAST, abs=2000), f"{name}: {high}"

    def test_a_frame_and_a_collection_agree(self, wells):
        """The two spellings of one layer give identical coordinates."""
        plain = InteractiveMap().points(wells).render()
        collection = InteractiveMap().points(FeatureCollection(wells)).render()
        assert list(plain.dimension_values(0)) == list(collection.dimension_values(0))

    def test_the_callers_frame_is_left_alone(self, wells):
        """Drawing neither reprojects nor replaces the caller's own object."""
        InteractiveMap().points(wells)
        assert wells.crs.to_epsg() == 4326
        assert type(wells) is gpd.GeoDataFrame

    def test_a_frame_without_a_crs_is_drawn_as_given_and_says_so(self, wells):
        """No CRS means display coordinates; the warning names the layer kind."""
        bare = wells.set_crs(None, allow_override=True)
        messages = []
        sink = logger.add(messages.append, level="WARNING")
        try:
            element = InteractiveMap().points(bare).render()
        finally:
            logger.remove(sink)
        assert element.range(0) == (10.0, 11.0)
        assert len(messages) == 1
        assert "points" in messages[0]
        assert "EPSG:3857" in messages[0]
