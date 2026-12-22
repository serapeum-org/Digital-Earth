"""A plain `GeoDataFrame` is placed like a `FeatureCollection`, and a caller's `tools` survive styling."""

import pytest

hv = pytest.importorskip("holoviews")
gpd = pytest.importorskip("geopandas")

from bokeh.models import HoverTool  # noqa: E402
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
    "kde": lambda m, g: m.kde(g),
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

    def test_a_frame_already_in_the_display_crs_is_not_moved(self, wells):
        """Web Mercator data on a Web Mercator map keeps its coordinates exactly."""
        projected = wells.to_crs(3857)
        element = InteractiveMap().points(projected).render()
        assert list(element.dimension_values(0)) == list(projected.geometry.x)

    def test_the_callers_frame_is_left_alone(self, wells):
        """Drawing neither reprojects nor replaces the caller's own object."""
        InteractiveMap().points(wells)
        assert wells.crs.to_epsg() == 4326
        assert type(wells) is gpd.GeoDataFrame

    @pytest.mark.parametrize("crs", [3857, "EPSG:3857"])
    def test_a_frame_without_a_crs_is_drawn_as_given_and_says_so(self, wells, crs):
        """No CRS means display coordinates; the warning names the layer kind."""
        bare = wells.set_crs(None, allow_override=True)
        messages = []
        sink = logger.add(messages.append, level="WARNING")
        try:
            element = InteractiveMap(crs=crs).points(bare).render()
        finally:
            logger.remove(sink)
        assert element.range(0) == (10.0, 11.0)
        assert len(messages) == 1
        assert "points" in messages[0]
        assert "3857" in messages[0]
        assert "EPSG:EPSG" not in messages[0]


def _tools(interactive_map):
    """Return the tools the last layer is drawn with."""
    element = interactive_map.layers[-1]
    return hv.Store.lookup_options("bokeh", element, "plot").kwargs["tools"]


class TestCallersTools:
    """`tools=` adds to the builder's hover tool rather than being replaced by it."""

    def test_the_default_is_hover(self, wells):
        """With nothing asked for, a layer has the hover tool alone."""
        assert _tools(InteractiveMap().points(wells)) == ["hover"]

    def test_a_named_tool_joins_hover(self, wells):
        """A name the caller passes is kept, and `hover` is not repeated."""
        assert _tools(InteractiveMap().points(wells, tools=["hover", "tap"])) == [
            "hover",
            "tap",
        ]

    def test_a_raster_layer_keeps_them_too(self, dataset):
        """The rule sits in the shared styling step, so it is not only for vectors."""
        assert _tools(InteractiveMap().field(dataset, tools=["box_select"])) == [
            "hover",
            "box_select",
        ]

    def test_the_callers_hover_tool_replaces_the_default(self, wells):
        """A `HoverTool` of the caller's own stands in for the plain one."""
        mine = HoverTool(tooltips=[("depth", "@depth")])
        assert _tools(InteractiveMap().points(wells, tools=[mine, "tap"])) == [
            mine,
            "tap",
        ]

    def test_hover_keeps_the_other_tools(self, wells):
        """Configuring the tooltip replaces the hover tool and nothing else."""
        m = InteractiveMap().points(wells, tools=["tap"])
        m.hover(tooltips=[("depth", "@depth")])
        tools = _tools(m)
        assert tools[0] == "tap"
        assert [type(tool) for tool in tools[1:]] == [HoverTool]

    @pytest.mark.parametrize("kind", ["labels", "segments", "rectangles"])
    def test_hover_keeps_them_on_layers_styled_directly(self, wells, kind):
        """These builders apply their options without the shared styling step."""
        boxes = gpd.pd.DataFrame({"a": [0.0], "b": [0.0], "c": [9.0], "d": [9.0]})
        corners = {"x0": "a", "y0": "b", "x1": "c", "y1": "d"}
        m = InteractiveMap()
        if kind == "labels":
            m.labels(wells, column="depth", tools=["tap"])
        else:
            getattr(m, kind)(boxes, **corners, tools=["tap"])
        m.hover(tooltips=[("depth", "@depth")])
        assert "tap" in _tools(m)

    def test_one_tool_may_be_given_as_a_string(self, wells):
        """`tools="tap"` means the one tool, not its letters."""
        assert _tools(InteractiveMap().points(wells, tools="tap")) == ["hover", "tap"]

    def test_a_layer_with_tools_still_saves_to_png(self, wells, tmp_path):
        """The tools are Bokeh's, so the matplotlib route does not trip over them."""
        m = InteractiveMap().points(wells, tools=["tap"])
        assert m.save(tmp_path / "wells.png").stat().st_size > 0
