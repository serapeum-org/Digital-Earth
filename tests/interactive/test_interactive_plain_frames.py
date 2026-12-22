"""A plain `GeoDataFrame` is placed like a `FeatureCollection`, and a caller's `tools` survive styling."""

import pytest

hv = pytest.importorskip("holoviews")
gpd = pytest.importorskip("geopandas")

from bokeh.models import HoverTool  # noqa: E402
from loguru import logger  # noqa: E402
from pyramids.dataset.collection import DatasetCollection  # noqa: E402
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


def _boxes(m, kind):
    """Add one segment or rectangle layer, with a tap tool, in display coordinates."""
    frame = gpd.pd.DataFrame({"x0": [0.0], "y0": [0.0], "x1": [9.0], "y1": [9.0]})
    return getattr(m, kind)(frame, tools=["tap"])


#: One call per way this tier draws a layer, each asking for the tap tool.
WITH_TOOLS = {
    "points": lambda m, g, d: m.points(g, tools=["tap"]),
    "labels": lambda m, g, d: m.labels(g, column="depth", tools=["tap"]),
    "segments": lambda m, g, d: _boxes(m, "segments"),
    "rectangles": lambda m, g, d: _boxes(m, "rectangles"),
    "field": lambda m, g, d: m.field(d, tools=["tap"]),
    "large_image": lambda m, g, d: m.large_image(d, tools=["tap"]),
    "rasterize": lambda m, g, d: m.rasterize(g, tools=["tap"]),
    "datashade": lambda m, g, d: m.datashade(g, dynamic=True, tools=["tap"]),
    "trajectory": lambda m, g, d: m.trajectory(g, tools=["tap"]),
    "timecube": lambda m, g, d: m.timecube(
        DatasetCollection.from_files(["examples/data/acc4000.tif"] * 2), tools=["tap"]
    ),
    "live": lambda m, g, d: m.live(
        data=[(0.0, 0.0), (1.0, 1.0)], name="feed", tools=["tap"]
    ),
    "add_layer": lambda m, g, d: m.add_layer(
        hv.Points([(0.0, 0.0)]).opts(tools=["tap"])
    ),
}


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

    @pytest.mark.parametrize("name", WITH_TOOLS)
    def test_hover_keeps_them_whichever_way_the_layer_is_drawn(
        self, wells, dataset, name
    ):
        """Styled, styled directly, drawn per viewport or handed in: the drawn figure still has both tools."""
        m = WITH_TOOLS[name](InteractiveMap(), wells, dataset)
        m.hover(tooltips=[("depth", "@depth")]).hover(tooltips=[("again", "@depth")])
        drawn = [type(tool).__name__ for tool in hv.render(m.render()).toolbar.tools]
        assert "TapTool" in drawn, drawn
        assert drawn.count("HoverTool") == 1, drawn

    def test_one_tool_may_be_given_as_a_string(self, wells):
        """`tools="tap"` means the one tool, not its letters."""
        assert _tools(InteractiveMap().points(wells, tools="tap")) == ["hover", "tap"]

    def test_a_layer_with_tools_still_saves_to_png(self, wells, tmp_path):
        """The tools are Bokeh's, so the matplotlib route does not trip over them."""
        m = InteractiveMap().points(wells, tools=["tap"])
        assert m.save(tmp_path / "wells.png").stat().st_size > 0
