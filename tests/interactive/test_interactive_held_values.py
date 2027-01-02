"""An engine object held beside a layer is drawn with only while the description still stands for it.

A figure cannot carry a colormap object, a tuple or a callable. The map keeps such a value beside the layer and lays
it over the description when the layer is drawn. It used to do that whatever the description had become: a layer
described with `magma`, by a replacement or by a figure drawn in, was drawn with the old object, and a basemap with
the old tiles.

The first class pins what must not change: the map's own layer, edited, keeps the objects its builder was given. The
next two are the layers that must not get them. The others are the refusals, which leave everything held as it was,
and the two features that change a description themselves: a dashboard's widgets and `selectable()`.
"""

from dataclasses import replace as with_fields

import numpy as np
import pytest

pytest.importorskip("geoviews")

import geopandas as gpd  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from pyramids.dataset import Dataset  # noqa: E402
from pyramids.feature import FeatureCollection  # noqa: E402
from shapely.geometry import LineString, Point, box  # noqa: E402

from digitalearth.base.capabilities import CapabilityError  # noqa: E402
from digitalearth.base.rowfilter import RangeFilter  # noqa: E402
from digitalearth.base.spec import (  # noqa: E402
    DataRef,
    FigureSpec,
    LayerSpec,
    LayerTree,
    PanelSpec,
)
from digitalearth.interactive import InteractiveMap  # noqa: E402
from digitalearth.interactive.app.viewstate import ColourChange  # noqa: E402
from digitalearth.interactive.builders.colour import ColourRequest  # noqa: E402
from digitalearth.interactive.core.base import HeldValues  # noqa: E402

#: A raster on disk, so a figure of it can be written down and two maps can read the same source.
RASTER = "examples/data/acc4000.tif"

#: A colormap built on the spot: no figure can carry it, and it is described as `None`.
RAMP = ListedColormap(["#ff0000", "#00ff00", "#0000ff"], name="homemade")


def _hook(_plot, _element) -> None:
    """Do nothing. A callable is what a figure cannot carry."""


def _wells(first_x: float = 0.5) -> FeatureCollection:
    """Return three points in EPSG:4326 with two columns of numbers.

    Args:
        first_x: The longitude of the first point.

    Returns:
        A pyramids `FeatureCollection`.
    """
    return FeatureCollection(
        gpd.GeoDataFrame(
            {"pop": [1.0, 9.0, 4.0], "depth": [30.0, 40.0, 50.0]},
            geometry=[Point(first_x, 0.5), Point(1.5, 1.5), Point(2.0, 2.0)],
            crs=4326,
        )
    )


def _edited(layer, **props):
    """Return a layer's description with some of its properties changed.

    Args:
        layer: The description.
        **props: The properties to change, by name.

    Returns:
        The new description.
    """
    symbology = with_fields(layer.symbology, props={**layer.symbology.props, **props})
    return with_fields(layer, symbology=symbology)


def _with_layer(figure, layer):
    """Return a figure with one of its layers described anew.

    Args:
        figure: The figure.
        layer: The new description, whose id names the layer.

    Returns:
        The new figure.
    """
    return with_fields(figure, layers=figure.layers.replace(layer))


def _redraw(m, layer, how: str) -> None:
    """Give a map a new description of one of its layers, the way a test names.

    Args:
        m: The map.
        layer: The new description.
        how: `"replace_layer"`, or `"draw_figure"` for the map's own figure with that layer edited.
    """
    if how == "replace_layer":
        m.replace_layer(layer)
    else:
        m.draw_figure(_with_layer(m.figure_spec, layer))


def _drawn(m, layer_id: str) -> dict:
    """Return the style a layer of a map was last drawn with.

    Args:
        m: The map.
        layer_id: The layer.

    Returns:
        Its options by name.
    """
    return dict(m._renderer.drawn[layer_id].style)


@pytest.fixture
def maps():
    """Yield a function that builds a map in EPSG:4326 and closes every map it built on the way out.

    Yields:
        A callable taking the constructor's keywords and returning an `InteractiveMap`.
    """
    built = []

    def make(**kwargs):
        built.append(InteractiveMap(**{"crs": 4326, **kwargs}))
        return built[-1]

    yield make
    for each in built:
        each.close()


@pytest.fixture(params=["path", "in memory"])
def raster(request):
    """Return a raster as a builder takes it: the name of a file, or a dataset already opened.

    Args:
        request: Which of the two.

    Returns:
        The path, or a pyramids `Dataset`.
    """
    return RASTER if request.param == "path" else Dataset.read_file(RASTER)


class TestTheMapsOwnLayer:
    """Described anew, the layer a builder drew keeps what that builder was given."""

    @pytest.mark.parametrize("how", ["replace_layer", "draw_figure"])
    def test_an_edited_raster_keeps_its_colormap(self, maps, raster, how):
        """Another opacity draws the layer again, in the same colours.

        Args:
            maps: The map factory.
            raster: The data, from a file or in memory.
            how: How the edited description reaches the map.
        """
        m = maps().field(raster, name="dem", cmap=RAMP)
        before = m.layers[0]
        _redraw(m, _edited(m.get_layer("dem"), alpha=0.25), how)
        assert m.layers[0] is not before, "the layer was not drawn again"
        assert (_drawn(m, "dem")["cmap"], _drawn(m, "dem")["alpha"]) == (RAMP, 0.25)

    def test_editing_another_layer_leaves_it_alone(self, maps):
        """The raster is not even drawn again when only the label of the figure changes.

        Args:
            maps: The map factory.
        """
        m = maps().field(RASTER, name="dem", cmap=RAMP).text(0.5, 0.5, "a", name="note")
        before = m.layers[0]
        figure = m.figure_spec
        m.draw_figure(_with_layer(figure, _edited(figure.layers.get("note"), s="b")))
        assert m.layers[0] is before
        m.replace_layer(_edited(m.get_layer("dem"), alpha=0.25))
        assert _drawn(m, "dem")["cmap"] is RAMP

    def test_its_figure_read_back_from_json_is_still_its_own(self, maps):
        """Written down, edited and drawn into the map again, the raster has the same colours.

        Args:
            maps: The map factory.
        """
        m = maps().field(RASTER, name="dem", cmap=RAMP)
        figure = FigureSpec.from_dict(m.figure_spec.to_dict())
        m.draw_figure(_with_layer(figure, _edited(figure.layers.get("dem"), alpha=0.5)))
        assert (_drawn(m, "dem")["cmap"], _drawn(m, "dem")["alpha"]) == (RAMP, 0.5)

    @pytest.mark.parametrize("how", ["replace_layer", "draw_figure"])
    def test_a_label_in_another_colour_keeps_its_hooks(self, maps, how):
        """A layer that reads no data is known by what it says, and keeps the keywords no figure carries.

        Args:
            maps: The map factory.
            how: How the edited description reaches the map.
        """
        m = maps().text(0.5, 0.5, "a", name="note", hooks=[_hook])
        _redraw(m, _edited(m.get_layer("note"), opts={"text_color": "red"}), how)
        drawn = _drawn(m, "note")
        assert (drawn["hooks"], drawn["text_color"]) == ([_hook], "red")

    def test_a_label_replaced_by_its_id_keeps_its_hooks_whatever_it_says(self, maps):
        """`replace_layer` names the layer, so a new text is the same label.

        Args:
            maps: The map factory.
        """
        m = maps().text(0.5, 0.5, "a", name="note", hooks=[_hook])
        m.replace_layer(_edited(m.get_layer("note"), s="b"))
        assert _drawn(m, "note")["hooks"] == [_hook]

    @pytest.mark.parametrize("how", ["replace_layer", "draw_figure"])
    def test_a_layer_pointed_at_other_data_of_the_map_keeps_its_colormap(
        self, maps, how
    ):
        """Two collections in memory, and the first layer is made to read the second.

        Args:
            maps: The map factory.
            how: How the edited description reaches the map.
        """
        m = maps().points(_wells(), name="a", column="pop", cmap=RAMP)
        m.points(_wells(first_x=0.9), name="b")
        _redraw(m, with_fields(m.get_layer("a"), source_id="b"), how)
        element = m.layers[m.layer_ids.index("a")]
        assert float(element.data.geometry.iloc[0].x) == 0.9
        assert _drawn(m, "a")["cmap"] is RAMP

    @pytest.mark.parametrize("limits", [(0, 100), np.array([0.0, 100.0])])
    def test_a_filter_leaves_the_callers_colour_limits(self, maps, limits):
        """The limits of a filtered layer are the caller's, whether a figure can spell them or not.

        Args:
            maps: The map factory.
            limits: The limits, as a pair a figure carries as a list and as an array it does not carry.
        """
        m = maps().points(_wells(), name="wells", column="pop", clim=limits)
        m.filter("wells", RangeFilter("pop", low=3))
        assert list(_drawn(m, "wells")["clim"]) == [0, 100]

    def test_a_filter_leaves_the_callers_other_keywords(self, maps):
        """Without limits of the caller's, those of all the rows are added to the keywords there are.

        Args:
            maps: The map factory.
        """
        m = maps().points(_wells(), name="wells", column="pop", line_color="red")
        m.filter("wells", RangeFilter("pop", low=3))
        drawn = _drawn(m, "wells")
        assert (list(drawn["clim"]), drawn["line_color"]) == ([1.0, 9.0], "red")

    @pytest.mark.parametrize("how", ["replace_layer", "draw_figure"])
    def test_the_first_description_brings_the_colormap_back(self, maps, how):
        """A change of colormap is undone by the description the layer had before.

        Args:
            maps: The map factory.
            how: How the earlier description reaches the map.
        """
        m = maps().field(RASTER, name="dem", cmap=RAMP)
        before = m.get_layer("dem")
        m.replace_layer(_edited(before, cmap="magma"))
        assert _drawn(m, "dem")["cmap"] == "magma"
        _redraw(m, before, how)
        assert _drawn(m, "dem")["cmap"] is RAMP


class TestANewValue:
    """A property described with another value is drawn with that value."""

    @pytest.mark.parametrize("how", ["replace_layer", "draw_figure"])
    def test_a_new_colormap_is_drawn(self, maps, raster, how):
        """The layer is described with `magma` and drawn with it, and keeps its hooks.

        Args:
            maps: The map factory.
            raster: The data, from a file or in memory.
            how: How the edited description reaches the map.

        Test scenario:
            Before the fix it was described with `magma` and drawn with the `ListedColormap`.
        """
        m = maps().field(raster, name="dem", cmap=RAMP, hooks=[_hook])
        _redraw(m, _edited(m.get_layer("dem"), cmap="magma"), how)
        drawn = _drawn(m, "dem")
        assert (drawn["cmap"], drawn["hooks"]) == ("magma", [_hook])

    @pytest.mark.parametrize("how", ["replace_layer", "draw_figure"])
    def test_a_new_keyword_is_drawn(self, maps, how):
        """A dash pattern is a tuple, which is held; the name that replaces it is drawn.

        Args:
            maps: The map factory.
            how: How the edited description reaches the map.
        """
        line = FeatureCollection(
            gpd.GeoDataFrame(geometry=[LineString([(0, 0), (1, 1)])], crs=4326)
        )
        m = maps().lines(line, name="l", line_dash=(4, 2, 1))
        assert _drawn(m, "l")["line_dash"] == (4, 2, 1)
        opts = {**m.get_layer("l").symbology.props["opts"], "line_dash": "dashed"}
        _redraw(m, _edited(m.get_layer("l"), opts=opts), how)
        assert _drawn(m, "l")["line_dash"] == "dashed"

    def test_a_new_value_counts_wherever_it_is_written(self, maps):
        """Limits held among the caller's keywords give way to limits described in the style.

        Args:
            maps: The map factory.
        """
        m = maps().points(
            _wells(), name="wells", column="pop", clim=np.array([0.0, 100.0])
        )
        common = {**m.get_layer("wells").symbology.props["common"], "clim": [0, 5]}
        m.replace_layer(_edited(m.get_layer("wells"), common=common))
        assert list(_drawn(m, "wells")["clim"]) == [0, 5]

    def test_a_basemap_shows_the_tiles_it_is_described_with(self, maps):
        """Another provider is another address to fetch from.

        Args:
            maps: The map factory.

        Test scenario:
            A basemap holds its provider even when it is a plain name, so before the fix no basemap could
            be given other tiles: it stayed on the old address.
        """
        m = maps(crs=3857).basemap("OSM", name="tiles")
        assert "openstreetmap" in m.layers[0].data
        m.replace_layer(_edited(m.get_layer("tiles"), provider="CartoLight"))
        assert "/light_all/" in m.layers[0].data

    def test_a_key_is_not_sent_to_another_service(self, maps):
        """The new provider needs a key of its own, and the map says so and stays as it was.

        Args:
            maps: The map factory.
        """
        m = maps(crs=3857).basemap(
            "HERE.exploreDay", name="tiles", api_key="not-a-real-key"
        )
        element, described = m.layers[0], m.get_layer("tiles")
        other = _edited(described, provider="MapTiler.Streets")
        with pytest.raises(ImportError, match="api_key"):
            m.replace_layer(other)
        assert m.layers == [element]
        assert m.get_layer("tiles") == described
        m.replace_layer(_edited(described, opts={"alpha": 0.5}))
        assert m.layers[0] is not element
        assert "not-a-real-key" in m.layers[0].data


class TestALayerFromAnotherMap:
    """A layer that only has the name of one on the map is drawn as it is on a map of its own."""

    def test_a_raster_has_the_colours_of_its_figure(self, maps, raster):
        """Both maps call their first raster `raster-1`.

        Args:
            maps: The map factory.
            raster: The data, from a file or in memory.
        """
        other = maps().field(raster, cmap="magma")
        m = maps().field(raster, cmap=RAMP)
        m.draw_figure(other.figure_spec)
        assert m.layer_ids == ["raster-1"]
        assert _drawn(m, "raster-1")["cmap"] == "magma"

    def test_nothing_held_reaches_it_where_its_own_figure_is_silent(self, maps):
        """Its own colormap did not travel, and neither the old one nor the old hooks take its place.

        Args:
            maps: The map factory.
        """
        theirs = ListedColormap(["#000000", "#ffffff"], name="also-homemade")
        other = maps().points(_wells(first_x=0.9), column="pop", cmap=theirs)
        m = maps().points(_wells(), column="pop", cmap=RAMP, hooks=[_hook])
        m.draw_figure(other.figure_spec)
        alone = maps().draw_figure(other.figure_spec)
        drawn, expected = _drawn(m, "points-1"), _drawn(alone, "points-1")
        assert drawn.get("cmap") == expected.get("cmap")
        assert drawn.get("cmap") not in (RAMP, theirs)
        assert _hook not in (drawn.get("hooks") or [])

    def test_a_label_is_drawn_without_the_old_hooks(self, maps):
        """Both maps call their first label `text-1`, and the two say different things.

        Args:
            maps: The map factory.
        """
        other = maps().text(5.0, 5.0, "b")
        m = maps().text(0.5, 0.5, "a", hooks=[_hook])
        m.draw_figure(other.figure_spec)
        assert "hooks" not in _drawn(m, "text-1")

    def test_a_file_read_as_another_kind_is_another_layer(self, maps):
        """The same file drawn as contours does not take the hooks of the raster it replaces.

        Args:
            maps: The map factory.
        """
        other = maps().contours(RASTER, name="dem")
        m = maps().field(RASTER, name="dem", hooks=[_hook])
        m.draw_figure(other.figure_spec)
        assert m.get_layer("dem").kind == other.get_layer("dem").kind
        assert _hook not in (_drawn(m, "dem").get("hooks") or [])

    def test_a_basemap_shows_the_tiles_of_its_figure(self, maps):
        """The address is the one the figure names.

        Args:
            maps: The map factory.
        """
        other = maps(crs=3857).basemap("CartoLight")
        m = maps(crs=3857).basemap("OSM")
        m.draw_figure(other.figure_spec)
        assert "/light_all/" in m.layers[0].data

    def test_its_tiles_are_not_fetched_with_the_maps_key(self, maps):
        """The figure is refused as it is on an empty map, and the map keeps its tiles.

        Args:
            maps: The map factory.
        """
        other = maps(crs=3857).basemap("MapTiler.Streets", api_key="their-key")
        figure = other.figure_spec
        m = maps(crs=3857).basemap("HERE.exploreDay", api_key="not-a-real-key")
        element = m.layers[0]
        with pytest.raises(ImportError, match="'MapTiler.Streets' needs an api_key"):
            m.draw_figure(figure)
        assert m.layers == [element]

    def test_the_class_edges_of_the_old_layer_go(self, maps):
        """Both maps classify a layer named `c`, and the edges of the one that went are not given.

        Args:
            maps: The map factory.
        """
        squares = FeatureCollection(
            gpd.GeoDataFrame(
                {"q": [1.0, 2.0, 5.0, 9.0]},
                geometry=[box(west, 0, west + 1, 1) for west in range(4)],
                crs=4326,
            )
        )
        other = maps().choropleth(squares, "q", scheme="equal_interval", k=4, name="c")
        m = maps().choropleth(squares, "q", scheme="quantiles", k=2, name="c")
        m.draw_figure(other.figure_spec)
        assert m.last_breaks is None

    def test_going_back_to_the_first_figure_does_not_bring_it_back(self, maps):
        """What was held went with the layer, as it does when a layer is removed.

        Args:
            maps: The map factory.
        """
        m = maps().points(_wells(), name="a", column="pop", cmap=RAMP)
        mine = m.figure_spec
        m.draw_figure(maps().points(_wells(), name="a").figure_spec)
        m.draw_figure(mine)
        assert _drawn(m, "a")["cmap"] is not RAMP


class TestARefusal:
    """What a map held before a call that was refused, it holds after."""

    @pytest.fixture
    def undrawable(self, maps):
        """Return a figure whose first layer is another map's `dem` and whose second no map can draw.

        Args:
            maps: The map factory.

        Returns:
            The `FigureSpec`.
        """
        other = maps().points(_wells(first_x=0.9), name="dem", column="pop")
        return other.add_layer("an object of the caller's", name="obs").figure_spec

    def test_a_refused_figure_leaves_the_held_colormap(self, maps, undrawable):
        """Edited afterwards, the layer is drawn with the same colormap object as before.

        Args:
            maps: The map factory.
            undrawable: The figure that is refused.
        """
        m = maps().field(RASTER, name="dem", cmap=RAMP)
        element = m.layers[0]
        with pytest.raises(CapabilityError, match="custom:holoviews"):
            m.draw_figure(undrawable)
        assert m.layers == [element]
        m.replace_layer(_edited(m.get_layer("dem"), alpha=0.25))
        assert _drawn(m, "dem")["cmap"] is RAMP

    def test_a_figure_refused_by_a_drawer_leaves_the_held_colormap(self, maps):
        """The refusal comes while the layers are drawn, after the old ones were let go.

        Args:
            maps: The map factory.
        """
        other = maps().points(_wells(first_x=0.9), name="dem", column="pop")
        bad = _edited(other.get_layer("dem"), opts={"no_such_option": 1})
        figure = _with_layer(other.figure_spec, bad)
        m = maps().field(RASTER, name="dem", cmap=RAMP)
        with pytest.raises(ValueError, match="no_such_option"):
            m.draw_figure(figure)
        m.replace_layer(_edited(m.get_layer("dem"), alpha=0.25))
        assert _drawn(m, "dem")["cmap"] is RAMP

    def test_a_refused_figure_leaves_the_key_of_a_basemap(self, maps, undrawable):
        """The keyed tiles can still be drawn again.

        Args:
            maps: The map factory.
            undrawable: The figure that is refused.
        """
        m = maps(crs=3857).basemap(
            "HERE.exploreDay", name="tiles", api_key="not-a-real-key"
        )
        element = m.layers[0]
        with pytest.raises(CapabilityError, match="custom:holoviews"):
            m.draw_figure(undrawable)
        m.replace_layer(_edited(m.get_layer("tiles"), opts={"alpha": 0.5}))
        assert m.layers[0] is not element
        assert "not-a-real-key" in m.layers[0].data

    def test_a_refused_replacement_leaves_the_held_colormap(self, maps):
        """The layer is drawn and described as it was, and keeps its colormap when it is edited again.

        Args:
            maps: The map factory.
        """
        m = maps().field(RASTER, name="dem", cmap=RAMP)
        before, element = m.get_layer("dem"), m.layers[0]
        bad = _edited(before, cmap="magma", opts={"no_such_option": 1})
        with pytest.raises(ValueError, match="no_such_option"):
            m.replace_layer(bad)
        assert (m.get_layer("dem"), m.layers) == (before, [element])
        m.replace_layer(_edited(before, alpha=0.25))
        assert _drawn(m, "dem")["cmap"] is RAMP


class TestAViewersChoice:
    """A dashboard draws a layer from a changed description, which the held values must not undo."""

    def test_another_column_is_drawn_in_the_colours_the_viewer_chose(self, maps):
        """The viewer's colormap is drawn, without the limits the map has for its own column.

        Args:
            maps: The map factory.

        Test scenario:
            Before the fix the other column was drawn with the map's colormap object, between the limits of
            the map's column.
        """
        m = maps().points(
            _wells(), name="wells", column="pop", cmap=RAMP, clim=(0, 100)
        )
        element = m.layers[0]
        chosen = ColourRequest("depth", None, 5, "magma", None)
        variant = m._variant("wells", (ColourChange("wells", chosen),))
        style = next(
            dict(drawn.style)
            for drawn in m._variants.values()
            if drawn.element is variant
        )
        assert (style["cmap"], style["color"]) == ("magma", "depth")
        assert style.get("clim") != (0, 100)
        assert m.layers == [element]
        assert _drawn(m, "wells")["cmap"] is RAMP


class TestSelectable:
    """`selectable()` adds its tools to the caller's, also when those are Bokeh objects."""

    @pytest.fixture
    def toolbar(self):
        """Return a function listing the types of the tools a map is shown with.

        Returns:
            A callable taking the map and returning the class names.
        """
        import holoviews as hv

        def names(m) -> set:
            figure = hv.renderer("bokeh").get_plot(m.render()).state
            return {type(tool).__name__ for tool in figure.toolbar.tools}

        return names

    def test_the_callers_tool_objects_stay_beside_the_selection_tools(
        self, maps, toolbar
    ):
        """The layer can be selected from, and has the tool the caller built.

        Args:
            maps: The map factory.
            toolbar: Lists a map's tools.

        Test scenario:
            Before the fix the caller's objects took the place of the selection tools, so there was nothing
            to select with.
        """
        from bokeh.models import CrosshairTool

        m = maps().field(RASTER, name="dem", cmap=RAMP)
        m.points(_wells(), name="wells", tools=[CrosshairTool()], hooks=[_hook])
        m.selectable("wells")
        assert {"CrosshairTool", "BoxSelectTool", "LassoSelectTool"} <= toolbar(m)
        m.replace_layer(_edited(m.get_layer("wells"), labels=None))
        assert {"CrosshairTool", "BoxSelectTool", "LassoSelectTool"} <= toolbar(m)
        assert _hook in m.style_of(m.layer_ids.index("wells"))["bokeh"]["hooks"]
        assert m._held_for("dem")["cmap"] is RAMP

    def test_a_refusal_leaves_the_callers_tool_objects(self, maps):
        """Values held for a description that was refused do not stay.

        Args:
            maps: The map factory.
        """
        from bokeh.models import CrosshairTool

        tool = CrosshairTool()
        m = maps().points(_wells(), name="wells", tools=[tool])
        bad = _edited(m.get_layer("wells"), opts={"no_such_option": 1})
        with pytest.raises(ValueError, match="no_such_option"):
            m._replace_holding(bad, tools=["tap"])
        assert m._held_for("wells")["opts"] == {"tools": [tool]}

    def test_the_figure_names_the_tools_it_can(self, maps):
        """Written down, the layer can still be selected from; only the object is missing.

        Args:
            maps: The map factory.
        """
        from bokeh.models import CrosshairTool

        m = maps().points(
            "tests/data/points.geojson", name="p", tools=["pan", CrosshairTool()]
        )
        m.selectable("p")
        written = m.figure_spec.to_dict()
        read = FigureSpec.from_dict(written).layers.get("p")
        assert list(read.symbology.props["opts"]["tools"]) == [
            "pan",
            "tap",
            "box_select",
            "lasso_select",
        ]


class TestTheSameLayer:
    """`_keeps` by itself, for the differences a builder on this map cannot make alone."""

    @pytest.mark.parametrize(
        ("was", "now", "same"),
        [
            ({"kind": "land"}, {"kind": "land"}, True),
            ({"kind": "land"}, {"kind": "ocean"}, False),
            ({"kind": "points", "source_id": "a"}, {"kind": "points"}, False),
            ({"kind": "points"}, {"kind": "points", "source_id": "a"}, False),
            (
                {"kind": "points", "source_id": "a"},
                {"kind": "points", "source_id": "b"},
                False,
            ),
        ],
    )
    def test_a_layer_is_known_by_its_kind_and_its_data(self, maps, was, now, same):
        """Two layers of one name are one layer when neither differs.

        Args:
            maps: The map factory.
            was: The layer on the map.
            now: The layer of the figure.
            same: Whether they are one layer.
        """
        sources = {"a": DataRef("a.geojson"), "b": DataRef("b.geojson")}

        def figure(fields):
            layers = LayerTree((LayerSpec("x", **fields),))
            panel = PanelSpec("main", layers=("x",))
            return FigureSpec(panels=(panel,), layers=layers, sources=sources)

        assert maps()._keeps(figure(was), figure(now), "x") is same


class TestHeldValues:
    """The rule by itself: a value stands while its property is described as it was."""

    @pytest.mark.parametrize(
        ("props", "stands"),
        [
            ({"cmap": None}, True),
            ({"cmap": None, "alpha": 0.5, "opts": {"clim": [0, 1]}}, True),
            ({"cmap": "magma"}, False),
            ({}, False),
            ({"cmap": None, "common": {"cmap": "magma"}}, False),
            ({"cmap": None, "opts": {"cmap": None}}, False),
        ],
    )
    def test_a_value_beside_the_style(self, props, stands):
        """Described as `None`, a colormap object stands for as long as `cmap` is `None` and nowhere else.

        Args:
            props: The properties a description has now.
            stands: Whether the object is still to be drawn with.
        """
        held = HeldValues({"cmap": RAMP}, {"cmap": None, "alpha": 1.0})
        assert held.under(props) == ({"cmap": RAMP} if stands else {})

    def test_a_list_and_the_tuple_a_spec_makes_of_it_are_one_value(self, maps):
        """A pair is described as a list, which a spec stores as a tuple.

        Args:
            maps: The map factory.
        """
        m = maps().points(_wells(), name="wells", column="pop", clim=(0, 100))
        described = m.get_layer("wells").symbology.props
        assert described["opts"]["clim"] == (0, 100)
        again = _edited(
            m.get_layer("wells"), opts={**described["opts"], "clim": [0, 100]}
        )
        held = m._held_for("wells", again.symbology.props)
        assert held["opts"] == {"clim": (0, 100)}
