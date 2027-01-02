"""The edits of a `FigureSpec`: each returns a new figure whose parts still refer to each other."""

import pytest

from digitalearth.base.spec import (
    Camera,
    DataRef,
    FigureSpec,
    Furniture,
    LayerSpec,
    LayerTree,
    PanelSpec,
    Viewport,
)

DEM = DataRef("dem.tif")
ROADS = DataRef("roads.geojson")


def _figure(*layers, sources=None, **fields):
    """Return a figure of one panel that shows these layers."""
    tree = LayerTree(layers)
    return FigureSpec(
        panels=(PanelSpec("map", Viewport(4326), layers=tree.ids, title="Relief"),),
        layers=tree,
        sources=sources or {},
        **fields,
    )


@pytest.fixture
def figure():
    """A raster and a label, in a figure with a size and a title of its own."""
    layers = (LayerSpec("dem", "raster", source_id="dem"), LayerSpec("name", "text"))
    return _figure(*layers, sources={"dem": DEM}, size=(8, 4), title="January")


@pytest.fixture
def two_panels():
    """A figure none of the edits can read: it has no one panel to put a layer on."""
    return FigureSpec(panels=(PanelSpec("left"), PanelSpec("right")))


class TestWithLayers:
    """Other layers, with the panel and the sources in step."""

    def test_the_panel_shows_the_new_layers_in_their_order(self, figure):
        """A panel that named a layer the tree lacks would be refused."""
        tree = LayerTree((LayerSpec("grid", "graticule"), LayerSpec("name", "text")))
        changed = figure.with_layers(tree)
        assert changed.layers is tree
        assert changed.panels[0].layers == ("grid", "name")

    def test_the_rest_of_the_figure_stays(self, figure):
        """The view and the title of the panel, and the size and the title of the figure."""
        changed = figure.with_layers(LayerTree())
        assert changed.panels[0].view == Viewport(4326)
        assert changed.panels[0].title == "Relief"
        assert changed.size == (8.0, 4.0)
        assert changed.title == "January"

    def test_the_figure_itself_is_not_changed(self, figure):
        """An edit returns another figure."""
        figure.with_layers(LayerTree())
        assert figure.layers.ids == ("dem", "name")
        assert dict(figure.sources) == {"dem": DEM}

    def test_a_source_no_layer_reads_is_dropped(self, figure):
        """Its one reader is gone."""
        changed = figure.with_layers(figure.layers.remove("dem"))
        assert dict(changed.sources) == {}

    @pytest.mark.parametrize("field", ["source_id", "z_source"])
    def test_a_source_a_layer_reads_is_kept_under_any_key(self, field):
        """As its data or as its elevation, and whatever the source is called.

        Args:
            field: How the layer reads the source.
        """
        reader = LayerSpec("a", "points", **{field: "survey"})
        held = {"survey": DEM, "other": ROADS}
        changed = _figure(reader, sources=held).with_layers(LayerTree((reader,)))
        assert dict(changed.sources) == {"survey": DEM}

    def test_an_elevation_taken_from_a_layer_names_no_source(self):
        """`"layer:dem"` is a layer, so no source of that name is looked for or kept."""
        dem = LayerSpec("dem", "raster", source_id="dem")
        draped = LayerSpec("image", "rgb", z_source="layer:dem")
        held = {"dem": DEM, "layer:dem": ROADS}
        changed = _figure(dem, draped, sources=held).with_layers(
            LayerTree((dem, draped))
        )
        assert dict(changed.sources) == {"dem": DEM}

    def test_a_source_filed_under_the_id_of_a_layer_is_kept(self):
        """That is where a builder files the data of the layer it draws."""
        layer = LayerSpec("dem", "raster")
        changed = _figure(layer, sources={"dem": DEM}).with_layers(LayerTree((layer,)))
        assert dict(changed.sources) == {"dem": DEM}

    def test_the_sources_can_be_given_with_the_layers(self, figure):
        """They take the place of the figure's own, and are cut back in the same way."""
        tree = LayerTree((LayerSpec("roads", "lines", source_id="roads"),))
        changed = figure.with_layers(tree, sources={"roads": ROADS, "dem": DEM})
        assert dict(changed.sources) == {"roads": ROADS}

    @pytest.mark.parametrize("sources", [{}, {"roads": ROADS}])
    def test_given_sources_are_not_filled_up_from_the_figure(self, figure, sources):
        """The layer `dem` would be drawn from data the caller left out.

        Args:
            figure: The test figure, which has the source `dem`.
            sources: Sources without it.
        """
        layers = figure.layers
        with pytest.raises(ValueError, match="layer 'dem' reads source 'dem'"):
            figure.with_layers(layers, sources=sources)

    def test_a_layer_whose_source_is_missing_is_refused(self, figure):
        """As it is when a figure is built."""
        tree = LayerTree((LayerSpec("roads", "lines", source_id="roads"),))
        with pytest.raises(ValueError, match="layer 'roads' reads source 'roads'"):
            figure.with_layers(tree)

    def test_something_that_is_no_tree_is_refused(self, figure):
        """A list of layers has no order to keep."""
        layers = [LayerSpec("a", "text")]
        with pytest.raises(ValueError, match="needs a LayerTree; got list"):
            figure.with_layers(layers)


class TestWithLayer:
    """One layer more."""

    def test_it_is_added_with_its_source(self, figure):
        """On top of its band, on the panel, with the data under the key it reads."""
        roads = LayerSpec("roads", "lines", source_id="roads")
        changed = figure.with_layer(roads, ROADS)
        assert changed.layers.ids == ("dem", "roads", "name")
        assert changed.panels[0].layers == ("dem", "roads", "name")
        assert dict(changed.sources) == {"dem": DEM, "roads": ROADS}

    def test_a_layer_can_read_a_source_the_figure_has(self, figure):
        """Then there is no data to bring."""
        changed = figure.with_layer(LayerSpec("lines", "contour", source_id="dem"))
        assert dict(changed.sources) == {"dem": DEM}

    def test_bringing_the_source_it_has_already_is_allowed(self, figure):
        """The same reference under the same key changes nothing for the other reader."""
        lines = LayerSpec("lines", "contour", source_id="dem")
        assert figure.with_layer(lines, DEM) == figure.with_layer(lines)

    def test_a_source_that_would_replace_the_data_of_another_layer_is_refused(
        self, figure
    ):
        """The layer `dem` would draw the roads."""
        roads = LayerSpec("roads", "lines", source_id="dem")
        with pytest.raises(ValueError, match="source 'dem' is already in the figure"):
            figure.with_layer(roads, ROADS)

    def test_data_for_a_layer_that_reads_none_is_refused(self, figure):
        """Nothing would ever draw it."""
        grid = LayerSpec("grid", "graticule")
        with pytest.raises(ValueError, match="layer 'grid' names no source_id"):
            figure.with_layer(grid, ROADS)

    def test_an_id_the_figure_has_already_is_refused(self, figure):
        """The tree refuses it."""
        again = LayerSpec("name", "text")
        with pytest.raises(ValueError, match="'name' is already in the tree"):
            figure.with_layer(again)


class TestWithoutLayer:
    """One layer fewer."""

    def test_its_source_goes_with_it(self, figure):
        """And the panel stops naming it."""
        changed = figure.without_layer("dem")
        assert changed.layers.ids == ("name",)
        assert changed.panels[0].layers == ("name",)
        assert dict(changed.sources) == {}

    def test_a_source_another_layer_reads_stays(self):
        """It goes with the last of its readers."""
        both = _figure(
            LayerSpec("a", "points", source_id="wells"),
            LayerSpec("b", "points", source_id="wells"),
            sources={"wells": ROADS},
        )
        one = both.without_layer("a")
        assert dict(one.sources) == {"wells": ROADS}
        assert dict(one.without_layer("b").sources) == {}

    def test_adding_a_layer_and_removing_it_gives_the_figure_back(self, figure):
        """The two edits undo each other."""
        roads = LayerSpec("roads", "lines", source_id="roads")
        assert figure.with_layer(roads, ROADS).without_layer("roads") == figure

    def test_an_id_no_layer_has_is_refused(self, figure):
        """The layers that exist are named."""
        with pytest.raises(KeyError, match="no layer 'roads' in this tree"):
            figure.without_layer("roads")

    def test_a_surface_another_layer_lies_on_is_refused(self):
        """The layer on it would have nothing to lie on."""
        draped = _figure(
            LayerSpec("dem", "raster"), LayerSpec("i", "rgb", z_source="layer:dem")
        )
        with pytest.raises(ValueError, match="'dem' cannot be removed"):
            draped.without_layer("dem")


class TestThePanel:
    """Its view, its title and its furniture."""

    @pytest.mark.parametrize("view", [Viewport(3857), Camera((0.0, -10.0, 5.0))])
    def test_the_view_is_replaced(self, figure, view):
        """By a flat one or by a camera, and nothing else changes.

        Args:
            figure: The test figure.
            view: The new view.
        """
        changed = figure.with_view(view)
        assert changed.panels[0].view == view
        assert changed.with_view(Viewport(4326)) == figure

    def test_something_that_is_no_view_is_refused(self, figure):
        """As it is when a panel is built."""
        with pytest.raises(ValueError, match="view must be a Viewport or a Camera"):
            figure.with_view(4326)

    def test_a_title_is_set_and_taken_off(self, figure):
        """`None` is a title to set: it means no title."""
        assert figure.with_panel(title="Depth").panels[0].title == "Depth"
        assert figure.with_panel(title=None).panels[0].title is None

    def test_the_title_of_the_figure_is_another_one(self, figure):
        """Only the panel's is set."""
        assert figure.with_panel(title="Depth").title == "January"

    def test_the_furniture_is_replaced(self, figure):
        """A list is stored as a tuple, and an empty one takes everything off."""
        bar = Furniture("scale_bar")
        furnished = figure.with_panel(furniture=[bar])
        assert furnished.panels[0].furniture == (bar,)
        assert furnished.panels[0].title == "Relief"
        assert furnished.with_panel(furniture=()) == figure

    def test_what_is_not_named_stays(self, figure):
        """So naming nothing changes nothing."""
        assert figure.with_panel() == figure


class TestAFigureOfSeveralPanels:
    """None of the edits says which panel it means."""

    @pytest.mark.parametrize(
        ("name", "argument"),
        [
            ("with_layers", LayerTree()),
            ("with_layer", LayerSpec("a", "text")),
            ("with_view", Viewport(4326)),
        ],
    )
    def test_the_edit_is_refused(self, two_panels, name, argument):
        """The edit and the panels it found are named.

        Args:
            two_panels: The figure.
            name: The edit.
            argument: What it is given.
        """
        edit = getattr(two_panels, name)
        said = rf"FigureSpec\.{name} needs a figure with one panel; .*right"
        with pytest.raises(ValueError, match=said):
            edit(argument)

    def test_so_are_the_ones_that_take_a_name_or_a_keyword(self, two_panels):
        """Removing a layer and setting a title."""
        with pytest.raises(ValueError, match="with_panel needs a figure with one"):
            two_panels.with_panel(title="Depth")
        shown = two_panels.panels[0], PanelSpec("right", layers=("a",))
        both = FigureSpec(panels=shown, layers=LayerTree((LayerSpec("a", "text"),)))
        with pytest.raises(ValueError, match="without_layer needs a figure with one"):
            both.without_layer("a")


class TestASubclassStaysOne:
    """A caller's own kind of figure comes back as it went in."""

    def test_every_edit_keeps_the_type(self, figure):
        """The parts are replaced, not the figure."""

        class Mine(FigureSpec):
            """A figure of the caller."""

        mine = Mine(figure.panels, figure.sources, figure.layers)
        edited = (
            mine.with_layers(mine.layers),
            mine.with_layer(LayerSpec("a", "text")),
            mine.without_layer("dem"),
            mine.with_view(Viewport(3857)),
            mine.with_panel(title="Depth"),
        )
        assert [type(each) for each in edited] == [Mine] * 5
