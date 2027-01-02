"""Drawing a figure into a map that already shows something.

`draw_figure` brings a map from whatever it showed to the figure it is handed. It used to replace the map's
sources first and read the figure the map showed afterwards, so a map holding a layer with data of its own
could not describe itself any more: the read raised, and went on raising for the life of the map. A layer both
figures named was compared with itself and left showing the old data, and a figure the map refused still took
the map's sources and furniture with it.

The first class pins what must not change: a figure drawn into an empty map, and the refusal of a figure this
backend cannot draw. The second is a map that already has layers. The others are what a map keeps about the layer
added last, which has to follow when a figure takes that layer away.
"""

from dataclasses import replace as with_fields

import pytest

pytest.importorskip("geoviews")

import geopandas as gpd  # noqa: E402
from pyramids.feature import FeatureCollection  # noqa: E402
from shapely.geometry import Point, box  # noqa: E402

from digitalearth.base.capabilities import CapabilityError  # noqa: E402
from digitalearth.base.spec.bounds import Bounds  # noqa: E402
from digitalearth.interactive import InteractiveMap  # noqa: E402

#: What the refusal of a caller's own object says, whatever the map held before.
KEPT_REFUSAL = "keeps 'custom:holoviews' layers rather than drawing them"


def _wells(first_x: float = 0.5) -> FeatureCollection:
    """Return two points in EPSG:4326.

    Args:
        first_x: The longitude of the first point, so two collections can be told apart by what they hold.

    Returns:
        A pyramids `FeatureCollection` of two points.
    """
    return FeatureCollection(
        gpd.GeoDataFrame(
            {"pop": [1.0, 9.0]},
            geometry=[Point(first_x, 0.5), Point(1.5, 1.5)],
            crs=4326,
        )
    )


@pytest.fixture
def maps():
    """Yield a function that builds a map and closes every map it built on the way out.

    Yields:
        A callable taking the constructor's keywords and returning an `InteractiveMap`.
    """
    built = []

    def make(**kwargs):
        built.append(InteractiveMap(**kwargs))
        return built[-1]

    yield make
    for each in built:
        each.close()


@pytest.fixture
def undrawable(maps):
    """Return a figure this backend refuses to draw: it holds a caller's own object, which has no description.

    Args:
        maps: The map factory.

    Returns:
        The `FigureSpec` of a map holding one such layer, `obs`.
    """
    return maps().add_layer("an object of the caller's", name="obs").figure_spec


class TestWhatDoesNotChange:
    """An empty map, a map of layers without data, and the refusal."""

    def test_a_figure_drawn_into_an_empty_map_reads_back_the_same(self, maps):
        """Points from a file, a label and a scale bar come back as the figure that described them.

        Args:
            maps: The map factory.
        """
        source = maps().points("tests/data/points.geojson", name="p")
        figure = source.text(0.0, 0.0, "t", name="note").scale_bar().figure_spec
        drawn = maps().draw_figure(figure)
        assert drawn.layer_ids == ["p", "note"]
        assert drawn.figure_spec.to_dict() == figure.to_dict()

    def test_a_map_of_layers_without_data_takes_another_figure(self, maps):
        """A label is replaced by the label of the figure drawn in.

        Args:
            maps: The map factory.
        """
        other = maps(crs=4326).text(0.2, 0.2, "b", name="b")
        m = maps(crs=4326).text(0.1, 0.1, "a", name="a")
        m.draw_figure(other.figure_spec)
        assert m.layer_ids == ["b"]
        assert len(m.layers) == 1

    def test_a_figure_that_cannot_be_drawn_is_refused_by_name(self, maps, undrawable):
        """An empty map refuses it with the sentence that names the layer and its kind.

        Args:
            maps: The map factory.
            undrawable: A figure holding a caller's own object.
        """
        empty = maps()
        with pytest.raises(CapabilityError, match=KEPT_REFUSAL):
            empty.draw_figure(undrawable)


class TestAMapThatAlreadyHasLayers:
    """The map's own layers go, the figure's layers come, and a refusal changes nothing."""

    def test_a_layer_with_data_of_its_own_is_replaced(self, maps):
        """The map shows the figure's layers, and can still describe itself.

        Args:
            maps: The map factory.

        Test scenario:
            Before the fix this raised `ValueError: layer 'mine' reads source 'mine', which is not in the
            figure; sources are []`, and so did every later read of `figure_spec`.
        """
        other = maps(crs=4326).points(_wells(), name="theirs")
        other.text(0.5, 0.5, "t", name="note")
        m = maps(crs=4326).points(_wells(), name="mine")
        m.draw_figure(other.figure_spec)
        assert m.layer_ids == ["theirs", "note"]
        assert sorted(m.figure_spec.sources) == ["theirs"]
        assert sorted(m._renderer.drawn) == ["note", "theirs"]
        assert len(m.layers) == 2

    def test_a_layer_both_figures_name_is_drawn_from_the_new_data(self, maps):
        """The picture follows the description: both read the data of the figure drawn in.

        Args:
            maps: The map factory.

        Test scenario:
            Before the fix the description named the new data while the element on the map was still the
            one built from the old: the layer was compared with itself and so never drawn again.
        """
        other = maps(crs=4326).points(_wells(first_x=0.9), name="same")
        m = maps(crs=4326).points(_wells(first_x=0.1), name="same")
        m.draw_figure(other.figure_spec)
        drawn = float(m.layers[0].data.geometry.iloc[0].x)
        described = float(m.figure_spec.sources["same"].open().geometry.iloc[0].x)
        assert (drawn, described) == (0.9, 0.9)

    def test_a_refused_figure_leaves_the_layers_and_their_data(self, maps, undrawable):
        """The refusal is the one an empty map gives, and the map still describes what it showed.

        Args:
            maps: The map factory.
            undrawable: A figure holding a caller's own object.
        """
        m = maps(crs=4326).points(_wells(), name="mine")
        held = m.figure_spec.sources["mine"]
        element = m.layers[0]
        with pytest.raises(CapabilityError, match=KEPT_REFUSAL):
            m.draw_figure(undrawable)
        assert m.layer_ids == ["mine"]
        assert m.figure_spec.sources == {"mine": held}
        assert m.layers == [element]

    def test_a_refused_figure_leaves_the_furniture(self, maps, undrawable):
        """The scale bar of the map stays when the figure that would have replaced it is refused.

        Args:
            maps: The map factory.
            undrawable: A figure holding a caller's own object, and no furniture.
        """
        m = maps().text(0.0, 0.0, "a", name="a").scale_bar()
        before = m.figure_spec.to_dict()
        with pytest.raises(CapabilityError, match=KEPT_REFUSAL):
            m.draw_figure(undrawable)
        assert m.figure_spec.to_dict() == before
        assert [each.kind for each in m.figure_spec.panels[0].furniture] == [
            "scale_bar"
        ]

    def test_a_figure_framed_where_the_map_cannot_look_is_refused_whole(self, maps):
        """The frame is asked for before anything is drawn, so the map keeps its layers, title and frame.

        Args:
            maps: The map factory.

        Test scenario:
            The frame was applied last. Before the fix the call raised with the figure's layers already on
            the map and the map's own gone.
        """
        other = maps(crs=32631).text(5.0, 52.0, "t", name="theirs").figure_spec
        nowhere = Bounds(1e9, 1e9, 2e9, 2e9, 32631)
        view = with_fields(other.panels[0].view, bounds=nowhere)
        figure = with_fields(
            other, panels=(with_fields(other.panels[0], view=view),), title="theirs"
        )
        m = maps(title="mine").text(0.0, 0.0, "a", name="mine")
        m.set_bounds((0.0, 0.0, 1e6, 1e6))
        element, before = m.layers[0], m.figure_spec
        with pytest.raises(ValueError, match="cannot be reprojected into 3857"):
            m.draw_figure(figure)
        assert (m.figure_spec, m.layers, m.title) == (before, [element], "mine")

    def test_a_figure_framed_in_another_crs_frames_the_map(self, maps):
        """The figure's region is the map's, in the map's own CRS.

        Args:
            maps: The map factory.
        """
        other = maps(crs=4326).text(5.0, 52.0, "t", name="theirs")
        other.set_bounds((0.0, 0.0, 10.0, 10.0))
        m = maps().draw_figure(other.figure_spec)
        assert m.viewport.bounds.crs == 3857
        assert m.viewport.bounds.as_bbox() == pytest.approx(
            [0.0, 0.0, 1113194.9, 1118889.97], abs=0.1
        )


def _polygons() -> FeatureCollection:
    """Return four squares in EPSG:4326 with a column of numbers to classify.

    Returns:
        A pyramids `FeatureCollection` of four polygons, whose `q` is 1, 2, 5 and 9.
    """
    return FeatureCollection(
        gpd.GeoDataFrame(
            {"q": [1.0, 2.0, 5.0, 9.0]},
            geometry=[box(west, 0, west + 1, 1) for west in range(4)],
            crs=4326,
        )
    )


def _nothing_on_tap(*_args, **_kwargs):
    """Answer a stream with nothing: what the callback draws is not what these tests look at."""


def _take_away(m, layer_id: str, how: str) -> None:
    """Take one layer off a map, the way a test names.

    Args:
        m: The map.
        layer_id: The layer to take away.
        how: `"remove_layer"`, or `"draw_figure"` for a figure that holds every layer but that one.
    """
    if how == "remove_layer":
        m.remove_layer(layer_id)
    else:
        figure = m.figure_spec
        left = figure.layers.remove(layer_id)
        panel = with_fields(figure.panels[0], layers=tuple(left.ids))
        sources = {
            key: ref for key, ref in figure.sources.items() if key in set(left.ids)
        }
        m.draw_figure(
            with_fields(figure, layers=left, panels=(panel,), sources=sources)
        )


class TestWhatNamesTheLastLayer:
    """What answers "the layer added last" follows the layers that are left, however one was taken away.

    `draw_figure` left that pointer on a layer the map no longer held, so every call that acts on the last layer
    answered `ValueError: tuple.index(x): x not in tuple`, and `last_breaks` went on giving the class edges of a
    layer that was gone.
    """

    @pytest.mark.parametrize("method", ["on_tap", "probe", "on_select"])
    def test_a_stream_listens_to_a_layer_of_the_figure(self, maps, method):
        """A stream wired without `source=` listens to the layer drawn last, not to the one that went.

        Args:
            maps: The map factory.
            method: The method that wires the stream.
        """
        other = maps(crs=4326).points(_wells(), name="theirs")
        other.text(0.5, 0.5, "t", name="note")
        m = maps(crs=4326).points(_wells(), name="mine")
        m.draw_figure(other.figure_spec)
        wired = getattr(m, method)(_nothing_on_tap)
        assert m.layer_ids == ["theirs", "note"]
        assert wired.streams[0].source is m.layers[1]

    def test_the_last_layer_can_be_hovered_and_clicked(self, maps):
        """`hover()` and `popup()` act on the figure's layer without being told which.

        Args:
            maps: The map factory.
        """
        other = maps(crs=4326).points(_wells(), name="theirs")
        m = maps(crs=4326).points(_wells(), name="mine")
        m.draw_figure(other.figure_spec).popup(["pop"]).hover()
        assert list(m.get_layer("theirs").symbology.props["popup"]) == ["pop"]

    @pytest.mark.parametrize("method", ["on_tap", "probe", "on_select"])
    @pytest.mark.parametrize("how", ["remove_layer", "draw_figure"])
    def test_a_map_left_without_layers_refuses_in_its_own_words(
        self, maps, method, how
    ):
        """The refusal names the method and what to do, as it does on a map that never had a layer.

        Args:
            maps: The map factory.
            method: The method that wires the stream.
            how: How the only layer is taken away.
        """
        m = maps(crs=4326).points(_wells(), name="mine")
        _take_away(m, "mine", how)
        wire = getattr(m, method)
        with pytest.raises(ValueError, match=rf"^{method}\(\) needs a source layer"):
            wire(_nothing_on_tap)

    @pytest.mark.parametrize("how", ["remove_layer", "draw_figure"])
    def test_it_moves_to_the_layer_drawn_on_top(self, maps, how):
        """Two layers are left of three, and the last one in draw order takes over.

        Args:
            maps: The map factory.
            how: How the last layer is taken away.
        """
        m = maps(crs=4326).points(_wells(), name="a").points(_wells(), name="b")
        m.points(_wells(), name="c")
        _take_away(m, "c", how)
        assert m.on_tap(_nothing_on_tap).streams[0].source is m.layers[1]

    @pytest.mark.parametrize("how", ["remove_layer", "draw_figure"])
    def test_it_stays_while_its_layer_is_on_the_map(self, maps, how):
        """Taking another layer away leaves it where it was, also when its layer is not the one on top.

        Args:
            maps: The map factory.
            how: How the other layer is taken away.
        """
        m = maps(crs=4326).text(0.5, 0.5, "t", name="note").points(_wells(), name="a")
        m.points(_wells(), name="last").move_layer("last", 0)
        _take_away(m, "a", how)
        assert m.layer_ids == ["last", "note"]
        assert m.on_tap(_nothing_on_tap).streams[0].source is m.layers[0]

    def test_a_map_no_builder_added_to_has_no_last_layer(self, maps):
        """A map built from a figure refuses in its own words, and goes on doing so after a change.

        Args:
            maps: The map factory.
        """
        other = maps(crs=4326).points(_wells(), name="a").points(_wells(), name="b")
        m = InteractiveMap.from_figure(other.figure_spec).remove_layer("b")
        assert m.layer_ids == ["a"]
        with pytest.raises(ValueError, match=r"^on_tap\(\) needs a source layer"):
            m.on_tap(_nothing_on_tap)

    def test_a_refused_figure_leaves_it(self, maps, undrawable):
        """The map's own last layer is still the one a stream listens to.

        Args:
            maps: The map factory.
            undrawable: A figure holding a caller's own object.
        """
        m = maps(crs=4326).points(_wells(), name="a").text(0.5, 0.5, "t", name="note")
        m.move_layer("a", 0)
        with pytest.raises(CapabilityError, match=KEPT_REFUSAL):
            m.draw_figure(undrawable)
        assert m.on_tap(_nothing_on_tap).streams[0].source is m.layers[1]


class TestTheLastClassification:
    """`last_breaks` gives the class edges of a layer that is on the map, or nothing."""

    @pytest.mark.parametrize("how", ["remove_layer", "draw_figure"])
    def test_it_goes_with_its_layer(self, maps, how):
        """Nothing on the map is classified any more, so there are no breaks to give.

        Args:
            maps: The map factory.
            how: How the classified layer is taken away.
        """
        m = maps(crs=4326).points(_wells(), name="wells")
        m.choropleth(_polygons(), "q", scheme="quantiles", k=2, name="c")
        assert m.last_breaks == [1.0, 3.5, 9.0]
        _take_away(m, "c", how)
        assert m.last_breaks is None

    @pytest.mark.parametrize("how", ["remove_layer", "draw_figure"])
    def test_it_goes_back_to_the_classified_layer_that_is_left(self, maps, how):
        """Of three classified layers the last one goes, and the edges of the one before are given again.

        Args:
            maps: The map factory.
            how: How the last layer is taken away.
        """
        m = maps(crs=4326).choropleth(
            _polygons(), "q", scheme="equal_interval", k=2, name="b"
        )
        m.choropleth(_polygons(), "q", scheme="quantiles", k=2, name="c")
        m.choropleth(_polygons(), "q", scheme="equal_interval", k=4, name="d")
        assert m.last_breaks == [1.0, 3.0, 5.0, 7.0, 9.0]
        _take_away(m, "d", how)
        assert m.last_breaks == [1.0, 3.5, 9.0]

    @pytest.mark.parametrize("how", ["remove_layer", "draw_figure"])
    def test_two_layers_classified_alike_are_two_layers(self, maps, how):
        """The earlier of two layers with equal edges goes, and the later one still gives them.

        Args:
            maps: The map factory.
            how: How the earlier layer is taken away.
        """
        m = maps(crs=4326).choropleth(
            _polygons(), "q", scheme="quantiles", k=2, name="c"
        )
        m.choropleth(_polygons(), "q", scheme="quantiles", k=2, name="d")
        _take_away(m, "c", how)
        assert m.layer_ids == ["d"]
        assert m.last_breaks == [1.0, 3.5, 9.0]

    @pytest.mark.parametrize("how", ["remove_layer", "draw_figure"])
    def test_taking_another_layer_away_leaves_it(self, maps, how):
        """The classified layer stays, and so do its edges.

        Args:
            maps: The map factory.
            how: How the other layer is taken away.
        """
        m = maps(crs=4326).points(_wells(), name="wells")
        m.choropleth(_polygons(), "q", scheme="quantiles", k=2, name="c")
        _take_away(m, "wells", how)
        assert m.last_breaks == [1.0, 3.5, 9.0]

    def test_a_flat_layer_added_last_still_has_none(self, maps):
        """Removing a flat layer does not bring back the edges its builder cleared.

        Args:
            maps: The map factory.
        """
        m = maps(crs=4326).choropleth(
            _polygons(), "q", scheme="quantiles", k=2, name="c"
        )
        m.points(_wells(), name="flat")
        assert m.last_breaks is None
        m.remove_layer("flat")
        assert m.last_breaks is None

    def test_a_refused_figure_leaves_it(self, maps, undrawable):
        """The map still shows the classified layer, and still gives its edges.

        Args:
            maps: The map factory.
            undrawable: A figure holding a caller's own object.
        """
        m = maps(crs=4326).choropleth(
            _polygons(), "q", scheme="quantiles", k=2, name="c"
        )
        with pytest.raises(CapabilityError, match=KEPT_REFUSAL):
            m.draw_figure(undrawable)
        assert m.last_breaks == [1.0, 3.5, 9.0]

    def test_a_layer_that_was_never_drawn_leaves_no_edges(self, maps):
        """A builder refused by its drawer recorded its edges before it was refused.

        Args:
            maps: The map factory.
        """
        squares = _polygons()
        m = maps(crs=4326).choropleth(squares, "q", scheme="quantiles", k=2, name="c")
        with pytest.raises(ValueError, match="no_such_option"):
            m.choropleth(squares, "q", scheme="equal_interval", k=4, no_such_option=1)
        assert m.layer_ids == ["c"]
        assert m.last_breaks == [1.0, 3.5, 9.0]


class TestALiveLayer:
    """A live layer's stream goes with the layer, also when another layer takes its name."""

    def test_another_layer_of_its_name_takes_no_pushes(self, maps):
        """`push` says the layer is not live rather than sending data to a layer that is gone.

        Args:
            maps: The map factory.
        """
        other = maps(crs=4326).text(0.5, 0.5, "t", name="cars")
        m = maps(crs=4326).live(name="cars")
        m.draw_figure(other.figure_spec)
        with pytest.raises(KeyError, match="cars"):
            m.push("cars", [(0.0, 0.0)])

    def test_it_keeps_its_stream_while_it_is_on_the_map(self, maps):
        """The map's own figure, drawn again, still holds the live layer and its stream.

        Args:
            maps: The map factory.
        """
        m = maps(crs=4326).live(name="cars").text(0.5, 0.5, "t", name="note")
        stream = m.live_stream("cars")
        m.draw_figure(m.figure_spec).remove_layer("note")
        assert m.live_stream("cars") is stream
