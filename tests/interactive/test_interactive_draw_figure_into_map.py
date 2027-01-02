"""Drawing a figure into a map that already shows something.

`draw_figure` brings a map from whatever it showed to the figure it is handed. It used to replace the map's
sources first and read the figure the map showed afterwards, so a map holding a layer with data of its own
could not describe itself any more: the read raised, and went on raising for the life of the map. A layer both
figures named was compared with itself and left showing the old data, and a figure the map refused still took
the map's sources and furniture with it.

The first class pins what must not change: a figure drawn into an empty map, and the refusal of a figure this
backend cannot draw. The second is a map that already has layers.
"""

import pytest

pytest.importorskip("geoviews")

import geopandas as gpd  # noqa: E402
from pyramids.feature import FeatureCollection  # noqa: E402
from shapely.geometry import Point  # noqa: E402

from digitalearth.base.capabilities import CapabilityError  # noqa: E402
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
