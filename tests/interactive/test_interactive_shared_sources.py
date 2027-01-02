"""A figure whose layer reads a source filed under a key that is not the layer's own id.

A builder on this backend files each layer's data under the layer's id, so "the sources of these layers" and
"the sources keyed by a layer id" name the same set on every figure a builder makes. A figure is free to say
otherwise: two layers may read one source, and a layer may read a source under any key. Such a figure is
valid, and a map keeping only the sources keyed by a layer id dropped the shared one and then refused the
figure for naming a source that "is not in the figure".

The first class pins which sources a map's own figure carries. The second is the shared source.
"""

from dataclasses import replace

import pytest

pytest.importorskip("geoviews")

import geopandas as gpd  # noqa: E402
from pyramids.feature import FeatureCollection  # noqa: E402
from shapely.geometry import Point  # noqa: E402

from digitalearth.base.registry import forget_object  # noqa: E402
from digitalearth.base.spec import (  # noqa: E402
    DataRef,
    FigureSpec,
    LayerSpec,
    LayerTree,
    PanelSpec,
)
from digitalearth.interactive import InteractiveMap  # noqa: E402

#: The key the shared source is filed under, which is the id of no layer.
SHARED = "wells"


def _points(first_x: float = 0.5) -> FeatureCollection:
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


def _first_x(source: DataRef) -> float:
    """Return the longitude of the first point of the collection a source reference opens.

    Args:
        source: A `DataRef` out of a figure's sources.

    Returns:
        The x coordinate of the first geometry.
    """
    return float(source.open().geometry.iloc[0].x)


@pytest.fixture
def maps():
    """Yield a function that builds a map in EPSG:4326 and closes every map it built on the way out.

    Yields:
        A callable returning an empty `InteractiveMap`.
    """
    built = []

    def make():
        built.append(InteractiveMap(crs=4326))
        return built[-1]

    yield make
    for each in built:
        each.close()


@pytest.fixture
def shared_figure(maps):
    """Return a figure whose two point layers, `f` and `g`, both read the one source `wells`.

    Args:
        maps: The map factory.

    Yields:
        The `FigureSpec`. The object behind its source is registered for the length of the test.
    """
    ref = DataRef.to_object(_points(), name="shared-sources-test:wells")
    template = maps().points(_points(), name="f").points(_points(), name="g")
    layers = LayerTree()
    for layer_id in ("f", "g"):
        layers = layers.add(replace(template.get_layer(layer_id), source_id=SHARED))
    panel = template.figure_spec.panels[0]
    yield FigureSpec(
        panels=(PanelSpec(panel.id, panel.view, layers=("f", "g")),),
        layers=layers,
        sources={SHARED: ref},
    )
    forget_object(ref.uri)


class TestSourcesOfAMapsOwnFigure:
    """A map that built its own layers carries one source per layer that has data, under the layer's id."""

    def test_each_layer_with_data_files_it_under_its_own_id(self, maps):
        """Two point layers and a label give two sources, and the label none.

        Args:
            maps: The map factory.
        """
        m = maps().points(_points(), name="a").points(_points(), name="b")
        m.text(0.5, 0.5, "t", name="note")
        assert sorted(m.figure_spec.sources) == ["a", "b"]

    def test_a_removed_layer_takes_its_source_out_of_the_figure(self, maps):
        """The figure names only what its layers read.

        Args:
            maps: The map factory.
        """
        m = maps().points(_points(), name="a").points(_points(), name="b")
        m.remove_layer("a")
        assert sorted(m.figure_spec.sources) == ["b"]
        assert sorted(m._sources) == ["b"]


class TestASourceSharedByLayers:
    """A source is carried while a layer reads it, whatever key it is filed under."""

    def test_the_figure_is_drawn(self, maps, shared_figure):
        """Both layers are drawn, and the map describes the one source they read.

        Args:
            maps: The map factory.
            shared_figure: Two layers reading the source `wells`.

        Test scenario:
            Before the fix this raised `ValueError: layer 'f' reads source 'wells', which is not in the
            figure; sources are []`.
        """
        m = maps().draw_figure(shared_figure)
        assert m.layer_ids == ["f", "g"]
        assert sorted(m.figure_spec.sources) == [SHARED]
        assert sorted(m._renderer.drawn) == ["f", "g"]

    def test_the_source_stays_while_one_layer_still_reads_it(self, maps, shared_figure):
        """Removing one of the two layers leaves the source; removing the other lets it go.

        Args:
            maps: The map factory.
            shared_figure: Two layers reading the source `wells`.
        """
        m = maps().draw_figure(shared_figure)
        m.remove_layer("f")
        assert sorted(m.figure_spec.sources) == [SHARED]
        m.remove_layer("g")
        assert m.figure_spec.sources == {}
        assert m._sources == {}

    def test_a_source_read_as_an_elevation_is_carried_too(self, maps, shared_figure):
        """A layer that names a second source for its height brings that source with it.

        Args:
            maps: The map factory.
            shared_figure: Two layers reading the source `wells`.
        """
        height = DataRef.to_object(_points(), name="shared-sources-test:height")
        try:
            draped = replace(shared_figure.layers.get("f"), z_source="height")
            figure = replace(
                shared_figure,
                layers=shared_figure.layers.replace(draped),
                sources={**shared_figure.sources, "height": height},
            )
            m = maps().draw_figure(figure)
            assert sorted(m.figure_spec.sources) == ["height", SHARED]
        finally:
            forget_object(height.uri)

    def test_a_height_read_from_another_layer_is_not_looked_up_as_a_source(self, maps):
        """`z_source="layer:dem"` points at a layer, so only that layer's own source comes with it.

        Args:
            maps: The map factory.

        Test scenario:
            The image takes its height from the layer `dem`, whose source is carried because `dem` is in
            the tree. A source that happens to be filed under the text of the reference itself is read by
            no layer, and is left out. The answer keeps the order the map holds its sources in.
        """
        m = maps()
        m._sources = {
            "img": DataRef("img.tif"),
            "layer:dem": DataRef("stray.tif"),
            "dem": DataRef("dem.tif"),
        }
        tree = LayerTree().add(LayerSpec("dem", "raster", source_id="dem"))
        tree = tree.add(LayerSpec("img", "rgb", source_id="img", z_source="layer:dem"))
        carried = m._sources_of(tree)
        assert list(carried) == ["img", "dem"], (
            f"expected the sources of the two layers, in the order held; got {list(carried)}"
        )

    def test_a_new_layer_is_not_named_over_the_shared_source(self, maps, shared_figure):
        """A layer asked to be called `wells` is suffixed, and the shared source keeps its data.

        Args:
            maps: The map factory.
            shared_figure: Two layers reading the source `wells`.

        Test scenario:
            A builder files its data under the layer's id. Handed the id `wells`, it would file the new
            layer's data over the source the two replayed layers read, and they would be drawn from it the
            next time either was drawn again.
        """
        m = maps().draw_figure(shared_figure)
        m.points(_points(first_x=0.7), name=SHARED)
        assert m.layer_ids == ["f", "g", "wells-2"]
        sources = m.figure_spec.sources
        assert (_first_x(sources[SHARED]), _first_x(sources["wells-2"])) == (0.5, 0.7)
