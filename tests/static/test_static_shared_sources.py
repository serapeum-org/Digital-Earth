"""A figure whose layer reads a source filed under a key that is not the layer's own id.

A builder on this backend files each layer's data under the layer's id, so "the sources of these layers" and
"the sources keyed by a layer id" name the same set on every figure a builder makes. A figure is free to say
otherwise: two layers may read one source, and a layer may read a source under any key. Such a figure is
valid, and a map keeping only the sources keyed by a layer id dropped the shared one and then refused the
figure for naming a source that "is not in the figure".

The first class pins which sources a map's own figure carries. The second is the shared source.
"""

from dataclasses import replace

import matplotlib
import pytest

matplotlib.use("Agg")

import geopandas as gpd
import numpy as np
from pyramids.dataset import Dataset, GeoReference
from pyramids.feature import FeatureCollection
from shapely.geometry import Point

from digitalearth.base.spec import FigureSpec, LayerTree, PanelSpec
from digitalearth.static import Map

#: The key the shared source is filed under, which is the id of no layer.
SHARED = "wells"


def _points(first: float = 1.0) -> FeatureCollection:
    """Return two point features with a numeric column.

    Args:
        first: The value of the first row, so two collections can be told apart.

    Returns:
        A pyramids `FeatureCollection` in EPSG:4326.
    """
    return FeatureCollection(
        gpd.GeoDataFrame(
            {"pop": [first, 9.0]},
            geometry=[Point(0.5, 0.5), Point(1.5, 1.5)],
            crs=4326,
        )
    )


def _raster(offset: float = 0.0) -> Dataset:
    """Return a small raster in EPSG:4326 whose values start at `offset`.

    Args:
        offset: Added to every cell.

    Returns:
        A 3 x 4 pyramids `Dataset`.
    """
    return Dataset.from_array(
        arr=np.arange(12.0).reshape(3, 4) + offset,
        geo_ref=GeoReference(geo=(0.0, 1.0, 0.0, 3.0, 0.0, -1.0), epsg=4326),
        no_data_value=-9999.0,
    )


def _first_value(source) -> float:
    """Return the first row's value of the point table a source reference opens.

    Args:
        source: A `DataRef` out of a figure's sources.

    Returns:
        The `pop` value of the first feature.
    """
    return float(source.open()["pop"].iloc[0])


@pytest.fixture
def shared_figure():
    """Yield a figure whose two point layers, `f` and `g`, both read the one source `wells`.

    Yields:
        A valid `FigureSpec`. The map its layers were described on is kept open while the test runs,
        because the source is an object in memory, and closed afterwards.
    """
    template = Map(crs=4326).points(_points(), name="f").points(_points(), name="g")
    described = template.figure_spec
    layers = LayerTree(
        tuple(
            replace(described.layers.get(layer_id), source_id=SHARED)
            for layer_id in ("f", "g")
        )
    )
    panel = described.panels[0]
    yield FigureSpec(
        panels=(PanelSpec(panel.id, panel.view, layers=("f", "g")),),
        layers=layers,
        sources={SHARED: described.sources["f"]},
    )
    template.close()


class TestSourcesOfAMapsOwnFigure:
    """Which sources a figure built by this backend's builders carries, unchanged by the fix."""

    def test_each_layer_with_data_files_one_source_under_its_id(self):
        """A raster and a point layer file a source each; a label files none.

        Test scenario:
            The rule the shared-source fix leans on: for a figure the builders made, the sources read by
            the layers are exactly the sources keyed by a layer id.
        """
        with Map(crs=4326) as m:
            m.field(_raster(), name="dem").points(_points(), name="towns")
            m.text(0.5, 0.5, "a", name="label")
            assert sorted(m.figure_spec.sources) == ["dem", "towns"]
            assert m.get_layer("dem").source_id == "dem"
            assert m.get_layer("label").source_id is None

    def test_a_removed_layers_source_leaves_the_figure(self):
        """Taking a layer off takes its source out of the figure the map reports.

        Test scenario:
            The pruning half of the same rule, which the fix rewrites: nothing on the figure reads the
            removed layer's source any more, so the figure stops carrying it.
        """
        with Map(crs=4326) as m:
            m.field(_raster(), name="dem").points(_points(), name="towns")
            m.remove_layer("dem")
            assert sorted(m.figure_spec.sources) == ["towns"]

    def test_a_layer_pointed_at_another_layers_source_can_be_pointed_back(self):
        """A source filed under a layer's id stays while that layer is on the figure.

        Test scenario:
            `b` is re-pointed at `a`'s data and then back at its own. The source filed under `b` is read
            by no layer in between, and it is kept all the same, because it is keyed by a layer that is
            still there. A rule that kept only the sources a layer reads would have dropped it and made
            the second replacement impossible.
        """
        with Map(crs=4326) as m:
            m.field(_raster(), name="a").field(_raster(100.0), name="b")
            own = m.get_layer("b")
            m.replace_layer(replace(own, source_id="a"))
            assert sorted(m.figure_spec.sources) == ["a", "b"]
            m.replace_layer(own)
            assert m.get_layer("b").source_id == "b"


class TestASourceSharedByTwoLayers:
    """A source is kept while a layer on the figure reads it, whatever key it is filed under."""

    def test_the_figure_draws(self, shared_figure):
        """Both layers are drawn and the map describes the source they share.

        Args:
            shared_figure: Two point layers reading the one source `wells`.

        Test scenario:
            It raised `ValueError: layer 'f' reads source 'wells', which is not in the figure; sources
            are []` although the figure handed in carried exactly that source.
        """
        m = Map.from_figure(shared_figure)
        try:
            assert m.layer_ids == ["f", "g"], m.layer_ids
            assert sorted(m._renderer.drawn) == ["f", "g"]
            assert sorted(m.figure_spec.sources) == [SHARED]
        finally:
            m.close()

    def test_the_source_survives_a_change_to_one_of_its_readers(self, shared_figure):
        """Hiding a layer leaves the shared source in place for the next change.

        Args:
            shared_figure: Two point layers reading the one source `wells`.

        Test scenario:
            Every layer verb prunes the sources after it installs the new figure. Pruned to the keys that
            are layer ids, the shared source went with the first verb and the one after it raised.
        """
        m = Map.from_figure(shared_figure)
        try:
            m.set_visible("f", False).move_layer("g", 0)
            assert m.layer_ids == ["g", "f"], m.layer_ids
            assert sorted(m.figure_spec.sources) == [SHARED]
        finally:
            m.close()

    def test_the_source_goes_when_its_last_reader_does(self, shared_figure):
        """Removing one reader keeps the source; removing the other lets it go.

        Args:
            shared_figure: Two point layers reading the one source `wells`.

        Test scenario:
            The pruning rule read the other way round: a source nothing on the figure reads is not
            carried, which is what stops a map accumulating the data of every layer it ever drew.
        """
        m = Map.from_figure(shared_figure)
        try:
            m.remove_layer("f")
            assert sorted(m.figure_spec.sources) == [SHARED]
            m.remove_layer("g")
            assert m.figure_spec.sources == {}
        finally:
            m.close()

    def test_the_figure_round_trips(self, shared_figure):
        """What the replayed map describes can be replayed again.

        Args:
            shared_figure: Two point layers reading the one source `wells`.

        Test scenario:
            The description that comes back names the same layers reading the same source, so it is as
            valid a figure as the one that went in.
        """
        first = Map.from_figure(shared_figure)
        second = Map.from_figure(first.figure_spec)
        try:
            assert second.layer_ids == ["f", "g"], second.layer_ids
            assert second.get_layer("g").source_id == SHARED
        finally:
            second.close()
            first.close()

    def test_a_new_layer_named_like_the_source_does_not_replace_it(self, shared_figure):
        """A builder's `name=` that equals the shared source's key is suffixed.

        Args:
            shared_figure: Two point layers reading the one source `wells`.

        Test scenario:
            A builder files its data under its layer's id. A new layer called `wells` would have filed
            its own data over the source `f` and `g` read, and the two of them would draw the new layer's
            data from then on. The shared table starts at 1 and the new one at 50, so which data the key
            opens says whether that happened.
        """
        m = Map.from_figure(shared_figure)
        try:
            m.points(_points(50.0), name=SHARED)
            assert m.layer_ids == ["f", "g", "wells-2"], m.layer_ids
            sources = m.figure_spec.sources
            assert _first_value(sources[SHARED]) == pytest.approx(1.0)
            assert _first_value(sources["wells-2"]) == pytest.approx(50.0)
        finally:
            m.close()


class TestAnElevationSource:
    """A layer's elevation source is read by the layer too, so the figure keeps it."""

    def test_a_layer_naming_an_elevation_source_is_drawn(self):
        """A figure whose layer names a `z_source` is not refused for carrying it.

        Test scenario:
            This backend draws the layer flat and does not open the elevation, but the figure that names
            it has to survive the trip: a figure is validated against its sources, and a layer naming a
            source the map dropped is refused whole.
        """
        template = Map(crs=4326).points(_points(), name="f")
        described = template.figure_spec
        panel = described.panels[0]
        figure = FigureSpec(
            panels=(PanelSpec(panel.id, panel.view, layers=("f",)),),
            layers=LayerTree((replace(described.layers.get("f"), z_source="heights"),)),
            sources={"f": described.sources["f"], "heights": described.sources["f"]},
        )
        m = Map.from_figure(figure)
        try:
            assert m.layer_ids == ["f"]
            assert sorted(m.figure_spec.sources) == ["f", "heights"]
        finally:
            m.close()
            template.close()

    def test_an_elevation_taken_from_another_layer_names_no_source(self):
        """A layer draped over another layer reads that layer, so the figure carries no source for it.

        Test scenario:
            `towns` is re-described to take its elevation from the layer `dem`. Such a `z_source` is the
            name of a layer behind a prefix, not the key of a source, so the figure carries the two
            layers' own sources and nothing more. The last assertion files a source under the very
            spelling of that reference: it is read by nothing, and it is left out.
        """
        with Map(crs=4326) as m:
            m.field(_raster(), name="dem").points(_points(), name="towns")
            m.replace_layer(replace(m.get_layer("towns"), z_source="layer:dem"))
            assert m.get_layer("towns").z_layer == "dem", m.get_layer("towns")
            assert sorted(m.figure_spec.sources) == ["dem", "towns"], sorted(
                m.figure_spec.sources
            )
            m._sources["layer:dem"] = m._sources["dem"]
            carried = m._sources_of(m._layer_tree)
            assert sorted(carried) == ["dem", "towns"], sorted(carried)
