"""A figure whose layers read a source under another key than their own id.

A builder files a layer's data under the layer's id, and the map kept a source only when its key was a layer's
id. A figure is free to do otherwise: two layers may read one source, and a layer may name a source of its own
for its elevation. Such a figure is valid, and `WebMap.from_figure` refused it with `layer 'f' reads source
'wells', which is not in the figure; sources are []`.

A source is now kept while a layer in the tree reads it. The first class pins what a map the builders made
reports, which must not move.
"""

import pytest

pytest.importorskip("maplibre")

from dataclasses import replace  # noqa: E402

import geopandas as gpd  # noqa: E402
import numpy as np  # noqa: E402
from pyramids.dataset import Dataset, GeoReference  # noqa: E402
from shapely.geometry import Point  # noqa: E402

from digitalearth.base.spec import (  # noqa: E402
    DataRef,
    FigureSpec,
    LayerTree,
    PanelSpec,
)
from digitalearth.web import WebMap  # noqa: E402


def _points(count: int) -> gpd.GeoDataFrame:
    """Return point features on a diagonal.

    Args:
        count: How many points to make.

    Returns:
        A GeoDataFrame in EPSG:4326.
    """
    return gpd.GeoDataFrame(
        {"pop": [float(index) for index in range(count)]},
        geometry=[Point(float(index), float(index)) for index in range(count)],
        crs=4326,
    )


def _shared(*, elevation: bool = False) -> FigureSpec:
    """Return a figure whose two point layers, `f` and `g`, both read the source `wells`.

    Args:
        elevation: Whether `g` also takes its elevation from a source named `dem`.

    Returns:
        The figure, with three points under `wells`.
    """
    template = WebMap().points(_points(2), name="f").points(_points(2), name="g")
    tree = LayerTree()
    for layer in template.figure_spec.layers:
        z_source = "dem" if elevation and layer.id == "g" else None
        tree = tree.add(replace(layer, source_id="wells", z_source=z_source))
    sources = {"wells": DataRef.of(_points(3), name="shared-sources:wells")}
    if elevation:
        sources["dem"] = DataRef.of(_points(1), name="shared-sources:dem")
    panel = template.figure_spec.panels[0]
    return FigureSpec(
        panels=(PanelSpec(panel.id, panel.view, layers=tuple(tree.ids)),),
        layers=tree,
        sources=sources,
    )


def _rows(web_map: WebMap) -> dict[str, int]:
    """Return how many rows each source of a map's figure opens.

    Args:
        web_map: The map to read.

    Returns:
        Source key to the number of rows.
    """
    return {key: len(ref.open()) for key, ref in web_map.figure_spec.sources.items()}


class TestAMapTheBuildersMade:
    """A builder files a layer's data under the layer's id, and that is what the map reports."""

    def test_each_source_is_keyed_by_its_layer(self):
        """A layer drawn from data has a source of its own id; a label has none."""
        web_map = WebMap().points(_points(2), name="a").points(_points(3))
        web_map.text(1.0, 1.0, "x")
        assert _rows(web_map) == {"a": 2, "circle-1": 3}

    def test_a_removed_layer_takes_its_source_with_it(self):
        """The source of a removed layer leaves the figure, and the others stay."""
        web_map = WebMap().points(_points(2), name="a").points(_points(3), name="b")
        web_map.remove_layer("a")
        assert _rows(web_map) == {"b": 3}


class TestASourceReadUnderAnotherKey:
    """A source is kept while a layer in the tree reads it."""

    def test_two_layers_reading_one_source_are_drawn(self):
        """The figure is drawn, and its one source is reported once.

        Test scenario:
            Before the fix the call raised `layer 'f' reads source 'wells', which is not in the figure;
            sources are []`.
        """
        web_map = WebMap.from_figure(_shared())
        assert web_map.layer_ids == ["f", "g"]
        assert _rows(web_map) == {"wells": 3}
        assert sorted(web_map._renderer.drawn) == ["f", "g"]

    def test_a_source_a_layer_takes_its_elevation_from_is_kept(self):
        """A layer's `z_source` names a source too, and the figure keeps it."""
        web_map = WebMap.from_figure(_shared(elevation=True))
        assert _rows(web_map) == {"dem": 1, "wells": 3}

    def test_an_elevation_taken_from_a_layer_names_no_source(self):
        """A `z_source` of `layer:f` points at a layer, so no source is kept for it.

        Test scenario:
            The figure files a source under the key `layer:f`, which no layer reads: `g` takes its
            elevation from the layer `f`. The map keeps `wells` alone.
        """
        figure = _shared()
        draped = replace(figure.layers.get("g"), z_source="layer:f")
        unread = DataRef.of(_points(1), name="shared-sources:unread")
        web_map = WebMap.from_figure(
            replace(
                figure,
                layers=figure.layers.replace(draped),
                sources={**figure.sources, "layer:f": unread},
            )
        )
        assert web_map.get_layer("g").z_layer == "f", (
            f"`g` should take its elevation from `f`, got {web_map.get_layer('g').z_layer}"
        )
        assert _rows(web_map) == {"wells": 3}, (
            f"only the source the layers read should be kept, got {_rows(web_map)}"
        )

    def test_the_layer_verbs_keep_the_source(self):
        """Hiding and moving a layer go through the same description, which still holds the source."""
        web_map = WebMap.from_figure(_shared())
        web_map.set_visible("f", False).move_layer("g", 0)
        assert web_map.layer_ids == ["g", "f"]
        assert _rows(web_map) == {"wells": 3}

    def test_the_source_stays_while_one_layer_still_reads_it(self):
        """Removing one reader keeps the source; removing the last one lets it go."""
        web_map = WebMap.from_figure(_shared())
        web_map.remove_layer("f")
        assert _rows(web_map) == {"wells": 3}
        web_map.remove_layer("g")
        assert _rows(web_map) == {}

    def test_new_data_for_a_layer_replaces_the_source_it_reads(self):
        """`set_data` writes the source the layer names, which is not the layer's id here."""
        web_map = WebMap.from_figure(_shared())
        web_map.set_data("g", _points(5))
        assert _rows(web_map) == {"wells": 5}

    def test_a_new_layer_is_not_filed_over_a_source_another_layer_reads(self):
        """A layer named after a held source is suffixed, so the source keeps its data."""
        web_map = WebMap.from_figure(_shared())
        web_map.points(_points(4), name="wells")
        assert web_map.layer_ids == ["f", "g", "wells-2"]
        assert _rows(web_map) == {"wells": 3, "wells-2": 4}

    def test_the_key_is_free_once_no_layer_reads_the_source(self):
        """With both readers gone a layer may be named after the source."""
        web_map = WebMap.from_figure(_shared())
        web_map.remove_layer("f").remove_layer("g").points(_points(4), name="wells")
        assert web_map.layer_ids == ["wells"]

    def test_a_value_is_read_from_the_source_the_raster_names(self):
        """`value_at` opens the source a raster layer reads, whatever its key."""
        band = Dataset.from_array(
            arr=np.arange(12.0).reshape(3, 4),
            geo_ref=GeoReference(geo=(0.0, 1.0, 0.0, 3.0, 0.0, -1.0), epsg=4326),
            no_data_value=-9999.0,
        )
        template = WebMap().field(band, name="flow")
        layer = replace(template.get_layer("flow"), source_id="dem")
        panel = template.figure_spec.panels[0]
        figure = FigureSpec(
            panels=(PanelSpec(panel.id, panel.view, layers=("flow",)),),
            layers=LayerTree().add(layer),
            sources={"dem": DataRef.of(band, name="shared-sources:band")},
        )
        web_map = WebMap.from_figure(figure)
        assert web_map.value_at(1.5, 2.5, layer_id="flow") == 1.0
