"""Drawing a figure into a map that already shows something.

`Map.draw_figure` brings a map from whatever it showed to the figure it is handed. It installs the incoming
figure's sources before the layers are reconciled, and the figure the map showed *before* used to be read only
after that, so it was read against the wrong sources. A map holding a layer of its own could not be drawn
into at all, and the failed call left it unable to describe itself.

The first class pins what drawing into a map already did correctly. The second is the map that holds a layer
the incoming figure does not, or holds the same id over other data.
"""

from dataclasses import replace

import matplotlib
import pytest

matplotlib.use("Agg")

import numpy as np
from pyramids.dataset import Dataset, GeoReference

from digitalearth.base.spec import LayerTree
from digitalearth.static import Map

#: A raster on disk, so a figure holding it can be written down and compared.
ON_DISK = "examples/data/acc4000.tif"


def _raster(offset: float = 0.0) -> Dataset:
    """Return a small raster in EPSG:4326 whose values start at `offset`.

    Args:
        offset: Added to every cell, so two rasters can be told apart by what they hold.

    Returns:
        A 3 x 4 pyramids `Dataset`.
    """
    return Dataset.from_array(
        arr=np.arange(12.0).reshape(3, 4) + offset,
        geo_ref=GeoReference(geo=(0.0, 1.0, 0.0, 3.0, 0.0, -1.0), epsg=4326),
        no_data_value=-9999.0,
    )


def _painted_lowest(m: Map, layer_id: str) -> float:
    """Return the lowest value the artist of one raster layer is painting.

    Args:
        m: The map holding the layer.
        layer_id: The raster layer to read.

    Returns:
        The minimum of the array matplotlib holds for the layer.
    """
    return float(np.nanmin(np.asarray(m.artist(layer_id).get_array(), dtype=float)))


def _described_lowest(m: Map, layer_id: str) -> float:
    """Return the lowest value of the raster one layer's described source opens.

    Args:
        m: The map holding the layer.
        layer_id: The raster layer to read.

    Returns:
        The minimum of the first band of the source the figure names for the layer.
    """
    opened = m.figure_spec.sources[layer_id].open()
    return float(np.nanmin(np.asarray(opened.io.read_array(), dtype=float)))


class TestDrawingIntoAMapAlreadyWorked:
    """What the call did before the fix, which the fix must leave alone."""

    def test_a_figure_drawn_twice_describes_the_same_figure(self):
        """Drawing the same stored figure a second time changes nothing the figure says.

        Test scenario:
            The source is a path, so the two figures name the same reference and can be written down and
            compared whole.
        """
        with Map(crs=4326) as first:
            stored = first.field(ON_DISK, name="dem", alpha=0.5).figure_spec
            with Map(crs=4326) as second:
                once = second.draw_figure(stored).figure_spec.to_dict()
                twice = second.draw_figure(stored).figure_spec.to_dict()
        assert once == stored.to_dict()
        assert twice == once

    def test_a_figure_the_map_already_shows_is_not_drawn_again(self):
        """A map handed its own figure keeps the artist it has.

        Test scenario:
            Nothing differs between the figure the map shows and the one it is handed, so the reconcile
            has nothing to do. The artist is compared by identity: a redraw would have replaced it.
        """
        with Map(crs=4326) as m:
            m.field(_raster(), name="dem")
            held = m.artist("dem")
            m.draw_figure(m.figure_spec)
            assert m.artist("dem") is held

    def test_a_kind_without_a_drawer_leaves_an_empty_map_empty(self):
        """The refusal for a kind this backend does not draw, on a map that held nothing.

        Test scenario:
            The refusal's words and the state after it are pinned on the map the defect did not reach, so
            the fix for a map that holds layers is held to the same answer.
        """
        with Map(crs=4326) as other:
            figure = other.field(_raster(), name="theirs").figure_spec
            unknown = replace(
                figure,
                layers=LayerTree(
                    (replace(figure.layers.get("theirs"), kind="terrain"),)
                ),
            )
            with Map(crs=4326) as m:
                with pytest.raises(KeyError, match="does not draw 'terrain' layers"):
                    m.draw_figure(unknown)
                assert m.layer_ids == []
                assert m.figure_spec.sources == {}


class TestDrawingIntoAMapThatHoldsLayers:
    """The map is brought from its own layers to the figure's, and stays describable either way."""

    def test_the_maps_own_layer_is_replaced_by_the_figures(self):
        """A map holding `mine` shows `theirs` after drawing a figure that holds only `theirs`.

        Test scenario:
            It raised `ValueError: layer 'mine' reads source 'mine', which is not in the figure; sources
            are []`: the map's own layer was read against the incoming figure's sources.
        """
        with Map(crs=4326) as other, Map(crs=4326) as m:
            other.field(_raster(1000.0), name="theirs")
            m.field(_raster(), name="mine")
            m.draw_figure(other.figure_spec)
            assert m.layer_ids == ["theirs"], m.layer_ids
            assert sorted(m._renderer.drawn) == ["theirs"]
            assert _painted_lowest(m, "theirs") == pytest.approx(1000.0)

    def test_the_map_still_describes_itself_afterwards(self):
        """`figure_spec` reads back, and names the incoming figure's source.

        Test scenario:
            The failed call had already replaced the sources, so every later `figure_spec` raised the same
            error and the map could not be saved, restyled or drawn into again.
        """
        with Map(crs=4326) as other, Map(crs=4326) as m:
            other.field(_raster(1000.0), name="theirs")
            m.field(_raster(), name="mine")
            m.draw_figure(other.figure_spec)
            assert sorted(m.figure_spec.sources) == ["theirs"]
            assert _described_lowest(m, "theirs") == pytest.approx(1000.0)

    def test_the_same_id_over_other_data_is_drawn_again(self):
        """Two layers described identically but reading different data are not the same layer.

        Test scenario:
            Both maps hold a raster named `same` with the same limits, so the two descriptions are equal
            and only the data behind the id differs: 0 on the map, 1000 in the figure. Read after the
            sources were replaced, the map's own figure named the incoming data too, no difference was
            found, and the picture stayed on the old data while the description named the new.
        """
        with Map(crs=4326) as other, Map(crs=4326) as m:
            other.field(_raster(1000.0), name="same", limits=(0.0, 2000.0))
            m.field(_raster(), name="same", limits=(0.0, 2000.0))
            assert other.get_layer("same") == m.get_layer("same")
            m.draw_figure(other.figure_spec)
            assert _painted_lowest(m, "same") == pytest.approx(1000.0)
            assert _described_lowest(m, "same") == pytest.approx(1000.0)

    def test_a_refused_figure_leaves_the_map_as_it_was(self):
        """A figure the backend cannot draw is refused in its own words, and the map keeps its layer.

        Test scenario:
            The incoming figure names a kind this backend has no drawer for. The refusal must be that
            kind's `KeyError`, and afterwards the map must describe and draw exactly what it did: its
            layer, its source and its data.
        """
        with Map(crs=4326) as other, Map(crs=4326) as m:
            figure = other.field(_raster(1000.0), name="theirs").figure_spec
            unknown = replace(
                figure,
                layers=LayerTree(
                    (replace(figure.layers.get("theirs"), kind="terrain"),)
                ),
            )
            m.field(_raster(), name="mine")
            with pytest.raises(KeyError, match="does not draw 'terrain' layers"):
                m.draw_figure(unknown)
            assert m.layer_ids == ["mine"], m.layer_ids
            assert sorted(m._renderer.drawn) == ["mine"]
            assert sorted(m.figure_spec.sources) == ["mine"]
            assert _described_lowest(m, "mine") == pytest.approx(0.0)
            assert _painted_lowest(m, "mine") == pytest.approx(0.0)

    def test_a_refused_figure_can_be_followed_by_a_good_one(self):
        """The map is still usable after a refusal: the next figure draws.

        Test scenario:
            The refusal above used to be terminal. Here the same map is handed a drawable figure next, and
            shows it.
        """
        with Map(crs=4326) as other, Map(crs=4326) as m:
            figure = other.field(_raster(1000.0), name="theirs").figure_spec
            unknown = replace(
                figure,
                layers=LayerTree(
                    (replace(figure.layers.get("theirs"), kind="terrain"),)
                ),
            )
            m.field(_raster(), name="mine")
            with pytest.raises(KeyError):
                m.draw_figure(unknown)
            m.draw_figure(figure)
            assert m.layer_ids == ["theirs"], m.layer_ids
