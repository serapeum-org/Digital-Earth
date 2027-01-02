"""Drawing a figure into a map that already shows something.

`Map.draw_figure` brings a map from whatever it showed to the figure it is handed. It installs the incoming
figure's sources before the layers are reconciled, and the figure the map showed *before* used to be read only
after that, so it was read against the wrong sources. A map holding a layer of its own could not be drawn
into at all, and the failed call left it unable to describe itself.

The first class pins what drawing into a map already did correctly. The second is the map that holds a layer
the incoming figure does not, or holds the same id over other data.

The next three are about what a map keeps beside a layer because no figure can carry it: a `Normalize`, a path
effect, an artist the caller built. A map drawing its own figure has to go on using it, a layer from another map
must not be drawn with it, and a refused figure has to leave it where it was. Then comes what a refused figure
leaves of the axes itself: its limits, its aspect, its title and its furniture; and where a map looks once the
figure's data has taken the place of its own. The last is the table that says where each layer is placed, which
has to describe the layers on the map and not the ones that were.
"""

from dataclasses import replace
from typing import Any

import matplotlib
import pytest

matplotlib.use("Agg")

import geopandas as gpd
import numpy as np
from matplotlib.colors import Normalize
from matplotlib.patheffects import withStroke
from matplotlib.text import Text
from pyramids.dataset import Dataset, GeoReference
from pyramids.feature import FeatureCollection
from shapely.geometry import LineString, Point, box

from digitalearth.base.spec import FigureSpec, LayerTree
from digitalearth.static import Map
from digitalearth.static.builders import decoration
from digitalearth.static.core.scene import drawing_style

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


def _wells(offset: float = 0.0) -> FeatureCollection:
    """Return four points in EPSG:4326 with a numeric column.

    Args:
        offset: Added to every depth, so two collections can be told apart by what they hold.

    Returns:
        A pyramids `FeatureCollection` whose `depth` column runs from `offset` to `offset + 3`.
    """
    return FeatureCollection(
        gpd.GeoDataFrame(
            {"depth": [offset + step for step in range(4)]},
            geometry=[Point(0, 0), Point(3, 0), Point(0, 3), Point(3, 3)],
            crs=4326,
        )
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


def _rewritten(figure: FigureSpec, layer_id: str, **opts: Any) -> FigureSpec:
    """Return a figure with some described engine keywords of one layer changed.

    Args:
        figure: The figure to start from.
        layer_id: The layer whose keywords change.
        **opts: The keywords to set, by name.

    Returns:
        The same figure, with that one layer's `opts` property carrying the changes.
    """
    layer = figure.layers.get(layer_id)
    props = dict(layer.symbology.props)
    props["opts"] = {**dict(props.get("opts") or {}), **opts}
    symbology = replace(layer.symbology, props=props)
    return replace(
        figure, layers=figure.layers.replace(replace(layer, symbology=symbology))
    )


def _refused(figure: FigureSpec) -> FigureSpec:
    """Return a figure whose last layer is of a kind this backend does not draw.

    Args:
        figure: The figure to spoil.

    Returns:
        The same figure with its last layer described as a `terrain`, so the layers under it are drawn
        before the refusal.
    """
    *drawn, last = tuple(figure.layers)
    return replace(figure, layers=LayerTree((*drawn, replace(last, kind="terrain"))))


class TestTheMapsOwnFigureKeepsWhatTheMapHolds:
    """A figure cannot carry an engine object, so a map redrawing its own layers has to supply it."""

    def test_an_untouched_figure_keeps_the_callers_norm(self):
        """A map handed its own figure goes on drawing with the `Normalize` the caller passed.

        Test scenario:
            The source is in memory, which is the reference a map makes for itself.
        """
        norm = Normalize(0.0, 50.0)
        with Map(crs=4326) as m:
            m.field(_raster(), name="dem", norm=norm)
            m.draw_figure(m.figure_spec)
            assert m.artist("dem").norm is norm
            assert drawing_style(m, m.get_layer("dem"))["norm"] is norm

    def test_a_figure_read_back_from_json_keeps_the_callers_norm(self):
        """The map's own figure is recognised by what it says, not by being the same object.

        Test scenario:
            The figure is written down and read back, so nothing in it is the object the map holds.
        """
        norm = Normalize(0.0, 50.0)
        with Map(crs=4326) as m:
            m.field(ON_DISK, name="dem", norm=norm)
            m.draw_figure(FigureSpec.from_dict(m.figure_spec.to_dict()))
            assert m.artist("dem").norm is norm

    def test_an_edited_keyword_is_drawn_and_the_norm_is_kept(self):
        """Editing `alpha` in the map's own figure changes the opacity and nothing else.

        Test scenario:
            The described keyword was held too, and the held value was laid over the edit: the figure
            said 0.9 and the picture stayed at 0.5. The `Normalize` was never described, so the edit says
            nothing about it and it has to survive.
        """
        norm = Normalize(0.0, 50.0)
        with Map(crs=4326) as m:
            m.points(_wells(), name="wells", column="depth", alpha=0.5, norm=norm)
            m.draw_figure(_rewritten(m.figure_spec, "wells", alpha=0.9))
            assert m.artist("wells").get_alpha() == pytest.approx(0.9)
            assert m.artist("wells").norm is norm

    def test_an_edit_to_one_layer_leaves_another_layers_object_alone(self):
        """The layer beside the edited one is not even drawn again.

        Test scenario:
            Two layers; the label is edited, the raster is not. The raster's artist is compared by
            identity.
        """
        with Map(crs=4326) as m:
            m.field(_raster(), name="dem", norm=Normalize(0.0, 50.0))
            m.text(1.0, 1.0, "here", name="lab", color="blue")
            held = m.artist("dem")
            m.draw_figure(_rewritten(m.figure_spec, "lab", color="red"))
            assert m.artist("dem") is held
            assert m.artist("lab").get_color() == "red"

    def test_an_edited_label_keeps_an_effect_no_figure_can_carry(self):
        """A layer drawn from no data is the map's own while it draws the same thing.

        Test scenario:
            The label is restyled in the map's own figure: same words, same place, another colour. The
            path effects are objects only the map holds.
        """
        effects = [withStroke(linewidth=3, foreground="white")]
        with Map(crs=4326) as m:
            m.text(1.0, 1.0, "here", name="lab", color="blue", path_effects=effects)
            m.draw_figure(_rewritten(m.figure_spec, "lab", color="red"))
            assert m.artist("lab").get_path_effects() == effects
            assert m.artist("lab").get_color() == "red"

    def test_a_key_asked_for_since_does_not_cost_the_norm(self):
        """A figure captured before `colorbar()` is still this map's own.

        Test scenario:
            The guide is recorded on the same colour encoding that carries the scale, so the two
            encodings differ while the scale they were drawn on is one and the same.
        """
        norm = Normalize(0.0, 50.0)
        with Map(crs=4326) as m:
            captured = m.field(_raster(), name="dem", norm=norm).figure_spec
            m.colorbar()
            m.draw_figure(captured)
            assert m.artist("dem").norm is norm

    def test_the_callers_own_artist_survives_its_own_figure(self):
        """A custom layer has nothing but the held artist to be drawn from.

        Test scenario:
            The map's own figure is drawn back with the layer hidden and then shown again. Without the
            held artist the layer could only be skipped.
        """
        with Map(crs=4326) as m:
            mine = m.ax.add_artist(Text(0.5, 0.5, "mine"))
            shown = m.add_layer(mine, name="note").figure_spec
            m.draw_figure(
                replace(shown, layers=shown.layers.set_visible("note", False))
            )
            m.draw_figure(shown)
            assert m.artist("note") is mine
            assert mine.get_visible()


class TestALayerFromElsewhereIsDrawnAsItsFigureSays:
    """Nothing the map held for a layer it no longer shows reaches the layer that took its id."""

    def test_the_figures_limits_are_drawn_under_a_generated_id(self):
        """Two maps whose first raster is `raster-1`, over one file, with different limits and colours.

        Test scenario:
            The described limits were `(0, 10)` and the picture was drawn on `(0, 1000)`, the limits of
            the layer that had gone.
        """
        with Map(crs=4326) as theirs, Map(crs=4326) as m:
            theirs.field(ON_DISK, limits=(0.0, 10.0), cmap="magma")
            m.field(ON_DISK, limits=(0.0, 1000.0), cmap="viridis")
            m.draw_figure(theirs.figure_spec)
            assert m.layer_ids == ["raster-1"]
            assert m.artist("raster-1").get_clim() == (0.0, 10.0)
            assert m.artist("raster-1").get_cmap().name == "magma"

    def test_a_norm_the_figure_does_not_mention_is_let_go(self):
        """A `Normalize` on the map is not laid over a layer that reads other data.

        Test scenario:
            Neither figure can say anything about the `Normalize`, so no described keyword differs. What
            differs is the source: each map registered its own raster.
        """
        with Map(crs=4326) as theirs, Map(crs=4326) as m:
            theirs.field(_raster(), name="dem")
            m.field(_raster(), name="dem", norm=Normalize(0.0, 1000.0))
            m.draw_figure(theirs.figure_spec)
            assert m.artist("dem").get_clim() == (0.0, 11.0)
            assert "dem" not in m._layer_opts

    def test_the_scale_tells_two_layers_over_one_file_apart(self):
        """The same file and the same described keywords, but the figure's layer was drawn on other limits.

        Test scenario:
            The source is a path, so it is the same on both sides. The colour scale each layer was drawn
            on is described, and it is not the same: `(0, 88)` in the figure, `(0, 1000)` on the map.
        """
        with Map(crs=4326) as theirs, Map(crs=4326) as m:
            theirs.field(ON_DISK, name="dem")
            m.field(ON_DISK, name="dem", norm=Normalize(0.0, 1000.0))
            m.draw_figure(theirs.figure_spec)
            assert m.artist("dem").get_clim() == theirs.artist("dem").get_clim()

    def test_a_held_boundary_does_not_clip_another_maps_layer(self):
        """What a drawer needs and no figure carries goes with the layer it was given for.

        Test scenario:
            `kde(clip=)` holds a geometry on the map. The figure's layer reads another map's points and
            was drawn unclipped. The artist says whether a clip path is on it.
        """
        with Map(crs=4326) as theirs, Map(crs=4326) as m:
            theirs.kde(_wells(), name="density")
            m.kde(_wells(), name="density", clip=box(0.0, 0.0, 1.0, 1.0))
            assert m.artist("density").get_clip_path() is not None
            m.draw_figure(theirs.figure_spec)
            assert m.artist("density").get_clip_path() is None
            assert m._layer_keys == {}

    def test_the_case_no_figure_can_tell_apart(self, tmp_path):
        """One file, one kind, one colour scale: the layer is read as the map's own.

        Args:
            tmp_path: Where the points both maps read are written.

        Test scenario:
            A clip boundary is in no figure and does not move the density's limits, so the two figures are
            equal and the map goes on showing its own clipped layer. Pinned because it is the price of a
            map's own figure keeping what it holds: the two cases are one and the same figure.
        """
        path = str(tmp_path / "wells.geojson")
        gpd.GeoDataFrame(_wells()).to_file(path)
        with Map(crs=4326) as theirs, Map(crs=4326) as m:
            theirs.kde(path, name="density")
            m.kde(path, name="density", clip=box(0.0, 0.0, 1.0, 1.0))
            own, figure = m.figure_spec, theirs.figure_spec
            m.draw_figure(figure)
            assert (figure.layers, figure.sources) == (own.layers, own.sources)
            assert m.artist("density").get_clip_path() is not None

    def test_a_label_saying_something_else_is_another_label(self):
        """A label has no source, so what it says and where are what tell two of them apart.

        Test scenario:
            Both labels are `text-1`. The halo of the one that went is an object no figure mentions.
        """
        with Map(crs=4326) as theirs, Map(crs=4326) as m:
            theirs.text(2.0, 2.0, "Paris")
            m.text(1.0, 1.0, "Amsterdam", path_effects=[withStroke(linewidth=3)])
            m.draw_figure(theirs.figure_spec)
            assert m.artist("text-1").get_text() == "Paris"
            assert m.artist("text-1").get_path_effects() == []

    def test_a_described_colour_is_drawn_on_a_label(self):
        """The described half of a label's style, on a layer drawn from no data."""
        with Map(crs=4326) as theirs, Map(crs=4326) as m:
            theirs.text(1.0, 1.0, "here", color="red")
            m.text(1.0, 1.0, "here", color="blue")
            m.draw_figure(theirs.figure_spec)
            assert m.artist("text-1").get_color() == "red"

    def test_a_figure_in_between_does_not_bring_the_first_limits_back(self):
        """`dem` is drawn, then a figure without it, then a figure with another `dem`.

        Test scenario:
            The layer left with the second figure and the map went on holding its keywords, so the third
            figure's `dem` was drawn on `(0, 1000)` although it was described on `(0, 10)`.
        """
        with Map(crs=4326) as theirs, Map(crs=4326) as other, Map(crs=4326) as m:
            theirs.field(ON_DISK, name="dem", limits=(0.0, 10.0))
            other.text(1.0, 1.0, "nothing here", name="lab")
            m.field(ON_DISK, name="dem", limits=(0.0, 1000.0))
            m.draw_figure(other.figure_spec)
            assert m._layer_opts == {}
            m.draw_figure(theirs.figure_spec)
            assert m.artist("dem").get_clim() == (0.0, 10.0)

    def test_a_callers_artist_does_not_come_back_under_a_later_figure(self):
        """A custom layer another map described is skipped, not drawn with this map's old artist.

        Test scenario:
            `note` was this map's own artist, a figure without it was drawn, and then a figure whose
            `note` is another map's artist. That object is not here, so there is nothing to draw.
        """
        with Map(crs=4326) as theirs, Map(crs=4326) as other, Map(crs=4326) as m:
            theirs.add_layer(
                theirs.ax.add_artist(Text(0.5, 0.5, "theirs")), name="note"
            )
            other.text(1.0, 1.0, "nothing here", name="lab")
            m.add_layer(m.ax.add_artist(Text(0.5, 0.5, "mine")), name="note")
            m.draw_figure(other.figure_spec)
            m.draw_figure(theirs.figure_spec)
            assert "note" not in m._renderer.drawn
            assert [text.get_text() for text in m.ax.texts] == []


class TestARefusedFigureLeavesWhatTheMapHolds:
    """What was let go for a figure that is then refused is held again, and drawn from."""

    def test_the_layer_drawn_back_is_drawn_with_the_held_object(self):
        """The first layer of the figure is drawn over the map's, and the second is refused.

        Test scenario:
            `wells` is in both, over other data, so what the map held for it was let go and the incoming
            one was drawn. The refusal has to bring back the caller's `Normalize` before the old layer is
            drawn again; afterwards the tables are the ones the map had.
        """
        norm = Normalize(0.0, 1000.0)
        with Map(crs=4326) as theirs, Map(crs=4326) as m:
            theirs.points(_wells(50.0), name="wells", column="depth")
            theirs.field(_raster(), name="top")
            m.points(_wells(), name="wells", column="depth", norm=norm, alpha=0.5)
            held = dict(m._layer_opts)
            refused = _refused(theirs.figure_spec)
            with pytest.raises(KeyError, match="does not draw 'terrain' layers"):
                m.draw_figure(refused)
            assert m.artist("wells").norm is norm
            assert m.artist("wells").get_alpha() == pytest.approx(0.5)
            assert m._layer_opts == held

    def test_a_removed_artist_of_the_callers_goes_back_on_the_axes(self):
        """A custom layer the refused figure took off is put back from the held object.

        Test scenario:
            The figure does not hold `note` at all, so its artist was let go and taken off the axes
            before the refusal.
        """
        with Map(crs=4326) as theirs, Map(crs=4326) as m:
            theirs.text(1.0, 1.0, "theirs", name="lab")
            mine = m.ax.add_artist(Text(0.5, 0.5, "mine"))
            m.add_layer(mine, name="note")
            refused = _refused(theirs.figure_spec)
            with pytest.raises(KeyError, match="does not draw 'terrain' layers"):
                m.draw_figure(refused)
            assert m.artist("note") is mine
            assert list(m.ax.texts) == [mine]

    def test_the_density_drawn_back_is_clipped_as_it_was(self):
        """What a drawer reads from the map and not from the layer goes back before the redraw too.

        Test scenario:
            The boundary of `kde(clip=)` is held beside the layer. The figure's own `density` was drawn
            unclipped before the refusal.
        """
        with Map(crs=4326) as theirs, Map(crs=4326) as m:
            theirs.kde(_wells(), name="density").field(_raster(), name="top")
            m.kde(_wells(), name="density", clip=box(0.0, 0.0, 1.0, 1.0))
            refused = _refused(theirs.figure_spec)
            with pytest.raises(KeyError, match="does not draw 'terrain' layers"):
                m.draw_figure(refused)
            assert m.artist("density").get_clip_path() is not None
            assert sorted(m._layer_keys) == ["density"]

    def test_a_refusal_before_the_draw_puts_everything_back(self, monkeypatch):
        """The tables go back whatever stopped the change, not only a draw that was refused.

        Args:
            monkeypatch: Makes the change fail before the renderer is asked to draw.

        Test scenario:
            The renderer calls the map back when a draw is refused. A change stopped before that calls
            nobody, so the map has to put the tables back as the error passes through.
        """

        def stopped(*args: Any, **kwargs: Any) -> None:
            """Stand in for a change that fails before anything is drawn.

            Args:
                *args: Ignored.
                **kwargs: Ignored.

            Raises:
                RuntimeError: always.
            """
            raise RuntimeError("stopped before the draw")

        with Map(crs=4326) as theirs, Map(crs=4326) as m:
            theirs.field(_raster(), name="dem")
            m.field(_raster(), name="dem", alpha=0.5)
            figure = theirs.figure_spec
            monkeypatch.setattr(m, "_change", stopped)
            with pytest.raises(RuntimeError, match="stopped before the draw"):
                m.draw_figure(figure)
            assert m._layer_opts == {"dem": {"alpha": 0.5}}
            assert sorted(m._sources) == ["dem"]


def _shown(m: Map) -> dict[str, Any]:
    """Return everything a refused figure must leave alone, as plain values.

    Args:
        m: The map to read.

    Returns:
        The map's description, and the axes' limits, whether they follow the data, the data limits, the aspect,
        the title with its size and weight, and the words on the axes.
    """
    axes = m.ax
    return {
        "figure": m.figure_spec,
        "limits": (*axes.get_xlim(), *axes.get_ylim()),
        "follows": (axes.get_autoscalex_on(), axes.get_autoscaley_on()),
        "covered": axes.dataLim.extents.tolist(),
        "aspect": axes.get_aspect(),
        "title": (
            axes.get_title(),
            axes.title.get_fontsize(),
            axes.title.get_fontweight(),
        ),
        "words": sorted(text.get_text() for text in axes.texts),
    }


class TestARefusedFigureLeavesTheAxesAsItWas:
    """The axes a figure is refused on looks at what it looked at, in the same shape and under its title."""

    def test_a_frame_the_map_cannot_show_is_refused_before_anything_is_replaced(self):
        """A figure of the whole world in Mollweide cannot frame a map in degrees.

        Test scenario:
            The frame was applied last, so the map was left with the figure's label and title, and without
            its own raster and scale bar. The artists are compared by identity: nothing was drawn again.
        """
        with Map(crs="ESRI:54009") as theirs, Map(crs=4326) as m:
            theirs.text(-75.0, 4.0, "theirs", name="theirs").set_title("theirs")
            theirs.set_bounds((-2.0e7, -1.0e7, 2.0e7, 1.0e7))
            m.field(ON_DISK, name="mine").scale_bar(0.1).set_title("mine")
            figure, before = theirs.figure_spec, _shown(m)
            drawn, placed = m.artist("mine"), m.furniture_artist("scale_bar")
            with pytest.raises(ValueError, match="cannot be reprojected into 4326"):
                m.draw_figure(figure)
            assert _shown(m) == before
            assert m.artist("mine") is drawn
            assert m.furniture_artist("scale_bar") is placed

    @pytest.mark.parametrize("own", ["wells", "raster", "label"])
    def test_a_refused_layer_moves_neither_the_view_nor_the_title(self, own):
        """The figure's first layer is drawn and moves the axes, and its second is refused.

        Args:
            own: What the map holds.

        Test scenario:
            The raster lies elsewhere, sets the aspect and blanks the title of a map that had drawn only a
            label. The rollback drew the old layers again and left all three where the raster had put them.
        """
        far = Dataset.from_array(
            arr=np.ones((3, 4)),
            geo_ref=GeoReference(geo=(100.0, 1.0, 0.0, 43.0, 0.0, -1.0), epsg=4326),
        )
        with Map(crs=4326) as theirs, Map(crs=4326) as m:
            theirs.field(far, name="far").text(100.0, 40.0, "theirs", name="last")
            if own == "wells":
                m.points(_wells(), name="mine")
            elif own == "raster":
                m.field(_raster(), name="mine")
            else:
                m.text(1.0, 1.0, "mine", name="mine")
            m.set_title("mine", fontsize=20, fontweight="bold")
            refused, before = _refused(theirs.figure_spec), _shown(m)
            with pytest.raises(KeyError, match="does not draw 'terrain' layers"):
                m.draw_figure(refused)
            assert _shown(m) == before


def _placed(west: float, south: float) -> dict[str, Any]:
    """Return one source of each kind, all starting at one corner.

    Args:
        west: The longitude of the corner.
        south: The latitude of the corner.

    Returns:
        A raster of 4 by 3 degrees under `raster`, and two features across 1 degree under each of `points`,
        `lines` and `polygons`.
    """
    east, north = west + 1.0, south + 1.0
    shapes = {
        "points": [Point(west, south), Point(east, north)],
        "lines": [
            LineString([(west, south), (east, north)]),
            LineString([(west, north), (east, south)]),
        ],
        "polygons": [
            box(west, south, west + 0.4, south + 0.4),
            box(west + 0.5, south + 0.5, east, north),
        ],
    }
    sources: dict[str, Any] = {
        kind: FeatureCollection(gpd.GeoDataFrame(geometry=drawn, crs=4326))
        for kind, drawn in shapes.items()
    }
    sources["raster"] = Dataset.from_array(
        arr=np.arange(12.0).reshape(3, 4),
        geo_ref=GeoReference(geo=(west, 1.0, 0.0, south + 3.0, 0.0, -1.0), epsg=4326),
    )
    return sources


def _add(m: Map, kind: str, west: float, south: float) -> None:
    """Draw one of the sources of :func:`_placed` on a map, under the id a map generates.

    Args:
        m: The map to draw on.
        kind: Which source to draw.
        west: The longitude of its corner.
        south: The latitude of its corner.
    """
    source = _placed(west, south)[kind]
    builder = m.field if kind == "raster" else getattr(m, kind)
    builder(source)


def _view(m: Map) -> list[float]:
    """Return where a map looks: its limits, then its aspect with 0 for an automatic one.

    Args:
        m: The map to read.

    Returns:
        `[left, right, bottom, top, aspect]`.
    """
    aspect = m.ax.get_aspect()
    limits = [float(edge) for edge in (*m.ax.get_xlim(), *m.ax.get_ylim())]
    return [*limits, 0.0 if aspect == "auto" else float(aspect)]


class TestTheViewFollowsTheData:
    """A map that nothing frames looks at the data it shows, and not at the data that went."""

    @pytest.mark.parametrize("new", ["points", "lines", "polygons", "raster"])
    @pytest.mark.parametrize("old", ["points", "lines", "polygons", "raster"])
    def test_the_view_is_that_of_a_map_built_from_the_figure(self, old, new):
        """Old data at 0 E, new data at 100 E, and then a layer of the caller's at 50 E.

        Args:
            old: The kind of layer the map holds.
            new: The kind of layer the figure holds.

        Test scenario:
            The axes went on counting the data that had gone, so the view spanned both places and the new
            data was a speck in it. Afterwards a layer drawn by hand widens the view, as it does on the map
            built from the figure.
        """
        with Map(crs=4326) as theirs, Map(crs=4326) as m:
            _add(theirs, new, 100.0, 40.0)
            _add(m, old, 0.0, 0.0)
            figure = theirs.figure_spec
            m.draw_figure(figure)
            with Map.from_figure(figure) as fresh:
                assert _view(m) == pytest.approx(_view(fresh))
                assert _view(m)[0] > 99.0
                for each in (m, fresh):
                    _add(each, "points", 50.0, 20.0)
                assert _view(m) == pytest.approx(_view(fresh))
                assert _view(m)[0] < 50.0

    @pytest.mark.parametrize("old", ["points", "raster"])
    def test_the_layers_are_drawn_in_the_figures_order(self, old):
        """Wells beyond a raster stay in view, under coastlines that hold the view still.

        Args:
            old: The kind of layer the map holds, whose generated id is that of one of the figure's.

        Test scenario:
            A raster frames the axes on itself and a later layer on all the data. The figure's layer with
            the id the map knew was drawn before the others, so the wells came before the raster and the
            view was the raster's alone.
        """
        with Map(crs=4326) as theirs, Map(crs=4326) as m:
            _add(theirs, "raster", 100.0, 40.0)
            _add(theirs, "points", 130.0, 60.0)
            theirs.coastlines()
            _add(m, old, 0.0, 0.0)
            figure = theirs.figure_spec
            m.draw_figure(figure)
            with Map.from_figure(figure) as fresh:
                assert _view(m) == pytest.approx(_view(fresh))
            assert _view(m)[1] > 131.0

    @pytest.mark.parametrize(
        ("held", "brought"),
        [
            pytest.param(("dem", "wells", "extra"), ("dem", "wells"), id="one-goes"),
            pytest.param(("dem", "extra"), ("dem",), id="a-raster-stays"),
            pytest.param(("dem", "wells"), ("far", "wells"), id="wells-over-a-new-dem"),
            pytest.param(
                ("wells", "dem"), ("wells", "far"), id="wells-under-a-new-dem"
            ),
            pytest.param(
                ("wells", "extra", "coast"), ("wells", "coast"), id="under-a-coast"
            ),
            pytest.param(
                ("wells", "extra"), ("wells", "coast"), id="under-a-new-coast"
            ),
            pytest.param(("wells", "extra", "coast"), ("coast",), id="coast-alone"),
            pytest.param(("wells",), ("label",), id="nothing-to-look-at"),
        ],
    )
    def test_a_layer_that_stays_is_counted(self, tmp_path, held, brought):
        """A layer both figures hold is not drawn again, and the view still holds it.

        Args:
            tmp_path: Where the two files go that both maps read, so that both name the same source.
            held: The layers of the map, in the order they are drawn.
            brought: The layers of the figure, in the order they are drawn.
        """
        dem, wells = str(tmp_path / "dem.tif"), str(tmp_path / "wells.geojson")
        _placed(0.0, 0.0)["raster"].io.to_file(dem)
        _placed(8.0, 8.0)["points"].to_file(wells)
        draw = {
            "dem": lambda m: m.field(dem, name="dem"),
            "wells": lambda m: m.points(wells, name="wells"),
            "extra": lambda m: m.points(_placed(50.0, 50.0)["points"], name="extra"),
            "far": lambda m: m.field(_placed(20.0, 20.0)["raster"], name="far"),
            "coast": lambda m: m.coastlines(name="coast"),
            "label": lambda m: m.text(20.0, 20.0, "a", name="label"),
        }
        with Map(crs=4326) as theirs, Map(crs=4326) as m:
            for name in brought:
                draw[name](theirs)
            for name in held:
                draw[name](m)
            figure = theirs.figure_spec
            m.draw_figure(figure)
            with Map.from_figure(figure) as fresh:
                assert _view(m) == pytest.approx(_view(fresh))

    def test_a_graticule_under_the_data_frames_the_axes_as_on_a_new_map(self):
        """A graticule is drawn first, and an axes nothing has framed looks at all of it.

        Test scenario:
            The map's points have the id of the figure's, so they are still on the axes when the graticule is
            drawn, and a graticule holds the view still on an axes that has data. That view was the unit
            square of a new axes, and the points at 100 E were outside it.
        """
        with Map(crs=4326) as theirs, Map(crs=4326) as m:
            _add(theirs, "points", 100.0, 40.0)
            _add(m, "points", 0.0, 0.0)
            figure = theirs.graticule(labels=False).figure_spec
            m.draw_figure(figure)
            with Map.from_figure(figure) as fresh:
                assert _view(m) == pytest.approx(_view(fresh))
            assert _view(m)[1] > 101.0

    def test_a_graticule_that_stays_is_cut_to_the_new_view(self):
        """The grid both figures hold crosses the new data.

        Test scenario:
            A flat graticule holds only the lines its view crosses, so the one cut at 0 E had no meridian
            at 100 E.
        """
        with Map(crs=4326) as theirs, Map(crs=4326) as m:
            for each, west in ((theirs, 100.0), (m, 0.0)):
                _add(each, "points", west, 40.0)
                each.graticule(0.5, labels=False)
            m.draw_figure(theirs.figure_spec)
            crossed = [float(line[0][0]) for line in m.artist("graticule-1")]
            assert 100.5 in crossed
            assert 0.5 not in crossed

    def test_a_basemap_is_asked_for_at_the_new_place(self, monkeypatch):
        """The tiles are those of the figure's place, not of the data that went.

        Args:
            monkeypatch: Replaces the tile request, so nothing reaches the network.
        """
        asked = []
        monkeypatch.setattr(
            decoration, "add_tiles", lambda ax, **_: asked.append(ax.get_xlim())
        )
        with Map(crs=4326) as theirs, Map(crs=4326) as m:
            _add(theirs, "points", 100.0, 40.0)
            _add(m, "points", 0.0, 0.0)
            figure = theirs.basemap().figure_spec
            m.draw_figure(figure)
        assert asked[-1] == pytest.approx((99.95, 101.05))

    def test_a_framed_figure_asks_for_its_basemap_at_its_own_place(self, monkeypatch):
        """A figure framed on a region has its tiles fetched where its data is, not where the old data was.

        Args:
            monkeypatch: Replaces the tile request, so nothing reaches the network.

        Test scenario:
            The frame goes on after the layers, so the basemap was drawn while the view still spanned the place
            of the data that was taken off, and its tiles were requested for -0.05 to 1.05 E.
        """
        asked = []
        monkeypatch.setattr(
            decoration, "add_tiles", lambda ax, **_: asked.append(ax.get_xlim())
        )
        with Map(crs=4326) as theirs, Map(crs=4326) as m:
            _add(theirs, "points", 100.0, 40.0)
            theirs.basemap().set_bounds((95.0, 35.0, 105.0, 45.0))
            _add(m, "points", 0.0, 0.0)
            m.draw_figure(theirs.figure_spec)
            shown = m.ax.get_xlim()
        assert asked[-1] == pytest.approx((99.95, 101.05))
        assert shown == pytest.approx((95.0, 105.0))

    def test_two_layers_change_places_while_a_third_goes(self):
        """A figure may hold two of the map's ids in the other order and leave a third out.

        Test scenario:
            The draw order is compared with the one before, which names the layer that went. Looking it up
            failed with `KeyError: "no layer 'graticule-1' in this tree"`.
        """
        with Map(crs=4326) as theirs, Map(crs=4326) as m:
            _add(theirs, "points", 0.0, 0.0)
            _add(theirs, "raster", 0.0, 0.0)
            _add(m, "raster", 0.0, 0.0)
            _add(m, "points", 0.0, 0.0)
            m.graticule()
            m.draw_figure(theirs.figure_spec)
            assert m.layer_ids == ["points-1", "raster-1"]
            assert set(m._renderer.drawn) == {"points-1", "raster-1"}

    def test_a_map_the_caller_framed_keeps_its_frame(self):
        """`set_bounds` outlives a figure that is not framed itself."""
        with Map(crs=4326) as theirs, Map(crs=4326) as m:
            _add(theirs, "points", 100.0, 40.0)
            _add(m, "points", 0.0, 0.0)
            m.set_bounds((-10.0, -5.0, 120.0, 60.0))
            m.draw_figure(theirs.figure_spec)
            assert _view(m) == [-10.0, 120.0, -5.0, 60.0, 0.0]

    def test_a_ring_already_on_the_axes_keeps_its_frame(self, tmp_path):
        """A map drawn once inside a `set_boundary` ring goes on looking at the ring.

        Args:
            tmp_path: Where the map is saved, which is what puts the ring on the axes.
        """
        with Map(crs=4326) as theirs, Map(crs=4326) as m:
            _add(theirs, "points", 1.0, 1.0)
            _add(m, "points", 0.0, 0.0)
            m.set_boundary([(-5.0, -5.0), (5.0, -5.0), (5.0, 5.0), (-5.0, 5.0)])
            m.save(tmp_path / "ring.png")
            before = _view(m)
            m.draw_figure(theirs.figure_spec)
            assert _view(m) == before

    def test_a_figure_that_takes_nothing_off_leaves_the_limits_alone(self):
        """The map's own figure does not move limits the caller set on the axes."""
        with Map(crs=4326) as m:
            _add(m, "points", 0.0, 0.0)
            m.ax.set(xlim=(-20.0, 20.0), ylim=(-10.0, 10.0))
            m.draw_figure(m.figure_spec)
            assert _view(m) == [-20.0, 20.0, -10.0, 10.0, 0.0]


#: The start of the refusal a layer gets when the figure's layers are placed the other way.
MIXED = "one axes has one pair of data coordinates"


class TestThePlacementsFollowTheLayersShown:
    """A bare array is placed at its indices and all else in the display CRS, and one axes holds one of them."""

    def test_an_array_the_figure_leaves_out_frees_the_axes(self):
        """A map of an array, drawn over with a georeferenced figure, takes georeferenced layers.

        Test scenario:
            The array's claim on the coordinates outlived it, and the next builder was refused over
            `(grid)`, a layer that was no longer on the map.
        """
        with Map(crs=4326) as theirs, Map(crs=4326) as m:
            theirs.field(_raster(), name="dem")
            m.field(np.arange(12.0).reshape(3, 4), name="grid")
            m.draw_figure(theirs.figure_spec)
            m.points(_wells(), name="wells")
            assert m.layer_ids == ["dem", "wells"]

    def test_an_array_replaced_under_its_own_id_frees_the_axes(self):
        """The same when both layers are `raster-1`, so the id stays and the layer does not."""
        with Map(crs=4326) as theirs, Map(crs=4326) as m:
            theirs.field(_raster())
            m.field(np.arange(12.0).reshape(3, 4))
            m.draw_figure(theirs.figure_spec)
            m.points(_wells(), name="wells")
            assert m.layer_ids == ["raster-1", "wells"]

    @pytest.mark.parametrize(
        "own",
        [None, _raster(), np.arange(6.0).reshape(2, 3)],
        ids=["an-empty-map", "a-georeferenced-layer", "another-array"],
    )
    def test_an_array_a_figure_brings_claims_the_axes(self, own):
        """A georeferenced layer is refused on top of an array, however the array got there.

        Args:
            own: What the map draws before the figure, or `None` for nothing.

        Test scenario:
            A builder that draws an array refuses what cannot share its axes. One that arrived in a figure
            was recorded nowhere, or was filed under the placement of the layer whose id it took.
        """
        with Map(crs=4326) as theirs, Map(crs=4326) as m:
            theirs.field(np.arange(12.0).reshape(3, 4))
            if own is not None:
                m.field(own)
            m.draw_figure(theirs.figure_spec)
            wells = _wells()
            with pytest.raises(ValueError, match=MIXED):
                m.points(wells, name="wells")
            assert m.layer_ids == ["raster-1"]

    def test_the_maps_own_array_keeps_the_axes(self):
        """Redrawing the map's own figure does not free coordinates that are still in use."""
        with Map(crs=4326) as m:
            m.field(np.arange(12.0).reshape(3, 4), name="grid")
            m.draw_figure(m.figure_spec)
            wells = _wells()
            with pytest.raises(ValueError, match=MIXED):
                m.points(wells, name="wells")

    def test_a_layer_without_a_source_is_in_the_display_crs(self):
        """A label a figure brings is placed on the map, so an array cannot join it."""
        with Map(crs=4326) as theirs, Map(crs=4326) as m:
            theirs.text(1.0, 1.0, "here", name="lab")
            m.draw_figure(theirs.figure_spec)
            grid = np.arange(12.0).reshape(3, 4)
            with pytest.raises(ValueError, match=MIXED):
                m.field(grid)

    def test_a_callers_artist_makes_no_claim(self):
        """A custom layer a figure brings is in the caller's coordinates, as one added here is.

        Test scenario:
            The artist is another map's, so the layer is described and skipped. Nothing says where it is
            placed, and an array is accepted beside it.
        """
        with Map(crs=4326) as theirs, Map(crs=4326) as m:
            theirs.add_layer(theirs.ax.add_artist(Text(0.5, 0.5, "x")), name="note")
            m.draw_figure(theirs.figure_spec)
            m.field(np.arange(12.0).reshape(3, 4), name="grid")
            assert m.layer_ids == ["note", "grid"]

    def test_a_refused_figure_leaves_the_claims_as_they_were(self):
        """The array stays on the map when the figure is refused, and so does its claim."""
        with Map(crs=4326) as theirs, Map(crs=4326) as m:
            theirs.field(_raster(), name="grid").field(_raster(), name="top")
            m.field(np.arange(12.0).reshape(3, 4), name="grid")
            claims = dict(m._layer_placements)
            refused = _refused(theirs.figure_spec)
            with pytest.raises(KeyError, match="does not draw 'terrain' layers"):
                m.draw_figure(refused)
            assert m._layer_placements == claims
            wells = _wells()
            with pytest.raises(ValueError, match=MIXED):
                m.points(wells, name="wells")
