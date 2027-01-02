"""Drawing a figure into a map that already draws something.

`draw_figure` replaced the map's sources with the figure's before it read what the map drew. The layers the
map already had then named sources that were gone, so the call raised `layer 'mine' reads source 'mine', which
is not in the figure`, and so did every later read of `figure_spec`. A layer both held under one id was
compared with its own new data and was not drawn again.

The figure the map draws is now read first, and a figure that cannot be drawn leaves the map as it was.
"""

import pytest

pytest.importorskip("maplibre")

from dataclasses import replace  # noqa: E402

import geopandas as gpd  # noqa: E402
from shapely.geometry import Point  # noqa: E402

from digitalearth.base.spec import Bounds, LayerSpec, Viewport  # noqa: E402
from digitalearth.web import WebMap  # noqa: E402


def _points(count: int, start: float = 0.0) -> gpd.GeoDataFrame:
    """Return point features on a diagonal.

    Args:
        count: How many points to make.
        start: The longitude and latitude of the first one.

    Returns:
        A GeoDataFrame in EPSG:4326.
    """
    return gpd.GeoDataFrame(
        {"pop": [float(index) for index in range(count)]},
        geometry=[Point(start + index, start + index) for index in range(count)],
        crs=4326,
    )


def _theirs() -> WebMap:
    """Return the map whose figure is drawn into another.

    Returns:
        A map with three points named `theirs`, a title and a navigation control.
    """
    return (
        WebMap()
        .points(_points(3, 10.0), name="theirs")
        .set_title("Theirs")
        .navigation()
    )


def _mine() -> WebMap:
    """Return the map a figure is drawn into.

    Returns:
        A map with two points named `mine`, a title and a scale bar.
    """
    return WebMap().points(_points(2), name="mine").set_title("Mine").scale_bar()


def _page(web_map: WebMap) -> list:
    """Return what the page is built from, in draw order.

    Args:
        web_map: The map to read.

    Returns:
        The id of each described layer; a control's own function stands for itself.
    """
    return [getattr(entry, "id", entry) for entry in web_map.layers]


def _state(web_map: WebMap) -> dict:
    """Return what a map draws and describes, for a comparison before and after a call.

    Args:
        web_map: The map to read.

    Returns:
        The figure, what the renderer holds, what the page is built from and the extent the map frames on.
    """
    return {
        "figure": web_map.figure_spec,
        "drawn": sorted(web_map._renderer.drawn),
        "page": _page(web_map),
        "extent": web_map._data_bounds,
    }


class TestAFigureDrawnIntoAnEmptyMap:
    """What `draw_figure` did for an empty map is what it still does."""

    def test_the_layers_title_and_controls_arrive(self):
        """An empty map takes the figure's layers, its title and its controls."""
        web_map = WebMap().draw_figure(_theirs().figure_spec)
        panel = web_map.figure_spec.panels[0]
        assert web_map.layer_ids == ["theirs"]
        assert panel.title == "Theirs"
        assert [item.kind for item in panel.furniture] == ["navigation"]
        assert _page(web_map) == ["theirs"]

    def test_a_kind_the_backend_does_not_draw_is_refused_by_name(self):
        """The refusal is the drawer table's own sentence."""
        figure = _theirs().figure_spec
        undrawable = replace(
            figure, layers=figure.layers.add(LayerSpec("bad", "volume"))
        )
        web_map = WebMap()
        with pytest.raises(
            KeyError, match="the web tier does not draw 'volume' layers"
        ):
            web_map.draw_figure(undrawable)


class TestAFigureDrawnOverLayers:
    """A map that already draws something is brought to the figure."""

    def test_the_map_draws_the_figure_and_stays_readable(self):
        """The layer the map had goes, and the figure's layer is drawn and described.

        Test scenario:
            Before the fix the call raised `layer 'mine' reads source 'mine', which is not in the figure;
            sources are []`, and so did `figure_spec` afterwards.
        """
        web_map = _mine().draw_figure(_theirs().figure_spec)
        figure = web_map.figure_spec
        assert web_map.layer_ids == ["theirs"]
        assert sorted(figure.sources) == ["theirs"]
        assert sorted(web_map._renderer.drawn) == ["theirs"]
        assert [entry for entry in _page(web_map) if isinstance(entry, str)] == [
            "theirs"
        ]
        assert figure.panels[0].title == "Theirs"
        assert [item.kind for item in figure.panels[0].furniture] == ["navigation"]

    def test_a_layer_under_the_same_id_is_drawn_from_the_figures_data(self):
        """Two maps name a layer `same` and describe it alike; the figure's data is what is drawn.

        Test scenario:
            Before the fix the description named the figure's three points and the page still drew the
            map's own two.
        """
        theirs = WebMap().points(_points(3, 10.0), name="same")
        web_map = WebMap().points(_points(2), name="same")
        assert theirs.get_layer("same") == web_map.get_layer("same")
        web_map.draw_figure(theirs.figure_spec)
        assert len(web_map.figure_spec.sources["same"].open()) == 3
        assert len(web_map._renderer.drawn["same"].source_spec) == 3


class TestAFigureThatCannotBeDrawn:
    """A refused figure leaves the map drawing and describing what it did."""

    def test_the_map_is_left_as_it_was(self):
        """The first layer of the figure is drawn before the second is refused, and both are taken back.

        Test scenario:
            Before the fix `figure_spec` raised after the refusal, because the map's sources were already the
            figure's.
        """
        figure = _theirs().figure_spec
        undrawable = replace(
            figure, layers=figure.layers.add(LayerSpec("bad", "volume"))
        )
        web_map = _mine()
        was = _state(web_map)
        with pytest.raises(KeyError, match="does not draw 'volume' layers"):
            web_map.draw_figure(undrawable)
        assert _state(web_map) == was
        assert web_map.layer_ids == ["mine"]
        assert web_map.figure_spec.panels[0].title == "Mine"

    def test_an_empty_map_is_left_empty(self):
        """Nothing of a refused figure stays behind on a map that drew nothing."""
        figure = _theirs().figure_spec
        undrawable = replace(
            figure, layers=figure.layers.add(LayerSpec("bad", "volume"))
        )
        web_map = WebMap()
        with pytest.raises(KeyError):
            web_map.draw_figure(undrawable)
        assert web_map.layer_ids == []
        assert web_map.figure_spec.panels[0].title is None
        assert web_map.figure_spec.panels[0].furniture == ()
        assert web_map._data_bounds is None

    def test_a_frame_that_cannot_be_placed_is_refused_before_anything_is_drawn(self):
        """A whole-world Mollweide frame has corners off the map, and is refused with the map untouched.

        Test scenario:
            Before the fix the figure's layers were drawn and described, and then the frame was refused.
        """
        figure = _theirs().figure_spec
        panel = figure.panels[0]
        world = Bounds(-2.0e7, -1.0e7, 2.0e7, 1.0e7, crs="ESRI:54009")
        view = Viewport("ESRI:54009", bounds=world)
        unplaced = replace(figure, panels=(replace(panel, view=view),))
        web_map = _mine()
        was = _state(web_map)
        with pytest.raises(ValueError, match="cannot be reprojected into 4326"):
            web_map.draw_figure(unplaced)
        assert _state(web_map) == was
