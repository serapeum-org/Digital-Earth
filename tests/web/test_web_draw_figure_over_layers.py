"""Drawing a figure into a map that already draws something.

`draw_figure` replaced the map's sources with the figure's before it read what the map drew. The layers the
map already had then named sources that were gone, so the call raised `layer 'mine' reads source 'mine', which
is not in the figure`, and so did every later read of `figure_spec`. A layer both held under one id was
compared with its own new data and was not drawn again.

The figure the map draws is now read first, and a figure that cannot be drawn leaves the map as it was.

A map also keeps things beside its layers, by the id of the layer they belong to: which layer `popup()` binds to,
the classes a colour key is drawn from, the steps of a time slider. `remove_layer` lets go of these with the layer,
and a figure drawn over the map did not, so they went on naming layers that were gone.
"""

import pytest

pytest.importorskip("maplibre")

from dataclasses import replace  # noqa: E402

import geopandas as gpd  # noqa: E402
import numpy as np  # noqa: E402
from pyramids.dataset import Dataset, GeoReference  # noqa: E402
from shapely.geometry import Point  # noqa: E402

from digitalearth.base.spec import Bounds, LayerSpec, Viewport  # noqa: E402
from digitalearth.web import VectorTileSource, WebMap  # noqa: E402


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


def _raster(highest: float, bands: int = 1) -> Dataset:
    """Return a 2 x 2 raster whose values run from 0 to `highest`.

    Args:
        highest: The largest value.
        bands: How many bands to make, all with the same values.

    Returns:
        A dataset in EPSG:4326.
    """
    values = np.linspace(0.0, highest, 4).reshape(2, 2)
    return Dataset.from_array(
        arr=values if bands == 1 else np.stack([values] * bands),
        geo_ref=GeoReference(geo=(10.0, 1.0, 0.0, 52.0, 0.0, -1.0), epsg=4326),
        no_data_value=-9999.0,
    )


def _popups(web_map: WebMap) -> list[str]:
    """Return the ids of the layers the rendered map answers a click on.

    Args:
        web_map: The map to render.

    Returns:
        The id each popup call sends to the page, in order.
    """
    calls = web_map.render()._message_queue
    return [arguments[0] for name, arguments in calls if name == "addPopup"]


def _bindings(web_map: WebMap) -> list[tuple[str, str]]:
    """Return the popups and tooltips the rendered map binds, and the layers they are bound to.

    Args:
        web_map: The map to render.

    Returns:
        The name of each call and the id it is sent for, in order.
    """
    calls = web_map.render()._message_queue
    return [
        (name, arguments[0])
        for name, arguments in calls
        if name in ("addPopup", "addTooltip")
    ]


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


def _same(name: str) -> WebMap:
    """Return another map with a layer under a name of the map a figure is drawn into.

    Args:
        name: The name of its points.

    Returns:
        A map with three points.
    """
    return WebMap().points(_points(3, 20.0), name=name)


def _tiles(layer: str, folder: str = "base") -> WebMap:
    """Return a map of one layer of a vector tile set.

    Args:
        layer: Which layer of the set to draw.
        folder: Which set to read it from.

    Returns:
        A map whose layer is named `tiles`. Nothing is read from the address.
    """
    return WebMap().vector_tiles(
        VectorTileSource(tiles=f"https://example.org/{folder}/{{z}}/{{x}}/{{y}}.pbf"),
        source_layer=layer,
        name="tiles",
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
        The figure, what the renderer holds, what the page is built from and the extent the map frames on, with
        everything that is kept beside the layers by their ids.
    """
    slider = web_map._temporal
    return {
        "figure": web_map.figure_spec,
        "drawn": sorted(web_map._renderer.drawn),
        "page": _page(web_map),
        "extent": web_map._data_bounds,
        "extents": dict(web_map._layer_extents),
        "last layer": web_map._last_layer_id,
        "classes": (web_map.last_breaks, web_map.last_legend, web_map.last_units),
        "keys": dict(web_map._legends),
        "panels": dict(web_map._panels),
        "slider": None if slider is None else {**slider},
    }


def _in_one_colour(web_map: WebMap) -> WebMap:
    """Replace the layer `wells` by one whose description says it has one colour.

    Args:
        web_map: The map.

    Returns:
        The map.
    """
    plain = WebMap().points(_points(3), name="wells", color="red").get_layer("wells")
    return web_map.replace_layer(plain)


#: Ways to paint the layer `wells` in one colour.
RECOLOURED = {
    "restyle": lambda m: m.restyle("wells", circle_color="#ff0000"),
    "replace_layer": _in_one_colour,
}

#: Ways to give a map back the colours of a figure it had.
PUT_BACK = {
    "replace_layer": lambda m, figure: m.replace_layer(figure.layers.get("wells")),
    "draw_figure": lambda m, figure: m.draw_figure(figure),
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

    def test_everything_kept_beside_the_layers_is_as_it_was(self):
        """The pointers, the keys and the slider are not moved for a figure that is refused.

        Test scenario:
            The map has a classified layer with a key and a popup, and a time slider. The figure drops all of
            them and holds a coloured raster, whose drawer files a key, before the layer that is refused.
        """
        web_map = (
            WebMap()
            .points(_points(3), name="mine", column="pop")
            .colorbar()
            .popup("pop")
            .timeslider(_points(2, 20.0), kdim="pop")
        )
        figure = WebMap().field(_raster(100.0), name="band").colorbar().figure_spec
        undrawable = replace(
            figure, layers=figure.layers.add(LayerSpec("bad", "volume"))
        )
        was = _state(web_map)
        with pytest.raises(KeyError, match="does not draw 'volume' layers"):
            web_map.draw_figure(undrawable)
        assert _state(web_map) == was

    def test_a_key_of_a_refused_raster_is_not_kept_for_the_next_one(self):
        """The next raster under that name is explained by its own values.

        Test scenario:
            A raster's drawer files a key for a layer that has none. Before the fix the key of the refused
            figure's `band` stayed, so the next figure's `band`, which runs to 300, was explained by 0 to 3.
        """
        first = WebMap().field(_raster(3.0), name="band").colorbar().figure_spec
        undrawable = replace(first, layers=first.layers.add(LayerSpec("bad", "volume")))
        web_map = WebMap()
        with pytest.raises(KeyError):
            web_map.draw_figure(undrawable)
        second = WebMap().field(_raster(300.0), name="band").colorbar().figure_spec
        web_map.draw_figure(second)
        assert web_map._legends["band"]["values"][-1] == 300.0


class TestWhatIsKeptBesideALayer:
    """What the map keeps by a layer's id goes with the layer when a figure takes it away."""

    def test_a_popup_is_bound_to_a_layer_that_is_on_the_map(self):
        """`popup()` with no layer named binds the layer `remove_layer` would have left it.

        Test scenario:
            Before the fix the page was sent `addPopup` for `mine`, which it no longer draws, so a click did
            nothing and nothing said so.
        """
        web_map = _mine().draw_figure(_theirs().figure_spec).popup("pop")
        assert _popups(web_map) == ["theirs"]

    def test_a_tooltip_is_bound_to_a_layer_that_is_on_the_map(self):
        """`tooltip()` takes the same layer as `popup()`."""
        web_map = _mine().draw_figure(_theirs().figure_spec).tooltip("pop")
        assert web_map.get_layer("theirs").symbology.encoding("tooltip") is not None

    def test_a_popup_asked_for_before_goes_with_its_layer(self):
        """A popup that was bound to a layer the figure dropped is not sent to the page."""
        web_map = _mine().popup("pop").draw_figure(_theirs().figure_spec)
        assert _popups(web_map) == []

    def test_a_popup_on_a_layer_the_figure_keeps_stays(self):
        """Drawing the map's own figure again leaves its popup bound."""
        web_map = _mine().popup("pop")
        web_map.draw_figure(web_map.figure_spec)
        assert _popups(web_map) == ["mine"]

    def test_a_popup_goes_with_the_data_of_a_layer_under_the_same_id(self):
        """Both maps draw a `circle-1`, and what was bound to the one is not sent for the other.

        Test scenario:
            The figure's points have a `flow` and no `pop`. Before the fix the page was sent both calls for
            them with a template that reads `pop`, so a click had nothing to show.
        """
        flows = _points(3, 10.0).rename(columns={"pop": "flow"})
        web_map = WebMap().points(_points(2)).popup("pop").tooltip("pop")
        web_map.draw_figure(WebMap().points(flows).figure_spec)
        assert web_map.layer_ids == ["circle-1"]
        assert _bindings(web_map) == []

    def test_only_the_popup_of_the_replaced_data_goes(self):
        """A figure that changes the data of one layer leaves what is bound to the others."""
        web_map = WebMap().points(_points(2), name="same").points(_points(2), name="b")
        web_map.popup("pop", layer=["same", "b"]).tooltip("pop", layer="b")
        figure = web_map.figure_spec
        sources = {**figure.sources, **_same("same").figure_spec.sources}
        web_map.draw_figure(replace(figure, sources=sources))
        assert _bindings(web_map) == [("addPopup", "b"), ("addTooltip", "b")]

    def test_a_popup_on_loose_points_goes_with_the_data_of_the_cluster(self):
        """The layer of a cluster's loose points is replaced with the cluster, whose id is the one compared."""
        web_map = WebMap().cluster(_points(3)).popup("pop")
        web_map.draw_figure(WebMap().cluster(_points(3, 10.0)).figure_spec)
        assert web_map.layer_ids == ["clusters-1"]
        assert _popups(web_map) == []

    @pytest.mark.parametrize(
        ("theirs", "bound"),
        [
            (("roads", "base"), ["tiles"]),
            (("rivers", "base"), []),
            (("roads", "other"), []),
        ],
        ids=["the-same", "another-layer", "another-set"],
    )
    def test_a_popup_on_vector_tiles_goes_with_the_tiles(self, theirs, bound):
        """Vector tiles have no source in the figure, so the tiles they are read from are compared.

        Args:
            theirs: The layer and the tile set the figure draws; the map draws `roads` of `base`.
            bound: The layers the page answers a click on afterwards.
        """
        web_map = _tiles("roads", "base").popup("class")
        web_map.draw_figure(_tiles(*theirs).figure_spec)
        assert _popups(web_map) == bound

    @pytest.mark.parametrize(
        "change",
        [
            lambda m: m.restyle("mine", circle_color="#ff0000"),
            lambda m: m.set_visible("mine", False),
            lambda m: m.move_layer("mine", 0),
            lambda m: m.set_data("mine", _points(3, 10.0)),
            lambda m: m.replace_layer(replace(m.get_layer("mine"), label="Mine")),
        ],
        ids=["restyle", "set_visible", "move_layer", "set_data", "replace_layer"],
    )
    def test_a_popup_stays_through_a_change_of_its_own_layer(self, change):
        """The layer that is drawn is still the one the popup was asked for.

        Args:
            change: Changes the layer `mine`.
        """
        web_map = WebMap().points(_points(2), name="mine").popup("pop")
        change(web_map.points(_points(2), name="above"))
        assert _popups(web_map) == ["mine"]

    def test_a_popup_goes_when_the_layer_is_pointed_at_the_data_of_another(self):
        """`replace_layer` can name another source, and the popup was not made for that one."""
        web_map = WebMap().points(_points(2), name="mine").popup("pop")
        web_map.points(_points(3, 10.0), name="other")
        web_map.replace_layer(replace(web_map.get_layer("mine"), source_id="other"))
        assert _popups(web_map) == []

    @pytest.mark.parametrize("stored", [False, True], ids=["in-memory", "on-disk"])
    def test_a_popup_stays_when_set_data_is_undone_and_done_again(
        self, stored, tmp_path
    ):
        """A figure of the map from before or after `set_data` draws the map's own layer.

        Args:
            stored: Whether the two tables are given as paths.
            tmp_path: Where they are written.

        Test scenario:
            The two figures name different data, as a figure of another map does.
        """
        tables = [_points(2), _points(3, 10.0)]
        if stored:
            paths = [str(tmp_path / f"{index}.geojson") for index in range(2)]
            for table, path in zip(tables, paths):
                table.to_file(path, driver="GeoJSON")
            tables = paths
        web_map = WebMap().points(tables[0], name="mine").popup("pop")
        first = web_map.figure_spec
        second = web_map.set_data("mine", tables[1]).figure_spec
        assert first.sources != second.sources
        assert _popups(web_map.draw_figure(first)) == ["mine"]
        assert _popups(web_map.draw_figure(second)) == ["mine"]
        assert _popups(web_map.draw_figure(_same("mine").figure_spec)) == []

    def test_a_figure_from_before_does_not_bring_a_popup_of_a_later_layer(self):
        """The data `set_data` gave a layer is not taken for that of a layer added later under its name.

        Test scenario:
            The first `mine` is removed after `set_data`, and another `mine` is given a popup. The figure
            from before draws the first `mine` again.
        """
        web_map = WebMap().points(_points(2), name="mine")
        before = web_map.set_data("mine", _points(3, 10.0)).figure_spec
        web_map.remove_layer("mine").points(_points(4), name="mine").popup("pop")
        assert _popups(web_map.draw_figure(before)) == []

    def test_the_default_layer_is_kept_while_it_is_on_the_map(self):
        """The layer drawn last stays the default when the figure still holds it, and is not the topmost one."""
        web_map = (
            WebMap().points(_points(2), name="top").points(_points(2), name="last")
        )
        web_map.move_layer("last", 0)
        web_map.draw_figure(web_map.figure_spec)
        assert web_map._last_layer_id == "last"

    def test_the_default_moves_to_the_layer_on_top(self):
        """With several layers left, the one drawn on top is the default, as after `remove_layer`."""
        figure = _theirs().points(_points(2), name="top").figure_spec
        web_map = _mine().draw_figure(figure).popup("pop")
        assert _popups(web_map) == ["top"]

    def test_a_map_of_deck_layers_is_given_no_default(self):
        """A deck.gl layer answers no click, so a map that draws nothing else has no default to move to."""
        web_map = WebMap().deck_scatter(_points(2), name="dots")
        web_map.draw_figure(web_map.figure_spec)
        with pytest.raises(ValueError, match="needs a clickable layer to bind to"):
            web_map.popup("pop")

    def test_a_map_left_with_no_layer_has_no_default(self):
        """A figure without layers leaves nothing to bind to, and the refusal says what to do."""
        web_map = _mine().draw_figure(WebMap().figure_spec)
        with pytest.raises(ValueError, match="needs a clickable layer to bind to"):
            web_map.popup("pop")

    def test_the_loose_points_of_a_cluster_go_with_the_cluster(self):
        """The default of a cluster is the layer of its loose points, which has an id of its own.

        Test scenario:
            `remove_layer` compared the default with the cluster's id only, so after the cluster was removed
            `popup()` was bound to `clusters-1-unclustered`, which the page did not draw.
        """
        web_map = WebMap().points(_points(2), name="wells").cluster(_points(3, 10.0))
        assert web_map._last_layer_id == "clusters-1-unclustered"
        web_map.remove_layer("clusters-1").popup("pop")
        assert _popups(web_map) == ["wells"]

    def test_a_popup_on_the_loose_points_goes_with_the_cluster(self):
        """A popup that was asked for before the cluster went is not sent for its loose points."""
        web_map = WebMap().points(_points(2), name="wells").cluster(_points(3, 10.0))
        web_map.popup("pop").remove_layer("clusters-1")
        assert _popups(web_map) == []

    def test_a_cluster_a_figure_keeps_is_still_the_default(self):
        """The loose points are on the page while the cluster is, so the default does not move."""
        web_map = WebMap().points(_points(2), name="wells").cluster(_points(3, 10.0))
        web_map.draw_figure(web_map.figure_spec).popup("pop")
        assert _popups(web_map) == ["clusters-1-unclustered"]

    def test_the_latest_classes_are_not_those_of_a_layer_that_is_gone(self):
        """With no classified layer on the map, `last_legend` and `last_breaks` describe nothing."""
        web_map = WebMap().points(_points(3), name="mine", column="pop")
        web_map.draw_figure(_theirs().figure_spec)
        assert web_map.last_legend is None
        assert web_map.last_breaks is None
        assert web_map._legends == {}

    def test_the_latest_classes_move_to_a_layer_the_figure_brought(self):
        """The raster the figure holds is the classified layer that is left, as after `remove_layer`."""
        web_map = WebMap().points(_points(3), name="mine", column="pop")
        web_map.draw_figure(WebMap().field(_raster(300.0), name="band").figure_spec)
        assert web_map.last_legend is web_map._legends["band"]
        assert web_map.last_breaks == [0.0, 75.0, 150.0, 225.0, 300.0]

    def test_the_latest_classes_move_to_the_topmost_classified_layer(self):
        """With several classified layers left, the one drawn on top is described."""
        theirs = WebMap().field(_raster(3.0), name="low")
        figure = theirs.field(_raster(300.0), name="high").figure_spec
        web_map = WebMap().points(_points(3), name="mine", column="pop")
        web_map.draw_figure(figure)
        assert web_map.last_legend is web_map._legends["high"]

    def test_the_latest_classes_stay_while_their_layer_is_on_the_map(self):
        """The layer classified last is still described after it was moved beneath the others."""
        web_map = WebMap().points(_points(3), name="first", column="pop")
        web_map.points(_points(3), name="last", column="pop", cmap="magma")
        latest = web_map.last_legend
        web_map.move_layer("last", 0).draw_figure(web_map.figure_spec)
        assert web_map.last_legend is latest

    def test_a_figure_drawn_into_an_empty_map_classifies_nothing(self):
        """Its raster can be explained by name, and no builder of this map has classified anything."""
        figure = WebMap().field(_raster(3.0), name="band").figure_spec
        web_map = WebMap().draw_figure(figure)
        assert web_map.last_legend is None
        assert web_map.last_breaks is None
        assert web_map.colorbar("band")._panels["legend"] is not None

    def test_an_unclassified_layer_added_next_is_given_no_key(self):
        """The classes of a layer that is gone are not filed under the layer that is built after it."""
        web_map = WebMap().points(_points(3), name="mine", column="pop")
        web_map.draw_figure(_theirs().figure_spec).points(_points(2), name="next")
        assert web_map._legends == {}

    def test_the_time_slider_goes_with_its_steps(self):
        """The slider of the series the figure replaced does not step through layers that are gone."""
        web_map = WebMap().timeslider(_points(3), kdim="pop")
        web_map.draw_figure(_theirs().figure_spec)
        assert web_map._temporal is None
        assert web_map._temporal_times() == []

    def test_the_time_slider_stays_with_its_steps(self):
        """Drawing the map's own figure again keeps the slider it has."""
        web_map = WebMap().timeslider(_points(3), kdim="pop")
        web_map.draw_figure(web_map.figure_spec)
        assert web_map._temporal_times() == [0.0, 1.0, 2.0]

    def test_an_object_of_the_callers_can_be_added_again(self):
        """A layer of the caller's own that the figure dropped is not on the map, so it may be added.

        Test scenario:
            Before the fix `add_layer` refused it as "already on the map as 'own'", and `remove_layer("own")`,
            which the message says to call, refused an id that is not there.
        """

        def own(widget: object) -> None:
            """Stand in for a layer the caller adds to the page."""

        web_map = WebMap().add_layer(own, name="own")
        web_map.draw_figure(_theirs().figure_spec).add_layer(own)
        assert len(web_map.layer_ids) == 2

    def test_an_object_that_is_on_the_map_is_still_refused(self):
        """One object is one layer on the page."""

        def own(widget: object) -> None:
            """Stand in for a layer the caller adds to the page."""

        web_map = WebMap().add_layer(own, name="own")
        with pytest.raises(ValueError, match="already on the map as 'own'"):
            web_map.add_layer(own)


class TestTheKeyOfALayerUnderTheSameId:
    """A colour key explains the colours that are drawn, and not those drawn before under the same id."""

    def test_a_raster_is_explained_by_its_own_values(self):
        """Both maps call their raster `same`; the key shows the range of the figure's.

        Test scenario:
            Before the fix the raster was drawn from 0 to 300 beside a key that read 0 to 3, and nothing said
            so.
        """
        theirs = WebMap().field(_raster(300.0), name="same").colorbar()
        web_map = WebMap().field(_raster(3.0), name="same").colorbar()
        web_map.draw_figure(theirs.figure_spec)
        assert web_map._panels["legend"] == theirs._panels["legend"]
        assert web_map.last_breaks == [0.0, 75.0, 150.0, 225.0, 300.0]

    def test_a_raster_in_other_colours_is_explained_by_them(self):
        """The values are the same and the colormap is not."""
        theirs = WebMap().field(_raster(3.0), name="same", cmap="magma").colorbar()
        web_map = WebMap().field(_raster(3.0), name="same", cmap="viridis").colorbar()
        web_map.draw_figure(theirs.figure_spec)
        assert web_map._panels["legend"] == theirs._panels["legend"]

    def test_another_band_of_the_same_range_is_explained_by_its_name(self):
        """The key is headed by the band that is drawn, whose values are those of the other one."""
        bands = _raster(3.0, bands=2)
        theirs = WebMap().field(bands, name="same", band=2).colorbar()
        web_map = WebMap().field(bands, name="same", band=1).colorbar()
        web_map.draw_figure(theirs.figure_spec)
        assert web_map._panels["legend"] == theirs._panels["legend"]

    @pytest.mark.parametrize(
        "build",
        [
            lambda m, cmap: m.cluster(_points(4), color_by="pop", cmap=cmap),
            lambda m, cmap: m.columns(_points(4), "pop", column="pop", cmap=cmap),
            lambda m, cmap: m.point_cloud(_points(4), value_column="pop", cmap=cmap),
            lambda m, cmap: m.density_contours(_points(4), cmap=cmap),
            lambda m, cmap: m.feature_charts(_points(4), ["pop"], colors=cmap),
        ],
        ids=["cluster", "columns", "point_cloud", "density_contours", "feature_charts"],
    )
    def test_each_way_of_recording_the_colours_is_compared(self, build):
        """A layer drawn in other colours over the same range loses its key, wherever the colours are recorded.

        Args:
            build: Adds the layer to a map in the colours of a colormap.

        Test scenario:
            The map's own figure, in the same colours, keeps the key. Only the colours differ in the other.
        """
        web_map = build(WebMap(), "viridis")
        (layer_id,) = web_map.layer_ids
        web_map.draw_figure(build(WebMap(), "viridis").figure_spec)
        assert list(web_map._legends) == [layer_id]
        web_map.draw_figure(build(WebMap(), "magma").figure_spec)
        assert web_map._legends == {}

    @pytest.mark.parametrize(
        "other",
        [
            {"column": "flow"},
            {"column": "pop", "cmap": "magma"},
            {"column": "pop", "scheme": "quantiles", "k": 2},
            {},
        ],
        ids=["column", "colormap", "classes", "one-colour"],
    )
    def test_features_are_not_explained_by_the_old_classes(self, other):
        """A figure that colours the layer otherwise is not drawn beside the key the map had.

        Args:
            other: How the figure colours the points that the map colours by `pop`.

        Test scenario:
            Before the fix the key of the map's own points stayed on the page beside the figure's.
        """
        wells = _points(4)
        wells["flow"] = wells["pop"] * 100
        theirs = WebMap().points(wells, name="same", **other)
        web_map = WebMap().points(wells, name="same", column="pop").colorbar()
        web_map.draw_figure(theirs.figure_spec)
        assert web_map._panels == {}
        assert web_map._legends == {}
        assert web_map.last_legend is None

    def test_a_layer_coloured_as_it_was_keeps_its_key(self):
        """A figure that changes the opacity alone leaves the key, whose colours are still drawn."""
        web_map = WebMap().points(_points(3), name="wells", column="pop").colorbar()
        figure, panels = web_map.figure_spec, dict(web_map._panels)
        web_map.restyle("wells", circle_opacity=0.25).draw_figure(figure)
        assert web_map._panels == panels

    def test_new_data_keeps_the_key_the_colours_are_read_from(self):
        """`set_data` colours the new data over the first data's range, which the key shows."""
        web_map = WebMap().field(_raster(3.0), name="band").colorbar()
        panels = dict(web_map._panels)
        web_map.set_data("band", _raster(300.0))
        assert web_map._panels == panels

    def test_a_layer_replaced_in_other_colours_loses_the_old_key(self):
        """`replace_layer` goes the same way: a raster described in `magma` is explained in `magma`."""
        theirs = WebMap().field(_raster(3.0), name="same", cmap="magma").colorbar()
        web_map = WebMap().field(_raster(3.0), name="same", cmap="viridis").colorbar()
        was = web_map.get_layer("same")
        look = theirs.get_layer("same").symbology
        web_map.replace_layer(replace(was, symbology=look))
        assert web_map._panels["legend"] == theirs._panels["legend"]
        assert web_map.last_legend is web_map._legends["same"]

    def test_a_layer_restyled_in_one_colour_loses_the_old_key(self):
        """`restyle` goes the same way: points painted red are not explained by the ramp they had."""
        web_map = WebMap().points(_points(3), name="wells", column="pop").colorbar()
        web_map.restyle("wells", circle_color="#ff0000")
        assert web_map._panels == {}
        assert web_map.last_legend is None

    @pytest.mark.parametrize("recolour", RECOLOURED.values(), ids=RECOLOURED)
    @pytest.mark.parametrize("put_back", PUT_BACK.values(), ids=PUT_BACK)
    def test_the_key_comes_back_with_the_colours_it_explains(self, recolour, put_back):
        """A layer painted in one colour has no key, and has its own again once it is coloured as before.

        Args:
            recolour: Paints the layer `wells` in one colour.
            put_back: Gives the map the figure it had before.

        Test scenario:
            Before the fix the layer was drawn and described as at first, its description asked for a key,
            and `legend()` raised that no classified layer had been added.
        """
        web_map = WebMap().points(_points(3), name="wells", column="pop").colorbar()
        figure, panels = web_map.figure_spec, dict(web_map._panels)
        legend, breaks = web_map.last_legend, web_map.last_breaks
        recolour(web_map)
        assert web_map._panels == {}
        with pytest.raises(ValueError, match="was not drawn with a classification"):
            web_map.legend(layer_id="wells")
        put_back(web_map, figure)
        assert web_map._panels == panels
        assert web_map.last_legend is legend
        assert web_map.last_breaks == breaks
        assert web_map.legend(layer_id="wells")._panels == panels

    def test_the_key_comes_back_with_the_paint_it_explains(self):
        """`restyle` can give the layer its colours back as well, one paint property at a time."""
        web_map = WebMap().points(_points(3), name="wells", column="pop").colorbar()
        panels = dict(web_map._panels)
        ramp = web_map.get_layer("wells").symbology.props["paint"]["circle-color"]
        web_map.restyle("wells", circle_color="#ff0000")
        web_map.restyle("wells", circle_color=ramp)
        assert web_map._panels == panels

    def test_the_key_does_not_come_back_with_other_colours(self):
        """A layer painted red and then given another colormap is drawn without the key of the first."""
        web_map = WebMap().points(_points(3), name="wells", column="pop").colorbar()
        other = WebMap().points(_points(3), name="wells", column="pop", cmap="magma")
        web_map.restyle("wells", circle_color="#ff0000")
        web_map.draw_figure(other.colorbar().figure_spec)
        assert web_map._panels == {}
        assert web_map._legends == {}

    def test_a_raster_gets_its_own_key_back_after_any_number_of_colormaps(self):
        """The key a builder filed says what the values are measured in, which a drawer does not know.

        Test scenario:
            The raster is drawn in two other colormaps, twice over. Each has a key its drawer filed.
        """
        web_map = WebMap().field(_raster(3.0), name="rain", units="mm").colorbar()
        first, panels = web_map.get_layer("rain"), dict(web_map._panels)
        assert "mm" in panels["legend"][0]
        for _ in range(2):
            for cmap in ("magma", "plasma"):
                look = WebMap().field(_raster(3.0), name="rain", cmap=cmap).colorbar()
                symbology = look.get_layer("rain").symbology
                web_map.replace_layer(replace(first, symbology=symbology))
                assert web_map._panels["legend"] == look._panels["legend"]
            web_map.replace_layer(first)
            assert web_map._panels == panels

    def test_a_refused_figure_does_not_bring_the_key_back(self):
        """A layer that stays red keeps going without a key, which still comes back with its colours."""
        web_map = WebMap().points(_points(3), name="wells", column="pop").colorbar()
        figure, panels = web_map.figure_spec, dict(web_map._panels)
        undrawable = replace(
            figure, layers=figure.layers.add(LayerSpec("bad", "volume"))
        )
        web_map.restyle("wells", circle_color="#ff0000")
        with pytest.raises(KeyError, match="does not draw 'volume' layers"):
            web_map.draw_figure(undrawable)
        assert web_map._legends == {}
        assert web_map.last_legend is None
        assert web_map.draw_figure(figure)._panels == panels

    def test_a_refused_figure_that_paints_the_layer_keeps_the_key(self):
        """The figure holds the layer in one colour, and a layer that is refused after it."""
        web_map = WebMap().points(_points(3), name="wells", column="pop").colorbar()
        red = web_map.figure_spec
        layer = red.layers.get("wells")
        paint = {**layer.symbology.props["paint"], "circle-color": "#ff0000"}
        plain = replace(layer, symbology=layer.symbology.with_props(paint=paint))
        layers = red.layers.replace(plain).add(LayerSpec("bad", "volume"))
        undrawable = replace(red, layers=layers)
        was = _state(web_map)
        with pytest.raises(KeyError, match="does not draw 'volume' layers"):
            web_map.draw_figure(undrawable)
        assert _state(web_map) == was

    def test_the_key_of_a_removed_layer_is_not_given_to_the_next_one(self):
        """A layer added under the name of a removed one is not explained by the key that one had."""
        web_map = WebMap().points(_points(3), name="wells", column="pop").colorbar()
        first = web_map.get_layer("wells")
        web_map.restyle("wells", circle_color="#ff0000").remove_layer("wells")
        web_map.points(_points(3, 10.0), name="wells").replace_layer(first)
        assert web_map._legends == {}
        assert web_map._panels == {}

    def test_the_topmost_of_the_keys_that_come_back_is_described(self):
        """With several keys back at once and none described, the one drawn on top is, as elsewhere."""
        web_map = WebMap().points(_points(3), name="low", column="pop")
        web_map.points(_points(3), name="high", column="pop", cmap="magma")
        figure = web_map.figure_spec
        for name in ("low", "high"):
            web_map.restyle(name, circle_color="#ff0000")
        assert web_map.last_legend is None
        web_map.draw_figure(figure)
        assert web_map.last_legend is web_map._legends["high"]

    def test_the_latest_classes_are_left_when_another_key_comes_back(self):
        """A key that comes back is described when none is, and does not replace the one that is."""
        web_map = WebMap().points(_points(3), name="first", column="pop")
        first = web_map.get_layer("first")
        web_map.points(_points(3), name="last", column="pop", cmap="magma")
        latest = web_map.last_legend
        web_map.restyle("first", circle_color="#ff0000").replace_layer(first)
        assert sorted(web_map._legends) == ["first", "last"]
        assert web_map.last_legend is latest
