"""What a viewer chooses changes what they see, and not the map."""

import numpy as np
import pytest

hv = pytest.importorskip("holoviews")
pn = pytest.importorskip("panel")
gpd = pytest.importorskip("geopandas")
pd = gpd.pd

from loguru import logger  # noqa: E402
from pyramids.feature import FeatureCollection  # noqa: E402

from digitalearth.base.capabilities import CapabilityError  # noqa: E402
from digitalearth.base.rowfilter import (  # noqa: E402
    CategoryFilter,
    RangeFilter,
    TextFilter,
)
from digitalearth.interactive import (  # noqa: E402
    CategoryControl,
    ColumnControl,
    GroundRadius,
    InteractiveMap,
    RangeControl,
    SearchControl,
)


@pytest.fixture
def frame():
    """Four wells with a number, two censuses, a kind, a name and a date."""
    return FeatureCollection(
        gpd.GeoDataFrame(
            {
                "depth": [5, 10, 20, 40],
                "old": [1.0, 2.0, 3.0, 4.0],
                "new": [10.0, 20.0, 30.0, 40.0],
                "kind": ["oil", "gas", "oil", "salt"],
                "name": ["Alpha", "Beta", "Gamma", "Alpha two"],
                "seen": pd.date_range("2024-01-01", periods=4, freq="D"),
            },
            geometry=gpd.points_from_xy([0, 1, 2, 3], [0, 1, 2, 3]),
            crs=3857,
        )
    )


@pytest.fixture
def wells(frame):
    """A map of them, coloured by the first census."""
    return InteractiveMap().points(frame, column="old", name="wells")


def _shown(view):
    """Return the depth of the wells a composed view shows."""
    element = view if isinstance(view, hv.Points) else next(iter(view))
    return sorted(int(depth) for depth in element.data["depth"])


def _view(app):
    """Return what the dashboard's map pane draws now, and its widgets by name."""
    pane = next(p for p in app.select(pn.param.ParamFunction))
    return pane.eval(pane.object), {w.name: w for w in app.select(pn.widgets.Widget)}


def _slide(slider, value):
    """Move a slider and let it go, as a hand does; Panel sets the second half itself."""
    with pn.param.param.edit_constant(slider):
        slider.param.update(value=value, value_throttled=value)


class TestFilter:
    """`filter` is part of the layer's description."""

    def test_only_the_matching_rows_are_drawn(self, wells):
        """The layer keeps its id, and the figure carries the filter."""
        wells.filter("wells", RangeFilter("depth", low=10))
        assert _shown(wells.layers[0]) == [10, 20, 40]
        assert wells.get_layer("wells").filter == (">=", ("get", "depth"), 10)

    def test_an_expression_does_the_same_and_none_clears_it(self, wells):
        """As the web backend takes it."""
        wells.filter("wells", ["==", ["get", "kind"], "gas"])
        assert _shown(wells.layers[0]) == [10]
        wells.filter("wells", None)
        assert len(_shown(wells.layers[0])) == 4

    def test_no_row_left_draws_an_empty_layer(self, wells):
        """And the figure can still be shown."""
        wells.filter("wells", RangeFilter("depth", low=999))
        assert len(wells.layers[0]) == 0
        assert hv.render(wells.render())

    @pytest.mark.parametrize(
        "draw",
        [
            lambda m, f: m.points(f, name="w"),
            lambda m, f: m.points(f, column="old", scheme="quantiles", name="w"),
            lambda m, f: m.points(f, size=GroundRadius(500), name="w"),
            lambda m, f: m.labels(f, "name", priority="old", name="w"),
            lambda m, f: m.tracks(f, "kind", name="w"),
        ],
    )
    def test_a_search_that_finds_nothing_is_no_error(self, frame, draw):
        """However the layer is drawn; its text columns too."""
        m = draw(InteractiveMap(), frame).filter("w", TextFilter("name", "zzz"))
        assert len(m.layers[0]) == 0
        assert hv.render(m.render())

    def test_a_filtered_track_has_a_gap(self, frame):
        """It does not jump from one kept position to the next."""
        frame["ship"] = "one"
        m = InteractiveMap().tracks(frame, "ship", name="w")
        assert len(m.layers[0]) == 3
        m.filter("w", CategoryFilter("depth", (5, 10, 40)))
        assert m.layers[0].dframe()[["x0", "x1"]].to_numpy().tolist() == [[0, 1]]

    @pytest.mark.parametrize("values", [np.nan, 3.0])
    def test_a_column_without_a_range_can_be_filtered(self, frame, values):
        """All of it missing, or one value throughout."""
        frame["old"] = values
        m = InteractiveMap().points(frame, column="old", name="w")
        m.filter("w", RangeFilter("depth", high=10))
        assert _shown(m.layers[0]) == [5, 10]

    @pytest.mark.parametrize("draw", ["points", "tracks"])
    def test_a_filter_does_not_change_the_colours(self, frame, draw):
        """The ramp still runs over every row."""
        frame["ship"] = "one"
        m = InteractiveMap()
        if draw == "points":
            m.points(frame, column="old", name="w")
        else:
            m.tracks(frame, "ship", color="old", name="w")
        m.filter("w", RangeFilter("depth", high=10))
        plot = hv.Store.lookup_options("bokeh", m.layers[0], "plot").kwargs
        assert plot["clim"] == (1.0, 4.0)

    def test_a_refused_filter_leaves_the_map_as_it_was(self, wells):
        """An expression it cannot read, and a column there is not."""
        before = wells.layers[0]
        with pytest.raises(ValueError, match="cannot read"):
            wells.filter("wells", ["has", "depth"])
        with pytest.raises(KeyError, match="deep"):
            wells.filter("wells", ["==", ["get", "deep"], 1])
        assert wells.layers[0] is before
        assert wells.get_layer("wells").filter is None

    def test_a_raster_has_no_rows(self, dataset):
        """So it is refused by name."""
        m = InteractiveMap().field(dataset, name="dem")
        rows = RangeFilter("value", 1)
        with pytest.raises(CapabilityError, match="'dem'"):
            m.filter("dem", rows)


class TestDashboardFilters:
    """A widget shows some of the rows."""

    def test_a_range_a_category_and_a_search_add_up(self, wells):
        """Each narrows what the others leave; the map keeps all its rows."""
        app = wells.dashboard(
            widgets=[
                RangeControl("wells", "depth", label="Depth"),
                CategoryControl("wells", "kind"),
                SearchControl("wells", "name"),
            ]
        )
        view, widgets = _view(app)
        assert _shown(view) == [5, 10, 20, 40]
        _slide(widgets["Depth"], (5, 20))
        assert _shown(_view(app)[0]) == [5, 10, 20]
        widgets["kind"].value = ["oil"]
        assert _shown(_view(app)[0]) == [5, 20]
        widgets["name"].value = "ALPHA"
        assert _shown(_view(app)[0]) == [5]
        assert len(_shown(wells.layers[0])) == 4

    def test_a_layer_the_map_hides_stays_hidden(self, frame):
        """Also when its slider moves."""
        m = InteractiveMap().points(frame, name="wells", visible=False)
        app = m.dashboard(widgets=[RangeControl("wells", "depth")])
        _, widgets = _view(app)
        _slide(widgets["depth"], (5, 10))
        assert not any(r.visible for r in hv.render(_view(app)[0]).renderers)

    def test_a_date_can_be_a_category(self, wells):
        """The day ticked is the day shown."""
        app = wells.dashboard(widgets=[CategoryControl("wells", "seen")])
        _, widgets = _view(app)
        widgets["seen"].value = [widgets["seen"].options[1]]
        assert _shown(_view(app)[0]) == [10]

    def test_a_filter_of_the_maps_own_still_holds(self, wells):
        """The viewer chooses among what the author shows."""
        wells.filter("wells", CategoryFilter("kind", ("oil",)))
        app = wells.dashboard(widgets=[RangeControl("wells", "depth")])
        _, widgets = _view(app)
        _slide(widgets["depth"], (10, 40))
        assert _shown(_view(app)[0]) == [20]

    @pytest.mark.parametrize(
        "column, widget",
        [
            ("depth", "IntRangeSlider"),
            ("old", "RangeSlider"),
            ("seen", "DatetimeRangeSlider"),
        ],
    )
    def test_the_slider_fits_the_column(self, wells, column, widget):
        """Whole numbers, numbers and dates, from the first value to the last."""
        app = wells.dashboard(widgets=[RangeControl("wells", column)])
        view, widgets = _view(app)
        assert type(widgets[column]).__name__ == widget
        assert _shown(view) == [5, 10, 20, 40]

    def test_a_row_without_a_value_is_shown_until_the_slider_moves(self, frame):
        """An untouched slider hides nothing."""
        frame.loc[0, "old"] = np.nan
        m = InteractiveMap().points(frame, name="wells")
        app = m.dashboard(widgets=[RangeControl("wells", "old")])
        view, widgets = _view(app)
        assert _shown(view) == [5, 10, 20, 40]
        _slide(widgets["old"], (2.0, 3.0))
        assert _shown(_view(app)[0]) == [10, 20]
        _slide(widgets["old"], (2.0, 4.0))
        assert _shown(_view(app)[0]) == [5, 10, 20, 40]

    def test_one_value_throughout_leaves_nothing_to_slide(self, frame):
        """The value is shown instead."""
        frame["depth"] = 7
        m = InteractiveMap().points(frame, name="wells")
        view, _ = _view(m.dashboard(widgets=[RangeControl("wells", "depth")]))
        assert _shown(view) == [7, 7, 7, 7]

    def test_the_opacity_slider_keeps_a_filtered_layers_colours(self, dataset, frame):
        """The style of a layer drawn for the viewer is its own, not the map's last one."""
        m = InteractiveMap().field(dataset, cmap="magma").points(frame, name="wells")
        app = m.dashboard(widgets=["alpha", RangeControl("wells", "depth")])
        _, widgets = _view(app)
        _slide(widgets["depth"], (5, 10))
        widgets["Opacity"].value = 0.4
        image = next(iter(_view(app)[0]))
        style = hv.Store.lookup_options("bokeh", image, "style").kwargs
        assert (style["cmap"], style["alpha"]) == ("magma", 0.4)

    def test_a_choice_made_again_is_not_drawn_again(self, wells, monkeypatch):
        """Nor kept for ever."""
        monkeypatch.setattr(
            "digitalearth.interactive.app.dashboard._RENDER_CACHE_MAX", 2
        )
        app = wells.dashboard(widgets=[RangeControl("wells", "depth")])
        _, widgets = _view(app)
        drawn = []
        real = wells._renderer.draw_variant
        monkeypatch.setattr(
            wells._renderer, "draw_variant", lambda *a: drawn.append(1) or real(*a)
        )
        for high in (10, 20, 10, 20, 30, 35):
            _slide(widgets["depth"], (5, high))
            _view(app)
        assert len(drawn) < 6
        assert len(wells._variants) <= 2


class TestColumnControl:
    """A widget colours the layer by another column."""

    def _colours(self, view):
        """Return the column and the limits a view's points are coloured by."""
        element = next(iter(view)) if isinstance(view, hv.Overlay) else view
        style = hv.Store.lookup_options("bokeh", element, "style").kwargs
        plot = hv.Store.lookup_options("bokeh", element, "plot").kwargs
        limits = plot.get("clim")
        return style["color"], None if limits is None else tuple(limits)

    def test_the_layer_is_coloured_by_the_chosen_column(self, wells):
        """On one scale over both, so a colour keeps its meaning."""
        app = wells.dashboard(widgets=[ColumnControl("wells", ("old", "new"))])
        view, widgets = _view(app)
        assert self._colours(view) == ("old", (1.0, 40.0))
        select = widgets["Colour by"]
        select.value = select.options["new"]
        assert self._colours(_view(app)[0]) == ("new", (1.0, 40.0))
        assert hv.render(_view(app)[0])

    def test_each_column_may_have_a_scale_of_its_own(self, wells):
        """Then the limits are left to be measured."""
        app = wells.dashboard(
            widgets=[ColumnControl("wells", ["old", "new"], shared=False)]
        )
        assert self._colours(_view(app)[0]) == ("old", None)

    def test_classes_are_cut_once_for_all_the_columns(self, frame):
        """The same edges for each."""
        m = InteractiveMap().points(
            frame, column="old", scheme="equal_interval", k=3, name="wells"
        )
        app = m.dashboard(widgets=[ColumnControl("wells", ("old", "new"))])
        _, widgets = _view(app)
        edges = {request.scheme for request in widgets["Colour by"].options.values()}
        assert edges == {(1.0, 14.0, 27.0, 40.0)}

    def test_circles_and_tracks_take_another_column_too(self, frame):
        """Whatever draws them."""
        frame["ship"] = "one"
        circles = InteractiveMap().points(
            frame, column="old", size=GroundRadius(500), name="w"
        )
        ships = InteractiveMap().tracks(frame, "ship", color="old", name="w")
        for m in (circles, ships):
            app = m.dashboard(widgets=[ColumnControl("w", ("old", "new"))])
            _, widgets = _view(app)
            select = widgets["Colour by"]
            select.value = select.options["new"]
            assert self._colours(_view(app)[0]) == ("new", (1.0, 40.0))

    @pytest.mark.parametrize("shared", [True, False])
    def test_a_column_with_fewer_classes_is_drawn(self, frame, shared):
        """Repeated values leave fewer quantiles than were asked for."""
        frame["ties"] = [1.0, 1.0, 1.0, 2.0]
        m = InteractiveMap().points(
            frame, column="old", scheme="quantiles", k=4, cmap="magma", name="wells"
        )
        control = ColumnControl("wells", ("old", "ties"), shared=shared)
        app = m.dashboard(widgets=[control])
        _, widgets = _view(app)
        select = widgets["Colour by"]
        select.value = select.options["ties"]
        assert self._colours(_view(app)[0])[0] == "ties"

    def test_the_callers_palette_is_kept(self, frame):
        """A category has the same colour on the map and in its dashboard."""
        m = InteractiveMap().points(
            frame, column="kind", scheme="categorical", cmap="Set1", name="wells"
        )
        app = m.dashboard(widgets=[ColumnControl("wells", ("kind", "name"))])

        def palette(element):
            """Return an element's colours."""
            return hv.Store.lookup_options("bokeh", element, "style").kwargs["cmap"]

        assert palette(_view(app)[0]) == palette(m.layers[0])

    def test_a_category_layer_switches_to_other_categories(self, frame):
        """Each column's values get their own colours."""
        m = InteractiveMap().points(
            frame, column="kind", scheme="categorical", name="wells"
        )
        app = m.dashboard(widgets=[ColumnControl("wells", ("kind", "name"))])
        _, widgets = _view(app)
        select = widgets["Colour by"]
        select.value = select.options["name"]
        element = _view(app)[0]
        cmap = hv.Store.lookup_options("bokeh", element, "style").kwargs["cmap"]
        assert "Alpha two" in cmap

    def test_the_callers_own_style_stays(self, frame):
        """Only what colours the layer is replaced."""
        m = InteractiveMap().points(frame, column="old", name="wells", marker="square")
        app = m.dashboard(widgets=[ColumnControl("wells", ("new",))])
        view = _view(app)[0]
        element = view if isinstance(view, hv.Points) else next(iter(view))
        style = hv.Store.lookup_options("bokeh", element, "style").kwargs
        assert (style["color"], style["marker"]) == ("new", "square")


class TestRefusals:
    """What cannot be a widget is said so when the dashboard is built."""

    @pytest.mark.parametrize(
        "control, error, named",
        [
            (RangeControl("wells", "kind"), ValueError, "neither numbers nor dates"),
            (RangeControl("wells", "deep"), KeyError, "depth"),
            (SearchControl("nowhere", "name"), KeyError, "wells"),
        ],
    )
    def test_a_control_that_does_not_fit_its_layer(self, wells, control, error, named):
        """The message says what there is instead."""
        with pytest.raises(error, match=named):
            wells.dashboard(widgets=[control])

    def test_a_layer_without_a_table(self, dataset):
        """A raster has no column to choose by."""
        m = InteractiveMap().field(dataset, name="dem")
        control = CategoryControl("dem", "kind")
        with pytest.raises(ValueError, match="draws no table"):
            m.dashboard(widgets=[control])

    @pytest.mark.parametrize(
        "draw, columns, named",
        [
            (lambda m, f: m.points(f, name="w"), ("old", "kind"), "'kind'"),
            (lambda m, f: m.labels(f, "name", name="w"), ("old",), "not coloured"),
        ],
    )
    def test_a_column_or_a_layer_that_takes_no_ramp(self, frame, draw, columns, named):
        """Words on a ramp, and labels."""
        m, control = draw(InteractiveMap(), frame), ColumnControl("w", columns)
        with pytest.raises(ValueError, match=named):
            m.dashboard(widgets=[control])

    def test_an_empty_column(self, frame):
        """Nothing to slide between."""
        frame["old"] = np.nan
        m = InteractiveMap().points(frame, name="wells")
        control = RangeControl("wells", "old")
        with pytest.raises(ValueError, match="holds no value"):
            m.dashboard(widgets=[control])

    def test_two_widgets_for_one_thing(self, wells):
        """They would undo each other."""
        with pytest.raises(ValueError, match="twice"):
            wells.dashboard(widgets=["alpha", "alpha"])

    @pytest.mark.parametrize("columns", ["old", []])
    def test_a_list_of_columns_is_needed(self, columns):
        """A name alone would be read letter by letter."""
        with pytest.raises(ValueError, match="list of columns"):
            ColumnControl("wells", columns)

    def test_a_saved_page_says_the_widgets_need_a_server(self, wells, tmp_path):
        """Panel can bake a few states into a page, not a filter."""
        messages = []
        sink = logger.add(messages.append, level="WARNING", format="{message}")
        try:
            wells.save_app(
                tmp_path / "app.html", widgets=[RangeControl("wells", "depth")]
            )
        finally:
            logger.remove(sink)
        assert any("no server" in text for text in messages)
