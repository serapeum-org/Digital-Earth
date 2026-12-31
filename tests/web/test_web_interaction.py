"""Clicks, the live view, and reading a raster beneath a point.

The browser reports by writing two traits of the widget, so a test stands in for it by setting them. `TestMapEvents`
needs no engine; the rest `importorskip` maplibre.
"""

import numpy as np
import pytest

from digitalearth.web import WebMap
from digitalearth.web.interaction.events import MapEvents, view_from_state

STATE = {
    "center": {"lng": 4.9, "lat": 52.4},
    "zoom": 7.5,
    "bearing": 0,
    "pitch": 0,
    "bounds": {"_sw": {"lng": 3.0, "lat": 51.0}, "_ne": {"lng": 7.0, "lat": 54.0}},
}


class TestMapEvents:
    """Who is told, and what happens when one of them fails."""

    def test_everyone_waiting_is_told_once(self):
        """Subscribing twice does not call twice, and another event is not confused with this one."""
        events, seen = MapEvents(), []
        events.subscribe("click", seen.append)
        events.subscribe("click", seen.append)
        events.emit("click", 1)
        events.emit("view", 2)
        assert seen == [1]

    def test_a_failing_callback_is_logged_and_the_rest_are_told(self, warning_log):
        """There is no cell to show the error in, so it would otherwise vanish."""
        events, seen = MapEvents(), []

        def fail(_value):
            raise RuntimeError("broken callback")

        events.subscribe("click", fail)
        events.subscribe("click", seen.append)
        events.emit("click", 1)
        assert seen == [1]
        assert "broken callback" in "".join(warning_log)

    def test_a_callback_may_take_itself_off(self):
        """Telling the others goes on over the list as it was."""
        events, seen = MapEvents(), []

        def once(value):
            seen.append(value)
            events.unsubscribe(once)

        events.subscribe("click", once)
        events.subscribe("click", seen.append)
        events.emit("click", 1)
        events.emit("click", 2)
        assert seen == [1, 1, 2]

    def test_something_that_cannot_be_called_is_refused(self):
        """At the subscription, not at the first click."""
        events = MapEvents()
        with pytest.raises(TypeError, match="callable"):
            events.subscribe("click", "nope")


class TestViewFromState:
    """The browser's words for a view, as the value the package uses."""

    def test_the_view_is_read(self):
        """Center, zoom and bounds, in lon/lat."""
        view = view_from_state(STATE)
        assert (view.center, view.zoom, view.crs) == ((4.9, 52.4), 7.5, 4326)
        assert view.bounds.as_bbox() == [3.0, 51.0, 7.0, 54.0]

    @pytest.mark.parametrize(("west", "east"), [(-250, 250), (170, 190), (-190, -170)])
    def test_bounds_past_one_world_are_left_out(self, west, east):
        """They are not a rectangle in lon/lat, and the center still says where the view is."""
        corners = {"_sw": {"lng": west, "lat": -10}, "_ne": {"lng": east, "lat": 10}}
        view = view_from_state({**STATE, "bounds": corners})
        assert view.bounds is None
        assert view.center == (4.9, 52.4)

    def test_a_view_without_a_box_still_has_a_center(self):
        """The browser may report where it looks before it says how much it shows."""
        view = view_from_state({"center": STATE["center"], "zoom": 3})
        assert view.bounds is None
        assert view.center == (4.9, 52.4)

    @pytest.mark.parametrize("turns", [1, -1, 2])
    def test_a_view_of_a_repeated_world_is_the_same_view(self, turns):
        """The map counts on past the date line; the place is the one it was."""
        east = 360 * turns
        moved = {
            **STATE,
            "center": {"lng": 4.9 + east, "lat": 52.4},
            "bounds": {
                "_sw": {"lng": 3.0 + east, "lat": 51.0},
                "_ne": {"lng": 7.0 + east, "lat": 54.0},
            },
        }
        view = view_from_state(moved)
        assert view.center == pytest.approx((4.9, 52.4))
        assert view.bounds.as_bbox() == pytest.approx([3.0, 51.0, 7.0, 54.0])

    @pytest.mark.parametrize("state", [None, {}])
    def test_a_map_never_shown_has_no_view(self, state):
        """The widget's trait starts empty."""
        assert view_from_state(state) is None


@pytest.fixture
def shown():
    """Return a map and the callables that stand in for the browser."""
    pytest.importorskip("maplibre", reason="the web tier needs the web environment")
    web_map = WebMap()

    def click(lon, lat):
        web_map._widget.clicked = {"lng": lon, "lat": lat}

    def move(state):
        web_map._widget.view_state = state

    return web_map, click, move


class TestClicksAndViews:
    """The methods on the map."""

    def test_a_click_reaches_the_callback(self, shown):
        """Longitude first, as everywhere in the package."""
        web_map, click, _ = shown
        seen = []
        web_map.on_click(lambda lon, lat: seen.append((lon, lat))).render()
        click(4.9, 52.4)
        assert seen == [(4.9, 52.4)]

    def test_the_same_place_clicked_twice_is_two_clicks(self, shown):
        """The browser counts them, since a trait set to what it holds is not a change."""
        web_map, _, _ = shown
        seen = []
        web_map.on_click(lambda lon, lat: seen.append((lon, lat))).render()
        for count in (1, 2):
            web_map._widget.clicked = {"lng": 1.0, "lat": 2.0, "count": count}
        assert seen == [(1.0, 2.0), (1.0, 2.0)]

    @pytest.mark.parametrize(
        ("reported", "told"),
        [(186.0, -174.0), (-186.0, 174.0), (180.0, 180.0), (-180.0, -180.0)],
    )
    def test_a_click_on_a_repeated_world_names_the_place(self, shown, reported, told):
        """As the position under the cursor is named."""
        web_map, click, _ = shown
        seen = []
        web_map.on_click(lambda lon, lat: seen.append(lon)).render()
        click(reported, 7.0)
        assert seen == [told]

    def test_a_callback_outlives_the_widget(self, shown):
        """Displaying the map again builds a new widget, and either one still reports."""
        web_map, click, _ = shown
        seen = []
        web_map.render()
        first = web_map._widget
        web_map.on_click(lambda lon, lat: seen.append(lon)).render()
        click(1.0, 0.0)
        first.clicked = {"lng": 2.0, "lat": 0.0}
        assert seen == [1.0, 2.0]

    def test_a_move_reaches_the_callback_and_is_readable(self, shown):
        """The same view is handed over and answered."""
        web_map, _, move = shown
        seen = []
        web_map.on_view_change(seen.append).render()
        assert web_map.current_view() is None
        move(STATE)
        assert seen == [web_map.current_view()]
        assert seen[0].zoom == 7.5

    def test_the_built_view_is_left_alone(self, shown):
        """`viewport` keeps saying what the map was built to show."""
        web_map, _, move = shown
        before = web_map.viewport
        web_map.render()
        move(STATE)
        assert web_map.viewport == before

    def test_a_forgotten_callback_is_not_called(self, shown):
        """Forgetting it twice is a mistake worth naming."""
        web_map, click, _ = shown
        seen = []
        web_map.on_click(seen.append).forget_callback(seen.append).render()
        click(1.0, 1.0)
        assert seen == []
        with pytest.raises(ValueError, match="not calling"):
            web_map.forget_callback(seen.append)

    def test_a_map_with_a_time_slider_reports_too(self, shown):
        """What is displayed is then a box around the map, and the map inside it still reports."""
        import geopandas as gpd
        from shapely.geometry import Point

        steps = gpd.GeoDataFrame({"time": [1, 2]}, geometry=[Point(0, 0)] * 2, crs=4326)
        web_map, click, _ = shown
        seen = []
        web_map.timeslider(steps).on_click(lambda lon, lat: seen.append(lon)).render()
        click(3.0, 0.0)
        assert seen == [3.0]


@pytest.fixture
def raster():
    """Return a two-band raster over 0-4 E, 0-2 N: a ramp with one missing cell, and ten times it."""
    pytest.importorskip("maplibre", reason="the web tier needs the web environment")
    from pyramids.dataset import Dataset, GeoReference

    ramp = np.arange(8, dtype="float32").reshape(2, 4)
    ramp[1, 3] = -9999
    second = np.where(ramp == -9999, -9999, ramp * 10)
    return Dataset.from_array(
        arr=np.stack([ramp, second]).astype("float32"),
        geo_ref=GeoReference(geo=(0.0, 1.0, 0.0, 2.0, 0.0, -1.0), epsg=4326),
        no_data_value=-9999.0,
    )


class TestValueAt:
    """`value_at` reads the raster, not the picture."""

    def test_the_drawn_band_is_read(self, raster):
        """Bands are numbered from 1 here and from 0 in pyramids."""
        assert WebMap().field(raster).value_at(1.5, 1.5) == 1.0
        assert WebMap().field(raster, band=2).value_at(1.5, 1.5) == 10.0

    @pytest.mark.parametrize(
        "position", [(3.5, 0.5), (9.0, 9.0)], ids=["no data", "outside"]
    )
    def test_no_value_is_none(self, raster, position):
        """The raster's own marker never reaches the caller."""
        assert WebMap().field(raster).value_at(*position) is None

    def test_a_composite_answers_every_band(self, raster):
        """In the order it draws them."""
        web_map = WebMap().rgb_composite(raster, bands=(2, 1, 1), name="c")
        assert web_map.value_at(2.5, 1.5) == (20.0, 2.0, 2.0)

    def test_the_topmost_visible_raster_is_read(self, raster):
        """What is hidden is not what the viewer clicked."""
        web_map = WebMap().field(raster, name="a").field(raster, band=2, name="b")
        assert web_map.value_at(1.5, 1.5) == 10.0
        assert web_map.set_visible("b", False).value_at(1.5, 1.5) == 1.0
        assert web_map.value_at(1.5, 1.5, layer_id="b") == 10.0

    @pytest.mark.parametrize("turn", [0, 360, -360, 720])
    def test_the_same_place_a_turn_away_is_read(self, raster, turn):
        """The map draws the raster in every copy of the world it shows."""
        assert WebMap().field(raster).value_at(1.5 + turn, 1.5) == 1.0
        assert WebMap().field(raster).value_at(3.5 + turn, 0.5) is None

    def test_a_raster_counted_from_0_to_360_is_read(self):
        """Its own longitudes, and the ones a click is reported in."""
        pytest.importorskip("maplibre", reason="the web tier needs the web environment")
        from pyramids.dataset import Dataset, GeoReference

        world = Dataset.from_array(
            arr=np.arange(8, dtype="float32").reshape(2, 4),
            geo_ref=GeoReference(geo=(0.0, 90.0, 0.0, 90.0, 0.0, -90.0), epsg=4326),
            no_data_value=-9999.0,
        )
        web_map = WebMap().field(world)
        assert [web_map.value_at(lon, 45) for lon in (285, -75, 645)] == [3.0] * 3

    def test_a_projected_raster_is_read_where_it_is(self):
        """The position is in degrees and the raster in metres."""
        pytest.importorskip("maplibre", reason="the web tier needs the web environment")
        from pyramids.dataset import Dataset

        flow = Dataset.read_file("examples/data/acc4000.tif")
        assert WebMap().field(flow).value_at(-75.1174, 4.3246) == 88.0

    @pytest.mark.parametrize(
        ("args", "kwargs", "error", "message"),
        [
            ((0, 0), {"layer_id": "nope"}, KeyError, "nope"),
            ((0, 0), {"layer_id": "dot"}, ValueError, "'dot'.*'points'"),
            ((float("nan"), 0), {}, ValueError, "lon="),
            ((0, "x"), {}, ValueError, "lat="),
        ],
    )
    def test_a_question_without_an_answer_is_refused(
        self, raster, args, kwargs, error, message
    ):
        """By name, at the call."""
        import geopandas as gpd
        from shapely.geometry import Point

        dot = gpd.GeoDataFrame(geometry=[Point(0, 0)], crs=4326)
        web_map = WebMap().field(raster).points(dot, name="dot")
        with pytest.raises(error, match=message):
            web_map.value_at(*args, **kwargs)

    def test_a_map_without_a_raster_is_refused(self):
        """There is nothing beneath the click."""
        web_map = WebMap()
        with pytest.raises(ValueError, match=r"field\(\)"):
            web_map.value_at(0, 0)
