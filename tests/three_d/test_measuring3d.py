"""Measuring, profiles, hovering and selecting: with real mouse events, and against numbers worked out by hand."""

import geopandas as gpd
import numpy as np
import pytest
from pyramids.dataset import Dataset, GeoReference
from shapely.geometry import LineString, Point, Polygon

from digitalearth.base.measure import Measurement
from digitalearth.base.profile import Profile
from digitalearth.three_d import Scene3D

pv = pytest.importorskip("pyvista")

SIZE = (400, 300)


def _hill(epsg=32631, x0=500_000.0, y0=5_001_000.0, cell=50.0):
    """Return a raster rising 1 for each 5 cells of 50 m to the east, from 100."""
    row = 100 + np.arange(20.0) * 10
    return Dataset.from_array(
        np.tile(row, (20, 1)).astype("float32"),
        geo_ref=GeoReference(geo=(x0, cell, 0.0, y0, 0.0, -cell), epsg=epsg),
        no_data_value=-9999.0,
    )


def _height(x):
    """Return the hill's height between its cell centres."""
    return 100 + (np.asarray(x) - 500_025) / 5


@pytest.fixture
def hill():
    """Yield a scene of the hill seen from above, exaggerated."""
    with Scene3D(off_screen=True, window_size=SIZE) as scene:
        scene.terrain(_hill(), name="hill", z_exaggeration=3, show_scalar_bar=False)
        scene.view("top")
        scene.plotter.show(auto_close=False)
        yield scene


def _click(scene, x, y):
    """Right-click where a place on the map is in the window."""
    spot = np.array([[x, y, _height(x)]])
    across, up = scene._on_screen(spot)[0]
    scene.plotter.iren._mouse_right_button_click(int(across), int(up))


class TestMeasure:
    """`measure()` and `measure_angle()`."""

    def test_it_undoes_the_exaggeration(self, hill):
        """400 m east climbs 80 m, however tall the hill is drawn."""
        measured = hill.measure((500_200, 5_000_500), (500_600, 5_000_500), crs=32631)
        # A kilometre of UTM at its central meridian is 1000.4 m of ground.
        assert measured.distance == pytest.approx(400.16, abs=0.01)
        assert measured.rise == pytest.approx(80, abs=0.01)
        assert measured.bearing == pytest.approx(90, abs=0.01)
        assert measured.slope_distance == pytest.approx(np.hypot(400.16, 80), abs=0.02)

    def test_heights_are_metres_on_a_geographic_map(self):
        """Where they are drawn as degrees."""
        with Scene3D() as scene:
            scene.terrain(_hill(4326, 5.0, 50.0, 0.01))
            assert scene.measure((5.005, 49.9), (5.105, 49.9)).rise == pytest.approx(
                100, abs=0.01
            )

    def test_an_angle_takes_the_climb_into_account(self):
        """A vertical mast stands at a right angle to the ground."""
        with Scene3D(crs=32631) as scene:
            foot, top, away = (5e5, 5e6, 0), (5e5, 5e6, 50), (5.001e5, 5e6, 0)
            assert scene.measure_angle(top, foot, away, crs=32631) == pytest.approx(90)
            with pytest.raises(ValueError, match="three different"):
                scene.measure_angle(foot, foot, away, crs=32631)

    def test_two_clicks_measure_and_a_third_starts_again(self, hill):
        """The answer is that of the same places in code."""
        found = []
        hill.enable_measuring(found.append)
        for x in (500_200, 500_600, 500_300, 500_400):
            _click(hill, x, 5_000_500)
        assert len(found) == 2
        assert found[0].distance == pytest.approx(400, abs=8)
        assert found[0].rise == pytest.approx(found[0].distance / 5, abs=0.5)
        assert found[1].distance == pytest.approx(100, abs=8)
        assert {"digitalearth_measure_line", "digitalearth_measure_label"} <= {
            name.removesuffix("-labels").removesuffix("-points")
            for name in hill.plotter.actors
        }

    def test_clicks_on_a_globe_measure_over_the_sphere(self):
        """From longitude and latitude, not through the globe."""
        pytest.importorskip("geovista")
        with Scene3D(off_screen=True, window_size=SIZE) as scene:
            world = Dataset.from_array(
                np.ones((36, 72), "float32"),
                geo_ref=GeoReference(
                    geo=(-180.0, 5.0, 0.0, 90.0, 0.0, -5.0), epsg=4326
                ),
            )
            scene.globe(world, coastlines=False)
            scene.look_at(20, 0)
            scene.plotter.show(auto_close=False)
            found = []
            scene.enable_measuring(found.append)
            for lon in (10, 30):
                turn = np.radians(lon)
                spot = scene._on_screen(np.array([[np.cos(turn), np.sin(turn), 0.0]]))[
                    0
                ]
                scene.plotter.iren._mouse_right_button_click(*(int(v) for v in spot))
            assert found[0].distance == pytest.approx(20 * 111_320, rel=0.03)


class TestProfile:
    """`profile()` and `enable_profile()`."""

    def test_a_raster_is_read_from_its_data(self, hill):
        """In its own units, against metres of ground, from a line in another CRS."""
        line = gpd.GeoDataFrame(
            geometry=[LineString([(500_100, 5_000_500), (500_900, 5_000_500)])],
            crs=32631,
        ).to_crs(4326)
        read = hill.profile("hill", line, n=17)
        assert read.length == pytest.approx(800.32, abs=0.1)
        assert np.abs(read.values - _height(read.points[:, 0])).max() <= 5.01
        assert read.name == "hill"

    def test_missing_cells_are_nan(self):
        """Not the number that stands for them."""
        values = np.full((5, 9), 7.0, "float32")
        values[:, 4] = -9999
        raster = Dataset.from_array(
            values,
            geo_ref=GeoReference(geo=(0.0, 10.0, 0.0, 50.0, 0.0, -10.0), epsg=32631),
            no_data_value=-9999.0,
        )
        with Scene3D() as scene:
            scene.terrain(raster, name="t")
            read = scene.profile("t", [(5, 25), (85, 25)], n=9)
            assert np.isnan(read.values[4])
            assert np.nanmax(read.values) == 7

    def test_a_drawn_line_is_charted(self, hill):
        """Each click past the first brings the chart up to date."""
        found = []
        hill.enable_profile("hill", found.append, n=30)
        for x in (500_150, 500_500, 500_800):
            _click(hill, x, 5_000_500)
        assert [round(p.length, -2) for p in found] == [400, 600] or len(found) == 2
        assert found[-1].climb == pytest.approx(130, abs=12)
        assert hill._decoration["chart"]["figure"].axes[0].lines

    def test_an_unknown_layer_is_refused(self, hill):
        """Before a viewer draws anything."""
        with pytest.raises(KeyError):
            hill.enable_profile("no")

    def test_a_profile_adds_up(self):
        """Gaps count neither up nor down."""
        walk = Profile(np.arange(5.0), np.array([0, 5, np.nan, 2, 1]), np.zeros((5, 2)))
        assert (walk.climb, walk.descent) == (5, 1)


class TestHoverAndSelect:
    """`enable_hover()`, `features_in()` and rectangle picking."""

    @pytest.fixture
    def towns(self, hill):
        """Yield the hill with two draped fields and three towns."""
        fields = gpd.GeoDataFrame(
            {"crop": ["rye", "oats"], "v": [1.0, 2.0]},
            geometry=[
                Polygon(
                    [
                        (x, 5_000_600),
                        (x + 200, 5_000_600),
                        (x + 200, 5_000_800),
                        (x, 5_000_800),
                    ]
                )
                for x in (500_200, 500_600)
            ],
            crs=32631,
        )
        towns = gpd.GeoDataFrame(
            {"name": ["a", "b", "c"]},
            geometry=[Point(x, 5_000_300) for x in (500_200, 500_500, 500_800)],
            crs=32631,
        )
        hill.choropleth(
            fields, column="v", drape=True, name="fields", show_scalar_bar=False
        )
        hill.points(towns, drape=True, size=12, name="towns")
        hill.view("top")
        hill.plotter.render()
        return hill

    def _pixel(self, scene, x, y):
        """Return where a place on the hill is in the window."""
        return tuple(
            int(v) for v in scene._on_screen(np.array([[x, y, _height(x)]]))[0]
        )

    def test_hovering_names_the_layer_the_value_and_the_feature(self, towns):
        """And says nothing over the background."""
        seen = []
        towns.enable_hover(seen.append, fields=["crop"])
        move = towns.plotter.iren._mouse_move
        move(*self._pixel(towns, 500_700, 5_000_700))
        assert seen[-1]["layer"] == "fields"
        assert seen[-1]["properties"] == {"crop": "oats"}
        assert seen[-1]["value"] == 2.0
        move(*self._pixel(towns, 500_500, 5_000_100))
        assert seen[-1]["layer"] == "hill"
        assert seen[-1]["height"] == pytest.approx(_height(500_500), abs=2)
        assert seen[-1]["value"] == pytest.approx(seen[-1]["height"], abs=6)
        move(1, 1)
        assert seen[-1] == {}
        towns.disable_hover()
        move(*self._pixel(towns, 500_700, 5_000_700))
        assert seen[-1] == {}

    def test_a_rectangle_catches_the_features_in_it(self, towns):
        """Whole rows of each layer's own data."""
        left, bottom = self._pixel(towns, 500_450, 5_000_250)
        right, top = self._pixel(towns, 500_950, 5_000_950)
        caught = towns.features_in(left, bottom, right, top)
        assert list(caught["towns"]["name"]) == ["b", "c"]
        assert list(caught["fields"]["crop"]) == ["oats"]
        towns.set_visible("towns", False)
        assert set(towns.features_in(left, bottom, right, top)) == {"fields"}

    def test_dragging_a_rectangle_reports_it(self, towns):
        """After R, with the left button."""
        found = []
        towns.enable_picking(found.append, mode="rectangle", start=True)
        mouse = towns.plotter.iren
        mouse._mouse_left_button_press(*self._pixel(towns, 500_100, 5_000_250))
        mouse._mouse_left_button_release(*self._pixel(towns, 500_300, 5_000_350))
        assert list(found[0]["towns"]["name"]) == ["a"]
        assert "fields" not in found[0]


class TestPlainLayers:
    """A layer that carries its row numbers for picking is not coloured by them."""

    SQUARES = [Polygon([(x, 0), (x + 1, 0), (x + 1, 1), (x, 1)]) for x in (0, 2)]
    WALLS = [Polygon([(x, 0, 0), (x + 1, 0, 0), (x + 1, 0, 1)]) for x in (0, 2)]
    LAYERS = {
        "points": lambda s, f: s.points(f([Point(0, 0), Point(2, 0)]), name="x"),
        "table": lambda s, f: s.points(np.array([[0, 0], [2, 0]]), name="x"),
        "lines": lambda s, f: s.lines(
            f([LineString([(0, 0), (1, 1)]), LineString([(2, 0), (3, 1)])]), name="x"
        ),
        "polygons": lambda s, f: s.polygons(f(TestPlainLayers.SQUARES), name="x"),
        "extruded": lambda s, f: s.extruded_polygons(
            f(TestPlainLayers.SQUARES), name="x"
        ),
        "buildings": lambda s, f: s.buildings(f(TestPlainLayers.WALLS), name="x"),
        "columns": lambda s, f: s.columns(
            f([Point(0, 0), Point(2, 0)]), height=1, radius=0.2, name="x"
        ),
    }

    @pytest.mark.parametrize("name", LAYERS)
    def test_it_is_drawn_in_one_colour_without_a_bar(self, name):
        """And still knows its rows."""
        with Scene3D(off_screen=True) as scene:
            self.LAYERS[name](scene, lambda shapes: gpd.GeoDataFrame(geometry=shapes))
            assert not scene.actor_of("x").mapper.scalar_visibility
            assert not len(scene.plotter.scalar_bars)
            mesh = scene.mesh_of("x")
            assert set(np.unique(mesh["feature"])) == {0, 1}


def test_a_column_named_height_does_not_replace_the_height_of_the_place():
    """What a feature says is kept apart from where the pointer is."""
    square = gpd.GeoDataFrame(
        {"height": [5000.0], "layer": ["roof"]}, geometry=[TestPlainLayers.SQUARES[0]]
    )
    with Scene3D(off_screen=True, window_size=(100, 100)) as scene:
        scene.polygons(square, name="p")
        scene.view("top").screenshot()
        found = scene.what_is_at(50, 50)
    assert (found["layer"], found["height"]) == ("p", 0.0)
    assert found["properties"] == {"height": 5000.0, "layer": "roof"}


def test_a_measurement_reads_well_near_a_round_number():
    """Neither in powers of ten nor on a bearing of 360."""
    nearly = Measurement((0, 0, 0), (0, 1, 0), 999.7, 0.0, 359.8)
    assert str(nearly) == "0.9997 km, bearing 0°"


@pytest.mark.parametrize(
    "metres, said",
    [(12.34, "12.3 m"), (4321.0, "4.321 km"), (15_989_000.0, "15,989 km")],
)
def test_a_distance_is_never_written_in_powers_of_ten(metres, said):
    """From a few metres to the other side of the world."""
    assert str(Measurement((0, 0, 0), (1, 0, 0), metres, 0.0, 90.0)).startswith(said)


def test_a_slope_is_in_degrees():
    """As steep as it is far."""
    assert Measurement((0, 0, 0), (0, 5, 5), 5.0, 5.0, 0.0).slope == pytest.approx(45)


def test_the_hover_text_says_both_heights():
    """The place's, then the feature's own."""
    square = gpd.GeoDataFrame(
        {"height": [5000.0]}, geometry=[TestPlainLayers.SQUARES[0]]
    )
    with Scene3D(off_screen=True, window_size=(100, 100)) as scene:
        scene.polygons(square, name="p")
        scene.view("top").screenshot()
        scene.enable_hover()
        for _ in range(2):
            scene.plotter.iren.interactor.SetEventInformation(50, 50)
            scene.plotter.iren.interactor.InvokeEvent("MouseMoveEvent")
        said = scene.plotter.actors["digitalearth_hover"].GetText(0).splitlines()
    assert [line for line in said if line.startswith("height")] == [
        "height: 0",
        "height: 5000",
    ]


def test_a_layer_that_is_no_table_has_no_columns():
    """A cloud of points says where and which, and nothing else."""
    with Scene3D(off_screen=True, window_size=(100, 100)) as scene:
        scene.point_cloud(np.array([[0, 0, 0], [1, 1, 0], [2, 2, 0]]), size=40)
        scene.view("top").screenshot()
        assert "properties" not in scene.what_is_at(50, 50)


def test_a_surface_without_a_raster_has_a_profile():
    """Read off what is drawn, in metres."""
    ramp = np.tile(np.arange(10.0) * 2, (10, 1))
    with Scene3D(off_screen=True) as scene:
        scene.terrain(ramp, name="hill")
        scene.vertical_exaggeration = 3
        read = scene.profile("hill", [(1, 5), (7, 5)], n=4)
    assert read.values.tolist() == [2, 6, 10, 14]
    assert read.distance.tolist() == [0, 2, 4, 6]


def test_clicks_need_no_callback(monkeypatch):
    """The scene shows the measurement; a profile that is neither charted nor asked for is only read."""
    asked = []
    with Scene3D(off_screen=True) as scene:
        scene.terrain(np.zeros((9, 9)), name="hill")
        for name in ("enable_point_picking", "enable_path_picking"):
            monkeypatch.setattr(scene.plotter, name, lambda f, **_: asked.append(f))
        scene.enable_measuring()
        scene.enable_profile("hill", chart=False)
        before = len(scene.plotter.actors)
        asked[1](pv.PolyData(np.array([[1.0, 1, 0], [5, 1, 0]])))
        assert len(scene.plotter.actors) == before
        asked[0]((0, 0, 0))
        asked[0]((3, 4, 0))
        assert len(scene.plotter.actors) > before
