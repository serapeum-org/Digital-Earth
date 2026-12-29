"""Lines around the places where points lie close together.

`test_web_export_smoke.py` looks at them in a browser, which works the density out.
"""

import json

import numpy as np
import pytest

pytest.importorskip("maplibre", reason="the web tier needs the web environment")

import geopandas as gpd

from digitalearth.web import WebMap
from digitalearth.web.builders.bigdata import (
    CELL_AGGREGATES,
    _as_one_cloud,
    _cell_values,
)


@pytest.fixture
def cloud():
    """Return 500 points around Amsterdam, each with a rainfall."""
    chance = np.random.default_rng(0)
    lon, lat = chance.normal([4.9, 52.37], 0.02, (500, 2)).T
    return gpd.GeoDataFrame(
        {"rain": np.arange(500.0)}, geometry=gpd.points_from_xy(lon, lat), crs=4326
    )


def _contours(web_map):
    """Return the lines of the one layer a map draws."""
    (layer,) = web_map.layers
    return layer["contours"]


class TestTheLevels:
    """Where the lines are."""

    def test_given_levels_are_drawn_as_they_are(self, cloud):
        """In the order they came, each in a colour of its own."""
        lines = _contours(WebMap().density_contours(cloud, levels=[2, 5, 9], width=3))
        assert [line["threshold"] for line in lines] == [2, 5, 9]
        assert len({tuple(line["color"]) for line in lines}) == 3
        assert {line["strokeWidth"] for line in lines} == {3}

    def test_a_number_of_levels_is_spread_over_the_counts(self, cloud):
        """No line lies above the fullest square, where it would not be drawn."""
        lines = _contours(WebMap().density_contours(cloud, cell_size=500, levels=4))
        steps = [line["threshold"] for line in lines]
        fullest = _cell_values(cloud.geometry, None, 500, "count").max()
        assert len(steps) == 4
        assert 0 < steps[0] < steps[-1] < fullest
        assert np.ptp(np.diff(steps)) <= 1
        assert all(step == int(step) for step in steps)

    def test_the_levels_of_a_weight_need_not_be_whole(self, cloud):
        """A mean of rain is seldom one."""
        lines = _contours(
            WebMap().density_contours(cloud, aggregate="mean", weight="rain")
        )
        assert any(line["threshold"] % 1 for line in lines)

    def test_squares_that_are_all_the_same_have_one_level(self):
        """Two points far apart."""
        table = gpd.GeoDataFrame(geometry=gpd.points_from_xy([0, 9], [0, 9]), crs=4326)
        assert [
            line["threshold"] for line in _contours(WebMap().density_contours(table))
        ] == [1]

    def test_bands_join_and_the_last_has_no_end(self, cloud):
        """A square fuller than the last level is in the last band."""
        bands = _contours(WebMap().density_contours(cloud, levels=[2, 5], filled=True))
        (low, first), (second, top) = (band["threshold"] for band in bands)
        assert (low, first, second) == (2, 5, 5)
        assert top > 1e300
        assert "strokeWidth" not in bands[0]

    @pytest.mark.parametrize(
        "aggregate, expected",
        [
            ("count", [2, 1]),
            ("sum", [7, 5]),
            ("mean", [3.5, 5]),
            ("max", [4, 5]),
            ("min", [3, 5]),
        ],
    )
    def test_a_square_combines_its_weights(self, aggregate, expected):
        """Two points in one square, one in another."""
        places = gpd.GeoSeries(gpd.points_from_xy([0.001, 0.002, 5], [0.001, 0.002, 5]))
        found = _cell_values(places, [3.0, 4.0, 5.0], 1000, aggregate)
        assert found.tolist() == expected

    def test_points_without_a_weight_leave_nothing_to_draw(self):
        """The message says so, and not that an empty list has no lowest value."""
        table = gpd.GeoDataFrame(
            {"rain": [np.nan]}, geometry=gpd.points_from_xy([5], [52]), crs=4326
        )
        web_map = WebMap()
        with pytest.raises(ValueError, match="no point with a place and a weight"):
            web_map.density_contours(table, aggregate="sum", weight="rain")

    def test_a_weight_that_is_missing_counts_nowhere(self):
        """The levels are those of the points that have one."""
        places = gpd.GeoSeries(gpd.points_from_xy([0.001, 0.002], [0.001, 0.002]))
        assert _cell_values(places, [3.0, np.nan], 1000, "sum").tolist() == [3]


class TestTheLayer:
    """What the page is asked for."""

    def test_the_page_combines_what_was_asked(self, cloud):
        """deck.gl has names of its own for it, and none for a count."""
        counted = WebMap().density_contours(cloud).layers[0]
        assert "aggregation" not in counted
        assert "getWeight" not in counted
        meant = WebMap().density_contours(cloud, aggregate="mean", weight="rain")
        assert meant.layers[0]["aggregation"] == "MEAN"
        assert meant.layers[0]["getWeight"] == "@@=rain"
        assert set(meant.layers[0]["data"][0]) == {"position", "rain"}

    def test_the_key_explains_the_colours(self, cloud):
        """From the lowest level to the highest."""
        web_map = WebMap().density_contours(cloud, levels=[2, 5, 9], name="d").legend()
        encoding = web_map.get_layer("d").symbology.encoding("color")
        assert (encoding.field, encoding.scale.as_limits()) == ("count", (2, 9))
        # Two long numbers under a short ramp ran into one.
        assert "gap:12px" in web_map.to_html()

    @pytest.mark.parametrize("filled", [False, True])
    def test_the_key_of_one_level_is_that_level(self, filled, cloud):
        """A ramp needs two ends, and would show a number nobody asked for."""
        web_map = WebMap().density_contours(cloud, levels=[5], filled=filled)
        key = web_map.last_legend
        assert (key["kind"], key["values"], len(key["colors"])) == (
            "categorical",
            [5],
            1,
        )
        red, green, blue, _ = _contours(web_map)[0]["color"]
        assert key["colors"] == [f"#{red:02x}{green:02x}{blue:02x}"]
        assert "/span>5\\u003c/div>" in web_map.legend().to_html()

    def test_new_points_need_the_weight_and_no_count(self, cloud):
        """The page works the count out, and reads the weight."""
        web_map = WebMap().density_contours(cloud, name="d")
        assert len(web_map.set_data("d", cloud[["geometry"]]).layers[0]["data"]) == 500
        weighed = WebMap().density_contours(
            cloud, aggregate="sum", weight="rain", name="d"
        )
        with pytest.raises(KeyError, match="'rain'"):
            weighed.set_data("d", cloud[["geometry"]])

    def test_it_survives_being_written_down(self, cloud, tmp_path):
        """JSON has no infinity, which the last band goes up to."""
        path = tmp_path / "cloud.geojson"
        cloud.to_file(path, driver="GeoJSON")
        web_map = WebMap().density_contours(str(path), filled=True, name="d")
        figure = web_map.figure_spec
        written = json.loads(json.dumps(figure.to_dict(), allow_nan=False))
        again = WebMap.from_figure(type(figure).from_dict(written))
        assert _contours(again) == _contours(web_map)

    @pytest.mark.parametrize(
        "asked, says",
        [
            ({"aggregate": "median"}, "median"),
            ({"aggregate": "mean"}, "weight="),
            ({"weight": "rain"}, 'aggregate="sum"'),
            ({"levels": [5, 2]}, "go up"),
            ({"levels": []}, "go up"),
            ({"levels": 0}, "at least one"),
        ],
    )
    def test_what_cannot_be_drawn_is_refused(self, asked, says, cloud):
        """Before the map has a layer."""
        web_map = WebMap()
        with pytest.raises(ValueError, match=says):
            web_map.density_contours(cloud, **asked)
        assert web_map.layer_ids == []

    def test_every_way_to_combine_is_one_deck_gl_has(self):
        """`count` is its default, a sum of ones."""
        assert set(CELL_AGGREGATES) == {"count", "sum", "mean", "max", "min"}


def _around(*longitudes):
    """Return points at some longitudes, a little apart from south to north."""
    places = gpd.points_from_xy(longitudes, np.linspace(-18, -17, len(longitudes)))
    return gpd.GeoDataFrame(geometry=places, crs=4326)


class TestTheDateLine:
    """The page lays one grid over all the points, so a cloud should not lie on both ends of it."""

    @pytest.mark.parametrize(
        ("longitudes", "sent"),
        [
            ([178.0, 179.0, 181.0, 182.0], [178.0, 179.0, 181.0, 182.0]),
            ([178.0, 179.0, -179.0, -178.0], [178.0, 179.0, 181.0, 182.0]),
            ([178.0, -179.0, -170.0], [-182.0, -179.0, -170.0]),
            ([538.0, 541.0], [178.0, 181.0]),
        ],
    )
    def test_a_cloud_across_it_stays_one(self, longitudes, sent):
        """However its longitudes are counted, and on the side where most of it lies."""
        (layer,) = WebMap().density_contours(_around(*longitudes)).layers
        assert [row["position"][0] for row in layer["data"]] == sent

    @pytest.mark.parametrize("turn", [0.0, 360.0])
    def test_far_places_are_not_joined(self, turn):
        """Samoa and Europe lie on their own sides, where a viewer at each finds them."""
        table = _around(-172.0 + turn, 5.0 + turn, 10.0 + turn)
        (layer,) = WebMap().density_contours(table, cell_size=5000).layers
        sent = [row["position"][0] for row in layer["data"]]
        assert sent == [-172.0, 5.0, 10.0]

    def test_a_point_without_a_place(self):
        """It takes no part in finding the cloud, and one point is a cloud."""
        assert _as_one_cloud(np.array([181.0])).tolist() == [-179.0]
        joined = _as_one_cloud(np.array([179.0, np.nan, -179.5]))
        assert joined[[0, 2]].tolist() == [179.0, 180.5]
        assert np.isnan(joined[1])


class TestTheNumberOfSquares:
    """A browser runs out of memory on too many of them."""

    def test_squares_too_small_for_the_points_are_refused(self):
        """The message names a size that fits, and that size is taken."""
        world = gpd.GeoDataFrame(
            geometry=gpd.points_from_xy([-170, 0, 170], [-50, 0, 60]), crs=4326
        )
        web_map = WebMap()
        with pytest.raises(ValueError, match=r"cell_size of (\d+) metres") as refused:
            web_map.density_contours(world)
        fits = float(refused.value.args[0].split("cell_size of ")[1].split()[0])
        assert 1000 < fits < 10000
        web_map.density_contours(world, cell_size=fits)
        smaller = fits * 0.9
        with pytest.raises(ValueError, match="cell_size"):
            web_map.density_contours(world, cell_size=smaller, levels=[1])
        assert len(web_map.layers) == 1, "a refused layer is not on the map"

    @pytest.mark.parametrize("longitudes", [[5.0], [5.0, 5.0], [179.5, -179.5]])
    def test_few_points_and_a_cloud_across_the_date_line_are_not(self, longitudes):
        """The squares between the two sides of the date line are not laid."""
        web_map = WebMap().density_contours(_around(*longitudes))
        assert len(web_map.layers) == 1
