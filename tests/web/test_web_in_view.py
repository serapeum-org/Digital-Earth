"""Files that are read by the part a viewer looks at: Zarr stores and point clouds.

The page gets a coarse copy, and in a notebook Python sends more detail each time the map comes to rest.
`test_web_export_smoke.py` looks at both in a browser.
"""

import json
import sys
import types
from base64 import b64decode

import numpy as np
import pytest

pytest.importorskip("maplibre", reason="the web tier needs the web environment")
pytest.importorskip("pointclouds", reason="reading a point cloud's file needs it")

import geopandas as gpd
from pyramids.dataset import Dataset, GeoReference
from shapely.geometry import Point

from digitalearth.base.spec import Bounds, Viewport
from digitalearth.web import WebMap
from digitalearth.web.builders import columns
from digitalearth.web.builders.inview import CloudInView, RasterInView, opened_store
from digitalearth.web.client.page import PageWriter

COPC = "tests/data/point_cloud_28992.copc.laz"
LAZ = "tests/data/point_cloud_28992.laz"
EPT = "tests/data/point_cloud_ept"


def write_store(folder, **variables):
    """Write a Zarr store of whole, uncompressed arrays, in version 2 of the format.

    Args:
        folder: Where to write it.
        **variables: The arrays, whose last two dimensions are latitude, from north to south, and longitude; each with
            the west and the north edge and the size of a cell.
    """
    folder.mkdir()
    (folder / ".zgroup").write_text('{"zarr_format": 2}')

    def write(name, values, dimensions, kind="<f4"):
        """Write one array and what its dimensions are called."""
        values = np.asarray(values, dtype=kind)
        (folder / name).mkdir()
        about = {
            "zarr_format": 2,
            "shape": values.shape,
            "chunks": values.shape,
            "dtype": kind,
            "compressor": None,
            "fill_value": -9999.0,
            "order": "C",
            "filters": None,
        }
        (folder / name / ".zarray").write_text(json.dumps(about))
        named = json.dumps({"_ARRAY_DIMENSIONS": dimensions})
        (folder / name / ".zattrs").write_text(named)
        chunk = ".".join("0" * values.ndim)
        (folder / name / chunk).write_bytes(values.tobytes())

    for name, (values, west, north, size) in variables.items():
        values = np.asarray(values)
        rows, count = values.shape[-2:]
        if not (folder / "lat").exists():
            write("lat", north - size * (np.arange(rows) + 0.5), ["lat"], "<f8")
            write("lon", west + size * (np.arange(count) + 0.5), ["lon"], "<f8")
        steps = [f"step{axis}" for axis in range(values.ndim - 2)]
        write(name, values, [*steps, "lat", "lon"])
    return folder


@pytest.fixture
def store(tmp_path):
    """Return a store of 400 by 600 cells of a hundredth of a degree, numbered from the north-west."""
    cells = np.arange(400 * 600.0).reshape(400, 600)
    return write_store(tmp_path / "land.zarr", height=(cells, 5.0, 53.0, 0.01))


def _raster(values, west, north, size, epsg=4326):
    """Return a raster in memory."""
    return Dataset.from_array(
        np.asarray(values, dtype=float),
        geo_ref=GeoReference(top_left_corner=(west, north), cell_size=size, epsg=epsg),
        no_data_value=-9999.0,
    )


def _looked_at(web_map, bounds, zoom):
    """Show a map, let its viewer look somewhere, and return the calls Python answers with."""
    widget = web_map.render()
    sent = []
    widget.add_call = lambda name, *args: sent.append((name, args))
    west, south, east, north = bounds
    widget.view_state = {
        "center": {"lng": (west + east) / 2, "lat": (south + north) / 2},
        "zoom": zoom,
        "bounds": {
            "_sw": {"lng": west, "lat": south},
            "_ne": {"lng": east, "lat": north},
        },
    }
    return sent


class TestAPartOfARaster:
    """Which cells are read for a view."""

    def test_the_whole_is_read_coarsely(self):
        """600 columns as at most 100."""
        raster = _raster(np.arange(240000.0).reshape(400, 600), 5, 53, 0.01)
        whole = RasterInView(raster, cells=100).at(None)
        assert (whole.rows, whole.columns) == (67, 100)
        assert whole.geotransform[:2] == pytest.approx((5, 0.06))

    def test_a_view_is_read_finely_with_a_margin(self):
        """A quarter of the view at each side, so a small move shows no edge."""
        raster = _raster(np.arange(240000.0).reshape(400, 600), 5, 53, 0.01)
        part = RasterInView(raster, cells=1000).at(Bounds(7, 51, 8, 52, crs=4326))
        west, size, _, north, _, down = part.geotransform
        assert (west, north) == pytest.approx((6.75, 52.25))
        assert (size, down) == pytest.approx((0.01, -0.01))
        assert (part.rows, part.columns) == (150, 150)
        expected = raster.io.read_array()[75:225, 175:325]
        assert part.io.read_array().tolist() == expected.tolist()

    def test_no_more_is_read_than_the_screen_shows(self):
        """A map 75 pixels wide, with its margins, needs 113 cells."""
        raster = _raster(np.zeros((400, 600)), 5, 53, 0.01)
        part = RasterInView(raster).at(Bounds(6, 50, 10, 52, crs=4326), screen=75)
        assert part.columns <= 113

    def test_a_view_beside_the_raster_reads_nothing(self):
        """The coarse copy stays."""
        view = RasterInView(_raster(np.zeros((40, 60)), 5, 53, 0.1))
        assert view.at(Bounds(20, 50, 21, 51, crs=4326)) is None

    def test_longitudes_from_0_to_360_are_turned(self):
        """A climate model starts at Greenwich, and the map at the date line."""
        lon = np.arange(0, 360, 10.0)
        raster = _raster(np.tile(lon, (18, 1)), 0, 90, 10)
        whole = RasterInView(raster).at(None)
        assert whole.geotransform[0] == pytest.approx(-180)
        assert whole.io.read_array()[0].tolist() == [*lon[18:], *lon[:18]]
        greenwich = RasterInView(raster).at(Bounds(-10, 0, 10, 10, crs=4326))
        assert set(greenwich.io.read_array()[0]) == {340, 350, 0, 10}

    @pytest.mark.parametrize(
        "view, west, first",
        [
            ((165, 170), 163.75, 23),
            ((-175, -170), -176.25, 43),
            ((-179, -170), -181.25, 38),
        ],
    )
    def test_a_grid_across_the_date_line_is_read_on_both_sides(self, view, west, first):
        """From 140 to 200 degrees east, for a viewer who counts from -180 to 180."""
        columns_ = np.tile(np.arange(60.0), (20, 1))
        raster = _raster(columns_, 140, 10, 1)
        part = RasterInView(raster).at(Bounds(view[0], -5, view[1], 5, crs=4326))
        cells = part.io.read_array()
        assert cells[0, 0] == first
        assert part.geotransform[0] <= west < part.geotransform[0] + 1

    def test_a_grid_past_the_date_line_is_drawn_on_the_one_world(self):
        """From 200 to 260 degrees east, which is 160 to 100 west. The map has no place at 230."""
        raster = _raster(np.tile(np.arange(60.0), (20, 1)), 200, 10, 1)
        whole = RasterInView(raster).at(None)
        assert whole.geotransform[0] == -160
        part = RasterInView(raster).at(Bounds(-150, -5, -140, 5, crs=4326))
        assert part.geotransform[0] == -153
        assert part.io.read_array()[0, 0] == 7

    def test_a_raster_that_starts_in_the_south_is_not_upside_down(self):
        """Its rows go up, and so do the ones that are read."""
        values = np.repeat(np.arange(10.0), 10).reshape(10, 10)
        grid = GeoReference(geo=(0.0, 1.0, 0.0, 40.0, 0.0, 1.0), epsg=4326)
        raster = Dataset.from_array(values, geo_ref=grid, no_data_value=-9999.0)
        part = RasterInView(raster).at(Bounds(2, 44, 4, 46, crs=4326))
        _, _, _, start, _, step = part.geotransform
        assert step > 0
        assert part.io.read_array()[:, 0].tolist() == [
            start - 40 + row for row in range(part.rows)
        ]

    def test_a_projected_raster_is_found_by_its_place(self):
        """The view is in degrees, and the cells are in metres."""
        raster = _raster(
            np.arange(10000.0).reshape(100, 100), 500000, 5800000, 1000, 32631
        )
        part = RasterInView(raster).at(Bounds(3.5, 51.8, 3.9, 52.0, crs=4326))
        west, size, _, north, _, _ = part.geotransform
        assert size == 1000
        assert 500000 < west < 535000
        assert 5740000 < north <= 5800000

    def test_a_view_its_projection_has_no_place_for_reads_nothing(self):
        """The far side of the globe, for a raster in a projection of one side."""
        crs = "+proj=ortho +lat_0=0 +lon_0=0"
        raster = _raster(np.zeros((10, 10)), -1e6, 1e6, 2e5, crs)
        view = RasterInView(raster, crs=crs)
        assert view.at(Bounds(150, -10, 170, 10, crs=4326)) is None

    @pytest.mark.parametrize(
        "raster, says",
        [
            (lambda: _raster(np.zeros((4, 4)), 0, 4, 1), "bands 1 to 1"),
            (
                lambda: Dataset.from_array(
                    np.zeros((4, 4)),
                    geo_ref=GeoReference(
                        geo=(0.0, 1.0, 0.5, 4.0, 0.5, -1.0), epsg=4326
                    ),
                ),
                "turned",
            ),
        ],
    )
    def test_what_cannot_be_cut_is_refused(self, raster, says):
        """Before anything is read."""
        opened = raster()
        with pytest.raises(ValueError, match=says):
            RasterInView(opened, band=2)


class TestAStore:
    """`WebMap.zarr()`."""

    def test_the_page_gets_a_coarse_copy(self, store):
        """With the values it measured its colours by."""
        web_map = WebMap().zarr(store, "height", name="land").legend()
        encoding = web_map.get_layer("land").symbology.encoding("color")
        assert encoding.field == "height"
        assert encoding.scale.as_limits() == (0, 239999)
        names = [name for name, _ in web_map.render().to_dict()["calls"]]
        assert names.count("addSource") == 1
        assert "showImage" not in names

    def test_a_notebook_gets_more_where_the_viewer_looks(self, store):
        """The same picture, of the part in view."""
        sent = _looked_at(WebMap().zarr(store, name="land"), (7, 51, 7.5, 51.5), 9)
        ((name, (source, url, corners)),) = sent
        assert (name, source) == ("showImage", "land-src")
        assert url.startswith("data:image/png;base64,")
        assert corners[0] == pytest.approx([6.87, 51.63], abs=0.011)
        assert corners[2] == pytest.approx([7.63, 50.87], abs=0.011)

    def test_a_hidden_layer_is_not_read(self, store):
        """The viewer could not see it."""
        web_map = WebMap().zarr(store, name="land", visible=False)
        assert _looked_at(web_map, (7, 51, 7.5, 51.5), 9) == []

    @pytest.mark.parametrize("west", [178.5, 179.5, -180.5, -181.5])
    def test_a_view_with_the_date_line_in_it_is_read_finely(self, west, tmp_path):
        """And is one picture, on whichever side the viewer counts."""
        cells = np.ones((100, 4000))
        path = write_store(tmp_path / "pacific.zarr", h=(cells, 160.0, 0.5, 0.01))
        web_map = WebMap().zarr(path)
        ((_, (_, _, corners)),) = _looked_at(web_map, (west, -0.2, west + 2, 0.2), 9)
        assert corners[1][0] - corners[0][0] == pytest.approx(3, abs=0.05)

    def test_a_store_in_metres_is_read_whole_across_the_date_line(self, tmp_path):
        """A box across the line is no box in a projected CRS."""
        raster = Dataset.from_array(
            np.ones((40, 400)),
            geo_ref=GeoReference(
                top_left_corner=(2.5e6, 2e6), cell_size=10_000.0, epsg=3832
            ),
            no_data_value=-9999.0,
        )
        view = RasterInView(raster)
        part = view.at(Bounds(179, 14, 181, 16, crs=4326))
        assert (part.rows, part.columns) == (40, 400)
        assert view.at(Bounds(177, 14, 179, 16, crs=4326)).columns < 400

    def test_a_look_elsewhere_leaves_the_opening_view_alone(self, tmp_path):
        """A part past the date line would have the map open on the whole world the next time."""
        path = write_store(tmp_path / "p.zarr", h=(np.ones((4, 60)), 140.0, 20.0, 1.0))
        web_map = WebMap().zarr(path)
        opened = list(web_map._data_bounds)
        assert len(_looked_at(web_map, (-175, 16, -170, 20), 4)) == 1
        assert web_map._data_bounds == opened

    def test_a_part_without_a_value_sends_nothing(self, tmp_path):
        """The sea, in a variable of the land."""
        cells = np.ones((100, 100))
        cells[:, 50:] = -9999
        path = write_store(tmp_path / "a.zarr", rain=(cells, 0.0, 50.0, 0.1))
        web_map = WebMap().zarr(path)
        assert _looked_at(web_map, (8, 45, 9, 46), 8) == []

    def test_a_variable_with_steps_has_a_band_for_each(self, tmp_path):
        """The third month."""
        months = np.arange(4.0)[:, None, None] + np.zeros((4, 20, 30))
        months[2, 0, 0] = 9
        path = write_store(
            tmp_path / "year.zarr",
            rain=(months, 0.0, 50.0, 1.0),
            time_bnds=(np.zeros((20, 30)), 0.0, 50.0, 1.0),
        )
        web_map = WebMap().zarr(path, band=3, name="march")
        encoding = web_map.get_layer("march").symbology.encoding("color")
        assert encoding.scale.as_limits() == (2, 9)

    def test_it_is_drawn_again_from_what_was_written_down(self, store):
        """The figure names the store, and no data."""
        web_map = WebMap().zarr(store, limits=(0, 1000), cmap="magma", name="land")
        figure = web_map.figure_spec
        written = json.loads(json.dumps(figure.to_dict()))
        again = WebMap.from_figure(type(figure).from_dict(written))

        def drawn(one):
            """Return the picture of a map and how it is shown."""
            calls = one.render().to_dict()["calls"]
            return [args for name, args in calls if name in {"addSource", "addLayer"}]

        assert drawn(again) == drawn(web_map)
        assert len(_looked_at(again, (7, 51, 7.5, 51.5), 9)) == 1

    @pytest.mark.parametrize(
        "asked, error, says",
        [
            (
                {"variable": "snow"},
                ValueError,
                r"no variable 'snow'; name one of \['rain'",
            ),
            ({}, ValueError, r"\['rain', 'wind'\]"),
            ({"variable": "rain", "band": 2}, ValueError, "bands 1 to 1"),
            ({"variable": "rain", "opacity": float("nan")}, ValueError, "opacity"),
        ],
    )
    def test_what_cannot_be_drawn_is_refused(self, asked, error, says, tmp_path):
        """And the map has no layer of it."""
        part = (np.ones((10, 10)), 0.0, 50.0, 1.0)
        path = write_store(tmp_path / "two.zarr", rain=part, wind=part)
        web_map = WebMap()
        with pytest.raises(error, match=says):
            web_map.zarr(path, **asked)
        assert web_map.layer_ids == []

    def test_a_name_the_only_variable_does_not_have_is_refused(self, store):
        """It would draw another one under that name."""
        web_map = WebMap()
        with pytest.raises(ValueError, match="no variable 'snow'; it has one"):
            web_map.zarr(store, "snow")

    def test_a_band_without_a_value_is_refused(self, tmp_path):
        """It has no colours, unless the caller says what they span."""
        empty = np.full((10, 10), -9999.0)
        path = write_store(tmp_path / "empty.zarr", rain=(empty, 0.0, 50.0, 1.0))
        web_map = WebMap()
        with pytest.raises(ValueError, match="no value to draw"):
            web_map.zarr(path)

    def test_only_the_layers_read_by_view_are_sent(self, store):
        """Points of a table are on the page already."""
        web_map = WebMap().zarr(store, name="land")
        wells = gpd.GeoDataFrame(geometry=[Point(7, 51)], crs=4326)
        web_map.points(wells).point_cloud(COPC, name="scan")
        sent = _looked_at(web_map, (5, 51, 6, 53), 8)
        assert [name for name, _ in sent] == ["showImage", "showTable"]

    def test_a_map_that_was_never_shown_sends_nothing(self, store):
        """There is no page to send it to."""
        web_map = WebMap().zarr(store)
        web_map._show_detail(Viewport(4326, center=(7, 51), zoom=9))
        assert web_map.layer_ids == ["raster-1"]

    def test_a_view_of_more_than_the_world_gets_the_whole(self, store):
        """Zoomed out past a full turn, the browser reports no bounds."""
        web_map = WebMap().zarr(store, name="land")
        ((_, (_, _, corners)),) = _looked_at(web_map, (-300, -80, 300, 80), 0)
        assert corners[0] == pytest.approx([5, 53], abs=0.01)

    def test_a_store_that_is_not_there_is_refused(self, tmp_path):
        """By its name."""
        web_map, nowhere = WebMap(), tmp_path / "nowhere.zarr"
        with pytest.raises(FileNotFoundError, match="nowhere.zarr"):
            web_map.zarr(nowhere)

    def test_cells_that_are_not_evenly_spaced_are_refused(self, store):
        """As the latitudes of some climate models are. They would be drawn beside Africa."""
        uneven = np.sort(np.random.default_rng(0).uniform(49, 53, 400))[::-1]
        (store / "lat" / "0").write_bytes(uneven.astype("<f8").tobytes())
        web_map = WebMap()
        with pytest.raises(ValueError, match="evenly spaced"):
            web_map.zarr(store)

    def test_a_grid_in_metres_needs_its_crs(self, tmp_path):
        """Drawn as degrees it would lie outside the world."""
        part = (np.ones((10, 10)), 500000.0, 5800000.0, 1000.0)
        path = write_store(tmp_path / "metres.zarr", rain=part)
        web_map = WebMap()
        with pytest.raises(ValueError, match="crs="):
            web_map.zarr(path)
        placed = WebMap().zarr(path, crs=32631, name="rain")
        corners = placed.render().to_dict()["calls"]
        (source,) = [args[1] for name, args in corners if name == "addSource"]
        assert source["coordinates"][0] == pytest.approx([3, 52.35], abs=0.1)

    @pytest.mark.parametrize(
        "address, asked",
        [
            ("https://a.org/b.zarr/", 'ZARR:"/vsicurl/https://a.org/b.zarr"'),
            ("s3://bucket/b.zarr", 'ZARR:"/vsis3/bucket/b.zarr"'),
            ("gs://bucket/b.zarr", 'ZARR:"/vsigs/bucket/b.zarr"'),
        ],
    )
    def test_a_store_on_a_server_is_asked_for_by_its_address(
        self, address, asked, monkeypatch
    ):
        """In the words of the reader underneath."""
        seen = []
        opened = types.SimpleNamespace(subdatasets=[])
        monkeypatch.setattr(
            Dataset, "read_file", lambda name: seen.append(name) or opened
        )
        assert opened_store(address, None)[1] == "b"
        assert seen == [asked]


class TestACloud:
    """`WebMap.point_cloud()` with a file."""

    @staticmethod
    def _places(web_map):
        """Return the points of the one cloud a map draws."""
        held = web_map.layers[0]["data"]["columns"]["position"]
        return np.frombuffer(b64decode(held["value"])).reshape(-1, held["size"])

    @pytest.mark.parametrize("path, count", [(COPC, 1600), (LAZ, 400), (EPT, 1600)])
    def test_a_file_is_placed_where_it_is(self, path, count):
        """In the Netherlands, at the heights it holds."""
        places = self._places(WebMap().point_cloud(path))
        assert places.shape == (count, 3)
        assert places[:, 0].mean() == pytest.approx(5.387, abs=0.01)
        assert places[:, 1].mean() == pytest.approx(52.155, abs=0.01)
        assert places[:, 2].min() == 10
        assert places[:, 2].max() < 30

    @pytest.mark.parametrize("path", [COPC, LAZ, EPT])
    def test_no_more_points_are_drawn_than_asked(self, path):
        """Spread over the whole file."""
        places = self._places(WebMap().point_cloud(path, max_points=300))
        whole = self._places(WebMap().point_cloud(path))
        assert 50 <= len(places) <= 300
        assert np.ptp(places, axis=0)[:2] == pytest.approx(
            np.ptp(whole, axis=0)[:2], rel=0.25
        )

    @pytest.mark.parametrize("path", [COPC, LAZ, EPT])
    def test_a_notebook_gets_more_points_close_by(self, path):
        """The coarse copy has fewer in the same place."""
        web_map = WebMap().point_cloud(path, max_points=300, name="scan")
        whole = self._places(WebMap().point_cloud(path))
        west, south = np.quantile(whole[:, :2], 0.45, axis=0)
        east, north = np.quantile(whole[:, :2], 0.55, axis=0)
        ((name, (layer_id, rows)),) = _looked_at(
            web_map, (west, south, east, north), 20
        )
        assert (name, layer_id) == ("showTable", "scan")
        position = rows["columns"]["position"]
        seen = np.frombuffer(b64decode(position["value"])).reshape(-1, 3)

        def inside(places):
            """Count the points in the view."""
            lon, lat = places[:, 0], places[:, 1]
            return np.sum(
                (west <= lon) & (lon <= east) & (south <= lat) & (lat <= north)
            )

        assert inside(seen) == inside(whole)
        assert inside(seen) > inside(self._places(web_map))

    def test_a_view_beside_the_cloud_sends_nothing(self):
        """The coarse copy stays."""
        web_map = WebMap().point_cloud(COPC)
        assert _looked_at(web_map, (100, 10, 101, 11), 9) == []

    def test_points_are_coloured_by_a_field(self):
        """Classes 2 and 5 of the scan, ground and trees, each in its own colour and in the key."""
        web_map = WebMap().point_cloud(
            COPC, value_column="classification", scheme="categorical", name="scan"
        )
        held = web_map.layers[0]["data"]["columns"]["color"]
        colours = np.frombuffer(b64decode(held["value"]), dtype=np.uint8).reshape(-1, 4)
        assert len(np.unique(colours, axis=0)) == 2
        assert web_map.last_legend["values"] == [2, 5]
        assert "classification" in web_map.legend().to_html()

    @pytest.mark.parametrize("brightest", [255, 65535])
    def test_the_colours_of_the_scanner_are_used(self, brightest):
        """Most files hold them in two bytes, and some in one."""
        cloud = types.SimpleNamespace(
            count=2,
            red=np.array([0, brightest]),
            green=np.array([0, 0]),
            blue=np.array([brightest, 0]),
        )
        assert CloudInView("a.laz").colours(cloud).tolist() == [
            [0, 0, 255],
            [255, 0, 0],
        ]

    def test_it_is_drawn_again_from_what_was_written_down(self):
        """The figure names the file, and no points."""
        web_map = WebMap().point_cloud(COPC, value_column="z", name="scan")
        figure = web_map.figure_spec
        written = json.loads(json.dumps(figure.to_dict()))
        again = WebMap.from_figure(type(figure).from_dict(written))
        assert again.layers == web_map.layers

    @pytest.mark.parametrize(
        "path, asked, error, says",
        [
            (COPC, {"value_column": "colour"}, ValueError, "choose one of"),
            ("tests/data/none.laz", {}, FileNotFoundError, "none.laz"),
        ],
    )
    def test_what_cannot_be_drawn_is_refused(self, path, asked, error, says):
        """And the map has no layer of it."""
        web_map = WebMap()
        with pytest.raises(error, match=says):
            web_map.point_cloud(path, **asked)
        assert web_map.layer_ids == []

    def test_a_field_the_file_does_not_hold_is_refused(self, monkeypatch):
        """A cloud written without an intensity."""
        from pointclouds import PointCloud

        flat = np.zeros(2)
        whole = PointCloud(x=flat, y=flat, z=flat, crs="EPSG:28992")
        monkeypatch.setattr(PointCloud, "read_file", lambda path: whole)
        web_map = WebMap()
        with pytest.raises(ValueError, match="has no 'intensity'"):
            web_map.point_cloud("a.laz", value_column="intensity")

    def test_a_file_without_points_is_refused(self, monkeypatch):
        """There is nothing to frame the map on."""
        from pointclouds import PointCloud

        none = np.zeros(0)
        whole = PointCloud(x=none, y=none, z=none, crs="EPSG:28992")
        monkeypatch.setattr(PointCloud, "read_file", lambda path: whole)
        web_map = WebMap()
        with pytest.raises(ValueError, match="holds no points"):
            web_map.point_cloud("a.laz")

    def test_the_reader_is_named_when_it_is_missing(self, monkeypatch):
        """With the command that installs it."""
        monkeypatch.setitem(sys.modules, "pointclouds", None)
        web_map = WebMap()
        with pytest.raises(ImportError, match=r"digitalearth\[web\]"):
            web_map.point_cloud(COPC)

    def test_a_file_without_a_crs_needs_one(self, monkeypatch):
        """Its numbers could lie anywhere."""
        from pointclouds import PointCloud

        whole = PointCloud(
            x=np.array([155000.0, 155001]),
            y=np.array([463000.0, 463001]),
            z=np.zeros(2),
        )
        monkeypatch.setattr(PointCloud, "read_file", lambda path: whole)
        web_map = WebMap()
        with pytest.raises(ValueError, match="crs="):
            web_map.point_cloud("a.laz")
        placed = self._places(WebMap().point_cloud("a.laz", crs=28992))
        assert placed[0, :2] == pytest.approx([5.387, 52.155], abs=0.001)

    def test_a_file_on_a_server_is_opened_there(self, monkeypatch):
        """Through the optional helper, which reads only the parts it is asked for."""
        opened = []

        class Remote:
            """What the helper returns: a file that is opened once."""

            def __init__(self, address, mode):
                opened.append((address, mode))

            def open(self):
                """Open the file the address stands for here."""
                return open(COPC, "rb")

        monkeypatch.setitem(sys.modules, "fsspec", types.SimpleNamespace(open=Remote))
        web_map = WebMap().point_cloud("https://a.org/scan.copc.laz")
        assert len(self._places(web_map)) == 1600
        assert opened == [("https://a.org/scan.copc.laz", "rb")]

    def test_the_helper_for_a_server_is_named_when_it_is_missing(self, monkeypatch):
        """With the command that installs it."""
        monkeypatch.setitem(sys.modules, "fsspec", None)
        web_map = WebMap()
        with pytest.raises(ImportError, match=r"pointclouds\[cloud\]"):
            web_map.point_cloud("https://a.org/scan.copc.laz")


class TestATableOfPoints:
    """What a table of points shares with a file."""

    @pytest.fixture
    def wells(self):
        """Return three points with a depth."""
        places = [Point(5 + i, 52) for i in range(3)]
        return gpd.GeoDataFrame({"depth": [1.0, 5.0, 9.0]}, geometry=places, crs=4326)

    @pytest.mark.parametrize("limit", [2, 100])
    def test_a_column_colours_the_points(self, limit, wells, monkeypatch):
        """The same colours, as numbers and as rows."""
        monkeypatch.setattr(columns, "PACKED_FROM", limit)
        layer = WebMap().point_cloud(wells, value_column="depth").layers[0]
        if limit == 2:
            held = layer["data"]["columns"]["color"]
            colours = np.frombuffer(b64decode(held["value"]), dtype=np.uint8).reshape(
                -1, 4
            )
        else:
            colours = np.array([row["color"] for row in layer["data"]])
            assert layer["getColor"] == "@@=color"
        assert colours[0].tolist() == [68, 1, 84, 255]
        assert colours[2].tolist() == [253, 231, 37, 255]

    def test_a_bare_array_has_no_column(self):
        """Said before the map has a layer."""
        web_map = WebMap()
        with pytest.raises(ValueError, match="an array has none"):
            web_map.point_cloud([[5, 52, 0]], value_column="z")
