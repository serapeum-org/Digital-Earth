"""Particles that a wind or a current carries over the map.

The page's clock is run with `node`; `test_web_export_smoke.py` watches the particles move in a browser.
"""

import dataclasses
import json
import shutil
import subprocess

import numpy as np
import pytest

pytest.importorskip("maplibre", reason="the web tier needs the web environment")

from pyramids.dataset import Dataset, GeoReference

from digitalearth.base.spec import DataRef, LayerSpec, Symbology
from digitalearth.web import WebMap
from digitalearth.web.output import htmldoc

WIND = "examples/data/europe_wind_april_2010.tif"


def _component(values, *, west=0.0, cell_size=0.5, epsg=4326):
    """Return one component of a flow as a raster of 20 by 30 cells."""
    return Dataset.from_array(
        np.broadcast_to(np.asarray(values, dtype=float), (20, 30)).copy(),
        geo_ref=GeoReference(
            top_left_corner=(west, 50.0), cell_size=cell_size, epsg=epsg
        ),
        no_data_value=-9999.0,
    )


@pytest.fixture
def eastward():
    """Return the components of a wind of 10 m/s to the east."""
    return _component(10.0), _component(0.0)


def _rows(web_map):
    """Return the paths of the one flow layer, and the seconds they are played over."""
    (layer,) = web_map.layers
    (played,) = [
        args for name, args in web_map.render().to_dict()["calls"] if name == "playFlow"
    ]
    return layer["data"], played[1]["duration"]


def _heads(rows, moment):
    """Return where the particles are that are under way at a moment."""
    under_way = [
        row for row in rows if row["timestamps"][0] <= moment <= row["timestamps"][-1]
    ]
    return [
        [np.interp(moment, row["timestamps"], axis) for axis in zip(*row["path"])]
        for row in under_way
    ]


class TestThePaths:
    """Where the particles go, and when."""

    def test_they_follow_the_flow(self, eastward):
        """An east wind moves nothing to the north."""
        rows, _ = _rows(WebMap().streamlines(*eastward))
        assert len(rows) > 100
        for row in rows:
            lon, lat = np.transpose(row["path"])
            assert (np.diff(lon) > 0).all()
            assert np.ptp(lat) == pytest.approx(0, abs=1e-5)

    def test_as_many_are_under_way_at_every_moment(self):
        """They do not all start at once, so the picture never empties."""
        turning = [
            _component(values)
            for values in (
                np.linspace(-9, 9, 20)[:, None],
                np.linspace(-9, 9, 30)[None, :],
            )
        ]
        rows, duration = _rows(WebMap().streamlines(*turning))
        counts = [len(_heads(rows, moment)) for moment in np.linspace(0, duration, 9)]
        assert min(counts) > 0.7 * max(counts), counts

    def test_the_end_goes_over_into_the_start(self, eastward):
        """The clock starts again without a jump."""
        rows, duration = _rows(WebMap().streamlines(*eastward))
        first, last = (
            np.array(sorted(_heads(rows, moment))) for moment in (0, duration)
        )
        shared = min(len(first), len(last))
        gap = np.abs(first[:, None] - last[None]).max(axis=2).min(axis=1)
        assert np.sum(gap < 1e-3) > 0.9 * shared

    def test_a_tail_is_there_from_the_first_moment(self, eastward):
        """A picture of the page is taken at time 0."""
        (layer,) = WebMap().streamlines(*eastward, trail=0.2).layers
        begin = min(row["timestamps"][0] for row in layer["data"])
        assert begin <= -0.9 * layer["trailLength"]
        assert len(_heads(layer["data"], 0)) > 100

    def test_density_is_how_many_there_are(self, eastward):
        """A tenth of the density draws about a tenth of the particles."""
        many, _ = _rows(WebMap().streamlines(*eastward))
        few, _ = _rows(WebMap().streamlines(*eastward, density=0.1))
        assert len(few) == pytest.approx(0.1 * len(many), rel=0.2)

    def test_the_same_flow_gives_the_same_paths(self, eastward):
        """A figure drawn twice is the same picture."""
        first, again = (_rows(WebMap().streamlines(*eastward))[0] for _ in range(2))
        assert first == again

    def test_a_projected_flow_is_placed(self):
        """A grid in metres ends up where it is on the globe."""
        flow = [_component(speed, cell_size=1000.0, epsg=32631) for speed in (5.0, 5.0)]
        rows, _ = _rows(WebMap().streamlines(*flow))
        lon, lat = np.concatenate([row["path"] for row in rows]).T
        # The equator and 4.5 degrees west of the zone's middle, which is where 0 m east lies.
        assert -2 < lon.min()
        assert lon.max() < -1
        assert np.abs(lat).max() < 1

    def test_a_grid_from_0_to_360_is_on_the_one_world(self):
        """A viewer west of Greenwich counts from -180, and was shown no particle."""
        flow = Dataset.from_array(
            np.full((80, 360), 10.0),
            geo_ref=GeoReference(top_left_corner=(0, 40), cell_size=1.0, epsg=4326),
            no_data_value=-9999.0,
        )
        rows, _ = _rows(WebMap().streamlines(flow, flow))
        lons = [np.array(row["path"])[:, 0] for row in rows]
        assert min(lon.max() for lon in lons) >= -180
        assert max(lon.min() for lon in lons) < 180
        west = np.sum([lon.mean() < 0 for lon in lons])
        assert west == pytest.approx(len(rows) / 2, rel=0.2)

    def test_no_path_of_a_grid_in_metres_goes_round_the_world(self):
        """Its longitudes jump from 180 to -180 where a path crosses the date line."""
        flow = [
            _component(speed, west=2_500_000.0, cell_size=50_000.0, epsg=3832)
            for speed in (10.0, 0.0)
        ]
        rows, _ = _rows(WebMap().streamlines(*flow))
        lons = [np.array(row["path"])[:, 0] for row in rows]
        assert any(lon.max() > 180 for lon in lons)
        assert max(np.abs(np.diff(lon)).max() for lon in lons) < 90

    def test_a_field_and_a_flow_open_on_the_same_place(self):
        """Each is moved onto the one world, and the map would open on all of it if one were not."""
        flow = [_component(speed, west=230.0) for speed in (10.0, 0.0)]
        web_map = WebMap().field(flow[0])
        field = list(web_map._data_bounds)
        west, _, east, _ = web_map.streamlines(*flow)._data_bounds
        assert (field[0], field[2]) == (-130, -115)
        assert (west, east) == pytest.approx((-130, -115), abs=1)

    def test_a_path_across_the_date_line_is_drawn_on_both_sides(self):
        """A viewer close to the line sees one side of it, on either."""
        flow = [_component(speed, west=172.0) for speed in (10.0, 0.0)]
        rows, _ = _rows(WebMap().streamlines(*flow))
        lons = [np.array(row["path"])[:, 0] for row in rows]
        east = sorted(lon[0] for lon in lons if lon.max() >= 180)
        west = sorted(lon[0] + 360 for lon in lons if lon.min() < -180)
        assert len(east) > 10
        assert west == pytest.approx(east)

    def test_both_components_can_come_from_one_file(self):
        """Bands 1 and 22 are the wind to the east and to the north at the same moment."""
        rows, _ = _rows(WebMap().streamlines(WIND, WIND, band=(1, 22)))
        lon, lat = np.concatenate([row["path"] for row in rows]).T
        assert -51 < lon.min()
        assert lon.max() < 51
        assert 29 < lat.min()
        assert lat.max() < 81

    def test_a_duration_is_how_long_a_particle_is_followed(self, eastward):
        """An hour at 10 m/s is 36 km."""
        rows, duration = _rows(WebMap().streamlines(*eastward, duration=3600))
        assert duration == 3600
        metres = [
            (east - west) * 111_320 * np.cos(np.radians(lat))
            for (west, lat), *_, (east, _) in (row["path"] for row in rows)
        ]
        assert max(metres) == pytest.approx(36_000, rel=0.01)


class TestTheDescription:
    """The layer is written down and drawn again."""

    def test_it_is_drawn_again_from_its_figure(self, eastward):
        """The description is all it takes."""
        web_map = WebMap().streamlines(*eastward, color=(9, 8, 7), name="wind")
        again = WebMap.from_figure(web_map.figure_spec)
        assert again.layer_ids == ["wind"]
        assert again.layers == web_map.layers

    def test_the_static_tier_draws_the_same_flow(self):
        """With its own lines, from the same two bands."""
        from digitalearth import to_backend

        web_map = WebMap().streamlines(WIND, WIND, band=(1, 22), name="wind")
        still = to_backend(web_map.figure_spec, "static")
        assert len(still.artist("wind").get_segments()) > 100

    def test_a_flow_of_the_interactive_tier_is_drawn(self, eastward):
        """Its description has a band and a density, and none of this tier's settings."""
        layer = LayerSpec(
            "wind",
            "streamlines",
            source_id="wind",
            symbology=Symbology(
                props={"via": "streamlines", "band": 1, "density": 0.5, "opts": {}}
            ),
        )
        figure = WebMap().figure_spec
        figure = dataclasses.replace(
            figure,
            sources={"wind": DataRef.of(eastward)},
            layers=figure.layers.add(layer),
        )
        (drawn,) = WebMap.from_figure(figure).layers
        assert drawn["@@type"] == "TripsLayer"

    def test_new_data_is_drawn(self, eastward):
        """`set_data` takes the two components, as the builder does."""
        web_map = WebMap().streamlines(*eastward, name="wind")
        before = web_map.layers[0]["data"]
        web_map.set_data("wind", (_component(0.0), _component(10.0)))
        after = web_map.layers[0]["data"]
        assert after != before
        assert after[0]["path"][-1][1] > after[0]["path"][0][1]

    def test_the_page_plays_it_by_itself(self, eastward):
        """Python sends no frames, so a notebook shows it moving without `play()`."""
        web_map = WebMap().streamlines(*eastward, duration=100, name="wind")
        names = [call[0] for call in web_map.render().to_dict()["calls"]]
        assert names.index("playFlow") > names.index("addDeckOverlay")
        assert "DE.replay" in web_map.to_html() or "playFlow" in web_map.to_html()

    @pytest.mark.parametrize("name", ["u", "v"])
    def test_components_on_two_grids_are_refused(self, name, eastward):
        """The message says how to put them on one."""
        flow = dict(zip("uv", eastward))
        flow[name] = _component(1.0, cell_size=0.25)
        web_map = WebMap()
        with pytest.raises(ValueError, match="same grid"):
            web_map.streamlines(**flow)
        assert web_map.layer_ids == []

    @pytest.mark.parametrize(
        "asked, says",
        [
            ({"density": 0}, "density"),
            ({"density": 1.5}, "density"),
            ({"duration": -1}, "duration"),
            ({"trail": 0}, "trail"),
            ({"band": (1, 2, 3)}, "band"),
        ],
    )
    def test_a_setting_out_of_range_is_refused(self, asked, says, eastward):
        """Before anything is traced."""
        web_map = WebMap()
        with pytest.raises(ValueError, match=says):
            web_map.streamlines(*eastward, **asked)

    @pytest.mark.parametrize("duration", [None, 3600])
    @pytest.mark.parametrize("speed", [0.0, -9999.0])
    def test_a_field_that_stands_still_is_refused(self, speed, duration):
        """There is no path to draw, nor in one without a value, however long a particle is followed."""
        still = _component(speed)
        web_map = WebMap()
        with pytest.raises(ValueError, match="stands still"):
            web_map.streamlines(still, still, duration=duration)
        assert web_map.layer_ids == []


class TestTheClock:
    """The page moves the particles."""

    def test_it_sweeps_the_seconds_and_starts_again(self):
        """Ten seconds on the wall are one round, whatever the seconds in the data are."""
        node = shutil.which("node")
        if node is None:
            pytest.skip("node is not installed")
        script = """
        globalThis.window = globalThis;
        class TripsLayer { constructor(props) { this.props = props; } }
        const seen = [];
        class MapboxOverlay {
          constructor() {}
          setProps({ layers }) { seen.push(layers.map((layer) => layer.props.currentTime)); }
        }
        globalThis.deck = { TripsLayer, MapboxOverlay };
        const waiting = [];
        globalThis.requestAnimationFrame = (run) => waiting.push(run);
        """
        layer = {"@@type": "TripsLayer", "id": "wind", "data": [], "currentTime": 0}
        run = f"""
        const map = {{ addControl: () => {{}} }};
        DE.calls.addDeckOverlay(map, [{json.dumps(layer)}]);
        DE.calls.playFlow(map, "wind", {{ duration: 200 }});
        for (const now of [1000, 3500, 10999, 13500]) waiting.shift()(now);
        map._removed = true;
        waiting.shift()(14000);
        console.log(JSON.stringify([seen, waiting.length]));
        """
        assets = [htmldoc._asset(name) for name in htmldoc.RUNTIME_SCRIPTS]
        result = subprocess.run(
            [node, "-"],
            input="\n".join([script, *assets, run]),
            capture_output=True,
            encoding="utf-8",
            check=False,
        )
        assert result.returncode == 0, result.stderr
        seen, waiting = json.loads(result.stdout)
        assert seen == [[0], [50], [pytest.approx(199.98)], [50]]
        assert waiting == 0
