"""A line is laid on the shortest path over the ground, and cut where it crosses the 180th meridian (#879)."""

import geopandas as gpd
import numpy as np
import pytest
from pyramids.feature import FeatureCollection
from shapely.geometry import LineString, MultiLineString

from digitalearth.base.geodesic import (
    _cut_longitude_jumps,
    _meridian_latitude,
    along_great_circle,
)

#: Amsterdam and Los Angeles — a transatlantic route whose geodesic bows north over Greenland.
_AMS = (4.76, 52.31)
_LAX = (-118.41, 33.94)

#: Tokyo and San Francisco — a route whose geodesic crosses the 180th meridian.
_HND = (139.78, 35.55)
_SFO = (-122.38, 37.62)


def _route(start, end):
    """Return a one-row FeatureCollection with a LineString from `start` to `end` (EPSG:4326).

    Args:
        start: The `(lon, lat)` origin.
        end: The `(lon, lat)` destination.

    Returns:
        A pyramids `FeatureCollection` of one `LineString` in EPSG:4326.
    """
    return FeatureCollection(
        gpd.GeoDataFrame(
            {"route": ["r"]}, geometry=[LineString([start, end])], crs=4326
        )
    )


class TestAlongGreatCircle:
    """`along_great_circle` densifies along the geodesic and splits at the antimeridian."""

    def test_amsterdam_to_los_angeles_densifies_over_greenland(self):
        """The densified transatlantic path gains vertices and reaches far north of either endpoint."""
        geom = along_great_circle(_route(_AMS, _LAX)).geometry.iloc[0]
        assert geom.geom_type == "LineString"
        assert len(geom.coords) == 91, (
            "100 km geodesic densification of AMS->LAX is 91 points"
        )
        assert round(max(lat for _lon, lat in geom.coords), 2) == 64.55

    def test_tokyo_to_san_francisco_is_cut_in_two_at_the_meridian(self):
        """A route across +-180 becomes a two-part line that ends at the meridian, not one across the map."""
        dense = along_great_circle(_route(_HND, _SFO))
        assert len(dense) == 1, "the split line must stay one feature"
        geom = dense.geometry.iloc[0]
        assert geom.geom_type == "MultiLineString"
        assert len(geom.geoms) == 2, "the antimeridian crossing splits it in two"
        for part in geom.geoms:
            lons = [lon for lon, _lat in part.coords]
            assert max(lons) - min(lons) < 180.0, "no part spans the whole map"
        assert max(lon for lon, _ in geom.geoms[0].coords) > 179.0
        assert min(lon for lon, _ in geom.geoms[1].coords) < -178.0

    def test_a_short_line_across_the_meridian_splits_without_crashing(self):
        """A crossing on the first segment must not build single-point parts (shapely refuses those)."""
        dense = along_great_circle(_route((179.5, 10.0), (-179.9, 10.2)))
        geom = dense.geometry.iloc[0]
        assert geom.geom_type == "MultiLineString"
        assert len(geom.geoms) == 2, "the crossing splits the short line in two"
        for part in geom.geoms:
            assert len(part.coords) >= 2, (
                "each part is a drawable line, not a lone point"
            )
        assert round(max(lon for lon, _ in geom.geoms[0].coords), 1) == 180.0
        assert round(min(lon for lon, _ in geom.geoms[1].coords), 1) == -180.0

    def test_a_westbound_short_crossing_leaves_the_meridian_at_minus_180(self):
        """A crossing the other way (west over -180) exits at -180 and re-enters at +180."""
        geom = along_great_circle(_route((-179.9, 10.0), (179.5, 10.2))).geometry.iloc[
            0
        ]
        assert geom.geom_type == "MultiLineString"
        assert len(geom.geoms) == 2
        assert round(min(lon for lon, _ in geom.geoms[0].coords), 1) == -180.0
        assert round(max(lon for lon, _ in geom.geoms[1].coords), 1) == 180.0

    def test_a_geographic_multipart_line_splits_only_its_crossing_part(self):
        """Each part of a multi-line is densified; only the one crossing +-180 is cut, the rest kept."""
        mls = MultiLineString(
            [[(179.0, 10.0), (-179.0, 10.5)], [(0.0, 0.0), (1.0, 1.0)]]
        )
        fc = FeatureCollection(gpd.GeoDataFrame({"r": ["m"]}, geometry=[mls], crs=4326))
        geom = along_great_circle(fc).geometry.iloc[0]
        assert geom.geom_type == "MultiLineString"
        assert len(geom.geoms) == 3, (
            "the crossing part splits in two, the other part stays whole"
        )

    def test_a_row_without_a_geometry_is_skipped_and_the_rest_drawn(self):
        """`geodesic_segmentize` refuses a null geometry, so the empty row is dropped and the rest densified."""
        fc = FeatureCollection(
            gpd.GeoDataFrame(
                {"route": ["ams-lax", "missing"]},
                geometry=[LineString([_AMS, _LAX]), None],
                crs=4326,
            )
        )
        dense = along_great_circle(fc)
        assert list(dense["route"]) == ["ams-lax"], (
            "the missing-geometry row is skipped"
        )
        assert len(dense.geometry.iloc[0].coords) == 91

    def test_a_projected_multipart_layer_is_densified_without_splitting(self):
        """A projected line that stays clear of +-180 is densified in its own CRS (the Rhine, EPSG:3035)."""
        fc = FeatureCollection.read_file("examples/data/rhine_river_centerline.geojson")
        dense = along_great_circle(fc)
        assert len(dense) == len(fc)
        assert dense.epsg == 3035

    def test_a_projected_line_over_the_meridian_is_cut_too(self):
        """Tokyo to San Francisco stored in EPSG:3857 is cut like the same line stored in lon/lat.

        Test scenario:
            The path leaves the map at one edge and comes back at the other. Uncut, the step between the two
            is 358.7 degrees of longitude, drawn as a line across the whole map.
        """
        route = gpd.GeoDataFrame(
            {"route": ["tyo-sfo"]},
            geometry=[LineString([(139.78, 35.55), (-122.38, 37.62)])],
            crs=4326,
        )
        dense = along_great_circle(FeatureCollection(route.to_crs(3857)))
        assert list(dense["route"]) == ["tyo-sfo"]
        assert dense.epsg == 4326, "a line that was cut is handed back in lon/lat"
        parts = [np.asarray(part.coords)[:, 0] for part in dense.geometry.iloc[0].geoms]
        assert [(round(part[0]), round(part[-1])) for part in parts] == [
            (140, 180),
            (-180, -122),
        ]
        assert max(float(np.abs(np.diff(part)).max()) for part in parts) < 2.0

    def test_projected_rows_of_which_one_crosses_come_back_together(self):
        """One row that is cut moves every row to lon/lat, and only that row becomes a two-part line.

        Test scenario:
            A collection has one CRS, so the line that stays clear of the meridian is handed back in degrees
            too. Both rows keep their place, their label and their columns, and the geometry column its name.
        """
        routes = gpd.GeoDataFrame(
            {"route": ["ams-lax", "tyo-sfo"]},
            geometry=[LineString([_AMS, _LAX]), LineString([_HND, _SFO])],
            crs=4326,
            index=[7, 9],
        ).rename_geometry("path")
        dense = along_great_circle(FeatureCollection(routes.to_crs(3857)))
        assert dense.epsg == 4326, f"expected lon/lat, got EPSG:{dense.epsg}"
        assert dict(dense["route"]) == {7: "ams-lax", 9: "tyo-sfo"}
        assert list(dense.columns) == ["route", "path"], (
            f"the geometry column should keep its name, got {list(dense.columns)}"
        )
        whole, cut = dense.geometry
        assert whole.geom_type == "LineString", (
            f"the row that does not cross should stay one line, got {whole.geom_type}"
        )
        assert whole.coords[0] == pytest.approx(_AMS)
        assert whole.coords[-1] == pytest.approx(_LAX)
        assert cut.geom_type == "MultiLineString"
        assert len(cut.geoms) == 2

    def test_a_line_cut_in_another_geographic_crs_keeps_that_crs(self):
        """Lines already in degrees are cut where they are, so NAD83 is not exchanged for EPSG:4326."""
        route = gpd.GeoDataFrame(
            {"route": ["tyo-sfo"]}, geometry=[LineString([_HND, _SFO])], crs=4269
        )
        dense = along_great_circle(FeatureCollection(route))
        assert dense.epsg == 4269, f"expected NAD83, got EPSG:{dense.epsg}"
        assert len(dense.geometry.iloc[0].geoms) == 2

    @pytest.mark.parametrize("geometry", [[], [None]], ids=["no-rows", "no-geometry"])
    def test_a_projected_collection_with_nothing_to_draw_comes_back_empty(
        self, geometry
    ):
        """With no line left there is nothing to densify or cut, and the answer is empty in its own CRS.

        Args:
            geometry: The geometry column, holding no line.
        """
        frame = gpd.GeoDataFrame(
            {"route": ["r"] * len(geometry)}, geometry=geometry, crs=3857
        )
        dense = along_great_circle(FeatureCollection(frame))
        assert len(dense) == 0, f"expected no rows, got {len(dense)}"
        assert dense.epsg == 3857, f"expected EPSG:3857, got EPSG:{dense.epsg}"
        assert list(dense.columns) == ["route", "geometry"]

    def test_a_plain_frame_comes_back_as_a_feature_collection(self):
        """A GeoDataFrame is taken as it is, and the answer is pyramids' own type."""
        frame = gpd.GeoDataFrame(
            {"route": ["r"]}, geometry=[LineString([_AMS, _LAX])], crs=4326
        )
        dense = along_great_circle(frame)
        assert isinstance(dense, FeatureCollection)
        assert len(dense.geometry.iloc[0].coords) == 91

    def test_the_two_parts_meet_on_the_meridian_where_the_line_crosses_it(self):
        """The cut ends one part and starts the other at one latitude, the one the segment crosses +-180 at.

        Test scenario:
            The line from (179.5, 10.0) to (-179.9, 10.2) is shorter than the 100 km step, so it stays one
            segment 0.6 degrees of longitude long. It reaches the meridian after 0.5 of them, five sixths of
            the way along, so at latitude 10 + 0.2 * 5 / 6.
        """
        geom = along_great_circle(_route((179.5, 10.0), (-179.9, 10.2))).geometry.iloc[
            0
        ]
        crossing = 10.0 + 0.2 * 5 / 6
        leaves, enters = geom.geoms[0].coords[-1], geom.geoms[1].coords[0]
        assert leaves == pytest.approx((180.0, crossing)), (
            f"the first part should end on the meridian at {crossing}, got {leaves}"
        )
        assert enters == pytest.approx((-180.0, crossing)), (
            f"the second part should start on the meridian at {crossing}, got {enters}"
        )

    @pytest.mark.filterwarnings("error::UserWarning")
    def test_a_row_with_an_empty_geometry_is_skipped_like_a_missing_one(self):
        """An empty line is not a line to densify, so its row is dropped and the rest densified.

        Test scenario:
            `geodesic_segmentize` refuses an empty geometry as it refuses a missing one. Asking the column
            which rows are missing made geopandas warn the caller about its own `notna()`, so a warning
            fails this test.
        """
        fc = FeatureCollection(
            gpd.GeoDataFrame(
                {"route": ["ams-lax", "empty"]},
                geometry=[LineString([_AMS, _LAX]), LineString()],
                crs=4326,
            )
        )
        dense = along_great_circle(fc)
        assert list(dense["route"]) == ["ams-lax"], (
            f"the empty-geometry row should be skipped, got {list(dense['route'])}"
        )

    def test_the_callers_collection_is_left_as_it_was(self):
        """Densifying builds a new collection; the one passed in keeps its two-point line.

        Test scenario:
            A builder keeps the caller's own line and densifies it each time the layer is drawn, so the dense
            path must not be written back into what was handed in.
        """
        route = _route(_HND, _SFO)
        along_great_circle(route)
        geom = route.geometry.iloc[0]
        assert (geom.geom_type, len(geom.coords)) == ("LineString", 2), (
            f"the input line should be untouched, got a {geom.geom_type}"
        )


class TestCutLongitudeJumps:
    """`_cut_longitude_jumps` splits one run of vertices where two neighbours jump the 180th meridian."""

    def test_a_line_that_never_jumps_is_one_run_of_its_own_vertices(self):
        """Steps of less than 180 degrees are real steps, so the line comes back whole."""
        line = [(0.0, 0.0), (90.0, 10.0), (170.0, 20.0)]
        runs = _cut_longitude_jumps(line)
        assert runs == [line], f"expected one run holding every vertex, got {runs}"

    @pytest.mark.parametrize(
        ("line", "expected"),
        [
            (
                [(178.0, 10.0), (179.0, 10.0), (-179.0, 12.0), (-178.0, 12.0)],
                [
                    [(178.0, 10.0), (179.0, 10.0), (180.0, 11.0)],
                    [(-180.0, 11.0), (-179.0, 12.0), (-178.0, 12.0)],
                ],
            ),
            (
                [(-178.0, 12.0), (-179.0, 12.0), (179.0, 10.0), (178.0, 10.0)],
                [
                    [(-178.0, 12.0), (-179.0, 12.0), (-180.0, 11.0)],
                    [(180.0, 11.0), (179.0, 10.0), (178.0, 10.0)],
                ],
            ),
        ],
        ids=["eastbound", "westbound"],
    )
    def test_a_jump_is_cut_and_both_runs_carry_the_meridian_point(self, line, expected):
        """The run before the jump ends on the meridian and the run after it starts there.

        Args:
            line: Four vertices whose middle step crosses the 180th meridian.
            expected: The two runs, each closed by the point where the step meets the meridian.

        Test scenario:
            The middle step runs from latitude 10 to 12 (or back) and the meridian is halfway along it, so
            both runs get a vertex at latitude 11: at +180 on the eastern side, -180 on the western.
        """
        runs = _cut_longitude_jumps(line)
        assert runs == expected, f"expected {expected}, got {runs}"

    def test_a_line_that_crosses_and_comes_back_is_three_runs(self):
        """Every jump is cut, so the middle run both starts and ends on the meridian."""
        runs = _cut_longitude_jumps([(179.0, 0.0), (-179.0, 2.0), (179.0, 4.0)])
        expected = [
            [(179.0, 0.0), (180.0, 1.0)],
            [(-180.0, 1.0), (-179.0, 2.0), (-180.0, 3.0)],
            [(180.0, 3.0), (179.0, 4.0)],
        ]
        assert runs == expected, f"expected {expected}, got {runs}"

    def test_a_step_of_exactly_180_degrees_is_not_a_jump(self):
        """Only a step further than 180 degrees is a jump, so half the way round is left as one run."""
        line = [(0.0, 0.0), (180.0, 0.0)]
        runs = _cut_longitude_jumps(line)
        assert runs == [line], f"a 180 degree step should not be cut, got {runs}"


class TestMeridianLatitude:
    """`_meridian_latitude` interpolates where a segment across the 180th meridian meets it."""

    @pytest.mark.parametrize(
        ("previous", "current", "exit_lon", "expected"),
        [
            ((179.0, 10.0), (-179.0, 12.0), 180.0, 11.0),
            ((-179.0, 10.0), (179.0, 12.0), -180.0, 11.0),
            ((179.5, 0.0), (-178.5, 4.0), 180.0, 1.0),
            ((-179.5, 4.0), (178.5, 0.0), -180.0, 3.0),
            ((179.0, -5.0), (-179.0, -5.0), 180.0, -5.0),
        ],
        ids=[
            "eastbound-halfway",
            "westbound-halfway",
            "eastbound-a-quarter-along",
            "westbound-a-quarter-along-falling",
            "level",
        ],
    )
    def test_the_crossing_is_interpolated_along_the_segment(
        self, previous, current, exit_lon, expected
    ):
        """The latitude is the share of the latitude change that the longitude has covered at the meridian.

        Args:
            previous: The `(lon, lat)` vertex before the jump.
            current: The `(lon, lat)` vertex after it.
            exit_lon: The meridian the segment leaves through.
            expected: The latitude it crosses at.

        Test scenario:
            Each segment is two degrees of longitude long once `current` is unwrapped past the meridian, and
            starts one degree or half a degree short of it, so the crossing is a half or a quarter of the
            way from the first latitude to the second.
        """
        result = _meridian_latitude(previous, current, exit_lon)
        assert result == pytest.approx(expected), f"expected {expected}, got {result}"

    def test_numpy_coordinates_give_a_plain_float(self):
        """Coordinates read from an array come back as the Python float the function is annotated with."""
        result = _meridian_latitude(
            (np.float64(179.0), np.float64(10.0)),
            (np.float64(-179.0), np.float64(12.0)),
            180.0,
        )
        assert type(result) is float, f"expected a plain float, got {type(result)}"
        assert result == 11.0, f"expected the crossing at 11.0, got {result}"
