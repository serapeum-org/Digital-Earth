"""A line is laid on the shortest path over the ground, and cut where it crosses the 180th meridian (#879)."""

import geopandas as gpd
from pyramids.feature import FeatureCollection
from shapely.geometry import LineString, MultiLineString

from digitalearth.base.geodesic import along_great_circle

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
        """A projected line cannot cross +-180, so it is densified but never cut (the Rhine, EPSG:3035)."""
        fc = FeatureCollection.read_file("examples/data/rhine_river_centerline.geojson")
        dense = along_great_circle(fc)
        assert len(dense) == len(fc)
        assert dense.epsg == 3035

    def test_a_plain_frame_comes_back_as_a_feature_collection(self):
        """A GeoDataFrame is taken as it is, and the answer is pyramids' own type."""
        frame = gpd.GeoDataFrame(
            {"route": ["r"]}, geometry=[LineString([_AMS, _LAX])], crs=4326
        )
        dense = along_great_circle(frame)
        assert isinstance(dense, FeatureCollection)
        assert len(dense.geometry.iloc[0].coords) == 91
