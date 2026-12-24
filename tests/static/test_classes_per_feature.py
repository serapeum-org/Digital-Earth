"""Classes are cut from one value per feature, however many parts a feature has (#888)."""

import geopandas as gpd
import numpy as np
import pytest
from pyramids.feature import FeatureCollection
from shapely.geometry import LineString, MultiLineString, MultiPolygon, Point, box

from digitalearth.base.spec import Scale
from digitalearth.static import Map

UTM = 32631
SCHEMES = [
    "quantiles",
    "percentiles",
    "natural_breaks",
    "fisher_jenks",
    "std_mean",
    "equal_interval",
]
#: One value per feature, and how many parts each has: the eighth is a state with 56 islands.
VALUES = np.arange(16.0)
PARTS = [1, 2, 1, 3, 1, 1, 9, 56, 1, 4, 1, 1, 2, 1, 1, 1]


def _features(geometry_of) -> FeatureCollection:
    """Return sixteen features of `PARTS` parts, each made by `geometry_of(row, parts)`."""
    shapes = [geometry_of(row, parts) for row, parts in enumerate(PARTS)]
    return FeatureCollection(
        gpd.GeoDataFrame({"size": VALUES}, geometry=shapes, crs=UTM)
    )


def _areas(row: int, parts: int) -> MultiPolygon:
    """Return `parts` squares beside each other."""
    return MultiPolygon(
        [box(2 * i, 2 * row, 2 * i + 1, 2 * row + 1) for i in range(parts)]
    )


def _paths(row: int, parts: int) -> MultiLineString:
    """Return `parts` short lines behind each other."""
    return MultiLineString(
        [LineString([(2 * i, row), (2 * i + 1, row)]) for i in range(parts)]
    )


@pytest.fixture
def scene():
    """A map to draw on, closed at the end."""
    with Map(crs=UTM) as drawn:
        yield drawn


class TestClassesPerFeature:
    """The limits of the classes do not depend on the number of parts."""

    @pytest.mark.parametrize("scheme", SCHEMES)
    @pytest.mark.parametrize(
        "method, geometry_of, asked",
        [
            ("choropleth", _areas, {}),
            ("cartogram", _areas, {"scale": "size"}),
            ("lines", _paths, {}),
            ("sankey", _paths, {}),
        ],
    )
    def test_each_feature_counts_once(self, scene, method, geometry_of, asked, scheme):
        """Every scheme gives the limits of the sixteen values as the table has them."""
        getattr(scene, method)(
            _features(geometry_of), column="size", scheme=scheme, k=3, **asked
        )
        expected = Scale.breaks_of(VALUES, scheme, 3)
        assert scene.last_breaks == pytest.approx(expected)

    @pytest.mark.parametrize(
        "method, asked", [("voronoi", {}), ("quadtree", {"nmax": 1})]
    )
    def test_a_cell_the_clip_cuts_up_counts_once(self, scene, method, asked):
        """Nine cells of which the clip cuts one into eight, and takes two away."""
        places = [Point(x, y) for x in (1, 5, 9) for y in (1, 5, 9)]
        points = FeatureCollection(
            gpd.GeoDataFrame({"size": np.arange(9.0)}, geometry=places, crs=UTM)
        )
        strips = [box(1, 1 + 0.25 * i, 2.5, 1.1 + 0.25 * i) for i in range(6)]
        clip = MultiPolygon([box(3.5, 1, 9, 9), *strips])
        getattr(scene, method)(
            points, column="size", scheme="quantiles", k=3, clip=clip, **asked
        )
        shown = np.unique(scene.artist(scene.layer_ids[0]).get_array())
        assert scene.last_breaks == pytest.approx(
            Scale.breaks_of(shown, "quantiles", 3)
        )

    @pytest.mark.parametrize("method", ["voronoi", "quadtree"])
    def test_a_clip_that_leaves_no_cell(self, scene, method):
        """There is nothing to cut into classes, and the scheme is named."""
        points = gpd.GeoDataFrame(
            {"size": [1.0, 2.0, 3.0]},
            geometry=[Point(1, 1), Point(5, 5), Point(9, 1)],
            crs=UTM,
        )
        draw, points = getattr(scene, method), FeatureCollection(points)
        asked = {"column": "size", "scheme": "quantiles", "clip": box(90, 90, 99, 99)}
        with pytest.raises(ValueError, match="quantiles"):
            draw(points, **asked)

    def test_turning_the_globe_moves_no_limit(self):
        """The areas on the far side count too, so a colour means the same from every side."""
        shapes = [box(-180 + 10 * i, 0, -172 + 10 * i, 8) for i in range(36)]
        areas = gpd.GeoDataFrame({"size": np.arange(36.0)}, geometry=shapes, crs=4326)
        for seen_from in (0, 90):
            with Map(crs=f"+proj=ortho +lat_0=0 +lon_0={seen_from}") as globe:
                globe.choropleth(
                    FeatureCollection(areas), column="size", scheme="quantiles", k=5
                )
                assert globe.last_breaks == pytest.approx([0, 7, 14, 21, 28, 35])

    def test_every_part_has_the_colour_of_its_area(self, scene):
        """The parts are painted with the value of the area they belong to."""
        scene.choropleth(_features(_areas), column="size", scheme="quantiles", k=3)
        painted = scene.artist(scene.layer_ids[0]).get_array()
        assert painted.tolist() == np.repeat(VALUES, PARTS).tolist()

    def test_a_missing_value_is_left_out_of_the_classes(self, scene):
        """The area without a value is drawn, and does not move a limit."""
        areas = _features(_areas)
        areas.loc[7, "size"] = np.nan
        scene.choropleth(areas, column="size", scheme="quantiles", k=3)
        expected = Scale.breaks_of(np.delete(VALUES, 7), "quantiles", 3)
        painted = scene.artist(scene.layer_ids[0]).get_array()
        assert scene.last_breaks == pytest.approx(expected)
        assert np.ma.getmaskarray(np.ma.masked_invalid(painted)).sum() == PARTS[7]

    @pytest.mark.parametrize("scheme", [None, [0, 4, 15], "categorical"])
    def test_what_counts_nothing_is_left_as_asked(self, scene, scheme):
        """No scheme, a list of limits and categories do not go by a count."""
        scene.choropleth(_features(_areas), column="size", scheme=scheme, k=3)
        assert scene.last_breaks == (scheme if isinstance(scheme, list) else None)
