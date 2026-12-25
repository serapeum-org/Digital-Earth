"""The holes of a polygon on a static map: what lies in one shows, and is not painted over."""

import geopandas as gpd
import numpy as np
import pytest
from matplotlib.path import Path
from shapely.geometry import (
    GeometryCollection,
    LineString,
    MultiPolygon,
    Point,
    Polygon,
    box,
)

from digitalearth import Map
from digitalearth.static.builders.vector import _clipped, _PolygonParts

LAKE = box(4, 4, 6, 6)
#: Shapely accepts a hole written either way round, so both have to be cut out.
RINGS = {
    "one way": Polygon(box(0, 0, 10, 10).exterior, [LAKE.exterior]),
    "the other": Polygon(box(0, 0, 10, 10).exterior, [LAKE.exterior.coords[::-1]]),
}


def _color(m, x, y):
    """Return the colour a map has at a place."""
    m.fig.canvas.draw()
    pixels = np.asarray(m.fig.canvas.buffer_rgba())
    column, row = m.ax.transData.transform((x, y))
    return tuple(pixels[pixels.shape[0] - 1 - int(row), int(column), :3].tolist())


class TestAnAreaInsideAnother:
    """An enclave, or a lake, is drawn before or after the area around it."""

    @pytest.mark.parametrize("ring", RINGS.values(), ids=RINGS)
    def test_a_choropleth_shows_both(self, ring):
        """The inner area is drawn first, so a filled hole would cover it."""
        areas = gpd.GeoDataFrame(
            {"pop": [1.0, 2.0, 3.0]},
            geometry=[LAKE, ring, box(20, 0, 30, 10)],
            crs=4326,
        )
        m = Map(crs=4326)
        m.choropleth(areas, "pop", scheme="equal_interval", k=3, cmap="viridis")
        inner, around, far = _color(m, 5, 5), _color(m, 2, 2), _color(m, 25, 5)
        assert len({inner, around, far}) == 3
        assert inner == (68, 1, 84), "the lowest class has the first colour"

    def test_a_continuous_ramp_and_a_part_of_a_multipolygon(self):
        """The hole belongs to the second part, and the first has none."""
        parts = MultiPolygon([box(20, 0, 30, 10), RINGS["one way"]])
        areas = gpd.GeoDataFrame({"pop": [1.0]}, geometry=[parts], crs=4326)
        m = Map(crs=4326).choropleth(areas, "pop")
        assert _color(m, 5, 5) == (255, 255, 255)
        assert _color(m, 2, 2) == _color(m, 25, 5) != (255, 255, 255)

    @pytest.mark.parametrize("column", ["n", None])
    def test_a_cartogram_keeps_the_hole(self, column):
        """It is scaled with the area around it, whether that is coloured or only outlined."""
        areas = gpd.GeoDataFrame(
            {"n": [1.0, 2.0]}, geometry=[box(20, 0, 30, 10), RINGS["one way"]], crs=4326
        )
        m = Map(crs=4326).cartogram(areas, "n", column=column, limits=(1.0, 1.0))
        assert _color(m, 5, 5) == (255, 255, 255)
        lines = [(path.codes == Path.MOVETO).sum() for path in m.artist().get_paths()]
        assert lines == [1, 2]

    def test_an_outline_is_drawn_around_the_hole_too(self):
        """`polygons` draws lines only: one around the area and one around the hole."""
        areas = gpd.GeoDataFrame(geometry=[RINGS["one way"]], crs=4326)
        m = Map(crs=4326).polygons(areas)
        (path,) = m.artist().get_paths()
        assert (path.codes == Path.MOVETO).sum() == 2

    @pytest.mark.parametrize(
        ("draw", "places"),
        [
            (
                lambda m, wells, clip: m.voronoi(wells, column="v", clip=clip),
                [(2, 2), (30, 30)],
            ),
            (
                lambda m, wells, clip: m.quadtree(wells, column="v", clip=clip),
                [(0, 0), (10, 10)],
            ),
        ],
        ids=["voronoi", "quadtree"],
    )
    def test_a_cell_clipped_to_an_area_with_a_lake(self, draw, places):
        """The cell holds the whole lake, so no edge of the clip shows it."""
        wells = gpd.GeoDataFrame(
            {"v": [1.0, 2.0]}, geometry=[Point(place) for place in places], crs=4326
        )
        clip = gpd.GeoDataFrame(geometry=[RINGS["one way"]], crs=4326)
        m = draw(Map(crs=4326), wells, clip)
        assert _color(m, 5, 5) == (255, 255, 255)
        assert _color(m, 2, 2) != (255, 255, 255)


@pytest.mark.parametrize("ring", RINGS.values(), ids=RINGS)
def test_a_density_clipped_to_an_area_with_a_lake_leaves_it_out(ring):
    """The boundary cuts its bands off at the shore of the lake as it does at the outer edge."""
    places = np.random.default_rng(0).normal(5, 2, (300, 2))
    seen = gpd.GeoDataFrame(geometry=[Point(*place) for place in places], crs=4326)
    clip = gpd.GeoDataFrame(geometry=[ring], crs=4326)
    m = Map(crs=4326).kde(seen, clip=clip, shade=True, levels=5)
    assert _color(m, 5, 5) == (255, 255, 255)
    assert _color(m, 3.5, 5) != (255, 255, 255)


class TestPolygonParts:
    """The rings a layer is drawn from, and which row each is of."""

    def test_every_part_is_counted_for_its_own_row(self):
        """A geometry gives none, one or several polygons."""
        parts = _PolygonParts.of(
            [
                MultiPolygon([box(0, 0, 1, 1), box(2, 2, 3, 3)]),
                Polygon(),
                RINGS["one way"],
            ]
        )
        assert parts.owners.tolist() == [0, 0, 2]
        assert [len(holes) for holes in parts.holes] == [0, 0, 1]

    def test_what_has_no_area_is_not_drawn(self):
        """A cell that meets the edge of a clip only touches it, which leaves a line."""
        line = LineString([(0, 0), (1, 1)])
        parts = _PolygonParts.of([line, Point(0, 0), GeometryCollection([line])])
        assert (parts.outlines, parts.holes, parts.owners.tolist()) == ([], [], [])

    def test_the_far_side_of_a_globe_is_left_out(self):
        """A place a projection cannot show has no finite coordinates."""
        square = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]])
        far = square + np.inf
        parts = _PolygonParts(
            [square, far, square], [[far, square], [], []], np.arange(3)
        ).placed()
        assert parts.owners.tolist() == [0, 2]
        assert [len(holes) for holes in parts.holes] == [1, 0]

    def test_a_clipped_cell_keeps_the_row_it_came_from(self):
        """The first cell lies beside the boundary and the second is cut in two by it."""
        cells = [box(0, 0, 1, 1), box(5, 5, 9, 6)]
        boundary = MultiPolygon([box(5, 0, 6, 9), box(8, 0, 9, 9)])
        parts = _PolygonParts.of(_clipped(cells, boundary))
        assert parts.owners.tolist() == [1, 1]
        assert _clipped(cells, None) == cells
