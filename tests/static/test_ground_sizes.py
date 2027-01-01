"""`points(size=GroundRadius(...))` and its two companions: points at their size on the ground (#966)."""

import json

import geopandas as gpd
import numpy as np
import pytest
from matplotlib.collections import PolyCollection
from matplotlib.colors import to_hex
from pyramids.feature import FeatureCollection
from shapely.geometry import LineString, Point

from digitalearth import GroundEllipse, GroundRadius, GroundRectangle
from digitalearth.base.spec import FigureSpec
from digitalearth.static import Map

#: A place next to the 180th meridian, where half of a shape around it is on the other end of the map.
EDGE = Point(179.9, 0)


def _places(*points, **columns):
    """Return places at these points."""
    return FeatureCollection(gpd.GeoDataFrame(columns, geometry=list(points), crs=4326))


def _widths(m):
    """Return how wide each drawn shape is, in the units of the map."""
    return [float(np.ptp(path.vertices[:, 0])) for path in m.artist().get_paths()]


def _fills(m):
    """Return the fill of each drawn shape."""
    m.fig.canvas.draw()
    return [to_hex(each, keep_alpha=True) for each in m.artist().get_facecolor()]


@pytest.mark.parametrize(
    "size, width",
    [
        (GroundRadius(500_000), 1_000_000),
        (GroundEllipse(500_000, 200_000, bearing=90), 1_000_000),
        (GroundEllipse(500_000, 200_000), 400_000),
        (GroundRectangle(400_000, 200_000), 400_000),
        (GroundRectangle(400_000, 200_000, bearing=90), 200_000),
    ],
    ids=str,
)
def test_a_shape_over_the_180th_meridian_has_its_size(size, width):
    """In one piece: its two halves are not a world apart."""
    with Map(crs=3857) as m:
        m.points(_places(EDGE), size=size)
        assert isinstance(m.artist(), PolyCollection)
        assert _widths(m) == [pytest.approx(width, abs=1000)]


def test_a_map_in_degrees_keeps_it_whole_too():
    """The shape runs past 180 degrees."""
    with Map(crs=4326) as m:
        m.points(_places(EDGE), size=GroundRadius(500_000))
        assert _widths(m) == [pytest.approx(8.98, abs=0.01)]


def test_a_globe_leaves_out_what_it_hides():
    """A place on the far side has no shape, and the other keeps its own colour."""
    places = _places(EDGE, Point(10, 60), v=[1.0, 2.0])
    with Map(crs="+proj=ortho +lon_0=10 +lat_0=50") as m:
        m.points(places, size=GroundRadius(500_000), column="v")
        assert len(m.artist().get_paths()) == 1
        assert m.artist().get_array().tolist() == [2.0]


def test_shapes_that_all_fall_over_the_edge_are_skipped():
    """The place shows but its circle does not fit: a warning and no layer, as for a hidden place."""
    with Map(crs="+proj=ortho +lon_0=0 +lat_0=0") as m:
        m.points(_places(Point(89, 0)), size=GroundRadius(500_000))
        assert m.layer_ids == []


def test_an_empty_point_has_no_shape():
    """It is left out with its value, and a table of nothing else is skipped."""
    with Map(crs=3857) as m:
        places = _places(Point(), Point(5, 5), v=[1.0, 2.0])
        m.points(places, size=GroundRadius(1000), column="v")
        assert m.artist().get_array().tolist() == [2.0]
    with Map(crs=3857) as m:
        m.points(_places(Point()), size=GroundRadius(1000))
        assert m.layer_ids == []


class TestARadiusPerPlace:
    """`GroundRadius("column")` reads each radius from the table."""

    PLACES = {"r": [1_000.0, np.nan, 4_000.0, -5.0, 4_000.0], "v": list("abcde")}

    def test_the_largest_come_first_and_one_without_is_left_out(self):
        """So a small circle is drawn over a large one."""
        places = _places(*(Point(i, 0) for i in range(5)), **self.PLACES)
        with Map(crs=3857) as m:
            m.points(places, size=GroundRadius("r"))
            assert _widths(m) == pytest.approx([8000, 8000, 2000], rel=0.01)
            left = [path.vertices[:, 0].mean() for path in m.artist().get_paths()]
            assert np.round(np.array(left) / 111_320).tolist() == [2, 4, 0]

    def test_a_table_without_one_is_refused(self):
        """Rather than drawn as an empty layer."""
        places, size = _places(Point(0, 0), r=[0.0]), GroundRadius("r")
        with Map(crs=3857) as m:
            with pytest.raises(ValueError, match="no point has a positive radius"):
                m.points(places, size=size)

    def test_a_column_of_text_is_named(self):
        """Rather than failing to turn a word into a number."""
        places, size = _places(Point(0, 0), r=["wide"]), GroundRadius("r")
        with Map(crs=3857) as m:
            with pytest.raises(ValueError, match=r"Map\.points\(\).*size='r'"):
                m.points(places, size=size)

    def test_a_missing_column_is_named(self):
        """With the columns there are."""
        places, size = _places(Point(0, 0), r=[1.0]), GroundRadius("rr")
        with Map(crs=3857) as m:
            with pytest.raises(KeyError, match=r"size='rr'.*available: \['r'\]"):
                m.points(places, size=size)


class TestTheirColours:
    """As for markers: a column, one colour, or the numbers the table carries."""

    PLACES = [Point(i, 0) for i in range(3)]

    def test_a_column_is_classified_over_every_place(self):
        """The one on the far side counts for the classes, as it does in `choropleth`."""
        values = [0.0, 1.0, 2.0, 30.0]
        places = _places(*self.PLACES, Point(180, 0), v=values)
        with Map(crs="+proj=ortho +lon_0=0 +lat_0=0") as m:
            m.points(
                places,
                size=GroundRadius(1000),
                column="v",
                scheme="equal_interval",
                k=3,
            )
            assert m.last_breaks == [0.0, 10.0, 20.0, 30.0]

    def test_categories_get_a_legend(self):
        """The same swatches as for markers."""
        places = _places(*self.PLACES, use=["farm", "town", "farm"])
        with Map(crs=3857) as m:
            m.points(
                places, size=GroundRadius(1000), column="use", scheme="categorical"
            )
            names = [each.get_text() for each in m.ax.get_legend().get_texts()]
            assert names == ["farm", "town"]
            fills = _fills(m)
            assert fills[0] == fills[2] != fills[1]

    @pytest.mark.parametrize(
        "asked, fill",
        [
            ({}, "#1f77b480"),
            ({"color": "red"}, "#ff000080"),
            ({"color": "red", "opacity": 0.2}, "#ff000033"),
            ({"color": (1, 0, 0, 0.2)}, "#ff000033"),
        ],
    )
    def test_one_colour_is_half_see_through(self, asked, fill):
        """So that shapes that overlap can be told apart, unless the caller says otherwise."""
        with Map(crs=3857) as m:
            m.points(_places(*self.PLACES), size=GroundRadius(1000), **asked)
            assert set(_fills(m)) == {fill}

    @pytest.mark.parametrize(
        "asked, edge", [({}, "#ff000080"), ({"opacity": 1.0}, "#ff0000ff")]
    )
    def test_an_outline_without_a_fill(self, asked, edge):
        """`color="none"` leaves the fill out, and the outline keeps its own opacity."""
        places, size = _places(*self.PLACES), GroundRadius(1000)
        with Map(crs=3857) as m:
            m.points(places, size=size, color="none", edgecolor="red", **asked)
            assert _fills(m) == []
            drawn = m.artist().get_edgecolor()
            assert {to_hex(each, keep_alpha=True) for each in drawn} == {edge}


class TestWhatIsRefused:
    """Each with a reason."""

    @pytest.mark.parametrize(
        "asked", [{"size_column": "v"}, {"shade": True}], ids=["size_column", "shade"]
    )
    def test_a_second_size(self, asked):
        """A shape on the ground has one size, and a density image has none."""
        places, size = _places(EDGE, v=[1.0]), GroundRadius(1000)
        with Map(crs=3857) as m:
            with pytest.raises(ValueError, match="size"):
                m.points(places, size=size, **asked)

    def test_a_line(self):
        """Only a point has a circle around it."""
        lines, size = _places(LineString([(0, 0), (1, 1)])), GroundRadius(1000)
        with Map(crs=3857) as m:
            with pytest.raises(ValueError, match="point"):
                m.points(lines, size=size)

    def test_a_style_file(self):
        """It measures a marker in pixels."""
        with Map(crs=3857) as m:
            m.points(_places(EDGE), size=GroundRadius(1000), name="sites")
            with pytest.raises(ValueError, match="'sites'.*on the ground"):
                m.layer_style("sites")


@pytest.mark.parametrize(
    "size",
    [
        GroundRadius(1000),
        GroundRadius("r"),
        GroundEllipse(1000, 500, 30),
        GroundRectangle(1000, 500, 30),
    ],
    ids=str,
)
def test_a_stored_figure_draws_them_again(size, tmp_path):
    """The size is part of the layer's description."""
    path = tmp_path / "places.geojson"
    _places(Point(0, 0), Point(5, 5), r=[1000.0, 2000.0]).to_file(path)
    with Map(crs=3857) as m, Map(crs=3857) as again:
        m.points(str(path), size=size, color="red")
        stored = json.loads(json.dumps(m.figure_spec.to_dict()))
        again.draw_figure(FigureSpec.from_dict(stored))
        assert _widths(again) == _widths(m)
        assert _fills(again) == _fills(m)
