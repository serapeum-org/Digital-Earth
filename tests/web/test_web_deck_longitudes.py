"""Layers on the graphics card whose longitudes count from 0 to 360 are drawn where `points()` draws them (#943).

The browser wraps the coordinates of an ordinary layer onto the one world, and leaves those of a layer on the graphics
card as they come. What is sent for a shape at 255 degrees east is therefore compared with what is sent for the same
shape at 105 degrees west. The longitudes are whole quarters of a degree, so the two are equal to the last digit.
"""

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import LineString, Point, Polygon, box

pytest.importorskip("maplibre", reason="the web tier needs the web environment")

from digitalearth.web import WebMap
from digitalearth.web.builders import columns
from digitalearth.web.builders.deckrows import in_range


def _cities(turn=0.0):
    """Return Denver, Dallas and Chicago, `turn` degrees further east."""
    places = [(-105.0, 39.75), (-96.5, 32.75), (-87.75, 42.0)]
    return gpd.GeoDataFrame(
        {"people": [7.0, 13.0, 27.0]},
        geometry=[Point(lon + turn, lat) for lon, lat in places],
        crs=4326,
    )


def _roads(turn=0.0):
    """Return two lines with a time at each corner."""
    lines = [[(-105.0, 39.75), (-96.5, 32.75)], [(-96.5, 32.75), (-87.75, 42.0)]]
    return gpd.GeoDataFrame(
        {"times": [[0, 1], [1, 2]]},
        geometry=[LineString([(lon + turn, lat) for lon, lat in e]) for e in lines],
        crs=4326,
    )


def _states(turn=0.0):
    """Return two squares, one of them with a hole."""
    holed = box(-109 + turn, 37, -102 + turn, 41)
    hole = box(-106 + turn, 38, -105 + turn, 39)
    return gpd.GeoDataFrame(
        geometry=[
            Polygon(holed.exterior.coords, [hole.exterior.coords]),
            box(-92 + turn, 37, -87 + turn, 42),
        ],
        crs=4326,
    )


def _walls(turn=0.0):
    """Return one upright wall."""
    lon = -105.0 + turn
    ends = [(lon, 0), (lon + 0.25, 0), (lon + 0.25, 9), (lon, 9)]
    corners = [(along, 39.75, up) for along, up in ends]
    return gpd.GeoDataFrame({"part": ["wall"]}, geometry=[Polygon(corners)], crs=4326)


def _mesh(turn=0.0):
    """Return a mesh of three triangles."""
    from pyramids.netcdf.ugrid.connectivity import Connectivity
    from pyramids.netcdf.ugrid.mesh import Mesh2d

    return Mesh2d(
        node_x=np.array([0.0, 1.0, 1.0, 0.0, 2.0]) - 105 + turn,
        node_y=np.array([0.0, 0.0, 1.0, 1.0, 0.5]) + 39.75,
        face_node_connectivity=Connectivity(
            data=np.array([[0, 1, 2, 3], [1, 4, 2, -1]]),
            fill_value=-1,
            cf_role="face_node_connectivity",
            original_start_index=0,
        ),
    )


def _grid_points(turn=0.0):
    """Return the cities as an array of longitude, latitude and height."""
    return [[p.x, p.y, 5.0] for p in _cities(turn).geometry]


#: Every layer on the graphics card that is given longitudes.
BUILDERS = {
    "deck_scatter": lambda m, turn: m.deck_scatter(_cities(turn)),
    "deck_polygons": lambda m, turn: m.deck_polygons(_states(turn)),
    "hexbin": lambda m, turn: m.hexbin(_cities(turn), weight="people"),
    "gridbin": lambda m, turn: m.gridbin(_cities(turn)),
    "density_contours": lambda m, turn: m.density_contours(_cities(turn)),
    "arcs": lambda m, turn: m.arcs(_roads(turn)),
    "trips": lambda m, turn: m.trips(_roads(turn), timestamps="times"),
    "columns": lambda m, turn: m.columns(_cities(turn), height="people"),
    "point_cloud": lambda m, turn: m.point_cloud(_cities(turn), z_column="people"),
    "point_cloud, an array": lambda m, turn: m.point_cloud(_grid_points(turn)),
    "trimesh": lambda m, turn: m.trimesh(_mesh(turn)),
    "buildings": lambda m, turn: m.buildings(_walls(turn)),
    "gltf": lambda m, turn: m.gltf("https://a.example/m.glb", -105 + turn, 39.75),
}


def _sent(name, turn):
    """Return the one layer a page is sent."""
    (layer,) = BUILDERS[name](WebMap(), turn).layers
    return layer


class TestLongitudesFrom0To360:
    """What is sent does not depend on how the longitudes are counted."""

    @pytest.mark.parametrize("turn", [360.0, 720.0, -360.0])
    @pytest.mark.parametrize("name", BUILDERS)
    def test_the_same_shapes_are_sent(self, name, turn):
        """255 degrees east is 105 degrees west, and so is one turn further."""
        assert _sent(name, turn) == _sent(name, 0.0)

    @pytest.mark.parametrize("name", ["deck_scatter", "deck_polygons", "point_cloud"])
    def test_a_large_table_too(self, name, monkeypatch):
        """It goes as numbers instead of as text."""
        monkeypatch.setattr(columns, "PACKED_FROM", 2)
        assert "columns" in _sent(name, 0.0)["data"]
        assert _sent(name, 360.0) == _sent(name, 0.0)

    def test_a_scan_stands_at_the_same_place(self):
        """It is drawn by a script of the page, which has one world as well."""

        def place(lon):
            m = WebMap().gaussian_splats([[0, 0, 0]], 1, at=(lon, 39.75))
            calls = m.render().to_dict()["calls"]
            ((_, options),) = [args for name, args in calls if name == "addSplats"]
            return options["at"]

        assert place(255.0) == place(-105.0) == [-105.0, 39.75]

    def test_both_sides_of_the_date_line(self):
        """Each point goes to its own side, and the date line itself stays as it is counted."""
        ends = [-180.0, 170.0, 180.0, 190.0]
        points = gpd.GeoDataFrame(geometry=gpd.points_from_xy(ends, [0] * 4), crs=4326)
        (layer,) = WebMap().deck_scatter(points).layers
        sent = [
            each["geometry"]["coordinates"][0] for each in layer["data"]["features"]
        ]
        assert sent == [-180.0, 170.0, 180.0, -170.0]

    @pytest.mark.parametrize(
        ("west", "east", "sent"),
        [
            (174.75, 202.25, 174.75),
            (160.0, 181.0, 160.0),
            (180.0, 190.0, -180.0),
            (-202.25, -174.75, -202.25),
            (-190.0, -180.0, 170.0),
        ],
    )
    def test_a_shape_across_the_date_line_stays(self, west, east, sent):
        """The side that is seen as it is counted would be lost. One that only touches the line moves."""
        zone = gpd.GeoDataFrame(geometry=[box(west, 0, east, 9)], crs=4326)
        (layer,) = WebMap().deck_polygons(zone).layers
        ((ring,),) = [
            each["geometry"]["coordinates"] for each in layer["data"]["features"]
        ]
        assert min(ring)[0] == sent
        flight = gpd.GeoDataFrame(
            geometry=[LineString([(west, 0), (east, 9)])], crs=4326
        )
        (layer,) = WebMap().arcs(flight).layers
        assert layer["data"][0]["source"][0] == sent

    def test_so_does_a_triangle(self):
        """The first two of the mesh reach across the date line, and the third lies past it."""
        (layer,) = WebMap().trimesh(_mesh(284.75)).layers
        wests = [min(row["polygon"])[0] for row in layer["data"]]
        assert wests == [179.75, 179.75, -179.25]

    def test_the_map_still_opens_on_a_mesh_across_the_date_line(self):
        """The view is worked out from the mesh as it is counted, not from the two halves of it."""
        m = WebMap().trimesh(_mesh(284.5))
        west, _, east, _ = m._data_bounds
        assert (west, east) == (179.5, 181.5)


class TestInRange:
    """A table with every shape between 180 west and 180 east."""

    def test_a_table_that_is_there_already_is_not_copied(self):
        """Most tables are, and one can be large."""
        cities = _cities()
        assert in_range(cities) is cities

    def test_the_rest_of_the_table_stays(self):
        """The geometry may have any name, the index may repeat, a shape may be missing, and heights are kept."""
        shapes = [Point(255, 40, 5), None, Point(), Point(5, 52, 1)]
        table = gpd.GeoDataFrame(
            {"name": list("abcd"), "where": shapes},
            geometry="where",
            crs=4326,
            index=[7, 7, 8, 8],
        )
        moved = in_range(table)
        assert moved.geometry.name == "where"
        assert list(moved.columns) == ["name", "where"]
        assert moved.index.tolist() == [7, 7, 8, 8]
        assert moved.geometry.iloc[0].coords[0] == (-105, 40, 5)
        assert moved.geometry.iloc[1] is None
        assert moved.geometry.iloc[2].is_empty
        assert moved.geometry.iloc[3].coords[0] == (5, 52, 1)
        assert table.geometry.iloc[0].x == 255, "the caller's table is left alone"
