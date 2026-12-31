"""DW.4 — web-tier 3-D builders: extrusion, point cloud, 3D tiles, glTF, terrain, globe.

``_point_positions`` is pure and tested without the engine; the builders that construct ``maplibre`` /
deck.gl layers ``importorskip`` maplibre and assert the registered layer / deck spec.
"""

import numpy as np
import pytest

from digitalearth.web import WebMap


@pytest.fixture
def polygons_gdf():
    """Three triangles in lon/lat with a ``pop`` column."""
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import Polygon

    geoms = [
        Polygon([(0, 0), (1, 0), (1, 1)]),
        Polygon([(2, 2), (3, 2), (3, 3)]),
        Polygon([(4, 4), (5, 4), (5, 5)]),
    ]
    return gpd.GeoDataFrame({"pop": [10.0, 50.0, 90.0]}, geometry=geoms, crs=4326)


@pytest.fixture
def points_gdf():
    """Four points in lon/lat with an ``elev`` column."""
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import Point

    geoms = [Point(x, x) for x in range(4)]
    return gpd.GeoDataFrame({"elev": [5.0, 15.0, 25.0, 35.0]}, geometry=geoms, crs=4326)


class TestPointPositions:
    """``_point_positions`` says where the points of a cloud are (no engine)."""

    def test_from_xyz_array(self):
        places = WebMap._point_positions([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], None)
        assert places.tolist() == [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]

    def test_from_xy_array_defaults_z_zero(self):
        places = WebMap._point_positions(np.array([[1.0, 2.0], [3.0, 4.0]]), None)
        assert places.tolist() == [[1.0, 2.0, 0.0], [3.0, 4.0, 0.0]]

    def test_from_geodataframe_uses_z_column(self, points_gdf):
        places = WebMap._point_positions(points_gdf, "elev")
        assert places[:, 2].tolist() == [5.0, 15.0, 25.0, 35.0]
        assert places[3].tolist() == [3.0, 3.0, 35.0]


class TestThreeDNeedEngine:
    """Extrusion / terrain / globe / deck 3-D builders (engine required)."""

    @pytest.fixture(autouse=True)
    def _need_engine(self):
        pytest.importorskip("maplibre")

    def test_extrusion_registers_fill_extrusion(self, polygons_gdf):
        from maplibre.ipywidget import MapWidget

        m = WebMap().extrusion(polygons_gdf, height="pop", column="pop")
        assert len(m.layers) == 1
        assert m._last_layer_id is not None
        assert isinstance(m.render(), MapWidget)

    def test_extrusion_constant_height(self, polygons_gdf):
        m = WebMap().extrusion(polygons_gdf, height=100.0)
        assert len(m.layers) == 1

    def test_terrain_tiles_and_projection_chain_and_render(self, polygons_gdf):
        from maplibre.ipywidget import MapWidget

        m = (
            WebMap()
            .extrusion(polygons_gdf, height="pop")
            .terrain_tiles(exaggeration=1.5)
            .projection("globe")
        )
        assert len(m.layers) == 3
        assert isinstance(m.render(), MapWidget)

    @pytest.mark.parametrize("name", ["mollweide", "", None])
    def test_an_unknown_projection_is_refused_by_name(self, name):
        """The page would draw Mercator instead, and say so only in the browser's console."""
        m = WebMap().projection("globe")
        with pytest.raises(ValueError, match="mercator.*vertical-perspective"):
            m.projection(name)
        assert m.viewport.globe is True, "a refused call must leave the map as it was"

    def test_a_projection_name_is_read_whatever_its_case(self):
        """A capital letter used to lose the globe."""
        assert WebMap().projection(" Globe ").viewport.globe is True

    def test_the_third_projection_the_page_draws_is_accepted(self):
        """The page's name for a globe that stays one at every zoom."""
        widget = WebMap().projection("vertical-perspective").render()
        calls = [args for name, args in widget.to_dict()["calls"]]
        assert [{"type": "vertical-perspective"}] in [list(c) for c in calls], calls

    def test_point_cloud_is_a_described_deck_layer(self, points_gdf):
        """The cloud is recorded as a layer and its deck.gl spec is built from that description.

        Args:
            points_gdf: The fixture points.
        """
        m = WebMap().point_cloud(points_gdf, z_column="elev")
        (layer_id,) = m.layer_ids
        drawn = m._renderer.drawn[layer_id]
        assert drawn.layer["@@type"] == "PointCloudLayer", drawn.layer
        assert m._deck_layers is None, (
            "a described deck layer joins the overlay from the queue, not the accumulator"
        )

    def test_no_light_falls_on_a_point_cloud(self, points_gdf):
        """Light would only darken the colour of a point, which has no surface (#946)."""
        (layer,) = WebMap().point_cloud(points_gdf, color=(170, 210, 255)).layers
        assert (layer["getColor"], layer["material"]) == ([170, 210, 255], False)

    def test_a_cloud_without_points_is_an_empty_layer(self):
        """A selection that found nothing is no reason to fail."""
        (layer,) = WebMap().point_cloud([]).layers
        assert layer["data"] == []

    def test_tiles_3d_layer(self):
        m = WebMap().tiles_3d("https://example.com/tileset.json")
        assert m._deck_layers[0]["@@type"] == "Tile3DLayer"

    def test_gltf_layer(self):
        """A model is recorded as a layer, and its deck.gl spec is built from that description."""
        m = WebMap().gltf("https://example.com/model.glb", 8.0, 47.0)
        (layer_id,) = m.layer_ids
        layer = m._renderer.drawn[layer_id].layer
        assert layer["@@type"] == "ScenegraphLayer"
        assert layer["data"][0]["position"] == [8.0, 47.0]

    def test_save_writes_a_file(self, tmp_path, polygons_gdf):
        out = tmp_path / "extrusion.html"
        WebMap().extrusion(polygons_gdf, height="pop", column="pop").save(str(out))
        assert out.stat().st_size > 1_000
