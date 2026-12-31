"""Tests for the web tier's 3-D city-model builder (``WebMap.buildings``, CM-6).

Gated on the optional ``web`` extra (maplibre). The browser sibling of the 3-D tier's ``buildings``: it
triangulates a semantic ``Polygon Z`` ``FeatureCollection`` into one deck.gl ``SimpleMeshLayer`` with per-vertex
semantic colour, anchored in a ``METER_OFFSETS`` frame at the model's centroid. These assert the produced
deck.gl JSON (the tier's test contract for a deck layer — the live browser render, as for ``gltf`` / ``tiles_3d``,
is not exercised headlessly): the layer type, the mesh attributes, the per-surface colouring, the
triangulation (holes carved), the flat-colour override, the refusals, and the reprojected origin.
"""

import pytest

pytest.importorskip("maplibre", reason="the web tier needs the web environment")

import geopandas as gpd  # noqa: E402
import numpy as np  # noqa: E402
from shapely.geometry import MultiPolygon, Point, Polygon  # noqa: E402

import digitalearth.web.builders.threed as web_threed  # noqa: E402
from digitalearth.web import WebMap  # noqa: E402
from digitalearth.web.builders.threed import (  # noqa: E402
    _column_has_values,
    _surface_attribute_records,
    _surface_polygons,
)


def _semantic_city_gdf(crs=4326) -> gpd.GeoDataFrame:
    """A wall (4-vertex Polygon Z) and a roof slope (triangle), with a ``surface_type`` column.

    Args:
        crs: The CRS the surfaces are declared in.

    Returns:
        The two-surface collection ``buildings()`` is given.
    """
    return gpd.GeoDataFrame(
        {"surface_type": ["WallSurface", "RoofSurface"]},
        geometry=[
            Polygon(
                [
                    (4.0, 52.0, 0.0),
                    (4.001, 52.0, 0.0),
                    (4.001, 52.0, 10.0),
                    (4.0, 52.0, 10.0),
                ]
            ),
            Polygon([(4.0, 52.0, 10.0), (4.001, 52.0, 10.0), (4.0005, 52.0005, 13.0)]),
        ],
        crs=crs,
    )


def _layer_of(web_map: WebMap) -> dict:
    """Return the deck.gl JSON of the map's single drawn layer."""
    (layer_id,) = web_map.layer_ids
    return web_map._renderer.drawn[layer_id].layer


def _vertex_colors(layer: dict) -> list:
    """Return the per-vertex RGBA tuples from a SimpleMeshLayer's COLOR_0 attribute."""
    flat = layer["mesh"]["attributes"]["COLOR_0"]["value"]
    return [tuple(flat[i : i + 4]) for i in range(0, len(flat), 4)]


def test_buildings_is_a_simple_mesh_layer():
    """A city model draws as one deck.gl SimpleMeshLayer in a METER_OFFSETS frame."""
    layer = _layer_of(WebMap().buildings(_semantic_city_gdf()))
    assert layer["@@type"] == "SimpleMeshLayer"
    assert layer["coordinateSystem"] == 2
    mesh = layer["mesh"]
    assert mesh["attributes"]["POSITION"]["size"] == 3
    assert mesh["attributes"]["COLOR_0"]["size"] == 4
    assert mesh["indices"]["size"] == 1


def test_buildings_triangulates_each_surface():
    """A 4-vertex wall triangulates into 2 triangles and a roof triangle into 1 — 7 vertices, 9 indices."""
    layer = _layer_of(WebMap().buildings(_semantic_city_gdf()))
    positions = layer["mesh"]["attributes"]["POSITION"]["value"]
    indices = layer["mesh"]["indices"]["value"]
    assert len(positions) == 7 * 3
    assert len(indices) == (2 + 1) * 3
    assert max(indices) < 7  # every index addresses a real vertex


def test_buildings_carves_an_interior_ring():
    """A wall with a window opening carries the hole's vertices and triangulates around it, not over it (CMF-1)."""
    wall_with_window = gpd.GeoDataFrame(
        {"surface_type": ["WallSurface"]},
        geometry=[
            Polygon(
                [
                    (4.0, 52.0, 0.0),
                    (4.001, 52.0, 0.0),
                    (4.001, 52.0, 10.0),
                    (4.0, 52.0, 10.0),
                ],
                [
                    [
                        (4.0003, 52.0, 3.0),
                        (4.0007, 52.0, 3.0),
                        (4.0007, 52.0, 6.0),
                        (4.0003, 52.0, 6.0),
                    ]
                ],
            )
        ],
        crs=4326,
    )
    layer = _layer_of(WebMap().buildings(wall_with_window))
    positions = layer["mesh"]["attributes"]["POSITION"]["value"]
    indices = layer["mesh"]["indices"]["value"]
    # The hole's 4 vertices are carried (8 total, vs 4 for a solid wall), and the wall triangulates into the
    # 8-triangle ring around the opening rather than the 2 triangles that would fill it.
    assert len(positions) == 8 * 3
    assert len(indices) == 8 * 3
    assert max(indices) < 8


def test_buildings_colours_by_surface_type_by_default():
    """With a surface_type column and no override, the wall and roof get distinct colours + an encoding."""
    web_map = WebMap().buildings(_semantic_city_gdf())
    layer = _layer_of(web_map)
    colors = _vertex_colors(layer)
    assert len(set(colors)) == 2  # wall colour != roof colour
    # the wall's 4 vertices share one colour, the roof's 3 share the other
    assert len(set(colors[:4])) == 1 and len(set(colors[4:])) == 1
    (layer_id,) = web_map.layer_ids
    assert (
        web_map.figure_spec.layers.get(layer_id).symbology.encoding("color") is not None
    )


def test_buildings_flat_colour_overrides_the_surface_type_default():
    """An explicit flat colour paints every vertex alike and publishes no colour encoding."""
    web_map = WebMap().buildings(_semantic_city_gdf(), color=[10, 20, 30, 255])
    layer = _layer_of(web_map)
    assert set(_vertex_colors(layer)) == {(10, 20, 30, 255)}
    (layer_id,) = web_map.layer_ids
    assert web_map.figure_spec.layers.get(layer_id).symbology.encoding("color") is None


def _mixed_city_gdf() -> gpd.GeoDataFrame:
    """A Building, a WaterBody and a LandUse, none carrying a surface_type (CMF-2)."""
    return gpd.GeoDataFrame(
        {
            "city_object_type": ["Building", "WaterBody", "LandUse"],
            "surface_type": [None, None, None],
        },
        geometry=[
            Polygon(
                [
                    (4.0, 52.0, 0.0),
                    (4.001, 52.0, 0.0),
                    (4.001, 52.0, 3.0),
                    (4.0, 52.0, 3.0),
                ]
            ),
            Polygon(
                [
                    (4.0, 52.001, 0.0),
                    (4.001, 52.001, 0.0),
                    (4.001, 52.001, 3.0),
                    (4.0, 52.001, 3.0),
                ]
            ),
            Polygon(
                [
                    (4.0, 52.002, 0.0),
                    (4.001, 52.002, 0.0),
                    (4.001, 52.002, 3.0),
                    (4.0, 52.002, 3.0),
                ]
            ),
        ],
        crs=4326,
    )


def test_buildings_falls_back_to_city_object_type_when_surface_type_is_empty():
    """A mixed model with an all-null surface_type colours by city_object_type instead of crashing (CMF-2, #598)."""
    web_map = WebMap().buildings(_mixed_city_gdf())  # must not raise
    colors = _vertex_colors(_layer_of(web_map))
    assert len(set(colors)) == 3, (
        "Building/WaterBody/LandUse -> three distinct surface colours"
    )
    (layer_id,) = web_map.layer_ids
    assert (
        web_map.figure_spec.layers.get(layer_id).symbology.encoding("color") is not None
    )


def test_buildings_prefers_surface_type_when_it_has_values():
    """A Building-only FC with a populated surface_type still colours by it, not city_object_type (CMF-2)."""
    gdf = _semantic_city_gdf()
    gdf["city_object_type"] = ["Building", "Building"]
    colors = _vertex_colors(_layer_of(WebMap().buildings(gdf)))
    # wall vs roof -> two colours; a city_object_type fallback (one "Building") would give one.
    assert len(set(colors)) == 2


def test_buildings_rejects_colour_together_with_column():
    """Asking for both a flat colour and a categorical column is a clear error."""
    web_map, surfaces = WebMap(), _semantic_city_gdf()
    with pytest.raises(
        ValueError, match="either a flat color= or a categorical column="
    ):
        web_map.buildings(surfaces, column="surface_type", color="tan")


def test_buildings_refuses_a_model_with_no_surface():
    """A points-only collection has no polygon surface to triangulate, and says so."""
    web_map = WebMap()
    points = gpd.GeoDataFrame(geometry=[Point(4.0, 52.0)], crs=4326)
    with pytest.raises(ValueError, match="no Polygon surface to draw"):
        web_map.buildings(points)


def test_buildings_anchors_the_frame_at_the_reprojected_centroid():
    """A model in a projected CRS is anchored at its centroid reprojected to lon/lat."""
    # A small wall near Amersfoort in Dutch RD New (EPSG:28992), which is ~(5.39E, 52.16N).
    rd = gpd.GeoDataFrame(
        {"surface_type": ["WallSurface"]},
        geometry=[
            Polygon(
                [
                    (155000.0, 463000.0, 0.0),
                    (155010.0, 463000.0, 0.0),
                    (155010.0, 463000.0, 8.0),
                ]
            )
        ],
        crs=28992,
    )
    layer = _layer_of(WebMap().buildings(rd))
    lon0, lat0, _ = layer["coordinateOrigin"]
    assert 5.3 < lon0 < 5.5 and 52.1 < lat0 < 52.3


def test_buildings_layer_round_trips_through_the_figure():
    """The mesh is recorded as values (no live source), so the figure serialises to a plain dict."""
    web_map = WebMap().buildings(_semantic_city_gdf())
    (layer_id,) = web_map.layer_ids
    assert web_map.figure_spec.layers.get(layer_id).source_id is None
    restored = type(web_map.figure_spec).from_dict(web_map.figure_spec.to_dict())
    assert restored.layers.get(layer_id).kind == "buildings"


def _city_surfaces() -> gpd.GeoDataFrame:
    """A wall and a roof carrying surface_type and city_object_id, for the pick payload (CMF-7)."""
    return gpd.GeoDataFrame(
        {
            "surface_type": ["WallSurface", "RoofSurface"],
            "city_object_id": ["b1-wall", "b1-roof"],
        },
        geometry=[
            Polygon(
                [
                    (4.0, 52.0, 0.0),
                    (4.001, 52.0, 0.0),
                    (4.001, 52.0, 10.0),
                    (4.0, 52.0, 10.0),
                ]
            ),
            Polygon([(4.0, 52.0, 10.0), (4.001, 52.0, 10.0), (4.0005, 52.0005, 13.0)]),
        ],
        crs=4326,
    )


def test_buildings_carries_a_per_surface_pick_payload():
    """The layer carries per-surface attributes + a per-vertex surface index, so a pick resolves them (CMF-7)."""
    layer = _layer_of(WebMap().buildings(_city_surfaces()))
    attrs = layer["_surfaceAttributes"]
    vertex_surface = layer["_vertexSurface"]
    assert [a["surface_type"] for a in attrs] == ["WallSurface", "RoofSurface"]
    assert attrs[1]["city_object_id"] == "b1-roof"
    n_vertices = len(layer["mesh"]["attributes"]["POSITION"]["value"]) // 3
    assert len(vertex_surface) == n_vertices  # one surface index per vertex
    # a pick yields a vertex; resolving vertex -> surface -> attributes is what a getPickingInfo handler does
    roof_vertex = vertex_surface.index(1)
    assert attrs[vertex_surface[roof_vertex]]["surface_type"] == "RoofSurface"


def test_buildings_pick_payload_round_trips():
    """The per-surface attribute payload is recorded as values, so it survives a figure round-trip (CMF-7)."""
    web_map = WebMap().buildings(_city_surfaces())
    (layer_id,) = web_map.layer_ids
    restored = type(web_map.figure_spec).from_dict(web_map.figure_spec.to_dict())
    props = restored.layers.get(layer_id).symbology.props
    assert [a["surface_type"] for a in props["surface_attributes"]] == [
        "WallSurface",
        "RoofSurface",
    ]
    assert len(props["vertex_surface"]) == len(props["positions"]) // 3


def test_buildings_pick_payload_coerces_nan_to_none():
    """A NaN attribute value is recorded as None (JSON-safe), not a bare float NaN, in the pick payload (CMF-7)."""
    import math

    surfaces = _city_surfaces()
    surfaces["height"] = [math.nan, 5.0]
    attrs = _layer_of(WebMap().buildings(surfaces))["_surfaceAttributes"]
    assert attrs[0]["height"] is None  # NaN -> None
    assert attrs[1]["height"] == 5.0


# --- web city-model helpers: MultiPolygon flattening, attribute coercion, defensive branches ------------


def test_surface_polygons_flattens_a_multipolygon():
    """A MultiPolygon yields one (exterior, interiors) tuple per part, so a multi-part building draws whole."""
    part_a = Polygon([(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)])
    part_b = Polygon([(2, 0, 0), (3, 0, 0), (3, 0, 1), (2, 0, 1)])
    surfaces = _surface_polygons(MultiPolygon([part_a, part_b]))
    assert len(surfaces) == 2
    assert all(len(exterior) == 4 for exterior, _interiors in surfaces)


def test_column_has_values_is_false_when_the_column_access_raises():
    """A column present by name but whose access raises is treated as unusable, not a crash (CMF-2)."""

    class _Weird:
        columns = ["surface_type"]

        def __getitem__(self, _name):
            raise TypeError("not a real frame")

    assert _column_has_values(_Weird(), "surface_type") is False


def test_surface_attribute_records_coerces_each_value_to_a_json_safe_form():
    """None stays None, primitives pass through, and anything else (a tuple here) becomes a stable string."""
    gdf = gpd.GeoDataFrame(
        {"name": ["wall", None], "tag": [(1, 2), "ok"]},
        geometry=[
            Polygon([(0, 0, 0), (1, 0, 0), (1, 0, 1)]),
            Polygon([(0, 0, 0), (1, 0, 0), (1, 0, 1)]),
        ],
    )
    records = _surface_attribute_records(gdf)
    assert records[0]["name"] == "wall"  # str passes through
    assert records[1]["name"] is None  # None stays None
    assert records[0]["tag"] == "(1, 2)"  # non-primitive -> stable string
    assert records[1]["tag"] == "ok"


def test_surface_attribute_records_tolerates_a_frame_without_geometry():
    """A frame whose geometry column cannot be dropped yields one empty record per row, not an exception."""

    class _NoGeom:
        geometry = [object(), object()]

        def drop(self, *_a, **_k):
            raise AttributeError("no geometry column name")

    assert _surface_attribute_records(_NoGeom()) == [{}, {}]


def test_buildings_draws_a_table_that_has_only_shapes():
    """It is the mesh of the same table with attributes, and each surface has an empty record (#945)."""
    walls = _semantic_city_gdf().iloc[[0, 0]]
    bare = _layer_of(WebMap().buildings(walls[["geometry"]], color="#c8b496"))
    named = _layer_of(WebMap().buildings(walls, color="#c8b496"))
    assert bare.pop("_surfaceAttributes") == [{}, {}]
    assert named.pop("_surfaceAttributes") == [{"surface_type": "WallSurface"}] * 2
    assert bare["_vertexSurface"] == [0, 0, 0, 0, 1, 1, 1, 1]
    assert bare == named


def test_buildings_refuses_when_every_surface_triangulates_to_nothing(monkeypatch):
    """When no surface yields any triangle, buildings() raises its 'no surface to draw' refusal (CMF-1).

    Drives both degenerate guards: a sub-three-vertex ring is skipped, and a ring the triangulator returns no
    triangles for is skipped, leaving nothing to mesh.
    """
    good = Polygon([(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)])
    gdf = gpd.GeoDataFrame({"surface_type": ["WallSurface"]}, geometry=[good])
    monkeypatch.setattr(
        web_threed,
        "_surface_polygons",
        lambda _geom: [
            ([(0, 0, 0), (1, 0, 0)], []),  # a sub-three-vertex ring -> skipped
            (
                [(0, 0, 0), (1, 0, 0), (1, 0, 1)],
                [],
            ),  # triangulated to nothing -> skipped
        ],
    )
    monkeypatch.setattr(
        web_threed,
        "triangulate_surface",
        lambda _ext, _interiors=(): (np.zeros((3, 3)), np.empty((0, 3), dtype="int64")),
    )
    web_map = WebMap()
    with pytest.raises(ValueError, match="no Polygon surface to draw"):
        web_map.buildings(gdf)
