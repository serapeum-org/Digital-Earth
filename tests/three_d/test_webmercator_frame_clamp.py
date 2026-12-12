"""#637 — a pole-touching polygon must not blow out the 3-D scene bounds in a Web-Mercator display CRS.

The 3-D tier builds a pyvista mesh from the reprojected polygon coordinates, so (unlike the static tier, which
frames off artist extents) ``plotter.bounds`` comes straight from the mesh vertices. A polygon edge at ±90°
reprojects to an extreme finite EPSG:3857 value, which would stretch the scene bounds ~10x past the valid
Web-Mercator world unless the reprojected coordinates are clamped to it.
"""

import pytest

pytest.importorskip("pyvista")

import geopandas as gpd  # noqa: E402
from shapely.geometry import box  # noqa: E402

import digitalearth  # noqa: E402
from digitalearth.base.crs import WEB_MERCATOR_WORLD  # noqa: E402

try:
    from pyramids.feature.collection import FeatureCollection
except ImportError:  # pragma: no cover - the collection module moved once before
    from pyramids.feature import FeatureCollection  # noqa: E402


def _pole_touching_layer():
    """A FeatureCollection with one polygon clipped to the south pole plus a normal mid-latitude box."""
    gdf = gpd.GeoDataFrame(
        {"v": [1.0, 2.0]},
        geometry=[box(-180.0, -90.0, 180.0, -80.0), box(0.0, 0.0, 10.0, 10.0)],
        crs=4326,
    )
    return FeatureCollection(gdf)


def test_3d_polygon_bounds_stay_within_the_web_mercator_world():
    """quickplot(backend="3d", crs=3857) on a -90° polygon keeps plotter.bounds within ±WM, not -2.4e8 (#637)."""
    scene = digitalearth.quickplot(
        _pole_touching_layer(), backend="3d", crs=3857, scene_kw={"off_screen": True}
    )
    y_min = scene.plotter.bounds[2]
    assert y_min > -1.1 * WEB_MERCATOR_WORLD, (
        f"3-D scene y_min blew past the Web-Mercator world: {y_min}"
    )
    scene.close()
