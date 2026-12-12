"""#637 — fitting a Web-Mercator frame to data must not blow out on a pole-touching polygon.

A polygon edge at latitude ±90° reprojects to EPSG:3857 as an extreme finite value (PROJ does not clamp),
so a fit-to-data frame that reads the reprojected artist extent would otherwise stretch the y-axis to
hundreds of millions of metres — ~10x the valid Web-Mercator world — squeezing the real data to a sliver.
"""

import matplotlib

matplotlib.use("Agg")

import geopandas as gpd  # noqa: E402
from shapely.geometry import box  # noqa: E402

from digitalearth import Map  # noqa: E402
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


def test_fit_to_data_in_web_mercator_stays_within_the_world_bound():
    """set_bounds() on a 3857 map containing a -90° polygon frames within a small multiple of ±WM (#637)."""
    scene = Map(crs=3857).polygons(_pole_touching_layer())
    scene.set_bounds()
    ymin, ymax = (float(v) for v in scene.ax.get_ylim())
    # A sane fit sits at/under the world bound; allow a little padding slack, never the ~12x blowout.
    assert ymin > -1.1 * WEB_MERCATOR_WORLD, (
        f"y-axis blew past the Web-Mercator world: ymin={ymin}"
    )
    assert ymax < 1.1 * WEB_MERCATOR_WORLD, (
        f"y-axis blew past the Web-Mercator world: ymax={ymax}"
    )
    scene.close()


def test_fit_to_data_on_a_wholly_polar_layer_does_not_crash():
    """A layer whose whole latitude span sits past a pole frames without an inverted-bbox crash (#638 review M1).

    Both y edges reproject beyond -WEB_MERCATOR_WORLD, so a naive min/max clamp inverted the rectangle and
    Bounds raised ``ValueError: ymin <= ymax``; each edge must instead clip independently into the world.
    """
    gdf = gpd.GeoDataFrame(
        {"v": [1.0]}, geometry=[box(-10.0, -89.0, 10.0, -86.0)], crs=4326
    )
    scene = Map(crs=3857).polygons(FeatureCollection(gdf))
    scene.set_bounds()  # must not raise
    ymin, ymax = (float(v) for v in scene.ax.get_ylim())
    assert ymin <= ymax, f"frame inverted: ymin={ymin} > ymax={ymax}"
    assert ymin >= -1.1 * WEB_MERCATOR_WORLD, (
        f"frame escaped the world bound: ymin={ymin}"
    )
    scene.close()


def test_fit_to_data_still_frames_a_small_region_tightly():
    """The clamp only bites a past-the-pole edge: a small region still frames to itself, not the whole world."""
    gdf = gpd.GeoDataFrame({"v": [1.0]}, geometry=[box(0.0, 0.0, 1.0, 1.0)], crs=4326)
    scene = Map(crs=3857).polygons(FeatureCollection(gdf))
    scene.set_bounds()
    ymax = max(float(v) for v in scene.ax.get_ylim())
    # 1° of latitude is ~1.1e5 m in Web Mercator — far under the world bound; the clamp must not expand it.
    assert ymax < 0.5 * WEB_MERCATOR_WORLD, (
        f"a 1-degree region should not frame near the world bound: {ymax}"
    )
    scene.close()
