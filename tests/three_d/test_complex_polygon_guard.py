"""#625 — the 3-D tier refuses a too-complex polygon layer by name instead of hanging on it.

Runs in the ``viz3d`` pixi env; ``importorskip``s pyvista. A tiny two-polygon layer stands in for the real
admin-boundary data (which would hang for 180s+); the ``POLYGON_VERTEX_BUDGET`` is lowered so the tiny layer
trips the same guard, keeping the test fast in both directions.
"""

import geopandas as gpd
import pytest
from shapely.geometry import Polygon

pytest.importorskip("pyvista")

from pyramids.feature import FeatureCollection  # noqa: E402

from digitalearth import quickplot  # noqa: E402


def _tiny_polygons() -> FeatureCollection:
    """Two small polygons (≈7 vertices total) — trivial to draw, trivial to count."""
    gdf = gpd.GeoDataFrame(
        {"pop": [1.0, 2.0]},
        geometry=[
            Polygon([(0, 0), (1, 0), (1, 1), (0, 1)]),
            Polygon([(2, 2), (3, 2), (3, 3)]),
        ],
        crs="EPSG:4326",
    )
    return FeatureCollection(gdf)


class TestComplexPolygonGuard:
    """``quickplot(backend="3d")`` fails fast over the vertex budget and draws under it."""

    def test_over_budget_refuses_instead_of_hanging(self, monkeypatch):
        """Over the budget, the 3-D polygon draw raises a clear ValueError before triangulating (#625).

        ``quickplot(backend="3d")`` draws a polygon ``FeatureCollection`` through the extrusion drawer, so
        the refusal names ``extruded_polygons``; a direct ``Scene3D.polygons()`` names ``polygons`` — the
        regex accepts either.
        """
        monkeypatch.setattr("digitalearth.base.bigdata.POLYGON_VERTEX_BUDGET", 3)
        layer = _tiny_polygons()
        with pytest.raises(
            ValueError,
            match=r"Scene3D\.(polygons|extruded_polygons)\(\): [\d,]+ polygon vertices exceed",
        ):
            quickplot(layer, backend="3d", scene_kw={"off_screen": True})

    def test_under_budget_draws(self):
        """Under the default budget the same tiny layer draws without the guard firing."""
        scene = quickplot(_tiny_polygons(), backend="3d", scene_kw={"off_screen": True})
        assert scene is not None, "a layer well under the budget must draw"
