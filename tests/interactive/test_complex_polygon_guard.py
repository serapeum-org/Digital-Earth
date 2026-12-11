"""#625 — the interactive tier refuses a too-complex polygon layer by name instead of hanging on it.

Runs in the ``interactive`` pixi env; ``importorskip``s geoviews. The guard runs in the render drawer (the
layer registers lazily), so the test forces the draw via ``render()``. A tiny layer plus a lowered
``POLYGON_VERTEX_BUDGET`` trips the same guard cheaply.
"""

import geopandas as gpd
import pytest
from shapely.geometry import Polygon

pytest.importorskip("geoviews")

from pyramids.feature import FeatureCollection  # noqa: E402

from digitalearth import quickplot  # noqa: E402


def _tiny_polygons() -> FeatureCollection:
    """Two small polygons (≈7 vertices total)."""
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
    """``quickplot(backend="interactive")`` fails fast over the vertex budget and draws under it."""

    def test_over_budget_refuses_instead_of_hanging(self, monkeypatch):
        """Over the budget, materialising the interactive polygon layer raises a clear ValueError (#625).

        ``quickplot(backend="interactive")`` draws the polygon layer eagerly, so the refusal surfaces from
        the ``quickplot`` call itself — the single invocation under test here.
        """
        monkeypatch.setattr("digitalearth.base.bigdata.POLYGON_VERTEX_BUDGET", 3)
        layer = _tiny_polygons()
        with pytest.raises(
            ValueError,
            match=r"InteractiveMap\.polygons\(\): [\d,]+ polygon vertices exceed",
        ):
            quickplot(layer, backend="interactive")

    def test_under_budget_draws(self):
        """Under the default budget the same tiny layer renders without the guard firing."""
        scene = quickplot(_tiny_polygons(), backend="interactive")
        assert scene.render() is not None, "a layer well under the budget must render"
