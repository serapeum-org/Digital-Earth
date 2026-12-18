"""Live layer mutation on the web tier — ``restyle`` and ``filter`` (WBT-1).

The tier is spec-driven and rebuild-based, so both builders record on the layer's ``LayerSpec`` and redraw
through ``_change`` (exactly as ``set_visible`` does); the assertions here read the recorded description back,
which is what a saved page and a re-render are built from.

Lives under ``tests/web/``, which the ``test-web`` pixi task runs in the ``web`` env.
"""

import geopandas as gpd
import pytest
from shapely.geometry import Point

from digitalearth.web import WebMap


@pytest.fixture(autouse=True)
def _need_engine():
    """Skip the module when the web extra is absent."""
    pytest.importorskip("maplibre")


@pytest.fixture
def points():
    """Two points carrying a class column, in EPSG:4326.

    Returns:
        The GeoDataFrame.
    """
    return gpd.GeoDataFrame(
        {"klass": ["a", "b"]},
        geometry=[Point(4.9, 52.4), Point(5.0, 52.5)],
        crs=4326,
    )


class TestRestyle:
    """`restyle` merges MapLibre paint onto a layer's recorded style."""

    def test_it_sets_the_named_paint_property(self, points):
        """An underscore keyword lands as the hyphenated MapLibre paint key.

        Args:
            points: The two-point fixture.
        """
        drawn = WebMap().points(points, name="obs").restyle("obs", circle_opacity=0.25)
        assert drawn.get_layer("obs").symbology.props["paint"]["circle-opacity"] == 0.25

    def test_it_keeps_the_other_paint_untouched(self, points):
        """Re-styling one property leaves the radius the builder set in place.

        Args:
            points: The two-point fixture.
        """
        drawn = WebMap().points(points, name="obs")
        radius_before = drawn.get_layer("obs").symbology.props["paint"]["circle-radius"]
        drawn.restyle("obs", circle_opacity=0.4)
        paint_after = drawn.get_layer("obs").symbology.props["paint"]
        assert paint_after["circle-radius"] == radius_before
        assert paint_after["circle-opacity"] == 0.4

    def test_it_refuses_an_unknown_layer(self, points):
        """A paint change to a layer that is not there names the ids that are.

        Args:
            points: The two-point fixture.
        """
        drawn = WebMap().points(points, name="obs")
        with pytest.raises(KeyError):
            drawn.restyle("nope", circle_opacity=0.5)


class TestFilter:
    """`filter` records a MapLibre expression on a layer, stored as nested tuples."""

    def test_it_records_the_expression_as_nested_tuples(self, points):
        """A list expression is frozen to nested tuples on the layer.

        Args:
            points: The two-point fixture.
        """
        drawn = (
            WebMap()
            .points(points, name="obs")
            .filter("obs", ["==", ["get", "klass"], "a"])
        )
        assert drawn.get_layer("obs").filter == ("==", ("get", "klass"), "a")

    def test_none_clears_the_filter(self, points):
        """Passing ``None`` leaves the layer with no filter.

        Args:
            points: The two-point fixture.
        """
        drawn = (
            WebMap()
            .points(points, name="obs")
            .filter("obs", ["==", ["get", "klass"], "a"])
        )
        drawn.filter("obs", None)
        assert drawn.get_layer("obs").filter is None

    def test_it_refuses_an_unknown_layer(self, points):
        """A filter on a layer that is not there is refused.

        Args:
            points: The two-point fixture.
        """
        drawn = WebMap().points(points, name="obs")
        with pytest.raises(KeyError):
            drawn.filter("nope", ["==", ["get", "klass"], "a"])
