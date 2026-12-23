"""Tests for PAR-B1 — data-driven proportional symbol size (size_column + scaling, with round-trip)."""

import matplotlib

matplotlib.use("Agg")

import geopandas as gpd
import pytest
from shapely.geometry import Point

from digitalearth.base.spec import FigureSpec
from digitalearth.static import Map
from digitalearth.static.builders.vector import _travel_safe_size_opts


@pytest.fixture
def points_path(tmp_path):
    """A path-backed point FeatureCollection with a wide-range numeric column (so figures serialise)."""
    path = tmp_path / "pts.geojson"
    gpd.GeoDataFrame(
        {
            "pop": [10.0, 5000.0, 1_000_000.0],
            "geometry": [Point(0, 0), Point(1, 1), Point(2, 0)],
        },
        crs="EPSG:4326",
    ).to_file(str(path), driver="GeoJSON")
    return str(path)


class TestTravelSafeSizeOpts:
    """Tests for the sequence-option coercion helper."""

    def test_tuple_size_limits_becomes_list(self):
        """A size_limits tuple is coerced to a list; scalars are untouched."""
        opts = {"size_limits": (4, 20), "size_scale": "sqrt", "size_legend": True}
        _travel_safe_size_opts(opts)
        assert opts["size_limits"] == [4, 20]
        assert isinstance(opts["size_limits"], list)
        assert opts["size_scale"] == "sqrt"
        assert opts["size_legend"] is True

    def test_leaves_absent_keys(self):
        """No size options means nothing changes."""
        opts = {"cmap": "viridis"}
        _travel_safe_size_opts(opts)
        assert opts == {"cmap": "viridis"}


class TestProportionalSize:
    """Tests for size-by-column proportional symbols."""

    def test_sizes_scaled_into_limits(self, points_path):
        """Marker areas span the requested size_limits, not the raw column values."""
        m = Map(crs=4326)
        m.points(
            points_path, size_column="pop", size_limits=(30, 400), size_scale="sqrt"
        )
        sizes = m.artist().get_sizes()
        assert abs(float(min(sizes)) - 30) < 1, sizes
        assert abs(float(max(sizes)) - 400) < 1, sizes
        m.close()

    def test_size_legend_draws_a_legend(self, points_path):
        """size_legend=True attaches a legend to the axes."""
        m = Map(crs=4326)
        m.points(
            points_path, size_column="pop", size_limits=(30, 400), size_legend=True
        )
        assert m.ax.get_legend() is not None, "a size legend should be drawn"
        m.close()

    def test_round_trip_preserves_scaling(self, points_path):
        """A non-default size_limits survives figure_spec -> to_dict -> from_dict -> redraw (PAR-B1 fix)."""
        m = Map(crs=4326)
        m.points(
            points_path, size_column="pop", size_limits=(30, 400), size_scale="sqrt"
        )
        data = m.figure_spec.to_dict()
        m.close()
        m2 = Map.from_figure(FigureSpec.from_dict(data))
        m2.render()
        sizes = m2.artist().get_sizes()
        reloaded = f"reloaded sizes {float(min(sizes)):.1f}..{float(max(sizes)):.1f} lost the size_limits"
        assert abs(float(min(sizes)) - 30) < 1, reloaded
        assert abs(float(max(sizes)) - 400) < 1, reloaded
        m2.close()
