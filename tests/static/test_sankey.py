"""Tests for Map.sankey / api.sankey — spatial flow map from a pyramids FeatureCollection of lines."""

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import LineString

from digitalearth.static import Map


@pytest.fixture
def lines_fc():
    """A line FeatureCollection built by chaining the point fixture, with 'flow' and 'w' columns."""
    from pyramids.feature import FeatureCollection

    pts = gpd.read_file("tests/data/points.geojson")
    coords = list(zip(pts.geometry.x.tolist(), pts.geometry.y.tolist()))
    lines = [LineString([coords[i], coords[i + 1]]) for i in range(len(coords) - 1)]
    gdf = gpd.GeoDataFrame(
        {
            "flow": np.arange(1.0, len(lines) + 1.0),
            "w": np.arange(1.0, len(lines) + 1.0),
        },
        geometry=lines,
        crs=pts.crs,
    )
    return FeatureCollection(gdf)


def test_sankey_plots(lines_fc):
    """sankey draws a LineCollection and registers one layer."""
    m = Map(crs=lines_fc.epsg)
    m.sankey(lines_fc, column="flow", scale="w")
    lc = m.artist()
    assert len(m.layers) == 1
    assert type(lc).__name__ == "LineCollection"


def test_sankey_width_scaling(lines_fc):
    """scale maps line widths across the width_limits range (varying widths)."""
    m = Map(crs=lines_fc.epsg)
    m.sankey(lines_fc, column="flow", scale="w", width_limits=(1, 8))
    lc = m.artist()
    lw = np.asarray(lc.get_linewidths())
    assert lw.max() > lw.min()


def test_sankey_flat(lines_fc):
    """sankey works with neither colour nor width column (uniform lines)."""
    m = Map(crs=lines_fc.epsg)
    m.sankey(lines_fc)
    assert len(m.layers) == 1


def test_sankey_requires_lines():
    """sankey rejects non-line geometry with a clear error."""
    from pyramids.feature import FeatureCollection

    pts = FeatureCollection.read_file("tests/data/points.geojson")
    m = Map(crs=pts.epsg)
    with pytest.raises(ValueError):
        m.sankey(pts, column="fid")


def test_api_sankey(lines_fc):
    """api.sankey builds a finished Map with the flow layer."""
    from digitalearth import api

    m = api.sankey(lines_fc, column="flow", scale="w", crs=lines_fc.epsg)
    assert isinstance(m, Map)
    assert len(m.layers) == 1


def test_sankey_multilinestring_expands_parts():
    """sankey expands a MultiLineString into one drawn path per part (repeats align values/widths).

    Test scenario:
        A FeatureCollection with one MultiLineString of two parts plus one LineString yields three paths,
        and the per-feature 'flow'/'w' columns are repeated across the MultiLineString's parts without error.
    """
    from pyramids.feature import FeatureCollection
    from shapely.geometry import MultiLineString

    multi = MultiLineString([[(0.0, 0.0), (1.0, 1.0)], [(2.0, 2.0), (3.0, 3.0)]])
    single = LineString([(4.0, 4.0), (5.0, 5.0)])
    gdf = gpd.GeoDataFrame(
        {"flow": [1.0, 2.0], "w": [1.0, 2.0]}, geometry=[multi, single], crs="EPSG:4326"
    )
    m = Map(crs=4326)
    m.sankey(FeatureCollection(gdf), column="flow", scale="w")
    lc = m.artist()
    assert len(m.layers) == 1, "sankey should register one layer"
    assert len(lc.get_paths()) == 3, (
        f"2 multi-parts + 1 line = 3 paths, got {len(lc.get_paths())}"
    )


def test_sankey_classifies_once_per_feature():
    """sankey(scheme=... via **opts) cuts classes over one value per feature, not once per part (#888)."""
    from shapely.geometry import MultiLineString

    from digitalearth.base.spec import Scale

    split = MultiLineString([[(i, 0), (i, 1)] for i in range(6)])  # value 0, six parts
    singles = [LineString([(x, 0), (x, 1)]) for x in (10, 11, 12, 13, 14)]
    gdf = gpd.GeoDataFrame(
        {"v": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]}, geometry=[split, *singles], crs=4326
    )
    m = Map(crs=4326).sankey(gdf, column="v", scheme="quantiles", k=3)
    scale = m.get_layer(m.layer_ids[0]).symbology.encoding("color").scale
    expected = tuple(Scale.breaks_of(gdf["v"].to_numpy(), "quantiles", 3))
    assert tuple(scale.breaks) == pytest.approx(expected), (
        f"sankey quantiles breaks {tuple(scale.breaks)} should equal the per-feature breaks {expected}"
    )
