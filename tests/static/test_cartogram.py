"""Tests for Map.cartogram / api.cartogram — value-scaled polygons from a pyramids FeatureCollection."""

import numpy as np
import pytest

from digitalearth.static import Map


@pytest.fixture
def polygons():
    """A polygon FeatureCollection (buffered points) in EPSG:32618 with a numeric 'fid' column."""
    from pyramids.feature import FeatureCollection

    fc = FeatureCollection.read_file("tests/data/points.geojson")
    fc["geometry"] = fc.geometry.buffer(500.0)
    return fc


def test_cartogram_filled(polygons):
    """cartogram fills the scaled polygons coloured by a column and registers one layer."""
    m = Map(crs=polygons.epsg)
    m.cartogram(polygons, scale="fid", column="fid")
    pc = m.artist()
    assert len(m.layers) == 1
    assert m.ax.collections
    assert len(pc.get_paths()) >= 1


def test_cartogram_outline(polygons):
    """cartogram without a column draws scaled outlines only."""
    m = Map(crs=polygons.epsg)
    m.cartogram(polygons, scale="fid")
    assert len(m.layers) == 1
    assert m.ax.collections


def test_cartogram_one_polygon_per_feature(polygons):
    """A simple-polygon layer yields one drawn polygon per feature."""
    m = Map(crs=polygons.epsg)
    m.cartogram(polygons, scale="fid", column="fid")
    pc = m.artist()
    assert len(pc.get_paths()) == len(polygons)


def test_cartogram_requires_polygons():
    """cartogram rejects point geometry with a clear error."""
    from pyramids.feature import FeatureCollection

    pts = FeatureCollection.read_file("tests/data/points.geojson")
    m = Map(crs=pts.epsg)
    with pytest.raises(ValueError):
        m.cartogram(pts, scale="fid")


def test_scale_factors_monotonic():
    """_scale_factors maps the value range onto limits, increasing with value."""
    f = Map._scale_factors(np.array([0.0, 1.0, 2.0, 4.0]), (0.2, 1.0))
    assert f[0] == pytest.approx(0.2)
    assert f[-1] == pytest.approx(1.0)
    assert np.all(np.diff(f) > 0)


def test_scale_factors_constant_is_midpoint():
    """A constant column maps every feature to the midpoint factor (no divide-by-zero)."""
    f = Map._scale_factors(np.array([3.0, 3.0, 3.0]), (0.2, 1.0))
    assert np.allclose(f, 0.6)


def test_api_cartogram(polygons):
    """api.cartogram builds a finished Map with the cartogram layer."""
    from digitalearth import api

    m = api.cartogram(polygons, scale="fid", column="fid", crs=polygons.epsg)
    assert isinstance(m, Map)
    assert len(m.layers) == 1


def test_cartogram_classifies_once_per_feature():
    """cartogram(scheme=...) cuts classes over one value per feature, not once per part (#888)."""
    import geopandas as gpd
    from shapely.geometry import MultiPolygon, box

    from digitalearth.base.spec import Scale

    split = MultiPolygon(
        [box(i, 0, i + 0.6, 1) for i in range(6)]
    )  # value 0, six parts
    singles = [box(x, 0, x + 0.6, 1) for x in (10, 11, 12, 13, 14)]
    gdf = gpd.GeoDataFrame(
        {"v": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]}, geometry=[split, *singles], crs=4326
    )
    m = Map(crs=4326).cartogram(gdf, scale="v", column="v", scheme="quantiles", k=3)
    scale = m.get_layer(m.layer_ids[0]).symbology.encoding("color").scale
    expected = tuple(Scale.breaks_of(gdf["v"].to_numpy(), "quantiles", 3))
    assert tuple(scale.breaks) == pytest.approx(expected), (
        f"cartogram quantiles breaks {tuple(scale.breaks)} should equal the per-feature breaks {expected}"
    )


#: A globe that looks at (0, 0): its far side is everything beyond 90 degrees.
_GLOBE = "+proj=ortho +lat_0=0 +lon_0=0"


def _sized_areas(*shapes):
    """Return areas with a `size` of 1, 2, … each."""
    import geopandas as gpd
    from pyramids.feature import FeatureCollection

    sizes = [float(i + 1) for i in range(len(shapes))]
    return FeatureCollection(
        gpd.GeoDataFrame({"size": sizes}, geometry=list(shapes), crs=4326)
    )


@pytest.mark.parametrize("column", ["size", None])
@pytest.mark.parametrize(
    "west, east", [(170, 180), (85, 95)], ids=["far side", "cut by the edge"]
)
def test_cartogram_leaves_out_what_a_globe_hides(west, east, column):
    """An area without a place on the globe is left out and the rest is drawn, as `choropleth` does."""
    from shapely.geometry import box

    areas = _sized_areas(box(0, 0, 10, 10), box(west, 0, east, 10))
    with Map(crs=_GLOBE) as m:
        m.cartogram(areas, scale="size", column=column)
        assert len(m.artist().get_paths()) == 1


def test_cartogram_scales_the_visible_part_of_an_area():
    """An area with a part on each side is scaled about the part that shows, and keeps its own value."""
    from shapely.geometry import MultiPolygon, box

    split = MultiPolygon([box(170, 0, 180, 10), box(0, 0, 10, 10)])
    areas = _sized_areas(box(20, 0, 30, 10), split)
    with Map(crs=_GLOBE) as m:
        m.cartogram(areas, scale="size", column="size", limits=(1.0, 0.2))
        paths = m.artist().get_paths()
        assert len(paths) == 2
        x = paths[1].vertices[:, 0]
        assert (x.min(), x.max()) == pytest.approx((439_686, 661_196), abs=1)
        assert m.artist().get_array().tolist() == [1.0, 2.0]


def test_cartogram_wholly_on_the_far_side_warns():
    """Nothing to draw is a warning and an empty map, not an error."""
    from shapely.geometry import box

    areas = _sized_areas(box(170, 0, 180, 10), box(170, 20, 180, 30))
    with Map(crs=_GLOBE) as m:
        m.cartogram(areas, scale="size")
        assert m.layer_ids == []
