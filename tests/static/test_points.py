"""Tests for T2.2 — Map point/cell methods (points/grid_points/point_cloud/grid_cells)."""

import pytest

from digitalearth.static import Map


def test_point_features(dataset):
    """A FeatureCollection of points renders as a coloured marker layer."""
    from pyramids.feature import FeatureCollection

    fc = FeatureCollection.read_file("tests/data/points.geojson")
    m = Map(crs=fc.epsg)
    m.points(fc)
    assert len(m.layers) == 1
    assert len(m.ax.collections) >= 1


def test_grid_points(dataset):
    """grid_points scatters raster cell centres coloured by value."""
    m = Map(crs=dataset.epsg)
    m.grid_points(dataset)
    assert len(m.layers) == 1
    assert m.ax.collections


def test_point_cloud_is_grid_points_alias(dataset):
    """point_cloud renders the same way as grid_points."""
    m = Map(crs=dataset.epsg)
    m.point_cloud(dataset)
    assert len(m.layers) == 1


def test_grid_cells(dataset):
    """grid_cells draws one polygon per raster cell coloured by value."""
    m = Map(crs=dataset.epsg)
    m.grid_cells(dataset)
    assert len(m.layers) == 1
    # one PolyCollection holding all cells
    assert m.ax.collections


def test_grid_cells_polygon_count(dataset):
    """grid_cells produces exactly rows*columns polygons."""
    import numpy as np

    m = Map(crs=dataset.epsg)
    m.grid_cells(dataset)
    pc = m.artist()
    paths = pc.get_paths()
    assert len(paths) == dataset.rows * dataset.columns


def test_grid_cells_nulls_nodata_cells():
    """grid_cells routes band values through the shared nodata mask (PA-7): nodata cells become NaN.

    Test scenario:
        A 2x2 raster with one cell equal to the nodata sentinel still draws four polygons, but exactly
        that one cell carries a non-finite (masked/NaN) face value.
    """
    import numpy as np
    from pyramids.dataset import Dataset, GeoReference

    arr = np.array([[1.0, -9999.0], [3.0, 4.0]], dtype="float32")
    ds = Dataset.from_array(
        arr=arr,
        geo_ref=GeoReference(geo=(0.0, 1.0, 0.0, 2.0, 0.0, -1.0), epsg=4326),
        no_data_value=-9999.0,
    )
    m = Map(crs=4326)
    m.grid_cells(ds)
    pc = m.artist()
    values = np.ma.filled(np.asarray(pc.get_array(), dtype="float64"), np.nan)
    assert len(pc.get_paths()) == 4, (
        f"all four cells should be drawn, got {len(pc.get_paths())}"
    )
    assert int(np.isfinite(values).sum()) == 3, (
        f"exactly the nodata cell should be nulled, got {values}"
    )


def _places(**columns):
    """Return three places with the given columns."""
    import geopandas as gpd
    from pyramids.feature import FeatureCollection
    from shapely.geometry import Point

    shapes = [Point(i, 0) for i in range(3)]
    return FeatureCollection(gpd.GeoDataFrame(columns, geometry=shapes, crs=4326))


def _fills(m):
    """Return the colours a drawn layer is filled with, as a set of hex strings with their opacity."""
    from matplotlib.colors import to_hex

    m.fig.canvas.draw()
    return {to_hex(each, keep_alpha=True) for each in m.artist().get_facecolor()}


class TestPointsInOneColour:
    """`color=` as one colour paints every point, whatever the table holds (#951)."""

    @pytest.mark.parametrize("color", ["red", (1, 0, 0), "#f00"])
    @pytest.mark.parametrize(
        "columns", [{"size": [2.0, 5.0, 8.0]}, {"name": ["a", "b", "c"]}]
    )
    def test_every_point_has_it(self, columns, color):
        """A number column in the table is not used instead."""
        with Map(crs=4326) as m:
            m.points(_places(**columns), color=color)
            assert _fills(m) == {"#ff0000ff"}
            layer = m.get_layer(m.layer_ids[0])
            assert layer.symbology.encoding("color") is None

    @pytest.mark.parametrize(
        "asked, sizes",
        [({"size": 30}, [30.0]), ({"size_column": "size"}, None)],
    )
    def test_opacity_and_sizes_work_beside_it(self, asked, sizes):
        """The other channels keep their own meaning."""
        with Map(crs=4326) as m:
            m.points(_places(size=[2.0, 5.0, 8.0]), color="red", opacity=0.5, **asked)
            assert _fills(m) == {"#ff000080"}
            drawn = m.artist().get_sizes().tolist()
            assert drawn == sizes if sizes else len(set(drawn)) == 3

    @pytest.mark.parametrize(
        "asked, fill",
        [
            ({"color": (1, 0, 0, 0.5)}, "#ff000080"),
            ({"color": "#ff000080"}, "#ff000080"),
            ({"color": (1, 0, 0, 0.5), "opacity": 0.2}, "#ff000033"),
        ],
    )
    def test_the_opacity_of_a_colour_is_kept(self, asked, fill):
        """Unless `opacity=` says otherwise."""
        with Map(crs=4326) as m:
            m.points(_places(size=[2.0, 5.0, 8.0]), **asked)
            assert _fills(m) == {fill}

    @pytest.mark.parametrize("asked", [{}, {"opacity": 0.8}])
    def test_no_colour_stays_none(self, asked):
        """An opacity does not turn it into black."""
        with Map(crs=4326) as m:
            m.points(_places(size=[2.0, 5.0, 8.0]), color="none", **asked)
            assert _fills(m) == set()
            assert m.layer_style().opacity == 0.0

    def test_a_column_wins(self):
        """As in `lines()`: the column named by the caller colours the points."""
        places = _places(size=[2.0, 5.0, 8.0])
        with Map(crs=4326) as both, Map(crs=4326) as column:
            both.points(places, column="size", color="red")
            column.points(places, column="size")
            assert _fills(both) == _fills(column)
            assert len(_fills(both)) == 3

    def test_a_scaling_still_scales(self):
        """A `LogNorm` under `color=` is not a colour, and colours the values as before."""
        from matplotlib.colors import LogNorm

        with Map(crs=4326) as m:
            m.points(_places(size=[2.0, 5.0, 8.0]), column="size", color=LogNorm(1, 10))
            assert _fills(m) == {"#5875e1ff", "#9fbfffff", "#f7ad90ff"}

    def test_a_column_name_is_refused_with_the_right_keyword(self):
        """`color="size"` is a slip for `column="size"`."""
        places = _places(size=[2.0, 5.0, 8.0])
        with Map(crs=4326) as m:
            with pytest.raises(ValueError, match=r"Map\.points\(\).*column='size'"):
                m.points(places, color="size")

    def test_it_survives_a_stored_figure(self, tmp_path):
        """A colour given as numbers is written down as text and read back."""
        import json

        from digitalearth.base.spec import FigureSpec

        path = tmp_path / "places.geojson"
        _places(size=[2.0, 5.0, 8.0]).to_file(path)
        with Map(crs=4326) as m:
            m.points(str(path), color=(1, 0, 0))
            stored = json.loads(json.dumps(m.figure_spec.to_dict()))
        with Map(crs=4326) as again:
            again.draw_figure(FigureSpec.from_dict(stored))
            assert _fills(again) == {"#ff0000ff"}
