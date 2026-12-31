"""`polygons(scheme="greedy")`: neighbouring areas in different colours, without a column (#965)."""

import json

import geopandas as gpd
import pytest
from pyramids.feature import FeatureCollection
from shapely.geometry import MultiPolygon, Polygon, box

from digitalearth.base.spec import FigureSpec
from digitalearth.static import Map


@pytest.fixture
def grid():
    """Nine square cells, three by three; the middle one touches all the others."""
    cells = [box(i, j, i + 1, j + 1) for j in range(3) for i in range(3)]
    return FeatureCollection(gpd.GeoDataFrame(geometry=cells, crs=4326))


def _fills(m):
    """Return the fill of each drawn polygon, in their order."""
    m.fig.canvas.draw()
    return [tuple(each) for each in m.artist().get_facecolor()]


def _alike(fills, areas):
    """Return the pairs of neighbours that have one colour."""
    near = areas.adjacency()
    return [(i, j) for i in near for j in near[i] if i < j and fills[i] == fills[j]]


@pytest.mark.parametrize("scheme", ["greedy", "Greedy"])
@pytest.mark.parametrize("crs", [4326, 3857])
def test_neighbours_have_different_colours(grid, crs, scheme):
    """Nine cells in four colours, on any map."""
    with Map(crs=crs) as m:
        m.polygons(grid, scheme=scheme)
        fills = _fills(m)
        assert len(fills) == 9
        assert len(set(fills)) == 4
        assert _alike(fills, grid) == []


def test_the_colours_mean_nothing(grid):
    """So there is no legend, no colour to explain, and no class edges."""
    with Map(crs=4326) as m:
        m.polygons(grid, scheme="greedy", name="cells")
        assert m.ax.get_legend() is None
        assert m.get_layer("cells").symbology.encoding("color") is None
        assert m.last_breaks is None
        with pytest.raises(ValueError):
            m.legend("cells")


def test_the_callers_colours_and_opacity_are_used(grid):
    """`cmap=` and `opacity=` work as they do for a column of categories."""
    with Map(crs=4326) as m:
        m.polygons(grid, scheme="greedy", cmap="Set2", opacity=0.5)
        fills = _fills(m)
        assert fills[0][:3] == pytest.approx((0.4, 0.761, 0.647), abs=0.001)
        assert {each[3] for each in fills} == {0.5}


def test_an_area_of_several_parts_has_one_colour(grid):
    """The parts are one area, so what touches either of them differs from both."""
    parts = MultiPolygon([box(3, 0, 4, 1), box(-1, 2, 0, 3)])
    areas = FeatureCollection(
        gpd.GeoDataFrame(geometry=[*grid.geometry, parts], crs=4326)
    )
    with Map(crs=4326) as m:
        m.polygons(areas, scheme="greedy")
        fills = _fills(m)
        assert len(fills) == 11
        assert fills[9] == fills[10]
        assert _alike(fills[:10], areas) == []


def test_an_area_without_a_shape_is_left_out(grid):
    """As for every other fill, and the rest is coloured."""
    areas = gpd.GeoDataFrame(geometry=[Polygon(), *grid.geometry], crs=4326)
    with Map(crs=4326) as m:
        m.polygons(areas, scheme="greedy")
        fills = _fills(m)
        assert len(fills) == 9
        assert _alike(fills, grid) == []


def test_a_globe_keeps_the_colours_of_what_it_shows():
    """The far side is left out, and the neighbours that show still differ."""
    shapes = [box(170, 0, 180, 10), box(0, 0, 10, 10), box(10, 0, 20, 10)]
    areas = FeatureCollection(gpd.GeoDataFrame(geometry=shapes, crs=4326))
    with Map(crs="+proj=ortho +lat_0=0 +lon_0=0") as m:
        m.polygons(areas, scheme="greedy")
        assert len(set(_fills(m))) == 2


def test_a_column_is_refused(grid):
    """The colours come from the neighbours, so a column would be ignored."""
    grid["v"] = range(9)
    with Map(crs=4326) as m:
        with pytest.raises(ValueError, match="takes no column="):
            m.polygons(grid, column="v", scheme="greedy")


def test_a_stored_figure_keeps_them(grid, tmp_path):
    """The layer is drawn again from its description."""
    path = tmp_path / "cells.geojson"
    grid.to_file(path)
    with Map(crs=4326) as m, Map(crs=4326) as again:
        m.polygons(str(path), scheme="greedy")
        stored = json.loads(json.dumps(m.figure_spec.to_dict()))
        again.draw_figure(FigureSpec.from_dict(stored))
        assert _fills(again) == _fills(m)


def test_a_style_file_is_refused(grid):
    """A style file colours by a column, so it would show these areas in one colour."""
    with Map(crs=4326) as m:
        m.polygons(grid, scheme="greedy", name="cells")
        with pytest.raises(ValueError, match="'cells'.*by their neighbours"):
            m.layer_style("cells")


def test_a_stored_figure_keeps_a_colormap_object(grid, tmp_path):
    """matplotlib's own are written down by name."""
    from matplotlib import colormaps

    path = tmp_path / "cells.geojson"
    grid.to_file(path)
    with Map(crs=4326) as m, Map(crs=4326) as again:
        m.polygons(str(path), scheme="greedy", cmap=colormaps["Set2"])
        stored = json.loads(json.dumps(m.figure_spec.to_dict()))
        again.draw_figure(FigureSpec.from_dict(stored))
        assert _fills(m)[0] == colormaps["Set2"](0)
        assert _fills(again) == _fills(m)
