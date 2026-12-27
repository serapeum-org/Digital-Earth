"""Tests for T7.2 — Map choropleth/polygons from a pyramids FeatureCollection of polygons."""

import pytest

from digitalearth.static import Map


@pytest.fixture
def polygons():
    """A polygon FeatureCollection built by buffering the point fixture, with a numeric 'fid' column.

    Returns:
        FeatureCollection: polygon geometries in EPSG:32618 with an 'fid' value column.
    """
    from pyramids.feature import FeatureCollection

    fc = FeatureCollection.read_file("tests/data/points.geojson")
    fc["geometry"] = fc.geometry.buffer(500.0)
    return fc


def test_choropleth(polygons):
    """choropleth fills polygons coloured by the chosen column."""
    m = Map(crs=polygons.epsg)
    m.choropleth(polygons, column="fid")
    assert len(m.layers) == 1
    assert m.ax.collections


def test_polygons_outline(polygons):
    """polygons draws outlines without a value mapping."""
    m = Map(crs=polygons.epsg)
    m.polygons(polygons)
    assert len(m.layers) == 1
    assert m.ax.collections


def test_choropleth_polygon_count(polygons):
    """choropleth draws at least one polygon per feature."""
    m = Map(crs=polygons.epsg)
    m.choropleth(polygons, column="fid")
    pc = m.artist()
    assert len(pc.get_paths()) >= len(polygons)


def test_polygon_vertices_multipolygon():
    """_polygon_vertices expands a MultiPolygon into one ring per part, with an empty hole list each."""
    import geopandas as gpd
    from shapely.geometry import MultiPolygon, Polygon

    p1 = Polygon([(0, 0), (1, 0), (1, 1)])
    p2 = Polygon([(2, 2), (3, 2), (3, 3)])
    mp = MultiPolygon([p1, p2])
    series = gpd.GeoSeries([mp])
    polys, repeats, holes = Map._polygon_vertices(series)
    assert len(polys) == 2
    assert repeats == [2]
    assert holes == [[], []]


def test_polygon_vertices_keeps_interiors():
    """_polygon_vertices returns a polygon's interior rings, aligned one-to-one with its exterior."""
    import geopandas as gpd
    from shapely.geometry import box

    ring = box(0, 0, 10, 10).difference(box(4, 4, 6, 6))
    polys, repeats, holes = Map._polygon_vertices(gpd.GeoSeries([ring]))
    assert len(polys) == 1
    assert len(holes) == 1
    assert len(holes[0]) == 1, "the one interior ring of the donut must survive"
    assert holes[0][0].shape[1] == 2


def _pixel_at(m, x, y):
    """Return the RGB triple drawn at display-CRS coordinate (x, y)."""
    import numpy as np

    m.fig.canvas.draw()
    pixels = np.asarray(m.fig.canvas.buffer_rgba())
    px, py = m.ax.transData.transform((x, y))
    return pixels[pixels.shape[0] - 1 - int(py), int(px), :3].tolist()


def _hole_areas():
    """A GeoDataFrame with an enclave (inner), the ring that surrounds it, and a far solid box."""
    import geopandas as gpd
    from shapely.geometry import box

    inner = box(4, 4, 6, 6)
    ring = box(0, 0, 10, 10).difference(box(4, 4, 6, 6))
    far = box(20, 0, 30, 10)
    return gpd.GeoDataFrame(
        {"pop": [1.0, 2.0, 3.0]}, geometry=[inner, ring, far], crs=4326
    )


def test_choropleth_leaves_the_hole_open():
    """The enclave keeps its own (lowest) class colour; the ring does not paint over its hole (#915)."""
    from matplotlib import colormaps

    areas = _hole_areas()
    m = Map(crs=4326).choropleth(
        areas, "pop", scheme="equal_interval", k=3, cmap="viridis"
    )
    inner = _pixel_at(m, 5, 5)
    ring = _pixel_at(m, 2, 2)
    assert inner != ring, f"the enclave was painted with the ring's colour: {inner}"
    expected = [round(c * 255) for c in colormaps["viridis"](0.0)[:3]]
    assert max(abs(a - b) for a, b in zip(inner, expected)) <= 2, (
        f"the enclave should be the lowest class colour {expected}, got {inner}"
    )


def test_polygons_draws_the_hole_outline():
    """polygons() gives the ring's path a second sub-path, so the hole's edge is stroked too (#915)."""
    from matplotlib.path import Path as MplPath

    areas = _hole_areas()
    m = Map(crs=4326).polygons(areas)
    ring_path = m.artist().get_paths()[1]  # order is [inner, ring, far]
    moveto = int((ring_path.codes == MplPath.MOVETO).sum())
    assert moveto == 2, (
        f"the ring path should open with an exterior and one interior MOVETO, got {moveto}"
    )


def test_choropleth_without_holes_is_unchanged():
    """A choropleth of hole-free polygons draws one sub-path each — no spurious interior (#915)."""
    import geopandas as gpd
    from matplotlib.path import Path as MplPath
    from shapely.geometry import box

    areas = gpd.GeoDataFrame(
        {"pop": [1.0, 2.0]}, geometry=[box(0, 0, 10, 10), box(20, 0, 30, 10)], crs=4326
    )
    m = Map(crs=4326).choropleth(
        areas, "pop", scheme="equal_interval", k=2, cmap="viridis"
    )
    for path in m.artist().get_paths():
        assert int((path.codes == MplPath.MOVETO).sum()) == 1


class TestTheColormapIsANamedArgument:
    """`cmap=` was only ever a keyword in `**opts`, and is now in the signature (#324).

    The Core declares `cmap` as a keyword of `choropleth` on every tier; this tier took it and forwarded it
    to `PolygonGlyph` without naming it, so it worked and appeared nowhere a caller would look. Naming it
    must not move it — these are what say so.
    """

    def test_the_named_colormap_still_reaches_the_drawing(self, polygons):
        """The keyword travels exactly as far as it did when it rode in `**opts`.

        Args:
            polygons: The polygon fixture.
        """
        with Map(crs=polygons.epsg) as built:
            built.choropleth(polygons, column="fid", cmap="magma", name="areas")
            assert built.ax.collections[-1].get_cmap().name == "magma"

    def test_the_figure_describes_the_colormap_it_was_given(self, polygons):
        """Described as well as drawn, so a figure read back elsewhere is coloured the same.

        Args:
            polygons: The polygon fixture.
        """
        with Map(crs=polygons.epsg) as built:
            built.choropleth(polygons, column="fid", cmap="magma", name="areas")
            described = built.figure_spec.layers.get("areas").symbology.props
            assert described["opts"]["cmap"] == "magma", described

    def test_a_call_without_one_names_no_colormap(self, polygons):
        """The default is unchanged: nothing recorded, so the glyph's own choice stands.

        Args:
            polygons: The polygon fixture.
        """
        with Map(crs=polygons.epsg) as built:
            built.choropleth(polygons, column="fid", name="areas")
            described = built.figure_spec.layers.get("areas").symbology.props
            assert "cmap" not in described.get("opts", {}), described
