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


def test_cartogram_without_column_keeps_holes():
    """cartogram() with no value column still opens each polygon's holes (#915, no-column branch)."""
    import geopandas as gpd
    from matplotlib.path import Path as MplPath
    from shapely.geometry import box

    ring = box(0, 0, 10, 10).difference(box(4, 4, 6, 6))
    plain = box(20, 0, 30, 10)
    areas = gpd.GeoDataFrame({"w": [1.0, 1.0]}, geometry=[ring, plain], crs=4326)
    m = Map(crs=4326).cartogram(areas, scale="w")  # column defaults to None
    paths = m.artist().get_paths()
    moveto = [int((p.codes == MplPath.MOVETO).sum()) for p in paths]
    assert moveto[0] == 2, (
        f"the ring cartogram cell should keep its hole, got MOVETOs {moveto}"
    )


def _multipart_areas():
    """Six features with a numeric 'v'; the one valued 0 is split into six parts, the rest single.

    A per-part classification over-weights the split feature's value (it counts six times); a per-feature
    classification counts it once. The parts of value 0 sit at x in 0..5; the single features at x in 10..14.

    Returns:
        GeoDataFrame: polygons in EPSG:4326 with values 0..5, the first a six-part MultiPolygon.
    """
    import geopandas as gpd
    from shapely.geometry import MultiPolygon, box

    split = MultiPolygon([box(i, 0, i + 0.6, 1) for i in range(6)])
    singles = [box(x, 0, x + 0.6, 1) for x in (10, 11, 12, 13, 14)]
    return gpd.GeoDataFrame(
        {"v": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]}, geometry=[split, *singles], crs=4326
    )


@pytest.mark.parametrize(
    "scheme",
    [
        "quantiles",
        "percentiles",
        "natural_breaks",
        "fisher_jenks",
        "std_mean",
        "equal_interval",
    ],
)
def test_choropleth_classifies_once_per_feature(scheme):
    """A feature of several parts counts once when classes are cut, matching the per-feature breaks (#888)."""
    from digitalearth.base.spec import Scale

    areas = _multipart_areas()
    m = Map(crs=4326).choropleth(areas, "v", scheme=scheme, k=3)
    scale = m.get_layer(m.layer_ids[0]).symbology.encoding("color").scale
    expected = tuple(Scale.breaks_of(areas["v"].to_numpy(), scheme, 3))
    assert tuple(scale.breaks) == pytest.approx(expected), (
        f"static {scheme} breaks {tuple(scale.breaks)} should equal the per-feature breaks {expected}"
    )


def test_choropleth_every_part_has_the_feature_colour():
    """Both outer parts of the six-part value-0 feature paint its single (lowest) class colour (#888)."""
    areas = _multipart_areas()
    m = Map(crs=4326).choropleth(areas, "v", scheme="quantiles", k=3, cmap="viridis")
    part_a = _pixel_at(m, 0.3, 0.5)  # first part of the value-0 feature
    part_b = _pixel_at(m, 5.3, 0.5)  # last part of the same feature
    top = _pixel_at(m, 14.3, 0.5)  # the single feature valued 5
    assert part_a == part_b, f"two parts of one feature differ: {part_a} vs {part_b}"
    assert part_a != top, (
        "the lowest feature should not share the highest feature's colour"
    )


class TestClassifyFeatures:
    """Unit tests for _classify_features — the #888 per-feature classification helper."""

    def test_rewrites_a_named_scheme_to_edges(self):
        """A data-driven scheme name becomes the explicit edges cut from the feature values."""
        from digitalearth.base.spec import Scale
        from digitalearth.static.builders.vector import _classify_features

        opts = {"scheme": "quantiles", "k": 2}
        _classify_features(opts, [0.0, 1.0, 2.0, 3.0])
        assert opts["scheme"] == list(
            Scale.breaks_of([0.0, 1.0, 2.0, 3.0], "quantiles", 2)
        )

    def test_defaults_the_class_count_when_k_is_absent(self):
        """With no k the helper cuts DEFAULT_CLASS_COUNT classes (k + 1 edges)."""
        from digitalearth.base.spec import DEFAULT_CLASS_COUNT
        from digitalearth.static.builders.vector import _classify_features

        opts = {"scheme": "equal_interval"}
        _classify_features(opts, list(range(20)))
        assert len(opts["scheme"]) == DEFAULT_CLASS_COUNT + 1

    @pytest.mark.parametrize(
        "scheme", [None, [0, 5, 10], "categorical", "UserDefined", "user_defined"]
    )
    def test_leaves_count_independent_schemes_untouched(self, scheme):
        """None, an edge list, categorical and the UserDefined name do not depend on the part count."""
        from digitalearth.static.builders.vector import _classify_features

        opts = {"scheme": scheme}
        _classify_features(opts, [0.0, 1.0, 2.0, 3.0])
        assert opts["scheme"] == scheme

    def test_noop_when_values_is_none(self):
        """With no feature values there is nothing to cut, so the scheme is left as its name."""
        from digitalearth.static.builders.vector import _classify_features

        opts = {"scheme": "quantiles"}
        _classify_features(opts, None)
        assert opts["scheme"] == "quantiles"


class TestPolygonHoleHelpers:
    """Unit tests for the #915 hole-handling helpers in the static vector builder."""

    def test_ring_orientation_signs(self):
        """_ring_orientation returns +1 for a counter-clockwise ring and -1 for a clockwise one."""
        import numpy as np

        from digitalearth.static.builders.vector import _ring_orientation

        ccw = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]], float)
        assert _ring_orientation(ccw) == 1.0, "a CCW ring should read positive"
        assert _ring_orientation(ccw[::-1]) == -1.0, "reversing it should flip the sign"

    def test_ring_codes_open_and_close(self):
        """_ring_codes marks the first vertex MOVETO, the last CLOSEPOLY, and the rest LINETO."""
        from matplotlib.path import Path as MplPath

        from digitalearth.static.builders.vector import _ring_codes

        codes = _ring_codes(5)
        assert codes[0] == MplPath.MOVETO
        assert codes[-1] == MplPath.CLOSEPOLY
        assert set(codes[1:-1].tolist()) == {MplPath.LINETO}

    def test_compound_path_flips_a_same_winding_interior(self):
        """A hole winding the same way as its exterior is reversed, so the fill rule can cut it."""
        import numpy as np

        from digitalearth.static.builders.vector import (
            _compound_polygon_path,
            _ring_orientation,
        )

        ext = np.array([[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]], float)  # CCW
        hole = np.array([[4, 4], [6, 4], [6, 6], [4, 6], [4, 4]], float)  # also CCW
        verts, codes = _compound_polygon_path(ext, [hole])
        interior = verts[len(ext) :]
        assert _ring_orientation(interior) == -1.0, (
            "the interior must come out wound opposite the exterior"
        )
        assert len(codes) == len(ext) + len(hole)

    def test_compound_path_keeps_an_opposite_interior(self):
        """An interior already wound opposite the exterior is kept as-is (no needless reversal)."""
        import numpy as np

        from digitalearth.static.builders.vector import _compound_polygon_path

        ext = np.array([[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]], float)  # CCW
        hole = np.array([[4, 4], [4, 6], [6, 6], [6, 4], [4, 4]], float)  # CW
        verts, _ = _compound_polygon_path(ext, [hole])
        assert np.array_equal(verts[len(ext) :], hole), (
            "an opposite-wound hole should not be reversed"
        )

    def test_compound_path_drops_a_nonfinite_interior(self):
        """An interior ring with a non-finite vertex is dropped rather than poisoning the path."""
        import numpy as np

        from digitalearth.static.builders.vector import _compound_polygon_path

        ext = np.array([[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]], float)
        bad = np.array([[4, 4], [np.inf, 4], [6, 6], [4, 6], [4, 4]], float)
        verts, codes = _compound_polygon_path(ext, [bad])
        assert len(verts) == len(ext), (
            "only the exterior should survive a non-finite hole"
        )
        assert np.isfinite(verts).all()

    def test_apply_holes_is_a_noop_without_holes(self):
        """_apply_polygon_holes leaves the collection's own paths untouched when nothing has a hole."""
        import numpy as np
        from matplotlib.collections import PolyCollection

        from digitalearth.static.builders.vector import _apply_polygon_holes

        square = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
        pc = PolyCollection([square])
        before = pc.get_paths()
        _apply_polygon_holes(pc, [square], [[]])
        assert pc.get_paths() is before, (
            "with no holes the paths object must not be rebuilt"
        )

    def test_apply_holes_repaths_only_when_a_hole_exists(self):
        """When one polygon has a hole, its path gains a second MOVETO while the other keeps one."""
        import numpy as np
        from matplotlib.collections import PolyCollection
        from matplotlib.path import Path as MplPath

        from digitalearth.static.builders.vector import _apply_polygon_holes

        ring = np.array([[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]], float)
        hole = np.array([[4, 4], [6, 4], [6, 6], [4, 6], [4, 4]], float)
        plain = np.array([[20, 0], [30, 0], [30, 10], [20, 10], [20, 0]], float)
        pc = PolyCollection([ring, plain])
        _apply_polygon_holes(pc, [ring, plain], [[hole], []])
        paths = pc.get_paths()
        assert int((paths[0].codes == MplPath.MOVETO).sum()) == 2, (
            "the holed polygon needs two sub-paths"
        )
        assert int((paths[1].codes == MplPath.MOVETO).sum()) == 1, (
            "the plain polygon stays single"
        )

    def test_finite_polygons_filters_holes_in_lockstep(self):
        """_finite_polygons(holes=...) drops a non-finite polygon's hole too, keeping it aligned."""
        import numpy as np

        good = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]])
        bad = np.array([[0.0, 0.0], [np.inf, 0.0], [1.0, 1.0]])
        hole_a = [np.array([[0.2, 0.2], [0.4, 0.2], [0.3, 0.4]])]
        kept, values, kept_holes = Map._finite_polygons([good, bad], None, [hole_a, []])
        assert len(kept) == 1
        assert values is None
        assert kept_holes == [hole_a], (
            "the surviving polygon keeps its hole; the dropped one's goes with it"
        )
