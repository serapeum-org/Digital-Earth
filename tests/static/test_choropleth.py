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


@pytest.mark.parametrize(
    "draw",
    [
        lambda m, areas: m.choropleth(areas, column="v"),
        lambda m, areas: m.choropleth(areas, column="v", scheme="categorical"),
        lambda m, areas: m.cartogram(areas, scale="v", column="v"),
        lambda m, areas: m.polygons(areas, scheme="greedy"),
    ],
    ids=["ramp", "categories", "cartogram", "greedy"],
)
def test_a_fill_the_globe_cuts_throughout_is_skipped(draw):
    """An area over the edge is not drawn, and a layer of nothing else is a warning and no error."""
    import geopandas as gpd
    from pyramids.feature import FeatureCollection
    from shapely.geometry import box

    areas = FeatureCollection(
        gpd.GeoDataFrame({"v": [1.0]}, geometry=[box(85, 0, 95, 10)], crs=4326)
    )
    with Map(crs="+proj=ortho +lat_0=0 +lon_0=0") as m:
        draw(m, areas)
        assert m.layer_ids == []
