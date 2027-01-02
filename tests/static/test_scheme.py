"""Tests for categorical ``scheme`` on the value-colored Map methods (cleopatra classify, #154).

``choropleth`` / ``voronoi`` / ``cartogram`` / ``quadtree`` forward ``scheme``/``k`` to ``PolygonGlyph``; a set
``scheme`` must bin the values into discrete classes — i.e. the mappable carries a ``BoundaryNorm`` — while the
default (no ``scheme``) stays a continuous norm.
"""

import pandas as pd
import pytest
from matplotlib.colors import BoundaryNorm, ListedColormap, to_hex

from digitalearth.base.symbology import (
    MISSING_COLOR,
    categorical_colors,
    resolve_categorical_cmap,
)
from digitalearth.static import Map


@pytest.fixture
def points_fc():
    """Point fixture (EPSG:32618, numeric 'fid')."""
    from pyramids.feature import FeatureCollection

    return FeatureCollection.read_file("tests/data/points.geojson")


@pytest.fixture
def polygons(points_fc):
    """Polygon fixture: buffered points with a numeric 'fid' column."""
    fc = points_fc.copy()
    fc["geometry"] = fc.geometry.buffer(500.0)
    return fc


@pytest.fixture
def zoned(polygons):
    """Polygon fixture carrying a nominal 'zone' column of three unordered classes."""
    fc = polygons.copy()
    labels = ["urban", "rural", "park"]
    fc["zone"] = [labels[i % len(labels)] for i in range(len(fc))]
    return fc


def rendered_colors(mappable, count):
    """Return the first ``count`` colours of a categorical mappable's colormap, as lower-case hex."""
    cmap = mappable.get_cmap()
    return [to_hex(cmap(i)) for i in range(count)]


@pytest.mark.parametrize(
    "cmap",
    [None, "viridis", "Set2", "coolwarm", "RdBu", "plasma"],
    ids=[
        "default",
        "continuous-default",
        "qualitative",
        "linseg-coolwarm",
        "linseg-rdbu",
        "long-list",
    ],
)
def test_categorical_cmap_agrees_with_the_sibling_tiers(zoned, cmap):
    """Static must resolve ``cmap`` through the same sentinel as web/interactive, else one cmap means two maps.

    cleopatra swaps its *own* continuous default (``coolwarm_r``) for a qualitative map, while the sibling tiers
    swap ``viridis`` — so without a shared sentinel ``cmap="viridis"`` renders viridis here and tab10 there (M1).
    The honoured ``LinearSegmentedColormap`` cases (``coolwarm``/``RdBu``, not the ``_r`` sentinel) guard the
    other half: both tiers must sample it at the same n evenly-spaced points, not the first-n near-identical
    LUT entries.
    """
    opts = {} if cmap is None else {"cmap": cmap}
    pc = (
        Map(crs=zoned.epsg)
        .choropleth(zoned, column="zone", scheme="categorical", **opts)
        .artist()
    )
    _, expected = categorical_colors(zoned["zone"], resolve_categorical_cmap(cmap))
    assert rendered_colors(pc, len(expected)) == [c.lower() for c in expected]


def test_categories_span_a_colormap_that_lists_256_colours(zoned):
    """Three classes take its start, its middle and its end, and the figure still names the colormap."""
    m = Map(crs=zoned.epsg)
    m.choropleth(zoned, column="zone", scheme="categorical", cmap="plasma", name="z")
    assert rendered_colors(m.artist("z"), 3) == ["#0d0887", "#cc4778", "#f0f921"]
    assert m.figure_spec.layers.get("z").symbology.props["opts"]["cmap"] == "plasma"


def test_categorical_cmap_cycles_in_step_with_the_sibling_tiers(polygons):
    """Past the palette length the static render must cycle the cmap the same way the sibling helper does.

    `Accent` has 8 entries; giving every polygon a distinct class (10 of them) wraps classes 8 and 9 back to the
    palette start, and static (via cleopatra) and web/interactive (via `categorical_colors`) must land on the
    same colour for the wrapped classes too, not just the first eight.
    """
    fc = polygons.copy()
    fc["zone"] = [f"c{i:02d}" for i in range(len(fc))]
    pc = (
        Map(crs=fc.epsg)
        .choropleth(fc, column="zone", scheme="categorical", cmap="Accent")
        .artist()
    )
    categories, expected = categorical_colors(fc["zone"], "Accent")
    assert len(categories) > 8, (
        "the fixture must span more classes than the 8-colour palette to force a cycle"
    )
    assert rendered_colors(pc, len(categories)) == [c.lower() for c in expected], (
        "static cycles in step"
    )


def test_categorical_missing_values_are_drawn_neutral(polygons):
    """A missing category is drawn neutral, not invisible — matching the web/interactive tiers (M4).

    cleopatra codes a missing category as ``NaN``, whose default "bad" colour is fully transparent, so the
    feature would render as nothing and be indistinguishable from one that was never in the collection.
    """
    fc = polygons.copy()
    zones = [["urban", "rural"][i % 2] for i in range(len(fc))]
    zones[0] = None
    fc["zone"] = zones
    m = Map(crs=fc.epsg)
    m.choropleth(fc, column="zone", scheme="categorical")
    pc = m.artist()
    pc.update_scalarmappable()  # resolve the value array into facecolors
    facecolors = pc.get_facecolors()
    assert to_hex(facecolors[0]) == MISSING_COLOR, (
        "the null-attribute polygon must be drawn neutral"
    )
    assert facecolors[0][3] > 0, (
        "and must be visible at all (the default bad colour is fully transparent)"
    )
    assert [t.get_text() for t in m.layers[-1][0].category_legend.get_texts()] == [
        "rural",
        "urban",
    ]


def test_graduated_missing_values_are_drawn_neutral(polygons):
    """A missing value under a *graduated* scheme is neutral too, not invisible (M1).

    Test scenario:
        The 3-D tier lifted ``NaN`` out of the ramp onto ``MISSING_COLOR`` (``classified_scalars``) while
        the other tiers were left as they were, so the same column read as "missing" on one tier and as
        nothing at all here — the cross-tier divergence the shared constant exists to prevent, pointing the
        other way. A classified scheme puts ``NaN`` outside every class exactly as a categorical one does,
        so it is painted the same neutral colour.
    """
    fc = polygons.copy()
    values = [float(index) for index in range(len(fc))]
    values[0] = float("nan")
    fc["graded"] = values
    m = Map(crs=fc.epsg)
    m.choropleth(fc, column="graded", scheme="quantiles", k=3)
    pc = m.artist()
    pc.update_scalarmappable()  # resolve the value array into facecolors
    facecolors = pc.get_facecolors()
    assert to_hex(facecolors[0]) == MISSING_COLOR, (
        "a graduated layer's missing value must be neutral, not the ramp's lowest class"
    )
    assert facecolors[0][3] > 0, (
        "and must be visible at all (the default bad colour is fully transparent)"
    )


def test_a_continuous_ramp_leaves_a_missing_value_to_the_renderer(polygons):
    """The neutral colour is the *classified* rule, and deliberately stops there.

    Test scenario:
        A continuous ramp has no classes for a value to fall outside of, and no tier repaints it — the web
        tier's ``["interpolate", …]`` and the interactive colorbar both leave a null to the renderer. Pinning
        that here keeps the scope of the classified rule explicit, and keeps ``grid_cells``' nodata cells
        (a continuous render) drawing as they always have.
    """
    fc = polygons.copy()
    values = [float(index) for index in range(len(fc))]
    values[0] = float("nan")
    fc["graded"] = values
    m = Map(crs=fc.epsg)
    m.choropleth(fc, column="graded")
    pc = m.artist()
    pc.update_scalarmappable()
    assert pc.get_facecolors()[0][3] == 0.0, (
        "a continuous ramp keeps matplotlib's transparent 'bad' colour; only classes are repainted"
    )


@pytest.mark.parametrize(
    "dtype", ["object", "string"], ids=["object-None", "nullable-pdNA"]
)
def test_categorical_nulls_never_become_a_category(polygons, dtype):
    """The same logical data must render the same whether its nulls are ``None`` or ``pd.NA`` (M5).

    A pandas nullable dtype spells its nulls ``pd.NA``, which survives cleopatra's ``is None``/float-NaN test
    and becomes a real ``<NA>`` class — taking a palette colour and shifting every other category's.
    """
    fc = polygons.copy()
    zones = [["urban", "rural"][i % 2] for i in range(len(fc))]
    zones[0] = None
    fc["zone"] = pd.array(zones, dtype=dtype)
    m = Map(crs=fc.epsg)
    m.choropleth(fc, column="zone", scheme="categorical")
    pc = m.artist()
    labels = [t.get_text() for t in m.layers[-1][0].category_legend.get_texts()]
    assert labels == ["rural", "urban"], (
        "a null must not become a category, whatever its dtype spelling"
    )
    pc.update_scalarmappable()
    assert to_hex(pc.get_facecolors()[0]) == MISSING_COLOR, (
        "the null row is missing data, not a class"
    )


@pytest.mark.parametrize("spelling", ["categorical", "Categorical", "CATEGORICAL"])
def test_categorical_scheme_spelling_is_case_insensitive(zoned, spelling):
    """A case-variant ``scheme`` renders the same map, as it already does on the web tier (M3).

    cleopatra dispatches on an exact ``== "categorical"``, so an unnormalized case variant used to set up a
    categorical render here and then fall through to the continuous path there, dying in ``np.isfinite`` on a
    string column.
    """
    m = Map(crs=zoned.epsg)
    m.choropleth(zoned, column="zone", scheme=spelling)
    pc = m.artist()
    assert isinstance(pc.norm, BoundaryNorm)
    assert [t.get_text() for t in m.layers[-1][0].category_legend.get_texts()] == [
        "park",
        "rural",
        "urban",
    ]


def test_the_spelling_of_the_scheme_is_free_for_points_of_a_text_column(zoned):
    """A text column is refused under a ramp, and a case variant of `"categorical"` is not a ramp.

    Args:
        zoned: Polygons with a text column, drawn here as one point each.
    """
    centres = zoned.copy()
    centres["geometry"] = zoned.geometry.centroid
    drawn = [
        Map(crs=zoned.epsg).points(centres, column="zone", scheme=spelling).artist()
        for spelling in ("categorical", "CATEGORICAL")
    ]
    colours = [rendered_colors(artist, len(centres)) for artist in drawn]
    assert colours[0] == colours[1]


def test_categorical_cmap_coolwarm_r_is_a_known_upstream_divergence(zoned):
    """``cmap="coolwarm_r"`` is cleopatra's own sentinel, so the static tier swaps it where web honours it.

    Pins the one divergence that cannot be resolved from this side (it needs an upstream change), so a future
    cleopatra release that changes the rule fails here loudly instead of drifting silently.
    """
    pc = (
        Map(crs=zoned.epsg)
        .choropleth(zoned, column="zone", scheme="categorical", cmap="coolwarm_r")
        .artist()
    )
    _, web_colors = categorical_colors(
        zoned["zone"], resolve_categorical_cmap("coolwarm_r")
    )
    _, tab10 = categorical_colors(zoned["zone"], "tab10")
    assert rendered_colors(pc, 3) == [c.lower() for c in tab10], (
        "static swaps cleopatra's own default sentinel"
    )
    assert [c.lower() for c in web_colors] != [c.lower() for c in tab10], (
        "web honours it — the divergence"
    )


def test_choropleth_scheme_is_discrete(polygons):
    """A scheme bins choropleth fills into discrete classes (BoundaryNorm); default is continuous."""
    discrete = (
        Map(crs=polygons.epsg)
        .choropleth(polygons, column="fid", scheme="quantiles", k=3)
        .artist()
    )
    continuous = Map(crs=polygons.epsg).choropleth(polygons, column="fid").artist()
    assert isinstance(discrete.norm, BoundaryNorm)
    assert not isinstance(continuous.norm, BoundaryNorm)


def test_choropleth_categorical_colors_each_distinct_value(polygons):
    """scheme='categorical' gives every distinct value its own class code (cleopatra >=0.26, CAT-5)."""
    fc = polygons.copy()
    fc["zone"] = ["urban", "rural", "park"] * (len(fc) // 3) + ["urban"] * (len(fc) % 3)
    pc = Map(crs=fc.epsg).choropleth(fc, column="zone", scheme="categorical").artist()
    assert isinstance(pc.norm, BoundaryNorm)
    # the mappable carries integer class codes (one per distinct label), not the labels themselves
    assert sorted(set(pc.get_array().tolist())) == [0.0, 1.0, 2.0]


def test_choropleth_categorical_draws_a_swatch_legend(polygons):
    """A categorical fill is keyed by a labelled swatch legend, not a colorbar (the codes would be opaque)."""
    fc = polygons.copy()
    fc["zone"] = ["urban", "rural"] * (len(fc) // 2) + ["urban"] * (len(fc) % 2)
    m = Map(crs=fc.epsg)
    m.choropleth(fc, column="zone", scheme="categorical")
    glyph = m.layers[-1][0]
    assert glyph.cbar is None
    assert [t.get_text() for t in glyph.category_legend.get_texts()] == [
        "rural",
        "urban",
    ]


def test_choropleth_categorical_legend_can_be_suppressed(polygons):
    """An explicit add_colorbar=False keeps the glyph from drawing its own key (the Scene takes over)."""
    fc = polygons.copy()
    fc["zone"] = ["urban", "rural"] * (len(fc) // 2) + ["urban"] * (len(fc) % 2)
    m = Map(crs=fc.epsg)
    m.choropleth(fc, column="zone", scheme="categorical", add_colorbar=False)
    assert m.layers[-1][0].category_legend is None


def test_graduated_choropleth_still_defers_its_key_to_the_scene(polygons):
    """The categorical legend default must not leak into the graduated/continuous path (Scene owns that).

    The load-bearing assertion is on ``add_colorbar``: cleopatra resets ``category_legend`` to None on every
    ``plot()`` and only sets it on the categorical branch, so asserting it is None on a graduated fill can never
    fail — it would pass even if ``_polygon_layer`` wrongly defaulted ``add_colorbar=True`` for every scheme,
    which is exactly the leak this test guards. Assert the default the glyph actually received instead.
    """
    m = Map(crs=polygons.epsg)
    m.choropleth(polygons, column="fid", scheme="quantiles", k=3)
    glyph = m.layers[-1][0]
    assert glyph.default_options["add_colorbar"] is False, (
        "the Scene, not the glyph, owns the graduated key"
    )
    assert glyph.cbar is None


def test_voronoi_scheme_is_discrete(points_fc):
    """voronoi honours a categorical scheme on its filled cells."""
    pc = (
        Map(crs=points_fc.epsg)
        .voronoi(points_fc, column="fid", scheme="quantiles", k=3)
        .artist()
    )
    assert isinstance(pc.norm, BoundaryNorm)


def test_cartogram_scheme_is_discrete(polygons):
    """cartogram honours a categorical scheme on its scaled polygons."""
    pc = (
        Map(crs=polygons.epsg)
        .cartogram(polygons, scale="fid", column="fid", scheme="quantiles", k=3)
        .artist()
    )
    assert isinstance(pc.norm, BoundaryNorm)


def test_quadtree_scheme_is_discrete(points_fc):
    """quadtree honours a categorical scheme on its aggregate cells."""
    pc = (
        Map(crs=points_fc.epsg)
        .quadtree(points_fc, column="fid", nmax=1, scheme="quantiles", k=3)
        .artist()
    )
    assert isinstance(pc.norm, BoundaryNorm)


def test_scheme_fisher_jenks(polygons):
    """The native Fisher-Jenks scheme is accepted (no mapclassify dependency)."""
    pc = (
        Map(crs=polygons.epsg)
        .choropleth(polygons, column="fid", scheme="fisher_jenks", k=3)
        .artist()
    )
    assert isinstance(pc.norm, BoundaryNorm)


def test_categorical_scheme_without_column_is_refused(polygons):
    """``polygons(scheme="categorical")`` with no ``column`` is refused, not silently ignored (#332).

    A scheme classifies a column, so a categorical scheme with no column to classify is a dropped styling
    request. ``polygons`` used to draw plain outlines and say nothing; it now refuses, naming the call and
    ``column=`` — the same answer ``points`` and the interactive tier give.
    """
    m = Map(crs=polygons.epsg)
    with pytest.raises(
        ValueError,
        match=r"polygons\(\): scheme= classifies column=, which was not given",
    ):
        m.polygons(polygons, scheme="categorical")


@pytest.mark.parametrize(
    "fixture,call",
    [
        ("points_fc", lambda m, fc: m.voronoi(fc, column="fid", scheme="categorical")),
        (
            "polygons",
            lambda m, fc: m.cartogram(
                fc, scale="fid", column="fid", scheme="categorical"
            ),
        ),
        (
            "points_fc",
            lambda m, fc: m.quadtree(fc, column="fid", nmax=1, scheme="categorical"),
        ),
    ],
    ids=["voronoi", "cartogram", "quadtree"],
)
def test_sibling_polygon_methods_honour_categorical(request, fixture, call):
    """voronoi/cartogram/quadtree inherit the categorical path through the shared helper (L4).

    They accept ``scheme`` and pass values, so the ``add_colorbar`` categorical default reaches them too — the
    swatch legend must be drawn (and no colorbar), exactly as for :meth:`choropleth`.
    """
    fc = request.getfixturevalue(fixture)
    m = Map(crs=fc.epsg)
    call(m, fc)
    pc = m.artist()
    glyph = m.layers[-1][0]
    assert isinstance(pc.norm, BoundaryNorm)
    assert glyph.cbar is None
    assert glyph.category_legend is not None, (
        "a categorical sibling fill must draw its own swatch legend"
    )


def test_categorical_cmap_accepts_a_colormap_object(zoned):
    """A ``ListedColormap`` *object* passed as ``cmap`` reaches the render with its colours intact.

    :func:`resolve_categorical_cmap`'s own docstring tells callers to do this -- "to spread a perceptual map
    across the categories, sample it into a shorter ``ListedColormap`` yourself" -- so a non-string ``cmap`` is
    a documented contract, not an accident. The whole path has to cooperate: the resolver's
    ``cmap == _CONTINUOUS_DEFAULT_CMAP`` test compares a ``Colormap`` against a ``str`` and must not raise,
    and ``_draw_missing_neutral``'s ``get_cmap().with_extremes(...)`` must preserve the given colours.
    """
    palette = ListedColormap(["#d7191c", "#2c7bb6", "#fdae61"])
    m = Map(crs=zoned.epsg)
    m.choropleth(zoned, column="zone", scheme="categorical", cmap=palette)
    pc = m.artist()
    assert rendered_colors(pc, 3) == ["#d7191c", "#2c7bb6", "#fdae61"], (
        "the colormap object's own colours must survive to the artist"
    )


def test_resolve_categorical_cmap_passes_a_colormap_object_through(zoned):
    """The resolver leaves a ``Colormap`` object alone rather than swapping in the qualitative default.

    It decides with ``cmap is None or cmap == _CONTINUOUS_DEFAULT_CMAP``, which relies on matplotlib's
    ``Colormap.__eq__`` returning ``NotImplemented`` for a ``str`` instead of raising. Pinning it here means a
    matplotlib change to that comparison shows up as a failing test rather than a silently ignored palette.
    """
    palette = ListedColormap(["#d7191c", "#2c7bb6"])
    assert resolve_categorical_cmap(palette) is palette, (
        "an explicitly chosen colormap object must be honoured, not replaced by 'tab10'"
    )
