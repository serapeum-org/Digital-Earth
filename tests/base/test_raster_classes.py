"""Tests for :mod:`digitalearth.base.raster_classes` — the one raster classifier the three 2-D tiers share.

Expected values are computed independently of the module under test — sorted codes by hand, edges from
``numpy.quantile``/``linspace``, colours from ``sample_cmap``/``categorical_colors`` — so a test cannot pass by
agreeing with the code it checks.
"""

import numpy as np
import pytest

from digitalearth.base.landcover import land_cover_names
from digitalearth.base.raster_classes import (
    DEFAULT_CLASS_CMAP,
    MAX_RASTER_CATEGORIES,
    BandClasses,
    _is_code,
    asks_categorical,
    check_color_count,
    class_index,
    classes_of,
    classify_band,
    code_edges,
    is_categorical,
    raster_categories,
    recorded_scheme,
)
from digitalearth.base.spec import Scale
from digitalearth.base.symbology import (
    categorical_colors,
    resolve_categorical_cmap,
    sample_cmap,
)


class TestClassifyBand:
    """``classify_band`` cuts a band into classes and colours each one."""

    def test_codes_become_one_class_each_in_the_shared_palette(self):
        """A categorical band's classes are its codes, coloured as a categorical vector column would be.

        Test scenario:
            Codes 5, 1, 2 (with a NaN) give categories ``[1, 2, 5]``, edges half a step either side and midway
            between neighbours, and the shared default palette's first three colours.
        """
        classes = classify_band(
            np.array([[5, 1], [2, np.nan]]), "categorical", None, None
        )
        palette = categorical_colors([1, 2, 5], resolve_categorical_cmap(None))[1]
        assert list(classes.scale.categories) == [1, 2, 5], (
            f"categories {classes.scale.categories}"
        )
        assert classes.edges == (0.5, 1.5, 3.5, 5.5), f"edges {classes.edges}"
        assert list(classes.colors) == list(palette), (
            f"colours {classes.colors} != {palette}"
        )
        assert classes.is_categorical, "a categorical band should say so"

    def test_a_named_scheme_cuts_its_edges_and_samples_the_colormap(self):
        """Quantile classes take ``numpy``'s quantiles as edges and ``sample_cmap``'s colours.

        Test scenario:
            ``arange(25)`` cut into four quantile classes; the edges are the 0/25/50/75/100th percentiles and
            the colours four evenly spaced samples of Set2.
        """
        values = np.arange(25.0)
        classes = classify_band(values, "quantiles", 4, "Set2")
        expected = tuple(np.quantile(values, [0, 0.25, 0.5, 0.75, 1.0]))
        assert classes.edges == pytest.approx(expected), (
            f"edges {classes.edges} != {expected}"
        )
        assert list(classes.colors) == sample_cmap("Set2", 4), (
            f"colours {classes.colors}"
        )
        assert list(classes.scale.breaks) == list(classes.edges), (
            "the scale's breaks are the edges"
        )
        assert not classes.is_categorical, "a graduated band is not categorical"

    def test_k_none_takes_five_classes_and_cmap_none_takes_the_default(self):
        """Without ``k`` a named scheme cuts five classes, and without ``cmap`` they are sampled from viridis.

        Test scenario:
            Equal intervals over 0..10 with neither argument: six edges at every 2, viridis colours.
        """
        classes = classify_band(
            np.linspace(0.0, 10.0, 11), "equal_interval", None, None
        )
        assert classes.edges == pytest.approx(tuple(np.linspace(0.0, 10.0, 6))), (
            f"edges {classes.edges}"
        )
        assert list(classes.colors) == sample_cmap(DEFAULT_CLASS_CMAP, 5), (
            f"colours {classes.colors}"
        )

    def test_masked_cells_are_not_classified(self):
        """A masked cell's value does not move a graduated scheme's edges.

        Test scenario:
            The masked ``1000`` would stretch an equal-interval cut to 1000; masked, the edges span 0..4.
        """
        values = np.ma.masked_array([0.0, 1.0, 2.0, 4.0, 1000.0], mask=[0, 0, 0, 0, 1])
        classes = classify_band(values, "equal_interval", 2, "viridis")
        assert classes.edges == pytest.approx((0.0, 2.0, 4.0)), f"edges {classes.edges}"

    def test_an_unknown_scheme_is_refused_by_name(self):
        """A scheme the classifier does not know is refused, naming it.

        Test scenario:
            ``"nope"`` must not fall back to a ramp.
        """
        values = np.arange(5.0)
        with pytest.raises(ValueError, match="nope"):
            classify_band(values, "nope", 3, "viridis")


class TestPlanned:
    """`BandClasses.planned` — `classify_band` with the palette chosen for the caller."""

    #: A band every scheme below can cut.
    BAND = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, np.nan]])

    @pytest.mark.parametrize("scheme", ["categorical", "CATEGORICAL", "worldcover"])
    def test_codes_are_coloured_from_what_the_caller_asked_for(self, scheme):
        """The ramp a tier resolved for the band would give neighbouring codes neighbouring colours.

        Args:
            scheme: A scheme that gives each code a class.
        """
        band = np.array([10.0, 20.0, 80.0])
        planned = BandClasses.planned(
            band, scheme=scheme, k=None, cmap=None, resolved_cmap="viridis"
        )
        assert planned == classify_band(band, scheme, None, None), planned

    def test_codes_take_the_palette_the_caller_named(self):
        """An explicit `cmap` reaches the codes too."""
        planned = BandClasses.planned(
            self.BAND, scheme="categorical", k=None, cmap="Set2", resolved_cmap="Set2"
        )
        assert planned == classify_band(self.BAND, "categorical", None, "Set2"), planned

    @pytest.mark.parametrize("cmap", [None, "Set2"])
    @pytest.mark.parametrize("scheme", ["quantiles", "equal_interval", [0, 2, 9]])
    def test_graduated_classes_are_sampled_from_the_resolved_colormap(
        self, scheme, cmap
    ):
        """The colormap is the one a continuous drawing of the band would use.

        Args:
            scheme: A named scheme, or the class edges.
            cmap: What the caller asked for, which the tier has already read.
        """
        planned = BandClasses.planned(
            self.BAND, scheme=scheme, k=2, cmap=cmap, resolved_cmap="magma"
        )
        assert planned == classify_band(self.BAND, scheme, 2, "magma"), planned

    @pytest.mark.parametrize("limits", [(0.0, 10.0), (None, 3.0), (2.0, None)])
    def test_the_limits_pin_a_named_graduated_scheme(self, limits):
        """Either end may be left open.

        Args:
            limits: The window.
        """
        planned = BandClasses.planned(
            self.BAND,
            scheme="equal_interval",
            k=3,
            cmap=None,
            resolved_cmap="viridis",
            limits=limits,
        )
        assert planned == classify_band(
            self.BAND, "equal_interval", 3, "viridis", clip=limits
        ), planned

    def test_a_pair_open_at_both_ends_is_still_a_window(self):
        """A band of one value has no spread to cut, and a window gives it a span of its own.

        Test scenario:
            `InteractiveMap.field(limits=(None, None))` draws such a band, so reading the pair as no limits would
            refuse a call that draws.
        """
        constant = np.full((2, 3), 7.0)
        planned = BandClasses.planned(
            constant,
            scheme="equal_interval",
            k=2,
            cmap=None,
            resolved_cmap="viridis",
            limits=(None, None),
        )
        assert planned.edges == (7.0, 7.5, 8.0), planned.edges

    def test_no_limits_refuse_a_band_of_one_value(self):
        """Which is how the pair above differs from no pair."""
        constant = np.full((2, 3), 7.0)
        with pytest.raises(ValueError, match="no spread"):
            BandClasses.planned(
                constant,
                scheme="equal_interval",
                k=2,
                cmap=None,
                resolved_cmap="viridis",
            )

    def test_pooled_codes_are_classes_of_every_band(self):
        """A figure of several bands gives each the codes of them all."""
        planned = BandClasses.planned(
            np.array([1.0, 2.0]),
            scheme="categorical",
            k=None,
            cmap=None,
            categories=[1, 2, 7],
        )
        assert planned.scale.categories == (1, 2, 7), planned.scale


class TestClassesOf:
    """``classes_of`` recovers a band's classes from the colour scale a figure recorded."""

    def test_a_categorical_scale_gives_its_codes_in_ascending_order(self):
        """Categories recorded out of order still bin by ascending code, each keeping its own colour.

        Test scenario:
            ``[5, 1]`` with colours red/blue gives edges for ``[1, 5]`` and colours blue/red.
        """
        classes = classes_of(Scale.categorical([5, 1], ["#ff0000", "#0000ff"]), None)
        assert classes.edges == (0.5, 3.0, 5.5), f"edges {classes.edges}"
        assert classes.colors == ("#0000ff", "#ff0000"), f"colours {classes.colors}"

    def test_named_categories_have_no_cells_to_colour(self):
        """A categorical scale of names cannot classify a raster, so the band keeps its ramp.

        Test scenario:
            ``["forest", "water"]`` are no cell's value; the answer is ``None`` rather than a crash.
        """
        scale = Scale.categorical(["forest", "water"], ["#00ff00", "#0000ff"])
        assert classes_of(scale, None) is None, (
            "named categories should give no classes"
        )

    def test_a_classified_scale_gives_its_breaks_and_the_sampled_colours(self):
        """A recorded graduated scale's breaks are the edges, and its colours are sampled from ``cmap``.

        Test scenario:
            Breaks ``(0, 1, 3)`` with ``cmap="Set2"``: two classes, Set2's two samples.
        """
        scale = Scale(0.0, 3.0, scheme=[0.0, 1.0, 3.0], breaks=(0.0, 1.0, 3.0))
        classes = classes_of(scale, "Set2")
        assert classes.edges == (0.0, 1.0, 3.0), f"edges {classes.edges}"
        assert list(classes.colors) == sample_cmap("Set2", 2), (
            f"colours {classes.colors}"
        )

    @pytest.mark.parametrize(
        "scale", [None, Scale.from_limits(0.0, 1.0)], ids=["no-scale", "continuous"]
    )
    def test_no_scale_or_a_continuous_one_has_no_classes(self, scale):
        """Nothing classified was recorded, so the band is drawn along its ramp.

        Args:
            scale: The recorded scale.
        """
        assert classes_of(scale, "viridis") is None, f"{scale!r} should give no classes"


class TestClassIndex:
    """``class_index`` bins each cell the way matplotlib's ``BoundaryNorm`` bins the static tier's."""

    def test_cells_bin_into_their_classes_and_out_of_range_cells_take_the_ends(self):
        """An inner edge belongs to the class above it; cells past either end take the end classes.

        Test scenario:
            Edges ``[0, 1, 2]``: ``-5`` and ``0.5`` → 0, ``1.0`` → 1 (on the edge), ``9`` → 1, NaN → -1.
        """
        index = class_index(np.array([-5.0, 0.5, 1.0, 9.0, np.nan]), [0.0, 1.0, 2.0])
        assert index.tolist() == [0, 0, 1, 1, -1], f"classes {index.tolist()}"

    def test_a_masked_cell_is_in_no_class(self):
        """A masked cell gets ``-1``, like a NaN.

        Test scenario:
            The masked ``1.5`` would be class 1; masked it is no class.
        """
        values = np.ma.masked_array([0.5, 1.5], mask=[False, True])
        assert class_index(values, [0.0, 1.0, 2.0]).tolist() == [0, -1], (
            "the masked cell is no class"
        )


class TestCheckColorCount:
    """`check_color_count` — one colour for each class, or a refusal in the caller's words."""

    @pytest.mark.parametrize("colors", [["#111111", "#222222"], ("red", "blue")])
    def test_one_colour_per_class_passes(self, colors):
        """A list and a tuple are both counted.

        Args:
            colors: Two colours.
        """
        refusal = check_color_count(colors, 2, prefix="cannot classify values")
        assert refusal is None, "a full list is not refused"

    @pytest.mark.parametrize("count", [0, 1, 3, 6])
    def test_any_other_count_is_refused_with_both_numbers(self, count):
        """Too many colours are refused as too few are.

        Args:
            count: How many colours are given for two classes.
        """
        with pytest.raises(ValueError) as refusal:
            check_color_count(["#111111"] * count, 2, prefix="cannot classify values")
        assert str(refusal.value) == (
            f"cannot classify values: cmap has {count} colours for 2 classes; pass one colour per class, or a "
            "colormap name to sample"
        ), str(refusal.value)


class TestRecordedScheme:
    """`recorded_scheme` — the spelling a figure writes a scheme in."""

    @pytest.mark.parametrize("scheme", [None, "quantiles", "Categorical", "corine", ""])
    def test_a_name_and_none_are_written_as_given(self, scheme):
        """The caller's own spelling is what a figure records, case included.

        Args:
            scheme: The caller's scheme.
        """
        assert recorded_scheme(scheme) is scheme, repr(scheme)

    @pytest.mark.parametrize(
        "edges",
        [[10, 0, 20], (10, 0, 20), np.array([10, 0, 20]), iter([10, 0, 20])],
        ids=["list", "tuple", "array", "iterator"],
    )
    def test_edges_are_written_as_a_list_in_their_own_order(self, edges):
        """Sorting them is the classifier's job, not the record's.

        Args:
            edges: The class edges, in one container or another.
        """
        written = recorded_scheme(edges)
        assert (type(written), written) == (list, [10, 0, 20]), repr(written)

    def test_each_edge_keeps_its_own_type(self):
        """A whole number is written as one, and not as the float the classifier makes of it."""
        kinds = [type(edge) for edge in recorded_scheme((0, 2.5, np.int64(5)))]
        assert kinds == [int, float, np.int64], kinds

    def test_the_record_does_not_share_the_callers_list(self):
        """Editing the list after the call would otherwise edit the figure."""
        edges = [0, 10]
        written = recorded_scheme(edges)
        edges.append(99)
        assert written == [0, 10], written

    def test_what_is_no_scheme_is_refused(self):
        """A number names no scheme and holds no edges."""
        with pytest.raises(TypeError, match="not iterable"):
            recorded_scheme(5)


class TestHelpers:
    """The small predicates the classifier is built from."""

    @pytest.mark.parametrize(
        "value, expected",
        [
            (3, True),
            (4.0, True),
            (np.int64(2), True),
            (2.5, False),
            ("a", False),
            (True, False),
        ],
        ids=["int", "whole-float", "np-int", "fraction", "name", "bool"],
    )
    def test_is_code(self, value, expected):
        """Only whole numbers — never names, fractions or ``bool`` — are a raster cell's code.

        Args:
            value: A recorded category.
            expected: Whether it is a code.
        """
        assert _is_code(value) is expected, f"_is_code({value!r}) should be {expected}"

    @pytest.mark.parametrize(
        "scheme, expected",
        [
            ("categorical", True),
            ("CATEGORICAL", True),
            ("quantiles", False),
            ([0, 1], False),
            (None, False),
        ],
    )
    def test_asks_categorical(self, scheme, expected):
        """``"categorical"`` in any case asks for codes; nothing else does.

        Args:
            scheme: The caller's scheme.
            expected: Whether it asks for codes.
        """
        assert asks_categorical(scheme) is expected, f"asks_categorical({scheme!r})"

    @pytest.mark.parametrize(
        "scheme, expected",
        [
            ("categorical", True),
            ("Categorical", True),
            ("CATEGORICAL", True),
            (np.str_("categorical"), True),
            (" categorical", False),
            ("quantiles", False),
            ("corine", False),
            ("greedy", False),
            ("", False),
            (b"categorical", False),
            ([0, 1], False),
            (["categorical"], False),
            (np.array([0.0, 1.0]), False),
            (None, False),
        ],
        ids=repr,
    )
    def test_is_categorical(self, scheme, expected):
        """Only the word itself is categorical, and the answer is a plain bool.

        Args:
            scheme: The scheme a caller passed.
            expected: Whether it is the word `"categorical"`.
        """
        assert is_categorical(scheme) is expected, f"{scheme!r} should be {expected}"

    def test_a_land_cover_map_is_categorical_to_a_raster_only(self):
        """A column has no cells of a map's codes, so the two predicates part on a map's name."""
        answers = {name: is_categorical(name) for name in land_cover_names()}
        assert set(answers.values()) == {False}, answers

    def test_code_edges_put_each_code_in_its_own_class(self):
        """Every code lies strictly inside its own class.

        Test scenario:
            Codes with a gap and a negative: each code's class is the one between its two edges.
        """
        codes = [-3, 0, 7]
        edges = code_edges(codes)
        assert all(edges[i] < code < edges[i + 1] for i, code in enumerate(codes)), (
            f"edges {edges}"
        )

    def test_the_category_limit_is_exported(self):
        """The limit the refusal names is the one every tier enforces."""
        codes = np.arange(MAX_RASTER_CATEGORIES + 1)
        with pytest.raises(ValueError, match=f"at most {MAX_RASTER_CATEGORIES}"):
            raster_categories(codes)

    @pytest.mark.parametrize(
        "values, message",
        [
            (np.array([np.nan, np.nan]), "no valid cells"),
            (np.array([1.0, 2.5]), "integer class codes"),
            (np.array([2**52, 2**52 + 1], dtype=np.int64), r"2\*\*52"),
        ],
        ids=["all-nodata", "fractional", "too-large"],
    )
    def test_a_band_that_is_not_nominal_is_refused(self, values, message):
        """A band with no cell, or with a magnitude rather than a code, is refused by name.

        Args:
            values: The band.
            message: What the refusal says.
        """
        with pytest.raises(ValueError, match=message):
            raster_categories(values)
