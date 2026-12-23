"""``facet`` — a raster stack as small multiples on one shared colour scale (ST-8, #223).

Small multiples are read against each other, so every panel has to colour one value the same way: the scale
is resolved **once over the whole stack**, not per panel. These pin that, the panel layout (``col_wrap``),
the per-panel titles and the one colorbar spanning the panels. Expected limits and class edges are computed
from the arrays the test builds, never through the code under test.
"""

import logging

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.colors import BoundaryNorm, to_hex
from pyramids.dataset import Dataset, GeoReference

from digitalearth.static import Map, facet
from digitalearth.static.panels import figure
from digitalearth.static.view import projections

#: Four 4 x 4 frames whose values climb frame by frame, so a per-panel scale would differ on every panel.
FRAMES = [np.arange(16, dtype="float64").reshape(4, 4) + 10.0 * i for i in range(4)]

#: Two frames of class codes that share no code, so a per-panel categorical scale paints them the same way.
CODE_FRAMES = [
    np.array([[1, 2], [2, 1]], dtype="float64"),
    np.array([[3, 4], [4, 3]], dtype="float64"),
]

#: The lon/lat placement every frame shares.
GEO = GeoReference(geo=(0.0, 1.0, 0.0, 4.0, 0.0, -1.0), epsg=4326)

#: The same 4 x 4 footprint moved to lon 170-174, which is behind a globe centred on lon 0.
GEO_FAR_SIDE = GeoReference(geo=(170.0, 1.0, 0.0, 4.0, 0.0, -1.0), epsg=4326)


def _dataset(arr: np.ndarray, geo_ref: GeoReference = GEO) -> Dataset:
    """Wrap one array as a lon/lat dataset.

    Args:
        arr: A 2-D frame, or a 3-D ``(bands, rows, cols)`` stack.
        geo_ref: Where it sits. The shared lon/lat placement by default.

    Returns:
        A pyramids `Dataset`.
    """
    return Dataset.from_array(arr=arr, geo_ref=geo_ref, no_data_value=-9999.0)


@pytest.fixture
def stack():
    """Four single-band frames.

    Returns:
        A list of pyramids `Dataset`.
    """
    return [_dataset(arr) for arr in FRAMES]


@pytest.fixture
def code_stack():
    """Two single-band frames of class codes that share no code.

    Returns:
        A list of pyramids `Dataset`.
    """
    return [_dataset(arr) for arr in CODE_FRAMES]


def _code_colors(artist, codes) -> dict:
    """Return the colour one drawn panel paints each class code in.

    Args:
        artist: The panel's mappable.
        codes: The class codes to look up.

    Returns:
        A ``{code: "#rrggbb"}`` mapping, read through the artist's own norm and colormap.
    """
    return {int(code): to_hex(artist.cmap(artist.norm(float(code)))) for code in codes}


def _colorbars(fig) -> list:
    """Return the colorbar axes on a figure.

    Args:
        fig: The figure.

    Returns:
        The axes matplotlib created for a colorbar.
    """
    return [ax for ax in fig.axes if ax.get_label() == "<colorbar>"]


class TestOneSharedScale:
    """Every panel colours one value the same way."""

    def test_one_map_per_frame_on_one_figure(self, stack):
        """Four frames, four panels, one figure.

        Args:
            stack: The frames.
        """
        fig, maps = facet(stack, crs=4326)
        assert len(maps) == 4, len(maps)
        assert [type(m) for m in maps] == [Map] * 4, [type(m) for m in maps]
        assert [m.fig for m in maps] == [fig] * 4, [m.fig for m in maps]

    def test_every_panel_shares_the_stack_s_limits(self, stack):
        """Each panel's colour limits are the whole stack's minimum and maximum.

        Args:
            stack: The frames.
        """
        _, maps = facet(stack, crs=4326)
        expected = (
            float(min(a.min() for a in FRAMES)),
            float(max(a.max() for a in FRAMES)),
        )
        clims = [m.layers[-1][1].get_clim() for m in maps]
        assert clims == [expected] * 4, clims

    def test_explicit_limits_win(self, stack):
        """A caller's ``vmin``/``vmax`` are the shared scale.

        Args:
            stack: The frames.
        """
        _, maps = facet(stack, crs=4326, vmin=5.0, vmax=25.0)
        clims = {m.layers[-1][1].get_clim() for m in maps}
        assert clims == {(5.0, 25.0)}, clims

    def test_a_scheme_is_cut_once_over_the_stack(self, stack):
        """``scheme=``/``k=`` classify every panel with the same edges, cut over all the frames.

        Args:
            stack: The frames.
        """
        _, maps = facet(stack, crs=4326, scheme="equal_interval", k=4)
        lo, hi = min(a.min() for a in FRAMES), max(a.max() for a in FRAMES)
        expected = np.linspace(lo, hi, 5)
        for m in maps:
            norm = m.layers[-1][1].norm
            assert isinstance(norm, BoundaryNorm), type(norm)
            assert np.allclose(norm.boundaries, expected), norm.boundaries

    def test_filled_contours_share_the_levels_given(self, stack):
        """``kind="contourf"`` takes explicit levels, which every panel draws.

        Args:
            stack: The frames.
        """
        levels = [0.0, 10.0, 20.0, 30.0, 40.0, 50.0]
        _, maps = facet(stack, crs=4326, kind="contourf", levels=levels)
        for m in maps:
            assert list(m.layers[-1][1].levels) == levels, m.layers[-1][1].levels

    def test_filled_contours_without_levels_are_refused(self, stack):
        """Each panel would pick its own levels from its own frame, which is the bug facets exist to avoid.

        Args:
            stack: The frames.
        """
        with pytest.raises(ValueError, match="levels"):
            facet(stack, crs=4326, kind="contourf")

    def test_limits_passed_as_none_are_still_filled_from_the_stack(self, stack):
        """``vmin=None``/``vmax=None`` is the default spelt out, not a request for per-panel limits.

        Args:
            stack: The frames.

        Test scenario:
            A caller forwarding its own optional arguments passes ``vmin=None`` rather than omitting it,
            and ``dict.setdefault`` leaves a key that is present and ``None`` exactly as it found it. Were
            the explicit ``None`` not filled in as well, each panel would scale itself off its own frame —
            the one thing a facet exists to prevent — so the limits must come out the same as when the
            keywords are left off altogether.
        """
        _, maps = facet(stack, crs=4326, vmin=None, vmax=None)
        expected = (
            float(min(a.min() for a in FRAMES)),
            float(max(a.max() for a in FRAMES)),
        )
        clims = {m.layers[-1][1].get_clim() for m in maps}
        assert clims == {expected}, (
            f"an explicit vmin=None/vmax=None must pool the stack to {expected}, got {clims}"
        )

    def test_a_kind_that_is_not_a_render_is_refused(self, stack):
        """``kind=`` names one of the four renders; anything else is refused by name.

        Args:
            stack: The frames.

        Test scenario:
            The refusal arrives before any axes are made, and it lists what is on offer — a misspelt
            render must not fall through to ``getattr(panel, ...)`` and fail as a missing attribute.
        """
        with pytest.raises(ValueError, match="is not a render"):
            facet(stack, crs=4326, kind="heatmap")

    def test_each_panel_describes_its_layer(self, stack):
        """A panel is an ordinary ``Map``: its frame is a described raster layer.

        Args:
            stack: The frames.
        """
        _, maps = facet(stack, crs=4326)
        kinds = [[m.figure_spec.layers.get(i).kind for i in m.layer_ids] for m in maps]
        assert kinds == [["raster"]] * 4, kinds


class TestTheLayout:
    """One row by default; ``col_wrap`` folds it."""

    def test_one_row_by_default(self, stack):
        """Four frames side by side.

        Args:
            stack: The frames.
        """
        _, maps = facet(stack, crs=4326)
        geometry = {m.ax.get_subplotspec().get_geometry()[:2] for m in maps}
        assert geometry == {(1, 4)}, geometry

    def test_col_wrap_folds_the_row(self, stack):
        """``col_wrap=3`` puts four frames on two rows of three, the last slots hidden.

        Args:
            stack: The frames.
        """
        fig, maps = facet(stack, crs=4326, col_wrap=3)
        geometry = {m.ax.get_subplotspec().get_geometry()[:2] for m in maps}
        assert geometry == {(2, 3)}, geometry
        panels = [ax for ax in fig.axes if ax.get_label() != "<colorbar>"]
        hidden = [ax for ax in panels if not ax.get_visible()]
        assert (len(panels), len(hidden)) == (6, 2), (len(panels), len(hidden))

    def test_a_col_wrap_below_one_is_refused(self, stack):
        """Zero columns is no layout.

        Args:
            stack: The frames.
        """
        with pytest.raises(ValueError, match="col_wrap"):
            facet(stack, crs=4326, col_wrap=0)

    def test_an_empty_stack_is_refused(self):
        """No frames, no panels."""
        with pytest.raises(ValueError, match="no frames"):
            facet([], crs=4326)


class TestTitlesAndKey:
    """Each panel says which frame it is; one bar keys them all."""

    def test_panels_are_titled_by_index(self, stack):
        """With no labels, a panel is titled ``"<col> = <index>"``.

        Args:
            stack: The frames.
        """
        _, maps = facet(stack, crs=4326, col="time")
        titles = [m.ax.get_title() for m in maps]
        assert titles == ["time = 0", "time = 1", "time = 2", "time = 3"], titles

    def test_panels_are_titled_by_label(self, stack):
        """``labels=`` names each frame.

        Args:
            stack: The frames.
        """
        _, maps = facet(
            stack, crs=4326, col="month", labels=["Jan", "Feb", "Mar", "Apr"]
        )
        titles = [m.ax.get_title() for m in maps]
        assert titles == ["month = Jan", "month = Feb", "month = Mar", "month = Apr"], (
            titles
        )

    def test_labels_that_do_not_number_the_frames_are_refused(self, stack):
        """Three labels for four frames would title a panel with the wrong frame's name.

        Args:
            stack: The frames.
        """
        with pytest.raises(ValueError, match="labels"):
            facet(stack, crs=4326, labels=["Jan", "Feb", "Mar"])

    def test_one_colorbar_spans_the_panels(self, stack):
        """Exactly one bar, labelled as asked.

        Args:
            stack: The frames.
        """
        fig, _ = facet(stack, crs=4326, cbar_label="mm")
        bars = _colorbars(fig)
        assert len(bars) == 1, len(bars)
        assert bars[0].get_ylabel() == "mm", bars[0].get_ylabel()

    def test_the_bar_can_be_left_off(self, stack):
        """``colorbar=False`` draws none.

        Args:
            stack: The frames.
        """
        fig, _ = facet(stack, crs=4326, colorbar=False)
        assert _colorbars(fig) == [], _colorbars(fig)


class TestABandStack:
    """A multi-band dataset facets over its bands."""

    def test_one_panel_per_band_on_one_scale(self):
        """Three bands, three panels titled by band number, one shared scale."""
        cube = np.stack(FRAMES[:3])
        _, maps = facet(_dataset(cube), crs=4326)
        titles = [m.ax.get_title() for m in maps]
        clims = {m.layers[-1][1].get_clim() for m in maps}
        assert titles == ["band = 1", "band = 2", "band = 3"], titles
        assert clims == {(float(cube.min()), float(cube.max()))}, clims


class TestAFrameTheDisplayCrsCannotPlace:
    """A frame off the limb draws nothing, so it bounds nothing either."""

    def test_an_off_limb_frame_is_left_out_of_the_shared_scale(self):
        """On a globe centred on lon 0, a frame at lon 170 is behind it and contributes no limits.

        Test scenario:
            The shared scale is pooled over the frames that actually land. A frame the projection cannot
            place draws no panel at all, and letting its values into the pool would stretch every visible
            panel's colours over a range nothing on the figure shows. The far frame's values sit 100 above
            the near frame's, so a pooled scale would be unmistakable: the near panel's limits must stay
            the near frame's own.
        """
        near = _dataset(FRAMES[0])
        far = _dataset(FRAMES[0] + 100.0, GEO_FAR_SIDE)
        _, maps = facet(
            [near, far], crs=projections.orthographic(lon=0, lat=0), globe=True
        )
        expected = (float(FRAMES[0].min()), float(FRAMES[0].max()))
        assert maps[0].layers[-1][1].get_clim() == expected, (
            f"the near panel must scale to the frames that land, {expected}, got "
            f"{maps[0].layers[-1][1].get_clim()}"
        )
        assert not maps[1].layers, (
            f"the far-side panel draws nothing, got {maps[1].layers}"
        )


class TestAPooledCategoricalScale:
    """``scheme="categorical"`` is pooled over the stack, so one code is one colour on every panel."""

    def test_the_class_codes_are_pooled_over_every_frame(self, code_stack):
        """Every panel is cut by the union of the stack's codes, not by its own frame's.

        Args:
            code_stack: Two frames of disjoint class codes.

        Test scenario:
            A categorical scheme used to be forwarded to each panel untouched, so each panel derived its
            class codes from its own frame: the frames ``{1, 2}`` and ``{3, 4}`` gave panel 0 the boundaries
            ``[0.5, 1.5, 2.5]`` and panel 1 ``[2.5, 3.5, 4.5]``. The codes are pooled instead, so both
            panels carry the one set of edges the whole stack cuts.
        """
        codes = np.unique(np.concatenate([arr.ravel() for arr in CODE_FRAMES]))
        expected = [*(code - 0.5 for code in codes), codes[-1] + 0.5]
        _, maps = facet(code_stack, crs=4326, scheme="categorical")
        for panel in maps:
            norm = panel.layers[-1][1].norm
            assert isinstance(norm, BoundaryNorm), type(norm)
            assert np.allclose(norm.boundaries, expected), norm.boundaries

    def test_one_code_is_one_colour_on_every_panel(self, code_stack):
        """A code painted on two panels is painted the same colour, and two codes are told apart.

        Args:
            code_stack: Two frames of disjoint class codes.

        Test scenario:
            This is the failure a facet exists to prevent, and the one the per-panel categorical scale
            produced: with disjoint codes, class 1 (panel 0's first code) and class 3 (panel 1's first
            code) both came out as the palette's first colour, so two different classes read as one. The
            pooled scale has to give the whole stack's codes distinct colours and agree on them panel by
            panel.
        """
        codes = [
            int(code)
            for code in np.unique(np.concatenate([a.ravel() for a in CODE_FRAMES]))
        ]
        _, maps = facet(code_stack, crs=4326, scheme="categorical")
        painted = [_code_colors(panel.layers[-1][1], codes) for panel in maps]
        assert painted[0] == painted[1], painted
        assert len(set(painted[0].values())) == len(codes), painted[0]

    def test_the_spanning_bar_describes_every_panel(self, code_stack):
        """The one bar is keyed by the pooled edges, so it labels panel 1 as truly as panel 0.

        Args:
            code_stack: Two frames of disjoint class codes.

        Test scenario:
            ``facet`` keys the spanning bar off the *first* panel's artist, which is only a fair
            representative once every panel shares one norm. With a per-panel categorical scale the bar ran
            0.5-2.5 — panel 0's range — and mislabelled panel 1 entirely.
        """
        codes = np.unique(np.concatenate([arr.ravel() for arr in CODE_FRAMES]))
        expected = [*(code - 0.5 for code in codes), codes[-1] + 0.5]
        fig, _ = facet(code_stack, crs=4326, scheme="categorical")
        bars = _colorbars(fig)
        assert len(bars) == 1, len(bars)
        assert np.allclose(bars[0].get_ylim(), (expected[0], expected[-1])), bars[
            0
        ].get_ylim()

    def test_a_palette_given_outright_colours_the_pooled_codes(self, code_stack):
        """``cmap=`` as a list of colours is spread over the pooled codes, one colour per code.

        Args:
            code_stack: Two frames of disjoint class codes.

        Test scenario:
            The pooled palette has to be built from the caller's ``cmap`` rather than the categorical
            default, and it has to be as long as the *pooled* code list — a palette sized to one frame's
            codes would recycle colours across the stack.
        """
        palette = ["#111111", "#222222", "#333333", "#444444"]
        codes = [
            int(code)
            for code in np.unique(np.concatenate([a.ravel() for a in CODE_FRAMES]))
        ]
        _, maps = facet(code_stack, crs=4326, scheme="categorical", cmap=palette)
        painted = _code_colors(maps[1].layers[-1][1], codes)
        assert painted == dict(zip(codes, palette)), painted

    def test_each_panel_records_a_categorical_scale_keyed_by_code(self, code_stack):
        """A categorical facet records a categorical scale over the pooled codes, keyed as codes (#377).

        Test scenario:
            The panels used to be handed explicit class edges — a graduated scheme — so each layer recorded
            a graduated scale whose legend read numeric ranges (`0.5 – 1.5`) and `is_categorical` was False.
            With the codes passed as categories, each panel records `Scale.categorical(pooled_codes, …)`, so
            its legend reads the codes (`1`, `2`, …) and the identity travels in the description.
        """
        codes = [
            int(code)
            for code in np.unique(np.concatenate([a.ravel() for a in CODE_FRAMES]))
        ]
        _, maps = facet(code_stack, crs=4326, scheme="categorical")
        for panel in maps:
            scale = dict(list(panel.figure_spec.layers)[-1].symbology.encodings)[
                "color"
            ].scale
            assert scale.is_categorical, "panel layer recorded a non-categorical scale"
            assert list(scale.categories) == codes, list(scale.categories)
            panel.legend()
            labels = [text.get_text() for text in panel.ax.get_legend().get_texts()]
            assert labels == [str(code) for code in codes], labels


class TestTheMeasurePass:
    """The scale is measured by reading each frame once, not once per panel."""

    @staticmethod
    def _count_warps(monkeypatch) -> list:
        """Record every dataset handed to a panel's warp.

        Args:
            monkeypatch: pytest's monkeypatch fixture.

        Returns:
            The list the recorder appends to, one entry per ``_reproject`` call.
        """
        warped: list = []
        original = Map._reproject

        def counting(self, dataset):
            warped.append(dataset)
            return original(self, dataset)

        monkeypatch.setattr(Map, "_reproject", counting)
        return warped

    def test_a_multi_band_cube_is_warped_once_to_measure_it(self, monkeypatch):
        """One warp measures the whole cube, however many bands it has.

        Args:
            monkeypatch: pytest's monkeypatch fixture.

        Test scenario:
            A multi-band dataset is one panel per band, and the stack is the *same* dataset handed over
            once per band. Warping it per band made the measure pass ``n`` warps of ``n`` bands — quadratic
            — so a 32-band cube took 1.3 s to measure what one warp answers. The cube is read once here, so
            the only warps left are the one measurement plus the one each panel makes to draw.
        """
        cube = np.stack(FRAMES)
        warped = self._count_warps(monkeypatch)
        facet(_dataset(cube), crs=4326)
        expected = 1 + len(
            FRAMES
        )  # one warp to measure the cube, then one per panel to draw it
        assert len(warped) == expected, len(warped)

    def test_separate_frames_are_each_measured(self, monkeypatch):
        """Distinct frames are not collapsed: each is still read for the shared scale.

        Args:
            monkeypatch: pytest's monkeypatch fixture.

        Test scenario:
            The measure pass reads one warp per *frame*, which for a sequence of separate datasets is one
            each — the saving is only in not re-reading a frame already read. Were the frames deduplicated
            by anything coarser than identity, a stack of equal-valued frames would be measured off one of
            them and the shared scale would stop covering the others.
        """
        frames = [_dataset(arr) for arr in FRAMES]
        warped = self._count_warps(monkeypatch)
        facet(frames, crs=4326)
        expected = 2 * len(frames)  # one warp each to measure, then one each to draw
        assert len(warped) == expected, len(warped)

    def test_the_stack_is_reduced_once_for_the_scale_and_the_bar(self, monkeypatch):
        """The measurement the shared scale is built from is the one the colorbar decision reads.

        Args:
            monkeypatch: pytest's monkeypatch fixture.

        Test scenario:
            - ``_shared_style`` reduced the warped frames with ``measure_clim`` and ``facet`` then called
              it a second time to decide whether a bar could be keyed — a full nanmin/nanmax pass over
              every frame thrown away, in the function whose point is to read each frame once.
            - One reduction now answers both, so a stack of four frames is reduced once, and the limits it
              produced are still the stack's own (computed here from the frames, not read back through
              ``facet``).
        """
        reductions: list = []
        original = figure.measure_clim

        def counting(values):
            measured = original(values)
            reductions.append(measured)
            return measured

        monkeypatch.setattr(figure, "measure_clim", counting)
        _, maps = facet([_dataset(arr) for arr in FRAMES], crs=4326)
        expected = (
            float(min(a.min() for a in FRAMES)),
            float(max(a.max() for a in FRAMES)),
        )
        assert len(reductions) == 1, reductions
        assert reductions[0] == expected, reductions[0]
        clims = {m.layers[-1][1].get_clim() for m in maps}
        assert clims == {expected}, clims


class TestWhatTheArgumentsTake:
    """A caller shape ``facet`` cannot draw is refused by name, before any axes are made."""

    def test_a_path_is_refused_rather_than_iterated(self):
        """A string is a sequence of characters, so iterating it is never what the caller meant.

        Test scenario:
            ``facet`` does not open a raster — every frame is already a ``Dataset`` by the time the scale is
            measured. Handed a path, the old code iterated the string character by character and failed
            four frames later with ``AttributeError: 'str' object has no attribute 'read_array'``, which
            names neither the argument nor what it takes.
        """
        with pytest.raises(ValueError, match=r"facet\(stack=\)"):
            facet("examples/data/acc4000.tif", crs=4326)

    def test_a_mapping_is_refused_rather_than_iterated(self, stack):
        """A dict iterates as its keys, which are labels and not frames.

        Args:
            stack: The frames.
        """
        keyed = {"Jan": stack[0], "Feb": stack[1]}
        with pytest.raises(ValueError, match=r"facet\(stack=\)"):
            facet(keyed, crs=4326)

    def test_a_stack_that_is_not_iterable_is_refused(self):
        """A single number is neither a dataset nor a sequence of them."""
        with pytest.raises(ValueError, match=r"facet\(stack=\)"):
            facet(7, crs=4326)

    def test_a_frame_that_is_not_a_dataset_is_refused_by_position(self, stack):
        """The refusal says which frame is wrong, since a long stack hides it otherwise.

        Args:
            stack: The frames.
        """
        mixed = [stack[0], np.zeros((4, 4))]
        with pytest.raises(ValueError, match="frame 1"):
            facet(mixed, crs=4326)

    def test_k_without_a_scheme_is_refused(self, stack):
        """``k`` counts the classes a scheme cuts, so on its own it does nothing.

        Args:
            stack: The frames.

        Test scenario:
            It used to be forwarded to every panel, where ``Map.field`` documents it as ignored — so a
            caller asking for four classes and no scheme got an unclassified ramp and no word about it.
        """
        with pytest.raises(ValueError, match=r"facet\(k=4\)"):
            facet(stack, crs=4326, k=4)

    def test_k_as_none_is_the_default_class_count_not_a_crash(self, stack):
        """``k=None`` is the default spelt out, as ``vmin=None``/``vmax=None`` already are.

        Args:
            stack: The frames.

        Test scenario:
            - The round-1 guard tested ``k is not None``, so ``k=None`` — what a caller forwarding its own
              optional arguments passes for "use the default" — was the one spelling that slipped past it
              and reached ``int(None)``: ``TypeError: int() argument must be a string, a bytes-like object
              or a real number, not 'NoneType'``, the raw engine-shaped error the guard existed to remove.
            - ``None`` now means unset everywhere in the call, so an explicit ``k=None`` cuts the
              documented five classes: six equal-interval edges over the pooled stack, computed here from
              the frames rather than read back through ``facet``.
        """
        _, maps = facet(stack, crs=4326, scheme="equal_interval", k=None)
        lo, hi = min(a.min() for a in FRAMES), max(a.max() for a in FRAMES)
        expected = np.linspace(lo, hi, 6)
        for m in maps:
            norm = m.layers[-1][1].norm
            assert isinstance(norm, BoundaryNorm), type(norm)
            assert np.allclose(norm.boundaries, expected), norm.boundaries

    def test_k_with_an_explicit_edge_list_is_refused(self, stack):
        """Edges given outright are the classes, so a count of them classifies nothing.

        Args:
            stack: The frames.

        Test scenario:
            - ``scheme=[0.0, 10.0, 20.0, 50.0], k=4`` was accepted and ``k`` travelled to every panel's
              render, which ignores it — the silent no-op the ``**style`` docstring promises is refused.
            - It is now refused by name, like ``k`` without any scheme at all.
        """
        with pytest.raises(ValueError, match=r"facet\(k=4\)"):
            facet(stack, crs=4326, scheme=[0.0, 10.0, 20.0, 50.0], k=4)

    def test_an_edge_list_without_k_still_classifies(self, stack):
        """The edge list itself is untouched by the refusal above — it is still the classification.

        Args:
            stack: The frames.
        """
        edges = [0.0, 10.0, 20.0, 50.0]
        _, maps = facet(stack, crs=4326, scheme=edges)
        for m in maps:
            assert list(m.layers[-1][1].norm.boundaries) == edges, m.layers[-1][
                1
            ].norm.boundaries

    def test_k_under_a_categorical_scheme_is_refused(self, code_stack):
        """A class code is its own class, so there is no count of classes to ask for.

        Args:
            code_stack: Two frames of class codes.

        Test scenario:
            - ``scheme="categorical", k=4`` was accepted and ``k`` popped silently inside
              ``_shared_style``, so a caller asking for four classes got one class per code and no word
              about it.
            - It is now refused by name.
        """
        with pytest.raises(ValueError, match=r"facet\(k=4\)"):
            facet(code_stack, crs=4326, scheme="categorical", k=4)

    @pytest.mark.parametrize(
        "k", [2.7, "4", True, 0, -1], ids=["float", "str", "bool", "zero", "negative"]
    )
    def test_a_k_that_is_not_a_whole_number_of_classes_is_refused(self, stack, k):
        """``k`` counts classes, and a count is a whole number of at least one.

        Args:
            stack: The frames.
            k: A value that is not a number of classes.

        Test scenario:
            - ``k=2.7`` was truncated to two classes and ``k="4"`` coerced to four, both silently, against
              the ``**style`` docstring's promise that ``k`` counts the classes a scheme cuts.
            - Each is now refused by name, in the words ``hexbin``'s lattice counts are refused in.
        """
        with pytest.raises(ValueError, match=r"facet\(\) needs k="):
            facet(stack, crs=4326, scheme="equal_interval", k=k)

    def test_labels_as_a_generator_are_counted_not_crashed_on(self, stack):
        """A generator of the wrong length gets the named refusal, not ``len()``'s TypeError.

        Args:
            stack: The frames.
        """
        labels = (name for name in ["Jan", "Feb", "Mar"])
        with pytest.raises(ValueError, match="labels"):
            facet(stack, crs=4326, labels=labels)

    def test_labels_as_a_generator_of_the_right_length_title_the_panels(self, stack):
        """A generator that does number the panels is spent once and titles them.

        Args:
            stack: The frames.
        """
        labels = (name for name in ["Jan", "Feb", "Mar", "Apr"])
        _, maps = facet(stack, crs=4326, col="month", labels=labels)
        titles = [m.ax.get_title() for m in maps]
        assert titles == ["month = Jan", "month = Feb", "month = Mar", "month = Apr"], (
            titles
        )


class TestAStackWithNothingToMeasure:
    """No frame holds a finite value, so there is no scale for a bar to describe."""

    def test_an_all_nodata_stack_gets_no_colorbar(self, caplog):
        """The panels are drawn, the bar is left off, and the reason is logged.

        Args:
            caplog: Captures the warning the missing bar logs.

        Test scenario:
            ``frozen_scale(measure_clim(...))`` falls back to ``(0.0, 1.0)`` for a pool with nothing in it,
            and the spanning bar was drawn over that placeholder — a bar labelled 0-1 ("mm", here) on a
            figure where no cell holds a value at all, which is the one reading a facet must never invite.
            The panels themselves are legitimate (an empty frame is a real datum: nothing was observed),
            and ``facet`` has no ``strict`` to refuse under, so only the bar goes — with a warning, which
            is visible without any logging setup.
        """
        empty = np.full((4, 4), -9999.0)
        nodata = [_dataset(empty), _dataset(empty)]
        with caplog.at_level(logging.WARNING):
            fig, maps = facet(nodata, crs=4326, cbar_label="mm")
        assert _colorbars(fig) == [], _colorbars(fig)
        assert [len(m.layers) for m in maps] == [1, 1], [len(m.layers) for m in maps]
        assert "no frame holds a finite value" in caplog.text, (
            f"the missing bar must say why, got {caplog.text!r}"
        )

    def test_one_measurable_frame_is_enough_for_the_bar(self, caplog):
        """A stack with one readable frame still gets its bar, keyed to that frame.

        Args:
            caplog: Captures any warning, which there must not be.

        Test scenario:
            The bar goes only when *nothing* was measured. A stack that is mostly nodata still has a scale,
            and dropping its bar would hide the one thing the figure does say.
        """
        frames = [_dataset(np.full((4, 4), -9999.0)), _dataset(FRAMES[0])]
        with caplog.at_level(logging.WARNING):
            fig, _ = facet(frames, crs=4326, cbar_label="mm")
        expected = (float(FRAMES[0].min()), float(FRAMES[0].max()))
        bars = _colorbars(fig)
        assert len(bars) == 1, len(bars)
        assert bars[0].get_ylim() == expected, bars[0].get_ylim()
        assert "no frame holds a finite value" not in caplog.text, caplog.text


class TestAStackASchemeCannotCut:
    """A named ``scheme`` classifies the pooled values, and says so when it cannot."""

    def test_a_stack_with_no_spread_is_refused_by_the_classifier(self, stack):
        """A constant stack has no class edges to cut, which `facet` now documents.

        Args:
            stack: Unused; the frames here are built constant.

        Test scenario:
            The refusal comes from the shared classifier rather than from `facet`'s own argument checks, so
            it was missing from the documented ``Raises`` — a caller reading the docstring saw the five
            caller-shape errors and nothing about the data. The message itself is the classifier's and is
            already good; this pins that it is what a facet of a constant stack gets.
        """
        frames = [_dataset(np.full((4, 4), 7.0)), _dataset(np.full((4, 4), 7.0))]
        with pytest.raises(ValueError, match="no spread"):
            facet(frames, crs=4326, scheme="quantiles", k=4)

    def test_an_all_nodata_stack_is_refused_by_the_classifier(self):
        """With nothing finite to bin, a named scheme refuses rather than classifying the fallback."""
        frames = [_dataset(np.full((4, 4), -9999.0))]
        with pytest.raises(ValueError, match="no finite entries"):
            facet(frames, crs=4326, scheme="quantiles", k=3)

    def test_an_all_nodata_stack_is_refused_under_categorical_too(self):
        """Pooled codes have the same nothing to classify, and the categorical classifier names it."""
        frames = [_dataset(np.full((4, 4), -9999.0))]
        with pytest.raises(ValueError, match="every cell is nodata"):
            facet(frames, crs=4326, scheme="categorical")


class TestThePanelPlan:
    """``_PanelPlan`` answers every panel argument on its own, before any axes exist."""

    def test_it_wraps_the_panels_onto_the_rows_the_count_needs(self, stack):
        """The grid shape is the caller's ``col_wrap`` and the rows that many panels need.

        Args:
            stack: Four frames.

        Test scenario:
            Four panels, three per row: three columns and two rows, the second holding one panel and two
            hidden slots. The numbers are written out here rather than read back through the plan.
        """
        plan = figure._PanelPlan.resolve(stack, 1, col=None, col_wrap=3, labels=None)
        assert plan.count == 4, plan.count
        assert (plan.nrows, plan.ncols) == (2, 3), (plan.nrows, plan.ncols)

    def test_every_panel_on_one_row_without_a_wrap(self, stack):
        """``col_wrap=None`` is one row of however many panels there are.

        Args:
            stack: Four frames.
        """
        plan = figure._PanelPlan.resolve(stack, 1, col=None, col_wrap=None, labels=None)
        assert (plan.nrows, plan.ncols) == (1, 4), (plan.nrows, plan.ncols)

    def test_a_multi_band_dataset_is_titled_by_its_band_numbers(self):
        """A cube's panels are its bands, numbered from 1, and named ``band`` when no ``col`` says otherwise.

        Test scenario:
            The four frames stacked into one dataset: four panels reading bands 1-4 of the *same* dataset,
            titled ``band = 1`` … ``band = 4``.
        """
        plan = figure._PanelPlan.resolve(
            _dataset(np.stack(FRAMES)), 1, col=None, col_wrap=None, labels=None
        )
        assert plan.bands == [1, 2, 3, 4], plan.bands
        assert plan.titles() == ["band = 1", "band = 2", "band = 3", "band = 4"], (
            plan.titles()
        )

    def test_the_callers_labels_and_column_name_the_titles(self, stack):
        """``col`` names what the panels are and ``labels`` says which one each is.

        Args:
            stack: Four frames.
        """
        plan = figure._PanelPlan.resolve(
            stack,
            1,
            col="month",
            col_wrap=None,
            labels=iter(["Jan", "Feb", "Mar", "Apr"]),
        )
        assert plan.name == "month", plan.name
        expected = ["month = Jan", "month = Feb", "month = Mar", "month = Apr"]
        assert plan.titles() == expected, plan.titles()

    def test_each_panel_is_paired_with_its_frame_band_and_title(self, stack):
        """``panels`` is what the draw loop reads: one tuple per panel, in panel order.

        Args:
            stack: Four frames.

        Test scenario:
            The panels are stand-ins here — ``panels`` only pairs them up, so the test does not need a
            figure to check the pairing.
        """
        plan = figure._PanelPlan.resolve(
            stack, 2, col="t", col_wrap=None, labels=["a", "b", "c", "d"]
        )
        paired = list(plan.panels(["p0", "p1", "p2", "p3"]))
        assert [entry[0] for entry in paired] == ["p0", "p1", "p2", "p3"], paired
        assert [entry[1] for entry in paired] == stack, paired
        assert [entry[2] for entry in paired] == [2, 2, 2, 2], paired
        assert [entry[3] for entry in paired] == ["t = a", "t = b", "t = c", "t = d"], (
            paired
        )

    def test_a_label_count_that_does_not_number_the_panels_opens_no_figure(self, stack):
        """The panel refusals all come before ``facet`` makes a figure, so a refused call leaks none.

        Args:
            stack: Four frames.

        Test scenario:
            One label for four panels. The count of open matplotlib figures is read before and after the
            refusal; the refusal must not have left one behind.
        """
        before = len(plt.get_fignums())
        one_label = ["Jan"]
        with pytest.raises(ValueError, match="labels"):
            facet(stack, crs=4326, labels=one_label)
        assert len(plt.get_fignums()) == before, plt.get_fignums()


class TestLandCoverFacet:
    """`scheme=` may name a land-cover map, whose colours every panel then takes."""

    def test_every_panel_takes_the_maps_own_colours(self):
        """The codes are pooled, so each panel's key is the same."""
        import numpy as np
        from pyramids.dataset import Dataset, GeoReference

        place = GeoReference(geo=(5.0, 0.1, 0.0, 52.0, 0.0, -0.1), epsg=4326)
        frames = [
            Dataset.from_array(
                arr=np.array([[low, 80.0], [low, 80.0]]),
                geo_ref=place,
                no_data_value=None,
            )
            for low in (10.0, 50.0)
        ]
        _, maps = facet(frames, crs=4326, scheme="worldcover")
        for panel in maps:
            (layer,) = panel.figure_spec.layers
            scale = layer.symbology.encodings["color"].scale
            assert scale.categories == (10, 50, 80)
            assert scale.color_for(50) == "#fa0000"

    def test_the_frames_may_hold_more_codes_than_a_nameless_key(self):
        """The readers of a land-cover map know its key, however long it is."""
        import numpy as np
        from pyramids.dataset import Dataset, GeoReference

        from digitalearth.base.landcover import land_cover

        codes = np.array(list(land_cover("corine").classes), dtype=float)
        place = GeoReference(geo=(5.0, 0.1, 0.0, 52.0, 0.0, -0.1), epsg=4326)
        frames = [
            Dataset.from_array(arr=half, geo_ref=place, no_data_value=None)
            for half in codes.reshape(2, 2, 11)
        ]
        _, maps = facet(frames, crs=4326, scheme="corine")
        for panel in maps:
            (layer,) = panel.figure_spec.layers
            scale = layer.symbology.encodings["color"].scale
            assert scale.categories == tuple(codes)
        with pytest.raises(ValueError, match="44"):
            facet(frames, crs=4326, scheme="categorical")
