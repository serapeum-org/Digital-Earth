"""What the interactive tier declares, and one defect its style records caused (DE-23c + U-1, #300).

The tier's refusals lived wherever they were raised, and `api.py` held one table about it. These cover the
declaration that replaces that, and the bug the old per-type restyle caused: a dashboard widget gave every
raster the style of whichever one was added last.

The declaration checks come in the three shapes every tier now answers to, because a row that claims
something nothing implements is worse than no row (`planning/refactor/backends/api-unification.md` §2,
"`hasattr` capability lies"): every declared kind is drawn or kept, every declared channel folds to a
HoloViews option, and the schemes are the shared classifier's (contract C4).
"""

import re
import subprocess
import sys

import numpy as np
import pytest

from digitalearth.base.capabilities import Capabilities
from digitalearth.base.sources import get_source

hv = pytest.importorskip("holoviews")

from bokeh import models  # noqa: E402

from digitalearth.interactive import InteractiveMap  # noqa: E402
from digitalearth.interactive.capabilities import CAPABILITIES  # noqa: E402


def _dem():
    """Return a small ramped raster.

    Returns:
        A `Source` over the ramp.
    """
    return get_source(np.add.outer(np.arange(4.0), np.arange(5.0)))


class TestTheDeclaration:
    """`capabilities.py` says what the tier can draw (#294)."""

    def test_the_declaration_is_this_backend(self):
        """The row is named as `quickmap(backend=...)` spells it."""
        assert CAPABILITIES.backend == "interactive", CAPABILITIES.backend

    def test_the_channels_are_the_ones_the_fold_measured(self):
        """#298 measured them against HoloViews, so the declaration repeats no guess."""
        from digitalearth.interactive.render.style_fold import CHANNEL_OPTIONS

        folded = {entry.channel for entry in CHANNEL_OPTIONS}
        assert CAPABILITIES.channels == folded, (
            f"declared {sorted(CAPABILITIES.channels)}, folds {sorted(folded)}"
        )

    def test_the_channel_holoviews_cannot_express_says_so(self):
        """`height` has no HoloViews option at all, and the declaration gives that as the reason."""
        assert "z-height" in CAPABILITIES.reason("height"), CAPABILITIES.absent

    @pytest.mark.parametrize(
        "feature, option, drawn",
        [
            ("scale_bar", {"scalebar": True}, "ScaleBar"),
            ("fullscreen", {"tools": ["fullscreen"]}, "FullscreenTool"),
        ],
    )
    def test_a_reason_names_the_layer_option_that_does_draw_it(
        self, feature, option, drawn
    ):
        """Neither has a method here, but Bokeh has both, and the reason says how to reach it."""
        m = InteractiveMap().field(_dem(), **option)
        assert hv.render(m.render()).select({"type": getattr(models, drawn)})
        name, value = next(iter(option.items()))
        spelled = f"{name}={value}".replace("'", '"')
        assert spelled in CAPABILITIES.reason(feature), CAPABILITIES.reason(feature)

    def test_a_text_layer_is_drawn_even_though_the_text_channel_does_not_fold(self):
        """One name cannot be both claimed and disclaimed: the kind is declared, the channel is not.

        Test scenario:
            `Capabilities` refuses a name that is listed as supported and absent at once, which is what
            caught this: the tier draws `text` layers and cannot style a `text` channel, and those are two
            different questions.
        """
        from digitalearth.interactive.render.style_fold import UNEXPRESSIBLE

        assert "text" in CAPABILITIES.kinds, sorted(CAPABILITIES.kinds)
        assert "text" in UNEXPRESSIBLE, sorted(UNEXPRESSIBLE)
        assert CAPABILITIES.reason("text") is None, CAPABILITIES.absent

    def test_the_declaration_loads_without_holoviews(self):
        """A dispatcher reads it before it decides which backend to build.

        Test scenario:
            Run in a subprocess, since this session has HoloViews loaded already.
        """
        code = (
            "import sys; from digitalearth.interactive.capabilities import CAPABILITIES;"
            "print('holoviews' in sys.modules, CAPABILITIES.backend)"
        )
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=True
        )
        assert result.stdout.strip() == "False interactive", (
            result.stdout or result.stderr
        )

    def test_the_dispatcher_reads_the_declaration(self):
        """`api.BACKEND_CAPABILITIES["interactive"]` is derived, and says what it always said."""
        from digitalearth.api import BACKEND_CAPABILITIES

        assert sorted(BACKEND_CAPABILITIES["interactive"]) == [
            "basemap",
            "coastlines",
            "colorbar",
            "crs",
            "kind",
        ], BACKEND_CAPABILITIES["interactive"]

    def test_a_refusal_carries_the_declared_reason(self):
        """A caller is told what the tier does instead of what they asked for.

        Test scenario:
            Matched on the whole of the `domain` reason, read from the declaration. It used to match
            "pans and zooms", which the `navigation` reason says too — so a refusal carrying the wrong
            capability's reason passed (review L7).
        """
        from digitalearth import quickmap

        dem = _dem()
        with pytest.raises(ValueError, match=re.escape(CAPABILITIES.reason("domain"))):
            quickmap(dem, backend="interactive", domain="europe")

    def test_the_declaration_is_a_capabilities_value(self):
        """The shared type, so one support matrix can be built from every tier's row."""
        assert isinstance(CAPABILITIES, Capabilities), type(CAPABILITIES)


class TestEveryDeclaredKindIsDrawnOrKept:
    """Hold `CAPABILITIES.kinds` against what the tier actually draws (#294).

    `test_interactive_seam.py` checks the easy direction — everything the tier draws is declared. The
    direction that catches a lying declaration is this one: a kind claimed here with nothing behind it.
    """

    def test_the_only_declared_kind_outside_the_drawer_table_is_the_caller_s_own(self):
        """One kind is declared and deliberately not drawn from a description; nothing else may be.

        Test scenario:
            A `custom:holoviews` layer is an element the caller built and handed to `add_layer`, so there
            is no description to rebuild it from — it is drawn by being kept. Asserting the residue is
            *exactly* that one name is what makes this catch a kind added to the declaration with no drawer
            and no builder: the seam test's "everything drawn is declared" passes happily for such a kind.
        """
        from digitalearth.interactive.render.renderer import DRAWN_KINDS

        residue = sorted(CAPABILITIES.kinds - set(DRAWN_KINDS))
        assert residue == ["custom:holoviews"], residue

    def test_the_kind_that_is_kept_rather_than_drawn_is_recorded_by_its_builder(self):
        """`add_layer` records the caller's element under the kind the declaration claims."""
        import holoviews as hv

        built = InteractiveMap().add_layer(hv.Points([(0.0, 0.0)]), name="own")
        recorded = [layer.kind for layer in built.figure_spec.layers]
        assert recorded == ["custom:holoviews"], recorded


class TestEveryDeclaredChannelFolds:
    """A channel the row claims has to reach a HoloViews option, on an element that takes it."""

    def test_every_declared_channel_folds_to_its_option(self):
        """Walk the fold itself rather than the table that describes it.

        Test scenario:
            `test_the_channels_are_the_ones_the_fold_measured` equates the declaration with
            `CHANNEL_OPTIONS`, which is a table. This runs each entry through `fold_symbology` on an element
            the entry says takes it, so a channel whose option stopped folding — renamed upstream, dropped
            from an element's registered options — fails here rather than staying true on paper.
        """
        from digitalearth.base.spec import Symbology
        from digitalearth.interactive.render.style_fold import (
            CHANNEL_OPTIONS,
            fold_symbology,
        )

        asked = {
            "color": "#ff0000",
            "opacity": 0.5,
            "size": 6.0,
            "width": 2.0,
            "rotation": 30.0,
            "tooltip": ("value",),
        }
        unfolded = []
        for entry in CHANNEL_OPTIONS:
            element = sorted(entry.elements)[0]
            grouped, _ = fold_symbology(
                Symbology.of(**{entry.channel: asked[entry.channel]}), element
            )
            reached = set(grouped["style"]) | set(grouped["plot"])
            if entry.option not in reached:
                unfolded.append((entry.channel, entry.option, element))
        assert unfolded == [], f"declared channels that fold to nothing: {unfolded}"

    def test_the_data_driven_channel_takes_a_column(self):
        """`color` is the one channel this tier can drive from a field, and it folds to the column."""
        from digitalearth.base.spec import Encoding, Scale, Symbology
        from digitalearth.interactive.render.style_fold import fold_symbology

        driven = Symbology(
            encodings={
                "color": Encoding.by_field("color", "value", scale=Scale(0.0, 1.0))
            }
        )
        grouped, _ = fold_symbology(driven, "Points")
        assert grouped["style"]["color"] == "value", grouped

    def test_a_channel_outside_data_driven_refuses_a_field(self):
        """The narrower claim has to be narrower, or `data_driven` says nothing.

        Test scenario:
            `opacity` is declared as a channel and not as a data-driven one, and the fold enforces exactly
            that: HoloViews takes alpha as a number, so a field-driven opacity is refused rather than
            resolved. Declaring `opacity` as `data_driven` would make this message a lie.
        """
        from digitalearth.base.spec import Encoding, Scale, Symbology
        from digitalearth.interactive.render.style_fold import fold_symbology

        assert "opacity" not in CAPABILITIES.data_driven, sorted(
            CAPABILITIES.data_driven
        )
        driven = Symbology(
            encodings={
                "opacity": Encoding.by_field("opacity", "value", scale=Scale(0.0, 1.0))
            }
        )
        with pytest.raises(ValueError, match="rather than a column"):
            fold_symbology(driven, "Points")


class TestTheSchemesAreTheSharedClassifiers:
    """Contract C4 — one `scheme`/`k` pair cuts the same classes here as on every other tier."""

    @pytest.mark.parametrize("scheme", sorted(CAPABILITIES.schemes - {"categorical"}))
    def test_every_declared_scheme_cuts_classes(self, scheme):
        """A scheme the shared classifier does not know would be a name nothing accepts.

        Args:
            scheme: The declared scheme under test.
        """
        from digitalearth.base.spec import Scale

        assert len(Scale.breaks_of(list(range(100)), scheme, 3)) >= 2, scheme

    def test_the_nominal_scheme_is_declared(self):
        """`categorical` is not a classifier scheme; it is the nominal path, and C4 pins its meaning."""
        assert "categorical" in CAPABILITIES.schemes, sorted(CAPABILITIES.schemes)


class TestAKindRefusalReadsTheDeclaration:
    """The renderer's refusal is composed from the row, not written beside it."""

    def test_a_kind_the_tier_never_spoke_about_gets_no_invented_reason(self):
        """This tier declares no layer kind absent, so its refusals carry no reason at all.

        Test scenario:
            `terrain` is another tier's kind and nothing here says anything about it. A clause appended
            unconditionally would be the hand-written sentence #294 exists to remove, wearing the
            declaration's clothes.
        """
        from digitalearth.interactive.render.renderer import drawer_for

        assert CAPABILITIES.reason("terrain") is None, CAPABILITIES.absent
        with pytest.raises(KeyError) as refused:
            drawer_for("terrain")
        assert "—" not in str(refused.value), str(refused.value)

    def test_a_declared_reason_is_what_the_refusal_carries(self, monkeypatch):
        """Swap the row for one that declares a kind absent, and the refusal says so.

        Args:
            monkeypatch: Replaces the declaration the renderer reads.

        Test scenario:
            This tier has no absent *kind* today — its `absent` names features — so there is no live case
            to read the routing off, and a test written only against the live rows would pass just as well
            against a refusal that ignores the declaration entirely. Handing the renderer a row that does
            declare one is what separates "reads the declaration" from "happens to say nothing".
        """
        from digitalearth.interactive.render import renderer

        monkeypatch.setattr(
            renderer,
            "CAPABILITIES",
            Capabilities("interactive", absent={"terrain": "a Bokeh figure is flat"}),
        )
        with pytest.raises(KeyError, match="a Bokeh figure is flat"):
            renderer.drawer_for("terrain")


class TestEachLayerKeepsItsOwnStyle:
    """A widget move restyles each layer with its own recorded style (#300)."""

    def _styles(self, composed) -> list:
        """Return the style each element of a composed figure carries.

        Args:
            composed: The HoloViews object a render produced.

        Returns:
            One style dict per element, in draw order.
        """
        import holoviews as hv

        # A one-layer figure is the element itself, which does not iterate; an overlay does.
        elements = list(composed) if isinstance(composed, hv.Overlay) else [composed]
        return [
            hv.Store.lookup_options("bokeh", element, "style").kwargs
            for element in elements
        ]

    def test_two_rasters_keep_their_colormaps_through_an_alpha_change(self):
        """The measured defect: both rasters came back in the second one's colormap and limits.

        Test scenario:
            `image(dem, cmap="magma", clim=(0, 10))` then `image(dem, cmap="Blues", clim=(0, 80))`, then the
            opacity slider moved. The styles were merged into one dict — last layer winning — and applied per
            element *type*, which is the only way `.opts()` can be applied to an overlay.
        """
        m = InteractiveMap()
        m.field(_dem(), cmap="magma", limits=(0.0, 10.0))
        m.field(_dem(), cmap="Blues", limits=(0.0, 80.0))
        styles = self._styles(m._render_with_overrides({"alpha": 0.5}))
        assert [style.get("cmap") for style in styles] == ["magma", "Blues"], styles

    def test_the_widget_value_reaches_every_layer(self):
        """Each layer takes the override; what it does not take is its own recorded style."""
        m = InteractiveMap()
        m.field(_dem(), cmap="magma")
        m.field(_dem(), cmap="Blues")
        styles = self._styles(m._render_with_overrides({"alpha": 0.25}))
        assert [style.get("alpha") for style in styles] == [0.25, 0.25], styles

    def test_a_colormap_widget_overrides_every_raster(self):
        """A widget that names a colormap means that colormap, on each layer it claims."""
        m = InteractiveMap()
        m.field(_dem(), cmap="magma")
        m.field(_dem(), cmap="Blues")
        styles = self._styles(m._render_with_overrides({"cmap": "viridis"}))
        assert [style.get("cmap") for style in styles] == ["viridis", "viridis"], styles

    def test_the_layer_switcher_s_slider_keeps_each_raster_s_style(self):
        """The other widget path. Moving the opacity slider must not repaint one raster in the other's colours.

        Test scenario:
            `_render_with_overrides` and `_compose_visible_layers` are two entry points onto the same
            question, and only the first was fixed: the layer control's slider still merged every
            colour-mapped layer's style into one dict and applied it per element type.
        """
        m = InteractiveMap()
        m.field(_dem(), cmap="magma", limits=(0.0, 10.0))
        m.field(_dem(), cmap="Blues", limits=(0.0, 80.0))
        styles = self._styles(m._compose_visible_layers(list(m.layer_ids), op=0.5))
        assert [style.get("cmap") for style in styles] == ["magma", "Blues"], styles

    def test_the_layer_switcher_s_slider_still_reaches_every_layer(self):
        """The opacity the slider names is applied to each of them, over its own style."""
        m = InteractiveMap()
        m.field(_dem(), cmap="magma")
        m.field(_dem(), cmap="Blues")
        styles = self._styles(m._compose_visible_layers(list(m.layer_ids), op=0.25))
        assert [style.get("alpha") for style in styles] == [0.25, 0.25], styles

    def test_a_map_with_no_overrides_renders_as_it_was_built(self):
        """No widget moved, so nothing is restyled and the figure is the rendered one."""
        m = InteractiveMap()
        m.field(_dem(), cmap="magma")
        styles = self._styles(m._render_with_overrides({}))
        assert styles[0].get("cmap") == "magma", styles


class TestWhatIsDeclaredAbsentIsRefused:
    """#294's premise is that a declaration is checkable — in both directions (round 2, L3).

    Every tier's suite checks the `supports` direction: a declared kind is drawn, a declared channel folds.
    Nothing checked the `absent` direction against the tier's own methods, and one of the 27 reasons across
    the three changed declarations was false. `export_vector` is declared absent — "the figure is a Bokeh
    canvas; a vector export is the static tier's" — while `save()` routed every non-`.html` suffix through
    HoloViews' matplotlib backend and happily wrote SVG, PDF and PGF.

    The declaration is the contract and is kept: `static/capabilities.py` states that vector export is the
    matplotlib tier's alone, and `tests/static/test_static_capabilities.py` refuses any other tier claiming
    it. So `save()` is what changed, and these are the checks that keep the two from drifting apart again.
    """

    #: The suffixes matplotlib writes as vector art, which is the capability declared absent here.
    VECTOR_SUFFIXES = [".svg", ".pdf", ".pgf"]

    @pytest.fixture
    def drawable(self):
        """Yield a map carrying one real layer, so only a refusal can stop `save()`.

        An empty map cannot be rendered at all — HoloViews raises `SkipRendering` for an overlay with
        nothing in it — so an empty map would let a refusal test pass without any refusal existing.

        Yields:
            The map.
        """
        pytest.importorskip("geoviews")
        from pyramids.feature import FeatureCollection

        interactive_map = InteractiveMap()
        interactive_map.points(FeatureCollection.read_file("tests/data/points.geojson"))
        yield interactive_map
        interactive_map.close()

    @pytest.mark.parametrize("suffix", VECTOR_SUFFIXES)
    def test_a_vector_suffix_is_refused_by_name(self, suffix, drawable, tmp_path):
        """A caller asking for what the tier says it cannot do is told so, and told where to go.

        Args:
            suffix: The vector extension asked for.
            drawable: A map with one layer, which would otherwise save.
            tmp_path: pytest's per-test directory.
        """
        target = tmp_path / f"map{suffix}"
        with pytest.raises(ValueError, match="export_vector"):
            drawable.save(target)

    @pytest.mark.parametrize("suffix", VECTOR_SUFFIXES)
    def test_the_refusal_writes_no_file(self, suffix, drawable, tmp_path):
        """A refusal that has already written the file refuses nothing.

        Args:
            suffix: The vector extension asked for.
            drawable: A map with one layer.
            tmp_path: pytest's per-test directory.
        """
        target = tmp_path / f"map{suffix}"
        with pytest.raises(ValueError):
            drawable.save(target)
        assert not target.exists(), f"{suffix} was written despite the refusal"

    def test_the_refusal_quotes_the_declaration(self, drawable, tmp_path):
        """The reason a caller is given must be the declaration's, not a second copy of it.

        Args:
            drawable: A map with one layer.
            tmp_path: pytest's per-test directory.
        """
        target = tmp_path / "map.svg"
        with pytest.raises(ValueError) as excinfo:
            drawable.save(target)
        assert CAPABILITIES.reason("export_vector") in str(excinfo.value), str(
            excinfo.value
        )

    @pytest.mark.parametrize("suffix", [".png", ".html"])
    def test_what_the_tier_does_declare_still_writes(self, suffix, drawable, tmp_path):
        """The positive control: `export_image` and `export_html` are declared and must keep working.

        Args:
            suffix: A declared export format.
            drawable: A map with one layer.
            tmp_path: pytest's per-test directory.

        Test scenario:
            Without this, refusing every suffix would pass the checks above while taking `save()` away.
        """
        written = drawable.save(tmp_path / f"map{suffix}")
        assert written.exists(), f"{suffix} is declared supported but was not written"
