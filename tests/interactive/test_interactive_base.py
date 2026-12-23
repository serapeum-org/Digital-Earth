"""DI.0 — packaging + ``InteractiveMap`` skeleton + display-CRS plumbing.

Covers the tier's foundation: the lazy engine import (the package imports without the ``interactive``
extra; engine-touching methods raise an actionable ``ImportError``), the element/overlay registry, the
render/save lifecycle, the ``_to_display_source`` reproject-through-pyramids choke point, and the proof
that the DX.3 import guard already covers ``src/digitalearth/interactive/``.

Engine-dependent tests ``importorskip`` geoviews — they run in the ``interactive`` pixi env
(``pixi run -e interactive test-interactive``); everything else runs in the lean ``dev`` env too.
"""

import importlib
import pathlib
import sys

import pytest

from digitalearth.base.sources.source import Source
from digitalearth.interactive import InteractiveMap
from digitalearth.interactive.core.base import _require_holoviz
from tests.test_no_competitor_imports import (
    FORBIDDEN,
    _top_level_imports,
    test_tiers_import_no_gis_competitor,
)

_INTERACTIVE_ROOT = (
    pathlib.Path(__file__).resolve().parents[2] / "src" / "digitalearth" / "interactive"
)


class TestLazyImport:
    """The package and constructor work without the engine; builders fail actionably without it."""

    def test_package_imports_without_engine_loaded(self):
        """``import digitalearth.interactive`` must not itself import geoviews/holoviews.

        Only **module-top-level** statements count: the engine imports inside ``_require_holoviz``
        (and other methods) are exactly the lazy pattern the tier promises, so the guard's
        whole-tree AST walk would be the wrong tool here.
        """
        import ast

        engine = {"geoviews", "holoviews", "datashader", "panel", "hvplot"}
        for mod in _INTERACTIVE_ROOT.rglob("*.py"):
            tree = ast.parse(mod.read_text(encoding="utf-8"))
            top_level = set()
            for (
                node
            ) in tree.body:  # module body only — function-local imports stay lazy
                if isinstance(node, ast.Import):
                    top_level.update(alias.name.split(".")[0] for alias in node.names)
                elif (
                    isinstance(node, ast.ImportFrom) and node.module and node.level == 0
                ):
                    top_level.add(node.module.split(".")[0])
            assert not top_level & engine, (
                f"{mod.name} imports the HoloViz engine at module top — the tier promises a lazy "
                "engine import (engine imports belong inside methods via _require_holoviz)"
            )

    def test_constructing_needs_no_engine(self):
        m = InteractiveMap(crs=4326, width=300, height=200, title="t")
        assert m.layers == []
        assert (m.crs, m.width, m.height, m.title) == (4326, 300, 200, "t")

    def test_missing_engine_raises_actionable_error(self, monkeypatch):
        """With geoviews unimportable, the lazy import points at the install command."""
        monkeypatch.setitem(
            sys.modules, "geoviews", None
        )  # makes `import geoviews` raise
        with pytest.raises(ImportError, match=r"digitalearth\[interactive\]"):
            _require_holoviz()

    def test_render_without_engine_raises_actionable_error(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "geoviews", None)
        interactiveMap = InteractiveMap()
        with pytest.raises(ImportError, match=r"digitalearth\[interactive\]"):
            interactiveMap.render()

    def test_repr_mimebundle_degrades_gracefully_without_engine(self, monkeypatch):
        """A bare repr in a notebook must not raise when the extra is missing."""
        monkeypatch.setitem(sys.modules, "geoviews", None)
        assert InteractiveMap()._repr_mimebundle_() == {}

    def test_repr_mimebundle_degrades_when_holoviews_itself_is_absent(
        self, monkeypatch
    ):
        """The repr hook's own ``import holoviews`` guard degrades to ``{}`` (#556).

        Test scenario:
            The geoviews-absent case above reaches the guard through ``render()``; this one makes
            ``holoviews`` itself unimportable, so the hook's top-level import fails and it returns ``{}``
            before touching the backend or a layer — covering the other ``ImportError`` branch.
        """
        monkeypatch.setitem(sys.modules, "holoviews", None)
        assert InteractiveMap().add_layer(object())._repr_mimebundle_() == {}


class TestImportGuardCoversInteractive:
    """DX.3 negative fixture: the M1 guard already polices ``interactive/``."""

    def test_temp_forbidden_import_fails_the_guard(self):
        """Dropping an xarray-importing module under ``interactive/`` makes the guard test fail."""
        bad = _INTERACTIVE_ROOT / "_tmp_guard_negative_fixture.py"
        bad.write_text("import xarray\n", encoding="utf-8")
        try:
            with pytest.raises(AssertionError, match="xarray"):
                test_tiers_import_no_gis_competitor()
        finally:
            bad.unlink()
        test_tiers_import_no_gis_competitor()  # tree is clean again

    def test_interactive_modules_are_clean(self):
        offenders = {
            mod.name: sorted(FORBIDDEN & set(_top_level_imports(mod)))
            for mod in _INTERACTIVE_ROOT.rglob("*.py")
            if FORBIDDEN & set(_top_level_imports(mod))
        }
        assert offenders == {}


class TestDisplaySource:
    """``_to_display_source`` — the single reproject-through-pyramids choke point."""

    def test_reprojects_to_display_crs(self, dataset):
        m = InteractiveMap(crs=3857)
        assert dataset.epsg != 3857, (
            "fixture must start in a non-display CRS for this test"
        )
        src = m._to_display_source(dataset)
        assert src.crs == 3857

    def test_same_crs_passes_through_without_warp(self, dataset, monkeypatch):
        m = InteractiveMap(crs=dataset.epsg)

        def _boom(*a, **k):  # pragma: no cover - only fires on regression
            raise AssertionError(
                "to_crs must not be called when data is already in the display CRS"
            )

        monkeypatch.setattr(type(dataset.spatial), "to_crs", _boom)
        src = m._to_display_source(dataset)
        assert src.crs == dataset.epsg

    def test_source_passes_through_untouched(self):
        import numpy as np

        from digitalearth.base.sources.dimension import DimensionInfo

        src = Source(
            DimensionInfo(np.zeros((2, 2)), "z"),
            DimensionInfo(np.arange(2.0), "x"),
            DimensionInfo(np.arange(2.0), "y"),
            crs=4326,
        )
        assert InteractiveMap(crs=3857)._to_display_source(src) is src


class TestRegistryAndRender:
    """The element registry composes into one HoloViews object (engine required)."""

    @pytest.fixture(autouse=True)
    def _need_engine(self):
        pytest.importorskip("geoviews")

    def test_add_layer_chains_twice(self):
        import holoviews as hv

        m = InteractiveMap()
        out = m.add_layer(hv.Points([])).add_layer(hv.Points([]))
        assert out is m
        assert len(m.layers) == 2

    def test_empty_render_is_blank_overlay(self):
        import holoviews as hv

        obj = InteractiveMap().render()
        assert isinstance(obj, hv.core.Dimensioned)
        assert isinstance(obj, hv.Overlay)
        assert len(obj) == 0

    def test_single_layer_renders_as_the_element(self):
        import holoviews as hv

        el = hv.Points([(0, 0)])
        assert InteractiveMap().add_layer(el).render() is el

    def test_layers_overlay_in_add_order(self):
        import holoviews as hv

        first, second = hv.Points([(0, 0)]), hv.Points([(1, 1)])
        obj = InteractiveMap().add_layer(first).add_layer(second).render()
        assert isinstance(obj, hv.Overlay)
        assert list(obj) == [first, second]

    def test_save_html_writes_selfcontained_page(self, tmp_path):
        import holoviews as hv

        out = tmp_path / "m.html"
        m = InteractiveMap().add_layer(hv.Points([(0.0, 0.0), (1.0, 1.0)]))
        assert m.save(str(out)) == out
        assert out.stat().st_size > 1_000

    def test_save_png_via_matplotlib_backend(self, tmp_path):
        import holoviews as hv

        out = tmp_path / "m.png"
        InteractiveMap().add_layer(hv.Points([(0.0, 0.0), (1.0, 1.0)])).save(str(out))
        assert out.exists() and out.stat().st_size > 0


class TestStyledAndHelpers:
    """``_styled`` frame opts and the ``_masked_to_nan`` nodata helper."""

    @pytest.fixture(autouse=True)
    def _need_engine(self):
        pytest.importorskip("geoviews")

    def test_title_lands_in_bokeh_frame(self):
        """A configured title must be recorded in the Bokeh plot options."""
        import holoviews as hv

        m = InteractiveMap(title="discharge")
        element = m._styled(hv.Points([(0, 0)]))
        plot = hv.Store.lookup_options("bokeh", element, "plot").kwargs
        assert plot["title"] == "discharge", f"title not honoured: {plot.get('title')}"

    def test_masked_to_nan_fills_masked_entries(self):
        """A masked array becomes float with NaN at masked cells; plain arrays pass through."""
        import numpy as np

        from digitalearth.interactive.core.base import _masked_to_nan

        masked = np.ma.masked_array([1.0, 2.0, 3.0], mask=[False, True, False])
        out = _masked_to_nan(masked)
        assert not np.ma.isMaskedArray(out), "output must be a plain ndarray"
        assert np.isnan(out[1]) and out[0] == 1.0, f"masked cell not NaN-filled: {out}"
        plain = np.array([4.0, 5.0])
        assert np.array_equal(_masked_to_nan(plain), plain), (
            "plain arrays must pass through"
        )


class TestStyleReadBack:
    """#241 — styling applied through ``_styled`` is readable, not write-only."""

    @pytest.fixture(autouse=True)
    def _need_engine(self):
        pytest.importorskip("geoviews")

    def test_style_of_returns_the_applied_options(self, dataset):
        """A builder's style is readable off the map, keyed by layer index or element."""
        m = InteractiveMap().field(dataset, cmap="magma", opacity=0.5)
        by_index = m.style_of(0)
        assert by_index["common"]["cmap"] == "magma", (
            f"cmap not recorded: {by_index['common']}"
        )
        assert by_index["common"]["alpha"] == 0.5, (
            f"alpha not recorded: {by_index['common']}"
        )
        assert by_index["bokeh"]["width"] == m.width, "the Bokeh frame must be recorded"
        assert m.style_of(m.layers[0]) == by_index, (
            "an element and its index must read back the same style"
        )

    def test_read_back_agrees_with_the_holoviews_store(self, dataset):
        """The recorded style matches what HoloViews resolved for the same element."""
        import holoviews as hv

        m = InteractiveMap(title="discharge").field(
            dataset, cmap="magma", opacity=0.5, limits=(0.0, 10.0)
        )
        element = m.layers[0]
        recorded = m.style_of(element)
        style = hv.Store.lookup_options("bokeh", element, "style").kwargs
        plot = hv.Store.lookup_options("bokeh", element, "plot").kwargs
        assert recorded["common"]["cmap"] == style["cmap"], "cmap must agree with Store"
        assert recorded["common"]["alpha"] == style["alpha"], (
            "alpha must agree with Store"
        )
        assert tuple(recorded["common"]["clim"]) == tuple(plot["clim"]), (
            "clim must agree with Store"
        )
        assert recorded["bokeh"]["width"] == plot["width"], (
            "the Bokeh frame must agree with Store"
        )
        assert recorded["bokeh"]["title"] == plot["title"], (
            "the title must agree with Store"
        )

    def test_layer_styles_covers_every_layer_in_add_order(self, dataset):
        """``layer_styles`` has one entry per layer; an unstyled layer reads back empty."""
        m = InteractiveMap().field(dataset, cmap="magma")
        m.add_layer("raw-layer")
        styles = m.layer_styles
        assert len(styles) == len(m.layers), "one style entry per registered layer"
        assert styles[0]["common"]["cmap"] == "magma"
        assert styles[-1] == {"common": {}, "bokeh": {}}, (
            "a layer that never went through _styled must read back empty, not raise"
        )

    def test_styled_keeps_no_unused_engine_binding(self):
        """``_styled`` calls ``_require_holoviz()`` for its error, without binding names it never uses."""
        import inspect

        from digitalearth.interactive.core.base import InteractiveMapBase

        source = inspect.getsource(InteractiveMapBase._styled)
        assert "gv, hv = _require_holoviz()" not in source, (
            "_styled must not bind gv/hv it never uses"
        )
        assert "_require_holoviz()" in source, (
            "the lazy-import choke point must still be called for its actionable ImportError"
        )


class TestShowAndRepr:
    """``show()`` display behaviour and the notebook ``_repr_mimebundle_`` hook."""

    @pytest.fixture(autouse=True)
    def _need_engine(self):
        pytest.importorskip("geoviews")

    def test_show_returns_rendered_object_and_displays(self, monkeypatch):
        """``show()`` returns the composed object and pushes it through IPython display.

        Test scenario:
            With IPython importable, ``show()`` must call ``IPython.display.display`` exactly
            once with the rendered object, and return that object.
        """
        import holoviews as hv

        shown = []
        import IPython.display

        monkeypatch.setattr(IPython.display, "display", shown.append)
        el = hv.Points([(0, 0)])
        out = InteractiveMap().add_layer(el).show()
        assert out is el, "show() must return the rendered object"
        assert shown == [el], (
            f"display() should receive the rendered object once, got {shown}"
        )

    def test_show_without_ipython_still_returns_object(self, monkeypatch):
        """``show()`` degrades to returning the object when IPython is absent.

        Test scenario:
            With ``IPython.display`` unimportable (plain-script use), ``show()`` must not raise
            and must still return the composed HoloViews object.
        """
        import holoviews as hv

        monkeypatch.setitem(sys.modules, "IPython.display", None)
        monkeypatch.setitem(sys.modules, "IPython", None)
        el = hv.Points([(0, 0)])
        assert InteractiveMap().add_layer(el).show() is el

    def test_repr_mimebundle_renders_a_real_bokeh_payload(self):
        """With the engine installed, the map's mimebundle carries a real Bokeh HTML payload (#556).

        Test scenario:
            The old code delegated to the composed element's own ``_repr_mimebundle_``, which runs
            ``holoviews.Store.render`` — empty outside a live IPython kernel (a direct call, ``nbconvert``)
            — so a notebook showed a bare text repr instead of the map. Rendering through
            ``holoviews.renderer("bokeh").components`` builds the Bokeh payload regardless of the kernel.
        """
        import holoviews as hv

        drawn = InteractiveMap().add_layer(hv.Points([(0, 0), (1, 1)]))
        bundle = drawn._repr_mimebundle_()
        data = bundle[0] if isinstance(bundle, tuple) else bundle
        assert data, f"expected a non-empty mimebundle, got {data!r}"
        assert "text/html" in data, (
            f"expected a text/html payload, keys were {sorted(data)}"
        )
        assert data["text/html"].strip(), "the text/html payload must not be blank"

    def test_repr_mimebundle_of_an_empty_map_degrades_to_empty(self):
        """An empty map has nothing to draw, so its mimebundle is ``{}`` rather than a raise (#556).

        Test scenario:
            Rendering a blank overlay through the Bokeh renderer raises HoloViews' ``SkipRendering``
            ("could not plot any Elements"). A bare repr must swallow that into an empty bundle so a
            notebook shows no output instead of a traceback.
        """
        assert InteractiveMap()._repr_mimebundle_() == {}, (
            "an empty map must repr to an empty bundle"
        )

    def test_repr_mimebundle_accepts_include_exclude(self):
        """Jupyter passes ``include``/``exclude``; the hook accepts them and still returns the payload (#556).

        Test scenario:
            The renderer emits the map's own mime types regardless of ``include``/``exclude``, so passing
            them must neither raise nor empty the bundle.
        """
        import holoviews as hv

        drawn = InteractiveMap().add_layer(hv.Points([(0, 0), (1, 1)]))
        bundle = drawn._repr_mimebundle_(include=["text/html"], exclude=None)
        data = bundle[0] if isinstance(bundle, tuple) else bundle
        assert data, f"include/exclude must not empty the bundle, got {data!r}"

    def test_repr_mimebundle_does_not_flip_the_global_backend(self):
        """Displaying a map must not mutate the process-global HoloViews backend (review M15, #556 R1-M1).

        Test scenario:
            Both ``render()`` and the bokeh renderer set ``Store.current_backend`` as a side effect. Since
            the hook runs on every inline display, it must restore the backend, or the rest of the kernel
            silently starts rendering through bokeh — the global flip the codebase deliberately engineered
            away.
        """
        import holoviews as hv
        from holoviews.core.options import Store

        hv.renderer("matplotlib")
        original = Store.current_backend
        Store.current_backend = "matplotlib"
        try:
            InteractiveMap().add_layer(hv.Points([(0, 0), (1, 1)]))._repr_mimebundle_()
            assert Store.current_backend == "matplotlib", (
                f"display flipped the global backend to {Store.current_backend!r}"
            )
        finally:
            Store.current_backend = original

    def test_repr_mimebundle_arms_the_bokehjs_notebook_load(self, monkeypatch):
        """The hook must arm the BokehJS notebook load, or a non-blank bundle still renders blank (#556 R2).

        Test scenario:
            The ``components`` payload carries only a comm handshake, no BokehJS loader, so the map draws
            only once BokehJS is loaded into the page. The hook loads it via ``hv.extension("bokeh")``. A
            regression dropping that call would ship a non-blank-but-non-rendering bundle that no HTML-string
            assertion catches, so this spies on the load call directly.
        """
        import holoviews as hv

        calls = []
        monkeypatch.setattr(hv, "extension", lambda *a, **k: calls.append(a))
        InteractiveMap().add_layer(hv.Points([(0, 0), (1, 1)]))._repr_mimebundle_()
        assert ("bokeh",) in calls, (
            f"the hook must load BokehJS via hv.extension('bokeh'); recorded calls: {calls}"
        )

    def test_repr_mimebundle_surfaces_skiprendering_on_a_nonempty_map(
        self, monkeypatch
    ):
        """A non-empty map the engine cannot draw surfaces the error, not a silent blank (#556 R1-M2).

        Test scenario:
            ``SkipRendering`` fires both for an empty overlay and for a non-empty map whose element bokeh
            cannot render. The empty case is handled by precondition; a ``SkipRendering`` from a non-empty
            map must propagate so the failure is visible rather than vanishing to ``{}``.
        """
        import holoviews as hv
        from holoviews.core.options import SkipRendering

        class _Boom:
            def components(self, *args, **kwargs):
                raise SkipRendering("non-empty but unrenderable")

        monkeypatch.setattr(hv, "renderer", lambda backend: _Boom())
        drawn = InteractiveMap().add_layer(hv.Points([(0, 0), (1, 1)]))
        with pytest.raises(SkipRendering):
            drawn._repr_mimebundle_()


class TestConstructionDefaults:
    """Constructor defaults and the reproject predicate (no engine needed)."""

    def test_default_configuration(self):
        """Defaults match the documented Web-Mercator-first contract.

        Test scenario:
            A bare ``InteractiveMap()`` must default to EPSG:3857, 700x500, no tiles, no title.
            (The tile provider is stored privately — the public ``tiles`` name is the builder.)
        """
        m = InteractiveMap()
        assert callable(m.tiles), "tiles must remain the DecorationMixin builder method"
        assert (m.crs, m.width, m.height, m._tiles_provider, m.title) == (
            3857,
            700,
            500,
            None,
            "",
        )

    @pytest.mark.parametrize(
        "crs, data_epsg, expected",
        [
            (3857, 3857, False),  # already in the display CRS
            (3857, 4326, True),  # differing EPSG -> reproject
            ("ESRI:54009", 3857, True),  # string display CRS -> always reproject
            (3857, None, True),  # no epsg attribute -> reproject path
        ],
    )
    def test_needs_reproject_matrix(self, crs, data_epsg, expected):
        """``_needs_reproject`` only short-circuits on an exact int-EPSG match.

        Args:
            crs: Display CRS configured on the map.
            data_epsg: ``epsg`` the data object reports (``None`` = attribute absent).
            expected: Whether a reproject is required.
        """

        class _Data:
            pass

        data = _Data()
        if data_epsg is not None:
            data.epsg = data_epsg
        result = InteractiveMap(crs=crs)._needs_reproject(data)
        assert result is expected, (
            f"crs={crs!r}, data_epsg={data_epsg!r}: expected {expected}, got {result}"
        )

    def test_composition_includes_all_mixins(self):
        """``InteractiveMap`` composes the base plus all ten capability mixins.

        Test scenario:
            The MRO must contain every mixin the architecture promises, so later DI tasks
            can land methods on them without touching the composition.
        """
        from digitalearth.interactive.app.annotations import AnnotationMixin
        from digitalearth.interactive.app.companion import CompanionMixin
        from digitalearth.interactive.app.dashboard import DashboardMixin
        from digitalearth.interactive.app.interaction import InteractionMixin
        from digitalearth.interactive.app.live import LiveMixin
        from digitalearth.interactive.app.selection import SelectionMixin
        from digitalearth.interactive.builders.bigdata import BigDataMixin
        from digitalearth.interactive.builders.mesh import MeshMixin
        from digitalearth.interactive.builders.raster import RasterMixin
        from digitalearth.interactive.builders.tracks import TrackMixin
        from digitalearth.interactive.builders.vector import VectorMixin
        from digitalearth.interactive.core.base import InteractiveMapBase
        from digitalearth.interactive.decoration.decoration import DecorationMixin
        from digitalearth.interactive.legends.legend import LegendMixin
        from digitalearth.interactive.temporal.animation import AnimationMixin
        from digitalearth.interactive.temporal.temporal import TemporalMixin
        from digitalearth.interactive.view.projection import ProjectionMixin

        mro = InteractiveMap.__mro__
        for cls in (
            InteractiveMapBase,
            RasterMixin,
            VectorMixin,
            MeshMixin,
            TrackMixin,
            BigDataMixin,
            TemporalMixin,
            DecorationMixin,
            LegendMixin,
            InteractionMixin,
            SelectionMixin,
            AnnotationMixin,
            CompanionMixin,
            LiveMixin,
            ProjectionMixin,
            AnimationMixin,
            DashboardMixin,
        ):
            assert cls in mro, f"{cls.__name__} missing from InteractiveMap MRO"


def test_reimport_is_stable():
    """The package re-imports cleanly (no import-time engine side effects)."""
    mod = importlib.reload(importlib.import_module("digitalearth.interactive"))
    assert hasattr(mod, "InteractiveMap")


class TestForgettingALayerTheTreeNeverHeld:
    """`_forget_layer` is called however far `add_layer` got, so it cannot assume an entry exists."""

    def test_the_layers_that_are_there_are_left_alone(self):
        """A description that was never finished still has an id and a source to let go of.

        Test scenario:
            `add_layer` forgets the layer when its drawer declines or raises — and the drawer can raise
            before the tree entry is made. Removing unconditionally turns that into a `KeyError` from the
            cleanup path, which replaces the drawer's own refusal with one about the cleanup.
        """
        pytest.importorskip("geoviews")
        from pyramids.feature import FeatureCollection

        interactive_map = InteractiveMap()
        try:
            interactive_map.points(
                FeatureCollection.read_file("tests/data/points.geojson")
            )
            held = list(interactive_map.figure_spec.layers.ids)
            interactive_map._forget_layer("never-described")
            assert list(interactive_map.figure_spec.layers.ids) == held, (
                f"forgetting an id the tree never held changed the tree: {interactive_map.figure_spec.layers.ids}"
            )
        finally:
            interactive_map.close()


class TestForgettingTheLayerTheTogglesActOn:
    """`_forget_layer` must also let go of the pointer the toggles follow (round 2, N8).

    `_note_last_layer` records which layer `colorbar()`, `legend()`, `hover()` and `on_tap()` act on, and
    `_last_layer_index` resolves it by looking the id up in the tree. Forgetting a layer dropped it from the
    tree, the id pool, the sources, the held keys and the held values — and left the pointer naming it, so
    the next toggle answered `ValueError: tuple.index(x): x not in tuple` from inside the lookup where the
    method documents a refusal naming itself. The web tier already re-points its own `_last_layer_id` when
    it forgets a layer (`web/base.py`); this is the same rule on this tier.

    `hover()` is the toggle probed here since order 24, because it is the one that still resolves the pointer
    through `_last_layer_index`. The colour keys read the same pointer but ask a further question of what it
    names — does this layer's colour vary with its data — so their refusal is about colour rather than about
    having a layer at all; `colorbar()` is asked here too, for its own words.
    """

    @staticmethod
    def _map_with(count):
        """Return a map carrying `count` point layers, and the features they were built from.

        Args:
            count: How many layers to add.

        Returns:
            The map. The caller closes it.
        """
        from pyramids.feature import FeatureCollection

        features = FeatureCollection.read_file("tests/data/points.geojson")
        interactive_map = InteractiveMap()
        for _ in range(count):
            interactive_map.points(features)
        return interactive_map

    def test_forgetting_the_only_layer_leaves_the_documented_refusal(self):
        """With nothing left to act on, a toggle must say so in its own words.

        Test scenario:
            The refusal is what tells a caller to add a builder call first. A stale pointer replaced it
            with a `tuple.index` message about an id the caller never saw.
        """
        pytest.importorskip("geoviews")
        interactive_map = self._map_with(1)
        try:
            interactive_map._forget_layer(interactive_map.layer_ids[-1])
            with pytest.raises(ValueError, match="at least one layer"):
                interactive_map.hover()
            with pytest.raises(ValueError, match="needs a layer whose colour varies"):
                interactive_map.colorbar()
        finally:
            interactive_map.close()

    def test_forgetting_the_last_layer_moves_the_toggle_to_the_one_before_it(self):
        """A map that still has layers must still have a layer the toggles act on.

        Test scenario:
            Clearing the pointer outright would refuse a toggle on a map that plainly has something to
            toggle, which is the opposite mistake.
        """
        pytest.importorskip("geoviews")
        interactive_map = self._map_with(2)
        try:
            first, second = interactive_map.layer_ids
            interactive_map._forget_layer(second)
            assert interactive_map._last_layer_id == first, (
                f"the toggles still follow {interactive_map._last_layer_id!r}"
            )
        finally:
            interactive_map.close()

    def test_forgetting_another_layer_leaves_the_pointer_alone(self):
        """Only the layer that was forgotten may move the pointer.

        Test scenario:
            Re-pointing on every forget would move the toggle off the layer the caller last added
            whenever an unrelated one was declined.
        """
        pytest.importorskip("geoviews")
        interactive_map = self._map_with(2)
        try:
            first, second = interactive_map.layer_ids
            interactive_map._forget_layer(first)
            assert interactive_map._last_layer_id == second, (
                f"forgetting {first!r} moved the toggle to "
                f"{interactive_map._last_layer_id!r}"
            )
        finally:
            interactive_map.close()
