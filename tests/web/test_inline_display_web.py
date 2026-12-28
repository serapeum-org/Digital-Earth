"""WebMap leaves a persistent, viewable representation in a saved/exported notebook (#559).

``ds.plot(var, backend="web")`` returns a ``WebMap`` whose inline display was the live MapLibre widget only:
``_repr_mimebundle_`` delegated to the widget, so ``application/vnd.jupyter.widget-view+json`` was the only rich
output and a saved/exported notebook (``nbconvert --execute``, ``mkdocs-jupyter`` with ``execute: false``) showed
nothing once the widget state was gone. ``_repr_mimebundle_`` now also carries a self-contained ``text/html``
fallback (the standalone map injected directly, under a per-map unique container id — an ``<iframe srcdoc>``
never initializes a remote-style map, #642), so a static export still renders the map while an interactive
front-end keeps rendering the live widget. Gated on the ``web`` extra.
"""

# ruff: noqa: E402
import pytest

pytest.importorskip("maplibre")

from digitalearth.web import WebMap
from digitalearth.web.client.page import PageWriter


def _bundle_data(bundle):
    """Return the mimebundle's data dict for both protocol forms.

    ``ipywidgets`` returns the ``(data, metadata)`` tuple form; an older hook returns a bare dict.
    """
    return bundle[0] if isinstance(bundle, tuple) else bundle


def test_repr_carries_a_static_html_fallback_for_export():
    """The repr adds a ``text/html`` fallback, so a saved/exported notebook still renders the map.

    Test scenario:
        A bare ``WebMap`` reprs to a bundle whose ``text/html`` is the self-contained MapLibre page injected
        directly (no ``<iframe srcdoc>``, which never initializes the map — #642) — the persistent output
        ``nbconvert``/mkdocs keeps, with no caller-side ``to_html``.
    """
    data = _bundle_data(WebMap(center=(0.0, 0.0), zoom=2)._repr_mimebundle_())
    assert "text/html" in data, "expected a static HTML fallback for export"
    html = data["text/html"]
    reason = "the fallback must inject the map directly: MapLibre never initializes a remote style in about:srcdoc"
    assert "<iframe" not in html, reason
    assert "srcdoc=" not in html, reason
    assert "maplibre" in html.lower(), (
        "the fallback must embed the actual MapLibre page"
    )


def test_every_inline_map_has_an_element_of_its_own():
    """Several maps in one exported notebook share a page, where two maps with one id draw over each other (#642).

    Test scenario:
        Two maps get two ids, and each script builds its map into its own.
    """
    import re

    cells = [_bundle_data(WebMap()._repr_mimebundle_())["text/html"] for _ in range(2)]
    ids = [
        re.findall(r'<div id="(digitalearth-map-[0-9a-f]+)"', cell) for cell in cells
    ]
    assert [len(found) for found in ids] == [1, 1]
    assert ids[0] != ids[1]
    for cell, (own,) in zip(cells, ids):
        assert f'DE.buildMap("{own}"' in cell


def test_repr_still_carries_the_live_widget_view():
    """The live widget-view survives, so an interactive session keeps the interactive map.

    Test scenario:
        The same repr still carries ``application/vnd.jupyter.widget-view+json`` alongside the HTML fallback, so a
        front-end with the widget manager prefers the live widget (ranked above ``text/html``).
    """
    data = _bundle_data(WebMap()._repr_mimebundle_())
    assert "application/vnd.jupyter.widget-view+json" in data
    assert "text/html" in data


def test_empty_map_repr_is_safe():
    """An undrawn map still reprs with a static fallback, so a freshly built map is always displayable.

    Test scenario:
        A ``WebMap`` with no layers produces a ``text/html`` fallback rather than raising or omitting it.
    """
    data = _bundle_data(WebMap()._repr_mimebundle_())
    assert "text/html" in data
    assert "<iframe" not in data["text/html"], (
        "the undrawn map injects directly too, not via an iframe"
    )


def test_repr_never_raises_when_the_fallback_fails(monkeypatch):
    """A failing HTML fallback must not break the repr; the live widget-view still carries the cell.

    Test scenario:
        ``to_html`` raising (e.g. an engine hiccup while serialising) leaves the widget-view intact and omits the
        fallback, instead of propagating out of the repr and blanking the cell.
    """

    def _boom(*args, **kwargs):
        raise RuntimeError("to_html exploded")

    monkeypatch.setattr(PageWriter, "cell", _boom)
    data = _bundle_data(WebMap()._repr_mimebundle_())
    assert "application/vnd.jupyter.widget-view+json" in data
    assert "text/html" not in data, "a failed fallback is omitted, not half-written"


class _FakeWidget:
    """A stand-in widget whose ``_repr_mimebundle_`` returns a scripted bundle and records its kwargs."""

    def __init__(self, bundle):
        self._bundle = bundle
        self.calls = []

    def _repr_mimebundle_(self, include=None, exclude=None):
        self.calls.append({"include": include, "exclude": exclude})
        return self._bundle


class _HooklessWidget:
    """A stand-in widget with no ``_repr_mimebundle_`` at all (the ``hook is None`` branch)."""


def test_repr_preserves_the_tuple_form_and_metadata(monkeypatch):
    """A ``(data, metadata)`` bundle keeps its metadata and gains the HTML fallback, still as a tuple.

    Test scenario:
        A widget whose hook returns the tuple protocol form is merged into without losing the metadata half, and
        the result stays a 2-tuple so Jupyter still receives the display metadata.
    """
    widget = _FakeWidget(({"application/x-demo": 1}, {"meta": "kept"}))
    monkeypatch.setattr(WebMap, "render", lambda self: widget)
    bundle = WebMap()._repr_mimebundle_()
    assert isinstance(bundle, tuple), "the tuple protocol form must be preserved"
    data, metadata = bundle
    assert metadata == {"meta": "kept"}, f"metadata dropped: {metadata}"
    assert data["application/x-demo"] == 1
    assert "text/html" in data


def test_repr_does_not_overwrite_an_existing_html_representation(monkeypatch):
    """When the widget already offers ``text/html``, the fallback leaves it untouched.

    Test scenario:
        A hook that already supplies ``text/html`` must win; the export fallback only fills a gap, never clobbers
        a richer representation the engine produced.
    """
    widget = _FakeWidget(
        {"text/html": "ENGINE-HTML", "application/vnd.jupyter.widget-view+json": {}}
    )
    monkeypatch.setattr(WebMap, "render", lambda self: widget)
    called = []
    monkeypatch.setattr(
        WebMap, "_export_fallback_html", lambda self: called.append(1) or "FALLBACK"
    )
    data = _bundle_data(WebMap()._repr_mimebundle_())
    assert data["text/html"] == "ENGINE-HTML", (
        "an existing text/html must not be overwritten"
    )
    assert called == [], (
        "the fallback must not even be built when text/html already exists"
    )


def test_repr_forwards_include_and_exclude_to_the_widget(monkeypatch):
    """``include``/``exclude`` are passed through to the widget's hook as keywords.

    Test scenario:
        Jupyter's mime negotiation reaches the underlying widget unchanged, so the map honours a front-end that
        asks for or excludes specific mime types.
    """
    widget = _FakeWidget({"application/vnd.jupyter.widget-view+json": {}})
    monkeypatch.setattr(WebMap, "render", lambda self: widget)
    WebMap()._repr_mimebundle_(include=["a"], exclude=["b"])
    assert widget.calls == [{"include": ["a"], "exclude": ["b"]}], (
        f"kwargs not forwarded: {widget.calls}"
    )


def test_repr_handles_a_widget_without_the_hook(monkeypatch):
    """A widget with no ``_repr_mimebundle_`` still yields a bundle carrying the HTML fallback.

    Test scenario:
        The ``hook is None`` branch starts from an empty bundle and the export fallback alone makes the cell
        displayable, rather than returning nothing.
    """
    monkeypatch.setattr(WebMap, "render", lambda self: _HooklessWidget())
    monkeypatch.setattr(
        WebMap, "_export_fallback_html", lambda self: "<iframe srcdoc='x'></iframe>"
    )
    data = _bundle_data(WebMap()._repr_mimebundle_())
    assert data == {"text/html": "<iframe srcdoc='x'></iframe>"}, (
        f"unexpected bundle: {data}"
    )


def test_export_fallback_html_is_a_piece_of_a_page():
    """It is put in a page that has a head and other maps already, and not in an ``<iframe srcdoc>`` (#642)."""
    fragment = WebMap(center=(0.0, 0.0), zoom=2)._export_fallback_html()
    for other in ("<!DOCTYPE", "<html", "<iframe", "srcdoc=", "<script src="):
        assert other not in fragment, other


def test_export_fallback_html_uses_the_configured_height():
    """The injected map is sized to the map's configured pixel height via the container style.

    Test scenario:
        A map built with ``height=321`` produces a container styled ``height:321px``, so the embedded map
        matches the widget's footprint.
    """
    fragment = WebMap(height=321)._export_fallback_html()
    assert "height:321px" in fragment, (
        f"configured height not applied: {fragment[:120]}"
    )


def test_export_fallback_html_defaults_height_when_unset():
    """A map with ``height=None`` falls back to a sensible default so the injected map is never zero-height.

    Test scenario:
        ``height=None`` (MapLibre's own default) yields ``height:500px`` in the container style rather than an
        empty or invalid length.
    """
    fragment = WebMap(height=None)._export_fallback_html()
    assert "height:500px" in fragment, f"default height not applied: {fragment[:120]}"


def test_export_fallback_html_propagates_missing_engine(monkeypatch):
    """Without the ``web`` extra, building the fallback raises ``ImportError`` (which the repr then swallows).

    Test scenario:
        ``to_html`` raising ``ImportError`` when maplibre is absent propagates out of ``_export_fallback_html`` —
        the contract the repr relies on to omit the fallback and keep only the widget-view.
    """

    def _no_engine(self, *args, **kwargs):
        raise ImportError("install digitalearth[web]")

    monkeypatch.setattr(PageWriter, "cell", _no_engine)
    web_map = WebMap()
    with pytest.raises(ImportError, match=r"digitalearth\[web\]"):
        web_map._export_fallback_html()


def test_repr_respects_exclude_and_include_for_the_fallback(monkeypatch):
    """The injected fallback honours Jupyter's ``exclude``/``include`` mime negotiation, like the widget hook.

    Test scenario:
        ``exclude=["text/html"]`` and a non-empty ``include`` that omits ``text/html`` both suppress the
        fallback; ``include`` naming ``text/html`` (or no hints) keeps it. The real fallback is stubbed so the
        test isolates the negotiation, not the HTML build.
    """
    widget = _FakeWidget({"application/vnd.jupyter.widget-view+json": {}})
    monkeypatch.setattr(WebMap, "render", lambda self: widget)
    monkeypatch.setattr(WebMap, "_export_fallback_html", lambda self: "FALLBACK")

    excluded = _bundle_data(WebMap()._repr_mimebundle_(exclude=["text/html"]))
    assert "text/html" not in excluded, "exclude must suppress the injected fallback"

    narrowed = _bundle_data(
        WebMap()._repr_mimebundle_(include=["application/vnd.jupyter.widget-view+json"])
    )
    assert "text/html" not in narrowed, (
        "a non-empty include that omits text/html must suppress it"
    )

    asked = _bundle_data(WebMap()._repr_mimebundle_(include=["text/html"]))
    assert asked.get("text/html") == "FALLBACK", (
        "include naming text/html must keep the fallback"
    )

    default = _bundle_data(WebMap()._repr_mimebundle_())
    assert default.get("text/html") == "FALLBACK", "no hints must keep the fallback"


def test_repr_keeps_a_tuple_even_when_metadata_is_none(monkeypatch):
    """A widget that returns the tuple form keeps that shape, so the repr round-trips the protocol faithfully.

    Test scenario:
        A hook returning ``(data, None)`` yields a tuple back (not a bare dict), preserving exactly what the
        widget declared while still carrying the injected fallback.
    """
    widget = _FakeWidget(({"application/vnd.jupyter.widget-view+json": {}}, None))
    monkeypatch.setattr(WebMap, "render", lambda self: widget)
    monkeypatch.setattr(WebMap, "_export_fallback_html", lambda self: "FALLBACK")
    bundle = WebMap()._repr_mimebundle_()
    assert isinstance(bundle, tuple), (
        "a tuple-returning widget must round-trip as a tuple"
    )
    data, metadata = bundle
    assert metadata is None
    assert data["text/html"] == "FALLBACK"


def test_repr_logs_a_swallowed_fallback_error(monkeypatch):
    """A failed fallback is logged at debug level, so a silently-blank export is at least discoverable.

    Test scenario:
        ``to_html`` raising leaves the widget-view intact and omits ``text/html`` (the repr never raises), and a
        debug log records the swallowed error rather than it vanishing with a bare ``pass``.
    """
    from loguru import logger

    records = []
    sink_id = logger.add(records.append, level="DEBUG")
    try:
        monkeypatch.setattr(
            PageWriter,
            "cell",
            lambda self, *a, **k: (_ for _ in ()).throw(RuntimeError("boom-xyz")),
        )
        data = _bundle_data(WebMap()._repr_mimebundle_())
    finally:
        logger.remove(sink_id)
    assert "text/html" not in data, "a failed fallback is still omitted"
    assert any("boom-xyz" in str(record) for record in records), (
        "the swallowed fallback error must be logged, not discarded silently"
    )


def test_temporal_map_repr_falls_back_to_a_single_frame():
    """A temporal map still gets a viewable export fallback — a single-frame snapshot, not the live slider.

    Test scenario:
        A ``timeslider`` map's live view is the slider composite (a ``VBox``, not a bare ``MapWidget``), but its
        export fallback embeds only the bare map: the directly-injected document carries the map and carries no
        slider control, since an interactive time-slider cannot survive a kernel-less export.
    """
    import geopandas as gpd
    from maplibre.ipywidget import MapWidget
    from shapely.geometry import Polygon

    geoms = [Polygon([(i, 0), (i + 1, 0), (i + 1, 1)]) for i in range(6)]
    gdf = gpd.GeoDataFrame(
        {"time": [2000, 2000, 2010, 2010, 2020, 2020], "pop": range(6)},
        geometry=geoms,
        crs=4326,
    )
    m = WebMap().timeslider(gdf, kdim="time", column="pop")
    assert m._temporal_times() == [2000, 2010, 2020], (
        "fixture must be a genuinely temporal map"
    )
    assert not isinstance(m.render(), MapWidget), (
        "a temporal map's live view is the slider composite, not a bare MapWidget"
    )
    data = _bundle_data(m._repr_mimebundle_())
    assert "text/html" in data, (
        "a temporal map must still leave a viewable export fallback"
    )
    _, _, inner = data["text/html"].partition("DE.buildMap(")
    assert '"addLayer"' in inner, "the static fallback must embed the map itself"
    assert "slider" not in inner.lower(), (
        "the static export is a single frame: the interactive time-slider is not carried into a kernel-less export"
    )


def test_repr_degrades_a_malformed_hook_return(monkeypatch):
    """A hook returning neither a dict nor a 2-tuple degrades to the fallback instead of raising from the repr.

    Test scenario:
        A widget whose ``_repr_mimebundle_`` returns a 1-tuple (a contract violation) does not crash the repr on
        the unpack; the bundle degrades to just the export fallback, upholding "a successful render must repr".
    """
    widget = _FakeWidget(("only-one-element",))
    monkeypatch.setattr(WebMap, "render", lambda self: widget)
    monkeypatch.setattr(WebMap, "_export_fallback_html", lambda self: "FB")
    data = _bundle_data(WebMap()._repr_mimebundle_())
    assert data == {"text/html": "FB"}, (
        f"a malformed hook return must degrade, not raise: {data}"
    )


class TestWhatAnExportedNotebookKeeps:
    """`nbconvert` stores what every live widget told of itself, also of one that nobody sees."""

    @pytest.fixture
    def opened(self, monkeypatch):
        """Count the widgets that tell the notebook of themselves.

        Returns:
            Their class names, as they are made.
        """
        from ipywidgets import Widget

        names = []
        told = Widget.open
        monkeypatch.setattr(
            Widget, "open", lambda self: (names.append(type(self).__name__), told(self))
        )
        return names

    @pytest.fixture
    def web_map(self):
        """Return a map of one point."""
        import geopandas as gpd
        from shapely.geometry import Point

        return WebMap().points(gpd.GeoDataFrame(geometry=[Point(8, 50)], crs=4326))

    def test_a_static_map_makes_no_widget(self, web_map, opened):
        """And its page is far smaller than the script of one."""
        web_map._inline = "static"
        page = web_map._repr_mimebundle_()["text/html"]
        assert opened == []
        assert len(page) < 200_000

    def test_a_static_layout_makes_none_either(self, web_map, opened):
        """Maps side by side are shown the same way."""
        from digitalearth.web import panels

        web_map._inline = "static"
        page = panels(web_map, web_map)._repr_mimebundle_()["text/html"]
        assert opened == []
        assert page.count("DE.buildMap(") == 2

    def test_a_live_map_makes_one(self, web_map, opened):
        """The page beside it is written without a second."""
        web_map._inline = "widget"
        assert "text/html" in _bundle_data(web_map._repr_mimebundle_())
        assert opened.count("LiveMap") == 1

    def test_saving_makes_none(self, web_map, opened, tmp_path):
        """A file is no reason to tell the notebook anything."""
        web_map.save(tmp_path / "m.html")
        assert web_map.to_html()
        assert opened == []
