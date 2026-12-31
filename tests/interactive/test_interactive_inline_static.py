"""#634 — the interactive tier's ``inline='static'`` self-contained render mode.

Mirrors the web tier's ``inline=`` (#583): ``'static'`` renders a self-contained HTML page (the same path
``.save()`` uses) so a saved/exported notebook cell renders without a live kernel, while the default stays the
live-widget path.
"""

import re

import pytest

pytest.importorskip("holoviews")

import holoviews as hv  # noqa: E402

import digitalearth  # noqa: E402
from digitalearth.interactive import InteractiveMap  # noqa: E402

#: The BokehJS CDN ``<script>`` URL a self-contained page embeds. Matched as a full path (not a bare-host
#: substring) so the assertion pins a real script reference — and so it does not read as a weak
#: host-in-string URL check (CodeQL py/incomplete-url-substring-sanitization).
_BOKEH_CDN_SCRIPT = re.compile(r"cdn\.bokeh\.org/bokeh/release/bokeh-[\d.]+\.min\.js")


@pytest.fixture(autouse=True)
def _restore_options():
    """Isolate each test: load the bokeh backend (as a live session does) and reset package options after.

    The tier's ``_repr_mimebundle_`` restores ``holoviews.Store.current_backend`` to whatever it was before
    the call; in a bare test process that default is the *unloaded* ``matplotlib``, so without pinning bokeh a
    repr test would leave the next test's build on an unloaded backend. A real interactive notebook always has
    bokeh loaded, so loading it here makes the tests order-independent and faithful to real use.
    """
    import holoviews as hv

    hv.extension("bokeh")
    yield
    from digitalearth.base.options import _reset_options

    _reset_options()


def _map_with_layer(inline=None):
    """A minimal non-empty interactive map, optionally with a per-instance inline override."""
    return InteractiveMap(inline=inline).add_layer(hv.Points([(0, 0), (1, 1), (2, 0)]))


class TestResolveInlineMode:
    """``_resolve_inline_mode`` maps the per-instance override / package option to widget or static."""

    def test_static_when_set_per_instance(self):
        """A per-instance ``inline="static"`` resolves to ``"static"``."""
        assert _map_with_layer(inline="static")._resolve_inline_mode() == "static"

    def test_defaults_to_widget(self):
        """Unset (option default ``"auto"``) keeps today's live-widget behaviour."""
        assert _map_with_layer()._resolve_inline_mode() == "widget"

    def test_reads_the_package_option_when_unset(self):
        """With no per-instance override, the ``interactive.inline`` option decides the mode."""
        digitalearth.set_option("interactive.inline", "static")
        assert _map_with_layer()._resolve_inline_mode() == "static"

    def test_rejects_an_invalid_per_instance_value(self):
        """An ``inline=`` the vocabulary does not include is refused at construction."""
        with pytest.raises(ValueError, match="inline"):
            InteractiveMap(inline="nonsense")


class TestStaticRepr:
    """In static mode ``_repr_mimebundle_`` returns a self-contained HTML bundle (#634 DoD)."""

    def test_static_repr_is_self_contained_html_with_cdn_bokeh(self):
        """``inline="static"`` yields a ``text/html`` payload carrying a real ``cdn.bokeh.org`` BokehJS ref."""
        bundle = _map_with_layer(inline="static")._repr_mimebundle_()
        data = bundle[0] if isinstance(bundle, tuple) else bundle
        assert "text/html" in data, "static mode must emit a text/html payload"
        html = data["text/html"]
        assert _BOKEH_CDN_SCRIPT.search(html), (
            "the static bundle must embed a BokehJS CDN script, not a comm handshake"
        )
        assert len(html) > 1000, (
            "the static bundle must be a full page, not an empty fragment"
        )

    def test_static_repr_is_an_iframe_srcdoc_so_scripts_execute(self):
        """#644: the static payload must be an ``<iframe srcdoc>``, not a bare standalone document.

        A notebook inserts a cell's ``text/html`` via innerHTML, and a ``<script>`` inserted that way never
        runs (DOM spec) — so a full document pasted in renders blank. Wrapping it in an iframe whose ``srcdoc``
        holds the escaped document makes the iframe parse it as its own page and run the scripts.
        """
        bundle = _map_with_layer(inline="static")._repr_mimebundle_()
        data = bundle[0] if isinstance(bundle, tuple) else bundle
        html = data["text/html"]
        assert html.lstrip().startswith("<iframe"), (
            f"static payload must be an iframe wrapper: {html[:60]!r}"
        )
        assert "srcdoc=" in html, (
            "the iframe must carry the document in a srcdoc attribute"
        )
        assert not html.lstrip().startswith("<!DOCTYPE"), (
            "payload must not be a bare standalone document"
        )
        # the standalone bokeh document lives inside srcdoc, HTML-escaped so the outer parser keeps it intact.
        assert "&lt;!DOCTYPE html&gt;" in html, (
            "the escaped standalone document must be inside the srcdoc"
        )
        assert _BOKEH_CDN_SCRIPT.search(html), (
            "the embedded document must still reference the BokehJS CDN"
        )

    def test_static_iframe_is_sized_to_the_map_plus_toolbar_headroom(self):
        """#644 review L1: the iframe carries the map's width and height plus the room the toolbar needs."""
        from digitalearth.interactive.core.base import (
            _IFRAME_SIDE_HEADROOM,
            _IFRAME_TOOLBAR_HEADROOM,
        )

        m = InteractiveMap(width=321, height=234, inline="static").add_layer(
            hv.Points([(0, 0), (1, 1)])
        )
        html = m._repr_mimebundle_()[0]["text/html"]
        assert f'width="{321 + _IFRAME_SIDE_HEADROOM}"' in html, (
            "the iframe width must be the map width plus the margin of the page in it"
        )
        assert f'height="{234 + _IFRAME_TOOLBAR_HEADROOM}"' in html, (
            "the iframe height must be the map height plus the toolbar headroom"
        )

    def test_static_iframe_sandbox_is_allow_scripts_only(self):
        """#644 review M1: the iframe sandbox is ``allow-scripts`` alone, never ``allow-same-origin``.

        ``ops/browser.py`` embeds the same standalone backend pages (incl. interactive/Bokeh) with
        ``allow-scripts`` alone and documents that the two tokens together let the framed document remove its
        own sandbox; a script reaches its own iframe DOM regardless of the origin sandbox, so
        ``allow-same-origin`` is both unnecessary and a regression on that convention.
        """
        html = _map_with_layer(inline="static")._repr_mimebundle_()[0]["text/html"]
        assert 'sandbox="allow-scripts"' in html, (
            "the iframe must be sandboxed to allow-scripts"
        )
        assert "allow-same-origin" not in html, (
            "allow-same-origin lets the frame escape its sandbox"
        )

    def test_quickmap_interactive_inline_static_end_to_end(self, dataset):
        """quickmap(backend="interactive", inline="static") passes the gate, plumbs inline, renders static."""
        scene = digitalearth.quickmap(dataset, backend="interactive", inline="static")
        assert scene._resolve_inline_mode() == "static"
        bundle = scene._repr_mimebundle_()
        data = bundle[0] if isinstance(bundle, tuple) else bundle
        assert _BOKEH_CDN_SCRIPT.search(data["text/html"])
