"""OpenFreeMap keyless vector basemap styles in the web tier's style resolver.

`_resolve_style` maps a short alias to a basemap style URL. CartoCDN aliases (`dark`/`light`/…) resolve to
CartoCDN vector styles; this adds OpenFreeMap's keyless vector styles under an `openfreemap:<name>` alias, while
leaving full URLs, `.json` paths and non-string style dicts untouched.

Lives under ``tests/web/``; the resolver itself needs no MapLibre, so this module does not import the engine.
"""

from digitalearth.web.core.base import _resolve_style


class TestOpenFreeMapAliases:
    """`openfreemap:<name>` resolves to the keyless OpenFreeMap style URL."""

    def test_liberty_resolves_to_the_openfreemap_style_url(self):
        """`openfreemap:liberty` becomes the OpenFreeMap Liberty style URL."""
        assert (
            _resolve_style("openfreemap:liberty")
            == "https://tiles.openfreemap.org/styles/liberty"
        )

    def test_bright_and_positron_resolve_too(self):
        """The other two OpenFreeMap styles resolve the same way."""
        assert (
            _resolve_style("openfreemap:bright")
            == "https://tiles.openfreemap.org/styles/bright"
        )
        assert (
            _resolve_style("openfreemap:positron")
            == "https://tiles.openfreemap.org/styles/positron"
        )


class TestTheExistingResolutionIsUnchanged:
    """CartoCDN aliases and passthroughs behave exactly as before."""

    def test_a_carto_alias_still_resolves_to_cartocdn(self):
        """`dark` still becomes the CartoCDN dark-matter style URL."""
        assert (
            _resolve_style("dark")
            == "https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json"
        )

    def test_a_full_url_passes_through(self):
        """A full style URL is returned untouched."""
        assert (
            _resolve_style("https://example.org/style.json")
            == "https://example.org/style.json"
        )

    def test_a_non_string_style_dict_passes_through(self):
        """A MapLibre style dict is returned untouched."""
        style = {"version": 8, "sources": {}, "layers": []}
        assert _resolve_style(style) is style
