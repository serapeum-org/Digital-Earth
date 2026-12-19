"""PMTiles vector-archive sources on the web tier.

A PMTiles archive is a single, range-readable file that serves vector tiles without a `{z}/{x}/{y}` tile
server. MapLibre reaches it through a `pmtiles://` URL once the `pmtiles` protocol is registered on the client.
`VectorTileSource(url="pmtiles://...")` already emits the right `vector` source, and both the live widget and a
single-map `to_html()` register the protocol through the bundled py-maplibregl runtime. The lean multi-panel
export (`HtmlDocument`, used by swipe / minimap / measure / grid pages) ships its own small runtime instead, so
it must inject the `pmtiles` library and an `addProtocol("pmtiles", ...)` call — and only when a panel actually
uses one, mirroring how deck.gl / mapbox-gl-draw are loaded on demand.

Lives under ``tests/web/``, which the ``test-web`` pixi task runs in the ``web`` environment; without MapLibre
the whole module skips.
"""

import json

import pytest

from digitalearth.web import VectorTileSource
from digitalearth.web.output.htmldoc import HtmlDocument, MapPanel

#: A roads PMTiles archive, addressed with the ``pmtiles://`` scheme MapLibre reads through the protocol.
ROADS_PMTILES = "pmtiles://https://example.org/roads.pmtiles"

#: A plain MVT template, for the control case where no PMTiles protocol should be injected.
ROADS_MVT = "https://tiles.example.org/{z}/{x}/{y}.pbf"


@pytest.fixture(autouse=True)
def _need_engine():
    """Skip the module when the web extra is absent."""
    pytest.importorskip("maplibre")


def _doc_with_source(source: dict) -> HtmlDocument:
    """Build a one-panel `HtmlDocument` whose only call wires `source` as the ``roads`` source.

    Args:
        source: The MapLibre source dict the panel's `addSource` call carries.

    Returns:
        A fully-formed document ready to `render()`.
    """
    data = {"mapOptions": {}, "calls": [["addSource", ["roads", source]]]}
    return HtmlDocument(
        panels=(MapPanel("de-map", data),),
        body_html='<div id="de-map"></div>',
        bootstrap_js=f'window.DE.buildMap("de-map",{json.dumps(data)});',
        feature_js=False,
    )


class TestThePmtilesSourceDict:
    """A ``pmtiles://`` URL rides the existing ``vector`` source via ``url=``."""

    def test_the_url_source_names_the_archive(self):
        """`VectorTileSource(url="pmtiles://...")` emits a `vector` source carrying the archive URL."""
        assert VectorTileSource(url=ROADS_PMTILES).to_source() == {
            "type": "vector",
            "url": ROADS_PMTILES,
        }


class TestTheMultiPanelExportRegistersTheProtocol:
    """`HtmlDocument.render` injects the pmtiles library + protocol registration only when a panel uses one."""

    def test_a_pmtiles_panel_registers_the_protocol(self):
        """A panel with a `pmtiles://` source renders a page that loads the lib and registers the protocol."""
        html = _doc_with_source({"type": "vector", "url": ROADS_PMTILES}).render()
        assert "/pmtiles@" in html  # the pinned CDN library
        assert 'addProtocol("pmtiles"' in html

    def test_the_protocol_is_registered_before_the_maps_build(self):
        """The `addProtocol` call precedes the bootstrap, so the protocol exists when a map adds the source."""
        html = _doc_with_source({"type": "vector", "url": ROADS_PMTILES}).render()
        assert html.index('addProtocol("pmtiles"') < html.index("DE.buildMap")

    def test_a_plain_panel_does_not_pull_in_pmtiles(self):
        """A panel with a plain MVT template renders no pmtiles library or protocol registration."""
        html = _doc_with_source({"type": "vector", "tiles": [ROADS_MVT]}).render()
        assert "/pmtiles@" not in html
        assert 'addProtocol("pmtiles"' not in html
