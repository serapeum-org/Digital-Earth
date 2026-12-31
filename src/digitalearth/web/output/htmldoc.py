"""HtmlDocument — Digital-Earth's own standalone-HTML export for the web tier (WB-13/17/20).

py-maplibregl's own ``to_html`` renders through a sealed bundle that hardcodes one container id,
never exposes the map object, and keeps maplibre-gl internal — so a split/swipe export, a synced
minimap, and a live measure readout are all impossible through it. This module emits our **own**
page instead: it loads maplibre-gl from a CDN, ships our small runtime (:mod:`srcjs/de_maplibre.js`)
that rebuilds each map from the very ``{mapOptions, calls}`` state ``to_dict()`` records — against a
container we own and exposed on ``window.DE.maps`` — and wires a cross-map feature on top
(:mod:`srcjs/de_features.js`).

The document is a value object: a tuple of :class:`MapPanel` (a container id and that map's serialized
state) plus the feature markup and the bootstrap that builds the maps and starts the feature. The
builders that produce one — :meth:`HtmlDocument.swipe` today — live here so the feature's HTML, its
bootstrap and its panels are described in one place.

The maplibre-gl version is pinned to the one py-maplibregl's own template references, so a page
exported this way loads the same library the widget path does.

A document is written in one of two ways. :meth:`HtmlDocument.render` gives a page of its own, and
:meth:`HtmlDocument.render_cell` a piece of a page that several share, such as an exported notebook,
where each library may be loaded once only.
"""

from __future__ import annotations

import html
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

#: The maplibre-gl version py-maplibregl's template references; pinned so both export paths agree.
MAPLIBRE_VERSION = "5.3.0"
_MAPLIBRE_JS = f"https://unpkg.com/maplibre-gl@{MAPLIBRE_VERSION}/dist/maplibre-gl.js"
_MAPLIBRE_CSS = f"https://unpkg.com/maplibre-gl@{MAPLIBRE_VERSION}/dist/maplibre-gl.css"

#: mapbox-gl-draw, loaded only when a page needs a draw control (the measure readout, or a map that
#: recorded ``addMapboxDraw``). Pinned, and the version py-maplibregl uses for its own draw control.
MAPBOX_DRAW_VERSION = "1.4.3"
_DRAW_JS = f"https://unpkg.com/@mapbox/mapbox-gl-draw@{MAPBOX_DRAW_VERSION}/dist/mapbox-gl-draw.js"
_DRAW_CSS = f"https://unpkg.com/@mapbox/mapbox-gl-draw@{MAPBOX_DRAW_VERSION}/dist/mapbox-gl-draw.css"

#: deck.gl, loaded only when a map recorded a deck.gl overlay (``addDeckOverlay``) — the big-data GPU
#: layers. The standalone bundle carries the layer classes and ``MapboxOverlay`` (to draw them over
#: the map) but **not** the separate ``@deck.gl/json`` converter, so the runtime builds each ``@@type``
#: layer directly from its class rather than through a ``JSONConverter`` (see ``de_maplibre.js``).
DECK_VERSION = "9.0.38"
_DECK_JS = f"https://unpkg.com/deck.gl@{DECK_VERSION}/dist.min.js"
#: deck.gl's own reader of its JSON layers. A saved page resolves the simple accessors the tier writes and needs no
#: more; a notebook also takes layers a caller wrote, which may use the whole language.
_DECK_JSON_JS = f"https://unpkg.com/@deck.gl/json@{DECK_VERSION}/dist.min.js"

#: The ``pmtiles`` client library — loaded only when a panel reads a ``pmtiles://`` source, to register the
#: protocol MapLibre needs for a PMTiles archive. (Only the page py-maplibregl writes for a single map registers it by
#: itself.)
PMTILES_VERSION = "4.3.0"
#: deck.gl asks this library for the shape of an H3 cell, and does not bundle it.
H3_VERSION = "4.1.0"
_H3_JS = f"https://unpkg.com/h3-js@{H3_VERSION}/dist/h3-js.umd.js"
_PMTILES_JS = f"https://unpkg.com/pmtiles@{PMTILES_VERSION}/dist/pmtiles.js"

#: The scheme a PMTiles archive source names, used both to detect it in a panel and as the protocol to register.
_PMTILES_SCHEME = "pmtiles://"

#: The reader of Cloud Optimized GeoTIFFs, loaded only when a panel reads a `cog://` source.
COG_VERSION = "0.10.0"
_COG_JS = (
    f"https://unpkg.com/@geomatico/maplibre-cog-protocol@{COG_VERSION}/dist/index.js"
)
_COG_SCHEME = "cog://"

#: The scripts every map drawn by the tier runs, in a notebook or on a page, in the order they are loaded.
RUNTIME_SCRIPTS = (
    "de_maplibre.js",
    "de_columns.js",
    "de_behaviors.js",
    "de_cog.js",
    "de_filters.js",
    "de_select.js",
    "de_layers.js",
    "de_charts.js",
    "de_blend.js",
    "de_splats.js",
    "de_linked.js",
    "de_layout.js",
)

_SRCJS = Path(__file__).parent / "srcjs"


def libraries() -> dict[str, dict[str, str]]:
    """Return where each library is loaded from, for the scripts that load them when a map needs them.

    Returns:
        By name, the address of its `script`, and of its `style` when it has one.

    Examples:
        - Which of them come with a style:
            ```python
            >>> from digitalearth.web.output.htmldoc import libraries
            >>> [name for name, held in libraries().items() if "style" in held]
            ['maplibre', 'draw']

            ```
    """
    return {
        "maplibre": {"script": _MAPLIBRE_JS, "style": _MAPLIBRE_CSS},
        "h3": {"script": _H3_JS},
        "deck": {"script": _DECK_JS},
        "deckJson": {"script": _DECK_JSON_JS},
        "draw": {"script": _DRAW_JS, "style": _DRAW_CSS},
        "pmtiles": {"script": _PMTILES_JS},
        "cog": {"script": _COG_JS},
    }


# Assets are cached for the life of the process. They are immutable in a built wheel; a developer
# editing srcjs/*.js in a long-lived process (a running notebook kernel) will not see the change
# without a restart — acceptable for shipped runtime assets, noted so it is not mistaken for a bug.
@cache
def _asset(name: str) -> str:
    """Return the text of a shipped ``srcjs`` asset (cached for the process).

    Args:
        name: The file name under ``web/output/srcjs`` (e.g. ``"de_maplibre.js"``).

    Returns:
        The file's text.
    """
    return (_SRCJS / name).read_text(encoding="utf-8")


def _embed_json(data: Mapping[str, Any] | None) -> str:
    """Serialize ``data`` to JSON safe to embed inline inside a ``<script>`` block.

    ``json.dumps`` does not escape ``<`` / ``>`` / ``&``, so a serialized string containing
    ``</script>`` (an attribution, a basemap provider, a GeoJSON feature property, an ``InfoBox``
    legend) would terminate the ``<script>`` element early and turn the rest of the page into live
    markup — a page break on benign data, a stored-XSS vector when the data is third-party. The three
    characters are escaped to their ``\\uXXXX`` forms, which a JS string/object literal reads back as
    the original character, so the data is preserved while the raw ``</script>`` never appears in the
    HTML source. (U+2028 / U+2029 are already safe: ``json.dumps`` defaults to ``ensure_ascii=True``.)

    Args:
        data: The ``{mapOptions, calls}`` dict (or any JSON-serialisable value) to embed.

    Returns:
        A JSON string with ``<`` / ``>`` / ``&`` unicode-escaped.
    """
    return (
        json.dumps(data)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )


@dataclass(frozen=True)
class MapPanel:
    """One map in an :class:`HtmlDocument`: the container it draws into and its serialized state.

    Args:
        container_id: The ``id`` of the ``<div>`` the map is built into — unique within the page.
        data: The map's ``{mapOptions, calls}`` dict, as ``MapWidget.to_dict()`` returns it, which
            the runtime replays to rebuild the map.
    """

    container_id: str
    data: dict


@dataclass(frozen=True)
class HtmlDocument:
    """A standalone HTML page hosting one or more maps plus a cross-map feature.

    Args:
        panels: The maps to build, each a :class:`MapPanel`.
        body_html: The container markup placed in ``<body>`` (the feature's wrapper and map divs).
        bootstrap_js: The script that builds every panel (``DE.buildMap``) and starts the feature
            once the maps are ready.
        feature_js: ``True`` when the page needs ``de_features.js`` (a cross-map feature); ``False``
            for a plain single-map page that needs only the runtime.
        needs_draw: ``True`` when the page needs mapbox-gl-draw on it (the measure document, WB-17);
            the draw library is loaded from the CDN only then, not on every page.
    """

    panels: tuple[MapPanel, ...]
    body_html: str
    bootstrap_js: str
    feature_js: bool
    needs_draw: bool = False

    @classmethod
    def swipe(
        cls,
        before: dict,
        after: dict,
        *,
        height: int = 600,
        animations: Sequence[Mapping[str, Any] | None] = (None, None),
        named: str = "de",
    ) -> HtmlDocument:
        """Build the document for a WB-13 swipe between two maps.

        The two maps are overlaid in one wrapper; the runtime keeps their cameras in sync and the
        feature clips the "after" map to the right of a draggable divider.

        Args:
            before: The left/under map's ``to_dict()`` state (shows on the left of the divider).
            after: The right/over map's ``to_dict()`` state (clipped to the right of the divider).
            height: The map height in CSS pixels.
            animations: What the two maps play by themselves, or ``None``.
            named: What the ids on the page start with, so that several of them can share one.

        Returns:
            The :class:`HtmlDocument` for the swipe page.
        """
        wrap, left, right = (
            f"{named}-{part}" for part in ("swipe", "map-before", "map-after")
        )
        body = (
            f'<div id="{wrap}" class="de-swipe-wrap" style="height:{int(height)}px">'
            f'<div id="{left}" class="de-swipe-map"></div>'
            f'<div id="{right}" class="de-swipe-map"></div>'
            f"</div>"
        )
        played = [
            f"window.DE.startAnimation(window.DE.maps[{json.dumps(each)}],{_embed_json(animation)});"
            for each, animation in zip((left, right), animations)
            if animation
        ]
        bootstrap = (
            "(function(){var ready=0;function go(){if(++ready===2){"
            f'window.DE.swipe("{wrap}","{left}","{right}");{"".join(played)}}}}}'
            f'window.DE.buildMap("{left}",{_embed_json(before)},go);'
            f'window.DE.buildMap("{right}",{_embed_json(after)},go);'
            "})();"
        )
        return cls(
            panels=(MapPanel(left, before), MapPanel(right, after)),
            body_html=body,
            bootstrap_js=bootstrap,
            feature_js=True,
        )

    @classmethod
    def side_by_side(
        cls,
        states: Sequence[dict],
        animations: Sequence[Mapping[str, Any] | None],
        *,
        cols: int,
        height: int = 600,
        group: str | None = None,
        named: str = "de",
    ) -> HtmlDocument:
        """Build the document for maps laid out in a grid.

        Args:
            states: Each map's ``to_dict()`` state, in reading order.
            animations: What each map plays by itself, or ``None``.
            cols: How many maps are in a row.
            height: The height of each map in CSS pixels.
            group: The name under which the maps' cameras are linked; ``None`` lets each move on its own.
            named: What the ids on the page start with, so that several of them can share one.

        Returns:
            The :class:`HtmlDocument` for the page.
        """
        panels = tuple(
            MapPanel(f"{named}-map-{index}", state)
            for index, state in enumerate(states)
        )
        boxes = "".join(
            f'<div class="de-panel" style="height:{int(height)}px">'
            f'<div id="{panel.container_id}" style="width:100%;height:100%"></div></div>'
            for panel in panels
        )
        links = [
            f"window.DE.calls.linkCamera(m,{json.dumps(group)},{json.dumps(index == 0)});"
            if group
            else ""
            for index in range(len(panels))
        ]
        builds = "".join(
            f'window.DE.buildMap("{panel.container_id}",{_embed_json(panel.data)},function(m){{'
            f"{link}window.DE.startAnimation(m,{_embed_json(animation)});}});"
            for panel, link, animation in zip(panels, links, animations)
        )
        columns = f"grid-template-columns:repeat({int(cols)},minmax(0,1fr))"
        return cls(
            panels=panels,
            body_html=f'<div class="de-panels" style="{columns}">{boxes}</div>',
            bootstrap_js=builds,
            feature_js=False,
        )

    @classmethod
    def minimap(
        cls,
        main: dict,
        overview: dict,
        *,
        height: int = 600,
        mini_size: tuple[int, int] = (200, 150),
    ) -> HtmlDocument:
        """Build the document for a WB-20 minimap: a main map with a synced overview inset.

        The overview map follows the main map at a lower zoom and draws a rectangle of the main
        map's current view; clicking it recentres the main map.

        Args:
            main: The main map's ``to_dict()`` state (fills the page).
            overview: The overview map's ``to_dict()`` state (the small inset — usually a basemap).
            height: The main map height in CSS pixels.
            mini_size: ``(width, height)`` of the overview inset, in CSS pixels.

        Returns:
            The :class:`HtmlDocument` for the minimap page.
        """
        wrap, main_id, mini_id = "de-minimap-wrap", "de-map-main", "de-minimap"
        mini_w, mini_h = mini_size
        body = (
            f'<div id="{wrap}" class="de-minimap-wrap" style="height:{int(height)}px">'
            f'<div id="{main_id}" class="de-minimap-main"></div>'
            f'<div id="{mini_id}" class="de-minimap" '
            f'style="width:{int(mini_w)}px;height:{int(mini_h)}px"></div>'
            f"</div>"
        )
        bootstrap = (
            "(function(){var ready=0;function go(){if(++ready===2){"
            f'window.DE.minimap("{main_id}","{mini_id}");}}}}'
            f'window.DE.buildMap("{main_id}",{_embed_json(main)},go);'
            f'window.DE.buildMap("{mini_id}",{_embed_json(overview)},go);'
            "})();"
        )
        return cls(
            panels=(MapPanel(main_id, main), MapPanel(mini_id, overview)),
            body_html=body,
            bootstrap_js=bootstrap,
            feature_js=True,
        )

    @classmethod
    def measure(
        cls,
        main: dict,
        *,
        height: int = 600,
        distance: bool = True,
        area: bool = True,
    ) -> HtmlDocument:
        """Build the document for a WB-17 live measure readout.

        The page adds a mapbox-gl-draw control to the map; on every draw change the feature computes
        the drawn line's length and/or polygon's area and writes it into an on-map readout. This is a
        convenience readout — the authoritative geodesic measure is still ``WebMap.drawn_features()``
        handing the geometry to pyramids.

        Args:
            main: The map's ``to_dict()`` state (the map measured on).
            height: The map height in CSS pixels.
            distance: Offer the line tool and show the drawn length.
            area: Offer the polygon tool and show the drawn area.

        Returns:
            The :class:`HtmlDocument` for the measure page.

        Raises:
            ValueError: If ``main`` already carries a draw control (``measure()`` was called on the
                map before exporting). The live readout adds its own draw control, so a map that
                already has one would end up with two; pass the map plain instead.
        """
        if any(call and call[0] == "addMapboxDraw" for call in main.get("calls", [])):
            raise ValueError(
                "measure(): the map already has a draw control (measure() was called on it) — pass "
                "the map without calling measure(); the live readout adds its own draw control"
            )
        wrap, main_id, readout = (
            "de-measure-wrap",
            "de-map-measure",
            "de-measure-readout",
        )
        body = (
            f'<div id="{wrap}" class="de-measure-wrap" style="height:{int(height)}px">'
            f'<div id="{main_id}" class="de-measure-map"></div>'
            f'<div id="{readout}" class="de-measure-readout"></div>'
            f"</div>"
        )
        opts = json.dumps({"distance": bool(distance), "area": bool(area)})
        bootstrap = (
            f'window.DE.buildMap("{main_id}",{_embed_json(main)},function(){{'
            f'window.DE.measure("{main_id}","{readout}",{opts});}});'
        )
        return cls(
            panels=(MapPanel(main_id, main),),
            body_html=body,
            bootstrap_js=bootstrap,
            feature_js=True,
            needs_draw=True,
        )

    @classmethod
    def single(
        cls,
        main: dict,
        animation: Mapping[str, Any] | None = None,
        *,
        height: int = 600,
        container_id: str = "de-map",
        style: str | None = None,
    ) -> HtmlDocument:
        """Build the document for one map drawn by the tier's own runtime.

        The map is built into one container; once the style has loaded and the calls have replayed, the
        runtime's `DE.startAnimation` drives the embedded `animation`, when there is one: the
        `requestAnimationFrame` trips clock (sweeping each `deck_trips` layer's `currentTime`) and/or the camera
        tour (easing through its keyframes). Unlike the cross-map features (swipe / minimap / measure) the
        animation lives entirely in ``de_maplibre.js``, so this page needs no ``de_features.js``; deck.gl is
        loaded on demand when the map records a deck overlay, as for any page.

        Args:
            main: The map's ``to_dict()`` state (``{mapOptions, calls}``).
            animation: The animation spec from
                :meth:`~digitalearth.web.core.base.WebMapBase._animation_spec` —
                `{"trips": [...], "camera": {...} | None}` — or `None` for a map that plays nothing.
            height: The map height in CSS pixels.
            container_id: The id of the map's own ``<div>`` (and the stem of its wrapper's id). Defaults to a
                fixed id, which is fine for a standalone one-map page; the inline-export fallback passes a
                per-map unique id so several maps on one exported page do not collide (#642).
            style: CSS for the map's box, in place of `height`, as py-maplibregl's page takes it.

        Returns:
            The :class:`HtmlDocument` for the page.
        """
        main_id = container_id
        wrap = f"{container_id}-wrap"
        box = html.escape(style or f"height:{int(height)}px")
        body = (
            f'<div id="{wrap}" class="de-animated-wrap" style="{box}">'
            f'<div id="{main_id}" style="width:100%;height:100%"></div>'
            f"</div>"
        )
        bootstrap = (
            f'window.DE.buildMap("{main_id}",{_embed_json(main)},function(m){{'
            f"window.DE.startAnimation(m,{_embed_json(animation)});}});"
        )
        return cls(
            panels=(MapPanel(main_id, main),),
            body_html=body,
            bootstrap_js=bootstrap,
            feature_js=False,
        )

    def _panels_record(self, *names: str) -> bool:
        """Return ``True`` if any panel's serialized ``calls`` records one of ``names``.

        The CDN libraries are loaded on demand: a page gets deck.gl only when a map actually draws a
        deck.gl overlay, and mapbox-gl-draw only when a map has a draw control — read off the calls
        the maps recorded, so the libraries track the content rather than being loaded on every page.

        Args:
            *names: Call method names to look for (e.g. ``"addDeckOverlay"``).

        Returns:
            Whether any panel records a matching call.
        """
        wanted = set(names)
        return any(
            call and call[0] in wanted
            for panel in self.panels
            for call in panel.data.get("calls", [])
        )

    def _reads(self, scheme: str) -> bool:
        """Return ``True`` if any panel reads a source whose address starts with ``scheme``.

        The page py-maplibregl writes for a single map registers the ``pmtiles`` protocol itself. A document of ours
        ships the lean ``de_maplibre.js`` runtime, so it has to load the ``pmtiles`` library and register the protocol,
        and the same for the reader of ``cog://`` files, which that page has not got. Each is loaded only when a panel
        actually names such a source, read off the serialized panel data.

        Args:
            scheme: The scheme to look for, such as ``"pmtiles://"``.

        Returns:
            Whether any panel's serialized data names a source under it.
        """
        return any(scheme in json.dumps(panel.data) for panel in self.panels)

    def _needed(self) -> list[str]:
        """Return the libraries the maps need beside maplibre-gl, by their names in :func:`libraries`.

        Returns:
            The names, in the order they have to be loaded.
        """
        deck = self._panels_record("addDeckOverlay", "setDeckLayers")
        asked = {
            "h3": deck
            and '"H3HexagonLayer"' in json.dumps([each.data for each in self.panels]),
            "deck": deck,
            "draw": self.needs_draw or self._panels_record("addMapboxDraw"),
            "pmtiles": self._reads(_PMTILES_SCHEME),
            "cog": self._reads(_COG_SCHEME),
        }
        return [name for name, wanted in asked.items() if wanted]

    def _scripts(self) -> list[str]:
        """Return the scripts that draw maps, which every page and every cell runs before its own.

        Returns:
            Their text, in the order they run.
        """
        names = [*RUNTIME_SCRIPTS, *(("de_features.js",) if self.feature_js else ())]
        return [_asset(name) for name in names]

    def render_cell(self) -> str:
        """Return the maps as a piece of a page that others share, such as a cell of an exported notebook.

        A page of its own loads each library with a tag. Several of those on one page load it several times, and the
        second copy of deck.gl breaks the layers the first one drew. Here the maps ask for their libraries by name, and
        each is loaded once, also where the page has an AMD loader that would keep it to itself.

        Returns:
            The markup and one script. The ids of its elements have to be its own.

        Examples:
            - No library is loaded with a tag:
                ```python
                >>> from digitalearth.web.output.htmldoc import HtmlDocument
                >>> cell = HtmlDocument.single({"calls": []}, container_id="map-1").render_cell()
                >>> "<script src=" in cell, 'id="map-1"' in cell
                (False, True)

                ```
        """
        needed = ["maplibre", *self._needed()]
        if "deck" in needed:
            # deck.gl looks for the H3 library while it loads, which is once for all maps, so it is there also when it
            # is a later one that has the cells. A caller's own layers may use the whole of its JSON language.
            needed = ["maplibre", "h3", "deck", "deckJson"] + [
                name for name in needed if name not in ("maplibre", "h3", "deck")
            ]
        script = "\n".join(
            [
                *self._scripts(),
                f"const LIBRARIES = {json.dumps(libraries())};",
                _asset("de_libraries.js"),
                f"loadLibraries({json.dumps(needed)}).then(() => {{",
                self.bootstrap_js,
                "}).catch((error) => globalThis.DE.showProblem(",
                f"  document.getElementById({json.dumps(self.panels[0].container_id)}), error));",
            ]
        )
        return (
            f"<style>\n{_asset('de_maplibre.css')}\n</style>\n{self.body_html}\n"
            f"<script>\n(function () {{\n{script}\n}})();\n</script>\n"
        )

    def render(self, *, title: str = "Digital-Earth map") -> str:
        """Return the standalone HTML string.

        Loads maplibre-gl from the CDN always, and deck.gl / mapbox-gl-draw / pmtiles only when the maps
        need them — deck.gl when a map records a deck.gl overlay, mapbox-gl-draw when a map has a draw
        control or the page is a measure page, and the ``pmtiles`` and COG readers (with their protocol
        registrations) when a panel reads a ``pmtiles://`` or a ``cog://`` source.

        Args:
            title: The document ``<title>``.

        Returns:
            A complete HTML document: the needed CDN libraries + our CSS/runtime/feature scripts, the
            feature markup, and the bootstrap that builds the maps and starts the feature.
        """
        scripts = [*self._scripts(), self.bootstrap_js]
        script_tags = "\n".join(f"<script>\n{js}\n</script>" for js in scripts)
        needed = self._needed()
        tags = {
            name: f'<script src="{held["script"]}"></script>\n'
            for name, held in libraries().items()
            if name in needed
        }
        draw_css = (
            f'<link rel="stylesheet" href="{_DRAW_CSS}"/>\n' if "draw" in needed else ""
        )
        if "pmtiles" in needed:
            tags["pmtiles"] += (
                '<script>maplibregl.addProtocol("pmtiles", new pmtiles.Protocol().tile);</script>\n'
            )
        if "cog" in needed:
            tags["cog"] += (
                '<script>maplibregl.addProtocol("cog", (...asked) => DE.cogProtocol(...asked));</script>\n'
            )
        return (
            "<!DOCTYPE html>\n"
            '<html lang="en">\n<head>\n<meta charset="UTF-8">\n'
            f"<title>{html.escape(title, quote=False)}</title>\n"
            '<meta name="viewport" content="width=device-width,initial-scale=1">\n'
            f'<link rel="stylesheet" href="{_MAPLIBRE_CSS}"/>\n'
            f"{draw_css}"
            f"<style>\n{_asset('de_maplibre.css')}\n</style>\n"
            "</head>\n<body>\n"
            f"{self.body_html}\n"
            f'<script src="{_MAPLIBRE_JS}"></script>\n'
            f"{''.join(tags.values())}"
            f"{script_tags}\n"
            "</body>\n</html>\n"
        )
