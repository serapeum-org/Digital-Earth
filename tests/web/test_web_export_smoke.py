"""Browser smoke test for the standalone export (WB-13 swipe).

The structure of the emitted page is checked without a browser in ``test_web_htmldoc.py``. This file
is the behaviour check: our own runtime (``de_maplibre.js``) and swipe feature (``de_features.js``)
actually build two maps and clip one in a real headless Chromium, with no uncaught JS error. It is
the swipe counterpart of ``test_web_deck_smoke.py`` and runs in the same browser-smoke CI job
(Playwright + Chromium are not in the ``[web]`` extra, so the file ``importorskip``s playwright and
skips cleanly where no browser is installed).
"""

import functools
import http.server
import json
import pathlib
import re
import tempfile
import threading

import pytest

pytest.importorskip("playwright")
pytest.importorskip("maplibre")

from digitalearth.web import WebMap, swipe_html  # noqa: E402

#: A page with an AMD loader, as a classic notebook and an exported one have: libraries register with it.
AMD_LOADER = "<script>window.define = Object.assign(() => {}, { amd: { jQuery: true } });</script>"

#: A style that fetches nothing.
EMPTY = {"version": 8, "sources": {}, "layers": []}


def _render_and_probe(uri: str, probe_js: str, settle_ms: int = 4000):
    """Load ``uri`` in headless Chromium, run ``probe_js``, return ``(page_errors, console_errors, probe)``.

    Skips (not fails) when no Chromium binary is available, so the Playwright package without an
    installed browser does not produce a false failure.

    Args:
        uri: A ``file://`` URI of the page to load.
        probe_js: A zero-argument JS function (as a string) run after the maps render; its return
            value is handed back as ``probe``.
        settle_ms: How long to let the maps draw before probing. A probe that waits for the map itself needs none.

    Returns:
        ``(page_errors, console_errors, probe)`` — JS exceptions, console errors, and whatever
        ``probe_js`` returned.
    """
    from playwright.sync_api import TimeoutError as PWTimeout
    from playwright.sync_api import sync_playwright

    page_errors: list = []
    console_errors: list = []
    with sync_playwright() as play:
        try:
            browser = play.chromium.launch()
        except Exception as exc:  # browser not installed / cannot launch -> skip
            pytest.skip(f"Chromium not available for Playwright: {exc}")
        page = browser.new_page(viewport={"width": 900, "height": 600})
        page.on("pageerror", lambda err: page_errors.append(str(err)))

        def _on_console(msg):
            if msg.type == "error":
                loc = msg.location or {}
                console_errors.append(f"{msg.text} [{loc.get('url', '')}]")

        page.on("console", _on_console)
        page.goto(uri, wait_until="load")
        try:
            page.wait_for_selector("canvas", timeout=20000)
        except PWTimeout:
            pass
        page.wait_for_timeout(settle_ms)  # let both maps finish their first render
        probe = page.evaluate(probe_js)
        browser.close()
    return page_errors, console_errors, probe


def _ignore_network_console(errors):
    """Drop console errors about fetching tiles/fonts, but never mask a library-CDN load failure.

    The smoke test is about our JS, not CDN tile/font availability, so network-fetch noise for
    basemap tiles is dropped. A failed load from a *library* host (maplibre-gl / deck.gl /
    mapbox-gl-draw on unpkg/cdnjs/jsdelivr), however, means the runtime itself could not load — that
    is kept, so a real library failure cannot hide behind the network-noise filter.

    Args:
        errors: Console error strings, each suffixed with its resource URL in brackets.

    Returns:
        The errors that are not tile/font network noise, plus every library-CDN load failure.
    """
    library_hosts = ("unpkg.com", "cdnjs.cloudflare.com", "cdn.jsdelivr.net")
    noise = ("tile", "font", "glyph", "sprite", "err_", "failed to load", "net::")
    kept = []
    for e in errors:
        low = e.lower()
        if any(host in low for host in library_hosts):
            kept.append(e)
        elif not any(n in low for n in noise):
            kept.append(e)
    return kept


class TestSwipeRendersInABrowser:
    """WB-13 — the swipe page builds two maps and clips one, with no uncaught JS error."""

    def test_two_maps_render_and_the_divider_clips(self):
        """Both maps draw a canvas, the swipe is wired, and setting the split clips the after map.

        Test scenario:
            Our from-scratch runtime replaces py-maplibregl's sealed bundle, so this is the proof
            that it actually initialises maplibre, replays the recorded calls, exposes both maps, and
            that the feature clips the over-map — the behaviour no structure assertion can show.
        """
        before = WebMap().basemap().navigation()
        after = WebMap().basemap().navigation()
        html = swipe_html(before, after, title="smoke")
        probe_js = """() => {
            const DE = window.DE || {};
            let clip = null;
            if (DE.swipes && DE.swipes['de-swipe']) {
                DE.swipes['de-swipe'].setFraction(0.3);
                clip = document.getElementById('de-map-after').style.clipPath;
            }
            return {
                canvas_count: document.querySelectorAll('canvas').length,
                maps: Object.keys(DE.maps || {}),
                swipes: Object.keys(DE.swipes || {}),
                clip: clip,
            };
        }"""
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "swipe.html"
            path.write_text(html, encoding="utf-8")
            page_errors, console_errors, probe = _render_and_probe(
                path.as_uri(), probe_js
            )

        assert page_errors == [], f"uncaught JS error(s): {page_errors}"
        assert _ignore_network_console(console_errors) == [], console_errors
        assert probe["canvas_count"] >= 2, f"both maps must draw a canvas: {probe}"
        assert sorted(probe["maps"]) == ["de-map-after", "de-map-before"], probe["maps"]
        assert probe["swipes"] == ["de-swipe"], probe["swipes"]
        assert probe["clip"] == "inset(0px 0px 0px 30%)", (
            f"setting the split to 0.3 must clip the after map, got {probe['clip']!r}"
        )

    def test_dragging_moves_the_split_and_the_listeners_are_released(self):
        """Dragging the divider moves the split; after release, a free pointer move does not (L4).

        Test scenario:
            The window-level move/up listeners are attached only for the duration of a drag, so a
            page does not accumulate handlers. Proof: a drag moves the clip, then a pointer move with
            the button up leaves the clip exactly where the drag left it.
        """
        from playwright.sync_api import sync_playwright

        html = swipe_html(WebMap().basemap(), WebMap().basemap(), title="drag")
        page_errors: list = []
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "drag.html"
            path.write_text(html, encoding="utf-8")
            with sync_playwright() as play:
                try:
                    browser = play.chromium.launch()
                except Exception as exc:  # browser not installed -> skip
                    pytest.skip(f"Chromium not available for Playwright: {exc}")
                page = browser.new_page(viewport={"width": 800, "height": 600})
                page.on("pageerror", lambda err: page_errors.append(str(err)))
                page.goto(path.as_uri(), wait_until="load")
                page.wait_for_timeout(4000)
                box = page.eval_on_selector(
                    ".de-swipe-divider", "el => el.getBoundingClientRect()"
                )
                page.mouse.move(box["x"] + box["width"] / 2, box["y"] + 20)
                page.mouse.down()
                page.mouse.move(200, 300)
                page.mouse.up()
                page.wait_for_timeout(150)
                after_drag = page.eval_on_selector(
                    "#de-map-after", "el => el.style.clipPath"
                )
                page.mouse.move(650, 300)
                page.wait_for_timeout(150)
                after_release = page.eval_on_selector(
                    "#de-map-after", "el => el.style.clipPath"
                )
                browser.close()

        assert page_errors == [], f"uncaught JS error(s): {page_errors}"
        assert after_drag not in ("", "inset(0px 0px 0px 50%)"), (
            f"dragging to x=200 should have moved the split off its 50% start, got {after_drag!r}"
        )
        assert after_release == after_drag, (
            "a pointer move after release must not move the split (the drag listeners were not "
            f"removed): drag left {after_drag!r}, free move changed it to {after_release!r}"
        )


class TestMinimapRendersInABrowser:
    """WB-20 — the minimap page builds a main map and a synced overview that draws a view rectangle."""

    def test_overview_renders_and_tracks_the_main_map(self):
        """Both maps draw, the minimap is wired, and the overview carries the view-rectangle layer.

        Test scenario:
            The overview is a second map our runtime builds and the feature syncs to the main map,
            drawing a rectangle of the main view onto it — behaviour only a browser can show.
        """
        from digitalearth.web import minimap_html

        html = minimap_html(WebMap().basemap().navigation(), title="mini-smoke")
        probe_js = """() => {
            const DE = window.DE || {};
            const mini = DE.maps && DE.maps['de-minimap'];
            return {
                canvas_count: document.querySelectorAll('canvas').length,
                maps: Object.keys(DE.maps || {}),
                minimaps: Object.keys(DE.minimaps || {}),
                has_rect: !!(mini && mini.getSource && mini.getSource('de-view-rect')),
            };
        }"""
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "mini.html"
            path.write_text(html, encoding="utf-8")
            page_errors, console_errors, probe = _render_and_probe(
                path.as_uri(), probe_js
            )

        assert page_errors == [], f"uncaught JS error(s): {page_errors}"
        assert _ignore_network_console(console_errors) == [], console_errors
        assert probe["canvas_count"] >= 2, (
            f"main + overview must draw a canvas: {probe}"
        )
        assert sorted(probe["maps"]) == ["de-map-main", "de-minimap"], probe["maps"]
        assert probe["minimaps"] == ["de-minimap"], probe["minimaps"]
        assert probe["has_rect"], "the overview must draw the main map's view rectangle"


class TestMeasureRendersInABrowser:
    """WB-17 — the measure page loads the draw control and computes a drawn line's length live."""

    def test_drawing_a_line_updates_the_readout(self):
        """The draw control loads and a drawn 1-degree line reads ~111 km in the on-map readout.

        Test scenario:
            The readout runs in the browser off mapbox-gl-draw's events, so only a browser can show
            it: a line from (0,0) to (1,0) — one degree of longitude at the equator — must read about
            111 km, proving the draw control, the geodesic length, and the readout are all live.
        """
        from digitalearth.web import measure_html

        html = measure_html(WebMap().basemap(), title="measure-smoke")
        probe_js = """() => {
            const DE = window.DE || {};
            const h = DE.measures && DE.measures['de-map-measure'];
            let readout = null;
            if (h && h.draw) {
                h.draw.add({
                    type: 'Feature', properties: {},
                    geometry: { type: 'LineString', coordinates: [[0, 0], [1, 0]] },
                });
                h.update();
                readout = document.getElementById('de-measure-readout').textContent;
            }
            return {
                canvas_count: document.querySelectorAll('canvas').length,
                measures: Object.keys(DE.measures || {}),
                has_draw: typeof window.MapboxDraw !== 'undefined',
                readout: readout,
            };
        }"""
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "measure.html"
            path.write_text(html, encoding="utf-8")
            page_errors, console_errors, probe = _render_and_probe(
                path.as_uri(), probe_js
            )

        assert page_errors == [], f"uncaught JS error(s): {page_errors}"
        assert _ignore_network_console(console_errors) == [], console_errors
        assert probe["canvas_count"] >= 1, f"the map must draw a canvas: {probe}"
        assert probe["measures"] == ["de-map-measure"], probe["measures"]
        assert probe["has_draw"], "mapbox-gl-draw did not load"
        assert probe["readout"], "the measure readout stayed empty"
        assert "Distance: 111" in probe["readout"], (
            f"a 1-degree line must read ~111 km, got {probe['readout']!r}"
        )


class TestDeckAndGeocoderInABrowser:
    """The full reimplementation: deck.gl overlays and the reimplemented geocoder render in a browser."""

    def test_a_big_data_swipe_builds_deck_overlays(self):
        """Two big-data (deck.gl) maps in a swipe each build a deck overlay with no JS error.

        Test scenario:
            A ``points(big=True)`` map records a deck.gl overlay; the own-export runtime must load
            deck.gl, parse the ``@@type`` layer spec, and attach a MapboxOverlay to each map — the
            proof the deck.gl path works end to end, not only for a single map.
        """
        gpd = pytest.importorskip("geopandas")
        from shapely.geometry import Point

        gdf = gpd.GeoDataFrame(
            {"v": [1.0, 2.0, 3.0]},
            geometry=[Point(i * 0.1, i * 0.1) for i in range(3)],
            crs=4326,
        )
        before = WebMap().basemap().points(gdf, big=True)
        after = WebMap().basemap().points(gdf, big=True)
        html = swipe_html(before, after, title="deck-smoke")
        probe_js = """() => {
            const DE = window.DE || {};
            return {
                has_deck: typeof window.deck !== 'undefined',
                overlays: ['de-map-before', 'de-map-after'].map(
                    id => !!(DE.maps[id] && DE.maps[id]._deOverlay)
                ),
            };
        }"""
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "deck.html"
            path.write_text(html, encoding="utf-8")
            page_errors, console_errors, probe = _render_and_probe(
                path.as_uri(), probe_js
            )

        assert page_errors == [], f"uncaught JS error(s): {page_errors}"
        assert _ignore_network_console(console_errors) == [], console_errors
        assert probe["has_deck"], "deck.gl did not load for a big-data map"
        assert probe["overlays"] == [True, True], (
            f"both maps must build a deck overlay, got {probe['overlays']}"
        )

    def test_a_geocoder_map_renders_the_search_box(self):
        """A map carrying a geocoder renders the reimplemented search box with no JS error.

        Test scenario:
            ``geocoder()`` records a ``MapTilerGeocodingControl``; through the own-export runtime it
            becomes our ``DEGeocoder`` control, so the search input must be present in the page.
        """
        before = WebMap().basemap().geocoder(api_key="demo-key")
        html = swipe_html(before, WebMap().basemap(), title="geocoder-smoke")
        probe_js = """() => ({
            has_box: !!document.querySelector('.de-geocoder-input'),
        })"""
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "geo.html"
            path.write_text(html, encoding="utf-8")
            page_errors, console_errors, probe = _render_and_probe(
                path.as_uri(), probe_js
            )

        assert page_errors == [], f"uncaught JS error(s): {page_errors}"
        assert _ignore_network_console(console_errors) == [], console_errors
        assert probe["has_box"], "the reimplemented geocoder search box did not render"

    def test_geocoder_honours_recorded_language_country_limit_and_fly_to(self):
        """The standalone geocoder applies the recorded options instead of silently degrading (L1).

        Test scenario:
            ``geocoder(language='nl', country='nl', limit=1, fly_to=False)`` must send
            ``language``/``country``/``limit`` on the MapTiler query and must NOT move the camera on
            pick. The MapTiler request is intercepted (no real network), and the map centre is read
            before and after the pick to prove ``fly_to=False`` is honoured.
        """
        from playwright.sync_api import sync_playwright

        before = (
            WebMap()
            .basemap()
            .geocoder(
                api_key="demo-key", language="nl", country="nl", limit=1, fly_to=False
            )
        )
        html = swipe_html(before, WebMap().basemap(), title="geo-opts")
        captured: list = []
        page_errors: list = []
        fake = (
            '{"features": [{"place_name": "Amsterdam", "center": [4.9, 52.4], '
            '"bbox": [4.7, 52.3, 5.0, 52.5]}]}'
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "geo-opts.html"
            path.write_text(html, encoding="utf-8")
            with sync_playwright() as play:
                try:
                    browser = play.chromium.launch()
                except Exception as exc:  # browser not installed -> skip
                    pytest.skip(f"Chromium not available for Playwright: {exc}")
                page = browser.new_page(viewport={"width": 900, "height": 600})
                page.on("pageerror", lambda err: page_errors.append(str(err)))

                def _route(route):
                    captured.append(route.request.url)
                    route.fulfill(
                        status=200,
                        content_type="application/json",
                        body=fake,
                    )

                page.route("**api.maptiler.com/**", _route)
                page.goto(path.as_uri(), wait_until="load")
                page.wait_for_timeout(4000)
                center_before = page.evaluate(
                    "() => window.DE.maps['de-map-before'].getCenter()"
                )
                page.fill(".de-geocoder-input", "amsterdam")
                page.press(".de-geocoder-input", "Enter")
                page.wait_for_timeout(600)
                page.click(".de-geocoder-row")
                page.wait_for_timeout(600)
                center_after = page.evaluate(
                    "() => window.DE.maps['de-map-before'].getCenter()"
                )
                browser.close()

        assert page_errors == [], f"uncaught JS error(s): {page_errors}"
        assert captured, "the geocoder never issued a MapTiler request"
        url = captured[0]
        assert "limit=1" in url, f"limit not passed through: {url}"
        assert "language=nl" in url, f"language not passed through: {url}"
        assert "country=nl" in url, f"country not passed through: {url}"
        moved = (
            f"fly_to=False must not move the camera: {center_before} -> {center_after}"
        )
        assert abs(center_after["lng"] - center_before["lng"]) < 1e-6, moved
        assert abs(center_after["lat"] - center_before["lat"]) < 1e-6, moved

    def test_a_nested_deck_accessor_is_refused(self):
        """A deck layer carrying a nested ``@@`` accessor is refused loudly, not silently mis-rendered.

        Test scenario:
            The layers are built directly (not through deck's JSONConverter), so an accessor
            expression would be copied through and silently fail. A nested ``{"@@function": …}`` on a
            layer prop must raise in the runtime (a page error), not pass through — the recursive
            refusal (M1), which the old top-level-only scan missed.
        """
        from digitalearth.web.output.htmldoc import HtmlDocument

        base = WebMap().basemap()._build_map_widget().to_dict()
        spec = {
            "@@type": "GeoJsonLayer",
            "id": "x",
            "data": {"type": "FeatureCollection", "features": []},
            "getFillColor": {"@@function": "interpolate"},
        }
        accessor = {**base, "calls": [*base["calls"], ["addDeckOverlay", [[spec]]]]}
        html = HtmlDocument.swipe(accessor, {"mapOptions": {}, "calls": []}).render()
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "accessor.html"
            path.write_text(html, encoding="utf-8")
            page_errors, _console, _probe = _render_and_probe(
                path.as_uri(), "() => ({})"
            )
        assert any("accessor" in e for e in page_errors), (
            f"a nested deck accessor must be refused with an error, got {page_errors}"
        )


class TestRuntimeSafety:
    """Runtime robustness: popup escaping (L1) and the setDeckLayers refusal (L5)."""

    def test_popup_property_values_are_html_escaped(self):
        """A feature property containing markup is escaped in popup HTML, not rendered as live markup.

        Test scenario:
            Popups are built as HTML strings and set with ``setHTML`` (``innerHTML``), so an unescaped
            property value would inject markup (same class as the embedded-state defect). ``propertyHtml``
            must escape ``<``/``>``/``&`` in both keys and values.
        """
        html = swipe_html(WebMap().basemap(), WebMap().basemap(), title="popup-escape")
        probe_js = """() => window.DE.propertyHtml(
            { properties: { 'a<b>': '<img src=q onerror=alert(1)>' } }, null
        )"""
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "p.html"
            path.write_text(html, encoding="utf-8")
            page_errors, _console, result = _render_and_probe(path.as_uri(), probe_js)
        assert page_errors == [], f"uncaught JS error(s): {page_errors}"
        not_escaped = f"popup property markup was not escaped: {result!r}"
        assert "<img" not in result, not_escaped
        assert "<b>" not in result, not_escaped
        escaped = f"expected escaped entities, got {result!r}"
        assert "&lt;img" in result, escaped
        assert "a&lt;b&gt;" in result, escaped

    def test_set_deck_layers_without_an_overlay_is_refused(self):
        """``setDeckLayers`` replayed without a prior ``addDeckOverlay`` raises, not silently no-ops.

        Test scenario:
            The runtime's posture is refuse-don't-drop; a ``setDeckLayers`` with no overlay to update
            must raise (a page error), matching the unknown-call and marker refusals.
        """
        from digitalearth.web.output.htmldoc import HtmlDocument

        base = WebMap().basemap()._build_map_widget().to_dict()
        data = {**base, "calls": [*base["calls"], ["setDeckLayers", [[]]]]}
        html = HtmlDocument.swipe(data, {"mapOptions": {}, "calls": []}).render()
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "sdl.html"
            path.write_text(html, encoding="utf-8")
            page_errors, _console, _probe = _render_and_probe(
                path.as_uri(), "() => ({})"
            )
        assert any("setDeckLayers" in e for e in page_errors), (
            f"setDeckLayers without an overlay must be refused, got {page_errors}"
        )


#: A page that does what a notebook does with an anywidget: import its module, hand it a model, and pass messages.
_NOTEBOOK = """<!DOCTYPE html><html><body><div id="cell"></div><style>%(style)s</style><script type="module">
const state = %(state)s, waiting = (window.sent = %(calls)s), listeners = {};
const model = (window.model = {
  get: (name) => state[name],
  set(name, value) {
    const first = name === "_rendered" && value && !state._rendered;
    state[name] = value;
    if (first) this.send(waiting);
  },
  save_changes() {},
  on: (name, run) => (listeners[name] = [...(listeners[name] || []), run]),
  off: (name, run) => (listeners[name] = (listeners[name] || []).filter((held) => held !== run)),
  send: (calls) => (listeners["msg:custom"] || []).forEach((run) => run({ calls })),
});
const address = URL.createObjectURL(new Blob([%(module)s], { type: "text/javascript" }));
const widget = (await import(address)).default;
window.close_widget = await widget.render({ model, el: document.getElementById("cell") });
</script></body></html>"""


def _notebook_page(web_map, before=""):
    """Return a page that shows a map as a notebook would.

    Args:
        web_map: The map.
        before: Markup placed ahead of the widget, such as a script that defines an AMD loader.

    Returns:
        The HTML.
    """
    import json

    def text(value):
        return json.dumps(value).replace("<", "\\u003c")

    widget = web_map.render()
    recorded = widget.to_dict()
    state = {
        "map_options": recorded["mapOptions"],
        "calls": [],
        "height": widget.height,
        "client": getattr(widget, "client", {}),
    }
    page = _NOTEBOOK % {
        "style": widget._css,
        "state": text(state),
        "calls": text(recorded["calls"]),
        "module": text(widget._esm),
    }
    return page.replace("<body>", f"<body>{before}")


def _show_in_notebook(web_map, tmp_path, probe_js, before=""):
    """Show a map as a notebook would and probe the page.

    Args:
        web_map: The map.
        tmp_path: Where the page is written.
        probe_js: As :func:`_render_and_probe` takes it.
        before: As :func:`_notebook_page` takes it.

    Returns:
        `(page_errors, console_errors, probe)`.
    """
    path = tmp_path / "notebook.html"
    path.write_text(_notebook_page(web_map, before), encoding="utf-8")
    return _render_and_probe(path.as_uri(), probe_js, settle_ms=0)


class TestTheNotebookWidget:
    """The widget's own script draws a map and reports back."""

    #: What every map below is asked: is it drawn, is anything wrong, and what does Python hear?
    PROBE = """async () => {
        // Wait for the widget to say it has drawn its calls, not for a time that is enough on a fast day.
        const until = async (ready) => {
            for (let tries = 0; tries < 200 && !ready(); tries++) {
                await new Promise((resolve) => setTimeout(resolve, 100));
            }
        };
        await until(() => window.model.get("_rendered"));
        const map = window.DE.live.at(-1);
        // Being ready for calls is not having done them: deck.gl is fetched when the first one needs it.
        const asked = window.sent.some((call) => call[0] === "addDeckOverlay");
        await until(() => map.loaded() && (!asked || map._deOverlay || document.querySelector(".de-live-problem")));
        const at = map.project([0, 0]);
        const box = map.getCanvas().getBoundingClientRect();
        const click = (type) => map.getCanvasContainer().dispatchEvent(new MouseEvent(type, {
            bubbles: true, clientX: box.left + at.x, clientY: box.top + at.y }));
        for (const type of ["mousedown", "mouseup", "click", "mousedown", "mouseup", "click"]) click(type);
        await new Promise((resolve) => setTimeout(resolve, 300));
        return {
            layers: map.getStyle().layers.map((layer) => layer.id),
            problem: (document.querySelector(".de-live-problem") || {}).textContent || null,
            clicked: window.model.get("clicked"),
            view: window.model.get("view_state"),
            popups: [...document.querySelectorAll(".maplibregl-popup-content")].map((e) => e.innerText),
            deck: map._deOverlay ? map._deOverlay._deck.props.layers.map((layer) => layer.id) : [],
        };
    }"""

    @pytest.fixture
    def wells(self):
        """Return one named point at the origin."""
        gpd = pytest.importorskip("geopandas")
        from shapely.geometry import Point

        return gpd.GeoDataFrame(
            {"name": ["A&B"], "v": [1.0]}, geometry=[Point(0, 0)], crs=4326
        )

    def test_a_map_is_drawn_and_a_click_is_reported(self, wells, tmp_path):
        """Layers, a popup, a marker and a control, and two clicks on one place counted apart."""
        web_map = (
            WebMap(center=(0, 0), zoom=6)
            .points(wells, name="wells", size=20)
            .popup(["name"])
            .markers(wells.assign(geometry=wells.translate(3, 3)))
            .navigation()
        )
        page_errors, _, probe = _show_in_notebook(web_map, tmp_path, self.PROBE)
        assert page_errors == [], page_errors
        assert probe["problem"] is None, probe
        assert "wells" in probe["layers"], probe
        assert probe["popups"] == ["A&B"], probe
        assert probe["clicked"]["count"] == 2, probe
        assert probe["clicked"]["lng"] == pytest.approx(0, abs=0.01)
        assert probe["view"]["zoom"] == pytest.approx(6)

    def test_a_deck_layer_loads_its_libraries(self, wells, tmp_path):
        """They are fetched when a call needs them, and not before."""
        web_map = WebMap(center=(0, 0), zoom=6).deck_scatter(wells, name="gpu")
        page_errors, _, probe = _show_in_notebook(web_map, tmp_path, self.PROBE)
        assert page_errors == [], page_errors
        assert probe["problem"] is None, probe
        assert probe["deck"] == ["gpu"], probe

    @pytest.mark.parametrize("theirs", [None, "1.0.0"])
    def test_a_deck_layer_shares_the_page_with_another_tool(
        self, theirs, wells, tmp_path
    ):
        """A dashboard beside the map may have a deck.gl of its own, before the map or after it (#928)."""
        before = f"<script>window.deck = {{ VERSION: '{theirs}' }}</script>"
        page_errors, _, probe = _show_in_notebook(
            WebMap(center=(0, 0), zoom=6).deck_scatter(wells, name="gpu"),
            tmp_path,
            f"async () => ({{ ...await ({self.PROBE})(), theirs: window.deck ? window.deck.VERSION : null }})",
            before if theirs else "",
        )
        assert page_errors == [], page_errors
        assert probe["deck"] == ["gpu"], probe
        assert probe["theirs"] == theirs

    def test_an_amd_loader_on_the_page_does_not_take_the_libraries(
        self, wells, tmp_path
    ):
        """A classic notebook and Voila have one, and it would keep each library from the script."""
        web_map = WebMap(center=(0, 0), zoom=6).deck_scatter(wells, name="gpu")
        page_errors, _, probe = _show_in_notebook(
            web_map, tmp_path, self.PROBE, AMD_LOADER
        )
        assert page_errors == [], page_errors
        assert probe["deck"] == ["gpu"], probe

    def test_a_call_that_fails_is_shown_and_the_rest_still_run(self, wells, tmp_path):
        """The map says what is wrong where its reader looks."""
        web_map = WebMap(center=(0, 0), zoom=6)
        web_map._queue(lambda widget: widget.add_call("noSuchCall"))
        web_map.points(wells, name="after")
        _, _, probe = _show_in_notebook(web_map, tmp_path, self.PROBE)
        assert "noSuchCall" in probe["problem"], probe
        assert "after" in probe["layers"], probe


class TestACityModel:
    """The surfaces of a city model are on the picture, in the colours of their values (#932)."""

    #: The colour half way up each of two walls, which stand side by side and look south.
    WALLS = """async () => {
        const until = async (ready) => {
            for (let tries = 0; tries < 200 && !ready(); tries++) {
                await new Promise((resolve) => setTimeout(resolve, 100));
            }
        };
        const found = () => (window.DE.live || []).at(-1) || Object.values(window.DE.maps || {})[0];
        await until(() => found()?._deOverlay && found().loaded());
        const map = found();
        const ratio = map.getPixelRatio();
        const read = () => [4.00025, 4.00085].map((lng) => {
            const { x, y } = map.project([lng, 52]);
            const gl = map.painter.context.gl;
            const seen = new Uint8Array(4);
            gl.readPixels(x * ratio, gl.drawingBufferHeight - (y - 40) * ratio, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, seen);
            return [...seen];
        });
        let walls = [];
        // A picture can be read only while it is being drawn.
        map.on("render", () => { walls = read(); });
        await until(() => { map.triggerRepaint(); return walls.length && walls.every((each) => each[3] > 0); });
        return walls;
    }"""

    @pytest.fixture
    def city(self):
        """Return two walls of 30 m, of a first and a second level of detail."""
        gpd = pytest.importorskip("geopandas")
        from shapely.geometry import Polygon

        walls = [
            Polygon([(west, 52, 0), (east, 52, 0), (east, 52, 30), (west, 52, 30)])
            for west, east in ((4.0, 4.0005), (4.0006, 4.0011))
        ]
        return gpd.GeoDataFrame({"lod": ["1", "2"]}, geometry=walls, crs=4326)

    @pytest.mark.parametrize("live", [False, True])
    def test_its_surfaces_are_drawn(self, live, city, tmp_path):
        """On a saved page and in a notebook, which read the layers of deck.gl in two ways."""
        web_map = WebMap(center=(4.00055, 52), zoom=18, pitch=60, style=EMPTY)
        web_map.buildings(city, column="lod")
        if live:
            page_errors, _, walls = _show_in_notebook(web_map, tmp_path, self.WALLS)
        else:
            path = web_map.save(tmp_path / "city.html")
            page_errors, _, walls = _render_and_probe(path.as_uri(), self.WALLS, 0)
        assert page_errors == [], page_errors
        (red, _, blue, _), (red_2, _, blue_2, _) = walls
        assert blue > red, walls
        assert red_2 > blue_2, walls

    @pytest.mark.parametrize("live", [False, True])
    def test_a_model_in_a_file_is_drawn(self, live, tmp_path):
        """A page cannot open the file, and this one has no material, which deck.gl draws as nothing."""
        model = "examples/data/citymodel_lod2_building.gltf"
        # A box of 4 by 6 m, 3 m high: twenty times that fills both of the places that are looked at.
        web_map = WebMap(center=(4.00055, 52), zoom=18, pitch=60, style=EMPTY)
        web_map.gltf(model, lng=4.0001, lat=52, size=20)
        if live:
            page_errors, _, seen = _show_in_notebook(web_map, tmp_path, self.WALLS)
        else:
            # The cursor's position is shown by our own script, whose map can be asked for its colours.
            path = web_map.cursor_position().save(tmp_path / "city.html")
            page_errors, _, seen = _render_and_probe(path.as_uri(), self.WALLS, 0)
        assert page_errors == [], page_errors
        assert all(min(colour) > 0 for colour in seen), seen


class TestALargeTable:
    """What goes to the page as numbers is drawn like what goes as GeoJSON (#426)."""

    #: The colours at some places of the map, and the text shown while the mouse is over the first of them.
    COLOURS = """async () => {
        const pause = (time) => new Promise((resolve) => setTimeout(resolve, time));
        const found = () => (window.DE.live || []).at(-1) || Object.values(window.DE.maps || {})[0];
        for (let tries = 0; tries < 200 && !(found()?._deOverlay && found().loaded()); tries++) await pause(100);
        const map = found(), ratio = map.getPixelRatio();
        const read = () => PLACES.map((place) => {
            const { x, y } = map.project(place);
            const gl = map.painter.context.gl;
            const seen = new Uint8Array(4);
            gl.readPixels(x * ratio, gl.drawingBufferHeight - y * ratio, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, seen);
            return [...seen];
        });
        let colours = [];
        map.on("render", () => { colours = read(); });
        for (let tries = 0; tries < 100 && !colours[0]?.[3]; tries++) { map.triggerRepaint(); await pause(100); }
        const { x, y } = map.project(PLACES[0]);
        const picked = map._deOverlay.pickObject({ x, y, radius: 1 });
        const tooltip = picked && DE.deckTooltip("{{ properties.name }}")(picked);
        return [colours, tooltip && tooltip.html];
    }"""

    @pytest.fixture(autouse=True)
    def small_limit(self, monkeypatch):
        """Send tables of two features and more as numbers."""
        from digitalearth.web.builders import columns

        monkeypatch.setattr(columns, "PACKED_FROM", 2)

    def _seen(self, web_map, places, live, tmp_path):
        """Return the colours at some places, and the tooltip of the first, from a notebook or a saved page."""
        probe = self.COLOURS.replace("PLACES", json.dumps(places))
        if live:
            page_errors, _, seen = _show_in_notebook(web_map, tmp_path, probe)
        else:
            page = web_map.save(tmp_path / "large.html").as_uri()
            page_errors, _, seen = _render_and_probe(page, probe, 0)
        assert page_errors == [], page_errors
        return seen

    @pytest.mark.parametrize("live", [False, True])
    def test_polygons_are_drawn_with_their_holes(self, live, tmp_path):
        """The hole and the gap between two parts stay empty."""
        gpd = pytest.importorskip("geopandas")
        from shapely.geometry import MultiPolygon, Polygon, box

        holed = Polygon(
            box(0, 0, 4, 4).exterior.coords, [box(1, 1, 3, 3).exterior.coords]
        )
        pair = MultiPolygon([box(5, 0, 6, 4), box(7, 0, 8, 4)])
        areas = gpd.GeoDataFrame(
            {"name": ["ring", "pair"]}, geometry=[holed, pair], crs=4326
        )
        web_map = WebMap(center=(4, 2), zoom=5, style=EMPTY).deck_polygons(
            areas, fill_color=(255, 0, 0, 255), name="areas"
        )
        web_map.tooltip(["name"])
        places = [[0.5, 2], [5.5, 2], [7.5, 2], [2, 2], [6.5, 2]]
        colours, tooltip = self._seen(web_map, places, live, tmp_path)
        red = [255, 0, 0, 255]
        assert colours == [red, red, red, [0] * 4, [0] * 4]
        assert tooltip == "ring"

    @pytest.mark.parametrize("live", [False, True])
    def test_points_are_drawn_where_they_are(self, live, tmp_path):
        """Close by, where 32 bits would put them a few pixels off."""
        gpd = pytest.importorskip("geopandas")
        from shapely.geometry import Point

        places = [[5.1234567, 52.1234567], [5.1235567, 52.1234567]]
        wells = gpd.GeoDataFrame(
            {"name": ["west", "east"]}, geometry=[Point(p) for p in places], crs=4326
        )
        web_map = WebMap(center=places[0], zoom=21, style=EMPTY).deck_scatter(
            wells, fill_color=(0, 0, 255, 255), size=3, name="wells"
        )
        web_map.tooltip(["name"])
        between = [5.1235067, 52.1234567]
        colours, tooltip = self._seen(web_map, [*places, between], live, tmp_path)
        assert colours == [[0, 0, 255, 255], [0, 0, 255, 255], [0] * 4]
        assert tooltip == "west"

    @pytest.mark.parametrize("live", [False, True])
    def test_a_table_counted_from_0_to_360(self, live, tmp_path):
        """260 degrees east is 100 degrees west, where the map opens (#943)."""
        gpd = pytest.importorskip("geopandas")
        from shapely.geometry import Point

        wells = gpd.GeoDataFrame(
            {"name": ["west", "east"]},
            geometry=[Point(260, 40), Point(262, 40)],
            crs=4326,
        )
        web_map = WebMap(center=(-100, 40), zoom=6, style=EMPTY).deck_scatter(
            wells, fill_color=(0, 0, 255, 255), size=5, name="wells"
        )
        web_map.tooltip(["name"])
        places = [[-100, 40], [-98, 40], [-99, 40]]
        colours, tooltip = self._seen(web_map, places, live, tmp_path)
        assert colours == [[0, 0, 255, 255], [0, 0, 255, 255], [0] * 4]
        assert tooltip == "west"

    @pytest.mark.parametrize("live", [False, True])
    @pytest.mark.parametrize("pitch", [0, 45])
    def test_a_cloud_has_the_colours_of_its_key(self, pitch, live, tmp_path):
        """A point has no surface, so no light darkens it, from above as from the side (#946)."""
        gpd = pytest.importorskip("geopandas")
        from shapely.geometry import Point

        places = [[5, 52], [5.001, 52]]
        points = gpd.GeoDataFrame(
            {"kind": ["ground", "water"]},
            geometry=[Point(p) for p in places],
            crs=4326,
        )
        web_map = WebMap(center=places[0], zoom=16, pitch=pitch, style=EMPTY)
        web_map.point_cloud(points, value_column="kind", scheme="categorical", size=12)
        key = [
            [*bytes.fromhex(c.lstrip("#")), 255] for c in web_map.last_legend["colors"]
        ]
        colours, _ = self._seen(web_map, places, live, tmp_path)
        assert colours == key


class TestAFlow:
    """The particles of a wind move by themselves, in a notebook as on a saved page."""

    #: The moment the overlay draws, read twice, and how many of the map's pixels the particles colour.
    MOMENTS = """async () => {
        const pause = (time) => new Promise((resolve) => setTimeout(resolve, time));
        const found = () => (window.DE.live || []).at(-1) || Object.values(window.DE.maps || {})[0];
        for (let tries = 0; tries < 200 && !(found()?._deOverlay && found().loaded()); tries++) await pause(100);
        const map = found(), moment = () => map._deckSpecs[0].currentTime;
        const count = () => {
            const gl = map.painter.context.gl;
            const { drawingBufferWidth: across, drawingBufferHeight: down } = gl;
            const seen = new Uint8Array(4 * across * down);
            gl.readPixels(0, 0, across, down, gl.RGBA, gl.UNSIGNED_BYTE, seen);
            return seen.filter((value, at) => at % 4 === 3 && value > 0).length;
        };
        let coloured = 0;
        map.on("render", () => { coloured = Math.max(coloured, count()); });
        const first = moment();
        for (let tries = 0; tries < 100 && !(coloured && moment() > first); tries++) await pause(100);
        const second = moment();
        await pause(500);
        return [second, moment(), coloured];
    }"""

    @pytest.mark.parametrize("live", [False, True])
    def test_it_plays(self, live, tmp_path):
        """Without `play()`, which a notebook needs for the paths of `trips()`."""
        wind = "examples/data/europe_wind_april_2010.tif"
        web_map = WebMap(center=(10, 55), zoom=2, style=EMPTY)
        web_map.streamlines(wind, wind, band=(1, 22), color=(255, 0, 0))
        if live:
            errors, _, seen = _show_in_notebook(web_map, tmp_path, self.MOMENTS)
        else:
            page = web_map.save(tmp_path / "wind.html").as_uri()
            errors, _, seen = _render_and_probe(page, self.MOMENTS, 0)
        assert errors == [], errors
        before, after, coloured = seen
        assert after != before
        assert coloured > 1000, coloured


class TestDensityContours:
    """The page finds where points lie close together (`density_contours`)."""

    @pytest.mark.parametrize("live", [False, True])
    def test_the_dense_place_is_filled(self, live, tmp_path):
        """In the colour of its band, and the empty land around it is not."""
        import numpy as np

        gpd = pytest.importorskip("geopandas")
        spread = np.linspace(-0.03, 0.03, 40)
        lon, lat = (part.ravel() for part in np.meshgrid(5 + spread, 52 + spread))
        cloud = gpd.GeoDataFrame(geometry=gpd.points_from_xy(lon, lat), crs=4326)
        web_map = WebMap(center=(5, 52), zoom=9, style=EMPTY)
        web_map.density_contours(cloud, cell_size=1500, levels=[2, 50], filled=True)
        places = [[5, 52], [5.2, 52], [5, 52.12]]
        probe = TestALargeTable.COLOURS.replace("PLACES", json.dumps(places))
        if live:
            errors, _, (colours, _) = _show_in_notebook(web_map, tmp_path, probe)
        else:
            page = web_map.cursor_position().save(tmp_path / "density.html").as_uri()
            errors, _, (colours, _) = _render_and_probe(page, probe, 0)
        assert errors == [], errors
        inside, *outside = colours
        assert inside == web_map.layers[0]["contours"][1]["color"]
        assert outside == [[0] * 4] * 2


class TestAFileReadByView:
    """A saved page shows a coarse copy, and a notebook what Python sends for the part in view."""

    def _with_detail(self, web_map, bounds, zoom, tmp_path):
        """Return the page of a map whose viewer has looked somewhere, with what Python sent then."""
        from digitalearth.web.output.htmldoc import HtmlDocument

        widget = web_map.render()
        shown = widget.to_dict()
        sent = []
        widget.add_call = lambda name, *args: sent.append([name, list(args)])
        west, south, east, north = bounds
        widget.view_state = {
            "center": {"lng": (west + east) / 2, "lat": (south + north) / 2},
            "zoom": zoom,
            "bounds": {
                "_sw": {"lng": west, "lat": south},
                "_ne": {"lng": east, "lat": north},
            },
        }
        assert sent
        page = HtmlDocument.single({**shown, "calls": [*shown["calls"], *sent]})
        path = tmp_path / "detail.html"
        path.write_text(page.render(title="detail"), encoding="utf-8")
        return path

    def test_a_raster_is_sharper_where_the_viewer_looks(self, tmp_path):
        """One bright cell of a thousandth of the width is not in the coarse copy."""
        import numpy as np

        from tests.web.test_web_in_view import write_store

        cells = np.zeros((3000, 3000))
        cells[1500, 1500] = 1
        store = write_store(tmp_path / "a.zarr", light=(cells, 4.0, 53.0, 0.001))
        bright = [4 + 1500.5 * 0.001, 53 - 1500.5 * 0.001]
        web_map = WebMap(center=bright, zoom=14, style=EMPTY)
        web_map.zarr(store, limits=(0, 1), cmap="gray")
        probe = TestALargeTable.COLOURS.replace("PLACES", json.dumps([bright]))
        probe = probe.replace("found()?._deOverlay && ", "")
        probe = probe.replace("map._deOverlay.pickObject({ x, y, radius: 1 })", "null")
        coarse = web_map.cursor_position().save(tmp_path / "coarse.html")
        errors, _, (before, _) = _render_and_probe(coarse.as_uri(), probe, 1000)
        assert errors == [], errors
        near = (bright[0] - 0.02, bright[1] - 0.01, bright[0] + 0.02, bright[1] + 0.01)
        fine = self._with_detail(web_map, near, 14, tmp_path)
        errors, _, (after, _) = _render_and_probe(fine.as_uri(), probe, 1000)
        assert errors == [], errors
        assert before[0][0] == 0
        assert after[0][0] > 200

    def test_a_cloud_is_drawn_from_its_file(self, tmp_path):
        """The points are at their place, in the colour of their class."""
        pytest.importorskip("pointclouds")
        cloud = "tests/data/point_cloud_28992.copc.laz"
        web_map = WebMap(center=(5.38765, 52.15523), zoom=18, style=EMPTY)
        web_map.point_cloud(
            cloud, value_column="classification", scheme="categorical", size=9
        )
        near = (5.3873, 52.1551, 5.3880, 52.1554)
        fine = self._with_detail(web_map, near, 18, tmp_path)
        counted = TestAFlow.MOMENTS.replace(
            "for (let tries = 0; tries < 100 && !(coloured && moment() > first); tries++) await pause(100);",
            "for (let tries = 0; tries < 50 && !coloured; tries++) { map.triggerRepaint(); await pause(100); }",
        )
        assert counted != TestAFlow.MOMENTS
        for page in (web_map.save(tmp_path / "whole.html"), fine):
            errors, _, (_, _, coloured) = _render_and_probe(page.as_uri(), counted, 0)
            assert errors == [], errors
            assert coloured > 1000, coloured


class TestATallRaster:
    """A raster of many degrees lies where it is, under the layers that show the same places."""

    def test_its_cells_are_under_their_latitude(self, tmp_path):
        """The two white rows of the raster meet at 45 degrees north, and were drawn at 60."""
        import numpy as np
        from pyramids.dataset import Dataset, GeoReference

        values = np.zeros((70, 40))
        values[34:36] = 1
        raster = Dataset.from_array(
            values,
            geo_ref=GeoReference(
                top_left_corner=(-20.0, 80.0), cell_size=1.0, epsg=4326
            ),
            no_data_value=-9999.0,
        )
        web_map = WebMap(center=(0, 50), zoom=2.3, style=EMPTY)
        web_map.field(raster, cmap="gray").cursor_position()
        probe = """async () => {
            const pause = (time) => new Promise((resolve) => setTimeout(resolve, time));
            const found = () => Object.values(window.DE.maps || {})[0];
            for (let tries = 0; tries < 200 && !found()?.loaded(); tries++) await pause(100);
            const map = found(), ratio = map.getPixelRatio();
            const read = () => [45, 60, 30].map((lat) => {
                const { x, y } = map.project([0, lat]);
                const gl = map.painter.context.gl, seen = new Uint8Array(4);
                gl.readPixels(x * ratio, gl.drawingBufferHeight - y * ratio, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, seen);
                return seen[0];
            });
            return new Promise((resolve) => {
                map.once("render", () => resolve(read()));
                map.triggerRepaint();
            });
        }"""
        page = web_map.save(tmp_path / "tall.html").as_uri()
        errors, _, seen = _render_and_probe(page, probe, 1500)
        assert errors == [], errors
        assert seen == [255, 0, 0]


class TestTheDrawingTool:
    """The cursor says what a click does, though the tool's stylesheet is for another library's names (#927)."""

    #: The cursor before the tool, with it, over the finished area, and over it once it is selected.
    CURSORS = """async () => {
        const pause = (time) => new Promise((resolve) => setTimeout(resolve, time));
        const tool = () => document.querySelector(".mapbox-gl-draw_polygon");
        for (let tries = 0; tries < 150 && !tool(); tries++) await pause(100);
        const map = [...(DE.live || []), ...Object.values(DE.maps || {})].at(-1);
        for (let tries = 0; tries < 100 && !map.loaded(); tries++) await pause(100);
        const inside = map.getCanvasContainer(), box = map.getCanvas().getBoundingClientRect();
        const mouse = (type, x, y) => map.getCanvas().dispatchEvent(new MouseEvent(type, {
            bubbles: true, clientX: box.left + x, clientY: box.top + y }));
        const click = async (x, y) => {
            for (const type of ["mousemove", "mousedown", "mouseup", "click"]) mouse(type, x, y);
            await pause(100);
        };
        const cursor = async (x, y) => {
            mouse("mousemove", x, y);
            await pause(300);
            return getComputedStyle(inside).cursor;
        };
        const seen = [await cursor(300, 200)];
        tool().click();
        seen.push(await cursor(300, 200));
        for (const [x, y] of [[200, 100], [400, 100], [300, 300], [300, 300]]) await click(x, y);
        await pause(600);
        await click(500, 350);
        seen.push(await cursor(300, 160));
        await click(300, 160);
        seen.push(await cursor(302, 162));
        return seen;
    }"""

    @pytest.mark.parametrize("place", ["notebook", "saved page"])
    def test_the_cursor_follows_the_tool(self, place, tmp_path):
        """A hand while the tool is on reads as a tool that is off."""
        m = WebMap(center=(0, 0), zoom=5, style=EMPTY).measure(distance=False)
        if place == "notebook":
            errors, _, seen = _show_in_notebook(m, tmp_path, self.CURSORS)
        else:
            page = m.save(tmp_path / "m.html")
            errors, _, seen = _render_and_probe(page.as_uri(), self.CURSORS, 0)
        assert errors == [], errors
        assert seen == ["grab", "crosshair", "pointer", "move"]


class TestACellNotYetOnThePage:
    """JupyterLab fills a cell before it puts it on the page, so a map must wait for its size (#926)."""

    #: Put the cell on the page as soon as the widget has filled it, 700 pixels wide.
    LATER = """
        cell.style.width = "700px";
        document.body.appendChild(cell);
    """

    @staticmethod
    def _probe(tmp_path, then, probe_js):
        """Fill a cell that is not on the page, run a script, and probe the page."""
        page = _notebook_page(WebMap(center=(0, 0), zoom=3, style=EMPTY, height=350))
        there = 'document.getElementById("cell")'
        assert page.count(there) == 1
        page = page.replace(
            there, '(window.cell = document.createElement("div"))'
        ).replace("</script></body>", f"{then}</script></body>")
        path = tmp_path / "later.html"
        path.write_text(page, encoding="utf-8")
        return _render_and_probe(path.as_uri(), probe_js, settle_ms=0)

    def test_the_map_is_as_large_as_its_cell(self, tmp_path):
        """And it is drawn, so Python hears that it may send its calls."""
        errors, _, seen = self._probe(
            tmp_path,
            self.LATER,
            """async () => {
              for (let i = 0; i < 100 && !window.model.get("_rendered"); i++) {
                await new Promise((resolve) => setTimeout(resolve, 100));
              }
              const canvas = document.querySelector(".maplibregl-canvas");
              return [window.model.get("_rendered"), canvas.clientWidth, canvas.clientHeight];
            }""",
        )
        assert errors == [], errors
        assert seen == [True, 700, 350]

    def test_a_cell_closed_before_it_is_shown_makes_no_map(self, tmp_path):
        """Running a cell again closes the first widget, which may never have been on the page."""
        errors, _, seen = self._probe(
            tmp_path,
            f"window.close_widget();{self.LATER}window.shown = true;"
            # `_render_and_probe` waits for a canvas, and here there must be none of a map.
            "document.body.appendChild(document.createElement('canvas'));",
            """async () => {
              for (let i = 0; i < 100 && !window.shown; i++) await new Promise((r) => setTimeout(r, 100));
              await new Promise((resolve) => setTimeout(resolve, 500));
              const made = document.querySelectorAll(".maplibregl-canvas, .de-live-problem");
              return [made.length, (window.DE.live || []).length];
            }""",
        )
        assert errors == [], errors
        assert seen == [0, 0]


class TestWhatFollowsTheCursor:
    """The position under the cursor and the outlined feature, hovered with a real pointer event."""

    #: Move onto the point at the origin, look at the map, move off it, and look again.
    PROBE = """async () => {
        const tick = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
        const find = () => window.DE && ((window.DE.live || []).at(-1) || Object.values(window.DE.maps || {})[0]);
        const drawn = () => { const map = find(); return map && map.getLayer("wells-highlight") && map.loaded(); };
        for (let tries = 0; tries < 200 && !drawn(); tries++) await tick(100);
        const map = find();
        const look = async (lngLat) => {
            const at = map.project(lngLat), box = map.getCanvas().getBoundingClientRect();
            map.getCanvasContainer().dispatchEvent(new MouseEvent("mousemove", {
                bubbles: true, clientX: box.left + at.x, clientY: box.top + at.y }));
            await tick(300);
            const outlined = map.queryRenderedFeatures({ layers: ["wells-highlight"] })
                .filter((each) => Object.values(each.state).includes(true)).map((each) => each.properties.name);
            return { outlined, position: document.querySelector(".de-cursor-position").textContent };
        };
        return { on: await look([0, 0]), off: await look([2, 1]) };
    }"""

    @pytest.mark.parametrize("where", ["notebook", "saved page"])
    def test_hovering_a_feature(self, tmp_path, where):
        """The same map does the same in both places: one point outlined, then none."""
        gpd = pytest.importorskip("geopandas")
        from shapely.geometry import Point

        wells = gpd.GeoDataFrame(
            {"name": ["A", "B"]}, geometry=[Point(0, 0), Point(-2, -1)], crs=4326
        )
        web_map = (
            WebMap(center=(0, 0), zoom=6)
            .points(wells, name="wells", size=20)
            .highlight("wells")
            .cursor_position(digits=0)
        )
        if where == "notebook":
            page_errors, _, probe = _show_in_notebook(web_map, tmp_path, self.PROBE)
        else:
            page = web_map.save(tmp_path / "map.html")
            page_errors, _, probe = _render_and_probe(
                page.as_uri(), self.PROBE, settle_ms=0
            )
        assert page_errors == [], page_errors
        assert probe["on"]["outlined"] == ["A"], probe
        assert probe["off"] == {"outlined": [], "position": "1° N, 2° E"}, probe


class _Ranges(http.server.SimpleHTTPRequestHandler):
    """A file server that sends parts of a file, which Python's own does not."""

    def log_message(self, *args):
        """Keep the test output clean."""

    def do_GET(self):
        """Answer a `Range` request with that part."""
        asked = re.match(r"bytes=(\d+)-(\d*)", self.headers.get("Range") or "")
        file = pathlib.Path(self.translate_path(self.path))
        if asked is None or not file.is_file():
            return super().do_GET()
        whole = file.read_bytes()
        first = int(asked[1])
        last = min(int(asked[2] or len(whole)), len(whole) - 1)
        self.send_response(206)
        self.send_header("Content-Range", f"bytes {first}-{last}/{len(whole)}")
        self.send_header("Content-Length", str(last - first + 1))
        self.end_headers()
        self.wfile.write(whole[first : last + 1])
        return None


class TestARasterFileReadByThePage:
    """A `cog://` layer, on a saved page and in a notebook."""

    @pytest.fixture
    def folder(self, tmp_path):
        """Serve a folder; return it with its address."""
        handler = functools.partial(_Ranges, directory=str(tmp_path))
        running = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=running.serve_forever, daemon=True).start()
        yield tmp_path, f"http://127.0.0.1:{running.server_port}"
        running.shutdown()

    @staticmethod
    def _drawn(folder):
        """Return a map of a written file, coloured red below 1000 m and blue above 3000 m."""
        from matplotlib.colors import ListedColormap
        from pyramids.dataset import Dataset

        from digitalearth.web import TileRoute

        dem = Dataset.read_file("examples/data/real_dem_mont_blanc.tif")
        blank = {"version": 8, "sources": {}, "layers": []}
        return WebMap(center=(6.865, 45.833), zoom=11, style=blank).field(
            dem,
            cmap=ListedColormap(["#ff0000", "#0000ff"], name="two"),
            vmin=1000,
            vmax=3000,
            tiles=TileRoute("cog", folder / "dem.tif"),
        )

    #: Wait until the tiles are drawn, then read the pixel in the middle of the map: Mont Blanc.
    PROBE = """async () => {
      const map = MAP;
      const drawn = () => map.loaded() && map.areTilesLoaded();
      for (let i = 0; i < 80 && !drawn(); i++) await new Promise((r) => setTimeout(r, 100));
      await new Promise((r) => setTimeout(r, 400)); // a tile fades in, and is half there meanwhile
      const pixel = await new Promise((done) => {
        map.once("render", () => {
          const gl = map.getCanvas().getContext("webgl2") || map.getCanvas().getContext("webgl");
          const at = new Uint8Array(4);
          gl.readPixels(gl.drawingBufferWidth / 2, gl.drawingBufferHeight / 2, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, at);
          done([...at]);
        });
        map.triggerRepaint();
      });
      const note = document.querySelector(".de-live-problem");
      return { pixel, note: note && note.textContent };
    }"""

    def test_a_saved_page_draws_it(self, folder):
        """The summit takes the colour of the values above the limits."""
        path, address = folder
        self._drawn(path).save(path / "m.html")
        probe = self.PROBE.replace("MAP", "Object.values(DE.maps)[0]")
        page_errors, _, seen = _render_and_probe(
            f"{address}/m.html", probe, settle_ms=500
        )
        assert page_errors == []
        assert seen == {"pixel": [0, 0, 255, 255], "note": None}

    @pytest.mark.parametrize("kind", ["int16", "int32", "float32", "uint16"])
    def test_a_packed_file_is_drawn_in_what_it_stands_for(self, folder, kind):
        """Stored as 5000 with a scale of 0.0001, 0.5 is halfway between the limits.

        It has no missing value, so the file gets a band of transparency, whose "opaque" depends on the kind of number.
        """
        import numpy as np
        from pyramids.dataset import Dataset, GeoReference

        from digitalearth.web import TileRoute

        path, address = folder
        place = GeoReference(geo=(-1.0, 0.1, 0.0, 1.0, 0.0, -0.1), epsg=4326)
        raster = Dataset.from_array(
            arr=np.full((20, 20), 5000, dtype=kind),
            geo_ref=place,
            no_data_value=None,
        )
        raster.bands.scale = [0.0001]
        blank = {"version": 8, "sources": {}, "layers": []}
        m = WebMap(center=(0, 0), zoom=7, style=blank)
        tiles = TileRoute("cog", path / "packed.tif")
        m.field(raster, cmap="gray", vmin=0, vmax=1, tiles=tiles)
        m.save(path / "m.html")
        probe = self.PROBE.replace("MAP", "Object.values(DE.maps)[0]")
        page_errors, _, seen = _render_and_probe(
            f"{address}/m.html", probe, settle_ms=500
        )
        assert page_errors == []
        assert seen == {"pixel": [128, 128, 128, 255], "note": None}

    def test_a_page_opened_from_disk_says_why_it_is_empty(self, folder):
        """The browser does not let such a page read the file beside it."""
        path, _ = folder
        page = self._drawn(path).save(path / "m.html")
        _, _, seen = _render_and_probe(
            page.as_uri(),
            "() => document.querySelector('.de-live-problem').textContent",
            settle_ms=2500,
        )
        assert "dem.tif" in seen
        assert "web server" in seen

    def test_a_notebook_draws_it(self, folder, monkeypatch):
        """With the same script, which the widget loads on demand."""
        path, address = folder
        drawn = self._drawn(path)
        monkeypatch.chdir(path)  # a notebook runs, and opens, in its own folder
        (path / "nb.html").write_text(_notebook_page(drawn), encoding="utf-8")
        probe = self.PROBE.replace("MAP", "DE.live[0]")
        page_errors, _, seen = _render_and_probe(
            f"{address}/nb.html", probe, settle_ms=3000
        )
        assert page_errors == []
        assert seen["note"] is None, seen
        assert seen["pixel"] == [0, 0, 255, 255]


class TestADarkPage:
    """The boxes on a map are light, so a page with white text must not hand its color down to them."""

    DARK = "<style>html { color-scheme: dark } body { background: #111; color: #fff }</style>"

    #: The color of the text in each kind of box, once all of them are there.
    COLORS = """async () => {
        const boxes = [".de-filter-name", ".de-ls-row", ".de-cursor-position", ".de-linked-title", ".de-bar-label",
            ".de-table td", ".maplibregl-popup-content"];
        const missing = () => boxes.filter((box) => !document.querySelector(box));
        for (let tries = 0; tries < 150 && missing().length; tries++) {
            const map = window.DE && [...(DE.live || []), ...Object.values(DE.maps || {})].at(-1);
            const canvas = map && map.loaded() && map.getCanvasContainer();
            const at = canvas && map.getCanvas().getBoundingClientRect();
            for (const type of canvas ? ["mousemove", "mousedown", "mouseup", "click"] : []) {
                canvas.dispatchEvent(new MouseEvent(type, { bubbles: true,
                    clientX: at.left + at.width / 2, clientY: at.top + at.height / 2 }));
            }
            await new Promise((resolve) => setTimeout(resolve, 100));
        }
        return Object.fromEntries(boxes.map((box) => {
            const found = document.querySelector(box);
            return [box, found && getComputedStyle(found).color];
        }));
    }"""

    @pytest.mark.parametrize("place", ["notebook", "saved page"])
    def test_every_box_keeps_dark_text(self, place, tmp_path):
        """White text on a white box cannot be read (#925)."""
        import geopandas as gpd
        from shapely.geometry import Point

        gauges = gpd.GeoDataFrame(
            {"name": ["A", "B"], "height": [1.0, 3.0]},
            geometry=[Point(0, 0), Point(2, 0)],
            crs=4326,
        )
        m = (
            WebMap(center=(0, 0), zoom=5, style=EMPTY)
            .points(gauges, name="gauges", size=20)
            .popup(["name"])
            .filter_control("gauges", "height")
            .layer_control()
            .cursor_position()
            .linked_chart("gauges", "height")
            .attribute_table("gauges", ["name", "height"])
        )
        if place == "notebook":
            errors, _, colors = _show_in_notebook(m, tmp_path, self.COLORS, self.DARK)
        else:
            page = m.save(tmp_path / "m.html")
            text = page.read_text(encoding="utf-8")
            page.write_text(
                text.replace("</head>", f"{self.DARK}</head>", 1), encoding="utf-8"
            )
            errors, _, colors = _render_and_probe(page.as_uri(), self.COLORS, 0)
        assert errors == [], errors
        # A chart's labels are in buttons, which the browser gives a black of its own.
        assert set(colors.values()) <= {"rgb(34, 34, 34)", "rgb(0, 0, 0)"}, colors


class TestTheViewersControls:
    """What a viewer can do on a saved page, with no Python behind it."""

    BLANK = {"version": 8, "sources": {}, "layers": []}

    #: Wait until the map is drawn; `shown()` then counts the features of the layer `obs` on the screen.
    READY = """
      const map = Object.values(DE.maps)[0];
      const settle = async () => {
        await new Promise((r) => setTimeout(r, 100));
        const drawn = () => map.loaded() && map.areTilesLoaded();
        for (let i = 0; i < 80 && !drawn(); i++) await new Promise((r) => setTimeout(r, 50));
      };
      const shown = async () => {
        await settle();
        const found = map.queryRenderedFeatures({ layers: ["obs"] });
        return [...new Set(found.map((f) => f.properties.n))].sort();
      };
    """

    @pytest.fixture
    def visits(self):
        """Return four numbered points in two years, one of them without a depth."""
        import geopandas as gpd
        from shapely.geometry import Point

        return gpd.GeoDataFrame(
            {"n": [1, 2, 3, 4], "depth": [5.0, 10.0, 15.0, None], "year": [1, 1, 2, 3]},
            geometry=[Point(x, 0) for x in (-3, -1, 1, 3)],
            crs=4326,
        )

    def test_a_slider_filters_the_layer(self, visits, tmp_path):
        """And the feature without a value goes once the viewer asks for one."""
        m = WebMap(center=(0, 0), zoom=4, style=self.BLANK).points(visits, name="obs")
        page = m.filter_control("obs", "depth").save(tmp_path / "m.html")
        page_errors, console, seen = _render_and_probe(
            page.as_uri(),
            f"""async () => {{ {self.READY}
              const before = await shown();
              const [from] = document.querySelectorAll(".de-filters input");
              from.value = 5;
              from.dispatchEvent(new Event("input"));
              return [before, await shown(), document.querySelector(".de-filter-text").textContent];
            }}""",
            settle_ms=0,
        )
        assert page_errors == []
        assert _ignore_network_console(console) == []
        assert seen == [[1, 2, 3, 4], [2, 3], "10 – 15"]

    def test_a_time_line_opens_on_its_first_step_and_plays(self, visits, tmp_path):
        """One layer, whatever the number of steps."""
        m = WebMap(center=(0, 0), zoom=4, style=self.BLANK)
        m.timeslider(visits, kdim="year", mode="cumulative")
        page = m.save(tmp_path / "m.html")
        ready = self.READY.replace("obs", m.layer_ids[0])
        page_errors, _, seen = _render_and_probe(
            page.as_uri(),
            f"""async () => {{ {ready}
              const first = await shown();
              document.querySelector(".de-filter-play").click();
              await new Promise((r) => setTimeout(r, 1000));
              document.querySelector(".de-filter-play").click();
              return [first, await shown()];
            }}""",
            settle_ms=0,
        )
        assert page_errors == []
        assert seen == [[1, 2], [1, 2, 3]]

    def test_a_click_and_a_box_select_features(self, visits, tmp_path):
        """And what is selected is outlined."""
        m = WebMap(center=(0, 0), zoom=4, style=self.BLANK).points(visits, name="obs")
        page = m.selectable("obs").save(tmp_path / "m.html")
        page_errors, _, seen = _render_and_probe(
            page.as_uri(),
            f"""async () => {{ {self.READY}
              await shown();
              const said = [];
              map.on("de.select", (event) => said.push(event.selected.obs));
              const edge = map.getCanvas().getBoundingClientRect();
              const mouse = (type, lng, lat, keys = {{}}) => {{
                const at = map.project([lng, lat]);
                map.getCanvasContainer().dispatchEvent(new MouseEvent(type, {{
                  bubbles: true, clientX: edge.left + at.x, clientY: edge.top + at.y, ...keys }}));
              }};
              for (const type of ["mousedown", "mouseup", "click"]) mouse(type, -1, 0);
              await settle();
              const outlined = [0, 1].map((id) => map.getFeatureState({{ source: map.getLayer("obs").source, id }}));
              const shift = {{ shiftKey: true }};
              mouse("mousedown", 0, 1, shift); mouse("mousemove", 4, -1, shift); mouse("mouseup", 4, -1, shift);
              return [said, outlined, map.getCenter().lng];
            }}""",
            settle_ms=0,
        )
        assert page_errors == []
        assert seen == [[[1], [2, 3]], [{}, {"selected:obs": True}], 0]

    def test_the_layer_panel_dims_and_hides_all_a_layer_draws(self, visits, tmp_path):
        """A layer MapLibre draws, with its outlines, and one deck.gl draws, in a group."""
        m = WebMap(center=(0, 0), zoom=4, style=self.BLANK).points(visits, name="obs")
        m.highlight("obs").deck_scatter(visits, name="deck").group(
            "All", ["obs", "deck"]
        )
        page = m.layer_control(controls=["visibility", "opacity"]).save(
            tmp_path / "m.html"
        )
        page_errors, console, seen = _render_and_probe(
            page.as_uri(),
            f"""async () => {{ {self.READY}
              await shown();
              const deck = () => {{ const {{ visible, opacity }} = map._deckSpecs[0]; return [visible, opacity]; }};
              const [first, second] = document.querySelectorAll(".de-layer input[type=range]");
              for (const slider of [first, second]) {{ slider.value = 50; slider.dispatchEvent(new Event("input")); }}
              const dimmed = [map.getPaintProperty("obs", "circle-opacity"), deck()[1]];
              const whole = document.querySelector(".de-layer-group input");
              whole.click();
              await settle();
              const off = ["obs", "obs-highlight"].map((id) => map.getLayoutProperty(id, "visibility"));
              const labels = [...document.querySelectorAll(".de-layer label")].map((e) => e.innerText);
              return [dimmed, off, deck()[0], labels];
            }}""",
            settle_ms=0,
        )
        assert page_errors == []
        assert _ignore_network_console(console) == []
        (circles, dots), off, deck_on, labels = seen
        assert (circles, off, deck_on) == (0.45, ["none", "none"], False)
        assert 0 < dots <= 0.5
        assert [label.strip() for label in labels] == ["obs", "deck"]


class TestSeveralMaps:
    """Maps that move together, on a page and in a notebook."""

    BLANK = {"version": 8, "sources": {}, "layers": []}

    #: Wait until both maps are drawn; `look()` says where a map looks.
    READY = """
      const pause = (ms) => new Promise((r) => setTimeout(r, ms));
      const until = async (ready) => { for (let i = 0; i < 300 && !ready(); i++) await pause(50); };
      const look = (map) => [Math.round(map.getCenter().lng), Math.round(map.getCenter().lat), map.getZoom()];
    """

    def _map(self, **options):
        """Return a map without a basemap."""
        return WebMap(style=self.BLANK, **options)

    def test_panels_on_a_page_move_together(self, tmp_path):
        """They open where the first does, and it does not matter which one is moved."""
        from digitalearth.web import panels

        places = [(5, 52), (0, 0), (9, 9)]
        maps = [self._map(center=place, zoom=4) for place in places]
        page = panels(*maps, cols=2).save(tmp_path / "m.html")
        page_errors, _, seen = _render_and_probe(
            page.as_uri(),
            f"""async () => {{ {self.READY}
              await until(() => DE.groups && [...DE.groups.values()][0]?.maps.length === 3);
              const maps = Object.values(DE.maps);
              const opened = maps.map(look);
              maps[2].jumpTo({{ center: [20, 10], zoom: 6 }});
              const tops = [...document.querySelectorAll(".de-panel")].map((e) => e.getBoundingClientRect().top);
              return [opened, maps.map(look), new Set(tops).size];
            }}""",
            settle_ms=0,
        )
        assert page_errors == []
        assert seen == [[[5, 52, 4]] * 3, [[20, 10, 6]] * 3, 2]

    @pytest.mark.parametrize("steep", [0, 1], ids=["first", "second"])
    @pytest.mark.parametrize("together", ["panels", "swipe"])
    def test_maps_that_move_together_tilt_as_far(self, tmp_path, together, steep):
        """One that may tilt to 85 degrees takes the others along, though they stop at 60 by themselves."""
        from digitalearth import web

        tilts = [{}, {}]
        tilts[steep] = {"pitch": 75}
        maps = [
            WebMap(center=(5, 52), zoom=4, style=EMPTY, **tilt).graticule(name="here")
            for tilt in tilts
        ]
        page = getattr(web, together)(*maps).save(tmp_path / "pair.html")
        page_errors, _, seen = _render_and_probe(
            page.as_uri(),
            f"""async () => {{ {self.READY}
              const maps = () => Object.values(DE.maps);
              await until(() => maps().length === 2 && maps().every((map) => map._deReady));
              const tilts = () => maps().map((map) => map.getPitch());
              const seen = [tilts(), maps().map((map) => map.getMaxPitch())];
              maps()[{steep}].jumpTo({{ pitch: 80 }});
              seen.push(tilts());
              return seen;
            }}""",
            settle_ms=200,
        )
        assert page_errors == []
        opened = 75 if steep == 0 else 0
        assert seen == [[opened, opened], [85, 85], [80, 80]]

    def test_an_exported_notebook_draws_them(self, tmp_path):
        """The page of a cell without widgets, with a basemap whose style is fetched, from a server as a reader does."""
        import geopandas as gpd
        from shapely.geometry import Point

        from digitalearth.web import panels

        here = gpd.GeoDataFrame(geometry=[Point(5, 52)], crs=4326)
        maps = [
            WebMap(center=(5, 52), zoom=4, style=style).points(here, name="here")
            for style in ("light", "dark")
        ]
        layout = panels(*maps)
        bundle = layout._repr_mimebundle_()
        cell = (bundle[0] if isinstance(bundle, tuple) else bundle)["text/html"]
        (tmp_path / "nb.html").write_text(
            f"<!DOCTYPE html><html><body><div>{cell}</div></body></html>",
            encoding="utf-8",
        )
        handler = functools.partial(_Ranges, directory=str(tmp_path))
        running = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=running.serve_forever, daemon=True).start()
        page_errors, _, seen = _render_and_probe(
            f"http://127.0.0.1:{running.server_port}/nb.html",
            f"""async () => {{ {self.READY}
              const maps = () => Object.values(DE.maps);
              await until(() => maps().length === 2 && maps().every((map) => map.getLayer("here")));
              return maps().map((map) => !!map.getLayer("here"));
            }}""",
            settle_ms=0,
        )
        running.shutdown()
        assert page_errors == []
        assert seen == [True, True]

    @pytest.mark.parametrize("loader", ["", AMD_LOADER], ids=["plain", "amd"])
    def test_every_map_of_an_exported_notebook_draws_its_gpu_layer(
        self, tmp_path, loader
    ):
        """A second copy of deck.gl on the page would break the layers the first one drew."""
        import geopandas as gpd
        import pandas as pd
        from shapely.geometry import Point

        here = gpd.GeoDataFrame(
            geometry=[Point(8, 50), Point(8.01, 50), Point(8.02, 50.01)], crs=4326
        )
        cells = [
            WebMap(center=(8.01, 50), zoom=11, style=EMPTY, inline="static", height=200)
            .hexbin(here, radius=500, name=f"bins-{index}")
            ._repr_mimebundle_()["text/html"]
            for index in range(2)
        ]
        # deck.gl looks for the H3 library once, while it loads, which the first map has it do.
        cells.append(
            WebMap(
                center=(8.69, 49.41), zoom=9, style=EMPTY, inline="static", height=200
            )
            .cells(pd.DataFrame({"h3": ["851faa9bfffffff"]}), color="#ff0000")
            ._repr_mimebundle_()["text/html"]
        )
        page = tmp_path / "nb.html"
        page.write_text(
            f"<html><head>{loader}</head><body>{''.join(cells)}</body></html>",
            encoding="utf-8",
        )
        page_errors, _, seen = _render_and_probe(
            page.as_uri(),
            f"""async () => {{ {self.READY}
              const maps = () => Object.values(DE.maps || {{}});
              const drawn = (map) => map._deOverlay?._deck.props.layers.every((layer) => layer.isLoaded);
              await until(() => maps().length === 3 && maps().every(drawn));
              const colored = (map) => {{
                map.triggerRepaint();
                return new Promise((done) => map.once("render", () => {{
                  const gl = map.getCanvas().getContext("webgl2") || map.getCanvas().getContext("webgl");
                  const pixels = new Uint8Array(4 * gl.drawingBufferWidth * gl.drawingBufferHeight);
                  gl.readPixels(0, 0, gl.drawingBufferWidth, gl.drawingBufferHeight, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
                  done(pixels.some((value, index) => index % 4 === 0 && value > 0));
                }}));
              }};
              const colors = [];
              for (const map of maps()) colors.push(await colored(map));
              // The script is fetched and put in the page, and its last line names its address.
              const copies = [...document.scripts].filter((each) => each.text.slice(-200).includes("/deck.gl@"));
              return {{ colors, copies: copies.length }};
            }}""",
            settle_ms=0,
        )
        assert page_errors == []
        assert seen == {"colors": [True, True, True], "copies": 1}

    def test_a_swipe_in_a_notebook(self, tmp_path):
        """Each map is a widget, and both lie in one cell. Each half of it belongs to one map."""
        from digitalearth.web import swipe

        layout = swipe(self._map(center=(5, 52), zoom=4), self._map())
        layout.render()
        cells, scripts = "", ""
        for index, web_map in enumerate(layout.maps):
            # What `render()` told the widget, on the page a notebook makes of it.
            web_map.render = lambda shown=web_map._widget: shown
            page = _notebook_page(web_map).replace('id="cell"', f'id="cell{index}"')
            page = page.replace(
                'getElementById("cell")', f'getElementById("cell{index}")'
            )
            style, script = page.split("<style>", 1)[1].split("</style>", 1)
            cells += f'<div id="cell{index}" style="grid-area: 1 / 1 / 2 / 2"></div>'
            scripts += script.replace("</body></html>", "")
        path = tmp_path / "nb.html"
        path.write_text(
            f'<!DOCTYPE html><html><body><style>{style}</style><div style="display: grid">{cells}</div>{scripts}'
            "</body></html>",
            encoding="utf-8",
        )
        page_errors, _, seen = _render_and_probe(
            path.as_uri(),
            f"""async () => {{ {self.READY}
              await until(() => DE.groups && [...DE.groups.values()][0]?.maps.length === 2);
              await until(() => document.querySelector(".de-swipe-divider"));
              const maps = [...DE.groups.values()][0].maps;
              const edge = document.querySelector("#cell0").getBoundingClientRect();
              const over = (share) => {{
                const hit = document.elementFromPoint(edge.left + edge.width * share, edge.top + 200);
                return hit.closest("[id^=cell]").id;
              }};
              return [maps.map(look), over(0.25), over(0.75), !!document.querySelector(".de-live-problem")];
            }}""",
            settle_ms=0,
        )
        assert page_errors == []
        assert seen[0][0] == seen[0][1]
        assert seen[1:] == ["cell0", "cell1", False]


class TestThematicExpressions:
    """MapLibre reports an expression it cannot read as an event, and draws nothing."""

    def test_the_page_reads_what_is_written(self, tmp_path):
        """Two columns in one colour, and formatted labels in order of a column."""
        import geopandas as gpd
        from shapely.geometry import box

        from digitalearth.web import DetailField, LabelPlacement

        cells = gpd.GeoDataFrame(
            {"a": [1.0, 2.0, 3.0], "b": [3.0, None, 9.0], "n": [1200.4, 5.6, 70.25]},
            geometry=[box(i, 0, i + 1, 1) for i in (-2, 0, 2)],
            crs=4326,
        )
        fonts = "https://demotiles.maplibre.org/font/{fontstack}/{range}.pbf"
        style = {"version": 8, "glyphs": fonts, "sources": {}, "layers": []}
        square = [["#ff0000", "#0000ff"], ["#00ff00", "#ffffff"]]
        m = WebMap(center=(0.5, 0.5), zoom=5, style=style).cursor_position()
        m.bivariate(cells, "a", "b", name="cells", n=2, matrix=square)
        text = DetailField("n", kind="number", digits=0, suffix=" people")
        m.labels(cells, text, name="names", placement=LabelPlacement(priority="n"))
        page = m.save(tmp_path / "m.html")
        page_errors, console, seen = _render_and_probe(
            page.as_uri(),
            """() => {
              const map = Object.values(DE.maps)[0];
              const colors = {};
              for (const { properties, layer } of map.queryRenderedFeatures({ layers: ["cells"] })) {
                const { r, g, b } = layer.paint["fill-color"];
                colors[properties.a] = [r, g, b].map((part) => Math.round(part * 255));
              }
              const labels = map.queryRenderedFeatures({ layers: ["names"] });
              const written = labels.map((each) => String(each.layer.layout["text-field"]));
              return { colors, names: !!map.getLayer("names"), written: [...new Set(written)].sort() };
            }""",
            settle_ms=1500,
        )
        assert page_errors == []
        assert [line for line in console if "layers." in line] == []
        assert seen["names"] is True, (
            "a layer with an expression it cannot read is left out"
        )
        assert set(seen["written"]) <= {"1,200 people", "6 people", "70 people"}
        assert seen["written"], "the labels are on the map"
        assert seen["colors"] == {
            "1": [255, 0, 0],
            "2": [204, 204, 204],
            "3": [255, 255, 255],
        }


class TestAValueInAPage:
    """What is in the data is shown, never run."""

    def test_a_value_that_ends_a_script_does_not_run(self, tmp_path):
        """On the page a plain map is written to. It ran when the page was opened."""
        import geopandas as gpd
        from shapely.geometry import Point

        hostile = "</script><script>window.pwned = true</script>"
        data = gpd.GeoDataFrame({"n": [hostile]}, geometry=[Point(0, 0)], crs=4326)
        m = WebMap(style={"version": 8, "sources": {}, "layers": []}).points(data)
        page = m.save(tmp_path / "m.html")
        page_errors, _, seen = _render_and_probe(
            page.as_uri(),
            "() => [window.pwned === true, document.querySelectorAll('canvas').length]",
            settle_ms=500,
        )
        assert page_errors == []
        assert seen == [False, 1]


#: Read the colour the map has at a place, in the frame it was drawn in: the canvas is cleared after each.
_COLOUR_AT = """
const map = Object.values(DE.maps)[0];
const colourAt = (place) => new Promise((resolve) => {
  map.once("render", () => {
    const gl = map.painter.context.gl;
    const at = map.project(place);
    const pixel = new Uint8Array(4);
    const ratio = gl.drawingBufferWidth / map.getContainer().clientWidth;
    gl.readPixels(at.x * ratio, gl.drawingBufferHeight - at.y * ratio, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, pixel);
    resolve([...pixel].slice(0, 3));
  });
  map.triggerRepaint();
});
"""


class TestDrawnByOurOwnScripts:
    """What no engine draws for us: mixed layers, small charts, splats, and the panels that follow the map."""

    @staticmethod
    def _probe(web_map, folder, script):
        """Save a map, open it, and return what an async `script` returns.

        Args:
            web_map: The map.
            folder: Where to save it.
            script: The body of an async function, which has `map` and `colourAt`.
        """
        path = web_map.save(folder / "map.html")
        errors, console, probe = _render_and_probe(
            path.as_uri(), f"async () => {{ {_COLOUR_AT} {script} }}", settle_ms=2500
        )
        assert errors == []
        assert _ignore_network_console(console) == []
        return probe

    @staticmethod
    def _blank(**options):
        """Return a map with a white ground, which needs nothing from the network."""
        ground = {
            "id": "ground",
            "type": "background",
            "paint": {"background-color": "#ffffff"},
        }
        style = {"version": 8, "sources": {}, "layers": [ground]}
        return WebMap(style=style, **options)

    def test_a_layer_is_mixed_with_what_is_under_it(self, tmp_path):
        """Yellow on half grey is half yellow, and a solid layer above both stays as it is."""
        import geopandas as gpd
        from shapely.geometry import box

        def area(*corners):
            """Return one rectangle."""
            return gpd.GeoDataFrame(geometry=[box(*corners)], crs=4326)

        m = self._blank().polygons(area(0, 0, 4, 4), color="#808080", opacity=1)
        m.polygons(area(1, 1, 3, 3), color="#ffff00", opacity=1, name="mixed")
        m.polygons(area(1.8, 1.8, 2.2, 2.2), color="#0000ff", opacity=1)
        m.blend("mixed", "multiply")
        script = "return [await colourAt([1.4, 1.4]), await colourAt([2, 2]), await colourAt([0.5, 0.5])];"
        mixed, above, under = self._probe(m, tmp_path, script)
        assert mixed == pytest.approx([128, 128, 0], abs=2)
        assert (above, under) == ([0, 0, 255], [128, 128, 128])

    def test_a_chart_shows_its_parts(self, tmp_path):
        """Half red and half blue: the first part is on the right."""
        import geopandas as gpd
        from shapely.geometry import Point

        town = gpd.GeoDataFrame({"a": [1], "b": [1]}, geometry=[Point(5, 52)], crs=4326)
        m = self._blank(center=(5, 52), zoom=8)
        m.feature_charts(town, ["a", "b"], colors=["#ff0000", "#0000ff"], size=60)
        script = """
        const at = map.project([5, 52]);
        const beside = (x) => map.unproject([at.x + x, at.y]);
        return [await colourAt(beside(15)), await colourAt(beside(-15)), await colourAt(beside(60))];
        """
        assert self._probe(m, tmp_path, script) == [
            [255, 0, 0],
            [0, 0, 255],
            [255, 255, 255],
        ]

    def test_the_nearer_splat_covers_the_other(self, tmp_path):
        """Seen from above, the higher one is nearer, whichever is listed first."""
        m = self._blank(center=(5, 52), zoom=17)
        m.gaussian_splats(
            [[0, 0, 30], [0, 0, 1]],
            [[15, 15, 1], [15, 15, 1]],
            at=(5, 52),
            colors=[[1, 0, 0], [0, 0, 1]],
        )
        red, green, blue = self._probe(m, tmp_path, "return await colourAt([5, 52]);")
        assert (red, green, blue) == pytest.approx((255, 0, 0), abs=15)

    def test_the_table_and_the_chart_follow_the_map(self, tmp_path):
        """A row selects its feature, a bar filters the layer, and both list what is left."""
        import geopandas as gpd
        from shapely.geometry import Point

        wells = gpd.GeoDataFrame(
            {"use": ["farm", "town", "town"]},
            geometry=[Point(x, 52) for x in (5, 6, 7)],
            crs=4326,
        )
        m = self._blank().points(wells, name="wells")
        m.attribute_table("wells").linked_chart("wells", "use")
        script = """
        const rest = () => new Promise((resolve) => setTimeout(resolve, 1500));
        const rows = () => [...document.querySelectorAll(".de-table tbody tr")];
        const counts = () => [...document.querySelectorAll(".de-bar-count")].map((each) => each.textContent);
        const seen = { rows: rows().length, counts: counts() };
        rows()[1].click();
        seen.selected = [...map._deSelection.layers.get("wells").chosen];
        seen.marked = rows().map((row) => row.className);
        document.querySelector(".de-bar").click();
        await rest();
        return { ...seen, left: rows().length, now: counts() };
        """
        assert self._probe(m, tmp_path, script) == {
            "rows": 3,
            "counts": ["2", "1"],
            "selected": [1],
            "marked": ["", "de-chosen", ""],
            "left": 2,
            "now": ["2", "0"],
        }

    def test_a_picture_is_saved_while_a_loop_runs(self, tmp_path):
        """A cell of a notebook runs in an event loop, and saves a map as a script does (#887)."""
        import asyncio

        import geopandas as gpd
        from PIL import Image
        from playwright.async_api import Error
        from shapely.geometry import box

        areas = gpd.GeoDataFrame(geometry=[box(-20, -20, 20, 20)], crs=4326)
        m = self._blank().polygons(areas, color="#00aa00", opacity=1)

        async def cell():
            """Save as a cell does."""
            return m.save(tmp_path / "map.png")

        try:
            path = asyncio.run(cell())
        except Error as error:  # the browser is not installed
            pytest.skip(f"Chromium not available for Playwright: {error}")
        picture = Image.open(path).convert("RGB")
        assert picture.size == (1024, 768)
        assert picture.getpixel((512, 384)) == (0, 170, 0)

    def test_a_printed_map_has_its_layers(self, tmp_path):
        """The page is drawn by a browser, and the map is in the middle of it."""
        import geopandas as gpd
        from PIL import Image
        from playwright.sync_api import Error
        from shapely.geometry import box

        areas = gpd.GeoDataFrame(geometry=[box(0, 0, 4, 4)], crs=4326)
        m = self._blank().polygons(areas, color="#00aa00", opacity=1).navigation()
        try:
            path = m.save_print(tmp_path / "map.png", paper=(100, 80), dpi=96)
        except Error as error:  # the browser is not installed
            pytest.skip(f"Chromium not available for Playwright: {error}")
        page = Image.open(path).convert("RGB")
        assert page.getpixel((page.width // 2, page.height // 2)) == (0, 170, 0)
        assert page.getpixel((3, 3)) == (255, 255, 255)
