"""The tier's own notebook widget: py-maplibregl records the calls, and our script draws them.

py-maplibregl's `Map` is a good recorder: it turns `add_layer` and its siblings into plain calls, for a page or a
kernel message alike. Its notebook script is a sealed bundle that never exposes the map, so nothing can be added beside
it. `map_widget_class` keeps the recorder and replaces the script with the runtime the saved pages already use,
which is why a map behaves the same in both.

**What is loaded when.** maplibre-gl comes from the installed `maplibre` package, so an ordinary map needs no more
network than its basemap. deck.gl, the drawing tool and PMTiles are fetched from the addresses the saved pages use, when
a map first needs them.
"""

import json
from functools import cache
from importlib.resources import files
from typing import Any

__all__ = ["map_widget_class", "widget_module", "widget_style"]


def _engine_file(name: str) -> str:
    """Read a file the installed `maplibre` package ships for the browser.

    Args:
        name: The file's name.

    Returns:
        Its text.
    """
    return (files("maplibre") / "srcjs" / name).read_text(encoding="utf-8")


@cache
def widget_module() -> str:
    """Assemble the JavaScript module the notebook runs.

    Returns:
        The module: maplibre-gl, the page runtime and its behaviours, the addresses of the libraries loaded on demand,
        and the widget.
    """
    from digitalearth.web.output import htmldoc

    libraries = {
        "h3": {"script": htmldoc._H3_JS},
        "deck": {"script": htmldoc._DECK_JS},
        "deckJson": {"script": htmldoc._DECK_JSON_JS},
        "draw": {"script": htmldoc._DRAW_JS, "style": htmldoc._DRAW_CSS},
        "pmtiles": {"script": htmldoc._PMTILES_JS},
        "cog": {"script": htmldoc._COG_JS},
    }
    # maplibre-gl registers itself with whatever module loader the page has. Shadowing the three names it looks for
    # leaves it one choice, the global the runtime reads. A page that has it already keeps the one it has: two copies
    # would not recognise each other's objects.
    engine = (
        "if (!globalThis.maplibregl) {\n(function (define, module, exports) {\n"
        f"{_engine_file('maplibre-gl.js')}\n"
        "}).call(globalThis);\n}\n"
    )
    return "\n".join(
        [
            engine,
            *(htmldoc._asset(name) for name in htmldoc.RUNTIME_SCRIPTS),
            f"const LIBRARIES = {json.dumps(libraries)};",
            htmldoc._asset("de_widget.js"),
        ]
    )


@cache
def widget_style() -> str:
    """Assemble the stylesheet the notebook applies.

    Returns:
        maplibre-gl's own rules, then the tier's.
    """
    from digitalearth.web.output import htmldoc

    return f"{_engine_file('maplibre-gl.css')}\n{htmldoc._asset('de_maplibre.css')}"


@cache
def map_widget_class() -> Any:
    """Return the widget class every map is drawn on.

    A subclass of py-maplibregl's widget, so everything written against that one — its recorded calls, its reported
    clicks and drawn shapes, `to_html` — works as before; only the script in the browser is ours. Built on the first
    call, because it needs the `web` extra and importing the package must not.

    Returns:
        The class.
    """
    import traitlets
    from maplibre.ipywidget import MapWidget

    class LiveMap(MapWidget):
        """A MapLibre map drawn in a notebook by the tier's own script."""

        #: What the viewer has selected: the numbers of the features by layer, and the box they were dragged with.
        selected = traitlets.Dict().tag(sync=True)

        _esm = widget_module()
        _css = widget_style()

    return LiveMap
