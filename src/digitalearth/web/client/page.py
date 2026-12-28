"""PageWriter — the one place a map becomes a standalone page.

Two scripts can draw a saved map. py-maplibregl's own is used for a plain map. A map that does something by itself — an
animation, a highlight under the cursor — needs the tier's own runtime, because the other never exposes the map to a
script beside it. Which of the two a map needs used to be decided in three places; it is decided here.

A map in the cell of an exported notebook is always drawn by our own script: it shares the page with other maps, and
only ours loads a library once for all of them.
"""

import html
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = ["OWN_CALLS", "PageWriter"]

#: The calls only the tier's own runtime answers, each a handler in one of its `RUNTIME_SCRIPTS`. py-maplibregl's page
#: stops at a call it does not know, so a map that records one of these is drawn by ours. It does know the drawing tool,
#: `addMapboxDraw`, but leaves the mouse a hand while the viewer draws.
OWN_CALLS = frozenset(
    {
        "addAttributeTable",
        "addChartImages",
        "addCursorPosition",
        "addFilterControl",
        "addLayerPanel",
        "addLinkedChart",
        "addMapboxDraw",
        "addSplats",
        "blendLayers",
        "followData",
        "highlightLayer",
        "linkCamera",
        "playFlow",
        "selectLayer",
        "showImage",
        "showTable",
        "swipeOver",
    }
)

#: The height a page gives its map when nobody asks for one, in CSS pixels.
_PAGE_HEIGHT = 600


def _reads_a_cog(source: Mapping[str, Any]) -> bool:
    """Whether a recorded source is a raster file the page reads by itself.

    Args:
        source: The source, as `addSource` was given it.

    Returns:
        `True` for a `cog://` address.
    """
    return str(source.get("url") or "").startswith("cog://")


def _draws_numbers(layers: Sequence[Mapping[str, Any]]) -> bool:
    """Whether a recorded overlay has a layer whose mesh or table is written down in it as numbers.

    Args:
        layers: The layers of deck.gl, as `addDeckOverlay` was given them.

    Returns:
        `True` for a mesh of values, and for a table that was sent as columns. deck.gl takes those as typed arrays,
        which only our own script makes of them; a mesh that is an address is fetched by deck.gl.
    """
    return any(
        isinstance(layer.get("mesh"), Mapping)
        or (isinstance(layer.get("data"), Mapping) and "columns" in layer["data"])
        for layer in layers
    )


@dataclass(frozen=True)
class PageWriter:
    """Writes one built map as an HTML document.

    Attributes:
        widget: The built map widget, whose recorded state the page replays.
        animation: What the page plays by itself — trajectories, a camera tour — or `None`.
    """

    widget: Any
    animation: Mapping[str, Any] | None = None

    @property
    def uses_own_runtime(self) -> bool:
        """Whether the page is drawn by the tier's own script.

        Returns:
            `True` when the map does something py-maplibregl's page cannot host, or has a file, a mesh or a table that
            page cannot read.
        """
        return self.animation is not None or any(
            name in OWN_CALLS
            or (name == "addSource" and _reads_a_cog(args[1]))
            or (name == "addDeckOverlay" and _draws_numbers(args[0]))
            for name, args in self.widget.to_dict()["calls"]
        )

    def html(
        self,
        *,
        title: str,
        height: int | None = None,
        **kwargs: Any,
    ) -> str:
        """Return the document.

        Args:
            title: The document's title.
            height: The map's height in CSS pixels; `None` takes the page's own default.
            **kwargs: Options of py-maplibregl's page. `style`, the CSS of the map's box, is the one it has, and holds
                whichever script draws the map.

        Returns:
            The standalone HTML.
        """
        if self.uses_own_runtime:
            from digitalearth.web.output.htmldoc import HtmlDocument

            return HtmlDocument.single(
                self.widget.to_dict(),
                self.animation,
                height=_PAGE_HEIGHT if height is None else height,
                style=kwargs.get("style"),
            ).render(title=title)
        if height is not None:
            kwargs["style"] = f"height:{height}px;"
        return self._their_page(title=title, **kwargs)

    def cell(self, *, height: int, container_id: str) -> str:
        """Return the map as a piece of a page it shares with others, such as a cell of an exported notebook.

        It is drawn by the tier's own script, as the live widget is, so a map does the same in both.

        Args:
            height: The map's height in CSS pixels.
            container_id: An id of its own for the map's element. Two maps with one id would draw over each other
                (#642).

        Returns:
            The markup and its script.

        See Also:
            html: writes the map as a page of its own.
        """
        from digitalearth.web.output.htmldoc import HtmlDocument

        return HtmlDocument.single(
            self.widget.to_dict(),
            self.animation,
            height=height,
            container_id=container_id,
        ).render_cell()

    def _their_page(self, *, title: str, **kwargs: Any) -> str:
        """Return the document py-maplibregl writes, with no value of the map's able to end its script.

        That library writes the map's state into a script as it is. A value holding `</script>` — an attribute of the
        caller's data, or the HTML of a panel — ended the script there, and what followed it was read as markup and run.

        Args:
            title: The document's title.
            **kwargs: Options of py-maplibregl's page.

        Returns:
            The document. One whose values hold no `<` is exactly what the library writes.
        """
        page: str = self.widget.to_html(title=html.escape(title, quote=False), **kwargs)
        state = json.dumps(self.widget.to_dict())
        return page.replace(state, state.replace("<", "\\u003c"))
