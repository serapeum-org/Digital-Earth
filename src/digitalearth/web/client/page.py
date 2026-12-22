"""PageWriter — the one place a map becomes a standalone page.

Two scripts can draw a saved map. py-maplibregl's own is used for a plain map. A map that does something by itself — an
animation, a highlight under the cursor — needs the tier's own runtime, because the other never exposes the map to a
script beside it. Which of the two a map needs used to be decided in three places; it is decided here.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = ["PageWriter"]

#: The height a page gives its map when nobody asks for one, in CSS pixels.
_PAGE_HEIGHT = 600


@dataclass(frozen=True)
class PageWriter:
    """Writes one built map as an HTML document.

    Attributes:
        widget: The built map widget, whose recorded state the page replays.
        animation: What the page plays by itself — trajectories, a camera tour — or ``None``.
    """

    widget: Any
    animation: Mapping[str, Any] | None = None

    @property
    def uses_own_runtime(self) -> bool:
        """Whether the page is drawn by the tier's own script.

        Returns:
            ``True`` when the map does something py-maplibregl's page cannot host.
        """
        return self.animation is not None

    def html(
        self,
        *,
        title: str,
        height: int | None = None,
        container_id: str | None = None,
        **kwargs: Any,
    ) -> str:
        """Return the document.

        Args:
            title: The document's title.
            height: The map's height in CSS pixels; ``None`` takes the page's own default.
            container_id: An id for the map's element. Several maps injected into one notebook page would otherwise
                share one and draw over each other (#642). ``None`` keeps the usual id, which is right for a page of
                its own.
            **kwargs: Forwarded to py-maplibregl's page, for a map it draws.

        Returns:
            The standalone HTML.
        """
        if self.uses_own_runtime:
            from digitalearth.web.output.htmldoc import HtmlDocument

            named = {} if container_id is None else {"container_id": container_id}
            return HtmlDocument.single(
                self.widget.to_dict(),
                self.animation,
                height=_PAGE_HEIGHT if height is None else height,
                **named,
            ).render(title=title)
        if height is not None:
            kwargs["style"] = f"height:{height}px;"
        document: str = self.widget.to_html(title=title, **kwargs)
        if container_id is None:
            return document
        from digitalearth.web.core.base import _with_unique_container

        return _with_unique_container(document, container_id)
