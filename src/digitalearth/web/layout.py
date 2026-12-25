"""Several web maps in one figure: side by side, or one swiped over the other.

:func:`panels` and :func:`swipe` are functions because they compose maps. They have the names they have on the
interactive tier, and return a :class:`MapLayout`, which shows itself in a notebook and saves itself as one page. The
maps are kept together by the page, so a saved page moves them together too.
"""

import pathlib
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from digitalearth.web.output.htmldoc import HtmlDocument

__all__ = ["MapLayout", "panels", "swipe"]

#: What a layout's page is called when nobody says.
_TITLE = "Digital-Earth maps"


@dataclass(frozen=True)
class MapLayout:
    """Several maps shown as one, made by :func:`panels` or :func:`swipe`.

    Attributes:
        maps: The maps, in reading order.
        cols: How many are in a row. `None` puts the second over the first, with a divider between them.
        link: Whether moving one map moves the others. Linked maps share one camera, so of several with a `tour()` a
            saved page plays only the first one's.

    Examples:
        - A layout knows its maps, and writes them as one page:
            ```python
            >>> from digitalearth.web import WebMap, panels
            >>> pair = panels(WebMap(zoom=3), WebMap(zoom=3, style="dark"))
            >>> len(pair.maps), pair.cols
            (2, 2)
            >>> pair.to_html().count('class="de-panel"')
            2

            ```
    """

    maps: tuple[Any, ...]
    cols: int | None
    link: bool = True
    _group: str = field(default_factory=lambda: f"maps-{uuid.uuid4().hex}", repr=False)

    def render(self) -> Any:
        """Build the maps as one notebook widget.

        Returns:
            An `ipywidgets.GridBox` of the maps' widgets.
        """
        import ipywidgets

        shown = []
        for index, each in enumerate(self.maps):
            shown.append(each.render())
            # The map's own widget: a time slider or a basemap picker is wrapped around it.
            for name, *arguments in self._calls(index):
                each._widget.add_call(name, *arguments)
        columns = f"repeat({self.cols or 1}, minmax(0, 1fr))"
        if self.cols is None:
            for widget in shown:
                widget.layout.grid_area = "1 / 1 / 2 / 2"
        return ipywidgets.GridBox(
            children=shown,
            layout=ipywidgets.Layout(
                width="100%", grid_template_columns=columns, grid_gap="8px"
            ),
        )

    def _calls(self, index: int) -> list[tuple]:
        """Return what a map of the layout is told in a notebook.

        Args:
            index: Its place in the layout.

        Returns:
            The calls, each with its arguments.
        """
        calls: list[tuple] = (
            [("linkCamera", self._group, index == 0)] if self.link else []
        )
        if self.cols is None and index == 1:
            calls.append(("swipeOver",))
        return calls

    def to_html(
        self, *, title: str = _TITLE, height: int = 600, offline: bool = False
    ) -> str:
        """Return the maps as one standalone page.

        Args:
            title: The page's title.
            height: The height of each map, in pixels.
            offline: Whether to write maplibre-gl into the page, so it opens without a network. It is fetched now.

        Returns:
            The HTML.

        Raises:
            RuntimeError: when `offline=True` and a file cannot be fetched.
        """
        return self._page(title=title, height=height, offline=offline)

    def save(
        self,
        path: Any,
        *,
        title: str = _TITLE,
        height: int = 600,
        offline: bool = False,
    ) -> pathlib.Path:
        """Write the maps as one standalone page.

        Args:
            path: Where to write the `.html` file.
            title: The page's title.
            height: The height of each map, in pixels.
            offline: Whether to write maplibre-gl into the page, so it opens without a network. It is fetched now.

        Returns:
            The path that was written.

        Raises:
            RuntimeError: when `offline=True` and a file cannot be fetched.
        """
        out = pathlib.Path(path)
        page = self._page(
            title=title, height=height, offline=offline, base_dir=str(out.parent)
        )
        out.write_text(page, encoding="utf-8")
        return out

    def _page(
        self, *, title: str, height: int, offline: bool, base_dir: str | None = None
    ) -> str:
        """Build the page.

        Args:
            title: The page's title.
            height: The height of each map, in pixels.
            offline: Whether to write maplibre-gl into the page.
            base_dir: The folder the page is written into, which tiles beside it are addressed from.

        Returns:
            The HTML.
        """
        from digitalearth.web.output.export import ExportMixin

        page = self._document(height, base_dir=base_dir).render(title=title)
        return ExportMixin._inline_offline_assets(page) if offline else page

    def _document(
        self, height: int, *, base_dir: str | None = None, named: str = "de"
    ) -> HtmlDocument:
        """Lay the maps out in a document.

        Args:
            height: The height of each map, in pixels.
            base_dir: The folder the page is written into, which tiles beside it are addressed from.
            named: What the names of the page's elements start with. Several layouts in one notebook share a page, and
                each needs names of its own.

        Returns:
            The document, to be written as a page or into a cell.
        """
        states = [
            each._build_map_widget(base_dir=base_dir, live=False).to_dict()
            for each in self.maps
        ]
        animations = played(self.maps, linked=self.link)
        if self.cols is None:
            return HtmlDocument.swipe(
                *states, height=height, animations=animations, named=named
            )
        return HtmlDocument.side_by_side(
            states,
            animations,
            cols=self.cols,
            height=height,
            group=self._group if self.link else None,
            named=named,
        )

    def _repr_mimebundle_(self, include: Any = None, exclude: Any = None) -> Any:
        """Show the maps in a notebook cell, honouring the `web.inline` option as one map does.

        Args:
            include: The mime types the notebook asks for.
            exclude: The mime types it asks to leave out.

        Returns:
            The live widget, with the standalone page beside it for a notebook that is exported or has no widgets.
        """
        from digitalearth.web.core.base import _DEFAULT_HEIGHT

        height = max(each.height or _DEFAULT_HEIGHT for each in self.maps)
        # Written into the cell itself, as one map is: in an `<iframe srcdoc>` MapLibre never finishes loading the style
        # of a basemap.
        page = self._document(height, base_dir=".", named=self._group).render_cell()
        if self.maps[0]._resolve_inline_mode() == "static":
            return {"text/html": page, "text/plain": repr(self)}
        bundle = self.render()._repr_mimebundle_(include=include, exclude=exclude)
        data, *metadata = bundle if isinstance(bundle, tuple) else (bundle,)
        data = {**data, "text/html": page}
        return (data, *metadata) if metadata else data


def played(maps: Sequence[Any], *, linked: bool) -> list[dict[str, Any] | None]:
    """Return what each map of a page plays by itself.

    Args:
        maps: The maps.
        linked: Whether they share a camera. Then only the first tour is played: a second one would pull the camera
            away from it, over and over.

    Returns:
        An animation per map, or `None`.
    """
    animations = [each._animation_spec() for each in maps]
    touring = [held for held in animations if held and held.get("camera")]
    if linked:
        for held in touring[1:]:
            held["camera"] = None
    return animations


def panels(*maps: Any, cols: int | None = None, link: bool = True) -> MapLayout:
    """Show several maps side by side, moving together.

    Args:
        *maps: Two or more :class:`~digitalearth.web.map.WebMap`.
        cols: How many are in a row; the rest go below. `None` puts all of them in one row.
        link: Whether panning, zooming or tilting one map does the same to the others, as far as any of them can be
            tilted. They open where the first does, and of several with a `tour()` a saved page plays only the first
            one's.

    Returns:
        The layout. A notebook shows it, and `save()` writes one page.

    Raises:
        ValueError: when fewer than two maps are given, or `cols` is not a whole number above 0.

    Examples:
        - Three maps, two in a row:
            ```python
            >>> from digitalearth.web import WebMap, panels
            >>> panels(WebMap(), WebMap(), WebMap(), cols=2).cols
            2

            ```

    See Also:
        swipe: lays one map over another.
        digitalearth.interactive.app.layout.panels: the same on the interactive tier.
    """
    if len(maps) < 2:
        raise ValueError(
            f"panels() lays out two or more maps; got {len(maps)}. One map shows and saves itself."
        )
    if cols is None:
        cols = len(maps)
    if isinstance(cols, bool) or not isinstance(cols, int) or cols < 1:
        raise ValueError(
            f"panels() cols must be a whole number of maps in a row; got {cols!r}"
        )
    return MapLayout(maps=maps, cols=min(cols, len(maps)), link=link)


def swipe(before: Any, after: Any) -> MapLayout:
    """Lay one map over another, with a divider to drag between them.

    For two states of one place: before and after an event, two dates, two basemaps. The two maps move together, and
    both tilt as far as the one that tilts furthest. A saved page plays their `trips()`, and the `tour()` of the first
    that has one.

    Args:
        before: The map to the left of the divider.
        after: The map to the right of it.

    Returns:
        The layout. A notebook shows it, and `save()` writes one page.

    Raises:
        ValueError: when a map has a time slider or a basemap picker around it, which would not let the two maps lie
            exactly over each other.

    Examples:
        - Two basemaps of one place:
            ```python
            >>> from digitalearth.web import WebMap, swipe
            >>> pair = swipe(WebMap(style="light"), WebMap(style="dark"))
            >>> len(pair.maps), pair.cols, pair.link
            (2, None, True)
            >>> pair.to_html(title="Light and dark").count("<title>Light and dark</title>")
            1

            ```

    See Also:
        panels: shows maps side by side.
        digitalearth.web.save_swipe: writes the same page in one call.
    """
    for side, each in (("before", before), ("after", after)):
        if each._temporal is not None or each._basemap_picker is not None:
            raise ValueError(
                f"swipe() cannot lay out the {side} map: its time slider or basemap picker sits around the map, so the "
                "two would not lie over each other. Give it a map of one step, or use panels()"
            )
    return MapLayout(maps=(before, after), cols=None)
