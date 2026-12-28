"""CompanionMixin — what stands beside a map or on its corner: an overview, a place search, keys for the layers.

It also holds `peek`, which looks through one layer at what is under it.
"""

from typing import TYPE_CHECKING, Any, Self

from digitalearth.base.spec import Furniture
from digitalearth.interactive.app.selection import in_box
from digitalearth.interactive.core.base import _overlaid, _require_holoviz

if TYPE_CHECKING:  # pragma: no cover - resolved by the type checker, never at runtime
    from digitalearth.interactive.core.base import InteractiveMapBase as _MixinBase
else:  # at runtime the mixin stays a plain class, so the composed MRO is unchanged
    _MixinBase = object

#: Asks MapTiler for the first place of that name and frames it, keeping the map's proportions.
_FIND_PLACE = """
const wanted = box.value.trim()
if (!wanted) return
const asked = new URLSearchParams({key, limit: "1", ...options})
const say = text => { box.value = ""; box.placeholder = text }
try {
  const answer = await fetch(`https://api.maptiler.com/geocoding/${encodeURIComponent(wanted)}.json?${asked}`)
  if (!answer.ok) return say(`The search failed (${answer.status})`)
  const [place] = (await answer.json()).features ?? []
  if (!place) return say(`No place called ${wanted}`)
  const R = 6378137, [lon, lat] = place.center
  let [w, s, e, n] = place.bbox ?? [lon - 0.01, lat - 0.01, lon + 0.01, lat + 0.01]
  if (e < w) e += 360
  const east = d => R * d * Math.PI / 180
  const north = d => R * Math.log(Math.tan(Math.PI / 4 + d * Math.PI / 360))
  const middle = [(east(w) + east(e)) / 2, (north(s) + north(n)) / 2]
  const per_pixel = Math.max(
    (east(e) - east(w)) / figure.inner_width, (north(n) - north(s)) / figure.inner_height, 1)
  const half = [per_pixel * figure.inner_width / 2, per_pixel * figure.inner_height / 2]
  figure.x_range.setv({start: middle[0] - half[0], end: middle[0] + half[0]})
  figure.y_range.setv({start: middle[1] - half[1], end: middle[1] + half[1]})
} catch (error) {
  say("The search could not reach its service")
}
"""

#: Sends the digit a viewer presses, unless they are typing it into a field.
_LISTEN = """
export function render({model}) {
  const press = event => {
    // Where the key was typed: seen from here a widget's field is only the element that hosts it.
    const at = event.composedPath()[0]
    const field = /^(INPUT|TEXTAREA|SELECT)$/.test(at.tagName) || at.isContentEditable
    if (!field && !event.ctrlKey && !event.metaKey && !event.altKey && /^[1-9]$/.test(event.key)) {
      model.send_msg(Number(event.key))
    }
  }
  document.addEventListener("keydown", press)
  model.on("remove", () => document.removeEventListener("keydown", press))
  return document.createElement("span")
}
"""


def geocoder_hook(item: Furniture, api_key: str) -> Any:
    """Return the HoloViews hook that puts a place search on the figure.

    Args:
        item: The search box as the panel describes it. The description has no key in it.
        api_key: The caller's MapTiler key.

    Returns:
        A hook, as `.opts(hooks=[...])` takes.
    """

    def draw(plot: Any, _element: Any) -> None:
        """Add the box once, however often the figure is drawn."""
        from bokeh.models import CustomJS, TextInput
        from bokeh.models.nodes import Node
        from bokeh.models.ui.panels import Panel

        figure = plot.state
        if "geocoder" in figure.tags:
            return
        options = dict(item.options)
        box = TextInput(
            placeholder=options.pop("placeholder", "Find a place"), width=180
        )
        find = CustomJS(
            args={
                "box": box,
                "figure": figure,
                "key": api_key,
                "options": {name: str(value) for name, value in options.items()},
            },
            code=_FIND_PLACE,
        )
        box.js_on_change("value", find)
        corner = str(item.anchor).replace("-", "_")
        figure.elements.append(
            Panel(
                position=getattr(Node.frame, corner),
                anchor=corner,
                width="auto",
                height="auto",
                elements=[box],
            )
        )
        figure.tags = [*figure.tags, "geocoder"]

    return draw


class CompanionMixin(_MixinBase):
    """What helps a viewer find their way on a map.

    A capability mixin of :class:`~digitalearth.interactive.map.InteractiveMap`: it is only ever composed into that
    map class, never instantiated or subclassed on its own.
    """

    #: What `overview` built, read back through the property below.
    _overview_panel: Any = None

    def geocoder(
        self,
        api_key: str,
        *,
        position: str = "top-left",
        placeholder: str | None = None,
        language: str | None = None,
        country: str | None = None,
    ) -> Self:
        """Add a box that finds a place by name and moves the map to it, in a saved page too.

        MapTiler answers the search, and needs a key: pass your own. It is kept out of the figure's description, so a
        stored figure has no search box when it is read back. A page saved from this map does hold the key, because
        the viewer's browser asks with it, so use a key that is limited to your site.

        Args:
            api_key: Your MapTiler key, for example `os.environ["MAPTILER_KEY"]`.
            position: The corner: `"top-left"`, `"top-right"`, `"bottom-left"` or `"bottom-right"`.
            placeholder: What the empty box says.
            language: The language of the names, such as `"nl"`.
            country: The country to search in, such as `"nl"`; `None` searches everywhere.

        Returns:
            The same map instance, so builder calls chain. A second call replaces the first box.

        Raises:
            ValueError: when `api_key` is empty, `position` is not a corner, or the map is not drawn in Web Mercator.

        Examples:
            - The key stays out of what is written down:
                ```python
                >>> from digitalearth.interactive import InteractiveMap
                >>> m = InteractiveMap().geocoder("my-key", country="nl")
                >>> (item,) = m.figure_spec.panels[0].furniture
                >>> item.kind, dict(item.options)
                ('geocoder', {'country': 'nl'})

                ```
        """
        self._require_web_mercator("geocoder")
        if not isinstance(api_key, str) or not api_key:
            raise ValueError(
                "geocoder() needs your MapTiler key, e.g. geocoder(os.environ['MAPTILER_KEY']); "
                "Digital-Earth ships none"
            )
        asked = {"placeholder": placeholder, "language": language, "country": country}
        options = {name: value for name, value in asked.items() if value is not None}
        item = Furniture("geocoder", anchor=position, options=options)
        self._furniture_hooks["geocoder"] = geocoder_hook(item, api_key)
        return self._record_furniture(item)

    def peek(self, layer: str, *, share: float = 0.2) -> Self:
        """Show a layer only around the pointer, to look at two layers in one place.

        The layer is hidden, and a square of it follows the pointer over whatever is under it. It needs a live kernel
        or a served app; a saved page shows the square in the middle.

        Args:
            layer: The id of a raster or a point layer.
            share: The side of the square as a share of the view's width.

        Returns:
            The same map instance, so builder calls chain.

        Raises:
            KeyError: when no layer has that id.
            ValueError: when `share` is not between 0 and 1, or the layer cannot be cut: lines and polygons would
                have to be clipped, and a layer drawn anew for each view has nothing to cut.

        Examples:
            - The state after a flood, seen through the state before:
                ```python
                >>> from digitalearth.interactive import InteractiveMap       # doctest: +SKIP
                >>> m = InteractiveMap().field(before).field(after, name="after")  # doctest: +SKIP
                >>> _ = m.peek("after")                                       # doctest: +SKIP

                ```
        """
        _, hv = _require_holoviz()
        from holoviews.streams import PointerXY, RangeXY

        self._require_layer(layer)
        if not 0 < share <= 1:
            raise ValueError(f"share={share!r} is not between 0 and 1")
        element = self.layers[self.layer_ids.index(layer)]
        if not isinstance(element, (hv.Image, hv.RGB, hv.Points)):
            raise ValueError(
                f"peek() cuts a square out of a raster or a point layer; {layer!r} is a {type(element).__name__}"
            )
        x_dim, y_dim = (dim.name for dim in element.kdims[:2])
        (left, right), (low, high) = element.range(x_dim), element.range(y_dim)

        def square(x: Any, y: Any, x_range: Any, y_range: Any) -> Any:
            """Cut the layer round the pointer, or round the middle while it is off the map."""
            seen = x_range or (left, right)
            half = abs(seen[1] - seen[0]) * share / 2
            x = (left + right) / 2 if x is None else x
            y = (low + high) / 2 if y is None else y
            cut = in_box(element, (x - half, x + half), (y - half, y + half))
            return cut.opts(visible=True)

        cut = hv.DynamicMap(square, streams=[PointerXY(), RangeXY()])
        self.set_visible(layer, False)
        return self.add_layer(cut, name=f"{layer}-peek", kind="custom:holoviews")

    def overview(self, *, position: str = "bottom-right", share: float = 0.3) -> Self:
        """Put a small map of everything in a corner, with a box that shows and moves the view.

        It works in a saved page. The two are one Panel object, :attr:`overview_panel`: Bokeh cannot place a figure
        inside another, so :meth:`save` writes the map without it. Call this when the map is complete.

        Args:
            position: The corner: `"top-left"`, `"top-right"`, `"bottom-left"` or `"bottom-right"`.
            share: The small map's side as a share of the map's.

        Returns:
            The same map instance, so builder calls chain.

        Raises:
            ValueError: when `position` is not a corner, `share` is not between 0.1 and 0.5, or the map has a
                :meth:`projection`.

        Examples:
            - A country on screen, and the continent in the corner:
                ```python
                >>> from digitalearth.interactive import InteractiveMap       # doctest: +SKIP
                >>> from digitalearth.base.spec import Bounds                 # doctest: +SKIP
                >>> m = InteractiveMap().choropleth(countries, "pop")         # doctest: +SKIP
                >>> m = m.set_bounds(Bounds(3, 50, 8, 54, 4326)).overview()   # doctest: +SKIP
                >>> m.overview_panel.save("map.html")                         # doctest: +SKIP

                ```
        """
        from digitalearth.base.controls import check_control_position
        from digitalearth.interactive.app.dashboard import _require_panel

        pn = _require_panel()
        _require_holoviz()
        check_control_position(position)
        if self._projection is not None:
            raise ValueError(
                "overview() links two Bokeh maps, and a map with a projection() is drawn by matplotlib"
            )
        if not 0.1 <= share <= 0.5:
            raise ValueError(f"share={share!r} is not between 0.1 and 0.5")
        ranges: dict[str, Any] = {}

        def remember(plot: Any, _element: Any) -> None:
            """Keep the large map's ranges, which the box in the small one moves."""
            ranges.update(x_range=plot.state.x_range, y_range=plot.state.y_range)

        def add_box(plot: Any, _element: Any) -> None:
            """Add the box to the small map, which is drawn after the large one."""
            from bokeh.models import RangeTool

            if ranges and "overview" not in plot.state.tags:
                plot.state.add_tools(RangeTool(**ranges))
                plot.state.tags = [*plot.state.tags, "overview"]

        large = self._furnished(self._projected(self._compose(self.layers)), remember)
        # Of everything, whatever the large map is framed on. The frame is set on a layer drawn alone, so the small
        # map has limits of its own.
        whole = self._fitted_box(0.03)  # type: ignore[attr-defined]
        west, east, south, north = whole.as_mpl()
        layers = _overlaid(self._compose([layer.clone() for layer in self.layers]))
        small = self._in_own_crs(layers).opts(
            hooks=[add_box],
            xlim=(west, east),
            ylim=(south, north),
            width=int(self.width * share),
            height=int(self.height * share),
            xaxis=None,
            yaxis=None,
            toolbar=None,
            title="",
            show_legend=False,
            backend="bokeh",
        )
        vertical, side = position.split("-")
        # Clear of the axes on the left and below, and of the toolbar on the right.
        room = {"top": "35px", "bottom": "65px", "left": "75px", "right": "60px"}
        corner = {
            "position": "absolute",
            vertical: room[vertical],
            side: room[side],
            "background": "white",
            "border": "1px solid #888888",
            "z-index": "10",
        }
        self._overview_panel = pn.Column(
            pn.pane.HoloViews(large, linked_axes=False),
            pn.pane.HoloViews(small, linked_axes=False, styles=corner),
            styles={"position": "relative"},
            width=self.width,
        )
        return self

    @property
    def overview_panel(self) -> Any:
        """The map with its overview, as :meth:`overview` built it, or `None` before it is called."""
        return self._overview_panel

    def layer_shortcuts(self) -> Self:
        """Let the viewer switch layers with the keys 1 to 9, in the order :meth:`layer_control` lists them.

        A digit typed into a field is left alone. It needs a live kernel or a served app.

        Returns:
            The same map instance, so builder calls chain. The keys work wherever :attr:`layer_control_panel` is shown.

        Raises:
            ValueError: when there is no layer control yet.

        Examples:
            - The control, and keys for it:
                ```python
                >>> from digitalearth.interactive import InteractiveMap       # doctest: +SKIP
                >>> m = InteractiveMap().field(dem).points(wells)             # doctest: +SKIP
                >>> m.layer_control().layer_shortcuts().layer_control_panel   # doctest: +SKIP

                ```
        """
        from digitalearth.interactive.app.dashboard import _require_panel

        pn = _require_panel()
        toggles = self._layer_toggles  # type: ignore[attr-defined]
        if toggles is None:
            raise ValueError(
                "layer_shortcuts() switches layer_control(); call that first"
            )

        class LayerKeys(pn.custom.JSComponent):  # type: ignore[name-defined]
            """Listens to the keyboard of the page it is on, and shows nothing."""

            _esm = _LISTEN

            def _handle_msg(self, digit: int) -> None:
                """Tick or untick the layer with that number."""
                offered = list(toggles.options.values())
                if 1 <= digit <= len(offered):
                    wanted = set(toggles.value) ^ {offered[digit - 1]}
                    toggles.value = [one for one in offered if one in wanted]

        self.layer_control_panel.append(LayerKeys(width=0, height=0, margin=0))  # type: ignore[attr-defined]
        return self
