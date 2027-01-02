"""DashboardMixin — Panel dashboards for :class:`~digitalearth.interactive.map.InteractiveMap`.

Owns `dashboard` / `serve` / `save_app` (DI.4) and the cross-tier / pane helpers that compose extra
content beside the map: `cross_tier_pane` (a 3-D `Scene3D`, DI.4c), `deckgl_pane` (the deck.gl layers
of a `WebMap`), `matplotlib_pane` (a static `Map`), `plotly_pane`, and the generic `pane`; plus the
dashboard controls `indicator` (KPI panes),
`perspective` (a pivot over the attribute table), `explorer` (an hvPlot EDA GUI),
`reactive_frame` (a widget-driven pandas pipeline), and `notify` /
`loading_indicator` (notifications & loading state) — #683. The layer-control / attribute-table / URL-share
growth is DI.13.

Panel wraps the rendered HoloViews map plus reactive widgets into an app that serves live
(``panel serve``) and exports to a single HTML file. The reactive wiring uses ``pn.bind``:
each widget feeds a function that re-renders the map with updated style opts, so moving the cmap selector
or alpha slider updates the displayed map. ``save_app`` bakes the widget states into static HTML via
Panel's ``embed`` (subject to its combinatorial limits — documented on the method).

WASM/Pyodide export is **out** for a pyramids-backed app: GDAL/pyramids cannot run in the browser, so a
live app must be *served*, not converted. `save_app` is the path without a server (pre-rendered states only).
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import reduce
from importlib.util import find_spec
from math import prod
from operator import mul as _mul
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

from digitalearth.base.controls import (
    LAYER_CONTROLS,
    check_control_position,
    resolved_controls,
)
from digitalearth.base.guards import did_you_mean
from digitalearth.base.spec.bounds import same_crs
from digitalearth.interactive.app.viewcontrols import NamedControl, ViewControl
from digitalearth.interactive.app.viewstate import LayerChange, ViewState
from digitalearth.interactive.charts.charts import _drop_geometry
from digitalearth.interactive.core.base import _require_holoviz
from digitalearth.interactive.decoration.decoration import DEFAULT_BASEMAP_PROVIDER
from digitalearth.interactive.render.renderer import _show
from digitalearth.interactive.view.projection import _BASEMAP_RGB_GROUP

#: Basemap providers offered by the basemap switchers — the **one** list behind both the dashboard's
#: ``"basemap"`` widget and the layer-control switch, so the two cannot offer different providers. None needs a key: a
#: viewer who picks one has no way to give it.
_BASEMAP_CHOICES = list(dict.fromkeys([DEFAULT_BASEMAP_PROVIDER, "OSM", "EsriImagery"]))


def _iso(value: Any) -> str:
    """Return a value JSON has no form for as text: a date in ISO form, anything else as it prints."""
    return value.isoformat() if hasattr(value, "isoformat") else str(value)


def _view_controls(widgets: Sequence[str | ViewControl]) -> list[ViewControl]:
    """Return the controls a dashboard was asked for, with the ones asked for by name looked up.

    Args:
        widgets: Names from :data:`_DASHBOARD_WIDGETS`, and controls.

    Returns:
        The controls, in the order asked.

    Raises:
        ValueError: for a name there is no widget for, with a did-you-mean, or for two controls of one thing.
    """
    controls: list[ViewControl] = []
    for asked in widgets:
        if isinstance(asked, ViewControl):
            controls.append(asked)
        elif asked in _DASHBOARD_WIDGETS:
            controls.append(NamedControl(asked))
        else:
            raise ValueError(
                did_you_mean("dashboard widget", asked, _DASHBOARD_WIDGETS)
            )
    keys = [control.key for control in controls]
    twice = sorted({key for key in keys if keys.count(key) > 1})
    if twice:
        raise ValueError(
            f"a dashboard has one widget for each thing; got {twice} twice"
        )
    return controls


def _controls_named(
    controls: Sequence[str] | None,
    *,
    caller: str,
) -> tuple[tuple[str, ...], bool]:
    """Settle which controls a layer manager exposes, and whether the caller asked for them outright.

    One list says it on both tiers (#264): this tier once spelled the same request as one boolean per
    control, and the web tier had no way of spelling it at all.

    Args:
        controls: The caller's control names, or ``None`` for "not passed".
        caller: The public method the keyword was written on, for every message to quote.

    Returns:
        ``(controls, requested)`` — the control names to build, and whether the caller asked for them
        **outright**. The second half is what decides how a basemap switch on a non-Web-Mercator map is
        answered: a named control is a request, and is refused with the CRS; the unprompted default is
        furniture, and is dropped with a log line.

    Raises:
        ValueError: from :func:`~digitalearth.base.controls.resolved_controls`, for a name no tier has or
            one this tier cannot build.
    """
    if controls is None:
        return tuple(LAYER_CONTROLS), False
    return resolved_controls(controls, offered=LAYER_CONTROLS, caller=caller), True


#: Element type names that are a tile basemap — replaced (not stacked under) when a basemap widget picks
#: a provider, so a map that already carries tiles still responds to the switcher.
_TILE_TYPES = ("WMTS", "Tiles")


def _stop_session_handle(handle: Any, registry: list[Any]) -> None:
    """Stop one periodic-callback handle and drop it from ``registry``, tolerating an already-stopped timer.

    Pulled out of :meth:`DashboardMixin.serve`'s per-session teardown so the stop/except/deregister steps are
    not a third level of nesting inside two closures (SonarCloud ``python:S3776``). A handle with no running
    loop or already stopped raises, which is expected on teardown and swallowed.
    """
    stop = getattr(handle, "stop", None)
    if callable(stop):
        try:
            stop()
        except (ValueError, RuntimeError):  # already stopped / no running loop
            pass
    if handle in registry:
        registry.remove(handle)


def _is_existing_basemap(element: Any) -> bool:
    """True for a tile basemap already in an overlay, so the switcher drops it instead of stacking a second.

    Covers both a live ``WMTS``/``Tiles`` and the static projection ``gv.RGB`` that :meth:`_static_tile_rgb`
    stamps with :data:`_BASEMAP_RGB_GROUP`. A data ``rgb()`` layer is an ``RGB`` too but carries no basemap
    group, so it is kept — only the old basemap is replaced.
    """
    name = type(element).__name__
    return name in _TILE_TYPES or (
        name == "RGB" and getattr(element, "group", "") == _BASEMAP_RGB_GROUP
    )


def _drawn_type(layer: Any) -> str:
    """Return the name of the element type a registered layer actually draws.

    A `DynamicMap` is a wrapper: `large_image` produces `Image` frames through one, and `datashade`,
    `trajectory` and a bundled `network` produce **RGB** frames through one. Choosing the restyle branch by
    the wrapper's own type name sent `cmap` to all of them — and HoloViews refuses `cmap` on an RGB, from
    inside the callback, where `param` logs the error and the map silently stops updating (review H5).

    Args:
        layer: A registered layer.

    Returns:
        The produced element's type name where a wrapper declares one, else the layer's own. A `DynamicMap`
        that has not drawn a frame yet declares nothing, and comes back as `"DynamicMap"` — which is in
        neither style table, so such a layer is left alone until it has drawn.
    """
    produced = getattr(layer, "type", None)
    if produced is not None:
        return str(produced.__name__)
    return type(layer).__name__


#: Element type names the dashboard's ``cmap``/``alpha`` overrides apply to (the colour-mapped raster
#: elements). Their recorded style is what an override is merged over.
#:
#: A dynamic layer is classified by what it *draws* — see :func:`_drawn_type` — so a `large_image` lands
#: here through its `Image` frames while a `datashade` lands in :data:`_ALPHA_ONLY_TYPES` through its `RGB`
#: ones. Naming `DynamicMap` itself here sent `cmap` to both (review H5).
_COLOR_MAPPED_TYPES = ("Image", "QuadMesh")

#: Style keys a widget may override on a colour-mapped layer. Anything the builders recorded under these
#: keys is read back and merged *under* the widget value, so an override never silently drops the rest of
#: the styling a builder applied.
_OVERRIDABLE_STYLE = ("cmap", "clim", "alpha")

#: Element type names an override reaches that carry no scalar to colour-map: an ``RGB`` composite is
#: already three colour channels, so ``cmap``/``clim`` have nothing to act on and only the alpha of the
#: merged style applies to it. Listing it here is what keeps it from being skipped altogether.
_ALPHA_ONLY_TYPES = ("RGB",)

#: The subset of :data:`_OVERRIDABLE_STYLE` an :data:`_ALPHA_ONLY_TYPES` element can take.
_ALPHA_ONLY_STYLE = ("alpha",)

#: The dashboard's declared widget vocabulary (IN-9): the names `dashboard(widgets=...)` accepts, in the
#: order they read. Held as data so a name outside it is refused with a did-you-mean rather than silently
#: dropped, and a new widget is one builder in `_dashboard_widget_builders`, not another `elif`.
_DASHBOARD_WIDGETS: tuple[str, ...] = ("cmap", "alpha", "basemap")

#: The widget set `dashboard`/`export_plan`/`save_app` default to when the caller names none. One constant so
#: the export-size pre-check in `save_app` cannot disagree with what `dashboard` actually builds (F6).
_DEFAULT_DASHBOARD_WIDGETS: tuple[str, ...] = ("cmap", "alpha")

#: The entry-point name quoted in the Web-Mercator refusal for the dashboard's basemap widget — one spelling
#: shared by the widget builder, `_with_basemap` and `_reconcile_view` so the message cannot drift.
_DASHBOARD_BASEMAP_CONTEXT = "dashboard basemap"

#: Extensions :meth:`DashboardMixin.upload` routes to the vector reader; everything else goes to the raster
#: reader. pyramids owns the actual decode.
_VECTOR_UPLOAD_SUFFIXES = (".geojson", ".json", ".shp", ".gpkg", ".fgb", ".kml", ".gml")

#: Max memoised compositions in the one process-global ``pn.state.cache`` store every map shares. Entries
#: are keyed by ``id(self)`` so maps never collide, but this bound caps that single shared dict, not each map.
#: The finite-keyspace widgets dominate the hit rate (cmap/basemap a handful of choices, visibility a bounded
#: set), so a small LRU bound covers a session without growing unboundedly while a continuous ``alpha`` drags.
_RENDER_CACHE_MAX = 64

#: The Panel templates `dashboard(template=...)` can host the app in (IN-9): the short name → the class on
#: `panel.template`. Held as data for the same reason the widgets are.
_DASHBOARD_TEMPLATES: dict[str, str] = {
    "fast": "FastListTemplate",
    "fastgrid": "FastGridTemplate",
    "bootstrap": "BootstrapTemplate",
    "material": "MaterialTemplate",
    "vanilla": "VanillaTemplate",
}


@dataclass(frozen=True)
class ExportPlan:
    """What a ``save_app(embed=True)`` export will contain, modelled before it is written (IN-10).

    Panel's ``embed`` bakes a pre-rendered page for the cartesian product of the widgets' discrete states —
    a Select contributes one state per option, a continuous slider is *sampled* down to a few. The product
    grows fast, and past Panel's cap the export silently drops states. This states the shape up front: the
    per-widget state counts, their product, the cap, and whether the product is within it — so a caller finds
    out their app survives the trip *before* exporting rather than from a truncated file.

    Attributes:
        widgets: ``(name, state_count)`` per embedded widget, in order.
        total_states: The product of the state counts — the number of pages ``embed`` would bake.
        max_states: The cap the product is judged against (Panel warns and truncates past its own).

    Examples:
        - A colormap Select (8 options) and a sampled opacity slider (3) make 24 pre-rendered states:
            ```python
            >>> from digitalearth.interactive.app.dashboard import ExportPlan
            >>> plan = ExportPlan(widgets=(("cmap", 8), ("alpha", 3)), total_states=24, max_states=1000)
            >>> plan.total_states, plan.embeddable
            (24, True)

            ```
    """

    widgets: tuple[tuple[str, int], ...]
    total_states: int
    max_states: int

    @property
    def embeddable(self) -> bool:
        """Whether the export's state count is within the cap.

        Returns:
            ``True`` when :attr:`total_states` does not exceed :attr:`max_states`.
        """
        return self.total_states <= self.max_states

    @property
    def warning(self) -> str | None:
        """A one-line caution when the export would exceed the cap, else ``None``.

        Returns:
            The warning naming the counts and the cap, or ``None`` when the export is within it.
        """
        if self.embeddable:
            return None
        breakdown = " × ".join(f"{name}:{count}" for name, count in self.widgets)
        return (
            f"save_app(embed=True) would bake {self.total_states} states ({breakdown}), over the "
            f"{self.max_states} cap — Panel will truncate it. Drop a widget, or serve() the app instead."
        )


@dataclass(frozen=True)
class Deployment:
    """How a dashboard will be **served**, modelled before (or instead of) launching it (IN-10).

    The export side of IN-10 is modelled by :class:`ExportPlan`; this is its deployment counterpart. A
    served app is not a baked page — it is a live process with per-session state, so what matters is the
    session model, not a state count: whether a per-session ``onload`` hook runs when a viewer connects,
    whether a periodic callback refreshes the view, and how the server is scaled (threads/processes). A
    pyramids-backed app must be *served* (GDAL runs on the server), never exported to WASM/Pyodide, so this
    is the deployment a data-backed map actually uses.

    Attributes:
        title: The served app's title.
        threaded: Whether ``pn.serve`` runs each session on its own thread.
        num_procs: How many server processes to fork (``1`` keeps a single process).
        has_onload: Whether a per-session ``pn.state.onload`` hook is registered.
        periodic_ms: The refresh period in milliseconds for a ``pn.state`` periodic callback, or ``None``.

    Examples:
        - A threaded single-process deployment that refreshes every half-second:
            ```python
            >>> from digitalearth.interactive.app.dashboard import Deployment
            >>> plan = Deployment(title="rain", threaded=True, num_procs=1, has_onload=True, periodic_ms=500)
            >>> plan.live, plan.periodic_ms
            (True, 500)

            ```
    """

    title: str
    threaded: bool
    num_procs: int
    has_onload: bool
    periodic_ms: int | None

    @property
    def live(self) -> bool:
        """Whether the deployment carries any live per-session behaviour.

        Returns:
            ``True`` when an ``onload`` hook or a periodic refresh is modelled — i.e. the app does more
            than serve a static first render.
        """
        return self.has_onload or self.periodic_ms is not None

    @property
    def summary(self) -> str:
        """A one-line description of the deployment.

        Returns:
            A sentence naming the scaling and the session model.
        """
        scale = f"{self.num_procs} proc(s), {'threaded' if self.threaded else 'single-thread'}"
        refresh = (
            f"refresh {self.periodic_ms}ms"
            if self.periodic_ms is not None
            else "no refresh"
        )
        onload = "onload hook" if self.has_onload else "no onload"
        return f"serve {self.title!r}: {scale}; {onload}; {refresh}"


#: Built-in colormaps offered by the dashboard cmap selector.
_CMAP_CHOICES = [
    "viridis",
    "magma",
    "inferno",
    "plasma",
    "cividis",
    "terrain",
    "Blues",
    "RdBu_r",
]


def _require_panel() -> Any:
    """Import and return the ``panel`` module, raising an actionable error when absent.

    Returns:
        The imported ``panel`` module.

    Raises:
        ImportError: when the ``interactive`` extra (which provides panel) is not installed.
    """
    _require_holoviz()  # panel ships with the same extra; reuse its actionable message first
    import panel as pn

    return pn


if TYPE_CHECKING:  # pragma: no cover - resolved by the type checker, never at runtime
    from digitalearth.interactive.core.base import InteractiveMapBase as _MixinBase
else:  # at runtime the mixin stays a plain class, so the composed MRO is unchanged
    _MixinBase = object


def _panel_deck_spec(spec: dict[str, Any], *, keyed: bool) -> dict[str, Any]:
    """Return a copy of a deck.gl spec that Panel's front end can draw.

    Panel is stricter than deck.gl in three ways. It draws nothing at all when `mapStyle` is missing or is a
    style `dict`, and sends every URL that is not CARTO's to Mapbox. It adds pan and zoom only over a CARTO
    basemap. And it turns a list of rows into columns, which fails for rows of uneven length (paths, polygons);
    it leaves a tuple alone, and both arrive as the same JSON array.

    Args:
        spec: The deck.gl JSON spec. It is not modified.
        keyed: Whether the pane has a Mapbox key, without which only a CARTO style draws.

    Returns:
        The adapted copy.
    """
    style = spec.get("mapStyle")
    problem = None
    if isinstance(style, dict):
        problem = "Panel cannot draw a style given as a dict"
    elif style is not None and not (keyed or "carto" in style):
        problem = "without a Mapbox key Panel can only draw a CARTO style, such as WebMap(style='dark')"
    if problem is not None:
        from loguru import logger

        logger.warning(f"deckgl_pane() leaves the basemap out: {problem}")
        style = None
    layers = [
        {**layer, "data": tuple(layer["data"])}
        if isinstance(layer.get("data"), list)
        else layer
        for layer in spec.get("layers", ())
    ]
    return {"controller": True, **spec, "mapStyle": style, "layers": layers}


class DashboardMixin(_MixinBase):
    """Panel dashboard builders (DI.4): wrap the map + reactive widgets into a servable/exportable app.

    A capability mixin of :class:`~digitalearth.interactive.map.InteractiveMap`: it is only ever composed into that
    map class, never instantiated or subclassed on its own. Its methods reach the element registry, the display CRS
    and the render/save lifecycle — and the sibling mixins' methods — through ``self``, and only the composition
    supplies those.

    The ``if TYPE_CHECKING`` base declared above the class is what records that contract for a type checker: it
    resolves each ``self.<attr>`` against :class:`~digitalearth.interactive.core.base.InteractiveMapBase`, the state
    ``InteractiveMap`` inherits. At runtime that base is plain ``object``, so composing this mixin leaves the
    ``InteractiveMap`` MRO exactly what it was before the annotation.

    See Also:
        digitalearth.interactive.map.InteractiveMap: the composition that supplies the state these methods use.
        digitalearth.interactive.core.base.InteractiveMapBase: the typing-only base declared above the class.
    """

    def dashboard(
        self,
        *,
        widgets: Sequence[str | ViewControl] = _DEFAULT_DASHBOARD_WIDGETS,
        sidebar: bool = True,
        title: str = "",
        template: str | None = None,
        header: Sequence[Any] | None = None,
        modal: Sequence[Any] | None = None,
        theme: Any = None,
    ) -> Any:
        """Wrap the map and reactive widgets into a Panel layout.

        The returned object is a ``panel.viewable.Viewable``: a sidebar (or inline row) of widgets
        bound to the map's style, beside the live map. The widget set is a **declared vocabulary** (IN-9),
        :data:`_DASHBOARD_WIDGETS` — ``"cmap"`` (colormap selector), ``"alpha"`` (opacity slider),
        ``"basemap"`` (tile-provider selector, Web-Mercator-only) — so a name outside it is refused with a
        did-you-mean rather than silently dropped, and a new widget is one entry, not another ``elif``.

        Args:
            widgets: Which widgets to expose, in order. Beside the names above, a control about one layer:
                :class:`~digitalearth.interactive.RangeControl` and
                :class:`~digitalearth.interactive.CategoryControl` show some of its rows,
                :class:`~digitalearth.interactive.SearchControl` those whose text matches, and
                :class:`~digitalearth.interactive.ColumnControl` colours it by another column. They leave the map
                itself as it is, so each viewer of a served app has their own choice.
            sidebar: Lay widgets out in a left sidebar (``True``) or a top row (``False``). Ignored when
                ``template`` is given — a template has its own sidebar.
            title: Dashboard title (falls back to the map's ``title``).
            template: A Panel template to host the app in (IN-9) — ``"fast"``, ``"fastgrid"``,
                ``"bootstrap"``, ``"material"`` or ``"vanilla"``. ``None`` (default) returns the plain
                row/column layout.
            header: Objects for the template's header bar; ``None`` leaves it empty. Honoured only
                when ``template`` is given — the plain layout has no header slot.
            modal: Objects for the template's modal overlay; ``None`` leaves it empty. Template-only.
            theme: The Panel *template* theme, e.g. ``"dark"`` or ``"default"`` (distinct from the
                Bokeh plot :meth:`theme`); ``None`` leaves Panel's default. Template-only.

        Returns:
            A ``panel.viewable.Viewable`` hosting the map + widgets — a template instance when ``template``
            is given, else the row/column layout.

        Raises:
            ValueError: for an unknown widget name (with a did-you-mean), an unknown ``template`` name, or
                when ``"basemap"`` is requested on a map whose display CRS is not EPSG:3857 (Bokeh renders
                tiles in Web Mercator only).

        Examples:
            - Build a dashboard with colormap + opacity controls:
                ```python
                >>> from pyramids.dataset import Dataset                       # doctest: +SKIP
                >>> from digitalearth.interactive import InteractiveMap        # doctest: +SKIP
                >>> dem = Dataset.read_file("examples/data/acc4000.tif")       # doctest: +SKIP
                >>> app = InteractiveMap().field(dem).dashboard(widgets=("cmap", "alpha"))  # doctest: +SKIP
                >>> sorted({w.name for w in app.select()} & {"Colormap", "Opacity"})  # doctest: +SKIP
                ['Colormap', 'Opacity']

                ```
        """
        pn = _require_panel()
        controls, bindings = self._build_widgets(pn, widgets)
        chosen = {control.key: control for control in _view_controls(widgets)}

        def _view(**values: Any) -> Any:
            """Draw what the widgets add up to."""
            state = ViewState()
            for key, value in values.items():
                state = chosen[key].contribute(state, value)
            return self._render_state(state)

        view = pn.bind(_view, **bindings)
        panel_map = self._map_pane(pn, view)
        if template is not None:
            return self._templated(
                pn,
                template,
                controls,
                panel_map,
                title,
                header=header,
                modal=modal,
                theme=theme,
            )
        heading = (
            pn.pane.Markdown(f"## {title or self.title}")
            if (title or self.title)
            else None
        )
        controls_box = pn.Column(*controls) if controls else None
        if sidebar:
            body = (
                pn.Row(controls_box, panel_map) if controls_box else pn.Row(panel_map)
            )
        else:
            body = (
                pn.Column(controls_box, panel_map)
                if controls_box
                else pn.Column(panel_map)
            )
        return pn.Column(heading, body) if heading else body

    def _templated(
        self,
        pn: Any,
        template: str,
        controls: list,
        panel_map: Any,
        title: str,
        *,
        header: Sequence[Any] | None = None,
        modal: Sequence[Any] | None = None,
        theme: Any = None,
    ) -> Any:
        """Host the map and widgets in a named Panel template (IN-9), with optional header/modal/theme.

        Args:
            pn: The imported panel module.
            template: A key of :data:`_DASHBOARD_TEMPLATES` (incl. ``"fastgrid"`` → ``FastGridTemplate``).
            controls: The widget objects for the sidebar.
            panel_map: The reactive map pane for the main area.
            title: The template title (falls back to the map's ``title``).
            header: Objects for the template's header bar, or ``None`` to leave it empty.
            modal: Objects for the template's modal overlay, or ``None``.
            theme: The template theme (``"dark"``/``"default"`` or a ``panel.theme`` class), or ``None``.

        Returns:
            The instantiated Panel template.

        Raises:
            ValueError: for a template name outside the vocabulary, with a did-you-mean.
        """
        class_name = _DASHBOARD_TEMPLATES.get(template)
        if class_name is None:
            raise ValueError(
                did_you_mean(
                    "dashboard template", template, sorted(_DASHBOARD_TEMPLATES)
                )
            )
        template_class = getattr(pn.template, class_name)
        params: dict[str, Any] = {
            "title": title or self.title or "Digital-Earth",
            "sidebar": list(controls),
            "main": [panel_map],
        }
        # Only fill a slot the caller asked for, so the default call is byte-for-byte what it was.
        if header is not None:
            params["header"] = list(header)
        if modal is not None:
            params["modal"] = list(modal)
        if theme is not None:
            params["theme"] = theme
        return template_class(**params)

    def _build_widgets(self, pn: Any, widgets: Sequence[str | ViewControl]) -> tuple:
        """Construct the requested widgets and the ``pn.bind`` keyword map from the declared vocabulary.

        The vocabulary (:data:`_DASHBOARD_WIDGETS`) is consulted as data rather than branched on (IN-9), so
        a name outside it is refused with a did-you-mean (IN-13) and adding a widget is adding a builder, not
        another ``elif``.

        Args:
            pn: The imported panel module.
            widgets: Widget names, or controls, to build.

        Returns:
            ``(controls, bindings)`` — the widget objects (for layout) and the ``name -> widget``
            map passed to ``pn.bind``.

        Raises:
            ValueError: for an unknown widget name (with a did-you-mean), or when ``"basemap"`` is requested
                on a non-Web-Mercator map (Bokeh renders tiles in EPSG:3857 only).
        """
        controls, bindings = [], {}
        for control in _view_controls(widgets):
            widget = control.build(pn, self)
            controls.append(widget)
            bindings[control.key] = control.bound(widget)
        return controls, bindings

    def _dashboard_widget_builders(self, pn: Any) -> dict:
        """Return the builder for each name in the declared vocabulary :data:`_DASHBOARD_WIDGETS` (IN-9).

        Keyed by exactly the names in :data:`_DASHBOARD_WIDGETS` (pinned by
        ``test_the_widget_vocabulary_is_declared_data``), so the constant is the single source of truth the
        validation and did-you-mean read, and this just says how each declared name is built.

        Args:
            pn: The imported panel module.

        Returns:
            A ``{name: () -> widget}`` mapping over :data:`_DASHBOARD_WIDGETS`. ``"basemap"`` carries the
            Web-Mercator guard in its builder, so it refuses rather than draws a misaligned tile layer.
        """

        def _basemap() -> Any:
            # Refuse rather than draw a misaligned basemap: the widget swaps in a Bokeh tile layer, which
            # only registers with the data on a Web-Mercator map.
            self._require_web_mercator(_DASHBOARD_BASEMAP_CONTEXT)
            return pn.widgets.Select(label="Basemap", options=_BASEMAP_CHOICES)

        return {
            "cmap": lambda: pn.widgets.Select(label="Colormap", options=_CMAP_CHOICES),
            "alpha": lambda: pn.widgets.FloatSlider(
                label="Opacity", start=0.0, end=1.0, value=1.0
            ),
            "basemap": _basemap,
        }

    def _restyled_layers(
        self, overrides: dict, layers: Sequence[Any] | None = None
    ) -> list:
        """Return each layer restyled with **its own** recorded style, the widget's values over the top.

        The defect this replaces: the widget values were merged with the style of *every* colour-mapped layer
        into one dict — last layer wins — and that dict was applied to all of them through
        ``hv.opts.Image(**merged)``, which HoloViews applies per element *type*. Moving the opacity slider on a
        map with two rasters therefore gave both the second one's colormap and colour limits. A layer's style
        is the layer's, so it is applied to the layer.

        Args:
            overrides: The widget values — `cmap`, `alpha` — to apply over each layer's own style.
            layers: The layers to restyle, for a widget that shows a subset of them — the layer switcher
                hides the ones nobody ticked. `None` (the default) restyles the whole map.

        Returns:
            The layers in draw order, each carrying its own styling with the overrides on top. A layer no
            widget claims is returned unchanged.
        """
        alpha_only = {
            key: value for key, value in overrides.items() if key in _ALPHA_ONLY_STYLE
        }
        styled = []
        for layer in self.layers if layers is None else layers:
            name = _drawn_type(layer)
            if name in _COLOR_MAPPED_TYPES:
                recorded = {
                    key: value
                    for key, value in self._style_shown(layer).items()
                    if key in _OVERRIDABLE_STYLE
                }
                styled.append(layer.opts(**{**recorded, **overrides}))
            elif name in _ALPHA_ONLY_TYPES and alpha_only:
                # An RGB composite is already three colour channels: it has no scalar for a cmap or a clim
                # to map, so only the opacity reaches it.
                styled.append(layer.opts(**alpha_only))
            else:
                styled.append(layer)
        return styled

    def _with_basemap(
        self, obj: Any, provider: str, *, context: str = _DASHBOARD_BASEMAP_CONTEXT
    ) -> Any:
        """Compose ``obj`` over the ``provider`` tile layer, replacing any basemap already in it.

        The provider name is resolved through the same
        :meth:`~digitalearth.interactive.decoration.decoration.DecorationMixin._build_tiles` path ``tiles()`` uses, so
        the widget and the builder agree on provider names. Any tile element already in ``obj`` is dropped
        first — stacking a second basemap *underneath* the old one is what would make the switcher look
        inert on a map that already called ``tiles()``.

        Args:
            obj: The composed HoloViews object to draw over the basemap.
            provider: A provider name from :data:`_BASEMAP_CHOICES` (or anything ``tiles()`` accepts).
            context: The requesting entry point, quoted in the Web-Mercator refusal so the message
                names the widget the caller actually touched.

        Returns:
            The overlay with the chosen basemap underneath.

        Raises:
            ValueError: when the display CRS is not Web Mercator, or the provider name is unknown.
        """
        _, hv = _require_holoviz()
        self._require_web_mercator(context)
        # A sibling-mixin call: _build_tiles lives on DecorationMixin, which the composed InteractiveMap
        # supplies. The TYPE_CHECKING base above carries the shared state only, not the sibling mixins.
        tile_source = self._build_tiles(provider, None)  # type: ignore[attr-defined]
        if getattr(self, "_projection", None) is not None:
            # Under a non-Mercator projection Bokeh's live WMTS cannot reproject, so fetch the same static
            # reprojectable RGB the builder path (draw_tiles) uses — the widget/layer-control basemap must not
            # reintroduce the WMTS the projection path forbids. ``level`` is a Bokeh tile-only
            # option, invalid on a gv.RGB; the static basemap sits under the data by composition order below.
            tile = self._static_tile_rgb(tile_source)  # type: ignore[attr-defined]
        else:
            tile = tile_source.opts(level="underlay")
        elements = list(obj) if isinstance(obj, hv.Overlay) else [obj]
        data = [element for element in elements if not _is_existing_basemap(element)]
        return reduce(_mul, [tile, *data])

    def _reconcile_view(
        self,
        layers: Sequence[Any],
        overrides: dict,
        basemap: Any = None,
        *,
        basemap_context: str = _DASHBOARD_BASEMAP_CONTEXT,
    ) -> Any:
        """Recompose ``layers`` with ``overrides`` applied, reusing every untouched element (IN-2).

        **The one composition path every widget event takes.** The dashboard's cmap/alpha/basemap widgets and
        the layer switcher's visibility/opacity/basemap widgets used to each rebuild the overlay their own
        way — ``_render_with_overrides`` and ``_compose_visible_layers`` grew a reduce apiece beside
        ``render``'s, so a style fix had to be made in three places and a divergence between them was a bug
        waiting (detail doc gap 2). They route through here now, so there is one recipe: flush the deferred
        basemap, restyle only the layers a widget actually claims, compose, project, and drop the chosen
        basemap underneath.

        This is a reconcile rather than a rebuild: :meth:`_restyled_layers` re-``.opts()``s only the
        colour-mapped (and alpha-only) layers a widget value reaches and hands **the same element object**
        back for every other layer, so a slider tick on a two-layer map re-styles the one raster and leaves
        the points layer's element — and the hover tools and colorbar filed against it — untouched. When no
        override is in play the layers pass through with their identity intact, so a basemap switch alone
        never re-styles a thing.

        Args:
            layers: The elements to compose, bottom first — every layer for the dashboard, the chosen subset
                for the switcher.
            overrides: The widget values to apply over each layer's own recorded style (``cmap``/``alpha``);
                empty leaves every element exactly as it was.
            basemap: Provider name from a basemap ``Select``, or ``None`` to leave the basemap as built.
            basemap_context: The entry point quoted in the Web-Mercator refusal, so a basemap switch names
                the widget the caller actually touched.

        Returns:
            The composed, projected HoloViews object, over the chosen basemap when one is selected.
        """
        # Before the layers are read: a deferred basemap is one of them, so composing without flushing drew a
        # map that never had one (review H9). The theme is set on the renderer here too, so a dashboard draws
        # under the same theme a bare render would (IN-18). Both run on every call — a cache hit still flushes
        # and themes; only the expensive restyle/compose/project is memoised.
        self._flush_deferred_tiles()
        self._apply_theme()
        layers = list(layers)
        pn = _require_panel()
        store = pn.state.cache.setdefault("digitalearth.reconcile", {})
        key = (id(self), self._reconcile_key(layers, overrides, basemap))
        hit = store.get(key)
        if hit is not None:
            return hit
        obj = self._reconcile_view_uncached(layers, overrides, basemap, basemap_context)
        if (
            len(store) >= _RENDER_CACHE_MAX
        ):  # bounded LRU-ish: drop the oldest insertion
            store.pop(next(iter(store)))
        store[key] = obj
        return obj

    def _reconcile_key(
        self, layers: Sequence[Any], overrides: dict, basemap: Any
    ) -> tuple:
        """Return the hashable signature a composition is memoised under.

        Keyed on the figure generation (so any structural mutation re-keys rather than serving a stale
        overlay — see :meth:`_change`), the identity and drawn-type of each layer in draw order, the override
        items with a continuous ``alpha`` rounded to bound the keyspace, the basemap provider, and the theme.

        Args:
            layers: The elements being composed, in draw order.
            overrides: The widget values applied over each layer's recorded style.
            basemap: The basemap provider name, or ``None``.

        Returns:
            A tuple usable as a ``pn.state.cache`` key.
        """
        rounded = tuple(
            sorted(
                (k, round(v, 3) if isinstance(v, float) else v)
                for k, v in overrides.items()
            )
        )
        layer_sig = tuple((id(layer), _drawn_type(layer)) for layer in layers)
        return (self._figure_generation, layer_sig, rounded, basemap, self._theme)

    def _reconcile_view_uncached(
        self,
        layers: Sequence[Any],
        overrides: dict,
        basemap: Any,
        basemap_context: str,
    ) -> Any:
        """Do the restyle / compose / project / basemap work :meth:`_reconcile_view` memoises.

        Args:
            layers: The elements to compose, bottom first.
            overrides: The widget values to apply over each layer's recorded style.
            basemap: Provider name from a basemap ``Select``, or ``None``.
            basemap_context: The entry point quoted in the Web-Mercator refusal.

        Returns:
            The composed, projected HoloViews object, over the chosen basemap when one is selected.
        """
        # Restyle only when a widget value is in play; otherwise the elements pass through untouched, which is
        # what makes a basemap-only change a reconcile rather than a rebuild. `.opts()` on an overlay applies
        # per element *type*, so the restyle happens per layer before the compose, not after it (#300).
        restyled = (
            self._restyled_layers(overrides, layers) if overrides else list(layers)
        )
        obj = self._projected(self._compose(restyled))
        if basemap:
            obj = self._with_basemap(obj, basemap, context=basemap_context)
        return self._furnished(obj)

    def _render_with_overrides(self, values: dict) -> Any:
        """Re-render the whole map, applying the dashboard widgets' values as style overrides.

        A thin reading of the widget values into the one :meth:`_reconcile_view` path (IN-2).

        Args:
            values: Widget values keyed by widget name (``cmap``/``alpha``/``basemap``).

        Returns:
            The composed HoloViews object with the overrides applied — each colour-mapped layer redrawn with
            the widget values over **its own** recorded style, every other element reused, over the chosen
            tile basemap.
        """
        state = ViewState()
        for name in _DASHBOARD_WIDGETS:
            state = NamedControl(name).contribute(state, values.get(name))
        return self._render_state(state)

    def _render_state(self, state: ViewState) -> Any:
        """Draw what a viewer has chosen, leaving the map itself as it is.

        Args:
            state: The choice.

        Returns:
            The composed HoloViews object: the map's own layers, with the ones the choice changes drawn again.
        """
        # Before the layers are matched with their ids: a deferred basemap is one of them.
        self._flush_deferred_tiles()
        layers = []
        for layer_id, element in zip(self.layer_ids, self.layers, strict=True):
            changes = state.of_layer(layer_id)
            layers.append(self._variant(layer_id, changes) if changes else element)
        return self._reconcile_view(layers, dict(state.overrides), state.basemap)

    def _map_pane(self, pn: Any, view: Any) -> Any:
        """Panel the reactive map view, as a static matplotlib picture when a projection is set.

        A map with a :meth:`~digitalearth.interactive.view.projection.ProjectionMixin.projection` is drawn by
        matplotlib — the live Bokeh pane would be an ordinary Mercator map (its axes carry a ``MercatorTicker``).
        ``backend="matplotlib"`` makes Panel render the bound view through the matplotlib backend into a picture,
        the same answer :meth:`~digitalearth.interactive.core.base.InteractiveMapBase.to_html` gives for a page.
        A map without a projection keeps today's live Bokeh pane untouched.

        Args:
            pn: The imported panel module.
            view: The reactive view (a ``pn.bind`` of a render function) to panel.

        Returns:
            A Panel pane: a matplotlib picture pane under a projection, else the default live Bokeh pane.
        """
        if getattr(self, "_projection", None) is not None:
            return pn.panel(view, backend="matplotlib")
        return pn.panel(view)

    def _variant(self, layer_id: str, changes: tuple[LayerChange, ...]) -> Any:
        """Return a layer as a viewer's choice draws it, drawing it only the first time.

        Args:
            layer_id: The layer.
            changes: What differs from the map's own.

        Returns:
            The element.
        """
        key = (self._figure_generation, layer_id, changes)
        drawn = self._variants.get(key)
        if drawn is None:
            data = self._layer_data(layer_id)
            spec = self.get_layer(layer_id)
            for change in changes:
                spec = change.apply(spec, data)
            drawn = self._renderer.draw_variant(spec, data)
            if not self._layer_tree.is_visible(layer_id):
                _show(drawn.element, layer_id, False)
            if len(self._variants) >= _RENDER_CACHE_MAX:
                # The composed views are found by the identity of the elements in them, and Python may hand the
                # identity of an element let go here to a new one, so both are let go together.
                self._variants.clear()
                store = _require_panel().state.cache.get("digitalearth.reconcile", {})
                for held in [held for held in store if held[0] == id(self)]:
                    del store[held]
            self._variants[key] = drawn
        return drawn.element

    def _style_shown(self, element: Any) -> dict[str, Any]:
        """Return the style an element was drawn with, whether it is the map's own or a viewer's variant."""
        for drawn in self._variants.values():
            if drawn.element is element:
                return dict(drawn.style)
        return dict(self.style_of(element)["common"])

    def export_plan(
        self,
        *,
        widgets: Sequence[str] = _DEFAULT_DASHBOARD_WIDGETS,
        max_states: int = 1000,
        max_opts: int = 3,
    ) -> ExportPlan:
        """Model what a ``save_app(embed=True)`` of these widgets would bake, before writing it (IN-10).

        Each widget's discrete state count is read the way Panel's ``embed`` reads it — a Select contributes
        one state per option, a continuous slider is sampled to ``max_opts`` — and their product is the
        number of pages the export would pre-render. :class:`ExportPlan` says whether that product is within
        ``max_states``, so a caller can decide between an offline export and a served app *before* the file
        is written rather than after it is truncated.

        Args:
            widgets: The widgets the export would carry (as :meth:`dashboard` takes them).
            max_states: The cap the baked-state count is judged against.
            max_opts: How many samples a continuous slider contributes under ``embed`` (Panel's own default
                is 3).

        Returns:
            The :class:`ExportPlan` for this widget set.

        Raises:
            ValueError: for an unknown widget name (with a did-you-mean), or ``"basemap"`` on a
                non-Web-Mercator map — the same vocabulary :meth:`dashboard` enforces.

        Examples:
            - A colormap selector (8 options) and a sampled opacity slider (3) bake 24 pre-rendered states,
              well within the default cap:
                ```python
                >>> from pyramids.dataset import Dataset                      # doctest: +SKIP
                >>> from digitalearth.interactive import InteractiveMap       # doctest: +SKIP
                >>> dem = Dataset.read_file("examples/data/acc4000.tif")      # doctest: +SKIP
                >>> plan = InteractiveMap().field(dem).export_plan(           # doctest: +SKIP
                ...     widgets=("cmap", "alpha")
                ... )
                >>> plan.total_states                                        # doctest: +SKIP
                24
                >>> plan.embeddable                                          # doctest: +SKIP
                True

                ```
            - Past the cap the plan is not embeddable and its ``warning`` names the breakdown, so the caller
              serves the app instead of baking a truncated file:
                ```python
                >>> plan = InteractiveMap().field(dem).export_plan(           # doctest: +SKIP
                ...     widgets=("cmap",), max_states=5
                ... )
                >>> plan.embeddable                                          # doctest: +SKIP
                False
                >>> "over the 5 cap" in plan.warning                         # doctest: +SKIP
                True

                ```
        """
        pn = _require_panel()
        controls, _ = self._build_widgets(pn, widgets)
        counts: list[tuple[str, int]] = []
        for control, widget in zip(_view_controls(widgets), controls, strict=True):
            name = control.key
            options = getattr(widget, "options", None)
            # A Select carries its discrete options; a continuous slider has none, so embed samples it.
            counts.append((name, len(options) if options is not None else max_opts))
        total = prod(count for _, count in counts) if counts else 1
        return ExportPlan(
            widgets=tuple(counts), total_states=total, max_states=max_states
        )

    def serve_plan(
        self,
        *,
        threaded: bool = True,
        num_procs: int = 1,
        onload: Callable | None = None,
        periodic: Callable | None = None,
        period_ms: int = 1000,
    ) -> Deployment:
        """Model how :meth:`serve` would deploy this dashboard, without launching anything (IN-10).

        The deployment counterpart of :meth:`export_plan`: it returns the :class:`Deployment` describing the
        session model and scaling, so a caller can inspect (or log) the deployment before standing a server
        up — the same "model, don't just do" shape the export side already has.

        Args:
            threaded: Whether each session runs on its own thread.
            num_procs: How many server processes to fork.
            onload: A per-session hook run when a viewer connects (presence is modelled, not the callable).
            periodic: A callback run on a timer for live refresh (presence is modelled).
            period_ms: The refresh period in milliseconds when ``periodic`` is given.

        Returns:
            The :class:`Deployment` for this configuration.
        """
        return Deployment(
            title=self.title or "dashboard",
            threaded=threaded,
            num_procs=num_procs,
            has_onload=onload is not None,
            periodic_ms=period_ms if periodic is not None else None,
        )

    def serve(
        self,
        *,
        start: bool = False,
        onload: Callable | None = None,
        periodic: Callable | None = None,
        period_ms: int = 1000,
        threaded: bool = True,
        num_procs: int = 1,
        **kwargs: Any,
    ) -> Any:
        """Deploy the dashboard: wire its per-session state, mark it servable, optionally launch it (IN-10).

        Previously this only called ``app.servable()``. Now the deployment is modelled and its session state
        is wired through ``pn.state``: an ``onload`` hook runs per connecting session, and a ``periodic``
        callback refreshes the view on a timer — the live half of IN-10, beside :meth:`export_plan`'s export
        half. With ``start=True`` it actually launches a ``pn.serve`` server (threaded) and returns it;
        otherwise it marks the app servable (for ``panel serve app.py``) and returns the viewable.

        Args:
            start: When ``True``, launch a ``pn.serve`` server now and return it; when ``False`` (default),
                mark the app servable and return the viewable for ``panel serve``.
            onload: A no-arg callable run once per session when a viewer connects, via ``pn.state.onload`` —
                where per-session data (a user's AOI, a cached read) is initialised.
            periodic: A no-arg callable run every ``period_ms`` via ``pn.state.add_periodic_callback`` —
                a live data refresh. It is created per session when the session loads (not at call time, so
                no timer spins before a viewer connects), and each session's handle is kept on the map so
                ``close()`` can stop it.
            period_ms: The period for ``periodic``, in milliseconds.
            threaded: Passed to ``pn.serve`` when ``start=True``; also modelled in :meth:`serve_plan`.
            num_procs: Passed to ``pn.serve`` when ``start=True``; also modelled in :meth:`serve_plan`.
            **kwargs: Forwarded to :meth:`dashboard`.

        Returns:
            The running ``panel.io.server.Server`` when ``start=True``, else the servable
            ``panel.viewable.Viewable``.
        """
        pn = _require_panel()
        app = self.dashboard(**kwargs)
        # Per-session state (IN-10), installed through a single `pn.state.onload` hook so it attaches **per
        # connecting session**, not once at call time (review R2-M1). `add_periodic_callback` starts its timer
        # the instant it is created, so creating it here would spin a live timer before any viewer exists and
        # register the hooks against whatever `curdoc` happened to be current; deferring both to onload makes
        # the per-session claim true and leaves `serve(start=False)` a pure "mark servable" until a session
        # loads. Each session's periodic handle is kept on the map so `close()` can stop it.
        if onload is not None or periodic is not None:

            def _install_session_state() -> None:
                """Run the caller's onload, start this session's periodic refresh, and arm its teardown."""
                if onload is not None:
                    onload()
                session_handles: list[Any] = []
                if periodic is not None:
                    handle = pn.state.add_periodic_callback(periodic, period=period_ms)
                    session_handles.append(handle)
                    self._session_callbacks.append(handle)

                def _teardown(session_context: Any) -> None:
                    """Stop this session's periodic callbacks when its document is destroyed.

                    Args:
                        session_context: The Panel/Bokeh session context (unused — the handles are captured).
                    """
                    for handle in session_handles:
                        _stop_session_handle(handle, self._session_callbacks)

                # Without this a disconnecting session leaves its timer running — one leak per session, and
                # close() is never called on a server. close() stays the belt-and-braces catch-all.
                pn.state.on_session_destroyed(_teardown)

            pn.state.onload(_install_session_state)
        app.servable()
        if start:
            return pn.serve(app, threaded=threaded, num_procs=num_procs, show=False)
        return app

    def save_app(self, path: Any, *, embed: bool = True, **kwargs: Any) -> Path:
        """Export the dashboard to one HTML file that needs no server.

        The page loads its scripts from the network, so it needs a connection to open. Panel's `embed` bakes
        the discrete widget states into it, so its widgets work without a server within Panel's combinatorial
        limits (a few discrete widgets; continuous sliders are sampled). A live, unrestricted app must be
        served, not exported — and a pyramids-backed app cannot run in WASM/Pyodide (no GDAL in the browser).

        Before writing, the export is modelled with :meth:`export_plan` (IN-10): if ``embed`` would bake more
        states than the cap, the oversize is logged with the per-widget breakdown — so a truncated file is
        explained rather than discovered. :meth:`export_plan` lets a caller check this before calling here.

        Args:
            path: Destination ``.html`` file (``str`` or ``pathlib.Path``).
            embed: Bake widget states so they work without a server (`True`) or export a static
                snapshot (`False`).
            **kwargs: Forwarded to :meth:`dashboard`.

        Returns:
            pathlib.Path: the file written, matching the tier's ``save``/``save_animation`` (#248).

        Examples:
            - Export a dashboard page that needs no server:
                ```python
                >>> from pyramids.dataset import Dataset                       # doctest: +SKIP
                >>> from digitalearth.interactive import InteractiveMap        # doctest: +SKIP
                >>> dem = Dataset.read_file("examples/data/acc4000.tif")       # doctest: +SKIP
                >>> InteractiveMap().field(dem).save_app("app.html").name     # doctest: +SKIP
                'app.html'

                ```
        """
        if embed:
            widgets = kwargs.get("widgets", _DEFAULT_DASHBOARD_WIDGETS)
            plan = self.export_plan(widgets=widgets)
            if plan.warning is not None:
                from loguru import logger

                logger.warning(plan.warning)
            if any(not isinstance(asked, str) for asked in widgets):
                from loguru import logger

                logger.warning(
                    "a saved page has no server to filter or recolour a layer, so those widgets show but do "
                    "nothing in it; serve the app to use them"
                )
        app = self.dashboard(**kwargs)
        app.save(path, embed=embed)
        return Path(path)

    def cross_tier_pane(self, scene3d: Any, **kwargs: Any) -> Any:
        """Embed an M1 ``Scene3D`` (PyVista) as a Panel pane beside this map (DI.4c).

        Imports the 3-D tier **lazily** and degrades with a clear error if the ``[3d]`` extra is
        absent — the tiers compose but neither hard-depends on the other.

        Args:
            scene3d: A ``digitalearth.three_d.Scene3D`` (or its ``plotter``) to embed.
            **kwargs: Forwarded to ``panel.pane.VTK``.

        Returns:
            A ``panel.pane.VTK`` rendering the 3-D scene.

        Raises:
            ImportError: when the ``[3d]`` extra (PyVista/VTK) is not installed.
        """
        pn = _require_panel()
        if find_spec("vtk") is None and find_spec("vtkmodules") is None:
            raise ImportError(
                "cross_tier_pane needs the 3-D tier (pip install 'digitalearth[3d]') for the "
                "PyVista/VTK pane"
            )
        plotter = getattr(scene3d, "plotter", scene3d)
        render_window = getattr(plotter, "ren_win", plotter)
        return pn.pane.VTK(render_window, **kwargs)

    def deckgl_pane(self, web_map: Any, **kwargs: Any) -> Any:
        """Embed the deck.gl layers of a `WebMap` as a Panel pane beside this map.

        The cross-tier counterpart of :meth:`cross_tier_pane` for the **web** tier. It shows what
        :meth:`~digitalearth.web.core.base.WebMapBase.to_deck_spec` returns: the map's deck.gl layers over its
        basemap, but not the layers MapLibre draws, which are named in a logged warning.

        Panel can draw a CARTO basemap (`"dark"`, `"light"`, `"positron"`, `"voyager"`). Any other style URL
        needs a `mapbox_api_key`, since Panel hands it to Mapbox GL. Without a key such a URL is left out with a
        logged warning, as a style `dict` always is, and the layers are drawn on their own.

        Args:
            web_map: A `digitalearth.web.WebMap`, or a deck.gl JSON spec as a `dict`.
            **kwargs: Forwarded to `panel.pane.DeckGL` (e.g. `height`, `tooltips`, `mapbox_api_key`).

        Returns:
            A `panel.pane.DeckGL` rendering the layers.

        Raises:
            ImportError: when the `interactive` extra is not installed.
            TypeError: when `web_map` is neither a web map nor a spec.

        Examples:
            - Embed a ready-made spec:
                ```python
                >>> from digitalearth.interactive import InteractiveMap
                >>> spec = {
                ...     "initialViewState": {"longitude": 8.0, "latitude": 47.0, "zoom": 5},
                ...     "layers": [{
                ...         "@@type": "ScatterplotLayer", "id": "city", "data": [{"at": [8.5, 47.4]}],
                ...         "getPosition": "@@=at", "getRadius": 20000,
                ...     }],
                ... }
                >>> pane = InteractiveMap().deckgl_pane(spec, height=300)
                >>> pane.height, pane.object["layers"][0]["id"]
                (300, 'city')

                ```
            - Embed a web map (needs the `web` extra as well):
                ```python
                >>> from digitalearth.interactive import InteractiveMap     # doctest: +SKIP
                >>> from digitalearth.web import WebMap                     # doctest: +SKIP
                >>> flights = WebMap().arcs("routes.geojson")               # doctest: +SKIP
                >>> import panel as pn                                      # doctest: +SKIP
                >>> pn.Row(InteractiveMap().deckgl_pane(flights)).servable()  # doctest: +SKIP

                ```

        See Also:
            cross_tier_pane: the same for a 3-D `Scene3D`.
            matplotlib_pane: the same for a static `Map`.
        """
        pn = _require_panel()
        build = getattr(web_map, "to_deck_spec", None)
        if callable(build):
            spec = build()
        elif isinstance(web_map, dict):
            spec = web_map
        else:
            raise TypeError(
                "deckgl_pane needs a WebMap (pip install 'digitalearth[web]') or a deck.gl spec dict; "
                f"got {type(web_map).__name__}"
            )
        pn.extension("deckgl")
        return pn.pane.DeckGL(
            _panel_deck_spec(spec, keyed=bool(kwargs.get("mapbox_api_key"))), **kwargs
        )

    def matplotlib_pane(self, source: Any, **kwargs: Any) -> Any:
        """Embed a static matplotlib ``Map`` (or a bare figure) as a Panel pane beside this map — #683 IBT-18.

        The cross-tier counterpart of :meth:`cross_tier_pane` for the **static** (matplotlib) tier: a
        ``digitalearth.Map``'s figure (its ``.fig``) is wrapped in a ``panel.pane.Matplotlib`` so a static map
        can sit in the same interactive dashboard. A plain ``matplotlib.figure.Figure`` is accepted directly.

        Args:
            source: A static ``digitalearth.Map`` (its ``.fig`` is used) or a ``matplotlib.figure.Figure``.
            **kwargs: Forwarded to ``panel.pane.Matplotlib``.

        Returns:
            A ``panel.pane.Matplotlib`` rendering the figure.

        Raises:
            ImportError: when the ``interactive`` extra is not installed.
        """
        pn = _require_panel()
        figure = getattr(source, "fig", source)
        return pn.pane.Matplotlib(figure, **kwargs)

    def plotly_pane(self, figure: Any, **kwargs: Any) -> Any:
        """Embed a Plotly figure as a Panel pane beside this map — #683 IBT-18.

        Args:
            figure: A Plotly ``Figure`` (or its dict spec) to render.
            **kwargs: Forwarded to ``panel.pane.Plotly``.

        Returns:
            A ``panel.pane.Plotly`` rendering the figure.

        Raises:
            ImportError: when the ``interactive`` extra is not installed.
        """
        pn = _require_panel()
        return pn.pane.Plotly(figure, **kwargs)

    def pane(self, obj: Any, **kwargs: Any) -> Any:
        """Wrap an arbitrary object as a Panel pane (``panel.panel``) for the dashboard — #683 IBT-18.

        The generic escape hatch beside :meth:`matplotlib_pane` / :meth:`plotly_pane` / :meth:`cross_tier_pane`:
        hand it anything Panel can resolve (a Markdown string, a DataFrame, a HoloViews element, …) and it
        returns the Panel pane for it, so arbitrary content composes into the dashboard.

        Args:
            obj: Any object ``panel.panel`` can turn into a pane.
            **kwargs: Forwarded to ``panel.panel``.

        Returns:
            The ``panel`` pane for ``obj``.

        Raises:
            ImportError: when the ``interactive`` extra is not installed.
        """
        pn = _require_panel()
        return pn.panel(obj, **kwargs)

    def download_button(
        self,
        *,
        what: str = "view",
        fmt: str | None = None,
        layer: Any = None,
        filename: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """Build a ``FileDownload`` button that exports the view or a vector layer on click.

        A dashboard footer control: ``what="view"`` writes the live map (``self.save``) to a temp file and
        serves it (``"html"`` default, or ``"png"``); ``what="data"`` serialises a vector ``layer`` — a
        pyramids ``FeatureCollection`` or a GeoDataFrame — to GeoJSON (default) or CSV (geometry dropped).
        Panel re-runs the callback on each click, so the bytes always reflect the map's current state.

        Args:
            what: ``"view"`` (the rendered map) or ``"data"`` (a vector layer's features).
            fmt: Output format — ``"html"``/``"png"`` for a view, ``"geojson"``/``"csv"`` for data; defaults
                to ``"html"`` / ``"geojson"``.
            layer: For ``what="data"``, the ``FeatureCollection`` or GeoDataFrame to export (required there).
            filename: Download filename; defaults to ``map.<ext>`` / ``data.<ext>``.
            **kwargs: Forwarded to ``panel.widgets.FileDownload`` (e.g. ``label``, ``button_type``).

        Returns:
            A ``panel.widgets.FileDownload`` widget.

        Raises:
            ImportError: when the ``interactive`` extra is not installed.
            ValueError: for an unknown ``what``/``fmt``, or ``what="data"`` without a usable ``layer``.
        """
        pn = _require_panel()
        if what == "view":
            ext = (fmt or "html").lower()
            if ext not in ("html", "png"):
                raise ValueError(
                    f"download_button(what='view') fmt must be 'html' or 'png', not {ext!r}"
                )
            name = filename or f"map.{ext}"
            return pn.widgets.FileDownload(
                callback=self._download_view_callback(name), filename=name, **kwargs
            )
        if what != "data":
            raise ValueError(
                f"download_button what must be 'view' or 'data', not {what!r}"
            )
        ext = (fmt or "geojson").lower()
        if ext not in ("geojson", "csv"):
            raise ValueError(
                f"download_button(what='data') fmt must be 'geojson' or 'csv', not {ext!r}"
            )
        features = self._resolve_download_features(layer)
        name = filename or f"data.{ext}"
        return pn.widgets.FileDownload(
            callback=self._download_data_callback(features, ext),
            filename=name,
            **kwargs,
        )

    def _resolve_download_features(self, layer: Any) -> Any:
        """Return the ``FeatureCollection``/GeoDataFrame to export, or refuse.

        Args:
            layer: The caller's ``layer=`` argument.

        Returns:
            A vector object exposing ``to_geodataframe`` or a ``geometry`` column.

        Raises:
            ValueError: when ``layer`` is missing or not a vector object.
        """
        if layer is None:
            raise ValueError(
                "download_button(what='data') needs a vector layer — pass layer=<FeatureCollection/GeoDataFrame>"
            )
        if hasattr(layer, "to_geodataframe") or hasattr(layer, "geometry"):
            return layer
        raise ValueError(
            "download_button(what='data') layer= must be a FeatureCollection or GeoDataFrame"
        )

    def _download_view_callback(self, name: str) -> Any:
        """Return a no-arg callback that renders the live map to a temp file for download.

        Args:
            name: The download filename (its extension drives the save format).

        Returns:
            A callable returning an open binary file handle Panel streams to the client.
        """

        def _callback() -> Any:
            """Save the map and open it for streaming."""
            import os
            import tempfile

            return open(self.save(os.path.join(tempfile.mkdtemp(), name)), "rb")

        return _callback

    def _download_data_callback(self, features: Any, ext: str) -> Any:
        """Return a no-arg callback serialising ``features`` to ``ext`` bytes for download.

        Args:
            features: The vector object to serialise.
            ext: ``"geojson"`` or ``"csv"``.

        Returns:
            A callable returning a ``BytesIO`` Panel streams to the client.
        """

        def _callback() -> Any:
            """Serialise the chosen layer to the requested format."""
            import io

            gdf = (
                features.to_geodataframe()
                if hasattr(features, "to_geodataframe")
                else features
            )
            if ext == "csv":
                frame = gdf.drop(columns=[gdf.geometry.name], errors="ignore")
                return io.BytesIO(frame.to_csv(index=False).encode())
            # A date has no form of its own in JSON.
            return io.BytesIO(gdf.to_json(default=_iso).encode())

        return _callback

    def upload(
        self, *, kind: str = "auto", dropper: bool = False, **kwargs: Any
    ) -> Any:
        """Build an upload widget that reads dropped raster/vector files into new layers via pyramids.

        A served-app control: each uploaded file is decoded **through pyramids** (``Dataset.read_file`` /
        ``FeatureCollection.read_file``) and added as a layer (``field`` / ``points``). ``kind="auto"`` routes
        by extension (:data:`_VECTOR_UPLOAD_SUFFIXES` → vector, else raster); ``"raster"``/``"vector"`` force
        one reader. pyramids owns the decode — this tier never parses a geospatial format itself.

        Args:
            kind: ``"auto"`` (route by extension), ``"raster"`` or ``"vector"``.
            dropper: Use a ``FileDropper`` (drag-and-drop) rather than a ``FileInput`` button.
            **kwargs: Forwarded to the Panel widget (e.g. ``accept``, ``multiple``).

        Returns:
            The ``panel.widgets.FileInput`` (or ``FileDropper``) wired to ingest on change.

        Raises:
            ImportError: when the ``interactive`` extra is not installed.
            ValueError: for an unknown ``kind``.
        """
        if kind not in ("auto", "raster", "vector"):
            raise ValueError(
                f"upload kind must be 'auto', 'raster' or 'vector', not {kind!r}"
            )
        pn = _require_panel()
        widget = (pn.widgets.FileDropper if dropper else pn.widgets.FileInput)(**kwargs)

        def _ingest(event: Any) -> None:
            """Read each uploaded payload through pyramids and add it as a layer."""
            payload = event.new
            if not payload:
                return
            if isinstance(payload, dict):  # FileDropper: {filename: bytes}
                items = list(payload.items())
            else:  # FileInput: a single value beside widget.filename
                items = [(getattr(widget, "filename", None), payload)]
            for name, data in items:
                self._add_uploaded_layer(name, data, kind)

        widget.param.watch(_ingest, "value")
        return widget

    def _add_uploaded_layer(self, filename: str | None, data: Any, kind: str) -> None:
        """Decode one uploaded file through pyramids and register it as a layer.

        Args:
            filename: The uploaded file's name (its extension routes ``kind="auto"``).
            data: The uploaded bytes (or a base64/str payload Panel may hand over).
            kind: ``"auto"`` / ``"raster"`` / ``"vector"``.
        """
        import tempfile
        from pathlib import Path as _Path

        suffix = _Path(filename or "").suffix.lower()
        if kind != "auto":
            route = kind
        elif suffix in _VECTOR_UPLOAD_SUFFIXES:
            route = "vector"
        else:
            route = "raster"
        raw = data.encode() if isinstance(data, str) else bytes(data)
        with tempfile.NamedTemporaryFile(suffix=suffix or None, delete=False) as handle:
            handle.write(raw)
            tmp = handle.name
        if route == "vector":
            from pyramids.feature import FeatureCollection

            self.points(FeatureCollection.read_file(tmp))  # type: ignore[attr-defined]
        else:
            from pyramids.dataset import Dataset

            self.field(Dataset.read_file(tmp))  # type: ignore[attr-defined]

    def indicator(self, value: Any, *, kind: str = "number", **kwargs: Any) -> Any:
        """Build a KPI / indicator pane (``panel.indicators.*``) for a headline value — #683 IBT-15.

        A dashboard KPI: a big ``number``, a ``gauge``, a ``string`` badge, or a sparkline ``trend``. The
        pane is reactive — bound through a widget it re-renders on the shared ``_reconcile_view`` seam like any
        other dashboard component.

        Args:
            value: The value to display — a scalar for ``number``/``gauge``/``string``/``dial``/
                ``linear_gauge`` (give ``bounds`` for the gauges' range); a ``0``–``100`` percentage for
                ``progress``; a ``bool`` for ``boolean_status``; the trend ``data`` mapping
                (e.g. ``{"x": [...], "y": [...]}``) for ``trend``.
            kind: Which indicator — ``"number"`` (default), ``"gauge"``, ``"string"``, ``"trend"``,
                ``"dial"``, ``"linear_gauge"``, ``"progress"`` or ``"boolean_status"``.
            **kwargs: Forwarded to the indicator (e.g. ``label``, ``format``, ``colors``, ``bounds``).
                Prefer ``label`` over ``name`` — Panel deprecates ``name`` on indicators in favour of it.

        Returns:
            The ``panel.indicators`` pane for ``kind``.

        Raises:
            ValueError: when ``kind`` is not one of ``number``/``gauge``/``string``/``trend``/``dial``/
                ``linear_gauge``/``progress``/``boolean_status``.
            ImportError: when the ``interactive`` extra is not installed.
        """
        pn = _require_panel()
        classes = {
            "number": "Number",
            "gauge": "Gauge",
            "string": "String",
            "trend": "Trend",
            "dial": "Dial",
            "linear_gauge": "LinearGauge",
            "progress": "Progress",
            "boolean_status": "BooleanStatus",
        }
        if kind not in classes:
            raise ValueError(f"kind must be one of {sorted(classes)}, not {kind!r}")
        factory = getattr(pn.indicators, classes[kind])
        payload = {"data": value} if kind == "trend" else {"value": value}
        return factory(**payload, **kwargs)

    def explorer(self, data: Any, **kwargs: Any) -> Any:
        """Open an hvPlot ``explorer`` EDA GUI over a (Geo)DataFrame / FeatureCollection — #683 IBT-3.

        A point-and-click exploration app: pick x/y/colour/kind from the frame's columns and see the chart
        update live. A GeoDataFrame's / FeatureCollection's active geometry column is dropped first (identified
        by ``_geometry_column_name``, so a plain frame with a data column merely *named* ``geometry`` is kept),
        since the explorer plots tabular columns, not geometry.

        Args:
            data: A (Geo)DataFrame or pyramids ``FeatureCollection`` to explore.
            **kwargs: Forwarded to ``hvplot.explorer`` (e.g. ``x``, ``y``, ``by``, ``kind``).

        Returns:
            An ``hvplot.ui.hvDataFrameExplorer`` app.

        Raises:
            ImportError: when the ``interactive`` extra is not installed.
        """
        _require_panel()  # hvplot ships with the same extra; reuse its actionable message
        import hvplot

        return hvplot.explorer(_drop_geometry(data), **kwargs)

    def reactive_frame(self, data: Any, **kwargs: Any) -> Any:
        """Start an hvPlot ``.interactive()`` pipeline over a (Geo)DataFrame / FeatureCollection.

        The scripted counterpart of :meth:`explorer`: use Panel widgets directly in pandas expressions on the
        result, finish with ``.hvplot`` for a chart, and embed it with :meth:`pane`. The chart and its widgets
        update together. The active geometry column is dropped first, as :meth:`explorer` does, so this drives
        charts and tables, not map layers.

        Args:
            data: A (Geo)DataFrame or pyramids ``FeatureCollection`` to build the pipeline on.
            **kwargs: Forwarded to ``DataFrame.interactive`` (e.g. ``loc``, which places the widgets). ``width`` and
                ``height`` size a table result; size a chart in the ``.hvplot`` call instead.

        Returns:
            An ``hvplot.interactive.Interactive`` wrapping the attribute columns.

        Raises:
            ImportError: when the ``interactive`` extra is not installed.

        Examples:
            - Filter a chart with a slider and read the rows it keeps:
                ```python
                >>> import pandas as pd
                >>> import panel as pn
                >>> from digitalearth.interactive import InteractiveMap
                >>> cities = pd.DataFrame({"x": [1, 2, 3], "y": [4, 5, 6], "pop": [10, 500, 900]})
                >>> cutoff = pn.widgets.IntSlider(start=0, end=1000, value=400)
                >>> m = InteractiveMap()
                >>> frame = m.reactive_frame(cities)
                >>> kept = frame[frame["pop"] > cutoff]
                >>> len(kept.eval())
                2
                >>> pane = m.pane(kept.hvplot.scatter("x", "y"))

                ```
            - Map data arrives as its attribute columns, without the geometry:
                ```python
                >>> from digitalearth.interactive import InteractiveMap
                >>> from pyramids.feature import FeatureCollection
                >>> fc = FeatureCollection.read_file("tests/data/points.geojson")
                >>> list(InteractiveMap().reactive_frame(fc).eval().columns)
                ['fid']

                ```

        See Also:
            explorer: The point-and-click counterpart.
            pane: Embeds the finished pipeline in a dashboard.
        """
        _require_panel()  # hvplot ships with the same extra; reuse its actionable message
        import hvplot.pandas  # noqa: F401 — registers the DataFrame.interactive accessor

        return _drop_geometry(data).interactive(**kwargs)

    def loading_indicator(self, *, active: bool = True, **kwargs: Any) -> Any:
        """Build a loading-state spinner pane (``panel.indicators.LoadingSpinner``) — #683 IBT-26.

        Show it (``active=True``) while a long build or a ``_reconcile_view`` restyle runs, and clear it
        after — the dashboard's visible "working…" state.

        Args:
            active: Whether the spinner starts spinning.
            **kwargs: Forwarded to ``panel.indicators.LoadingSpinner`` (e.g. ``name``, ``size``, ``color``).

        Returns:
            A ``panel.indicators.LoadingSpinner``.

        Raises:
            ImportError: when the ``interactive`` extra is not installed.
        """
        pn = _require_panel()
        return pn.indicators.LoadingSpinner(value=active, **kwargs)

    def notify(self, message: str, *, kind: str = "info", **kwargs: Any) -> Any:
        """Post an in-app toast notification to the dashboard's notification area — #683 IBT-26.

        Enables Panel's notification area and pushes a message of the given severity. In a live app the toast
        pops in the corner; when no notification area is active (no running server) it is a no-op returning
        ``None``.

        Args:
            message: The notification text.
            kind: Severity — ``"info"`` (default), ``"success"``, ``"warning"`` or ``"error"``.
            **kwargs: Forwarded to the notification (e.g. ``duration``, ``background``, ``icon``).

        Returns:
            The ``panel`` ``Notification`` posted, or ``None`` when no notification area is active.

        Raises:
            ValueError: when ``kind`` is not one of ``info``/``success``/``warning``/``error``.
            ImportError: when the ``interactive`` extra is not installed.
        """
        pn = _require_panel()
        kinds = ("info", "success", "warning", "error")
        if kind not in kinds:
            raise ValueError(f"kind must be one of {kinds}, not {kind!r}")
        pn.extension(notifications=True)
        area = pn.state.notifications
        return getattr(area, kind)(message, **kwargs) if area is not None else None

    def alert(self, message: str, *, alert_type: str = "info", **kwargs: Any) -> Any:
        """Build a persistent inline alert banner (``panel.pane.Alert``) — #689.

        Unlike the transient toasts :meth:`notify` pushes, an alert is a standing pane you place in a layout
        and it stays until removed — the right tool for a persistent status note on a dashboard. Returns the
        pane directly (no running server required).

        Args:
            message: The banner text (Markdown is rendered).
            alert_type: The Bootstrap style — one of ``primary``/``secondary``/``success``/``danger``/
                ``warning``/``info`` (default)/``light``/``dark``.
            **kwargs: Forwarded to ``panel.pane.Alert`` (e.g. ``width``, ``margin``, ``css_classes``).

        Returns:
            The ``panel.pane.Alert`` pane.

        Raises:
            ValueError: when ``alert_type`` is not one of Panel's alert styles.
            ImportError: when the ``interactive`` extra is not installed.
        """
        pn = _require_panel()
        valid = tuple(pn.pane.Alert.param.alert_type.objects)
        if alert_type not in valid:
            raise ValueError(f"alert_type must be one of {valid}, not {alert_type!r}")
        return pn.pane.Alert(message, alert_type=alert_type, **kwargs)

    #: The Panel layer manager the last :meth:`layer_control` built, or ``None`` before the first one.
    #: Declared on the class rather than in ``__init__`` — which belongs to the shared base, not to this
    #: capability — so a map that never asks for a layer control never carries one.
    _layer_control_panel: Any = None
    #: Its visibility toggles, which `layer_shortcuts` switches from the keyboard.
    _layer_toggles: Any = None

    @property
    def layer_control_panel(self) -> Any:
        """The Panel layer manager :meth:`layer_control` built, or ``None`` when none has been built.

        :meth:`layer_control` returns the map, the way every other builder on both 2-D tiers does (#264), so
        the object a caller *displays* is held on the map and read back here — the same place the static tier
        keeps its ``fig``/``ax`` and this tier keeps its ``layers``. Read-only on purpose: a panel this map
        did not build is not this map's control.

        Returns:
            A ``panel.viewable.Viewable`` whose widgets reactively rebuild the map overlay — toggling a
            layer hides/shows it, the opacity slider sets its alpha, and the basemap ``Select`` swaps the
            tiles underneath. ``None`` until :meth:`layer_control` has been called; a second call replaces
            it rather than stacking a second control.

        Examples:
            - The control is reached through the map the builder returned:
                ```python
                >>> from pyramids.dataset import Dataset                       # doctest: +SKIP
                >>> from digitalearth.interactive import InteractiveMap        # doctest: +SKIP
                >>> dem = Dataset.read_file("examples/data/acc4000.tif")       # doctest: +SKIP
                >>> m = InteractiveMap().field(dem).layer_control()            # doctest: +SKIP
                >>> m.layer_control_panel is None                              # doctest: +SKIP
                False

                ```
        """
        return self._layer_control_panel

    def _control_layer_indices(self, layers: Sequence[str] | None) -> tuple[int, ...]:
        """Return the positions of the layers a control offers, in draw order.

        Positions, because the human-readable toggle label still shows the build-time index (``"0: Image"``);
        the control's *value*, though, is the layer id the position maps to (IN-1), so
        :meth:`_compose_visible_layers` reads ids, never a parsed position. ``self.layers`` and
        :attr:`~digitalearth.interactive.core.base.InteractiveMapBase.layer_ids` are built in step — each element
        is inserted at the position its id holds in the tree — so one indexes the other.

        Args:
            layers: The ids the caller wants offered, or ``None`` for every layer on the map.

        Returns:
            The positions, ascending, de-duplicated.

        Raises:
            ValueError: when an id is not on this map. A typo would otherwise build a control over fewer
                layers than the caller named, and say nothing.
        """
        available = self.layer_ids
        if layers is None:
            return tuple(range(len(available)))
        wanted = list(dict.fromkeys(layers))
        unknown = [layer_id for layer_id in wanted if layer_id not in available]
        if unknown:
            raise ValueError(
                f"layer_control() was given {unknown}, which are not on this map; its layers are "
                f"{available}"
            )
        return tuple(sorted(available.index(layer_id) for layer_id in wanted))

    def _layer_control_widgets(
        self, pn: Any, wanted: Sequence[str], *, label_to_id: dict, requested: bool
    ) -> dict:
        """Build the widgets a layer control exposes, keyed by the control each answers to.

        Args:
            pn: The imported panel module.
            wanted: The controls to build, from :data:`~digitalearth.base.controls.LAYER_CONTROLS`.
            label_to_id: The ``"i: Type"`` label → layer **id** mapping for each offered layer, in draw
                order. The toggle group lists the labels but carries the ids as its values, so toggling,
                reordering and removal stay keyed to the layer rather than to the position it held when the
                control was built (IN-1).
            requested: Whether the controls were named outright, which decides how a basemap switch on a
                non-Web-Mercator map is answered — see :meth:`_basemap_select`.

        Returns:
            ``{control: widget}`` in build order, so the layout lays them out in it. ``"basemap"`` is absent
            when the switch was offered unprompted and the display CRS cannot take it.
        """
        # Options are a `{label: id}` mapping, so the group's *value* is the list of layer ids rather than
        # the list of labels — the toggle carries the id, and `_compose_visible_layers` never has to parse a
        # position back out of a label that a later reorder or removal would have invalidated (IN-1).
        built = {
            "visibility": pn.widgets.CheckBoxGroup(
                value=list(label_to_id.values()), options=dict(label_to_id)
            )
        }
        if "opacity" in wanted:
            built["opacity"] = pn.widgets.FloatSlider(
                label="Opacity", start=0.0, end=1.0, value=1.0
            )
        if "basemap" in wanted:
            select = self._basemap_select(pn, requested=requested)
            if select is not None:
                built["basemap"] = select
        return built

    def layer_control(
        self,
        *,
        layers: Sequence[str] | None = None,
        position: str = "top-right",
        controls: Sequence[str] | None = None,
        reorder: bool = False,
    ) -> Self:
        """Build a layer manager — per-layer visibility, an opacity slider, a basemap switch (DI.13).

        The three keywords are the ones the Tier-2 contract declares and the web tier answers to as well —
        the layers to include, the position, the controls to expose — and **the map comes back**, so one call
        adds a layer control on either tier (#264). The panel itself is held on the map and read back through
        :attr:`layer_control_panel`; before, this method returned it, and so ended any chain it appeared in.

        The toggle order follows **draw** order — the order `layers` is in, which is the band each layer's
        kind declares and then the order they were built in within that band, so a basemap added last is
        still the first toggle. ``reorder=True`` adds a ``▲``/``▼`` button per offered layer that moves it
        within its band (``move_layer(layer_id, index)``) and re-stacks the overlay live (IN-1); it is **off
        by default** because the buttons are furniture most maps do not need. It is still not one of the
        ``controls``: those are the vocabulary the two tiers share, and only this tier builds the reorder
        buttons, so advertising it there would make the web tier refuse a name this one honours.

        The control is keyed by layer **id**, not by the position a layer held when it was built: toggling,
        reordering and removing all address the layer, so the switch keeps working after the overlay is
        re-stacked or a layer is taken off the map.

        Bokeh renders tiles in EPSG:3857 only, so the basemap switch is Web-Mercator-only — and which
        way that lands depends on whether it was *asked for*. Left at the default ``controls`` the switch
        is furniture this method offers unprompted, so a non-Mercator map drops it and logs why; named in
        ``controls`` it is an explicit request, and a non-Mercator map is refused with its CRS named. That
        is the one policy this module applies to an explicit basemap request — the same answer
        ``dashboard(widgets=("basemap",))`` gives.

        Args:
            layers: The layers to offer, by id from
                :attr:`~digitalearth.interactive.core.base.InteractiveMapBase.layer_ids`; ``None`` (default)
                offers every layer on the map. A layer left out is hidden from the switch, **not** from the
                map — it stays in the composed overlay whatever the toggles say, which is what the web
                tier's ``layers=`` means too.
            position: Which of :data:`~digitalearth.base.controls.CONTROL_POSITIONS` the widget column sits
                in. The corner is honoured as far as a two-cell row can: ``*-left`` puts the widgets before
                the map and ``*-right`` after it, while ``top-*``/``bottom-*`` align the column to the top or
                the bottom of the row. Note ``"top-right"`` is the default both tiers share, so the widgets
                sit to the **right** of the map rather than the left.
            controls: Which controls to expose, from
                :data:`~digitalearth.base.controls.LAYER_CONTROLS`; ``None`` (default) offers all three, and
                ``"visibility"`` cannot be dropped. Naming a control is an explicit request — see the
                basemap policy above.
            reorder: Add a ``▲``/``▼`` reorder button per offered layer (IN-1). ``False`` (default) builds
                visibility/opacity/basemap only.

        Returns:
            The same map instance, so builder calls chain. The panel is :attr:`layer_control_panel`.

        Raises:
            ValueError: when ``position`` is not one of the four corners; when ``controls`` names something
                outside the shared vocabulary, drops ``"visibility"``, or names a control this tier cannot
                build; when there are no layers to control; when a ``layers`` id is not on this map; or when
                ``"basemap"`` is named on a map whose display CRS is not EPSG:3857 (Bokeh renders tiles in
                Web Mercator only).

        Examples:
            - One toggle per registered layer, labelled by index and element type, in draw order, carrying
              each layer's id as its value — and the map comes back, so the control is part of the chain
              rather than the end of it:
                ```python
                >>> from pyramids.dataset import Dataset                       # doctest: +SKIP
                >>> from pyramids.feature import FeatureCollection             # doctest: +SKIP
                >>> from digitalearth.interactive import InteractiveMap        # doctest: +SKIP
                >>> dem = Dataset.read_file("examples/data/acc4000.tif")       # doctest: +SKIP
                >>> fc = FeatureCollection.read_file("tests/data/points.geojson")  # doctest: +SKIP
                >>> m = InteractiveMap().field(dem).points(fc).layer_control()  # doctest: +SKIP
                >>> list(m.layer_control_panel[1][0].options)                  # doctest: +SKIP
                ['0: Image', '1: Points']

                ```
            - ``reorder=True`` adds the move buttons, so the overlay can be re-stacked from the control:
                ```python
                >>> from digitalearth.interactive import InteractiveMap        # doctest: +SKIP
                >>> m = InteractiveMap().field(dem).points(fc).layer_control(reorder=True)  # doctest: +SKIP
                >>> bool(m.layer_control_panel.select(type(m.layer_control_panel[1][-1][0])))  # doctest: +SKIP
                True

                ```
            - Unprompted, the switch is furniture: on a Web-Mercator map the controls are toggles +
              opacity + basemap; on any other display CRS it is dropped (and logged) rather than
              drawn misaligned:
                ```python
                >>> from digitalearth.interactive import InteractiveMap        # doctest: +SKIP
                >>> mercator = InteractiveMap().field(dem).layer_control()     # doctest: +SKIP
                >>> len(mercator.layer_control_panel[1])                       # doctest: +SKIP
                3
                >>> other = InteractiveMap(crs=4326).field(dem).layer_control()  # doctest: +SKIP
                >>> len(other.layer_control_panel[1])                          # doctest: +SKIP
                2

                ```
            - Named outright, the same condition is refused instead, with the display CRS named:
                ```python
                >>> from digitalearth.interactive import InteractiveMap        # doctest: +SKIP
                >>> try:                                                       # doctest: +SKIP
                ...     other.layer_control(controls=("visibility", "basemap"))
                ... except ValueError as error:
                ...     print(str(error).split(" — ")[0])
                layer_control basemap() needs the Web-Mercator display CRS (crs=3857)

                ```

        See Also:
            layer_control_panel: the panel this builds, held on the map.
            digitalearth.base.controls.resolved_controls: the shared control vocabulary.
        """
        pn = _require_panel()
        # Before the labels are built. A map built with `tiles=` defers its basemap until something renders,
        # and the flush inserts it at index 0 — so labels frozen beforehand named the layer one place to
        # their left, and the control drew the basemap where the data should be (review H10).
        self._flush_deferred_tiles()
        check_control_position(position)
        wanted, requested = _controls_named(
            controls, caller="InteractiveMap.layer_control()"
        )
        if not self.layers:
            raise ValueError(
                "layer_control() needs at least one layer — add a builder call first"
            )
        offered = self._control_layer_indices(layers)
        # Label → id, in draw order. The label still shows the build-time position for a human to read, but
        # the control carries the **id**: a toggle, a reorder or a removal addresses the layer, not the
        # position it happened to hold when the control was built (IN-1).
        offered_ids = [self.layer_ids[index] for index in offered]
        label_to_id = {
            f"{index}: {type(self.layers[index]).__name__}": layer_id
            for index, layer_id in zip(offered, offered_ids)
        }
        widgets = self._layer_control_widgets(
            pn, wanted, label_to_id=label_to_id, requested=requested
        )
        # A layer nobody offered is not a layer the viewer chose to hide, so it is composed in whatever the
        # toggles say — the same thing `layers=` means on the web tier, where the switch lists a subset of a
        # map that still draws all of it. Named by id, so a reorder cannot turn "always on" into a different
        # layer than the one the caller left off the switch.
        offered_set = set(offered_ids)
        bound: dict = {
            "shown": widgets["visibility"],
            "always": tuple(
                layer_id for layer_id in self.layer_ids if layer_id not in offered_set
            ),
        }
        if "opacity" in widgets:
            bound["op"] = widgets["opacity"]
        if "basemap" in widgets:
            bound["basemap"] = widgets["basemap"]
        self._layer_toggles = widgets["visibility"]
        view = pn.bind(self._compose_visible_layers, **bound)
        controls_built = list(widgets.values())
        if reorder:
            # Reordering is `move_layer(layer_id, index)`, which this tier has; what no tier had was a
            # widget to drive it (#242). A pair of up/down buttons per offered layer is that widget: each
            # click moves the layer within its band and re-triggers the composed view, so the overlay
            # re-stacks live. The toggles keep working across the move because they carry ids, not positions.
            controls_built.append(
                self._reorder_controls(pn, offered_ids, widgets["visibility"])
            )
        # The corner, as far as a row of two cells can honour one: the side is the order of the cells, and
        # the top/bottom half is the column's own alignment across the row.
        column = pn.Column(
            *controls_built, align="start" if position.startswith("top") else "end"
        )
        body = self._map_pane(pn, view)
        self._layer_control_panel = (
            pn.Row(column, body) if position.endswith("left") else pn.Row(body, column)
        )
        return self

    def _reorder_controls(
        self, pn: Any, offered_ids: Sequence[str], trigger: Any
    ) -> Any:
        """Build the per-layer up/down reorder buttons for ``layer_control(reorder=True)`` (IN-1).

        Each offered layer gets a ``▲``/``▼`` pair whose click moves it one place within its band
        (:meth:`~digitalearth.interactive.core.base.InteractiveMapBase.move_layer`) and then re-triggers the
        composed view by poking ``trigger`` — the visibility group the bound compose function reads — so the
        overlay re-stacks without rebuilding the control. A move past either end is a no-op: the top end
        overshoots the list and ``move_layer`` raises ``IndexError``, which is caught; the bottom end would
        reach index ``-1``, which ``move_layer`` instead *wraps* to the top, so a sub-zero target is refused
        explicitly before the call (F1) rather than left to a guard that never fires for it.

        Args:
            pn: The imported panel module.
            offered_ids: The ids the control offers, in draw order.
            trigger: The widget whose ``value`` the composed view is bound to; poked after each move so the
                view recomposes in the new order.

        Returns:
            A ``panel.Column`` of one ``▲``/``▼`` button row per offered layer, labelled by id.
        """

        def _mover(layer_id: str, delta: int) -> Any:
            """Return the click handler that nudges ``layer_id`` by ``delta`` places in draw order.

            Args:
                layer_id: The layer the button moves.
                delta: ``-1`` to move down the overlay (drawn earlier), ``+1`` to move up (drawn later).

            Returns:
                A ``callback(event)`` for ``Button.on_click``.
            """

            def _move(_event: Any) -> None:
                """Move the layer and re-trigger the composed view, ignoring a move out of its band.

                Args:
                    _event: The Panel button event, unused — the layer and direction are captured above.
                """
                order = self.layer_ids
                if layer_id not in order:  # removed since the control was built
                    return
                target = order.index(layer_id) + delta
                # Refuse a sub-zero target explicitly: `move_layer` accepts a negative index and wraps it
                # (`index % count`) to the top of the band, so `-1` on the bottom layer would invert the
                # overlay instead of doing nothing (F1). The top end raises IndexError and is caught below.
                if target < 0:
                    return
                try:
                    self.move_layer(layer_id, target)
                except IndexError:  # already at the top of its band — nothing to do
                    return
                trigger.param.trigger("value")

            return _move

        rows = []
        for layer_id in offered_ids:
            up = pn.widgets.Button(label=f"▲ {layer_id}", width=110)
            down = pn.widgets.Button(label=f"▼ {layer_id}", width=110)
            up.on_click(_mover(layer_id, 1))
            down.on_click(_mover(layer_id, -1))
            rows.append(pn.Row(up, down))
        return pn.Column(*rows)

    def _basemap_select(self, pn: Any, *, requested: bool) -> Any:
        """Build the layer-control basemap ``Select``, or ``None`` on a non-Web-Mercator map.

        Args:
            pn: The imported panel module.
            requested: Whether the caller named ``"basemap"`` in ``controls`` rather than leaving the
                default. An explicit request on a non-Web-Mercator map is
                refused — the answer ``dashboard(widgets=("basemap",))`` already gives — while an
                unprompted one is dropped and logged, since nothing was asked for.

        Returns:
            A ``panel.widgets.Select`` over :data:`_BASEMAP_CHOICES`, or ``None`` when the display CRS is
            not EPSG:3857 and the switch was not requested — in which case the omission is logged rather
            than left to be guessed at.

        Raises:
            ValueError: when ``requested`` is true and the display CRS is not EPSG:3857; the message
                names the CRS the map actually uses.
        """
        if not same_crs(self.crs, 3857):
            if requested:
                self._require_web_mercator("layer_control basemap")
            from loguru import logger

            logger.info(
                f"layer_control(): basemap switch omitted — Bokeh renders tiles in EPSG:3857 only and "
                f"this map uses crs={self.crs!r}; build the map with InteractiveMap(crs=3857) for it."
            )
            return None
        return pn.widgets.Select(label="Basemap", options=_BASEMAP_CHOICES)

    def _compose_visible_layers(
        self,
        shown: Sequence[str],
        op: float = 1.0,
        basemap: Any = None,
        always: Sequence[str] = (),
    ) -> Any:
        """Compose the layers named in ``shown`` into a styled overlay (the layer-control view).

        The opacity is applied over the style the builders recorded for **each** of those layers (read back
        through :meth:`~digitalearth.interactive.core.base.InteractiveMapBase.style_of`), so hiding and re-showing
        a layer cannot quietly drop its ``cmap``/``clim`` — nor repaint it in another layer's colours, which
        is what merging them into one spec did (#300).

        Args:
            shown: The **ids** of the visible layers (the toggle widget's values — IN-1). An id no longer on
                the map (removed since the control was built) is skipped rather than raising.
            op: Opacity applied to colour-mapped layers.
            basemap: Provider name from the basemap ``Select``, or ``None`` to leave the basemap as built.
            always: Ids of the layers the control never offered — ``layer_control(layers=...)`` lists a
                subset, and a layer nobody can toggle is not a layer anybody hid, so it is composed in
                regardless of ``shown``. Empty when the control offered every layer.

        Returns:
            A blank ``hv.Overlay`` when nothing is shown and nothing is always-on, else the overlay of the
            chosen layers in draw order at opacity ``op``, over the chosen basemap when one is selected.
        """
        gv, hv = _require_holoviz()
        # Ids → current positions, read fresh each call so a reorder since the control was built is honoured.
        # De-duplicated and sorted into draw order: the toggles and the always-on set are two ways of naming
        # layers, and the overlay has to be built bottom-first either way. The flush a stale basemap needs is
        # inside `_reconcile_view`, the one composition path this now shares with the dashboard widgets (IN-2).
        order = self.layer_ids
        wanted_ids = set(shown) | set(always)
        indices = sorted(
            order.index(layer_id) for layer_id in wanted_ids if layer_id in order
        )
        chosen = [self.layers[index] for index in indices]
        if not chosen:
            return hv.Overlay([])
        return self._reconcile_view(
            chosen, {"alpha": op}, basemap, basemap_context="layer_control basemap"
        )

    def attribute_table(
        self, features: Any, *, linked: bool = False, source: Any = None
    ) -> Any:
        """Build a ``Tabulator`` attribute table of a vector ``FeatureCollection`` (DI.13 / IN-5).

        With ``linked=False`` (the default) the table is a **read-only view** of the attributes. With
        ``linked=True`` it is a **two-way selection companion** to the map: a ``Selection1D`` stream is
        shared between the table's row selection and a map layer's element, so selecting rows highlights the
        matching geometry and brushing the map selects the matching rows. Either way the cells are
        ``disabled`` so the view cannot be edited into disagreeing with the data.

        Args:
            features: A pyramids ``FeatureCollection`` (or GeoDataFrame) whose non-geometry columns
                populate the table.
            linked: When ``True`` (IN-5), wire a two-way selection link to ``source`` — the table becomes
                row-selectable and its selection mirrors the map's, in both directions, through one shared
                ``Selection1D`` stream (a re-entrancy guard stops the echo). Needs a live kernel to
                round-trip a *gesture*, but the Python link itself is live immediately.
            source: The map layer the link listens on; defaults to the layer added last. Ignored when
                ``linked=False``.

        Returns:
            A ``panel.widgets.Tabulator`` of the attribute columns — paginated and ``disabled``; row-
            selectable and selection-linked to the map when ``linked=True``.

        Raises:
            ValueError: when ``linked=True`` but the map has no layer to link to.

        Examples:
            - The geometry column is dropped; what is left is the attributes, unchanged:
                ```python
                >>> from pyramids.feature import FeatureCollection             # doctest: +SKIP
                >>> from digitalearth.interactive import InteractiveMap        # doctest: +SKIP
                >>> fc = FeatureCollection.read_file("tests/data/points.geojson")  # doctest: +SKIP
                >>> table = InteractiveMap().attribute_table(fc)               # doctest: +SKIP
                >>> list(table.value.columns)                                  # doctest: +SKIP
                ['fid']
                >>> len(table.value) == len(fc)                                # doctest: +SKIP
                True

                ```
            - ``linked=True`` returns a row-selectable table whose selection drives the map and back:
                ```python
                >>> from digitalearth.interactive import InteractiveMap        # doctest: +SKIP
                >>> m = InteractiveMap().points(fc)                           # doctest: +SKIP
                >>> table = m.attribute_table(fc, linked=True)                 # doctest: +SKIP
                >>> table.selection = [0, 2]        # selecting rows ...        # doctest: +SKIP
                >>> m._table_links[-1][1].index     # ... drives the stream     # doctest: +SKIP
                [0, 2]

                ```
        """
        pn = _require_panel()
        pn.extension("tabulator")
        frame = features.drop(columns=[features.geometry.name], errors="ignore")
        if not linked:
            return pn.widgets.Tabulator(
                frame, disabled=True, pagination="remote", page_size=20
            )
        return self._linked_attribute_table(frame, source=source)

    def data_link(self, source: Any, target: Any) -> Any:
        """Declaratively link two equal-length HoloViews elements so a selection co-highlights.

        A ``holoviews.plotting.links.DataLink`` ties ``source`` and ``target`` (e.g. an ``hv.Table`` and a
        glyph built from the same rows) at the Bokeh level, so selecting in one highlights the matching
        rows in the other **without a kernel** — unlike :meth:`attribute_table` (``linked=True``), whose
        Tabulator↔map link round-trips a ``Selection1D`` stream to Python. It links HoloViews elements, not a
        Panel ``Tabulator``. HoloViews' ``Link.registry`` owns the returned link, so it is not retained here.

        Args:
            source: The first HoloViews element (e.g. an ``hv.Table``).
            target: The second HoloViews element, same length and row order as ``source``.

        Returns:
            The ``DataLink`` instance (kept alive by HoloViews' registry).

        Raises:
            ImportError: when the ``interactive`` extra is not installed.
            ValueError: when ``source`` and ``target`` have different lengths (``DataLink`` itself would only
                error at render time).
        """
        _require_panel()
        from holoviews.plotting.links import DataLink

        if (
            hasattr(source, "__len__")
            and hasattr(target, "__len__")
            and len(source) != len(target)
        ):
            raise ValueError(
                f"data_link() needs equal-length objects; got {len(source)} and {len(target)}"
            )
        return DataLink(source=source, target=target)

    def perspective(self, features: Any, **kwargs: Any) -> Any:
        """Build a ``Perspective`` pivot pane over a vector layer's attributes — #683 IBT-17.

        The interactive-pivot companion to :meth:`attribute_table`: the same attribute frame (its geometry
        column dropped), handed to ``panel.pane.Perspective`` so the viewer can group, pivot, filter and
        aggregate the columns in-browser — the exploratory counterpart of the read-only Tabulator.

        Args:
            features: A pyramids ``FeatureCollection`` (or GeoDataFrame) whose non-geometry columns populate
                the pivot.
            **kwargs: Forwarded to ``panel.pane.Perspective`` (e.g. ``plugin``, ``group_by``, ``aggregates``).

        Returns:
            A ``panel.pane.Perspective`` over the attribute columns.

        Raises:
            ImportError: when the ``interactive`` extra is not installed.
        """
        pn = _require_panel()
        pn.extension("perspective")
        frame = features.drop(columns=[features.geometry.name], errors="ignore")
        return pn.pane.Perspective(frame, **kwargs)

    def _linked_attribute_table(self, frame: Any, *, source: Any = None) -> Any:
        """Build a row-selectable table two-way-linked to a map layer's selection (IN-5).

        Args:
            frame: The attribute frame (geometry already dropped) to show.
            source: The map layer to link to; defaults to the one added last.

        Returns:
            The ``panel.widgets.Tabulator`` whose selection mirrors the map's, kept alive on the map.

        Note:
            The link maps a table row *position* to the element's ``Selection1D`` index, so it is sound only
            when ``frame`` and ``source`` share one row order. The table is built ``sortable=False`` to hold
            that alignment against a client-side sort; a non-selectable ``source`` (e.g. a raster) mirrors
            nothing rather than erroring.
        """
        _require_holoviz()
        from holoviews import streams

        pn = _require_panel()
        # Resolve the element to link to the way `_source_layer` does, inline so this reads only the shared
        # state base (the caller's source, else the layer added last) rather than a sibling mixin's method.
        if source is not None:
            src = source
        elif self._last_layer_id is None:
            raise ValueError(
                "attribute_table(linked=True) needs a source layer — add a builder call or pass source="
            )
        else:
            src = self.layers[self._last_layer_index("attribute_table")]
        # `sortable=False` keeps the link sound (review L3): the link maps a table row *position* straight to
        # a `Selection1D` element index, so a client-side column sort — which reorders rows without touching
        # the element — would cross-map selections to the wrong geometry. Disabling sort holds the two index
        # spaces aligned; the precondition that `frame` and `src` share one row order still stands (see the
        # method docstring), and a non-selectable `src` (e.g. a raster) simply mirrors nothing.
        table = pn.widgets.Tabulator(
            frame,
            disabled=True,
            selectable="checkbox",
            sortable=False,
            pagination="remote",
            page_size=20,
        )
        stream = streams.Selection1D(source=src)
        # One guard for both directions: setting one side's selection fires the other side's handler, which
        # would set this side straight back — the echo that makes a naive two-way link oscillate. While a
        # handler runs the guard is held, so the mirrored write lands silently and stops there.
        guard = {"busy": False}

        def _table_to_map(event: Any) -> None:
            """Push the table's row selection onto the shared stream.

            Args:
                event: The param event carrying the new selection in ``event.new``.
            """
            if guard["busy"]:
                return
            guard["busy"] = True
            try:
                stream.event(index=list(event.new))
            finally:
                guard["busy"] = False

        def _map_to_table(index: Any = None, **_ignore: Any) -> None:
            """Mirror the map's selection back onto the table's rows.

            Args:
                index: The selected row indices from the ``Selection1D`` stream.
                _ignore: Any other stream contents, unused.
            """
            if guard["busy"]:
                return
            guard["busy"] = True
            try:
                table.selection = list(index or [])
            finally:
                guard["busy"] = False

        table.param.watch(_table_to_map, "selection")
        stream.add_subscriber(_map_to_table)
        self._table_links.append((table, stream))
        return table

    def share(
        self, *, params: Sequence[str] = ("cmap", "extent", "time", "basemap")
    ) -> Any:
        """Sync the listed view parameters into the URL for a shareable, reproducible view (DI.13).

        Uses ``panel.state.location`` — available only under a running ``panel serve``. Off-server
        (e.g. in a notebook or test) it returns the params it *would* sync rather than failing, so the
        call is safe everywhere. A pyramids-backed app must be **served**, not exported to WASM/Pyodide
        (no GDAL in the browser).

        Args:
            params: The view parameters to serialise into the URL query string.

        Returns:
            The ``panel.io.location.Location`` it synced to, or the ``params`` tuple when off-server.
        """
        pn = _require_panel()
        location = getattr(pn.state, "location", None)
        if location is None:  # off-server (notebook/test) — nothing to bind to yet
            return tuple(params)
        location.sync(self, {name: name for name in params})
        return location

    def share_url(self, base_url: str = "") -> str:
        """Encode the **whole figure** into a shareable URL, not four hardcoded names (IN-14).

        Where :meth:`share` syncs a fixed handful of view parameters into a running server's URL, this
        serialises the entire :attr:`~digitalearth.interactive.core.base.InteractiveMapBase.figure_spec` — every
        layer, its source, its symbology and the view — into a URL-safe ``?state=`` blob, so a link
        reconstructs the map exactly through
        :meth:`~digitalearth.interactive.core.base.InteractiveMapBase.from_share_url`. It needs no server, which is
        what makes it the general answer the four-name ``share`` is not.

        The figure must be one that can be *written*: a layer built from an in-memory ``FeatureCollection`` or
        dataset has an ``object:`` source that only this process can open, and
        :meth:`~digitalearth.base.spec.FigureSpec.to_dict` refuses it — give the builders a path or URL for a
        figure that can be shared (the same limit :meth:`save`-to-figure has).

        Args:
            base_url: An optional base to hang the query on, e.g. ``"https://host/app"``. Empty returns the
                query string alone (``"?state=…"``).

        Returns:
            The URL carrying the encoded figure.

        Raises:
            ValueError: when the figure holds an in-memory (``object:``) source that cannot be serialised.

        Examples:
            - A sourceless map round-trips through the URL it produces:
                ```python
                >>> from digitalearth.interactive import InteractiveMap
                >>> url = InteractiveMap(crs=4326).share_url()
                >>> url.startswith("?state=")
                True
                >>> InteractiveMap.from_share_url(url).crs
                4326

                ```
        """
        import base64
        import json

        state = self.figure_spec.to_dict()
        blob = base64.urlsafe_b64encode(json.dumps(state).encode("utf-8")).decode(
            "ascii"
        )
        # Strip a trailing separator first, so a base already ending in `?` or `&` does not produce `?&state=`
        # or `&&state=` (L1); the separator is then `&` only when a real query already follows the `?`.
        base = base_url.rstrip("?&")
        separator = "&" if "?" in base else "?"
        return f"{base}{separator}state={blob}"
