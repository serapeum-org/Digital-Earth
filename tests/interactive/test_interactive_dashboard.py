"""DI.4 — Panel dashboards + HTML export (+ cross-tier compose).

Asserts the dashboard is a Panel Viewable with the requested widgets, that the bound view re-renders
with widget overrides, that ``save_app`` writes a non-trivial standalone file, and that the cross-tier
PyVista pane degrades cleanly without the ``[3d]`` extra. Runs in the ``interactive`` pixi env.
"""

import pytest

from digitalearth.interactive import InteractiveMap

hv = pytest.importorskip("holoviews")
gv = pytest.importorskip("geoviews")
pn = pytest.importorskip("panel")


class _StoppableHandle:
    """A periodic-callback stand-in that records stop() and can be told to raise, as a stopped timer does."""

    def __init__(self, raises: Exception | None = None):
        self.stopped = False
        self._raises = raises

    def stop(self) -> None:
        if self._raises is not None:
            raise self._raises
        self.stopped = True


def _resolved_style(element) -> dict:
    """Read back the options HoloViews resolved for ``element`` (plot options under style options).

    Args:
        element: A HoloViews element taken from a composed, restyled object.

    Returns:
        dict: the element's resolved ``plot`` and ``style`` options, merged — ``cmap``/``alpha`` land in
        ``style`` and ``clim`` in ``plot``, and an override has to be read back from wherever it landed.
    """
    style = hv.Store.lookup_options("bokeh", element, "style").kwargs
    plot = hv.Store.lookup_options("bokeh", element, "plot").kwargs
    return {**plot, **style}


@pytest.fixture
def m(dataset) -> InteractiveMap:
    """A Web-Mercator map carrying one raster layer."""
    return InteractiveMap().field(dataset)


@pytest.fixture
def point_fc():
    """The point fixture as a pyramids FeatureCollection (for the vector-only override test)."""
    from pyramids.feature import FeatureCollection

    return FeatureCollection.read_file("tests/data/points.geojson")


class TestDashboard:
    """``dashboard`` — the Panel layout + reactive widgets."""

    def test_is_panel_viewable(self, m):
        app = m.dashboard()
        assert isinstance(app, pn.viewable.Viewable), (
            f"not a Panel Viewable: {type(app)}"
        )

    def test_requested_widgets_present(self, m):
        app = m.dashboard(widgets=("cmap", "alpha", "basemap"))
        names = {w.name for w in app.select(pn.widgets.Widget)}
        assert {"Colormap", "Opacity", "Basemap"} <= names, f"missing widgets: {names}"

    def test_unknown_widget_raises(self, m):
        with pytest.raises(ValueError, match="unknown dashboard widget"):
            m.dashboard(widgets=("bogus",))

    def test_unknown_widget_suggests_the_nearest_name(self, m):
        """IN-13 — a near-miss widget name gets a did-you-mean, not just the list."""
        with pytest.raises(ValueError, match="did you mean 'cmap'"):
            m.dashboard(widgets=("cmp",))

    def test_the_widget_vocabulary_is_declared_data(self, m):
        """IN-9 — the builders are driven by the declared vocabulary, not an if/elif."""
        from digitalearth.interactive.app.dashboard import _DASHBOARD_WIDGETS

        assert set(m._dashboard_widget_builders(pn)) == set(_DASHBOARD_WIDGETS)

    def test_a_template_hosts_the_app(self, m):
        """IN-9 — ``template=`` returns the named Panel template instance."""
        app = m.dashboard(template="fast")
        assert isinstance(app, pn.template.FastListTemplate)

    def test_an_unknown_template_suggests_the_nearest(self, m):
        """IN-13 — a near-miss template name gets a did-you-mean."""
        with pytest.raises(ValueError, match="did you mean 'fast'"):
            m.dashboard(template="fastt")

    def test_title_renders_as_heading(self, m):
        app = m.dashboard(title="Discharge")
        markdowns = [p for p in app.select(pn.pane.Markdown)]
        assert any("Discharge" in p.object for p in markdowns), "title heading missing"

    def test_sidebar_vs_row_layout(self, m):
        sidebar = m.dashboard(sidebar=True, widgets=("cmap",))
        inline = m.dashboard(sidebar=False, widgets=("cmap",))
        assert isinstance(sidebar, pn.viewable.Viewable)
        assert isinstance(inline, pn.viewable.Viewable)

    def test_bound_view_applies_widget_overrides(self, m):
        """The bound render function restyles the map from widget values."""
        out = m._render_with_overrides({"cmap": "magma", "alpha": 0.3})
        style = hv.Store.lookup_options("bokeh", out, "style").kwargs
        assert style.get("cmap") == "magma", (
            f"cmap override not applied: {style.get('cmap')}"
        )

    def test_override_with_no_values_returns_map_unchanged(self, m):
        out = m._render_with_overrides({})
        assert isinstance(out, hv.core.Dimensioned), (
            "no-override path must return the rendered map"
        )

    def test_override_on_vector_only_map_does_not_raise(self, point_fc):
        """cmap/alpha on a vector-only map must not raise — HoloViews applies them where they match,
        leaving a points-only map unchanged (M2: no broad except-swallow needed)."""
        vmap = InteractiveMap().points(point_fc)
        out = vmap._render_with_overrides({"cmap": "magma", "alpha": 0.3})
        assert isinstance(out, hv.core.Dimensioned), "must return the map, not raise"


class TestServeAndExport:
    """``serve`` / ``save_app`` — live and offline outputs."""

    def test_serve_returns_servable(self, m):
        app = m.serve(widgets=("cmap",))
        assert isinstance(app, pn.viewable.Viewable)

    def test_stop_session_handle_stops_and_deregisters(self):
        """The session-teardown helper stops a periodic handle and drops it from the registry (SonarCloud
        S3776 extraction)."""
        from digitalearth.interactive.app.dashboard import _stop_session_handle

        handle = _StoppableHandle()
        registry = [handle]
        _stop_session_handle(handle, registry)
        assert handle.stopped is True
        assert registry == []

    def test_stop_session_handle_swallows_an_already_stopped_timer(self):
        """A handle that raises on stop (already stopped / no running loop) is still deregistered, not
        propagated (SonarCloud S3776 extraction)."""
        from digitalearth.interactive.app.dashboard import _stop_session_handle

        handle = _StoppableHandle(raises=RuntimeError("no running event loop"))
        registry = [handle]
        _stop_session_handle(handle, registry)
        assert registry == []

    def test_stop_session_handle_tolerates_a_handle_without_stop(self):
        """A handle that has no stop() and is absent from the registry is a safe no-op — both guard branches
        (SonarCloud S3776 extraction)."""
        from digitalearth.interactive.app.dashboard import _stop_session_handle

        registry: list = []
        _stop_session_handle(
            object(), registry
        )  # no stop attr, and not in the registry
        assert registry == []

    def test_serve_plan_models_the_deployment(self, m):
        """`serve_plan` models the session hooks and scaling without launching a server (IN-10 #435).

        Args:
            m: The map fixture.
        """
        plan = m.serve_plan(
            onload=lambda: None, periodic=lambda: None, period_ms=500, num_procs=2
        )
        assert plan.has_onload, plan
        assert plan.periodic_ms == 500, plan
        assert plan.num_procs == 2, plan
        assert plan.live, "an onload + periodic deployment must read as live"
        assert "refresh 500ms" in plan.summary, plan.summary

    def test_serve_plan_bare_is_not_live(self, m):
        """With no session hooks the deployment serves a static first render (IN-10 #435).

        Args:
            m: The map fixture.
        """
        plan = m.serve_plan()
        assert not plan.live, plan
        assert plan.periodic_ms is None, plan
        assert not plan.has_onload, plan

    def test_close_releases_session_callbacks_and_table_links(self, m, point_fc):
        """`close()` stops per-session periodic callbacks and drops the linked-table registry (review L1).

        Args:
            m: The map fixture (carries a field layer to link against).
            point_fc: The point FeatureCollection fixture.
        """
        stopped = []

        class _StubPeriodic:
            """Stand-in for a session's PeriodicCallback handle that records being stopped."""

            def stop(self):
                stopped.append(True)

        m._session_callbacks.append(_StubPeriodic())
        m.attribute_table(point_fc, linked=True)
        assert m._session_callbacks, "precondition: session callbacks populated"
        assert m._table_links, "precondition: table links populated"
        m.close()
        assert stopped == [True], "close() must stop the periodic callback"
        assert not m._session_callbacks, "close() must drop periodic callbacks"
        assert not m._table_links, "close() must drop linked-table registry"

    def test_serve_defers_periodic_to_a_per_session_onload(self, m, monkeypatch):
        """`serve(periodic=...)` spins no timer at call time; it installs per session on load (review M1).

        Args:
            m: The map fixture.
            monkeypatch: Captures the per-session onload hook `serve` registers.
        """
        captured = []
        monkeypatch.setattr(pn.state, "onload", lambda fn: captured.append(fn))
        loaded = []
        m.serve(
            onload=lambda: loaded.append("load"),
            periodic=lambda: None,
            period_ms=250,
            widgets=("cmap",),
        )
        assert m._session_callbacks == [], (
            "no periodic timer may start before a session connects"
        )
        assert captured, "serve() must register a per-session onload hook"
        captured[0]()
        assert loaded == ["load"], "the caller's onload must run per session"
        assert len(m._session_callbacks) == 1, (
            "the periodic callback is created per session, on load"
        )

    def test_save_app_writes_standalone_file(self, m, tmp_path):
        out = tmp_path / "app.html"
        assert m.save_app(str(out), widgets=("cmap",)) == out
        assert out.stat().st_size > 1_000, (
            "exported app should be a non-trivial HTML page"
        )


class TestCrossTierPane:
    """``cross_tier_pane`` — embed an M1 Scene3D, degrade cleanly without [3d]/VTK."""

    def test_missing_vtk_degrades_with_actionable_error(self, m, monkeypatch):
        """With vtk unavailable (find_spec → None), a clear ImportError naming [3d] surfaces."""
        import digitalearth.interactive.app.dashboard as dash

        monkeypatch.setattr(dash, "find_spec", lambda name: None, raising=False)

        class _FakeScene:
            plotter = object()

        fakeScene = _FakeScene()
        with pytest.raises(ImportError, match=r"digitalearth\[3d\]"):
            m.cross_tier_pane(fakeScene)

    def test_pane_built_when_vtk_present(self, m, monkeypatch):
        """When vtk is importable, the helper hands the render window to panel.pane.VTK."""
        import digitalearth.interactive.app.dashboard as dash

        monkeypatch.setattr(dash, "find_spec", lambda name: object(), raising=False)
        captured = {}

        def _fake_vtk(window, **kwargs):
            captured["window"] = window
            return "vtk-pane"

        monkeypatch.setattr(pn.pane, "VTK", _fake_vtk)

        sentinel = object()

        class _FakePlotter:
            ren_win = sentinel

        class _FakeScene:
            plotter = _FakePlotter()

        assert m.cross_tier_pane(_FakeScene()) == "vtk-pane"
        assert captured["window"] is sentinel, (
            "the plotter render window must be forwarded"
        )


class TestDeckglPane:
    """``deckgl_pane`` — embed the web tier's deck.gl layers, from a map or a ready-made spec."""

    STYLE = "https://basemaps.cartocdn.com/gl/positron-gl-style/style.json"

    def test_builds_the_spec_from_a_web_map(self, m):
        """Anything with ``to_deck_spec()`` is asked for its spec, and pane options are forwarded."""

        class _FakeWebMap:
            def to_deck_spec(self):
                return {"initialViewState": {"zoom": 3}, "layers": [], "mapStyle": None}

        pane = m.deckgl_pane(_FakeWebMap(), height=300)
        assert isinstance(pane, pn.pane.DeckGL)
        assert pane.height == 300
        assert pane.object["initialViewState"] == {"zoom": 3}

    def test_uneven_rows_reach_the_model_unchanged(self, m):
        """Paths of different lengths, which Panel cannot put in columns, are sent as rows."""
        rows = [{"path": [[0, 0], [1, 1]]}, {"path": [[0, 0], [1, 1], [2, 2]]}]
        spec = {"layers": [{"@@type": "PathLayer", "id": "p", "data": rows}]}
        model = m.deckgl_pane(spec).get_root()
        assert list(model.layers[0]["data"]) == rows
        assert model.data_sources == []
        assert spec["layers"][0]["data"] is rows, "the caller's spec must not change"

    @pytest.mark.parametrize(
        ("style", "options", "warning"),
        [
            (STYLE, {}, None),
            (None, {}, None),
            ("mapbox://styles/mapbox/dark-v9", {"mapbox_api_key": "key"}, None),
            ("https://tiles.openfreemap.org/styles/liberty", {}, "Mapbox key"),
            ({"version": 8, "sources": {}}, {}, "style given as a dict"),
            ({"version": 8}, {"mapbox_api_key": "key"}, "style given as a dict"),
        ],
    )
    def test_only_basemaps_panel_can_draw_are_kept(self, m, style, options, warning):
        """A style Panel cannot draw is dropped with a warning saying why, so the layers still show."""
        from loguru import logger

        messages = []
        sink = logger.add(messages.append, level="WARNING")
        try:
            pane = m.deckgl_pane({"layers": [], "mapStyle": style}, **options)
        finally:
            logger.remove(sink)
        assert pane.object["mapStyle"] == (style if warning is None else None)
        assert len(messages) == (0 if warning is None else 1)
        assert all(warning in str(message) for message in messages)

    def test_a_spec_without_a_style_or_controller_gets_both(self, m):
        """Panel's front end needs a ``mapStyle`` key, and the view should pan and zoom."""
        assert m.deckgl_pane({}).object == {
            "mapStyle": None,
            "controller": True,
            "layers": [],
        }

    def test_other_objects_are_refused(self, m):
        """Something that is neither a web map nor a spec is refused, naming the web extra."""
        other = object()
        with pytest.raises(TypeError, match=r"digitalearth\[web\].*got object"):
            m.deckgl_pane(other)


class TestLayerControlAndTable:
    """DI.13 — layer manager, attribute table, URL share."""

    @pytest.fixture
    def multi(self, dataset):
        from pyramids.feature import FeatureCollection

        fc = FeatureCollection.read_file("tests/data/points.geojson")
        return InteractiveMap().field(dataset).points(fc)

    def test_layer_control_is_viewable_with_toggles(self, multi):
        panel_obj = multi.layer_control().layer_control_panel
        assert isinstance(panel_obj, pn.viewable.Viewable)
        groups = panel_obj.select(pn.widgets.CheckBoxGroup)
        assert groups, "one toggle per layer expected"
        assert len(groups[0].options) == 2, "one toggle per layer expected"

    def test_layer_control_has_opacity_and_basemap(self, multi):
        panel_obj = multi.layer_control(
            controls=("visibility", "opacity", "basemap")
        ).layer_control_panel
        assert panel_obj.select(pn.widgets.FloatSlider), "opacity slider missing"
        assert panel_obj.select(pn.widgets.Select), "basemap switch missing"

    def test_layer_control_without_layers_raises(self):
        interactiveMap = InteractiveMap()
        with pytest.raises(ValueError, match="at least one layer"):
            interactiveMap.layer_control()

    def test_compose_visible_all_hidden_is_blank_overlay(self, multi):
        """With nothing shown the layer-control view is a blank overlay (not an error)."""
        out = multi._compose_visible_layers([], op=1.0)
        assert isinstance(out, hv.Overlay)
        assert len(out) == 0

    def test_compose_visible_single_layer(self, multi):
        out = multi._compose_visible_layers([multi.layer_ids[0]], op=0.5)
        assert isinstance(out, hv.core.Dimensioned)

    def test_compose_visible_multiple_layers(self, multi):
        out = multi._compose_visible_layers(list(multi.layer_ids), op=0.7)
        assert isinstance(out, hv.Overlay)
        assert len(out) == 2

    def test_attribute_table_is_tabulator_without_geometry(self):
        from pyramids.feature import FeatureCollection

        fc = FeatureCollection.read_file("tests/data/points.geojson")
        table = InteractiveMap().attribute_table(fc)
        assert isinstance(table, pn.widgets.Tabulator)
        assert "geometry" not in list(table.value.columns), (
            "geometry column must be dropped"
        )
        assert "fid" in list(table.value.columns)

    def test_share_off_server_returns_params(self, multi):
        """Off a running server (no session), pn.state.location is None, so share() returns the
        params it would sync rather than crashing."""
        assert pn.state.location is None, "test assumes no active Panel session"
        out = multi.share(params=("cmap", "extent"))
        assert out == ("cmap", "extent")


class TestBasemapWidgetIsWired:
    """#244 — the basemap widgets actually change the map (dashboard *and* layer control)."""

    @pytest.fixture
    def multi(self, dataset, point_fc):
        return InteractiveMap().field(dataset).points(point_fc)

    def test_dashboard_basemap_override_changes_the_tile_layer(self, m):
        """Picking a provider prepends that provider's tiles, not the same map twice."""
        dark = m._render_with_overrides({"basemap": "CartoDark"})
        osm = m._render_with_overrides({"basemap": "OSM"})
        dark_tiles = [e for e in dark if type(e).__name__ in ("WMTS", "Tiles")]
        osm_tiles = [e for e in osm if type(e).__name__ in ("WMTS", "Tiles")]
        assert dark_tiles, "the CartoDark value must add a tile layer"
        assert osm_tiles, "the OSM value must add a tile layer"
        assert dark_tiles[0].data != osm_tiles[0].data, (
            f"the provider must change the tile source: {dark_tiles[0].data}"
        )

    def test_dashboard_basemap_replaces_an_existing_basemap(self, dataset):
        """On a map that already called tiles(), the widget swaps the basemap instead of stacking."""
        built = InteractiveMap().field(dataset).basemap("CartoLight")
        out = built._render_with_overrides({"basemap": "OSM"})
        tiles = [e for e in out if type(e).__name__ in ("WMTS", "Tiles")]
        assert len(tiles) == 1, f"exactly one basemap expected, got {len(tiles)}"
        assert "openstreetmap" in tiles[0].data.lower(), (
            f"the chosen provider must win: {tiles[0].data}"
        )

    def test_dashboard_basemap_offers_the_shared_provider_list(self, m):
        """One provider list backs the dashboard widget and the layer-control switch."""
        from digitalearth.interactive.app.dashboard import _BASEMAP_CHOICES

        app = m.dashboard(widgets=("basemap",))
        selects = [w for w in app.select(pn.widgets.Select) if w.name == "Basemap"]
        assert selects, "the basemap Select is missing"
        assert list(selects[0].options) == list(_BASEMAP_CHOICES), (
            f"dashboard must use the shared provider list: {selects[0].options}"
        )

    def test_dashboard_basemap_refused_on_a_non_mercator_map(self, dataset):
        """Bokeh renders tiles in 3857 only, so the widget is refused rather than misaligned."""
        non_mercator = InteractiveMap(crs=4326).field(dataset)
        with pytest.raises(ValueError, match="Web-Mercator"):
            non_mercator.dashboard(widgets=("basemap",))

    def test_tiles_accept_web_mercator_spelled_as_a_string(self):
        """``crs="EPSG:3857"`` is Web Mercator, so tiles are drawn rather than refused (#287).

        Test scenario:
            The check compared ``self.crs != 3857``; the constructor keeps the string, so the map was refused
            for not being in the CRS it is in.
        """
        m = InteractiveMap(crs="EPSG:3857").basemap()
        assert len(m.layers) == 1, m.layers

    def test_the_basemap_select_is_built_for_web_mercator_spelled_as_a_string(self):
        """The layer-control basemap switch reads the display CRS by meaning too (#287)."""
        select = InteractiveMap(crs="EPSG:3857")._basemap_select(pn, requested=True)
        assert isinstance(select, pn.widgets.Select), type(select)

    def test_layer_control_binds_its_basemap_select(self, multi):
        """The layer-control Select is passed to pn.bind, not merely laid out."""
        panel_obj = multi.layer_control(
            controls=("visibility", "basemap")
        ).layer_control_panel
        bound = panel_obj.select(pn.param.ParamFunction)[0].object
        assert "basemap" in getattr(bound, "_dinfo", {}).get("kw", {}), (
            "the basemap Select must be bound to the layer-control view"
        )

    def test_layer_control_compose_honours_the_basemap(self, multi):
        """The bound view really composes the chosen provider under the visible layers."""
        out = multi._compose_visible_layers([multi.layer_ids[0]], op=0.5, basemap="OSM")
        tiles = [e for e in out if type(e).__name__ in ("WMTS", "Tiles")]
        assert tiles, (
            "the layer-control basemap must reach the overlay: "
            f"{[type(e).__name__ for e in out]}"
        )
        assert "openstreetmap" in tiles[0].data.lower(), (
            f"the chosen provider must be the one composed: {tiles[0].data}"
        )

    def test_unprompted_switch_follows_the_display_crs(self, dataset, point_fc):
        """Left at its default the switch is furniture: offered on 3857, dropped elsewhere.

        Args:
            dataset: The raster fixture.
            point_fc: The point fixture.

        Test scenario:
            Nobody asked for a basemap here — ``layer_control()`` offers one unprompted — so a map that
            cannot carry tiles drops the widget (and logs why) instead of refusing the whole control.
        """
        built = InteractiveMap().field(dataset).points(point_fc).layer_control()
        mercator = built.layer_control_panel
        assert [w for w in mercator.select(pn.widgets.Select) if w.name == "Basemap"], (
            "a Web-Mercator map must still get the switch by default"
        )
        elsewhere = (
            InteractiveMap(crs=4326).field(dataset).points(point_fc).layer_control()
        )
        other = elsewhere.layer_control_panel
        assert not [
            w for w in other.select(pn.widgets.Select) if w.name == "Basemap"
        ], "a non-Mercator map must not offer a basemap switch"

    def test_explicit_switch_is_refused_off_mercator(self, dataset, point_fc):
        """Naming ``"basemap"`` is a request, and an impossible request is refused, not dropped.

        Args:
            dataset: The raster fixture.
            point_fc: The point fixture.

        Test scenario:
            The two halves of this module used to answer the same condition differently — ``dashboard``
            raised, ``layer_control`` logged and dropped — so a caller who asked outright got a control
            missing a widget and no error. The policy is now keyed on whether the basemap was asked for.
        """
        non_mercator = InteractiveMap(crs=4326).field(dataset).points(point_fc)
        with pytest.raises(ValueError, match="Web-Mercator") as excinfo:
            non_mercator.layer_control(controls=("visibility", "basemap"))
        assert "4326" in str(excinfo.value), (
            f"the refusal must name the display CRS: {excinfo.value}"
        )

    def test_false_never_builds_the_switch(self, multi):
        """``False`` still means never, on a Web-Mercator map too.

        Args:
            multi: A Web-Mercator map carrying a raster and a point layer.

        Test scenario:
            The tri-state default must not turn the opt-out into "offer it anyway".
        """
        panel_obj = multi.layer_control(
            controls=("visibility", "opacity")
        ).layer_control_panel
        assert not [
            w for w in panel_obj.select(pn.widgets.Select) if w.name == "Basemap"
        ], "a control set without 'basemap' must not build the switch"

    def test_both_entry_points_refuse_an_explicit_request_alike(self, dataset):
        """One condition, one policy: both entry points refuse, and both name the CRS.

        Args:
            dataset: The raster fixture.

        Test scenario:
            This is the finding itself — the same "not Web Mercator" condition had opposite answers in
            one module. Asserting the two messages agree is what keeps them from drifting apart again.
        """
        non_mercator = InteractiveMap(crs=4326).field(dataset)
        messages = []
        for call in (
            lambda: non_mercator.dashboard(widgets=("basemap",)),
            lambda: non_mercator.layer_control(controls=("visibility", "basemap")),
        ):
            with pytest.raises(ValueError) as excinfo:
                call()
            messages.append(str(excinfo.value))
        assert all("crs=4326" in message for message in messages), messages
        assert all("EPSG:3857" in message for message in messages), messages


class TestBothOverridePathsRestyleTheSameElements:
    """M13 — the dashboard's overrides and the layer control's slider cover one element set, not two."""

    @pytest.fixture
    def mixed(self, dataset) -> InteractiveMap:
        """A map carrying one of each element type an override reaches: ``Image``, ``QuadMesh``, ``RGB``."""
        return (
            InteractiveMap()
            .field(dataset)
            .quadmesh(dataset)
            .rgb(dataset, bands=(1, 1, 1))
        )

    def test_dashboard_overrides_reach_quadmesh_and_rgb(self, mixed):
        """The cmap/alpha widgets restyle ``Image`` **and** ``QuadMesh``, and set ``RGB``'s alpha.

        Args:
            mixed: The three-element map.

        Test scenario:
            This path restyled ``Image``/``QuadMesh`` and left ``RGB`` alone, so an RGB layer sat at
            full opacity while the slider moved. ``cmap`` genuinely cannot apply to ``RGB`` — three
            colour channels, no scalar to map — so the assertion is alpha everywhere, cmap where it
            means something.
        """
        out = mixed._render_with_overrides({"cmap": "magma", "alpha": 0.3})
        styled = {type(element).__name__: _resolved_style(element) for element in out}
        assert set(styled) == {"Image", "QuadMesh", "RGB"}, sorted(styled)
        for name in ("Image", "QuadMesh"):
            assert styled[name].get("cmap") == "magma", (
                f"{name} ignored the colormap selector: {styled[name].get('cmap')}"
            )
        assert all(styled[name].get("alpha") == 0.3 for name in styled), {
            name: options.get("alpha") for name, options in styled.items()
        }
        assert styled["RGB"].get("cmap") is None, (
            f"an RGB composite has no scalar to colour-map: {styled['RGB'].get('cmap')}"
        )

    def test_layer_control_opacity_reaches_quadmesh_and_rgb(self, mixed):
        """The layer-control slider restyles the same three, ``QuadMesh`` included.

        Args:
            mixed: The three-element map.

        Test scenario:
            This path restyled ``Image`` and ``RGB``, so a ``QuadMesh`` layer ignored the opacity slider
            while the widget still moved — the mirror image of the dashboard's gap.
        """
        out = mixed._compose_visible_layers(list(mixed.layer_ids), op=0.25)
        styled = {type(element).__name__: _resolved_style(element) for element in out}
        assert set(styled) == {"Image", "QuadMesh", "RGB"}, sorted(styled)
        assert all(styled[name].get("alpha") == 0.25 for name in styled), {
            name: options.get("alpha") for name, options in styled.items()
        }

    def test_the_two_paths_restyle_the_same_element_set(self, mixed):
        """Whatever the element set is, both widgets must move it — that is the finding.

        Args:
            mixed: The three-element map.

        Test scenario:
            Comparing the two paths' restyled sets directly is what makes the drift impossible to
            reintroduce quietly: one path gaining or losing an element type now fails here, not in a
            widget that moves without changing the picture.
        """
        dashboard_alphas = {
            type(element).__name__: _resolved_style(element).get("alpha")
            for element in mixed._render_with_overrides({"alpha": 0.4})
        }
        control_alphas = {
            type(element).__name__: _resolved_style(element).get("alpha")
            for element in mixed._compose_visible_layers(list(mixed.layer_ids), op=0.4)
        }
        assert dashboard_alphas == control_alphas, (
            f"the two paths restyle different elements: {dashboard_alphas} vs {control_alphas}"
        )
        assert dashboard_alphas == {"Image": 0.4, "QuadMesh": 0.4, "RGB": 0.4}, (
            dashboard_alphas
        )


class TestTheLayerControlSeesTheSameLayersItLabels:
    """Review H9/H10 — a deferred basemap is a layer, and the labels are positional."""

    @staticmethod
    def _labels(built) -> list:
        """Return the checkbox options a layer control built.

        Args:
            built: The map `layer_control()` returned, which holds the panel (#264).

        Returns:
            The option strings, or an empty list when there are none.
        """
        groups = built.layer_control_panel.select(pn.widgets.CheckBoxGroup)
        return list(groups[0].options) if groups else []

    def test_the_labels_are_built_after_the_basemap_is_drawn(self, dataset):
        """`tiles()` inserts the basemap at index 0, and the labels are indices.

        Args:
            dataset: The raster fixture.

        Test scenario:
            The labels were frozen before the flush, so every one of them named the layer to its left once
            the basemap arrived — and the control drew the basemap where the data should be (review H10).
        """
        m = InteractiveMap(crs=3857, tiles="OSM").field(dataset, cmap="magma")
        labels = self._labels(m.layer_control())
        assert labels == ["0: WMTS", "1: Image"], labels

    def test_the_layer_control_draws_the_deferred_basemap(self, dataset):
        """The other widget path flushes too, which is what round-1 H9 fixed on only one of them.

        Args:
            dataset: The raster fixture.
        """
        m = InteractiveMap(crs=3857, tiles="OSM").field(dataset, cmap="magma")
        m.layer_control()
        drawn = m._compose_visible_layers(list(m.layer_ids))
        assert self._names(drawn) == ["WMTS", "Image"], self._names(drawn)

    @staticmethod
    def _names(obj) -> list:
        """Return the element type names of a composed figure, in draw order.

        Args:
            obj: The composed HoloViews object.

        Returns:
            One name per element.
        """
        return [
            type(element).__name__
            for element in (list(obj) if isinstance(obj, hv.Overlay) else [obj])
        ]


class TestADynamicLayerIsClassifiedByWhatItDraws:
    """Review H5 — a `DynamicMap` is a wrapper, and two builders wrap very different elements."""

    @pytest.fixture
    def scattered(self):
        """Return points enough to datashade.

        Returns:
            A GeoDataFrame of 200 points in EPSG:4326.
        """
        import geopandas as gpd
        import numpy as np
        from shapely.geometry import Point

        rng = np.random.default_rng(0)
        return gpd.GeoDataFrame(
            {"v": rng.random(200)},
            geometry=[Point(float(a), float(b)) for a, b in rng.random((200, 2)) * 10],
            crs="EPSG:4326",
        )

    def test_a_datashaded_layer_is_read_as_the_rgb_it_draws(self, scattered):
        """`datashade` produces RGB frames, which have no scalar for a colormap to map.

        Args:
            scattered: The points to shade.

        Test scenario:
            The branch was chosen from the wrapper's own type name, so naming `DynamicMap` as colour-mapped
            sent `cmap` to every datashaded, trajectory and bundled-network layer. HoloViews refuses it —
            from inside the callback, where `param` logs the error and the map stops updating (review H5).
        """
        from digitalearth.interactive.app.dashboard import _drawn_type

        m = InteractiveMap(crs=4326)
        m.datashade(scattered)
        layer = m.layers[0]
        layer[()]  # draw a frame, so the wrapper knows what it produces
        assert _drawn_type(layer) == "RGB", _drawn_type(layer)

    def test_a_colormap_override_does_not_break_a_datashaded_layer(self, scattered):
        """The whole point: the widget moves and the map keeps drawing.

        Args:
            scattered: The points to shade.
        """
        m = InteractiveMap(crs=4326)
        m.datashade(scattered)
        m.layers[0][()]
        composed = m._render_with_overrides({"cmap": "viridis", "alpha": 0.5})
        assert composed[()] is not None, "the frame must still draw"

    def test_a_large_image_is_still_read_as_an_image(self, dataset):
        """The other half: a dynamic raster keeps taking the colormap widget.

        Args:
            dataset: The raster fixture.
        """
        from digitalearth.interactive.app.dashboard import _drawn_type

        m = InteractiveMap(crs=dataset.epsg)
        m.large_image(dataset, cmap="magma")
        m.layers[0][()]
        assert _drawn_type(m.layers[0]) == "Image", _drawn_type(m.layers[0])


class TestTheOverrideBranchIsStillARender:
    """#300 / review H9 — the widget path must do everything `render()` does, not only compose."""

    @staticmethod
    def _names(obj) -> list:
        """Return the element type names of a composed figure, in draw order.

        Args:
            obj: The composed HoloViews object.

        Returns:
            One name per element.
        """
        return [
            type(element).__name__
            for element in (list(obj) if isinstance(obj, hv.Overlay) else [obj])
        ]

    def test_a_deferred_basemap_is_drawn_through_the_override_branch(self, dataset):
        """A map built with `tiles=` defers the basemap until it renders; a widget must not lose it.

        Args:
            dataset: The raster fixture.

        Test scenario:
            Both default widgets produce a value (`cmap='viridis'`, `alpha=1.0`), so the override branch is
            taken on the *first* render — and it skipped the deferred-tiles flush entirely, leaving an
            `InteractiveMap(tiles="OSM")` dashboard with no basemap for the life of the map.
        """
        m = InteractiveMap(crs=3857, tiles="OSM").field(dataset, cmap="magma")
        names = self._names(m._render_with_overrides({"cmap": "viridis", "alpha": 1.0}))
        assert "WMTS" in names, names

    def test_the_two_branches_draw_the_same_layers(self, dataset):
        """Whether a widget moved is not a question about which layers exist.

        Args:
            dataset: The raster fixture.
        """
        with_override = InteractiveMap(crs=3857, tiles="OSM").field(dataset)
        without = InteractiveMap(crs=3857, tiles="OSM").field(dataset)
        assert self._names(
            with_override._render_with_overrides({"alpha": 0.5})
        ) == self._names(without._render_with_overrides({})), "the branches must agree"


class TestInertFlagsAreRefused:
    """#242 / #243 — flags that are not implemented are refused, not silently ignored."""

    @pytest.fixture
    def multi(self, dataset, point_fc):
        return InteractiveMap().field(dataset).points(point_fc)

    def test_layer_control_reorder_true_builds_buttons(self, multi):
        """IN-1 — ``reorder=True`` now adds the move buttons instead of refusing (was #242's inert flag)."""
        import panel as pn

        built = multi.layer_control(reorder=True)
        assert built.layer_control_panel.select(pn.widgets.Button), (
            "reorder buttons missing"
        )

    def test_layer_control_reorder_defaults_to_false(self, multi):
        """The default must not promise reordering."""
        import inspect

        default = inspect.signature(type(multi).layer_control).parameters["reorder"]
        assert default.default is False, (
            f"reorder must default to False, got {default.default!r}"
        )
        assert isinstance(
            multi.layer_control().layer_control_panel, pn.viewable.Viewable
        ), "the default call must keep working unchanged"

    def test_attribute_table_linked_returns_a_selectable_registered_table(
        self, point_fc
    ):
        """`linked=True` returns a row-selectable table and registers the two-way link (IN-5 #431).

        Args:
            point_fc: The point FeatureCollection fixture.
        """
        linked_map = InteractiveMap().points(point_fc)
        table = linked_map.attribute_table(point_fc, linked=True)
        assert isinstance(table, pn.widgets.Tabulator), f"got {type(table)}"
        assert table.selectable, "a linked table must be row-selectable"
        assert len(linked_map._table_links) == 1, (
            "the link must be kept alive on the map"
        )

    def test_linked_table_accepts_an_explicit_source(self, point_fc):
        """`source=` links the table to a named layer rather than the last one added (IN-5 #431).

        Args:
            point_fc: The point FeatureCollection fixture.
        """
        linked_map = InteractiveMap().points(point_fc)
        target = linked_map.layers[-1]
        table = linked_map.attribute_table(point_fc, linked=True, source=target)
        assert linked_map._table_links[-1][1].source is target, (
            "an explicit source must be the stream's source"
        )
        assert isinstance(table, pn.widgets.Tabulator), f"got {type(table)}"

    def test_linked_table_is_not_sortable_to_keep_indices_aligned(self, point_fc):
        """The linked table disables client-side sort so row positions stay aligned to the element (L3 #431).

        Args:
            point_fc: The point FeatureCollection fixture.
        """
        linked_map = InteractiveMap().points(point_fc)
        table = linked_map.attribute_table(point_fc, linked=True)
        assert table.sortable is False, (
            f"a linked table must not be sortable (would remap indices), got {table.sortable!r}"
        )

    def test_linked_table_selection_drives_the_map(self, point_fc):
        """Selecting rows pushes the indices onto the shared Selection1D stream (IN-5 #431).

        Args:
            point_fc: The point FeatureCollection fixture.
        """
        linked_map = InteractiveMap().points(point_fc)
        table = linked_map.attribute_table(point_fc, linked=True)
        stream = linked_map._table_links[-1][1]
        table.selection = [0, 2]
        assert stream.index == [0, 2], (
            f"table selection must drive the stream, got {stream.index}"
        )

    def test_linked_table_round_trips_an_index_beyond_the_first_page(self):
        """Under remote pagination the link maps absolute row indices, not per-page ones (review R2-L3).

        The fixture tables have fewer rows than ``page_size=20`` so never paginate; this builds 25 rows and
        round-trips a selection on page 2 in both directions.
        """
        import geopandas as gpd
        from shapely.geometry import Point

        big = gpd.GeoDataFrame(
            {"fid": list(range(25))},
            geometry=[Point(float(i), float(i)) for i in range(25)],
            crs="EPSG:4326",
        )
        linked_map = InteractiveMap().points(big)
        table = linked_map.attribute_table(big, linked=True)
        stream = linked_map._table_links[-1][1]
        table.selection = [22]
        assert stream.index == [22], (
            f"a page-2 row must map to absolute index 22, got {stream.index}"
        )
        stream.event(index=[23])
        assert table.selection == [23], (
            f"the stream must drive the table to absolute 23, got {table.selection}"
        )

    def test_linked_map_selection_drives_the_table(self, point_fc):
        """A map-side selection mirrors back onto the table's rows, without oscillating (IN-5 #431).

        Args:
            point_fc: The point FeatureCollection fixture.
        """
        linked_map = InteractiveMap().points(point_fc)
        table = linked_map.attribute_table(point_fc, linked=True)
        stream = linked_map._table_links[-1][1]
        stream.event(index=[1])
        assert table.selection == [1], (
            f"the stream must drive the table, got {table.selection}"
        )

    def test_linked_table_without_a_layer_raises(self, point_fc):
        """`linked=True` with nothing on the map to link to is refused (IN-5 #431).

        Args:
            point_fc: The point FeatureCollection fixture.
        """
        bare = InteractiveMap()
        with pytest.raises(ValueError, match="attribute_table"):
            bare.attribute_table(point_fc, linked=True)

    def test_attribute_table_linked_defaults_to_false(self, point_fc):
        """The default must not promise linking, and must still return the read-only table."""
        import inspect

        default = inspect.signature(InteractiveMap.attribute_table).parameters["linked"]
        assert default.default is False, (
            f"linked must default to False, got {default.default!r}"
        )
        table = InteractiveMap().attribute_table(point_fc)
        assert isinstance(table, pn.widgets.Tabulator), (
            f"the unlinked table must stay a Tabulator, got {type(table)}"
        )
        assert table.disabled, "the unlinked table must stay read-only"


class TestOverridesMergeOverRecordedStyle:
    """#241 — widget overrides are merged over the recorded style, not applied blind."""

    def test_recorded_style_is_read_back_for_the_colour_mapped_layers(
        self, dataset, point_fc
    ):
        """The override base comes from each layer's own style record, raster layers only.

        Test scenario:
            The base used to be one dict merged across every colour-mapped layer; it is each layer's own
            record now, which is what stops two rasters sharing the last one's colours (#300).
        """
        m = InteractiveMap().field(dataset, cmap="viridis", limits=(0.0, 10.0))
        m.points(point_fc, column="fid", cmap="magma")
        raster = m._restyled_layers({"alpha": 0.5})[0]
        style = hv.Store.lookup_options("bokeh", raster, "style").kwargs
        plot = hv.Store.lookup_options("bokeh", raster, "plot").kwargs
        assert style["cmap"] == "viridis", (
            f"the raster layer's own recorded cmap must be the base: {style}"
        )
        assert tuple(plot["clim"]) == (0.0, 10.0), (
            f"the recorded clim must survive beside the override: {plot}"
        )

    def test_override_wins_over_the_recorded_style(self, dataset):
        """The widget value replaces the recorded entry; the untouched entries survive it."""
        m = InteractiveMap().field(dataset, cmap="viridis", limits=(0.0, 10.0))
        out = m._render_with_overrides({"cmap": "magma"})
        style = hv.Store.lookup_options("bokeh", out, "style").kwargs
        plot = hv.Store.lookup_options("bokeh", out, "plot").kwargs
        assert style.get("cmap") == "magma", "the override must win"
        assert tuple(plot.get("clim", ())) == (0.0, 10.0), (
            f"the recorded clim must survive the override: {plot.get('clim')}"
        )


class TestCrossTierAndArbitraryPanes:
    """``matplotlib_pane``/``plotly_pane``/``pane`` — embed static/Plotly/arbitrary panes (#683 IBT-18)."""

    def test_matplotlib_pane_from_static_map(self, m):
        import digitalearth

        static_map = digitalearth.Map()
        try:
            assert isinstance(m.matplotlib_pane(static_map), pn.pane.Matplotlib)
        finally:
            static_map.close()

    def test_matplotlib_pane_from_bare_figure(self, m):
        import matplotlib.pyplot as plt

        figure = plt.figure()
        try:
            assert isinstance(m.matplotlib_pane(figure), pn.pane.Matplotlib)
        finally:
            plt.close(figure)

    def test_plotly_pane_from_figure_spec(self, m):
        assert isinstance(m.plotly_pane({"data": [], "layout": {}}), pn.pane.Plotly)

    def test_pane_wraps_arbitrary_object(self, m):
        assert isinstance(m.pane(pn.pane.Markdown("hi")), pn.pane.Markdown)


class TestPerspectivePivot:
    """``perspective`` — a Perspective pivot pane over the attribute table (#683 IBT-17)."""

    def test_perspective_is_a_pane_over_the_attributes(self, m, point_fc):
        pane = m.perspective(point_fc)
        assert isinstance(pane, pn.pane.Perspective)

    def test_perspective_drops_geometry(self, m, point_fc):
        pane = m.perspective(point_fc)
        assert "geometry" not in list(pane.object.columns)


class TestIndicatorPanes:
    """``indicator`` — KPI / indicator panes (pn.indicators.*) (#683 IBT-15)."""

    def test_number_indicator(self, m):
        assert isinstance(
            m.indicator(42, kind="number", label="KPI"), pn.indicators.Number
        )

    def test_gauge_indicator(self, m):
        assert isinstance(m.indicator(50, kind="gauge"), pn.indicators.Gauge)

    def test_string_indicator(self, m):
        assert isinstance(m.indicator("OK", kind="string"), pn.indicators.String)

    def test_trend_indicator(self, m):
        trend = m.indicator({"x": [1, 2, 3], "y": [1, 3, 2]}, kind="trend")
        assert isinstance(trend, pn.indicators.Trend)

    @pytest.mark.parametrize(
        "kind, cls, value",
        [
            ("dial", "Dial", 50),
            ("linear_gauge", "LinearGauge", 50),
            ("progress", "Progress", 50),
            ("boolean_status", "BooleanStatus", True),
        ],
    )
    def test_extra_indicator_kinds(self, kind, cls, value, m):
        """dial/linear_gauge/progress/boolean_status map to their panel indicators (#689)."""
        assert isinstance(m.indicator(value, kind=kind), getattr(pn.indicators, cls))

    def test_indicator_rejects_unknown_kind(self, m):
        with pytest.raises(ValueError, match="kind"):
            m.indicator(1, kind="bogus")


class TestExplorer:
    """``explorer`` — an hvPlot EDA GUI over a layer's attribute frame (#683 IBT-3)."""

    def test_explorer_over_featurecollection(self, m, point_fc):
        import hvplot.ui

        assert isinstance(m.explorer(point_fc), hvplot.ui.hvDataFrameExplorer)

    def test_explorer_drops_geometry(self, m, point_fc):
        explorer = m.explorer(point_fc)
        assert "geometry" not in list(explorer._data.columns)


class TestReactiveFrame:
    """``reactive_frame`` — an hvPlot ``.interactive()`` pipeline over a layer's attribute frame."""

    def test_a_widget_filters_the_embedded_chart(self, m):
        """Moving a widget used in the pipeline changes the rows drawn in the pane ``pane()`` built."""
        import pandas as pd

        frame = pd.DataFrame({"x": [1, 2, 3], "y": [4, 5, 6], "pop": [10, 500, 900]})
        cutoff = pn.widgets.IntSlider(start=0, end=1000, value=0)
        reactive = m.reactive_frame(frame)
        chart = reactive[reactive["pop"] > cutoff].hvplot.scatter("x", "y")
        pane = m.pane(chart.layout())

        def drawn():
            element = pane.select(pn.pane.HoloViews)[0].object
            return len(element[()] if isinstance(element, hv.DynamicMap) else element)

        assert drawn() == 3
        cutoff.value = 400
        assert drawn() == 2

    def test_drops_the_active_geometry(self, m, point_fc):
        """A FeatureCollection arrives as its attribute columns only, and the caller's data keeps its geometry."""
        columns = list(m.reactive_frame(point_fc).eval().columns)
        assert columns == [c for c in point_fc.columns if c != "geometry"]
        assert "geometry" in point_fc.columns

    def test_keeps_a_plain_column_named_geometry(self, m):
        """Only an *active* geometry column is dropped, not data that happens to share the name."""
        import pandas as pd

        frame = pd.DataFrame({"geometry": ["a"], "v": [1]})
        assert list(m.reactive_frame(frame).eval().columns) == ["geometry", "v"]

    def test_forwards_layout_options(self, m):
        """``loc=`` reaches ``DataFrame.interactive``: ``"right"`` lays the widgets out after the chart."""
        import pandas as pd

        cutoff = pn.widgets.IntSlider(start=0, end=1)
        reactive = m.reactive_frame(pd.DataFrame({"v": [0, 1]}), loc="right")
        _, widgets = reactive[reactive["v"] >= cutoff].layout()
        assert list(widgets) == [cutoff]


class TestNotificationsAndLoading:
    """``loading_indicator`` / ``notify`` — in-app loading state & notifications (#683 IBT-26)."""

    def test_loading_indicator(self, m):
        assert isinstance(m.loading_indicator(), pn.indicators.LoadingSpinner)

    def test_notify_posts_a_notification(self, m):
        note = m.notify("done", kind="success", duration=0)
        assert note is not None
        assert type(note).__name__ == "Notification"

    def test_notify_rejects_unknown_kind(self, m):
        with pytest.raises(ValueError, match="kind"):
            m.notify("x", kind="bogus")

    def test_alert_returns_a_persistent_alert_pane(self, m):
        """alert() returns a standing pn.pane.Alert (not a transient toast) (#689)."""
        assert isinstance(m.alert("heads up", alert_type="warning"), pn.pane.Alert)

    def test_alert_rejects_unknown_type(self, m):
        with pytest.raises(ValueError, match="alert_type"):
            m.alert("x", alert_type="bogus")


class TestReconcileMemoisation:
    """The widget→restyle seam memoises its composition over ``pn.state.cache`` (#711)."""

    @pytest.fixture(autouse=True)
    def _clear_cache(self):
        """Clear the render memo around each test so process-global cache state does not bleed across them."""
        import panel as pn

        pn.state.cache.pop("digitalearth.reconcile", None)
        yield
        pn.state.cache.pop("digitalearth.reconcile", None)

    def test_identical_overrides_hit_the_cache(self, m):
        """An identical (layers, overrides, basemap, theme) tick returns the memoised object."""
        first = m._render_with_overrides({"cmap": "magma", "alpha": 0.3})
        second = m._render_with_overrides({"cmap": "magma", "alpha": 0.3})
        assert first is second

    def test_a_layer_change_re_keys_the_cache(self, m, point_fc):
        """Adding a layer bumps the figure generation, so the same override re-keys instead of serving stale."""
        before = m._render_with_overrides({"alpha": 0.3})
        m.points(point_fc)
        after = m._render_with_overrides({"alpha": 0.3})
        assert after is not before

    def test_the_memo_is_bounded(self, m):
        """A continuous slider does not grow the memo past its LRU bound."""
        import panel as pn

        from digitalearth.interactive.app.dashboard import _RENDER_CACHE_MAX

        for value in range(_RENDER_CACHE_MAX + 20):
            m._render_with_overrides({"alpha": value / 1000.0})
        store = pn.state.cache.get("digitalearth.reconcile", {})
        assert len(store) <= _RENDER_CACHE_MAX


class TestDashboardTemplateSlots:
    """The template gains header/modal/theme slots and the FastGrid template (#712)."""

    def test_fastgrid_template_resolves(self, m):
        """``template='fastgrid'`` instantiates Panel's grid template."""
        app = m.dashboard(template="fastgrid")
        assert type(app).__name__ == "FastGridTemplate"

    def test_header_and_modal_slots_are_filled(self, m):
        """``header=``/``modal=`` objects reach the template's slots."""
        import panel as pn

        app = m.dashboard(
            template="fast",
            header=[pn.pane.Markdown("hdr")],
            modal=[pn.pane.Markdown("mdl")],
        )
        assert len(app.header) == 1
        assert len(app.modal) == 1

    def test_default_template_leaves_slots_empty(self, m):
        """A plain template call fills neither slot (the default call is unchanged)."""
        app = m.dashboard(template="fast")
        assert len(app.header) == 0
        assert len(app.modal) == 0

    def test_template_theme_is_threaded_through(self, m):
        """``theme=`` reaches the template without changing the template class."""
        themed = m.dashboard(template="fast", theme="dark")
        plain = m.dashboard(template="fast")
        assert type(themed) is type(plain)


class TestDownloadButton:
    """A FileDownload button exports the view or a vector layer (#712)."""

    def test_view_defaults_to_html(self, m):
        """``what='view'`` defaults to an HTML download."""
        assert m.download_button().filename == "map.html"

    def test_view_png(self, m):
        """``fmt='png'`` names a PNG download."""
        assert m.download_button(fmt="png").filename == "map.png"

    def test_data_requires_a_vector_layer(self, m):
        """``what='data'`` with no layer refuses with an actionable message."""
        with pytest.raises(ValueError, match="needs a vector layer"):
            m.download_button(what="data")

    def test_data_geojson_names_the_file(self, m, point_fc):
        """``what='data'`` with a FeatureCollection defaults to a GeoJSON download."""
        assert m.download_button(what="data", layer=point_fc).filename == "data.geojson"

    def test_rejects_unknown_what(self, m):
        """An unknown ``what`` is refused."""
        with pytest.raises(ValueError, match="'view' or 'data'"):
            m.download_button(what="bogus")

    def test_rejects_unknown_view_fmt(self, m):
        """An unknown view ``fmt`` is refused."""
        with pytest.raises(ValueError, match="html"):
            m.download_button(fmt="pdf")

    def test_data_rejects_unsupported_fmt(self, m, point_fc):
        """``what='data'`` with a non-geojson/csv fmt is refused with an actionable message."""
        with pytest.raises(ValueError, match="geojson.*csv"):
            m.download_button(what="data", fmt="xml", layer=point_fc)

    def test_data_rejects_a_non_vector_layer(self, m):
        """``what='data'`` with a layer that is neither a FeatureCollection nor a GeoDataFrame is refused."""
        not_a_layer = object()
        with pytest.raises(ValueError, match="FeatureCollection or GeoDataFrame"):
            m.download_button(what="data", layer=not_a_layer)

    def test_data_callback_serialises_geojson(self, m, point_fc):
        """The data callback returns non-empty GeoJSON bytes."""
        payload = m._download_data_callback(point_fc, "geojson")().getvalue()
        assert payload

    def test_data_callback_csv_drops_geometry(self, m, point_fc):
        """The CSV callback omits the geometry column from the header row."""
        header = (
            m._download_data_callback(point_fc, "csv")()
            .getvalue()
            .decode()
            .splitlines()[0]
        )
        assert "geometry" not in header

    def test_view_callback_writes_a_file(self, m):
        """The view callback renders the live map to a readable file."""
        handle = m._download_view_callback("map.html")()
        payload = handle.read()
        handle.close()
        assert payload


class TestUpload:
    """An upload widget reads dropped files into layers through pyramids (#712)."""

    def test_returns_a_file_input(self, m):
        """The default widget is a Panel FileInput."""
        assert type(m.upload()).__name__ == "FileInput"

    def test_dropper_returns_a_file_dropper(self, m):
        """``dropper=True`` returns a FileDropper."""
        assert type(m.upload(dropper=True)).__name__ == "FileDropper"

    def test_rejects_unknown_kind(self, m):
        """An unknown ``kind`` is refused."""
        with pytest.raises(ValueError, match="'auto', 'raster' or 'vector'"):
            m.upload(kind="bogus")

    def test_ingest_routes_a_raster_through_pyramids(self, m):
        """A dropped ``.tif`` is decoded by pyramids and added as a raster layer."""
        before = len(m.layer_ids)
        with open("examples/data/acc4000.tif", "rb") as handle:
            m._add_uploaded_layer("up.tif", handle.read(), "auto")
        assert len(m.layer_ids) == before + 1

    def test_ingest_routes_a_vector_through_pyramids(self, m):
        """A dropped ``.geojson`` is decoded by pyramids and added as a vector layer."""
        before = len(m.layer_ids)
        with open("tests/data/points.geojson", "rb") as handle:
            m._add_uploaded_layer("up.geojson", handle.read(), "auto")
        assert len(m.layer_ids) == before + 1

    def test_widget_value_dispatches_each_payload(self, m, monkeypatch):
        """Setting a FileDropper's value runs the _ingest watcher, routing each {name: bytes} entry to
        _add_uploaded_layer (the dict-payload branch)."""
        routed = []
        monkeypatch.setattr(
            m, "_add_uploaded_layer", lambda name, data, kind: routed.append(name)
        )
        widget = m.upload(dropper=True)
        widget.value = {"a.geojson": b"x", "b.tif": b"y"}
        assert routed == ["a.geojson", "b.tif"]

    def test_widget_single_value_uses_the_filename(self, m, monkeypatch):
        """A FileInput delivers one payload beside ``widget.filename``; _ingest routes that single value (the
        non-dict branch)."""
        routed = []
        monkeypatch.setattr(
            m,
            "_add_uploaded_layer",
            lambda name, data, kind: routed.append((name, data)),
        )
        widget = m.upload()  # FileInput: a single value, filename beside it
        widget.filename = "one.geojson"
        widget.value = b"payload-bytes"
        assert routed == [("one.geojson", b"payload-bytes")]

    def test_widget_ignores_an_empty_value(self, m, monkeypatch):
        """An upload event whose payload is empty is a no-op (the early return in _ingest)."""
        routed = []
        monkeypatch.setattr(m, "_add_uploaded_layer", lambda *a: routed.append(a))
        widget = m.upload(dropper=True)
        widget.value = {
            "first.geojson": b"x"
        }  # a real change, so the watcher fires and routes one
        routed.clear()
        widget.value = {}  # a second change to an empty payload: _ingest returns early, routing nothing
        assert routed == []

    def test_explicit_kind_overrides_suffix_routing(self, m):
        """An explicit ``kind='vector'`` routes by kind, not by the filename suffix (the kind != 'auto'
        branch)."""
        before = len(m.layer_ids)
        with open("tests/data/points.geojson", "rb") as handle:
            m._add_uploaded_layer("payload.bin", handle.read(), "vector")
        assert len(m.layer_ids) == before + 1


class TestSessionTeardown:
    """A served session's periodic callbacks are stopped when its document is destroyed (#712)."""

    def test_serve_arms_on_session_destroyed(self, m, monkeypatch):
        """onload starts the periodic handle; on_session_destroyed stops and forgets it."""
        import panel as pn

        class _Handle:
            def __init__(self) -> None:
                self.stopped = False

            def stop(self) -> None:
                self.stopped = True

        captured: dict = {}
        monkeypatch.setattr(
            pn.state, "add_periodic_callback", lambda cb, period: _Handle()
        )
        monkeypatch.setattr(
            pn.state, "onload", lambda fn: captured.__setitem__("onload", fn)
        )
        monkeypatch.setattr(
            pn.state,
            "on_session_destroyed",
            lambda fn: captured.__setitem__("destroy", fn),
        )
        m.serve(periodic=lambda: None, start=False)
        captured["onload"]()  # a viewer connects
        assert len(m._session_callbacks) == 1
        handle = m._session_callbacks[0]
        captured["destroy"](None)  # the viewer disconnects
        assert handle.stopped
        assert m._session_callbacks == []


class TestDataLink:
    """``data_link`` declaratively links two equal-length HoloViews elements (#713)."""

    @staticmethod
    def _table_and_points():
        """Return an ``hv.Table`` and an equal-length ``hv.Points`` over the same rows."""
        import holoviews as hv

        table = hv.Table({"x": [1.0, 2.0], "y": [3.0, 4.0]}, ["x"], ["y"])
        points = hv.Points([(1.0, 3.0), (2.0, 4.0)])
        return table, points

    def test_returns_a_datalink_over_the_source(self, m):
        """The returned ``DataLink`` carries the source element."""
        table, points = self._table_and_points()
        link = m.data_link(table, points)
        assert link.source is table

    def test_length_mismatch_refuses(self, m):
        """Unequal-length elements are refused before HoloViews would fail at render."""
        import holoviews as hv

        table, _ = self._table_and_points()
        short = hv.Points([(1.0, 3.0)])
        with pytest.raises(ValueError, match="equal-length"):
            m.data_link(table, short)

    def test_the_link_is_not_retained_on_the_map(self, m):
        """``data_link`` leaves ``_table_links`` untouched (HoloViews' registry owns the link)."""
        table, points = self._table_and_points()
        before = len(m._table_links)
        m.data_link(table, points)
        assert len(m._table_links) == before
