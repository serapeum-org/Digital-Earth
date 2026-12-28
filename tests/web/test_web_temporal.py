"""DW.5 — web-tier time-slider (``timeslider``).

The bare state helper (``_temporal_times``) is tested without the engine; the slider build (which constructs
maplibre + ipywidgets) ``importorskip``s maplibre. Both halves of recipe W6 are covered: the vector layer
filtered per time step, and the ``DatasetCollection`` stack whose members are swapped by visibility.
"""

import pytest

from digitalearth.web import WebMap


@pytest.fixture
def timed_polygons():
    """Six triangles tagged with one of three time steps and a ``pop`` value."""
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import Polygon

    geoms = [Polygon([(i, 0), (i + 1, 0), (i + 0.5, 1)]) for i in range(6)]
    times = [2000, 2000, 2010, 2010, 2020, 2020]
    pop = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    return gpd.GeoDataFrame({"time": times, "pop": pop}, geometry=geoms, crs=4326)


@pytest.fixture
def timed_points():
    """Six points tagged with one of three time steps and a ``pop`` value."""
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import Point

    geoms = [Point(i, i) for i in range(6)]
    return gpd.GeoDataFrame(
        {
            "time": [2000, 2000, 2010, 2010, 2020, 2020],
            "pop": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        },
        geometry=geoms,
        crs=4326,
    )


@pytest.fixture
def raster_stack(tmp_path):
    """A 3-member ``DatasetCollection``; member ``k`` spans ``[10k, 10k + 2.4]`` so the stack spans 0-22.4."""
    pytest.importorskip("pyramids")
    import numpy as np
    from pyramids.base.georeference import GeoReference
    from pyramids.dataset import Dataset
    from pyramids.dataset.collection import DatasetCollection

    geo_ref = GeoReference(top_left_corner=(4.0, 53.0), cell_size=0.02, epsg=4326)
    paths = []
    for step in range(3):
        _, xx = np.mgrid[0:20, 0:25]
        values = (10.0 * step + xx / 10.0).astype("float32")
        path = tmp_path / f"step{step}.tif"
        Dataset.from_array(values, geo_ref=geo_ref, no_data_value=-9999.0).io.to_file(
            str(path)
        )
        paths.append(str(path))
    return DatasetCollection.from_files(paths)


@pytest.fixture
def fake_widget():
    """A recording stand-in for the MapLibre ``MapWidget``, usable without the ``web`` extra.

    It subclasses a real ``ipywidgets`` widget because ``_wrap_temporal`` puts it in a ``VBox``, whose
    ``children`` trait rejects anything that is not a ``Widget``.

    Returns:
        A widget whose ``filters`` and ``visibility`` lists record what the slider applied.
    """
    ipywidgets = pytest.importorskip("ipywidgets")

    class _RecordingWidget(ipywidgets.Output):
        """An ``Output`` widget that records slider calls instead of talking to MapLibre."""

        def __init__(self):
            """Start with nothing recorded."""
            super().__init__()
            self.filters = []
            self.visibility = []

        def set_filter(self, layer_id, filter_):
            """Record a filter application (vector mode)."""
            self.filters.append((layer_id, filter_))

        def set_visibility(self, layer_id, visible=True):
            """Record a visibility change (raster mode)."""
            self.visibility.append((layer_id, visible))

    return _RecordingWidget()


def _slider_of(composite):
    """Return the ``SelectionSlider`` inside a temporal composite.

    Since WBT-5 the composite is ``VBox([HBox([play, slider]), map])`` — a Play button sits beside the slider
    in a bar above the map — so the slider is the second child of the first (the bar), not the first child of
    the composite.

    Args:
        composite: The ``VBox`` ``_wrap_temporal`` / ``render`` returns.

    Returns:
        The ``ipywidgets.SelectionSlider`` driving the steps.
    """
    bar, _map = composite.children
    _play, slider = bar.children
    return slider


def test_temporal_times_empty_without_slider():
    assert WebMap()._temporal_times() == []


class TestTimeSliderNeedsEngine:
    """``timeslider`` builds one layer per step and renders a slider composite (engine required)."""

    @pytest.fixture(autouse=True)
    def _need_engine(self):
        pytest.importorskip("maplibre")

    def test_records_distinct_time_steps(self, timed_polygons):
        m = WebMap().timeslider(timed_polygons, kdim="time", column="pop")
        steps = [m.get_layer(step).symbology.props for step in m.layer_ids]
        assert {step["palette"] for step in steps} == {"viridis"}
        assert m._temporal_times() == [2000, 2010, 2020]
        assert len(m._temporal["layer_ids"]) == 3, "one layer per distinct time step"

    def test_missing_kdim_raises(self, timed_polygons):
        webMap = WebMap()
        with pytest.raises(KeyError, match="when"):
            webMap.timeslider(timed_polygons, kdim="when")

    def test_render_returns_slider_plus_map(self, timed_polygons):
        import ipywidgets

        composite = (
            WebMap().timeslider(timed_polygons, kdim="time", column="pop").render()
        )
        assert isinstance(composite, ipywidgets.VBox)
        slider = _slider_of(composite)
        assert isinstance(slider, ipywidgets.SelectionSlider)
        assert len(slider.options) == 3, "one slider stop per distinct time step"

    def test_large_polygon_series_stays_addressable(self, timed_polygons):
        """A large temporal polygon set keeps per-step MapLibre layer ids; it never auto-routes to deck.gl.

        Test scenario:
            The step layers are the switcher's rows and the saved page's frames, so they must stay
            addressable MapLibre layers — a deck.gl overlay has no registry id to toggle (M3).
        """
        m = WebMap()
        m.big_data_threshold = 2  # 6 polygons > 2; must NOT auto-route to deck (no per-step layer id to toggle)
        m.timeslider(timed_polygons, kdim="time")
        assert m._deck_layers is None, "temporal layers must not auto-route to deck.gl"
        assert len(m._temporal["layer_ids"]) == 3, (
            "the slider needs one addressable layer per step"
        )

    def test_render_without_slider_is_bare_map(self, timed_polygons):
        from maplibre.ipywidget import MapWidget

        m = WebMap().choropleth(timed_polygons, column="pop")
        assert isinstance(m.render(), MapWidget), (
            "no timeslider → bare map, not a composite"
        )

    def test_save_writes_a_file(self, tmp_path, timed_polygons):
        out = tmp_path / "temporal.html"
        WebMap().timeslider(timed_polygons, kdim="time", column="pop").save(str(out))
        assert out.stat().st_size > 1_000

    def test_saved_vector_series_shows_exactly_one_step(self, tmp_path, timed_polygons):
        """WB-4: a saved vector series shows one step, the rest serialised hidden — not every feature at once.

        Test scenario:
            ``save`` serialises the map without the live slider. The old vector path drew one layer holding
            every feature, so a saved page showed the whole series piled up; the per-step layers fix that —
            only the first step is visible, the other two are written ``visibility: none``.
        """
        out = tmp_path / "vector-series.html"
        WebMap().timeslider(timed_polygons, kdim="time", column="pop").save(str(out))
        html = out.read_text(encoding="utf-8", errors="replace")
        assert out.stat().st_size > 1_000, "the saved vector series looks empty"
        assert html.count('"visibility": "none"') == 2, (
            "the two non-active steps must be serialised hidden, so one step shows"
        )

    def test_saved_vector_series_carries_a_step_picker(self, timed_polygons):
        """WB-4: a multi-step vector series offers a layer-switcher step picker for the saved page.

        Test scenario:
            The saved page has no slider, so the step picker is what makes each step reachable. It lists
            every per-step layer, exactly as the raster stack's picker does.
        """
        m = WebMap().timeslider(timed_polygons, kdim="time", column="pop")
        switcher = m._temporal_switcher()
        assert switcher is not None, (
            "a multi-step vector series must offer a saved-page step picker"
        )
        assert switcher["layer_ids"] == m._temporal["layer_ids"], (
            "the picker must list every step layer"
        )

    @pytest.mark.parametrize("scheme", [None, "quantiles", "categorical"])
    def test_vector_colour_scale_is_frozen_across_steps(self, timed_points, scheme):
        """WB-4: every step shares one classification, so the colour scale is stable across steps.

        Args:
            scheme: The classification arm under test — continuous ramp, graduated, or categorical.

        Test scenario:
            A MapLibre colour expression is a value-to-colour function; computed once over the whole series
            and reused, every step's paint is byte-for-byte the same, so a step holding only part of the
            range still colours by the series' classes. All three colour arms must hold, not just graduated.
        """
        m = WebMap().timeslider(
            timed_points, kdim="time", column="pop", scheme=scheme, k=3
        )
        colours = [
            m._layer_tree.get(i).symbology.props["paint"]["circle-color"]
            for i in m._temporal["layer_ids"]
        ]
        assert all(c == colours[0] for c in colours), (
            f"every step ({scheme!r}) must paint by the one frozen expression, got {colours}"
        )

    def test_a_null_kdim_row_does_not_shift_the_colour_scale(self):
        """L2: a feature with no time value is excluded from the classification, not just from drawing.

        Test scenario:
            A huge ``pop`` outlier carried on a null-``kdim`` row lands in no step layer, so it must not be
            drawn — and it must not move the quantile breaks of the features that *are* drawn either. With
            the outlier classified, k=2 breaks over ``[1, 2, 3, 1000]`` would top out at 1000; over the
            drawn ``[1, 2, 3]`` they top out at 3.
        """
        gpd = pytest.importorskip("geopandas")
        from shapely.geometry import Point

        gdf = gpd.GeoDataFrame(
            {"time": [2000, 2010, 2020, None], "pop": [1.0, 2.0, 3.0, 1000.0]},
            geometry=[Point(i, i) for i in range(4)],
            crs=4326,
        )
        m = WebMap().timeslider(gdf, kdim="time", column="pop", scheme="quantiles", k=2)
        assert m._temporal_times() == [2000, 2010, 2020], "the null-time row is no step"
        assert max(m.last_breaks) == 3.0, (
            f"the never-drawn outlier must not enter the breaks, got {m.last_breaks}"
        )

    def test_a_null_kdim_row_does_not_decide_the_geometry_path(self):
        """L1: the geometry routing follows the drawn rows, not a never-drawn null-``kdim`` row's type.

        Test scenario:
            Two polygon steps plus a stray null-``kdim`` Point. The point is never drawn, so it must not
            flip the whole series onto the circle builder: the step layers must be polygon fills.
        """
        gpd = pytest.importorskip("geopandas")
        from shapely.geometry import Point, Polygon

        gdf = gpd.GeoDataFrame(
            {"time": [2000, 2010, None]},
            geometry=[
                Polygon([(0, 0), (1, 0), (0.5, 1)]),
                Polygon([(2, 0), (3, 0), (2.5, 1)]),
                Point(9, 9),
            ],
            crs=4326,
        )
        m = WebMap().timeslider(gdf, kdim="time")
        kinds = {m._layer_tree.get(i).kind for i in m._temporal["layer_ids"]}
        assert kinds == {"polygons"}, (
            f"routing must follow the drawn polygons, not the null-time point, got {kinds}"
        )

    def test_a_non_finite_opacity_is_refused(self, timed_points):
        """L2: a non-finite ``opacity`` is refused at the call, as the delegated builders did.

        Args:
            timed_points: A point series to attempt the build on.

        Test scenario:
            A figure cannot hold a NaN/inf opacity. The inline paint must restore the ``as_finite`` guard
            the point/polygon/choropleth builders carried, so the refusal lands at the call, not at save.
        """
        m = WebMap()
        not_finite = float("nan")
        with pytest.raises(ValueError, match="opacity"):
            m.timeslider(timed_points, kdim="time", opacity=not_finite)

    def test_a_large_vector_series_warns_about_page_size(
        self, timed_points, monkeypatch, warning_log
    ):
        """L4: an inlined vector series past the feature threshold warns, as the raster stack does.

        Args:
            timed_points: Six features across three steps.
            monkeypatch: Lowers the threshold so six features trip it.
            warning_log: The tier's loguru warnings.

        Test scenario:
            The per-step layers inline as GeoJSON into the saved page; a large series bloats it, so the
            vector path warns to serve tiles instead — the counterpart of the raster stack's pixel guard.
        """
        from digitalearth.web.temporal import temporal as web_temporal

        monkeypatch.setattr(web_temporal, "_LARGE_SERIES_FEATURES", 2)
        WebMap().timeslider(timed_points, kdim="time", column="pop")
        assert any("vector series" in line for line in warning_log), warning_log


class TestTimeSliderRejectsUnsupportedInput:
    """Input that is neither a vector layer nor a raster stack is turned away with an actionable error.

    A pyramids raster exposes ``columns`` as an ``int`` (the grid width in cells), so before the guard the
    attribute-membership test raised ``TypeError: argument of type 'int' is not iterable`` — a message with
    no hint of what ``timeslider`` accepts. A ``DatasetCollection`` is *not* covered here: it is a supported
    input (see ``TestTimeSliderRasterStack``). A single ``Dataset`` has no time dimension, so it stays a
    rejection, and the message routes it to ``field``.
    """

    @pytest.fixture(autouse=True)
    def _need_engine(self):
        pytest.importorskip("maplibre")

    def test_single_dataset_is_rejected(self, dataset):
        webMap = WebMap()
        with pytest.raises(TypeError, match=r"timeslider\(\) does not take a raster"):
            webMap.timeslider(dataset)

    def test_message_names_the_input_and_the_single_raster_builder(self, dataset):
        """The error has to say what arrived and where a lone raster belongs instead."""
        webMap = WebMap()
        with pytest.raises(TypeError) as excinfo:
            webMap.timeslider(dataset)
        message = str(excinfo.value)
        assert type(dataset).__name__ in message, "the rejected type is not named"
        assert "field" in message, "the single-raster builder is not named"
        assert "DatasetCollection" in message, "the supported stack form is not named"

    def test_guard_runs_before_the_reprojection(self, dataset, monkeypatch):
        """A raster in another CRS must not be warped on its way to being rejected."""
        assert dataset.epsg != 4326, (
            "fixture must not already be in the display CRS for this to bite"
        )
        warps = []
        monkeypatch.setattr(
            type(dataset.spatial), "to_crs", lambda self, *a, **k: warps.append(a)
        )
        webMap = WebMap()
        with pytest.raises(TypeError):
            webMap.timeslider(dataset)
        assert warps == [], "the raster was reprojected before being rejected"

    def test_bare_array_is_rejected_too(self):
        """Non-pyramids, non-vector input used to fall through to a misleading ``KeyError``."""
        np = pytest.importorskip("numpy")
        zeros = np.zeros((4, 5))
        webMap = WebMap()
        with pytest.raises(TypeError, match="ndarray"):
            webMap.timeslider(zeros)

    def test_vector_input_still_passes_the_guard(self, timed_polygons):
        """The guard must not disturb the supported path."""
        m = WebMap().timeslider(timed_polygons, kdim="time", column="pop")
        assert m._temporal_times() == [2000, 2010, 2020]


class TestRequireVector:
    """Tests for ``TemporalMixin._require_vector`` — the input guard, exercised directly."""

    @pytest.mark.parametrize(
        "value, expected_name",
        [
            (object(), "object"),
            ("a string", "str"),
            (42, "int"),
            ({"time": [1]}, "dict"),
            (None, "NoneType"),
        ],
    )
    def test_rejects_anything_without_a_geometry(self, value, expected_name):
        """Every non-vector input is rejected, and the message names its concrete type.

        Args:
            value: The non-vector input handed to the guard.
            expected_name: The type name the error message must quote.

        Test scenario:
            The guard keys off ``geometry`` alone, so any object lacking it raises ``TypeError`` naming
            what arrived.
        """
        with pytest.raises(TypeError) as excinfo:
            WebMap._require_vector(value, "timeslider")
        assert expected_name in str(excinfo.value), (
            f"error should name the rejected type {expected_name!r}, got: {excinfo.value}"
        )

    def test_accepts_anything_exposing_a_geometry(self):
        """A duck-typed vector layer passes without raising.

        Test scenario:
            The guard is structural, not nominal — an object with a ``geometry`` attribute is accepted
            without importing geopandas or pyramids.
        """
        stub = type("VectorStub", (), {"geometry": ()})()
        WebMap._require_vector(stub, "timeslider")

    def test_quotes_the_calling_method_name(self):
        """The ``method`` argument is interpolated so the error names the builder the caller invoked.

        Test scenario:
            Mirrors ``BigDataMixin._require_points``, which quotes its caller the same way.
        """
        object2 = object()
        with pytest.raises(TypeError, match=r"^somebuilder\(\) needs"):
            WebMap._require_vector(object2, "somebuilder")

    def test_a_table_without_an_active_geometry_is_told_to_set_geometry(self):
        """A GeoDataFrame whose geometry was never activated is not misreported as a raster.

        Test scenario:
            ``hasattr(gdf, "geometry")`` is False for a GeoDataFrame built without ``geometry=``, so a
            geometry-only check would send a perfectly good table off to the raster tier. A raster reports
            ``columns`` as an ``int``; a table reports an ``Index``, which is what separates them.
        """
        gpd = pytest.importorskip("geopandas")
        from shapely.geometry import Point

        table = gpd.GeoDataFrame({"time": [1, 2], "geom": [Point(0, 0), Point(1, 1)]})
        with pytest.raises(TypeError) as excinfo:
            WebMap._require_vector(table, "timeslider")
        message = str(excinfo.value)
        assert "set_geometry" in message, (
            f"the fix for a geometry-less table is not named: {message}"
        )
        assert "field" not in message, (
            f"a table must not be given raster advice: {message}"
        )

    def test_a_raster_still_gets_the_raster_message(self, dataset):
        """The int-``columns`` branch must not swallow the raster case it was added beside.

        Args:
            dataset: The sample pyramids raster fixture.

        Test scenario:
            A ``Dataset`` also has ``columns``, but as an ``int``, so it keeps the raster-tier advice.
        """
        with pytest.raises(TypeError) as excinfo:
            WebMap._require_vector(dataset, "timeslider")
        message = str(excinfo.value)
        assert "field" in message, f"the raster branch lost its advice: {message}"
        assert "set_geometry" not in message, (
            f"a raster must not be told to set_geometry: {message}"
        )

    def test_names_both_accepted_forms(self):
        """The message documents the two inputs recipe W6 supports.

        Test scenario:
            The raster/vector split is what this error exists to explain, so both a vector layer with a
            time attribute and a ``DatasetCollection`` must be named.
        """
        object2 = object()
        with pytest.raises(TypeError) as excinfo:
            WebMap._require_vector(object2, "timeslider")
        message = str(excinfo.value)
        assert "vector layer" in message, f"vector form missing from: {message}"
        assert "DatasetCollection" in message, f"stack form missing from: {message}"


class TestTimeSliderRasterStack:
    """Tests for the ``DatasetCollection`` half of recipe W6 — one layer per member, swapped by the slider."""

    @pytest.fixture(autouse=True)
    def _need_engine(self):
        pytest.importorskip("maplibre")

    def test_registers_one_layer_per_member(self, raster_stack):
        """Each time step becomes its own image layer, so the slider has something to swap.

        Test scenario:
            A 3-member stack registers 3 distinct layer ids and 3 map layers.
        """
        m = WebMap().timeslider(raster_stack)
        ids = m._temporal["layer_ids"]
        assert len(ids) == 3, f"expected one layer per member, got {len(ids)}"
        assert len(set(ids)) == 3, f"layer ids must be unique, got {ids}"
        assert len(m.layers) == 3, (
            f"expected 3 registered map layers, got {len(m.layers)}"
        )

    def test_records_raster_mode_and_integer_steps(self, raster_stack):
        """Without labels the slider steps are the member indices, and the mode is recorded as raster.

        Test scenario:
            ``_wrap_temporal`` branches on ``mode``, so it has to be set for the stack path.
        """
        m = WebMap().timeslider(raster_stack)
        assert m._temporal["mode"] == "raster", "the stack path must record raster mode"
        assert m._temporal_times() == [0, 1, 2], (
            "unlabelled steps are the member indices"
        )

    def test_labels_replace_the_indices(self, raster_stack):
        """Caller-supplied labels drive the slider instead of the integer index.

        Test scenario:
            The plan calls for real datetimes on the slider; any unique sequence works.
        """
        m = WebMap().timeslider(
            raster_stack, labels=["Jan", "Feb", "Mar"], kdim="month"
        )
        assert m._temporal_times() == ["Jan", "Feb", "Mar"], (
            "labels must become the slider stops"
        )
        assert m._temporal["kdim"] == "month", "the slider label must be recorded"

    def test_colour_range_is_frozen_across_the_whole_stack(self, raster_stack, mocker):
        """Every member is drawn with one ``(vmin, vmax)`` so the scale is stable across frames.

        Test scenario:
            Member ``k`` spans ``[10k, 10k+2.4]``, so a per-member range would differ on every frame; the
            acceptance criterion is that it does not.
        """
        field = mocker.spy(WebMap, "field")
        WebMap().timeslider(raster_stack)
        limits = {(c.kwargs["vmin"], c.kwargs["vmax"]) for c in field.call_args_list}
        assert len(limits) == 1, (
            f"every frame must share one colour range, got {limits}"
        )
        vmin, vmax = limits.pop()
        assert vmin == pytest.approx(0.0), f"stack minimum should be 0.0, got {vmin}"
        assert vmax == pytest.approx(22.4, abs=0.05), (
            f"stack maximum should be ~22.4, got {vmax}"
        )

    def test_explicit_clim_skips_the_whole_stack_scan(self, raster_stack, mocker):
        """An explicit ``clim`` is used verbatim and the eager global scan is not run.

        Test scenario:
            The scan reads every member, so a caller with a large stack must be able to bypass it.
        """
        scan = mocker.spy(WebMap, "_global_clim")
        field = mocker.spy(WebMap, "field")
        WebMap().timeslider(raster_stack, clim=(-5.0, 5.0))
        assert scan.call_count == 0, "an explicit clim must skip the global scan"
        assert {(c.kwargs["vmin"], c.kwargs["vmax"]) for c in field.call_args_list} == {
            (-5.0, 5.0)
        }

    def test_band_and_cmap_reach_every_member(self, raster_stack, mocker):
        """The styling arguments are forwarded to each member's image layer.

        Test scenario:
            A stack must not silently colour frames differently from what the caller asked for.
        """
        field = mocker.spy(WebMap, "field")
        WebMap().timeslider(raster_stack, band=1, cmap="magma", opacity=0.5)
        assert all(c.kwargs["cmap"] == "magma" for c in field.call_args_list), (
            "cmap not forwarded"
        )
        assert all(c.kwargs["band"] == 1 for c in field.call_args_list), (
            "band not forwarded"
        )
        assert all(c.kwargs["opacity"] == 0.5 for c in field.call_args_list), (
            "opacity not forwarded"
        )

    def test_returns_self_for_chaining(self, raster_stack):
        """The stack path is chainable like every other builder.

        Test scenario:
            The documented contract — the return value is the same map object.
        """
        m = WebMap()
        assert m.timeslider(raster_stack) is m, "timeslider must return the same map"

    def test_empty_collection_is_rejected(self):
        """A stack with no members cannot drive a slider, so it fails loudly at build time.

        Test scenario:
            Previously an empty series only blew up later, inside ipywidgets, at render time.
        """
        stub = type("EmptyCollection", (), {"datasets": []})()
        webMap = WebMap()
        with pytest.raises(ValueError, match="at least one time step"):
            webMap.timeslider(stub)

    @pytest.mark.parametrize(
        "labels, expected",
        [
            (["a", "b"], "labels has 2 entries"),
            (["a", "a", "b"], "must be unique"),
        ],
    )
    def test_bad_labels_are_rejected(self, raster_stack, labels, expected):
        """Labels must match the member count and be unique.

        Args:
            labels: The rejected label sequence.
            expected: A fragment the error message must contain.

        Test scenario:
            A wrong count silently mislabels frames; a duplicate collapses two slider stops into one and
            makes a frame unreachable.
        """
        webMap = WebMap()
        with pytest.raises(ValueError, match=expected):
            webMap.timeslider(raster_stack, labels=labels)

    def test_only_the_first_member_is_built_visible(self, raster_stack):
        """All members are registered, but only the first starts visible.

        Test scenario:
            The slider toggles from this state. Without it every frame would be piled up at once and the
            last member would simply cover the rest.
        """
        m = WebMap().timeslider(raster_stack)
        visibilities = [
            layer.layout.get("visibility") for layer in self._raster_layers(m)
        ]
        assert visibilities == ["visible", "none", "none"], (
            f"expected only the first frame visible, got {visibilities}"
        )

    def test_an_undrawable_member_aborts_before_any_layer_is_registered(self, tmp_path):
        """A member with no finite values fails the whole call, leaving the map untouched.

        Args:
            tmp_path: pytest's per-test directory, holding the two written rasters.

        Test scenario:
            ``field`` raises for an all-nodata band — routine in EO, where a step can be entirely
            cloud-masked. Discovering it midway used to leave the already-added members registered.
        """
        import numpy as np
        from pyramids.base.georeference import GeoReference
        from pyramids.dataset import Dataset
        from pyramids.dataset.collection import DatasetCollection

        geo_ref = GeoReference(top_left_corner=(4.0, 53.0), cell_size=0.02, epsg=4326)
        good, empty = tmp_path / "good.tif", tmp_path / "allnodata.tif"
        Dataset.from_array(
            np.arange(500, dtype="float32").reshape(20, 25),
            geo_ref=geo_ref,
            no_data_value=-9999.0,
        ).io.to_file(str(good))
        Dataset.from_array(
            np.full((20, 25), -9999.0, dtype="float32"),
            geo_ref=geo_ref,
            no_data_value=-9999.0,
        ).io.to_file(str(empty))

        m = WebMap()
        stack = DatasetCollection.from_files([str(good), str(empty)])
        with pytest.raises(ValueError, match="no finite values"):
            m.timeslider(stack)
        assert m.layers == [], (
            "a failed stack must not leave half its layers registered"
        )

    def test_an_off_limb_stack_is_skipped_rather_than_half_built(
        self, raster_stack, monkeypatch, warning_log
    ):
        """A stack the display CRS cannot place drops the whole slider and leaves the map as it was.

        Args:
            raster_stack: The 3-member collection the slider would have been built from.
            monkeypatch: pytest's patcher, standing in for a warp that placed none of the data.
            warning_log: The tier's loguru warnings.

        Test scenario:
            Both the drawability check and the colour-range scan read every member before any layer is
            added, so an off-limb stack is skipped whole. A series missing frames is not a series, which
            is why part of the slider is never built in place of all of it.
        """
        from digitalearth.base.crs import OffLimbError

        def _off_limb(self, data, band=1):
            """Behave like a warp that placed none of the data."""
            raise OffLimbError("the data lies outside what 4326 can show")

        monkeypatch.setattr(WebMap, "_to_display_source", _off_limb)
        m = WebMap()
        assert m.timeslider(raster_stack) is m, "the builder must stay chainable"
        assert m.layers == [], "an off-limb stack must leave the map untouched"
        assert m._temporal_times() == [], (
            "no slider may be recorded for a stack that was never drawn"
        )
        assert any("timeslider" in line for line in warning_log), warning_log

    def test_a_member_that_cannot_be_placed_unwinds_the_steps_already_built(
        self, raster_stack, monkeypatch, warning_log
    ):
        """A step ``field`` cannot place takes the steps already built down with it.

        Args:
            raster_stack: The 3-member collection the slider is built from.
            monkeypatch: pytest's patcher, making the second member's corners unrepresentable.
            warning_log: The tier's loguru warnings.

        Test scenario:
            ``field`` skips a member whose corners will not express as the lon/lat a MapLibre image
            source is placed by. Keeping the frames either side would leave a slider with a hole in it,
            so the series is abandoned and the layers already registered are removed again.
        """
        placements = []
        original = WebMap._lonlat_corners

        def _second_member_has_no_corners(self, source):
            """Place every member but the second, whose corners are reported unrepresentable."""
            placements.append(source)
            return None if len(placements) == 2 else original(self, source)

        monkeypatch.setattr(WebMap, "_lonlat_corners", _second_member_has_no_corners)
        m = WebMap()
        assert m.timeslider(raster_stack) is m, "the builder must stay chainable"
        assert m.layers == [], (
            "an abandoned series must not leave its earlier steps registered"
        )
        assert m._temporal_times() == [], (
            "no slider may be recorded for an abandoned series"
        )
        assert any("could not be placed" in line for line in warning_log), warning_log

    def test_an_abandoned_series_leaves_the_framing_state_where_it_found_it(
        self, raster_stack, dataset, monkeypatch, warning_log
    ):
        """The unwind puts back the extent and the units the discarded frames moved (review L12).

        Args:
            raster_stack: The 3-member collection the slider is built from (a Dutch extent).
            dataset: The shared pyramids raster fixture, whose extent is a continent away from the stack's.
            monkeypatch: pytest's patcher, making the second member's corners unrepresentable.
            warning_log: The tier's loguru warnings.

        Test scenario:
            ``remove_layer`` takes the abandoned frames off the map but only clears the running extent when
            the *last* layer goes, so a stack added on top of an existing layer kept the discarded frames'
            corners in it — and ``last_units`` went on describing a frame that is no longer drawn. A later
            ``set_bounds()`` then framed on data the map does not show, halfway to nothing between the two.
        """
        m = WebMap().field(dataset, units="mm")
        bounds_before = list(m._data_bounds)
        assert m.last_units == "mm", (
            "the surviving layer's units set the state to restore"
        )

        placements = []
        original = WebMap._lonlat_corners

        def _second_member_has_no_corners(self, source):
            """Place every member but the second, whose corners are reported unrepresentable."""
            placements.append(source)
            return None if len(placements) == 2 else original(self, source)

        monkeypatch.setattr(WebMap, "_lonlat_corners", _second_member_has_no_corners)
        m.timeslider(raster_stack)

        assert len(m.layer_ids) == 1, (
            f"only the pre-existing layer may survive, got {m.layer_ids}"
        )
        assert m._data_bounds == bounds_before, (
            "the abandoned frames must not leave the running extent widened"
        )
        assert m.last_units == "mm", (
            "last_units must describe a layer that is still drawn, not a discarded frame"
        )
        assert m.set_bounds()._fit["bounds"] == bounds_before, (
            "set_bounds() must frame the surviving layer, not data that was rolled back"
        )
        assert any("could not be placed" in line for line in warning_log), warning_log

    def test_unhashable_labels_get_the_actionable_message(self, raster_stack):
        """A list-valued label fails with the builder's own error, not a bare ``set()`` TypeError.

        Test scenario:
            The uniqueness check hashes the labels, so an unhashable one used to surface as
            ``TypeError: unhashable type: 'list'`` from deep inside the validation.
        """
        webMap = WebMap()
        with pytest.raises(ValueError, match="hashable"):
            webMap.timeslider(raster_stack, labels=[["a"], ["b"], ["c"]])

    def test_save_shows_exactly_one_frame(self, tmp_path, raster_stack):
        """A saved page carries no slider, so it must not show the whole stack at once.

        Test scenario:
            ``save`` serialises the map without the slider composite. Asserting only that the file is
            non-empty let a page through that inlined every frame and showed whichever landed on top.
        """
        out = tmp_path / "stack.html"
        WebMap().timeslider(raster_stack).save(str(out))
        html = out.read_text(encoding="utf-8", errors="replace")
        assert out.stat().st_size > 1_000, "the saved stack map looks empty"
        assert html.count('"visibility": "visible"') == 1, (
            "a saved stack must show exactly one frame"
        )
        assert html.count('"visibility": "none"') == 2, (
            "the other frames must be serialised hidden"
        )

    @staticmethod
    def _raster_layers(m):
        """Return the ``maplibre`` Layer objects the map registered, in add order.

        Args:
            m: The built :class:`WebMap`.

        Returns:
            The layers captured by replaying each registered ``apply`` callable against a recorder.
        """

        class _Recorder:
            def __init__(self):
                self.added = []

            def add_source(self, *args, **kwargs):
                pass

            def add_layer(self, layer):
                self.added.append(layer)

        recorder = _Recorder()
        # The queue, not `layers`: `_apply_layer` takes the entries the widget build hands it,
        # and `layers` reports each described entry already resolved to the object it drew.
        for entry in m._queued:
            m._apply_layer(recorder, entry)
        return recorder.added


class TestTimeSliderGeometryRouting:
    """Tests for the geometry-dependent builder routing inside ``timeslider``."""

    @pytest.fixture(autouse=True)
    def _need_engine(self):
        pytest.importorskip("maplibre")

    @staticmethod
    def _step_kinds(m):
        """Return the distinct registered kinds of a map's per-step temporal layers."""
        return {m._layer_tree.get(i).kind for i in m._temporal["layer_ids"]}

    def test_polygons_without_column_take_the_plain_fill_path(self, timed_polygons):
        """Polygon input and no ``column`` builds plain-fill step layers, not choropleths.

        Test scenario:
            The ``elif is_polygon`` branch of ``_timeslider_vector`` — every step layer is a plain
            ``polygons`` fill, and none is a ``choropleth``.
        """
        m = WebMap().timeslider(timed_polygons, kdim="time")
        assert self._step_kinds(m) == {"polygons"}, (
            "polygon input without a column must build plain fills"
        )

    def test_polygons_with_column_take_the_choropleth_path(self, timed_polygons):
        """Polygon input plus a ``column`` builds graduated-choropleth step layers.

        Test scenario:
            The ``is_polygon and column is not None`` branch, with the classification kwargs reaching the
            one frozen colour expression: ``k=3`` yields three classes and ``cmap`` drives their colours.
        """
        m = WebMap().timeslider(
            timed_polygons,
            kdim="time",
            column="pop",
            scheme="quantiles",
            k=3,
            cmap="magma",
        )
        assert self._step_kinds(m) == {"choropleth"}, (
            "a column on polygons must build choropleth step layers"
        )
        assert m.last_legend["kind"] == "graduated", (
            "the scheme must classify the column"
        )
        assert len(m.last_legend["colors"]) == 3, (
            "the class count k=3 must reach the classifier"
        )

    def test_point_input_takes_the_circle_path(self, timed_points):
        """Non-polygon input builds circle step layers.

        Test scenario:
            The ``else`` branch — point geometries build ``points`` step layers.
        """
        m = WebMap().timeslider(timed_points, kdim="time", column="pop")
        assert self._step_kinds(m) == {"points"}, "point input must build circle layers"

    def test_mixed_geometry_currently_falls_through_to_circles(
        self, timed_polygons, timed_points
    ):
        """Documents current routing for a mixed-geometry layer: it is drawn as circles, not fills.

        Test scenario:
            ``is_polygon`` is a subset test over the distinct geometry types, so one non-polygon member
            sends the whole layer down the circle branch. This pins today's behaviour; it is not an
            endorsement — ``BigDataMixin._require_points`` rejects mixed input outright, so the two
            builders disagree about what mixed geometry means.
        """
        pandas = pytest.importorskip("pandas")
        gpd = pytest.importorskip("geopandas")
        stacked = pandas.concat([timed_polygons, timed_points], ignore_index=True)
        mixed = gpd.GeoDataFrame(stacked, geometry=stacked.geometry, crs=4326)
        m = WebMap().timeslider(mixed, kdim="time")
        assert self._step_kinds(m) == {"points"}, (
            "mixed geometry must not take the polygon path"
        )

    def test_returns_self_for_chaining(self, timed_polygons):
        """``timeslider`` returns the map so builders can be chained.

        Test scenario:
            The documented contract — the return value is the same object, not a copy.
        """
        m = WebMap()
        assert m.timeslider(timed_polygons, kdim="time") is m, (
            "timeslider must return the same map"
        )

    def test_records_the_vector_config_shape(self, timed_polygons):
        """The recorded config carries the mode, the scrubbed field and one layer id per step.

        Test scenario:
            Complements ``test_records_distinct_time_steps``, which covers the step values themselves. The
            vector config now mirrors the raster one — a ``layer_ids`` list, not a single ``layer_id``.
        """
        m = WebMap().timeslider(timed_polygons, kdim="time")
        assert m._temporal["mode"] == "vector", (
            "the vector path must record vector mode"
        )
        assert m._temporal["kdim"] == "time", "the scrubbed field must be recorded"
        assert len(m._temporal["layer_ids"]) == 3, "one layer id per step"
        assert m._temporal["layer_ids"][-1] == m._last_layer_id, (
            "the last step's layer must be the one built last"
        )

    def test_a_non_default_kdim_is_honoured(self, timed_polygons):
        """A caller-supplied ``kdim`` other than ``"time"`` drives the slider.

        Test scenario:
            The column is renamed to ``year``; the slider must scrub that field instead of the default.
        """
        renamed = timed_polygons.rename(columns={"time": "year"})
        m = WebMap().timeslider(renamed, kdim="year")
        assert m._temporal["kdim"] == "year", "the caller's time field must be used"
        assert m._temporal_times() == [2000, 2010, 2020], (
            "slider stops come from the renamed field"
        )

    def test_a_series_with_no_time_steps_is_rejected(self, timed_polygons):
        """An empty series fails at build time rather than inside ipywidgets at render time.

        Test scenario:
            ``SelectionSlider`` rejects empty options, so without this guard the failure surfaced as an
            opaque ``TraitError`` only once the map was rendered.
        """
        webMap = WebMap()
        with pytest.raises(ValueError, match="at least one time step"):
            webMap.timeslider(timed_polygons.iloc[0:0], kdim="time")


class TestWrapTemporal:
    """Tests for ``TemporalMixin._wrap_temporal`` — the slider composite and its per-mode wiring."""

    @pytest.fixture
    def configured(self):
        """A map with a vector temporal config set by hand (no engine needed)."""
        m = WebMap()
        m._temporal = {
            "mode": "vector",
            "layer_ids": ["step-0", "step-1", "step-2"],
            "kdim": "time",
            "times": [2000, 2010, 2020],
        }
        return m

    @pytest.fixture
    def configured_stack(self):
        """A map with a raster temporal config set by hand (no engine needed)."""
        m = WebMap()
        m._temporal = {
            "mode": "raster",
            "layer_id": "img-0",
            "layer_ids": ["img-0", "img-1", "img-2"],
            "kdim": "time",
            "times": [0, 1, 2],
        }
        return m

    def test_builds_a_vbox_of_slider_then_map(self, configured, fake_widget):
        """The composite is a ``VBox`` holding the slider above the map widget.

        Test scenario:
            Child order matters — the slider is rendered above the map it drives.
        """
        ipywidgets = pytest.importorskip("ipywidgets")
        composite = configured._wrap_temporal(fake_widget)
        assert isinstance(composite, ipywidgets.VBox), (
            f"expected a VBox, got {type(composite).__name__}"
        )
        bar, mapped = composite.children
        assert isinstance(bar, ipywidgets.HBox), (
            "the first child is the play+slider bar (WBT-5)"
        )
        play, slider = bar.children
        assert isinstance(play, ipywidgets.Play), "the bar leads with the Play button"
        assert isinstance(slider, ipywidgets.SelectionSlider), (
            "the bar holds the slider beside the Play button"
        )
        assert mapped is fake_widget, "the second child must be the map widget itself"

    def test_slider_is_labelled_with_the_time_field(self, configured, fake_widget):
        """The slider description is the scrubbed field name.

        Test scenario:
            A reader of the notebook has to know which attribute the slider scrubs.
        """
        slider = _slider_of(configured._wrap_temporal(fake_widget))
        assert slider.description == "time", (
            f"expected the kdim as label, got {slider.description!r}"
        )
        assert [label for label, _value in slider.options] == [
            "2000",
            "2010",
            "2020",
        ], "one slider stop per distinct time step, labelled by its value"

    def test_first_time_step_is_shown_immediately(self, configured, fake_widget):
        """Building the composite opens on the first step, which is already the visible one.

        Test scenario:
            The step layers are built with only the first visible, so opening on step 0 is a no-op — no
            visibility message fires — and the vector mode no longer sets any MapLibre filter.
        """
        configured._wrap_temporal(fake_widget)
        assert fake_widget.visibility == [], (
            "opening on the already-visible first step must toggle nothing"
        )
        assert fake_widget.filters == [], (
            "the vector mode no longer sets MapLibre filters"
        )

    def test_moving_the_slider_swaps_the_visible_step(self, configured, fake_widget):
        """The observer hides the step that was showing and shows the selected one.

        Test scenario:
            Setting ``slider.value`` fires the ``value`` observer, which toggles exactly the outgoing and
            incoming step layers — the same mechanism the raster stack uses.
        """
        slider = _slider_of(configured._wrap_temporal(fake_widget))
        fake_widget.visibility.clear()
        slider.value = 2020
        assert fake_widget.visibility == [("step-0", False), ("step-2", True)], (
            f"the slider must swap to the selected step's layer, got {fake_widget.visibility}"
        )

    def test_opening_on_the_first_frame_needs_no_visibility_calls(
        self, configured_stack, fake_widget
    ):
        """The layers are built with the first frame already visible, so wiring changes nothing.

        Test scenario:
            ``_timeslider_stack`` sets ``layout.visibility`` per layer at build time, which is what makes
            a *saved* page (no slider) show one frame. Re-asserting it here would be redundant work on
            every render.
        """
        configured_stack._wrap_temporal(fake_widget)
        assert fake_widget.visibility == [], (
            "opening on frame 0 must not re-toggle anything"
        )
        assert fake_widget.filters == [], (
            "the raster mode must not set MapLibre filters"
        )

    def test_moving_the_slider_swaps_only_the_two_affected_layers(
        self, configured_stack, fake_widget
    ):
        """The observer hides the outgoing frame and shows the incoming one, and touches nothing else.

        Test scenario:
            This is the "swaps the active source" behaviour recipe W6 specifies. Toggling all N layers
            would send O(stack) widget messages per slider step.
        """
        slider = _slider_of(configured_stack._wrap_temporal(fake_widget))
        fake_widget.visibility.clear()
        slider.value = 2
        assert fake_widget.visibility == [("img-0", False), ("img-2", True)], (
            f"expected only the outgoing and incoming frames to change, got {fake_widget.visibility}"
        )

    def test_stepping_again_hides_the_previously_shown_frame(
        self, configured_stack, fake_widget
    ):
        """The tracked "currently showing" frame follows the slider across successive moves.

        Test scenario:
            A stale cursor would hide the wrong layer on the second move and leave two frames visible.
        """
        slider = _slider_of(configured_stack._wrap_temporal(fake_widget))
        slider.value = 2
        fake_widget.visibility.clear()
        slider.value = 1
        assert fake_widget.visibility == [("img-2", False), ("img-1", True)], (
            f"the outgoing frame must be the one actually showing, got {fake_widget.visibility}"
        )

    def test_the_fake_widget_matches_the_real_widget_api(self, fake_widget):
        """The recording widget's methods match ``MapWidget``'s, so upstream drift cannot hide behind it.

        Test scenario:
            ``fake_widget`` stands in for the engine; if maplibre renamed a parameter these tests would
            still pass while the real map broke. Comparing the signatures closes that gap.
        """
        pytest.importorskip("maplibre")
        import inspect

        from maplibre.ipywidget import MapWidget

        expected = {
            "set_filter": ["self", "layer_id", "filter_"],
            "set_visibility": ["self", "layer_id", "visible"],
        }
        for name, params in expected.items():
            real = list(inspect.signature(getattr(MapWidget, name)).parameters)
            assert real == params, (
                f"{name} signature drifted: expected {params}, got {real}"
            )
            fake = list(inspect.signature(getattr(fake_widget, name)).parameters)
            assert fake == params[1:], (
                f"the recording widget's {name} no longer matches: {fake}"
            )


class TestTemporalTimes:
    """Tests for ``TemporalMixin._temporal_times`` — the read-only view of the slider stops."""

    def test_returns_the_recorded_steps(self):
        """The recorded time steps are returned in order.

        Test scenario:
            Reads straight from the config ``timeslider`` wrote, without needing the engine.
        """
        m = WebMap()
        m._temporal = {"layer_id": "layer-1", "kdim": "time", "times": [1, 2, 3]}
        assert m._temporal_times() == [1, 2, 3], (
            "the recorded steps must be returned as-is"
        )

    def test_returns_a_copy_not_the_internal_list(self):
        """Mutating the returned list must not corrupt the slider config.

        Test scenario:
            The method wraps the stored sequence in ``list(...)``; callers get a snapshot they own.
        """
        m = WebMap()
        m._temporal = {"layer_id": "layer-1", "kdim": "time", "times": [1, 2, 3]}
        returned = m._temporal_times()
        returned.append(999)
        assert m._temporal["times"] == [1, 2, 3], (
            f"internal state was mutated: {m._temporal['times']}"
        )


class TestASavedTemporalMapIsSteppable:
    """#187 — `render` wraps the map in a slider that only exists in a live kernel."""

    @pytest.fixture(autouse=True)
    def _need_engine(self):
        """Skip when the web extra is absent."""
        pytest.importorskip("maplibre")

    @staticmethod
    def _payload(html):
        """Return the page's call payload — what this map does, not what the library contains.

        Args:
            html: A page from ``to_html``.

        Returns:
            The substring from ``var data =`` to the end of the page.
        """
        marker = html.rfind("var data = ")
        assert marker != -1, "the exported page carries no call payload"
        return html[marker:]

    def test_every_step_is_reachable_in_the_saved_page(self, raster_stack):
        """A shared page used to show one frozen frame with no way to move.

        Args:
            raster_stack: The 3-member collection fixture.

        Test scenario:
            The frames are already in the page, one layer each — a switcher over them is what makes them
            reachable without a kernel.
        """
        from digitalearth.web import WebMap

        m = WebMap().basemap().timeslider(raster_stack, labels=["2020", "2021", "2022"])
        payload = self._payload(m.to_html())
        assert "LayerSwitcherControl" in payload, (
            "no way to change step in the saved page"
        )
        for layer_id in m._temporal["layer_ids"]:
            assert f'"{layer_id}"' in payload, f"step layer {layer_id} is unreachable"

    def test_the_steps_are_labelled_with_their_times(self, raster_stack):
        """A switch listing raster-7/raster-9 tells a viewer nothing about which year it is.

        Args:
            raster_stack: The 3-member collection fixture.
        """
        from digitalearth.web import WebMap

        m = WebMap().basemap().timeslider(raster_stack, labels=["2020", "2021", "2022"])
        payload = self._payload(m.to_html())
        assert '"layerIds": ["2020", "2021", "2022"]' in payload, (
            "the step picker captions its rows with the layer ids, so the years must be the ids"
        )

    def test_building_twice_does_not_stack_controls(self, raster_stack):
        """`render` and `save` both build the widget, and a page with three switchers is a bug.

        Args:
            raster_stack: The 3-member collection fixture.
        """
        from digitalearth.web import WebMap

        m = WebMap().basemap().timeslider(raster_stack)
        m.to_html()
        assert self._payload(m.to_html()).count("LayerSwitcherControl") == 1

    def test_a_map_with_no_time_dimension_gets_no_control(self, dataset):
        """The switcher is for steps; an ordinary raster map must not sprout one.

        Args:
            dataset: The shared pyramids raster fixture.
        """
        from digitalearth.web import WebMap

        payload = self._payload(WebMap().basemap().field(dataset).to_html())
        assert "LayerSwitcherControl" not in payload


class TestASingleStepGetsNoSwitcher:
    """The export control is for a *series*; one step is not one."""

    @pytest.fixture(autouse=True)
    def _need_engine(self):
        """Skip when the web extra is absent."""
        pytest.importorskip("maplibre")

    def test_one_member_adds_no_control(self, tmp_path):
        """A switcher listing a single layer is noise, and implies steps that are not there.

        Args:
            tmp_path: pytest's per-test directory.
        """
        import numpy as np
        from pyramids.base.georeference import GeoReference
        from pyramids.dataset import Dataset
        from pyramids.dataset.collection import DatasetCollection

        from digitalearth.web import WebMap

        geo_ref = GeoReference(top_left_corner=(4.0, 53.0), cell_size=0.02, epsg=4326)
        _, xx = np.mgrid[0:8, 0:9]
        path = tmp_path / "only.tif"
        Dataset.from_array(
            (xx / 10.0).astype("float32"), geo_ref=geo_ref, no_data_value=-9999.0
        ).io.to_file(str(path))

        m = WebMap().basemap().timeslider(DatasetCollection.from_files([str(path)]))
        html = m.to_html()
        payload = html[html.rfind("var data = ") :]
        assert "LayerSwitcherControl" not in payload, (
            "a one-step stack got a step picker"
        )
