"""DE-24 — the backend seam behind ``quickmap``/``quickplot`` (Wave 8, order 29).

These pin the structural collapse of ``api.py`` behind its stable façade:

* importing ``digitalearth.api`` — and a ``web``/``interactive``/``3d`` ``quickmap`` — no longer drags in the
  matplotlib tier (``digitalearth.static`` imports ``Map`` eagerly, so loading it is expensive);
* the input-type→kind decision is made in **one** place (:func:`~digitalearth.api._input_kind`), which every
  backend routes through, rather than four hand-written ladders;
* the four per-tier colour-key impls are reached through **one** seam
  (:func:`~digitalearth.api._add_key` / :data:`~digitalearth.api._KEY_ADDERS`), not four copy-pasted call
  sites.

The lazy-import checks run in a **subprocess**, because ``sys.modules`` is process-wide: any earlier test in
this session that built a static map would already have loaded the tier, so the check is only meaningful in an
interpreter that imported nothing but ``api``.
"""

import importlib
import inspect
import subprocess
import sys
import textwrap

import pytest

from digitalearth import api as qp
from digitalearth.base.spec import Encoding, LayerSpec, Scale, Symbology


def _run_fresh(body: str) -> subprocess.CompletedProcess:
    """Run ``body`` in a fresh interpreter and return the completed process.

    Args:
        body: Python source to execute with ``python -c``. It must print ``OK`` on success and raise
            otherwise, so the caller can assert on both the return code and the output.

    Returns:
        The finished :class:`subprocess.CompletedProcess`, with ``stdout``/``stderr`` captured as text.
    """
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(body)],
        capture_output=True,
        text=True,
    )


class TestImportingApiDoesNotLoadTheMatplotlibTier:
    """DE-24 invariant 2 — what does, and does not, load the matplotlib tier.

    ``import digitalearth.api`` and a *successful* ``web``/``interactive``/``3d`` dispatch must not import
    ``digitalearth.static`` (loading it is expensive — the tier imports ``Map`` eagerly). The one path that
    *does* load it, deliberately, is a **refusal message**: naming the backends that honour a refused keyword
    reads their real declared rows, and matplotlib's cannot be read without importing the tier (review L2).
    A refusal is a rare error path, so that load buys a message that cannot lie at a cost it would otherwise
    avoid.
    """

    def test_a_fresh_import_of_api_leaves_the_static_tier_unloaded(self):
        """Importing only ``api`` leaves ``digitalearth.static`` out of ``sys.modules``.

        Test scenario:
            ``api`` used to import ``Map``, the static ``capabilities`` and the static ``guides`` at module
            top, so importing it pulled in matplotlib even for ``backend="web"``. The three are lazy now.
            The assertion goes red the moment any of them is made eager again — which is the mutation that
            proves this test can fail.
        """
        completed = _run_fresh(
            """
            import sys
            import digitalearth.api  # noqa: F401

            leaked = sorted(m for m in sys.modules if m.startswith("digitalearth.static"))
            assert "digitalearth.static" not in sys.modules, (
                "importing digitalearth.api loaded the matplotlib tier: " + repr(leaked)
            )
            assert "matplotlib" not in sys.modules, "importing digitalearth.api loaded matplotlib"
            print("OK")
            """
        )
        assert completed.returncode == 0, (
            f"the fresh-import check failed:\nstdout={completed.stdout!r}\nstderr={completed.stderr!r}"
        )
        assert completed.stdout.strip().endswith("OK"), completed.stdout

    def test_a_web_quickmap_does_not_load_the_matplotlib_tier(self):
        """Dispatching ``quickmap(..., backend="web")`` reaches the web builder without loading static.

        Test scenario:
            The refusal gate and the backend switch run before any builder, and both must read the capability
            table without resolving the matplotlib row. With the web builder mocked, the whole dispatch runs
            and ``digitalearth.static`` must still be absent — the guarantee the docstring makes for a
            ``web``/``interactive``/``3d`` call.
        """
        completed = _run_fresh(
            """
            import sys
            from unittest import mock

            import digitalearth.api as qp

            with mock.patch.object(qp, "_quickmap_web") as built:
                qp.quickmap(object(), backend="web")
            assert built.called, "the web builder was not reached"
            assert "digitalearth.static" not in sys.modules, (
                "a web quickmap loaded the matplotlib tier"
            )
            print("OK")
            """
        )
        assert completed.returncode == 0, (
            f"the web-dispatch check failed:\nstdout={completed.stdout!r}\nstderr={completed.stderr!r}"
        )
        assert completed.stdout.strip().endswith("OK"), completed.stdout

    def test_a_refused_web_keyword_resolves_matplotlibs_real_row_to_name_it(self):
        """A refusal reads matplotlib's real declared row — loading the tier — so the name it prints cannot
        lie (review L2, reversing N3).

        Test scenario:
            N3 named the deferred ``matplotlib`` tier from a standing invariant so a refusal would not load
            it. But it applied that invariant as ``keyword in _KEYWORD_CAPABILITIES`` — true at every call
            site — so it named matplotlib for *any* checked keyword, whether or not matplotlib's own
            declaration honoured it (proven in
            ``TestLazyBackendMap::test_honoured_by_reads_each_tiers_real_row_not_a_tautology``). matplotlib's
            row cannot be read as data without importing the tier — ``digitalearth.static`` imports ``Map``
            eagerly — so the honest fix resolves the real row on the refusal path and accepts the load there.
            In a fresh interpreter this proves both halves: a refused ``web`` keyword (a) names
            ``'matplotlib'``, the tier that honours ``domain``, and (b) has loaded ``digitalearth.static`` to
            say so. The pre-fix tautology left the tier *unloaded*, so assertion (b) reddens against it.
            Both refusal sites are exercised (``_reject_unsupported`` and the ``field`` wrapper). Import and a
            *successful* web dispatch staying lazy — the laziness that is kept — are pinned by the two tests
            above.
        """
        completed = _run_fresh(
            """
            import sys
            import digitalearth.api as qp

            assert "digitalearth.static" not in sys.modules, (
                "the tier must be unloaded before the refusal, or the load assertion proves nothing"
            )

            try:
                qp._reject_unsupported("web", domain="europe", crs=qp._UNSET)
            except ValueError as error:
                message = str(error)
            else:
                raise AssertionError("a domain on the web tier must be refused")

            assert "'static'" in message, (
                "the refusal must name the tier that honours domain: " + repr(message)
            )
            assert "digitalearth.static" in sys.modules, (
                "the refusal must resolve matplotlib's real row, which loads the tier (review L2)"
            )

            # The module-wrapper error path (field/contours) reads the table the same way and names it too.
            try:
                qp.field(object(), backend="web")
            except ValueError as wrapper_error:
                wrapper_message = str(wrapper_error)
            else:
                raise AssertionError("field(backend='web') must be refused")
            assert "'static'" in wrapper_message, (
                "the wrapper refusal must also name matplotlib: " + repr(wrapper_message)
            )
            print("OK")
            """
        )
        assert completed.returncode == 0, (
            f"the refusal real-row check failed:\nstdout={completed.stdout!r}\nstderr={completed.stderr!r}"
        )
        assert completed.stdout.strip().endswith("OK"), completed.stdout


def _points():
    """Return a small point ``FeatureCollection`` (the repo's shared points fixture)."""
    from pyramids.feature import FeatureCollection

    return FeatureCollection.read_file("tests/data/points.geojson")


def _polygons():
    """Return a small polygon ``FeatureCollection`` (the points fixture, buffered)."""
    fc = _points()
    fc["geometry"] = fc.geometry.buffer(500.0)
    return fc


def _lines():
    """Return a small line ``FeatureCollection``, built inline so the test owns its geometry."""
    import geopandas as gpd
    from pyramids.feature import FeatureCollection
    from shapely.geometry import LineString

    gdf = gpd.GeoDataFrame(
        {"v": [1.0, 2.0]},
        geometry=[LineString([(0, 0), (1, 1)]), LineString([(0, 1), (1, 2)])],
        crs="EPSG:4326",
    )
    return FeatureCollection(gdf)


def _mixed():
    """Return a collection whose geometry types disagree (a point and a polygon)."""
    import pandas as pd

    return pd.concat([_points().iloc[:1], _polygons().iloc[:1]])


class TestOneInputToKindDecision:
    """DE-24 invariant 1 — ``_input_kind`` is the single input-type→kind decision every backend routes through.

    The ``isinstance`` ladder, the empty guard and the geometry check used to be written out once per backend.
    These pin the one decision they collapsed into, in the shared kind registry's vocabulary.
    """

    def test_a_raster_is_the_raster_kind(self, dataset):
        """A pyramids ``Dataset`` classifies as ``"raster"``.

        Args:
            dataset: The raster fixture.
        """
        assert qp._input_kind(dataset, "quickmap") == "raster"

    @pytest.mark.parametrize(
        ("build", "expected"),
        [(_points, "points"), (_polygons, "polygons"), (_lines, "lines")],
    )
    def test_a_uniform_collection_classifies_by_its_geometry(self, build, expected):
        """A collection whose geometries agree classifies as that geometry's family.

        Args:
            build: Builds the collection under test.
            expected: The family it should be reported as.

        Test scenario:
            Points, polygons and lines are three distinct families now — the old `_vector_kind` only told
            polygons from "everything else", so a line collection read as points there. The distinction is
            what lets every backend send a line collection to its line builder.
        """
        assert qp._input_kind(build(), "quickmap") == expected

    def test_a_collection_of_disagreeing_geometries_is_named_mixed_not_guessed(self):
        """A point+polygon collection is ``"mixed"`` — no family is guessed for it.

        Test scenario:
            The 3-D tier needs to tell a genuinely mixed collection from a uniform one, because it refuses
            the first with a message listing the geometry types. Folding mixed into "points" (as the 2-D
            tiers do downstream) would have lost that.
        """
        assert qp._input_kind(_mixed(), "quickplot") == "mixed"

    @pytest.mark.parametrize("caller", ["quickmap", "quickplot"])
    def test_an_empty_collection_is_refused_naming_the_caller(self, caller):
        """An empty collection raises, and the message names the caller it was asked for.

        Args:
            caller: The public function name threaded into the refusal.

        Test scenario:
            The matplotlib path spells this ``quickmap`` and the other three ``quickplot``; the shared
            decision must carry whichever it was handed, or the refusal names the wrong entry point.
        """
        empty = _points().iloc[0:0]
        with pytest.raises(
            ValueError, match=rf"{caller} got an empty FeatureCollection"
        ):
            qp._input_kind(empty, caller)

    def test_an_unsupported_type_is_refused_naming_the_caller(self):
        """Neither a ``Dataset`` nor a ``FeatureCollection`` raises ``TypeError`` naming the caller."""
        with pytest.raises(TypeError, match="quickmap cannot draw a str"):
            qp._input_kind("not data", "quickmap")

    def test_the_uniform_families_are_the_shared_registry_s_data_families(self):
        """The families ``_input_kind`` reports for a uniform input are the kind registry's data families.

        Test scenario:
            The dispatch is meant to speak the registry's vocabulary, not a private one — so every uniform
            family it can return must be a member of :data:`~digitalearth.base.registry.KIND_TAKES`. A
            renamed family here that the registry does not know goes red.
        """
        from digitalearth.base.registry import KIND_TAKES

        assert {"raster", "points", "lines", "polygons"} <= set(KIND_TAKES), sorted(
            KIND_TAKES
        )


def _polygons_with_a_null():
    """Return a polygon collection whose last row has a null (missing) geometry."""
    import geopandas as gpd
    from pyramids.feature import FeatureCollection
    from shapely.geometry import Polygon

    gdf = gpd.GeoDataFrame(
        {"name": ["A", "B", "C"]},
        geometry=[
            Polygon([(0, 0), (1, 0), (1, 1), (0, 1)]),
            Polygon([(2, 2), (3, 2), (3, 3), (2, 3)]),
            None,
        ],
        crs="EPSG:4326",
    )
    return FeatureCollection(gdf)


class TestDropUndrawableGeometries:
    """``_drop_undrawable_geometries`` removes null and empty rows for the 3-D and interactive tiers (#624)."""

    def test_a_raster_passes_through_unchanged(self, dataset):
        """A ``Dataset`` carries no geometry, so it is returned as-is (same object).

        Args:
            dataset: The raster fixture.
        """
        assert qp._drop_undrawable_geometries(dataset) is dataset

    def test_a_collection_with_only_drawable_geometries_is_returned_as_the_same_object(
        self,
    ):
        """With nothing to drop the collection is returned unchanged, not copied.

        Test scenario:
            The common case must not pay for a filter+rebuild on every plot call, so the helper short-circuits
            to ``data`` itself rather than an equal copy when every geometry is drawable.
        """
        fc = _polygons()
        assert qp._drop_undrawable_geometries(fc) is fc

    def test_a_null_row_is_dropped_and_the_rest_and_crs_are_kept(self):
        """A null-geometry row is removed; the real rows and the CRS survive.

        Test scenario:
            Two polygons plus one null become two polygons — the exact precondition that lets the 3-D and
            interactive tiers classify the collection as polygons and render it instead of crashing.
        """
        cleaned = qp._drop_undrawable_geometries(_polygons_with_a_null())
        assert len(cleaned) == 2, f"the null row must be dropped: {len(cleaned)}"
        assert not cleaned.geometry.isna().any(), "no null geometry may remain"
        assert list(cleaned.geometry.geom_type.unique()) == ["Polygon"], (
            f"only the real polygons should remain: {list(cleaned.geometry.geom_type.unique())}"
        )
        assert cleaned.crs.to_epsg() == 4326, f"CRS must be preserved: {cleaned.crs}"

    def test_an_empty_geometry_row_is_dropped_too(self):
        """An empty geometry (``isna()`` is ``False``, ``is_empty`` is ``True``) is dropped like a null row.

        Test scenario:
            ``POLYGON EMPTY`` has a real ``geom_type`` so a null-only filter kept it, and the 3-D extrusion
            path then crashed on it. The helper drops it on the ``is_empty`` arm, leaving only the real
            polygon.
        """
        import geopandas as gpd
        from pyramids.feature import FeatureCollection
        from shapely import wkt
        from shapely.geometry import Polygon

        fc = FeatureCollection(
            gpd.GeoDataFrame(
                {"name": ["A", "B"]},
                geometry=[
                    Polygon([(0, 0), (1, 0), (1, 1), (0, 1)]),
                    wkt.loads("POLYGON EMPTY"),
                ],
                crs="EPSG:4326",
            )
        )
        cleaned = qp._drop_undrawable_geometries(fc)
        assert len(cleaned) == 1, f"the empty geometry must be dropped: {len(cleaned)}"
        assert not cleaned.geometry.is_empty.any(), "no empty geometry may remain"

    def test_an_all_undrawable_collection_filters_to_empty(self):
        """When every geometry is null or empty the result is empty — the tiers raise the clear "empty" refusal.

        Test scenario:
            Dropping all rows is intentional: ``_input_kind`` rejects an empty ``FeatureCollection`` with a
            message that says there is nothing to draw, which is the right answer for a one-null-one-empty
            input with nothing drawable left.
        """
        import geopandas as gpd
        from pyramids.feature import FeatureCollection
        from shapely import wkt

        fc = FeatureCollection(
            gpd.GeoDataFrame(
                {"name": ["A", "B"]},
                geometry=[None, wkt.loads("POLYGON EMPTY")],
                crs="EPSG:4326",
            )
        )
        assert len(qp._drop_undrawable_geometries(fc)) == 0


class _RecordingScene:
    """A scene stand-in that records which builder the dispatch reached, without any engine.

    Only the builder names the 2-D dispatch can call are provided; a family routed to a method not here
    raises ``AttributeError``, which is itself a useful failure.
    """

    def __init__(self):
        #: The builder names reached, in order.
        self.calls = []

    def field(self, data, **kwargs):
        """Record a raster field draw."""
        self.calls.append("field")

    def points(self, data, **kwargs):
        """Record a marker draw."""
        self.calls.append("points")

    def lines(self, data, **kwargs):
        """Record a line draw and the keywords it was given."""
        self.calls.append("lines")
        self.line_kwargs = kwargs

    def polygons(self, data, **kwargs):
        """Record an outline-polygon draw."""
        self.calls.append("polygons")

    def choropleth(self, data, column, **kwargs):
        """Record a choropleth draw."""
        self.calls.append("choropleth")


class TestTheMatplotlibDispatchReachesTheRightBuilder:
    """Each family the one decision reports reaches this tier's own builder — proven without matplotlib.

    ``_draw`` is the matplotlib backend's drawing, keyed by :func:`~digitalearth.api._input_kind`. A recording
    stand-in is enough to prove the routing; the actual rendering is the tier suites' job (run in CI).
    """

    def test_a_raster_reaches_field(self, dataset):
        """A ``Dataset`` is drawn with ``field`` (the ``"auto"`` raster renderer).

        Args:
            dataset: The raster fixture.
        """
        scene = _RecordingScene()
        qp._draw(scene, dataset, "auto")
        assert scene.calls == ["field"], scene.calls

    def test_polygons_without_a_column_reach_polygons(self):
        """A polygon collection with no ``column`` is drawn as outlines."""
        scene = _RecordingScene()
        qp._draw(scene, _polygons(), "auto")
        assert scene.calls == ["polygons"], scene.calls

    def test_polygons_with_a_column_reach_choropleth(self):
        """A ``column`` turns the polygon draw into a choropleth."""
        scene = _RecordingScene()
        qp._draw(scene, _polygons(), "auto", column="fid")
        assert scene.calls == ["choropleth"], scene.calls

    def test_points_reach_points(self):
        """A point collection is drawn as a marker map."""
        scene = _RecordingScene()
        qp._draw(scene, _points(), "auto")
        assert scene.calls == ["points"], scene.calls

    def test_a_line_collection_reaches_lines(self):
        """A line collection is drawn with `lines`, not as a marker per vertex.

        Test scenario:
            The line family used to fall through to the marker draw with everything that is not a
            polygon, so rivers and roads came out as a scatter of their vertices although `Map.lines`
            draws them as lines.
        """
        scene = _RecordingScene()
        qp._draw(scene, _lines(), "auto")
        assert scene.calls == ["lines"], scene.calls

    def test_a_column_on_lines_is_forwarded_to_lines(self):
        """`column=` colours the lines: it reaches `lines` rather than being refused as a polygon fill.

        Test scenario:
            While lines took the marker branch, a column was refused as having "no meaning for point
            input". `Map.lines` takes a `column`, so it is forwarded as written.
        """
        scene = _RecordingScene()
        qp._draw(scene, _lines(), "auto", column="v")
        assert scene.calls == ["lines"], scene.calls
        assert scene.line_kwargs == {"column": "v"}, scene.line_kwargs

    def test_a_mixed_collection_is_still_drawn_as_points(self):
        """A collection whose geometry types disagree keeps the marker draw.

        Test scenario:
            Only a uniform line collection is routed to `lines`; no single builder draws a point and
            a polygon together, so the mixed family stays on the marker map it has always had here.
        """
        scene = _RecordingScene()
        qp._draw(scene, _mixed(), "auto")
        assert scene.calls == ["points"], scene.calls

    def test_a_column_on_points_is_refused_before_any_builder(self):
        """A ``column`` on point input is refused by name rather than forwarded into ``points``.

        Test scenario:
            ``Map.points`` sizes markers by ``size_column`` and has no fill column, so ``column`` there was
            an opaque cleopatra error before it was named (review M19). The refusal must still happen on the
            unified path, and before the builder is reached.
        """
        scene = _RecordingScene()
        # `_points()` built above the block, leaving only the refused `_draw` call inside it — a fixture that
        # raised here would otherwise satisfy `pytest.raises` while `_draw` never ran (tree guard
        # `test_refusal_blocks.py`).
        points = _points()
        with pytest.raises(ValueError, match="fills polygons"):
            qp._draw(scene, points, "auto", column="fid")
        assert scene.calls == [], scene.calls


class TestTheUnknownBackendRefusal:
    """`quickmap` and `to_backend` take the same `backend=`, so they refuse an unknown one alike."""

    @pytest.mark.parametrize("name", ["nope", "", "Static", None, 3])
    def test_both_entry_points_refuse_in_the_same_words(self, name):
        """The two messages are one text, which names what was asked for and the four to choose from.

        Args:
            name: A `backend=` that is neither a canonical name nor an alias.
        """
        said = []
        for entry_point in (qp.quickmap, qp.to_backend):
            with pytest.raises(ValueError, match="unknown backend") as refusal:
                entry_point("never looked at", backend=name)
            said.append(str(refusal.value))
        wanted = (
            f"unknown backend {name!r}; choose 'static' (or 'matplotlib'), 'interactive' (HoloViz), "
            "'3d' (PyVista), or 'web' (MapLibre + deck.gl)"
        )
        assert said == [wanted, wanted], said

    @pytest.mark.parametrize("backend", sorted(qp.BACKEND_CAPABILITIES))
    def test_a_canonical_name_resolves_to_itself(self, backend):
        """Every backend the capability table lists is known under its own name.

        Args:
            backend: The canonical name.
        """
        assert qp._known_backend(backend) == backend

    @pytest.mark.parametrize(("alias", "backend"), sorted(qp.BACKEND_ALIASES.items()))
    def test_an_alias_resolves_to_the_backend_it_stands_for(self, alias, backend):
        """The engine's name reaches the backend that draws with it.

        Args:
            alias: The other name.
            backend: The canonical name it stands for.
        """
        assert qp._known_backend(alias) == backend

    def test_a_value_that_cannot_be_hashed_is_a_type_error(self):
        """A list of names is not looked up, so the message is the one Python gives for it."""
        with pytest.raises(TypeError, match="unhashable type: 'list'"):
            qp._known_backend(["static", "web"])


class TestOneKeySeam:
    """DE-24 invariant 3 — the four per-tier colour-key impls are reached through one seam, ``_add_key``.

    The four ``_quickmap_*`` builders used to each name their own key impl at their own call site. They now
    all go through ``_add_key(backend, scene, visible=)``, which dispatches on :data:`~digitalearth.api.
    _KEY_ADDERS`. Each impl stays per-tier; only the call point is shared.
    """

    def test_the_seam_maps_each_backend_to_its_own_key_impl(self):
        """``_KEY_ADDERS`` points each backend at its own tier's key impl, not another's.

        Test scenario:
            The seam is only correct if the table wires each backend to the impl that speaks that engine's
            key; a swapped entry would key a web map through matplotlib's colorbar. Asserted per entry by
            identity so a swap fails loudly.
        """
        assert qp._KEY_ADDERS["static"] is qp._add_static_key
        assert qp._KEY_ADDERS["interactive"] is qp._add_interactive_key
        assert qp._KEY_ADDERS["web"] is qp._add_web_legend
        assert qp._KEY_ADDERS["3d"] is qp._add_3d_key

    def test_every_dispatchable_backend_has_a_key_adder(self):
        """The seam covers exactly the backends ``quickmap`` dispatches to.

        Test scenario:
            The two tables are built independently — one from the key impls, one from the tier capability
            declarations — so a backend added to one and not the other would dispatch to a key adder that
            is not there (a ``KeyError`` inside ``_add_key``) or leave a backend unkeyed.
        """
        assert set(qp._KEY_ADDERS) == set(qp.BACKEND_CAPABILITIES), sorted(
            set(qp._KEY_ADDERS).symmetric_difference(qp.BACKEND_CAPABILITIES)
        )

    @pytest.mark.parametrize("backend", ["static", "interactive", "web", "3d"])
    def test_add_key_calls_the_backend_s_impl_carrying_the_flag(
        self, backend, monkeypatch
    ):
        """``_add_key`` invokes the table's impl for the backend, passing ``visible`` through.

        Args:
            backend: The backend whose key adder is exercised.
            monkeypatch: Swaps in a recording impl for that backend only.

        Test scenario:
            The seam has to reach the *named* backend's impl and carry the ``colorbar=`` decision as
            ``visible=``. Both are asserted — a seam that dropped the flag, or dispatched to a fixed impl,
            would go red here.
        """
        recorded = []

        def _spy(scene, *, visible):
            recorded.append((scene, visible))

        monkeypatch.setitem(qp._KEY_ADDERS, backend, _spy)
        sentinel = object()
        assert qp._add_key(backend, sentinel, visible=False) is None
        assert recorded == [(sentinel, False)], recorded


class _KeyedScene:
    """A 3-D scene stand-in that holds described layers and records which key was asked for."""

    def __init__(self, *layers):
        """Hold `layers` in draw order."""
        self._layers = {layer.id: layer for layer in layers}
        #: Each key asked for, as `(method, layer id, visible)`.
        self.asked = []

    @property
    def layer_ids(self):
        """The layer ids in draw order."""
        return list(self._layers)

    def get_layer(self, layer_id):
        """Return one layer's description."""
        return self._layers[layer_id]

    def colorbar(self, layer_id, *, visible):
        """Record a scalar bar request."""
        self.asked.append(("colorbar", layer_id, visible))

    def legend(self, layer_id, *, visible):
        """Record a keyed legend request."""
        self.asked.append(("legend", layer_id, visible))


class TestThe3DKeyDescribesTheLayerColouredByData:
    """`_add_3d_key` keys the topmost layer whose colour varies with the data, and no other."""

    @pytest.mark.parametrize(
        "flat",
        [Symbology(), Symbology.of(color="#ff0000")],
        ids=["no colour", "constant colour"],
    )
    def test_a_flat_layer_on_top_is_passed_over(self, flat):
        """A layer with no values to explain gives way to the coloured one beneath it.

        Args:
            flat: The style of the layer drawn last.
        """
        ramp = Encoding.by_field("color", "depth", scale=Scale.from_limits(0.0, 1.0))
        scene = _KeyedScene(
            LayerSpec("depth", "surface", symbology=Symbology.of(color=ramp)),
            LayerSpec("outline", "surface", symbology=flat),
        )
        qp._add_3d_key(scene, visible=True)
        assert scene.asked == [("colorbar", "depth", True)], scene.asked

    @pytest.mark.parametrize(
        "scale",
        [
            Scale.categorical(["clay", "sand"], ["#ff0000", "#0000ff"]),
            Scale.from_values([0.0, 2.0, 4.0, 10.0], scheme="equal_interval", k=3),
        ],
        ids=["categories", "classes"],
    )
    def test_a_scale_of_classes_gets_the_legend(self, scale):
        """This backend paints classes by their index, which a scalar bar would show in place of them.

        Args:
            scale: The scale of the colour.
        """
        soil = Encoding.by_field("color", "soil", scale=scale)
        scene = _KeyedScene(
            LayerSpec("soil", "surface", symbology=Symbology.of(color=soil))
        )
        qp._add_3d_key(scene, visible=True)
        assert scene.asked == [("legend", "soil", True)], scene.asked

    def test_the_topmost_of_two_coloured_layers_is_keyed(self):
        """The layer drawn last is the one the call added, and the flag goes with it."""
        coloured = [
            LayerSpec(
                name,
                "surface",
                symbology=Symbology.of(color=Encoding.by_field("color", name)),
            )
            for name in ("depth", "speed")
        ]
        scene = _KeyedScene(*coloured)
        qp._add_3d_key(scene, visible=False)
        assert scene.asked == [("colorbar", "speed", False)], scene.asked

    def test_a_scene_with_only_a_constant_colour_gets_no_key(self):
        """One colour for the whole layer leaves a key nothing to say, and that is not an error."""
        scene = _KeyedScene(
            LayerSpec("outline", "surface", symbology=Symbology.of(color="#ff0000"))
        )
        qp._add_3d_key(scene, visible=True)
        assert scene.asked == [], scene.asked


class TestOneBackendTable:
    """`quickmap` and `to_backend` read one table of backends, :data:`~digitalearth.api._BACKENDS`.

    A row names the backend's scene class, its `_quickmap_*` function, which arguments that function is
    handed, and the display CRS of a call that names none.
    """

    def test_the_table_lists_the_backends_the_capability_table_lists(self):
        """A backend in one table and not the other would pass the name check and then have no row."""
        assert set(qp._BACKENDS) == set(qp.BACKEND_CAPABILITIES), sorted(
            set(qp._BACKENDS).symmetric_difference(qp.BACKEND_CAPABILITIES)
        )

    @pytest.mark.parametrize(
        ("backend", "function"),
        [
            ("static", "_quickmap_matplotlib"),
            ("interactive", "_quickmap_interactive"),
            ("web", "_quickmap_web"),
            ("3d", "_quickmap_3d"),
        ],
    )
    def test_quickmap_calls_the_function_the_module_names(
        self, backend, function, mocker
    ):
        """Each backend reaches its own function, looked up on the module when `quickmap` is called.

        Args:
            backend: The backend asked for.
            function: The function that builds its scene.
            mocker: Replaces that function on the module.

        Test scenario:
            A row that held the function and called it directly would run the original here, and a swapped
            row would leave the replacement uncalled.
        """
        built = mocker.patch.object(qp, function, return_value=f"{backend} scene")
        assert qp.quickmap("data", backend=backend) == f"{backend} scene"
        assert built.call_args.args == ("data",), built.call_args

    @pytest.mark.parametrize(
        ("backend", "crs"),
        [("static", 3857), ("interactive", 3857), ("web", qp._UNSET), ("3d", None)],
    )
    def test_an_omitted_crs_is_the_backend_s_own(self, backend, crs, mocker):
        """The 2-D maps default to Web Mercator, 3-D to the data's CRS, and web leaves it to `WebMap`.

        Args:
            backend: The backend asked for.
            crs: What its function receives when the call names no `crs`.
            mocker: Replaces that function on the module.
        """
        built = mocker.patch.object(qp, qp._BACKENDS[backend].quickmap.__name__)
        qp.quickmap("data", backend=backend)
        assert built.call_args.kwargs["crs"] == crs, built.call_args

    def test_a_crs_of_none_is_handed_on_as_it_is(self, mocker):
        """`None` is a value the caller wrote, so it does not stand for the backend's own CRS.

        Args:
            mocker: Replaces the static function on the module.
        """
        built = mocker.patch.object(qp, "_quickmap_matplotlib")
        qp.quickmap("data", crs=None)
        assert built.call_args.kwargs["crs"] is None, built.call_args

    def test_a_function_the_module_does_not_name_is_called_as_it_is(self):
        """The look-up by name falls back to the function the row holds."""

        def _quickmap_elsewhere(data, **asked):
            """Stand in for a builder of another module."""

        row = qp._Backend(
            qp._static_scene_class, _quickmap_elsewhere, takes=(), crs=None
        )
        assert row.builder() is _quickmap_elsewhere

    @pytest.mark.parametrize(
        ("backend", "wanted"),
        [
            (
                "static",
                {
                    "kind": "auto",
                    "domain": None,
                    "basemap": False,
                    "coastlines": False,
                    "colorbar": True,
                },
            ),
            (
                "interactive",
                {
                    "kind": "auto",
                    "basemap": False,
                    "coastlines": False,
                    "colorbar": True,
                    "inline": None,
                },
            ),
            ("web", {"basemap": False, "colorbar": True, "inline": None}),
            (
                "3d",
                {
                    "domain": None,
                    "basemap": False,
                    "colorbar": True,
                    "off_screen": None,
                },
            ),
        ],
    )
    def test_a_call_that_names_nothing_hands_on_the_defaults(
        self, backend, wanted, mocker
    ):
        """Each function gets a value for everything it takes, and nothing it does not take.

        Args:
            backend: The backend asked for.
            wanted: What its function receives beside `crs`.
            mocker: Replaces that function on the module.

        Test scenario:
            `domain`, `coastlines` and `colorbar` are marked as not passed until the refusals have run. A
            mark that reached a backend would count as a request, because it is not `None` and not false.
        """
        built = mocker.patch.object(qp, qp._BACKENDS[backend].quickmap.__name__)
        qp.quickmap("data", backend=backend)
        handed_on = dict(built.call_args.kwargs)
        del handed_on["crs"]
        assert handed_on == {"scene_kw": None, **wanted}, handed_on

    @pytest.mark.parametrize(
        ("backend", "setting", "value"),
        [
            ("3d", "off_screen", True),
            ("web", "inline", "static"),
            ("interactive", "inline", "widget"),
        ],
    )
    def test_a_scene_setting_reaches_the_backend_that_has_it(
        self, backend, setting, value, mocker
    ):
        """`off_screen=` and `inline=` are in no capability row, so the table alone hands them on.

        Args:
            backend: The backend asked for.
            setting: The keyword of `quickmap`.
            value: What the caller gives for it.
            mocker: Replaces the function of the backend on the module.
        """
        built = mocker.patch.object(qp, qp._BACKENDS[backend].quickmap.__name__)
        qp.quickmap("data", backend=backend, **{setting: value})
        assert built.call_args.kwargs[setting] == value, built.call_args

    @pytest.mark.parametrize(
        ("backend", "module", "name"),
        [
            ("static", "digitalearth.static", "Map"),
            ("interactive", "digitalearth.interactive", "InteractiveMap"),
            ("web", "digitalearth.web", "WebMap"),
            ("3d", "digitalearth.three_d", "Scene3D"),
        ],
    )
    def test_each_row_imports_its_own_scene_class(self, backend, module, name):
        """`to_backend` replays a figure through this class, so a swapped row draws it on another backend.

        Args:
            backend: The backend asked for.
            module: The package of that backend, which imports without its engine.
            name: The scene class it exports.
        """
        wanted = getattr(importlib.import_module(module), name)
        assert qp._BACKENDS[backend].scene_class() is wanted

    @pytest.mark.parametrize("backend", sorted(qp.BACKEND_CAPABILITIES))
    def test_every_argument_a_backend_honours_is_handed_on(self, backend):
        """An argument the declaration honours and the row leaves out would be dropped in silence.

        Args:
            backend: The backend under test.

        Test scenario:
            `quickmap` refuses what a backend does not honour and hands on what its row lists, so an
            argument that is honoured and not listed is neither refused nor drawn.
        """
        handed_on = {"crs", *qp._BACKENDS[backend].takes}
        dropped = sorted(qp.BACKEND_CAPABILITIES[backend] - handed_on)
        assert dropped == [], f"backend={backend!r} honours {dropped} and drops them"

    @pytest.mark.parametrize("backend", sorted(qp.BACKEND_CAPABILITIES))
    def test_every_argument_handed_on_is_one_the_function_names(self, backend):
        """An argument the function does not name would pass through its `**kwargs` into a layer's styling.

        Args:
            backend: The backend under test.
        """
        row = qp._BACKENDS[backend]
        named = {
            name
            for name, parameter in inspect.signature(row.quickmap).parameters.items()
            if parameter.kind is inspect.Parameter.KEYWORD_ONLY
        }
        unnamed = sorted({"crs", "scene_kw", *row.takes} - named)
        assert unnamed == [], f"{row.quickmap.__name__} does not name {unnamed}"

    def test_reading_every_row_leaves_the_static_tier_unloaded(self):
        """A row holds a callable that imports its scene class, so only calling it loads the engine.

        Test scenario:
            In a fresh interpreter the whole table is read, arguments included, and the static tier is
            still not loaded; asking the static row for its class loads it.
        """
        completed = _run_fresh(
            """
            import sys

            import digitalearth.api as qp

            asked = dict.fromkeys(
                ("kind", "domain", "basemap", "coastlines", "colorbar", "off_screen", "inline"), None
            )
            for row in qp._BACKENDS.values():
                row.builder()
                row.arguments({"crs": qp._UNSET, **asked})
            assert "digitalearth.static" not in sys.modules, "reading the table loaded the tier"
            assert qp._BACKENDS["static"].scene_class().__name__ == "Map"
            assert "digitalearth.static" in sys.modules, "the class came from somewhere else"
            print("OK")
            """
        )
        assert completed.returncode == 0, completed.stderr
        assert completed.stdout.strip().endswith("OK"), completed.stdout


class TestLazyBackendMap:
    """The backend table defers its matplotlib row yet resolves eager rows and refuses unknown ones."""

    def test_eager_resolves_directly_and_a_lazy_row_builds_once(self):
        """An eager row returns its stored value; a lazy row runs its builder once and caches the result.

        Test scenario:
            The matplotlib row is the only deferred one, so this pins the class's contract on a fake table:
            the eager row needs no builder, and reading a lazy row twice must call its builder a single time
            (a rebuild on every read would re-import the matplotlib tier on every quickmap).
        """
        builds = []

        def _build():
            builds.append(1)
            return "L"

        table = qp._LazyBackendMap(eager={"e": "E"}, lazy={"l": _build})
        reads = [table["e"], table["l"], table["l"]]
        assert reads == ["E", "L", "L"], f"unexpected resolutions: {reads}"
        assert builds == [1], (
            f"the lazy builder must run once and cache, ran {len(builds)}x"
        )

    def test_an_unknown_backend_raises_keyerror_naming_it(self):
        """A key in neither the eager nor the lazy table raises KeyError, not a silently-built row.

        Test scenario:
            Membership and iteration name only the declared backends, so a read of anything else is a
            programming error the table surfaces rather than a row it fabricates.
        """
        table = qp._LazyBackendMap(eager={"e": "E"}, lazy={"l": lambda: "L"})
        with pytest.raises(KeyError, match="nope"):
            table["nope"]

    def test_the_deferred_matplotlib_row_honours_every_checked_keyword(self):
        """matplotlib, the full default tier, honours every keyword this module checks — a sanity invariant.

        Test scenario:
            Resolving the matplotlib row (loading matplotlib is fine in an ordinary test) shows it honours
            exactly the checked keywords. This is no longer load-bearing for
            :func:`~digitalearth.api._honoured_by`, which reads each tier's real row directly now (review
            L2); it is kept as a plain invariant — the default tier is the full one, so a change that dropped
            a keyword from it should surface as a decision made on purpose, not slip by.
        """
        resolved = set(qp.BACKEND_CAPABILITIES["static"])
        checked = set(qp._KEYWORD_CAPABILITIES)
        assert resolved == checked, sorted(resolved.symmetric_difference(checked))

    def test_honoured_by_reads_each_tiers_real_row_not_a_tautology(self, monkeypatch):
        """``_honoured_by`` names a backend iff that backend's own declaration honours the keyword (L2).

        Test scenario:
            The N3 helper named the deferred ``matplotlib`` tier from ``keyword in _KEYWORD_CAPABILITIES`` —
            true at every call site — so it named matplotlib for *any* checked keyword, whether or not
            matplotlib's declaration honoured it. Two keywords tell a real per-row read from that tautology:
            ``domain``, which the static tier honours (so it must be named), and a fabricated keyword mapped to a
            capability **no** tier declares (so no tier — matplotlib included — may be named). The tautology
            reddens the second assertion; a helper that simply stopped naming matplotlib reddens the first.
        """
        honours_domain = qp._honoured_by("domain")
        assert "'static'" in honours_domain, (
            f"the static tier honours domain, so it must be named: {honours_domain!r}"
        )

        monkeypatch.setitem(
            qp._KEYWORD_CAPABILITIES, "faketag", ("faketag_capability_no_tier_has",)
        )
        honours_faketag = qp._honoured_by("faketag")
        assert "static" not in honours_faketag, (
            "no tier declares faketag's capability, so matplotlib must not be named: "
            f"{honours_faketag!r}"
        )

    def test_the_lazy_cache_caches_by_identity_over_an_idempotent_builder(self):
        """The unsynchronized cache is safe because the builder is idempotent and the row is cached once —
        pinned as behaviour, not as docstring wording (review N1/N2).

        Test scenario:
            ``__getitem__`` fills ``_cache`` with an unguarded read-modify-write, which the class documents
            is safe because (1) the deferred builder is deterministic, so a race that ran it twice converges
            on an equal value, and (2) the row is cached, so after the first read no builder runs. Both are
            exercised as behaviour: the real ``matplotlib`` builder gives an equal row on two independent
            builds, and a model table returns the **same object** on every read while its builder runs once.
            A ``__getitem__`` changed to rebuild on every read — the "fix" the note warns a maintainer off —
            reddens the identity and the build-count assertions; a non-deterministic builder reddens the
            convergence one. The old test only checked the docstring wording and so pinned none of this.
        """
        # (1) Determinism / convergence: two independent builds of the real deferred row are equal. Built by
        # separate calls into separate names, so this is not a value-equals-itself assertion.
        first_row = qp._declared_row(qp._static_declaration())
        second_row = qp._declared_row(qp._static_declaration())
        assert first_row == second_row, (sorted(first_row), sorted(second_row))

        # (2) Caching by identity: a builder that yields a fresh-but-equal object each call, so identity —
        # not equality — tells a cached read apart from a rebuilt one.
        builds = []

        def _build():
            builds.append(1)
            return frozenset({"crs", "domain"})

        table = qp._LazyBackendMap(eager={"e": frozenset()}, lazy={"l": _build})
        once = table["l"]
        twice = table["l"]
        assert once is twice, (
            "a cached row must be the same object on every read, not rebuilt"
        )
        assert builds == [1], (
            f"the deferred builder must run once and cache, ran {len(builds)}x"
        )


class TestThe3DTierRefusesGeometryItCannotDraw:
    """backend='3d' names the families it has no builder for, before a VTK plotter is ever opened (DE-24)."""

    def test_a_mixed_collection_is_refused_by_type(self):
        """A geometrically-mixed collection is refused with a TypeError listing its geometry.

        Test scenario:
            The 2-D tiers draw a mixed collection as markers, but no 3-D builder takes one, so the shared
            decision names the family and this tier refuses it in its own words — and does so before
            Scene3D constructs a plotter, which is why the refusal is reachable without the 3-D engine.
        """
        data = _mixed()
        with pytest.raises(
            TypeError, match="needs a uniformly point, polygon, or raster"
        ) as refusal:
            qp._quickmap_3d(data)
        assert "['Point', 'Polygon']" in str(refusal.value), (
            f"the refusal should list the geometry types it got: {refusal.value}"
        )

    def test_the_refusal_names_line_input_among_what_this_tier_draws(self):
        """The refusal of a mixed collection lists uniformly line input beside the other three.

        Test scenario:
            A line collection used to be refused here together with a mixed one, so the message
            offered point, polygon and raster input only. Lines have a builder on this tier now;
            a caller who reads the refusal and splits the collection by geometry has to be told
            that the line part can be drawn, and by which builder.
        """
        data = _mixed()
        with pytest.raises(TypeError) as refusal:
            qp._quickmap_3d(data)
        assert "or uniformly line input (lines)" in str(refusal.value), (
            f"the refusal should offer the line builder too: {refusal.value}"
        )
