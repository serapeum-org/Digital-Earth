"""DX.1 (3-D half) — `quickplot(backend="3d")` dispatches to a :class:`Scene3D`.

Mirrors `tests/interactive/test_interactive_autostyle.py::TestQuickplotBackend` for the PyVista backend: a
raster becomes 3-D `terrain`, a point `FeatureCollection` a `point_cloud`, a polygon one
`extruded_polygons` and a line one `lines`; unknown backends raise. Gated on the `3d` extra (pyvista).
"""

import pytest

pv = pytest.importorskip("pyvista")

from pyramids.dataset import Dataset
from pyramids.feature import FeatureCollection

from digitalearth.static import Map


@pytest.fixture(autouse=True)
def _force_off_screen():
    """Render headless so ``Scene3D()`` (built inside quickplot) never opens a window."""
    prev = pv.OFF_SCREEN
    pv.OFF_SCREEN = True
    yield
    pv.OFF_SCREEN = prev


@pytest.fixture
def raster():
    """A small projected raster (EPSG:32618)."""
    return Dataset.read_file("examples/data/acc4000.tif")


class TestQuickplot3DBackend:
    """``quickplot(backend="3d")`` dispatch (DX.1, the 3-D half)."""

    def test_raster_returns_scene3d_terrain(self, raster):
        from digitalearth.api import quickplot
        from digitalearth.three_d import Scene3D

        out = quickplot(raster, backend="3d")
        assert isinstance(out, Scene3D), f"expected Scene3D, got {type(out)}"
        assert len(out.layers) == 1  # one terrain layer
        out.close()

    def test_a_crs_draws_the_scene_in_it(self, raster):
        """``quickmap(backend="3d", crs=4326)`` draws the scene in EPSG:4326, reprojecting the UTM raster (#291).

        Test scenario:
            ``crs=`` used to be refused for this backend. Now it is the scene's display CRS, so the terrain's x
            coordinates are longitudes.
        """
        from digitalearth.api import quickmap

        out = quickmap(raster, backend="3d", crs=4326)
        try:
            described = (out.display_crs, out.layers[0][0].bounds[0])
        finally:
            out.close()
        assert described[0] == 4326, described
        assert -76.0 < described[1] < -74.0, (
            f"the terrain starts at x={described[1]}, not a longitude"
        )

    def test_points_return_scene3d_point_cloud(self):
        from digitalearth.api import quickplot
        from digitalearth.three_d import Scene3D

        fc = FeatureCollection.read_file("examples/data/rhine_gauges.geojson")
        out = quickplot(fc, backend="3d")
        assert isinstance(out, Scene3D)
        assert len(out.layers) == 1
        out.close()

    def test_polygons_extrude_and_colour_by_column(self):
        from digitalearth.api import quickplot
        from digitalearth.three_d import Scene3D

        fc = FeatureCollection.read_file("examples/data/rhine_basin.geojson")
        out = quickplot(fc, backend="3d", column="scalerank", height=50_000.0)
        assert isinstance(out, Scene3D)
        assert len(out.layers) == 1
        out.close()

    def test_polygons_default_flat_height_no_column(self):
        """Polygons with neither ``column`` nor ``height`` extrude flat (height=1.0, column=None)."""
        from digitalearth.api import quickplot
        from digitalearth.three_d import Scene3D

        fc = FeatureCollection.read_file("examples/data/rhine_basin.geojson")
        out = quickplot(fc, backend="3d")
        assert isinstance(out, Scene3D)
        assert len(out.layers) == 1
        out.close()

    def test_flat_footprint_polygons_still_extrude(self):
        """A 2-D footprint FC keeps the ``extruded_polygons`` path — CM-3 must not hijack flat polygons."""
        from digitalearth.api import quickplot

        fc = FeatureCollection.read_file("examples/data/rhine_basin.geojson")
        out = quickplot(fc, backend="3d")
        try:
            assert out.layer_ids[0].startswith("extrusion"), out.layer_ids
        finally:
            out.close()

    def test_polygon_z_city_model_draws_as_buildings(self):
        """A ``Polygon Z`` semantic FC is drawn by ``buildings()`` (real roofs), not re-extruded (CM-3)."""
        import geopandas as gpd
        from shapely.geometry import Polygon

        from digitalearth.api import quickplot
        from digitalearth.three_d import Scene3D

        fc = FeatureCollection(
            gpd.GeoDataFrame(
                {"surface_type": ["WallSurface", "RoofSurface"]},
                geometry=[
                    Polygon([(0, 0, 0), (4, 0, 0), (4, 0, 3), (0, 0, 3)]),
                    Polygon([(0, 0, 3), (4, 0, 3), (2, 0, 5)]),
                ],
            )
        )
        out = quickplot(fc, backend="3d")
        try:
            assert isinstance(out, Scene3D)
            assert out.layer_ids[0].startswith("buildings"), out.layer_ids
        finally:
            out.close()

    def test_lines_are_drawn_as_a_lines_layer(self):
        """A line `FeatureCollection` reaches the scene's `lines` builder rather than being refused."""
        from digitalearth.api import quickplot

        fc = FeatureCollection.read_file("examples/data/rhine_river_centerline.geojson")
        out = quickplot(fc, backend="3d")
        try:
            kinds = [out.get_layer(layer_id).kind for layer_id in out.layer_ids]
        finally:
            out.close()
        assert kinds == ["lines"], f"the river was drawn as {kinds}"

    def test_unknown_backend_message_lists_3d(self, raster):
        from digitalearth.api import quickplot

        with pytest.raises(ValueError, match="3d"):
            quickplot(raster, backend="webgl")

    def test_matplotlib_default_still_returns_static_map(self, raster):
        from digitalearth.api import quickplot

        out = quickplot(raster, crs=raster.epsg)
        assert isinstance(out, Map), "default backend must remain the static Map"

    def test_colorbar_false_builds_without_error(self, raster):
        from digitalearth.api import quickplot
        from digitalearth.three_d import Scene3D

        out = quickplot(raster, backend="3d", colorbar=False)
        assert isinstance(out, Scene3D)
        assert len(out.layers) == 1
        out.close()

    def test_colorbar_false_on_points_builds(self):
        """colorbar=False builds a cloud with no colour key, and no error where there is none to take off.

        Test scenario:
            This used to read "forwards show_scalar_bar=False into the point-cloud (add_points) path" — the
            flag reached PyVista as a keyword on the builder. It now routes through the tier's own
            `colorbar`/`legend` (order 24), and this cloud is given no ``column``, so nothing on it is
            coloured by data: the flag must leave the scene unkeyed rather than raise, exactly as
            ``colorbar=True`` would. `tests/three_d/test_guides3d.py` holds what the flag does when there
            *is* a key.

            "Unkeyed" was the claim and the body asserted only the type and the layer count, so the
            sentence was carried by nothing (review L9). It is asserted now, in both readings it has — no
            bar in the picture and no guide in the record — which makes this the point-cloud counterpart of
            `test_guides3d.py::…::test_a_layer_with_no_key_is_neither_keyed_nor_an_error`, whose subject is
            a flat-coloured raster.
        """
        from digitalearth.api import quickplot
        from digitalearth.three_d import Scene3D

        fc = FeatureCollection.read_file("examples/data/rhine_gauges.geojson")
        out = quickplot(fc, backend="3d", colorbar=False)
        try:
            layers = len(out.layers)
            drawn = list(out.plotter.scalar_bars.keys())
            guide = out.get_layer(out.layer_ids[0]).symbology.guide()
        finally:
            out.close()
        assert isinstance(out, Scene3D)
        assert layers == 1
        assert (drawn, guide) == ([], None), (
            f"a cloud given no column has nothing to explain, so it must carry no bar and no guide; got "
            f"bars {drawn} and guide {guide}"
        )

    def test_empty_featurecollection_raises_valueerror(self):
        from digitalearth.api import quickplot

        empty = FeatureCollection.read_file("examples/data/rhine_gauges.geojson").iloc[
            :0
        ]
        with pytest.raises(ValueError, match="empty FeatureCollection"):
            quickplot(empty, backend="3d")

    def test_non_vector_input_raises_typeerror(self):
        from digitalearth.api import quickplot

        with pytest.raises(TypeError, match="cannot draw"):
            quickplot(123, backend="3d")

    def test_mixed_geometry_raises_clear_message(self):
        """Mixed point+polygon input raises the general message, not the misleading 'line geometries' one (N1)."""
        import pandas as pd

        from digitalearth.api import quickplot

        pts = FeatureCollection.read_file("examples/data/rhine_gauges.geojson").iloc[:2]
        poly = FeatureCollection.read_file("examples/data/rhine_basin.geojson").iloc[:1]
        mixed = pd.concat([pts, poly])
        with pytest.raises(TypeError, match="uniformly point, polygon, or raster"):
            quickplot(mixed, backend="3d")

    def test_null_geometry_rows_are_dropped_and_the_rest_render(
        self, square_polygons, make_feature_collection
    ):
        """A polygon FC with a null-geometry row extrudes its real polygons, not a ``TypeError`` (#624).

        Args:
            square_polygons: Two disjoint square polygons.
            make_feature_collection: Factory building a FeatureCollection from a geometry list.

        Test scenario:
            ``geom_type`` on a null geometry is ``None``/``NaN``, which put the collection in the "mixed"
            family — and ``_quickmap_3d`` then crashed building its own rejection message
            (``sorted()`` over a mix of null and strings: ``'<' not supported between ...``). The null row
            is now dropped before classification, so two polygons plus one null read as polygons and
            extrude into one layer.
        """
        from digitalearth.api import quickplot
        from digitalearth.three_d import Scene3D

        poly_a, poly_b = square_polygons
        out = quickplot(make_feature_collection([poly_a, poly_b, None]), backend="3d")
        try:
            assert isinstance(out, Scene3D), f"expected Scene3D, got {type(out)}"
            assert len(out.layers) == 1, out.layer_ids
            assert out.layer_ids[0].startswith("extrusion"), out.layer_ids
        finally:
            out.close()

    def test_an_all_null_featurecollection_is_rejected_as_empty(
        self, make_feature_collection
    ):
        """When every row is null there is nothing left to draw → the clear "empty" refusal, not a crash.

        Args:
            make_feature_collection: Factory building a FeatureCollection from a geometry list.

        Test scenario:
            Dropping the null rows empties the collection, and ``_input_kind`` already rejects an empty
            ``FeatureCollection`` with a message that says nothing can be drawn — far better than the
            downstream ``TypeError`` the null rows used to cause.
        """
        from digitalearth.api import quickplot

        fc = make_feature_collection([None])
        with pytest.raises(ValueError, match="empty FeatureCollection"):
            quickplot(fc, backend="3d")

    def test_a_null_row_in_the_middle_leaves_a_non_contiguous_index_and_still_renders(
        self, square_polygons, make_feature_collection
    ):
        """Dropping a middle row leaves a gap in the index (``[0, 2]``); the extrusion path must not assume 0..n.

        Args:
            square_polygons: Two disjoint square polygons.
            make_feature_collection: Factory building a FeatureCollection from a geometry list.

        Test scenario:
            The other null tests put the null row last, so the surviving index stays ``[0, 1]`` — contiguous —
            and never exercises what happens when ``data[~missing]`` leaves a hole. With the null in the
            middle the filtered index is ``[0, 2]``; this pins that the builder indexes by mask/label, not by
            a positional ``range(len)``, so two polygons still extrude (#624).
        """
        from digitalearth.api import quickplot
        from digitalearth.three_d import Scene3D

        poly_a, poly_b = square_polygons
        fc = make_feature_collection(
            [poly_a, None, poly_b], {"name": ["A", "B", "C"], "val": [1.0, 2.0, 3.0]}
        )
        out = quickplot(fc, backend="3d", column="val")
        try:
            assert isinstance(out, Scene3D), f"expected Scene3D, got {type(out)}"
            assert out.layer_ids[0].startswith("extrusion"), out.layer_ids
        finally:
            out.close()

    def test_empty_geometry_rows_are_dropped_like_null_ones(
        self, square_polygons, make_feature_collection
    ):
        """An empty geometry (``POLYGON EMPTY``) has nothing to extrude and is skipped, like a null row (#624).

        Args:
            square_polygons: Two disjoint square polygons (only the first is used).
            make_feature_collection: Factory building a FeatureCollection from a geometry list.

        Test scenario:
            An empty geometry is not null — ``geom_type`` is ``"Polygon"`` and ``isna()`` is ``False`` — so a
            null-only filter left it in, and the 3-D extrusion path crashed on it with
            ``TypeError: Indices must be either a mask or an integer array-like``. Dropping undrawable rows
            (null *or* empty) removes it, so the one real polygon still extrudes.
        """
        from shapely import wkt

        from digitalearth.api import quickplot
        from digitalearth.three_d import Scene3D

        poly_a, _ = square_polygons
        fc = make_feature_collection([poly_a, wkt.loads("POLYGON EMPTY")])
        out = quickplot(fc, backend="3d")
        try:
            assert isinstance(out, Scene3D), f"expected Scene3D, got {type(out)}"
            assert out.layer_ids[0].startswith("extrusion"), out.layer_ids
        finally:
            out.close()

    def test_a_scene_setting_reaches_the_constructor(self, raster, mocker):
        """`scene_kw` reaches `Scene3D`, which no routing allowlist ever covered.

        Args:
            raster: The projected raster fixture.
            mocker: pytest-mock fixture, used to stub the builder and spy the constructor.

        Test scenario:
            Two reverted designs carried a per-tier list of routable names and had no entry for this
            tier, so none of its constructor options was reachable at all. A namespace needs no
            entry. `window_size` is the setting asserted on because `Scene3D` exposes no `crs`
            attribute to read back.
        """
        from digitalearth.api import quickmap
        from digitalearth.three_d import Scene3D

        mocker.patch.object(Scene3D, "terrain")
        spy = mocker.patch.object(
            Scene3D, "__init__", autospec=True, side_effect=Scene3D.__init__
        )

        quickmap(raster, backend="3d", band=1, scene_kw={"window_size": (400, 300)})

        assert spy.call_args.kwargs.get("window_size") == (400, 300), (
            f"scene_kw must reach the Scene3D constructor, got {spy.call_args.kwargs!r}"
        )
