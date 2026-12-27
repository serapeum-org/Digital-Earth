"""DI.6 — unstructured meshes, hexbin & 2-D KDE (trimesh / hexbin / kde, recipe I7).

Element-type, connectivity-source and aggregation assertions. Runs in the ``interactive`` pixi env;
every test ``importorskip``s geoviews.
"""

import numpy as np
import pytest

from digitalearth.interactive import InteractiveMap

hv = pytest.importorskip("holoviews")
gv = pytest.importorskip("geoviews")

rng = np.random.default_rng(7)


@pytest.fixture
def m() -> InteractiveMap:
    """A fresh Web-Mercator map for each test."""
    return InteractiveMap()


@pytest.fixture
def point_fc():
    """A scattered point FeatureCollection (EPSG:32618, numeric 'fid')."""
    from pyramids.feature import FeatureCollection

    return FeatureCollection.read_file("tests/data/points.geojson")


class _FakeMesh:
    """A minimal UGRID-mesh duck type exposing node coords + fan triangles (like pyramids Mesh2d)."""

    def __init__(self):
        self.node_x = np.array([0.0, 1.0, 0.0, 1.0])
        self.node_y = np.array([0.0, 0.0, 1.0, 1.0])
        self.fan_triangles = np.array([[0, 1, 2], [1, 3, 2]])


class TestTrimesh:
    """``trimesh`` — UGRID connectivity or local Delaunay of scattered points."""

    def test_scattered_points_delaunay(self, m, point_fc):
        m.trimesh(point_fc, value_column="fid")
        assert isinstance(m.layers[0], gv.TriMesh), f"got {type(m.layers[0])}"
        assert len(m.layers[0].nodes) > 0, "the triangulated nodes must be populated"

    def test_ugrid_mesh_uses_supplied_connectivity(self, m):
        """A UGRID mesh (node_x/node_y/fan_triangles) is used directly, no triangulation."""
        m.trimesh(_FakeMesh())
        trimesh = m.layers[0]
        assert isinstance(trimesh, gv.TriMesh)
        assert len(trimesh.nodes) == 4, "the four mesh nodes must be carried through"

    def test_auto_rasterize_above_threshold(self, m, point_fc):
        m.trimesh(point_fc, value_column="fid", big_data_threshold=1)
        assert isinstance(m.layers[0], hv.DynamicMap), (
            "above the face threshold the mesh must rasterize to an image"
        )

    def test_forced_no_rasterize_keeps_trimesh(self, m, point_fc):
        m.trimesh(point_fc, value_column="fid", rasterize=False)
        assert isinstance(m.layers[0], gv.TriMesh)

    def test_scattered_without_value_column(self, m, point_fc):
        """Delaunay of bare points (no value column) still builds a TriMesh."""
        m.trimesh(point_fc, rasterize=False)
        assert isinstance(m.layers[0], gv.TriMesh)

    def test_a_null_geometry_is_dropped_rather_than_raising(self, m):
        """A frame with one `null` geometry among points still triangulates.

        `main` read `.x` off the series (NaN for a missing geometry) and the finite mask dropped the row.
        Routing it through `PointArrays.from_features(..., centroids=False)` classified the frame as "not
        all points" — a null's `geom_type` is NaN — and raised, turning a drawn mesh into an exception on an
        ordinary GeoJSON feature. This tier is skipped entirely by the `dev` environment, so nothing else
        here would have caught it.
        """
        import geopandas as gpd
        from shapely.geometry import Point

        gdf = gpd.GeoDataFrame(
            {"v": [1.0, 2.0, 3.0, 4.0]},
            geometry=[Point(0, 0), None, Point(2, 2), Point(0, 2)],
            crs="EPSG:3857",
        )
        m.trimesh(gdf, value_column="v", rasterize=False)
        assert isinstance(m.layers[0], gv.TriMesh), f"got {type(m.layers[0])}"
        assert len(m.layers[0].nodes) == 3, (
            "the null row is dropped by the finite mask and the other three are triangulated"
        )


class TestAMeshIsBuiltOnce:
    """The builder needs the face count to route; the drawer needs the mesh. One build serves both."""

    @pytest.mark.parametrize("source", ["points", "ugrid"])
    def test_one_trimesh_call_builds_its_mesh_once(self, source, point_fc, monkeypatch):
        """Triangulating the same points twice is the cost the auto-routing was there to avoid.

        Args:
            source: Scattered points, triangulated locally, or a UGRID mesh with its own connectivity.
            point_fc: The point fixture.
            monkeypatch: Used to count calls to the mesh builder.

        Test scenario:
            The builder built the mesh to count its faces, and the drawer built it again from the same
            data to draw it — a second reprojection and Delaunay triangulation for every mesh under the
            big-data cutoff (review M8).
        """
        builds = []
        real = InteractiveMap._mesh_source

        def counting(self, data, shading):
            """Count the call and build as the tier would.

            Args:
                self: The map.
                data: The mesh source.
                shading: What the mesh is coloured by.

            Returns:
                What the real builder returns.
            """
            builds.append(shading)
            return real(self, data, shading)

        monkeypatch.setattr(InteractiveMap, "_mesh_source", counting)
        interactive_map = InteractiveMap()
        try:
            if source == "points":
                interactive_map.trimesh(point_fc, value_column="fid")
            else:
                interactive_map.trimesh(_FakeMesh())
            assert isinstance(interactive_map.layers[0], gv.TriMesh), "not drawn"
            assert len(builds) == 1, f"the mesh was built {len(builds)} times"
        finally:
            interactive_map.close()

    def test_the_drawer_still_builds_a_mesh_from_the_description_alone(self, point_fc):
        """Handing the builder's mesh to the drawer must not make the drawer depend on it.

        Args:
            point_fc: The point fixture.

        Test scenario:
            A figure is redrawn from its description — by the renderer, or on another map — with no builder
            call in flight, so the drawer has to build the mesh itself.
        """
        interactive_map = InteractiveMap().trimesh(point_fc, value_column="fid")
        try:
            layer_id = interactive_map.layer_ids[0]
            redrawn = interactive_map._renderer.draw_layer(
                interactive_map.figure_spec, layer_id
            )
            assert len(redrawn.element.nodes) == len(interactive_map.layers[0].nodes)
        finally:
            interactive_map.close()


class TestHexbin:
    """``hexbin`` — equal-area hex density binning."""

    @pytest.fixture
    def cloud(self):
        import geopandas as gpd

        x = rng.uniform(-9e6, -8e6, 2_000)
        y = rng.uniform(4e6, 5e6, 2_000)
        return gpd.GeoDataFrame(
            {"v": rng.normal(0, 1, 2_000)},
            geometry=gpd.points_from_xy(x, y),
            crs="EPSG:3857",
        )

    def test_registers_hextiles(self, m, cloud):
        m.hexbin(cloud)
        assert isinstance(m.layers[0], gv.HexTiles), f"got {type(m.layers[0])}"

    def test_gridsize_and_aggregator_recorded(self, m, cloud):
        import numpy as np

        m.hexbin(cloud, gridsize=40, aggregator="mean", column="v")
        plot = hv.Store.lookup_options("bokeh", m.layers[0], "plot").kwargs
        assert plot["gridsize"] == 40, f"gridsize not recorded: {plot.get('gridsize')}"
        assert plot["aggregator"] is np.mean, (
            "aggregator must be the numpy reducer HexTiles expects"
        )

    def test_count_uses_np_size_reducer(self, m, cloud):
        """The default 'count' aggregator maps to ``np.size`` (what HexTiles needs for counting)."""
        import numpy as np

        m.hexbin(cloud)
        plot = hv.Store.lookup_options("bokeh", m.layers[0], "plot").kwargs
        assert plot["aggregator"] is np.size, (
            "count must map to np.size, not the string 'count'"
        )

    def test_mpl_render_smoke(self, m, cloud, tmp_path):
        out = tmp_path / "hex.png"
        m.hexbin(cloud).save(str(out))
        assert out.exists() and out.stat().st_size > 0

    def test_bokeh_render_count(self, m, cloud):
        """Count hexbin must render under the *bokeh* backend (the .save smoke test uses matplotlib)."""
        hv.renderer("bokeh").get_plot(m.hexbin(cloud).render())

    def test_bokeh_render_value(self, m, cloud):
        """Value-aggregated hexbin must also render under bokeh (geometry projected from x/y arrays)."""
        hv.renderer("bokeh").get_plot(
            m.hexbin(cloud, column="v", aggregator="mean").render()
        )


class TestKde:
    """``kde`` — 2-D kernel density of point positions."""

    def test_registers_bivariate(self, m, point_fc):
        m.kde(point_fc)
        assert isinstance(m.layers[0], hv.Bivariate), f"got {type(m.layers[0])}"

    def test_filled_toggle_recorded(self, m, point_fc):
        m.kde(point_fc, filled=False)
        plot = hv.Store.lookup_options("bokeh", m.layers[0], "plot").kwargs
        assert plot["filled"] is False

    def test_the_grid_fits_the_points(self, m):
        """The density is computed close around the points, not thousands of kilometres past them.

        The engine measures how far to reach from both coordinates together, and a map's two are millions of
        metres apart.
        """
        birds = _birds()
        assert _corners(m.kde(birds)) > 0.8 * _corners(
            InteractiveMap().kde(birds, cut=0.01)
        )

    def test_the_outermost_shape_lies_close_to_the_points(self, m):
        """No shape reaches more than a tenth of a degree past the points."""
        birds = _birds()
        figure = hv.render(m.kde(birds).render())
        west, south, east, north = birds.to_crs(3857).total_bounds
        tenth = 0.1 * 111_320 / np.cos(np.deg2rad(49.4))
        xs, ys = _rings(figure, "xs"), _rings(figure, "ys")
        assert xs.min() > west - tenth and xs.max() < east + tenth
        assert ys.min() > south - tenth and ys.max() < north + tenth

    def test_a_reach_the_caller_gives_is_used(self, m, point_fc):
        """`cut=` from the caller is passed on as it is."""
        m.kde(point_fc, cut=0.5)
        plot = hv.Store.lookup_options("bokeh", m.layers[0], "plot").kwargs
        assert plot["cut"] == 0.5


def _birds():
    """The bird sightings around Heidelberg: two coordinates far from each other, close together on each."""
    import geopandas as gpd

    return gpd.read_file("examples/data/heidelberg_birds_2023.geojson")


def _rings(figure, name) -> np.ndarray:
    """One coordinate of every corner of the shapes in a figure."""
    from bokeh.models import ColumnDataSource

    data = next(
        source.data
        for source in figure.select({"type": ColumnDataSource})
        if "xs" in source.data
    )
    return np.concatenate(
        [np.ravel(ring) for shape in data[name] for part in shape for ring in part]
    )


def _corners(drawn) -> int:
    """How many corners the shapes of a drawn density have."""
    return len(_rings(hv.render(drawn.render()), "xs"))


class TestQuickmapRoutesAMeshHere:
    """#544 — quickmap(mesh, backend="interactive") reaches InteractiveMap.trimesh."""

    def test_a_meshdataset_is_drawn_as_a_trimesh(self, ugrid_mesh):
        """A MeshDataset on backend='interactive' is drawn as a TriMesh, with its values.

        Test scenario:
            The renderer and the declared 'mesh' kind already existed; #544 is the routing. quickmap must
            hand the MeshDataset over and build a gv.TriMesh, rather
            than being refused by the mesh gate as it was before the gate became capability-derived.
        """
        import digitalearth

        scene = digitalearth.quickmap(ugrid_mesh("face"), backend="interactive")
        assert isinstance(scene, InteractiveMap)
        assert isinstance(scene.layers[0], gv.TriMesh), f"got {type(scene.layers[0])}"

    def test_a_bad_kind_on_a_mesh_is_refused(self, ugrid_mesh):
        """Only 'auto'/'trimesh' render a mesh here; another kind is refused by name, not drawn wrong."""
        import digitalearth

        mesh = ugrid_mesh("face")
        with pytest.raises(ValueError, match="not a renderer for a mesh"):
            digitalearth.quickmap(mesh, backend="interactive", kind="contourf")

    def test_ds_plot_routes_through_the_pyramids_seam(self, ugrid_mesh):
        """DoD #544: ds.plot(variable, backend="interactive") reaches trimesh end-to-end.

        Test scenario:
            pyramids' MeshDataset.plot forwards backend= to digitalearth.quickmap, with no digitalearth
            import by the caller. With the gate derived and the interactive branch routed, a mesh plotted
            this way must build an InteractiveMap TriMesh rather than be refused.
        """
        mesh = ugrid_mesh("face")
        scene = mesh.glyph.plot("depth", backend="interactive")
        assert isinstance(scene, InteractiveMap)
        assert isinstance(scene.layers[0], gv.TriMesh), f"got {type(scene.layers[0])}"
