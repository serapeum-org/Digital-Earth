"""Unstructured UGRID and curvilinear grids on the 3-D sphere (geovista Transform.from_unstructured/from_2d).

Two ways to drape a non-rectilinear field on the globe, both the one `globe_mesh` drawn kind:
`globe_mesh(mesh)` wraps a pyramids UGRID `Mesh2d` (nodes + fan-triangle connectivity, reprojected to EPSG:4326
through pyramids) with `geovista.Transform.from_unstructured`; `globe_curvilinear(lon2d, lat2d, field)` wraps a
2-D coordinate grid with `geovista.Transform.from_2d` (explicit 2-D arrays — a curvilinear Dataset source awaits
pyramids-core#1857). Both return a plain `PolyData` on the plain plotter (no GeoPlotter). Headless; needs the
`3d` extra (geovista).
"""

# ruff: noqa: E402
import numpy as np
import pytest

pytest.importorskip("geovista")

from digitalearth.three_d import Scene3D
from digitalearth.three_d.builders.globe import _mesh_lonlat


@pytest.fixture
def scene():
    """Yield an off-screen scene, closed on the way out.

    Yields:
        A fresh scene to drape meshes onto.
    """
    built = Scene3D(off_screen=True)
    yield built
    built.close()


class TestGlobeUnstructured:
    """`globe_mesh` drapes a UGRID mesh on the sphere via from_unstructured."""

    def test_a_ugrid_mesh_is_draped_as_globe_mesh(self, scene, ugrid_mesh):
        """A pyramids `Mesh2d` drapes on the sphere as a `globe_mesh` layer with its own cells (GV1).

        Args:
            scene: The scene under test.
            ugrid_mesh: The two-face UGRID mesh factory (lon/lat-range nodes, no CRS → used as lon/lat).

        Test scenario:
            The two-face fixture mesh comes back as a `globe_mesh` layer whose PolyData carries the mesh's
            triangulated cells (3 fan-triangles) wrapped onto the sphere.
        """
        scene.globe_mesh(ugrid_mesh("node").mesh, name="ug")
        assert scene.get_layer("ug").kind == "globe_mesh", scene.get_layer("ug").kind
        assert scene.renderer.drawn["ug"][0].n_cells == 3, scene.renderer.drawn["ug"][
            0
        ].n_cells

    def test_a_ugrid_mesh_can_be_coloured_by_node_values(self, scene, ugrid_mesh):
        """Per-node values colour the draped UGRID mesh (GV1).

        Args:
            scene: The scene under test.
            ugrid_mesh: The two-face UGRID mesh factory.
        """
        mesh = ugrid_mesh("node").mesh
        values = np.arange(float(len(mesh.node_x)))
        scene.globe_mesh(mesh, values=values, name="ug")
        assert scene.renderer.drawn["ug"][0].active_scalars is not None, (
            "coloured UGRID mesh carries no scalar"
        )

    def test_a_projected_ugrid_mesh_is_reprojected_to_lon_lat(self, scene, ugrid_mesh):
        """``source_crs`` reprojects a projected mesh's nodes to lon/lat through pyramids (GV1).

        Args:
            scene: The scene under test.
            ugrid_mesh: The two-face UGRID mesh factory.

        Test scenario:
            The bare ``Mesh2d`` carries no CRS (a ``MeshDataset`` keeps it on the wrapper), so ``source_crs``
            names it: EPSG:3857 metre nodes are reprojected to EPSG:4326 before geovista wraps them onto the
            sphere. It still drapes its 3 triangles.
        """
        scene.globe_mesh(ugrid_mesh("node").mesh, source_crs="EPSG:3857", name="ug")
        assert scene.renderer.drawn["ug"][0].n_cells == 3, scene.renderer.drawn["ug"][
            0
        ].n_cells

    def test_source_crs_reprojects_web_mercator_metres_to_degrees(self, ugrid_mesh):
        """`source_crs` makes `_mesh_lonlat` return the nodes' true lon/lat, not the raw metres (GV1).

        Args:
            ugrid_mesh: The two-face UGRID mesh factory (``node_x`` overrides the node x coordinates).

        Test scenario:
            A node at EPSG:3857 x≈1 113 194.9 m is lon=10° at the equator. `_mesh_lonlat(mesh,
            source_crs="EPSG:3857")` must hand back ~10°, proving the reprojection ran — unlike the drawn
            cell count, which is unchanged whether the nodes were reprojected, left as metres, or swapped.
        """
        x10 = 1113194.9079327357
        mesh = ugrid_mesh("node", node_x=[0.0, x10, x10, 0.0, 2.0 * x10]).mesh
        lon, lat = _mesh_lonlat(mesh, source_crs="EPSG:3857")
        assert lon[1] == pytest.approx(10.0, abs=0.01), lon[1]
        assert lat[0] == pytest.approx(0.0, abs=0.01), lat[0]

    def test_globe_mesh_draws_on_an_already_geographic_scene(self, scene, ugrid_mesh):
        """When the scene is already EPSG:4326, the mesh draws without re-adopting the CRS (GV1).

        Args:
            scene: The scene under test.
            ugrid_mesh: The two-face UGRID mesh factory.
        """
        scene.display_crs = "EPSG:4326"
        scene.globe_mesh(ugrid_mesh("node").mesh, name="ug")
        assert scene.renderer.drawn["ug"][0].n_cells == 3, scene.renderer.drawn["ug"][
            0
        ].n_cells

    def test_globe_mesh_refuses_a_non_geographic_scene(self, scene, ugrid_mesh):
        """A UGRID mesh needs an EPSG:4326 sphere, so a scene already in another CRS is refused (GV1).

        Args:
            scene: The scene under test.
            ugrid_mesh: The two-face UGRID mesh factory.
        """
        mesh = ugrid_mesh("node").mesh
        scene.display_crs = "EPSG:3857"
        with pytest.raises(ValueError, match="globe_mesh"):
            scene.globe_mesh(mesh)


class TestGlobeCurvilinear:
    """`globe_curvilinear` drapes a 2-D coordinate grid on the sphere via from_2d."""

    def test_a_curvilinear_grid_is_draped_as_globe_mesh(self, scene):
        """Explicit 2-D lon/lat arrays drape as a `globe_mesh` layer via from_2d (GV3).

        Args:
            scene: The scene under test.

        Test scenario:
            A 5x4 curvilinear lon/lat grid with a matching field draws a `globe_mesh` layer whose cell count
            is the grid's (4x3 = 12 quad cells).
        """
        lon = np.linspace(-40.0, 40.0, 5)
        lat = np.linspace(-20.0, 20.0, 4)
        lon2d, lat2d = np.meshgrid(lon, lat)
        field = lon2d + lat2d
        scene.globe_curvilinear(lon2d, lat2d, field, name="cv")
        assert scene.get_layer("cv").kind == "globe_mesh", scene.get_layer("cv").kind
        assert scene.renderer.drawn["cv"][0].n_cells == 12, scene.renderer.drawn["cv"][
            0
        ].n_cells

    def test_mismatched_curvilinear_shapes_are_refused(self, scene):
        """`lon2d`, `lat2d` and `field` must share a shape, else the grid is refused (GV3).

        Args:
            scene: The scene under test.
        """
        lon2d = np.zeros((4, 5))
        lat2d = np.zeros((4, 5))
        field = np.zeros((4, 6))
        with pytest.raises(ValueError, match="globe_curvilinear"):
            scene.globe_curvilinear(lon2d, lat2d, field)
