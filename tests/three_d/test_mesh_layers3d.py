"""Contour lines on an unstructured mesh, and models from other VTK programs."""

import numpy as np
import pytest

from digitalearth.three_d import Scene3D

pv = pytest.importorskip("pyvista")


@pytest.fixture
def scene():
    """Yield an off-screen scene."""
    with Scene3D(off_screen=True, window_size=(200, 200)) as built:
        yield built


class TestContoursOnAMesh:
    """`contours()` of an unstructured mesh."""

    @pytest.fixture
    def mesh(self):
        """Return a mesh of 16 triangles rising to the east."""
        from pyramids.netcdf.ugrid.connectivity import Connectivity
        from pyramids.netcdf.ugrid.mesh import Mesh2d

        x, y = (v.ravel().astype(float) for v in np.meshgrid(range(5), range(3)))
        faces = [
            [r * 5 + c, r * 5 + c + 1, r * 5 + c + 6, r * 5 + c + 5]
            for r in range(2)
            for c in range(4)
        ]
        return Mesh2d(
            node_x=x,
            node_y=y,
            face_node_connectivity=Connectivity(
                data=np.array(faces),
                fill_value=-1,
                cf_role="face_node_connectivity",
                original_start_index=0,
            ),
        )

    def test_from_values_at_its_nodes(self, scene, mesh):
        """Lines across the slope, at their own height."""
        scene.contours(
            mesh, values=mesh.node_x * 10, levels=[5, 25], offset=0, name="c"
        )
        points = scene.mesh_of("c").points
        assert set(np.round(points[:, 2], 3)) == {5, 25}
        assert np.allclose(points[:, 0] * 10, points[:, 2])

    def test_from_values_on_its_faces(self, scene, mesh):
        """One per triangle, taken to the nodes first."""
        values = np.repeat([0.0, 1, 2, 3, 0, 1, 2, 3], 2)
        scene.contours(mesh, values=values, location="face", levels=[1.0], name="c")
        assert np.allclose(scene.mesh_of("c").points[:, 0], 1.5)

    def test_laid_on_the_mesh(self, scene, mesh):
        """One quantity on the relief of another."""
        scene.trimesh(mesh, node_z=np.full(15, 7.0), name="bed")
        scene.contours(
            mesh, values=mesh.node_x, levels=[2.5], drape=True, offset=0, name="c"
        )
        assert np.allclose(scene.mesh_of("c").points[:, 2], 7)

    def test_the_heights_are_not_in_freed_memory(self, scene, mesh, monkeypatch):
        """PyVista shares the memory of an array that is put under another name, and frees it with the first one.

        The copies are kept here, so that a failure is a failure and not a crash.
        """
        from pyvista.core import datasetattributes

        shared, original = [], datasetattributes.copy_vtk_array

        def spy(array, deep=True):
            """Note the arrays whose memory is shared."""
            shared.extend([] if deep else [array])
            return original(array, deep=deep)

        monkeypatch.setattr(datasetattributes, "copy_vtk_array", spy)
        scene.contours(mesh, values=mesh.node_x * 10, levels=[5, 25], name="c")
        assert shared == []

    def test_values_that_are_all_missing(self, scene, mesh):
        """There is nothing to trace."""
        scene.contours(mesh, values=np.full(15, np.nan), name="c")
        assert scene.layer_ids == []

    def test_a_mesh_needs_values(self, scene, mesh):
        """It has none of its own."""
        with pytest.raises(ValueError, match="values="):
            scene.contours(mesh)

    def test_a_raster_has_its_own(self, scene):
        """And takes no others."""
        raster = np.zeros((3, 3))
        with pytest.raises(ValueError, match="values="):
            scene.contours(raster, values=[1, 2])


class TestVtkFiles:
    """`import_model()` of what other VTK programs write."""

    @pytest.mark.parametrize(
        "ending", ["vtp", "vtk", "vtu", "vts", "vti", "vtr", "vtm"]
    )
    def test_it_is_drawn_by_its_values(self, scene, tmp_path, ending):
        """Under its name, and again from the file."""
        axis = np.arange(3.0)
        made = {
            "vtp": pv.Cube,
            "vtk": pv.Cube,
            "vtu": lambda: pv.Cube().cast_to_unstructured_grid(),
            "vts": lambda: pv.StructuredGrid(*np.meshgrid(axis, axis, axis)),
            "vti": lambda: pv.ImageData(dimensions=(3, 3, 3)),
            "vtr": lambda: pv.RectilinearGrid(axis, axis, axis),
            "vtm": lambda: pv.MultiBlock([pv.Cube(), pv.Sphere()]),
        }[ending]()
        for part in made if ending == "vtm" else [made]:
            part["load"] = np.arange(part.n_points, dtype=float)
        file = tmp_path / f"part.{ending}"
        made.save(file)
        assert scene.import_model(file, name="part") is not None
        assert "load" in scene.mesh_of("part").array_names
        assert np.ptp(scene.screenshot()[..., :3].astype(int)) > 60
