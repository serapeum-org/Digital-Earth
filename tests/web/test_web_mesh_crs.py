"""The CRS of a mesh dataset reaches the reprojection to lon/lat.

A `MeshDataset` owns its coordinate system, and the `Mesh2d` it wraps may carry none: a dataset built from
arrays declares its CRS on the wrapper alone. `WebMap.trimesh` read the CRS off the bare mesh, and took only a
bare mesh, so the nodes of a dataset in EPSG:28992 were recorded as if their metres were degrees.

`trimesh` now takes the dataset as well, and reads the CRS the dataset declares. The first class pins what a
bare mesh records, which must not move.
"""

import pytest

pytest.importorskip("maplibre")

import numpy as np  # noqa: E402
from pyramids.base.crs import crs_from_user_input, reproject_coordinates  # noqa: E402
from pyramids.netcdf.ugrid import MeshDataset  # noqa: E402

from digitalearth.web import WebMap  # noqa: E402

#: The nodes of a quad and a triangle in the Netherlands, in degrees.
LON = (4.0, 5.0, 5.0, 4.0, 6.0)
LAT = (51.0, 51.0, 52.0, 52.0, 51.5)

#: The two faces: a quad, and a triangle padded with the fill value.
FACES = ((0, 1, 2, 3), (1, 4, 2, -1))

#: The first triangle the quad is cut into, in degrees.
FIRST_TRIANGLE = [[4.0, 51.0], [5.0, 51.0], [5.0, 52.0]]


def _dataset(epsg: int) -> MeshDataset:
    """Return the two-face mesh with its nodes in `epsg`, declared on the dataset only.

    Args:
        epsg: The CRS the node coordinates are written in.

    Returns:
        A `MeshDataset` whose bare mesh carries no CRS of its own.
    """
    xs, ys = LON, LAT
    if epsg != 4326:
        xs, ys = reproject_coordinates(
            list(LON), list(LAT), from_crs=4326, to_crs=epsg, precision=None
        )
    return MeshDataset.from_arrays(
        node_x=np.asarray(xs, dtype=float),
        node_y=np.asarray(ys, dtype=float),
        face_node_connectivity=np.asarray(FACES, dtype=np.intp),
        data={"v": np.arange(2.0)},
        data_locations={"v": "face"},
        epsg=epsg,
    )


def _recorded(web_map: WebMap) -> tuple[str, np.ndarray]:
    """Return the kind and the triangle corners the map's one mesh layer records.

    Args:
        web_map: The map to read.

    Returns:
        The layer's kind, and its rings as an array of shape `(triangles, 3, 2)`.
    """
    layer = web_map.get_layer(web_map.layer_ids[-1])
    return layer.kind, np.asarray(layer.symbology.props["polygons"], dtype=float)


class TestABareMesh:
    """A `Mesh2d` is drawn from the CRS it carries itself, as before."""

    def test_a_mesh_with_no_crs_is_read_as_lon_lat(self):
        """The node coordinates are recorded as they are."""
        kind, rings = _recorded(WebMap().trimesh(_dataset(4326).mesh, name="bed"))
        assert kind == "mesh"
        assert rings.shape == (3, 3, 2)
        assert rings[0].tolist() == [[4.0, 51.0], [5.0, 51.0], [5.0, 52.0]]

    def test_a_mesh_that_carries_its_crs_is_brought_to_lon_lat(self):
        """A CRS set on the mesh itself is the one its nodes are read in."""
        mesh = _dataset(28992).mesh
        mesh.crs = crs_from_user_input(28992)
        _, rings = _recorded(WebMap().trimesh(mesh))
        assert np.allclose(rings[0], [[4.0, 51.0], [5.0, 51.0], [5.0, 52.0]], atol=1e-5)

    def test_something_that_is_not_a_mesh_is_still_refused(self):
        """An array has no nodes to read."""
        web_map = WebMap()
        array = np.zeros((2, 2))
        with pytest.raises(AttributeError, match="node_x"):
            web_map.trimesh(array)


class TestAMeshDataset:
    """The dataset's own CRS is the one its nodes are read in."""

    def test_a_projected_dataset_is_brought_to_lon_lat(self):
        """Metres in EPSG:28992 come out as the degrees they stand for.

        Test scenario:
            Before the fix `trimesh` took a bare mesh only, and the bare mesh of this dataset recorded its
            first corner as `(57624.6, 335406.9)`.
        """
        web_map = WebMap().trimesh(_dataset(28992), name="bed")
        kind, rings = _recorded(web_map)
        assert kind == "mesh"
        assert rings.shape == (3, 3, 2)
        assert np.allclose(rings[0], [[4.0, 51.0], [5.0, 51.0], [5.0, 52.0]], atol=1e-5)
        assert np.allclose(web_map._data_bounds, [4.0, 51.0, 6.0, 52.0], atol=1e-5)

    def test_a_dataset_in_lon_lat_records_its_own_coordinates(self):
        """A dataset that needs no reprojection records what its bare mesh does."""
        _, wrapped = _recorded(WebMap().trimesh(_dataset(4326)))
        _, bare = _recorded(WebMap().trimesh(_dataset(4326).mesh))
        assert wrapped.tolist() == bare.tolist()

    def test_the_crs_of_the_dataset_wins_over_none_on_the_mesh(self):
        """The bare mesh of the same dataset, with no CRS, is the case that went wrong."""
        dataset = _dataset(28992)
        assert dataset.mesh.crs is None
        _, bare = _recorded(WebMap().trimesh(dataset.mesh))
        _, wrapped = _recorded(WebMap().trimesh(dataset))
        assert bare.max() > 1000.0
        assert wrapped.max() < 60.0

    def test_the_crs_of_the_dataset_wins_over_another_on_the_mesh(self):
        """A dataset in EPSG:28992 is read in EPSG:28992 though the mesh it wraps says lon/lat.

        Test scenario:
            The nodes are metres. Read in the CRS of the bare mesh they would be recorded as they are, so a
            first corner near `(57624.6, 335406.9)` is the failure this guards.
        """
        dataset = _dataset(28992)
        dataset.mesh.crs = crs_from_user_input(4326)
        _, rings = _recorded(WebMap().trimesh(dataset))
        assert np.allclose(rings[0], FIRST_TRIANGLE, atol=1e-5), (
            f"the dataset's CRS did not win: first triangle {rings[0].tolist()}"
        )


class TestADatasetThatDeclaresNoCrs:
    """A dataset with no CRS of its own is read in the one its mesh carries, else as lon/lat."""

    def test_the_crs_of_the_mesh_is_the_one_its_nodes_are_read_in(self):
        """Metres in EPSG:28992, declared on the wrapped mesh alone, come out as degrees.

        Test scenario:
            A `MeshDataset` built around a mesh, with no CRS passed, declares none. The CRS set on the mesh
            is then the only one there is, and it must reach the reprojection.
        """
        mesh = _dataset(28992).mesh
        mesh.crs = crs_from_user_input(28992)
        dataset = MeshDataset(mesh, {}, {})
        assert dataset.epsg is None, f"the dataset declares EPSG:{dataset.epsg}"
        assert dataset.crs is None, f"the dataset declares a CRS: {dataset.crs}"
        kind, rings = _recorded(WebMap().trimesh(dataset))
        assert kind == "mesh", f"expected a mesh layer, got {kind!r}"
        assert np.allclose(rings[0], FIRST_TRIANGLE, atol=1e-5), (
            f"the mesh's CRS was not used: first triangle {rings[0].tolist()}"
        )

    def test_with_no_crs_on_the_mesh_either_the_nodes_are_read_as_lon_lat(self):
        """A dataset with no CRS anywhere records what its bare mesh does: the coordinates as they are."""
        mesh = _dataset(4326).mesh
        _, wrapped = _recorded(WebMap().trimesh(MeshDataset(mesh, {}, {})))
        assert wrapped[0].tolist() == FIRST_TRIANGLE, (
            f"expected the node coordinates untouched, got {wrapped[0].tolist()}"
        )
