"""`quickmap(backend="web")` hands a mesh dataset to the web map with the CRS the dataset declares."""

import pytest

pytest.importorskip("maplibre")

import numpy as np  # noqa: E402
from pyramids.base.crs import reproject_coordinates  # noqa: E402
from pyramids.netcdf.ugrid import MeshDataset  # noqa: E402

from digitalearth.api import quickmap  # noqa: E402

#: The nodes of a quad and a triangle in the Netherlands, in degrees.
LON = (4.0, 5.0, 5.0, 4.0, 6.0)
LAT = (51.0, 51.0, 52.0, 52.0, 51.5)

#: The two faces: a quad, and a triangle padded with the fill value.
FACES = ((0, 1, 2, 3), (1, 4, 2, -1))

#: The first triangle the quad is cut into, in degrees.
FIRST_TRIANGLE = [[4.0, 51.0], [5.0, 51.0], [5.0, 52.0]]


def _dataset(epsg):
    """Build the two-face mesh with its nodes in `epsg`, declared on the dataset only.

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


def _recorded_triangles(web_map):
    """The triangle corners the map's one mesh layer records.

    Args:
        web_map: The map `quickmap` built.

    Returns:
        The rings as an array of shape `(triangles, 3, 2)`, in the coordinates the page draws.
    """
    layer = web_map.get_layer(web_map.layer_ids[-1])
    assert layer.kind == "mesh", layer.kind
    return np.asarray(layer.symbology.props["polygons"], dtype=float)


class TestAMeshDatasetThroughQuickmap:
    """The nodes reach the page in longitude and latitude, whatever CRS the dataset is in."""

    def test_a_dataset_in_lon_lat_records_its_own_coordinates(self):
        """A dataset that needs no reprojection records the corners it was built from.

        Test scenario:
            The case that was already right, and must stay so when the dataset is handed over
            whole rather than as its bare mesh.
        """
        rings = _recorded_triangles(quickmap(_dataset(4326), backend="web"))
        assert rings.shape == (3, 3, 2), rings.shape
        assert rings[0].tolist() == FIRST_TRIANGLE, rings[0].tolist()

    def test_a_projected_dataset_is_brought_to_lon_lat(self):
        """Metres in EPSG:28992 are recorded as the degrees they stand for.

        Test scenario:
            `quickmap` unwrapped the dataset to its bare mesh, which carries no CRS: a dataset
            built from arrays declares it on the wrapper alone. The web map then read the metres
            as degrees and recorded the first corner near `(57624.6, 335406.9)`.
        """
        rings = _recorded_triangles(quickmap(_dataset(28992), backend="web"))
        assert rings.shape == (3, 3, 2), rings.shape
        assert np.allclose(rings[0], FIRST_TRIANGLE, atol=1e-5), rings[0].tolist()
