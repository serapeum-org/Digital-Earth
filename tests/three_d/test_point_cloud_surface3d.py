"""Rasterize a point cloud to a DSM/DTM surface and drape it (point_cloud_surface, PC3).

`point_cloud_surface()` reads a LAS/LAZ/COPC file through `pointclouds` (optionally via the same `read_options`
pipeline), grids it with `PointCloud.to_grid`, builds a pyramids `Dataset` from the array + geotransform + CRS,
and drapes it through the existing `terrain()` surface path — no new drawn kind, and no GIS reimplemented here.
Headless; needs the `3d` extra (pointclouds).
"""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pyvista")
pytest.importorskip("pointclouds")

from digitalearth.three_d import Scene3D

_LAS = Path(__file__).resolve().parents[1] / "data" / "point_cloud_28992.las"


@pytest.fixture
def scene():
    """Yield an off-screen scene, closed on the way out.

    Yields:
        A fresh scene to drape a DSM into.
    """
    built = Scene3D(off_screen=True)
    yield built
    built.close()


class TestPointCloudSurface:
    """`point_cloud_surface` grids a cloud into a terrain surface."""

    def test_drapes_a_dsm_surface_adopting_the_file_crs(self, scene):
        """A gridded cloud drapes as a terrain layer and adopts the file's CRS (PC3).

        Args:
            scene: The scene under test.
        """
        scene.point_cloud_surface(str(_LAS), cell_size=1.0, name="dsm")
        assert scene.renderer.drawn["dsm"][0].n_points > 0, scene.renderer.drawn["dsm"][
            0
        ].n_points
        assert scene.display_crs == 28992, scene.display_crs

    def test_read_options_narrow_the_cloud_before_gridding(self, scene):
        """`read_options` apply to the cloud before it is gridded (PC3 reuses the read pipeline).

        Args:
            scene: The scene under test.
        """
        scene.point_cloud_surface(
            str(_LAS),
            cell_size=1.0,
            read_options={"filter": {"classification": [2]}},
            name="dsm",
        )
        assert scene.renderer.drawn["dsm"][0].n_points > 0, scene.renderer.drawn["dsm"][
            0
        ].n_points

    def test_surface_refuses_a_non_path(self, scene):
        """`point_cloud_surface` rasterizes a file, so an in-memory array is refused (PC3).

        Args:
            scene: The scene under test.
        """
        table = np.zeros((5, 3))
        with pytest.raises(ValueError, match="point_cloud_surface"):
            scene.point_cloud_surface(table, cell_size=1.0)
