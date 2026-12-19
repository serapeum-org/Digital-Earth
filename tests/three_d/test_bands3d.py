"""Filled banded contours on a 3-D terrain surface (GRP-2: PV6).

``terrain(..., bands=N)`` replaces the smoothly-ramped relief surface with ``N`` filled elevation bands
(PyVista's ``PolyData.contour_banded``), so a DEM reads as discrete stepped contours rather than a continuous
ramp — the 3-D counterpart of a banded/filled-contour choropleth. The banded surface keeps its 3-D shape; only
its colouring becomes discrete. Headless; needs the ``3d`` extra.
"""

# ruff: noqa: E402
import numpy as np
import pytest

pv = pytest.importorskip("pyvista")

from digitalearth.base.sources import get_source
from digitalearth.three_d import Scene3D


def _dem():
    """Return a smoothly-ramped 8x8 DEM source (0..2 across the diagonal).

    Returns:
        A ``Source`` over a monotonic ramp, so banding cuts it into clean elevation bands.
    """
    return get_source(np.add.outer(np.linspace(0.0, 1.0, 8), np.linspace(0.0, 1.0, 8)))


@pytest.fixture
def scene():
    """Yield an off-screen scene, closed on the way out.

    Yields:
        A fresh scene to draw banded terrains into.
    """
    built = Scene3D(off_screen=True)
    yield built
    built.close()


class TestBandedTerrain:
    """``terrain(bands=N)`` draws the relief as N filled elevation bands."""

    def test_bands_produce_a_discretely_banded_surface(self, scene):
        """``bands=4`` colours the surface by a discrete band index, not a continuous ramp (PV6).

        Args:
            scene: The scene under test.

        Test scenario:
            A monotonic DEM drawn with ``bands=4`` comes back as a surface carrying a per-cell band index
            (PyVista's ``Scalars``) with exactly 4 distinct bands — ``bands`` is the literal count of filled
            bands, the stepped fill a continuous ramp lacks.
        """
        scene.terrain(_dem(), bands=4)
        poly = scene.layers[0][0]
        assert "Scalars" in poly.cell_data, list(poly.cell_data.keys())
        distinct = len(np.unique(poly.cell_data["Scalars"]))
        assert distinct == 4, distinct

    def test_a_single_band_is_valid(self, scene):
        """``bands=1`` is a valid positive count that draws one filled band, not a crash (PV6, M1).

        Args:
            scene: The scene under test.

        Test scenario:
            ``bands=1`` must produce exactly one band. The builder maps ``bands`` to ``n_contours = bands + 1``
            (``contour_banded`` counts contour *lines*, one more than the bands between them), so ``bands=1``
            asks for two contour lines and one band — rather than ``n_contours=1``, which yields zero bands and
            crashes PyVista with a cryptic reduction error.
        """
        scene.terrain(_dem(), bands=1)
        poly = scene.layers[0][0]
        assert "Scalars" in poly.cell_data, list(poly.cell_data.keys())
        assert len(np.unique(poly.cell_data["Scalars"])) == 1, poly.cell_data["Scalars"]

    def test_no_bands_leaves_a_continuous_surface(self, scene):
        """Without ``bands`` the surface carries no per-cell band index — it is the smooth ramp (PV6).

        Args:
            scene: The scene under test.
        """
        scene.terrain(_dem())
        poly = scene.layers[0][0]
        assert "Scalars" not in poly.cell_data, list(poly.cell_data.keys())

    def test_bands_with_a_texture_is_refused(self, scene):
        """Banding colours by elevation, so it cannot be combined with a draped ``texture`` (PV6).

        Args:
            scene: The scene under test.
        """
        image = np.zeros((4, 4, 3), dtype=np.uint8)
        dem = _dem()
        with pytest.raises(ValueError, match="bands"):
            scene.terrain(dem, bands=4, texture=image)

    def test_a_non_positive_band_count_is_refused(self, scene):
        """``bands`` must cut at least one band, so ``0`` is refused (PV6).

        Args:
            scene: The scene under test.
        """
        dem = _dem()
        with pytest.raises(ValueError, match="bands"):
            scene.terrain(dem, bands=0)
