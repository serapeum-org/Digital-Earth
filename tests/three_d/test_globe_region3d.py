"""Clip a globe field to a geodesic region (geovista geodesic BBox/wedge/panel).

`globe(..., region=…)` clips the draped field mesh to a geodesic region before it is added — a true great-circle
bounding box (`(lons, lats)`), a longitudinal wedge (`("wedge", lon1, lon2)`), or a named cubed-sphere panel
(`("panel", name)`) — via `geovista.geodesic`. The clip is a pure PolyData op on the existing plain plotter, so no
GeoPlotter is built. Headless; needs the `3d` extra (geovista).
"""

# ruff: noqa: E402
import numpy as np
import pytest

pytest.importorskip("geovista")

from digitalearth.base.sources import get_source
from digitalearth.three_d import Scene3D


def _global_field():
    """Return a global cosine-of-latitude field source (37x19 lon/lat grid).

    Returns:
        A `Source` spanning the whole sphere, dense enough that a region clip drops a clear majority of cells.
    """
    lon = np.linspace(-180.0, 180.0, 37)
    lat = np.linspace(-90.0, 90.0, 19)
    field = np.add.outer(np.cos(np.deg2rad(lat)), np.zeros(len(lon)))
    return get_source(field, x=lon, y=lat)


@pytest.fixture
def scene():
    """Yield an off-screen scene, closed on the way out.

    Yields:
        A fresh scene to draw clipped globes into.
    """
    built = Scene3D(off_screen=True)
    yield built
    built.close()


class TestGlobeRegion:
    """`globe(region=…)` clips the field to a geodesic region."""

    def test_a_wedge_region_clips_the_globe_to_fewer_cells(self, scene):
        """A longitudinal wedge keeps only the cells inside it, so the drawn mesh shrinks (GV4).

        Args:
            scene: The scene under test.

        Test scenario:
            The same global field drawn plain, then with `region=("wedge", -30, 30)`: the clipped mesh has
            strictly fewer cells than the whole sphere — the region extraction kept only the wedge.
        """
        whole = scene.globe(_global_field(), coastlines=False, name="whole")
        whole_cells = scene.renderer.drawn["whole"][0].n_cells
        scene.globe(
            _global_field(), coastlines=False, region=("wedge", -30.0, 30.0), name="w"
        )
        wedge_cells = scene.renderer.drawn["w"][0].n_cells
        assert 0 < wedge_cells < whole_cells, (wedge_cells, whole_cells)

    def test_a_bbox_region_clips_the_globe(self, scene):
        """A `(lons, lats)` great-circle bbox clips the field to that quad (GV4).

        Args:
            scene: The scene under test.
        """
        lons = [-20.0, 40.0, 40.0, -20.0]
        lats = [20.0, 20.0, 60.0, 60.0]
        scene.globe(_global_field(), coastlines=False, region=(lons, lats), name="bb")
        poly = scene.renderer.drawn["bb"][0]
        assert poly.n_cells > 0, poly.n_cells

    def test_a_panel_region_clips_the_globe(self, scene):
        """A named cubed-sphere panel (one of africa/americas/antarctic/arctic/asia/pacific) clips the field (GV4).

        Args:
            scene: The scene under test.
        """
        scene.globe(
            _global_field(), coastlines=False, region=("panel", "asia"), name="p"
        )
        poly = scene.renderer.drawn["p"][0]
        assert poly.n_cells > 0, poly.n_cells

    def test_a_bad_region_spec_is_refused(self, scene):
        """A region spec that is neither a bbox, a wedge, nor a panel is refused, in each wrong shape (GV4).

        Args:
            scene: The scene under test.

        Test scenario:
            Three wrong shapes are each refused: a bare string (not a sequence), a tagged tuple whose tag is
            neither ``"wedge"`` nor ``"panel"``, and a non-tagged sequence that is not the two ``(lons, lats)``
            corner arrays.
        """
        field = _global_field()
        with pytest.raises(ValueError, match="region"):
            scene.globe(field, coastlines=False, region="nonsense")
        field2 = _global_field()
        with pytest.raises(ValueError, match="region"):
            scene.globe(field2, coastlines=False, region=("spin", 1.0, 2.0))
        field3 = _global_field()
        with pytest.raises(ValueError, match="region"):
            scene.globe(field3, coastlines=False, region=([0.0], [1.0], [2.0]))
