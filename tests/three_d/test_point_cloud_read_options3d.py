"""Point-cloud read pipeline: windowed read, filter, decimate, clip via point_cloud(read_options=).

When `point_cloud()` is given a LAS/LAZ/COPC path, `read_options` drives a `pointclouds.PointCloud` pipeline
before the points are drawn: `bbox`/`resolution`/`level` go to `read_file` (a windowed COPC read), then
`filter`/`decimate`/`clip` apply the matching ops in that order. The windowed-read forwarding is checked with a
stubbed reader (COPC needs a file the stack cannot mint offline); the ops run against the committed LAS fixture.
Headless; needs the `3d` extra (pointclouds).
"""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pyvista")
pytest.importorskip("pointclouds")

from digitalearth.three_d import Scene3D
from digitalearth.three_d.builders import point_cloud as pcmod

_LAS = Path(__file__).resolve().parents[1] / "data" / "point_cloud_28992.las"


@pytest.fixture
def scene():
    """Yield an off-screen scene, closed on the way out.

    Yields:
        A fresh scene to draw a cloud into.
    """
    built = Scene3D(off_screen=True)
    yield built
    built.close()


def _n(scene, layer_id):
    """Return the point count of a drawn cloud layer.

    Args:
        scene: The scene holding the layer.
        layer_id: The layer's id.

    Returns:
        The number of points in the drawn cloud.
    """
    return int(scene.renderer.drawn[layer_id][0].n_points)


class TestReadPipeline:
    """`read_options` drives a pointclouds pipeline on a LAS/LAZ/COPC path."""

    def test_filter_by_classification_drops_points(self, scene):
        """`filter` keeps only the named ASPRS classes before drawing (PC2).

        Args:
            scene: The scene under test.
        """
        scene.point_cloud(
            str(_LAS), read_options={"filter": {"classification": [2]}}, name="c"
        )
        assert _n(scene, "c") == 4, _n(scene, "c")

    def test_decimate_reduces_points_reproducibly(self, scene):
        """`decimate` thins the cloud; a fixed `seed` makes it reproducible (PC4).

        Args:
            scene: The scene under test.
        """
        scene.point_cloud(
            str(_LAS),
            read_options={"decimate": {"fraction": 0.5, "method": "random", "seed": 0}},
            name="c",
        )
        assert _n(scene, "c") == 4, _n(scene, "c")

    def test_clip_to_bbox_keeps_inside_points(self, scene):
        """`clip` keeps only points inside the AOI bbox (PC5).

        Args:
            scene: The scene under test.
        """
        scene.point_cloud(
            str(_LAS),
            read_options={"clip": {"bbox": (155000.0, 463000.0, 155001.0, 463001.0)}},
            name="c",
        )
        assert 0 < _n(scene, "c") <= 8, _n(scene, "c")

    def test_window_keys_forward_to_read_file(self, scene, monkeypatch):
        """`bbox`/`resolution`/`level` are forwarded verbatim to `read_file` (windowed COPC read, PC1).

        Args:
            scene: The scene under test.
            monkeypatch: Replaces `read_file` so no COPC file is needed.

        Test scenario:
            A COPC file cannot be minted offline, so the real decode is pointclouds' own test; here the stub
            captures the kwargs to prove the window is forwarded (bbox/resolution/level), and the ops dicts
            are NOT passed to read_file.
        """
        captured = {}
        pc_cls = pcmod._require_pointclouds().PointCloud
        original_read_file = pc_cls.read_file

        def fake_read_file(path, **kwargs):
            captured.update(kwargs)
            return original_read_file(str(_LAS))

        monkeypatch.setattr(pc_cls, "read_file", staticmethod(fake_read_file))
        scene.point_cloud(
            "tile.copc.laz",
            read_options={"bbox": (0.0, 0.0, 1.0, 1.0), "resolution": 2.0, "level": 1},
            name="c",
        )
        assert captured == {
            "bbox": (0.0, 0.0, 1.0, 1.0),
            "resolution": 2.0,
            "level": 1,
        }, captured

    def test_unknown_read_option_is_refused(self, scene):
        """An unknown `read_options` key is refused, naming the accepted set (PC1â€“PC5).

        Args:
            scene: The scene under test.
        """
        las_path = str(_LAS)
        with pytest.raises(ValueError, match="read_options"):
            scene.point_cloud(las_path, read_options={"nope": 1})

    def test_read_options_on_a_non_path_is_refused(self, scene):
        """`read_options` only applies to a file path, so passing it with an array is refused (PC1â€“PC5).

        Args:
            scene: The scene under test.
        """
        pts = np.zeros((5, 3))
        with pytest.raises(ValueError, match="read_options"):
            scene.point_cloud(pts, read_options={"filter": {"classification": [2]}})
