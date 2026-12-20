"""PyVista polish toggles and queries on a 3-D scene (PX4 plotter items).

Decoration-style additions: hidden-line removal and the light kit are drawn view state re-applied on each
plotter (like shadows); backdrop and logo are screen-space overlays; depth_image is a query returning the
per-pixel depth buffer. All headless (`off_screen=True`); needs the `3d` extra.
"""

import numpy as np
import pytest

pv = pytest.importorskip("pyvista")
imageio = pytest.importorskip("imageio")

from digitalearth.base.sources import get_source
from digitalearth.three_d import Scene3D


@pytest.fixture
def scene():
    """Yield an off-screen scene holding a small relief surface, closed on the way out.

    Yields:
        A scene with one terrain layer to decorate.
    """
    built = Scene3D(off_screen=True)
    built.terrain(get_source(np.add.outer(np.arange(6.0), np.arange(6.0))))
    yield built
    built.close()


def _png(tmp_path):
    """Write a tiny 2x2 RGB PNG and return its path.

    Args:
        tmp_path: pytest temp dir.

    Returns:
        The written PNG path as a string.
    """
    path = tmp_path / "img.png"
    imageio.imwrite(str(path), np.zeros((2, 2, 3), dtype=np.uint8))
    return str(path)


class TestPolishToggles:
    """hidden_line_removal / lightkit are chainable view-state toggles; backdrop/logo/depth_image round out PX4."""

    def test_hidden_line_removal_is_a_chainable_toggle(self, scene):
        """`hidden_line_removal()` returns the scene and records the pass; off clears it (PX4).

        Args:
            scene: The scene under test.
        """
        assert scene.hidden_line_removal() is scene
        assert scene._decoration.get("hidden_line") is True, scene._decoration
        scene.hidden_line_removal(False)
        assert "hidden_line" not in scene._decoration, scene._decoration

    def test_lightkit_is_a_chainable_toggle(self, scene):
        """`lightkit()` returns the scene and records the kit; off clears it (PX4).

        Args:
            scene: The scene under test.
        """
        assert scene.lightkit() is scene
        assert scene._decoration.get("lightkit") is True, scene._decoration
        scene.lightkit(False)
        assert "lightkit" not in scene._decoration, scene._decoration

    def test_backdrop_and_logo_draw_and_chain(self, scene, tmp_path):
        """`backdrop` and `logo` overlay an image and return the scene for chaining (PX4).

        Args:
            scene: The scene under test.
            tmp_path: pytest temp dir for the overlay images.
        """
        png = _png(tmp_path)
        assert scene.backdrop(png) is scene
        assert scene.logo(png) is scene

    def test_depth_image_returns_a_2d_depth_array(self, scene):
        """`depth_image()` returns the per-pixel depth buffer as a 2-D array (PX4).

        Args:
            scene: The scene under test.
        """
        scene.screenshot()
        depth = scene.depth_image()
        assert np.asarray(depth).ndim == 2, np.asarray(depth).shape
