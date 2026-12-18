"""Environment map / image-based lighting for the 3-D tier (GRP-1: PV1).

`Scene3D.environment(texture)` drapes an equirectangular image as the scene's environment, turning on VTK's
image-based lighting so PBR surfaces (the imported glTF city models) reflect it. Like the other view state it is
re-applied to whichever plotter the scene is dressed with; `environment(None)` takes it off. The image is read
through the tier's own image-I/O path (`_as_texture`), never GIS. All headless.
"""

import numpy as np
import pytest

pv = pytest.importorskip("pyvista")

from digitalearth.base.sources import get_source  # noqa: E402
from digitalearth.three_d import Scene3D  # noqa: E402


def _relief() -> object:
    """Return a small ramped relief source.

    Returns:
        A `Source` built from a 6x6 ramp.
    """
    return get_source(np.add.outer(np.arange(6.0), np.arange(6.0)))


def _texture_file(tmp_path) -> str:
    """Write a tiny equirectangular (2:1) RGB image and return its path.

    Args:
        tmp_path: The pytest temporary directory.

    Returns:
        The path to the written PNG, as a string.
    """
    import imageio.v3 as iio

    arr = np.random.default_rng(0).integers(0, 256, size=(16, 32, 3), dtype=np.uint8)
    path = tmp_path / "env.png"
    iio.imwrite(path, arr)
    return str(path)


@pytest.fixture
def scene():
    """Yield an off-screen scene with relief, closed on the way out.

    Yields:
        A scene carrying a terrain so there is a lit surface.
    """
    built = Scene3D(off_screen=True)
    built.terrain(_relief())
    yield built
    built.close()


class TestEnvironment:
    """`Scene3D.environment` drapes an environment map and lights by it."""

    def test_it_returns_self(self, scene, tmp_path):
        """The builder returns the scene.

        Args:
            scene: The scene under test.
            tmp_path: The pytest temporary directory.
        """
        assert scene.environment(_texture_file(tmp_path)) is scene, (
            "environment must return self"
        )

    def test_it_turns_on_image_based_lighting(self, scene, tmp_path):
        """Setting an environment texture turns VTK image-based lighting on.

        Args:
            scene: The scene under test.
            tmp_path: The pytest temporary directory.
        """
        scene.environment(_texture_file(tmp_path))
        assert bool(scene.plotter.renderer.GetUseImageBasedLighting()), (
            "IBL did not turn on"
        )

    def test_off_removes_it(self, scene, tmp_path):
        """`environment(None)` turns image-based lighting back off.

        Args:
            scene: The scene under test.
            tmp_path: The pytest temporary directory.
        """
        scene.environment(_texture_file(tmp_path))
        scene.environment(None)
        assert not bool(scene.plotter.renderer.GetUseImageBasedLighting()), (
            "IBL stayed on"
        )

    def test_it_is_not_rebuilt_on_a_redraw_with_the_same_spec(self, scene, tmp_path):
        """A decoration redraw with the unchanged environment spec keeps it on without rebuilding it.

        Args:
            scene: The scene under test.
            tmp_path: The pytest temporary directory.

        Test scenario:
            After `environment()` applies once, another decoration call triggers a redraw whose
            `_apply_environment` sees the same spec object and skips the rebuild — image-based lighting stays on.
        """
        scene.environment(_texture_file(tmp_path))
        scene.transparency()  # a second decoration verb → redraw with the same environment spec
        assert bool(scene.plotter.renderer.GetUseImageBasedLighting()), (
            "IBL dropped on redraw"
        )

    def test_off_before_any_plotter_is_a_noop(self):
        """`environment(None)` before the scene has a plotter is a safe no-op (the no-plotter branch)."""
        fresh = Scene3D(off_screen=True)
        try:
            assert fresh.environment(None) is fresh, (
                "environment(None) must return self"
            )
        finally:
            fresh.close()

    def test_it_reapplies_to_a_swapped_plotter(self, scene, tmp_path):
        """An environment set before a plotter swap is re-applied to the new plotter.

        Args:
            scene: The scene under test.
            tmp_path: The pytest temporary directory.

        Test scenario:
            The environment is drawn view state like the sun, so swapping the window must not drop it.
        """
        scene.environment(_texture_file(tmp_path))
        replacement = pv.Plotter(off_screen=True)
        try:
            scene.plotter = replacement
            assert bool(replacement.renderer.GetUseImageBasedLighting()), (
                "the environment must follow onto the new plotter"
            )
        finally:
            replacement.close()
