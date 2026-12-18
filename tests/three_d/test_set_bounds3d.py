"""The Core-spelled ``set_bounds`` on the 3-D tier (GRP-1: CORE1).

The tier already frames the camera through ``Scene3D.domain()``; this adopts the Core name ``set_bounds(bounds,
padding)`` so one framing call means the same thing across every tier. A bare ``(west, south, east, north)`` is
taken in the display CRS, a ``Bounds`` is reprojected, and ``None`` fits the camera to the data. These cover the
return value, the fit path, that a named box centres the camera on it, the arity refusal, and that the name is no
longer pending for this tier — all headless.
"""

import numpy as np
import pytest

pv = pytest.importorskip("pyvista")

from digitalearth.base.contract import pending_for  # noqa: E402
from digitalearth.base.sources import get_source  # noqa: E402
from digitalearth.three_d import Scene3D  # noqa: E402


def _relief() -> object:
    """Return a small ramped relief source.

    Returns:
        A `Source` built from a 6x6 ramp.
    """
    return get_source(np.add.outer(np.arange(6.0), np.arange(6.0)))


@pytest.fixture
def scene():
    """Yield an off-screen scene with relief, closed on the way out.

    Yields:
        A scene carrying a terrain so there is an extent to frame.
    """
    built = Scene3D(off_screen=True)
    built.terrain(_relief())
    yield built
    built.close()


class TestSetBounds:
    """``Scene3D.set_bounds`` frames the camera the Core way."""

    def test_it_returns_self(self, scene):
        """The builder returns the scene.

        Args:
            scene: The scene under test.
        """
        assert scene.set_bounds([0.0, 0.0, 5.0, 5.0]) is scene, (
            "set_bounds must return self"
        )

    def test_none_fits_the_data(self, scene):
        """``set_bounds(None)`` fits the view to the data without error.

        Args:
            scene: The scene under test.
        """
        assert scene.set_bounds(None) is scene, (
            "set_bounds(None) must fit and return self"
        )

    def test_a_box_frames_like_domain(self, scene):
        """``set_bounds([box])`` is the Core-spelled ``domain([box])`` — same camera, same code path.

        Args:
            scene: The scene under test.

        Test scenario:
            CORE1 adopts the Core name beside ``domain``; the contract is that the two frame identically for the
            same box, so the resulting viewpoints must match. (Read via ``camera_position``, not the ``camera``
            property, which resets the camera on read.)
        """
        box = [10.0, 20.0, 30.0, 40.0]
        scene.set_bounds(box)
        via_set_bounds = scene.plotter.camera_position[1]
        other = Scene3D(off_screen=True)
        other.terrain(_relief())
        try:
            other.domain(box)
            via_domain = other.plotter.camera_position[1]
            assert tuple(via_set_bounds) == tuple(via_domain), (
                via_set_bounds,
                via_domain,
            )
        finally:
            other.close()

    def test_a_three_value_sequence_is_refused(self, scene):
        """A sequence that is not four numbers cannot be a box.

        Args:
            scene: The scene under test.
        """
        with pytest.raises(ValueError, match="west, south, east, north"):
            scene.set_bounds([0.0, 0.0, 5.0])

    def test_padding_frames_a_box(self, scene):
        """A box with ``padding`` frames and returns self (the padding path adds a margin each side).

        Args:
            scene: The scene under test.
        """
        assert scene.set_bounds([10.0, 20.0, 30.0, 40.0], padding=0.5) is scene, (
            "a padded box must frame and return self"
        )

    def test_a_bounds_input_is_accepted(self, scene):
        """A `Bounds` (not just a bare sequence) frames the scene — the `isinstance` branch.

        Args:
            scene: The scene under test.
        """
        from digitalearth.base.spec.bounds import Bounds

        assert (
            scene.set_bounds(Bounds.from_bbox([10.0, 20.0, 30.0, 40.0], 4326)) is scene
        ), "a Bounds input must frame and return self"

    def test_a_bounds_in_another_crs_is_reprojected(self):
        """A `Bounds` in a CRS other than the scene's display CRS is reprojected, not refused.

        Test scenario:
            A scene drawn in EPSG:3857 framed with a `Bounds` in EPSG:4326 exercises the reprojection arm of
            `_domain_bounds`; it must frame and return self rather than raise.
        """
        from digitalearth.base.spec.bounds import Bounds

        built = Scene3D(off_screen=True, crs=3857)
        built.terrain(_relief())
        try:
            framed = built.set_bounds(Bounds.from_bbox([-10.0, 40.0, 10.0, 55.0], 4326))
            assert framed is built, "a reprojected Bounds must frame and return self"
        finally:
            built.close()


def test_set_bounds_is_no_longer_pending_for_the_3d_tier():
    """The Core name is adopted, so it is gone from ``contract.PENDING['3d']``."""
    assert "set_bounds" not in pending_for("3d"), pending_for("3d")
