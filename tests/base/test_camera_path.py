"""CameraPath — a flight between viewpoints keeps a level horizon and never cuts a corner."""

import numpy as np
import pytest

from digitalearth.base.camera_path import CameraPath, orientation, oriented
from digitalearth.base.spec import Camera


def _camera(azimuth, elevation, distance=10.0, focus=(0.0, 0.0, 0.0)):
    """Return a level camera."""
    return Camera.look_at(
        focus, azimuth=azimuth, elevation=elevation, distance=distance
    )


@pytest.mark.parametrize("azimuth", [0, 75, 200, 359])
@pytest.mark.parametrize("elevation", [-90, -30, 0, 60, 90])
@pytest.mark.parametrize("roll", [0, 40, -120])
def test_a_camera_can_be_taken_apart_and_put_together(azimuth, elevation, roll):
    """Also at the zenith, where a turn and a roll look alike and are told as a turn."""
    camera = oriented(_camera(10, 20), (1, 2, 3), 7, azimuth, elevation, roll)
    again = oriented(_camera(10, 20), (1, 2, 3), 7, *orientation(camera))
    assert np.allclose(again.position, camera.position)
    assert np.allclose(again.view_up, camera.view_up)


class TestTheFlight:
    """`CameraPath.at`."""

    def test_it_passes_each_viewpoint_on_time(self):
        """And stays at the ends before and after."""
        stops = [_camera(0, 10), _camera(90, 40, 30), _camera(180, 80, 5, (5, 5, 0))]
        path = CameraPath.through(stops, [1.0, 3.0])
        assert [path.at(t) for t in (-1, 0, 1, 4, 9)] == [stops[0], *stops, stops[2]]

    def test_the_horizon_stays_level_and_the_height_steady(self):
        """Round a mountain at one height, rather than up and over."""
        path = CameraPath.through([_camera(10, 30), _camera(170, 30)], [1.0])
        for share in np.linspace(0, 1, 9):
            _, elevation, roll = orientation(path.at(share))
            assert (elevation, roll) == pytest.approx((30, 0), abs=1e-6)

    def test_it_turns_the_short_way(self):
        """From 350 to 10 degrees through north."""
        path = CameraPath.through([_camera(350, 0), _camera(10, 0)], [1.0])
        assert path.at(0.5).azimuth == pytest.approx(0, abs=1e-6)

    def test_a_loop_ends_where_it_began(self):
        """With one more leg."""
        path = CameraPath.through([_camera(0, 0), _camera(90, 0)], [1, 2], loop=True)
        assert path.duration == 3
        assert path.at(3) == path.at(0)

    @pytest.mark.parametrize(
        "count, legs, message",
        [(1, [], "at least 2"), (2, [1, 1], "legs"), (2, [0], "some time")],
    )
    def test_what_is_refused(self, count, legs, message):
        """A path that goes nowhere, or takes no time to."""
        cameras = [_camera(i, 0) for i in range(count)]
        with pytest.raises(ValueError, match=message):
            CameraPath.through(cameras, legs)
