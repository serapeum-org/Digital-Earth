"""`base/motion.py` measures the speed and heading of each step from positions and times."""

import geopandas as gpd
import numpy as np
import pytest
from pyramids.feature import FeatureCollection

from digitalearth.base.motion import SPEED_UNITS, step_motion


def _points(xs, ys):
    """A point `FeatureCollection` in geographic degrees."""
    return FeatureCollection(
        gpd.GeoDataFrame(geometry=gpd.points_from_xy(xs, ys), crs=4326)
    )


class TestStepMotion:
    """Speed and heading of each step, from pyramids' geodesic distance and azimuth."""

    def test_the_square_track_in_km_per_hour(self):
        """Three one-hour steps around a degree square: east, north, west."""
        start = _points([0.0, 1.0, 1.0], [0.0, 0.0, 1.0])
        end = _points([1.0, 1.0, 0.0], [0.0, 1.0, 1.0])
        speed, heading = step_motion(start, end, [3600.0, 3600.0, 3600.0], unit="km/h")
        assert speed.round(1).tolist() == [111.3, 110.6, 111.3]
        assert heading.round(1).tolist() == [90.0, 0.0, 270.0]

    def test_the_same_track_in_knots(self):
        """The nautical mile makes the same distances read as knots."""
        start = _points([0.0, 1.0, 1.0], [0.0, 0.0, 1.0])
        end = _points([1.0, 1.0, 0.0], [0.0, 1.0, 1.0])
        speed, _ = step_motion(start, end, [3600.0, 3600.0, 3600.0], unit="kn")
        assert speed.round(1).tolist() == [60.1, 59.7, 60.1]

    def test_the_same_place_at_the_same_time_has_no_speed(self):
        """A zero time step gives `nan`, never an infinite speed."""
        start = _points([0.0], [0.0])
        end = _points([1.0], [0.0])
        speed, heading = step_motion(start, end, [0.0], unit="km/h")
        assert np.isnan(speed).all()
        assert not np.isinf(speed).any()
        assert np.isfinite(heading).all()

    def test_a_stop_has_no_heading_and_zero_speed(self):
        """Two equal points: `geodesic_azimuth` is `nan`, and the distance is zero."""
        start = _points([1.0], [0.0])
        end = _points([1.0], [0.0])
        speed, heading = step_motion(start, end, [3600.0], unit="km/h")
        assert speed.tolist() == [0.0]
        assert np.isnan(heading).all()

    def test_an_unknown_unit_is_refused(self):
        """By name, before any geometry is measured."""
        start = _points([0.0], [0.0])
        end = _points([1.0], [0.0])
        with pytest.raises(ValueError, match="furlong"):
            step_motion(start, end, [3600.0], unit="furlong/h")

    def test_the_units_are_the_four_the_tracks_builder_offers(self):
        """So the two halves cannot drift apart."""
        assert set(SPEED_UNITS) == {"m/s", "km/h", "mph", "kn"}
