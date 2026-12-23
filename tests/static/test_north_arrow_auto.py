"""Tests for PAR-F1 — auto true-north rotation of the north arrow from the display CRS."""

import matplotlib

matplotlib.use("Agg")

import numpy as np
from pyramids.dataset import Dataset, GeoReference

from digitalearth.static import Map
from digitalearth.static.view.projections import lambert_conformal, true_north_rotation


def _rotation_of(m: Map) -> float:
    """Read back the recorded rotation of the map's north_arrow furniture entry."""
    for item in m.figure_spec.panels[0].furniture:
        if item.kind == "north_arrow":
            return float(item.options["rotation"])
    raise AssertionError("no north_arrow furniture recorded")


class TestTrueNorthRotation:
    """Tests for the pure grid-convergence helper."""

    def test_mercator_is_zero(self):
        """Web Mercator meridians are vertical, so the convergence is exactly 0.0."""
        assert true_north_rotation(3857, 1.0e6, 6.0e6) == 0.0

    def test_lambert_conformal_nonzero(self):
        """A Lambert conformal conic off its central meridian has a real convergence."""
        crs = lambert_conformal(lat_1=33, lat_2=45, lon_0=-100)
        rot = true_north_rotation(crs, -8.0e5, 5.0e6)
        assert abs(rot) > 1.0, rot
        assert np.isfinite(rot)

    def test_nonfinite_point_is_zero(self, mocker):
        """A centre that reprojects to non-finite coords falls back to 0.0, not a crash."""
        mocker.patch(
            "digitalearth.static.view.projections.reproject_coordinates",
            return_value=([float("nan")], [float("nan")]),
        )
        assert true_north_rotation(3857, 0.0, 0.0) == 0.0

    def test_nonfinite_meridian_step_is_zero(self, mocker):
        """A finite centre whose north/south step reprojects non-finite falls back to 0.0 (second guard)."""
        mocker.patch(
            "digitalearth.static.view.projections.reproject_coordinates",
            side_effect=[
                ([10.0], [45.0]),  # centre -> lon/lat (finite)
                (
                    [float("inf"), float("inf")],
                    [float("nan"), float("nan")],
                ),  # north/south -> crs
            ],
        )
        assert true_north_rotation(3857, 1.0e6, 6.0e6) == 0.0


class TestNorthArrowAuto:
    """Tests for north_arrow(rotation=None) auto-computing true north."""

    def _dem(self, epsg: int) -> Dataset:
        """A small DEM georeferenced in ``epsg`` so the axes frame sits in that CRS."""
        arr = np.arange(48, dtype="float32").reshape(6, 8)
        return Dataset.from_array(
            arr=arr,
            geo_ref=GeoReference(
                geo=(-9.0e5, 2.0e4, 0.0, 5.2e6, 0.0, -2.0e4), epsg=epsg
            ),
        )

    def test_auto_zero_on_mercator(self):
        """On a Web-Mercator map the auto rotation is 0.0 (grid north is true north)."""
        m = Map(crs=3857)
        m.field(self._dem(3857))
        m.north_arrow()
        assert _rotation_of(m) == 0.0, _rotation_of(m)
        m.close()

    def test_auto_nonzero_on_lambert(self):
        """On a Lambert conformal map off the central meridian the arrow auto-rotates to true north."""
        crs = lambert_conformal(lat_1=33, lat_2=45, lon_0=-100)
        m = Map(crs=crs)
        m.field(self._dem(3857))
        m.north_arrow()
        assert abs(_rotation_of(m)) > 0.5, _rotation_of(m)
        m.close()

    def test_auto_zero_when_no_display_crs(self):
        """_auto_true_north falls back to 0.0 when the map carries no display CRS to convey convergence."""
        m = Map(crs=3857)
        m.field(self._dem(3857))
        m.crs = None
        assert m._auto_true_north() == 0.0
        m.close()

    def test_explicit_rotation_wins(self):
        """An explicit rotation overrides the auto computation."""
        crs = lambert_conformal(lat_1=33, lat_2=45, lon_0=-100)
        m = Map(crs=crs)
        m.field(self._dem(3857))
        m.north_arrow(rotation=12.5)
        assert _rotation_of(m) == 12.5
        m.close()

    def test_explicit_zero_keeps_arrow_up(self):
        """rotation=0.0 is honoured (not treated as 'auto') so the arrow stays straight up."""
        crs = lambert_conformal(lat_1=33, lat_2=45, lon_0=-100)
        m = Map(crs=crs)
        m.field(self._dem(3857))
        m.north_arrow(rotation=0.0)
        assert _rotation_of(m) == 0.0
        m.close()
