"""Tests for PAR-D2 — a custom, non-rectangular map boundary (``set_boundary``)."""

import matplotlib

matplotlib.use("Agg")

import pytest
from matplotlib.patches import PathPatch

from digitalearth.static import Map


def _framed_polar() -> Map:
    """A framed polar-stereographic map ready for a circular boundary."""
    m = Map(crs=3413)
    m.set_bounds([-3.0e6, -3.0e6, 3.0e6, 3.0e6])
    return m


class TestSetBoundary:
    """Tests for the custom-boundary frame."""

    def test_circle_returns_self(self):
        """set_boundary(radius=...) returns the map for chaining."""
        m = _framed_polar()
        assert m.set_boundary(radius=3.0e6) is m
        m.close()

    def test_circle_clips_and_draws_at_render(self):
        """After render the rectangular axis is off and a boundary PathPatch is on the axes."""
        m = _framed_polar()
        before = [p for p in m.ax.patches if isinstance(p, PathPatch)]
        m.set_boundary(radius=3.0e6)
        m.render()
        after = [p for p in m.ax.patches if isinstance(p, PathPatch)]
        assert len(after) > len(before), "a boundary PathPatch should be added"
        assert m.ax.axison is False, "the rectangular spines/ticks should be turned off"
        m.close()

    def test_vertices_boundary(self):
        """An explicit vertex ring is accepted and applied."""
        m = _framed_polar()
        tri = [(-2.0e6, -2.0e6), (2.0e6, -2.0e6), (0.0, 2.0e6)]
        m.set_boundary(vertices=tri)
        m.render()
        assert any(isinstance(p, PathPatch) for p in m.ax.patches)
        m.close()

    def test_explicit_center_is_used(self):
        """An explicit center= places the circle there instead of the frame midpoint."""
        m = _framed_polar()
        m.set_boundary(radius=1.0e6, center=(5.0e5, -5.0e5))
        ring, _ = m._custom_boundary
        # bbox midpoint of the sampled circle is its centre to within the sampling resolution (~r/n).
        cx = (ring[:, 0].min() + ring[:, 0].max()) / 2.0
        cy = (ring[:, 1].min() + ring[:, 1].max()) / 2.0
        assert abs(cx - 5.0e5) < 1.0e3, cx
        assert abs(cy + 5.0e5) < 1.0e3, cy
        m.close()

    def test_globe_refused(self):
        """A globe map already clips to its limb, so set_boundary is refused."""
        m = Map(
            crs="+proj=ortho +lat_0=90 +lon_0=0 +datum=WGS84 +units=m +no_defs",
            globe=True,
        )
        with pytest.raises(ValueError, match="globe"):
            m.set_boundary(radius=6.0e6)
        m.close()

    def test_neither_argument_refused(self):
        """Neither vertices nor radius is refused."""
        m = _framed_polar()
        with pytest.raises(ValueError, match="exactly one"):
            m.set_boundary()
        m.close()

    def test_both_arguments_refused(self):
        """Both vertices and radius is refused."""
        m = _framed_polar()
        with pytest.raises(ValueError, match="exactly one"):
            m.set_boundary(vertices=[(0, 0), (1, 0), (1, 1)], radius=1.0)
        m.close()

    def test_short_ring_refused(self):
        """A ring with fewer than three vertices is refused."""
        m = _framed_polar()
        with pytest.raises(ValueError, match="N >= 3"):
            m.set_boundary(vertices=[(0.0, 0.0), (1.0, 1.0)])
        m.close()

    def test_default_center_from_limits(self):
        """With no center the circle is centred on the frame midpoint (symmetric here -> origin)."""
        m = _framed_polar()
        m.set_boundary(radius=3.0e6)
        ring, _ = m._custom_boundary
        cx, cy = ring[:, 0].mean(), ring[:, 1].mean()
        # The centre is the frame midpoint; matplotlib's equal-aspect nudges the limits slightly, so it is
        # near — not exactly at — the symmetric origin. Tolerance is a small fraction of the radius.
        assert abs(cx) < 0.01 * 3.0e6, cx
        assert abs(cy) < 0.01 * 3.0e6, cy
        m.close()
