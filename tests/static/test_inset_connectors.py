"""Tests for PAR-F2 — inset zoom-connector lines (detail indicator)."""

import matplotlib

matplotlib.use("Agg")

from matplotlib.patches import ConnectionPatch

from digitalearth.static import Map


def _connectors(m: Map) -> list[ConnectionPatch]:
    """Every ConnectionPatch drawn on the map's axes."""
    return [a for a in m.ax.get_children() if isinstance(a, ConnectionPatch)]


class TestInsetConnectors:
    """Tests for inset(connectors=...)."""

    def _framed(self) -> Map:
        """A framed lon/lat map ready to carry a locator."""
        m = Map(crs=4326)
        m.set_bounds([4.0, 50.0, 8.0, 54.0])
        return m

    def test_default_draws_no_connectors(self):
        """Without connectors=True no connector lines are added (unchanged behaviour)."""
        m = self._framed()
        m.inset()
        assert _connectors(m) == [], "a plain inset should add no connector lines"
        m.close()

    def test_connectors_draw_two_lines(self):
        """connectors=True adds two ConnectionPatch detail-indicator lines."""
        m = self._framed()
        m.inset(connectors=True)
        assert len(_connectors(m)) == 2, (
            f"expected 2 connectors, got {len(_connectors(m))}"
        )
        m.close()

    def test_returns_self(self):
        """inset(connectors=True) still returns the map for chaining."""
        m = self._framed()
        assert m.inset(connectors=True) is m
        m.close()

    def test_connectors_reachable(self):
        """The drawn connectors are kept on the map for later restyle/removal."""
        m = self._framed()
        m.inset(connectors=True)
        assert len(m.inset_connectors) == 2
        assert all(isinstance(c, ConnectionPatch) for c in m.inset_connectors)
        m.close()

    def test_no_connectors_when_box_absent(self):
        """When the locator cannot place the map's box, no connectors are drawn (nothing to point at)."""
        from digitalearth.static.view import projections

        m = Map(crs=projections.orthographic(0, 0))
        m.set_bounds(
            [2.0e7, 2.0e7, 3.0e7, 3.0e7]
        )  # far off the limb -> box has no image
        m.inset(crs=4326, connectors=True)
        assert _connectors(m) == []
        m.close()
