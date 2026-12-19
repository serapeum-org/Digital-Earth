"""Great-circle (geodesic) lines on the 3-D sphere (geovista geodesic.line).

`Scene3D.geodesic_line(lons, lats)` draws a curved great-circle polyline on the globe — a flight path or a region
frame — via `geovista.geodesic.line`, which returns a plain `PolyData` added on the existing plain plotter (no
GeoPlotter). Its own drawn kind, so it round-trips and hides/removes like any layer. Headless; needs the `3d`
extra (geovista).
"""

# ruff: noqa: E402
import numpy as np
import pytest

pytest.importorskip("geovista")

from digitalearth.three_d import Scene3D


@pytest.fixture
def scene():
    """Yield an off-screen scene, closed on the way out.

    Yields:
        A fresh scene to draw geodesic lines into.
    """
    built = Scene3D(off_screen=True)
    yield built
    built.close()


class TestGeodesicLine:
    """`geodesic_line` draws a great-circle polyline as its own layer."""

    def test_a_geodesic_line_is_drawn_as_its_own_kind(self, scene):
        """Two lon/lat points draw a densified great-circle line of kind `geodesic_line` (GV5).

        Args:
            scene: The scene under test.

        Test scenario:
            A line from (0, 0) to (40, 40) comes back as a `geodesic_line` layer whose mesh carries more points
            than the two endpoints — geovista densifies the great circle between them.
        """
        scene.geodesic_line([0.0, 40.0], [0.0, 40.0], name="gc")
        assert "gc" in scene.layer_ids, list(scene.layer_ids)
        assert scene.get_layer("gc").kind == "geodesic_line", scene.get_layer("gc").kind
        assert scene.renderer.drawn["gc"][0].n_points > 2, scene.renderer.drawn["gc"][
            0
        ].n_points

    def test_npts_controls_the_densification(self, scene):
        """`npts=` sets how densely each great-circle segment is sampled (GV5).

        Args:
            scene: The scene under test.

        Test scenario:
            `npts` is the number of points *per segment*, so a two-point (one-segment) line with `npts=16`
            comes back with 17 points (the segment's 16 plus the shared endpoint) — and more than a smaller
            `npts` would give.
        """
        scene.geodesic_line([0.0, 40.0], [0.0, 40.0], npts=16, name="gc")
        assert scene.renderer.drawn["gc"][0].n_points == 17, scene.renderer.drawn["gc"][
            0
        ].n_points

    def test_close_joins_the_last_point_to_the_first(self, scene):
        """`close=True` frames a closed region by joining the final vertex back to the first (GV5).

        Args:
            scene: The scene under test.

        Test scenario:
            A triangle of lon/lat corners drawn with `close=True` draws without error and produces a line mesh;
            the closing segment is what makes it a frame rather than an open path.
        """
        scene.geodesic_line(
            [-20.0, 40.0, 10.0], [10.0, 10.0, 50.0], close=True, name="frame"
        )
        assert scene.renderer.drawn["frame"][0].n_points > 3, scene.renderer.drawn[
            "frame"
        ][0].n_points

    def test_mismatched_lon_lat_lengths_are_refused(self, scene):
        """`lons` and `lats` must be the same length, else the line is refused (GV5).

        Args:
            scene: The scene under test.
        """
        lons = [0.0, 40.0, 80.0]
        lats = [0.0, 40.0]
        with pytest.raises(ValueError, match="geodesic_line"):
            scene.geodesic_line(lons, lats)

    def test_a_geodesic_line_draws_on_an_already_geographic_scene(self, scene):
        """When the scene is already EPSG:4326, the line draws without re-adopting the CRS (GV5).

        Args:
            scene: The scene under test.

        Test scenario:
            With the scene's display CRS already pinned to EPSG:4326 (as a prior globe would leave it), the
            great-circle line draws normally — neither adopting the CRS nor raising.
        """
        scene.display_crs = "EPSG:4326"
        scene.geodesic_line([0.0, 40.0], [0.0, 40.0], name="gc")
        assert scene.renderer.drawn["gc"][0].n_points > 2, scene.renderer.drawn["gc"][
            0
        ].n_points

    def test_a_geodesic_line_refuses_a_non_geographic_scene(self, scene):
        """A geodesic line needs an EPSG:4326 sphere, so a scene already drawn in another CRS is refused (GV5).

        Args:
            scene: The scene under test.

        Test scenario:
            With the scene's display CRS pinned to EPSG:3857 (a flat projected scene), drawing a great-circle
            line is refused — it draws on the WGS84 sphere, which that scene is not.
        """
        scene.display_crs = "EPSG:3857"
        with pytest.raises(ValueError, match="geodesic_line"):
            scene.geodesic_line([0.0, 40.0], [0.0, 40.0])
