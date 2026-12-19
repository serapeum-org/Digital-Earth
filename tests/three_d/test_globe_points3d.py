"""Point markers draped on the 3-D sphere (geovista Transform.from_points).

`Scene3D.globe_points(lons, lats)` places markers on the globe surface — the sphere analogue of the flat point
layers — via `geovista.Transform.from_points`, which returns a plain `PolyData` added on the existing plain
plotter (no GeoPlotter). Optionally coloured by a per-point `values` array. Its own drawn kind. Headless; needs
the `3d` extra (geovista).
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
        A fresh scene to drape points onto.
    """
    built = Scene3D(off_screen=True)
    yield built
    built.close()


class TestGlobePoints:
    """`globe_points` drapes markers on the sphere as its own layer."""

    def test_points_are_draped_as_their_own_kind(self, scene):
        """Lon/lat markers draw a `globe_points` layer with one point per coordinate (GV6).

        Args:
            scene: The scene under test.
        """
        lons = [-20.0, 0.0, 30.0, 60.0]
        lats = [10.0, 40.0, -15.0, 50.0]
        scene.globe_points(lons, lats, name="pts")
        assert scene.get_layer("pts").kind == "globe_points", scene.get_layer(
            "pts"
        ).kind
        assert scene.renderer.drawn["pts"][0].n_points == len(lons), (
            scene.renderer.drawn["pts"][0].n_points
        )

    def test_points_can_be_coloured_by_a_value_field(self, scene):
        """A per-point `values` array is carried onto the markers as the colour scalar (GV6).

        Args:
            scene: The scene under test.
        """
        lons = [-20.0, 0.0, 30.0]
        lats = [10.0, 40.0, -15.0]
        scene.globe_points(lons, lats, values=[1.0, 2.0, 3.0], name="pts")
        poly = scene.renderer.drawn["pts"][0]
        assert poly.n_points == 3, poly.n_points
        assert poly.active_scalars is not None, "coloured points carry no scalar"

    def test_mismatched_lon_lat_lengths_are_refused(self, scene):
        """`lons` and `lats` must be the same length, else the markers are refused (GV6).

        Args:
            scene: The scene under test.
        """
        lons = [0.0, 40.0, 80.0]
        lats = [0.0, 40.0]
        with pytest.raises(ValueError, match="globe_points"):
            scene.globe_points(lons, lats)

    def test_globe_points_draw_on_an_already_geographic_scene(self, scene):
        """When the scene is already EPSG:4326, the markers draw without re-adopting the CRS (GV6).

        Args:
            scene: The scene under test.
        """
        scene.display_crs = "EPSG:4326"
        scene.globe_points([0.0, 40.0], [0.0, 40.0], name="pts")
        assert scene.renderer.drawn["pts"][0].n_points == 2, scene.renderer.drawn[
            "pts"
        ][0].n_points

    def test_globe_points_refuses_a_non_geographic_scene(self, scene):
        """Points sit on the WGS84 sphere, so a scene already drawn in another CRS is refused (GV6).

        Args:
            scene: The scene under test.
        """
        scene.display_crs = "EPSG:3857"
        with pytest.raises(ValueError, match="globe_points"):
            scene.globe_points([0.0, 40.0], [0.0, 40.0])
