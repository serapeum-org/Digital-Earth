"""Pointing the camera at places, tours, and layers raised above a globe."""

import numpy as np
import pytest
from pyramids.dataset import Dataset, GeoReference

from digitalearth.base.spec import Camera
from digitalearth.three_d import Scene3D

pytest.importorskip("pyvista")


def _plateau(epsg=32631, x0=500_000.0, y0=5_000_000.0, cell=100.0):
    """Return a flat raster 400 m up."""
    return Dataset.from_array(
        np.full((20, 20), 400.0, "float32"),
        geo_ref=GeoReference(geo=(x0, cell, 0.0, y0, 0.0, -cell), epsg=epsg),
    )


class TestLookAt:
    """`look_at()`."""

    def test_on_a_map_it_looks_at_the_ground_there(self):
        """The terrain's height as it is shown, from the distance and direction asked for."""
        with Scene3D() as scene:
            scene.terrain(_plateau(), z_exaggeration=2)
            scene.look_at(
                501_000, 4_999_000, distance=3000, bearing=90, pitch=60, crs=32631
            )
            camera = scene.camera
            assert camera.focal_point == pytest.approx(
                (501_000, 4_999_000, 800), abs=0.1
            )
            assert camera.distance == pytest.approx(3000)
            # Facing east means standing to the west.
            assert camera.azimuth == pytest.approx(270)
            assert camera.elevation == pytest.approx(30)

    def test_what_is_not_given_stays(self):
        """Moving to another place keeps the view's direction and distance."""
        with Scene3D() as scene:
            scene.terrain(_plateau())
            scene.look_at(
                500_500, 4_999_500, distance=900, bearing=20, pitch=40, crs=32631
            )
            before = scene.camera
            after = scene.look_at(501_000, 4_999_000, crs=32631).camera
            assert (after.azimuth, after.elevation, after.distance) == pytest.approx(
                (before.azimuth, before.elevation, before.distance)
            )

    def test_a_distance_is_metres_on_a_geographic_map(self):
        """As heights are."""
        with Scene3D() as scene:
            scene.terrain(_plateau(4326, 5.0, 50.0, 0.01))
            assert scene.look_at(
                5.1, 49.9, distance=11_132
            ).camera.distance == pytest.approx(0.1)

    @pytest.mark.parametrize("bearing, top", [(0, (0, 0, 1)), (90, (0, 1, 0))])
    def test_on_a_globe_the_place_comes_to_the_middle(self, bearing, top):
        """With the bearing at the top of the picture."""
        pytest.importorskip("geovista")
        with Scene3D() as scene:
            scene.globe_points([0.0], [0.0])
            camera = scene.look_at(0, 0, distance=1.5, bearing=bearing).camera
            assert camera.position == pytest.approx((2.5, 0, 0), abs=1e-9)
            assert camera.view_up == pytest.approx(top, abs=1e-9)

    @pytest.mark.parametrize(
        "asked, message", [({"distance": 0}, "distance"), ({"pitch": 200}, "pitch")]
    )
    def test_what_is_refused(self, asked, message):
        """A camera that could not be placed."""
        with Scene3D() as scene, pytest.raises(ValueError, match=message):
            scene.look_at(0, 0, **asked)


class TestTour:
    """`tour()`."""

    def test_it_writes_a_frame_for_each_moment(self, tmp_path):
        """Half a second at 8 frames a second is 4 steps, so 5 frames, ending at the last viewpoint."""
        from PIL import Image

        file = tmp_path / "fly.gif"
        with Scene3D(off_screen=True, window_size=(120, 90)) as scene:
            scene.terrain(_plateau())
            stops = [
                {
                    "center": [500_500, 4_999_500],
                    "distance": 5000,
                    "pitch": 0,
                    "bearing": 0,
                },
                {
                    "center": [501_500, 4_998_500],
                    "distance": 900,
                    "pitch": 70,
                    "duration": 500,
                },
            ]
            assert scene.tour(stops, str(file), fps=8, crs=32631) == str(file)
            assert scene.camera.focal_point[:2] == pytest.approx((501_500, 4_998_500))
        assert Image.open(file).n_frames == 5

    def test_a_viewpoint_found_by_hand_can_be_used(self, tmp_path):
        """`scene.camera` is a keyframe."""
        with Scene3D(off_screen=True, window_size=(60, 40)) as scene:
            scene.terrain(_plateau())
            here = scene.camera
            there = Camera(
                position=(5e5, 5e6, 9e3), focal_point=(5e5, 5e6, 0), view_up=(0, 1, 0)
            )
            scene.tour([here, there], str(tmp_path / "a.gif"), fps=1)
            assert scene.camera.position == pytest.approx(there.position)

    @pytest.mark.parametrize(
        "stops, message",
        [
            ([{"center": [0, 0]}], "at least 2"),
            ([{"zoom": 3}, {}], "'distance'"),
            ([{"centre": [0, 0]}, {}], "did you mean 'center'"),
            ([3, 4], "Camera or a mapping"),
        ],
    )
    def test_what_is_refused(self, stops, message, tmp_path):
        """Before a file is opened."""
        file = tmp_path / "no.gif"
        file_name = str(file)
        with (
            Scene3D(off_screen=True) as scene,
            pytest.raises(ValueError, match=message),
        ):
            scene.tour(stops, file_name)
        assert not file.exists()


class TestLevelsOnAGlobe:
    """`offset=` on the verbs that draw a globe."""

    @pytest.mark.parametrize("name", ["globe", "line", "points", "curvilinear"])
    def test_a_layer_is_raised(self, name):
        """To the height asked for, all the way round."""
        pytest.importorskip("geovista")
        world = Dataset.from_array(
            np.ones((18, 36), "float32"),
            geo_ref=GeoReference(geo=(-180.0, 10.0, 0.0, 90.0, 0.0, -10.0), epsg=4326),
        )
        lon, lat = np.meshgrid(np.arange(0.0, 50, 10), np.arange(0.0, 40, 10))
        with Scene3D() as scene:
            {
                "globe": lambda: scene.globe(world, coastlines=False, offset=0.25),
                "line": lambda: scene.geodesic_line([0, 90], [0, 0], offset=0.25),
                "points": lambda: scene.globe_points([0, 90], [0, 0], offset=0.25),
                "curvilinear": lambda: scene.globe_curvilinear(
                    lon, lat, lon, offset=0.25
                ),
            }[name]()
            radii = np.linalg.norm(scene.mesh_of(scene.layer_ids[0]).points, axis=1)
            assert np.allclose(radii, 1.25, atol=0.01)
