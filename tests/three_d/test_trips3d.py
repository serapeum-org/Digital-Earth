"""Things moving along their paths: where they are at each moment, on a map, a terrain and a globe."""

import geopandas as gpd
import numpy as np
import pytest
from pyramids.dataset import Dataset, GeoReference
from shapely.geometry import LineString, Point

from digitalearth.three_d import Scene3D

pytest.importorskip("pyvista")


def _trips(crs=32631, scale=1.0):
    """Return a trip east over a minute and one north that starts half way through it."""
    paths = [[(0, 500), (300, 500), (900, 500)], [(500, 0), (500, 900)]]
    return gpd.GeoDataFrame(
        {"t": [[0, 30, 60], [30, 90]]},
        geometry=[LineString(np.array(path) * scale) for path in paths],
        crs=crs,
    )


class TestTrips:
    """`trips()` and `set_time()`."""

    def test_a_trail_reaches_back_from_where_it_is(self):
        """By time, not by distance: the second half of the first trip is twice as fast."""
        with Scene3D() as scene:
            scene.trips(_trips(), timestamps="t", trail_length=30, time=45, name="t")
            first = scene.mesh_of("t").points[:, :2]
            east = first[first[:, 1] == 500]
            assert (east[:, 0].min(), east[:, 0].max()) == pytest.approx((150, 600))

    def test_the_trail_fades(self):
        """From full at the head to nothing at its end."""
        with Scene3D() as scene:
            scene.trips(
                _trips().iloc[:1], timestamps="t", trail_length=30, time=30, name="t"
            )
            mesh = scene.mesh_of("t")
            order = np.argsort(mesh.points[:, 0])
            strength = mesh["strength"][order]
            assert strength[0] == pytest.approx(0)
            assert strength[-1] == pytest.approx(1)
            assert (np.diff(strength) > 0).all()

    def test_the_head_stops_at_the_end_and_the_trail_runs_out(self):
        """After its last time, then the trip is gone, and another moment brings it back."""
        one = _trips().iloc[:1]
        with Scene3D() as scene:
            scene.trips(one, timestamps="t", trail_length=30, time=60, name="t")
            with_head = len(scene.plotter.actors)
            scene.set_time(75)
            assert len(scene.plotter.actors) == with_head - 1
            assert scene.mesh_of("t").bounds[1] == 900
            scene.set_time(500)
            assert "t" in scene.layer_ids
            assert scene.mesh_of("t").n_points == 1
            scene.set_time(30)
            assert scene.mesh_of("t").bounds[1] == 300

    def test_it_follows_a_terrain(self):
        """The trail between two far vertices lies on the relief between them."""
        ramp = np.tile(np.arange(20.0) * 10, (20, 1)).astype("float32")
        ground = Dataset.from_array(
            ramp,
            geo_ref=GeoReference(geo=(0.0, 50.0, 0.0, 1000.0, 0.0, -50.0), epsg=32631),
        )
        with Scene3D() as scene:
            scene.terrain(ground)
            scene.trips(
                _trips().iloc[1:],
                timestamps="t",
                trail_length=60,
                drape=True,
                offset=0,
                name="t",
            )
            assert np.allclose(
                scene.mesh_of("t").points[:, 2], (500 - 25) / 5, atol=0.01
            )

    def test_it_follows_a_globe(self):
        """On the sphere all the way."""
        pytest.importorskip("geovista")
        with Scene3D() as scene:
            scene.globe_points([0.0], [0.0])
            scene.trips(_trips(4326, 0.1), timestamps="t", trail_length=60, name="t")
            radii = np.linalg.norm(scene.mesh_of("t").points, axis=1)
            assert np.allclose(radii, 1.001, atol=1e-3)

    def test_hiding_it_hides_the_marker(self):
        """The marker is a second actor."""
        with Scene3D() as scene:
            scene.trips(_trips(), timestamps="t", name="t")
            scene.set_visible("t", False)
            assert not any(a.GetVisibility() for a in scene.plotter.actors.values())

    @pytest.mark.parametrize("times, error", [("when", KeyError), ("name", ValueError)])
    def test_what_is_refused(self, times, error):
        """A column that is not there, or holds the wrong number of times."""
        trips = _trips().assign(name=[[1.0], [2.0]])
        with Scene3D() as scene, pytest.raises(error, match="trips"):
            scene.trips(trips, timestamps=times)

    def test_the_first_moment_and_no_trail_show_the_marker(self):
        """There is a place to be before there is a way behind it."""
        one = _trips().iloc[:1]
        with Scene3D() as scene:
            scene.trips(one, timestamps="t", time=0, name="t")
            assert scene.mesh_of("t").points[0].tolist() == [0, 500, 0]
            assert scene.actor_of("t").prop.opacity == 1
            scene.trips(one, timestamps="t", trail_length=0, time=30, name="u")
            assert scene.mesh_of("u").points[0].tolist() == [300, 500, 0]

    def test_an_opacity_applies_to_the_trail_and_the_marker(self):
        """On top of the fading."""
        with Scene3D() as scene:
            scene.trips(_trips(), timestamps="t", opacity=0.5, name="t")
            markers = [
                a for a in scene.plotter.actors.values() if a.prop.opacity == 0.5
            ]
            assert len(markers) == 1

    def test_a_feature_without_a_path_is_left_out(self):
        """Missing or empty, beside one that has a way to go."""
        trips = gpd.GeoDataFrame(
            {"t": [[0, 9], [0, 9], [0, 9]]},
            geometry=[None, LineString(), LineString([(0, 0), (9, 0)])],
        )
        with Scene3D() as scene:
            scene.points(np.array([[0, 0]]), name="stop")
            scene.trips(trips, timestamps="t", time=3, name="t").set_time(6)
            assert scene.mesh_of("t").bounds[1] == pytest.approx(6)

    def test_paths_in_one_colour_that_stand_still_in_places(self):
        """A step of no length is passed over, and a path of none is left out."""
        paths = gpd.GeoDataFrame(
            geometry=[
                LineString([(0, 0, 0), (0, 0, 0), (9, 0, 0)]),
                LineString([(50, 0, 0), (50, 0, 0)]),
            ]
        )
        with Scene3D() as scene:
            scene.trajectories(paths, color="red", radius=1, name="p")
            assert scene.mesh_of("p").bounds[1] == pytest.approx(9)
            assert scene.actor_of("p").prop.color.name == "red"


class TestTracedParticles:
    """`trips()` with the paths `trace_particles()` of pyramids works out."""

    def test_a_particle_follows_a_flow_that_changes(self):
        """A wind that rises evenly from 0 to 10 m/s over an hour carries it 4.5 km in half an hour, 18 km in all."""
        still, windy = np.zeros((40, 40)), np.full((40, 40), 10.0)
        flow = Dataset.from_array(
            np.stack([still, windy, still, still]),
            geo_ref=GeoReference(
                top_left_corner=(0.0, 40_000.0), cell_size=1000.0, epsg=32633
            ),
            no_data_value=-9999.0,
        )
        start = gpd.GeoDataFrame(geometry=[Point(2000.0, 20_000.0)], crs=32633)
        paths = flow.vector.trace_particles(
            u_bands=[0, 1],
            v_bands=[2, 3],
            times=[0.0, 3600.0],
            seeds=start,
            duration=3600.0,
        )
        with Scene3D() as scene:
            scene.trips(paths, trail_length=900, time=1800, name="p")
            assert scene.mesh_of("p").bounds[1] == pytest.approx(6500, abs=1)
            scene.set_time(3600)
            assert scene.mesh_of("p").bounds[1] == pytest.approx(20_000, abs=1)
