"""The ground as a solid: a block of terrain, cuts along it, and profiles through a volume."""

import numpy as np
import pytest
from pyramids.dataset import Dataset, GeoReference

from digitalearth.base.sources import get_source
from digitalearth.three_d import Scene3D

pv = pytest.importorskip("pyvista")


def _hill(gap=False, epsg=32631):
    """Return a 1 km relief from 100 m in the west to 290 m in the east."""
    rows = np.tile(100 + np.arange(20) * 10.0, (20, 1)).astype("float32")
    if gap:
        rows[8:12, 8:12] = -9999
    return Dataset.from_array(
        rows,
        geo_ref=GeoReference(geo=(0, 50, 0, 1000, 0, -50), epsg=epsg),
        no_data_value=-9999,
    )


@pytest.fixture
def scene():
    """Yield an off-screen scene."""
    with Scene3D(off_screen=True, window_size=(200, 200)) as built:
        yield built


def _block(scene):
    """Return the actor under a solid terrain."""
    actors = [a for a in scene.plotter.actors.values() if isinstance(a, pv.Actor)]
    return next(a for a in actors if not a.pickable)


class TestSolidTerrain:
    """`terrain(base=)`."""

    @pytest.mark.parametrize("asked", [{}, {"bands": 4}])
    def test_it_is_closed_down_to_its_base(self, scene, asked):
        """With the relief itself left as it was."""
        scene.terrain(_hill(), base=-50, name="t", **asked)
        sides = _block(scene).mapper.dataset
        assert sides.bounds[4] == -50
        assert sides.bounds[5] == pytest.approx(290)
        assert scene.mesh_of("t").bounds[4:] == pytest.approx((100, 290))

    @pytest.mark.parametrize(
        "low, high, gap",
        [
            pytest.param(100, 290, True, id="missing cells"),
            pytest.param(100, 100, False, id="flat"),
        ],
    )
    def test_the_block_is_the_same_under_bands(self, low, high, gap):
        """The bands are cut from the relief that the block was closed under."""
        blocks, reliefs = [], []
        for bands in (None, 4):
            with Scene3D(off_screen=True) as scene:
                rows = np.tile(np.linspace(low, high, 20), (20, 1))
                if gap:
                    rows[8:12, 8:12] = np.nan
                scene.terrain(get_source(rows), base=0, bands=bands, name="t")
                blocks.append(_block(scene).mapper.dataset.copy())
                flat = _solid(scene.mesh_of("t")).project_points_to_plane(
                    normal=(0, 0, 1)
                )
                reliefs.append(flat.area)
        assert blocks[0] == blocks[1]
        assert reliefs[0] == pytest.approx(reliefs[1])

    def test_no_block_is_left_when_there_is_nothing_to_cut_into_bands(self, scene):
        """The middle of three by three touches all four squares, so the layer is skipped."""
        rows = np.ones((3, 3))
        rows[1, 1] = np.nan
        scene.terrain(get_source(rows), base=0, bands=2)
        assert scene.layers == []
        assert not [a for a in scene.plotter.actors.values() if isinstance(a, pv.Actor)]

    def test_a_hole_has_walls(self, scene):
        """It goes all the way through."""
        scene.terrain(_hill(gap=True), base=0, name="t")
        whole = pv.merge(
            [_block(scene).mapper.dataset, _solid(scene.mesh_of("t"))]
        ).clean()
        edges = whole.extract_feature_edges(
            boundary_edges=True,
            feature_edges=False,
            manifold_edges=False,
            non_manifold_edges=False,
        )
        assert edges.n_cells == 0

    def test_it_goes_with_its_terrain(self, scene):
        """Hidden, shown and removed."""
        scene.terrain(_hill(), base=0, name="t")
        sides = _block(scene)
        scene.set_visible("t", False)
        assert not sides.GetVisibility()
        scene.remove_layer("t")
        assert sides not in scene.plotter.actors.values()

    def test_a_relief_with_no_whole_cell_has_no_block(self, scene):
        """Every one of its cells touches a gap."""
        values = np.full((3, 3), 5.0)
        values[1, 1] = np.nan
        scene.terrain(values, base=0, name="t")
        actors = [a for a in scene.plotter.actors.values() if isinstance(a, pv.Actor)]
        assert all(actor.pickable for actor in actors)

    def test_a_base_above_the_ground_is_refused(self, scene):
        """There would be nothing to stand on it."""
        hill = _hill()
        with pytest.raises(ValueError, match="base=150"):
            scene.terrain(hill, base=150)


def _solid(mesh):
    """Return a relief without its gaps."""
    from digitalearth.three_d.core.actors import without_gaps

    return without_gaps(mesh).extract_surface(algorithm="dataset_surface")


class TestCutAtTheGround:
    """`clip_to(surface=)`."""

    CUBE = {"origin": (0, 0, 0), "spacing": (100, 100, 50)}

    @pytest.mark.parametrize(("keep", "middle"), [("below", 0), ("above", 400)])
    def test_a_volume_is_cut_by_a_terrain(self, scene, keep, middle):
        """Along the slope, on the side asked for."""
        scene.terrain(_hill(), name="t")
        scene.volume(
            np.random.default_rng(0).random((8, 10, 10)), **self.CUBE, name="v"
        )
        cut = scene.clip_to("v", surface="t", keep=keep).mapper.dataset
        away = cut.points[:, 2] - (100 + (cut.points[:, 0] - 25) / 5)
        assert (away.max() if keep == "below" else -away.min()) < 1
        assert middle in np.round(cut.points[:, 2])

    def test_a_volume_all_beside_the_terrain(self, scene):
        """Leaves nothing."""
        scene.terrain(_hill(), name="t")
        scene.volume(
            np.ones((4, 4, 4)), origin=(9e4, 0, 0), spacing=(10, 10, 10), name="v"
        )
        assert scene.clip_to("v", surface="t") is None

    def test_what_lies_beside_the_terrain_goes(self, scene):
        """Nothing says how high the ground is there."""
        scene.terrain(_hill(), name="t")
        scene.volume(np.ones((8, 10, 20)), **self.CUBE, name="v")
        cut = scene.clip_to("v", surface="t").mapper.dataset
        assert cut.bounds[1] < 1100

    @pytest.mark.parametrize(
        ("asked", "message"),
        [
            ({}, "area or a surface"),
            ({"area": [(0, 0), (1, 0), (1, 1)], "surface": "t"}, "area or a surface"),
            ({"surface": "t", "keep": "left"}, "keep="),
        ],
    )
    def test_what_is_refused(self, scene, asked, message):
        """Nothing to cut with, both, and a side there is not."""
        scene.terrain(_hill(), name="t")
        scene.volume(np.ones((8, 10, 10)), **self.CUBE, name="v")
        with pytest.raises(ValueError, match=message):
            scene.clip_to("v", **asked)


class TestProfileThroughAVolume:
    """`profile()` of a cube."""

    @pytest.fixture
    def cloud(self, scene):
        """Return a scene with a cube whose value is its level, 50 m thick."""
        cube = np.repeat([1.0, 2, 3, 4], 100).reshape(4, 10, 10)
        scene.volume(cube, spacing=(100, 100, 50), name="v")
        return scene

    def test_along_a_line_with_heights(self, cloud):
        """From the bottom corner to the top one."""
        walk = cloud.profile("v", [(50, 50, 10), (950, 50, 190)], n=4)
        assert walk.values.tolist() == [1, 2, 3, 4]

    def test_at_one_height(self, cloud):
        """For a line without any."""
        walk = cloud.profile("v", [(50, 50), (950, 50)], n=3, height=160)
        assert walk.values.tolist() == [4, 4, 4]
        assert walk.distance[-1] == pytest.approx(900)

    def test_down_a_well(self, cloud):
        """The distance is the depth."""
        walk = cloud.profile("v", [(50, 50, 200), (50, 50, 0)], n=5)
        assert walk.distance[-1] == pytest.approx(200)
        assert walk.values[0] == 4

    def test_outside_there_is_no_value(self, cloud):
        """And a gap in the chart."""
        walk = cloud.profile("v", [(-500, 50), (500, 50)], n=3)
        assert np.isnan(walk.values[0])
        assert walk.values[-1] == 3
