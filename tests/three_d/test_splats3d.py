"""Gaussian splats: `gaussian_splats()`."""

import numpy as np
import pytest

from digitalearth.three_d import Scene3D

pv = pytest.importorskip("pyvista")

RED, GREEN, BLUE = (1.0, 0, 0), (0, 1.0, 0), (0, 0, 1.0)


@pytest.fixture
def scene():
    """Yield an off-screen scene seen from above, 8 units high."""
    with Scene3D(off_screen=True, window_size=(200, 200)) as built:
        built.plotter.background_color = "black"
        yield built


def _seen(scene, towards=(0, 0, -1), up=(0, 1, 0)):
    """Return the picture from 10 units away, 25 pixels to a unit."""
    plotter = scene.plotter
    plotter.camera_position = [tuple(-10 * np.array(towards)), (0, 0, 0), up]
    plotter.camera.parallel_projection = True
    plotter.camera.parallel_scale = 4
    plotter.camera.clipping_range = (0.1, 100)
    return scene.screenshot()[..., :3].astype(int)


def _spread(picture, channel=0):
    """Return how wide and how tall what is bright in a picture is."""
    rows, columns = np.nonzero(picture[..., channel] > 60)
    return int(np.ptp(columns)), int(np.ptp(rows))


class TestShape:
    """Size and direction."""

    def test_a_size_is_its_standard_deviation(self, scene):
        """Along each of its own axes."""
        scene.gaussian_splats([[0, 0, 0]], [[1, 0.5, 0.5]], colors=[RED], name="s")
        row = _seen(scene)[100, :, 0] / 255
        away = np.abs(np.arange(200) - 99.5) / 25
        at_one = row[np.argmin(np.abs(away - 1))]
        assert at_one / row.max() == pytest.approx(np.exp(-0.5), abs=0.05)

    def test_a_rotation_turns_it(self, scene):
        """A quarter about the vertical, however long the quaternion is."""
        turn = [[2, 0, 0, 2]]
        scene.gaussian_splats(
            [[0, 0, 0]], [[1, 0.2, 0.2]], rotations=turn, colors=[RED]
        )
        width, height = _spread(_seen(scene))
        assert height > 3 * width

    def test_one_number_is_a_ball(self, scene):
        """The same in every direction."""
        scene.gaussian_splats([[0, 0, 0]], 0.5, colors=[RED])
        width, height = _spread(_seen(scene))
        assert abs(width - height) <= 1


class TestDepth:
    """What is in front."""

    @pytest.mark.parametrize("first", [0, 1])
    def test_the_nearer_one_covers_the_other(self, scene, first):
        """From either side, in whichever order they are listed."""
        order = [first, 1 - first]
        places = np.array([[0, 0, 1.0], [0, 0, -1.0]])[order]
        colours = np.array([RED, GREEN])[order]
        scene.gaussian_splats(places, 1.0, colors=colours)
        above = _seen(scene)[100, 100]
        assert above[0] > 200 > above[1]
        below = _seen(scene, towards=(0, 0, 1))[100, 100]
        assert below[1] > 200 > below[0]

    def test_an_opacity_lets_it_through(self, scene):
        """Half of what is behind."""
        scene.gaussian_splats(
            [[0, 0, 1], [0, 0, -1]], 1.0, colors=[RED, GREEN], opacities=[0.5, 1]
        )
        red, green, _ = _seen(scene)[100, 100]
        assert red == pytest.approx(127, abs=8)
        assert green == pytest.approx(127, abs=8)

    def test_a_solid_layer_hides_what_is_behind_it(self, scene):
        """Such as a terrain."""
        scene.add_mesh(
            pv.Plane(center=(0, 0, 2), i_size=9, j_size=9), color="blue", lighting=False
        )
        scene.gaussian_splats([[0, 0, 0]], 1.0, colors=[RED])
        assert _seen(scene)[100, 100].tolist() == [0, 0, 255]


class TestPlace:
    """`transform=`."""

    def test_it_moves_turns_and_scales(self, scene):
        """The splats with their places."""
        quarter = np.array([[0, -2, 0, 1], [2, 0, 0, 0], [0, 0, 2, 0], [0, 0, 0, 1.0]])
        scene.gaussian_splats(
            [[1, 0, 0]], [[0.5, 0.1, 0.1]], colors=[RED], transform=quarter, name="s"
        )
        assert scene.mesh_of("s").points[0].tolist() == [1, 2, 0]
        width, height = _spread(_seen(scene))
        assert height > 3 * width
        assert height > 25

    def test_a_capture_with_y_down_is_stood_upright(self, scene):
        """A turn, which may not mirror it."""
        mirror = np.diag([1, 1, -1, 1.0])
        with pytest.raises(ValueError, match="transform="):
            scene.gaussian_splats([[0, 0, 0]], 1.0, transform=mirror)


class TestLayer:
    """A layer like any other."""

    def test_it_is_named_hidden_and_removed(self, scene):
        """And drawn again."""
        scene.gaussian_splats([[0, 0, 0]], 1.0, colors=[RED], name="scan")
        scene.set_visible("scan", False)
        assert _seen(scene).max() == 0
        scene.set_visible("scan", True)
        assert _seen(scene)[100, 100, 0] > 200
        scene.remove_layer("scan")
        assert [_seen(scene).max() for _ in range(3)] == [0, 0, 0]

    def test_other_layers_are_mixed_as_before_once_the_last_is_gone(self, scene):
        """Not while another scan is still there."""
        for name, height in {"a": 0, "b": 3}.items():
            scene.gaussian_splats([[0, 0, height]], 1.0, colors=[RED], name=name)
        renderer = scene.plotter.renderer
        assert not renderer.GetUseOIT()
        scene.remove_layer("a")
        _seen(scene)
        assert not renderer.GetUseOIT()
        scene.remove_layer("b")
        assert _seen(scene).max() == 0
        assert renderer.GetUseOIT()

    def test_whole_numbers_are_colours_up_to_255(self, scene):
        """And no colour is white."""
        scene.gaussian_splats(
            [[0, 0, 0]], 1.0, colors=np.array([[0, 0, 255]], "uint8"), name="b"
        )
        assert _seen(scene)[100, 100].tolist() == pytest.approx([0, 0, 255], abs=5)
        scene.remove_layer("b")
        scene.gaussian_splats([[0, 0, 0]], 1.0)
        assert _seen(scene)[100, 100].min() > 240

    def test_what_is_not_a_number_is_left_out(self, scene):
        """The rest is drawn."""
        scene.gaussian_splats([[0, 0, 0], [np.nan, 0, 0]], [1.0, 1.0], name="s")
        assert scene.mesh_of("s").n_points == 1

    def test_nothing_to_draw(self, scene):
        """Is skipped."""
        scene.gaussian_splats(np.zeros((0, 3)), 1.0)
        assert scene.layer_ids == []

    @pytest.mark.parametrize(
        ("asked", "message"),
        [
            ({"scales": [1.0, 2.0]}, "scales="),
            ({"scales": 0.0}, "scales="),
            ({"rotations": [[1, 0, 0]]}, "rotations="),
            ({"rotations": [[0, 0, 0, 0]]}, "rotations="),
            ({"colors": [[1, 0]]}, "colors="),
            ({"opacities": [0.5, 0.5]}, "opacities="),
            ({"opacities": 3.0}, "opacities="),
            ({"transform": np.eye(3)}, "transform="),
        ],
    )
    def test_what_is_refused(self, scene, asked, message):
        """Numbers that do not fit the splats."""
        held = {"scales": 1.0, **asked}
        with pytest.raises(ValueError, match=message):
            scene.gaussian_splats([[0, 0, 0]], **held)
