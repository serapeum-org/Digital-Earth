"""Tests for the 3-D multi-panel compositor (digitalearth.three_d.grid) — TD-16.

Gated on the optional ``3d`` extra (pyvista). Checks that several scenes compose into one subplot window, that
each cell is drawn, and that the layout is validated.
"""

import numpy as np
import pytest
from matplotlib.figure import Figure

pv = pytest.importorskip("pyvista")

from digitalearth.base.sources import get_source
from digitalearth.three_d import Scene3D, grid


def _scene(flip: bool = False) -> Scene3D:
    """A headless scene with one DEM terrain (optionally mirrored, so two cells differ)."""
    ramp = np.add.outer(np.arange(6.0), np.arange(6.0))
    scene = Scene3D(off_screen=True)
    scene.terrain(get_source(ramp[::-1] if flip else ramp))
    return scene


@pytest.fixture(autouse=True)
def _force_off_screen():
    """Render headless for every test."""
    prev = pv.OFF_SCREEN
    pv.OFF_SCREEN = True
    yield
    pv.OFF_SCREEN = prev


def test_grid_composes_scenes_into_subplots():
    """#TD-16: grid() places each scene in its own cell and renders the whole window."""
    plotter = grid([_scene(), _scene(flip=True)], shape=(1, 2), off_screen=True)
    assert len(plotter.renderers) == 2
    image = plotter.screenshot()
    assert image.ndim == 3
    assert bool(image.any())
    plotter.close()


def test_grid_defaults_to_a_single_row():
    """With no shape the scenes line up in one row."""
    plotter = grid([_scene(), _scene(), _scene()], off_screen=True)
    assert len(plotter.renderers) == 3
    plotter.close()


def test_grid_links_cameras_by_default():
    """link=True ties the cells' cameras together so the comparison moves as one."""
    plotter = grid([_scene(), _scene(flip=True)], shape=(1, 2), off_screen=True)
    # Linked renderers share one camera object across the cells.
    cameras = {id(renderer.camera) for renderer in plotter.renderers}
    assert len(cameras) == 1, "linked views must share one camera"
    plotter.close()


def test_grid_refuses_an_empty_sequence():
    """grid() needs at least one scene."""
    with pytest.raises(ValueError, match="at least one scene"):
        grid([], off_screen=True)


def test_grid_refuses_a_shape_too_small():
    """A shape with fewer cells than scenes is refused, naming the shape."""
    scenes = [_scene(), _scene(), _scene()]
    with pytest.raises(ValueError, match="cells for"):
        grid(scenes, shape=(1, 2), off_screen=True)


def _block(do=None) -> Scene3D:
    """Return a headless scene with a white slab and a block, and something done to it."""
    scene = Scene3D(off_screen=True)
    scene.add_mesh(pv.Box((-3, 3, -3, 3, -1, 0)), color="white")
    scene.add_mesh(pv.Cube(center=(0, 0, 1)), color="tan")
    if do is not None:
        do(scene)
    return scene


def _cells(read, *does, **settings) -> list:
    """Compose a scene for each thing to do, draw them, and return what is read from the renderer of each."""
    plotter = grid([_block(do) for do in does], off_screen=True, **settings)
    plotter.screenshot()
    state = [read(renderer) for renderer in plotter.renderers]
    plotter.close()
    return state


def _green(*does) -> list[int]:
    """Return how many pixels of each cell are green."""
    size = 200
    plotter = grid(
        [_block(do) for do in does],
        off_screen=True,
        window_size=(size * len(does), size),
    )
    picture = plotter.screenshot().astype(int)
    plotter.close()
    green = picture[..., 1] - picture[..., 0] > 90
    return green.reshape(size, len(does), size).sum(axis=(0, 2)).tolist()


def _lime_chart() -> Figure:
    """Return a chart that is mostly green."""
    figure = Figure(figsize=(2, 2))
    figure.add_subplot().axhspan(0, 1, color="lime")
    return figure


#: How each effect is seen on the renderer that has it.
EFFECTS = {
    # The usual pass stays when they are turned off. Shadows add two to it.
    "shadows": lambda renderer: (
        renderer._render_passes._pass_collection.GetNumberOfItems() > 1
    ),
    "ambient_occlusion": lambda renderer: renderer.GetPass() is not None,
    "depth_of_field": lambda renderer: renderer.GetPass() is not None,
    "transparency": lambda renderer: bool(renderer.GetUseDepthPeeling()),
    "hidden_line_removal": lambda renderer: bool(renderer.GetUseHiddenLineRemoval()),
}


def _colours(renderer) -> list[str]:
    """Return the colours of the lights of a renderer."""
    return [light.diffuse_color.name for light in renderer.lights]


def _sun(color):
    """Return what gives a scene a sun of a colour."""
    return lambda scene: scene.sun(azimuth=135, elevation=45, color=color)


class TestEachSceneKeepsWhatIsItsOwn:
    """The scenes of a grid share a window, and what one asks for is not for the others (#964)."""

    @pytest.mark.parametrize("cells", [(True, True), (True, False), (False, True)])
    @pytest.mark.parametrize("effect, seen", EFFECTS.items(), ids=EFFECTS)
    def test_an_effect(self, effect, seen, cells):
        """It is in the cells of the scenes that have it."""
        does = [(lambda s: getattr(s, effect)()) if on else None for on in cells]
        assert _cells(seen, *does) == list(cells)

    @pytest.mark.parametrize("effect, seen", EFFECTS.items(), ids=EFFECTS)
    def test_an_effect_turned_off_in_the_last_cell(self, effect, seen):
        """The other scene keeps it."""
        scenes = [_block(lambda s: getattr(s, effect)()) for _ in range(2)]
        plotter = grid(scenes, off_screen=True)
        getattr(scenes[1], effect)(False)
        left = [seen(renderer) for renderer in plotter.renderers]
        plotter.close()
        assert left == [True, False]

    @pytest.mark.parametrize("cells", [(True, True), (True, False), (False, True)])
    def test_stereo_is_for_the_whole_window(self, cells):
        """One scene that asks for it is enough, and one that does not leaves it on."""
        does = [(lambda s: s.stereo()) if on else None for on in cells]
        stereo = _cells(lambda r: bool(r.GetRenderWindow().GetStereoRender()), *does)
        assert stereo == [True, True]

    def test_a_sun_lights_its_own_scene(self):
        """The last one lit them all."""
        assert _cells(_colours, _sun("red"), _sun("blue")) == [["red"], ["blue"]]

    @pytest.mark.parametrize("sun_first", [True, False])
    def test_a_sun_leaves_the_usual_lights_of_the_other(self, sun_first):
        """Those of a scene that asked for nothing, and those of one with a light kit."""
        usual = _cells(lambda r: len(r.lights), None, None)[0]
        assert usual > 1
        for other in (None, lambda s: s.lightkit()):
            does = [_sun("red"), other] if sun_first else [other, _sun("red")]
            expected = [1, usual] if sun_first else [usual, 1]
            assert _cells(lambda r: len(r.lights), *does) == expected

    @pytest.mark.parametrize("cells", [(1, 1), (1, 0), (0, 1), (2, 1)])
    def test_a_lamp_lights_its_own_scene(self, cells):
        """It is added to the lights that are there."""

        def lamps(count):
            return lambda s: [s.light((2, 2, 4), color="lime") for _ in range(count)]

        lit = _cells(lambda r: _colours(r).count("lime"), *map(lamps, cells))
        assert lit == list(cells)

    @pytest.mark.parametrize("cells", [(True, True), (True, False), (False, True)])
    @pytest.mark.parametrize("what", ["chart", "inset", "sky"])
    def test_what_is_drawn_beside_the_data(self, what, cells, tmp_path):
        """A chart and an inset lie in a corner of the cell, and a sky is behind it."""
        ball = Scene3D(off_screen=True)
        ball.add_mesh(pv.Sphere(), color="lime", lighting=False)
        lime = np.full((32, 64, 3), (0, 255, 0), dtype="uint8")
        do = {
            "chart": lambda s: s.chart(_lime_chart()),
            "inset": lambda s: s.inset(ball),
            "sky": lambda s: s.environment(lime, show=True),
        }[what]
        seen = _green(*(do if on else None for on in cells))
        # The same as in a window of its own.
        alone = _green(do)[0]
        assert alone > 100
        assert seen == pytest.approx([alone * on for on in cells], rel=0.05)

    def test_an_inset_is_as_large_in_its_cell_as_in_a_window(self):
        """Its size and the gap beside it are shares of the cell."""
        ball = Scene3D(off_screen=True)
        ball.add_mesh(pv.Sphere())
        places = _cells(
            lambda renderer: renderer._de_inset.GetViewport(),
            *[lambda s: s.inset(ball, loc="top-right", size=0.2)] * 2,
        )
        assert places[0] == pytest.approx((0.39, 0.78, 0.49, 0.98))
        assert places[1] == pytest.approx((0.89, 0.78, 0.99, 0.98))
