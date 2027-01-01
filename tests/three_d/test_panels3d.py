"""Tests for the 3-D multi-panel compositor (digitalearth.three_d.grid) — TD-16.

Gated on the optional ``3d`` extra (pyvista). Checks that several scenes compose into one subplot window, that
each cell is drawn, and that the layout is validated.
"""

import gc
from collections import Counter

import numpy as np
import pytest
from matplotlib.figure import Figure

pv = pytest.importorskip("pyvista")

from digitalearth.base.sources import get_source
from digitalearth.three_d import Scene3D, grid
from digitalearth.three_d.decoration.look import _passes_of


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
    scene = Scene3D(off_screen=True, window_size=(200, 200))
    scene.add_mesh(pv.Box((-3, 3, -3, 3, -1, 0)), color="white")
    scene.add_mesh(pv.Cube(center=(0, 0, 1)), color="tan")
    if do is not None:
        do(scene)
    return scene


def _cells(read, *does, **settings) -> list:
    """Compose a scene for each thing to do, draw them, and return what is read from the renderer of each."""
    settings.setdefault("window_size", (200 * len(does), 200))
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


#: The size of a cell in the tests that compare pictures.
SIZE = 120
#: What each cell of a grid keeps for itself.
EFFECTS = [
    "shadows",
    "ambient_occlusion",
    "depth_of_field",
    "transparency",
    "hidden_line_removal",
]


def _busy(effect: str | None) -> Scene3D:
    """Return a scene in which every effect is seen, with one of them, or without any."""
    scene = Scene3D(off_screen=True, window_size=(SIZE, SIZE))
    scene.add_mesh(pv.Box((-3, 3, -3, 3, -1, 0)), color="white")
    scene.add_mesh(pv.Cube(center=(-1, -1, 1)), color="tan")
    # Coarse enough to see its back through it.
    wires = pv.Sphere(1.2, (1.2, 1.2, 1.4), theta_resolution=7, phi_resolution=7)
    scene.add_mesh(wires, style="wireframe", color="black")
    # The nearer one is drawn first, which is wrong unless they are sorted.
    for depth, color in ((0.6, "red"), (-0.6, "blue")):
        ball = pv.Sphere(0.9, (1.5 + depth, -1.5 + depth, 1 + depth))
        scene.add_mesh(ball, color=color, opacity=0.5)
    scene.sun(azimuth=135, elevation=45)
    return scene if effect is None else getattr(scene, effect)()


def _pictures(plotter, rows: int, columns: int) -> list:
    """Return the picture of each cell, without the frame that is drawn round it, and close the plotter."""
    whole = plotter.screenshot().astype(int)
    plotter.close()
    return [
        whole[row * SIZE :, column * SIZE :][4 : SIZE - 4, 4 : SIZE - 4]
        for row in range(rows)
        for column in range(columns)
    ]


def _alone(effect: str | None, beside: str):
    """Return the picture of the busy scene in a grid of one cell.

    Args:
        effect: The effect it has, or `None`.
        beside: The effect of the scene it is compared to. To sort what is see-through, multisampling is turned off, and
            a window has one setting for it.
    """
    plotter = grid([_busy(effect)], off_screen=True, window_size=(SIZE, SIZE))
    if beside == "transparency":
        plotter.disable_anti_aliasing()
        plotter.enable_anti_aliasing("fxaa")
    return _pictures(plotter, 1, 1)[0]


def _apart(one, other) -> float:
    """Return how far two pictures are from each other, for the average number in them."""
    return float(np.abs(one - other).mean())


def _assert_same(seen, expected, what: str = "") -> None:
    """Check that two pictures are the same, and say where and by how much they are not."""
    off = np.abs(seen - expected)
    rows, columns, _band = np.nonzero(off)
    pairs = Counter(zip(seen[off > 0].tolist(), expected[off > 0].tolist()))
    assert _apart(seen, expected) < 0.05, (
        f"{what}: {rows.size} of {off.size} numbers are off, by {np.unique(off).tolist()[:40]}, in rows "
        f"{rows.min()} to {rows.max()} and columns {columns.min()} to {columns.max()}; "
        f"most often {pairs.most_common(12)}"
    )


def _cloud() -> Scene3D:
    """Return a scene with a cloud of points, always the same one."""
    scene = Scene3D(off_screen=True)
    scene.point_cloud(np.random.default_rng(1).random((400, 3)), color="tan")
    return scene


def _colours(renderer) -> list[str]:
    """Return the colours of the lights of a renderer."""
    return [light.diffuse_color.name for light in renderer.lights]


def _sun(color):
    """Return what gives a scene a sun of a colour."""
    return lambda scene: scene.sun(azimuth=135, elevation=45, color=color)


class TestEachSceneKeepsWhatIsItsOwn:
    """The scenes of a grid share a window, and what one asks for is not for the others (#964)."""

    @pytest.mark.parametrize(
        "cells", [(True, False, False, True), (False, True, True, False)]
    )
    @pytest.mark.parametrize("effect", EFFECTS)
    def test_an_effect(self, effect, cells):
        """Each cell looks as its scene does in a window of its own, with the effect or without it."""
        with_it, without = _alone(effect, effect), _alone(None, effect)
        assert _apart(with_it, without) > 0.2, "the effect is not seen"
        plotter = grid(
            [_busy(effect if on else None) for on in cells],
            shape=(2, 2),
            off_screen=True,
            window_size=(2 * SIZE, 2 * SIZE),
        )
        for index, (seen, on) in enumerate(zip(_pictures(plotter, 2, 2), cells)):
            _assert_same(seen, with_it if on else without, f"cell {index}")

    @pytest.mark.parametrize("order", [(0, 1), (1, 0)])
    def test_shadows_beside_depth_of_field(self, order):
        """No frame is drawn before every cell is complete, since shadows are cast for good in the first one."""
        effects = [("shadows", "depth_of_field")[i] for i in order]
        plotter = grid(
            [_busy(effect) for effect in effects],
            off_screen=True,
            window_size=(2 * SIZE, SIZE),
        )
        assert plotter.render_window.GetNeverRendered()
        for seen, effect in zip(_pictures(plotter, 1, 2), effects):
            _assert_same(seen, _alone(effect, effect), effect)

    def test_a_point_cloud(self):
        """Its eye-dome lighting left every cell but the last one empty."""
        plotter = grid([_cloud()], off_screen=True, window_size=(SIZE, SIZE))
        alone = _pictures(plotter, 1, 1)[0]
        four, size = [_cloud() for _ in range(4)], (2 * SIZE, 2 * SIZE)
        plotter = grid(four, shape=(2, 2), off_screen=True, window_size=size)
        for index, seen in enumerate(_pictures(plotter, 2, 2)):
            _assert_same(seen, alone, f"cell {index}")

    def test_one_of_two_effects_turned_off(self):
        """The eye-dome lighting of a cloud stays, and the depth of field is released."""
        with pv.VtkErrorCatcher() as caught:
            scenes = [_cloud(), _cloud().depth_of_field()]
            plotter = grid(scenes, off_screen=True, window_size=(2 * SIZE, SIZE))
            plotter.screenshot()
            scenes[1].depth_of_field(False)
            plotter.render()
            other, changed = _pictures(plotter, 1, 2)
            del scenes, plotter
            gc.collect()
        _assert_same(changed, other)
        assert caught.error_events == []

    @pytest.mark.parametrize("cells", [1, 2])
    def test_a_cell_is_put_in_its_place_once(self, cells):
        """However many frames are drawn, and not at all in a window with one scene."""
        plotter = grid(
            [_busy("ambient_occlusion") for _ in range(cells)],
            off_screen=True,
            window_size=(cells * SIZE, SIZE),
        )
        for _frame in range(3):
            plotter.render()
        placed = [
            [each.GetClassName() for each in _passes_of(renderer.GetPass())].count(
                "vtkFramebufferPass"
            )
            for renderer in plotter.renderers
        ]
        plotter.close()
        assert placed == {1: [0], 2: [1, 1]}[cells]

    @pytest.mark.parametrize("effect", EFFECTS)
    def test_an_effect_turned_off_in_the_last_cell(self, effect):
        """The other scene keeps it, and VTK has nothing to complain about, as it does when a pass is lost."""
        with pv.VtkErrorCatcher() as caught:
            scenes = [_busy(effect), _busy(effect)]
            plotter = grid(scenes, off_screen=True, window_size=(2 * SIZE, SIZE))
            plotter.screenshot()
            getattr(scenes[1], effect)(False)
            plotter.render()
            kept, gone = _pictures(plotter, 1, 2)
            del scenes, plotter
            gc.collect()
        assert caught.error_events == []
        _assert_same(kept, _alone(effect, effect), "the one that keeps it")
        _assert_same(gone, _alone(None, effect), "the one without it")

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

    @pytest.mark.parametrize("size", [200, 300])
    @pytest.mark.parametrize("effect_first", [True, False])
    def test_a_chart_that_was_shown_before(self, effect_first, size):
        """Its figure has been drawn in the window its scene had, of 200 by 200, and cells can have another size."""
        steps = [lambda s: s.depth_of_field(), lambda s: s.chart(_lime_chart())]

        def show(scene):
            for step in steps if effect_first else reversed(steps):
                step(scene)
            scene.screenshot()

        places = _cells(
            lambda renderer: renderer._de_chart.position,
            show,
            show,
            window_size=(2 * size, size),
        )
        place = (int(0.68 * size), int(0.02 * size))
        assert places == [place, place]
