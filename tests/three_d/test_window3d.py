"""The desktop window: the scene moves into it whole, and goes on living there.

The Qt toolkit is not in the test environments, so a plain PyVista window stands in for its window in most tests. The
last one opens the real thing where the `qt` extra is installed.
"""

import sys
import types

import numpy as np
import pytest

from digitalearth.three_d import Scene3D

pv = pytest.importorskip("pyvista")


@pytest.fixture
def toolkit(monkeypatch):
    """Put a stand-in for pyvistaqt in its place, and return what its windows were asked for."""
    asked = []

    def _window(**kwargs):
        asked.append(kwargs)
        return pv.Plotter(off_screen=True, **kwargs)

    module = types.SimpleNamespace(BackgroundPlotter=_window)
    monkeypatch.setitem(sys.modules, "pyvistaqt", module)
    return asked


def _scene():
    """Return a scene with something of everything that is put on a plotter."""
    scene = Scene3D(off_screen=True)
    scene.terrain(np.add.outer(np.arange(6.0), np.arange(5.0)), name="relief")
    scene.points(np.array([[1, 1], [3, 3]]), name="hidden", visible=False)
    scene.points(np.array([[2, 2]]), name="draped", drape=True)
    scene.text(1, 1, "here", crs=None, name="label", z=20)
    scene.set_title("Hill")
    scene.vertical_exaggeration = 2
    return scene


class TestWindow:
    """`window()`."""

    def test_the_scene_moves_into_it(self, toolkit):
        """Every layer, its place, whether it shows, and the view."""
        scene = _scene()
        scene.view("front")
        before, old = scene.camera, scene.plotter
        drawn = {name: scene.mesh_of(name).bounds for name in scene.layer_ids}
        assert scene.window(title="A hill") is scene
        assert scene.plotter is not old
        assert toolkit[0]["title"] == "A hill"
        assert {name: scene.mesh_of(name).bounds for name in scene.layer_ids} == drawn
        assert all(
            scene.actor_of(name) in scene.plotter.actors.values() for name in drawn
        )
        assert not scene.actor_of("hidden").GetVisibility()
        assert scene.camera.position == pytest.approx(before.position)
        assert scene.vertical_exaggeration == 2
        scene.close()

    def test_it_goes_on_changing_there(self, toolkit):
        """Layers are added to the window and taken off it."""
        scene = _scene().window()
        scene.lines_before = len(scene.plotter.actors)
        scene.add_mesh(pv.Cube(), name="cube")
        assert scene.actor_of("cube") in scene.plotter.actors.values()
        scene.remove_layer("cube")
        assert len(scene.plotter.actors) == scene.lines_before
        scene.close()

    def test_a_scene_nobody_has_drawn_opens_too(self, toolkit):
        """With no window before it to close."""
        scene = Scene3D().window()
        assert not scene.layer_ids
        assert len(toolkit) == 1
        scene.close()

    def test_without_the_extra_it_says_what_to_install(self, monkeypatch):
        """And leaves the scene as it was."""
        monkeypatch.setitem(sys.modules, "pyvistaqt", None)
        with Scene3D(off_screen=True) as scene:
            before = scene.plotter
            with pytest.raises(ImportError, match=r"digitalearth\[qt\]"):
                scene.window()
            assert scene.plotter is before

    def test_the_real_window_opens_without_waiting(self):
        """Where Qt is installed."""
        pytest.importorskip("pyvistaqt")
        scene = _scene().window(show=False, window_size=(200, 150))
        assert len(scene.plotter.actors) >= 3
        scene.close()
