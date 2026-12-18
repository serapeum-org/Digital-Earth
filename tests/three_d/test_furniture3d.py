"""Reference furniture for the 3-D tier — floor, bounding box, origin axes (GRP-1: PV11).

`Scene3D.floor()`, `bounding_box()` and `origin_axes()` add a datum ground plane, a data-bounds outline and an
origin triad. Like the other decoration furniture they are view state: re-applied to whichever plotter the scene
is dressed with, each at most once (no stacking on a redraw), and `show=False` takes them off. All headless.
"""

import numpy as np
import pytest

pv = pytest.importorskip("pyvista")

from digitalearth.base.sources import get_source  # noqa: E402
from digitalearth.three_d import Scene3D  # noqa: E402


def _relief() -> object:
    """Return a small ramped relief source.

    Returns:
        A `Source` built from a 6x6 ramp.
    """
    return get_source(np.add.outer(np.arange(6.0), np.arange(6.0)))


@pytest.fixture
def scene():
    """Yield an off-screen scene with relief, closed on the way out.

    Yields:
        A scene carrying a terrain so there is something to frame.
    """
    built = Scene3D(off_screen=True)
    built.terrain(_relief())
    yield built
    built.close()


def _actor_count(scene) -> int:
    """Return how many actors the scene's plotter holds.

    Args:
        scene: The scene whose plotter is counted.

    Returns:
        The number of actors on the renderer.
    """
    return len(list(scene.plotter.renderer.actors))


class TestFloor:
    """`Scene3D.floor` adds a datum ground plane."""

    def test_it_returns_self(self, scene):
        """The builder returns the scene.

        Args:
            scene: The scene under test.
        """
        assert scene.floor() is scene, "floor must return self"

    def test_it_adds_one_actor_and_does_not_stack_on_redraw(self, scene):
        """A second dressing of the plotter must not add a second floor.

        Args:
            scene: The scene under test.

        Test scenario:
            Furniture is re-applied on each redraw; a handle-based replace keeps the count flat, so drawing it a
            second time (which re-runs the draw helper on the same plotter) must not add a second floor.
        """
        scene.floor()
        after = _actor_count(scene)
        scene.floor()
        assert _actor_count(scene) == after, "the floor stacked on a redraw"

    def test_off_removes_it(self, scene):
        """`floor(False)` takes the floor off.

        Args:
            scene: The scene under test.
        """
        scene.floor()
        with_floor = _actor_count(scene)
        scene.floor(False)
        assert _actor_count(scene) < with_floor, "floor(False) left the floor on"


class TestBoundingBox:
    """`Scene3D.bounding_box` outlines the data bounds."""

    def test_it_returns_self(self, scene):
        """The builder returns the scene.

        Args:
            scene: The scene under test.
        """
        assert scene.bounding_box() is scene, "bounding_box must return self"

    def test_it_adds_an_actor(self, scene):
        """A bounding box adds an actor to the plotter.

        Args:
            scene: The scene under test.
        """
        before = _actor_count(scene)
        scene.bounding_box()
        assert _actor_count(scene) > before, "no bounding-box actor was added"

    def test_it_does_not_stack_on_redraw(self, scene):
        """Drawing the box twice on the same plotter does not add a second.

        Args:
            scene: The scene under test.
        """
        scene.bounding_box()
        after = _actor_count(scene)
        scene.bounding_box()
        assert _actor_count(scene) == after, "the bounding box stacked on a redraw"

    def test_off_removes_it(self, scene):
        """`bounding_box(False)` takes the box off.

        Args:
            scene: The scene under test.
        """
        scene.bounding_box()
        with_box = _actor_count(scene)
        scene.bounding_box(False)
        assert _actor_count(scene) < with_box, "bounding_box(False) left the box on"


class TestOriginAxes:
    """`Scene3D.origin_axes` adds an axis triad at the origin."""

    def test_it_returns_self(self, scene):
        """The builder returns the scene.

        Args:
            scene: The scene under test.
        """
        assert scene.origin_axes() is scene, "origin_axes must return self"

    def test_it_adds_an_actor(self, scene):
        """An origin triad adds an actor to the plotter.

        Args:
            scene: The scene under test.
        """
        before = _actor_count(scene)
        scene.origin_axes()
        assert _actor_count(scene) > before, "no origin-axes actor was added"

    def test_it_does_not_stack_on_redraw(self, scene):
        """Drawing the triad twice on the same plotter does not add a second.

        Args:
            scene: The scene under test.
        """
        scene.origin_axes()
        after = _actor_count(scene)
        scene.origin_axes()
        assert _actor_count(scene) == after, "the origin triad stacked on a redraw"

    def test_off_removes_it(self, scene):
        """`origin_axes(False)` takes the triad off.

        Args:
            scene: The scene under test.
        """
        scene.origin_axes()
        with_triad = _actor_count(scene)
        scene.origin_axes(False)
        assert _actor_count(scene) < with_triad, "origin_axes(False) left the triad on"


def test_turning_furniture_off_before_any_draw_is_a_noop():
    """`show=False` before the scene has a plotter is a safe no-op (the no-plotter guard)."""
    fresh = Scene3D(off_screen=True)
    try:
        assert fresh.bounding_box(False) is fresh, (
            "bounding_box(False) must return self"
        )
        assert fresh.origin_axes(False) is fresh, "origin_axes(False) must return self"
        assert fresh.floor(False) is fresh, "floor(False) must return self"
    finally:
        fresh.close()


def test_turning_furniture_off_when_never_drawn_is_a_noop(scene):
    """`floor(False)` with a plotter but no floor ever drawn hits the no-actor branch and is a no-op.

    Args:
        scene: The scene under test (carries a plotter from its terrain, but no floor).
    """
    before = _actor_count(scene)
    assert scene.floor(False) is scene, "floor(False) must return self"
    assert _actor_count(scene) == before, (
        "floor(False) changed the actor count with no floor drawn"
    )
