"""Tests for the live trame view (digitalearth.three_d.ServeMixin.serve) — TD-12.

Gated on the optional `3d` extra (pyvista). The real `serve()` launches a trame server and opens a browser,
which a test cannot do, so these mock the trame launcher and check the wiring: the plotter and mode reach
`show_trame`, and the one-VTK-build guard runs first. The camera tests (#734) build PyVista's real page on a server
that never starts, and click its buttons by writing the state a browser would write.
"""

from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pytest

pv = pytest.importorskip("pyvista")

from digitalearth.base.sources import get_source
from digitalearth.base.spec import Camera
from digitalearth.three_d import Scene3D


def _dem():
    """A small ramped DEM Source."""
    return get_source(np.add.outer(np.arange(4.0), np.arange(5.0)))


@pytest.fixture(autouse=True)
def _force_off_screen():
    """Render headless for every test."""
    prev = pv.OFF_SCREEN
    pv.OFF_SCREEN = True
    yield
    pv.OFF_SCREEN = prev


def test_serve_hands_the_plotter_and_mode_to_the_trame_launcher(mocker):
    """serve() calls show_trame with the scene's own plotter and the requested mode, and returns its handle.

    Args:
        mocker: Patches the trame launcher so no server starts and no browser opens.
    """
    import pyvista.trame.jupyter as trame_jupyter

    sentinel = object()
    show = mocker.patch.object(trame_jupyter, "show_trame", return_value=sentinel)
    scene = Scene3D(off_screen=True)
    scene.terrain(_dem())
    result = scene.serve(mode="server")
    scene.close()

    assert result is sentinel
    assert show.call_args.args[0] is scene.plotter
    assert show.call_args.kwargs["mode"] == "server"


def test_serve_forwards_extra_keywords(mocker):
    """Extra keywords pass through to show_trame unchanged.

    Args:
        mocker: Patches the trame launcher.
    """
    import pyvista.trame.jupyter as trame_jupyter

    show = mocker.patch.object(trame_jupyter, "show_trame", return_value=None)
    scene = Scene3D(off_screen=True)
    scene.terrain(_dem())
    scene.serve(mode="client", collapse_menu=True)
    scene.close()

    assert show.call_args.kwargs["collapse_menu"] is True


@pytest.fixture
def live_page(monkeypatch):
    """Replace the trame launcher with PyVista's own page builder, on a server that is live but never started.

    Args:
        monkeypatch: pytest's patcher.
    """
    import pyvista.trame.jupyter as trame_jupyter
    from trame.app import get_server

    def _build(plotter, mode=None, **kwargs):
        server = get_server(f"test-{uuid4().hex}", client_type="vue3")
        server.state.ready()
        viewer = trame_jupyter.initialize(server, plotter, mode=mode, **kwargs)
        return SimpleNamespace(viewer=viewer)

    monkeypatch.setattr(trame_jupyter, "show_trame", _build)


def _click_edges(page):
    """Click the menu's edges button, which has nothing to do with the camera.

    Args:
        page: What `serve` returned.
    """
    state = page.viewer.server.state
    state[page.viewer.EDGES] = not state[page.viewer.EDGES]
    state.flush()


@pytest.mark.parametrize("parallel", [False, True])
def test_the_first_click_keeps_the_scene_camera(live_page, parallel):
    """A camera set in Python survives opening the page and the viewer's first click.

    Args:
        live_page: Builds the page without a browser.
        parallel: Whether the camera is orthographic, which PyVista's button would otherwise undo.
    """
    scene = Scene3D(off_screen=True)
    scene.terrain(_dem())
    scene.camera = Camera.look_at(
        (2.0, 1.5, 4.0),
        azimuth=45,
        elevation=30,
        distance=3.0,
        parallel=parallel,
        parallel_scale=0.5 if parallel else None,
    )
    page = scene.serve(mode="server")
    _click_edges(page)
    live = scene.plotter.camera
    button = page.viewer.server.state[page.viewer.PARALLEL]
    seen = (live.distance, bool(live.parallel_projection), button)
    scene.close()
    assert seen == (pytest.approx(3.0), parallel, parallel)


def test_the_first_click_keeps_the_viewers_zoom(live_page):
    """A viewer who zooms in before clicking anything keeps their zoom.

    Args:
        live_page: Builds the page without a browser.
    """
    scene = Scene3D(off_screen=True)
    scene.terrain(_dem())
    page = scene.serve(mode="server")
    scene.plotter.camera.position = (4.0, 4.5, 10.0)
    _click_edges(page)
    position = tuple(scene.plotter.camera.position)
    scene.close()
    assert position == pytest.approx((4.0, 4.5, 10.0))


@pytest.mark.parametrize("opener", ["serve", "dashboard"])
def test_the_page_shows_the_scene_as_it_was_built(live_page, opener):
    """Opening the page, and a click elsewhere on it, leave edges, axes and the bounding box as they were drawn.

    Args:
        live_page: Builds the page without a browser.
        opener: The method that opens the page.
    """
    scene = Scene3D(off_screen=True)
    scene.terrain(_dem(), name="relief", show_edges=True)
    scene.axes()
    scene.bounding_box(color="red", line_width=5)
    renderer = scene.plotter.renderer

    def _look():
        box = scene.plotter.renderer._de_bbox_actor.prop
        titles = renderer.cube_axes_actor.GetXTitle()
        return (
            bool(scene.actor_of("relief").prop.show_edges),
            titles,
            box.line_width,
            tuple(box.color),
        )

    built = _look()
    page = getattr(scene, opener)(mode="server")
    opened = _look()
    page.viewer.server.state[page.viewer.AXIS] = True
    page.viewer.server.state.flush()
    clicked = _look()
    scene.close()
    assert built[0] is True
    assert opened == built
    assert clicked == built


@pytest.mark.parametrize("drawn", [True, False])
def test_the_box_button_switches_the_box_of_the_scene(live_page, drawn):
    """It opens in step with the scene, and brings the box back as it was, round the stretched relief.

    Args:
        live_page: Builds the page without a browser.
        drawn: Whether the scene has a box when the page opens.
    """
    scene = Scene3D(off_screen=True)
    scene.vertical_exaggeration = 3
    scene.terrain(_dem(), name="relief")
    if drawn:
        scene.bounding_box(line_width=5)
    page = scene.serve(mode="server")
    state, button = page.viewer.server.state, page.viewer.OUTLINE
    opened = state[button]
    if drawn:
        # Changed from Python while the page is open.
        scene.bounding_box(line_width=7)
    seen = scene.plotter.camera.position = (4.0, 4.5, 10.0)

    def _click():
        state[button] = not state[button]
        state.flush()
        return scene.plotter.renderer._de_bbox_actor

    boxes = [_click(), _click(), _click()]
    shown = boxes[1] if drawn else boxes[2]
    height = scene.actor_of("relief").GetBounds()[4:]
    camera, own = scene.plotter.camera.position, scene.plotter.renderer
    scene.close()
    assert opened is drawn
    assert [box is not None for box in boxes] == [not drawn, drawn, not drawn]
    assert shown.GetBounds()[4:] == pytest.approx(height)
    assert shown.prop.line_width == (7 if drawn else 1)
    assert own.bounding_box_actor is None, "PyVista's own box is there too"
    assert tuple(camera) == pytest.approx(seen)


def test_the_ruler_button_leaves_the_box_and_the_floor_at_the_data(live_page):
    """PyVista draws the ruler itself, round everything it has ever seen.

    Args:
        live_page: Builds the page without a browser.
    """
    scene = Scene3D(off_screen=True)
    scene.add_mesh(pv.Box((10, 20, 10, 20, 5, 7)), name="block")
    scene.add_mesh(pv.Box((30, 40, 10, 20, 0, 9)), name="other")
    scene.bounding_box().floor(pad=0.1)
    page = scene.serve(mode="server")
    page.viewer.server.state[page.viewer.GRID] = True
    page.viewer.server.state.flush()
    ruler = scene.plotter.renderer.cube_axes_actor
    scene.set_visible("other", False)
    for _frame in range(4):
        scene.vertical_exaggeration = 4
        scene.screenshot()
    drawn = scene.plotter.renderer
    box, floor = drawn._de_bbox_actor.GetBounds(), drawn._de_floor_actor.GetBounds()
    scene.close()
    assert ruler is not None, "the ruler was not drawn"
    assert box == pytest.approx((10, 20, 10, 20, 20, 28))
    assert floor == pytest.approx((9.5, 20.5, 9.5, 20.5, 20, 20))


def test_the_box_button_keeps_the_zoom_after_the_isometric_view(live_page):
    """PyVista frames the scene again for the next actor after that view, unless it is told not to.

    Args:
        live_page: Builds the page without a browser.
    """
    scene = Scene3D(off_screen=True)
    scene.terrain(_dem())
    page = scene.serve(mode="server")
    scene.plotter.view_isometric()
    # As a viewer moves it, which is not through PyVista.
    camera = scene.plotter.renderer.GetActiveCamera()
    camera.SetPosition(4.0, 4.5, 10.0)
    page.viewer.server.state[page.viewer.OUTLINE] = True
    page.viewer.server.state.flush()
    position = camera.GetPosition()
    scene.close()
    assert position == pytest.approx((4.0, 4.5, 10.0))


def test_the_box_button_sends_the_new_picture(live_page, monkeypatch):
    """The browser shows the old one until it is given another.

    Args:
        live_page: Builds the page without a browser.
        monkeypatch: Replaces what sends it.
    """
    scene = Scene3D(off_screen=True)
    scene.terrain(_dem())
    page = scene.serve(mode="server")
    sent = []

    def _send(*_args, **_kwargs):
        sent.append(scene.plotter.renderer._de_bbox_actor is not None)

    monkeypatch.setattr(page.viewer, "update", _send)
    page.viewer.server.state[page.viewer.OUTLINE] = True
    page.viewer.server.state.flush()
    scene.close()
    assert sent[-1:] == [True], "nothing was sent after the box was drawn"


@pytest.mark.parametrize("edges", [True, False])
def test_the_edges_button_opens_showing_what_is_drawn(live_page, edges):
    """The edges button starts in step with the scene, so its first click changes the picture.

    Args:
        live_page: Builds the page without a browser.
        edges: Whether the layer is drawn with its edges.
    """
    scene = Scene3D(off_screen=True)
    scene.terrain(_dem(), name="relief", show_edges=edges)
    page = scene.serve(mode="server")
    button = page.viewer.server.state[page.viewer.EDGES]
    _click_edges(page)
    drawn = bool(scene.actor_of("relief").prop.show_edges)
    scene.close()
    assert button is edges
    assert drawn is not edges


def test_a_frozen_page_is_returned_as_it_is():
    """`mode="html"` has no live viewer to settle, and still hands back PyVista's embedded page."""
    scene = Scene3D(off_screen=True)
    scene.terrain(_dem())
    page = scene.serve(mode="html")
    scene.close()
    assert "srcdoc=" in page.value
