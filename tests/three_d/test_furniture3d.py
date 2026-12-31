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
from digitalearth.three_d.app.panels import grid  # noqa: E402
from digitalearth.three_d.decoration.furniture import (  # noqa: E402
    DataBox,
    handles_beside_data,
)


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


def _drawn(scene, attribute):
    """Return the box a piece of furniture is drawn in, after a frame."""
    scene.screenshot()
    return getattr(scene.plotter.renderer, attribute).GetBounds()


FLOOR, BOX = "_de_floor_actor", "_de_bbox_actor"


def _add_a_plane_and_fail(plotter):
    """Add a tool with its handles, and stop before it is finished."""
    with handles_beside_data(plotter):
        plotter.add_mesh_clip_plane(pv.Box((10, 20, 10, 20, 5, 7)))
        raise ValueError("too late")


class TestFurnitureFitsTheData:
    """The floor and the box lie at the edge of the data, whatever is done to the scene (#903)."""

    @pytest.fixture
    def block(self):
        """Yield a scene with one block, from 5 to 7 high."""
        with Scene3D(off_screen=True, window_size=(200, 150)) as built:
            built.add_mesh(pv.Box((10, 20, 10, 20, 5, 7)), name="block")
            yield built

    @pytest.mark.parametrize("before", [True, False])
    @pytest.mark.parametrize("factor", [1, 3])
    def test_heights_are_stretched_once(self, block, factor, before):
        """Whether the exaggeration is set before or after they are drawn."""
        if before:
            block.vertical_exaggeration = factor
        block.floor().bounding_box()
        if not before:
            block.vertical_exaggeration = factor
        assert _drawn(block, FLOOR)[4:] == pytest.approx((5 * factor, 5 * factor))
        assert _drawn(block, BOX) == pytest.approx(
            (10, 20, 10, 20, 5 * factor, 7 * factor)
        )

    def test_they_follow_the_layers(self, block):
        """One is added, hidden and removed."""
        block.floor().bounding_box()
        block.add_mesh(pv.Box((30, 40, 10, 20, 0, 9)), name="other")
        assert _drawn(block, BOX) == pytest.approx((10, 40, 10, 20, 0, 9))
        assert _drawn(block, FLOOR) == pytest.approx((10, 40, 10, 20, 0, 0))
        block.set_visible("other", False)
        assert _drawn(block, BOX) == pytest.approx((10, 20, 10, 20, 5, 7))
        block.set_visible("other", True).remove_layer("other")
        assert _drawn(block, FLOOR) == pytest.approx((10, 20, 10, 20, 5, 5))

    def test_they_keep_their_look(self, block):
        """Fitting them again is not drawing them again."""
        block.bounding_box(line_width=7, color="red")
        block.floor(color="blue", opacity=0.4)
        block.add_mesh(pv.Sphere(), name="other")
        block.screenshot()
        box, floor = (
            getattr(block.plotter.renderer, name).prop for name in (BOX, FLOOR)
        )
        assert (box.line_width, box.color.name) == (7, "red")
        assert (floor.opacity, floor.color.name) == (0.4, "blue")

    @pytest.mark.parametrize("axes_first", [True, False])
    def test_the_origin_is_not_data(self, block, axes_first):
        """The axes at (0, 0, 0) are beside the block."""
        steps = [block.origin_axes, block.bounding_box, block.floor]
        for step in steps if axes_first else reversed(steps):
            step()
        assert _drawn(block, BOX) == pytest.approx((10, 20, 10, 20, 5, 7))
        assert _drawn(block, FLOOR) == pytest.approx((10, 20, 10, 20, 5, 5))

    @pytest.mark.parametrize(
        "face, expected",
        [
            ("-z", (10, 20, 10, 20, 5, 5)),
            ("+z", (10, 20, 10, 20, 7, 7)),
            ("-x", (10, 10, 10, 20, 5, 7)),
            ("+x", (20, 20, 10, 20, 5, 7)),
            ("-y", (10, 20, 10, 10, 5, 7)),
            ("+y", (10, 20, 20, 20, 5, 7)),
        ],
    )
    def test_each_face(self, block, face, expected):
        """The plane covers that side of the box."""
        block.floor(face=face)
        assert _drawn(block, FLOOR) == pytest.approx(expected)

    def test_room_around_and_below(self, block):
        """`pad` widens it on both sides, and `offset` moves it out by a share of the widened size."""
        block.floor(pad=0.2, offset=0.5)
        assert _drawn(block, FLOOR) == pytest.approx((9, 21, 9, 21, 3.8, 3.8))

    def test_corners_only(self, block):
        """A small corner factor leaves the middle of each edge open."""
        block.bounding_box(corner_factor=0.1)
        whole = block.plotter.renderer._de_bbox_actor.mapper.dataset.length
        lengths = (
            block.plotter.renderer._de_bbox_actor.mapper.dataset.compute_cell_sizes()
        )
        assert lengths["Length"].max() < whole / 5

    def test_a_solid_box(self, block):
        """`outline=False` draws its sides."""
        block.bounding_box(outline=False)
        assert block.plotter.renderer._de_bbox_actor.mapper.dataset.n_faces == 6

    @pytest.mark.parametrize("verb", ["floor", "bounding_box"])
    def test_what_is_refused(self, block, verb):
        """A keyword it does not know."""
        draw = getattr(block, verb)
        with pytest.raises(TypeError, match="colour"):
            draw(colour="red")
        # The scene can still be drawn, and given one that is right.
        assert draw(color="red") is block

    def test_a_side_there_is_not(self, block):
        """The message lists the ones there are."""
        with pytest.raises(ValueError, match="'-z'"):
            block.floor(face="down")

    def test_an_empty_scene_has_them_too(self):
        """They fit the first layer once it is there."""
        with Scene3D(off_screen=True, window_size=(200, 150)) as scene:
            scene.floor().bounding_box()
            scene.add_mesh(pv.Box((10, 20, 10, 20, 5, 7)), name="block")
            assert _drawn(scene, BOX) == pytest.approx((10, 20, 10, 20, 5, 7))

    @pytest.mark.parametrize("asked_first", [True, False])
    def test_they_do_not_move_the_view(self, asked_first):
        """Data far from the origin fills the picture, also when they were asked for before there was any."""
        with Scene3D(off_screen=True, window_size=(200, 150)) as scene:
            if asked_first:
                scene.floor().bounding_box()
            scene.add_mesh(pv.Box((5e5, 5e5 + 10, 4e6, 4e6 + 10, 0, 5)), color="red")
            if not asked_first:
                scene.floor().bounding_box()
            assert (scene.screenshot()[..., 1] < 200).mean() > 0.1, "nothing is in view"

    def test_the_view_forgets_a_layer_that_is_gone(self, block):
        """Without a picture after it was taken away."""
        block.floor().bounding_box()
        block.add_mesh(pv.Box((900, 910, 10, 20, 5, 7)), name="other")
        block.screenshot()
        block.remove_layer("other").reset_camera()
        assert (block.screenshot()[..., 1] < 200).mean() > 0.1, "it is far away"

    @pytest.mark.parametrize("name", ["z.gltf", "z.html"])
    def test_a_file_holds_them_as_they_fit(self, block, name, tmp_path):
        """No picture is drawn when one is written."""
        block.floor().bounding_box()
        block.add_mesh(pv.Box((30, 40, 10, 20, 0, 9)), name="other")
        block.save(tmp_path / name)
        assert getattr(block.plotter.renderer, BOX).GetBounds() == (
            10,
            40,
            10,
            20,
            0,
            9,
        )
        assert getattr(block.plotter.renderer, FLOOR).GetBounds() == (
            10,
            40,
            10,
            20,
            0,
            0,
        )

    def test_without_data_they_are_not_seen(self, block):
        """They come back with the next layer."""
        block.floor().bounding_box()
        block.remove_layer("block")
        assert (block.screenshot() == 255).all()
        block.add_mesh(pv.Box((0, 1, 0, 1, 0, 1)), name="next")
        assert _drawn(block, BOX) == pytest.approx((0, 1, 0, 1, 0, 1))
        assert getattr(block.plotter.renderer, BOX).GetVisibility()

    def test_a_refused_colour_leaves_the_old_one(self, block):
        """The box that was there is still drawn."""
        block.bounding_box(color="red", line_width=9)
        with pytest.raises(ValueError, match="notacolour"):
            block.bounding_box(color="notacolour")
        box = getattr(block.plotter.renderer, BOX)
        assert block.plotter.renderer.HasViewProp(box)
        assert box.prop.line_width == 9
        # The refused one is not met again by what is drawn next.
        assert block.floor() is block

    @pytest.mark.parametrize(
        "verb, asked, error",
        [
            ("floor", {"face": "down"}, ValueError),
            ("floor", {"colour": "red"}, TypeError),
            ("bounding_box", {"pad": 1}, TypeError),
        ],
    )
    def test_it_is_refused_before_there_is_a_window(self, verb, asked, error):
        """Not by the layer that is drawn next."""
        with Scene3D(off_screen=True, window_size=(200, 150)) as scene:
            draw = getattr(scene, verb)
            with pytest.raises(error):
                draw(**asked)
            assert scene.add_mesh(pv.Cube(), name="cube") is not None

    def test_they_fit_layers_that_are_drawn_apart(self, block):
        """Before a picture is made of them."""
        block.bounding_box()
        block.add_mesh(pv.Box((10, 20, 10, 20, 5, 7)), name="other")
        block.spread_layers(30)
        assert getattr(block.plotter.renderer, BOX).GetBounds() == (
            10,
            20,
            10,
            20,
            5,
            37,
        )

    def test_each_part_of_the_look_of_a_floor(self, block):
        """What is asked for is what it is drawn with."""
        block.floor(
            lighting=True,
            show_edges=True,
            edge_color="red",
            pickable=True,
            line_width=4,
        )
        floor = getattr(block.plotter.renderer, FLOOR)
        prop = floor.prop
        assert (prop.lighting, prop.show_edges, prop.line_width) == (True, True, 4)
        assert (prop.edge_color.name, floor.GetPickable()) == ("red", 1)

    def test_the_look_a_floor_starts_with(self, block):
        """Flat, without edges, and a click goes through it."""
        block.floor()
        floor = getattr(block.plotter.renderer, FLOOR)
        look = (floor.prop.lighting, floor.prop.show_edges, floor.GetPickable())
        assert look == (False, False, 0)

    def test_the_cells_of_a_floor(self, block):
        """Two along x and three along y, which only the edges show."""
        block.floor(i_resolution=2, j_resolution=3)
        points = getattr(block.plotter.renderer, FLOOR).mapper.dataset.points
        assert [len(np.unique(points[:, side])) for side in (0, 1)] == [3, 4]

    def test_each_part_of_the_look_of_a_box(self, block):
        """Lines like tubes, and which side of a face is left out."""
        block.bounding_box(render_lines_as_tubes=True, culling="back", lighting=False)
        prop = getattr(block.plotter.renderer, BOX).prop
        look = (prop.render_lines_as_tubes, prop.culling, prop.lighting)
        assert look == (True, "back", False)

    def test_what_is_not_data(self, block):
        """An actor that says it has no bounds, as a sky does, and one with nothing in it."""
        far = block.plotter.add_mesh(pv.Box((900, 910, 0, 1, 0, 1)))
        far.use_bounds = False
        block.plotter.add_actor(pv.Actor(mapper=pv.DataSetMapper(pv.PolyData())))
        block.bounding_box()
        assert _drawn(block, BOX) == pytest.approx((10, 20, 10, 20, 5, 7))

    def test_labelled_axes_are_not_data(self, block):
        """They keep the largest extent they had, and are drawn round the floor as well."""
        block.axes().bounding_box().floor(pad=0.1)
        block.add_mesh(pv.Box((30, 40, 10, 20, 0, 9)), name="other")
        block.screenshot()
        block.set_visible("other", False)
        for _frame in range(4):
            block.axes().screenshot()
        assert _drawn(block, BOX) == pytest.approx((10, 20, 10, 20, 5, 7))
        assert _drawn(block, FLOOR) == pytest.approx((9.5, 20.5, 9.5, 20.5, 5, 5))

    @pytest.mark.parametrize(
        "cut", ["clip_plane", "clip_box", "clip_sphere", "slice_planes"]
    )
    def test_the_handles_of_a_cut_are_not_data(self, block, cut):
        """They reach past the layer that is cut."""
        getattr(block, cut)("block")
        block.bounding_box()
        assert _drawn(block, BOX) == pytest.approx((10, 20, 10, 20, 5, 7))

    def test_the_handles_of_a_tool_that_failed_are_not_data(self, block):
        """They are still there."""
        plotter = block.plotter
        with pytest.raises(ValueError, match="too late"):
            _add_a_plane_and_fail(plotter)
        block.bounding_box()
        assert _drawn(block, BOX) == pytest.approx((10, 20, 10, 20, 5, 7))

    def test_a_model_that_was_there_stays_data(self, block, tmp_path):
        """It is a plain VTK object, as the handles that come after it are."""
        pv.Box((30, 40, 10, 20, 0, 9)).triangulate().save(tmp_path / "model.obj")
        block.import_model(tmp_path / "model.obj", name="model")
        block.clip_plane("block")
        block.bounding_box()
        assert _drawn(block, BOX) == pytest.approx((10, 40, 10, 20, 0, 9))

    def test_the_handles_of_a_path_are_not_data(self, block):
        """The points its line is drawn through are balls of some size."""
        block.set_visible("block", False)
        section = block.slice_path("block")
        block.bounding_box()
        assert _drawn(block, BOX) == pytest.approx(section.GetBounds())

    def test_the_handles_of_a_model_are_not_data(self, block, tmp_path):
        """The arrows it is moved by are longer than the model."""
        pv.Box((10, 20, 10, 20, 5, 7)).triangulate().save(tmp_path / "model.stl")
        block.import_model(tmp_path / "model.stl", name="model")
        block.bounding_box()
        before = _drawn(block, BOX)
        block.move_model("model")
        assert _drawn(block, BOX) == pytest.approx(before)

    def test_a_model_that_can_be_moved_takes_the_box_along(self, block, tmp_path):
        """What holds its arrows is a box nobody sees, which is larger than a turned model and outlives it."""
        pv.Sphere(radius=5).save(tmp_path / "ball.stl")
        block.remove_layer("block")
        block.import_model(tmp_path / "ball.stl", name="ball")
        turned = np.eye(4)
        turned[:2, :2] = [[0.6, -0.8], [0.8, 0.6]]
        block.place_model("ball", turned)
        block.bounding_box()
        before = _drawn(block, BOX)
        block.move_model("ball")
        assert _drawn(block, BOX) == pytest.approx(before)
        turned[0, 3] = 500
        block.place_model("ball", turned)
        assert _drawn(block, BOX)[:2] == pytest.approx(
            (before[0] + 500, before[1] + 500)
        )
        block.set_visible("ball", False).screenshot()
        assert not getattr(block.plotter.renderer, BOX).GetVisibility()

    def test_one_that_is_replaced_is_let_go(self, block, monkeypatch):
        """Neither the scene nor the renderer goes on fitting a box that is gone."""
        renderer, watching, seen = block.plotter.renderer, set(), []
        add, remove = renderer.AddObserver, renderer.RemoveObserver

        def added(*asked):
            seen.append(add(*asked))
            watching.add(seen[-1])
            return seen[-1]

        def removed(watch):
            watching.discard(watch)
            remove(watch)

        monkeypatch.setattr(renderer, "AddObserver", added)
        monkeypatch.setattr(renderer, "RemoveObserver", removed)
        for width in (1, 2, 3):
            block.bounding_box(line_width=width)
        assert len(block.plotter._de_fitted) == 1
        block.bounding_box(False).screenshot()
        assert len(seen) == 3
        assert watching == set()

    @pytest.mark.parametrize("asked", [True, False])
    def test_framing_the_scene_again_can_be_asked_for(self, block, asked):
        """The camera is left where it is otherwise."""
        block.plotter.camera.position = placed = (400.0, 450.0, 900.0)
        block.bounding_box(reset_camera=asked)
        moved = tuple(block.plotter.camera.position) != pytest.approx(placed)
        assert moved is asked

    @pytest.mark.parametrize(
        "furnish",
        [
            lambda scene: scene.bounding_box(color="red"),
            lambda scene: scene.floor(pad=1, color="red"),
            lambda scene: scene.origin_axes(line_width=4),
        ],
        ids=["bounding_box", "floor", "origin_axes"],
    )
    def test_every_scene_of_a_grid_has_its_own(self, furnish):
        """The one drawn next does not take away that of the one before."""
        scenes = [Scene3D(off_screen=True), Scene3D(off_screen=True)]
        for scene in scenes:
            scene.add_mesh(
                pv.Box((-2, -1, -2, -1, -2, -1)), color="white", name="block"
            )
            furnish(scene)
        plotter = grid(scenes, off_screen=True, window_size=(400, 200))
        colours = plotter.screenshot().astype(int)
        plotter.close()
        red = (colours[..., 0] - colours[..., 1] > 60).reshape(200, 2, 200)
        seen = red.sum(axis=(0, 2)).tolist()
        assert min(seen) > 20, seen
        assert seen[0] == pytest.approx(seen[1], rel=0.1), seen

    def test_a_box_on_a_plotter_of_its_own(self):
        """It follows what is added there directly."""
        plotter = pv.Plotter(off_screen=True, window_size=(200, 150))
        plotter.add_mesh(pv.Box((0, 4, 0, 4, 0, 3)))
        box = DataBox(plotter).draw()
        plotter.add_mesh(pv.Box((0, 9, 0, 4, 0, 3)))
        plotter.screenshot()
        bounds = box.GetBounds()
        plotter.close()
        assert bounds == (0, 9, 0, 4, 0, 3)
