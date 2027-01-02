"""The named views a 3-D scene can be looked from — the table, and the drift guard over it (order 26, TD-2).

The tier already round-trips a whole :class:`~digitalearth.base.spec.Camera`; what it had no way to say was
"look at this from the top". These hold the table that closes that to three things at once: the names it ships,
the PyVista methods behind them, and **where the camera actually ends up** — read off the live
:class:`pyvista.Plotter`, not off the record the scene keeps, because a preset that writes a camera nobody
applies is the failure this repo keeps finding.

The guard fails both ways on purpose: a name added to the table without being documented here fails
:meth:`TestTheTableIsHeldToPyVista.test_the_table_ships_exactly_the_documented_names`, and a name removed from
the table fails the same assertion from the other side.
"""

# The package imports have to follow pytest.importorskip("pyvista") — importing digitalearth.three_d
# without pyvista is the very thing the skip exists to avoid — so E402 is expected throughout.
# ruff: noqa: E402
import inspect
from dataclasses import replace

import pytest

pv = pytest.importorskip("pyvista")

import numpy as np

from digitalearth.base.sources import get_source
from digitalearth.base.spec import Camera, DataRef
from digitalearth.three_d import Scene3D
from digitalearth.three_d.app.panels import grid
from digitalearth.three_d.view.views import (
    NAMED_VIEWS,
    NamedView,
    forget_view,
    named_view,
    register_view,
    temporary_view,
    view_names,
)

#: The names the tier ships, written here independently of the table so the guard fails both ways.
SHIPPED = ("back", "bottom", "front", "isometric", "left", "right", "top")

#: The table as it stands at collection time. The per-row checks run over **this**, not over
#: :data:`SHIPPED`, so a row added to the table is held to PyVista even before anybody documents it here.
REGISTERED = view_names()

#: Where each shipped view stands, as the sign of ``position - focal_point`` per axis. Measured from
#: PyVista 0.48.4: ``view_xy`` looks down ``-z`` from ``+z``, ``view_xz`` from ``-y``, ``view_yz`` from ``+x``,
#: and each takes ``negative=True`` for the opposite side.
DIRECTIONS = {
    "top": (0, 0, 1),
    "bottom": (0, 0, -1),
    "front": (0, -1, 0),
    "back": (0, 1, 0),
    "right": (1, 0, 0),
    "left": (-1, 0, 0),
    "isometric": (1, 1, 1),
}


@pytest.fixture(autouse=True)
def _force_off_screen():
    """Render headless for every test so no window opens in CI."""
    prev = pv.OFF_SCREEN
    pv.OFF_SCREEN = True
    yield
    pv.OFF_SCREEN = prev


@pytest.fixture
def table_restored():
    """Put the view table back after a test has registered into it.

    The table is process-global, as the object registry and the clause table are, so a test that extends it
    would otherwise leak a name into every test that runs later. The same dict object is refilled rather than
    replaced, because :data:`NAMED_VIEWS` is a read-only view *of that object*.

    Yields:
        None; the table is snapshotted before the test and restored after it.
    """
    from digitalearth.three_d.view import views

    before = dict(views._VIEWS)
    yield
    views._VIEWS.clear()
    views._VIEWS.update(before)


def _axis_signs(camera):
    """Return the sign of ``position - focal_point`` on each axis.

    Args:
        camera: A `Camera`, or PyVista's own camera — anything with `position` and `focal_point`.

    Returns:
        A three-tuple of ``-1``, ``0`` or ``1``. A component within 1e-6 of the focal point counts as ``0``,
        which is what "straight down" means for the two axes the camera is centred on.
    """
    offsets = [float(p) - float(f) for p, f in zip(camera.position, camera.focal_point)]
    return tuple(
        0 if abs(value) < 1e-6 else (1 if value > 0 else -1) for value in offsets
    )


def _scene_with_something_to_frame():
    """Return an off-screen scene holding one cube, so the presets have bounds to frame.

    Returns:
        The scene; the caller closes it.
    """
    scene = Scene3D(off_screen=True)
    scene.add_mesh(pv.Cube())
    return scene


class TestTheTableIsHeldToPyVista:
    """The drift guard: the table is data, and this is what stops it rotting."""

    def test_the_table_ships_exactly_the_documented_names(self):
        """A preset added without a word here, or removed from under one, is a failure either way."""
        assert tuple(sorted(view_names())) == SHIPPED

    @pytest.mark.parametrize("name", REGISTERED)
    def test_every_view_names_a_real_plotter_method(self, name):
        """The table is built over PyVista's own `view_*` methods; a typo in one is a broken preset."""
        method = getattr(pv.Plotter, named_view(name).method, None)
        assert callable(method), (
            f"{name!r} names {named_view(name).method!r}, which pyvista.Plotter does not offer"
        )

    @pytest.mark.parametrize("name", REGISTERED)
    def test_every_views_options_bind_to_that_method(self, name):
        """An option PyVista's method does not take would raise only when the view was first used."""
        preset = named_view(name)
        signature = inspect.signature(getattr(pv.Plotter, preset.method))
        signature.bind(None, **dict(preset.options))

    @pytest.mark.parametrize("name", REGISTERED)
    def test_every_view_describes_itself(self, name):
        """A name with no description is a table row a reader cannot use."""
        assert named_view(name).describes.strip()


class TestAViewMovesTheRealCamera:
    """What the engine received — the plotter's own camera, after the preset was applied."""

    @pytest.mark.parametrize(("name", "expected"), sorted(DIRECTIONS.items()))
    def test_the_preset_puts_the_plotter_camera_where_its_name_says(
        self, name, expected
    ):
        """Read off `pyvista.Plotter.camera`, so a preset that records a view it never applies fails."""
        scene = _scene_with_something_to_frame()
        scene.view(name)
        signs = _axis_signs(scene.plotter.camera)
        scene.close()
        assert signs == expected

    def test_the_scene_reports_the_view_as_a_camera(self):
        """The preset lands in the tier's own vocabulary, so it can be stored and set again."""
        scene = _scene_with_something_to_frame()
        camera = scene.view("top").camera
        scene.close()
        assert isinstance(camera, Camera)

    def test_a_named_view_survives_the_next_render(self):
        """`_apply_camera` rewrites the stored camera before every render, so the preset must be stored."""
        scene = _scene_with_something_to_frame()
        scene.view("top")
        scene.render()
        signs = _axis_signs(scene.plotter.camera)
        scene.close()
        assert signs == (0, 0, 1)

    def test_the_view_reaches_the_figures_panel(self):
        """A figure carries the live camera, so a scene looked at from the top describes one."""
        scene = _scene_with_something_to_frame()
        scene.view("front")
        signs = _axis_signs(scene.figure_spec.panels[0].view)
        scene.close()
        assert signs == (0, -1, 0)

    def test_two_presets_in_a_row_leave_the_second_one_showing(self):
        """The presets are absolute viewpoints, not increments, so the last one wins."""
        scene = _scene_with_something_to_frame()
        scene.view("top").view("left")
        signs = _axis_signs(scene.plotter.camera)
        scene.close()
        assert signs == (-1, 0, 0)

    def test_the_call_returns_the_scene_so_it_chains(self):
        """Every view-setting verb on this tier returns `Self`; a preset is not an exception."""
        scene = _scene_with_something_to_frame()
        returned = scene.view("isometric")
        same = returned is scene
        scene.close()
        assert same

    def test_a_view_does_not_reset_the_scenes_vertical_exaggeration(self):
        """A viewpoint says where to stand, not how tall the relief is (the H6 rule on `Camera`)."""
        scene = _scene_with_something_to_frame()
        scene.vertical_exaggeration = 4.0
        scene.view("top")
        factor = scene.vertical_exaggeration
        scene.close()
        assert factor == 4.0


class TestAnUnknownViewIsRefused:
    """A name the table does not hold."""

    def test_the_refusal_names_the_views_that_do_exist(self):
        """The way out of the error is the list of names, so the message carries it."""
        with pytest.raises(KeyError) as refusal:
            named_view("birdseye")
        assert "isometric" in refusal.value.args[0], refusal.value.args[0]

    def test_the_scene_refuses_it_too(self):
        """`view()` does not invent a preset for a name nobody registered."""
        scene = Scene3D(off_screen=True)
        with pytest.raises(KeyError):
            scene.view("birdseye")
        scene.close()


class TestACallerCanExtendTheTable:
    """Registration — the half that makes the table a table rather than seven methods."""

    def test_a_registered_view_is_applied_by_name(self, table_restored):
        """The point of the registry: a caller's own name reaches the plotter like a shipped one."""
        register_view(
            "underside",
            method="view_xy",
            describes="from below, for a cave roof",
            negative=True,
        )
        scene = _scene_with_something_to_frame()
        scene.view("underside")
        signs = _axis_signs(scene.plotter.camera)
        scene.close()
        assert signs == (0, 0, -1)

    def test_a_registered_view_is_listed(self, table_restored):
        """It is in the same table as the shipped ones, not a second mechanism beside them."""
        register_view(
            "underside", method="view_xy", describes="from below", negative=True
        )
        assert "underside" in view_names()

    def test_registration_returns_the_record(self, table_restored):
        """The caller gets the row back, so it can be held onto rather than looked up again."""
        made = register_view("underside", method="view_xy", describes="from below")
        assert isinstance(made, NamedView)

    def test_a_method_pyvista_does_not_have_is_refused(self, table_restored):
        """The mutation the guard exists for: a view over a method that is not there."""
        with pytest.raises(ValueError, match="view_from_behind"):
            register_view("nonsense", method="view_from_behind", describes="nowhere")

    def test_a_method_that_is_not_a_view_is_refused(self, table_restored):
        """A real `Plotter` method that does not set a viewpoint is not a view either."""
        with pytest.raises(ValueError, match="add_mesh"):
            register_view("nonsense", method="add_mesh", describes="not a viewpoint")

    def test_an_option_the_method_does_not_take_is_refused(self, table_restored):
        """Bound at registration, so a bad keyword fails on the line that wrote it."""
        with pytest.raises(ValueError, match="upside_down"):
            register_view(
                "nonsense", method="view_xy", describes="nowhere", upside_down=True
            )

    def test_a_name_already_in_the_table_is_refused(self, table_restored):
        """Two libraries registering `top` would otherwise silently fight over it."""
        with pytest.raises(ValueError, match="top"):
            register_view("top", method="view_xy", describes="a second top")

    def test_replace_is_how_a_caller_overrides_a_shipped_view(self, table_restored):
        """Overriding is allowed, but it has to be asked for in as many words."""
        register_view("top", method="view_xy", describes="a parallel top", replace=True)
        assert named_view("top").describes == "a parallel top"

    def test_a_blank_name_is_refused(self, table_restored):
        """A name that is not a name would sit in the table unreachable."""
        with pytest.raises(ValueError, match="name"):
            register_view("   ", method="view_xy", describes="nowhere")

    def test_a_forgotten_view_leaves_the_table(self, table_restored):
        """The table is process-global, so what goes in has to be able to come out again."""
        register_view(
            "underside", method="view_xy", describes="from below", negative=True
        )
        forget_view("underside")
        assert "underside" not in view_names()

    def test_forgetting_gives_the_row_back(self, table_restored):
        """Returned so a caller can put it back, which is how a fixture restores the table."""
        made = register_view("underside", method="view_xy", describes="from below")
        assert forget_view("underside") == made

    def test_forgetting_a_name_nothing_registered_is_refused(self, table_restored):
        """The same refusal as looking one up, since it is the same question about the same table."""
        with pytest.raises(KeyError, match="birdseye"):
            forget_view("birdseye")

    def test_the_read_only_view_shows_a_registered_row(self, table_restored):
        """`NAMED_VIEWS` is a view *of* the live table, not a copy taken at import."""
        register_view("underside", method="view_xy", describes="from below")
        assert "underside" in NAMED_VIEWS


class TestAViewCanBeRegisteredForOneBlock:
    """L7 — `temporary_view`, the scoped registration `base/registry.py` already set the precedent for.

    `_VIEWS` is a process-global dict, and `register_view`/`forget_view` were the only way in and out — so a
    test or a notebook that registered a view had to remember `forget_view` in a `finally`, or leak the name
    into everything that ran afterwards. `registry.temporary_kind` is the same shape for layer kinds, so this
    is symmetry rather than a new idea.
    """

    @staticmethod
    def _entered(row: NamedView) -> None:
        """Enter and leave the block for one row, doing nothing inside it.

        Args:
            row: The row to install for the block.
        """
        with temporary_view(row):
            pass

    @staticmethod
    def _failing_block(row: NamedView) -> None:
        """Enter the block for one row and fail inside it.

        Args:
            row: The row to install for the block.

        Raises:
            RuntimeError: always — what is being asked is what the table looks like afterwards.
        """
        with temporary_view(row):
            raise RuntimeError("the block failed")

    def test_the_view_resolves_inside_the_block_and_is_gone_after(self):
        """The name is registered for the block and the table is put back when it ends."""
        row = NamedView("scratch_top", "view_xy", "from directly above, for one block")
        with temporary_view(row):
            inside = "scratch_top" in view_names()
        assert inside, "the view must resolve inside the block"
        assert "scratch_top" not in view_names(), (
            f"the block leaked the name: {view_names()}"
        )

    def test_a_shipped_view_is_restored_rather_than_dropped(self):
        """Replacing a built-in for a block puts the built-in back, not nothing.

        Test scenario:
            This is the half a `try/finally` around `register_view(replace=True)` gets wrong: `forget_view`
            deletes the name, so the shipped row is gone for the rest of the process.
        """
        shipped = named_view("top")
        stand_in = NamedView(
            "top", "view_xy", "a stand-in description", shipped.options
        )
        with temporary_view(stand_in):
            described = named_view("top").describes
        assert described == "a stand-in description", (
            f"the stand-in did not take effect, got {described!r}"
        )
        assert named_view("top").describes == shipped.describes, (
            f"the shipped row was not restored, got {named_view('top').describes!r}"
        )

    def test_the_table_is_restored_even_when_the_block_raises(self):
        """A failing block must not leave its view behind — which is the whole reason for the context manager."""
        row = NamedView("scratch_side", "view_yz", "from the side, for one block")
        with pytest.raises(RuntimeError):
            self._failing_block(row)
        assert "scratch_side" not in view_names(), (
            f"a raising block leaked the name: {view_names()}"
        )

    def test_the_row_is_checked_against_pyvista_before_the_block_runs(self):
        """A method PyVista does not have is refused where it was written, as `register_view` refuses it.

        Test scenario:
            A scoped registration that skipped the check would move the `AttributeError` from the line that
            wrote the row into `NamedView.apply`, in a scene that was drawing a moment earlier — which is the
            trade `register_view` explicitly declines to make.
        """
        row = NamedView("nowhere", "view_from_behind", "nowhere")
        with pytest.raises(ValueError) as excinfo:
            self._entered(row)
        assert "view_from_behind" in str(excinfo.value), (
            f"the refusal must name the method it could not find, got: {excinfo.value}"
        )
        assert "nowhere" not in view_names(), "a refused row must not be in the table"

    def test_a_scene_really_looks_from_a_temporary_view(self):
        """The registration is the real one, so a scene can be aimed by the name inside the block."""
        row = NamedView(
            "scratch_under", "view_xy", "from below, for one block", {"negative": True}
        )
        scene = Scene3D(off_screen=True)
        try:
            scene.terrain(
                get_source(np.add.outer(np.arange(4.0), np.arange(5.0))), name="dem"
            )
            with temporary_view(row):
                aimed = scene.view("scratch_under").camera.position[2]
        finally:
            scene.close()
        assert aimed < 0.0, (
            f"a view from below puts the camera under the scene, got z={aimed}"
        )

    def test_a_padded_name_is_installed_stripped_as_register_view_installs_it(self):
        """One row may not reach the table under two names depending on which door it came through.

        Test scenario:
            `register_view` strips the name it is given, so ``" padded "`` is registered as ``"padded"``.
            `temporary_view` installed the row's name verbatim, so the same row was reachable as
            ``" padded "`` through one door and ``"padded"`` through the other, and `named_view("padded")`
            raised inside a block that had just installed it (review R2-L15).
        """
        row = NamedView(" spaced ", "view_xy", "from directly above, for one block")
        with temporary_view(row):
            names = view_names()
        assert "spaced" in names, f"the block installed the name unstripped: {names}"

    def test_a_padded_name_leaves_no_unstripped_row_behind(self):
        """The other half: nothing is installed under the spelling the name was written with."""
        row = NamedView(" spaced ", "view_xy", "from directly above, for one block")
        with temporary_view(row):
            names = view_names()
        assert " spaced " not in names, (
            f"the block installed two rows for one view: {names}"
        )

    def test_the_row_the_block_installs_carries_the_stripped_name(self):
        """A row whose `name` disagrees with its key is a row `forget_view` hands back mis-keyed."""
        row = NamedView(" spaced ", "view_xy", "from directly above, for one block")
        with temporary_view(row):
            installed = named_view("spaced").name
        assert installed == "spaced", f"the installed row is named {installed!r}"

    def test_a_name_that_is_not_a_name_is_refused_as_register_view_refuses_it(self):
        """A blank name sits in the table unreachable, which is why one door already refuses it.

        Test scenario:
            `register_view("   ")` raises; `temporary_view` accepted the same name and installed a row under
            ``""``. Two doors into one table have to ask the same question of what goes through them.
        """
        row = NamedView("   ", "view_xy", "from directly above, for one block")
        with pytest.raises(ValueError, match="name"):
            self._entered(row)

    def test_a_refused_name_leaves_the_table_as_it_was(self):
        """A refusal is not an installation, so nothing may be left under the empty spelling."""
        row = NamedView("   ", "view_xy", "from directly above, for one block")
        with pytest.raises(ValueError, match="name"):
            self._entered(row)
        assert "" not in view_names(), (
            f"a refused row reached the table: {view_names()}"
        )


def _dem_scene():
    """A headless scene with one DEM terrain named 'dem'."""
    dem = np.add.outer(np.linspace(0.0, 1.0, 8), np.linspace(0.0, 1.0, 8))
    scene = Scene3D(off_screen=True)
    scene.terrain(get_source(dem), name="dem")
    return scene


def _scene_with_a_described_but_undrawn_layer():
    """Return a scene whose figure names a 'cloud' layer the renderer skipped for having no points.

    A point cloud is built from real points so the figure describes the layer, its source is then
    re-pointed at an empty table, and the figure is drawn into a fresh scene — the stored-figure whose
    data became empty, where the layer is described but not drawn. The caller closes the returned scene.

    Returns:
        A headless `Scene3D` whose `actor_of("cloud")` is `None` while `"cloud"` is in its `layer_ids`.
    """
    built = Scene3D(off_screen=True)
    built.point_cloud(np.array([[0.0, 0.0, 1.0], [1.0, 1.0, 2.0]]), name="cloud")
    figure = built.figure_spec
    empty_source = DataRef.of(
        np.empty((0, 3), dtype="float64"), name="undrawn-cloud-source"
    )
    emptied = replace(figure, sources={**figure.sources, "cloud": empty_source})
    built.close()
    return Scene3D.from_figure(emptied, off_screen=True)


class TestViewAngles:
    """view_angles(azimuth, elevation) frames from the compass vocabulary on the scene's centre."""

    def test_returns_self(self):
        """view_angles chains like the other view builders."""
        scene = _dem_scene()
        assert scene.view_angles(225.0, 30.0) is scene
        scene.close()

    def test_south_west_elevated_places_the_camera(self):
        """azimuth=225 stands south-west (-x, -y of the focal point); elevation=30 stands above it."""
        scene = _dem_scene()
        cam = scene.view_angles(azimuth=225.0, elevation=30.0).camera
        fp, pos = cam.focal_point, cam.position
        assert pos[0] < fp[0], (
            f"camera should stand west of the focal point: {pos} vs {fp}"
        )
        assert pos[1] < fp[1], (
            f"camera should stand south of the focal point: {pos} vs {fp}"
        )
        assert pos[2] > fp[2], (
            f"camera should stand above the focal point: {pos} vs {fp}"
        )
        scene.close()

    def test_distance_pushes_the_camera_further_out(self):
        """A larger explicit distance stands the camera further from the focal point."""
        scene = _dem_scene()
        near = scene.view_angles(90.0, 45.0, distance=2.0).camera
        far = scene.view_angles(90.0, 45.0, distance=20.0).camera
        d_near = float(np.linalg.norm(np.subtract(near.position, near.focal_point)))
        d_far = float(np.linalg.norm(np.subtract(far.position, far.focal_point)))
        assert d_far > d_near, (
            f"distance=20 should stand further than distance=2: {d_far} vs {d_near}"
        )
        scene.close()

    def test_zero_span_scene_falls_back_to_a_unit_viewing_distance(self):
        """A single-point scene has a zero-length diagonal, so the derived distance is the 1.0 fallback."""
        scene = Scene3D(off_screen=True)
        scene.add_mesh(pv.PolyData(np.array([[2.0, 3.0, 4.0]])))
        cam = scene.view_angles(90.0, 45.0).camera
        distance = float(np.linalg.norm(np.subtract(cam.position, cam.focal_point)))
        scene.close()
        assert distance == pytest.approx(1.0), (
            f"a zero-span scene should fall back to distance 1.0, got {distance}"
        )

    def test_straight_down_and_up_frame_the_poles_without_crashing(self):
        """elevation=+/-90 frames straight down/up via a horizontal view_up at the poles, not a ValueError."""
        scene = _dem_scene()
        down = scene.view_angles(0.0, 90.0).camera
        assert down.position[2] > down.focal_point[2], (
            f"straight-down camera should sit above the focal point: {down.position} vs {down.focal_point}"
        )
        assert down.position[0] == pytest.approx(down.focal_point[0]), (
            "straight-down camera should sit over focal x"
        )
        assert down.position[1] == pytest.approx(down.focal_point[1]), (
            "straight-down camera should sit over focal y"
        )
        up = scene.view_angles(0.0, -90.0).camera
        assert up.position[2] < up.focal_point[2], (
            f"straight-up camera should sit below the focal point: {up.position} vs {up.focal_point}"
        )
        scene.close()


class TestResetCamera:
    """reset_camera() refits the view to the whole scene or one layer."""

    def test_returns_self_whole_scene_and_layer(self):
        """reset_camera chains, for the whole scene and for a named layer."""
        scene = _dem_scene()
        assert scene.reset_camera() is scene
        assert scene.reset_camera("dem") is scene
        scene.close()

    def test_frames_on_a_layer_refits_a_bad_camera(self):
        """Framing on a layer pulls back a camera parked far away (the refit changes the viewpoint)."""
        scene = _dem_scene()
        before = scene.view_angles(0.0, 0.0, distance=1000.0).camera
        after = scene.reset_camera("dem").camera
        assert tuple(after.position) != tuple(before.position), (
            "reset_camera did not refit the view"
        )
        scene.close()

    def test_missing_layer_raises_keyerror(self):
        """A layer id nothing drew is a KeyError, naming the id."""
        scene = _dem_scene()
        with pytest.raises(KeyError, match="nope"):
            scene.reset_camera("nope")
        scene.close()

    def test_described_but_not_drawn_layer_raises_valueerror(self):
        """A layer the figure names but the renderer skipped has no bounds, so framing on it is refused."""
        scene = _scene_with_a_described_but_undrawn_layer()
        assert "cloud" in scene.layer_ids, (
            f"the empty-source layer must stay described: {scene.layer_ids}"
        )
        assert scene.actor_of("cloud") is None, (
            "the empty-source layer must be described but not drawn to exercise the ValueError branch"
        )
        with pytest.raises(ValueError, match="described but not drawn"):
            scene.reset_camera("cloud")
        scene.close()


def _elevation(camera):
    """Return how steeply a camera looks down, in degrees.

    Args:
        camera: Anything with `position` and `focal_point`.

    Returns:
        The angle above the horizontal, negative when the camera looks up.
    """
    offset = np.subtract(camera.position, camera.focal_point)
    return float(np.degrees(np.arcsin(offset[2] / np.linalg.norm(offset))))


def _stretched_scene(factor, **settings):
    """Return an off-screen scene of a small hill whose heights are drawn `factor` times too large.

    Args:
        factor: The vertical exaggeration.
        **settings: Passed to `Scene3D`.

    Returns:
        The scene; the caller closes it.
    """
    dem = np.add.outer(np.linspace(0, 1, 8), np.linspace(0, 1, 8))
    scene = Scene3D(off_screen=True, window_size=(120, 90), **settings)
    scene.terrain(get_source(dem), z_exaggeration=factor)
    return scene


#: How steeply a camera at (1, 1, 1) looks down on the origin.
ISOMETRIC = float(np.degrees(np.arcsin(1 / np.sqrt(3))))


class TestAStretchedSceneIsSeenFromTheUsualAngle:
    """The exaggeration stretches the relief; it must not lower or raise the camera with it."""

    @pytest.mark.parametrize("factor", [0.25, 1.0, 4.0, 15.0])
    def test_the_view_a_scene_starts_with(self, factor):
        """The first picture looks down as steeply at any exaggeration."""
        with _stretched_scene(factor) as scene:
            scene.screenshot()
            assert _elevation(scene.plotter.camera) == pytest.approx(ISOMETRIC)

    @pytest.mark.parametrize("factor", [0.25, 4.0, 15.0])
    def test_the_isometric_view(self, factor):
        """The named view is the same one."""
        with _stretched_scene(factor) as scene:
            scene.view("isometric")
            assert _elevation(scene.plotter.camera) == pytest.approx(ISOMETRIC)

    def test_from_the_opposite_side(self):
        """PyVista's own method, from below and behind."""
        with _stretched_scene(8.0) as scene:
            scene.plotter.view_isometric(negative=True)
            assert _elevation(scene.plotter.camera) == pytest.approx(-ISOMETRIC)

    def test_a_theme_can_name_another_view(self):
        """A theme's camera position is a direction, and is kept as it is."""
        theme = pv.themes.DocumentTheme()
        theme.camera.position = [0.0, -1.0, 1.0]
        with _stretched_scene(8.0, theme=theme) as scene:
            scene.screenshot()
            assert _elevation(scene.plotter.camera) == pytest.approx(45.0)

    def test_side_by_side_with_different_exaggerations(self):
        """Every cell of a grid has its own scale and the same angle."""
        plotter = grid(
            [_stretched_scene(factor) for factor in (1.0, 10.0)],
            link=False,
            off_screen=True,
        )
        plotter.screenshot()
        angles = [_elevation(renderer.camera) for renderer in plotter.renderers]
        plotter.close()
        assert angles == pytest.approx([ISOMETRIC, ISOMETRIC])

    def test_a_scene_with_nothing_in_it(self):
        """There is nothing to look at the middle of, so the camera looks at the origin."""
        with Scene3D(off_screen=True) as scene:
            scene.vertical_exaggeration = 5.0
            camera = scene.plotter.camera
            assert tuple(camera.focal_point) == (0.0, 0.0, 0.0)
            assert _elevation(camera) == pytest.approx(ISOMETRIC)


#: What reads the camera of a scene, each of them before anything is drawn.
READS = {
    "light": lambda scene: scene.light((300, 300, 500)),
    "light with a cone": lambda scene: scene.light(
        (300, 300, 500), (200, 200, 0), cone=30
    ),
    "camera": lambda scene: scene.camera,
    "figure_spec": lambda scene: scene.figure_spec,
    "inset": lambda scene: Scene3D(off_screen=True).inset(scene).close(),
}


def _block(scene):
    """Add a block that is far larger than the view of an empty scene."""
    scene.add_mesh(pv.Box((0, 400, 0, 400, 0, 100)), color="tan")


def _tower(scene):
    """Add a tower that stands far above the block."""
    scene.add_mesh(pv.Box((0, 50, 0, 50, 0, 900)), color="tan")


def _view_after(*steps):
    """Return where a scene is looked at from, and where to, in its first picture after some steps."""
    with Scene3D(off_screen=True, window_size=(150, 100)) as scene:
        scene.plotter
        for step in steps:
            step(scene)
        scene.screenshot()
        camera = scene.plotter.camera
        return [*camera.position, *camera.focal_point]


def _turn_by_hand(scene):
    """Turn the isometric view of a scene that has a picture, as its window does, and return VTK's camera."""
    scene.screenshot()
    scene.plotter.view_isometric()
    live = scene.plotter.renderer.GetActiveCamera()
    live.Azimuth(40)
    return live


class TestReadingTheCameraLeavesItAlone:
    """PyVista aims a camera when it is read, and marks it as set, so the first picture did not frame the scene."""

    @pytest.mark.parametrize("read", READS.values(), ids=READS)
    def test_what_is_drawn_after_it_is_framed(self, read):
        """Before the first layer, and between two of them (#974)."""
        assert _view_after(read, _block) == pytest.approx(_view_after(_block))
        assert _view_after(_block, read, _tower) == pytest.approx(
            _view_after(_block, _tower)
        )

    @pytest.mark.parametrize("read", READS.values(), ids=READS)
    def test_a_camera_that_was_set_is_kept(self, read):
        """On the scene, or on its plotter."""
        where = Camera.look_at(
            (0.0, 0.0, 0.0), azimuth=225.0, elevation=30.0, distance=10.0
        )
        on_the_scene = lambda scene: setattr(scene, "camera", where)
        on_the_plotter = lambda scene: scene.plotter.view_xy()
        assert _view_after(on_the_scene, read, _block)[:3] == pytest.approx(
            where.position
        )
        assert _view_after(on_the_plotter, read, _block) == pytest.approx(
            _view_after(on_the_plotter, _block)
        )

    def test_it_is_where_the_first_picture_looks_from(self):
        """Read before that picture, with something to look at."""
        with Scene3D(off_screen=True, window_size=(150, 100)) as scene:
            _block(scene)
            before = scene.camera.position
            scene.screenshot()
            assert before == pytest.approx(scene.camera.position)

    def test_a_view_turned_by_hand_is_kept(self):
        """However often it is read. PyVista does not mark its isometric view, or one turned from it, as set."""
        with Scene3D(off_screen=True, window_size=(150, 100)) as scene:
            _block(scene)
            turned = _turn_by_hand(scene).GetPosition()
            assert scene.camera.position == pytest.approx(turned)
            assert scene.camera.position == pytest.approx(turned)
        assert scene.camera.position == pytest.approx(turned), "once it is closed"

    def test_a_scene_closed_without_a_picture_has_one(self):
        """It is where that picture would have looked from, and is in the figure too."""
        with Scene3D(off_screen=True, window_size=(150, 100)) as scene:
            _block(scene)
        expected = pytest.approx(_view_after(_block)[:3])
        assert scene.camera.position == expected
        assert scene.figure_spec.panels[0].view.position == expected


def _hut(scene):
    """Add a small block in a corner of the large one."""
    scene.add_mesh(pv.Box((5, 15, 5, 15, 0, 110)), color="red", name="hut")


#: What aims the camera at a part of the scene, here at the corner with the hut.
FRAMES = {
    "set_bounds": lambda scene: scene.set_bounds((0, 0, 20, 20)),
    "domain": lambda scene: scene.domain((0, 0, 20, 20)),
    "reset_camera": lambda scene: scene.reset_camera("hut"),
}


class TestFramingAPartOfTheScene:
    """Before the first picture it was ignored, and the whole scene was shown (#974)."""

    @pytest.mark.parametrize("frame", FRAMES.values(), ids=FRAMES)
    def test_the_first_picture_shows_that_part(self, frame):
        """As a later one does, whether or not the camera was read before it."""
        expected = _view_after(_block, _hut, Scene3D.screenshot, frame)
        assert expected[3:5] == pytest.approx([10, 10])
        assert _view_after(_block, _hut, frame) == pytest.approx(expected)
        for read in READS.values():
            assert _view_after(read, _block, _hut, frame) == pytest.approx(expected)
            assert _view_after(_block, _hut, read, frame) == pytest.approx(expected)

    @pytest.mark.parametrize("frame", FRAMES.values(), ids=FRAMES)
    def test_a_view_turned_by_hand_keeps_its_direction(self, frame):
        """It is moved to that part, and not turned back."""
        with Scene3D(off_screen=True, window_size=(150, 100)) as scene:
            _block(scene)
            _hut(scene)
            live = _turn_by_hand(scene)
            direction = live.GetDirectionOfProjection()
            frame(scene)
            assert live.GetDirectionOfProjection() == pytest.approx(direction)
            assert live.GetFocalPoint()[:2] == pytest.approx((10, 10))
