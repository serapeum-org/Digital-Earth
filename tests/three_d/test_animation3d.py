"""Tests for the D3.6 animation/delivery helpers (digitalearth.three_d.AnimationMixin).

Gated on the optional ``3d`` extra (pyvista + imageio). Covers orbit fly-throughs to GIF/MP4, the frame-by-frame
``animate`` driver, the movie-vs-gif writer dispatch, and the trame jupyter-backend switch.
"""

import numpy as np
import pytest

pv = pytest.importorskip("pyvista")
pytest.importorskip("imageio")

from digitalearth.base.sources import get_source
from digitalearth.three_d import Scene3D
from digitalearth.three_d.temporal import animation
from digitalearth.three_d.temporal.animation import (
    _checked_clim,
    _finite_number,
    _freeze_colour_range,
    _open_writer,
    _up_vector,
)


@pytest.fixture(autouse=True)
def _force_off_screen():
    """Render headless for every test."""
    prev = pv.OFF_SCREEN
    pv.OFF_SCREEN = True
    yield
    pv.OFF_SCREEN = prev


def _terrain_scene():
    """A small terrain scene to animate."""
    dem = np.add.outer(np.linspace(0.0, 1.0, 10), np.linspace(0.0, 1.0, 10))
    scene = Scene3D(off_screen=True)
    scene.terrain(get_source(dem), z_exaggeration=3.0)
    return scene


def test_orbit_writes_a_gif(tmp_path):
    """orbit() sweeps the camera and writes a non-empty GIF."""
    scene = _terrain_scene()
    out = scene.orbit(str(tmp_path / "spin.gif"), n_frames=6)
    assert (tmp_path / "spin.gif").stat().st_size > 0
    assert out.endswith("spin.gif")
    scene.close()


def test_orbit_writes_an_mp4(tmp_path):
    """A video suffix routes orbit() through open_movie and writes a non-empty MP4."""
    scene = _terrain_scene()
    scene.orbit(str(tmp_path / "spin.mp4"), n_frames=6, fps=10)
    assert (tmp_path / "spin.mp4").stat().st_size > 0
    scene.close()


def test_animate_drives_frames_via_callback(tmp_path):
    """animate() calls the update callback once per frame and writes a non-empty GIF."""
    scene = _terrain_scene()
    calls = []

    def grow(s, factor):
        calls.append(factor)
        s.layers[0][0].points[:, 2] *= factor

    scene.record([1.05, 1.05, 1.05], str(tmp_path / "grow.gif"), grow)
    assert calls == [1.05, 1.05, 1.05]
    assert (tmp_path / "grow.gif").stat().st_size > 0
    scene.close()


def test_jupyter_switches_backend(monkeypatch):
    """jupyter() calls pyvista.set_jupyter_backend with the requested backend."""
    captured = {}
    monkeypatch.setattr(
        pv, "set_jupyter_backend", lambda b: captured.setdefault("backend", b)
    )
    scene = Scene3D(off_screen=True)
    scene.jupyter("static")
    assert captured["backend"] == "static"
    scene.close()


def test_finalize_frames_noop_without_writer():
    """_finalize_frames is a safe no-op when no GIF/MP4 writer was opened (defensive path)."""
    from digitalearth.three_d.temporal.animation import _finalize_frames

    scene = Scene3D(off_screen=True)  # never opened a writer -> plotter has no mwriter
    _finalize_frames(scene.plotter)  # must not raise
    scene.close()


def test_animate_finalizes_writer_even_when_update_raises(tmp_path):
    """If the update callback raises mid-animation, the frame writer is still finalized (try/finally)."""
    scene = _terrain_scene()
    out = tmp_path / "boom.gif"

    def boom(s, frame):
        s.plotter.write_frame()
        raise RuntimeError("frame blew up")

    destination = str(out)
    with pytest.raises(RuntimeError, match="blew up"):
        scene.record([1, 2], destination, boom)
    # finally-block ran: the writer was flushed/closed (no lingering open mwriter)
    assert (
        getattr(scene.plotter, "mwriter", None) is None or scene.plotter.mwriter.closed
    )
    scene.close()


def _record_pyvista_calls(monkeypatch, scene):
    """Record what orbit() hands to each pyvista call, rendering nothing.

    The frame writer is stubbed out too. Not because closing an empty one fails — it does not, as
    `test_orbit_finalizes_writer_when_an_unknown_kwarg_raises` relies on — but because these tests are about
    which arguments reach which call, and opening a writer for that is pure cost.
    """
    seen = {}

    def fake_generate(**kwargs):
        seen["generate_orbital_path"] = kwargs
        return pv.PolyData()

    def fake_orbit(orbital_path, **kwargs):
        seen["orbit_on_path"] = kwargs

    monkeypatch.setattr(animation, "_open_writer", lambda *a, **k: None)
    monkeypatch.setattr(animation, "_finalize_frames", lambda *a, **k: None)
    monkeypatch.setattr(scene.plotter, "generate_orbital_path", fake_generate)
    monkeypatch.setattr(scene.plotter, "orbit_on_path", fake_orbit)
    return seen


def test_orbit_forwards_the_path_shape_to_the_generator(monkeypatch, tmp_path):
    """factor, shift and viewup reach generate_orbital_path, which is the call that shapes the orbit."""
    scene = _terrain_scene()
    seen = _record_pyvista_calls(monkeypatch, scene)
    scene.orbit(
        str(tmp_path / "spin.gif"),
        n_frames=6,
        factor=0.7,
        shift=2.4,
        viewup=(0.0, 0.0, 1.0),
    )
    generated = seen["generate_orbital_path"]
    assert generated["factor"] == 0.7, (
        f"factor must reach the generator, got {generated}"
    )
    assert generated["shift"] == 2.4, f"shift must reach the generator, got {generated}"
    assert np.array_equal(generated["viewup"], (0.0, 0.0, 1.0)), (
        f"viewup must reach the generator, got {generated}"
    )
    assert generated["n_points"] == 6, (
        f"n_frames is the generator's n_points, got {generated}"
    )
    scene.close()


def test_orbit_path_defaults_are_the_documented_ones(monkeypatch, tmp_path):
    """Calling orbit() with no shaping arguments sends the documented defaults, so old clips are unchanged.

    The values are asserted as *our* contract, not against `inspect.signature(pv.Plotter...)`. They were
    chosen to equal pyvista's at the time of writing, but gating on upstream's would mean a pyvista release
    that changed a default turned an unrelated dependency bump into red CI — and the only way back to green,
    copying the new value, would change our users' fly-throughs. That is precisely what this test exists to
    prevent, so ours are pinned here and following upstream stays a deliberate decision.
    """
    scene = _terrain_scene()
    seen = _record_pyvista_calls(monkeypatch, scene)
    scene.orbit(str(tmp_path / "spin.gif"), n_frames=6)
    generated = seen["generate_orbital_path"]
    assert generated["factor"] == 3.0, (
        f"the documented factor default is 3.0, got {generated['factor']!r}"
    )
    assert generated["shift"] == 0.0, (
        f"the documented shift default is 0.0, got {generated['shift']!r}"
    )
    assert generated["viewup"] is None, (
        f"the documented viewup default is None, got {generated['viewup']!r}"
    )
    scene.close()


def test_orbit_gives_the_camera_the_paths_up_vector(monkeypatch, tmp_path):
    """viewup reaches both calls: a path built around one up vector and flown with another rolls the horizon."""
    scene = _terrain_scene()
    seen = _record_pyvista_calls(monkeypatch, scene)
    scene.orbit(str(tmp_path / "spin.gif"), n_frames=6, viewup=(0.0, 1.0, 0.0))
    assert np.array_equal(seen["generate_orbital_path"]["viewup"], (0.0, 1.0, 0.0)), (
        "the path needs the up vector"
    )
    assert np.array_equal(seen["orbit_on_path"]["viewup"], (0.0, 1.0, 0.0)), (
        "the camera needs the same up vector"
    )
    scene.close()


def test_orbit_kwargs_still_reach_orbit_on_path(monkeypatch, tmp_path):
    """Everything else still passes through to orbit_on_path, and does not leak into the generator.

    The two calls take different arguments — `step` is orbit_on_path's, `factor` is the generator's — so
    sending one bag to both is what made `factor` unreachable in the first place.
    """
    scene = _terrain_scene()
    seen = _record_pyvista_calls(monkeypatch, scene)
    scene.orbit(str(tmp_path / "spin.gif"), n_frames=6, step=0.25)
    assert seen["orbit_on_path"]["step"] == 0.25, (
        f"step belongs to orbit_on_path, got {seen['orbit_on_path']}"
    )
    assert "step" not in seen["generate_orbital_path"], (
        "step must not leak into the generator"
    )
    assert "factor" not in seen["orbit_on_path"], (
        "factor must not leak into orbit_on_path, which rejects it"
    )
    scene.close()


def _orbit_path_points(scene, monkeypatch, tmp_path, **shape):
    """Return the points of the path `orbit()` hands the camera for `shape`, captured from orbit_on_path.

    Going through `orbit()` is the whole point: measuring `generate_orbital_path` directly would assert
    pyvista's own geometry and stay green even with the forwarding deleted.
    """
    captured = {}

    def capture(orbital_path, **kwargs):
        captured["path"] = orbital_path

    monkeypatch.setattr(animation, "_open_writer", lambda *a, **k: None)
    monkeypatch.setattr(animation, "_finalize_frames", lambda *a, **k: None)
    monkeypatch.setattr(scene.plotter, "orbit_on_path", capture)
    scene.orbit(str(tmp_path / "measure.gif"), n_frames=8, **shape)
    return np.asarray(captured["path"].points)


def _radius_and_height(points):
    """Return the mean horizontal radius and mean height of a captured orbital path."""
    radius = float(
        np.hypot(
            points[:, 0] - points[:, 0].mean(), points[:, 1] - points[:, 1].mean()
        ).mean()
    )
    return radius, float(points[:, 2].mean())


def test_orbit_writes_a_gif_with_a_shaped_path(tmp_path):
    """A shaped orbit renders for real, not just in the argument plumbing.

    The stubbed tests above prove the arguments arrive; this proves pyvista accepts them together and still
    writes frames, which is what the stubs cannot show.
    """
    scene = _terrain_scene()
    out = scene.orbit(
        str(tmp_path / "close.gif"),
        n_frames=6,
        factor=0.9,
        shift=8.0,
        viewup=(0.0, 0.0, 1.0),
    )
    assert (tmp_path / "close.gif").stat().st_size > 0, (
        "a shaped orbit must still write frames"
    )
    assert out.endswith("close.gif")
    scene.close()


def test_factor_and_shift_actually_move_the_orbit(monkeypatch, tmp_path):
    """factor scales the orbit's radius and shift raises it, measured on the path orbit() hands the camera.

    Asserting only that a shaped orbit writes a non-empty file would pass with the feature removed, since the
    unshaped orbit writes one too — and so would measuring `generate_orbital_path` directly. The path is
    captured from `orbit_on_path`, so deleting the forwarding fails this test.
    """
    scene = _terrain_scene()
    base_radius, base_height = _radius_and_height(
        _orbit_path_points(scene, monkeypatch, tmp_path)
    )
    closer_radius, _ = _radius_and_height(
        _orbit_path_points(scene, monkeypatch, tmp_path, factor=0.9)
    )
    wider_radius, _ = _radius_and_height(
        _orbit_path_points(scene, monkeypatch, tmp_path, factor=6.0)
    )
    _, lifted_height = _radius_and_height(
        _orbit_path_points(scene, monkeypatch, tmp_path, shift=8.0)
    )
    assert closer_radius < base_radius, (
        f"factor below the default must close the orbit in: {closer_radius} !< {base_radius}"
    )
    assert wider_radius > base_radius, (
        f"factor above the default must widen the orbit: {wider_radius} !> {base_radius}"
    )
    assert lifted_height == pytest.approx(base_height + 8.0), (
        f"shift must raise the orbit by its own value: {lifted_height} != {base_height} + 8.0"
    )
    scene.close()


def test_shift_moves_along_viewup_not_along_z(monkeypatch, tmp_path):
    """shift offsets the orbit along `viewup`, which is only the z axis while viewup is z-aligned.

    pyvista computes `center += np.array(viewup) * shift`, so the two arguments interact. The docstring says
    so; this pins it through `orbit()`, because a y-up scene shifted "upwards" moves along y.
    """
    scene = _terrain_scene()
    shifted = _orbit_path_points(
        scene, monkeypatch, tmp_path, viewup=(0.0, 1.0, 0.0), shift=2.0
    )
    unshifted = _orbit_path_points(
        scene, monkeypatch, tmp_path, viewup=(0.0, 1.0, 0.0), shift=0.0
    )
    moved = shifted.mean(axis=0) - unshifted.mean(axis=0)
    assert moved[1] == pytest.approx(2.0), (
        f"a y-up shift must move along y, got {moved}"
    )
    assert moved[2] == pytest.approx(0.0, abs=1e-6), (
        f"a y-up shift must not move along z, got {moved}"
    )
    scene.close()


def test_orbit_refuses_threaded_rather_than_writing_nothing(tmp_path):
    """threaded=True is rejected: it would return a path for a file that never gets written.

    `orbit_on_path(threaded=True)` returns before the render thread has appended a frame, so orbit's
    `finally` closes the writer first and no file is produced — silently, with the path handed back as if it
    had been. Refusing is the honest answer.
    """
    scene = _terrain_scene()
    out = tmp_path / "threaded.gif"
    destination = str(out)
    with pytest.raises(ValueError, match="threaded"):
        scene.orbit(destination, n_frames=6, threaded=True)
    assert not out.exists(), "nothing should be written for a rejected orbit"
    scene.close()


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"factor": 0.0}, "positive, finite factor"),
        ({"factor": -2.0}, "positive, finite factor"),
        ({"factor": float("nan")}, "finite factor"),
        ({"factor": float("inf")}, "finite factor"),
        ({"factor": 1 + 2j}, "numeric factor"),
        ({"shift": float("nan")}, "finite shift"),
        ({"shift": "up"}, "numeric shift"),
        ({"n_frames": 1}, "at least 3"),
        ({"n_frames": 3.5}, "whole number of frames"),
        ({"viewup": ["a", "b", "c"]}, "numeric viewup"),
        ({"viewup": (0.0, 1.0)}, "3-component viewup"),
        ({"viewup": (0.0, 0.0, 0.0)}, "zero viewup"),
        ({"viewup": (0.0, 0.0, float("nan"))}, "finite viewup"),
    ],
    ids=[
        "zero-factor",
        "negative-factor",
        "nan-factor",
        "inf-factor",
        "complex-factor",
        "nan-shift",
        "string-shift",
        "too-few-frames",
        "fractional-frames",
        "string-viewup",
        "short-viewup",
        "zero-viewup",
        "nan-viewup",
    ],
)
def test_orbit_rejects_degenerate_shapes(tmp_path, kwargs, message):
    """Degenerate path arguments raise ValueError naming the argument, instead of rendering nonsense.

    Args:
        tmp_path: Destination for the file that must not be written.
        kwargs: The single degenerate argument under test.
        message: Fragment the error must contain, so the message names the offending argument.

    Test scenario:
        Before these arguments existed none of these values was reachable. A zero or negative factor gives a
        degenerate or mirrored path, fewer than three frames is not a circle, and a two-component viewup fails
        deep inside numpy with a message naming neither viewup nor orbit.
    """
    scene = _terrain_scene()
    destination = str(tmp_path / "bad.gif")
    with pytest.raises(ValueError, match=message):
        scene.orbit(destination, **kwargs)
    scene.close()


def test_orbit_finalizes_writer_when_an_unknown_kwarg_raises(tmp_path):
    """An unrecognised orbit_kwarg raises TypeError, and the frame writer is still finalized (try/finally).

    Test scenario:
        `orbit_on_path` takes no `**kwargs`, so anything it does not name — the docstring calls out `factor`
        and `shift`, which are the named arguments here instead — raises TypeError from inside the try block.
        The writer must still be flushed and closed, or the plotter is left holding an open GIF writer and the
        next render appends to a half-written file. `animate` has this covered; `orbit` did not, and the new
        keyword surface makes it the likelier way in.
    """
    scene = _terrain_scene()
    out = tmp_path / "boom.gif"
    destination = str(out)
    with pytest.raises(TypeError, match="not_a_real_orbit_argument"):
        scene.orbit(destination, n_frames=4, not_a_real_orbit_argument=1.0)
    assert (
        getattr(scene.plotter, "mwriter", None) is None or scene.plotter.mwriter.closed
    ), "the frame writer must be closed even when orbit_on_path rejects a keyword"
    scene.close()


def test_jupyter_round_trips_the_process_global_backend():
    """jupyter() really does change PyVista's process-wide backend, and it can be put back.

    The doctest on the method shows the same round trip, but a doctest shares its interpreter with every other
    one in `doctests-3d`. Asserting it here, where the restore is in a fixture-free `finally` that pytest
    cannot skip, is what makes the claim safe to make.
    """
    scene = _terrain_scene()
    previous = pv.global_theme.jupyter_backend
    try:
        scene.jupyter("static")
        assert pv.global_theme.jupyter_backend == "static", (
            f"jupyter() must set the backend, got {pv.global_theme.jupyter_backend!r}"
        )
    finally:
        # close first: a raising restore would otherwise leak the window as well as the backend
        scene.close()
        pv.set_jupyter_backend(previous)
    assert pv.global_theme.jupyter_backend == previous, (
        f"the backend must round-trip, got {pv.global_theme.jupyter_backend!r} not {previous!r}"
    )


class TestShowUsesTheChosenNotebookBackend:
    """What `jupyter()` and PyVista's own setting name is what `show()` displays a scene with."""

    @pytest.fixture
    def shown(self, monkeypatch):
        """Record the backend a scene is displayed with, and put the process-wide one back afterwards.

        Yields:
            The list the backends are added to.
        """
        used = []
        monkeypatch.setattr(
            "pyvista.jupyter.notebook.handle_plotter",
            lambda plotter, backend=None, **kwargs: used.append(backend),
        )
        previous = pv.global_theme.jupyter_backend
        pv.set_jupyter_backend(None)
        yield used
        pv.set_jupyter_backend(previous)

    @staticmethod
    def _scene(**settings):
        """Return a scene that takes itself to be in a notebook."""
        scene = Scene3D(off_screen=True, notebook=True, **settings)
        scene.add_mesh(pv.Sphere())
        return scene

    @staticmethod
    def _theme(backend):
        """Return a theme that names a notebook backend."""
        theme = pv.themes.DocumentTheme()
        theme.jupyter_backend = backend
        return theme

    def test_the_one_jupyter_names(self, shown):
        """A scene that is already drawn follows it too."""
        with self._scene() as scene:
            scene.jupyter("static")
            scene.show()
        assert shown == ["static"]

    def test_the_one_set_for_the_whole_process(self, shown):
        """PyVista's own switch works on a scene."""
        with self._scene() as scene:
            pv.set_jupyter_backend("static")
            scene.show()
        assert shown == ["static"]

    @pytest.mark.parametrize("own_switch", [True, False])
    def test_the_environment_does_not_hold_it_back(
        self, shown, monkeypatch, own_switch
    ):
        """`PYVISTA_JUPYTER_BACKEND` is where a process starts, not the last word."""
        monkeypatch.setenv("PYVISTA_JUPYTER_BACKEND", "html")
        with self._scene() as scene:
            choose = scene.jupyter if own_switch else pv.set_jupyter_backend
            choose("static")
            scene.show()
        assert shown == ["static"]

    def test_the_one_given_to_show_comes_first(self, shown):
        """The nearest setting wins."""
        with self._scene() as scene:
            scene.jupyter("static")
            scene.show(jupyter_backend="html")
        assert shown == ["html"]

    def test_a_scenes_own_theme_comes_before_the_process(self, shown):
        """A theme that names a backend was given to this scene alone."""
        with self._scene(theme=self._theme("html")) as scene:
            pv.set_jupyter_backend("static")
            scene.show()
        assert shown == ["html"]

    @pytest.mark.parametrize("drawn", [True, False])
    def test_jupyter_replaces_the_one_of_the_scenes_theme(self, shown, drawn):
        """It is called on the scene, and leaves the caller's theme as it was."""
        theme = self._theme("html")
        with Scene3D(off_screen=True, notebook=True, theme=theme) as scene:
            if drawn:
                scene.add_mesh(pv.Sphere())
            scene.jupyter("static")
            scene.show()
        assert (shown, theme.jupyter_backend) == (["static"], "html")

    def test_nothing_chosen_leaves_it_to_pyvista(self, shown):
        """Without a choice PyVista takes the best one there is."""
        with self._scene() as scene:
            scene.show()
        assert shown == [None]

    def test_outside_a_notebook_it_is_not_mentioned(self, shown, recwarn):
        """PyVista warns about a notebook backend given in a script, so none is."""
        with Scene3D(off_screen=True, notebook=False) as scene:
            scene.add_mesh(pv.Sphere())
            scene.jupyter("static")
            scene.show()
        warned = [str(w.message) for w in recwarn if "jupyter" in str(w.message)]
        assert (shown, warned) == ([], [])


def test_orbit_accepts_a_numpy_viewup(monkeypatch, tmp_path):
    """A numpy array is a valid viewup, which is why the annotation is not `Sequence[float]`.

    `np.ndarray` is not a `typing.Sequence`, so annotating it that way puts every caller who spells a vector
    the natural way into the repo's mypy arg-type baseline. It works at runtime, and the length check has to
    cope with it too.
    """
    scene = _terrain_scene()
    seen = _record_pyvista_calls(monkeypatch, scene)
    scene.orbit(
        str(tmp_path / "spin.gif"), n_frames=6, viewup=np.array([0.0, 0.0, 1.0])
    )
    passed = seen["generate_orbital_path"]["viewup"]
    assert np.array_equal(passed, np.array([0.0, 0.0, 1.0])), (
        f"a numpy viewup must reach the generator unchanged, got {passed!r}"
    )
    scene.close()


@pytest.mark.parametrize(
    "bad",
    [np.zeros((3, 1)), np.float64(1.0)],
    ids=["column-vector", "zero-dimensional"],
)
def test_orbit_rejects_a_wrongly_shaped_numpy_viewup(tmp_path, bad):
    """A numpy viewup of the wrong shape is caught here, not deep inside pyvista.

    Widening the annotation to accept arrays admits shapes a length check cannot judge: `(3, 1)` has `len` 3
    and then dies in pyvista with a broadcast error naming neither viewup nor orbit, and a 0-d array has no
    `len` at all.
    """
    scene = _terrain_scene()
    destination = str(tmp_path / "bad.gif")
    with pytest.raises(ValueError, match="3-component viewup"):
        scene.orbit(destination, n_frames=4, viewup=bad)
    scene.close()


@pytest.mark.parametrize("falsy", [False, 0], ids=["false", "zero"])
def test_orbit_allows_a_falsy_threaded(tmp_path, falsy):
    """Only a truthy `threaded` is refused, which is the same test pyvista itself applies.

    Args:
        tmp_path: Destination for the GIF.
        falsy: A `threaded` value that means "render synchronously".

    Test scenario:
        The guard reads `orbit_kwargs.get("threaded")` for its truthiness rather than comparing identity,
        because `orbit_on_path` does `if threaded:` too. Passing the argument explicitly off must therefore
        behave exactly like not passing it, not trip the guard.
    """
    scene = _terrain_scene()
    out = scene.orbit(str(tmp_path / "sync.gif"), n_frames=4, threaded=falsy)
    assert (tmp_path / "sync.gif").stat().st_size > 0, (
        f"threaded={falsy!r} means synchronous, so the file must still be written"
    )
    assert out.endswith("sync.gif")
    scene.close()


class _RecordingWriterPlotter:
    """Plotter stand-in that records which writer was opened and with what frame rate."""

    mwriter = object()  # satisfies the post-open guard in _open_writer

    def __init__(self):
        self.opened = None

    def open_movie(self, path, framerate):
        """Record a movie writer opening, as `pyvista.Plotter.open_movie` would."""
        self.opened = ("movie", path, framerate)

    def open_gif(self, path, fps):
        """Record a GIF writer opening, as `pyvista.Plotter.open_gif` would."""
        self.opened = ("gif", path, fps)


@pytest.mark.parametrize(
    "name, expected",
    [
        ("clip.mp4", "movie"),
        ("clip.mov", "movie"),
        ("clip.avi", "movie"),
        ("clip.m4v", "movie"),
        ("clip.MP4", "movie"),
        ("clip.Mov", "movie"),
        ("clip.gif", "gif"),
        ("clip.GIF", "gif"),
        ("clip", "gif"),
        ("clip.mp4.gif", "gif"),
    ],
    ids=[
        "mp4",
        "mov",
        "avi",
        "m4v",
        "upper-mp4",
        "mixed-mov",
        "gif",
        "upper-gif",
        "no-suffix",
        "movie-suffix-in-stem",
    ],
)
def test_writer_dispatch_covers_every_movie_suffix(name, expected):
    """Every suffix in `_MOVIE_SUFFIXES` routes to open_movie, in any case; everything else opens a GIF.

    Args:
        name: File name whose suffix decides the writer.
        expected: The writer `_open_writer` should open.

    Test scenario:
        The pre-existing dispatch test covered `.mp4` and `.gif` only, so dropping `.m4v` from the tuple, or
        the `.lower()` that makes `clip.MP4` a movie, would both have gone unnoticed. `clip.mp4.gif` pins that
        the decision is made on the real suffix rather than a substring.
    """
    plotter = _RecordingWriterPlotter()
    _open_writer(plotter, name, 10)
    assert plotter.opened[0] == expected, (
        f"{name!r} should open a {expected} writer, got {plotter.opened[0]!r}"
    )


@pytest.mark.parametrize(
    "name, keyword",
    [("clip.mp4", "framerate"), ("clip.gif", "fps")],
    ids=["movie-framerate", "gif-fps"],
)
def test_writer_dispatch_forwards_the_frame_rate(name, keyword):
    """The frame rate reaches the writer, under whichever keyword that writer names it.

    Args:
        name: File name selecting the movie or GIF writer.
        keyword: The keyword pyvista names it with, used only in the failure message.

    Test scenario:
        `open_movie` takes `framerate` and `open_gif` takes `fps`. Only the dispatch was asserted before, so
        passing the wrong value — or the default — to either would not have failed a test.
    """
    plotter = _RecordingWriterPlotter()
    _open_writer(plotter, name, 24)
    assert plotter.opened[2] == 24, (
        f"{name!r} must forward 24 as {keyword}, got {plotter.opened[2]!r}"
    )


def test_orbit_forwards_the_validated_vector_not_the_original(monkeypatch, tmp_path):
    """pyvista receives the float array the guard checked, never the caller's original object.

    Args:
        monkeypatch: Installs the recording stubs.
        tmp_path: Destination for the notional GIF.

    Test scenario:
        pyvista does `np.array(viewup) * shift` on whatever it is handed. Validating a converted copy and
        passing the original lets a list of numeric strings die inside pyvista with a ufunc error naming
        neither viewup nor orbit, so the check has to be on what actually reaches the call.
    """
    scene = _terrain_scene()
    seen = _record_pyvista_calls(monkeypatch, scene)
    scene.orbit(str(tmp_path / "spin.gif"), n_frames=4, viewup=["0", "0", "1"])
    passed = seen["generate_orbital_path"]["viewup"]
    assert passed.dtype == np.dtype(float), (
        f"the forwarded viewup must be the validated float array, got {passed!r}"
    )
    assert np.array_equal(passed, np.array([0.0, 0.0, 1.0])), (
        f"the forwarded viewup must equal the converted vector, got {passed!r}"
    )
    assert np.array_equal(seen["orbit_on_path"]["viewup"], passed), (
        "the camera must get the same validated vector as the path"
    )
    scene.close()


@pytest.mark.parametrize(
    "masked",
    [
        np.ma.array([0.0, 0.0, 1.0], mask=[True, False, False]),
        np.ma.array([5.0, 0.0, 1.0], mask=[True, False, False]),
        np.ma.array([0.0, 0.0, 1.0], mask=[True, True, True]),
    ],
    ids=["masked-zero", "masked-value", "fully-masked"],
)
def test_orbit_refuses_a_masked_viewup(tmp_path, masked):
    """A masked up vector is refused rather than read from under its mask.

    Args:
        tmp_path: Destination for the file that must not be written.
        masked: An up vector with at least one component masked out.

    Test scenario:
        `np.asarray` discards a mask and returns the underlying data, so accepting one would make the orbit
        depend on a value the caller declared missing — `5.0` under a mask tilts the plane, `nan` under one
        raises, and a fully masked vector names no up direction at all yet would clear the zero-vector check.
    """
    scene = _terrain_scene()
    destination = str(tmp_path / "masked.gif")
    with pytest.raises(ValueError, match="masked viewup"):
        scene.orbit(destination, n_frames=4, viewup=masked)
    scene.close()


def test_up_vector_and_finite_number_reject_without_a_scene():
    """The two validation helpers are pure, and are exercised here without building a VTK scene.

    Test scenario:
        Every other test of these guards goes through `orbit()`, which costs a render window for a check that
        touches none. These pin the helpers directly, including that a valid vector round-trips to a float
        array.
    """
    assert _finite_number("0.9", "factor") == pytest.approx(0.9), (
        "a numeric string is accepted, as the docstring says"
    )
    assert np.array_equal(_up_vector([0, 0, 1]), np.array([0.0, 0.0, 1.0])), (
        "a valid vector converts to a float array"
    )
    assert _up_vector(None) is None, "None passes through untouched"
    with pytest.raises(ValueError, match="numeric factor"):
        _finite_number(1 + 2j, "factor")
    infinity = float("inf")
    with pytest.raises(ValueError, match="finite factor"):
        _finite_number(infinity, "factor")
    with pytest.raises(ValueError, match="3-component viewup"):
        _up_vector([1.0, 2.0])


def test_freeze_colour_range_pins_every_layer_mapper():
    """#210: _freeze_colour_range fixes the scalar-to-colour range on the drawn layer's mapper."""
    scene = _terrain_scene()
    _freeze_colour_range(scene, (0.0, 123.0))
    assert tuple(scene.layers[0][1].mapper.scalar_range) == (0.0, 123.0)
    scene.close()


def _redraw_dem(scene, array):
    """Re-add the 'dem' terrain from a per-frame array (the flicker-prone update pattern)."""
    scene.remove_layer("dem")
    scene.terrain(get_source(array), name="dem")


def test_record_clim_freezes_the_scale_on_every_frame(tmp_path):
    """#210: clim= holds one colour range on EVERY frame, not merely the last.

    Two frames whose own data differ (elevation ~0..2, then ~0..100). The range is captured at each
    ``write_frame``; with clim=(0, 50) every captured range is (0, 50) — including the *first* frame, whose
    native ~0..2 range a last-frame-only freeze would leave unpinned. That per-frame hold is the anti-flicker
    guarantee, which a final-state-only assertion cannot distinguish from no freeze.
    """
    low_range = np.add.outer(np.linspace(0.0, 1.0, 8), np.linspace(0.0, 1.0, 8))
    high_range = np.add.outer(np.linspace(0.0, 50.0, 8), np.linspace(0.0, 50.0, 8))

    scene = Scene3D(off_screen=True)
    scene.terrain(get_source(low_range), name="dem")
    per_frame: list[tuple] = []
    original_write = scene.plotter.write_frame

    def _capture_range():
        per_frame.append(tuple(scene.actor_of("dem").mapper.scalar_range))
        return original_write()

    scene.plotter.write_frame = _capture_range
    scene.record(
        [low_range, high_range],
        str(tmp_path / "frozen.gif"),
        _redraw_dem,
        clim=(0.0, 50.0),
    )
    scene.close()
    assert per_frame == [(0.0, 50.0), (0.0, 50.0)], (
        f"every frame must be frozen to (0, 50): {per_frame}"
    )


def test_record_without_clim_lets_the_range_follow_the_last_frame(tmp_path):
    """The contrast: with no clim the final range reflects the last frame's own data (~0..100), not a fixed one."""
    low_range = np.add.outer(np.linspace(0.0, 1.0, 8), np.linspace(0.0, 1.0, 8))
    high_range = np.add.outer(np.linspace(0.0, 50.0, 8), np.linspace(0.0, 50.0, 8))

    scene = Scene3D(off_screen=True)
    scene.terrain(get_source(low_range), name="dem")
    scene.record([low_range, high_range], str(tmp_path / "loose.gif"), _redraw_dem)
    _low, high = scene.actor_of("dem").mapper.scalar_range
    scene.close()
    assert high > 50.0  # the last frame's ~0..100 range, not frozen


@pytest.mark.parametrize(
    "bad",
    [
        (5.0, 5.0),
        (10.0, 1.0),
        (float("nan"), 1.0),
        (1.0,),
        (1.0, 2.0, 3.0),
        "xy",
        "12",
        b"12",
    ],
)
def test_checked_clim_rejects_a_bad_range(bad):
    """clim must be two finite numbers with low < high; anything else — including a 2-char string — is a
    ValueError naming clim (a string must not be read as a two-element range)."""
    with pytest.raises(ValueError, match="clim"):
        _checked_clim(bad)


def test_checked_clim_passes_none_and_a_good_pair_through():
    """None stays None (per-frame behaviour); a valid pair comes back as floats."""
    assert _checked_clim(None) is None
    assert _checked_clim((0, 10)) == (0.0, 10.0)


@pytest.mark.parametrize(
    ("given", "pair"),
    [
        ([0, 1000], (0.0, 1000.0)),
        (np.array([0.0, 1000.0]), (0.0, 1000.0)),
        (range(0, 2), (0.0, 1.0)),
        (iter((0, 1000)), (0.0, 1000.0)),
        (("1", "900"), (1.0, 900.0)),
        ((True, 900), (1.0, 900.0)),
    ],
)
def test_checked_clim_reads_two_numbers_from_anything_that_yields_them(given, pair):
    """The range need not be a tuple: two values that read as numbers, low first, are taken in order.

    Args:
        given: What the caller passed as `clim`.
        pair: The range it is read as.

    Test scenario:
        A list, an array, a range and a one-shot iterator are all read, and so are numbers written as
        strings and a boolean, which `float()` reads. This is the set of inputs the check accepts today.
    """
    assert _checked_clim(given) == pair, f"{given!r} was not read as {pair}"


@pytest.mark.parametrize(
    ("bad", "said"),
    [
        ((500, 1), "low < high and both finite"),
        ((1, 1), "low < high and both finite"),
        ((float("inf"), 1.0), "low < high and both finite"),
        ((1.0, float("inf")), "low < high and both finite"),
        ((None, 500), "two numbers"),
        ((5, None), "two numbers"),
        (("a", "b"), "two numbers"),
        (10.0, "two numbers"),
    ],
)
def test_checked_clim_says_which_of_its_two_rules_a_range_breaks(bad, said):
    """A range whose ends are the wrong way round is refused as one, not redrawn or widened.

    Args:
        bad: What the caller passed as `clim`.
        said: The words of the refusal that tell the two rules apart.

    Test scenario:
        Two numbers that are reversed, equal or not finite break the range rule; an open end, a single
        number and text break the two-numbers rule. Both name `record()` and `clim`.
    """
    with pytest.raises(ValueError, match=rf"record\(\) needs clim=.*{said}"):
        _checked_clim(bad)


def test_record_refuses_a_reversed_range_before_it_writes_anything(tmp_path):
    """`record(clim=(high, low))` stops at the call: no frame is drawn and no file is opened."""
    scene = _terrain_scene()
    out = tmp_path / "reversed.gif"
    path = str(out)
    try:
        with pytest.raises(ValueError, match="low < high"):
            scene.record([0, 1], path, lambda _scene, _frame: None, clim=(500, 1))
    finally:
        scene.close()
    assert not out.exists(), "a clip was started for a range that was refused"


def test_freeze_colour_range_leaves_a_volume_to_its_own_clim():
    """#210: a ray-cast volume's range is `volume(clim=)`'s job, so the freeze must skip it, not force-pin it.

    A real pyvista `Volume` mapper silently *accepts* a new `scalar_range`, so a loop that only guards on an
    exception would override the volume's own range. The freeze detects the `Volume` actor and skips it; this
    test asserts the volume's range is byte-for-byte unchanged by a freeze to a different range.
    """
    ax = np.linspace(-2.0, 2.0, 12)
    xx, yy, zz = np.meshgrid(ax, ax, ax, indexing="ij")
    cube = np.exp(-(xx**2 + yy**2 + zz**2))

    scene = Scene3D(off_screen=True)
    scene.volume(cube, name="vol")
    before = tuple(scene.renderer.drawn["vol"][1].mapper.scalar_range)
    _freeze_colour_range(scene, (0.0, 5.0))
    after = tuple(scene.renderer.drawn["vol"][1].mapper.scalar_range)
    assert after == before, (
        f"the volume range must be untouched by the freeze: {before} -> {after}"
    )
    scene.close()


def test_freeze_colour_range_skips_an_actor_without_a_mapper():
    """A layer whose actor exposes no mapper (`mapper is None`) is skipped without raising."""

    class _Actor:
        mapper = None

    scene = Scene3D(off_screen=True)
    scene.renderer._drawn["no-mapper"] = (object(), _Actor())
    _freeze_colour_range(scene, (0.0, 5.0))  # must not raise
    scene.close()


def test_freeze_colour_range_tolerates_a_mapper_that_refuses_a_range():
    """A non-volume actor whose mapper rejects `scalar_range` is tolerated (the defensive `except`)."""

    class _RefusesRange:
        @property
        def scalar_range(self):
            return (0.0, 1.0)

        @scalar_range.setter
        def scalar_range(self, value):
            raise TypeError("this mapper exposes no settable scalar range")

    class _Actor:
        def __init__(self, mapper):
            self.mapper = mapper

    scene = Scene3D(off_screen=True)
    scene.renderer._drawn["refuses"] = (object(), _Actor(_RefusesRange()))
    _freeze_colour_range(scene, (0.0, 5.0))  # must not raise
    scene.close()
