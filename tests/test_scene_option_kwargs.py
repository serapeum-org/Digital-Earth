"""Per-call scene-construction kwargs forwarded through quickmap: inline (web) and off_screen (3d) (#583).

These refusals are engine-free — the mismatch is caught before any backend is built — so they run in the dev
env without maplibre/pyvista. The positive forwarding paths live with their tiers (tests/web, tests/three_d).
"""

import pytest

import digitalearth


@pytest.fixture(autouse=True)
def _restore_options():
    """Reset the option store after each test so one test's writes do not leak into another."""
    from digitalearth.base.options import _reset_options

    yield
    _reset_options()


class TestRejectMismatchedBackend:
    """A scene kwarg is refused by a backend that cannot honour it, named — mirroring _reject_unsupported."""

    def test_inline_on_a_non_web_backend_is_refused(self, dataset):
        """inline= is web-only; on another backend it is refused by name, not silently ignored (#583)."""
        with pytest.raises(ValueError, match="inline="):
            digitalearth.quickmap(dataset, backend="static", inline="static")

    def test_off_screen_on_a_non_3d_backend_is_refused(self, dataset):
        """off_screen= is 3-D-only; on another backend it is refused by name (#583)."""
        with pytest.raises(ValueError, match="off_screen="):
            digitalearth.quickmap(dataset, backend="static", off_screen=True)

    def test_none_scene_kwargs_ask_for_nothing(self, dataset):
        """inline=None / off_screen=None request nothing, so they never trip the refusal on any backend."""
        scene = digitalearth.quickmap(
            dataset, backend="static", inline=None, off_screen=None
        )
        assert scene is not None

    def test_off_screen_non_bool_is_refused(self, dataset):
        """off_screen= must be a bool (or None); a non-bool is refused at the seam, like inline= (review L2)."""
        with pytest.raises(ValueError, match="off_screen"):
            digitalearth.quickmap(dataset, backend="3d", off_screen="garbage")


class TestRejectDuplicateSpecification:
    """A scene kwarg given both first-class and in scene_kw is refused, not silently resolved (review L1)."""

    def test_off_screen_given_twice_is_refused(self, dataset):
        """off_screen= and scene_kw={'off_screen': …} together are a conflict, raised by name (#583)."""
        with pytest.raises(ValueError, match="off_screen"):
            digitalearth.quickmap(
                dataset, backend="3d", off_screen=True, scene_kw={"off_screen": False}
            )

    def test_inline_given_twice_is_refused(self, dataset):
        """inline= and scene_kw={'inline': …} together are a conflict, raised by name (#583)."""
        with pytest.raises(ValueError, match="inline"):
            digitalearth.quickmap(
                dataset, backend="web", inline="static", scene_kw={"inline": "widget"}
            )


def test_scene_kw_without_the_promoted_keys_builds_normally(dataset):
    """A scene_kw naming neither off_screen nor inline passes the conflict check and renders (review L1 path)."""
    scene = digitalearth.quickmap(
        dataset, backend="static", scene_kw={"figsize": (3, 2)}
    )
    assert scene is not None
