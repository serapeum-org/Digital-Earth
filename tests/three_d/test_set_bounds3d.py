"""The Core-spelled ``set_bounds`` on the 3-D tier (GRP-1: CORE1).

The tier already frames the camera through ``Scene3D.domain()``; this adopts the Core name ``set_bounds(bounds,
padding)`` so one framing call means the same thing across every tier. A bare ``(west, south, east, north)`` is
taken in the display CRS, a ``Bounds`` is reprojected, and ``None`` fits the camera to the data. These cover the
return value, the fit path, that a named box centres the camera on it, the arity refusal, and that the name is no
longer pending for this tier — all headless.
"""

import numpy as np
import pytest

pv = pytest.importorskip("pyvista")

from digitalearth.base.contract import pending_for  # noqa: E402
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
        A scene carrying a terrain so there is an extent to frame.
    """
    built = Scene3D(off_screen=True)
    built.terrain(_relief())
    yield built
    built.close()


class TestSetBounds:
    """``Scene3D.set_bounds`` frames the camera the Core way."""

    def test_it_returns_self(self, scene):
        """The builder returns the scene.

        Args:
            scene: The scene under test.
        """
        assert scene.set_bounds([0.0, 0.0, 5.0, 5.0]) is scene, (
            "set_bounds must return self"
        )

    def test_none_fits_the_data(self, scene):
        """``set_bounds(None)`` fits the view to the data without error.

        Args:
            scene: The scene under test.
        """
        assert scene.set_bounds(None) is scene, (
            "set_bounds(None) must fit and return self"
        )

    def test_a_box_frames_like_domain(self, scene):
        """``set_bounds([box])`` is the Core-spelled ``domain([box])`` — same camera, same code path.

        Args:
            scene: The scene under test.

        Test scenario:
            CORE1 adopts the Core name beside ``domain``; the contract is that the two frame identically for the
            same box, so the resulting viewpoints must match. (Read via ``camera_position``, not the ``camera``
            property, which resets the camera on read.)
        """
        box = [10.0, 20.0, 30.0, 40.0]
        scene.set_bounds(box)
        via_set_bounds = scene.plotter.camera_position[1]
        other = Scene3D(off_screen=True)
        other.terrain(_relief())
        try:
            other.domain(box)
            via_domain = other.plotter.camera_position[1]
            assert tuple(via_set_bounds) == tuple(via_domain), (
                via_set_bounds,
                via_domain,
            )
        finally:
            other.close()

    def test_a_three_value_sequence_is_refused(self, scene):
        """A sequence that is not four numbers cannot be a box.

        Args:
            scene: The scene under test.
        """
        with pytest.raises(ValueError, match="west, south, east, north"):
            scene.set_bounds([0.0, 0.0, 5.0])

    def test_padding_frames_a_box(self, scene):
        """A box with ``padding`` frames and returns self (the padding path adds a margin each side).

        Args:
            scene: The scene under test.
        """
        assert scene.set_bounds([10.0, 20.0, 30.0, 40.0], padding=0.5) is scene, (
            "a padded box must frame and return self"
        )

    def test_a_bounds_input_is_accepted(self, scene):
        """A `Bounds` (not just a bare sequence) frames the scene — the `isinstance` branch.

        Args:
            scene: The scene under test.
        """
        from digitalearth.base.spec.bounds import Bounds

        assert (
            scene.set_bounds(Bounds.from_bbox([10.0, 20.0, 30.0, 40.0], 4326)) is scene
        ), "a Bounds input must frame and return self"

    def test_a_bounds_in_another_crs_is_reprojected(self):
        """A `Bounds` in a CRS other than the scene's display CRS is reprojected, not refused.

        Test scenario:
            A scene drawn in EPSG:3857 framed with a `Bounds` in EPSG:4326 exercises the reprojection arm of
            `_domain_bounds`; it must frame and return self rather than raise.
        """
        from digitalearth.base.spec.bounds import Bounds

        built = Scene3D(off_screen=True, crs=3857)
        built.terrain(_relief())
        try:
            framed = built.set_bounds(Bounds.from_bbox([-10.0, 40.0, 10.0, 55.0], 4326))
            assert framed is built, "a reprojected Bounds must frame and return self"
        finally:
            built.close()


@pytest.fixture
def framed(scene, monkeypatch):
    """Return the boxes `set_bounds` hands the camera, as `(xmin, ymin, xmax, ymax)`, newest last.

    Args:
        scene: The scene under test.
        monkeypatch: Wraps the plotter's `reset_camera` so each box it is given is noted.

    Returns:
        The list the boxes are appended to. A fit to the data hands the camera no box and adds nothing.
    """
    boxes: list[tuple[float, float, float, float]] = []
    reset_camera = scene.plotter.reset_camera

    def noting(*args, **kwargs):
        if kwargs.get("bounds") is not None:
            xmin, xmax, ymin, ymax = (float(edge) for edge in kwargs["bounds"][:4])
            boxes.append((xmin, ymin, xmax, ymax))
        return reset_camera(*args, **kwargs)

    monkeypatch.setattr(scene.plotter, "reset_camera", noting)
    return boxes


class TestThePadding:
    """`padding` grows or shrinks the box by a share of its span, and is refused when it names no box."""

    @pytest.mark.parametrize(
        ("padding", "box"),
        [
            (0.0, (0.0, 0.0, 10.0, 20.0)),
            (0.1, (-1.0, -2.0, 11.0, 22.0)),
            (-0.25, (2.5, 5.0, 7.5, 15.0)),
            (-0.5, (5.0, 10.0, 5.0, 10.0)),
        ],
    )
    def test_a_fraction_moves_every_side_by_that_share_of_the_span(
        self, scene, framed, padding, box
    ):
        """The camera is handed the box with each side moved out, or in, by `padding` times the span.

        Args:
            scene: The scene under test.
            framed: The boxes handed to the camera.
            padding: The fraction asked for.
            box: The box the camera should be handed.

        Test scenario:
            `-0.5` is the last fraction that leaves a box: the two sides meet at the centre.
        """
        scene.set_bounds([0.0, 0.0, 10.0, 20.0], padding=padding)
        assert framed[-1] == pytest.approx(box), f"padding={padding} framed {framed}"

    def test_a_padding_with_no_box_fits_the_data(self, scene, framed):
        """With no box there is no span to take a share of, so the view is the fit to the data.

        Args:
            scene: The scene under test.
            framed: The boxes handed to the camera.

        Test scenario:
            The padding belongs to a box. `set_bounds(padding=0.5)` hands the camera no box and leaves it
            where `set_bounds()` leaves the camera of a scene drawn the same way.
        """
        scene.set_bounds(padding=0.5)
        padded = scene.plotter.camera_position
        other = Scene3D(off_screen=True)
        other.terrain(_relief())
        try:
            other.set_bounds()
            fitted = other.plotter.camera_position
        finally:
            other.close()
        assert (framed, [tuple(part) for part in padded]) == (
            [],
            [tuple(part) for part in fitted],
        ), f"padding without a box framed {framed}"

    @pytest.mark.parametrize(
        ("padding", "said"),
        [
            ("wide", "set_bounds(padding='wide'): must be real number, not str"),
            (None, "set_bounds(padding=None): must be real number, not NoneType"),
            ([0.1], "set_bounds(padding=[0.1]): must be real number, not list"),
        ],
        ids=["text", "none", "list"],
    )
    def test_a_padding_that_is_no_number_is_refused_in_the_same_words(
        self, scene, framed, padding, said
    ):
        """A padding of another type is refused as a `ValueError` that names the call.

        Args:
            scene: The scene under test.
            framed: The boxes handed to the camera.
            padding: The value passed.
            said: The whole message, which quotes the value as the caller wrote it and says its type.

        Test scenario:
            It raised Python's own `TypeError: must be real number, not str`, which names neither the call nor
            the keyword. That error is kept as the cause, the camera is handed nothing, and the scene frames
            the next box it is given.
        """
        with pytest.raises(ValueError) as refused:
            scene.set_bounds([0.0, 0.0, 5.0, 5.0], padding=padding)
        cause = refused.value.__cause__
        assert (str(refused.value), type(cause)) == (said, TypeError), (
            f"padding={padding!r} was refused as {refused.value!r}, from {cause!r}"
        )
        reached = list(framed)
        scene.set_bounds([0.0, 0.0, 5.0, 5.0])
        assert (reached, framed) == ([], [(0.0, 0.0, 5.0, 5.0)]), (
            f"padding={padding!r} handed the camera {reached}"
        )

    @pytest.mark.parametrize(
        "padding", [float("nan"), float("inf"), float("-inf"), -0.6, -2.0]
    )
    def test_a_padding_that_names_no_box_is_refused(self, scene, framed, padding):
        """A padding that is not finite, or takes away more than the box has, never reaches the camera.

        Args:
            scene: The scene under test.
            framed: The boxes handed to the camera.
            padding: The fraction asked for.

        Test scenario:
            `nan` gave the camera a box of four NaNs and `-0.6` one turned inside out, `xmin` above
            `xmax`. The refusal names `padding`, hands the camera nothing, and leaves the scene able to
            frame the next box it is given.
        """
        with pytest.raises(ValueError, match="padding"):
            scene.set_bounds([0.0, 0.0, 10.0, 20.0], padding=padding)
        reached = list(framed)
        scene.set_bounds([0.0, 0.0, 10.0, 20.0])
        assert (reached, framed) == ([], [(0.0, 0.0, 10.0, 20.0)]), (
            f"padding={padding} handed the camera {reached}"
        )

    def test_the_refusal_names_the_call_and_quotes_the_shared_rule(self, scene, framed):
        """A `Bounds` box is refused as a bare one is: under this method's name, with the rule as its cause.

        Args:
            scene: The scene under test.
            framed: The boxes handed to the camera.

        Test scenario:
            The padding is judged before the box is read, so a `Bounds` is refused on the same path as a
            sequence. The message opens with the call the caller wrote and then says what the shared rule
            says, and the shared rule's own error is kept as the cause.
        """
        from digitalearth.base.spec.bounds import Bounds

        box = Bounds.from_bbox([0.0, 0.0, 10.0, 20.0], 4326)
        with pytest.raises(ValueError) as refused:
            scene.set_bounds(box, padding=-0.6)
        said, cause = str(refused.value), refused.value.__cause__
        assert said.startswith("set_bounds(padding=-0.6): padded(-0.6) would invert"), (
            f"the refusal does not open with the call: {said}"
        )
        assert (type(cause), str(cause) in said, framed) == (ValueError, True, []), (
            f"the cause is {cause!r} and the camera was handed {framed}"
        )


def test_set_bounds_is_no_longer_pending_for_the_3d_tier():
    """The Core name is adopted, so it is gone from ``contract.PENDING['3d']``."""
    assert "set_bounds" not in pending_for("3d"), pending_for("3d")
