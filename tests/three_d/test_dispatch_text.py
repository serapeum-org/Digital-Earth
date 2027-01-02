"""A `text` layer of a 3-D scene, drawn by the static backend where the scene placed it."""

import pytest

pytest.importorskip("pyvista")

from digitalearth import Map  # noqa: E402
from digitalearth.three_d import Scene3D  # noqa: E402

#: Longitude 5, latitude 52 in Web-Mercator metres.
IN_WEB_MERCATOR = (556597.454, 6800125.454)


@pytest.fixture
def scene():
    """A Web-Mercator scene holding one text placed at longitude 5, latitude 52.

    Yields:
        The `Scene3D`, closed when the test ends.
    """
    built = Scene3D(off_screen=True, crs=3857)
    built.text(5.0, 52.0, "Delft", name="town")
    yield built
    built.close()


class TestATextOfA3DScene:
    """What the scene records for a text is enough for a 2-D map to place it."""

    def test_the_anchor_is_recorded_with_the_crs_it_was_given_in(self, scene):
        """The scene records the numbers the caller wrote, and the CRS they are in.

        Args:
            scene: The scene fixture.

        Test scenario:
            The record the 2-D backends read. It stays as it was: `x`, `y` and `z` as given, with
            the `crs`, not the scene's own projected coordinates.
        """
        props = scene.get_layer("town").symbology.props
        anchor = {name: props[name] for name in ("x", "y", "z", "crs")}
        assert anchor == {"x": 5.0, "y": 52.0, "z": 0.0, "crs": 4326}, anchor

    def test_the_static_backend_draws_it_where_the_scene_placed_it(self, scene):
        """The scene's figure, drawn by `Map.from_figure`, has the label at the projected point.

        Args:
            scene: The scene fixture.

        Test scenario:
            The recorded `crs` was ignored by the 2-D reading, so on a Web-Mercator map the label
            was drawn at 5 m, 52 m instead of at longitude 5, latitude 52.
        """
        with Map.from_figure(scene.figure_spec, crs=3857) as drawn:
            assert drawn.artist("town").get_position() == pytest.approx(
                IN_WEB_MERCATOR, abs=0.01
            )
