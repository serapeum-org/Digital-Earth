"""A `text` layer written by another backend, drawn by the static one where it was written."""

import pytest

from digitalearth import Map
from digitalearth.base.spec import FigureSpec

#: Longitude 5, latitude 52 in Web-Mercator metres.
IN_WEB_MERCATOR = (556597.454, 6800125.454)


def _one_text_figure(props, view):
    """Build a figure holding one `text` layer named `town`.

    Args:
        props: The properties the writing backend recorded for the layer.
        view: The panel's own view entry, as that backend writes it.

    Returns:
        The `FigureSpec`.
    """
    layer = {"id": "town", "kind": "text", "symbology": {"props": props}}
    return FigureSpec.from_dict(
        {
            "schema_version": 1,
            "panels": [{"id": "main", **view, "layers": ["town"]}],
            "layers": {"layers": [layer]},
        }
    )


@pytest.fixture
def from_a_3d_scene():
    """A figure as the 3-D backend writes a text at longitude 5, latitude 52 in a Web-Mercator scene.

    Returns:
        The `FigureSpec`: the anchor under `x`, `y`, `z` with the `crs` it was given in.
    """
    camera = {
        "position": [1.0, 1.0, 1.0],
        "focal_point": [0.0, 0.0, 0.0],
        "view_up": [0.0, 0.0, 1.0],
        "view_angle": 30.0,
        "parallel": False,
        "parallel_scale": None,
        "vertical_exaggeration": 1.0,
        "crs": 3857,
    }
    props = {
        "s": "Delft",
        "x": 5.0,
        "y": 52.0,
        "z": 0.0,
        "crs": 4326,
        "text_size": 14.0,
        "color": None,
    }
    return _one_text_figure(props, {"camera": camera})


class TestATextFromAnotherBackend:
    """The place a text was written at is where the static map draws it."""

    def test_this_backends_own_text_lands_where_it_was_placed(self):
        """A text placed in longitude and latitude is redrawn at the same projected point.

        Test scenario:
            The form this backend records itself, `lon`/`lat` with their `crs`, which has to come
            through the shared reading unchanged.
        """
        with Map(crs=3857) as first:
            first.text(5.0, 52.0, "Delft", name="town")
            figure = first.figure_spec
        with Map.from_figure(figure, crs=3857) as again:
            assert again.artist("town").get_position() == pytest.approx(
                IN_WEB_MERCATOR, abs=0.01
            )

    def test_an_older_interactive_text_stays_in_the_maps_own_coordinates(self):
        """`x`/`y` with no `crs` are drawn as coordinates of the map, untouched.

        Test scenario:
            A figure saved by an earlier version holds an interactive map's text in display
            coordinates and records no CRS beside them. Reading those as longitude and latitude
            would move every such label.
        """
        props = {"s": "Delft", "x": 556597.0, "y": 6800125.0, "opts": {}}
        figure = _one_text_figure(props, {"viewport": {"crs": 3857}})
        with Map.from_figure(figure, crs=3857) as drawn:
            assert drawn.artist("town").get_position() == pytest.approx(
                (556597.0, 6800125.0), abs=0.01
            )

    def test_a_3d_text_lands_at_its_longitude_and_latitude(self, from_a_3d_scene):
        """A 3-D scene's text at longitude 5, latitude 52 is drawn there on a Web-Mercator map.

        Args:
            from_a_3d_scene: The figure a 3-D scene writes.

        Test scenario:
            The 3-D backend records `x`/`y` beside the `crs` they are in. That `crs` was ignored,
            so the label was drawn at 5 m, 52 m, beside the origin of the projection.
        """
        with Map.from_figure(from_a_3d_scene, crs=3857) as drawn:
            assert drawn.artist("town").get_position() == pytest.approx(
                IN_WEB_MERCATOR, abs=0.01
            )

    def test_a_3d_text_is_unmoved_on_a_map_in_its_own_crs(self, from_a_3d_scene):
        """On a longitude/latitude map the same text is drawn at its recorded numbers.

        Args:
            from_a_3d_scene: The figure a 3-D scene writes.

        Test scenario:
            The recorded CRS and the map's agree, so nothing is reprojected: the case that was
            already right, and must stay so.
        """
        with Map.from_figure(from_a_3d_scene, crs=4326) as drawn:
            assert drawn.artist("town").get_position() == pytest.approx(
                (5.0, 52.0), abs=1e-9
            )
