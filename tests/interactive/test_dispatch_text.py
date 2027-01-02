"""A `text` layer written by another backend, drawn by the interactive one where it was written."""

import pytest

pytest.importorskip("geoviews")

from digitalearth.base.spec import FigureSpec  # noqa: E402
from digitalearth.interactive import InteractiveMap  # noqa: E402

#: Longitude 5, latitude 52 in Web-Mercator metres, the CRS an interactive map is drawn in.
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


def _drawn_at(interactive_map):
    """Where the map's one text element stands, in the map's own coordinates.

    Args:
        interactive_map: A map holding a single text layer.

    Returns:
        The element's `(x, y)`.
    """
    element = interactive_map.layers[0]
    return float(element.x), float(element.y)


class TestATextFromAnotherBackend:
    """The place a text was written at is where the interactive map draws it."""

    def test_this_backends_own_text_lands_where_it_was_placed(self):
        """A text placed in longitude and latitude is redrawn at the same projected point.

        Test scenario:
            The form this backend records itself, `lon`/`lat` with their `crs`, which has to come
            through the shared reading unchanged.
        """
        figure = InteractiveMap().text(5.0, 52.0, "Delft", name="town").figure_spec
        again = InteractiveMap.from_figure(figure)
        assert _drawn_at(again) == pytest.approx(IN_WEB_MERCATOR, abs=0.01)

    def test_an_older_text_of_this_backend_stays_in_the_maps_own_coordinates(self):
        """`x`/`y` with no `crs` are drawn as coordinates of the map, untouched.

        Test scenario:
            A figure saved by an earlier version holds this backend's text in display coordinates
            and records no CRS beside them. Reading those as longitude and latitude would move
            every such label.
        """
        props = {"s": "Delft", "x": 556597.0, "y": 6800125.0, "opts": {}}
        figure = _one_text_figure(props, {"viewport": {"crs": 3857}})
        drawn = InteractiveMap.from_figure(figure)
        assert _drawn_at(drawn) == pytest.approx((556597.0, 6800125.0), abs=0.01)

    def test_a_3d_text_lands_at_its_longitude_and_latitude(self):
        """A 3-D scene's text at longitude 5, latitude 52 is drawn there on the interactive map.

        Test scenario:
            The 3-D backend records `x`/`y` beside the `crs` they are in. That `crs` was ignored,
            so the label was drawn at 5 m, 52 m, beside the origin of the projection.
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
        drawn = InteractiveMap.from_figure(_one_text_figure(props, {"camera": camera}))
        assert _drawn_at(drawn) == pytest.approx(IN_WEB_MERCATOR, abs=0.01)
