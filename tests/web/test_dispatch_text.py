"""A `text` layer written by another backend, drawn by the web one where it was written."""

import re

import pytest

pytest.importorskip("maplibre")

from digitalearth.base.spec import FigureSpec  # noqa: E402
from digitalearth.web import WebMap  # noqa: E402

#: The anchor of the `town` text on the written page: the point of its GeoJSON source.
_ANCHOR = re.compile(
    r'"town-src", \{"type": "geojson", "data": \{"type": "Feature", "geometry": '
    r'\{"type": "Point", "coordinates": \[(?P<lon>[-+0-9.e]+), (?P<lat>[-+0-9.e]+)\]'
)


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


def _drawn_at(web_map):
    """Where the page puts the `town` text, in longitude and latitude.

    Args:
        web_map: A map holding the `town` text layer.

    Returns:
        The anchor's `(lon, lat)`.
    """
    found = _ANCHOR.search(web_map.to_html())
    assert found is not None, "the page should hold the text's anchor"
    return float(found["lon"]), float(found["lat"])


#: The view a 3-D scene in Web Mercator writes.
CAMERA = {
    "position": [1.0, 1.0, 1.0],
    "focal_point": [0.0, 0.0, 0.0],
    "view_up": [0.0, 0.0, 1.0],
    "view_angle": 30.0,
    "parallel": False,
    "parallel_scale": None,
    "vertical_exaggeration": 1.0,
    "crs": 3857,
}


class TestATextFromAnotherBackend:
    """The place a text was written at is where the web map draws it."""

    def test_this_backends_own_text_lands_where_it_was_placed(self):
        """A text placed in longitude and latitude is redrawn at the same point.

        Test scenario:
            The form this backend records itself, which has to come through the shared reading
            unchanged.
        """
        figure = WebMap().text(5.0, 52.0, "Delft", name="town").figure_spec
        assert _drawn_at(WebMap.from_figure(figure)) == pytest.approx((5.0, 52.0))

    @pytest.mark.parametrize(
        ("x", "y", "crs"),
        [(5.0, 52.0, 4326), (556597.454, 6800125.454, 3857)],
    )
    def test_a_3d_text_lands_at_its_longitude_and_latitude(self, x, y, crs):
        """A 3-D scene's text is drawn at the point its `x`, `y` and `crs` name.

        Args:
            x: The recorded `x`.
            y: The recorded `y`.
            crs: The CRS recorded beside them.

        Test scenario:
            The 3-D backend records `x`/`y` beside the `crs` they are in, in longitude and
            latitude or in metres. Either way the page has to anchor the label at longitude 5,
            latitude 52.
        """
        props = {
            "s": "Delft",
            "x": x,
            "y": y,
            "z": 0.0,
            "crs": crs,
            "text_size": 14.0,
            "color": None,
        }
        drawn = WebMap.from_figure(_one_text_figure(props, {"camera": CAMERA}))
        assert _drawn_at(drawn) == pytest.approx((5.0, 52.0), abs=1e-6)
