"""Where a recorded `text` layer stands: the three forms a figure can hold it in."""

import pytest

from digitalearth.base.spec import LayerSpec
from digitalearth.base.textlayers import text_place

LAYER = LayerSpec("town", "text")


class TestTextPlace:
    """`text_place` reads a place from `lon`/`lat`, from `x`/`y` alone, or from `x`/`y` with a CRS."""

    @pytest.mark.parametrize(
        ("props", "expected"),
        [
            ({"lon": 5.0, "lat": 52.0, "crs": 4326}, (5.0, 52.0, 4326)),
            (
                {"lon": 556597.0, "lat": 6800125.0, "crs": 3857},
                (556597.0, 6800125.0, 3857),
            ),
            ({"lon": 5.0, "lat": 52.0}, (5.0, 52.0, 4326)),
            ({"lon": 5.0, "lat": 52.0, "crs": None}, (5.0, 52.0, 4326)),
        ],
    )
    def test_a_lon_lat_pair_is_read_in_its_own_crs(self, props, expected):
        """`lon`/`lat` are in the recorded `crs`, and in longitude and latitude when none is recorded.

        Args:
            props: The recorded properties.
            expected: The place and the CRS it is measured in.

        Test scenario:
            The form the static, interactive and web backends record. The CRS the map is drawn in
            plays no part in it.
        """
        assert text_place(LAYER, props, drawn_in=28992) == expected

    @pytest.mark.parametrize(
        "props",
        [
            {"x": 556597.0, "y": 6800125.0},
            {"x": 556597.0, "y": 6800125.0, "crs": None},
        ],
    )
    def test_an_x_y_pair_with_no_crs_is_in_the_crs_the_map_is_drawn_in(self, props):
        """`x`/`y` alone, or with a `crs` of `None`, are coordinates of the map they were drawn on.

        Args:
            props: The recorded properties.

        Test scenario:
            A figure saved by an earlier version holds an interactive map's text this way: display
            coordinates, and no CRS beside them. It has to keep landing where it was drawn.
        """
        assert text_place(LAYER, props, drawn_in=3857) == (556597.0, 6800125.0, 3857)

    @pytest.mark.parametrize(
        ("recorded", "drawn_in"),
        [(4326, 3857), (4326, 28992), (3857, 4326), ("EPSG:4326", 3857)],
    )
    def test_an_x_y_pair_with_a_crs_is_read_in_that_crs(self, recorded, drawn_in):
        """`x`/`y` beside a recorded `crs` are in that CRS, whatever the map is drawn in.

        Args:
            recorded: The CRS the layer records beside its `x` and `y`.
            drawn_in: The CRS of the map drawing it.

        Test scenario:
            The form the 3-D backend records: `x`, `y`, `z` and the `crs` they are in. Read as
            coordinates of the drawing map, a label at longitude 5, latitude 52 stood 5 m east and
            52 m north of the origin of a Web-Mercator map.
        """
        props = {"s": "Delft", "x": 5.0, "y": 52.0, "z": 0.0, "crs": recorded}
        assert text_place(LAYER, props, drawn_in=drawn_in) == (5.0, 52.0, recorded)

    def test_lon_lat_win_over_x_y_when_a_layer_holds_both(self):
        """A layer holding both pairs is placed by `lon`/`lat`, as before.

        Test scenario:
            The web backend fills `lon`/`lat` into a description that came with `x`/`y`, so both can
            be present; the `x`/`y` reading must stay the fallback it was.
        """
        props = {"lon": 5.0, "lat": 52.0, "x": 1.0, "y": 2.0, "crs": 4326}
        assert text_place(LAYER, props, drawn_in=3857) == (5.0, 52.0, 4326)

    @pytest.mark.parametrize(
        ("props", "missing"),
        [({}, "'lon', 'lat'"), ({"x": 5.0}, "'y'"), ({"lon": 5.0}, "'lat'")],
    )
    def test_a_layer_that_does_not_say_where_it_stands_is_refused(self, props, missing):
        """A place with a half missing is refused by the layer's name and what it lacks.

        Args:
            props: The recorded properties.
            missing: The names the refusal lists.

        Test scenario:
            The refusal is the same for all three forms, and names the keys of the form the layer
            started to give.
        """
        with pytest.raises(ValueError, match="layer 'town'") as refusal:
            text_place(LAYER, props, drawn_in=3857)
        assert str(refusal.value).endswith(f"does not say {missing}"), refusal.value
