"""`quickmap(backend="interactive")` draws a line `FeatureCollection` with `InteractiveMap.lines`."""

import pytest

pytest.importorskip("geoviews")

import geoviews as gv  # noqa: E402
from shapely.geometry import LineString, Point  # noqa: E402

from digitalearth.api import quickmap  # noqa: E402


def _drawn_kinds(scene):
    """The kind of every layer on `scene`, in the order they were drawn.

    Args:
        scene: The built interactive map.

    Returns:
        The layer kinds, such as `["lines"]`.
    """
    return [scene.get_layer(layer_id).kind for layer_id in scene.layer_ids]


@pytest.fixture
def reaches(make_feature_collection):
    """Two line features carrying a numeric `flow` column.

    Args:
        make_feature_collection: Factory building a FeatureCollection from a geometry list.

    Returns:
        The line `FeatureCollection`.
    """
    return make_feature_collection(
        [LineString([(0, 0), (5, 5)]), LineString([(1, 0), (6, 2)])],
        columns={"flow": [1.0, 2.0]},
    )


class TestLineFeaturesAreDrawnAsLines:
    """A line collection reaches the line builder; a point collection keeps the marker map."""

    def test_points_are_still_drawn_as_markers(self, make_feature_collection):
        """A point collection keeps its marker layer.

        Args:
            make_feature_collection: Factory building a FeatureCollection from a geometry list.

        Test scenario:
            Routing lines to their own builder must leave the family next to them where it was.
        """
        markers = make_feature_collection([Point(0, 0), Point(1, 1)])
        drawn = quickmap(markers, backend="interactive")
        assert _drawn_kinds(drawn) == ["points"], _drawn_kinds(drawn)
        assert isinstance(drawn.layers[0], gv.Points), type(drawn.layers[0])

    def test_lines_are_drawn_as_one_line_layer(self, reaches):
        """Two line features draw one `lines` layer, a `Path` element and not `Points`.

        Args:
            reaches: The line fixture.

        Test scenario:
            The line family used to share the marker branch with points, so a river network came
            out as a scatter of its vertices.
        """
        drawn = quickmap(reaches, backend="interactive")
        assert _drawn_kinds(drawn) == ["lines"], _drawn_kinds(drawn)
        assert isinstance(drawn.layers[0], gv.Path), type(drawn.layers[0])

    def test_a_column_colours_the_lines_and_keys_them(self, reaches):
        """`column=` reaches the line builder, which colours the lines by it and shows the key.

        Args:
            reaches: The line fixture.

        Test scenario:
            The keyword is forwarded as written, so the layer's description names the column as
            its colour, the default `colorbar=True` leaves the key on, and the map renders.
        """
        drawn = quickmap(reaches, backend="interactive", column="flow")
        assert _drawn_kinds(drawn) == ["lines"], _drawn_kinds(drawn)
        colour = drawn.get_layer(drawn.layer_ids[0]).symbology.encodings["color"]
        assert colour.field == "flow", f"the lines should be coloured by flow: {colour}"
        assert colour.guide.show is True, f"the key should be shown: {colour.guide}"
        assert drawn.render() is not None, "the coloured line layer should render"

    def test_lines_in_one_colour_carry_no_colour_encoding(self, reaches):
        """Lines drawn without a column have no colour for a key to explain, and no error.

        Args:
            reaches: The line fixture.

        Test scenario:
            The default `colorbar=True` asks for a key on whatever was drawn; a plain line layer
            has none to give, which must pass quietly rather than raise.
        """
        drawn = quickmap(reaches, backend="interactive")
        encodings = drawn.get_layer(drawn.layer_ids[0]).symbology.encodings
        assert dict(encodings) == {}, (
            f"a plain line layer publishes no colour: {encodings}"
        )
