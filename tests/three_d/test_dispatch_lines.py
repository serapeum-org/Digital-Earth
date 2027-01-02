"""`quickmap(backend="3d")` draws a line `FeatureCollection` with `Scene3D.lines`."""

import pytest

pytest.importorskip("pyvista")

from shapely.geometry import LineString, Point  # noqa: E402

from digitalearth.api import quickmap  # noqa: E402


def _drawn_kinds(scene):
    """The kind of every layer on `scene`, in the order they were drawn.

    Args:
        scene: The built 3-D scene.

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
    """A line collection reaches the line builder; points keep theirs and mixed input is refused."""

    def test_points_are_still_drawn_as_a_point_cloud(self, make_feature_collection):
        """A point collection keeps its point-cloud layer.

        Args:
            make_feature_collection: Factory building a FeatureCollection from a geometry list.

        Test scenario:
            Routing lines to their own builder must leave the family next to them where it was.
        """
        markers = make_feature_collection([Point(0, 0), Point(1, 1)])
        drawn = quickmap(markers, backend="3d", off_screen=True)
        try:
            assert _drawn_kinds(drawn) == ["point_cloud"], _drawn_kinds(drawn)
        finally:
            drawn.close()

    def test_a_line_beside_a_point_is_still_refused(self, make_feature_collection):
        """A collection holding a line and a point is refused by type, listing what it holds.

        Args:
            make_feature_collection: Factory building a FeatureCollection from a geometry list.

        Test scenario:
            Only a collection of nothing but lines is a line layer; no 3-D builder draws a mixed
            one, so it is refused before a scene is opened, as it was.
        """
        mixed = make_feature_collection([LineString([(0, 0), (5, 5)]), Point(1, 1)])
        with pytest.raises(
            TypeError, match="uniformly point, polygon, or raster"
        ) as refusal:
            quickmap(mixed, backend="3d", off_screen=True)
        assert "['LineString', 'Point']" in str(refusal.value), (
            f"the refusal should list the geometry types it got: {refusal.value}"
        )

    def test_lines_are_drawn_as_one_line_layer(self, reaches):
        """Two line features draw one `lines` layer holding two polylines.

        Args:
            reaches: The line fixture.

        Test scenario:
            A line collection was refused with "needs a uniformly point, polygon, or raster input"
            although `Scene3D.lines` draws one.
        """
        drawn = quickmap(reaches, backend="3d", off_screen=True)
        try:
            assert _drawn_kinds(drawn) == ["lines"], _drawn_kinds(drawn)
            mesh = drawn.layers[0][0]
            assert mesh.n_cells == 2, f"expected two polylines, got {mesh.n_cells}"
        finally:
            drawn.close()

    def test_a_column_colours_the_lines_and_keys_them(self, reaches):
        """`column=` reaches the line builder, which colours the lines by it and shows the key.

        Args:
            reaches: The line fixture.

        Test scenario:
            The keyword is forwarded as written, so the layer's description names the column as
            its colour, and the default `colorbar=True` leaves the key on.
        """
        drawn = quickmap(reaches, backend="3d", off_screen=True, column="flow")
        try:
            assert _drawn_kinds(drawn) == ["lines"], _drawn_kinds(drawn)
            colour = drawn.get_layer(drawn.layer_ids[0]).symbology.encodings["color"]
            assert colour.field == "flow", (
                f"the lines should be coloured by flow: {colour}"
            )
            assert colour.guide.show is True, f"the key should be shown: {colour.guide}"
        finally:
            drawn.close()

    def test_lines_in_one_colour_carry_no_colour_encoding(self, reaches):
        """Lines drawn without a column have no colour for a key to explain, and no error.

        Args:
            reaches: The line fixture.

        Test scenario:
            The default `colorbar=True` asks for a key on whatever was drawn; a plain line layer
            has none to give, which must pass quietly rather than raise.
        """
        drawn = quickmap(reaches, backend="3d", off_screen=True)
        try:
            encodings = drawn.get_layer(drawn.layer_ids[0]).symbology.encodings
            assert dict(encodings) == {}, (
                f"a plain line layer publishes no colour: {encodings}"
            )
        finally:
            drawn.close()
