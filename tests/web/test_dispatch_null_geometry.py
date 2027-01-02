"""`quickmap(backend="web")` leaves out the rows with nothing to draw before it classifies the input."""

import pytest

pytest.importorskip("maplibre")

from digitalearth.api import quickmap  # noqa: E402


def _drawn_kinds(scene):
    """The kind of every layer on `scene`, in the order they were drawn.

    Args:
        scene: The built web map.

    Returns:
        The layer kinds, such as `["polygons"]`.
    """
    return [scene.get_layer(layer_id).kind for layer_id in scene.layer_ids]


class TestRowsWithNothingToDraw:
    """A row whose geometry is missing or empty is left out before the input is classified."""

    def test_clean_polygons_are_drawn_as_polygons(
        self, square_polygons, make_feature_collection
    ):
        """Two polygons and no column draw one outline layer.

        Args:
            square_polygons: Two disjoint square polygons.
            make_feature_collection: Factory building a FeatureCollection from a geometry list.

        Test scenario:
            The case with nothing to leave out, which has to come through the same code unchanged.
        """
        drawn = quickmap(make_feature_collection(list(square_polygons)), backend="web")
        assert _drawn_kinds(drawn) == ["polygons"], _drawn_kinds(drawn)

    def test_a_point_beside_a_polygon_is_still_drawn_as_markers(
        self, square_polygons, make_feature_collection
    ):
        """A collection whose geometry types really disagree keeps its marker map.

        Args:
            square_polygons: Two disjoint square polygons.
            make_feature_collection: Factory building a FeatureCollection from a geometry list.

        Test scenario:
            Both rows have a geometry, so nothing is left out and the collection is still mixed.
        """
        from shapely.geometry import Point

        rows = [Point(0, 0), square_polygons[0]]
        drawn = quickmap(make_feature_collection(rows), backend="web")
        assert _drawn_kinds(drawn) == ["points"], _drawn_kinds(drawn)

    def test_a_null_row_among_polygons_leaves_them_polygons(
        self, square_polygons, make_feature_collection
    ):
        """Two polygons and one missing geometry draw a polygon layer, not a marker map.

        Args:
            square_polygons: Two disjoint square polygons.
            make_feature_collection: Factory building a FeatureCollection from a geometry list.

        Test scenario:
            A missing geometry has no `geom_type`, so the collection read as mixed and was handed
            to `WebMap.points`. The row is left out first, as the interactive and 3-D backends
            already do.
        """
        rows = [*square_polygons, None]
        drawn = quickmap(make_feature_collection(rows), backend="web")
        assert _drawn_kinds(drawn) == ["polygons"], _drawn_kinds(drawn)

    def test_a_null_row_among_polygons_keeps_the_fill_column_a_choropleth(
        self, square_polygons, make_feature_collection
    ):
        """A fill column on polygons with one missing geometry draws a choropleth.

        Args:
            square_polygons: Two disjoint square polygons.
            make_feature_collection: Factory building a FeatureCollection from a geometry list.

        Test scenario:
            Read as mixed, the collection took the marker branch, so `column=` coloured markers
            where the caller asked for filled areas.
        """
        rows = [*square_polygons, None]
        collection = make_feature_collection(rows, columns={"value": [1.0, 2.0, 3.0]})
        drawn = quickmap(collection, backend="web", column="value")
        assert _drawn_kinds(drawn) == ["choropleth"], _drawn_kinds(drawn)

    def test_a_collection_of_only_null_rows_is_refused_as_empty(
        self, make_feature_collection
    ):
        """When no row has a geometry there is nothing to draw, and the call says so.

        Args:
            make_feature_collection: Factory building a FeatureCollection from a geometry list.

        Test scenario:
            Leaving out every row leaves an empty collection, which is refused by name. Before, the
            call returned a map with one marker layer and nothing on it.
        """
        nothing = make_feature_collection([None, None])
        with pytest.raises(ValueError, match="empty FeatureCollection"):
            quickmap(nothing, backend="web")
