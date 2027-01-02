"""The id a builder mints on a map whose layers were drawn in from a figure.

A map reached through `InteractiveMap.from_figure` or `draw_figure` holds layers no builder on it minted: the
figure installs them whole, under the ids they already carry. The map's own record of issued ids knows nothing
of them, so a builder that asked for an id the figure already held was handed it a second time, the layer tree
refused the duplicate, and the rollback of that refused add then removed the layer that was already there.

The first class pins the ids an ordinary map hands out, which the fix must leave alone. The second is the
replayed map.
"""

import pytest

pytest.importorskip("geoviews")

import geopandas as gpd  # noqa: E402
from pyramids.feature import FeatureCollection  # noqa: E402
from shapely.geometry import Point  # noqa: E402

from digitalearth.interactive import InteractiveMap  # noqa: E402


def _wells(first_x: float = 0.5) -> FeatureCollection:
    """Return two points in EPSG:4326 with a numeric `pop` column.

    Args:
        first_x: The longitude of the first point, so two collections can be told apart by what they hold.

    Returns:
        A pyramids `FeatureCollection` of two points.
    """
    return FeatureCollection(
        gpd.GeoDataFrame(
            {"pop": [1.0, 9.0]},
            geometry=[Point(first_x, 0.5), Point(1.5, 1.5)],
            crs=4326,
        )
    )


def _first_x(source) -> float:
    """Return the longitude of the first point of the collection a source reference opens.

    Args:
        source: A `DataRef` out of a figure's sources.

    Returns:
        The x coordinate of the first geometry.
    """
    return float(source.open().geometry.iloc[0].x)


@pytest.fixture
def m():
    """Yield an empty map in EPSG:4326, closed on the way out.

    Yields:
        An `InteractiveMap`.
    """
    built = InteractiveMap(crs=4326)
    yield built
    built.close()


@pytest.fixture
def replayed():
    """Yield a map drawn from the figure of another map holding one unnamed point layer.

    Yields:
        The replayed `InteractiveMap`, whose one layer is `points-1`. Both maps are closed on the way out.
    """
    first = InteractiveMap(crs=4326).points(_wells())
    second = InteractiveMap.from_figure(first.figure_spec)
    yield second
    second.close()
    first.close()


class TestIdsOfAnOrdinaryMap:
    """What a map that built its own layers hands out, unchanged by the replay fix."""

    def test_generated_and_named_ids_in_one_sequence(self, m):
        """Unnamed layers count within their kind, and a repeated name is suffixed.

        Args:
            m: The map under test.

        Test scenario:
            One sequence that passes through every branch of the mint: a generated id, a second of the same
            kind, a caller's name, the same name again, a caller's name that looks generated followed by the
            unnamed layer that has to step over it, and a caller's own object.
        """
        m.points(_wells()).points(_wells())
        m.text(0.5, 0.5, "a", name="label").text(0.6, 0.6, "b", name="label")
        m.text(0.7, 0.7, "c", name="text-1").text(0.8, 0.8, "d")
        m.add_layer("an object of the caller's")
        assert sorted(m.layer_ids) == [
            "holoviews-1",
            "label",
            "label-2",
            "points-1",
            "points-2",
            "text-1",
            "text-2",
        ], m.layer_ids
        assert m._id_counters == {"points": 2, "text": 2, "holoviews": 1}

    def test_a_generated_number_is_not_handed_out_twice(self, m):
        """Removing `text-1` does not free its number: the next unnamed label is `text-2`.

        Args:
            m: The map under test.

        Test scenario:
            A figure captured before the removal still names the removed layer's data under its id, so a
            generated number is issued once per map. The counter is what remembers that, and the fix keeps it.
        """
        m.text(0.5, 0.5, "a").remove_layer("text-1")
        m.text(0.6, 0.6, "b")
        assert m.layer_ids == ["text-2"], m.layer_ids
        assert m._id_counters == {"text": 2}, m._id_counters

    def test_a_removed_name_is_free_again(self, m):
        """A caller's name goes back to the pool with the layer, so it comes back unsuffixed.

        Args:
            m: The map under test.

        Test scenario:
            The other half of the lifetime: a name is reserved exactly while its layer is on the figure.
        """
        m.text(0.5, 0.5, "a", name="label").remove_layer("label")
        m.text(0.6, 0.6, "b", name="label")
        assert m.layer_ids == ["label"], m.layer_ids


class TestIdsOnAReplayedMap:
    """A builder on a map drawn from a figure steps over the ids the figure brought with it."""

    def test_an_unnamed_layer_takes_the_next_number(self, replayed):
        """The second point layer is `points-2`, and both layers are described and drawn.

        Args:
            replayed: A map holding the replayed `points-1`.

        Test scenario:
            Before the fix this raised `ValueError: a layer with id 'points-1' is already in the tree`, and
            `layer_ids` was `[]` afterwards: the refused add had removed the layer the figure brought.
        """
        replayed.points(_wells(first_x=0.7))
        assert replayed.layer_ids == ["points-1", "points-2"], replayed.layer_ids
        assert sorted(replayed._renderer.drawn) == ["points-1", "points-2"]
        assert len(replayed.layers) == 2

    def test_each_layer_still_reads_its_own_data(self, replayed):
        """The replayed layer's source is the one the figure carried, untouched by the new layer.

        Args:
            replayed: A map holding the replayed `points-1`.
        """
        replayed.points(_wells(first_x=0.7))
        sources = replayed.figure_spec.sources
        assert _first_x(sources["points-1"]) == 0.5
        assert _first_x(sources["points-2"]) == 0.7

    def test_a_name_the_figure_holds_is_suffixed(self):
        """Asking for a name a replayed layer carries gives `<name>-2`, and the replayed layer stays.

        Test scenario:
            The same defect through the other branch of the mint: the caller's name was looked up in the
            issued ids alone, found free, and refused by the tree.
        """
        first = InteractiveMap(crs=4326).points(_wells(), name="wells")
        second = InteractiveMap.from_figure(first.figure_spec)
        try:
            second.points(_wells(first_x=0.7), name="wells")
            assert second.layer_ids == ["wells", "wells-2"], second.layer_ids
            assert _first_x(second.figure_spec.sources["wells"]) == 0.5
        finally:
            second.close()
            first.close()

    def test_a_figure_drawn_into_an_empty_map_is_stepped_over_too(self, m):
        """`draw_figure` installs layers the same way `from_figure` does, so its ids are taken as well.

        Args:
            m: An empty map.
        """
        first = InteractiveMap(crs=4326).points(_wells())
        try:
            m.draw_figure(first.figure_spec)
            m.points(_wells(first_x=0.7))
            assert m.layer_ids == ["points-1", "points-2"], m.layer_ids
        finally:
            first.close()

    def test_a_replayed_layer_without_data_is_stepped_over_too(self, m):
        """A label files no data, so the layers of the figure are the only record that its id is taken.

        Args:
            m: An empty map.

        Test scenario:
            A point layer's id is also the key its data is filed under, so the map's sources would step
            over it even if its layers were never asked. A replayed label, named or not, is in the layer
            tree and nowhere else: the next unnamed label is `text-2`, and the name asked for again is
            suffixed.
        """
        first = InteractiveMap(crs=4326).text(0.5, 0.5, "a")
        first.text(0.6, 0.6, "b", name="note")
        try:
            m.draw_figure(first.figure_spec)
            m.text(0.7, 0.7, "c").text(0.8, 0.8, "d", name="note")
            assert m.layer_ids == ["text-1", "note", "text-2", "note-2"], m.layer_ids
        finally:
            first.close()

    def test_the_counter_ends_where_the_search_ended(self, replayed):
        """The unnamed layer after that is `points-3`: the counter moved past the replayed id once.

        Args:
            replayed: A map holding the replayed `points-1`.
        """
        replayed.points(_wells()).points(_wells())
        assert replayed.layer_ids == ["points-1", "points-2", "points-3"]
        assert replayed._id_counters == {"points": 3}
