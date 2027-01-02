"""The id a builder mints on a map whose layers were drawn in from a figure.

A map reached through `Map.from_figure` or `Map.draw_figure` holds layers no builder on it minted: the figure
installs them whole, under the ids they already carry. The scene's own record of issued ids knows nothing of
them, so an unnamed builder of a kind the figure already held minted the first number again, the layer tree
refused the duplicate, and the rollback of that refused add then removed the layer that was already there.

The first class pins the ids an ordinary map hands out, which the fix must leave alone. The second is the
replayed map. The third asks the question both of them rest on, one record at a time.
"""

from dataclasses import replace

import matplotlib
import pytest

matplotlib.use("Agg")

import numpy as np
from pyramids.dataset import Dataset, GeoReference

from digitalearth.static import Map


def _raster(offset: float = 0.0) -> Dataset:
    """Return a small raster in EPSG:4326 whose values start at `offset`.

    Args:
        offset: Added to every cell, so two rasters can be told apart by what they hold.

    Returns:
        A 3 x 4 pyramids `Dataset`.
    """
    return Dataset.from_array(
        arr=np.arange(12.0).reshape(3, 4) + offset,
        geo_ref=GeoReference(geo=(0.0, 1.0, 0.0, 3.0, 0.0, -1.0), epsg=4326),
        no_data_value=-9999.0,
    )


def _lowest(source) -> float:
    """Return the lowest value of the raster a source reference opens.

    Args:
        source: A `DataRef` out of a figure's sources.

    Returns:
        The minimum of the first band.
    """
    return float(np.nanmin(np.asarray(source.open().io.read_array(), dtype=float)))


@pytest.fixture
def replayed():
    """Yield a map drawn from the figure of another map holding one unnamed raster.

    Yields:
        The replayed `Map`, whose one layer is `raster-1`. Both maps are closed on the way out.
    """
    first = Map(crs=4326).field(_raster())
    second = Map.from_figure(first.figure_spec)
    yield second
    second.close()
    first.close()


class TestIdsOfAnOrdinaryMap:
    """What a map that built its own layers hands out, unchanged by the replay fix."""

    def test_generated_and_named_ids_in_one_sequence(self):
        """Unnamed layers count within their kind, and a repeated name is suffixed.

        Test scenario:
            One sequence that passes through every branch of the mint: a generated id, a second of the same
            kind, a caller's name, the same name again, and a caller's name that looks generated followed by
            the unnamed layer that has to step over it.
        """
        with Map(crs=4326) as m:
            m.field(_raster()).field(_raster())
            m.text(0.5, 0.5, "a", name="label").text(0.6, 0.6, "b", name="label")
            m.text(0.7, 0.7, "c", name="text-1").text(0.8, 0.8, "d")
            assert m.layer_ids == [
                "raster-1",
                "raster-2",
                "label",
                "label-2",
                "text-1",
                "text-2",
            ], m.layer_ids

    def test_a_generated_number_is_not_handed_out_twice(self):
        """Removing `text-1` does not free its number: the next unnamed label is `text-2`.

        Test scenario:
            A figure captured before the removal still names the removed layer's data under its id, so a
            generated number is issued once per map. The counter is what remembers that, and the fix keeps it.
        """
        with Map(crs=4326) as m:
            m.text(0.5, 0.5, "a").remove_layer("text-1")
            m.text(0.6, 0.6, "b")
            assert m.layer_ids == ["text-2"], m.layer_ids
            assert m._id_counters == {"text": 2}, m._id_counters

    def test_a_removed_name_is_free_again(self):
        """A caller's name goes back to the pool with the layer, so it comes back unsuffixed.

        Test scenario:
            The other half of the lifetime: a name is reserved exactly while its layer is on the figure.
        """
        with Map(crs=4326) as m:
            m.text(0.5, 0.5, "a", name="label").remove_layer("label")
            m.text(0.6, 0.6, "b", name="label")
            assert m.layer_ids == ["label"], m.layer_ids


class TestIdsOnAReplayedMap:
    """A builder on a map drawn from a figure steps over the ids the figure brought with it."""

    def test_an_unnamed_layer_takes_the_next_number(self, replayed):
        """The second raster is `raster-2`, and both layers are described and drawn.

        Args:
            replayed: A map whose one layer, `raster-1`, came from a figure.

        Test scenario:
            It raised `ValueError: a layer with id 'raster-1' is already in the tree` and left the map
            describing no layer at all while the axes still showed the replayed one.
        """
        replayed.field(_raster(100.0))
        assert replayed.layer_ids == ["raster-1", "raster-2"], replayed.layer_ids
        assert sorted(replayed._renderer.drawn) == ["raster-1", "raster-2"]
        assert sorted(replayed.figure_spec.sources) == ["raster-1", "raster-2"]

    def test_the_replayed_layer_keeps_its_own_data(self, replayed):
        """The new layer is filed beside the replayed one, not over it.

        Args:
            replayed: A map whose one layer, `raster-1`, came from a figure.

        Test scenario:
            A second layer minted under the first one's id would also have been filed under its source key.
            The two rasters start at 0 and at 100, so which data each id opens says whether that happened.
        """
        replayed.field(_raster(100.0))
        sources = replayed.figure_spec.sources
        assert _lowest(sources["raster-1"]) == pytest.approx(0.0)
        assert _lowest(sources["raster-2"]) == pytest.approx(100.0)

    def test_a_name_the_figure_already_holds_is_suffixed(self):
        """A caller's name that a replayed layer carries is taken, like any other name on the figure.

        Test scenario:
            The named branch of the mint asked only the issued set as well, so `name="dem"` on a map
            replayed from a figure holding `dem` collided the same way the generated id did.
        """
        first = Map(crs=4326).field(_raster(), name="dem")
        second = Map.from_figure(first.figure_spec)
        try:
            second.field(_raster(100.0), name="dem")
            assert second.layer_ids == ["dem", "dem-2"], second.layer_ids
        finally:
            second.close()
            first.close()

    def test_a_refused_add_leaves_the_replayed_layer_alone(self, replayed, monkeypatch):
        """An add that fails takes back only what it added.

        Args:
            replayed: A map whose one layer, `raster-1`, came from a figure.
            monkeypatch: Makes the description step refuse.

        Test scenario:
            The rollback forgets the layer filed under the minted id. While that id could be the replayed
            layer's, a refused add removed a layer it never added, with its source; the map then described
            nothing and its renderer still held the artist.
        """

        def refuse(*args, **kwargs):
            """Stand in for a description step that refuses.

            Args:
                *args: Ignored.
                **kwargs: Ignored.

            Raises:
                ValueError: always.
            """
            raise ValueError("refused")

        second = _raster(100.0)
        monkeypatch.setattr(Map, "_index_layer", refuse)
        with pytest.raises(ValueError, match="refused"):
            replayed.field(second)
        assert replayed.layer_ids == ["raster-1"], replayed.layer_ids
        assert _lowest(replayed.figure_spec.sources["raster-1"]) == pytest.approx(0.0)

    def test_the_figure_reads_back_after_the_second_layer(self, replayed):
        """The map stays describable, which the refused add used to end.

        Args:
            replayed: A map whose one layer, `raster-1`, came from a figure.

        Test scenario:
            After the second layer the figure is replayed once more, onto a third map, and that map holds
            the same two ids in the same order.
        """
        replayed.field(_raster(100.0))
        third = Map.from_figure(replayed.figure_spec)
        try:
            assert third.layer_ids == replayed.layer_ids
        finally:
            third.close()


class TestWhichIdsAreTaken:
    """An id is taken when any one of three records holds it, and each of them answers on its own."""

    @pytest.fixture
    def reread(self):
        """Yield a map whose layers and whose one source are filed under names that do not coincide.

        Yields:
            A `Map` drawn from a figure holding the raster `dem`, which reads the source `elevation`, and
            the label `label`. None of the three was minted by a builder on this map. Both maps are closed
            on the way out.
        """
        first = Map(crs=4326).field(_raster(), name="dem")
        first.text(0.5, 0.5, "a", name="label")
        described = first.figure_spec
        layers = described.layers.replace(
            replace(described.layers.get("dem"), source_id="elevation")
        )
        second = Map.from_figure(
            replace(
                described,
                layers=layers,
                sources={"elevation": described.sources["dem"]},
            )
        )
        yield second
        second.close()
        first.close()

    @pytest.mark.parametrize(
        ("candidate", "taken"),
        [
            ("dem", True),
            ("label", True),
            ("elevation", True),
            ("pending", True),
            ("free", False),
        ],
        ids=[
            "a-layer-reading-another-key",
            "a-layer-without-data",
            "the-key-of-a-source",
            "an-id-still-being-described",
            "a-name-nothing-holds",
        ],
    )
    def test_each_record_answers_on_its_own(self, reread, candidate, taken):
        """A name held by exactly one of the records is taken, and a name held by none is free.

        Args:
            reread: A map holding the layers `dem` and `label` and the source `elevation`.
            candidate: The id a new layer would take.
            taken: Whether the map must refuse to hand it out.

        Test scenario:
            `dem` and `label` are only in the layer tree, because no builder here minted them and the
            raster's data is filed under another key. `elevation` is only a source key. `pending` is
            minted below and never described, which is the state of an id between the mint and the
            description, so it is only in the issued set. Each is held by one record and no other, so
            dropping any one of the three questions frees one of these names.
        """
        minted = reread._layer_id("text", "pending")
        assert minted == "pending", f"the unused name came back as {minted!r}"
        assert reread._issued_ids == {"pending"}, reread._issued_ids
        assert sorted(reread._sources) == ["elevation"], sorted(reread._sources)
        assert reread._id_is_taken(candidate) is taken, (
            f"{candidate!r} taken is {reread._id_is_taken(candidate)}, expected {taken}"
        )
