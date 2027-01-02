"""Whose in-memory data a map lets go of when it takes a layer back.

A layer drawn from an object in memory is reached through the process-wide object table. A map registers the
objects its builders are handed under its own namespace, and it is right to forget those when the layer is
taken back: after a drawer declined or refused it, and between the frames of an animation. A map also holds
references it did **not** register, and those are somebody else's to forget: a `DataRef` the caller made and
passed in, and the sources of a figure drawn in from another map. The unwind forgot whatever the layer's
reference named, so it unregistered those too.

The first class pins that a map still lets go of what it registered. The second is the data it does not own.
"""

import matplotlib
import pytest

matplotlib.use("Agg")

import geopandas as gpd
from pyramids.feature import FeatureCollection
from shapely.geometry import Point

from digitalearth.base import registry
from digitalearth.base.spec import DataRef
from digitalearth.static import Map

#: The key the caller's own object is registered under, outside every map's namespace.
CALLERS_KEY = "ownership-probe:mine"


def _points() -> FeatureCollection:
    """Return two point features with a numeric column.

    Returns:
        A pyramids `FeatureCollection` in EPSG:4326.
    """
    return FeatureCollection(
        gpd.GeoDataFrame(
            {"pop": [1.0, 9.0]},
            geometry=[Point(0.5, 0.5), Point(1.5, 1.5)],
            crs=4326,
        )
    )


def _registered_by(m: Map) -> list[str]:
    """Return the keys one map has registered in the object table, without its namespace.

    Args:
        m: The map to ask about.

    Returns:
        The sorted layer ids the map's namespace holds an object for.
    """
    prefix = f"{m._objects_ns}:"
    return sorted(
        key[len(prefix) :] for key in registry._OBJECTS if key.startswith(prefix)
    )


def _decline(*args, **kwargs):
    """Stand in for a drawer that has nothing to draw.

    Args:
        *args: Ignored.
        **kwargs: Ignored.

    Returns:
        `None`, which is how a drawer declines a layer.
    """
    return None


def _refuse(*args, **kwargs):
    """Stand in for a drawer that raises.

    Args:
        *args: Ignored.
        **kwargs: Ignored.

    Raises:
        RuntimeError: always.
    """
    raise RuntimeError("drawer refused")


@pytest.fixture
def callers_ref():
    """Yield a reference to an object the caller registered themselves.

    Yields:
        A `DataRef` under :data:`CALLERS_KEY`. The key is forgotten afterwards, whatever the test left.
    """
    yield DataRef.to_object(_points(), name=CALLERS_KEY)
    registry.forget_object(CALLERS_KEY)


class TestAMapLetsGoOfWhatItRegistered:
    """The map's own registrations are still forgotten with the layer, as before."""

    def test_a_declined_layer_leaves_nothing_registered(self, monkeypatch):
        """A layer whose drawer declined it is taken back with the object the map registered for it.

        Args:
            monkeypatch: Makes the map's renderer decline the layer.

        Test scenario:
            The object table holds strong references for the life of the process, so a layer that was
            never drawn must not leave its dataset in it.
        """
        with Map(crs=4326) as m:
            monkeypatch.setattr(m._renderer, "draw_layer", _decline)
            m.points(_points(), name="gone")
            assert m.layer_ids == []
            assert _registered_by(m) == []

    def test_a_refused_layer_leaves_nothing_registered(self, monkeypatch):
        """The same, for a drawer that raises rather than declines.

        Args:
            monkeypatch: Makes the map's renderer raise.
        """
        features = _points()
        with Map(crs=4326) as m:
            monkeypatch.setattr(m._renderer, "draw_layer", _refuse)
            with pytest.raises(RuntimeError, match="drawer refused"):
                m.points(features, name="gone")
            assert m.layer_ids == []
            assert _registered_by(m) == []

    def test_resetting_the_layers_forgets_the_maps_own_data(self):
        """Between frames a map lets go of every object it registered for the layers it drops.

        Test scenario:
            An animation redraws every layer per frame. Without this each frame's dataset would stay in
            the object table until the map is closed.
        """
        with Map(crs=4326) as m:
            m.points(_points(), name="towns")
            assert _registered_by(m) == ["towns"]
            m._reset_layers()
            assert m.layer_ids == []
            assert _registered_by(m) == []

    def test_a_key_that_held_no_reference_is_ignored(self):
        """Forgetting under a key that filed nothing forgets nothing.

        Test scenario:
            A label or a graticule files no source, so the unwind of one reaches this with `None` where
            the reference would be. The map's other registrations are left exactly as they were.
        """
        with Map(crs=4326) as m:
            m.points(_points(), name="towns")
            m._forget_registered("towns", None)
            assert _registered_by(m) == ["towns"], _registered_by(m)


class TestAMapLeavesOtherPeoplesDataAlone:
    """A reference the map did not register is dropped from the figure and stays registered."""

    def test_a_declined_layer_keeps_the_callers_object(self, callers_ref, monkeypatch):
        """The caller's own `DataRef` still opens after the layer drawn from it was declined.

        Args:
            callers_ref: A reference the caller registered under their own key.
            monkeypatch: Makes the map's renderer decline the layer.

        Test scenario:
            The caller registered the object and may be drawing it on other maps. After the decline the
            reference raised `KeyError: no object is registered as 'ownership-probe:mine'`.
        """
        with Map(crs=4326) as m:
            monkeypatch.setattr(m._renderer, "draw_layer", _decline)
            m.points(callers_ref)
            assert m.layer_ids == []
        assert isinstance(callers_ref.open(), FeatureCollection)

    def test_a_refused_layer_keeps_the_callers_object(self, callers_ref, monkeypatch):
        """The same, for a drawer that raises.

        Args:
            callers_ref: A reference the caller registered under their own key.
            monkeypatch: Makes the map's renderer raise.
        """
        with Map(crs=4326) as m:
            monkeypatch.setattr(m._renderer, "draw_layer", _refuse)
            with pytest.raises(RuntimeError, match="drawer refused"):
                m.points(callers_ref)
        assert isinstance(callers_ref.open(), FeatureCollection)

    def test_a_layer_drawn_from_the_callers_object_is_still_drawn(self, callers_ref):
        """The ordinary case the two above must not disturb: the reference is drawn as given.

        Args:
            callers_ref: A reference the caller registered under their own key.

        Test scenario:
            The map files the caller's reference as it was handed in, under the layer's id, and registers
            nothing of its own for it.
        """
        with Map(crs=4326) as m:
            m.points(callers_ref, name="towns")
            assert m.figure_spec.sources["towns"] is callers_ref
            assert _registered_by(m) == []

    def test_resetting_a_replayed_map_keeps_the_first_maps_data(self):
        """A map drawn from another map's figure does not forget that map's objects.

        Test scenario:
            The replayed map's sources are the first map's references, registered under the first map's
            namespace. Resetting the replayed map forgot them, so the first map, still open, could no
            longer open the data of the layer it was showing.
        """
        first = Map(crs=4326).points(_points(), name="theirs")
        replayed = Map.from_figure(first.figure_spec)
        try:
            replayed._reset_layers()
            assert _registered_by(first) == ["theirs"]
            opened = first.figure_spec.sources["theirs"].open()
            assert isinstance(opened, FeatureCollection)
        finally:
            replayed.close()
            first.close()

    def test_a_declined_layer_on_a_replayed_map_keeps_the_first_maps_data(
        self, monkeypatch
    ):
        """An add that is taken back on a replayed map reaches only what that add registered.

        Args:
            monkeypatch: Makes the replayed map's renderer decline the new layer.

        Test scenario:
            The new layer is drawn from the first map's own reference, which is the closest a caller gets
            to handing one map's data to another. The decline takes the new layer back and must leave the
            first map's object where it is.
        """
        first = Map(crs=4326).points(_points(), name="theirs")
        replayed = Map.from_figure(first.figure_spec)
        try:
            monkeypatch.setattr(replayed._renderer, "draw_layer", _decline)
            replayed.points(first.figure_spec.sources["theirs"], name="again")
            assert replayed.layer_ids == ["theirs"], replayed.layer_ids
            assert _registered_by(first) == ["theirs"]
        finally:
            replayed.close()
            first.close()

    def test_a_declined_second_layer_keeps_the_layer_it_was_drawn_from(
        self, monkeypatch
    ):
        """A layer handed another layer's reference on the same map is taken back without that layer's data.

        Args:
            monkeypatch: Makes the map's renderer decline the second layer.

        Test scenario:
            `a` is drawn from an object the map registered under `a`. A second layer, `b`, is handed
            that same reference and declined. The reference filed under `b` names an object in this
            map's own namespace, so the namespace alone does not say whose it is: the registration
            belongs to the key `a`, and `a` is still on the figure and still opens its data.
        """
        with Map(crs=4326) as m:
            m.points(_points(), name="a")
            shared = m.figure_spec.sources["a"]
            monkeypatch.setattr(m._renderer, "draw_layer", _decline)
            m.points(shared, name="b")
            assert m.layer_ids == ["a"], m.layer_ids
            assert _registered_by(m) == ["a"], _registered_by(m)
            assert isinstance(m.figure_spec.sources["a"].open(), FeatureCollection)
