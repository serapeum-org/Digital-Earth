"""Which in-memory objects a map registers, and which it lets go.

The object table is shared by the whole process. A map registers the data of its layers there under its own
namespace, and `close()` forgets that namespace. Two things went wrong at the edges of that rule. A layer whose
drawer declined or refused it was unwound by forgetting whatever its source referred to, so a reference the
caller had registered, or one a figure brought from another map, was unregistered under its owner. And the
windowed reader of `large_image` registered the raster it reads outside the namespace, where `close()` never
found it.

The first class pins what a map does with objects of its own. The second is the objects it does not own, and
the third the reader.
"""

import pytest

pytest.importorskip("geoviews")

import geopandas as gpd  # noqa: E402
import holoviews as hv  # noqa: E402
import numpy as np  # noqa: E402
from pyramids.dataset import Dataset, GeoReference  # noqa: E402
from pyramids.feature import FeatureCollection  # noqa: E402
from shapely.geometry import Point  # noqa: E402

from digitalearth.base import registry  # noqa: E402
from digitalearth.base.spec import DataRef  # noqa: E402
from digitalearth.interactive import InteractiveMap  # noqa: E402

#: The key a caller registers an object of their own under, outside every map's namespace.
CALLERS_KEY = "registered-objects-test:mine"


def _raster() -> Dataset:
    """Return a small raster in EPSG:4326.

    Returns:
        A 3 x 4 pyramids `Dataset`.
    """
    return Dataset.from_array(
        arr=np.arange(12.0).reshape(3, 4),
        geo_ref=GeoReference(geo=(0.0, 1.0, 0.0, 3.0, 0.0, -1.0), epsg=4326),
        no_data_value=-9999.0,
    )


def _wells() -> FeatureCollection:
    """Return two points in EPSG:4326.

    Returns:
        A pyramids `FeatureCollection` of two points.
    """
    return FeatureCollection(
        gpd.GeoDataFrame(
            {"pop": [1.0, 9.0]},
            geometry=[Point(0.5, 0.5), Point(1.5, 1.5)],
            crs=4326,
        )
    )


def _declines(*_args, **_kwargs):
    """Stand in for a drawer that draws nothing."""
    return None


def _refuses(*_args, **_kwargs):
    """Stand in for a drawer that raises.

    Raises:
        RuntimeError: always.
    """
    raise RuntimeError("the drawer refused")


@pytest.fixture
def registered():
    """Yield a function answering which keys were registered since the test began.

    Yields:
        A callable returning the sorted keys of the objects registered after this fixture was set up.
    """
    before = set(registry._OBJECTS)
    yield lambda: sorted(set(registry._OBJECTS) - before)
    for key in set(registry._OBJECTS) - before:
        registry.forget_object(key)


class TestObjectsOfTheMapsOwn:
    """A map registers its layers' data under its namespace and lets it go."""

    def test_close_forgets_what_a_builder_registered(self, registered):
        """One point layer is one object, inside the namespace, gone after `close()`.

        Args:
            registered: The keys registered during the test.
        """
        m = InteractiveMap(crs=4326).points(_wells())
        assert registered() == [f"{m._objects_ns}:points-1"]
        m.close()
        assert registered() == []

    def test_a_declined_layer_is_forgotten_at_once(self, registered, monkeypatch):
        """A layer the drawer declined leaves no object behind, with the map still open.

        Args:
            registered: The keys registered during the test.
            monkeypatch: Replaces the renderer's drawer with one that declines.
        """
        m = InteractiveMap(crs=4326)
        monkeypatch.setattr(m._renderer, "draw_layer", _declines)
        m.points(_wells(), name="gone")
        assert m.layer_ids == []
        assert registered() == []
        m.close()


class TestObjectsTheMapDoesNotOwn:
    """Unwinding a layer forgets the map's own registration and no one else's."""

    @pytest.mark.parametrize("drawer", [_declines, _refuses])
    def test_a_callers_reference_outlives_a_layer_that_was_not_drawn(
        self, registered, monkeypatch, drawer
    ):
        """The object the caller registered is still registered after the add is unwound.

        Args:
            registered: The keys registered during the test.
            monkeypatch: Replaces the renderer's drawer.
            drawer: A drawer that declines, or one that raises.

        Test scenario:
            Before the fix the unwind forgot whatever the layer's source referred to, so the caller's key
            was gone from the table although the caller had registered it and never released it.
        """
        ref = DataRef.to_object(_raster(), name=CALLERS_KEY)
        m = InteractiveMap(crs=4326)
        monkeypatch.setattr(m._renderer, "draw_layer", drawer)
        try:
            m.field(ref)
        except RuntimeError:
            pass
        assert m.layer_ids == []
        assert registered() == [CALLERS_KEY]
        m.close()

    def test_forgetting_a_layer_a_figure_brought_leaves_the_other_maps_data(
        self, registered
    ):
        """The map that registered the data can still open it.

        Args:
            registered: The keys registered during the test.
        """
        first = InteractiveMap(crs=4326).points(_wells(), name="wells")
        second = InteractiveMap.from_figure(first.figure_spec)
        second._forget_layer("wells")
        assert second.layer_ids == []
        assert registered() == [f"{first._objects_ns}:wells"]
        assert len(first.figure_spec.sources["wells"].open()) == 2
        second.close()
        first.close()


class TestTheWindowedReader:
    """`large_image` reads through a view that is registered inside the map's namespace."""

    def test_a_single_frame_is_let_go_by_close(self, registered):
        """Every object the layer registered is in the namespace, and none is left after `close()`.

        Args:
            registered: The keys registered during the test.

        Test scenario:
            Before the fix the reader's own registration was filed under a bare key, so one of the two
            objects was still registered after `close()`, for the life of the process.
        """
        m = InteractiveMap(crs=4326).large_image(_raster(), dynamic=False)
        keys = registered()
        assert len(keys) == 2
        assert all(key.startswith(f"{m._objects_ns}:") for key in keys), keys
        m.close()
        assert registered() == []

    def test_two_layers_on_one_map_keep_a_view_each(self, registered):
        """Each windowed layer registers a view of its own, and `close()` lets all of them go.

        Args:
            registered: The keys registered during the test.

        Test scenario:
            A key registered twice replaces what it pointed at, so two layers filing their view under one
            key would leave the first reading through the second's raster. What is registered is the source
            of each layer and a view of each: four objects, every one inside the namespace.
        """
        m = InteractiveMap(crs=4326).large_image(_raster(), dynamic=False)
        m.large_image(_raster(), dynamic=False)
        keys = registered()
        assert len(keys) == 4, keys
        assert all(key.startswith(f"{m._objects_ns}:") for key in keys), keys
        m.close()
        assert registered() == []

    def test_a_layer_that_follows_the_view_is_let_go_by_close(self, registered):
        """The same for the layer that reads again on pan and zoom, once its first frame is drawn.

        Args:
            registered: The keys registered during the test.
        """
        m = InteractiveMap(crs=4326).large_image(_raster())
        hv.render(m.render())
        keys = registered()
        assert len(keys) == 2
        assert all(key.startswith(f"{m._objects_ns}:") for key in keys), keys
        m.close()
        assert registered() == []
