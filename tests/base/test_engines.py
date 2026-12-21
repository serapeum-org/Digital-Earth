"""Capability resolution across the pyramids engine-accessor move.

The module's own doctests already cover the three `engine_holder` branches with stand-in classes. What they
cannot cover, and what actually breaks when pyramids moves a method, is the behaviour against a **real**
`Dataset` and the distinction the production gates depend on: a raster resolves through its engine accessor,
while a vector still answers on itself because geopandas' ``to_crs`` was never removed.
"""

import geopandas as gpd
import pytest
from pyramids.feature import FeatureCollection
from shapely.geometry import Point

from digitalearth.base.engines import ENGINE_OF, engine_holder, supports


@pytest.fixture
def features() -> FeatureCollection:
    """Provide a tiny vector collection, which keeps ``to_crs`` on the object itself.

    Returns:
        A `FeatureCollection` holding one point in EPSG:4326.
    """
    return FeatureCollection(gpd.GeoDataFrame(geometry=[Point(4.0, 53.0)], crs=4326))


class TestEngineHolder:
    """Tests for engine_holder."""

    @pytest.mark.parametrize(("method", "accessor"), sorted(ENGINE_OF.items()))
    def test_a_raster_resolves_to_its_engine_accessor(self, dataset, method, accessor):
        """Each moved method resolves to the accessor object that really carries it.

        Args:
            dataset: The shared pyramids `Dataset` fixture.
            method: The method name under test, from `ENGINE_OF`.
            accessor: The accessor name `ENGINE_OF` maps it to.

        Test scenario:
            On pyramids >=0.90 the flat name is gone, so the holder must be the `<accessor>` engine object
            rather than the dataset, and it must actually expose the method. The accessors are rebuilt on
            every property access, so this pins their *type* (`_Spatial` / `_IO` / `_COG`), which is also
            what proves the mapping picked the right one of the three.
        """
        holder = engine_holder(dataset, method)
        assert isinstance(holder, type(getattr(dataset, accessor))), (
            f"{method!r} should resolve to the {accessor} engine, got {type(holder).__name__}"
        )
        assert holder is not dataset, (
            f"{method!r} should have been redirected off the dataset itself"
        )
        assert hasattr(holder, method), (
            f"the resolved holder for {method!r} does not expose it"
        )

    def test_a_vector_resolves_to_itself(self, features):
        """A FeatureCollection answers `to_crs` on itself, so the flat path is preserved.

        Args:
            features: The vector fixture.

        Test scenario:
            geopandas' `to_crs` was not removed, so redirecting vectors to an accessor would break them --
            the holder must be the object passed in.
        """
        assert engine_holder(features, "to_crs") is features, (
            "a vector must resolve to_crs to itself, not to an engine accessor"
        )

    def test_an_object_with_both_shapes_prefers_the_accessor(self):
        """When the flat name and the accessor both carry the method, the accessor is the holder.

        Test scenario:
            `NetCDF`, `Variable` and `DatasetCollection` keep a live flat `to_crs` on 0.90 *and* expose a
            `spatial` accessor. Resolving flat-first would change which receiver `reproject()` calls relative
            to main, which preferred the accessor, so the accessor must win.
        """

        class Spatial:
            def to_crs(self, crs):
                return "accessor"

        class Both:
            spatial = Spatial()

            def to_crs(self, crs):
                return "flat"

        both = Both()
        holder = engine_holder(both, "to_crs")
        assert holder is both.spatial, (
            f"the accessor must win when an object carries both shapes, got {holder!r}"
        )
        assert holder.to_crs(4326) == "accessor", (
            "the accessor implementation should be the one reached"
        )

    def test_an_object_with_neither_resolves_to_none(self):
        """An object carrying neither the flat name nor the accessor resolves to `None`.

        Test scenario:
            This is what lets a caller gate on the result instead of raising.
        """
        assert engine_holder(object(), "to_crs") is None, (
            "a bare object should resolve to None"
        )

    def test_an_unmapped_method_resolves_to_none(self, dataset):
        """A method absent from `ENGINE_OF` and from the object is not invented.

        Args:
            dataset: The shared pyramids `Dataset` fixture.

        Test scenario:
            Guards the `accessor is None` branch: an unknown name has no accessor to fall back to.
        """
        assert engine_holder(dataset, "no_such_method") is None, (
            "an unmapped, absent method should resolve to None"
        )


class TestSupports:
    """Tests for supports."""

    @pytest.mark.parametrize("method", sorted(ENGINE_OF))
    def test_a_raster_reports_every_moved_capability(self, dataset, method):
        """The gate keeps answering `True` across the accessor move.

        Args:
            dataset: The shared pyramids `Dataset` fixture.
            method: The method name under test, from `ENGINE_OF`.

        Test scenario:
            A bare `hasattr(dataset, method)` returns False on pyramids >=0.90, which is the regression this
            helper exists to prevent -- `supports` must still say True.
        """
        assert supports(dataset, method) is True, (
            f"a raster should report {method!r} as supported"
        )
        assert not hasattr(dataset, method), (
            f"{method!r} is flat on this pyramids build, so this test no longer guards the accessor move"
        )

    def test_a_vector_reports_to_crs(self, features):
        """A vector reports `to_crs`, reached on the object itself.

        Args:
            features: The vector fixture.

        Test scenario:
            The vector gates in the renderers rely on this staying True.
        """
        assert supports(features, "to_crs") is True, (
            "a vector should report to_crs as supported"
        )

    def test_an_absent_capability_is_false(self):
        """An object with no such capability reports `False`, so callers skip the work.

        Test scenario:
            A plain object has neither `read_part` nor a `cog` accessor.
        """
        assert supports(object(), "read_part") is False, (
            "a bare object should report read_part as absent"
        )
