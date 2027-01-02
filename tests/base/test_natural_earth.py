"""The Natural-Earth reference layers: their names, their geometry and the resolutions they come at."""

from dataclasses import FrozenInstanceError

import pytest

from digitalearth.base.natural_earth import (
    REFERENCE_LAYERS,
    RESOLUTIONS,
    ReferenceLayer,
    check_resolution,
)
from digitalearth.base.registry import kinds


class TestCheckResolution:
    """`check_resolution` — one refusal, in the words of whoever was called."""

    @pytest.mark.parametrize("resolution", ["110m", "50m", "10m"])
    def test_a_published_resolution_passes(self, resolution):
        """The three scales.

        Args:
            resolution: One of them.
        """
        assert check_resolution(resolution, "land()") is None, resolution

    @pytest.mark.parametrize("caller", ["WebMap.coastlines()", "land()"])
    @pytest.mark.parametrize("resolution", ["5m", "110M", "", None, 110])
    def test_any_other_is_refused_in_the_callers_words(self, resolution, caller):
        """One backend names its class in a refusal and another does not.

        Args:
            resolution: What the caller asked for.
            caller: How the call is named.
        """
        with pytest.raises(ValueError) as refusal:
            check_resolution(resolution, caller)
        assert str(refusal.value) == (
            f"{caller} resolution={resolution!r} must be one of ['10m', '110m', '50m'] — the resolutions "
            "Natural Earth publishes"
        ), str(refusal.value)

    def test_a_list_is_a_type_error(self):
        """It names no resolution, whatever it holds."""
        with pytest.raises(TypeError, match="unhashable"):
            check_resolution(["110m"], "land()")


class TestTheTable:
    """`REFERENCE_LAYERS` — what each layer is called, and what it is made of."""

    def test_every_kind_is_registered(self):
        """A figure records the kind, so a name nobody registered could not be drawn."""
        unknown = sorted(set(REFERENCE_LAYERS).difference(kinds()))
        assert unknown == [], unknown

    def test_no_layer_can_be_added(self):
        """Every tier reads the one table, so a change made for one would reach them all."""
        reefs = ReferenceLayer("reefs", "reefs", "polygon")
        with pytest.raises(TypeError, match="does not support item assignment"):
            REFERENCE_LAYERS["reefs"] = reefs

    def test_no_layer_can_be_renamed(self):
        """A row is shared as the table is."""
        row = ReferenceLayer("reefs", "reefs", "polygon")
        with pytest.raises(FrozenInstanceError):
            row.dataset = "atolls"

    def test_the_datasets_by_kind(self):
        """Two kinds are not named as their dataset is."""
        datasets = {row.dataset: kind for kind, row in REFERENCE_LAYERS.items()}
        assert list(datasets.items()) == [
            ("coastline", "coastlines"),
            ("borders", "borders"),
            ("land", "land"),
            ("ocean", "ocean"),
            ("lakes", "lakes"),
            ("rivers", "rivers"),
            ("states", "states"),
            ("urban_areas", "urban_areas"),
            ("populated_places", "cities"),
        ], datasets

    @pytest.mark.parametrize(
        "geometry, expected",
        [
            ("line", {"coastline", "borders", "rivers", "states"}),
            ("polygon", {"land", "ocean", "lakes", "urban_areas"}),
            ("point", {"populated_places"}),
        ],
    )
    def test_the_datasets_by_geometry(self, geometry, expected):
        """A builder fills polygons, strokes lines and scatters points.

        Args:
            geometry: What the features are.
            expected: The datasets made of them.
        """
        rows = REFERENCE_LAYERS.values()
        found = {row.dataset for row in rows if row.geometry == geometry}
        assert found == expected, found


class TestAgainstTheDatasetsThemselves:
    """`base/` may not import what reads the datasets, so the names are held to it from here."""

    def test_the_resolutions_are_the_published_ones(self):
        """A scale added there would otherwise be refused here."""
        from cleopatra.basemap.reference import available_resolutions

        assert list(RESOLUTIONS) == list(available_resolutions()), RESOLUTIONS

    def test_every_dataset_exists(self):
        """Each name the table gives can be read."""
        from cleopatra.basemap.reference import available_layers

        named = {row.dataset for row in REFERENCE_LAYERS.values()}
        missing = sorted(named.difference(available_layers()))
        assert missing == [], missing
