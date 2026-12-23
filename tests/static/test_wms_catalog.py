"""Tests for PAR-H2 — a curated WMS science-catalog resolving to the WMS basemap path."""

import pytest

from digitalearth.base.basemaps import (
    WMS_CATALOG,
    get_wms_service,
    is_wms_service,
)


class TestWmsCatalogData:
    """Tests for the pure-data catalog and its resolver in base."""

    def test_known_services_present(self):
        """The curated science services are all registered."""
        for name in ("NASA.GIBS.BlueMarble", "ESA.WorldCover", "GEBCO", "S2Cloudless"):
            assert is_wms_service(name), name

    def test_catalog_entry_has_url_and_layers(self):
        """Every catalog entry carries an endpoint and a layer name."""
        for name, spec in WMS_CATALOG.items():
            assert spec["url"].startswith("http"), name
            assert spec["layers"], name

    def test_resolve_returns_spec(self):
        """get_wms_service returns the endpoint/layers/version for a known name."""
        spec = get_wms_service("ESA.WorldCover")
        assert spec["url"].startswith("https://")
        assert "WORLDCOVER" in spec["layers"].upper()

    def test_case_insensitive(self):
        """Lookup is case-insensitive like the keyed-basemap presets."""
        assert is_wms_service("gebco")
        assert get_wms_service("gebco") == get_wms_service("GEBCO")

    def test_unknown_rejected(self):
        """An unknown service name lists the ones that exist."""
        with pytest.raises(ValueError, match="unknown WMS service"):
            get_wms_service("NASA.Nope")

    def test_non_string_is_not_a_service(self):
        """A non-string (a provider object, None) is not a catalog name."""
        assert not is_wms_service(None)
        assert not is_wms_service(123)


class TestWmsProviderFromCatalog:
    """Tests for the static-tier resolver that builds a cleopatra WMSProvider from a catalog name."""

    def test_builds_wmsprovider_with_fields(self):
        """A catalog name resolves to a WMSProvider carrying the spec's url/layers."""
        from cleopatra.basemap.ogc import WMSProvider

        from digitalearth.static.builders.decoration import _wms_provider_from_catalog

        provider = _wms_provider_from_catalog("NASA.GIBS.BlueMarble")
        assert isinstance(provider, WMSProvider)
        spec = get_wms_service("NASA.GIBS.BlueMarble")
        assert provider.url == spec["url"]
        assert provider.layers == spec["layers"]
