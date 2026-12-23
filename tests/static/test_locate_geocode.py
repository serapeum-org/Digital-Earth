"""Tests for PAR-H1 — geocoded place basemap (``Map.locate``) and the geopy extra guard."""

import matplotlib

matplotlib.use("Agg")

import pytest

from digitalearth.base import geocode
from digitalearth.static import Map

# A fixed Paris-ish lon/lat bounding box, so tests never hit the network.
_PARIS = (2.22, 48.81, 2.47, 48.90)


@pytest.fixture
def no_network(monkeypatch):
    """Replace the real geocoder with one returning a fixed Paris box."""
    monkeypatch.setattr(geocode, "geocode_bbox", lambda place, **kw: _PARIS)
    # locate() imported the name into decoration's namespace, so patch it there too.
    monkeypatch.setattr(
        "digitalearth.static.builders.decoration.geocode_bbox",
        lambda place, **kw: _PARIS,
    )


class TestLocate:
    """Tests for the locate() place-framing builder (geocoder mocked)."""

    def test_frames_on_the_place_geographic(self, no_network):
        """On a lon/lat map the frame matches the geocoded box (plus the default margin)."""
        m = Map(crs=4326)
        m.locate("Paris, France", margin=0.0)
        west, _, east, _ = m.ax.get_xlim()[0], None, m.ax.get_xlim()[1], None
        assert abs(west - 2.22) < 0.01, west
        assert abs(east - 2.47) < 0.01, east
        m.close()

    def test_margin_pads_the_frame(self, no_network):
        """A non-zero margin widens the frame beyond the raw box."""
        m = Map(crs=4326)
        m.locate("Paris, France", margin=0.5)
        west, east = m.ax.get_xlim()
        assert west < 2.22, west
        assert east > 2.47, east
        m.close()

    def test_reprojects_to_display_crs(self, no_network):
        """On a Web-Mercator map the frame is in metres, not degrees."""
        m = Map(crs=3857)
        m.locate("Paris, France", margin=0.0)
        west, east = m.ax.get_xlim()
        assert abs(west) > 1000.0, west
        assert abs(east) > 1000.0, east
        m.close()

    def test_returns_self(self, no_network):
        """locate() returns the map for chaining."""
        m = Map(crs=4326)
        assert m.locate("Paris, France") is m
        m.close()

    def test_reprojects_to_a_conic_crs(self, no_network):
        """On a conic CRS the box is reprojected via all four corners (not just two)."""
        crs = "+proj=lcc +lat_1=44 +lat_2=49 +lat_0=46 +lon_0=3 +datum=WGS84 +units=m +no_defs"
        m = Map(crs=crs)
        m.locate("Paris, France", margin=0.0)
        west, east = m.ax.get_xlim()
        south, north = m.ax.get_ylim()
        # a sane projected frame near the LCC origin: metre-scale, west<east, south<north
        assert west < east, (west, east)
        assert south < north, (south, north)
        assert abs(west) < 5.0e6, west
        assert abs(east) < 5.0e6, east
        m.close()

    def test_basemap_true_adds_a_layer(self, no_network, monkeypatch):
        """basemap=True adds a basemap layer (basemap drawing itself stubbed to avoid fetching tiles)."""
        added = []
        monkeypatch.setattr(
            Map, "basemap", lambda self, *a, **k: added.append((a, k)) or self
        )
        m = Map(crs=3857)
        m.locate("Paris, France", basemap=True)
        assert added, "basemap=True should call basemap()"
        assert added[0][0] == (None,), (
            "basemap=True should pass the default provider (None)"
        )
        m.close()

    def test_basemap_provider_is_forwarded(self, no_network, monkeypatch):
        """A provider value for basemap= is forwarded to basemap() verbatim."""
        added = []
        monkeypatch.setattr(
            Map, "basemap", lambda self, *a, **k: added.append((a, k)) or self
        )
        m = Map(crs=3857)
        m.locate("Paris, France", basemap="OSM")
        assert added, "a provider value should call basemap()"
        assert added[0][0] == ("OSM",), added
        m.close()


class TestGeopyGuard:
    """Tests for the actionable ImportError when the geocode extra is absent."""

    def test_missing_geopy_names_the_extra(self):
        """geopy is not installed in the dev env, so geocode_bbox raises a clear, extra-naming ImportError."""
        with pytest.raises(ImportError, match=r"digitalearth\[geocode\]"):
            geocode.geocode_bbox("Paris, France")


class _FakeLocation:
    """A stand-in geopy Location carrying only the raw boundingbox geocode_bbox reads."""

    def __init__(self, bbox):
        self.raw = {"boundingbox": bbox}


class _FakeNominatim:
    """A stand-in Nominatim whose geocode returns a fixed location (or None), with no network."""

    def __init__(self, location):
        self._location = location

    def __call__(
        self, *args, **kwargs
    ):  # the geocoder is instantiated with user_agent=
        return self

    def geocode(self, place):
        return self._location


class TestGeocodeBbox:
    """Tests for geocode_bbox's parsing, with geopy stubbed (no network, no extra)."""

    def test_parses_boundingbox_to_west_south_east_north(self, monkeypatch):
        """A Nominatim [south, north, west, east] box becomes (west, south, east, north)."""
        loc = _FakeLocation(["48.81", "48.90", "2.22", "2.47"])
        monkeypatch.setattr(geocode, "_require_geopy", lambda: _FakeNominatim(loc))
        assert geocode.geocode_bbox("Paris, France") == (2.22, 48.81, 2.47, 48.90)

    def test_no_result_raises_value_error(self, monkeypatch):
        """A place the service cannot find raises a clear ValueError."""
        monkeypatch.setattr(geocode, "_require_geopy", lambda: _FakeNominatim(None))
        with pytest.raises(ValueError, match="no place found"):
            geocode.geocode_bbox("Atlantis, Nowhere")
