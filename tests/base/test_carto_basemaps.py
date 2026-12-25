"""CARTO's raster basemaps, which it serves with a key only (#914)."""

import pytest
from loguru import logger

from digitalearth.base.basemaps import (
    CARTO_KEY_VARIABLE,
    carto_source,
    is_carto_basemap,
    warn_of_a_missing_carto_key,
)


@pytest.fixture(autouse=True)
def _no_key(monkeypatch):
    """Start without a key, whatever the machine has."""
    monkeypatch.delenv(CARTO_KEY_VARIABLE, raising=False)


@pytest.fixture
def warned():
    """Collect what is warned of.

    Yields:
        The messages.
    """
    messages = []
    sink = logger.add(lambda message: messages.append(str(message)), level="WARNING")
    yield messages
    logger.remove(sink)


@pytest.mark.parametrize(
    ("name", "style"),
    [
        ("CartoLight", "light_all"),
        ("cartodark", "dark_all"),
        ("CartoVoyager", "rastertiles/voyager"),
        ("CartoDB.Positron", "light_all"),
        ("CartoDB.DarkMatter", "dark_all"),
        ("CartoDB.Voyager", "rastertiles/voyager"),
        ("CartoDB.PositronNoLabels", "light_nolabels"),
        ("CartoDB.VoyagerLabelsUnder", "rastertiles/voyager_labels_under"),
    ],
)
def test_a_key_gives_the_address_with_it(name, style):
    """The three basemaps, by the name every tier has and by the one of the catalog."""
    address = carto_source(name, "abc").tile_url("abc")
    assert (
        address
        == f"https://basemaps.cartocdn.com/{style}/{{z}}/{{x}}/{{y}}.png?key=abc"
    )


def test_the_key_is_read_from_the_environment(monkeypatch):
    """One given with the call comes before it."""
    monkeypatch.setenv(CARTO_KEY_VARIABLE, " held ")
    source = carto_source("CartoLight")
    assert source.tile_url().endswith("?key=held")
    assert source.tile_url("given").endswith("?key=given")


@pytest.mark.parametrize("held", [None, "", "  "])
def test_without_a_key_there_is_no_source(monkeypatch, held, warned):
    """And the message says what to set, and what needs none."""
    if held is not None:
        monkeypatch.setenv(CARTO_KEY_VARIABLE, held)
    assert carto_source("CartoLight") is None
    warn_of_a_missing_carto_key("CartoLight", None, call="WebMap.basemap()")
    (message,) = warned
    for part in ("WebMap.basemap()", CARTO_KEY_VARIABLE, "Esri.WorldGrayCanvas"):
        assert part in message


@pytest.mark.parametrize("name", ["OSM", "Esri.WorldGrayCanvas", None, 3857])
def test_another_basemap_is_no_business_of_carto(name, warned):
    """A key held for CARTO says nothing about it."""
    assert not is_carto_basemap(name)
    assert carto_source(name, "abc") is None
    warn_of_a_missing_carto_key(name, None, call="Map.basemap()")
    assert warned == []


def test_a_tier_without_the_argument_does_not_advise_it(warned):
    """The 3-D scene reads the key from the environment only."""
    warn_of_a_missing_carto_key("CartoLight", None, call="basemap()", takes_key=False)
    (message,) = warned
    assert "api_key" not in message
    assert CARTO_KEY_VARIABLE in message


def test_a_key_that_is_there_is_not_warned_of(warned):
    """The basemap is drawn as asked."""
    warn_of_a_missing_carto_key("CartoLight", "abc", call="Map.basemap()")
    assert warned == []
