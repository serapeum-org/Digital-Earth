"""A raster lies where it is on the map, however many degrees of latitude it spans.

MapLibre stretches a picture evenly between its corners, on a map where a degree of latitude gets longer toward the
poles. `test_web_export_smoke.py` looks at one in a browser.
"""

import io
from base64 import b64decode

import numpy as np
import pytest

pytest.importorskip("maplibre", reason="the web tier needs the web environment")

from PIL import Image
from pyramids.dataset import Dataset, GeoReference

from digitalearth.web import WebMap


def _band_at(lat, *, north, rows, cell_size=1.0, bands=1):
    """Return a raster whose cells are 0, and 1 in the two rows that meet at a latitude."""
    values = np.zeros((bands, rows, 8))
    meet = round((north - lat) / cell_size)
    values[:, meet - 1 : meet + 1] = 1
    return Dataset.from_array(
        values if bands > 1 else values[0],
        geo_ref=GeoReference(
            top_left_corner=(0.0, north), cell_size=cell_size, epsg=4326
        ),
        no_data_value=-9999.0,
    )


def _seen(web_map):
    """Return the brightness of each row of the picture, and the latitude MapLibre draws the row at."""
    (source,) = [
        args[1]
        for name, args in web_map.render().to_dict()["calls"]
        if name == "addSource"
    ]
    encoded = b64decode(source["url"].split(",")[1])
    shown = np.asarray(Image.open(io.BytesIO(encoded)).convert("L"))[:, 4]
    corners = np.asarray(source["coordinates"], dtype=float)
    north, south = np.arcsinh(np.tan(np.radians([corners[0, 1], corners[2, 1]])))
    middles = north - (np.arange(len(shown)) + 0.5) / len(shown) * (north - south)
    return shown.astype(float), np.degrees(np.arctan(np.sinh(middles)))


@pytest.mark.parametrize(
    "lat, north, rows", [(45, 80, 70), (-60, 10, 80), (0, 60, 120)]
)
def test_a_row_is_drawn_at_its_latitude(lat, north, rows):
    """45 degrees north was drawn at 60 in a raster that goes up to 80."""
    shown, latitudes = _seen(
        WebMap().field(_band_at(lat, north=north, rows=rows), cmap="gray")
    )
    # Two rows of a degree, however many rows of the picture they are mixed into.
    degrees = shown / 255 * -np.gradient(latitudes)
    assert np.average(latitudes, weights=degrees) == pytest.approx(lat, abs=0.2)
    assert degrees.sum() == pytest.approx(2, abs=0.2)


def test_a_composite_is_placed_the_same_way():
    """Both pictures go through one place."""
    colours = _band_at(45, north=80, rows=70, bands=3)
    shown, latitudes = _seen(WebMap().rgb_composite(colours, limits=[(0, 1)] * 3))
    assert latitudes[shown > 128].mean() == pytest.approx(45, abs=0.3)


def test_the_poles_are_left_out():
    """The map ends at 85 degrees, and has no place for what lies beyond."""
    web_map = WebMap().field(_band_at(45, north=90, rows=180), cmap="gray")
    shown, latitudes = _seen(web_map)
    assert np.abs(latitudes).max() < 85.06
    assert latitudes[shown > 128].mean() == pytest.approx(45, abs=0.3)


@pytest.mark.parametrize(
    "west, drawn", [(200, -160), (0, -360), (140, 140), (-20, -20)]
)
def test_a_raster_past_the_date_line_is_turned(west, drawn):
    """The browser draws nothing of a picture whose middle lies at 180 degrees or past it."""
    width = 360 if west == 0 else 60
    raster = Dataset.from_array(
        np.zeros((20, width)),
        geo_ref=GeoReference(top_left_corner=(west, 10.0), cell_size=1.0, epsg=4326),
        no_data_value=-9999.0,
    )
    web_map = WebMap().field(raster)
    ((_, source),) = [
        args
        for name, args in web_map.render().to_dict()["calls"]
        if name == "addSource"
    ]
    assert source["coordinates"][0][0] == pytest.approx(drawn)
    assert source["coordinates"][1][0] == pytest.approx(drawn + width)


@pytest.mark.parametrize("bands", [1, 3])
def test_a_raster_that_is_refused_leaves_the_view_alone(bands):
    """The map would open on a layer it does not have."""
    empty = np.full((bands, 10, 10), -9999.0)
    raster = Dataset.from_array(
        empty if bands > 1 else empty[0],
        geo_ref=GeoReference(top_left_corner=(0.0, 50.0), cell_size=1.0, epsg=4326),
        no_data_value=-9999.0,
    )
    web_map = WebMap()
    draw = web_map.field if bands == 1 else web_map.rgb_composite
    with pytest.raises(ValueError, match="finite"):
        draw(raster)
    assert web_map._data_bounds is None


def test_a_missing_cell_does_not_darken_its_neighbour():
    """The rows between a white cell and one without a value are clearer, and still white."""
    values = np.ones((70, 8))
    values[35:] = -9999.0
    raster = Dataset.from_array(
        values,
        geo_ref=GeoReference(top_left_corner=(0.0, 80.0), cell_size=1.0, epsg=4326),
        no_data_value=-9999.0,
    )
    web_map = WebMap().field(raster, cmap="gray", vmin=0, vmax=1)
    ((_, source),) = [
        args
        for name, args in web_map.render().to_dict()["calls"]
        if name == "addSource"
    ]
    picture = np.asarray(Image.open(io.BytesIO(b64decode(source["url"].split(",")[1]))))
    colour, opacity = picture[:, 4, 0], picture[:, 4, 3]
    assert set(opacity) - {0, 255}
    assert (colour[opacity > 0] >= 254).all()


def test_a_small_raster_is_written_as_it_is():
    """Over half a degree the two scales differ by less than a tenth of a cell."""
    shown, _ = _seen(
        WebMap().field(_band_at(52, north=52.25, rows=50, cell_size=0.01), cmap="gray")
    )
    assert len(shown) == 50
