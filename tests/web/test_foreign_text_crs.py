"""The web tier reprojects a foreign text's recorded crs to EPSG:4326 (#878, review R1-M1).

A text carried from another tier records lon/lat in its own crs; the web tier draws a GeoJSON point, which is
always EPSG:4326, so ``draw_text`` must reproject from the recorded crs rather than assume lon/lat. Runs in the
web env (needs the MapLibre layer API for ``draw_text``).
"""

import pytest

pytest.importorskip("maplibre")  # the web tier engine; skip in envs without it

from pyramids.feature.geometry import reproject_coordinates  # noqa: E402

from digitalearth.static import Map  # noqa: E402
from digitalearth.web import WebMap  # noqa: E402
from digitalearth.web.decoration.decoration import draw_text  # noqa: E402
from digitalearth.web.render.renderer import hydrate_foreign_props  # noqa: E402


def _web_drawn_text_point(source):
    """Hydrate a foreign text figure (as from_figure does) and return its drawn web coordinates."""
    figure = hydrate_foreign_props(source.figure_spec)
    layer = list(figure.layers)[0]
    drawn = draw_text(WebMap(crs=4326), None, layer)
    return drawn.source_spec["data"]["geometry"]["coordinates"]


def test_draw_text_reprojects_a_foreign_crs_to_wgs84():
    """A static text recorded in EPSG:3857 is drawn at its EPSG:4326 point on the web tier."""
    (x,), (y,) = reproject_coordinates([5.0], [52.0], from_crs=4326, to_crs=3857)
    source = Map(crs=4326)
    source.text(x, y, "Utrecht", crs=3857)
    lon, lat = _web_drawn_text_point(source)
    assert abs(lon - 5.0) < 1e-4, lon
    assert abs(lat - 52.0) < 1e-4, lat


def test_draw_text_leaves_a_wgs84_point_unmoved():
    """A text already in EPSG:4326 (the same-tier case) is placed as-is — reprojection is a no-op."""
    source = Map(crs=4326)
    source.text(5.0, 52.0, "Utrecht")
    lon, lat = _web_drawn_text_point(source)
    assert lon == 5.0, lon
    assert lat == 52.0, lat
