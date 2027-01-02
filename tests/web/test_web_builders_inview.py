"""A look at a part of a Zarr store leaves the map's records of extent as they were.

In a notebook the map sends the part of a store that is in view each time the viewer comes to rest. The part
is drawn by the drawer of a whole raster, which notes where its picture stands. The map keeps two records of
that: the extent it frames on, and what has been noted for a layer being built and is not yet filed under its
id. The look put the first back and left the second, so the next layer added was filed with the part the
viewer had looked at as well as its own data, and the map framed that part once the store was removed.

Both records are now put back. The second test pins the first of them, with a part that runs past the edge of
the store: a part inside the extent the map already frames cannot move it.
"""

import pytest

pytest.importorskip("maplibre")

import geopandas as gpd  # noqa: E402
from shapely.geometry import Point  # noqa: E402

from digitalearth.web import WebMap  # noqa: E402

#: A store of twelve months of sea-surface temperature, over the whole world.
STORE = "examples/data/sea_surface_temperature.zarr"

#: The extent the store's layer frames: the world, as the store counts its longitudes.
WORLD = [-181.0, -89.0, 179.0, 89.0]

#: A part of the North Atlantic, far from the points below, and the zoom it is looked at.
ATLANTIC = (-40.0, 30.0, -30.0, 40.0)
ZOOM = 5

#: A part of the Pacific with the date line in the middle of it.
DATE_LINE = (170.0, 0.0, 190.0, 10.0)

#: The box around the two points of `_points()`.
NEAR_BOX = [0.0, 0.0, 1.0, 1.0]


def _points() -> gpd.GeoDataFrame:
    """Return two points, at the origin and a degree north-east of it.

    Returns:
        A GeoDataFrame in EPSG:4326.
    """
    return gpd.GeoDataFrame(
        {"pop": [1.0, 2.0]},
        geometry=[Point(0.0, 0.0), Point(1.0, 1.0)],
        crs=4326,
    )


def _looked_at(
    web_map: WebMap, bounds: tuple[float, float, float, float], zoom: float
) -> list[tuple]:
    """Show a map, let its viewer look somewhere, and return what Python answers with.

    Args:
        web_map: The map to show.
        bounds: The west, south, east and north of what the viewer sees, in degrees.
        zoom: The zoom the viewer is at.

    Returns:
        The calls sent to the page, each as its name and its arguments.
    """
    widget = web_map.render()
    sent: list[tuple] = []
    widget.add_call = lambda name, *args: sent.append((name, args))
    west, south, east, north = bounds
    widget.view_state = {
        "center": {"lng": (west + east) / 2, "lat": (south + north) / 2},
        "zoom": zoom,
        "bounds": {
            "_sw": {"lng": west, "lat": south},
            "_ne": {"lng": east, "lat": north},
        },
    }
    return sent


class TestALookAtAPartOfAStore:
    """`_show_part` draws the part in view and puts both records of extent back."""

    def test_the_next_layer_is_filed_with_its_own_extent_only(self):
        """A layer added after a look frames its own data once the store is removed.

        Test scenario:
            The viewer looks at the North Atlantic, which sends one picture of that part. Two points at the
            origin are added next, and the store is removed. Before the fix the part in view stayed noted
            and was filed under the points, so the map then framed `[-43.0, 0.0, 1.0, 43.0]`: the points,
            and the part the viewer had seen.
        """
        web_map = WebMap().zarr(STORE, "sst", band=1, name="sea")
        sent = _looked_at(web_map, ATLANTIC, ZOOM)
        assert [name for name, _ in sent] == ["showImage"], (
            f"the look sent {sent}, not the one picture of the part in view"
        )
        web_map.points(_points(), name="near")
        assert web_map._data_bounds == WORLD, (
            f"the store and the points together frame {web_map._data_bounds}"
        )
        left = web_map.remove_layer("sea")._data_bounds
        assert left == NEAR_BOX, (
            f"the points alone frame {left}, so the part in view was filed with them"
        )

    def test_a_look_past_the_edge_of_the_store_leaves_the_frame_alone(self):
        """The map still opens on the whole store after a look across the date line.

        Test scenario:
            The store goes round the world, so the part in view at the date line is one picture that runs
            past the store's western edge, from 195 W to 165 W. Were the frame not put back after it is
            drawn, the map would open on `[-195.0, -89.0, 179.0, 89.0]` the next time.
        """
        web_map = WebMap().zarr(STORE, "sst", band=1, name="sea")
        sent = _looked_at(web_map, DATE_LINE, ZOOM)
        assert len(sent) == 1, f"the look sent {len(sent)} pictures, not one"
        west = sent[0][1][2][0][0]
        assert west < WORLD[0], f"the part starts at {west}, inside the store's edge"
        assert web_map._data_bounds == WORLD, (
            f"the look moved the frame to {web_map._data_bounds}"
        )
