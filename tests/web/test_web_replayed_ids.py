"""The ids a map hands out after a figure has been drawn into it.

`WebMap.from_figure` and `draw_figure` put a figure's layers in the layer tree under the ids the figure gives
them. Those ids were never issued by this map, and the allocator asked only what it had issued. So the next
unnamed layer of a kind the figure holds was handed the first number again: its data was filed under the
replayed layer's source key, and then the tree refused the second layer with that id. The replayed layer stayed
on the map, reading the new layer's data.

An id is now taken when this map issued it or when a layer in the tree holds it. The first class pins the ids
of maps made by the builders alone, which must not move.
"""

import pytest

pytest.importorskip("maplibre")

import geopandas as gpd  # noqa: E402
from shapely.geometry import LineString, Point  # noqa: E402

from digitalearth.web import WebMap  # noqa: E402


def _points(count: int = 2) -> gpd.GeoDataFrame:
    """Return point features with a numeric column.

    Args:
        count: How many points to make.

    Returns:
        A GeoDataFrame in EPSG:4326.
    """
    return gpd.GeoDataFrame(
        {"pop": [float(index) for index in range(count)]},
        geometry=[Point(float(index), float(index)) for index in range(count)],
        crs=4326,
    )


def _road() -> gpd.GeoDataFrame:
    """Return one line feature.

    Returns:
        A GeoDataFrame in EPSG:4326.
    """
    return gpd.GeoDataFrame(geometry=[LineString([(0.0, 0.0), (1.0, 1.0)])], crs=4326)


def _source_uris(web_map: WebMap) -> dict[str, str]:
    """Return the reference each source of a map's figure names.

    Args:
        web_map: The map to read.

    Returns:
        Source key to the reference's URI.
    """
    return {key: ref.uri for key, ref in web_map.figure_spec.sources.items()}


class TestIdsOfAMapTheBuildersMade:
    """The ids of a map no figure was drawn into are the ones it handed out before."""

    def test_unnamed_and_named_layers_keep_their_ids(self):
        """Each kind counts its own layers, and a name that is taken is suffixed.

        Test scenario:
            A graticule named `grid` also takes `grid-label` for its labels, so a layer asking for that
            name is given `grid-label-2`. A line without arrowheads does not take `roads-arrows`.
        """
        web_map = WebMap()
        web_map.points(_points()).points(_points()).text(4.9, 52.4, "x")
        web_map.graticule(spacing=30.0, name="grid").points(
            _points(), name="grid-label"
        )
        web_map.points(_points(), name="circle-3").points(_points())
        web_map.lines(_road(), name="roads").text(1.0, 1.0, "a", name="roads-arrows")
        assert web_map.layer_ids == [
            "grid",
            "circle-1",
            "circle-2",
            "grid-label-2",
            "circle-3",
            "circle-4",
            "roads",
            "text-1",
            "roads-arrows",
        ]

    def test_a_number_that_was_removed_is_not_handed_out_again(self):
        """A generated number is issued once in the life of a map."""
        web_map = WebMap().points(_points()).points(_points())
        web_map.remove_layer("circle-1").points(_points())
        assert web_map.layer_ids == ["circle-2", "circle-3"]

    def test_a_name_that_was_removed_is_free_again(self):
        """A caller's name goes back to the pool with its layer."""
        web_map = WebMap().points(_points(), name="wells")
        web_map.remove_layer("wells").points(_points(), name="wells")
        assert web_map.layer_ids == ["wells"]

    def test_a_layer_outside_the_tree_still_holds_its_id(self, monkeypatch):
        """A land fill is not in the layer tree, and its id is not given to another layer.

        Args:
            monkeypatch: Replaces the Natural Earth reader, so nothing is downloaded.
        """
        import cleopatra.basemap.reference as reference

        ring = [(0.0, 0.0), (1.0, 1.0), (2.0, 0.0), (0.0, 0.0)]
        monkeypatch.setattr(
            reference, "natural_earth_polygons", lambda layer, resolution: [[ring]]
        )
        web_map = WebMap().land(name="basin").land()
        web_map.text(4.9, 52.4, "x", name="basin").land()
        assert web_map.layer_ids == ["basin-2"]
        assert sorted(web_map._issued_ids) == ["basin", "basin-2", "land-1", "land-2"]


class TestIdsAfterAFigureWasDrawn:
    """A layer a figure brought holds its id like a layer a builder added."""

    def test_an_unnamed_layer_is_numbered_past_the_replayed_one(self):
        """The figure holds `circle-1`, so the next unnamed points layer is `circle-2`.

        Test scenario:
            Before the fix this call raised `a layer with id 'circle-1' is already in the tree`.
        """
        replayed = WebMap.from_figure(WebMap().points(_points()).figure_spec)
        replayed.points(_points(3))
        assert replayed.layer_ids == ["circle-1", "circle-2"]
        assert sorted(replayed._renderer.drawn) == ["circle-1", "circle-2"]

    def test_the_replayed_layer_keeps_its_own_data(self):
        """The new layer's data is filed under the new id, not over the replayed layer's.

        Test scenario:
            Before the fix the source `circle-1` named the three new points after the failed call.
        """
        replayed = WebMap.from_figure(WebMap().points(_points(2)).figure_spec)
        brought = _source_uris(replayed)
        replayed.points(_points(3))
        sources = replayed.figure_spec.sources
        assert _source_uris(replayed)["circle-1"] == brought["circle-1"]
        assert len(sources["circle-1"].open()) == 2
        assert len(sources["circle-2"].open()) == 3

    def test_a_name_the_figure_holds_is_suffixed(self):
        """A caller's name that a replayed layer already has is suffixed, as any taken name is."""
        replayed = WebMap.from_figure(
            WebMap().points(_points(), name="wells").figure_spec
        )
        replayed.points(_points(), name="wells")
        assert replayed.layer_ids == ["wells", "wells-2"]

    def test_an_id_a_drawer_would_derive_is_not_taken_from_a_replayed_layer(self):
        """A graticule's labels are drawn under `<id>-label`, so a replayed `grid-label` moves the graticule on.

        Test scenario:
            Before the fix the graticule was named `grid` and its labels were drawn under the id of the
            replayed points layer.
        """
        replayed = WebMap.from_figure(
            WebMap().points(_points(), name="grid-label").figure_spec
        )
        replayed.graticule(spacing=30.0, name="grid")
        assert replayed.layer_ids == ["grid-2", "grid-label"]

    def test_draw_figure_into_an_empty_map_reserves_the_same_way(self):
        """`draw_figure` brings layers as `from_figure` does, and their ids are held the same way."""
        web_map = WebMap()
        web_map.draw_figure(WebMap().text(4.9, 52.4, "x").figure_spec)
        web_map.text(2.35, 48.86, "y")
        assert web_map.layer_ids == ["text-1", "text-2"]
