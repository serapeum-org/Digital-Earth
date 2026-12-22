"""Dashed lines, arrowheads, pattern fills, and showing a layer over part of the zoom range.

`TestImages` checks the pixels and needs no engine; the rest `importorskip` maplibre.
"""

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import LineString, Point, Polygon

from digitalearth.web import WebMap
from digitalearth.web.render.images import PATTERNS, arrow_image, pattern_image


class TestImages:
    """The pixels handed to the page."""

    def test_the_arrow_points_right_and_is_symmetric(self):
        """A line's own direction is to the right, so the tip is on that side."""
        field = arrow_image("a").pixels[..., 3].astype(int)
        inside = field > 191
        assert (field == field[::-1]).all()
        assert inside[:, 9].sum() > inside[:, 20].sum() > 0, inside.sum(axis=0)

    @pytest.mark.parametrize("pattern", PATTERNS)
    def test_a_tile_has_marks_and_gaps_in_the_colour(self, pattern):
        """A fill with no gap is not a pattern."""
        pixels = pattern_image("p", pattern, "#336699").pixels
        assert tuple(pixels[0, 0, :3]) == (0x33, 0x66, 0x99)
        assert (pixels[..., 3].min(), pixels[..., 3].max()) == (0, 255)

    @pytest.mark.parametrize("pattern", PATTERNS)
    def test_a_tile_repeats_without_a_seam(self, pattern):
        """The step across the join is no bigger than a step inside the tile."""
        alpha = np.tile(
            pattern_image("p", pattern, "red").pixels[..., 3].astype(int), (2, 2)
        )
        side = alpha.shape[0] // 2
        for steps in (np.abs(np.diff(alpha, axis=0)), np.abs(np.diff(alpha, axis=1)).T):
            assert steps[side - 1].max() <= np.delete(steps, side - 1, axis=0).max()

    def test_an_unknown_pattern_is_refused(self):
        """The three that exist are listed."""
        with pytest.raises(ValueError, match="stripes"):
            pattern_image("p", "waves", "red")


@pytest.fixture
def roads():
    """Return two lines with a value."""
    pytest.importorskip("maplibre", reason="the web tier needs the web environment")
    return gpd.GeoDataFrame(
        {"v": [1.0, 2.0]},
        geometry=[LineString([(0, 0), (1, 1)]), LineString([(1, 0), (2, 1)])],
        crs=4326,
    )


@pytest.fixture
def zones(roads):
    """Return one polygon."""
    return gpd.GeoDataFrame(
        {"v": [1.0]}, geometry=[Polygon([(0, 0), (1, 0), (1, 1)])], crs=4326
    )


def _calls(web_map, name):
    """Return the arguments of every recorded call of one name."""
    return [a for method, a in web_map.render().to_dict()["calls"] if method == name]


class TestDash:
    """`lines(dash=)` in multiples of the line's width."""

    def test_the_lengths_reach_the_paint(self, roads):
        """Drawn, then left blank."""
        ((layer, _),) = _calls(WebMap().lines(roads, dash=(4, 2)), "addLayer")
        assert layer["paint"]["line-dasharray"] == [4.0, 2.0]

    def test_a_plain_line_records_none(self, roads):
        """A map that asks for nothing is described as it was."""
        web_map = WebMap().lines(roads, name="r")
        assert "line-dasharray" not in web_map.get_layer("r").symbology.props["paint"]

    @pytest.mark.parametrize(
        "dash", [(4,), (), (0, 0), (-1, 2), 3, ("a", 1), (1, float("nan"))]
    )
    def test_lengths_that_draw_no_dash_are_refused(self, roads, dash):
        """MapLibre would draw a solid line, or none."""
        web_map = WebMap()
        with pytest.raises(ValueError, match="dash="):
            web_map.lines(roads, dash=dash)


class TestArrows:
    """`lines(arrows=True)` repeats an arrowhead along each line."""

    def test_the_arrowheads_follow_the_line_in_its_colour(self, roads):
        """A second layer over the same source, given its image first."""
        web_map = WebMap().lines(roads, column="v", arrows=True, name="r")
        ((image_id, image, options),) = _calls(web_map, "addImage")
        (line, _), (arrow, _) = _calls(web_map, "addLayer")
        assert options == {"sdf": True}
        assert len(image["data"]) == image["width"] * image["height"] * 4
        assert (arrow["id"], arrow["source"]) == ("r-arrows", line["source"])
        assert arrow["layout"]["icon-image"] == image_id
        assert arrow["layout"]["symbol-placement"] == "line"
        assert arrow["paint"]["icon-color"] == line["paint"]["line-color"]

    def test_the_arrowheads_hide_filter_and_leave_with_the_line(self, roads):
        """They belong to the line's description."""
        web_map = (
            WebMap()
            .lines(roads, arrows=True, name="r")
            .filter("r", ["==", ["get", "v"], 1])
        )
        arrow = _calls(web_map, "addLayer")[1][0]
        assert arrow["filter"] == ["==", ["get", "v"], 1]
        hidden = _calls(web_map.set_visible("r", False), "addLayer")
        assert {layer["layout"]["visibility"] for layer, _ in hidden} == {"none"}
        assert _calls(web_map.remove_layer("r"), "addImage") == []

    def test_a_later_layer_cannot_take_the_arrowheads_id(self, roads):
        """MapLibre drops the second layer with an id, with only a console message."""
        web_map = (
            WebMap().lines(roads, arrows=True, name="r").lines(roads, name="r-arrows")
        )
        assert "r-arrows" not in web_map.layer_ids

    def test_two_layers_keep_their_own_image(self, roads):
        """An image name can be added once."""
        web_map = WebMap().lines(roads, arrows=True).lines(roads, arrows=True)
        ids = [image_id for image_id, _, _ in _calls(web_map, "addImage")]
        assert len(set(ids)) == 2, ids


class TestPatternFill:
    """`polygons(pattern=)` tiles an image over the polygon."""

    def test_the_fill_uses_the_tile(self, zones):
        """The colour is the marks' colour."""
        web_map = WebMap().polygons(zones, pattern="stripes", color="#336699", name="z")
        ((image_id, image, options),) = _calls(web_map, "addImage")
        ((layer, _),) = _calls(web_map, "addLayer")
        assert layer["paint"]["fill-pattern"] == image_id
        assert options == {"sdf": False}
        assert image["data"][:3] == [0x33, 0x66, 0x99]

    def test_the_figure_draws_it_again(self, zones):
        """The pattern is a value in the description, and the pixels are worked out from it."""
        web_map = WebMap().polygons(zones, pattern="dots", name="z")
        assert _calls(WebMap.from_figure(web_map.figure_spec), "addImage") == _calls(
            web_map, "addImage"
        )

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"pattern": "waves"}, "stripes"),
            ({"pattern": "dots", "column": "v"}, "pattern=.*column="),
            ({"pattern": "dots", "big": True}, "pattern="),
        ],
    )
    def test_a_pattern_that_cannot_be_drawn_is_refused(self, zones, kwargs, message):
        """One tile has one colour, and deck.gl's route has no tiles."""
        web_map = WebMap()
        with pytest.raises(ValueError, match=message):
            web_map.polygons(zones, **kwargs)


class TestArrowIds:
    """An arrowhead layer has an id of its own, next to its line's."""

    def test_removing_a_plain_line_leaves_another_layers_id_taken(self, roads):
        """The line drew no arrows, so the id was never its to give back."""
        points = gpd.GeoDataFrame(geometry=[Point(0, 0)], crs=4326)
        web_map = WebMap().lines(roads, name="z").points(points, name="z-arrows")
        web_map.remove_layer("z").points(points, name="z-arrows")
        assert web_map.layer_ids == ["z-arrows", "z-arrows-2"]

    def test_removing_a_line_with_arrows_frees_both(self, roads):
        """The next line of that name is not numbered."""
        web_map = WebMap().lines(roads, name="z", arrows=True).remove_layer("z")
        assert web_map.lines(roads, name="z", arrows=True).layer_ids == ["z"]


class TestZoomRange:
    """`zoom_range` shows a layer between two zoom levels."""

    def test_every_layer_of_the_drawing_is_limited(self, roads):
        """An arrowhead without its line would be left on the page."""
        web_map = WebMap().lines(roads, arrows=True, name="r").zoom_range("r", 5, 12)
        ids = [layer["id"] for layer, _ in _calls(web_map, "addLayer")]
        assert _calls(web_map, "setLayerZoomRange") == [(each, 5, 12) for each in ids]
        assert len(ids) == 2

    @pytest.mark.parametrize(
        ("limits", "drawn"),
        [
            ((5, None), [("r", 5, 24)]),
            ((None, 12), [("r", 0, 12)]),
            ((5.5, 6.5), [("r", 5.5, 6.5)]),
            ((None, None), []),
        ],
    )
    def test_an_end_left_out_is_open(self, roads, limits, drawn):
        """Calling it again replaces the range, and with neither end takes it off."""
        web_map = (
            WebMap()
            .lines(roads, name="r")
            .zoom_range("r", 1, 2)
            .zoom_range("r", *limits)
        )
        assert _calls(web_map, "setLayerZoomRange") == drawn

    def test_it_survives_a_restyle_and_a_figure(self, roads):
        """It is part of the description."""
        web_map = (
            WebMap()
            .lines(roads, name="r")
            .zoom_range("r", 5)
            .restyle("r", line_width=3)
        )
        again = WebMap.from_figure(web_map.figure_spec)
        ((layer, _),) = _calls(again, "addLayer")
        assert layer["paint"]["line-width"] == 3
        assert _calls(again, "setLayerZoomRange") == [("r", 5, 24)]

    @pytest.mark.parametrize(
        "limits", [(12, 5), (5, 5), (-1, 5), (3, 25), ("a", 5), (float("nan"), 5)]
    )
    def test_a_range_that_shows_nothing_is_refused(self, roads, limits):
        """MapLibre's levels run from 0 to 24."""
        web_map = WebMap().lines(roads, name="r")
        with pytest.raises(ValueError, match="zoom_range"):
            web_map.zoom_range("r", *limits)

    @pytest.mark.parametrize("form", ["spec", "layer"])
    def test_a_callers_own_layer_is_limited_and_not_changed(self, form):
        """The object is theirs, and taking the range off leaves the limit they built it with."""
        pytest.importorskip("maplibre", reason="the web tier needs the web environment")
        from maplibre.layer import Layer

        built = {"id": "own", "type": "background", "paint": {}, "minzoom": 2}
        mine = (
            built if form == "spec" else Layer(type="background", id="own", min_zoom=2)
        )
        web_map = WebMap().add_layer(mine, name="own").zoom_range("own", highest=9)
        assert _calls(web_map, "setLayerZoomRange") == [("own", 2, 9)]
        ((drawn, _),) = _calls(web_map.zoom_range("own"), "addLayer")
        assert (drawn["minzoom"], drawn.get("maxzoom")) == (2, None)
        assert _calls(web_map, "setLayerZoomRange") == []

    def test_an_unknown_layer_is_refused(self, roads):
        """By name, as every layer method does."""
        web_map = WebMap().lines(roads, name="r")
        with pytest.raises(KeyError, match="nope"):
            web_map.zoom_range("nope", 5)

    def test_a_deck_layer_is_refused(self, roads):
        """deck.gl draws outside MapLibre's zoom limits, so the range would be ignored."""
        points = gpd.GeoDataFrame(geometry=[Point(0, 0)], crs=4326)
        web_map = WebMap().deck_scatter(points, name="d")
        with pytest.raises(ValueError, match=r"deck\.gl"):
            web_map.zoom_range("d", 5)
