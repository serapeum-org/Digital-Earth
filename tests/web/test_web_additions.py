"""Small layers and boxes: a WMS service, a night shade, a video, a panel, and light from where the sun is.

The whole file `importorskip`s maplibre, so it SKIPs under `-e dev` and RUNs under `-e web`.
"""

from datetime import UTC, datetime, timedelta, timezone

import pytest

pytest.importorskip("maplibre", reason="the web tier needs the web environment")

from shapely.geometry import Point, shape

from digitalearth.web import WebMap

NOON_IN_JUNE = datetime(2026, 6, 21, 12, tzinfo=UTC)
CORNERS = [[0, 1], [1, 1], [1, 0], [0, 0]]


def _source(web_map, layer_id):
    """Return the source a layer is drawn from."""
    return web_map._renderer.drawn[layer_id].source_spec


def _calls(web_map, name):
    """Return the arguments of each call of one name the page is given."""
    return [
        args for called, args in web_map.render().to_dict()["calls"] if called == name
    ]


class TestWms:
    """`wms()`."""

    def test_the_page_asks_for_each_tile_in_web_mercator(self):
        """MapLibre fills in the box."""
        m = WebMap().wms(
            "https://ows.example/wms?map=a",
            ["roads", "names"],
            parameters={"time": "2024-01-01"},
            bounds=(3, 50, 7, 54),
            name="osm",
        )
        source = _source(m, "osm")
        (template,) = source["tiles"]
        assert template.startswith("https://ows.example/wms?map=a&service=WMS&")
        for part in ("layers=roads,names", "srs=EPSG:3857", "time=2024-01-01"):
            assert part in template, template
        assert template.endswith("&bbox={bbox-epsg-3857}")
        assert source["bounds"] == [3, 50, 7, 54]

    @pytest.mark.parametrize(
        ("url", "layers", "message"),
        [
            ("ows.example/wms", "roads", "http"),
            ("https://ows.example", [], "at least one layer"),
        ],
    )
    def test_what_is_no_service_is_refused(self, url, layers, message):
        """Before a layer is added."""
        m = WebMap()
        with pytest.raises(ValueError, match=message):
            m.wms(url, layers)
        assert m.layer_ids == []


class TestNightshade:
    """`nightshade()`."""

    @pytest.mark.parametrize(
        "when",
        [
            NOON_IN_JUNE,
            datetime(2026, 6, 21, 12),
            "2026-06-21T12:00",
            NOON_IN_JUNE.astimezone(timezone(timedelta(hours=9))),
        ],
    )
    def test_it_is_dark_where_the_sun_is_not(self, when):
        """However the moment is written: at noon UTC in June the date line and the south pole are dark."""
        night = shape(
            _source(WebMap().nightshade(when, name="n"), "n")["data"]["geometry"]
        )
        assert night.is_valid
        assert night.contains(Point(179, 0))
        assert night.contains(Point(0, -89))
        assert not night.contains(Point(0, 50))
        assert not night.contains(Point(0, 89))

    def test_a_stored_figure_draws_it_again(self):
        """From the moment, not from the shape."""
        m = WebMap().nightshade(NOON_IN_JUNE, color="navy", opacity=0.2, name="n")
        again = WebMap.from_figure(
            type(m.figure_spec).from_dict(m.figure_spec.to_dict())
        )
        assert _source(again, "n") == _source(m, "n")
        assert again.set_visible("n", False)._renderer.is_visible("n") is False

    @pytest.mark.parametrize(
        ("when", "error"), [("midsummer", ValueError), (20260621, TypeError)]
    )
    def test_what_is_no_moment_is_refused(self, when, error):
        """Naming the call."""
        m = WebMap()
        with pytest.raises(error, match=r"nightshade\(\) when must be a datetime"):
            m.nightshade(when)

    @pytest.mark.parametrize(
        "options", [{"n": 3}, {"refraction": -95}, {"opacity": float("nan")}]
    )
    def test_a_shade_that_cannot_be_drawn_leaves_no_layer(self, options):
        """The map can still be written."""
        m = WebMap()
        with pytest.raises(ValueError, match=next(iter(options))):
            m.nightshade(NOON_IN_JUNE, **options)
        assert m.layer_ids == []
        assert "nightshade" not in m.to_html()


class TestVideoOverlay:
    """`video_overlay()`."""

    def test_the_page_plays_it_on_its_corners(self):
        """And the map frames itself on them."""
        m = WebMap().video_overlay("loop.mp4", CORNERS, opacity=0.5, name="radar")
        assert _source(m, "radar") == {
            "type": "video",
            "urls": ["loop.mp4"],
            "coordinates": CORNERS,
        }
        ((bounds, *_),) = _calls(m, "fitBounds")
        assert list(bounds) == [0, 0, 1, 1]

    @pytest.mark.parametrize(
        ("urls", "corners", "message"),
        [
            ([], CORNERS, "address of a video"),
            (["a.mp4", ""], CORNERS, "address of a video"),
            ("a.mp4", CORNERS[:3], r"video_overlay\(corners"),
        ],
    )
    def test_what_cannot_be_placed_or_played_is_refused(self, urls, corners, message):
        """Before a layer is added."""
        m = WebMap()
        with pytest.raises(ValueError, match=message):
            m.video_overlay(urls, corners)
        assert m.layer_ids == []

    def test_a_stored_figure_plays_it_again(self):
        """In every format it was given in, and hidden when it was."""
        m = WebMap().video_overlay(
            ["a.webm", "a.mp4"], CORNERS, name="radar", visible=False
        )
        again = WebMap.from_figure(
            type(m.figure_spec).from_dict(m.figure_spec.to_dict())
        )
        assert _source(again, "radar") == _source(m, "radar")
        assert _source(again, "radar")["urls"] == ["a.webm", "a.mp4"]
        assert again._renderer.is_visible("radar") is False


class TestPanel:
    """`panel()`."""

    def test_boxes_are_told_apart_by_name(self):
        """The same name replaces, another adds, and `None` takes off."""
        m = WebMap().set_title("Map").panel("one", name="a").panel("two", name="b")
        m.panel("<b>three</b>", name="a", position="bottom-right").panel(None, name="b")
        shown = [
            args[1]["content"]
            for args in _calls(m, "addControl")
            if args[0] == "InfoBoxControl"
        ]
        assert [text for text in shown if "Map" not in text] == ["<b>three</b>"]
        ((box,),) = [f.options["boxes"] for f in m._furniture if f.kind == "panel"]
        assert dict(box) == {
            "name": "a",
            "html": "<b>three</b>",
            "anchor": "bottom-right",
        }
        m.panel(None, name="a")
        assert not [f for f in m._furniture if f.kind == "panel"]

    def test_a_wrong_corner_is_refused(self):
        """As for every other control."""
        m = WebMap()
        with pytest.raises(ValueError, match="middle"):
            m.panel("x", position="middle")


class TestSunlight:
    """`set_light(when=)`."""

    @pytest.mark.parametrize(
        ("hour", "place", "azimuth", "polar"),
        [
            (12, (0, 0), 0, 23.4),  # overhead in the north at the June solstice
            (12, (0, 52), 180, 28.6),  # due south at noon in the Netherlands
            (6, (0, 52), 74, 71.7),  # low in the east-north-east at six
            (18, (0, 52), 286, 71.7),  # and in the west-north-west twelve hours later
        ],
    )
    def test_light_comes_from_where_the_sun_is(self, hour, place, azimuth, polar):
        """As a compass angle, and an angle from straight up."""
        m = WebMap().set_light(when=NOON_IN_JUNE.replace(hour=hour), place=place)
        ((light,),) = _calls(m, "setLight")
        _, seen_azimuth, seen_polar = light["position"]
        assert abs((seen_azimuth - azimuth + 180) % 360 - 180) < 3, light
        assert abs(seen_polar - polar) < 2, light

    def test_the_maps_center_is_the_place(self):
        """Unless one is given."""
        by_center = WebMap(center=(5, 52)).set_light(when="2026-06-21T12:00")
        by_place = WebMap().set_light(when="2026-06-21T12:00", place=(5, 52))
        assert _calls(by_center, "setLight") == _calls(by_place, "setLight")

    @pytest.mark.parametrize(
        ("options", "message"),
        [
            ({"when": NOON_IN_JUNE}, "place to see the sun from"),
            (
                {"when": NOON_IN_JUNE, "place": (0, 0), "position": [1, 2, 3]},
                "not both",
            ),
            ({"place": (0, 0)}, "needs when= too"),
            ({"when": NOON_IN_JUNE, "place": (180, 0)}, "67 degrees below the horizon"),
            ({"when": "noon", "place": (0, 0)}, r"set_light\(\) when must be"),
        ],
    )
    def test_light_without_a_sun_is_refused(self, options, message):
        """Rather than lit from below."""
        m = WebMap()
        with pytest.raises(ValueError, match=message):
            m.set_light(**options)
