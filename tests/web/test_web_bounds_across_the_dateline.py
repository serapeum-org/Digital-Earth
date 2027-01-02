"""A frame `set_bounds` accepts can always be described.

`set_bounds((170, -20, -170, 20))` frames a box across the 180th meridian: west is greater than east, which
MapLibre reads as crossing it. The call stored the four numbers as given, and the map's viewport then built a
`Bounds` from them, which needs west at or below east. So `figure_spec` raised, and with it `set_visible` and
every builder called afterwards. A non-finite edge and a south above north were stored the same way.

The viewport now records such a box with its eastern edge counted past 180 degrees, `(170, -20, 190, 20)`,
which is how the map already records data that lies around the date line. A box that cannot be described at
all is refused by `set_bounds`, and the frame the map had stays.
"""

import pytest

pytest.importorskip("maplibre")

import geopandas as gpd  # noqa: E402
from shapely.geometry import Point  # noqa: E402

from digitalearth.web import WebMap  # noqa: E402

#: A box across the 180th meridian, as `set_bounds` takes it: west is greater than east.
ACROSS = (170.0, -20.0, -170.0, 20.0)

#: The same box with its eastern edge counted past 180 degrees.
ACROSS_COUNTED_ON = [170.0, -20.0, 190.0, 20.0]


def _points() -> gpd.GeoDataFrame:
    """Return two points near Fiji.

    Returns:
        A GeoDataFrame in EPSG:4326.
    """
    return gpd.GeoDataFrame(
        {"pop": [1.0, 2.0]},
        geometry=[Point(178.0, -17.0), Point(179.0, -16.0)],
        crs=4326,
    )


class TestWhatSetBoundsAlreadyDid:
    """The frames and the refusals that worked are unchanged."""

    def test_an_ordered_box_is_stored_and_described_as_given(self):
        """West below east needs no reading at all."""
        web_map = WebMap().set_bounds((3.0, 50.0, 7.0, 54.0))
        assert web_map._map_view()["bounds"] == [3.0, 50.0, 7.0, 54.0]
        assert web_map.viewport.bounds.as_bbox() == [3.0, 50.0, 7.0, 54.0]

    def test_a_box_across_the_meridian_reaches_the_page_as_given(self):
        """MapLibre reads west greater than east itself, so the page gets the caller's numbers."""
        web_map = WebMap().set_bounds(ACROSS)
        assert web_map._map_view()["bounds"] == list(ACROSS)
        view = web_map.to_deck_spec()["initialViewState"]
        assert abs(view["longitude"]) == pytest.approx(180.0)

    def test_a_fraction_padding_still_refuses_a_box_across_the_meridian(self):
        """A fraction of a span that wraps has no meaning, and is refused in the same words."""
        web_map = WebMap()
        with pytest.raises(ValueError, match="xmin <= xmax"):
            web_map.set_bounds(ACROSS, padding=0.1)

    def test_a_wrong_count_is_refused_in_the_same_words(self):
        """Three numbers are not a box."""
        web_map = WebMap()
        with pytest.raises(
            ValueError, match=r"takes \(west, south, east, north\); got 3"
        ):
            web_map.set_bounds((1.0, 2.0, 3.0))

    def test_a_point_is_a_box_with_no_size(self):
        """West equal to east is not a crossing."""
        assert WebMap().set_bounds((5, 5, 5, 5)).viewport.bounds.as_bbox() == [5.0] * 4


class TestABoxAcrossTheMeridian:
    """The map stays usable after it is framed across the 180th meridian."""

    def test_the_viewport_counts_the_eastern_edge_past_180(self):
        """The description holds the box with west below east.

        Test scenario:
            Before the fix reading `viewport` raised `Bounds needs xmin <= xmax; got xmin=170.0,
            xmax=-170.0`.
        """
        assert (
            WebMap().set_bounds(ACROSS).viewport.bounds.as_bbox() == ACROSS_COUNTED_ON
        )

    def test_the_figure_the_layer_verbs_and_the_next_builder_work(self):
        """Everything that reads the description goes on working.

        Test scenario:
            Before the fix `figure_spec`, `set_visible` and `text` each raised the same `Bounds` refusal.
        """
        web_map = WebMap().points(_points(), name="fiji").set_bounds(ACROSS)
        assert web_map.figure_spec.panels[0].view.bounds.as_bbox() == ACROSS_COUNTED_ON
        web_map.set_visible("fiji", False).text(179.0, -17.0, "Suva", name="suva")
        assert web_map.layer_ids == ["fiji", "suva"]

    def test_the_frame_survives_a_round_trip(self):
        """A map drawn from the figure frames the same box, and opens centred on the meridian."""
        first = WebMap().points(_points(), name="fiji").set_bounds(ACROSS)
        again = WebMap.from_figure(first.figure_spec)
        assert again.viewport.bounds.as_bbox() == ACROSS_COUNTED_ON
        opened = again.to_deck_spec()["initialViewState"]
        asked = first.to_deck_spec()["initialViewState"]
        assert abs(opened["longitude"]) == pytest.approx(abs(asked["longitude"]))
        assert opened["zoom"] == pytest.approx(asked["zoom"])

    def test_edges_a_whole_turn_apart_are_the_last_box_taken(self):
        """A west exactly 360 degrees past east is still a box; the refusal starts beyond it.

        Test scenario:
            From 180 E over the meridian to 180 W is a box with no width. The page gets the numbers as
            given, and the viewport counts the eastern edge on to 180.
        """
        web_map = WebMap().set_bounds((180.0, -10.0, -180.0, 10.0))
        assert web_map._map_view()["bounds"] == [180.0, -10.0, -180.0, 10.0], (
            f"the page should get the box as given, got {web_map._map_view()['bounds']}"
        )
        assert web_map.viewport.bounds.as_bbox() == [180.0, -10.0, 180.0, 10.0], (
            f"the viewport should count east on to 180, got {web_map.viewport.bounds.as_bbox()}"
        )


class TestABoxThatCannotBeDescribed:
    """`set_bounds` refuses it, and the map keeps the frame it had."""

    @pytest.mark.parametrize(
        "asked, said",
        [
            ((float("nan"), 0.0, 1.0, 1.0), "four finite numbers"),
            ((0.0, 0.0, float("inf"), 1.0), "four finite numbers"),
            ((0.0, 10.0, 5.0, -10.0), "south below north"),
            ((500.0, 0.0, 10.0, 5.0), "at most 360 degrees apart"),
        ],
    )
    def test_it_is_refused_at_the_call(self, asked, said):
        """The refusal names `set_bounds` and what is wrong with the box.

        Test scenario:
            Before the fix each of these was stored, and the map's `figure_spec` raised from then on.
        """
        web_map = (
            WebMap().points(_points(), name="fiji").set_bounds((3.0, 50.0, 7.0, 54.0))
        )
        with pytest.raises(ValueError, match=said) as refusal:
            web_map.set_bounds(asked)
        assert str(refusal.value).startswith("set_bounds(bounds=...)")
        assert web_map._map_view()["bounds"] == [3.0, 50.0, 7.0, 54.0]
        assert web_map.figure_spec.panels[0].view.bounds.as_bbox() == [
            3.0,
            50.0,
            7.0,
            54.0,
        ]
