"""Tracks, their arrows, hatched areas and labels chosen by priority."""

import numpy as np
import pytest

hv = pytest.importorskip("holoviews")
gpd = pytest.importorskip("geopandas")

from bokeh.models import HoverTool, IndexFilter, Scatter  # noqa: E402
from pyramids.feature import FeatureCollection  # noqa: E402

from digitalearth.interactive import InteractiveMap  # noqa: E402


@pytest.fixture
def ships():
    """Two ships whose rows are mixed and out of order, and one seen only once."""
    return FeatureCollection(
        gpd.GeoDataFrame(
            {
                "ship": ["a", "b", "a", "b", "a", "c"],
                "seen": [3, 1, 1, 2, 2, 1],
                "speed": [30.0, 7.0, 10.0, 8.0, 20.0, 1.0],
                "course": [90.0, 0.0, 0.0, 180.0, 0.0, 0.0],
            },
            geometry=gpd.points_from_xy([2, 5, 0, 5, 1, 9], [1, 0, 0, 1, 1, 9]),
            crs=3857,
        )
    )


def _drawn(interactive_map):
    """Return the steps' data and the arrow heads of the drawn map."""
    figure = hv.render(interactive_map.render())
    heads = [r for r in figure.renderers if isinstance(r.glyph, Scatter)]
    steps = next(r for r in figure.renderers if not isinstance(r.glyph, Scatter))
    return steps, heads


class TestTracks:
    """`tracks` joins the positions of each track."""

    def test_the_positions_are_joined_in_the_order_of_time(self, ships):
        """Per track; the ship seen once has no step."""
        layer = InteractiveMap().tracks(ships, "ship", time="seen").layers[0]
        ends = layer.dframe()[["x0", "y0", "x1", "y1"]].to_numpy().tolist()
        assert ends == [[0, 0, 1, 1], [1, 1, 2, 1], [5, 0, 5, 1]]

    def test_without_a_time_the_rows_say_the_order(self, ships):
        """The ship's first row is its first position."""
        layer = InteractiveMap().tracks(ships, "ship").layers[0]
        assert layer.dframe()[["x0", "x1"]].to_numpy().tolist() == [
            [2, 0],
            [0, 1],
            [5, 5],
        ]

    def test_a_step_has_the_colour_of_where_it_leads(self, ships):
        """With a colour bar, and only what was named in the tooltip."""
        m = InteractiveMap().tracks(ships, "ship", time="seen", color="speed")
        assert m.layers[0].dimension_values("speed").tolist() == [20.0, 30.0, 8.0]
        figure = hv.render(m.render())
        hover = [t for t in figure.toolbar.tools if isinstance(t, HoverTool)]
        assert [label for label, _ in hover[0].tooltips] == ["ship", "seen", "speed"]

    def test_a_time_reads_as_a_date(self, ships):
        """And not as the milliseconds the page gets."""
        ships["seen"] = gpd.pd.to_datetime(ships["seen"], unit="D")
        figure = hv.render(InteractiveMap().tracks(ships, "ship", time="seen").render())
        hover = next(t for t in figure.toolbar.tools if isinstance(t, HoverTool))
        assert dict(hover.tooltips)["seen"] == "@{seen}{%F %T}"
        assert hover.formatters == {"@{seen}": "datetime"}

    @pytest.mark.parametrize("arrows, rows", [("end", [1, 2]), ("all", [0, 1, 2])])
    def test_an_arrow_points_along_its_step(self, ships, arrows, rows):
        """North-east, east and north."""
        m = InteractiveMap().tracks(ships, "ship", time="seen", arrows=arrows)
        steps, (heads,) = _drawn(m)
        assert isinstance(heads.view.filter, IndexFilter)
        assert list(heads.view.filter.indices) == rows
        clockwise = -np.degrees(steps.data_source.data["track_angle"])
        assert clockwise == pytest.approx([45, 90, 0])

    def test_a_given_heading_is_used(self, ships):
        """Of the position the step leads to."""
        m = InteractiveMap().tracks(ships, "ship", time="seen", heading="course")
        steps, _ = _drawn(m)
        assert -np.degrees(steps.data_source.data["track_angle"]) == pytest.approx(
            [0, 90, 180]
        )

    def test_the_arrows_can_be_left_out_and_follow_the_layer(self, ships):
        """Hidden with it."""
        assert _drawn(InteractiveMap().tracks(ships, "ship", arrows="none"))[1] == []
        m = InteractiveMap().tracks(ships, "ship", name="ships")
        m.set_visible("ships", False)
        _, (heads,) = _drawn(m)
        assert heads.visible is False

    def test_drawing_again_adds_no_second_arrow(self, ships):
        """And the caller's hook still runs."""
        ran = []
        m = InteractiveMap().tracks(
            ships, "ship", hooks=[lambda plot, el: ran.append(1)]
        )
        plot = hv.renderer("bokeh").get_plot(m.render())
        for hook in plot.hooks:
            hook(plot, None)
        assert ran
        assert sum(isinstance(r.glyph, Scatter) for r in plot.state.renderers) == 1

    def test_the_positions_are_reprojected(self, ships):
        """Degrees do not become metres."""
        ships = ships.set_crs(4326, allow_override=True)
        layer = InteractiveMap().tracks(ships, "ship", time="seen").layers[0]
        assert layer.dimension_values("x1")[0] == pytest.approx(111319.5, abs=1)

    def test_what_makes_no_track_is_refused(self, ships):
        """A column that is not there, an unknown word, and single positions."""
        m = InteractiveMap()
        with pytest.raises(KeyError, match="ship"):
            m.tracks(ships, "vessel")
        with pytest.raises(ValueError, match="arrows="):
            m.tracks(ships, "ship", arrows="start")
        alone = ships.iloc[[0, 1]]
        with pytest.raises(ValueError, match="two positions"):
            m.tracks(alone, "ship")


class TestMeasuredMotion:
    """`speed_unit` measures each step's speed and heading from its positions and times."""

    @pytest.fixture
    def square(self):
        """One ship, an hour between the four corners of a degree square."""
        return FeatureCollection(
            gpd.GeoDataFrame(
                {
                    "ship": ["A"] * 4,
                    "seen": gpd.pd.date_range("2026-01-01", periods=4, freq="h"),
                },
                geometry=gpd.points_from_xy([0.0, 1.0, 1.0, 0.0], [0.0, 0.0, 1.0, 1.0]),
                crs=4326,
            )
        )

    def test_the_speed_and_heading_are_measured_and_shown(self, square):
        """km/h from the square's sides, and both go in the tooltip; `color="speed"` draws."""
        m = InteractiveMap().tracks(
            square, "ship", time="seen", speed_unit="km/h", color="speed"
        )
        layer = m.layers[0]
        assert layer.dimension_values("speed").round(1).tolist() == [
            111.3,
            110.6,
            111.3,
        ]
        assert layer.dimension_values("heading").round(1).tolist() == [90.0, 0.0, 270.0]
        figure = hv.render(m.render())
        hover = next(t for t in figure.toolbar.tools if isinstance(t, HoverTool))
        labels = [label for label, _ in hover.tooltips]
        assert "speed" in labels
        assert "heading" in labels

    def test_the_same_square_in_knots(self, square):
        """The nautical mile reads the same distances as knots."""
        layer = (
            InteractiveMap()
            .tracks(square, "ship", time="seen", speed_unit="kn")
            .layers[0]
        )
        assert layer.dimension_values("speed").round(1).tolist() == [60.1, 59.7, 60.1]

    def test_without_a_time_it_is_refused(self, square):
        """The speed needs how long each step took."""
        drawn = InteractiveMap()
        with pytest.raises(ValueError, match="time"):
            drawn.tracks(square, "ship", speed_unit="km/h")

    def test_an_unknown_unit_is_refused(self, square):
        """By name."""
        drawn = InteractiveMap()
        with pytest.raises(ValueError, match="furlong"):
            drawn.tracks(square, "ship", time="seen", speed_unit="furlong/h")

    def test_its_own_speed_column_is_not_overwritten(self, ships):
        """Measured and given values are never mixed: the fixture already has `speed`."""
        drawn = InteractiveMap()
        with pytest.raises(ValueError, match="speed"):
            drawn.tracks(ships, "ship", time="seen", speed_unit="km/h")

    def test_two_positions_at_the_same_time_have_no_speed(self):
        """`nan`, never an infinite speed; the heading is still defined."""
        fc = FeatureCollection(
            gpd.GeoDataFrame(
                {"ship": ["A", "A"], "seen": gpd.pd.to_datetime(["2026-01-01"] * 2)},
                geometry=gpd.points_from_xy([0.0, 1.0], [0.0, 0.0]),
                crs=4326,
            )
        )
        layer = (
            InteractiveMap()
            .tracks(fc, "ship", time="seen", speed_unit="km/h")
            .layers[0]
        )
        assert np.isnan(layer.dimension_values("speed")).all()
        assert np.isfinite(layer.dimension_values("heading")).all()

    def test_a_stopped_ship_keeps_its_last_heading(self):
        """The stop reuses the last step that moved, so its arrow points east, not north."""
        fc = FeatureCollection(
            gpd.GeoDataFrame(
                {
                    "ship": ["A"] * 3,
                    "seen": gpd.pd.date_range("2026-01-01", periods=3, freq="h"),
                },
                geometry=gpd.points_from_xy([0.0, 1.0, 1.0], [0.0, 0.0, 0.0]),
                crs=4326,
            )
        )
        m = InteractiveMap().tracks(fc, "ship", time="seen")
        steps, (heads,) = _drawn(m)
        rows = list(heads.view.filter.indices)
        angles = -np.degrees(steps.data_source.data["track_angle"])
        assert [round(float(angles[r])) for r in rows] == [90]

    def test_a_track_that_never_moved_has_no_arrow(self):
        """Every step is a stop, so there is nothing to point."""
        fc = FeatureCollection(
            gpd.GeoDataFrame(
                {
                    "ship": ["A"] * 3,
                    "seen": gpd.pd.date_range("2026-01-01", periods=3, freq="h"),
                },
                geometry=gpd.points_from_xy([3.0, 3.0, 3.0], [3.0, 3.0, 3.0]),
                crs=4326,
            )
        )
        m = InteractiveMap().tracks(fc, "ship", time="seen", arrows="all")
        _, (heads,) = _drawn(m)
        assert list(heads.view.filter.indices) == []


class TestHatches:
    """Polygons take Bokeh's hatching."""

    @pytest.fixture
    def zones(self):
        """Two squares."""
        frame = gpd.GeoDataFrame(
            {"kind": ["a", "b"]}, geometry=gpd.points_from_xy([0, 9], [0, 0]), crs=3857
        )
        return FeatureCollection(frame.set_geometry(frame.buffer(2)))

    def test_the_polygons_are_hatched(self, zones):
        """Beside their fill, and beside a category's colours."""
        opts = {"hatch_pattern": "/", "hatch_color": "red", "hatch_scale": 9}
        plain = InteractiveMap().polygons(zones, **opts)
        classed = InteractiveMap().choropleth(
            zones, "kind", scheme="categorical", **opts
        )
        for m in (plain, classed):
            glyph = hv.render(m.render()).renderers[0].glyph
            assert (glyph.hatch_pattern, glyph.hatch_scale) == ("/", 9)

    def test_it_is_part_of_the_layers_description(self, zones):
        """So a stored figure has it."""
        (layer,) = (
            InteractiveMap().polygons(zones, hatch_pattern="x").figure_spec.layers
        )
        assert layer.symbology.props["opts"]["hatch_pattern"] == "x"

    def test_what_has_no_area_is_refused(self, ships):
        """A marker, for one."""
        m = InteractiveMap()
        with pytest.raises(ValueError, match="fills an area"):
            m.points(ships, hatch_pattern="/")


class TestLabelPriority:
    """`labels(priority=)` draws the labels that fit."""

    @pytest.fixture
    def towns(self):
        """Forty towns on a line, the last the largest."""
        n = 40
        return FeatureCollection(
            gpd.GeoDataFrame(
                {"town": [f"Town number {i}" for i in range(n)], "pop": range(n)},
                geometry=gpd.points_from_xy(np.arange(n) * 10.0, np.zeros(n)),
                crs=3857,
            )
        )

    def test_the_largest_are_drawn_and_more_on_zooming_in(self, towns):
        """Those in sight."""
        m = InteractiveMap(width=600, height=400).labels(towns, "town", priority="pop")
        layer = m.layers[0]
        first = layer[()].dimension_values("town").tolist()
        assert first[0] == "Town number 39"
        assert len(first) < 10
        layer.streams[0].event(x_range=(0.0, 45.0), y_range=(-1.0, 1.0))
        assert set(layer[()].dimension_values("town")) == {
            f"Town number {i}" for i in range(5)
        }

    def test_without_a_priority_every_label_is_drawn(self, towns):
        """As before."""
        assert len(InteractiveMap().labels(towns, "town").layers[0]) == 40

    def test_an_unknown_priority_is_refused(self, towns):
        """By name."""
        m = InteractiveMap()
        with pytest.raises(KeyError, match="people"):
            m.labels(towns, "town", priority="people")
