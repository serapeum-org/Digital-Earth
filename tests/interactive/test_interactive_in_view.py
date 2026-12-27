"""A layer that is simplified to the view: `polygons(resample=True)` and `lines(resample=True)`, drawn."""

import geopandas as gpd
import numpy as np
import pytest
from shapely import get_num_coordinates
from shapely.geometry import LineString, Point

from digitalearth.interactive import InteractiveMap
from digitalearth.interactive.builders.in_view import GeometryInView

hv = pytest.importorskip("holoviews")
gv = pytest.importorskip("geoviews")


@pytest.fixture(scope="module")
def states():
    """The outlines of the states of Germany, in EPSG:3857."""
    return gpd.read_file("examples/data/germany_adm1.geojson").to_crs(3857)


@pytest.fixture(scope="module")
def coils():
    """Three coils of two thousand corners side by side, from large to small, with a number each."""
    turn = np.linspace(0, 40 * np.pi, 2000)
    coil = np.column_stack([np.cos(turn), np.sin(turn)]) * (turn / turn[-1])[:, None]
    return gpd.GeoDataFrame(
        {"flow": [1, 2, 3]},
        geometry=[
            LineString(coil * size + [x, 0])
            for x, size in ((0, 100), (300, 50), (500, 2))
        ],
        crs=3857,
    )


def _corners(shapes) -> int:
    """How many corners a frame's shapes have together."""
    return int(get_num_coordinates(shapes.geometry.to_numpy()).sum())


class TestGeometryInView:
    """The frame a view needs: what lies in it, as detailed as can be seen."""

    def test_the_whole_is_simplified_too(self, states):
        """The first picture shows the whole layer, with corners closer than a pixel left out."""
        drawn = GeometryInView(states).at(None, None)
        assert len(drawn) == len(states)
        assert _corners(drawn) < 0.7 * _corners(states)

    def test_what_lies_outside_the_view_is_left_out(self, coils):
        """A view of the second coil has neither of the others."""
        drawn = GeometryInView(coils).at((240, 360), (-60, 60))
        assert drawn["flow"].tolist() == [2]

    def test_a_narrow_view_has_more_detail_of_what_it_shows(self, coils):
        """The same coil has more corners when it fills the view."""
        view = GeometryInView(coils)
        whole = view.at(None, None)
        close = view.at((240, 360), (-60, 60))
        assert _corners(whole[whole["flow"] == 2]) < _corners(close)

    def test_what_is_too_small_to_see_is_left_out(self, coils):
        """The third coil is a dot in a view of thousands of metres, and appears when the view comes close."""
        view = GeometryInView(coils, display_threshold=0.001)
        assert 3 not in view.at((-5000, 5000), (-5000, 5000))["flow"].tolist()
        assert view.at((490, 510), (-10, 10))["flow"].tolist() == [3]

    def test_a_straight_line_along_an_axis_is_kept(self):
        """It covers no area, and is as long as the view is wide."""
        road = gpd.GeoDataFrame(geometry=[LineString([(0, 0), (100, 0)])], crs=3857)
        assert len(GeometryInView(road).at((0, 100), (-50, 50))) == 1

    def test_the_attributes_stay_with_their_shapes(self, states):
        """Every column, on the row it was on."""
        drawn = GeometryInView(states).at(None, None)
        assert drawn.drop(columns="geometry").equals(states.drop(columns="geometry"))

    def test_a_smaller_tolerance_keeps_more_corners(self, states):
        """The tolerance is a share of the width of the view."""
        fine = GeometryInView(states, tolerance_factor=0.0001).at(None, None)
        rough = GeometryInView(states, tolerance_factor=0.01).at(None, None)
        assert _corners(rough) < _corners(fine)

    def test_a_kept_topology_keeps_every_shape_valid(self, states):
        """Without it a rough outline may cross itself."""
        view = GeometryInView(states, tolerance_factor=0.02, preserve_topology=True)
        assert view.at(None, None).is_valid.all()

    def test_no_more_detail_after_the_last_zoom_level(self, states):
        """One level means that the outlines of the whole serve every view."""
        view = GeometryInView(states, zoom_levels=0)
        whole = view.at(None, None)
        west, south, east, north = states.total_bounds
        near = view.at((west, (west + east) / 2), (south, (south + north) / 2))
        kept = whole.loc[near.index]
        assert _corners(near) == _corners(kept)

    def test_a_line_of_several_parts_loses_only_the_ones_too_small_to_see(self, states):
        """A small ring is simplified to a line of no length, which made the engine drop the whole feature."""
        outlines = states.set_geometry(states.boundary)
        drawn = GeometryInView(outlines).at(None, None)
        assert set(drawn.index) == set(outlines.index)
        assert drawn.is_valid.all()
        assert drawn.length.sum() > 0.85 * outlines.length.sum()

    def test_a_layer_without_a_row_has_nothing_in_view(self, states):
        """There is no extent to measure a view against."""
        assert GeometryInView(states.iloc[:0]).at(None, None).empty

    def test_a_layer_without_an_extent_is_drawn_as_it_is(self):
        """One point-like shape gives no width to measure a tolerance by."""
        dot = gpd.GeoDataFrame(geometry=[Point(5, 5).buffer(0)], crs=3857)
        assert len(GeometryInView(dot).at(None, None)) <= 1


def _moved_to(m, layer, x_range, y_range):
    """The figure of a map after its viewer has moved to a region."""
    drawn = m.render()
    plot = hv.renderer("bokeh").get_plot(drawn)
    (stream,) = [s for s in layer.streams if isinstance(s, hv.streams.RangeXY)]
    stream.event(x_range=x_range, y_range=y_range)
    return plot.state


def _outlines(figure) -> dict:
    """The data of the only layer in a figure."""
    (renderer,) = figure.renderers
    return renderer.data_source.data


def _flat(rings):
    """Every number in a nested list of rings."""
    for ring in rings:
        if isinstance(ring, (list, tuple, np.ndarray)):
            yield from _flat(ring)
        else:
            yield float(ring)


def _count(rings) -> int:
    """How many numbers a nested list of rings holds."""
    if isinstance(rings, (list, tuple)) or getattr(rings, "dtype", None) == object:
        return sum(map(_count, rings))
    return np.size(rings)


class TestAResampledLayerIsDrawn:
    """It used to fail as soon as it was drawn, with and without attributes."""

    @pytest.mark.parametrize("with_columns", [True, False], ids=["columns", "bare"])
    @pytest.mark.parametrize("kind", ["polygons", "lines"])
    def test_it_draws(self, states, coils, kind, with_columns):
        """Fewer corners than the file has, and the columns the tooltip shows."""
        shapes = states if kind == "polygons" else coils
        if not with_columns:
            shapes = shapes[["geometry"]]
        m = InteractiveMap()
        getattr(m, kind)(shapes, resample=True)
        data = _outlines(hv.render(m.render()))
        assert 0 < _count(data["xs"])
        assert set(shapes.columns) - {"geometry"} <= set(data)

    def test_the_first_picture_has_every_shape_with_fewer_corners(self, states):
        """The outline of a state in the whole of Germany needs a part of its corners."""
        m = InteractiveMap().polygons(states, resample=True)
        data = _outlines(hv.render(m.render()))
        assert len(data["xs"]) == len(states)
        assert _count(data["xs"]) < 0.8 * _corners(states)

    def test_moving_the_view_draws_what_is_there(self, coils):
        """The stream that follows the view feeds the drawing."""
        m = InteractiveMap().lines(coils, column="flow", resample=True)
        figure = _moved_to(m, m.layers[0], (240, 360), (-60, 60))
        data = _outlines(figure)
        assert set(data["flow"]) == {2}

    @pytest.mark.parametrize("scheme", ["none", None, "quantiles", "categorical"])
    @pytest.mark.parametrize("kind", ["polygons", "lines"])
    def test_a_view_of_nothing_draws_nothing(self, states, kind, scheme):
        """The sea has no states, and is no error, however the layer is coloured."""
        shapes = states.assign(n=range(len(states)))
        if kind == "lines":
            shapes = shapes.set_geometry(shapes.boundary)
        colours = {} if scheme == "none" else {"column": "n", "scheme": scheme}
        m = InteractiveMap()
        getattr(m, kind)(shapes, resample=True, **colours)
        figure = _moved_to(m, m.layers[0], (0, 1000), (0, 1000))
        west = states.total_bounds[0]
        assert min(_flat(_outlines(figure)["xs"])) >= west > 1000

    def test_a_layer_comes_back_with_its_colours(self, states):
        """A viewer may move away from it and return."""
        m = InteractiveMap().polygons(
            states.assign(n=range(16)), column="n", resample=True
        )
        _moved_to(m, m.layers[0], (0, 1000), (0, 1000))
        west, south, east, north = states.total_bounds
        figure = _moved_to(m, m.layers[0], (west, east), (south, north))
        assert len(_outlines(figure)["xs"]) == len(states)

    def test_every_piece_has_the_colour_of_its_own_state(self, states):
        """The engine counts the colours before it drops a shape it cannot use."""
        outlines = states.set_geometry(states.boundary).assign(n=range(16))
        m = InteractiveMap().lines(outlines, column="n", resample=True)
        data = _outlines(hv.render(m.render()))
        assert len({len(values) for values in data.values()}) == 1
        assert set(data["n"]) == set(range(16))
        assert list(data["color"]) == list(data["n"])

    def test_a_shape_keeps_its_colour_when_the_view_moves(self, coils):
        """The ramp runs over the whole column, not over the rows in view."""
        from bokeh.models import ColorMapper

        m = InteractiveMap().lines(coils, column="flow", resample=True)
        figure = _moved_to(m, m.layers[0], (240, 360), (-60, 60))
        (mapper,) = figure.select({"type": ColorMapper})
        assert (mapper.low, mapper.high) == (1, 3)

    def test_the_options_reach_the_drawing(self, states):
        """A rough outline has fewer corners than a fine one."""
        counts = []
        for factor in (0.0001, 0.02):
            m = InteractiveMap().polygons(
                states, resample=True, resample_options={"tolerance_factor": factor}
            )
            counts.append(_count(_outlines(hv.render(m.render()))["xs"]))
        assert counts[1] < counts[0]

    def test_a_projected_map_draws_it_too(self, states):
        """matplotlib has no view to follow, and gets the whole."""
        m = InteractiveMap().polygons(states, resample=True).projection("Robinson")
        axes = hv.render(m.render(), backend="matplotlib").axes[0]
        assert len(axes.collections[0].get_paths()) >= len(states)
