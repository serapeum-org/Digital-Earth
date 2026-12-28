"""Every layer of a map that is not in Web Mercator is drawn in the CRS the map was given.

A raster used to be drawn in the map's CRS and the layers on top of it in Web Mercator, on the same axes, so the two
lay a million units apart. These draw the figure and read where things ended up.
"""

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from pyramids.dataset import Dataset, GeoReference
from shapely.geometry import LineString

from digitalearth.interactive import InteractiveMap

hv = pytest.importorskip("holoviews")
gv = pytest.importorskip("geoviews")


@pytest.fixture
def raster():
    """A raster over one degree of the sea west of Lisbon, whose values run from west to east."""
    values = np.tile(np.arange(20, dtype="float32"), (20, 1))
    place = GeoReference(geo=(-10.0, 0.05, 0, 39.0, 0, -0.05), epsg=4326)
    return Dataset.from_array(values, geo_ref=place, no_data_value=-1)


@pytest.fixture
def sites():
    """Three points inside the raster."""
    return gpd.GeoDataFrame(
        {"name": ["a", "b", "c"], "ship": [1, 1, 1]},
        geometry=gpd.points_from_xy([-9.8, -9.5, -9.2], [38.2, 38.8, 38.4]),
        crs=4326,
    )


def _route(sites):
    """The line through the three points."""
    return gpd.GeoDataFrame(geometry=[LineString(sites.geometry)], crs=sites.crs)


def _squares(sites):
    """A square around each point."""
    return sites.set_geometry(sites.geometry.buffer(0.05, cap_style="square"))


def _corners(sites, epsg):
    """The first and the last point as the two corners of a box, in the CRS of the map."""
    x, y = sites.to_crs(epsg).geometry.x, sites.to_crs(epsg).geometry.y
    return pd.DataFrame({"x0": [x[0]], "y0": [y[0]], "x1": [x[2]], "y1": [y[2]]})


#: Every way to draw on top of a raster.
ON_TOP = {
    "points": lambda m, sites: m.points(sites),
    "lines": lambda m, sites: m.lines(_route(sites)),
    "tracks": lambda m, sites: m.tracks(sites, "ship"),
    "polygons": lambda m, sites: m.polygons(_squares(sites)),
    "choropleth": lambda m, sites: m.choropleth(_squares(sites), "ship"),
    "labels": lambda m, sites: m.labels(sites, "name"),
    "hexbin": lambda m, sites: m.hexbin(sites, gridsize=5),
    "kde": lambda m, sites: m.kde(sites, cut=0.1),
    "graph": lambda m, sites: m.graph(sites, [(0, 1), (1, 2)]),
    "segments": lambda m, sites: m.segments(_corners(sites, m.crs)),
    "rectangles": lambda m, sites: m.rectangles(_corners(sites, m.crs)),
    "rasterize": lambda m, sites: m.rasterize(sites),
    "datashade": lambda m, sites: m.datashade(sites, dynamic=False),
    "draw": lambda m, sites: m.draw("box"),
    "line_profile": lambda m, sites: m.line_profile(m.source),
}


class TestALayerLiesOnTheRasterBelowIt:
    """The layers share one pair of axes, so the axes reach no further than the raster does."""

    @pytest.mark.parametrize("epsg", [4326, 3763])
    @pytest.mark.parametrize("kind", ON_TOP)
    def test_the_axes_cover_the_raster_and_no_more(self, raster, sites, kind, epsg):
        """A layer drawn in other units would stretch them by a factor of thousands."""
        m = InteractiveMap(crs=epsg).field(raster)
        m.source = raster
        (west, east), (south, north) = m.layers[0].range(0), m.layers[0].range(1)
        ON_TOP[kind](m, sites)
        figure = hv.render(m.render())
        reach = 0.5 * max(east - west, north - south)
        x, y = figure.x_range, figure.y_range
        assert west - reach < x.start < x.end < east + reach
        assert south - reach < y.start < y.end < north + reach

    def test_a_layer_alone_is_in_degrees_too(self, sites):
        """Without a raster below it only the axis gives a mistake away."""
        figure = hv.render(InteractiveMap(crs=4326).points(sites).render())
        assert -10 < figure.x_range.start < figure.x_range.end < -9

    def test_a_single_live_layer_is_in_degrees_too(self, sites):
        """A layer that draws itself anew for each view has no frame yet when the map is composed."""
        figure = hv.render(InteractiveMap(crs=4326).rasterize(sites).render())
        assert -10 < figure.x_range.start < figure.x_range.end < -9

    def test_a_callers_own_element_is_in_degrees_too(self, raster):
        """An element handed to `add_layer` shares the axes with the rest."""
        own = gv.Points([(-9.5, 38.5)], crs=gv.util.process_crs(4326))
        m = InteractiveMap(crs=4326).field(raster).add_layer(own)
        figure = hv.render(m.render())
        assert -10.1 < figure.x_range.start < figure.x_range.end < -8.9

    def test_the_callers_element_is_left_as_it_was(self):
        """It may be on another map as well, in another CRS."""
        own = gv.Points([(10.0, 50.0)], crs=gv.util.process_crs(4326))
        web = InteractiveMap().add_layer(own)
        hv.render(InteractiveMap(crs=4326).add_layer(own).render())
        assert hv.render(web.render()).x_range.start > 500_000

    def test_the_dashboard_draws_the_same_map(self, raster, sites):
        """A dashboard composes the layers itself, with what its widgets ask for."""
        m = InteractiveMap(crs=4326).field(raster).points(sites)
        figure = hv.render(m._reconcile_view(m.layers, {"cmap": "magma"}))
        assert -10.1 < figure.x_range.start < figure.x_range.end < -8.9

    def test_a_projected_crs_keeps_its_axes(self, raster, sites):
        """For a CRS it has no labels for, the engine hides the axes and draws the outline of its area."""
        m = InteractiveMap(crs=3763).field(raster).points(sites)
        figure = hv.render(m.render())
        assert figure.xaxis[0].visible
        assert figure.yaxis[0].visible
        assert len(figure.renderers) == 2

    @pytest.mark.parametrize(
        ("epsg", "scale_bar"), [(4326, False), (3857, False), (3857, True)]
    )
    def test_axes_the_caller_hides_stay_hidden(self, sites, epsg, scale_bar):
        """On a map in degrees or in Web Mercator the axes are the caller's to switch off."""

        def hide(plot, _element):
            plot.state.xaxis.visible = False

        m = InteractiveMap(crs=epsg).points(sites, hooks=[hide])
        figure = hv.render((m.scale_bar() if scale_bar else m).render())
        assert not figure.xaxis[0].visible

    def test_a_large_raster_is_read_again_when_the_view_moves(self, raster, sites):
        """Saying which CRS the figure is in leaves the layer's link to the view alone."""
        m = InteractiveMap(crs=4326).large_image(raster).points(sites)
        plot = hv.renderer("bokeh").get_plot(m.render())
        image = plot.state.renderers[0].data_source
        assert image.data["dw"][0] == pytest.approx(1.0, rel=0.1)
        (stream,) = m.layers[0].streams[:1]
        stream.event(x_range=(-9.6, -9.4), y_range=(38.4, 38.6))
        assert image.data["dw"][0] < 0.4

    def test_the_axes_stay_beside_a_scale_bar(self, raster, sites):
        """What is fixed to the frame is drawn on the same figure."""
        m = InteractiveMap(crs=3763).field(raster).points(sites).scale_bar()
        assert hv.render(m.render()).xaxis[0].visible

    def test_a_layers_own_hook_still_runs(self, sites):
        """A map of one layer has no overlay to carry the map's options."""
        seen = []
        m = InteractiveMap(crs=4326)
        m.points(sites, hooks=[lambda plot, element: seen.append(plot)])
        hv.render(m.render())
        assert len(seen) == 1

    def test_a_web_map_is_drawn_as_before(self, raster, sites):
        """In Web Mercator the engine's own projection is the map's, and the axes count in degrees."""
        composed = InteractiveMap().field(raster).points(sites).render()
        asked = hv.Store.lookup_options("bokeh", composed, "plot").kwargs
        assert "projection" not in asked
        figure = hv.render(composed)
        assert type(figure.xaxis[0].formatter).__name__ == "MercatorTickFormatter"


def _states():
    """The states of Germany, which reach past the area of every CRS made for a part of it."""
    return gpd.read_file("examples/data/germany_adm1.geojson")


def _flat(values):
    """Every number in a nested list of coordinates."""
    for value in values:
        if isinstance(value, (list, tuple, np.ndarray)):
            yield from _flat(value)
        else:
            yield float(value)


def _drawn_x(figure) -> tuple[float, float]:
    """The westernmost and the easternmost corner of the only layer in a figure."""
    (renderer,) = figure.renderers
    found = np.fromiter(_flat(renderer.data_source.data["xs"]), float)
    return np.nanmin(found), np.nanmax(found)


class TestNothingIsCutOffAtTheEdgeOfACrs:
    """A CRS made for a country is used for what lies around it as well."""

    @pytest.mark.parametrize("epsg", [25832, 32633, 28992])
    @pytest.mark.parametrize("kind", ["polygons", "lines", "choropleth"])
    def test_every_shape_is_drawn_whole(self, kind, epsg):
        """The engine used to clip lines and polygons to the area the CRS was made for."""
        states = _states()
        if kind == "lines":
            states = states.set_geometry(states.boundary)
        columns = ["n"] if kind == "choropleth" else []
        m = InteractiveMap(crs=epsg)
        getattr(m, kind)(states.assign(n=range(16)), *columns)
        west, _, east, _ = states.to_crs(epsg).total_bounds
        assert _drawn_x(hv.render(m.render())) == pytest.approx((west, east), abs=1)

    def test_a_line_outside_the_area_is_drawn(self):
        """Nothing was left of it, which stopped the whole map."""
        river = gpd.read_file("examples/data/rhine_river_centerline.geojson")
        m = InteractiveMap(crs=28992).lines(river)
        assert hv.render(m.render()).renderers

    @pytest.mark.parametrize("kind", ["segments", "rectangles"])
    def test_a_shape_given_by_its_corners_is_drawn_whole(self, kind):
        """Two corners on either side of the area of UTM zone 32, in its own metres."""
        ends = pd.DataFrame({"x0": [-3e5], "y0": [5.3e6], "x1": [1.4e6], "y1": [6.0e6]})
        m = InteractiveMap(crs=25832)
        getattr(m, kind)(ends)
        axis = hv.render(m.render()).x_range
        margin = 0.1 * 1.7e6
        assert -3e5 - margin < axis.start <= -3e5
        assert 1.4e6 <= axis.end < 1.4e6 + margin

    def test_a_callers_own_shape_is_drawn_whole(self):
        """It still goes through the engine's own conversion."""
        states = _states().to_crs(25832)
        own = gv.Polygons(states[["geometry"]], crs=gv.util.process_crs(25832))
        figure = hv.render(InteractiveMap(crs=25832).add_layer(own).render())
        west, _, east, _ = states.total_bounds
        assert _drawn_x(figure) == pytest.approx((west, east), abs=1)

    def test_shaded_points_outside_the_area_are_in_the_picture(self):
        """The picture reaches as far as the points do."""
        corners = gpd.GeoDataFrame(
            geometry=gpd.points_from_xy([2.0, 20.0], [47.0, 55.0]), crs=4326
        )
        m = InteractiveMap(crs=25832).rasterize(corners, dynamic=False)
        west, _, east, _ = corners.to_crs(25832).total_bounds
        figure = hv.render(m.render())
        assert figure.x_range.start == pytest.approx(west, abs=5e4)
        assert figure.x_range.end == pytest.approx(east, abs=5e4)


def _sent_back(m, stream, data):
    """What a drawing tool's stream holds after the browser has sent `data`."""
    plot = hv.renderer("bokeh").get_plot(m.render())
    (callback,) = [
        callback
        for part in plot.traverse(lambda part: part)
        for callback in getattr(part, "callbacks", [])
        if stream in callback.streams
    ]
    return callback._process_msg({"data": data})["data"]


class TestADrawnShapeIsInTheCrsOfTheMap:
    """What a drawing tool sends back is read as coordinates of the map."""

    @pytest.mark.parametrize(
        ("kind", "sent"),
        [
            ("poly", {"xs": [[-9.8, -9.5, -9.2]], "ys": [[38.2, 38.8, 38.2]]}),
            ("freehand", {"xs": [[-9.8, -9.5, -9.2]], "ys": [[38.2, 38.8, 38.2]]}),
            ("point", {"Longitude": [-9.5], "Latitude": [38.5]}),
        ],
    )
    def test_degrees_come_back_as_degrees(self, raster, kind, sent):
        """The tool draws on axes in degrees, so nothing is left to convert."""
        m = InteractiveMap(crs=4326).field(raster).draw(kind)
        got = _sent_back(m, m._draw_stream, sent)
        for name, values in sent.items():
            assert np.ravel(got[name]) == pytest.approx(np.ravel(values))

    def test_a_tool_alone_on_the_map_still_answers(self):
        """The layer it draws on is the only one, and the map must not put a copy in its place."""
        m = InteractiveMap(crs=4326).draw("point")
        got = _sent_back(m, m._draw_stream, {"Longitude": [-9.5], "Latitude": [38.5]})
        assert np.ravel(got["Longitude"]) == pytest.approx([-9.5])

    def test_a_box_is_given_by_its_corners_in_degrees(self, raster):
        """The box tool sends its sides under names of its own."""
        m = InteractiveMap(crs=4326).field(raster).draw("box")
        sent = {"left": [-9.8], "bottom": [38.2], "right": [-9.2], "top": [38.8]}
        m._draw_stream.update(data=_sent_back(m, m._draw_stream, sent))
        assert m.drawn_geometry == pytest.approx((-9.8, 38.2, -9.2, 38.8))

    def test_a_profile_is_read_along_the_line_drawn(self, raster):
        """The curve holds the values under the line, from its first end to its last."""
        m = InteractiveMap(crs=4326).field(raster).line_profile(raster)
        (stream,) = m.profile_curve.streams
        line = _sent_back(
            m, stream, {"xs": [[-9.975, -9.025]], "ys": [[38.475, 38.475]]}
        )
        values = m.profile_curve.callback.callable(line).dimension_values("value")
        assert values[0] == pytest.approx(0, abs=1)
        assert values[-1] == pytest.approx(19, abs=1)
