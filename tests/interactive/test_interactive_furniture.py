"""The scale bar and the fullscreen button: drawn on every route, described, and right on the ground."""

import json

import numpy as np
import pytest

hv = pytest.importorskip("holoviews")
gpd = pytest.importorskip("geopandas")

from bokeh.models import FullscreenTool, ScaleBar  # noqa: E402
from loguru import logger  # noqa: E402
from pyramids.feature import FeatureCollection  # noqa: E402

from digitalearth.base.spec import FigureSpec, Furniture  # noqa: E402
from digitalearth.interactive import InteractiveMap  # noqa: E402


@pytest.fixture
def places():
    """Two points either side of 60 degrees north, in EPSG:4326."""
    return FeatureCollection(
        gpd.GeoDataFrame(
            {"v": [1, 2]}, geometry=gpd.points_from_xy([10, 11], [59.5, 60.5]), crs=4326
        )
    )


def _figure(interactive_map):
    """Return the Bokeh figure the map draws."""
    return hv.render(interactive_map.render())


def _bar(figure):
    """Return the figure's only scale bar."""
    (bar,) = figure.select({"type": ScaleBar})
    return bar


class TestScaleBar:
    """`scale_bar` measures the ground at the middle of the view."""

    @pytest.mark.parametrize(
        "unit, per_metre, base",
        [
            ("metric", 1.0, "m"),
            ("imperial", 1 / 0.3048, "ft"),
            ("nautical", 1 / 1852, "nmi"),
        ],
    )
    def test_the_bar_is_corrected_for_the_latitude(self, places, unit, per_metre, base):
        """At 60 degrees north the axis is twice as long as the ground."""
        figure = _figure(InteractiveMap().points(places).scale_bar(unit=unit))
        bar, axis = _bar(figure), figure.x_range
        ground = (bar.range.end - bar.range.start) / (axis.end - axis.start)
        assert ground == pytest.approx(0.5 * per_metre, rel=0.01)
        assert bar.unit == base
        assert bar.dimensional.is_known(base)
        # The general `CustomDimensional` is missing from Bokeh's page script, and leaves the page blank.
        assert type(bar.dimensional).__name__ in ("MetricLength", "ImperialLength")

    @pytest.mark.parametrize(
        ("crs", "ground"), [(3857, 55_660), (32632, 53_240), (3035, 55_114)]
    )
    def test_it_measures_the_ground_whatever_crs_the_map_has(self, places, crs, ground):
        """The points lie one degree apart, and further north the second is nearer to the middle of a UTM zone."""
        figure = _figure(InteractiveMap(crs=crs).points(places).scale_bar())
        x = figure.renderers[0].data_source.data
        apart = np.ptp(np.asarray(next(v for k, v in x.items() if k == "Longitude")))
        bar, axis = _bar(figure).range, figure.x_range
        measured = apart * (bar.end - bar.start) / (axis.end - axis.start)
        # In Web Mercator, one degree of longitude at 60 degrees north, on the sphere it is drawn on.
        assert measured == pytest.approx(ground, rel=0.01)

    def test_a_raster_alone_is_measured_on_its_own_axis(self, dataset):
        """It keeps the map's CRS, and UTM keeps lengths."""
        figure = _figure(InteractiveMap(crs=dataset.epsg).field(dataset).scale_bar())
        assert _bar(figure).range.start == pytest.approx(figure.x_range.start)

    def test_the_page_keeps_it_right_as_the_map_moves(self, places):
        """Both axes carry the script that measures again, for either end."""
        figure = _figure(InteractiveMap().points(places).scale_bar())
        for axis in (figure.x_range, figure.y_range):
            assert {"change:start", "change:end"} <= set(axis.js_property_callbacks)

    def test_the_corner_is_the_callers(self, places):
        """The web tier's spelling."""
        m = InteractiveMap().points(places).scale_bar(position="top-right")
        assert _bar(_figure(m)).location == "top_right"

    def test_a_second_call_replaces_the_first(self, places):
        """A map has one."""
        m = InteractiveMap().points(places).scale_bar().scale_bar(unit="nautical")
        assert _bar(_figure(m)).unit == "nmi"

    def test_a_map_in_degrees_is_refused(self):
        """A degree has no single length."""
        m = InteractiveMap(crs=4326)
        with pytest.raises(ValueError, match="in degrees"):
            m.scale_bar()

    @pytest.mark.parametrize(
        "wrong, named",
        [({"unit": "furlong"}, "nautical"), ({"position": "left"}, "top-left")],
    )
    def test_a_word_it_does_not_know_is_refused(self, wrong, named):
        """The message lists the ones it does."""
        m = InteractiveMap()
        with pytest.raises(ValueError, match=named):
            m.scale_bar(**wrong)


class TestFullscreen:
    """`fullscreen` puts Bokeh's button in the toolbar."""

    @pytest.mark.parametrize("opts", [{}, {"tools": ["fullscreen"]}])
    def test_there_is_one_button(self, places, opts):
        """Also when a layer asked for the tool itself."""
        figure = _figure(InteractiveMap().points(places, **opts).fullscreen())
        found = [t for t in figure.toolbar.tools if isinstance(t, FullscreenTool)]
        assert len(found) == 1


class TestEveryRoute:
    """However the figure is composed, the furniture is on it."""

    def test_two_layers(self, places):
        """An overlay."""
        m = InteractiveMap().points(places).labels(places, column="v").scale_bar()
        assert _bar(_figure(m))

    def test_a_layer_drawn_per_viewport(self, places):
        """A lone dynamic layer, and one beside a plain layer."""
        alone = InteractiveMap().rasterize(places).scale_bar()
        beside = InteractiveMap().rasterize(places).points(places).scale_bar()
        assert _bar(_figure(alone))
        assert _bar(_figure(beside))

    def test_the_callers_own_hook_still_runs(self, places):
        """The furniture is drawn by a hook of its own."""
        ran = []
        m = InteractiveMap().points(places, hooks=[lambda plot, el: ran.append(1)])
        assert _bar(_figure(m.scale_bar()))
        assert ran

    def test_drawing_again_adds_nothing(self, places):
        """A dashboard draws the same figure whenever a widget moves."""
        from digitalearth.interactive.decoration.furniture import furniture_hook

        plot = hv.renderer("bokeh").get_plot(InteractiveMap().points(places).render())
        hook = furniture_hook([Furniture("scale_bar"), Furniture("fullscreen")], 3857)
        hook(plot, None)
        hook(plot, None)
        assert _bar(plot.state)
        assert len(plot.state.tags) == 2

    def test_a_dashboard_has_it(self, places):
        """The widget route composes the figure itself, and notices furniture added later."""
        pytest.importorskip("panel")
        m = InteractiveMap().points(places)
        m._render_with_overrides({"alpha": 0.5})
        m.scale_bar()
        assert _bar(hv.render(m._render_with_overrides({"alpha": 0.5})))

    @pytest.mark.parametrize("basemap", ["OSM", None])
    def test_a_basemap_chosen_in_the_dashboard_keeps_both(self, places, basemap):
        """Putting tiles under the map takes the overlay apart."""
        pytest.importorskip("panel")
        m = InteractiveMap().points(places).scale_bar().fullscreen()
        figure = hv.render(m._render_with_overrides({"basemap": basemap}))
        assert _bar(figure)
        assert figure.select({"type": FullscreenTool})

    def test_a_projected_map_says_what_it_leaves_out(self, places):
        """matplotlib draws it, also into an HTML page."""
        messages = []
        sink = logger.add(messages.append, level="WARNING", format="{message}")
        try:
            InteractiveMap().points(places).scale_bar().projection("Robinson").render()
        finally:
            logger.remove(sink)
        assert "['scale_bar']" in messages[0]

    def test_the_static_backend_draws_the_map_without_them(self, places):
        """A backend skips what it cannot draw."""
        from digitalearth import to_backend

        m = InteractiveMap().points(places).scale_bar().fullscreen()
        with to_backend(m.figure_spec, "matplotlib") as drawn:
            assert len(drawn.layer_ids) == 1
            assert drawn.figure_spec.panels[0].furniture == ()

    def test_a_saved_page_has_it_and_a_png_says_what_it_leaves_out(
        self, places, tmp_path
    ):
        """matplotlib writes the PNG, and cannot draw a Bokeh control."""
        m = InteractiveMap().points(places).scale_bar().fullscreen()
        page = m.save(tmp_path / "map.html").read_text(encoding="utf-8")
        assert "ScaleBar" in page
        assert "FullscreenTool" in page
        messages = []
        sink = logger.add(messages.append, level="WARNING", format="{message}")
        try:
            m.save(tmp_path / "map.png")
        finally:
            logger.remove(sink)
        assert "['scale_bar', 'fullscreen']" in messages[0]


class TestTheDescription:
    """The furniture belongs to the figure."""

    def test_it_comes_back_from_a_stored_figure(self):
        """With its corner and its unit."""
        m = InteractiveMap().scale_bar(position="top-left", unit="imperial")
        stored = json.loads(json.dumps(m.figure_spec.to_dict()))
        back = InteractiveMap.from_figure(FigureSpec.from_dict(stored))
        (item,) = back.figure_spec.panels[0].furniture
        assert (item.anchor, item.options["unit"]) == ("top-left", "imperial")

    def test_an_item_only_another_tier_draws_is_kept_and_not_drawn(self, places):
        """A web figure's zoom buttons, say."""
        m = InteractiveMap().points(places)
        m._furniture = [Furniture("navigation")]
        assert _figure(m).tags == []
        assert m.figure_spec.panels[0].furniture[0].kind == "navigation"
