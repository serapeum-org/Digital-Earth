"""A layer keeps its colours, sizes and outlines when matplotlib draws it: under a projection, or saved as an image."""

import geopandas as gpd
import numpy as np
import pytest
from loguru import logger
from matplotlib.colors import to_rgba
from pyramids.dataset import Dataset, GeoReference
from shapely.geometry import LineString

from digitalearth.interactive import InteractiveMap, SizeBy
from digitalearth.interactive.render.matplotlib_style import CarriedStyle

hv = pytest.importorskip("holoviews")
gv = pytest.importorskip("geoviews")
bokeh_models = pytest.importorskip("bokeh.models")


@pytest.fixture(scope="module")
def raster():
    """A ramp from west to east over 60 W to 12 E, in EPSG:4326."""
    ramp = np.tile(np.linspace(0, 1, 36, dtype="float32"), (18, 1))
    place = GeoReference(geo=(-60, 2, 0, 60, 0, -2), epsg=4326)
    return Dataset.from_array(ramp, geo_ref=place, no_data_value=-9999)


@pytest.fixture(scope="module")
def sites():
    """Three points with a number and a kind each."""
    return gpd.GeoDataFrame(
        {"depth": [1.0, 2.0, 3.0], "kind": ["a", "b", "a"]},
        geometry=gpd.points_from_xy([-40, -20, 0], [30, 50, 40]),
        crs=4326,
    )


@pytest.fixture(scope="module")
def squares(sites):
    """A square around each point."""
    return sites.set_geometry(sites.buffer(3, cap_style="square"))


@pytest.fixture
def warnings_logged():
    """What the package writes to its log at the level of a warning."""
    said: list[str] = []
    sink = logger.add(lambda message: said.append(str(message)), level="WARNING")
    yield said
    logger.remove(sink)


def _drawn(m):
    """The artists of the layers on the projected map, in the order they were added."""
    axes = hv.render(m.projection("Robinson").render(), backend="matplotlib").axes[0]
    return [*axes.collections, *axes.images]


class TestALayerKeepsItsStyleUnderAProjection:
    """The style is written in the live map's words, and the projected map is drawn by another engine."""

    def test_a_raster_keeps_its_colormap_and_limits(self, raster):
        """The first and the last colour of the map asked for, not of the engine's own."""
        m = InteractiveMap(crs=4326).field(raster, cmap="RdBu_r", limits=(0.0, 2.0))
        (mesh,) = _drawn(m)
        colors = mesh.get_cmap()([0.0, 1.0])[:, :3]
        assert colors[0] == pytest.approx([0.02, 0.19, 0.38], abs=0.01)
        assert colors[1] == pytest.approx([0.4, 0.0, 0.12], abs=0.01)
        assert mesh.get_clim() == (0.0, 2.0)

    def test_points_keep_their_colour_and_size(self, sites):
        """A marker is six pixels wide on the live map, which is an area of 36 to matplotlib."""
        m = InteractiveMap().points(sites, color="red", line_color="black", size=6)
        (dots,) = _drawn(m)
        assert dots.get_facecolor()[0] == pytest.approx(to_rgba("red"))
        assert dots.get_edgecolor()[0] == pytest.approx(to_rgba("black"))
        assert dots.get_sizes()[0] == 36

    def test_a_column_still_drives_the_size(self, sites):
        """The key says four to twenty pixels, for the smallest value and for the largest."""
        m = InteractiveMap().points(sites, size=SizeBy("depth", pixels=(4, 20)))
        assert _drawn(m)[0].get_sizes().tolist() == [16, 144, 400]

    def test_a_column_still_drives_the_colour(self, sites):
        """Three values, from the first colour of the colormap to the last."""
        m = InteractiveMap().points(sites, column="depth", cmap="viridis")
        (dots,) = _drawn(m)
        dots.update_scalarmappable()
        assert dots.get_facecolor()[0, :3] == pytest.approx([0.27, 0, 0.33], abs=0.01)
        assert dots.get_facecolor()[2, :3] == pytest.approx(
            [0.99, 0.91, 0.14], abs=0.01
        )

    def test_categories_keep_their_colours(self, squares):
        """Two squares of one kind have one colour, and the third another."""
        m = InteractiveMap().choropleth(squares, "kind", scheme="categorical")
        (shapes,) = _drawn(m)
        shapes.update_scalarmappable()
        first, second, third = shapes.get_facecolor()
        assert first == pytest.approx(third)
        assert first != pytest.approx(second)
        assert first == pytest.approx(to_rgba("#1f77b4"), abs=0.01)

    def test_an_outline_is_not_filled(self, squares):
        """`polygons()` without a column draws outlines, and used to come out filled."""
        (shapes,) = _drawn(InteractiveMap().polygons(squares, line_width=3))
        assert shapes.get_facecolor().size == 0 or shapes.get_facecolor()[0, 3] == 0
        assert shapes.get_linewidth()[0] == 3

    def test_lines_keep_their_colour_and_dashes(self, sites):
        """A dashed red line, three pixels wide."""
        route = gpd.GeoDataFrame(geometry=[LineString(sites.geometry)], crs=sites.crs)
        m = InteractiveMap().lines(route, color="red", line_width=3, line_dash="dashed")
        (line,) = _drawn(m)
        assert line.get_color()[0] == pytest.approx(to_rgba("red"))
        assert line.get_linewidth()[0] == 3
        assert line.get_linestyle()[0][1] is not None

    def test_a_graticule_fills_nothing(self):
        """The lines close along the edge of the world, and were filled with blue."""
        (grid,) = _drawn(InteractiveMap().graticule())
        faces = np.atleast_2d(grid.get_facecolor())
        assert faces.size == 0 or not faces[:, 3].any()

    def test_the_title_is_carried_over(self, sites):
        """A map has one title, whichever engine draws it."""
        m = InteractiveMap(title="Wells").points(sites).projection("Robinson")
        axes = hv.render(m.render(), backend="matplotlib").axes[0]
        assert axes.get_title() == "Wells"

    def test_a_hidden_layer_stays_hidden(self, squares, sites):
        """matplotlib's polygons have no switch of their own, so they are drawn see-through."""
        m = InteractiveMap().points(sites).choropleth(squares, "depth", visible=False)
        shapes = next(
            artist for artist in _drawn(m) if type(artist).__name__ == "PatchCollection"
        )
        assert shapes.get_facecolor()[:, 3].max() == 0
        assert shapes.get_edgecolor()[:, 3].max() == 0

    def test_the_callers_matplotlib_options_are_kept(self):
        """An element handed in may already be styled for both engines."""
        own = gv.Points([(0, 40)]).opts(color="red", backend="bokeh")
        hv.renderer("matplotlib")
        own = own.opts(color="lime", backend="matplotlib")
        (dots,) = _drawn(InteractiveMap(crs=4326).add_layer(own))
        assert dots.get_facecolor()[0] == pytest.approx(to_rgba("lime"))

    def test_the_layers_of_the_map_are_left_as_they_are(self, sites):
        """What is styled for the other engine is a copy."""
        m = InteractiveMap().points(sites, color="red").projection("Robinson")
        m.render()
        given = hv.Store.lookup_options(
            "matplotlib", m.layers[0], "style", defaults=False
        )
        assert given.kwargs == {}

    def test_the_dashboard_has_the_colours_too(self, raster):
        """The widgets restyle the layer in the live map's words as well."""
        m = InteractiveMap(crs=4326).field(raster).projection("Robinson")
        drawn = m._reconcile_view(m.layers, {"cmap": "RdBu_r"})
        mesh = hv.render(drawn, backend="matplotlib").axes[0].collections[0]
        assert mesh.get_cmap()(0.0)[:3] == pytest.approx([0.02, 0.19, 0.38], abs=0.01)


class TestCarriedStyle:
    """Each option in the words and the measures of the other engine."""

    @pytest.mark.parametrize(
        ("element", "asked", "expected"),
        [
            (gv.Points([(0, 0)]), {"marker": "diamond"}, {"marker": "D"}),
            (gv.Points([(0, 0)]), {"marker": "s"}, {"marker": "s"}),
            (gv.Points([(0, 0)]), {"marker": "hex"}, {"marker": "H"}),
            (gv.Points([(0, 0)]), {"marker": "asterisk"}, {"marker": (6, 2, 0)}),
            (gv.Points([(0, 0)]), {"color": "rgb(255, 0, 51)"}, {"color": (1, 0, 0.2)}),
            (
                gv.Points([(0, 0)]),
                {"fontsize": {"title": "9pt"}},
                {"fontsize": {"title": 9.0}},
            ),
            (gv.Path([[(0, 0), (1, 1)]]), {"line_alpha": 0.4}, {"alpha": 0.4}),
            (
                gv.Path([[(0, 0), (1, 1)]]),
                {"line_dash": "4 4"},
                {"linestyle": (0, (4.0, 4.0))},
            ),
            (gv.Path([[(0, 0), (1, 1)]]), {"line_color": "red"}, {"color": "red"}),
            (
                gv.Path([[(0, 0), (1, 1)]]),
                {"line_dash": [6, 4]},
                {"linestyle": (0, (6, 4))},
            ),
            (
                gv.Path([[(0, 0), (1, 1)]]),
                {"line_dash": "dotdash"},
                {"linestyle": "dashdot"},
            ),
            (
                gv.Labels([(0, 0, "a")], vdims="t"),
                {"text_font_size": "9pt", "text_baseline": "middle"},
                {"size": 9.0, "verticalalignment": "center"},
            ),
            (
                gv.Labels([(0, 0, "a")], vdims="t"),
                {"text_font_size": "large", "text_align": "left"},
                {"size": "large", "horizontalalignment": "left"},
            ),
        ],
    )
    def test_an_option_is_translated(self, element, asked, expected):
        """What the live map is asked for, and what matplotlib is asked for instead."""
        styled = element.clone().opts(**asked, backend="bokeh")
        carried = CarriedStyle.of(styled)
        assert dict(carried.options) == expected
        assert carried.lost == ()

    @pytest.mark.parametrize(
        "asked",
        [
            {"marker": "circle_dot"},
            {"line_dash": "wavy"},
            {"color": "not a colour"},
            {"legend_opts": {"title": "Kind"}},
            {"colorbar_opts": {"width": 5}},
            {"gridstyle": {"grid_line_color": "red"}},
            {"xformatter": bokeh_models.NumeralTickFormatter()},
        ],
        ids=lambda asked: next(iter(asked)),
    )
    def test_what_matplotlib_would_not_understand_is_lost(self, asked):
        """Both engines know some of these names, and mean something else by them."""
        element = (
            gv.Path([[(0, 0), (1, 1)]]) if "line_dash" in asked else gv.Points([(0, 0)])
        )
        carried = CarriedStyle.of(element.opts(**asked, backend="bokeh"))
        assert carried == CarriedStyle({}, tuple(asked))

    def test_an_element_matplotlib_does_not_know_loses_its_style(self):
        """A piece of HTML has no picture in the other engine."""
        note = hv.Div("<b>note</b>").opts(fontsize=9, width=300, backend="bokeh")
        assert CarriedStyle.of(note) == CarriedStyle({}, ("fontsize",))


class TestWhatCannotBeCarriedOverIsNamed:
    """An option without a counterpart is not dropped in silence."""

    def test_an_option_without_a_counterpart_is_in_the_log(
        self, squares, warnings_logged
    ):
        """matplotlib joins the corners of a shape its own way."""
        m = InteractiveMap().polygons(squares, line_join="bevel", line_width=2)
        _drawn(m)
        (said,) = warnings_logged
        assert "['line_join']" in said

    def test_a_layer_that_draws_itself_anew_is_named_too(
        self, squares, warnings_logged
    ):
        """Its options are only read when a frame of it is drawn."""
        m = InteractiveMap().polygons(squares, line_join="bevel", resample=True)
        _drawn(m)
        assert any("line_join" in said for said in warnings_logged)

    def test_a_hatched_layer_is_named_too(self, squares, warnings_logged):
        """The hatching is drawn by a hook of the live map, so it is not among the options."""
        _drawn(InteractiveMap().polygons(squares, hatch_pattern="dot"))
        assert any("hatch_pattern" in said for said in warnings_logged)

    def test_what_only_a_live_map_has_is_dropped_quietly(self, sites, warnings_logged):
        """A picture has no tools and no tooltip."""
        _drawn(InteractiveMap().points(sites, tools=["tap"], hover_color="red"))
        assert warnings_logged == []


class TestFillAndOutlineHaveAnOpacityEach:
    """matplotlib fades a whole shape at once, so the opacity goes into the colours."""

    def test_a_faint_fill_leaves_the_outline_alone(self, squares):
        """The way to draw areas that can still be told from what is below them."""
        m = InteractiveMap().polygons(squares, line_color="firebrick", fill_alpha=0.05)
        (shapes,) = _drawn(m)
        assert shapes.get_facecolor()[0, 3] == pytest.approx(0.05)
        assert shapes.get_edgecolor()[0] == pytest.approx(to_rgba("firebrick"))

    def test_an_outline_that_is_switched_off_leaves_the_fill_alone(self, squares):
        """Each value keeps its own colour at full strength."""
        (shapes,) = _drawn(InteractiveMap().choropleth(squares, "depth", line_alpha=0))
        shapes.update_scalarmappable()
        assert shapes.get_facecolor()[:, 3].tolist() == [1, 1, 1]
        assert shapes.get_edgecolor()[0, 3] == 0

    @pytest.mark.parametrize("scheme", [None, "quantiles", "categorical"])
    def test_a_faint_fill_by_value_keeps_its_colours(self, squares, scheme):
        """The opacity is in the colormap, whichever way it is written."""
        column = "kind" if scheme == "categorical" else "depth"
        shown = {}
        for alpha in (0.3, 1.0):
            m = InteractiveMap().choropleth(
                squares, column, scheme=scheme, k=2, fill_alpha=alpha
            )
            (shapes,) = _drawn(m)
            shapes.update_scalarmappable()
            shown[alpha] = shapes.get_facecolor()
        assert shown[0.3][:, 3] == pytest.approx(0.3, abs=0.01)
        assert shown[0.3][:, :3] == pytest.approx(shown[1.0][:, :3], abs=0.01)

    def test_a_hollow_marker_keeps_its_ring(self, sites):
        """The ring has the colour of the marker unless it has one of its own."""
        m = InteractiveMap().points(sites, color="red", size=9, fill_alpha=0)
        (dots,) = _drawn(m)
        assert dots.get_facecolor()[0, 3] == 0
        assert dots.get_edgecolor()[0] == pytest.approx(to_rgba("red"))

    def test_the_opacity_of_the_layer_applies_to_the_other_half(self, squares):
        """`opacity=` is for the whole layer, except for what has an opacity of its own."""
        m = InteractiveMap().polygons(squares, opacity=0.5, fill_alpha=0.1)
        (shapes,) = _drawn(m)
        assert shapes.get_facecolor()[0, 3] == pytest.approx(0.1)
        assert shapes.get_edgecolor()[0, 3] == pytest.approx(0.5)


@pytest.fixture(scope="module")
def cover():
    """A raster of three classes, written as the numbers 1, 4 and 9."""
    codes = np.tile(np.repeat([1, 4, 9], 12).astype("float32"), (18, 1))
    place = GeoReference(geo=(-60, 2, 0, 60, 0, -2), epsg=4326)
    return Dataset.from_array(codes, geo_ref=place, no_data_value=-9999)


#: A layer of each kind with the options its builder, `legend()` or `colorbar()` sets for the live map.
_USUAL = {
    "categories with a titled legend": lambda m, s, q, r, c: m.choropleth(
        q, "kind", scheme="categorical"
    ).legend(title="T"),
    "points with a titled legend": lambda m, s, q, r, c: m.points(
        s, column="kind", scheme="categorical"
    ).legend(title="T"),
    "classes with a titled bar": lambda m, s, q, r, c: m.choropleth(
        q, "depth", scheme="quantiles", k=2
    ).colorbar(label="T"),
    "a raster of classes": lambda m, s, q, r, c: m.field(c, scheme="categorical"),
    "a field with a titled bar": lambda m, s, q, r, c: m.field(r).colorbar(label="T"),
    "contours": lambda m, s, q, r, c: m.contours(r, levels=[0.2, 0.8]),
    "stacked classes": lambda m, s, q, r, c: m.class_raster(
        _two_bands(), [1, 2]
    ).legend(title="T"),
    "odd markers": lambda m, s, q, r, c: m.points(s, marker="circle_dot"),
    "hexagons": lambda m, s, q, r, c: m.hexbin(s, gridsize=5),
    "density": lambda m, s, q, r, c: m.kde(s),
    "arrows": lambda m, s, q, r, c: m.vectorfield(r, r, density=0.2),
    "labels": lambda m, s, q, r, c: m.labels(s, "kind", text_font_size="9pt"),
    "graph": lambda m, s, q, r, c: m.graph(s, [(0, 1), (1, 2)]),
    "tracks": lambda m, s, q, r, c: m.tracks(s, "kind", color="kind"),
}


def _two_bands():
    """The shares of two classes, one growing to the east and one to the west."""
    ramp = np.tile(np.linspace(0, 1, 36, dtype="float32"), (18, 1))
    place = GeoReference(geo=(-60, 2, 0, 60, 0, -2), epsg=4326)
    return Dataset.from_array(
        np.stack([ramp, 1 - ramp]), geo_ref=place, no_data_value=-9999
    )


class TestEveryUsualLayerIsDrawnByMatplotlib:
    """What a builder sets for the live map must not stop the picture."""

    @pytest.mark.parametrize("projected", [False, True], ids=["image", "projected"])
    @pytest.mark.parametrize("kind", _USUAL)
    def test_it_is_saved(
        self, sites, squares, raster, cover, tmp_path, kind, projected
    ):
        """As an image of the live map, and under a projection."""
        m = InteractiveMap(crs=4326)
        _USUAL[kind](m, sites, squares, raster, cover)
        if projected:
            m.projection("Robinson")
        out = tmp_path / "map.png"
        m.save(out)
        assert out.stat().st_size > 1000

    def test_the_bar_of_a_raster_of_classes_is_ticked_at_the_classes(self, cover):
        """The codes, not the steps between them."""
        m = InteractiveMap(crs=4326).field(cover, scheme="categorical")
        figure = hv.render(m.projection("Robinson").render(), backend="matplotlib")
        ticks = [float(label.get_text()) for label in figure.axes[1].get_yticklabels()]
        assert ticks == [1, 4, 9]


class TestASavedImageHasTheSameStyle:
    """An image of the live map is drawn by the same engine as a projected one."""

    def test_the_colour_is_in_the_file(self, sites, tmp_path):
        """Red points leave red pixels."""
        from matplotlib.image import imread

        out = tmp_path / "wells.png"
        InteractiveMap().points(sites, color="red", size=20).save(out)
        pixels = imread(out)[..., :3]
        assert (np.abs(pixels - [1, 0, 0]).max(axis=-1) < 0.02).sum() > 20
